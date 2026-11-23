import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from tqdm import tqdm
from rnn import RNNMDN
from vae import AutoEncoder
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image, make_grid

import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler

# Define the grid parameters
NUM_BINS   =  50
MIN_REWARD = -1.0
MAX_REWARD =  1.0


def to_two_hot(rewards,
               bin_centers,
               bin_width
               ):
    """
    Transforms continuous rewards to a two-hot categorical distribution.
    rewards: Tensor of shape (Batch, Seq) or (Batch, Seq, 1)
    """
    # Ensure matching dimensions
    rewards   = rewards.clamp(bin_centers[0], bin_centers[-1])

    # Calculate the lower bin index
    lower_idx = torch.floor((rewards - bin_centers[0]) / bin_width).long()
    lower_idx = torch.clamp(lower_idx, 0, len(bin_centers) - 2)
    upper_idx = lower_idx + 1

    # Calculate interpolation weights (distances to centers)
    lower_center = bin_centers[lower_idx]
    upper_weight = (rewards - lower_center) / bin_width
    lower_weight = 1.0 - upper_weight

    # Create target distribution tensor
    two_hot = torch.zeros((*rewards.shape, len(bin_centers)),
                          device=rewards.device)

    # Scatter the weights into the bin channels
    two_hot.scatter_(-1,
                     lower_idx.unsqueeze(-1),
                     lower_weight.unsqueeze(-1)
                     )
    two_hot.scatter_(-1,
                     upper_idx.unsqueeze(-1),
                     upper_weight.unsqueeze(-1)
                     )
    return two_hot # Shape: (batch, seq, num_bins)

def masked_two_hot_loss(logits,
                        targets_continuous,
                        mask,
                        bin_centers,
                        bin_width
                        ):
    """
    logits: Model output predictions of shape (B, S, num_bins)
    targets_continuous: Raw rewards of tensor shape (B, S)
    mask: Mask indicating valid episodes states. Shape (B, S)
    """
    # Transform continuous targets to soft two-hot targets
    targets_two_hot = to_two_hot(targets_continuous,
                                 bin_centers,
                                 bin_width)

    # Compute cross-entropy for soft targets: -sum(target * log_softmax(pred))
    log_probs       = F.log_softmax(logits, dim=-1)
    raw_loss        = -(targets_two_hot * log_probs).sum(dim=-1) # Sum along the num_bins dimension. => (B, S)

    weight_mask = torch.ones_like(targets_continuous)
    # Give steps where the true reward is positive a 5x to 10x higher loss multiplier
    weight_mask[targets_continuous > 0.0] = 5.0 
    
    # Apply both sequence padding mask and class imbalance weight mask
    masked_loss = raw_loss * mask * weight_mask

    #import code; code.interact(local=locals())
    # Average across valid timesteps only
    return masked_loss.sum() / mask.float().sum().clamp(min=1.0)

def to_continuous(logits, bin_centers):
    """
    Converts model logits back into a real-valued scalar reward distribution.
    """
    probs = F.softmax(logits, dim=-1)

    # Expected value: Sum of (probability * bin_center_value)
    continuous_reward = torch.sum(probs * bin_centers, dim=-1)
    return continuous_reward

class RNNDataset(Dataset):
    def __init__(self,
                 data_path : str = "mdn_data.npz",
                 test_count: int = 4,
                 train     : bool = True
                 ) -> None:
        super().__init__()
        assert os.path.exists(data_path), f"Provided data path does not exist! {data_path}"
        assert os.path.isfile(data_path), f"{data_path} is not a file!"

        data = np.load(data_path)

        if train:
            latents   = data['lats'][:-test_count] if test_count > 0 else data['lats']
            acts_data = data['actions'][:-test_count] if test_count > 0 else data['actions']
            nt_data = data['not_dones'][:-test_count] if test_count > 0 else data['not_dones']
            rew_data = data['rewards'][:-test_count] if test_count > 0 else data['rewards']
        else:
            latents   = data['lats'][-test_count:] if test_count > 0 else data['lats']
            acts_data = data['actions'][-test_count:] if test_count > 0 else data['actions']
            nt_data = data['not_dones'][-test_count:] if test_count > 0 else data['not_dones']
            rew_data = data['rewards'][-test_count:] if test_count > 0 else data['rewards']

        self.latents = torch.from_numpy(latents)
        self.actions      = torch.from_numpy(acts_data).float()
        self.not_dones    = torch.from_numpy(nt_data).float()
        self.rewards      = torch.from_numpy(rew_data).float()

        assert len(self.actions) == len(self.latents), "Actions and image frames have different lengths!"
        assert len(self.actions) == len(self.not_dones), "Actions and not_dones have different lengths!"


    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Crop off bottom dashboard (:84 in height) then resize to (64, 64)
        lat       = self.latents[idx]   # (L, 32)
        actions   = self.actions[idx]   # (L, 4)
        not_dones = self.not_dones[idx] # (L, 1)
        rewards   = self.rewards[idx]   # (L, 1)
        #rewards[rewards == -0.1] = -1.0
        rewards[rewards == -100] = -1.0
        rewards[rewards >=  0.0] /= 10
        #rewards   = rewards / 10

        return lat, actions, not_dones, rewards


def mdn_loss_function(log_pi : torch.Tensor,
                      mu     : torch.Tensor,
                      sigma  : torch.Tensor,
                      z_next : torch.Tensor,
                      mask   : torch.Tensor
                      ) -> torch.Tensor:
    """
    Computes negative log-likelihood of z_next under the Gaussian mixture model.
    log_pi: (B, L, K)
    mu    : (B, L, K, z_dim)
    sigma : (B, L, K, z_dim)
    z_next: (B, L, z_dim)
    mask  : (B, L, 1) or (B, L)
    """
    z_diff = z_next.unsqueeze(2) - mu  # (B, L, K, z_dim)
    log_normal = -0.5 * (
        torch.sum((z_diff / sigma) ** 2, dim=-1)
        + 2.0 * torch.sum(torch.log(sigma), dim=-1)
        + mu.size(-1) * 1.837877  # log(2*pi)
    )  # (B, L, K)

    log_prob = torch.logsumexp(log_pi + log_normal, dim=-1)  # (B, L)
    mask = mask.view_as(log_prob).float()                          # (B, L)
    valid_count = mask.sum().clamp(min=1.0)
    loss = -(mask * log_prob).sum() / valid_count
    return loss


@torch.no_grad()
def sample_next_latent(model: RNNMDN,
                       z    : torch.Tensor,
                       acts : torch.Tensor,
                       h    : torch.Tensor | None = None,
                       tau  : float = 1.0
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Samples next latent vectors and predicts done flags.
    Args:
        model: RNNMDN instance (unwrapped, not DDP).
        z    : (B, L, z_dim)
        acts : (B, L, action_dim)
        h    : Initial LSTM state (optional)
        tau  : Sampling temperature
    Returns:
        z_next: (B, L, z_dim)
        done  : (B, L, 1) boolean tensor
    """
    rnn_out, _ = model.rnn(z, acts, h)
    out = model.mdn.fc(rnn_out)
    B, L, _ = out.shape
    K = model.mdn.num_mixtures
    z_dim = model.mdn.z_dim

    # 1. Mixture weights pi (scaled by temperature)
    pi_logits = out[..., :K]
    pi = F.softmax(pi_logits / max(tau, 1e-4), dim=-1)
    # Ensure numerical safety for torch.multinomial (no NaNs, no 0-sum rows)
    pi = torch.nan_to_num(pi, nan=1.0 / K)
    pi = pi.clamp(min=1e-6)
    pi = pi / pi.sum(dim=-1, keepdim=True)

    # 2. Gaussian parameters
    mu = out[..., K : K + K * z_dim].view(B, L, K, z_dim)
    log_sigma = out[..., K + K * z_dim : K + 2 * K * z_dim].view(B, L, K, z_dim)
    log_sigma = log_sigma.clamp(min=-10.0, max=2.0)
    sigma = torch.exp(log_sigma) * (tau ** 0.5)

    # 3. Done prediction
    done_logit = out[..., -1:]
    done = torch.sigmoid(done_logit) > 0.5

    # 4. Sample mixture component k for each (b, l)
    k = torch.multinomial(pi.reshape(-1, K), num_samples=1).view(B, L, 1, 1)
    k = k.expand(B, L, 1, z_dim)

    # 5. Gather mu and sigma for the sampled mixture
    mu_k    = torch.gather(mu, dim=2, index=k).squeeze(2)
    sigma_k = torch.gather(sigma, dim=2, index=k).squeeze(2)

    # 6. Sample z_{t+1} from N(mu_k, sigma_k^2)
    eps = torch.randn_like(mu_k)
    z_next = mu_k + eps * sigma_k

    return z_next, done


def get_raw_model(model: nn.Module) -> nn.Module:
    """Unwrap torch.compile and DDP wrappers if present."""
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    if hasattr(model, "module"):
        model = model.module
    return model


def scheduled_rnn_step_loss(
    rnnmdn,
    z_seq,          # (B, S, 32)
    acts_seq,       # (B, S, 4)
    nt_seq,         # (B, S)
    rew_seq,        # (B, S)
    h0,
    c0,
    bin_centers,
    bin_width,
    bce_criterion,
    ss_prob: float = 0.5,   # probability of feeding predicted z instead of ground-truth z
    tau: float = 1.0,
):
    B, S, z_dim = z_seq.shape
    hidden = (h0, c0)

    # Start from real latent at t=0
    curr_z = z_seq[:, 0:1, :]  # (B, 1, 32)
    device = curr_z.device

    total_mdn = torch.tensor(0.0, device=device)
    total_done = torch.tensor(0.0, device=device)
    total_rew = torch.tensor(0.0,  device=device)
    mu_mean   = torch.tensor(0.0,  device=device)
    sigma_mean= torch.tensor(0.0,  device=device)
    valid_steps = 0

    for t in range(S - 1):
        curr_act = acts_seq[:, t:t+1, :]      # (B, 1, 4)
        z_target = z_seq[:, t+1:t+2, :]       # (B, 1, 32)
        valid_mask = nt_seq[:, t+1:t+2]       # (B, 1)
        rew_target = rew_seq[:, t+1:t+2]      # (B, 1)

        log_pi, pred_mu, pred_sigma, pred_done, pred_rew, next_hidden = rnnmdn(
            curr_z, curr_act, hidden
        )

        # Penalize MDN NLL against true next latent z_{t+1}
        mdn_loss = mdn_loss_function(log_pi, pred_mu, pred_sigma, z_target, valid_mask)

        done_target = (1.0 - valid_mask).float().view(B, 1)
        d_loss_raw = bce_criterion(pred_done.view(B, 1), done_target)
        c = valid_mask.sum().clamp(min=1.0)
        d_loss = (valid_mask.float().view(B, 1) * d_loss_raw).sum() / c

        r_loss = masked_two_hot_loss(pred_rew, rew_target, valid_mask, bin_centers, bin_width)

        total_mdn = total_mdn + mdn_loss
        total_done = total_done + d_loss
        total_rew = total_rew + r_loss
        mu_mean   += pred_mu.detach().mean()
        sigma_mean+= pred_sigma.detach().mean()
        valid_steps += 1

        # Sample next latent from MDN for scheduled sampling
        with torch.no_grad():
            K = pred_mu.shape[2]
            pi = F.softmax(log_pi / max(tau, 1e-4), dim=-1).clamp(min=1e-6)
            pi = pi / pi.sum(dim=-1, keepdim=True)
            k = torch.multinomial(pi.reshape(-1, K), num_samples=1).view(B, 1, 1, 1)
            k_exp = k.expand(B, 1, 1, z_dim)
            mu_k = torch.gather(pred_mu, dim=2, index=k_exp).squeeze(2)
            sigma_k = torch.gather(pred_sigma, dim=2, index=k_exp).squeeze(2)
            z_pred_next = mu_k + torch.randn_like(mu_k) * sigma_k

        # Mix ground-truth z_{t+1} and predicted z_{t+1}
        use_pred = (torch.rand((B, 1, 1), device=z_seq.device) < ss_prob)
        curr_z = torch.where(use_pred, z_pred_next, z_target)

        # Zero out hidden state where episode ended at t+1
        keep_mask = valid_mask.view(1, B, 1)
        hidden = (next_hidden[0] * keep_mask, next_hidden[1] * keep_mask)

    denom = max(1, valid_steps)
    return total_mdn / denom, total_done / denom, total_rew / denom, mu_mean / denom, sigma_mean/denom

def train(lr              : float = 3e-4,
          batch_size      : int   = 64,
          epochs          : int   = 10,
          dropout         : float = 0.0,
          n_mixtures      : int   = 5,
          z_dim           : int   = 32,
          action_dim      : int   = 4,
          action_proj_dim : int   = 32,
          hidden_size     : int   = 256,
          weight_decay    : float = 1e-5,
          grad_clip       : float = 1.0,
          tau             : float = 1.15,
          data_path       : str   = "mdn_data.npz",
          auto_ckpt       : str   = "autoencoder_weights.pt",
          use_residual    : bool  = True,
          rnn_ckpt        : str   = "rnn_mdn.pt",
          samples_dir     : str   = "samples/rnn",
          num_workers     : int   = 2,
          resume_training : bool  = False,
          ss_prob         : float = 0.5
          ):

    device = "cpu"
    is_ddp = int(os.environ.get("RANK", -1)) != -1
    if is_ddp:
        assert torch.cuda.is_available(), "DDP is only supported in CUDA mode, but CUDA is unavailable."
        init_process_group(backend="nccl")
        ddp_rank       = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device         = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = (ddp_rank == 0)
        if master_process:
            print(f"[INFO] DDP run: rank={ddp_rank}, local_rank={ddp_local_rank}, world_size={ddp_world_size}")
    else:
        ddp_rank       = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        if torch.cuda.is_available():
            device = "cuda"

    device_type = "cuda" if device.startswith("cuda") else "cpu"

    torch.manual_seed(42 + ddp_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42 + ddp_rank)

    # 1. Initialize AutoEncoder (frozen feature extractor)
    aut = AutoEncoder(use_residual=use_residual).to(device)
    aut.load_weights(auto_ckpt)
    aut.eval()
    for p in aut.parameters():
        p.requires_grad = False

    # 2. Initialize RNN-MDN Model
    import inspect
    rnn_kwargs = {
        "dropout": dropout,
        "num_mixtures": n_mixtures,
        "num_reward_bins": NUM_BINS,
        "z_dim": z_dim,
        "hidden_size": hidden_size
    }
    sig = inspect.signature(RNNMDN.__init__)
    has_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    if "action_dim" in sig.parameters or has_kwargs:
        rnn_kwargs["action_dim"] = action_dim
    if "action_proj_dim" in sig.parameters or has_kwargs:
        rnn_kwargs["action_proj_dim"] = action_proj_dim

    model = RNNMDN(**rnn_kwargs).to(device)

    if resume_training and os.path.exists(rnn_ckpt):
        if master_process:
            print(f"[INFO] Resuming training from {rnn_ckpt}")
        model.load_weights(rnn_ckpt)

    if is_ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    raw_model = get_raw_model(model)

    # 3. Optimizer & Criterion
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    # 4. Datasets and DataLoaders
    dataset = RNNDataset(data_path=data_path, test_count=4, train=True)
    sampler = DistributedSampler(
        dataset=dataset,
        num_replicas=ddp_world_size,
        rank=ddp_rank,
        shuffle=True
    ) if is_ddp else None

    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device_type == "cuda"),
        drop_last=True
    )

    test_dataset = RNNDataset(data_path=data_path, test_count=4, train=False)
    val_batch = test_dataset[0] if len(test_dataset) > 0 else None

    # Create the bin center vector: shape (num_bins,)
    BIN_CENTERS= torch.linspace(MIN_REWARD, MAX_REWARD, NUM_BINS, device=device)
    BIN_WIDTH  = BIN_CENTERS[1] - BIN_CENTERS[0]

    BEST_LOSS = float("inf")
    t_losses = []
    m_losses = []
    d_losses = []
    r_losses = []

    h0 = torch.zeros((1, batch_size, hidden_size),
                     device=device,
                     dtype=torch.float32)
    if master_process:
        print(f"[INFO] Starting training for {epochs} epochs on device: {device}...")

    for epoch in range(epochs):
        if is_ddp and sampler is not None:
            sampler.set_epoch(epoch)

        epoch_total_loss = 0.0
        epoch_mdn_loss   = 0.0
        epoch_done_loss  = 0.0
        epoch_reward_loss= 0.0
        epoch_mu_mean    = 0.0
        epoch_sigma_mean = 0.0
        num_batches      = 0

        pbar = tqdm(
            data_loader,
            desc=f"Epoch {epoch:02d}/{epochs:02d}",
            disable=not master_process,
            unit="batch"
        )

        for (z, acts, nt, rew) in pbar:
            # Transfer batch to GPU (CPU tensors from DataLoader)
            z    = z.to(device, non_blocking=True)
            acts = acts.to(device, non_blocking=True)
            nt   = nt.to(device, non_blocking=True)
            rew  = rew.to(device, non_blocking=True)

            z_input    = z[:, :-1]
            acts_input = acts[:, :-1]
            z_target   = z[:, 1:]
            valid_mask = nt[:, 1:]

            optimizer.zero_grad()

            if ss_prob == 0.0:
                log_pi, pred_mu, pred_sigma, pred_done, pred_rew, _ = model(z_input, acts_input, prev_hidden=None)

                mdn_loss = mdn_loss_function(log_pi, pred_mu, pred_sigma, z_target, valid_mask)

                done_target = (1.0 - nt[:, 1:]).float()
                d_loss_raw  = criterion(pred_done.squeeze(), done_target)
                c           = valid_mask.sum().clamp(min=1.0)
                d_loss      = (valid_mask * d_loss_raw).sum() / c

                r_loss      = masked_two_hot_loss(pred_rew,
                                                  rew[:, 1:],
                                                  valid_mask,
                                                  BIN_CENTERS,
                                                  BIN_WIDTH
                                                  )

                mu_mean = pred_mu.detach().mean()
                sigma_mean = pred_sigma.detach().mean()

            else:
                mdn_loss, d_loss, r_loss, mu_mean, sigma_mean = scheduled_rnn_step_loss(
                    rnnmdn=model,
                    z_seq=z_input,
                    acts_seq=acts_input,
                    nt_seq=nt,
                    rew_seq=rew[:, 1:],
                    h0=h0.clone(),
                    c0=h0.clone(),
                    bin_centers=BIN_CENTERS,
                    bin_width=BIN_WIDTH,
                    bce_criterion=criterion,
                    ss_prob=ss_prob
                )
            total_loss = mdn_loss + d_loss + r_loss
            total_loss.backward()
            if grad_clip > 0:
                norm=nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            optimizer.step()

            # Cross-rank synchronization for logging
            if is_ddp:
                total_loss_log = total_loss.detach()
                mdn_loss_log   = mdn_loss.detach()
                d_loss_log     = d_loss.detach()
                r_loss_log     = r_loss.detach()
                dist.all_reduce(total_loss_log, op=dist.ReduceOp.AVG)
                dist.all_reduce(mdn_loss_log, op=dist.ReduceOp.AVG)
                dist.all_reduce(d_loss_log, op=dist.ReduceOp.AVG)
                dist.all_reduce(r_loss_log, op=dist.ReduceOp.AVG)
            else:
                total_loss_log = total_loss.detach()
                mdn_loss_log   = mdn_loss.detach()
                d_loss_log     = d_loss.detach()
                r_loss_log     = r_loss.detach()

            loss_val  = total_loss_log.item()
            mdn_val   = mdn_loss_log.item()
            d_val     = d_loss_log.item()
            r_val     = r_loss_log.item()
            mu_val    = mu_mean.item()
            sigma_val = sigma_mean.item()

            epoch_total_loss += loss_val
            epoch_mdn_loss   += mdn_val
            epoch_done_loss  += d_val
            epoch_reward_loss+= r_val
            epoch_mu_mean    += mu_val
            epoch_sigma_mean += sigma_val
            num_batches      += 1

            if master_process:
                t_losses.append(loss_val)
                m_losses.append(mdn_val)
                d_losses.append(d_val)
                r_losses.append(r_val)

                pbar.set_postfix({
                    "tot"   : f"{loss_val:.2f}",
                    "mdn"   : f"{mdn_val:.2f}",
                    "done"  : f"{d_val:.3f}",
                    "reward": f"{r_val:.3f}",
                    "mu"    : f"{mu_val:.2f}",
                    "σ"     : f"{sigma_val:.2f}"
                })

        if master_process and num_batches > 0:
            avg_tot   = epoch_total_loss / num_batches
            avg_mdn   = epoch_mdn_loss / num_batches
            avg_don   = epoch_done_loss / num_batches
            avg_rew   = epoch_reward_loss / num_batches
            avg_mu    = epoch_mu_mean / num_batches
            avg_sigma = epoch_sigma_mean / num_batches

            if avg_tot < BEST_LOSS:
                print(f"\n[INFO] Epoch {epoch:02d}: New best epoch average loss: {BEST_LOSS:.4f} -> {avg_tot:.4f}. Saving checkpoint to {rnn_ckpt}")
                BEST_LOSS = avg_tot
                raw_model.save_weights(rnn_ckpt)

            print(f"[Epoch {epoch:02d} Summary] Average Total: {avg_tot:.4f} | MDN: {avg_mdn:.4f} | Done: {avg_don:.4f} | Reward: {avg_rew:.4f} | Mean μ: {avg_mu:.4f} | Mean σ: {avg_sigma:.4f} | Best: {BEST_LOSS:.4f}")

            # Validation prediction & reconstruction visualization
            if val_batch is not None:
                raw_model.eval()
                with torch.no_grad():
                    lats, actions, not_dones, rewards = val_batch
                    lats     = lats.unsqueeze(0).to(device)       # (1, L, 32)
                    actions = actions.unsqueeze(0).to(device)   # (1, L, 4)

                    z_next, _ = sample_next_latent(
                        raw_model,
                        lats[:, :-1],
                        actions[:, :-1],
                        h=None,
                        tau=tau
                    )

                    # Reconstruct predicted next frames via VAE decoder
                    obs_next = aut.decoder(z_next.reshape(-1, z_dim)).squeeze()  # (L-1, 3, 64, 64)
                    L, C, H, W = obs_next.shape
                    obs      = aut.decoder(lats)
                    # Compare ground truth next frames vs MDN predicted next frames
                    n_pairs = min(32, L - 1)
                    comparison = torch.empty((n_pairs * 2, C, H, W), dtype=obs_next.dtype, device=device)
                    comparison[0::2] = obs[1 : 1 + n_pairs]
                    comparison[1::2] = obs_next[:n_pairs]

                    os.makedirs(samples_dir, exist_ok=True)
                    grid = make_grid(comparison, nrow=8, padding=2)
                    pred_path = os.path.join(samples_dir, f"epoch_{epoch:03d}_prediction.png")
                    save_image(grid, pred_path)

                raw_model.train()

    if is_ddp:
        destroy_process_group()

    # Save training curves plot at the end of training
    if master_process and len(t_losses) > 0:
        os.makedirs(samples_dir, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(t_losses, label="Total Loss", alpha=0.8)
        plt.plot(m_losses, label="MDN NLL Loss", alpha=0.8)
        plt.plot(d_losses, label="Done BCE Loss", alpha=0.8)
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("MDN-RNN Training Loss Curves")
        plt.legend()
        plt.grid(True)
        plot_path = os.path.join(samples_dir, "loss_curves.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[INFO] Training complete. Loss curve saved to {plot_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train World Models MDN-RNN")
    ap.add_argument("--batch-size",
                    type=int,
                    default=64,
                    help="Mini-batch size. Default: 64")
    ap.add_argument("--epochs",
                    type=int,
                    default=10,
                    help="Number of epochs to train. Default: 10")
    ap.add_argument("--lr",
                    type=float,
                    default=3e-4,
                    help="Learning rate. Default: 3e-4")
    ap.add_argument("--data-path",
                    type=str,
                    default="mdn_data.npz",
                    help="Path to training data npz file")
    ap.add_argument("--auto-ckpt",
                    type=str,
                    default="autoencoder_weights.pt",
                    help="Path to trained AutoEncoder checkpoint")
    ap.add_argument("--use-residual",
                    action="store_true",
                    default=True,
                    help="Use residual connections in AutoEncoder (default: True)")
    ap.add_argument("--no-residual",
                    dest="use_residual",
                    action="store_false",
                    help="Disable residual connections in AutoEncoder")
    ap.add_argument("--hidden-size",
                    type=int,
                    default=256,
                    help="LSTM hidden state dimension. Default: 256")
    ap.add_argument("--n-mixtures",
                    type=int,
                    default=5,
                    help="Number of Gaussian mixtures. Default: 5")
    ap.add_argument("--dropout",
                    type=float,
                    default=0.0,
                    help="LSTM dropout probability. Default: 0.0")
    ap.add_argument("--z-dim",
                    type=int,
                    default=32,
                    help="Latent vector dimension. Default: 32")
    ap.add_argument("--action-dim",
                    type=int,
                    default=4,
                    help="Action vector dimension. Default: 4")
    ap.add_argument("--action-proj-dim",
                    type=int,
                    default=32,
                    help="Action linear projection dimension. Default: 32")
    ap.add_argument("--weight-decay",
                    type=float,
                    default=1e-5,
                    help="Adam weight decay. Default: 1e-5")
    ap.add_argument("--grad-clip",
                    type=float,
                    default=1.0,
                    help="Max gradient norm for clipping. Default: 1.0")
    ap.add_argument("--tau",
                    type=float,
                    default=1.15,
                    help="Sampling temperature for validation rollouts. Default: 1.15")
    ap.add_argument("--ss-prob",
                    type=float,
                    default=0.5,
                    help="1.0 - prob of applying teacher-forcing when training the RNN")
    ap.add_argument("--num-workers",
                    type=int,
                    default=2,
                    help="Number of DataLoader workers. Default: 2")
    ap.add_argument("--samples-dir",
                    type=str,
                    default="samples/rnn",
                    help="Directory to save image samples and loss plots. Default: samples/rnn")
    ap.add_argument("--rnn-ckpt",
                    type=str,
                    default="rnn_mdn.pt",
                    help="Path/filename to save best model checkpoint. Default: rnn_mdn.pt")
    ap.add_argument("--resume-training",
                    action="store_true",
                    default=False,
                    help="Resume training from previous checkpoint if available")

    args = ap.parse_args()
    train(lr              = args.lr,
          batch_size      = args.batch_size,
          epochs          = args.epochs,
          dropout         = args.dropout,
          n_mixtures      = args.n_mixtures,
          z_dim           = args.z_dim,
          action_dim      = args.action_dim,
          action_proj_dim = args.action_proj_dim,
          hidden_size     = args.hidden_size,
          weight_decay    = args.weight_decay,
          grad_clip       = args.grad_clip,
          tau             = args.tau,
          data_path       = args.data_path,
          auto_ckpt       = args.auto_ckpt,
          use_residual    = args.use_residual,
          rnn_ckpt        = args.rnn_ckpt,
          samples_dir     = args.samples_dir,
          num_workers     = args.num_workers,
          resume_training = args.resume_training,
          ss_prob         = args.ss_prob
          )
