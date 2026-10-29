import os
import torch
import numpy as np
from torch import nn
from tqdm import tqdm
from rnn import RNNMDM
from vae import AutoEncoder
from typing import Sequence
from torch.optim import Adam
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as Compose
from torchvision.utils import save_image, make_grid

class RNNDataset(Dataset):
    def __init__(self,
                 data_path : str = "mdn_data.npz",
                 device    : str = "cpu",
                 test_count: int = 4,
                 train     : bool = True
                 ) -> None:
        super().__init__()
        assert os.path.exists(data_path), f"Provided data path does not exists! {data_path}"
        assert os.path.isfile(data_path), f"{data_path} is not a file!"

        data = np.load(data_path)
        
        # The last test_count batches whill be used for validation
        if train:
            self.image_frames = torch.from_numpy(data['obs'][:-test_count]) # shape is (1250ish, 80, 96, 96, 3)
            self.image_frames = self.image_frames.permute(0, 1, 4, 2, 3)
            self.actions      = torch.from_numpy(data['actions'][:-test_count])
            self.not_dones    = torch.from_numpy(data['not_dones'][:-test_count])
            self.rewards      = torch.from_numpy(data['rewards'][:-test_count])
        else:
            self.image_frames = torch.from_numpy(data['obs'][-test_count:]) # shape is (1250ish, 80, 96, 96, 3)
            self.image_frames = self.image_frames.permute(0, 1, 4, 2, 3)
            self.actions      = torch.from_numpy(data['actions'][-test_count:])
            self.not_dones    = torch.from_numpy(data['not_dones'][-test_count:])
            self.rewards      = torch.from_numpy(data['rewards'][-test_count:])


        assert len(self.actions) == len(self.image_frames), f"Actions and image frames have different lengths! {len(self.actions)} vs {len(self.image_frames)}"
        assert len(self.actions) == len(self.not_dones), "Actions and not_dones tensors have different lengths"

        self.transforms = Compose.Compose([
            Compose.ToDtype(torch.float32),
            Compose.Lambda(lambda x: x / 255.0),
            Compose.Resize((64, 64))
        ])

        self.device = device

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, idx) -> Sequence[torch.Tensor]:
        obs       = self.image_frames[idx][:, :, :84] # (80, 3, 96, 96)
        actions   = self.actions[idx]    # (80, 4)
        not_dones = self.not_dones[idx]    # (80, 1)
        rewards   = self.rewards[idx]      # (80, 1)

        obs       = obs.to(self.device)
        obs       = self.transforms(obs)    # (80, 3, 64, 64)

        return obs, actions.to(self.device), not_dones.to(self.device), rewards.to(self.device)
        
def mdn_loss_function(log_pi : torch.Tensor,
                      mu     : torch.Tensor,
                      sigma  : torch.Tensor,
                      z_next : torch.Tensor,
                      mask   : torch.Tensor
                      ) ->     torch.Tensor:
    # L_mdn = -log(Sum_K (exp(log pi_k + log N(next_latent; mu_k, sigma_k))))
    # mu and sigma shape: (B, L, K, 32) where L = 79, K = 5
    #z_next: (B, L, 32) expand to (B, L, 1, 32) to broadcast with (B, L, K, 32) from mu and sigma
    log_normal = -0.5 * (
        torch.sum(((z_next.unsqueeze(2) - mu) / sigma) ** 2, dim=-1) + 2.0 * torch.sum(torch.log(sigma), dim=-1) + mu.size(-1) * 1.837877 # log(2*pi)
        ) # shape: (B, L, K), summed along last dimension

    # Combine with the mixture weights using logsumexp: log(sum(pi * N))
    log_prob = torch.logsumexp(log_pi + log_normal, dim=-1) # shape: (B, L)

    # Not all L might contain useful data. Use mask to zero them out
    mask          = mask.squeeze(-1)
    log_prob      = mask * log_prob # torch.BoolTensor(B, L) * (B, L) = (B, L)
    correct_count = mask.sum()
    loss          =  log_prob.sum() / correct_count # shape: (B)

    return -loss


@torch.no_grad()
def sample_next_latent(model: RNNMDM,
                       z    : torch.Tensor,
                       acts : torch.Tensor,
                       h    : torch.Tensor | None,
                       tau  : float = 1.0
                       ) -> Sequence[torch.Tensor]:
    """
    Args:
        model: Recurrent Mixture Density Model. Pretrained
        z    : Latent state from the encoder
        acts : Environment actions taken in state rep by z
        h    : LSTM hidden state at step t, current time.
        tau  : temperature float (e.g. 1.0 = standard, 1.15 World Models default)
    Returns:
        z_next: sampled latent of shape (B, 32)
        done  : boolean tensor of shape (B, 1) indicating if the sampled state is terminal or not.
    """
    rnn_out, hiddens = model.rnn(z, acts, h)
    out = model.mdm.fc(rnn_out)
    # out.shape = (B, L, z_dim)
    B, L, _   = out.shape
    z_dim     = z.size(-1)
    K         = model.mdm.num_mixtures

    # Take out the K features and compute their probability
    pi_logits = out[..., :K]
    pi    = F.softmax(pi_logits / tau, dim=-1) # log softmax for numerical stability

    # mu logits are the following K * z_dim
    mu_logits = out[..., K : K + K * z_dim]
    mu        = mu_logits.view(B, L, K, z_dim)

    # log sigma logits are the following K * z_dim
    log_sigma = out[..., K + K * z_dim : K + K * 2 * z_dim].view(B, L, K, z_dim)
    sigma     = torch.exp(log_sigma) * (tau ** 0.5)

    # done logit is the last one
    done = out[..., -1:] # -1 keeps the dimensions [B, L, 1]

    # Sample which mixture component k to use for each item in the batch.
    # Categorical sampling: Shape (B, 1)
    B, L, K = pi.shape
    k = torch.multinomial(pi.view(-1, K) if pi.dim() == 3 else pi, num_samples=1).view(B, L, 1)

    # Gather the selected mu and sigma
    # (B, 1, 32)
    k_expanded = k.unsqueeze(-1).expand(-1, -1, mu.size(-1))
    mu_k       = torch.gather(mu.squeeze(), dim=1, index=k_expanded).squeeze(1) # Remove L dim from mu and gather along K
    sigma_k    = torch.gather(sigma.squeeze(), dim=1,  index=k_expanded).squeeze(1)

    # Sample z_{t+1} from N(mu_k, sigma_k**2)
    epsilon    = torch.randn_like(mu_k)
    z_next     = mu_k + epsilon * sigma_k

    # Predict done
    done        = torch.sigmoid(done) > 0.5

    return z_next, done


def train(lr        : float = 2e-4,
          batch_size: int = 64,
          epochs    : int = 10,
          dropout   : float=0.0,
          n_mixtures: int = 5,
          data_path : str = "mdn_data.npz",
          auto_ckpt : str = "model_state_dict.pt"
          ):

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    model = RNNMDM(dropout=dropout,
                   num_mixtures=n_mixtures)
    aut   = AutoEncoder()
    aut.load_weights(auto_ckpt)

    dataset = RNNDataset(data_path=data_path,
                      device=device
                      )

    data_loader = DataLoader(dataset=dataset,
                             shuffle=True,
                             batch_size=batch_size,
                             num_workers=os.cpu_count(),
                             pin_memory=True
                             )
    test_dataset = RNNDataset(
        data_path=data_path,
        device=device,
        train=False
    )


    optimizer = Adam(lr=lr,
                 params=model.parameters(),
                 weight_decay=1e-5
                 )
    criterion = nn.BCEWithLogitsLoss(reduction='none') # for training done logits

    val_batch = test_dataset[0]

    BEST_LOSS = float("inf")
    sigma_mean = []
    mu_mean    = []
    mdn_loss   = []
    done_loss  = []

    for epoch in range(epochs):
        epoch_mdn_loss   = 0.0
        epoch_done_loss  = 0.0
        mu_epoch_mean    = 0.0
        sigma_epoch_mean = 0.0
        total_epoch_loss = 0.0

        total_loss, loss = 0.0, 0.0
        d_loss           = 0.0
        mu_mean_, sigma_mean_, mdn_loss_ = 0.0, 0.0, 0.0

        with tqdm(total=len(data_loader),
                  desc=f"Training: Total loss: {loss:.4f} MDM loss: {mdn_loss_:.4f} Mu: {mu_mean_:.4f} Sigma: {sigma_mean_:.4f} Done BCE: {d_loss:.4f}",
                  unit="step") as pbar:
            for (x, acts, nt, _) in data_loader:
                # first, pass x through the encoder to get latent rep
                with torch.no_grad():
                    B, L, C, H, W = x.shape
                    mu, logvar = aut.encoder(x.view(-1, C, H, W))
                    z = aut.reparameterize(mu, logvar)
                    z = z.view(B, L, -1) # (B, L, 32)

                # x shape: (B, L, 3, 64, 64), L = 80
                # z shape: (B, L, 32)

                # generate x and y from z for training. y is z_next
                x = z[:, :-1] # Shape: (B, L - 1, 32), left-shifted
                y = z[:, 1:] # Shape: (B, L - 1, 32), right-shifted
                valid_mask     = nt[:, :-1]

                optimizer.zero_grad()
                # pass z through the rnn_mdn model
                log_pi, mu, sigma, done, _ = model(x, acts[:, :-1], prev_hidden=None)

                mdn_loss_ = mdn_loss_function(log_pi,
                                             mu,
                                             sigma,
                                             y, # z_next
                                              nt
                                             )

                done_target = 1.0 - nt[:, 1:]
                d_loss      = criterion(done, torch.abs(nt.float() - 1.0)) # shape: (B, L)
                d_loss      = (valid_mask * d_loss).sum() # shape: (B)
                count       = valid_mask.sum() # shape: (B)
                d_loss      = d_loss / count.clamp(min=1.0)

                #print(mdn_loss_, d_loss)
                loss = mdn_loss_ + d_loss
                loss.backward()
                optimizer.step()
                pbar.update(1)

                loss = loss.item()
                mu_mean_   = mu.mean().item()
                sigma_mean_= sigma.mean().item()

                mdn_loss.append(mdn_loss_.item())
                mu_mean.append(mu_mean_)
                sigma_mean.append(sigma_mean_)
                done_loss.append(d_loss)

                epoch_done_loss += d_loss
                mu_epoch_mean   += mu_mean_
                sigma_epoch_mean+= sigma_mean_
                total_epoch_loss+= loss
                epoch_mdn_loss  += mdn_loss_.item()

                print(f"Training: Total loss: {loss:.4f} MDM loss: {mdn_loss_:.4f} Mu: {mu_mean_:.4f} Sigma: {sigma_mean_:.4f} Done BCE: {d_loss:.4f}")
                if loss < BEST_LOSS:
                    print(f"New best loss: {BEST_LOSS} -> {loss}")
                    BEST_LOSS = loss
                    model.save_weights()

        print(f"{epoch}: Total loss: {total_loss:.4f} Mu mean: {mu_epoch_mean:.4f} Sigma mean: {sigma_epoch_mean:.4f} Done BCE loss: {epoch_done_loss:.4f}")

        # After every epoch, see how good the model is at predicting the next state
        with torch.no_grad():
            #model.load_weights()
            model.rnn.eval() # shut down dropout if enabled

            obs, actions, not_dones, rewards = val_batch # (L, 3, 64, 64) for images
            obs     = obs.unsqueeze(0)
            actions = actions.unsqueeze(0)

            B, L, C, H, W = obs.shape
            mu, logvar    = aut.encoder(obs.contiguous().view(-1, C, H, W))
            z             = aut.reparameterize(mu, logvar)
            z             = z.view(B, L, -1)

            log_pi, mu, sigma, done, _ = model(z, actions)

            z_next, done = sample_next_latent(model,
                                              z,
                                              actions,
                                              h=None,
                                              tau=1.15
                                              )

            # upsample reproduced z_next
            obs_next = aut.decoder(z_next.unsqueeze(0))
            obs_next = obs_next.view(B, L, C, H, W).squeeze()

            # plotting. obs_next shape: (B = 1, L=80, 3, 64, 64)
            os.makedirs("samples", exist_ok=True)

            comparison = torch.empty((64, 3, 64, 64),
                                     dtype=obs_next.dtype,
                                     device=device
                                     )
            comparison[0::2] = obs.squeeze()[:32]
            comparison[1::2] = obs_next[:32]

            grid = make_grid(comparison,
                             nrow=8,
                             padding=2)
            save_image(grid,
                       os.path.join("samples", f"epoch_{epoch}_prediction.png")
                       )

        
        model.rnn.train()


if __name__ == "__main__":
    train(batch_size=16)
