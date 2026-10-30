import os
import torch
import numpy as np
from tqdm import tqdm
from typing import Tuple
from vae import AutoEncoder
from torch.optim import Adam
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2 as Compose
from torchvision.utils import make_grid, save_image

from torch.distributed import init_process_group, destroy_process_group
from torch.utils.data import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch import distributed as dist

def save_model(autoencoder: AutoEncoder,
               optimizer: Adam
               ) -> None:
    data = {
        "encoder_state_dict": autoencoder.encoder.state_dict(),
        "decoder_state_dict": autoencoder.decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }

    torch.save(data, "autoencoder_weights.pt")

def load_model(model,
               optimizer,
               state_dict_path: str) -> Tuple[AutoEncoder, Adam]:
    sd = torch.load(state_dict_path, map_location="cpu",
                    weights_only=True)
    model.encoder.load_state_dict(sd["encoder_state_dict"])
    model.decoder.load_state_dict(sd["decoder_state_dict"])
    optimizer.load_state_dict(sd['optimizer_state_dict'])

    return model, optimizer

@torch.no_grad()
def log_vae_visualizations(model: AutoEncoder,
                           val_batch: torch.Tensor,
                           epoch: int,
                           epoch_step: int,
                           save_dir: str = "samples",
                           device: str | torch.device = "cpu"
                           ) -> None:
    """
    Saves a comparison of original vs reconstructed images and novel generated samples.
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    # Ground Truth vs Reconstruction
    # Take up to the first 8 images from the batch
    x = val_batch.to(device)[:64]
    B, C, H, W = x.shape
    x_hat, mu, _ = model(x)

    # Interleave original and reconstructed images side-by-side
    #[orig_1, recon_1, orig_2, recon_2, ...]
    comparison = torch.empty((x.size(0) * 2, C, H, W),
                             dtype=x.dtype,
                             device=device
                             )
    comparison[0::2] = x
    comparison[1::2] = x_hat

    # 2 rows of pairs
    recon_grid = make_grid(comparison,
                           nrow=8,
                           padding=2)
    save_image(recon_grid,
               os.path.join(save_dir,
    f"epoch_{epoch}_step_{epoch_step:03d}_reconstruction.png"),
               )

    # Random Generative Sampling from Prior N(0, 1)
    z_random = torch.randn_like(mu, device=device)
    samples  = model.decoder(z_random)

    gen_grid = make_grid(samples,
                         nrow=8,
                         padding=2
                         )
    save_image(gen_grid,
               os.path.join(save_dir,
                            f"epoch_{epoch}_step_{epoch_step:03d}_generated.png")
               )
    model.train()


class CarRacingDataset(Dataset):
    def __init__(self,
                 data_path      : str,
                 device         : str = "cpu"
                 ):

        assert os.path.exists(data_path), f"Provided image path {data_path} does not exists!"
        assert os.path.isfile(data_path), f"{data_path} must be a file!"

        data              = np.load(data_path)
        self.image_frames = data['obs']
        #self.actions      = torch.from_numpy(data['actions'])

        self.transforms   = Compose.Compose([Compose.ToDtype(torch.float32),
                                             Compose.Lambda(lambda x: x / 255.0 ),
                                             Compose.Resize((64, 64))
                                             ])

        self.device = device

    def __len__(self):
        return len(self.image_frames)

    def __getitem__(self, idx):
        obs = torch.IntTensor(self.image_frames[idx][:84]) # (84, 96, 3)
        obs = obs.permute(2, 0, 1)
        #action = self.actions[idx]

        # MOve the obs to the GPU first then transform. This should half the moving time from CPU to GPU
        obs = obs.to(device=self.device)
        #action = action.to(device=self.device, dtype=torch.float32)
        obs = self.transforms(obs)

        # For training the VAE, we do not need to use the above actions data
        return obs

def compute_vae_loss_fn(x: torch.Tensor,
                        x_recon: torch.Tensor,
                        mu: torch.Tensor,
                        logvar: torch.Tensor, # Also called sigma
                        kl_weight: float = 1.0,
                        kl_tolerance: float = 0.5
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | torch.Tensor]:
    """
    Computes total VAE loss.
    loss = Reconstruction Loss + kl_weight * KL Loss.
    """
    recon_loss = F.mse_loss(x_recon, x, reduction="none").sum(dim=[1, 2, 3]).mean()

    # Closed-from KL Divergence across spatial latent dimensions (C, H, W)
    # Sum over latent dimensions [1, 2, 3] then average over the batch
    # mu.shape = (B, 32)
    kl_loss_raw = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(),
                               dim=-1)
    kl_loss_clamped = kl_loss_raw.clamp(min=kl_tolerance * mu.size(1)).mean()

    total_loss = recon_loss + kl_weight * kl_loss_clamped
    return total_loss, recon_loss, kl_loss_raw.mean()

def train(lr              : float=3e-4,
          epochs          : int  = 1,
          batch_size      : int  = 64,
          resume_training : bool = False,
          use_residual    : bool = True,
          weight_decay    : float=1e-5,
          data_path       : str  = "data.npz"
          ):
    device = "cpu"
    BATCH_SIZE = batch_size
    EPOCHS = epochs

    is_ddp = int(os.environ.get("RANK", -1)) != -1
    if is_ddp:
        assert torch.cuda.is_available(), "DDP is only supported in cuda mode. cuda not available"

        init_process_group(backend="nccl") # nvidia cuda communications library
        ddp_rank       = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device         = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0

        if master_process:
            print(f"[INFO]: DDP run: ddp_rank: {ddp_rank} ddp_local_rank: {ddp_local_rank} World Size: {ddp_world_size}")
    else:
        # Running on 1 GPU
        ddp_rank       = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True

        if torch.cuda.is_available():
            device     = 'cuda'

    device_type = 'cuda' if device.startswith('cuda') else 'cpu'

    torch.manual_seed(42)
    torch.cuda.manual_seed(42) # ignored if we do not have a cuda GPU

    model = AutoEncoder(use_residual=use_residual).to(device=device)
    if is_ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    model = torch.compile(model)
    def get_raw_model(model):                                                                                                       
        # 1. Unwrap torch.compile if present                                                                                        
        if hasattr(model, "_orig_mod"):                                                                                             
            model = model._orig_mod                                                                                                 
        # 2. Unwrap DDP if present                                                                                                  
        if hasattr(model, "module"):                                                                                                
            model = model.module                                                                                                    
        return model                                                                                                                

    raw_model = get_raw_model(model)
    optimizer = Adam(lr=lr,
                     params=model.parameters(),
                     weight_decay=weight_decay
                     )

    dataset = CarRacingDataset(device=device,
                      data_path=data_path
                               )
    sampler = DistributedSampler(dataset=dataset,
                                 num_replicas=ddp_world_size,rank=ddp_rank,
                                 shuffle=True
                                 ) if is_ddp else None
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=(sampler is None),
        sampler=sampler
    )

    print("Starting training run...")
    BEST_LOSS = float("inf")
    i = 0

# grab a fixed batch of data for validation before training starts
    val_batch = next(iter(data_loader))
    if resume_training:
        model, optimizer = load_model(raw_model,
                                           optimizer,
                                           "model_state_dict.pt"
                                       )

    kl_weight = 1.0
    rec_loss = []
    kl_losses= []
    t_losses = []
    for epoch in range(EPOCHS):
        if is_ddp and sampler is not None:
            sampler.set_epoch(epoch)

        for x in tqdm(data_loader):
            #if i > 100:
            #    kl_weight = min(1e-3, i / 500 * 1e-3)
            optimizer.zero_grad()
            x_hat, mu, sigma = model(x)
            total_loss, recon_loss, kl_loss = compute_vae_loss_fn(x=x,                                             x_recon=x_hat,                                    mu=mu,                                           logvar=sigma,                                    kl_weight=kl_weight                              )

            total_loss.backward()
            optimizer.step()


            if is_ddp:
                loss_to_log = total_loss.detach()
                recon_loss_log = recon_loss.detach()
                kl_loss_log = kl_loss.detach()
                dist.all_reduce(loss_to_log, op=dist.ReduceOp.AVG)
                dist.all_reduce(recon_loss_log, op=dist.ReduceOp.AVG)
                dist.all_reduce(kl_loss_log, op=dist.ReduceOp.AVG)
            else:
                loss_to_log = total_loss.detach()
                recon_loss_log=recon_loss.detach()
                kl_loss_log = kl_loss.detach()

            rec_loss.append(recon_loss_log.cpu())
            kl_losses.append(kl_loss_log.cpu())
            t_losses.append(loss_to_log.cpu())
            if master_process:
                if i % 20 == 0:
                    log_vae_visualizations(raw_model,
                                       val_batch,
                                           epoch,
                                       i,
                                       save_dir="samples",
                                       device=device)
                    if loss_to_log < BEST_LOSS:
                        print(f"New best loss: {BEST_LOSS} -> {total_loss:.4f}")
                        BEST_LOSS = loss_to_log
                        save_model(raw_model, optimizer)

                print(f"Total Loss: {loss_to_log:.4f} KL Loss: {kl_loss:.4f} Reconstruction Loss: {recon_loss:.4f} Mu mean: {mu.mean().item():.4f} Std mean: {torch.exp(0.5 * sigma.mean()).item():.4f}",
                      flush=True, sep="")
                i += 1
                break
        break


    if is_ddp:
        destroy_process_group()

    from matplotlib import pyplot as plt
    t_losses = torch.tensor(t_losses).tolist()
    kl_losses= torch.tensor(kl_losses).tolist()
    rec_loss = torch.tensor(rec_loss).tolist()
    plt.plot(range(len(t_losses)), t_losses, label="Total losses")
    plt.plot(range(len(kl_losses)), kl_losses, label="kl_losses")
    plt.plot(range(len(rec_loss)), rec_loss, label="Reconstruction loss")
    plt.legend()
    plt.savefig("losses")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr",
                    type=float,
                    default=3e-4,
                    help="Learning rate. Defaut: 3e-4"
                    )
    ap.add_argument("--epochs",
                    type=int,
                    default=1,
                    help="How many epochs to train the model on. Defaut: 1"
                    )
    ap.add_argument("--batch-size",
                    type=int,
                    default=64,
                    help="Mini-batch size. Defaut: 64"
                    )
    ap.add_argument("--resume-training",
                    action="store_true",
                    help="Whether to resume training from previous checkpoint. Defaut: False"
                    )
    ap.add_argument("--use-residual",
                    action="store_true",
                    help="Whether to use residual connections in the AutoEncoder. Defaut: False"
                    )
    ap.add_argument("--weight-decay",
                    type=float,
                    default=1e-5,
                    help="Weight decay"
                    )
    ap.add_argument("--data-path",
                    type=str,
                    default="data.npz",
                    help="The file path to the training data")

    args = ap.parse_args()
    train(lr              = args.lr,
          epochs          = args.epochs,
          batch_size      = args.batch_size,
          resume_training = args.resume_training,
          use_residual    = args.use_residual,
          weight_decay    = args.weight_decay,
          data_path       = args.data_path
          )
    #torchrun --standalone --nproc_per_node=8 train_vae.py
