import os
import torch
import numpy as np
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from typing import Tuple
from vae import AutoEncoder
from torch.nn import L1Loss
from torch.optim import Adam
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2 as Compose

loss_fn = L1Loss(reduction="mean")
device = "cpu"
BATCH_SIZE = 64
EPOCHS = 1
if torch.cuda.is_available():
    device = "cuda"

model = AutoEncoder(use_residual=True)
model.to(device)
optimizer = Adam(lr=1e-4,
                 params=model.parameters(),
                 weight_decay=1e-5
                 )

def save_model(autoencoder: AutoEncoder,
               optimizer: Adam
               ) -> None:
    data = {
        "encoder_state_dict": autoencoder.encoder.state_dict(),
        "decoder_state_dict": autoencoder.decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }

    torch.save(data, "model_state_dict.pth")

def load_model(model,
               optimizer,
               state_dict_path: str) -> Tuple[AutoEncoder, Adam]:
    sd = torch.load(state_dict_path)
    model.encoder.load_state_dict(sd["encoder_state_dict"])
    model.decoder.load_state_dict(sd["decoder_state_dict"])
    optimizer.load_state_dict(sd['optimizer_state_dict'])

    return model, optimizer

@torch.no_grad()
def log_vae_visualizations(model: AutoEncoder,
                           val_batch: torch.Tensor,
                           epoch_step: int,
                           save_dir: str = "samples",
                           device: str | torch.device
                           ) -> None:
    """
    Saves a comparison of original vs reconstructed images and novel generated samples.
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    # Ground Truth vs Reconstruction
    # Take up to the first 8 images from the batch
    x = val_batch[:8].to(device)
    x_hat, mu, _ = model(x)

    # Interleave original and reconstructed images side-by-side
    #[orig_1, recon_1, orig_2, recon_2, ...]
    comparison = torch.empty((x.size(0) * 2, x.size(1), x.size(2), x.size(3)),
                             dtype=x.dtype,
                             device=device
                             )
    comparison[0::2] = x
    comparison[1::2] = x_hat

    # 2 rows of pairs
    recon_grid = make_grid(comparison,
                           nrow=4,
                           padding=2)
    save_image(recon_grid,
               os.path.join(save_dir,
                            f"Step_{epoch_step:03d}_reconstruction.png"),
               )

    # Random Generative Sampling from Prior N(0, 1)
    z_random = torch.randn_like(mu, device=device)
    samples  = model.decoder(z_random)

    gen_grid = make_grid(samples,
                         nrow=4,
                         padding=2
                         )
    save_image(gen_grid,
               os.path.join(save_dir,
                            f"step_{epoch_step:03d}_generated.png")
               )
    model.train()


class CarRacingDataset(Dataset):
    def __init__(self,
                 data_path: str,
                 device: str = "cpu"
                 ):

        assert os.path.exists(data_path), f"Provided image path {data_path} does not exists!"
        assert os.path.isfile(data_path), f"{data_path} must be a file!"

        data = np.load(data_path)
        self.image_frames = data['obs']
        #self.actions      = data['actions']

        self.transforms = transforms = Compose.Compose([
                                        Compose.ToDtype(torch.float32, scale=True),
                                        Compose.Resize((64, 64))
                                        ])

        self.device = device

    def __len__(self):
        return len(self.image_frames)

    def __getitem__(self, idx):
        obs = torch.IntTensor(self.image_frames[idx])
        obs = obs.transpose(2, 0)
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
                        kl_weight: float = 1e-3
                        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor | torch.Tensor]:
    """
    Computes total VAE loss.
    loss = Reconstruction Loss + kl_weight * KL Loss.
    """
    recon_loss = loss_fn(x, x_recon)

    # Closed-from KL Divergence across spatial latent dimensions (C, H, W)
    # Sum over latent dimensions [1, 2, 3] then average over the batch
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(),
                               dim=[1, 2, 3])
    kl_loss = torch.mean(kl_loss)

    total_loss = recon_loss + kl_weight * kl_loss
    return total_loss, recon_loss, kl_loss

dataset = CarRacingDataset(device=device,
                  data_path="data.npz"
                           )
data_loader = DataLoader(
    dataset=dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Starting training run...")
BEST_LOSS = float("inf")
for epoch in range(EPOCHS):
    total_epoch_loss = 0.0
    kl_epoch_loss    = 0.0
    recon_epoch_loss = 0.0
    i = 0

    for x in tqdm(data_loader):
        i += 1
        if i >= 200: # (200 * 64 = 12800)
            break
        optimizer.zero_grad()
        x_hat, mu, sigma = model(x)
        total_loss, recon_loss, kl_loss = compute_vae_loss_fn(x=x,
                                                              x_recon=x_hat,
                                                              mu=mu,
                                                              logvar=sigma
                                                              )
        total_loss.backward()
        optimizer.step()

        total_epoch_loss += 1.0 / len(data_loader) * total_loss
        kl_epoch_loss    += 1.0 / len(data_loader) * kl_loss
        recon_epoch_loss += 1.0 / len(data_loader) * recon_loss

        if i % 20 == 0:
            log_vae_visualizations(model,
                               x,
                               i,
                               save_dir="samples",
                               device=device)

        print(f"Total Loss: {total_loss:.4f} KL Loss: {kl_loss:.4f} Reconstruction Loss: {recon_loss:.4f}",
              flush=True, sep="")

    print(f"Epoch: {epoch}\nTotal Loss: {total_epoch_loss:.4f} Total KL Loss: {kl_epoch_loss:.4f} Total Reconstruction loss: {recon_epoch_loss:.4f}")
    if total_epoch_loss < BEST_LOSS:
        print(f"New best loss: {BEST_LOSS} -> {total_epoch_loss:.4f}")
        BEST_LOSS = total_epoch_loss
        save_model(model, optimizer)

