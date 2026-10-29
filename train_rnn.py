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
        obs       = self.image_frames[idx] # (80, 3, 96, 96)
        actions   = self.not_dones[idx]    # (80, 4)
        not_dones = self.not_dones[idx]    # (80, 1)
        rewards   = self.rewards[idx]      # (80, 1)

        obs       = obs.to(self.device)
        obs       = self.transforms(obs)    # (80, 3, 64, 64)
        next_obs  = obs[1:]                 # (79, 3, 64, 64)
        curr_obs  = obs[:-1]                # (79, 3, 64, 64)

        return curr_obs, next_obs, actions.to(self.device), not_dones.to(self.device), rewards.to(self.device)
        
def mdn_loss_function(log_pi : torch.Tensor,
                      mu     : torch.Tensor,
                      sigma  : torch.Tensor,
                      z_next : torch.Tensor
                      ) ->     torch.Tensor:
    # L_mdn = -log(Sum_K (exp(log pi_k + log N(next_latent; mu_k, sigma_k))))
    # mu and sigma shape: (B, L, K, 32) where L = 79, K = 5
    #z_next: (B, L, 32) expand to (B, L, 1, 32) to broadcast with (B, L, K, 32) from mu and sigma
    log_normal = -0.5 * (
        torch.sum(((z_next - mu) / sigma) ** 2, dim=-1) + 2.0 * torch.sum(torch.log(sigma), dim=-1) + mu.size(-1) * 1.837877 # log(2*pi)
        ) # shape: (B, L, K), summed along last dimension

    # Combine with the mixture weights using logsumexp: log(sum(pi * N))
    log_prob = torch.logsumexp(log_pi + log_normal, dim=-1) # shape: (B, L)

    return -torch.mean(log_prob)


@torch.no_grad()
def sample_next_latent():
    pass

def train():
    model = RNNMDM(dropout=0.0)
if __name__ == "__main__":
    train()
