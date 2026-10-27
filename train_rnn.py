import os
import torch
import numpy as np
from torch import nn
from rnn import RNNMDM
from torch.optim import Adam
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as Compose

class RNNDataset(Dataset):
    def __init__(self,
                 data_path: str = "mdn_data.npz"):
        super().__init__()
        assert os.path.exists(data_path), f"Provided data path does not exists! {data_path}"
        assert os.path.isfile(data_path), f"{data_path} is not a file!"

        data = np.load(data_path)
        self.image_frames = torch.from_numpy(data['obs']) # shape is (1250ish, 80, 96, 96, 3)
        self.image_frames = self.image_frames.permute(0, 1, 4, 2, 3)
        self.actions      = torch.from_numpy(data['actions'])
        self.not_dones    = torch.from_numpy(data['not_dones'])
        self.rewards      = torch.from_numpy(data['rewards'])

        assert len(self.actions) == len(self.image_frames), "Actions and image frames have different lengths!"
        assert len(self.actions) == len(self.not_dones), "Actions and not_dones tensors have different lengths"

        self.transforms = Compose.Compose([
            Compose.ToDtype(torch.float32),
            Compose.Lambda(lambda x: x / 255.0),
            Compose.Resize((64, 64))
        ])

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        pass
        
def mdn_loss_function():
    pass

@torch.no_grad()
def sample_next_latent():
    pass

def train():
    model = RNNMDM(dropout=0.0)
if __name__ == "__main__":
    train()
