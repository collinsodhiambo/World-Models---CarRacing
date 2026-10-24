import torch
from torch import nn
from torch.nn import functional as F

class RNN(nn.Module):
    def __init__(self):
        self.action_proj = nn.Linear(in_features=3,
                                     out_features=32)

    def forward(self,
                latent_image_frames: torch.Tensor,
                actions: torch.Tensor,
                prev_hidden: torch.Tensor):
        # latent_image_frames.shape = (B, 256, 2, 2)
        # actions.shape             = (B, 3)
        # prev_hidden.shape = (...)
        B, C, H, W = latent_image_frames.shape
        actions = self.action_proj(actions) # (B, 3) => (B, 32)
        latent_image_frames = latent_image_frames.view(B, -1) # (B, 256*2*2) = (B, 1024)
        x = torch.cat([latent_image_frames, actions]) # (B, 1024 + 32) => (B, 1060)


class MixtureDensityModel(nn.Module):
    def __init__(self):
        pass

    def forward(self,
                latent_preds: torch.Tensor,
                tau: torch.FloatTensor
                ):
        pass


