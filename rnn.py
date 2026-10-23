import torch
from torch import nn
from torch.nn import functional as F

class RNN(nn.Module):
    def __init__(self):
        pass

    def forward(self,
                image_frames: torch.Tensor,
                actions: torch.Tensor):
        pass

class MixtureDensityModel(nn.Module):
    def __init__(self):
        pass

    def forward(self,
                latent_preds: torch.Tensor,
                tau: torch.FloatTensor
                ):
        pass


