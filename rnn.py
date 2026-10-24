import torch
from torch import nn
from torch.nn import functional as F

class RNN(nn.Module):
    def __init__(self,
                 dropout: float = 0.0):
        self.action_proj = nn.Linear(in_features=3,
                                     out_features=32)

        self.lstm = nn.LSTM(input_size=1060,
                            hidden_size = 1024,
                            num_layers=1,
                            batch_first=True,
                            dropout=dropout)

        nn.init.normal_(self.action_proj.weight, mean=0.02)
        nn.init.zeros_(self.action_proj.bias)

        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)

        # Biases are concatenated together in the LSTM, and all initialized to zeros.
        # We want to set the forget gate to 1.0 to avoid forgetting during early training
        # biases: [b_i, b_f, b_g, b_o]
        self.lstm.bias_ih_l0.data.fill_(0) # biases for the input. Shape is (4*hidden_size)
        self.lstm.bias_hh_l0.data.fill_(0) # biases for the hidden states

        n = self.lstm.bias_ih_l0.size(0)
        start, end = n // 4, n // 2
        nn.init.ones_(self.lstm.bias_ih_l0)
        nn.init.ones_(self.lstm.bias_hh_l0)

    def forward(self,
                latent_image_frames: torch.Tensor,
                actions: torch.Tensor,
                prev_hidden: torch.Tensor):
        # latent_image_frames.shape = (B, L, 256, 2, 2)
        # actions.shape             = (B, L, 3)
        # prev_hidden.shape = (num_layers, B, hidden_size) = (1, B, 1024)
        B, L, C, H, W = latent_image_frames.shape
        actions = self.action_proj(actions) # (B, L, 3) => (B, L, 32)
        latent_image_frames = latent_image_frames.view(B, L, -1) # (B, L, 256*2*2) = (B, L, 1024)
        x = torch.cat([latent_image_frames, actions]) # (B, L, 1024 + 32) => (B, L, 1060)

        out, hidden = self.lstm(x, hidden=prev_hidden)

        # out.shape = (B, L, 1024). Format to (B, L, 256, 2, 2)
        out = out.view(B, L, C, H, W)

        return out, hidden


class MixtureDensityModel(nn.Module):
    def __init__(self):
        pass

    def forward(self,
                latent_preds: torch.Tensor,
                tau: torch.FloatTensor
                ):
        pass


