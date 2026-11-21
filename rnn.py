import torch
from torch import nn
from torch.nn import functional as F

class RNN(nn.Module):
    def __init__(self,
                 dropout    : float = 0.0,
                 z_dim      : int   = 32,
                 action_dim : int   = 4,
                 action_proj_dim: int = 32,
                 hidden_size: int   = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_proj = nn.Linear(in_features=action_dim,
                                     out_features=action_proj_dim)

        self.lstm = nn.LSTM(input_size=z_dim + action_proj_dim,
                            hidden_size=hidden_size,
                            num_layers=1,
                            batch_first=True,
                            dropout=dropout)

        self.ln  = nn.LayerNorm(z_dim + action_proj_dim)
        nn.init.normal_(self.action_proj.weight, std=0.02)
        nn.init.zeros_(self.action_proj.bias)

        nn.init.xavier_uniform_(self.lstm.weight_ih_l0)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)

        # Biases are concatenated together in the LSTM, and all initialized to zeros.
        # We want to set the forget gate to 1.0 to avoid forgetting during early training
        # biases: [b_i, b_f, b_g, b_o]
        self.lstm.bias_ih_l0.data.fill_(0) # biases for the input. Shape is (4*hidden_size)
        self.lstm.bias_hh_l0.data.fill_(0) # biases for the hidden states

        # Init forget gate biases to 1 to prevent early forgetting
        nn.init.ones_(self.lstm.bias_ih_l0[hidden_size : 2 * hidden_size])
        nn.init.ones_(self.lstm.bias_hh_l0[hidden_size : 2 * hidden_size])

    def forward(self,
                latent_image_frames: torch.Tensor,
                actions: torch.Tensor,
                prev_hidden: torch.Tensor | None = None):
        # latent_image_frames.shape = (B, L, z_dim)
        # actions.shape             = (B, L, action_dim)
        # prev_hidden               = (num_layers, B, hidden_size)
        actions = self.action_proj(actions)                              # (B, L, action_proj_dim)
        x = torch.cat([latent_image_frames, actions], dim=-1)           # (B, L, z_dim + action_proj_dim)

        out, hidden = self.lstm(self.ln(x), prev_hidden)

        return out, hidden


class MixtureDensityNetwork(nn.Module):
    def __init__(self,
                 z_dim:            int = 32,
                 num_mixtures:     int = 5,
                 num_reward_bins:  int = 50,
                 lstm_output_size: int = 256
                 ):
        super().__init__()
        self.z_dim           =  z_dim
        self.num_mixtures    = num_mixtures
        self.num_reward_bins = num_reward_bins

        # Outputs: K logits for pi + K * z_dim for mu + K * z_dim for logsigma + 1 done logit + reward logit
        out_features = num_mixtures + (2 * num_mixtures * z_dim) + 1 + num_reward_bins

        self.fc = nn.Linear(lstm_output_size,
                            out_features)

        nn.init.normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def parse(self,
              out: torch.Tensor,
              tau: float = 1.0
              ):
        """Split the MDN linear output into mixture parameters.

        tau scales the categorical (logits / tau) and the standard deviation
        (sigma * sqrt(tau)), matching the World Models sampling temperature.
        Training calls this with tau=1, which is log-softmax and exp(log_sigma).
        log_sigma is clamped before the exp so a large logit cannot make sigma
        overflow. The same parse is used for the loss and for sampling.
        """
        # out.shape = (B, L, out_features)
        B, L, _   = out.shape
        z_dim     = self.z_dim
        K         = self.num_mixtures

        pi_logits = out[..., :K]
        log_pi    = F.log_softmax(pi_logits / tau, dim=-1)

        mu = out[..., K : K + K * z_dim].view(B, L, K, z_dim)

        log_sigma = out[..., K + K * z_dim : K + K * 2 * z_dim].view(B, L, K, z_dim)
        log_sigma = log_sigma.clamp(min=-10.0, max=2.0)
        sigma     = torch.exp(log_sigma) * (tau ** 0.5)

        # reward prediction head
        reward    = out[..., K + K * 2 * z_dim : K + K * 2 * z_dim + self.num_reward_bins]

        # Raw done logit. Train with BCEWithLogitsLoss; sigmoid only when sampling.
        done = out[..., -1:]

        return log_pi, mu, sigma, done, reward

    def forward(self,
                latent_preds: torch.Tensor
                ):
        return self.parse(self.fc(latent_preds), tau=1.0)

class RNNMDN(nn.Module):
    def __init__(self,
                 dropout    : float = 0.0,
                 num_mixtures: int  = 5,
                 num_reward_bins: int = 50,
                 z_dim      : int   = 32,
                 action_dim : int   = 4,
                 action_proj_dim: int = 32,
                 hidden_size: int   = 256,
                 **kwargs):
        super().__init__()
        self.rnn = RNN(dropout=dropout,
                       z_dim=z_dim,
                       action_dim=action_dim,
                       action_proj_dim=action_proj_dim,
                       hidden_size=hidden_size)
        self.mdn = MixtureDensityNetwork(lstm_output_size=hidden_size,
                                         num_mixtures=num_mixtures,
                                         num_reward_bins = num_reward_bins,
                                         z_dim=z_dim)

    def forward(self,
                z: torch.Tensor,
                actions: torch.Tensor,
                prev_hidden: torch.Tensor | None = None
                ):
        # forward the inputs to the RNN model
        rnn_out, hidden = self.rnn(z, actions, prev_hidden)

        # forward the rnn_out to the MDN
        log_pi, mu, sigma, done, reward = self.mdn(rnn_out)

        return log_pi, mu, sigma, done, reward, hidden

    def save_weights(self,
             path_name: str = "rnn_mdn.pt"
             ) -> None:
        data = {
            "rnn_state_dict": self.rnn.state_dict(),
            "mdn_state_dict": self.mdn.state_dict()
        }
        torch.save(data, path_name)

    def load_weights(self,
                     path_name: str = "rnn_mdn.pt"
                     ) -> None:
        ckpt = torch.load(path_name,
                          map_location='cpu',
                          weights_only=True
                          )
        self.rnn.load_state_dict(ckpt['rnn_state_dict'])
        self.mdn.load_state_dict(ckpt['mdn_state_dict'])


if __name__ == "__main__":
    actions = torch.randn(32, 100, 4)
    z       = torch.randn(32, 100, 32)

    model = RNNMDN()
    log_pi, mu, sigma, done, hidden = model(z, actions)
    print(f"Parameter count: {sum([p.numel() for p in model.parameters()])}")
    print(log_pi.shape, mu.shape, sigma.shape, done.shape, hidden[0].shape)


