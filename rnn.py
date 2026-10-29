import torch
from torch import nn
from torch.nn import functional as F

class RNN(nn.Module):
    def __init__(self,
                 dropout: float = 0.0):
        super().__init__()
        self.action_proj = nn.Linear(in_features=4,
                                     out_features=32)

        self.lstm = nn.LSTM(input_size=64,
                            hidden_size = 256,
                            num_layers=1,
                            batch_first=True,
                            dropout=dropout)

        nn.init.normal_(self.action_proj.weight, std=0.02)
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
                prev_hidden: torch.Tensor | None = None):
        # latent_image_frames.shape = (B, L, 32)
        # actions.shape             = (B, L, 3)
        # prev_hidden.shape = (num_layers, B, hidden_size) = (1, B, 256)
        actions = self.action_proj(actions) # (B, L, 3) => (B, L, 32)
        x = torch.cat([latent_image_frames, actions], dim=-1) # (B, L, 1024 + 32) => (B, L, 1060)

        out, hidden = self.lstm(x, prev_hidden)

        return out, hidden


class MixtureDensityModel(nn.Module):
    def __init__(self,
                 z_dim: int = 32,
                 num_mixtures: int = 5,
                 lstm_output_size: int = 256
                 ):
        super().__init__()
        self.z_dim =  z_dim
        self.num_mixtures = num_mixtures

        # Outputs: K logits for pi + K * z_dim for mu + K * z_dim for logsigma + 1 done logit
        out_features = num_mixtures + (2 * num_mixtures * z_dim) + 1

        self.fc = nn.Linear(lstm_output_size,
                            out_features)

        nn.init.normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)
        

    def forward(self,
                latent_preds: torch.Tensor
                ):
        out = self.fc(latent_preds)

        # out.shape = (B, L, z_dim)
        B, L, _   = out.shape
        z_dim     = self.z_dim
        K         = self.num_mixtures

        # Take out the K features and compute their probability
        pi_logits = out[..., :K]
        log_pi    = F.log_softmax(pi_logits, dim=-1) # log softmax for numerical stability

        # mu logits are the following K * z_dim
        mu_logits = out[..., K : K + K * z_dim]
        mu        = mu_logits.view(B, L, K, z_dim)

        # log sigma logits are the following K * z_dim
        log_sigma = out[..., K + K * z_dim : K + K * 2 * z_dim].view(B, L, K, z_dim)
        sigma     = torch.exp(log_sigma)

        # done logit is the last one
        done = out[..., -1:] # -1 keeps the dimensions [B, L, 1]

        return log_pi, mu, sigma, done

class RNNMDM(nn.Module):
    def __init__(self,
                 dropout: float = 0.0,
                 num_mixtures: int = 5):
        super().__init__()
        self.rnn = RNN(dropout=dropout)
        self.mdm = MixtureDensityModel(lstm_output_size=256,
                                       num_mixtures=num_mixtures,
                                       z_dim=32
                                       )

    def forward(self,
                z: torch.Tensor,
                actions: torch.Tensor,
                prev_hidden: torch.Tensor | None = None
                ):
        # forward the inputs to the RNN model
        rnn_out, hidden = self.rnn(z, actions, prev_hidden)

        # forward the rnn_out to the MDM
        log_pi, mu, sigma, done = self.mdm(rnn_out)

        # return the MDM output.
        return log_pi, mu, sigma, done, hidden

    def save_weights(self,
             path_name: str = "rnn_mdn.pt"
             ) -> None:
        data = {
            "rnn_state_dict": self.rnn.state_dict(),
            "mdn_state_dict": self.mdm.state_dict()
        }
        torch.save(data, path_name)
        #print(f"[INFO]: Weights saved at {path_name} successfully.")

    def load_weights(self,
                     path_name: str = "rnn_mdn.pt"
                     ) -> None:
        ckpt = torch.load(path_name,
                          map_location='cpu',
                          weights_only=True
                          )
        self.rnn.load_state_dict(ckpt['rnn_state_dict'])
        self.mdm.load_state_dict(ckpt['mdn_state_dict'])

        #print(f"[INFO]: Model weights loaded from {path_name} successfully.")


if __name__ == "__main__":
    actions = torch.randn(32, 100, 4)
    z       = torch.randn(32, 100, 32)

    model = RNNMDM()
    log_pi, mu, sigma, done, hidden = model(z, actions)
    print(f"Parameter count: {sum([p.numel() for p in model.parameters()])}")
    print(log_pi.shape, mu.shape, sigma.shape, done.shape, hidden[0].shape)


