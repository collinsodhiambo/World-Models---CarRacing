import torch
from torch import nn
from torch.nn import functional as F

class PPO(nn.Module):
    def __init__(self, z_dim     : int = 32,
                 lstm_hidden_dim : int = 256,
                 action_space    : int = 3
                 ) -> None:
        super().__init__()

        self.action_proj = nn.Linear(z_dim, lstm_hidden_dim)
        self.fc1 = nn.Linear(lstm_hidden_dim * 3,
                             lstm_hidden_dim)
        self.mu     = nn.Linear(lstm_hidden_dim, action_space)
        self.logstd = nn.Linear(lstm_hidden_dim, action_space)
        self.value  = nn.Linear(lstm_hidden_dim, 1)

        self.ln  = nn.LayerNorm(lstm_hidden_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)

            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self,
                z: torch.Tensor,
                h
                ):
        zp     = self.action_proj(z)
        x      = torch.cat([zp.squeeze(),
                            h[0].squeeze(),
                            h[1].squeeze()
                            ], dim=-1)

        x      = F.leaky_relu(self.ln(self.fc1(x)))

        mu     = self.mu(x)
        logstd = self.logstd(x)
        value  = self.value(x)

        return mu, logstd, value.squeeze()


if __name__ == "__main__":
    lstm = nn.LSTM(8, 256, batch_first=True)
    x    = torch.randn(32, 100, 8)
    z    = torch.randn(32, 32)
    _, h = lstm(x)

    ppo = PPO()
    print(f"PPO num params: {sum([p.numel() for p in ppo.parameters()])}")
    mu, logvar, value = ppo(z, h)
    print(mu.shape, logvar.shape, value.shape)
