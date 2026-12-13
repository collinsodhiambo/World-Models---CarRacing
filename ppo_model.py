import math
import torch
from torch import nn
from torch.nn import functional as F

class PPO(nn.Module):
    def __init__(self, z_dim     : int   = 32,
                 lstm_hidden_dim : int   = 256,
                 action_space    : int   = 3,
                 state_logstd    : bool  = False,
                 use_ln          : str   = "none",
                 ortho_init      : bool  = True,
                 mu_gain         : float = 0.01,
                 act_type        : str   = "leaky_relu",
                 logstd_init     : float = -0.5,
                 mu_bias         : bool  = True,
                 seed            : int   = 42
                 ) -> None:
        super().__init__()

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        gain = math.sqrt(2.0)
        if act_type == "leaky_relu":
            self.act = nn.LeakyReLU()
        elif act_type == "relu":
            self.act = nn.ReLU()
        else:
            assert act_type == "tanh", f"Got unexpected activation type: {act_type}"
            self.act = nn.Tanh()
            gain = 5/3
        self.action_proj = nn.Linear(z_dim, lstm_hidden_dim)
        self.fc1 = nn.Linear(lstm_hidden_dim * 2,
                             lstm_hidden_dim)
        self.mu     = nn.Linear(lstm_hidden_dim, action_space)
        
        if not state_logstd:
            self.logstd = nn.Parameter(torch.full((action_space, ), logstd_init))
        else:
            self.logstd = nn.Linear(lstm_hidden_dim, action_space)

        self.value  = nn.Linear(lstm_hidden_dim, 1)

        self.use_ln = use_ln
        if use_ln != "none":
            k = 2 if use_ln == "pre" else 1
            self.ln  = nn.LayerNorm(lstm_hidden_dim * k)

        if ortho_init:
            nn.init.orthogonal_(self.mu.weight, gain=mu_gain)
            nn.init.orthogonal_(self.value.weight, gain=1.0)
            nn.init.orthogonal_(self.fc1.weight, gain=gain)
            if state_logstd and isinstance(self.logstd, nn.Linear):
                nn.init.orthogonal_(self.logstd.weight, gain=logstd_init)

        if mu_bias:
            with  torch.no_grad():
                self.mu.bias.copy_(torch.tensor([0.0, 0.5, -1.5]))  # steer=0, gas≈0.73, brake≈0.05

    def forward(self,
                z: torch.Tensor,
                h: torch.Tensor
                ):

        zp     = self.action_proj(z.squeeze(1))
        x      = torch.cat([zp,
                            h.squeeze(0),
                            ], dim=-1)

        if self.use_ln == "pre":
            x      = self.act(self.fc1(self.ln(x)))
        elif self.use_ln == "post":
            x      = self.act(self.ln(self.fc1(x)))
        else:
            x      = self.act(self.fc1(x))

        mu     = self.mu(x)
        logstd = self.logstd
        value  = self.value(x)

        return mu, logstd, value.squeeze(-1)


if __name__ == "__main__":
    lstm = nn.LSTM(8, 256, batch_first=True)
    x    = torch.randn(32, 100, 8)
    z    = torch.randn(32, 32)
    _, h = lstm(x)

    ppo = PPO()
    print(f"PPO num params: {sum([p.numel() for p in ppo.parameters()])}")
    mu, logvar, value = ppo(z, h[0])
    print(mu.shape, logvar.shape, value.shape)
