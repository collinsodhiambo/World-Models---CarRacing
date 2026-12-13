from collections import defaultdict
import math
import os
from typing import Dict, List, Optional, Tuple
import torch
from torch import nn
from torch.nn import functional as F
from ppo_model import PPO

class Agent:
    def __init__(self,
                 actor_critic: PPO,
                 z_dim           : int = 32,
                 lstm_hidden_dim : int = 256,
                 action_space    : int = 3,
                 device: str = "cpu",
                 squash_p: bool = True,
                 correct_logp: bool = True,
                 entropy_type: str = "analytical",
                 seed: int = 42
                 ):

        torch.random.manual_seed(seed=seed)
        torch.cuda.random.manual_seed(seed=seed)

        self.model = actor_critic
        self.model.to(device)
        self.device = device
        self.seed = seed

        self.squash_p = squash_p
        self.correct_logp = correct_logp,
        self.entropy_type = entropy_type

        if not squash_p:
            assert entropy_type == "analytical"

        if correct_logp:
            assert squash_p, "squash_p must be set to True"

        self.L = torch.tensor([-1, 0.0, 0.0], device=self.device) # Environment action lower bounds
        self.U = torch.tensor([1.0, 1.0, 1.0], device=self.device) # Environment actions upper bound

        # Scale and bias used to scale the actions
        self.scale = (self.U - self.L) / 2
        self.bias  = (self.L + self.U) / 2

        self.log2     = math.log(2)
        self.log2pi   = math.log(2 * math.pi)
        self.log2pie  = math.log(2.0 * math.pi * math.e)
        self.logscale = torch.log(self.scale + 1e-8)

    def __call__(self,
                 z: torch.Tensor,
                 h: torch.Tensor,
                 env_actions: torch.Tensor | None = None):
        # x is of the shape: (B, z_dim)
        # hidden.shape: (B, lstm_hidden_dim)
        mu, logstd, values = self.model(z, h)

        logstd = torch.clamp(logstd, min=-5.0, max=2.0)
        std    = torch.exp(logstd)

        #mu     = 3.0 * F.tanh(mu / 3.0)

        if env_actions is None:
            action_unbounded = mu + torch.randn_like(std) * std
        else:
            action_unbounded = env_actions

        # Clamp action_unbounded???
        action_unbounded = action_unbounded #.clamp(-5.0, 5.0)
        if self.squash_p:
            a_squashed       = F.tanh(action_unbounded)

            # Apply the action scaling
            actions          = self.scale * a_squashed + self.bias

        else:
            a_squashed = action_unbounded
            actions    = action_unbounded


        # Calculate the log_probability
        # p(x) = 1/std * sqrt(2*pi) * exp(-(x - mu)**2 / 2*std**2)
        variance = std.square()
        log_prob_u = -0.5 * ((action_unbounded - mu).square() / variance + 2.0 * logstd + self.log2pi).sum(dim=-1)

        log_one_minus_tanh_sq = 0.0
        if self.correct_logp:
            # The Tanh jacobian correction because we use nn.Tanh in the action space
            # Numerically stable log|d(scale * tanh(u) + bias) / du|
            # log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2 * u))
            log_one_minus_tanh_sq = 2.0 * (self.log2 - action_unbounded - F.softplus(-2.0 * action_unbounded))
            log_prob = log_prob_u - log_one_minus_tanh_sq.sum(dim=-1) #torch.log(1 - a_squashed.square() + 1e-8).sum(dim=-1)
        else:
            log_prob = log_prob_u

        if self.entropy_type == "analytical":
            entropy = torch.sum(0.5 * self.log2pie + logstd, dim=-1)
        elif self.entropy_type == "estimate":
            entropy = -log_prob.mean(dim=-1)
        else:
            assert self.entropy_type == "corrected", f"Got the wrong entropy_type: {self.entropy_type}"
            assert self.squash_p

            entropy = (0.5 * self.log2pie + logstd + log_one_minus_tanh_sq + self.logscale).sum(dim=-1)

        return actions, action_unbounded, log_prob, entropy, values
        

    def act(self,
            z: torch.Tensor,
            h: torch.Tensor):
        """
        Given the current states x and the previous hidden states, this function returns the actions, values and their corresponding log probability as well as the entropy
        """

        return self(z, h)

    def get_log_probs_entropy_value(self,
                                    z: torch.Tensor,
                                    actions: torch.Tensor,
                                    hidden: torch.Tensor
                                    ):
        _, _, log_probs, entropy, values = self(z, hidden, env_actions=actions)
        return log_probs, entropy, values

    def save_weights(self,
                     file_path: str = "ppo_weights.pt"):
        torch.save(self.model.state_dict(), file_path)

    def load_weights(self, file_path: str = "ppo_weights.pt"):
        self.model.load_state_dict(torch.load(file_path, map_location='cpu', weights_only=True))




