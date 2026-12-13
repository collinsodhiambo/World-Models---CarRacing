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


class WeightGradMonitor:
    """
    Tracks per-layer forward activations, parameter weights, and pre-clip gradients
    (both L2 and RMS norms), with spike detection and epoch-level aggregation.
    """
    TRACKED_MODULES = (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.LSTM, nn.GRU)

    def __init__(
        self,
        model: nn.Module,
        spike_threshold: float = 10.0,
        ema_decay: float = 0.98,
        ema_multiplier: float = 5.0,
        abort_on_spike: bool = False,
    ) -> None:
        self.model = model
        self.spike_threshold = spike_threshold
        self.ema_decay = ema_decay
        self.ema_multiplier = ema_multiplier
        self.abort_on_spike = abort_on_spike

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._params: List[Tuple[str, nn.Parameter]] = []

        # Per-step storage
        self._act_l2: Dict[str, float] = {}
        self._act_rms: Dict[str, float] = {}
        self._grad_l2: Dict[str, float] = {}
        self._grad_rms: Dict[str, float] = {}
        self._ema_norms: Dict[str, float] = {}
        self._backward_order: List[str] = []
        self._spikes: List[Tuple[str, float, float]] = []

        # Per-epoch running accumulators
        self._epoch_steps: int = 0
        self._epoch_sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

        self._attach()

    def _attach(self) -> None:
        # 1. Forward hooks for layer output activations
        for mod_name, module in self.model.named_modules():
            if not mod_name or not isinstance(module, self.TRACKED_MODULES):
                continue
            h = module.register_forward_hook(
                lambda mod, inp, out, n=mod_name: self._record_activation(n, out)
            )
            self._handles.append(h)

        # 2. Backward hooks for parameter gradients
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            self._params.append((name, param))
            if hasattr(param, "register_post_accumulate_grad_hook"):
                h = param.register_post_accumulate_grad_hook(
                    lambda p, n=name: self._record_grad(n, p.grad)
                )
            else:
                h = param.register_hook(
                    lambda grad, n=name: self._record_grad(n, grad)
                )
            self._handles.append(h)

    @torch.no_grad()
    def _record_activation(self, name: str, out: object) -> None:
        # Skip @torch.no_grad() rollout steps; record only during training forward passes
        if not torch.is_grad_enabled():
            return
        tensor = out[0] if isinstance(out, tuple) else out
        if not isinstance(tensor, torch.Tensor):
            return

        t = tensor.detach()
        l2 = t.norm(2).item()
        rms = l2 / math.sqrt(max(1, t.numel()))
        self._act_l2[name] = l2
        self._act_rms[name] = rms

    @torch.no_grad()
    def _record_grad(self, name: str, grad: Optional[torch.Tensor]) -> None:
        if grad is None:
            return

        g = grad.detach()
        l2 = g.norm(2).item()
        rms = l2 / math.sqrt(max(1, g.numel()))
        self._grad_l2[name] = l2
        self._grad_rms[name] = rms
        self._backward_order.append(name)

        ema = self._ema_norms.get(name)
        is_nonfinite = not math.isfinite(l2)
        is_hard_spike = l2 > self.spike_threshold
        is_relative_spike = (ema is not None) and (l2 > max(ema * self.ema_multiplier, 1e-3))

        if is_nonfinite or is_hard_spike or is_relative_spike:
            self._spikes.append((name, l2, ema if ema is not None else float("nan")))
            if self.abort_on_spike:
                raise RuntimeError(f"[GradSpike] Origin: '{name}' | norm={l2:.4e} | ema={ema}")

        if math.isfinite(l2):
            self._ema_norms[name] = (
                l2 if ema is None else self.ema_decay * ema + (1.0 - self.ema_decay) * l2
            )

    def reset_step(self) -> None:
        """Call right BEFORE the forward pass of each training mini-batch."""
        self._act_l2.clear()
        self._act_rms.clear()
        self._grad_l2.clear()
        self._grad_rms.clear()
        self._backward_order.clear()
        self._spikes.clear()

    def reset_epoch(self) -> None:
        """Call at the start of each PPO epoch."""
        self._epoch_steps = 0
        self._epoch_sums.clear()

    @torch.no_grad()
    def report(self, top_k: int = 5, accumulate_epoch: bool = True) -> Dict[str, object]:
        """Call AFTER loss.backward() and BEFORE clip_grad_norm_()."""
        weight_l2: Dict[str, float] = {}
        weight_rms: Dict[str, float] = {}
        for name, param in self._params:
            w = param.detach()
            l2 = w.norm(2).item()
            weight_l2[name] = l2
            weight_rms[name] = l2 / math.sqrt(max(1, w.numel()))

        total_grad_norm = math.sqrt(
            sum(v * v for v in self._grad_l2.values() if math.isfinite(v))
        )
        sorted_grads = sorted(
            self._grad_l2.items(),
            key=lambda kv: float("inf") if not math.isfinite(kv[1]) else kv[1],
            reverse=True,
        )

        if accumulate_epoch:
            self._epoch_steps += 1
            for k, v in self._act_l2.items():
                self._epoch_sums["act_l2"][k] += v
            for k, v in self._act_rms.items():
                self._epoch_sums["act_rms"][k] += v
            for k, v in weight_l2.items():
                self._epoch_sums["weight_l2"][k] += v
            for k, v in weight_rms.items():
                self._epoch_sums["weight_rms"][k] += v
            for k, v in self._grad_l2.items():
                self._epoch_sums["grad_l2"][k] += v
            for k, v in self._grad_rms.items():
                self._epoch_sums["grad_rms"][k] += v

        if self._spikes:
            origin_name, origin_val, origin_ema = self._spikes[0]
            print(
                f"[GRAD SPIKE]: First hit -> {origin_name}: "
                f"norm={origin_val:.4e} (EMA={origin_ema:.4e}) | total={total_grad_norm:.4e}"
            )

        return {
            "total_norm": total_grad_norm,
            "first_spike_origin": self._spikes[0] if self._spikes else None,
            "top_params": sorted_grads[:top_k],
            "act_l2": dict(self._act_l2),
            "act_rms": dict(self._act_rms),
            "weight_l2": weight_l2,
            "weight_rms": weight_rms,
            "grad_l2": dict(self._grad_l2),
            "grad_rms": dict(self._grad_rms),
        }

    def epoch_summary(self) -> Dict[str, Dict[str, float]]:
        """Returns epoch-averaged dictionaries ready to merge into metrics.jsonl."""
        denom = max(1, self._epoch_steps)
        return {
            group: {k: v / denom for k, v in metrics.items()}
            for group, metrics in self._epoch_sums.items()
        }

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
