import json
import os
from collections import deque
from typing import Tuple

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torchvision.transforms import v2 as Compose
from tqdm import tqdm

from agent import Agent
from ppo_model import PPO
from rnn import RNNMDN
from agent import WeightGradMonitor
from train_rnn import masked_two_hot_loss, mdn_loss_function
from vae import AutoEncoder as VAE

env = gym.make("CarRacing-v3", render_mode="rgb_array")
obs_space = env.observation_space.shape   # (3, 96, 96)
action_space = env.action_space.shape     # (3)

transforms = Compose.Compose([
    Compose.ToDtype(torch.float32),
    Compose.Lambda(lambda x: x[:, :84].permute(0, 3, 1, 2) / 255.0),
    Compose.Resize((64, 64)),
])

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2
BEST_REWARD = float("-inf")
rewards_avg = deque(maxlen=100)


def log_metrics(record: dict, file_path: str = "metrics.jsonl"):
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class RunningMeanStd:
    def __init__(self, shape=(), epsilon=1e-4):
        self.mean = torch.zeros(shape, dtype=torch.float32)
        self.var = torch.ones_like(self.mean)
        self.count = epsilon

    def update(self, x: torch.Tensor):
        """Updates running mean and variance from a batch of tensors."""
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = x.numel()
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, mean: torch.Tensor, var: torch.Tensor, count: int):
        """Combines two sets of statistics using Welford's algorithm / parallel variance formula."""
        delta = mean - self.mean
        total_count = self.count + count

        new_mean = self.mean + delta * count / total_count
        m_a = self.var * self.count
        m_b = var * count
        M2 = m_a + m_b + delta.square() * self.count * count / total_count
        new_var = M2 / total_count

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    def normalize(self, x: torch.Tensor):
        return x.sub(self.mean).div(torch.sqrt(self.var + 1e-8))

    def denormalize(self, x: torch.Tensor):
        return x * torch.sqrt(self.var + 1e-8) + self.mean

    def save_stats(self, file_name="running_stats.pt"):
        data = {
            "mean": self.mean.data,
            "var": self.var.data,
            "count": self.count,
        }
        torch.save(data, file_name)

    def load_stats(self, file_name="running_stats.pt"):
        if os.path.exists(file_name) and os.path.isfile(file_name):
            data = torch.load(file_name, map_location="cpu", weights_only=True)
            self.mean.fill_(data["mean"])
            self.var.fill_(data["var"])
            self.count = data["count"]


def make_envs():
    def make():
        env_instance = gym.make("CarRacing-v3", render_mode="rgb_array")
        env_instance = gym.wrappers.RecordEpisodeStatistics(env_instance)
        return env_instance

    return make


@torch.no_grad()
def get_latents(vae_model: VAE, obs, device="cpu"):
    x = transforms(torch.from_numpy(obs).to(device=device))
    z = vae_model.encode(x)
    return z


@torch.no_grad()
def get_next_hidden(
    rnn_model: RNNMDN,
    z: torch.Tensor,
    actions: torch.Tensor,
    prev_hidden: Tuple[torch.Tensor, torch.Tensor] | None = None,
):
    log_pi, mu, sigma, done, reward, hidden = rnn_model(z, actions, prev_hidden)
    return log_pi, mu, sigma, done, reward, hidden


@torch.no_grad()
def collect_rollout(
    env,
    obs,
    hidden,
    agent,
    vae,
    rnnmdn,
    latents: torch.Tensor,
    rewards: torch.Tensor,
    actions: torch.Tensor,
    rnn_actions: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    log_probs: torch.Tensor,
    hiddens: torch.Tensor,
    episode_len: int = 512,
    n_envs: int = 16,
    ss_prob: float = 0.5,
    device: str = "cpu",
):
    negative_reward_count = torch.zeros(n_envs, device=device)
    prev_dones = torch.zeros(n_envs, device=device)
    completed_returns = []
    next_z = get_latents(vae, obs, device=device).unsqueeze(1)

    h0 = hidden[0]
    for i in tqdm(range(episode_len)):
        mask = (1.0 - prev_dones).view(1, n_envs, 1)
        h0 = hidden[0] * mask
        h1 = hidden[1] * mask
        hidden = (h0, h1)

        hiddens[:, :, i] = h0

        z = get_latents(vae, obs, device=device).unsqueeze(1)

        if ss_prob > 0.0:
            use_pred = (torch.rand(n_envs, 1, 1, device=device) < ss_prob) & (
                prev_dones.view(n_envs, 1, 1) == 0.0
            )
            z_unsig = torch.where(use_pred, next_z, z)
        else:
            z_unsig = z

        action, action_unbounded, log_prob, entropy, value = agent.act(z_unsig, h0)

        next_obs, reward, done, trunc, info = env.step(action.cpu().numpy())
        done_flag = torch.from_numpy(np.logical_or(done, trunc)).float().to(device)

        latents[:, i] = z_unsig.squeeze(1)
        rewards[:, i] = torch.from_numpy(reward).to(device)
        actions[:, i] = action_unbounded.detach()
        dones[:, i] = done_flag
        values[:, i] = value.detach()
        log_probs[:, i] = log_prob.detach()

        negative_rewards = torch.from_numpy(reward < 0).to(device)
        negative_reward_count += negative_rewards.float()
        negative_reward_count[~negative_rewards] = 0.0
        negative_reward_count *= (1.0 - done_flag)

        rnn_action = torch.cat(
            [
                action.to(device),
                (negative_reward_count / 1000.0).clamp(max=1.0).view(n_envs, 1),
            ],
            dim=-1,
        ).unsqueeze(1)

        log_pi, pred_mu, pred_sigma, _, _, hidden = get_next_hidden(
            rnnmdn, z_unsig, rnn_action, hidden
        )
        rnn_actions[:, i] = rnn_action.squeeze()

        if ss_prob > 0.0:
            # Sample next_z from the MDN outputs computed using pre-update hidden
            B, L, K, z_dim = pred_mu.shape
            pi = torch.exp(log_pi)
            pi = torch.nan_to_num(pi, nan=1.0 / K).clamp(min=1e-6)
            pi = pi / pi.sum(dim=-1, keepdim=True)
            k = torch.multinomial(pi.reshape(-1, K), num_samples=1).view(B, L, 1, 1)
            k_exp = k.expand(B, L, 1, z_dim)
            mu_k = torch.gather(pred_mu, dim=2, index=k_exp).squeeze(2)
            sigma_k = torch.gather(pred_sigma, dim=2, index=k_exp).squeeze(2)
            next_z = mu_k + torch.randn_like(mu_k) * sigma_k

        done_idxs = torch.nonzero(done_flag).cpu()
        for done_idx in done_idxs:
            idx = done_idx.item()
            if "episode" in info and "r" in info["episode"]:
                global BEST_REWARD
                global rewards_avg
                episodic_reward = float(info["episode"]["r"][idx])
                completed_returns.append(episodic_reward)

                if episodic_reward > BEST_REWARD:
                    tqdm.write(f"\nNew best reward: {BEST_REWARD} -> {episodic_reward}")
                    BEST_REWARD = episodic_reward
                    agent.save_weights("ppo_weights_best.pt")

                rewards_avg.append(episodic_reward)
                mean_reward = float(np.mean(rewards_avg))
                tqdm.write(f"Average reward (last 100): {mean_reward:.2f} | Latest: {episodic_reward:.2f}")

        obs = next_obs
        prev_dones = done_flag

    h0 = h0 * (1 - prev_dones).view(1, -1, 1)
    last_value = agent.act(get_latents(vae, obs, device=device).unsqueeze(1), h0)[-1]

    rollout_stats = {
        "log_prob_min": float(log_probs.min().item()),
        "log_prob_max": float(log_probs.max().item()),
        "log_prob_mean": float(log_probs.mean().item()),
        "avg_reward_100": float(np.mean(rewards_avg)) if len(rewards_avg) > 0 else None,
        "rollout_mean_reward": float(np.mean(completed_returns)) if len(completed_returns) > 0 else None,
        "episodes_finished": len(completed_returns),
    }

    return last_value, env, hidden, obs, rollout_stats


def calculate_advantage(
    rewards: torch.Tensor,
    old_values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float = GAMMA,
    gae_lambda: float = GAE_LAMBDA
):
    """Calculates the advantage using the GAE formulation."""
    advs = torch.zeros_like(rewards)
    T = rewards.squeeze().shape[-1]

    last_gae = 0.0
    for t in reversed(range(T)):
        if t == (T - 1):
            next_values = last_value
        else:
            next_values = old_values[:, t + 1]

        done_flag = 1.0 - dones[:, t]
        delta = rewards[:, t] + gamma * next_values * done_flag - old_values[:, t]
        last_gae = delta + gamma * gae_lambda * last_gae * done_flag
        advs[:, t] = last_gae

    returns = advs + old_values
    return advs, returns

def scheduled_rnn_step_loss(
    rnnmdn,
    z_seq,          # (B, S, 32)
    acts_seq,       # (B, S, 4)
    nt_seq,         # (B, S)
    rew_seq,        # (B, S)
    h0,
    c0,
    bin_centers,
    bin_width,
    bce_criterion,
    ss_prob: float = 0.5,   # probability of feeding predicted z instead of ground-truth z
    tau: float = 1.0,
    ):
    B, S, z_dim = z_seq.shape
    hidden = (h0, c0)

    # Start from real latent at t=0
    curr_z = z_seq[:, 0:1, :]  # (B, 1, 32)
    device = curr_z.device

    total_mdn = torch.tensor(0.0, device=device)
    total_done = torch.tensor(0.0, device=device)
    total_rew = torch.tensor(0.0,  device=device)

    valid_steps = 0

    for t in range(S - 1):
        curr_act = acts_seq[:, t:t+1, :]      # (B, 1, 4)
        z_target = z_seq[:, t+1:t+2, :]       # (B, 1, 32)
        valid_mask = nt_seq[:, t+1:t+2]       # (B, 1)
        rew_target = rew_seq[:, t+1:t+2]      # (B, 1)

        log_pi, pred_mu, pred_sigma, pred_done, pred_rew, next_hidden = rnnmdn(
            curr_z, curr_act, hidden
        )

        # Penalize MDN NLL against true next latent z_{t+1}
        mdn_loss = mdn_loss_function(log_pi, pred_mu, pred_sigma, z_target, valid_mask)

        done_target = (1.0 - valid_mask).float().view(B, 1)
        d_loss_raw = bce_criterion(pred_done.view(B, 1), done_target)
        c = valid_mask.sum().clamp(min=1.0)
        d_loss = (valid_mask.float().view(B, 1) * d_loss_raw).sum() / c

        r_loss = masked_two_hot_loss(pred_rew, rew_target, valid_mask, bin_centers, bin_width)

        total_mdn = total_mdn + mdn_loss
        total_done = total_done + d_loss
        total_rew = total_rew + r_loss

        valid_steps += 1

        # Sample next latent from MDN for scheduled sampling
        with torch.no_grad():
            K = pred_mu.shape[2]
            pi = F.softmax(log_pi / max(tau, 1e-4), dim=-1).clamp(min=1e-6)
            pi = pi / pi.sum(dim=-1, keepdim=True)
            k = torch.multinomial(pi.reshape(-1, K), num_samples=1).view(B, 1, 1, 1)
            k_exp = k.expand(B, 1, 1, z_dim)
            mu_k = torch.gather(pred_mu, dim=2, index=k_exp).squeeze(2)
            sigma_k = torch.gather(pred_sigma, dim=2, index=k_exp).squeeze(2)
            z_pred_next = mu_k + torch.randn_like(mu_k) * sigma_k

        # Mix ground-truth z_{t+1} and predicted z_{t+1}
        use_pred = (torch.rand((B, 1, 1), device=z_seq.device) < ss_prob)
        curr_z = torch.where(use_pred, z_pred_next, z_target)

        # Zero out hidden state where episode ended at t+1
        keep_mask = valid_mask.view(1, B, 1)
        hidden = (next_hidden[0] * keep_mask, next_hidden[1] * keep_mask)

    denom = max(1, valid_steps)
    return total_mdn / denom, total_done / denom, total_rew / denom

def train_rnn(
        rnnmdn,
        vae,
        latents,
        actions,
        not_dones,
        rewards,
        hiddens,
        device,
        ss_prob: float = 0.5,
        seq_len: int = 80,
        mini_batch_size: int = 128,
        ):
    rnnmdn.train()
    for p in rnnmdn.parameters():
        p.requires_grad = True
    optimizer = Adam(rnnmdn.parameters(), lr=1e-4, weight_decay=1e-5)

    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    criterion = nn.BCEWithLogitsLoss(reduction="none")

    rew_scaled = rewards.clone()
    rew_scaled[rew_scaled == -100.0] = -1.0
    rew_scaled[rew_scaled >= 0.0] /= 10.0

    MIN_REWARD = -1.0
    MAX_REWARD = 1.0
    NUM_BINS = 50
    bin_centers = torch.linspace(MIN_REWARD, MAX_REWARD, NUM_BINS, device=device)
    bin_width = bin_centers[1] - bin_centers[0]

    T  = 64
    ts = [96, 64, 80, 50]
    n  = rew_scaled.numel()
    for t in ts:
        if n % t == 0:
            T = t
            break

    rew_chunks = rew_scaled.view(-1, T)
    nt_chunks = not_dones.view(-1, T)
    lat_chunks = latents.view(-1, T, 32)
    act_chunks = actions.view(-1, T, 4)
    h0_chunks = hiddens[0].view(1, -1, T, 256)
    c0_chunks = hiddens[1].view(1, -1, T, 256)

    batch_size = rew_chunks.shape[0]
    random_batch_indices = torch.randperm(batch_size, device=device)

    for t in range(3):
        total_mdn_loss = torch.tensor(0.0, device=device)
        total_done_loss = torch.tensor(0.0, device=device)
        total_rew_loss =  torch.tensor(0.0, device=device)
        num_steps = 0

        pbar = tqdm(
            range(0, batch_size, mini_batch_size),
            desc=f"Epoch {t+1}/{3}",
            unit="batch"
        )
        for start in pbar:
            end = start + mini_batch_size
            mb_indices = random_batch_indices[start:end]

            z = lat_chunks[mb_indices].to(device=device)
            acts = act_chunks[mb_indices].to(device=device)
            nt = nt_chunks[mb_indices].to(device=device)
            rew = rew_chunks[mb_indices].to(device=device)
            h0 = h0_chunks[:, mb_indices][:, :, 0].contiguous()
            c0 = c0_chunks[:, mb_indices][:, :, 0].contiguous()

            optimizer.zero_grad()
            mdn_loss, d_loss, r_loss = scheduled_rnn_step_loss(
                rnnmdn=rnnmdn,
                z_seq=z,
                acts_seq=acts,
                nt_seq=nt,
                rew_seq=rew,
                h0=h0,
                c0=c0,
                bin_centers=bin_centers,
                bin_width=bin_width,
                bce_criterion=criterion,
                ss_prob=ss_prob,
            )

            total_loss = mdn_loss + d_loss + r_loss
            total_loss.backward()
            nn.utils.clip_grad_norm_(rnnmdn.parameters(), max_norm=1.0)
            optimizer.step()

            mdn_loss = mdn_loss.detach().cpu().item()
            d_loss = d_loss.detach().cpu().item()
            r_loss = r_loss.detach().cpu().item()

            total_mdn_loss  += mdn_loss
            total_done_loss += d_loss
            total_rew_loss  += r_loss
            
            num_steps += 1

            pbar.set_postfix({
                "mdn_loss": f"{mdn_loss:.4f}",
                "done_loss": f"{d_loss:.4f}",
                "reward_loss": f"{r_loss:.4}",
                    "steps": f"{num_steps}"
            })

        denom = max(1, num_steps)
        print(
            f"[INFO]: RNNMDN loss: {total_mdn_loss / denom:.4f} | "
            f"Done loss: {total_done_loss / denom:.4f} | Reward loss: {total_rew_loss / denom:.4f}"
        )

    rnnmdn.eval()
    for p in rnnmdn.parameters():
        p.requires_grad = False
    rnnmdn.save_weights("rnn_mdn_finetune.pt")

def train(
    n_iteration: int = int(1e6),
    n_envs: int = 16,
    episode_len: int = 512,
    ppo_epochs: int = 5,
    mini_batch_size: int = 128,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    max_grad_norm: float = 1.0,
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    ss_prob: float = 0.2,
    beta1: float = 0.9,
    beta2: float = 0.999,
    target_kl: float = 0.02
):

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vae = VAE(use_residual=True)
    rnn = RNNMDN()
    actor = PPO(z_dim=32, lstm_hidden_dim=256, action_space=3).to(device=device)
    agent = Agent(actor_critic=actor, device=device)
    monitor = WeightGradMonitor(agent.model, spike_threshold=10.0, ema_multiplier=6.0, abort_on_spike=False)

    return_normalizer = RunningMeanStd()
    return_normalizer.load_stats()

    vae.load_weights()
    rnn.load_weights()
    vae.to(device=device)
    rnn.to(device=device)
    vae.eval()
    rnn.eval()
    agent.load_weights("ppo_weights.pt")

    optimizer = Adam(params=agent.model.parameters(),
                     lr=lr,
                     weight_decay=weight_decay,
                     betas=(beta1, beta2)
                    )
    env_fns = [make_envs() for _ in range(n_envs)]
    envs = gym.vector.AsyncVectorEnv(env_fns=env_fns)
    obs, _ = envs.reset()
    hidden = (
        torch.zeros((1, n_envs, 256), device=device),
        torch.zeros((1, n_envs, 256), device=device),
    )

    latents = torch.zeros((n_envs, 10 * episode_len, 32), device=device)
    rewards = torch.zeros((n_envs, 10 * episode_len), device=device)
    actions = torch.zeros((n_envs, 10 * episode_len, 3), device=device)
    rnn_actions = torch.zeros((n_envs, 10 * episode_len, 4), device=device)
    dones = torch.zeros_like(rewards)
    values = torch.zeros_like(rewards)
    logprobs = torch.zeros_like(rewards)
    hiddens = torch.zeros((1, n_envs, 10 * episode_len, 256), device=device)

    for iter_idx in range(n_iteration):
        for rollout_idx in range(10):
            print(f"[INFO]: Starting rollout {rollout_idx + 1}/10 (iter {iter_idx})...")
            s = rollout_idx * episode_len
            e = (rollout_idx + 1) * episode_len

            last_value, envs, hidden, obs, rollout_stats = collect_rollout(
                envs,
                obs,
                hidden,
                agent,
                vae,
                rnn,
                latents[:, s:e],
                rewards[:, s:e],
                actions[:, s:e],
                rnn_actions[:, s:e],
                values[:, s:e],
                dones[:, s:e],
                logprobs[:, s:e],
                hiddens[:, :, s:e],
                episode_len=episode_len,
                n_envs=n_envs,
                ss_prob=ss_prob,
                device=device,
            )

            tqdm.write(
                f"[STATS]: log_prob min={rollout_stats['log_prob_min']:.2f}, "
                f"max={rollout_stats['log_prob_max']:.2f}, mean={rollout_stats['log_prob_mean']:.2f} | "
                f"avg_reward_100={rollout_stats['avg_reward_100']}"
            )

            values[:, s:e] = return_normalizer.denormalize(values[:, s:e])
            last_value     = return_normalizer.denormalize(last_value)
            advantages, returns = calculate_advantage(
                rewards[:, s:e], values[:, s:e], dones[:, s:e], last_value
            )

            return_normalizer.update(returns.detach().cpu())
            return_normalizer.save_stats()

            N, T, z_dim = latents[:, s:e].shape
            latents_ = latents[:, s:e].contiguous().view(N * T, z_dim)
            actions_ = actions[:, s:e].contiguous().view(N * T, 3)
            logprobs_ = logprobs[:, s:e].contiguous().view(-1)
            advantages = advantages.view(-1)
            returns = returns.view(-1)

            hiddens_ = hiddens[:, :, s:e].contiguous().view(1, N * T, -1)

            batch_size = N * T
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            norm_mean = return_normalizer.mean.to(device=device)
            norm_var = return_normalizer.var.to(device=device)

            tqdm.write("[INFO]: Starting PPO update phase...")
            for epoch in range(1, ppo_epochs + 1):
                pbar = tqdm(
                    range(0, batch_size, mini_batch_size),
                    desc=f"Epoch {epoch:02d}/{ppo_epochs:02d}",
                unit="batch",
                )
                random_indices = torch.randperm(batch_size, device=device)

                monitor.reset_epoch()

                approx_kls = []
                old_approx_kls = []
                value_losses = []
                norms = []
                entropy_losses = []
                clip_fracs = []
                pg_losses = []

                for start in pbar:
                    end = start + mini_batch_size
                    mb_indices  = random_indices[start:end]

                    mb_latents  = latents_[mb_indices].to(device=device)
                    mb_actions  = actions_[mb_indices].to(device=device)
                    mb_logprobs = logprobs_[mb_indices].to(device=device)
                    mb_advs     = advantages[mb_indices].to(device=device)
                    mb_returns  = returns[mb_indices].to(device=device)
                    mb_hiddens      = hiddens_[:, mb_indices].to(device=device)

                    monitor.reset_step()
                    current_logprobs, entropy, current_values = agent.get_log_probs_entropy_value(
                        z=mb_latents, actions=mb_actions, hidden=mb_hiddens
                    )

                    log_ratio = current_logprobs - mb_logprobs
                    log_ratio = log_ratio.clamp(min=-20.0, max=20.0)
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        old_approx_kl = (-log_ratio).mean()
                        approx_kl = ((ratio - 1) - log_ratio).mean()
                        clip_fracs.append(((ratio - 1).abs() > CLIP_RATIO).float().mean().item())
                        old_approx_kls.append(old_approx_kl.item())
                        approx_kls.append(approx_kl.item())


                    surrogate_objective = ratio * mb_advs
                    clipped_ratio = ratio.clamp(min=1.0 - CLIP_RATIO, max=1.0 + CLIP_RATIO)
                    clipped_surrogate_objective = clipped_ratio * mb_advs
                    pg_loss = -torch.min(surrogate_objective, clipped_surrogate_objective).mean()

                    mb_returns_norm = (mb_returns - norm_mean) / torch.sqrt(norm_var + 1e-8)
                    value_loss = 0.5 * ((current_values - mb_returns_norm) ** 2).mean()
                    entropy_loss = entropy.mean()

                    total_loss = pg_loss - entropy_coef * entropy_loss + value_coef * value_loss

                    optimizer.zero_grad()
                    monitor.reset_step()
                    total_loss.backward()
                    stats = monitor.report(top_k=5)

                    norm = torch.nn.utils.clip_grad_norm_(
                        agent.model.parameters(), max_norm=max_grad_norm
                    )

                    optimizer.step()

                    value_losses.append(value_loss.detach().cpu().item())
                    pg_losses.append(pg_loss.detach().cpu().item())
                    norms.append(norm.item())
                    entropy_losses.append(entropy_loss.detach().cpu().item())

                    pbar.set_postfix({
                        "total": f"{total_loss.item():.2f}",
                        "pg": f"{pg_loss.item():.2f}",
                        "value": f"{value_loss.item():.2f}",
                        "norm": f"{norm.item():.2f}",
                        "entropy": f"{entropy_loss.item():.2f}",
                    })

                epoch_entropy = float(np.mean(entropy_losses))
                epoch_old_kl = float(np.mean(old_approx_kls))
                epoch_kl = float(np.mean(approx_kls))
                epoch_norm = float(np.mean(norms))
                epoch_clip = float(np.mean(clip_fracs))
                epoch_vloss = float(np.mean(value_losses))
                epoch_pgloss = float(np.mean(pg_losses))
                layer_stats = monitor.epoch_summary()

                # Format compact per-layer summary
                act_str = " | ".join(
                    f"{k}:{v:.3f}" for k, v in layer_stats.get("act_rms", {}).items()
                )
                w_str = " | ".join(
                    f"{k}:{v:.3f}"
                    for k, v in layer_stats.get("weight_rms", {}).items()
                    if not k.endswith(".bias")
                )
                g_str = " | ".join(
                    f"{k}:{v:.3f}"
                    for k, v in layer_stats.get("grad_l2", {}).items()
                    if not k.endswith(".bias")
                )

                tqdm.write(
                    f"[INFO]: Epoch {epoch} done.\n"
                    f"  Entropy: {epoch_entropy:.4f} | Old KL: {epoch_old_kl:.4f} | "
                    f"Approx KL: {epoch_kl:.4f} | Norm: {epoch_norm:.4f} | "
                    f"Clip: {epoch_clip:.4f} | VLoss: {epoch_vloss:.4f} | PGLoss: {epoch_pgloss:.4f}\n"
                    f"  [Act RMS]    {act_str}\n"
                    f"  [Weight RMS] {w_str}\n"
                    f"  [Grad L2]    {g_str}\n"
                )

                log_metrics({
                    "iter": iter_idx,
                    "rollout": rollout_idx,
                    "epoch": epoch,
                    "entropy": epoch_entropy,
                    "old_approx_kl": epoch_old_kl,
                    "approx_kl": epoch_kl,
                    "grad_norm_pre_clip": epoch_norm,
                    "clip_frac": epoch_clip,
                    "value_loss": epoch_vloss,
                    "pg_loss": epoch_pgloss,
                    "avg_reward_100": rollout_stats["avg_reward_100"],
                    "rollout_mean_reward": rollout_stats["rollout_mean_reward"],
                    "log_prob_min": rollout_stats["log_prob_min"],
                    "log_prob_max": rollout_stats["log_prob_max"],
                    **layer_stats,
                })
                tqdm.write(
                    f"[INFO]: Epoch {epoch} done.\n"
                    f"Entropy: {epoch_entropy:.4f} | Old approx KL: {epoch_old_kl:.4f} | "
                    f"Approx KL: {epoch_kl:.4f} | Norm: {epoch_norm:.4f} | "
                    f"Fraction clipped: {epoch_clip:.4f} | Value loss: {epoch_vloss:.4f} | "
                    f"PG loss: {epoch_pgloss:.4f}\n"
                )

                if epoch_kl > 1.5 * target_kl:
                    tqdm.write(f"[INFO]: Early stopping PPO update at epoch {epoch} (approx_kl={epoch_kl:.4f} > {1.5 * target_kl:.4f})")
                    break

            agent.save_weights("ppo_weights.pt")

        print("[INFO]: Finetuning RNNMDN on agent collected data...")
        train_rnn(
            rnn,
            vae,
            latents,
            rnn_actions,
            1.0 - dones,
            rewards,
            (hiddens, hiddens),
            device,
            ss_prob=ss_prob
        )
        print("[INFO]: Done.\n")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=32,
                    help="number of parallel gym environments to run")
    ap.add_argument("--episode-len", type=int, default=2048,
                    help="How long to run a single env before updating the model")
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="PPO learning rate")
    ap.add_argument("--weight-decay", default=1e-5, type=float,
                    help="PPO model weight decay")
    ap.add_argument("--ss-prob", type=float, default=0.0,
                    help="1 - probability of teacher forcing when training the rnnmdn model on agent trajectories")
    ap.add_argument("--beta1",
                    type=float,
                    default=0.9,
                    help="Adam beta1")
    ap.add_argument("--beta2",
                    type=float,
                    default=0.999,
                    help="Adam beta2")
    ap.add_argument("--target-kl",
                    type=float,
                    default=0.02,
                    help="PPO update is halted once 1.5 * approx_kl surpasses this value")
    ap.add_argument("--entropy-coef",
                    type=float,
                    default=0.005,
                    help="coefficient to weight the entropy loss")
    ap.add_argument("--value-coef",
                    type=float,
                    default=0.5,
                    help="coefficient to weight the value loss")

    args = ap.parse_args()
    train(n_envs        =   args.n_envs,
          episode_len   =   args.episode_len,
          lr            =   args.lr,
          weight_decay  =   args.weight_decay,
          ss_prob       =   args.ss_prob,
          beta1         =   args.beta1,
          beta2         =   args.beta2,
          target_kl     =   args.target_kl,
          entropy_coef  =   args.entropy_coef,
          value_coef    =   args.value_coef
          )
