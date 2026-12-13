import json
import torch
import optuna
import numpy as np
from tqdm import tqdm
from agent import Agent
from ppo_model import PPO
import gymnasium as gym
from rnn import RNNMDN
from torch.optim import Adam
from agent import WeightGradMonitor
from train_rnn import masked_two_hot_loss, mdn_loss_function
from vae import AutoEncoder as VAE
from ppo import (RunningMeanStd, get_latents,
    get_next_hidden,
    make_envs,
    collect_rollout,
    calculate_advantage,
    train_rnn,
)
from torchvision.transforms import v2

transforms = v2.Compose([
    v2.ToDtype(torch.float32),
    v2.Lambda(lambda x: x[:, :84].permute(0, 3, 1, 2) / 255.0),
    v2.Resize((64, 64))
])

def log_metrics(record: dict,
                file_path: str = "metrics.jsonl"
                ) -> None:
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

@torch.no_grad()
def eval_envs(envs  : gym.vector.AsyncVectorEnv,
              vae   : VAE,
              agent : Agent,
              rnn   : RNNMDN,
              obs   : np.ndarray,
              lstm_hidden_dim: int,
              device: str = "cpu",
              ) -> float:
    
    average_return = 0.0
    not_done       = [True for _ in range(envs.num_envs)]
    hiddens        = (torch.zeros((1, envs.num_envs,
                                   lstm_hidden_dim),
                                  device=device),
                      torch.zeros((1, envs.num_envs, 
                      lstm_hidden_dim),
                                  device=device),
                      )
    negative_reward_count = torch.zeros(envs.num_envs, device=device)

    while any(not_done):
        z              = get_latents(vae, obs, device=device).unsqueeze(1)

        h0              = hiddens[0]
        action, *_ = agent.act(z, h0)

        obs, reward, done, trunc, info = envs.step(action.cpu().squeeze().numpy())
        done = np.logical_or(done, trunc)

        negative_rewards = torch.from_numpy(reward < 0).to(device)
        negative_reward_count += negative_rewards.float()
        negative_reward_count[~negative_rewards] = 0.0
        negative_reward_count *= (1.0 - torch.from_numpy(done).float().to(device))

        rnn_action = torch.cat([action.to(device),
                                (negative_reward_count / 1000.0).clamp(0.0, 1.0).view(envs.num_envs, 1)
                                ], dim=-1).unsqueeze(1)

        hiddens = get_next_hidden(rnn, z, rnn_action, hiddens)[-1]

        done_idxs = np.nonzero(done)[0]
        for done_idx in done_idxs:
            done_idx = done_idx.item()
            if 'episode' in info and 'r' in info['episode']:
                if not_done[done_idx]:
                    episodic_return = float(info['episode']['r'][done_idx])
                    average_return += (1.0 / envs.num_envs * episodic_return) # average
                    not_done[done_idx] = False
    

    return average_return

def train(
    lr,
    weight_decay,
    beta1,
    beta2,
    entropy_coef,
    value_coef,
    ppo_clip,
    ppo_epochs,
    max_grad_norm,
    gamma,
    gae_lambda,
    vf_clip,
    adv_norm,
    finetune_rnn,
    student_sample,
    state_logstd,
    logstd_init,
    use_ln,
    squash_p,
    entropy_type,
    correct_logp,
    mu_bias,
    mu_gain,
    act_type,
    orthogonal_init,
    num_minibatches,
    n_steps,
    eval_every,
    n_envs,
    seed,
    sample_rollout,
    pop_art,
    n_iteration,
    trial_number,
    target_kl,
    report_callback
):

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    device    = "cuda" if torch.cuda.is_available() else "cpu"

    vae       = VAE(use_residual=True)
    rnn       = RNNMDN()
    actor     = PPO(z_dim=32,
                lstm_hidden_dim=256,
                action_space=3,
                use_ln=use_ln,
                ortho_init=orthogonal_init,
                mu_gain=mu_gain,
                act_type=act_type,
                logstd_init=logstd_init,
                mu_bias=mu_bias,
                seed = seed
                ).to(device=device)

    agent     = Agent(actor_critic=actor,
                  device=device,
                  squash_p=squash_p,
                  correct_logp=correct_logp,
                  entropy_type=entropy_type,
                  seed=seed)

    monitor   = WeightGradMonitor(agent.model, spike_threshold=10.0, ema_multiplier=6.0, abort_on_spike=False)

    return_normalizer = RunningMeanStd()

    vae.load_weights()
    rnn.load_weights()
    vae.to(device=device)
    rnn.to(device=device)
    vae.eval()
    rnn.eval()

    optimizer = Adam(params=agent.model.parameters(),
                     lr=lr,
                     weight_decay=weight_decay,
                     betas=(beta1, beta2)
                    )
    env_fns = [make_envs() for _ in range(n_envs)]
    envs    = gym.vector.AsyncVectorEnv(env_fns=env_fns)
    obs, _  = envs.reset(seed=seed)
    envs.action_space.seed(seed=seed)
    hidden  = (
        torch.zeros((1, n_envs, 256), device=device),
        torch.zeros((1, n_envs, 256), device=device),
    )

    test_env_fns    = [make_envs() for _ in range(10)]
    test_envs       = gym.vector.AsyncVectorEnv(env_fns=test_env_fns)
    test_obs, _     = test_envs.reset(seed=seed)
    test_envs.action_space.seed(seed)

    batch_size      = n_envs * n_steps
    mini_batch_size = batch_size // num_minibatches

    t = 1
    if finetune_rnn > 0:
        t = finetune_rnn

    latents = torch.zeros((n_envs, t * n_steps, 32), device=device)
    rewards = torch.zeros((n_envs, t * n_steps), device=device)
    actions = torch.zeros((n_envs, t * n_steps, 3), device=device)
    rnn_actions = torch.zeros((n_envs, t * n_steps, 4), device=device)

    dones = torch.zeros_like(rewards)
    values = torch.zeros_like(rewards)
    logprobs = torch.zeros_like(rewards)
    hiddens = torch.zeros((1, n_envs, t * n_steps, 256), device=device)

    total_steps = 0
    iter_idx    = 0
    eval_idx    = 0
    eval_count  = 0
    best_metric = float("-inf")
    while eval_count <= n_iteration:
        for rollout_idx in range(t):
            print(f"[INFO]: Starting rollout {rollout_idx + 1}/{t} (iter {iter_idx})...")
            s = rollout_idx * n_steps
            e = (rollout_idx + 1) * n_steps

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
                episode_len=n_steps,
                n_envs=n_envs,
                ss_prob=student_sample if sample_rollout else 0.0,
                device=device,
            )

            total_steps += n_envs * n_steps

            tqdm.write(
                f"[STATS]: log_prob min={rollout_stats['log_prob_min']:.2f}, "
                f"max={rollout_stats['log_prob_max']:.2f}, mean={rollout_stats['log_prob_mean']:.2f} | "
                f"avg_reward_100={rollout_stats['avg_reward_100']}"
            )

            if pop_art:
                values[:, s:e] = return_normalizer.denormalize(values[:, s:e])
                last_value     = return_normalizer.denormalize(last_value)
            advantages, returns = calculate_advantage(
                rewards[:, s:e], values[:, s:e], dones[:, s:e], last_value, gamma=gamma, gae_lambda=gae_lambda
            )

            norm_mean = torch.tensor(0.0)
            norm_var  = torch.tensor(1.0)
            if pop_art:
                return_normalizer.update(returns.detach().cpu())
                return_normalizer.save_stats()

                norm_mean = return_normalizer.mean.to(device=device)
                norm_var  = return_normalizer.var.to(device=device)
            
            N, T, z_dim   = latents[:, s:e].shape
            latents_      = latents[:, s:e].contiguous().view(N * T, z_dim)
            actions_      = actions[:, s:e].contiguous().view(N * T, 3)
            logprobs_     = logprobs[:, s:e].contiguous().view(-1)
            advantages    = advantages.view(-1)
            returns       = returns.view(-1)

            hiddens_      = hiddens[:, :, s:e].contiguous().view(1, N * T, -1)
            old_values    = values[:, s:e].contiguous().view(-1)

            batch_size    = N * T
            if adv_norm == "epoch":
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)


            tqdm.write("[INFO]: Starting PPO update phase...")
            for epoch in range(1, ppo_epochs + 1):
                pbar = tqdm(
                    range(0, batch_size, mini_batch_size),
                    desc=f"Epoch {epoch:02d}/{ppo_epochs:02d}",
                unit="batch",
                )
                random_indices = torch.randperm(batch_size, device=device)

                monitor.reset_epoch()

                approx_kls     = []
                old_approx_kls = []
                value_losses   = []
                norms          = []
                entropy_losses = []
                clip_fracs     = []
                pg_losses      = []

                for start in pbar:
                    end         = start + mini_batch_size
                    mb_indices  = random_indices[start:end]

                    mb_latents  = latents_[mb_indices].to(device=device)
                    mb_actions  = actions_[mb_indices].to(device=device)
                    mb_logprobs = logprobs_[mb_indices].to(device=device)
                    mb_advs     = advantages[mb_indices].to(device=device)
                    mb_returns  = returns[mb_indices].to(device=device)
                    mb_values   = old_values[mb_indices].to(device=device)
                    mb_hiddens  = hiddens_[:, mb_indices].to(device=device)

                    monitor.reset_step()
                    current_logprobs, entropy, current_values = agent.get_log_probs_entropy_value(
                        z=mb_latents, actions=mb_actions, hidden=mb_hiddens
                    )

                    log_ratio = current_logprobs - mb_logprobs
                    log_ratio = log_ratio.clamp(min=-20.0, max=20.0)
                    ratio     = log_ratio.exp()

                    with torch.no_grad():
                        old_approx_kl      = (-log_ratio).mean()
                        approx_kl          = ((ratio - 1) - log_ratio).mean()
                        clip_fracs.append(((ratio - 1).abs() > ppo_clip).float().mean().item())
                        old_approx_kls.append(old_approx_kl.item())
                        approx_kls.append(approx_kl.item()) 

                    if adv_norm == "minibatch" and len(mb_advs) > 2:
                        mb_advs            = (mb_advs - mb_advs.mean()) / mb_advs.std()

                    surrogate_objective    = ratio * mb_advs
                    clipped_ratio          = ratio.clamp(min=1.0 - ppo_clip, max=1.0 + ppo_clip)
                    clipped_surrogate_objective = clipped_ratio * mb_advs
                    pg_loss                 = -torch.min(surrogate_objective, clipped_surrogate_objective).mean()

                    # norm_mean = 0.0 and norm_var = 1.0 if no pop_art is to be applied
                    mb_returns_norm         = (mb_returns - norm_mean) / torch.sqrt(norm_var + 1e-8)

                    if not vf_clip:
                        value_loss           = 0.5 * ((current_values - mb_returns_norm) ** 2).mean()
                    else:
                        value_loss_unclipped = (current_values - mb_returns).square()
                        value_clipped        = mb_values + torch.clamp(current_values - mb_values, min=-ppo_clip, max=ppo_clip)
                        value_loss_clipped   = (value_clipped - mb_returns).square()
                        value_loss_max       = torch.max(value_loss_clipped, value_loss_unclipped)
                        value_loss           = 0.5 * value_loss_max.mean()

                    entropy_loss             = entropy.mean()

                    total_loss               = pg_loss - entropy_coef * entropy_loss + value_coef * value_loss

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
                },
                            file_path=f"trial_{trial_number}_metrics.jsonl")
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

            if abs(total_steps - eval_idx) >= eval_every:
                eval_idx = total_steps
                test_obs, _, = test_envs.reset(seed = seed)
                test_envs.action_space.seed(seed    = seed)

                rnn.eval()
                agent.model.eval()
                average_return = eval_envs(envs     = test_envs,
                                           vae      = vae,
                                           agent    = agent,
                                           rnn      = rnn,
                                           obs      = test_obs,
                                           lstm_hidden_dim=256,
                                           device   = device)
                agent.model.train()
                eval_count += 1

                if average_return > best_metric:
                    best_metric = average_return

                report_callback(average_return, eval_count)


        if finetune_rnn > 0:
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
                ss_prob=student_sample
            )
            print("[INFO]: Done.\n")

        iter_idx += 1
    return best_metric

def objective(trial       : optuna.Trial,
              n_envs      : int,
              eval_every  : int,
              n_iteration : int
              ) -> float:
    lr              = trial.suggest_categorical("lr", [1e-5, 1e-4, 2e-4, 3e-4, 5e-4])
    weight_decay    = trial.suggest_categorical("weight_decay", [0.0, 1e-6, 1e-5, 1e-4, 1e-3])
    beta1           = trial.suggest_categorical("beta1", [0.9, 0.95, 0.99, 0.999])
    beta2           = trial.suggest_categorical("beta2", [0.9, 0.95, 0.99, 0.999])
    entropy_coef    = trial.suggest_categorical("ent_coef", [0.001, 0.005, 0.01, 0.2, 0.5])
    value_coef      = trial.suggest_categorical("value_coef", [0.1, 0.25, 0.5, 1.0])
    ppo_clip        = trial.suggest_float("ppo_clip", 0.1, 0.3)
    ppo_epochs      = trial.suggest_categorical("ppo_epochs", [1, 3, 5, 10])
    max_grad_norm   = trial.suggest_categorical("max_grad_norm", [1.0, 3.0, 5.0, 10.0])
    target_kl       = trial.suggest_categorical("target_kl", [i * 0.01 for i in range(1, 6)])
    gamma           = trial.suggest_categorical("gamma", [0.9, 0.99, 0.995, 0.999])
    gae_lambda      = trial.suggest_categorical("lambda", [0.9, 0.95, 0.99, 0.995, 0.999])
    vf_clip         = trial.suggest_categorical("vf_clip", [False, True])
    adv_norm        = trial.suggest_categorical("adv_norm", ["epoch", "minibatch"])
    finetune_rnn    = trial.suggest_categorical("train_rnn", [0, 1, 3, 5, 10])
    student_sample  = trial.suggest_categorical("ss_prob", [0.0, 0.1, 0.25, 0.5])
    sample_rollout  = trial.suggest_categorical("sample_rollout", [True, False])
    state_logstd    = trial.suggest_categorical("state_logstd", [True, False])
    logstd_init     = 0.01
    if not state_logstd:
        logstd_init = trial.suggest_categorical("logstd_init", [-1.0, -0.5, 0.0, 0.01])
    use_ln          = trial.suggest_categorical("ln", ["none", "post", "pre"])
    squash_p        = trial.suggest_categorical("squashed_p", [True, False])

    entropy_type    = "analytical"
    if squash_p:
        correct_logp= trial.suggest_categorical("correct_logp", [True, False])
        entropy_type= trial.suggest_categorical("entropy_type", "analytical estimate corrected".split(" "))
    else:
        correct_logp= False

    mu_bias         = trial.suggest_categorical("mu_bias", [True, False])
    act_type        = trial.suggest_categorical("act_type", ["relu", "leaky_relu", "tanh"])
    orthogonal_init = trial.suggest_categorical("orthogonal", [True, False])

    if "relu" in act_type:
        mu_gain = trial.suggest_categorical("mu_gain_relu", [0.01, 1.414, 1.0])
    else:
        mu_gain = trial.suggest_categorical("mu_gain_other", [0.01, 5 / 3, 1.0])

    num_minibatches = trial.suggest_categorical("num_minibatches", [4, 8, 16, 32, 64])
    n_steps         = trial.suggest_categorical("n_steps", [128, 256, 512, 1024, 2048])
    pop_art         = trial.suggest_categorical("ppo_art", [True, False])

    batch_size      = n_envs * n_steps
    mini_batch_size = batch_size // num_minibatches
    step = 0
    best_metric = 0.0

    def report_callback(metric, step):
        trial.report(metric, step)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    try:
        best_metric = train(lr                = lr,
                            weight_decay      = weight_decay,
                            beta1             = beta1,
                            beta2             = beta2,
                            entropy_coef      = entropy_coef,
                            value_coef        = value_coef,
                            ppo_clip          = ppo_clip,
                            ppo_epochs        = ppo_epochs,
                            max_grad_norm     = max_grad_norm,
                            gamma             = gamma,
                            gae_lambda        = gae_lambda,
                            vf_clip           = vf_clip,
                            adv_norm          = adv_norm,
                            finetune_rnn      = finetune_rnn,
                            student_sample    = student_sample,
                            state_logstd      = state_logstd,
                            logstd_init       = logstd_init,
                            use_ln            = use_ln,
                            squash_p          = squash_p,
                            entropy_type      = entropy_type,
                            correct_logp      = correct_logp,
                            mu_bias           = mu_bias,
                            mu_gain           = mu_gain,
                            act_type          = act_type,
                            orthogonal_init   = orthogonal_init,
                            num_minibatches   = num_minibatches,
                            n_steps           = n_steps,
                            eval_every        = eval_every,
                            n_envs            = n_envs,
                            seed              = 42,
                            sample_rollout    = sample_rollout,
                            pop_art           = pop_art,
                            n_iteration       = n_iteration,
                            trial_number      = trial.number,
                            target_kl         = target_kl,
                            report_callback   = report_callback,
                            )
    except ValueError:
        best_metric = -100.0

    return best_metric

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog = "PPO World Model Car Racing Sweep Script",
                                 description= "Sweep hyperparameters for PPO World Model training"
                                 )
    ap.add_argument("--n-envs", type=int, default=16,
                    help="How many environments to run in parallel during the rollout phase."
                    )
    ap.add_argument("--eval-every", type=int, default=2**16,
                    help="How many total environment steps to run before each PPO update")
    ap.add_argument("--n-iteration", type=int, default=8,
                    help="How many times to evaluate the model. Also controls how long each trial will be."
                    )
    ap.add_argument("--trials", type=int, default=150,
                    help="How many total trials to run")
    ap.add_argument("--trial-id", type=int, default=0)
    
    args = ap.parse_args()
    study_name = "ppo_car_racing_sweep"

    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    storage = JournalStorage(JournalFileBackend("ppo_car_racing_sweep.log"))

    sampler = optuna.samplers.TPESampler(
        multivariate=True,
        group=True,
        constant_liar=True,
        seed=42 + args.trial_id,
        warn_independent_sampling=False,
    )
    pruner = optuna.pruners.HyperbandPruner(
        min_resource=80,
        max_resource=640,
        reduction_factor=3
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner
    )
    study.optimize(func=lambda trial: objective(trial,
                                                eval_every  = args.eval_every,
                                                n_iteration = args.n_iteration,
                                                n_envs      = args.n_envs
                                                ), n_trials =args.trials)
