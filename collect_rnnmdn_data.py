import os
import torch
import argparse
import numpy as np
from tqdm import tqdm
import gymnasium as gym
from vae import AutoEncoder
from torchvision.transforms import v2 as Compose

transforms = Compose.Compose([
    Compose.ToDtype(torch.float32),
    Compose.Lambda(lambda x: x / 255.0),
    Compose.Lambda(lambda x: x[:84].permute(2, 0, 1)),
    Compose.Resize((64, 64))
])

ap = argparse.ArgumentParser()
ap.add_argument("--output-path",
                type=str,
                default="mdn_data.npz",
                help="Output file path. Defaults to mdn_data.npz")
ap.add_argument("--n-examples",
                type=int,
                default=int(1e5),
                help="Number of real transition steps to collect. Defaults to 100K")
ap.add_argument("--env-name",
                type=str,
                default="CarRacing-v3",
                help="Gymnasium env name. Defaults to CarRacing-v3")
ap.add_argument("--sequence-length",
                type=int,
                default=80,
                help="Steps per training sequence (excluding seed token). Defaults to 80")
ap.add_argument("--skip-steps",
                type=int,
                default=30,
                help="Warmup frames to skip on reset for CarRacing zoom-in. Defaults to 30")
ap.add_argument("--vae-weights",
                type=str,
                default="autoencoder_weights.pt",
                help="Path to VAE checkpoint. Defaults to autoencoder_weights.pt")
ap.add_argument("--seed",
                type=int,
                default=None,
                help="Random seed for reproducibility")

args = ap.parse_args()

if args.seed is not None:
    np.random.seed(args.seed)

env          = gym.make(args.env_name, render_mode="rgb_array")

n_examples   = args.n_examples
output_path  = args.output_path
sequence_len = args.sequence_length
skip_steps   = args.skip_steps

# Each sequence stores:
#   slot 0:          seed token (ones obs / ones action, not counted in `collected`)
#   slots 1..seq_len-1: real env steps (counted in `collected`)
# Total real steps per sequence = sequence_len - 1
real_per_seq = sequence_len - 1
batched_dim  = n_examples // real_per_seq  # number of sequences needed

print(f"[INFO] Collecting {n_examples} real steps over {batched_dim} sequences of length {sequence_len}")
print(f"       ({real_per_seq} real steps per sequence + 1 seed token)")

lats_buffer     = np.zeros((batched_dim, sequence_len, 32),          dtype=np.float32)
obs_buffer      = np.zeros((batched_dim, sequence_len, 3, 64, 64),   dtype=np.float32)
action_buffer   = np.zeros((batched_dim, sequence_len, 4),           dtype=np.float32)
not_done_buffer = np.zeros((batched_dim, sequence_len),               dtype=np.uint8)
reward_buffer   = np.zeros((batched_dim, sequence_len),               dtype=np.float32)


# Module-level recovery state so the direction is held across calls
_recovery_direction: float = 1.0   # +1 = right, -1 = left
_recovery_steps_left: int  = 0


def sample_action(consecutive_negative_reward: float = 0.0) -> np.ndarray:
    """
    Biases gas positive, minimizes random braking, adds 4th action dimension.

    Recovery mode (consecutive_negative_reward >= RECOVERY_THRESHOLD):
      Commits to a hard U-turn in one direction for RECOVERY_BURST steps,
      then re-randomizes direction. This creates grass→track transitions in
      the training data that the random walk almost never produces.
    """
    global _recovery_direction, _recovery_steps_left

    RECOVERY_THRESHOLD = 80   # steps off-track before recovery kicks in
    RECOVERY_BURST     = 20   # steps to hold the same turn direction

    if consecutive_negative_reward >= RECOVERY_THRESHOLD:
        # Pick a new burst direction when the previous one expires
        if _recovery_steps_left <= 0:
            _recovery_direction  = np.random.choice([-1.0, 1.0])
            _recovery_steps_left = RECOVERY_BURST
        
        steering = _recovery_direction * np.random.uniform(0.6, 1.0)  # hard turn
        gas      = np.random.uniform(0.5, 1.0)                        # keep moving
        brake    = 0.0
        _recovery_steps_left -= 1
    else:
        steering = np.random.uniform(-0.8, 0.8)
        gas      = np.random.uniform(0.3, 1.0) if np.random.rand() > 0.3 else 0.0
        brake    = np.random.uniform(0.0, 0.4) if np.random.rand() < 0.1 else 0.0

    return np.array([steering, gas, brake, min(consecutive_negative_reward / 300.0, 1.0)],
                    dtype=np.float32)


def warmup_reset(env, skip: int = 30):
    """
    Resets the environment and skips the camera zoom-in phase.
    Returns the first on-track (obs, done, trunc).
    If the episode terminates during warmup, returns done=True.
    """
    obs, _ = env.reset()
    consecutive_negative_reward = 0
    done, trunc = False, False
    for _ in range(skip):
        action = sample_action(consecutive_negative_reward)
        obs, reward, done, trunc, _ = env.step(action[:3])
        if reward < 0:
            consecutive_negative_reward += 1
        else:
            consecutive_negative_reward = 0
        if done or trunc:
            break
    return obs, done, trunc, consecutive_negative_reward


aut = AutoEncoder(use_residual=True)
print(f"[INFO] Loading VAE weights from {args.vae_weights}...")
aut.load_weights(args.vae_weights)
aut.eval()


collected   = 0   # counts real transition steps written (not seed tokens)
seq_idx     = 0   # current sequence (buffer row) being filled

done, trunc = True, True
obs         = None
consecutive_negative_reward = 0

with tqdm(total=n_examples, desc="Collecting transitions", unit="step") as pbar:
    while seq_idx < batched_dim and collected < n_examples:

        # --- Reset environment only at episode boundaries ---
        if done or trunc:
            obs, done, trunc, consecutive_negative_reward = warmup_reset(env, skip_steps)

            # If the episode terminated during warmup, try another reset
            if done or trunc:
                continue

            # Write seed token at slot 0 ONLY for new episodes (ones obs + ones action).
            # Continuation sequences (same episode, next chunk) start at slot 0 with
            # real data — no seed token — so the RNN sees uninterrupted episode context.
            seed_obs    = np.ones_like(obs)
            seed_action = np.ones(4, dtype=np.float32)
            obs_buffer[seq_idx][0]      = transforms(torch.from_numpy(seed_obs)).numpy()
            action_buffer[seq_idx][0]   = seed_action
            # Seed slot is marked not_done=0 so it's excluded from latent encoding
            not_done_buffer[seq_idx][0] = 0
            reward_buffer[seq_idx][0]   = 0.0
            slot = 1   # real steps start at slot 1 (after seed)
            slot_start = 1
        else:
            # Continuing the same episode into the next chunk — no seed token.
            # Real steps fill from slot 0 so all 80 slots carry meaningful data.
            slot = 0
            slot_start = 0

        # --- Collect steps until sequence is full or episode ends ---
        while slot < sequence_len and not done and not trunc:
            if collected >= n_examples or seq_idx >= batched_dim:
                break
            if consecutive_negative_reward >= 300:
                done = True
                break

            action            = sample_action(consecutive_negative_reward)
            obs, reward, done, trunc, _ = env.step(action[:3])

            if args.env_name == "CarRacing-v3":
                if float(reward) < 0:
                    consecutive_negative_reward += 1
                else:
                    consecutive_negative_reward = 0

            obs_buffer[seq_idx][slot]      = transforms(torch.from_numpy(obs)).numpy()
            action_buffer[seq_idx][slot]   = action
            not_done_buffer[seq_idx][slot] = 0 if (done or trunc) else 1
            reward_buffer[seq_idx][slot]   = reward

            collected += 1
            slot      += 1
            pbar.update(1)

        # Advance to next sequence if at least 1 real step was written.
        # new-episode chunks: slot_start=1 (after seed token), so slot > 1 means ≥1 real step.
        # continuation chunks: slot_start=0 (no seed), so slot > 0 means ≥1 real step.
        if slot > slot_start:
            seq_idx += 1

env.close()

# Trim to however many sequences were actually filled
batched_dim_actual = seq_idx
print(f"[INFO] Data collection done. {collected} real steps across {batched_dim_actual} sequences.")

# --- Batch encode latents for all not-done frames ---
print("[INFO] Encoding latents with VAE...")
n_encode_errors = 0
with torch.no_grad():
    for i in tqdm(range(batched_dim_actual), desc="Encoding latents", unit="seq"):
        mask        = not_done_buffer[i] == 1          # shape (sequence_len,)
        correct_obs = obs_buffer[i][mask]              # shape (N, 3, 64, 64)
        if mask.sum() == 0:
            # No valid frames in this sequence (whole episode was done/trunc) - skip
            continue
        try:
            lats_buffer[i][mask] = aut.encode(
                torch.from_numpy(correct_obs)
            ).detach().numpy()
        except Exception as e:
            n_encode_errors += 1
            print(f"  [WARN] Seq {i}: encode failed ({e}), leaving latents as zeros")

if n_encode_errors:
    print(f"[WARN] {n_encode_errors} sequences had encode errors and were left as zeros.")

# --- Save ---
out_path = output_path
np.savez_compressed(
    out_path,
    lats=lats_buffer[:batched_dim_actual],
    actions=action_buffer[:batched_dim_actual],
    not_dones=not_done_buffer[:batched_dim_actual],
    rewards=reward_buffer[:batched_dim_actual],
)
print(f"[INFO] Saved to {os.path.abspath(out_path)}")
print(f"       Shape: lats={lats_buffer[:batched_dim_actual].shape}, "
      f"actions={action_buffer[:batched_dim_actual].shape}")



