import argparse
import numpy as np
from tqdm import tqdm
import gymnasium as gym

ap = argparse.ArgumentParser()
ap.add_argument("--output-path",
                type=str,
                default="mdn_data.npz",
                help="File path name of the data to be generated. Defaults to mdn_data.npz"
                )
ap.add_argument("--n-examples",
                type=int,
                default=int(1e5),
help="How many training examples to collect. Defaults to 100K"
                )
ap.add_argument("--env-name",
                type=str,
                default="CarRacing-v3",
                help="Which gym env to collect data from. Must match data used to train the VAE. Defaults to CarRacing-v3"
                )
ap.add_argument("--sequence-length",
                type=int,
                default=80,
                help="How long each training sequence will be. This is done to prevent vanishing gradient if using hundreds of steps while also being faster to train. Defaults to 80"
                )

args         = ap.parse_args()
env          = gym.make(args.env_name, render_mode="rgb_array")

obs_space    = env.observation_space.shape # (96, 96, 3)
action_space = 4 #env.action_space.shape

n_examples  = args.n_examples
output_path = args.output_path
sequence_len= args.sequence_length

batched_dim = n_examples // sequence_len
obs_buffer  = np.zeros((batched_dim,
                        sequence_len,
                       *obs_space),
                      dtype=np.uint8
                      )
action_buffer= np.zeros((batched_dim,
                         sequence_len,
action_space
                         ),
                        dtype=np.float32
                        )
not_done_buffer  = np.zeros((batched_dim,
                         sequence_len,
                         1),
                        dtype=np.uint8)
reward_buffer=np.zeros((batched_dim, sequence_len, 1), dtype=np.float32)

def sample_action(consecutive_negative_reward: float = 0.0):
    """
    Biases gas positive, minimizes random breaking and smooths steering over time.
    """
    steering = np.random.uniform(-0.8, 0.8)

    # 70% chance of high throttle, 30% coasting
    gas      = np.random.uniform(0.3, 1.0) if np.random.rand() > 0.3 else 0.0

    # keep brake off most of the time
    brake    = np.random.uniform(0.0, 0.4) if np.random.rand() < 0.1 else 0.0

    return np.array([steering, gas, brake, consecutive_negative_reward / 200.0],
                    dtype=np.float32)

collected   = 0
batch_count = -1
batch_idx   = 0

done      = True
trunc     = True
obs, info = env.reset()
consecutive_negative_reward = 0

with tqdm(total=n_examples, desc="Collecting transitions", unit="step") as pbar:
    while collected < (sequence_len * batched_dim):
        reward    = 0.0
        batch_idx = 0
        batch_count += 1
        if batched_dim == batch_count:
            break

        if (done or trunc):
            obs, info = env.reset()
            consecutive_negative_reward = 0
            action    = sample_action()
            for i in range(40):
                action = sample_action(consecutive_negative_reward)
                obs, reward, done, trunc, _ = env.step(action[:3])

            obs_buffer[batch_count][batch_idx]    = obs
            action_buffer[batch_count][batch_idx] = action
            not_done_buffer[batch_count][batch_idx]   = not np.logical_or(done, trunc)
            reward_buffer[batch_count][batch_idx] = reward

            batch_idx   += 1

        while not (done or trunc or batch_idx >= sequence_len):
            if collected >= (sequence_len * batched_dim) or batch_count >= batched_dim:
                break
            if consecutive_negative_reward >= 200:
                done = True
                break

            action = sample_action(consecutive_negative_reward)
            obs, reward, done, trunc, info = env.step(action[:3])

            if args.env_name == "CarRacing-v3":
                if float(reward) < 0:
                    consecutive_negative_reward += 1
                else:
                    consecutive_negative_reward = 0

            obs_buffer[batch_count][batch_idx]    = obs
            action_buffer[batch_count][batch_idx] = action
            not_done_buffer[batch_count][batch_idx]   = not np.logical_or(done, trunc)
            reward_buffer[batch_count][batch_idx] = reward

            collected += 1
            batch_idx += 1
            pbar.update(1)

env.close()
print(f"[INFO]: Data collection completed. Saving {collected} training examples at {output_path}")
np.savez_compressed(
    output_path,
    obs=obs_buffer,
    actions=action_buffer,
    not_dones=not_done_buffer,
    rewards=reward_buffer
)
print("Done.")



