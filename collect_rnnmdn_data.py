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
                         *action_space
                         ),
                        dtype=np.uint8
                        )
done_buffer  = np.zeros((batched_dim,
                         sequence_len,
                         1),
                        dtype=np.uint8)
reward_buffer=np.zeros((batched_dim, sequence_len, 1), dtype=np.float32)

def sample_action():
    """
    Biases gas positive, minimizes random breaking and smooths steering over time.
    """
    steering = np.random.uniform(-0.8, 0.8)

    # 70% chance of high throttle, 30% coasting
    gas      = np.random.uniform(0.3, 1.0) if np.random.rand() > 0.3 else 0.0

    # keep brake off most of the time
    brake    = np.random.uniform(0.0, 0.4) if np.random.rand() < 0.1 else 0.0

    return np.array([steering, gas, brake],
                    dtype=np.float32)

collected = 0



