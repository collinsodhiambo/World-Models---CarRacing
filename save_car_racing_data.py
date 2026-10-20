import gymnasium as gym
import numpy as np
from  tqdm import tqdm
import argparse

ap = argparse.ArgumentParser(description="Arguments passed to control how the data should be collected.")
ap.add_argument("--output-path",
                type=str,
                default="data.npz",
                help="name of the output file path containing the generated data. Defaults to data.npz")
ap.add_argument("--n-examples",
                type=int,
                default=int(1e5),
                help="How many examples of data to collect. Defaults to 100K examples"
                )
ap.add_argument("--env-name",
                type=str,
                default="CarRacing-v3",
                help="Which environment to collect data from. Defaults to CarRacing-v3")

args = ap.parse_args()
env = gym.make(args.env_name, render_mode='rgb_array')

obs_space = env.observation_space.shape # (96, 96, 3)
action_space = env.action_space.shape   #  (3,)

n_examples = args.n_examples
output_path = args.output_path

obs_buffer = np.empty((n_examples, *obs_space), dtype=np.uint8)
action_buffer = np.empty((n_examples, *action_space), dtype=np.float32)

collected = 0
with tqdm(total=n_examples, desc="Collecting transitions", unit='step') as pbar:
    while collected < n_examples:

        # Do not save the first 30 frames after reset. env does zoom-in actions which are not good for training
        obs, info = env.reset()
        done = False
        for i in range(30):
            _, _, done, *_ = env.step(env.action_space.sample())

        # If we are done from the above loop, we wont go inside the below loop, which is what we want.

        while not done:
            if collected >= n_examples:
                break

            action = env.action_space.sample()
            obs, reward, done, trunc, info = env.step(action)

            # Save our observations and actions. We will ignore the first obs on each reset
            obs_buffer[collected] = obs
            action_buffer[collected] = action

            collected += 1
            pbar.update(1)
    
    #pbar.set_postfix("Done")


print(f"[INFO]: Data collection completed. Saving {collected} examples")
np.savez_compressed(
    output_path,
    obs=obs_buffer,
    actions=action_buffer
)

env.close()



