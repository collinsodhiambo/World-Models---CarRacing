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

args          = ap.parse_args()
env           = gym.make(args.env_name, render_mode='rgb_array')

obs_space     = env.observation_space.shape # (96, 96, 3)
action_space  = env.action_space.shape   #  (3,)

n_examples    = args.n_examples
output_path   = args.output_path

obs_buffer    = np.empty((n_examples, *obs_space), dtype=np.uint8)
action_buffer = np.empty((n_examples, *action_space), dtype=np.float32)
done_buffer   = np.empty((n_examples, 1), dtype=np.bool_)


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

    return np.array([steering, gas, brake],
                    dtype=np.float32)
collected = 0
with tqdm(total=n_examples, desc="Collecting transitions", unit='step') as pbar:
    while collected < n_examples:

        # Do not save the first 30 frames after reset. env does zoom-in actions which are not good for training
        obs, info = env.reset()
        done = False
        trunc= False
        consecutive_negative_reward = 0
        #for i in range(40):
        #    _, _, done, *_ = env.step(env.action_space.sample())

        # If we are done from the above loop, we wont go inside the below loop, which is what we want.

        while not (done or trunc):
            if collected >= n_examples or consecutive_negative_reward > 200:
                break

            action = sample_action(consecutive_negative_reward)
            obs, reward, done, trunc, info = env.step(action)

            # breaking off or being stationery the tracks yields negative reward for each step
            if args.env_name == "CarRacing-v3":
                if float(reward) < 0:
                    consecutive_negative_reward += 1
                else:
                    consecutive_negative_reward = 0

            # Save our observations and actions. We will ignore the first obs on each reset
            obs_buffer[collected]    = obs
            action_buffer[collected] = action
            done_buffer[collected]   = done

            collected += 1
            pbar.update(1)
    
    #pbar.set_postfix("Done")


print(f"[INFO]: Data collection completed. Saving {collected} examples")
np.savez_compressed(
    output_path,
    obs=obs_buffer,
    actions=action_buffer,
    dones=done_buffer
)

env.close()



