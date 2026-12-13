import torch
import numpy as np
import gymnasium as gym
import torchvision
from ppo import get_latents
from ppo import get_next_hidden
from agent import Agent
from ppo_model import PPO
from vae import AutoEncoder as VAE
from rnn import RNNMDN
from train_rnn import sample_next_latent
from torchvision.transforms import v2 as Compose


transforms = Compose.Compose([
    Compose.ToDtype(torch.float32),
    Compose.Lambda(lambda x: x[:84].permute(2, 0, 1) / 255.0),
    Compose.Resize((64, 64)),
])

env = gym.make("CarRacing-v3", render_mode="human")
obs, _ = env.reset()
print(env.action_space)
vae = VAE()
rnn = RNNMDN()
actor = PPO(z_dim=32,
lstm_hidden_dim=256,
            action_space=3)
agent = Agent(actor_critic=actor)

vae.load_weights()
rnn.load_weights()
agent.load_weights("ppo_weights_best.pt")
vae.eval()
rnn.eval()
agent.model.eval()

done   = False
h0     = c0 = torch.zeros((1, 1, 256))

consec = 0
action = env.action_space.sample()
action = action.tolist()
action.append(consec / 1000)

z_true = z_pred = vae.encode(transforms(
    torch.from_numpy(obs)
).unsqueeze(0)).unsqueeze(1).detach()
consec = 0
total_reward = 0.0
t = 0
while not done:
    t += 1
    with torch.no_grad():
        x = transforms(torch.from_numpy(obs)).unsqueeze(0)
        z_true = vae.encode(x)
        action, action_u, logprob, entropy, value = agent.act(z_pred if t > 50 else z_true, h0)
        action = action.squeeze().numpy()

    obs, reward, done, trunc, info = env.step(action)
    total_reward += float(reward)
    done = done or trunc
    if float(reward) < 0:
        consec += 1
    else:
        consec = 0

    action = action.tolist()
    action.append(consec / 1000)
    action = torch.from_numpy(np.array(action)).float().view(1, 1, -1)

    with torch.no_grad():
        (h0, c0) = get_next_hidden(rnn, z_true.view(1, 1, -1), action, (h0, c0))[-1]
        if t < 50:
            z_pred = z_true
        z_pred = sample_next_latent(rnn, z_pred.view(1, 1, -1), action, (h0, c0))[0]

print(f"Total reward: {total_reward}")
env.close()


