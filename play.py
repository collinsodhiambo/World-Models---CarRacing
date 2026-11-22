import os
import sys

# 1. Silence PyTorch C-level NNPACK stderr warnings (unsupported hardware probe on CPU).
# Redirects C-level stderr (fd 2) to /dev/null while preserving Python sys.stderr
# through an independent duplicate descriptor so Python tracebacks still print normally.
try:
    _real_stderr_fd = os.dup(2)
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, 2)
    os.close(_devnull_fd)
    sys.stderr = os.fdopen(_real_stderr_fd, 'w')
except Exception:
    pass

import time
import argparse
from typing import Tuple
import numpy as np
import torch
torch.backends.nnpack.enabled = False
import pygame
from torch.nn import functional as F
from torchvision.transforms import v2 as Compose

import gymnasium as gym
from rnn import RNNMDN
from vae import AutoEncoder


# Define the grid parameters
NUM_BINS   =  50
MIN_REWARD = -1.0
MAX_REWARD =  1.0

# Create the bin center vector: shape (num_bins,)
BIN_CENTERS= torch.linspace(MIN_REWARD, MAX_REWARD, NUM_BINS)
BIN_WIDTH  = BIN_CENTERS[1] - BIN_CENTERS[0]

def to_continuous(logits, bin_centers):
    """
    Converts model logits back into a real-valued scalar reward distribution.
    """
    probs = F.softmax(logits, dim=-1)

    # Expected value: Sum of (probability * bin_center_value)
    continuous_reward = torch.sum(probs * bin_centers, dim=-1)
    return continuous_reward


def detect_architecture(checkpoint_path: str, z_dim: int = 32):
    """Auto-detects hidden_size and num_mixtures from the checkpoint weights."""
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    hidden_size = sd['rnn_state_dict']['lstm.weight_hh_l0'].shape[1]
    out_features = sd['mdn_state_dict']['fc.weight'].shape[0]
    # out_features = K + 2 * K * z_dim + 2 (1 for done, 1 for reward)
    num_mixtures = (out_features - 2) // (1 + 2 * z_dim)
    return hidden_size, num_mixtures


class WorldModelPlayer:
    def __init__(self,
                 auto_ckpt         : str = "autoencoder_weights.pt",
                 rnn_ckpt          : str = "rnn_mdn.pt",
                 env_name          : str = "CarRacing-v3",
                 use_residual      : bool = True,
                 mode              : str = "dual",          # 'dual', 'imagined', 'real'
                 seed_type         : str = "real",          # 'real' (track start) or 'ones' (token)
                 skip_initial_steps: int = 30,              # bypass CarRacing camera zoom-in
                 deterministic     : bool = True,
                 tau               : float = 1.0,
                 target_fps        : int = 25,
                 device            : str = "cpu"
                 ):
        self.device = torch.device(device)
        self.mode = mode
        self.seed_type = seed_type
        self.skip_initial_steps = skip_initial_steps
        self.deterministic = deterministic
        self.tau = tau
        self.target_fps = target_fps
        self.env_name = env_name
        self.show_raw_cam = False

        script_dir = os.path.dirname(os.path.abspath(__file__))
        def resolve(p):
            if os.path.exists(p):
                return p
            cand = os.path.join(script_dir, p)
            if os.path.exists(cand):
                return cand
            return p

        auto_ckpt = resolve(auto_ckpt)
        rnn_ckpt  = resolve(rnn_ckpt)

        # 1. Transforms for CarRacing frames (crop bottom 12 dashboard pixels, scale to [0, 1], resize to 64x64)
        self.transforms = Compose.Compose([
            Compose.ToDtype(torch.float32),
            Compose.Lambda(lambda x: x / 255.0),
            Compose.Lambda(lambda x: x[:84].permute(2, 0, 1)),
            Compose.Resize((64, 64))
        ])

        # 2. Load VAE
        print(f"[INFO] Loading AutoEncoder from {auto_ckpt}...")
        self.vae = AutoEncoder(use_residual=use_residual).to(self.device)
        self.vae.load_weights(auto_ckpt)
        self.vae.eval()

        # 3. Load MDN-RNN
        print(f"[INFO] Loading RNN-MDN from {rnn_ckpt}...")
        hidden_size, num_mixtures = detect_architecture(rnn_ckpt)
        print(f"[INFO] Auto-detected architecture: hidden_size={hidden_size}, num_mixtures={num_mixtures}")
        self.rnn = RNNMDN(
            num_mixtures=num_mixtures,
            hidden_size=hidden_size,
            z_dim=32,
            action_dim=4,
            action_proj_dim=32
        ).to(self.device)
        self.rnn.load_weights(rnn_ckpt)
        self.rnn.eval()

        # 4. Initialize Gym Env
        print(f"[INFO] Creating {env_name} environment...")
        self.env = gym.make(env_name, render_mode="rgb_array")

        # 5. Pygame display initialization
        pygame.init()
        pygame.font.init()
        self.win_width = 960
        self.win_height = 580
        self.screen = pygame.display.set_mode((self.win_width, self.win_height))
        pygame.display.set_caption("World Models: Real vs Imagined Interactive Player")
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("DejaVu Sans, Arial, Helvetica", 17, bold=True)
        self.font_stat  = pygame.font.SysFont("DejaVu Sans, Courier, Arial", 13)
        self.font_small = pygame.font.SysFont("DejaVu Sans, Arial", 11)

        # 6. Episode State variables
        self.reset_all()

    def reset_all(self):
        """Resets both real environment and imagined world."""
        # 1. Reset real environment and skip camera zoom-in phase (30 frames)
        self.real_raw_obs, _ = self.env.reset()
        for _ in range(self.skip_initial_steps):
            self.real_raw_obs, _, _, _, _ = self.env.step(np.zeros(3, dtype=np.float32))

        self.real_step = 0
        self.real_cum_reward = 0.0
        self.real_reward = 0.0
        self.real_done = False
        self.real_trunc = False
        self.real_consec_neg_reward = 0

        # Encode initial real track observation
        with torch.no_grad():
            real_t = self.transforms(torch.from_numpy(self.real_raw_obs)).unsqueeze(0).to(self.device)
            self.real_z = self.vae.encode(real_t) # (1, 32)
            self.real_decoded = self.vae.decode(self.real_z) # (1, 3, 64, 64)

        # 2. Reset Imagined Environment (RNN hidden state and initial latent)
        self.imag_step = 0
        self.imag_cum_reward = 0.0
        self.imag_pred_reward = 0.0
        self.imag_done_prob = 0.0
        self.imag_is_done = False
        self.imag_consec_neg_reward = 0
        self.rnn_hidden = None

        with torch.no_grad():
            if self.seed_type == "ones":
                # Start token: encode solid ones tensor matching token collector
                ones_t = torch.ones((1, 3, 64, 64), dtype=torch.float32, device=self.device)
                self.imag_z = self.vae.encode(ones_t) # (1, 32)
            else:
                # Start directly from ground truth real track state
                self.imag_z = self.real_z.clone()

            self.imag_decoded = self.vae.decode(self.imag_z)

    @torch.no_grad()
    def step_imagined(self, action_4d: np.ndarray):
        """Advances the imagined world by 1 step using player action."""
        if self.imag_is_done:
            return

        curr_z = self.imag_z.view(1, 1, 32).to(self.device)
        curr_a = torch.from_numpy(action_4d).view(1, 1, 4).to(self.device)

        rnn_out, next_h = self.rnn.rnn(curr_z, curr_a, self.rnn_hidden)
        log_pi, mu, sigma, done_logit, pred_rew = self.rnn.mdn(rnn_out)

        B, L, K, z_dim = mu.shape

        if self.deterministic:
            best_k = torch.argmax(log_pi, dim=-1) # (1, 1)
            mu_k = torch.gather(mu, dim=2, index=best_k.unsqueeze(-1).unsqueeze(-1).expand(1, 1, 1, z_dim)).squeeze(2)
            next_z = mu_k.view(1, 32)
        else:
            pi = F.softmax(log_pi / max(self.tau, 1e-4), dim=-1)
            pi = torch.nan_to_num(pi, nan=1.0 / K)
            pi = pi.clamp(min=1e-6)
            pi = pi / pi.sum(dim=-1, keepdim=True)

            k = torch.multinomial(pi.reshape(-1, K), num_samples=1).view(1, 1, 1, 1)
            k = k.expand(1, 1, 1, z_dim)
            mu_k = torch.gather(mu, dim=2, index=k).squeeze(2)
            sigma_k = torch.gather(sigma, dim=2, index=k).squeeze(2)

            eps = torch.randn_like(mu_k)
            next_z = (mu_k + eps * sigma_k).view(1, 32)

        # Telemetry from MDN
        # Training scaled rewards by / 10; multiply by 10 to restore Gym scale
        pred_rew              = to_continuous(pred_rew,
                                              BIN_CENTERS).item()
        if pred_rew >= 0.0:
            pred_rew *= 10.0
        if pred_rew <= -0.9:
            pred_rew = -100.0
        self.imag_pred_reward = pred_rew
        self.imag_done_prob = torch.sigmoid(done_logit).item()

        # Track imagined consecutive negative reward for the 4th action dimension
        # On track: expected reward is around -0.4 (raw -0.04)
        # Off track in grass: reward drops to <= -0.8 (raw <= -0.08, hitting -1.0)
        is_off_track = (self.imag_pred_reward <= -0.75)
        if is_off_track:
            self.imag_consec_neg_reward += 1
        else:
            self.imag_consec_neg_reward = 0

        self.imag_is_done = (self.imag_done_prob > 0.5) or (self.imag_consec_neg_reward >= 200)
        self.imag_cum_reward += self.imag_pred_reward

        # Decode dreamed next latent to image
        self.imag_decoded = self.vae.decode(next_z)

        # Update state
        self.imag_z = next_z
        self.rnn_hidden = next_h
        self.imag_step += 1

    def step_real(self, action_3d: np.ndarray):
        """Advances the real Gymnasium CarRacing environment."""
        if not (self.real_done or self.real_trunc):
            obs, reward, done, trunc, _ = self.env.step(action_3d)
            self.real_raw_obs = obs
            self.real_reward = reward
            self.real_cum_reward += reward
            self.real_done = done
            self.real_trunc = trunc
            self.real_step += 1

            if reward < 0:
                self.real_consec_neg_reward += 1
            else:
                self.real_consec_neg_reward = 0

            # Encode with VAE and reconstruct
            with torch.no_grad():
                real_t = self.transforms(torch.from_numpy(self.real_raw_obs)).unsqueeze(0).to(self.device)
                self.real_z = self.vae.encode(real_t)
                self.real_decoded = self.vae.decode(self.real_z)

    def tensor_to_surface(self, tensor_img: torch.Tensor, size: Tuple[int, int]) -> pygame.Surface:
        """Converts (1, 3, 64, 64) tensor into a scaled pygame Surface."""
        img_np = tensor_img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        img_np = (img_np.clip(0, 1) * 255).astype(np.uint8)
        surf = pygame.image.frombuffer(img_np.tobytes(), (64, 64), 'RGB')
        return pygame.transform.scale(surf, size)

    def draw_bar(self, surf, x, y, w, h, value, min_val, max_val, color, bg_color=(40, 40, 40), label=""):
        """Draws a horizontal progress / meter bar."""
        pygame.draw.rect(surf, bg_color, (x, y, w, h), border_radius=3)
        clamped = max(min_val, min(max_val, value))
        pct = (clamped - min_val) / (max_val - min_val + 1e-6)
        bar_w = int(w * pct)
        if bar_w > 0:
            pygame.draw.rect(surf, color, (x, y, bar_w, h), border_radius=3)
        pygame.draw.rect(surf, (100, 100, 100), (x, y, w, h), 1, border_radius=3)
        if label:
            txt = self.font_small.render(f"{label}: {value:+.2f}", True, (220, 220, 220))
            surf.blit(txt, (x + w + 8, y - 2))

    def render_ui(self, steering: float, gas: float, brake: float):
        """Renders the side-by-side or single environment views and HUD overlay."""
        self.screen.fill((18, 20, 24))

        # Top Header Bar
        mode_color = (66, 165, 245) if self.mode == "dual" else ((102, 187, 106) if self.mode == "real" else (239, 83, 80))
        header_surf = self.font_title.render(f"WORLD MODELS PLAY  |  Mode: {self.mode.upper()}", True, mode_color)
        self.screen.blit(header_surf, (20, 12))

        sampling_info = "Deterministic (Argmax μ)" if self.deterministic else f"Stochastic (τ={self.tau:.2f})"
        seed_info = f"Seed: {self.seed_type.upper()}"
        fps_info = f"{int(self.clock.get_fps())} FPS"
        meta_surf = self.font_stat.render(f"{sampling_info}  |  {seed_info}  |  {fps_info}", True, (160, 165, 175))
        self.screen.blit(meta_surf, (self.win_width - meta_surf.get_width() - 20, 16))

        pygame.draw.line(self.screen, (35, 40, 50), (20, 42), (self.win_width - 20, 42), 1)

        # Viewport Dimensions
        if self.mode == "dual":
            panel_size = 384
            real_x = 40
            real_y = 55
            imag_x = 536
            imag_y = 55

            # 1. Left Viewport: Real World (VAE Reconstructed)
            real_surf = self.tensor_to_surface(self.real_decoded, (panel_size, panel_size))
            self.screen.blit(real_surf, (real_x, real_y))
            pygame.draw.rect(self.screen, (60, 65, 80), (real_x, real_y, panel_size, panel_size), 2, border_radius=4)

            # Left Label & Telemetry
            lbl_real = self.font_title.render("REAL ENVIRONMENT (VAE View)", True, (120, 220, 140))
            self.screen.blit(lbl_real, (real_x, real_y + panel_size + 10))

            t_step = self.font_stat.render(f"Step: {self.real_step:04d}", True, (200, 200, 200))
            t_rew  = self.font_stat.render(f"Step Reward: {self.real_reward:+.3f}", True, (255, 215, 0) if self.real_reward > 0 else (220, 80, 80))
            t_cum  = self.font_stat.render(f"Cumulative:  {self.real_cum_reward:+.1f}", True, (220, 220, 220))
            t_neg  = self.font_stat.render(f"Consec Neg:  {self.real_consec_neg_reward}/200", True, (180, 180, 180))

            self.screen.blit(t_step, (real_x, real_y + panel_size + 34))
            self.screen.blit(t_rew,  (real_x, real_y + panel_size + 52))
            self.screen.blit(t_cum,  (real_x + 160, real_y + panel_size + 34))
            self.screen.blit(t_neg,  (real_x + 160, real_y + panel_size + 52))

            # Status Badge
            status_text = "DONE" if self.real_done else ("TRUNC" if self.real_trunc else "ACTIVE")
            status_color = (239, 83, 80) if (self.real_done or self.real_trunc) else (102, 187, 106)
            s_badge = self.font_stat.render(f"Status: {status_text}", True, status_color)
            self.screen.blit(s_badge, (real_x + 280, real_y + panel_size + 34))

            # Inset Picture-in-Picture of Raw Gym Camera
            if self.show_raw_cam:
                raw_cam = pygame.transform.scale(
                    pygame.image.frombuffer(self.real_raw_obs.tobytes(), (96, 96), 'RGB'),
                    (96, 96)
                )
                self.screen.blit(raw_cam, (real_x + panel_size - 100, real_y + 4))
                pygame.draw.rect(self.screen, (255, 255, 255), (real_x + panel_size - 100, real_y + 4, 96, 96), 1)

            # 2. Right Viewport: Imagined World (M-Model Hallucination)
            imag_surf = self.tensor_to_surface(self.imag_decoded, (panel_size, panel_size))
            self.screen.blit(imag_surf, (imag_x, imag_y))
            pygame.draw.rect(self.screen, (90, 60, 120), (imag_x, imag_y, panel_size, panel_size), 2, border_radius=4)

            lbl_imag = self.font_title.render("IMAGINED WORLD (M-Model Dream)", True, (200, 140, 255))
            self.screen.blit(lbl_imag, (imag_x, imag_y + panel_size + 10))

            i_step = self.font_stat.render(f"Step: {self.imag_step:04d}", True, (200, 200, 200))
            i_rew  = self.font_stat.render(f"Pred Reward: {self.imag_pred_reward:+.3f}", True, (255, 215, 0) if self.imag_pred_reward > 0 else (220, 80, 80))
            i_cum  = self.font_stat.render(f"Cumulative:  {self.imag_cum_reward:+.1f}", True, (220, 220, 220))
            d_pct  = self.imag_done_prob * 100.0
            d_col  = (239, 83, 80) if d_pct > 50 else ((255, 180, 50) if d_pct > 15 else (102, 187, 106))
            i_done = self.font_stat.render(f"Pred Done:   {d_pct:4.1f}%", True, d_col)
            i_neg  = self.font_stat.render(f"Consec Neg:  {self.imag_consec_neg_reward}/200", True, (180, 180, 180))

            self.screen.blit(i_step, (imag_x, imag_y + panel_size + 34))
            self.screen.blit(i_rew,  (imag_x, imag_y + panel_size + 52))
            self.screen.blit(i_cum,  (imag_x + 160, imag_y + panel_size + 34))
            self.screen.blit(i_done, (imag_x + 160, imag_y + panel_size + 52))

            z_norm = self.imag_z.norm().item()
            t_norm = self.font_stat.render(f"||z||: {z_norm:.1f}", True, (160, 160, 180))
            self.screen.blit(t_norm, (imag_x + 280, imag_y + panel_size + 34))
            self.screen.blit(i_neg,  (imag_x + 280, imag_y + panel_size + 52))

        else:
            # Single Viewport Mode (Centered)
            panel_size = 420
            px = (self.win_width - panel_size) // 2
            py = 55
            active_surf = self.tensor_to_surface(self.imag_decoded if self.mode == "imagined" else self.real_decoded, (panel_size, panel_size))
            self.screen.blit(active_surf, (px, py))
            border_col = (90, 60, 120) if self.mode == "imagined" else (60, 65, 80)
            pygame.draw.rect(self.screen, border_col, (px, py, panel_size, panel_size), 2, border_radius=4)

            title_text = "IMAGINED WORLD (M-Model Dream)" if self.mode == "imagined" else "REAL ENVIRONMENT (VAE View)"
            title_col = (200, 140, 255) if self.mode == "imagined" else (120, 220, 140)
            self.screen.blit(self.font_title.render(title_text, True, title_col), (px, py + panel_size + 10))

            if self.mode == "imagined":
                s1 = self.font_stat.render(f"Step: {self.imag_step:04d}   |   Pred Rew: {self.imag_pred_reward:+.3f}   |   Cum: {self.imag_cum_reward:+.1f}   |   Done: {self.imag_done_prob*100:.1f}%   |   Neg: {self.imag_consec_neg_reward}/200", True, (220, 220, 220))
                self.screen.blit(s1, (px, py + panel_size + 34))
            else:
                s1 = self.font_stat.render(f"Step: {self.real_step:04d}   |   Rew: {self.real_reward:+.3f}   |   Cum: {self.real_cum_reward:+.1f}   |   Consec Neg: {self.real_consec_neg_reward}/200", True, (220, 220, 220))
                self.screen.blit(s1, (px, py + panel_size + 34))

        # Bottom Action Gauges & Control Bar
        bar_y = self.win_height - 42
        pygame.draw.line(self.screen, (35, 40, 50), (20, bar_y - 10), (self.win_width - 20, bar_y - 10), 1)

        # Steering Meter: -1.0 to +1.0
        self.draw_bar(self.screen, 40, bar_y, 110, 12, steering, -1.0, 1.0, (70, 150, 250), label="Steer")
        # Gas Meter: 0.0 to 1.0
        self.draw_bar(self.screen, 240, bar_y, 70, 12, gas, 0.0, 1.0, (80, 220, 100), label="Gas")
        # Brake Meter: 0.0 to 1.0
        self.draw_bar(self.screen, 380, bar_y, 70, 12, brake, 0.0, 1.0, (250, 80, 80), label="Brake")

        # Controls Guide
        help_txt = "[W/A/S/D / Arrows]: Drive  |  [R]: Reset  |  [C]: Sync Dream to Real  |  [Tab]: Stoch/Det  |  [M]: Mode  |  [ESC]: Quit"
        self.screen.blit(self.font_small.render(help_txt, True, (150, 155, 165)), (480, bar_y - 1))

        pygame.display.flip()

    def run(self):
        """Main interactive game loop."""
        running = True
        print("\n" + "=" * 65)
        print(" WORLD MODELS INTERACTIVE PLAYER")
        print(" Controls:")
        print("   - Arrow Keys / W,A,S,D : Steer, Gas, Brake")
        print("   - R                    : Reset Episode (skips 30 initial frames)")
        print("   - C                    : Re-sync Imagined Dream to Real Track")
        print("   - Tab                  : Toggle Deterministic vs Stochastic")
        print("   - M                    : Toggle Mode (Dual / Imagined / Real)")
        print("   - O                    : Toggle Seed Token (Real Track / Ones)")
        print("   - V                    : Toggle Raw Camera Inset (Dual mode)")
        print("   - ESC                  : Quit")
        print("=" * 65 + "\n")

        while running:
            # 1. Event Handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.reset_all()
                    elif event.key == pygame.K_c:
                        # Re-sync imagined world to current real environment
                        self.imag_z = self.real_z.clone()
                        self.imag_decoded = self.real_decoded.clone()
                        self.imag_step = self.real_step
                        self.imag_cum_reward = self.real_cum_reward
                        self.imag_consec_neg_reward = self.real_consec_neg_reward
                        self.imag_is_done = False
                        self.rnn_hidden = None
                        print(f"[INFO] Re-synced imagined world to real track at step {self.real_step}!")
                    elif event.key == pygame.K_TAB:
                        self.deterministic = not self.deterministic
                    elif event.key == pygame.K_m:
                        modes = ["dual", "imagined", "real"]
                        self.mode = modes[(modes.index(self.mode) + 1) % len(modes)]
                    elif event.key == pygame.K_o:
                        self.seed_type = "ones" if self.seed_type == "real" else "real"
                        self.reset_all()
                    elif event.key == pygame.K_v:
                        self.show_raw_cam = not self.show_raw_cam

            # 2. Key Polling for Continuous Driving Actions
            keys = pygame.key.get_pressed()
            steering = 0.0
            gas = 0.0
            brake = 0.0

            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                steering -= 0.8
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                steering += 0.8
            if keys[pygame.K_UP] or keys[pygame.K_w]:
                gas = 0.8
            if keys[pygame.K_DOWN] or keys[pygame.K_s]:
                brake = 0.8

            action_3d = np.array([steering, gas, brake], dtype=np.float32)

            # 3. Environment Stepping
            if self.mode in ("dual", "real"):
                self.step_real(action_3d)

            if self.mode in ("dual", "imagined"):
                # Imagined world uses its own off-track counter for the 4th action dimension
                imag_act_4d = np.array([
                    steering,
                    gas,
                    brake,
                    min(self.imag_consec_neg_reward / 200.0, 1.0)
                ], dtype=np.float32)
                self.step_imagined(imag_act_4d)

            # 4. Render UI
            self.render_ui(steering, gas, brake)
            self.clock.tick(self.target_fps)

        self.env.close()
        pygame.quit()
        print("[INFO] Player closed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive Playable World Models Environment")
    parser.add_argument("--mode", type=str, default="dual", choices=["dual", "imagined", "real"],
                        help="Display mode: 'dual' (side-by-side comparison), 'imagined' (pure dream), 'real' (gym only)")
    parser.add_argument("--auto-ckpt", type=str, default="autoencoder_weights.pt",
                        help="Path to AutoEncoder checkpoint")
    parser.add_argument("--rnn-ckpt", type=str, default="rnn_mdn.pt",
                        help="Path to RNN-MDN checkpoint")
    parser.add_argument("--env-name", type=str, default="CarRacing-v3",
                        help="Gymnasium environment name (default: CarRacing-v3)")
    parser.add_argument("--seed-type", type=str, default="real", choices=["real", "ones"],
                        help="Initial imagined seed token: 'real' (real track reset) or 'ones' (token)")
    parser.add_argument("--skip-steps", type=int, default=30,
                        help="Initial dummy steps to skip on reset to bypass zoom-in camera (default: 30)")
    parser.add_argument("--use-residual", action="store_true", default=True,
                        help="Use residual connections in AutoEncoder")
    parser.add_argument("--no-residual", dest="use_residual", action="store_false",
                        help="Disable residual connections in AutoEncoder")
    parser.add_argument("--stochastic", dest="deterministic", action="store_false", default=True,
                        help="Use stochastic temperature sampling instead of deterministic argmax")
    parser.add_argument("--tau", type=float, default=1.0,
                        help="Sampling temperature for stochastic mode (default: 1.0)")
    parser.add_argument("--fps", type=int, default=25,
                        help="Target frame rate (default: 25 FPS)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Compute device ('cuda' or 'cpu')")

    args = parser.parse_args()

    # Resolve relative paths relative to script location if needed
    script_dir = os.path.dirname(os.path.abspath(__file__))
    def resolve(p):
        if os.path.exists(p):
            return p
        cand = os.path.join(script_dir, p)
        if os.path.exists(cand):
            return cand
        return p

    args.auto_ckpt = resolve(args.auto_ckpt)
    args.rnn_ckpt  = resolve(args.rnn_ckpt)

    player = WorldModelPlayer(
        auto_ckpt          = args.auto_ckpt,
        rnn_ckpt           = args.rnn_ckpt,
        env_name           = args.env_name,
        use_residual       = args.use_residual,
        mode               = args.mode,
        seed_type          = args.seed_type,
        skip_initial_steps = args.skip_steps,
        deterministic      = args.deterministic,
        tau                = args.tau,
        target_fps         = args.fps,
        device             = args.device
    )
    player.run()
