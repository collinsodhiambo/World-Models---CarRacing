import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(file_path: Path) -> list[dict]:
    records = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[WARN]: Skipping malformed JSON on line {line_num}: {exc}")
    return records


def main():
    parser = argparse.ArgumentParser(description="Plot PPO metrics from metrics.jsonl")
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("metrics.jsonl"),
        help="Path to metrics.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("training_metrics.png"),
        help="Output image path",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plot without opening an interactive window (useful on headless/SSH)",
    )
    args = parser.parse_args()

    if not args.file.exists():
        raise FileNotFoundError(f"Metrics file not found: {args.file}")

    records = load_metrics(args.file)
    if not records:
        print("[INFO]: No records found in metrics.jsonl.")
        return

    steps = np.arange(len(records))

    def series(key: str, default=np.nan):
        vals = []
        for r in records:
            v = r.get(key, default)
            vals.append(np.nan if v is None else float(v))
        return np.array(vals, dtype=np.float64)

    avg_r100 = series("avg_reward_100")
    roll_r = series("rollout_mean_reward")
    entropy = series("entropy")
    grad_norm = series("grad_norm_pre_clip")
    lp_min = series("log_prob_min")
    lp_max = series("log_prob_max")
    v_loss = series("value_loss")
    approx_kl = series("approx_kl")

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    fig.suptitle(f"PPO Training Diagnostics ({len(records)} logged epochs)", fontsize=13)

    # 1. Rewards
    ax = axes[0, 0]
    ax.plot(steps, avg_r100, label="Avg Reward (last 100)", linewidth=2)
    ax.plot(steps, roll_r, label="Rollout Mean Reward", alpha=0.75)
    ax.set_title("Episodic Returns")
    ax.set_ylabel("Return")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Entropy
    ax = axes[0, 1]
    ax.plot(steps, entropy, color="tab:green", label="Entropy")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Policy Entropy")
    ax.set_ylabel("Entropy")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Gradient Norm
    ax = axes[1, 0]
    ax.plot(steps, grad_norm, color="tab:red", label="Pre-clip Grad Norm")
    ax.set_title("Gradient Norm (Pre-Clip)")
    ax.set_ylabel("Norm")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Log Prob Bounds
    ax = axes[1, 1]
    ax.plot(steps, lp_max, color="tab:orange", label="log_prob max")
    ax.plot(steps, lp_min, color="tab:purple", label="log_prob min")
    ax.set_title("Rollout Log-Prob Range")
    ax.set_ylabel("log_prob")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 5. Value Loss
    ax = axes[2, 0]
    ax.plot(steps, v_loss, color="tab:brown", label="Value Loss")
    ax.set_title("Value Loss (Normalized Targets)")
    ax.set_xlabel("Logged Epoch Index")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 6. Approx KL
    ax = axes[2, 1]
    ax.plot(steps, approx_kl, color="tab:cyan", label="Approx KL")
    ax.set_title("Approximate KL Divergence")
    ax.set_xlabel("Logged Epoch Index")
    ax.set_ylabel("KL")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.savefig(args.out, dpi=150)
    print(f"[INFO]: Saved plot to {args.out}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
