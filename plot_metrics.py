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


def collect_layer_series(
    records: list[dict],
    group_key: str,
    include_bias: bool = False,
) -> dict[str, np.ndarray]:
    """Extracts {layer_name: 1D numpy array} across all records for a nested dict key."""
    layer_names: list[str] = []
    seen = set()
    for r in records:
        d = r.get(group_key)
        if isinstance(d, dict):
            for k in d:
                if not include_bias and k.endswith(".bias"):
                    continue
                if k not in seen:
                    seen.add(k)
                    layer_names.append(k)

    out: dict[str, np.ndarray] = {}
    for name in layer_names:
        vals = []
        for r in records:
            d = r.get(group_key)
            if isinstance(d, dict) and name in d and d[name] is not None:
                vals.append(float(d[name]))
            else:
                vals.append(np.nan)
        out[name] = np.array(vals, dtype=np.float64)
    return out


def plot_layer_group(
    ax,
    steps: np.ndarray,
    series_dict: dict[str, np.ndarray],
    title: str,
    ylabel: str,
    log_scale: bool = False,
    xlabel: str | None = None,
) -> None:
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)

    if not series_dict:
        ax.text(
            0.5,
            0.5,
            "No layer metrics logged yet",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="gray",
        )
        return

    for name, vals in series_dict.items():
        clean_label = name.removesuffix(".weight")
        ax.plot(steps, vals, label=clean_label, linewidth=1.6, alpha=0.9)

    if log_scale:
        ax.set_yscale("log")

    ncol = 2 if len(series_dict) > 4 else 1
    ax.legend(fontsize=8, ncol=ncol, loc="best")


def main():
    parser = argparse.ArgumentParser(description="Plot PPO and per-layer metrics from metrics.jsonl")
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
        "--mode",
        choices=["rms", "l2"],
        default="rms",
        help="Norm type for per-layer charts: 'rms' (size-normalized) or 'l2' (default: rms)",
    )
    parser.add_argument(
        "--log-scale",
        action="store_true",
        help="Use log scale on y-axis for per-layer charts",
    )
    parser.add_argument(
        "--include-bias",
        action="store_true",
        help="Include .bias parameters in weight and gradient charts",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plot without opening an interactive window",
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

    act_series = collect_layer_series(records, f"act_{args.mode}", include_bias=True)
    weight_series = collect_layer_series(records, f"weight_{args.mode}", include_bias=args.include_bias)
    grad_series = collect_layer_series(records, f"grad_{args.mode}", include_bias=args.include_bias)

    fig, axes = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)
    fig.suptitle(f"PPO Training & Layer Diagnostics ({len(records)} logged epochs)", fontsize=14)

    # Row 1: Rewards, Entropy, Approx KL
    ax = axes[0, 0]
    ax.plot(steps, avg_r100, label="Avg Reward (last 100)", linewidth=2)
    ax.plot(steps, roll_r, label="Rollout Mean Reward", alpha=0.75)
    ax.set_title("Episodic Returns")
    ax.set_ylabel("Return")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(steps, entropy, color="tab:green", label="Entropy")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Policy Entropy")
    ax.set_ylabel("Entropy")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 2]
    ax.plot(steps, approx_kl, color="tab:cyan", label="Approx KL")
    ax.set_title("Approximate KL Divergence")
    ax.set_ylabel("KL")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Row 2: Value Loss, Log-Prob Bounds, Total Pre-Clip Grad Norm
    ax = axes[1, 0]
    ax.plot(steps, v_loss, color="tab:brown", label="Value Loss")
    ax.set_title("Value Loss (Normalized Targets)")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(steps, lp_max, color="tab:orange", label="log_prob max")
    ax.plot(steps, lp_min, color="tab:purple", label="log_prob min")
    ax.set_title("Rollout Log-Prob Range")
    ax.set_ylabel("log_prob")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 2]
    ax.plot(steps, grad_norm, color="tab:red", label="Total Pre-clip Grad Norm")
    ax.set_title("Total Gradient Norm (Pre-Clip)")
    ax.set_ylabel("L2 Norm")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Row 3: Chunked Per-Layer Activations, Weights, and Gradients
    unit_label = args.mode.upper()
    plot_layer_group(
        axes[2, 0],
        steps,
        act_series,
        title=f"Layer Activations ({unit_label})",
        ylabel=f"Activation {unit_label}",
        log_scale=args.log_scale,
        xlabel="Logged Epoch Index",
    )
    plot_layer_group(
        axes[2, 1],
        steps,
        weight_series,
        title=f"Layer Weights ({unit_label})",
        ylabel=f"Weight {unit_label}",
        log_scale=args.log_scale,
        xlabel="Logged Epoch Index",
    )
    plot_layer_group(
        axes[2, 2],
        steps,
        grad_series,
        title=f"Layer Gradients Pre-Clip ({unit_label})",
        ylabel=f"Gradient {unit_label}",
        log_scale=args.log_scale,
        xlabel="Logged Epoch Index",
    )

    plt.savefig(args.out, dpi=150)
    print(f"[INFO]: Saved plot to {args.out}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
