from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate and plot layer-wise comparison CSV output.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    required = {"sample", "layer", "cumulative_relative_l2", "local_relative_l2", "cumulative_cosine_similarity"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = args.output or args.csv.parent
    out.mkdir(parents=True, exist_ok=True)
    grouped = data.groupby("layer", as_index=False).agg(
        cumulative_relative_l2_mean=("cumulative_relative_l2", "mean"),
        cumulative_relative_l2_std=("cumulative_relative_l2", "std"),
        local_relative_l2_mean=("local_relative_l2", "mean"),
        local_relative_l2_std=("local_relative_l2", "std"),
        cumulative_cosine_mean=("cumulative_cosine_similarity", "mean"),
    ).fillna(0.0)
    grouped.to_csv(out / "layer_summary.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(grouped["layer"], grouped["cumulative_relative_l2_mean"], label="Cumulative drift")
    axes[0].fill_between(grouped["layer"], grouped["cumulative_relative_l2_mean"] - grouped["cumulative_relative_l2_std"], grouped["cumulative_relative_l2_mean"] + grouped["cumulative_relative_l2_std"], alpha=0.2)
    axes[0].plot(grouped["layer"], grouped["local_relative_l2_mean"], label="Local block sensitivity")
    axes[0].set_ylabel("Relative L2 error")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(grouped["layer"], grouped["cumulative_cosine_mean"], color="tab:green")
    axes[1].set_xlabel("Decoder block")
    axes[1].set_ylabel("Cumulative cosine similarity")
    axes[1].set_ylim(-1.02, 1.02)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Layer-wise quantization error and propagation")
    fig.tight_layout()
    fig.savefig(out / "layer_error.png", dpi=180)
    plt.close(fig)
    print(f"Saved summary and plot to {out}")


if __name__ == "__main__":
    main()
