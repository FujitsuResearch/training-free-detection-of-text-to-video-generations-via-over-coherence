#!/usr/bin/env python3
import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_criterion_boxplot(
    csv_path,
    value_col="subdiag_1_switch",
    variant="clean",
    required_fps=8,
    out_path=None,
    show=True,
    order=None,
):
    """
    Plot boxplot for criterion values grouped by model (gens) and VF Real (reals).
    """
    df = pd.read_csv(csv_path)

    if variant is not None:
        df = df[df["variant"] == variant]
    if required_fps is not None:
        df = df[df["required_fps"] == float(required_fps)]

    def _group_label(row):
        if int(row["label"]) == 0:
            return "VF Real"
        m = str(row["model"]) if pd.notna(row["model"]) else ""
        if m.strip():
            return m.strip()
        return str(row["benchmark"])

    df = df.copy()
    df["group"] = df.apply(_group_label, axis=1)

    if order is not None:
        present = [g for g in order if g in set(df["group"])]
        rest = [g for g in df["group"].unique().tolist() if g not in present]
        order = present + rest
    else:
        order = df["group"].unique().tolist()

    summary = (
        df.groupby("group", dropna=False)[value_col]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reindex(order)
    )
    print("\nGroup summary for", value_col)
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    sns.set(style="whitegrid", context="talk")
    fig_w = max(4.2, 1.1 * max(1, len(order)))
    plt.figure(figsize=(fig_w, 4.2))
    ax = sns.boxplot(
        data=df,
        x="group",
        y=value_col,
        hue="group",
        palette="pastel",
        order=order,
        legend=False,
        showfliers=False,
    )
    ax.set_title(r"$S_T$ (ours)")
    ax.set_xlabel("")
    ax.set_ylabel("Value")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=200)
    if show:
        plt.show()
    return ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to results CSV")
    ap.add_argument("--value-col", default="subdiag_1_switch")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--required-fps", type=float, default=8)
    ap.add_argument("--out", default=None, help="Optional output image path")
    ap.add_argument("--no-show", action="store_true", help="Do not show interactive window")
    ap.add_argument("--order", default=None, help="Comma list of group order")
    args = ap.parse_args()

    order = None
    if args.order:
        order = [s.strip() for s in args.order.split(",") if s.strip()]

    plot_criterion_boxplot(
        csv_path=args.csv,
        value_col=args.value_col,
        variant=args.variant,
        required_fps=args.required_fps,
        out_path=args.out,
        show=not args.no_show,
        order=order,
    )


if __name__ == "__main__":
    main()
