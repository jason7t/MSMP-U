"""PQ, PC, F1* and F1 against the fraction of comparisons (one panel each)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito blue / vermillion (colour-blind safe); marker and line style differ as well
STYLE = {
    "msmp+": dict(color="#0072B2", marker="o", linestyle="--", label="MSMP+"),
    "msmp+u": dict(color="#D55E00", marker="s", linestyle="-", label="MSMP+U"),
}
PANELS = [("pc", "Pair completeness"), ("pq", "Pair quality"),
          ("f1_star", "$F_1^*$ (LSH)"), ("f1", "$F_1$ (after MSM)")]


def plot_metrics(summary, path_stem):
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.6), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), PANELS):
        for method in sorted({r["method"] for r in summary}):
            pts = sorted((r for r in summary if r["method"] == method), key=lambda r: r["fraction"])
            ax.plot([p["fraction"] for p in pts], [p[key] for p in pts], linewidth=1.5, markersize=3,
                    **STYLE.get(method, dict(label=method)))
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Fraction of comparisons")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)
