"""
Make README figures from the saved results CSVs.

Outputs (results/figures/):
- fig1_overall.png              AUROC per evaluation set + false positive rate (familiar vs unseen domains)
- fig2_length.png               AUROC + false positive rate by text length
- fig3_generator.png            detection rate per AI generator
- fig4_ood_false_positives.png  human false positive rate per OOD domain
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

MODELS = ["tfidf_lr", "distilbert"]
LABELS = {"tfidf_lr": "TF-IDF + LogReg", "distilbert": "DistilBERT"}
COLORS = {"tfidf_lr": "#257de0", "distilbert": "#f47230"}  # validated pair (CVD-safe)

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

LENGTH_ORDER = ["1-25", "26-50", "51-100", "101-200", "201-400", "400+"]
EVAL_ORDER = ["test", "ood_gpt4", "ood_gpt4_para", "ood_human_para"]
EVAL_LABELS = {
    "test": "In-distribution\ntest",
    "ood_gpt4": "Unseen model\n(GPT-4)",
    "ood_gpt4_para": "GPT-4\nparaphrased",
    "ood_human_para": "Human text\nAI-paraphrased",
}
OOD_DOMAIN_LABELS = {"cnn": "CNN news", "dialogsum": "Dialogues", "imdb": "IMDb reviews", "pubmed": "PubMed"}


def style(ax, title=None, ylabel=None, title_pad=10):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=title_pad)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def grouped_bars(ax, categories, values_by_model, value_fmt="{:.2f}", width=0.36):
    x = np.arange(len(categories))
    gap = 0.02
    for i, model in enumerate(MODELS):
        offset = (i - 0.5) * (width + gap)
        bars = ax.bar(x + offset, values_by_model[model], width,
                      color=COLORS[model], label=LABELS[model], edgecolor="white", linewidth=1)
        for bar, v in zip(bars, values_by_model[model]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                    value_fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(categories)


def chance_handle():
    return Line2D([0], [0], color=INK_2, linewidth=0.8, linestyle="--", label="Chance (0.5)")


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


def fig1_overall():
    m = pd.read_csv(RESULTS_DIR / "metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2, 1]})

    # Left: AUROC on every evaluation set
    ax = axes[0]
    vals = {mod: m[m["model"] == mod].set_index("eval_set").loc[EVAL_ORDER, "auroc"].values
            for mod in MODELS}
    grouped_bars(ax, [EVAL_LABELS[e] for e in EVAL_ORDER], vals)
    ax.axhline(0.5, color=INK_2, linewidth=0.8, linestyle="--")
    ax.set_ylim(0, 1.08)
    style(ax, "Ranking ability (AUROC, higher is better)", "AUROC")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [chance_handle()], frameon=False, fontsize=9, loc="upper right")

    # Right: false positive rate, familiar vs unseen domains
    # (all three OOD sets share the same human texts, so their FPR is identical)
    ax = axes[1]
    fpr = {mod: [
        m[(m["model"] == mod) & (m["eval_set"] == "test")]["fpr"].iloc[0],
        m[(m["model"] == mod) & (m["eval_set"] == "ood_gpt4")]["fpr"].iloc[0],
    ] for mod in MODELS}
    grouped_bars(ax, ["Familiar domains\n(test)", "Unseen domains\n(OOD)"], fpr, width=0.34)
    ax.set_ylim(0, 1.08)
    style(ax, "Human texts flagged as AI (lower is better)", "False positive rate")

    save(fig, "fig1_overall.png")


def fig2_length():
    d = pd.read_csv(RESULTS_DIR / "error_by_length.csv")
    d["length_bin"] = d["length_bin"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(LENGTH_ORDER))
    for ax, metric, title, ylabel in [
        (axes[0], "auroc", "AUROC by text length", "AUROC"),
        (axes[1], "fpr", "False positive rate by text length", "False positive rate"),
    ]:
        for model in MODELS:
            vals = d[d["model"] == model].set_index("length_bin").loc[LENGTH_ORDER, metric].values
            ax.plot(x, vals, color=COLORS[model], linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(LABELS[model], (x[-1], vals[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(LENGTH_ORDER)
        ax.set_xlabel("Text length (words)", color=INK_2, fontsize=9)
        ax.set_xlim(-0.3, len(LENGTH_ORDER) - 0.3 + 1.2)
        ax.set_ylim(0, 1.05)
        style(ax, title, ylabel)
    axes[0].axhline(0.5, color=INK_2, linewidth=0.8, linestyle="--")
    axes[0].text(len(LENGTH_ORDER) - 0.7, 0.51, "chance", color=INK_2, fontsize=8,
                 ha="left", va="bottom")
    save(fig, "fig2_length.png")


def fig3_generator():
    d = pd.read_csv(RESULTS_DIR / "error_by_generator.csv")
    pivot = d.pivot(index="generator", columns="model", values="recall_ai")[MODELS]
    pivot = pivot.sort_values("distilbert", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 9))
    y = np.arange(len(pivot))
    h = 0.38
    for i, model in enumerate(MODELS):
        ax.barh(y + (i - 0.5) * (h + 0.02), pivot[model].values, h,
                color=COLORS[model], label=LABELS[model], edgecolor="white", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of this generator's texts detected as AI", color=INK_2, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.set_title("Detection rate by AI generator (hardest at the top)",
                 color=INK, fontsize=11, loc="left", pad=30)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, "fig3_generator.png")


def fig4_ood_false_positives():
    d = pd.read_csv(RESULTS_DIR / "error_ood_by_domain.csv")
    d = d[d["subset"] == "human"]
    metrics = pd.read_csv(RESULTS_DIR / "metrics.csv")

    domains = list(OOD_DOMAIN_LABELS)
    cats = [OOD_DOMAIN_LABELS[x] for x in domains]
    vals = {mod: d[d["model"] == mod].set_index("domain").loc[domains, "share_flagged_ai"].values
            for mod in MODELS}

    fig, ax = plt.subplots(figsize=(8, 4.2))

    ref_handles = []
    for model in MODELS:
        ref = metrics[(metrics["model"] == model) & (metrics["eval_set"] == "test")]["fpr"].iloc[0]
        ax.axhline(ref, color=COLORS[model], linewidth=1.2, linestyle="--", zorder=1)
        ref_handles.append(Line2D([0], [0], color=COLORS[model], linewidth=1.2, linestyle="--",
                                  label=f"{LABELS[model]} on familiar domains ({ref:.2f})"))

    grouped_bars(ax, cats, vals)

    ax.set_ylim(0, 1.08)
    style(ax, "Human texts wrongly flagged as AI, by unseen domain", "False positive rate")
    bar_handles, _ = ax.get_legend_handles_labels()
    bar_handles = [h for h in bar_handles if not isinstance(h, Line2D)]
    ax.legend(handles=bar_handles + ref_handles, frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "fig4_ood_false_positives.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Making figures ...")
    fig1_overall()
    fig2_length()
    fig3_generator()
    fig4_ood_false_positives()
    print(f"Done -> {FIG_DIR}")


if __name__ == "__main__":
    main()