"""Draw the two paper figures from the released test scores."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK = "#1f1f1f"
MUTED = "#5c5c5c"
LINE = "#2f2f2f"
FILL = "#f4f4f4"
ROUTE = "#2f5d8a"
AMOUNT = "#b85c38"


def _box(ax, x, y, w, h, text, *, fill=FILL):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=0.9,
        edgecolor=LINE,
        facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, color=INK, linespacing=1.25)


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color=LINE,
            shrinkA=0,
            shrinkB=0,
        )
    )


def draw_boundary():
    fig, ax = plt.subplots(figsize=(6.5, 4.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.28, 0.86, 0.44, 0.11, "Public case\nno gold category or component")

    _box(ax, 0.03, 0.58, 0.28, 0.16, "Classify-only\ncategory and component\nfor every line")
    _box(ax, 0.36, 0.58, 0.28, 0.16, "Full decision\nroute, amounts,\nand line status")
    _box(ax, 0.69, 0.58, 0.28, 0.16, "Tool-using agent\ncall the fold, or\nsubmit a decision")

    _box(ax, 0.03, 0.32, 0.28, 0.14, "Fold\namounts, status,\nand route")
    _box(ax, 0.36, 0.32, 0.28, 0.14, "Emitted decision\nrepair may rewrite\nthe same fields")
    _box(ax, 0.69, 0.32, 0.28, 0.14, "Returned prediction\nfold result or\nthe submitted decision")

    _box(
        ax,
        0.10,
        0.04,
        0.80,
        0.16,
        "Field score\nroute   ·   approved amount   ·   line status\nidentity   ·   illegal auto-approval",
        fill="#ececec",
    )

    _arrow(ax, (0.50, 0.86), (0.17, 0.74))
    _arrow(ax, (0.50, 0.86), (0.50, 0.74))
    _arrow(ax, (0.50, 0.86), (0.83, 0.74))
    _arrow(ax, (0.17, 0.58), (0.17, 0.46))
    _arrow(ax, (0.50, 0.58), (0.50, 0.46))
    _arrow(ax, (0.83, 0.58), (0.83, 0.46))
    _arrow(ax, (0.17, 0.32), (0.32, 0.19))
    _arrow(ax, (0.50, 0.32), (0.50, 0.19))
    _arrow(ax, (0.83, 0.32), (0.68, 0.19))

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "emission_boundary.pdf")
    fig.savefig(OUT / "emission_boundary.png", dpi=180)
    plt.close(fig)


def draw_split():
    arms = ["Classify-only", "Full decision", "Agent"]
    panels = [
        (
            "Claude Haiku 4.5",
            [451 / 464, 419 / 464, 453 / 464],
            [438 / 461, 353 / 458, 434 / 461],
        ),
        (
            "GPT-6 Luna",
            [463 / 464, 463 / 464, 464 / 464],
            [459 / 461, 457 / 461, 461 / 461],
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.35), sharey=True)
    width = 0.36
    xs = range(len(arms))

    for ax, (title, route, amount) in zip(axes, panels):
        route_x = [x - width / 2 for x in xs]
        amount_x = [x + width / 2 for x in xs]
        ax.bar(route_x, [v * 100 for v in route], width, color=ROUTE, label="Route")
        ax.bar(amount_x, [v * 100 for v in amount], width, color=AMOUNT, label="Approved amount")
        ax.set_title(title, fontsize=10, color=INK, pad=8)
        ax.set_xticks(list(xs), arms, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#b0b0b0")
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Percent of scored claims", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "route_vs_amount.pdf")
    fig.savefig(OUT / "route_vs_amount.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw_boundary()
    draw_split()
