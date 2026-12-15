"""Diagnostic charts and non-destructive image contact sheets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from .validate_cyrillic import on_white_background

BLUE = "#205988"
TEAL = "#00796E"
RED = "#B33722"


def quality_distributions(
    images: list[dict], sources: list[dict], split: str
) -> Figure:
    """Plot native-resolution distributions and leading filename families."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    fig.suptitle(f"{split}  /  Свойства исходных изображений", weight="bold")
    labels = {
        "aspect": "Ширина / высота",
        "brightness": "Яркость, 0–255",
        "contrast": "Контраст, СКО",
        "laplacian_var": "log₁₀(1 + дисперсия Лапласа)",
        "noise": "Оценка шума",
    }
    for ax, (key, title) in zip(axes.flat, labels.items()):
        x = np.array([float(r[key]) for r in images])
        if key == "laplacian_var":
            x = np.log10(1 + x)
        ax.hist(x, bins=40, color=BLUE, log=True)
        ax.axvline(np.median(x), color=RED, linestyle="--", label="Медиана")
        ax.set(title=title, ylabel="Частота (лог.)")
        ax.grid(axis="y", alpha=0.15)
    axes[0, 0].legend()
    top = sources[:8][::-1]
    axes[1, 2].barh(
        [r["prefix"] for r in top], [100 * float(r["share"]) for r in top], color=TEAL
    )
    axes[1, 2].set(title="Крупнейшие префиксы", xlabel="Доля изображений, %")
    return fig


def frequencies(rows: list[dict], split: str) -> Figure:
    """Show positive frequencies on a log axis while marking unseen symbols."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 5), layout="constrained")
    fig.suptitle(f"{split}  /  Частота символов  ·  ␣ означает пробел", weight="bold")
    for ax, part in zip(axes, np.array_split(rows, 2)):
        counts = [r["count"] for r in part]
        ax.bar(range(len(part)), counts, color=[BLUE if n else RED for n in counts])
        ax.set_xticks(range(len(part)), [r["char"].replace(" ", "␣") for r in part])
        for i, n in enumerate(counts):
            if n == 0:
                ax.text(i, 0.9, "0", ha="center", color=RED, fontsize=9)
        ax.set(
            ylim=(0.5, max(4, max(counts) * 1.6)), yscale="log", ylabel="Частота (лог.)"
        )
        ax.grid(axis="y", alpha=0.2)
    return fig


def contact_sheet(
    folder: Path, items: list[tuple[str, str, str]], title: str
) -> Figure:
    """Show (filename, caption, rotation) rows, rendering only in memory."""
    rows = (len(items) + 1) // 2
    fig, axes = plt.subplots(
        rows, 2, figsize=(11, 2.1 * rows + 0.5), squeeze=False, layout="constrained"
    )
    fig.suptitle(f"{folder.name}  /  {title}", weight="bold")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, label, rotation) in zip(axes.flat, items):
        with Image.open(folder / name) as image:
            rgb = on_white_background(image)
            if rotation in ("cw", "ccw"):
                rgb = rgb.transpose(
                    Image.Transpose.ROTATE_270
                    if rotation == "cw"
                    else Image.Transpose.ROTATE_90
                )
            ax.imshow(rgb)
        ax.set_title(f"{name}   ·   {label}", fontsize=9, color=BLUE, wrap=True)
    return fig
