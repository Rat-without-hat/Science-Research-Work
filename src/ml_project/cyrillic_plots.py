"""Diagnostic figures for one split of the Cyrillic Handwriting Dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image

BLUE = "#205988"
TEAL = "#00796E"
RED = "#B33722"


def distributions(data: dict[str, np.ndarray], split: str) -> Figure:
    """Compare discrete frequencies, Tukey boxes and exact cumulative shares."""
    fig, axes = plt.subplots(
        3, 3, figsize=(12, 6.7), height_ratios=(3, 1, 3), layout="constrained"
    )
    fig.suptitle(f"{split}  /  Текстовые аннотации", weight="bold", fontsize=15)
    for col, (key, title) in enumerate(
        [("chars", "Символы"), ("words", "Слова"), ("repeats", "Соседние повторы")]
    ):
        values = data[key]
        x, counts = np.unique(values, return_counts=True)
        hist, box, cdf = axes[:, col]
        hist.set_title(title, weight="bold", pad=10)
        hist.hist(
            values,
            bins=np.arange(x.min(), x.max() + 2) - 0.5,
            color=BLUE,
            rwidth=0.86,
            log=True,
        )
        hist.set_ylim(bottom=0.7)
        box.boxplot(
            values,
            orientation="horizontal",
            widths=0.55,
            patch_artist=True,
            boxprops={"facecolor": "#B8DCEB"},
            medianprops={"color": RED, "linewidth": 2},
            flierprops={"markersize": 3, "markeredgecolor": BLUE},
        )
        box.set_yticks([])
        cdf.step(
            [x[0] - 1, *x, x[-1] + 1],
            [0, *np.cumsum(counts) / len(values), 1],
            where="post",
            color=TEAL,
            lw=2,
        )
        cdf.set_ylim(-0.04, 1.05)
        cdf.yaxis.set_major_formatter(PercentFormatter(1))
        for ax in (hist, box, cdf):
            ax.set_xlim(x.min() - 0.6, x.max() + 0.6)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.grid(axis="x" if ax is box else "y", alpha=0.2)
            ax.set_axisbelow(True)
    for ax, label in zip(
        axes[:, 0], ["Частота (лог.)", "Box Plot", "CDF  ·  доля ≤ x"]
    ):
        ax.set_ylabel(label)
    return fig


def width_relation(
    data: dict[str, np.ndarray], profile: list[dict], split: str, target: int
) -> Figure:
    """Show all observations and binned conditional quantiles."""
    x, y = data["scaled_width"], data["chars"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    fig.suptitle(
        f"{split}  /  Длина текста при высоте {target} px", weight="bold", fontsize=15
    )
    mesh = left.hexbin(x, y, gridsize=(60, 25), mincnt=1, bins="log", cmap="viridis")
    fig.colorbar(mesh, ax=left, label="Число пар")
    left.set_title("Все пары  ·  частота в логарифмической шкале")
    mid = [(row["from_px"] + row["to_px"]) / 2 for row in profile]
    right.fill_between(
        mid,
        [row["p10"] for row in profile],
        [row["p90"] for row in profile],
        color="#B8DCEB",
        label="P10–P90",
    )
    right.plot(
        mid, [row["median"] for row in profile], "o-", ms=4, color=BLUE, label="Медиана"
    )
    right.set_title("По интервалам ширины  ·  только занятые")
    right.legend(loc="upper left")
    for ax in (left, right):
        ax.set(
            xlabel="Ширина после масштабирования, px",
            ylabel="Символы",
            xlim=(0, max(x.max(), max(mid)) * 1.03),
            ylim=(0, y.max() * 1.08),
        )
        ax.grid(alpha=0.15)
    return fig


def ctc_map(grid: list[dict], split: str) -> Figure:
    """Show failure counts and rates, with log-scaled color for rare failures."""
    heights = sorted({row["height"] for row in grid})
    strides = sorted({row["stride"] for row in grid})
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    rates = np.zeros((len(heights), len(strides)))
    for row in grid:
        i, j = heights.index(row["height"]), strides.index(row["stride"])
        rate = 100 * row["failed"] / row["total"]
        rates[i, j] = rate
        ax.text(
            j,
            i,
            f"{row['failed']}\n{rate:.3f} %",
            ha="center",
            va="center",
            color="white" if rate > 20 else "#1F1820",
        )
    ax.imshow(np.log1p(rates), cmap="OrRd", vmin=0, vmax=np.log1p(100), aspect="auto")
    ax.set(
        xticks=range(len(strides)),
        xticklabels=strides,
        yticks=range(len(heights)),
        yticklabels=heights,
        xlabel="Уменьшение ширины S",
        ylabel="Высота H, px",
    )
    ax.set_title(
        f"{split}  /  Не хватает шагов CTC  ·  число и доля пар", weight="bold", pad=12
    )
    return fig


def gallery(data: dict[str, np.ndarray], folder: Path) -> Figure:
    """Display extremes in original orientation, breaking ties by TSV order."""
    choices = [
        ("Больше всего символов", data["chars"]),
        ("Больше всего слов", data["words"]),
        ("Больше всего повторов", data["repeats"]),
        ("Наибольшая ширина", data["scaled_width"]),
        ("Наименьший запас CTC", -data["margin"]),
        ("Наибольшая плотность", data["ctc_min"] / data["scaled_width"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), layout="constrained")
    fig.suptitle(f"{folder.name}  /  Примеры для проверки", fontsize=15, weight="bold")
    for ax, (reason, score) in zip(axes.flat, choices):
        i = score.argmax()
        row = {key: values[i] for key, values in data.items()}
        with Image.open(folder / row["filename"]) as image:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
        label = row["text"]
        if label.isdigit() and len(label) >= 16:
            # Show only a central fragment of a long numeric identifier.
            ax.set_xlim(0.35 * row["width"], 0.65 * row["width"])
            label = "Фрагмент длинной цифровой записи"
        ax.set_title(
            f"{reason}  ·  {row['filename']}  ·  {row['width']}×{row['height']}\n"
            f"«{label}»\n"
            f"L = {row['chars']}   слов = {row['words']}   R = {row['repeats']}   "
            f"T = {row['steps']}   нужно {row['ctc_min']}",
            fontsize=10,
            color=RED if row["margin"] < 0 else BLUE,
            pad=6,
        )
    return fig
