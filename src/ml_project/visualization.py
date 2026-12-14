"""Visual summaries of previously completed runs."""

from pathlib import Path

import matplotlib.pyplot as plt


def plot_history(histories: dict[str, list[dict]], output: Path) -> None:
    """Compare loss and validation macro-F1 over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, rows in histories.items():
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["train"]["loss"] for r in rows], label=name)
        f1 = [r["val"]["macro_f1"] for r in rows]
        (line,) = axes[1].plot(epochs, f1, label=name)
        axes[1].scatter(epochs[f1.index(max(f1))], max(f1), color=line.get_color())
    for axis, title in zip(axes, ["Потери при обучении", "Macro-F1 на валидации"]):
        axis.set(
            title=title, xlabel="Эпоха", xticks=epochs[:: max(1, len(epochs) // 8)]
        )
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)
