"""Render the recorded paired comparison, including an explicitly labeled pilot."""

import json
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .degradations import CONDITIONS
from .experiments import MODES


def _figure(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(7, 4.2), layout="constrained")
    axes = figure.subplots()
    axes.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axes.grid(visible=True, alpha=0.25)
    return figure, axes


def _percent(value: float | None, *, sign: bool = False) -> str:
    if value is None:
        return "—"
    return f"{100 * value:+.2f}" if sign else f"{100 * value:.2f}"


def plot_comparison(run: Path, output: Path) -> None:
    """Generate two CER plots and a Markdown table from stored measurements."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = summary["rows"]
    matrix = {(row["condition_id"], row["mode"]): row for row in rows}
    expected = {(condition.id, mode) for condition in CONDITIONS for mode in MODES}
    if set(matrix) != expected or len(rows) != len(expected):
        raise ValueError("Comparison summary must contain all 14 unique conditions")
    output.mkdir(parents=True, exist_ok=False)

    max_cer = max((row["cer"] or 0 for row in rows), default=0)
    series = (
        ("cer_noise.png", "Gaussian noise", "σ on [0,1]", "sigma",
         ("clean", "noise_light", "noise_medium", "noise_heavy")),
        ("cer_resolution.png", "Effective line resolution", "Relative resolution (%)",
         "relative_resolution", ("resolution_quarter", "resolution_half", "clean")),
    )
    for filename, title, x_label, x_key, conditions in series:
        figure, axes = _figure(
            f"{title} · {summary['split']} ({summary['kind']})", x_label, "CER (%)"
        )
        factor = 100 if x_key == "relative_resolution" else 1
        x = [matrix[name, "baseline"][x_key] * factor for name in conditions]
        styles = (("CRNN", "-", "o", 2.5), ("DAE → CRNN", "--", "s", 1.3))
        for mode, (label, style, marker, width) in zip(MODES, styles, strict=True):
            y = [matrix[name, mode]["cer"] for name in conditions]
            axes.plot(
                x, [100 * value if value is not None else float("nan") for value in y],
                label=label, linestyle=style, linewidth=width, marker=marker,
                markerfacecolor="none",
            )
        axes.set_xticks(x)
        axes.set_ylim(0, max(1, 105 * max_cer))
        axes.legend()
        figure.savefig(output / filename, dpi=170)

    scope = {
        "pilot": (
            "Ограниченный запуск для проверки протокола. Значения описывают только этот запуск."
        ),
        "limited_train": (
            "Модели обучены на воспроизводимом поднаборе train. "
            "Оценка охватывает всю указанную выборку."
        ),
        "research": "Результаты для указанных весов и разбиения в зафиксированном окружении.",
    }[summary["kind"]]
    report = [
        "# Сравнение CRNN с восстановлением",
        "",
        f"Выборка `{summary['split']}`, исходных строк {summary['source_count']}. {scope}",
        "",
        "CER, WER и точное совпадение приведены в процентах. Разности указаны в п. п.",
        "Положительная потеря означает ухудшение от искажения. "
        "Положительный выигрыш означает улучшение от DAE.",
        "",
        "| Условие | Ветка | Строк | CER | WER | Точное совпадение | Потеря CER / WER / EM | Выигрыш CER / WER / EM |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        parts = [row["condition_id"], row["mode"], str(row["num_samples"])]
        rates = ("cer", "wer", "exact_match_accuracy")
        parts.extend(_percent(row[rate]) for rate in rates)
        for prefix in ("degradation_cost", "restoration_gain"):
            parts.append(
                " / ".join(_percent(row[f"{prefix}_{rate}"], sign=True) for rate in rates)
            )
        report.append("| " + " | ".join(parts) + " |")
    delta = summary["dae_on_clean_delta"]
    report.extend((
        "", "## Эффект на оригиналах", "",
        f"DAE − CRNN на исходных строках, п. п. "
        f"CER {_percent(delta['cer'], sign=True)}, WER {_percent(delta['wer'], sign=True)}, "
        f"точное совпадение {_percent(delta['exact_match_accuracy'], sign=True)}.",
        "", "## Изменение CER", "",
    ))
    for condition in CONDITIONS[1:]:
        row = matrix[condition.id, "baseline"]
        report.append(
            f"- `{condition.id}`. Изменение от искажения "
            f"{_percent(row['degradation_cost_cer'], sign=True)} п. п. "
            f"Выигрыш от восстановления {_percent(row['restoration_gain_cer'], sign=True)} п. п."
        )
    report.extend((
        "", "## Ограничения", "",
        "Исходные изображения могут содержать собственные дефекты. Относительное разрешение "
        "относится к строке высотой 32 px. Копии одного источника зависимы, независимость "
        "авторов неизвестна. Оценка относится к одной паре весов и одному seed. "
        "Восстановление может менять мелкие штрихи. Качество сегментации страниц измеряется отдельно.",
    ))
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
