from PIL import Image

from ml_project.comparison_plots import plot_comparison
from ml_project.experiments import compare_models


def test_report_generated_from_saved_measurements(tmp_path, line_manifests, trained_lines):
    archive, processed = line_manifests
    crnn, dae, _ = trained_lines
    run, out = tmp_path / "comparison", tmp_path / "report"
    summary = compare_models(
        archive=archive, processed=processed, crnn_checkpoint=crnn / "best.pt",
        dae_checkpoint=dae / "best.pt", output=run, device_name="cpu", limit=1,
    )
    plot_comparison(run, out)
    for name in ("cer_noise.png", "cer_resolution.png"):
        with Image.open(out / name) as image:
            assert image.width > 100 and image.height > 100
    report = (out / "report.md").read_text(encoding="utf-8")
    assert report.count("| baseline |") == len(summary["rows"]) // 2
    assert "Ограниченный запуск" in report
