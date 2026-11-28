from pathlib import Path

import pytest

import ui.app as desktop_app


def test_gui_experiments_choose_a_new_output_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(desktop_app, "DEFAULT_OUTPUT_DIR", tmp_path)

    first = desktop_app.ImageEdgeDetectionApp._next_experiment_output_directory()
    first.mkdir(parents=True)
    second = desktop_app.ImageEdgeDetectionApp._next_experiment_output_directory()

    assert first.parent == second.parent == tmp_path / "gui_runs"
    assert first != second
    assert not second.exists()
