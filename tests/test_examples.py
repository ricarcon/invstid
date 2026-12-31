"""Every documented example and script runs from a clean working directory."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


def _run(script: Path, *args: str, cwd: Path) -> str:
    completed = subprocess.run(
        [sys.executable, str(script), *args], cwd=cwd, capture_output=True, text=True, timeout=300, check=False
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


def test_examples_are_discovered():
    assert [p.name for p in EXAMPLES] == [
        "01_quickstart.py",
        "02_plot_indicators.py",
        "03_parity_check.py",
        "04_sessions_and_streaming.py",
        "05_signal_strategy_backtest.py",
        "06_resting_limit_orders.py",
        "07_indicator_profile.py",
        "08_bootstrap_and_effect_sizes.py",
        "09_state_space_analogues.py",
        "10_leg_sequences.py",
        "11_terrain_and_heatmap.py",
        "12_candles_from_trades.py",
    ]


@pytest.mark.slow
@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(script: Path, tmp_path: Path):
    output = _run(script, cwd=tmp_path)
    if script.stem == "02_plot_indicators":
        png = tmp_path / "output" / "indicators.png"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    if script.stem == "03_parity_check":
        assert "independent_reference.csv" in output
        assert output.count("max |error| <= 1e-09: PASS") == 1
    if script.stem == "10_leg_sequences":
        assert "construction effect" in output and "Brier score" in output
    if script.stem == "12_candles_from_trades":
        assert "Validation issues: 0" in output and "inconsistent" in output
    if script.stem == "04_sessions_and_streaming":
        assert "Streaming ESZS equals batch ESZS exactly: True" in output
        assert "Streaming Displacement equals batch Displacement exactly: True" in output


@pytest.mark.slow
def test_figure_script_writes_all_images(tmp_path: Path):
    _run(ROOT / "scripts" / "generate_figures.py", "--out", str(tmp_path), cwd=tmp_path)
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == sorted(
        [
            "overview.png",
            "stretch.png",
            "cumulative_stretch.png",
            "eszs.png",
            "vector.png",
            "energy.png",
            "crowding.png",
            "displacement.png",
        ]
    )
