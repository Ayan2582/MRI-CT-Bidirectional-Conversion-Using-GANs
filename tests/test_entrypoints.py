"""
Each command-line entry point starts and prints its help.

Only entry points that use argparse are listed. registration_demo and sweep_idea
take no arguments, so `--help` would run them.
"""

import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]

ENTRY_POINTS = [
    ["-m", "preprocessing.preprocess_2d"],
    ["-m", "preprocessing.registration_idea"],
    ["-m", "qc_app"],
    ["model/scripts/train.py"],
    ["model/scripts/make_split.py"],
    ["model/scripts/package_for_kaggle.py"],
    ["model/scripts/export_run.py"],
    ["model/evaluation/evaluate.py"],
]


@pytest.mark.parametrize("args", ENTRY_POINTS, ids=lambda a: a[-1])
def test_help_exits_zero(args):
    result = subprocess.run([sys.executable, *args, "--help"], cwd=REPO,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
