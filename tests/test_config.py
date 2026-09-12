"""
Every experiment config resolves, and git is tracking every one of them.

The second test exists because .gitignore once ignored *.yaml repo-wide: a new
config trained fine locally, and a fresh clone on Kaggle did not have it.
"""

import pathlib
import subprocess

import pytest

from model.config import CONFIG_DIR, load_config

CONFIGS = sorted(p.name for p in pathlib.Path(CONFIG_DIR).glob("*.yaml"))


def test_configs_found():
    assert "base.yaml" in CONFIGS
    assert len(CONFIGS) > 1


@pytest.mark.parametrize("name", CONFIGS)
def test_config_loads(name):
    cfg = load_config(name)
    assert cfg["_hash"]
    assert "_base_" not in cfg


def test_unknown_override_is_rejected():
    with pytest.raises(KeyError):
        load_config("exp1_pix2pix.yaml", ["loss.lambda_typo=1"])


def test_every_config_is_tracked_by_git():
    repo = pathlib.Path(CONFIG_DIR).resolve().parents[1]
    try:
        out = subprocess.run(["git", "ls-files", "model/configs"], cwd=repo,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    tracked = {pathlib.PurePosixPath(p).name for p in out.split()}
    untracked = [c for c in CONFIGS if c not in tracked]
    assert not untracked, f"configs git is not tracking: {untracked}"
