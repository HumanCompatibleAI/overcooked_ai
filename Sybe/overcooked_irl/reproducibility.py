"""Seeding and run records"""
import json
import random
import subprocess

import numpy as np

import config


def set_seed(seed=None):
    """Seed all random generators and return the seed used (drawn at random if None)."""
    if seed is None:
        seed = random.randrange(2**32)
    random.seed(seed)
    np.random.seed(seed)  # numpy's global generator drives RandomAgent and Action.sample
    return seed


def git_info():
    """Return the current commit hash and whether tracked files have uncommitted changes."""
    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=config.BASE_DIR, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            # Untracked files (e.g. new run folders) are ignored, otherwise every run would count as dirty
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        # No git available (e.g. on a compute cluster): record that, but let the run continue
        return {"git_commit": None, "git_dirty": None}


def save_config(run_dir, run_config):
    """Write run_config, together with the git info, to run_dir/config.json."""
    record = {**run_config, **git_info()}
    (run_dir / "config.json").write_text(json.dumps(record, indent=2))
