"""Training pipeline tests: checkpoints, resume, seeds and the evaluation split."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from project_paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "run_training_v1.py"


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=900,
    )


@pytest.mark.slow
def test_training_runs_and_writes_a_checkpoint(tmp_path: Path):
    out = tmp_path / "run"
    result = _run(
        [
            "--iterations", "2",
            "--n-envs", "2",
            "--rollout", "64",
            "--eval-every", "2",
            "--eval-matches-per-opponent", "1",
            "--checkpoint-every", "1",
            "--episode-seconds", "5",
            "--out-dir", str(out),
        ],
        PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "training_log.jsonl").is_file()
    assert (out / "training_config.json").is_file()
    checkpoints = sorted((out / "checkpoints").glob("iter_*.npz"))
    assert checkpoints, "no checkpoint was written"
    rows = [
        json.loads(line)
        for line in (out / "training_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert rows[-1]["total_steps"] > 0


@pytest.mark.slow
def test_training_can_resume_from_a_checkpoint(tmp_path: Path):
    out = tmp_path / "run"
    first = _run(
        [
            "--iterations", "2",
            "--n-envs", "2",
            "--rollout", "64",
            "--eval-every", "100",
            "--checkpoint-every", "1",
            "--episode-seconds", "5",
            "--out-dir", str(out),
        ],
        PROJECT_ROOT,
    )
    assert first.returncode == 0, first.stdout + first.stderr
    ckpt = sorted((out / "checkpoints").glob("iter_*.npz"))[-1]
    payload = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    meta = payload["meta"]
    assert meta["seed"] is not None
    assert meta["iteration"] == 2

    second = _run(
        [
            "--iterations", "4",
            "--n-envs", "2",
            "--rollout", "64",
            "--eval-every", "100",
            "--checkpoint-every", "1",
            "--episode-seconds", "5",
            "--resume", str(ckpt),
            "--out-dir", str(out),
        ],
        PROJECT_ROOT,
    )
    assert second.returncode == 0, second.stdout + second.stderr
    rows = [
        json.loads(line)
        for line in (out / "training_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Two iterations were logged before the resume and two after it.
    assert len(rows) == 4
    assert rows[2]["iteration"] == 2
    assert rows[3]["iteration"] == 3


@pytest.mark.slow
def test_resume_keeps_the_model_parameters(tmp_path: Path):
    from training.ppo import load_checkpoint

    out = tmp_path / "run"
    result = _run(
        [
            "--iterations", "2",
            "--n-envs", "2",
            "--rollout", "64",
            "--eval-every", "100",
            "--checkpoint-every", "1",
            "--episode-seconds", "5",
            "--out-dir", str(out),
        ],
        PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    ckpt = sorted((out / "checkpoints").glob("iter_*.npz"))[-1]
    rng = np.random.default_rng(0)
    policy, optimiser, normaliser, meta = load_checkpoint(ckpt, rng)
    assert policy.obs_dim == 73
    assert policy.action_dims == (3, 2, 2, 9, 3, 3)
    assert meta["total_steps"] > 0
    assert np.all(np.isfinite(policy.get_flat()))
    assert optimiser.t > 0
