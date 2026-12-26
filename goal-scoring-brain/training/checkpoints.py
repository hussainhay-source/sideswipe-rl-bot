"""Checkpoint manager for league training runs.

Run directory layout::

    <run_dir>/
        config.json          the TrainConfig (written once, never replaced)
        manifest.json        the index of every checkpoint (atomically replaced)
        metrics.jsonl        one line per iteration (append only)
        evaluations.jsonl    one line per periodic evaluation (append only)
        league_events.jsonl  league admissions / retirements (append only)
        checkpoints/
            iter_000020.npz          policy + Adam + normaliser (training.ppo format)
            iter_000020.json         the training.ppo sidecar (config + meta)
            iter_000020.resume.json  full resume state (RNG states, iteration, league, ...)

Guarantees
----------
* **Atomic writes**: the three files are written into a private temporary
  directory inside ``checkpoints/`` and then hard-linked / renamed into place.
  ``manifest.json`` is the commit point: a checkpoint exists only once its
  record (with sha256 of all three files) is in the manifest.  The manifest is
  written to a temp file and ``os.replace``-d.
* **Never overwrite**: a checkpoint file name that already exists is an error.
* **Integrity**: every load verifies the sha256 recorded in the manifest.
* **Retention** deletes only files that (a) resolve inside
  ``<run_dir>/checkpoints``, (b) are not the best checkpoint, (c) were not
  marked by the user (``mark_user_best`` / ``protect``), (d) are not among the
  newest ``keep_last``, (e) are not a ``keep_every`` milestone and (f) are not
  in ``extra_protected`` (e.g. league snapshots).  External checkpoints
  (``register_external``, e.g. ``--init-from``) are recorded read-only and can
  never be deleted.  Deleted records stay in the manifest (``deleted: true``)
  with their hashes.
* Nothing is ever written outside the run directory, and a run directory
  inside a protected project area (``training_artifacts*``, ``vendor``,
  ``live`` ...) is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from project_paths import PROJECT_ROOT

MANIFEST_SCHEMA = "gsb.train_league.manifest.v1"
RESUME_SCHEMA = "gsb.train_league.resume.v1"
PROTECTED_TOP_LEVEL = (
    "training_artifacts",        # prefix: training_artifacts, training_artifacts_v2_cycle4, ...
    "training_v2_artifacts",
    "action_v2_artifacts",
    "vendor",
    "live",
)


class CheckpointError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def assert_safe_run_dir(run_dir: Path, project_root: Path = PROJECT_ROOT) -> None:
    """Refuse run directories inside protected project areas."""
    rd = Path(run_dir).resolve()
    root = Path(project_root).resolve()
    if rd == root:
        raise CheckpointError("the run directory cannot be the project root")
    if _is_within(rd, root):
        first = rd.relative_to(root).parts[0].lower()
        for name in PROTECTED_TOP_LEVEL:
            if first == name or (name == "training_artifacts" and first.startswith(name)):
                raise CheckpointError(f"refusing to write into the protected area {first!r}")


def _link_no_overwrite(src: Path, dst: Path) -> None:
    """Move ``src`` to ``dst`` atomically; fail if ``dst`` exists."""
    if dst.exists():
        raise FileExistsError(f"refusing to overwrite {dst}")
    try:
        os.link(src, dst)          # atomic, fails if dst exists
        os.unlink(src)
    except FileExistsError:
        raise
    except OSError:
        # File systems without hard links: Windows os.rename also refuses an
        # existing destination.
        os.rename(src, dst)


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class CheckpointManager:
    def __init__(self, run_dir: Path, keep_last: int = 5, keep_every: int = 0):
        self.run_dir = Path(run_dir)
        assert_safe_run_dir(self.run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.manifest_path = self.run_dir / "manifest.json"
        self.keep_last = int(keep_last)
        self.keep_every = int(keep_every)
        if self.manifest_path.is_file():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest.get("schema") != MANIFEST_SCHEMA:
                raise CheckpointError("unknown manifest schema")
        else:
            self.manifest = {
                "schema": MANIFEST_SCHEMA,
                "run_dir": str(self.run_dir.resolve()),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "checkpoints": [],
                "external": [],
                "best": None,
            }

    # ------------------------------------------------------------------
    @classmethod
    def create_run(cls, runs_root: Path, run_name: str, keep_last: int = 5,
                   keep_every: int = 0, stamp: str | None = None) -> "CheckpointManager":
        """Create a NEW run directory ``<runs_root>/<run_name>_<stamp>``."""
        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        run_dir = Path(runs_root) / f"{run_name}_{stamp}"
        assert_safe_run_dir(run_dir)
        Path(runs_root).mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=False, exist_ok=False)
        (run_dir / "checkpoints").mkdir()
        mgr = cls(run_dir, keep_last=keep_last, keep_every=keep_every)
        mgr._save_manifest()
        return mgr

    @classmethod
    def open_run(cls, run_dir: Path, keep_last: int = 5, keep_every: int = 0) -> "CheckpointManager":
        run_dir = Path(run_dir)
        if not (run_dir / "manifest.json").is_file():
            raise CheckpointError(f"{run_dir} is not a run directory (no manifest.json)")
        return cls(run_dir, keep_last=keep_last, keep_every=keep_every)

    # ------------------------------------------------------------------
    def _save_manifest(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self.manifest_path, self.manifest)

    def records(self, include_deleted: bool = False) -> list[dict[str, Any]]:
        return [r for r in self.manifest["checkpoints"] if include_deleted or not r.get("deleted")]

    def record(self, name: str) -> dict[str, Any]:
        for r in self.manifest["checkpoints"]:
            if r["name"] == name:
                return r
        for r in self.manifest["external"]:
            if r["name"] == name:
                return r
        raise KeyError(name)

    def path_of(self, name: str, kind: str = "npz") -> Path:
        r = self.record(name)
        if r.get("external"):
            return Path(r["path"])
        return self.run_dir / r["files"][kind]

    # ------------------------------------------------------------------
    def save(
        self,
        iteration: int,
        policy: Any,
        optimiser: Any,
        normaliser: Any,
        ppo_config: Any,
        meta: dict[str, Any],
        resume_state: dict[str, Any],
        tags: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Write a checkpoint atomically and record it in the manifest."""
        from training.ppo import save_checkpoint

        name = f"iter_{int(iteration):06d}"
        targets = {
            "npz": self.ckpt_dir / f"{name}.npz",
            "sidecar": self.ckpt_dir / f"{name}.json",
            "resume": self.ckpt_dir / f"{name}.resume.json",
        }
        if any(r["name"] == name for r in self.manifest["checkpoints"]):
            raise FileExistsError(f"checkpoint {name} is already recorded")
        for p in targets.values():
            if p.exists():
                raise FileExistsError(f"refusing to overwrite {p}")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = self.ckpt_dir / f".tmp-{name}-{uuid.uuid4().hex}"
        tmp_dir.mkdir()
        try:
            tmp_npz = tmp_dir / f"{name}.npz"
            save_checkpoint(tmp_npz, policy, optimiser, normaliser, ppo_config,
                            dict(meta, iteration=int(iteration)))
            tmp_resume = tmp_dir / f"{name}.resume.json"
            payload = dict(resume_state, schema=RESUME_SCHEMA, iteration=int(iteration))
            tmp_resume.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            tmp_files = {"npz": tmp_npz, "sidecar": tmp_dir / f"{name}.json", "resume": tmp_resume}
            hashes = {k: sha256_file(p) for k, p in tmp_files.items()}
            # Move the sidecars first and the npz last: a crash leaves at most
            # orphans that are not in the manifest (and thus never loaded).
            for k in ("sidecar", "resume", "npz"):
                _link_no_overwrite(tmp_files[k], targets[k])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        record = {
            "name": name,
            "iteration": int(iteration),
            "files": {k: str(p.relative_to(self.run_dir)).replace("\\", "/") for k, p in targets.items()},
            "sha256": hashes,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rating": None,
            "eval": None,
            "protected": False,
            "user_best": False,
            "deleted": False,
            "tags": sorted(set(tags)),
        }
        self.manifest["checkpoints"].append(record)
        self._save_manifest()
        return record

    def register_external(self, path: Path, role: str) -> dict[str, Any]:
        """Record a checkpoint outside the run (read-only, never deletable)."""
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        rec = {
            "name": f"external:{role}",
            "role": role,
            "path": str(path),
            "sha256": {"npz": sha256_file(path)},
            "external": True,
            "protected": True,
            "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.manifest["external"] = [r for r in self.manifest["external"] if r["name"] != rec["name"]]
        self.manifest["external"].append(rec)
        self._save_manifest()
        return rec

    # ------------------------------------------------------------------
    def verify(self, name: str) -> bool:
        r = self.record(name)
        if r.get("deleted"):
            return False
        if r.get("external"):
            return sha256_file(Path(r["path"])) == r["sha256"]["npz"]
        for kind, digest in r["sha256"].items():
            p = self.run_dir / r["files"][kind]
            if not p.is_file() or sha256_file(p) != digest:
                return False
        return True

    def latest(self) -> dict[str, Any] | None:
        recs = self.records()
        return max(recs, key=lambda r: r["iteration"]) if recs else None

    def set_rating(self, name: str, rating: float, eval_summary: dict[str, Any] | None = None) -> bool:
        """Attach an evaluation rating; returns True if it became the best."""
        r = self.record(name)
        r["rating"] = float(rating)
        r["eval"] = eval_summary
        best = self.manifest.get("best")
        became = best is None or float(rating) > float(best["rating"])
        if became:
            self.manifest["best"] = {"name": name, "rating": float(rating), "iteration": r["iteration"]}
        self._save_manifest()
        return became

    def best(self) -> dict[str, Any] | None:
        return self.manifest.get("best")

    def mark_user_best(self, name: str) -> None:
        r = self.record(name)
        r["user_best"] = True
        r["protected"] = True
        self._save_manifest()

    def protect(self, name: str) -> None:
        self.record(name)["protected"] = True
        self._save_manifest()

    # ------------------------------------------------------------------
    def retention_candidates(self, extra_protected: Iterable[str | Path] = ()) -> list[dict[str, Any]]:
        live = sorted(self.records(), key=lambda r: r["iteration"])
        newest = {r["name"] for r in live[-self.keep_last:]} if self.keep_last > 0 else set()
        best = (self.manifest.get("best") or {}).get("name")
        extra = {str(Path(p).resolve()).lower() for p in extra_protected}
        root = self.ckpt_dir.resolve()
        out = []
        for r in live:
            if r["name"] in newest or r["name"] == best:
                continue
            if r.get("protected") or r.get("user_best") or r.get("external"):
                continue
            if self.keep_every > 0 and r["iteration"] % self.keep_every == 0:
                continue
            paths = [(self.run_dir / f).resolve() for f in r["files"].values()]
            if not all(_is_within(p, root) for p in paths):
                continue
            if any(str(p).lower() in extra for p in paths):
                continue
            out.append(r)
        return out

    def apply_retention(self, extra_protected: Iterable[str | Path] = ()) -> list[str]:
        deleted = []
        for r in self.retention_candidates(extra_protected):
            for f in r["files"].values():
                p = (self.run_dir / f)
                if p.is_file():
                    p.unlink()
            r["deleted"] = True
            r["deleted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            deleted.append(r["name"])
        if deleted:
            self._save_manifest()
        return deleted

    # ------------------------------------------------------------------
    def load(self, name: str | None = None, verify: bool = True):
        """Load (policy, optimiser, normaliser, ppo_meta, resume_state)."""
        import numpy as np

        from training.ppo import load_checkpoint

        rec = self.record(name) if name else self.latest()
        if rec is None:
            raise CheckpointError("the run has no checkpoint")
        if rec.get("deleted"):
            raise CheckpointError(f"checkpoint {rec['name']} was deleted by retention")
        if verify and not self.verify(rec["name"]):
            raise CheckpointError(f"sha256 mismatch for checkpoint {rec['name']}")
        npz = self.run_dir / rec["files"]["npz"]
        policy, optimiser, normaliser, meta = load_checkpoint(npz, np.random.default_rng(0))
        resume = json.loads((self.run_dir / rec["files"]["resume"]).read_text(encoding="utf-8"))
        if resume.get("schema") != RESUME_SCHEMA:
            raise CheckpointError("unknown resume-state schema")
        return policy, optimiser, normaliser, meta, resume


__all__ = [
    "MANIFEST_SCHEMA",
    "RESUME_SCHEMA",
    "CheckpointError",
    "CheckpointManager",
    "assert_safe_run_dir",
    "sha256_file",
]
