"""Automatic strength comparison of a training run (GSB-STRENGTH-SUITE.md).

Watches a run's checkpoints.  Every ``--every`` iterations (default 200) the
new checkpoint is copied out of the run (pruning can never remove it) and
compared with evaluation/strength_suite.py --focus against the references:
the base model (the deployed iteration 2675) and the current champion.

The new checkpoint becomes the champion when it scores at least
``--promote`` (default 0.55) head-to-head against the current champion.  The
ledger (``ledger.json``) keeps every comparison and the champion history;
``summary.txt`` is the short human-readable state.

Reads the run, never writes into it.  Numbers only.

    python scripts/auto_strength.py --run training_runs/live_v3_20261210-010637 \
        --base deployed_models/scfield_live_long_iter2675/checkpoints/policy.npz \
        --champion training_runs/.../iter_000600.npz
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "evaluation_artifacts" / "auto_strength"


def _iter_of(p: Path) -> int:
    m = re.search(r"iter_(\d+)\.npz$", p.name)
    return int(m.group(1)) if m else -1


def _sha(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_checkpoint(src: Path, dest_dir: Path, name: str | None = None) -> Path:
    """Copy a checkpoint into the watcher's folder (kept under ``name``).

    2026-12-13: the initial champion is copied under its own name
    (``champion_<run>_iter_N.npz``).  Before, it took the plain ``iter_N.npz``
    name, so when the watched run reached the same iteration its checkpoint
    was never copied and the champion was compared with itself.  An existing
    file with different content is now an error, never silently reused."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / (name or src.name)
    if dst.exists():
        if _sha(dst) != _sha(src):
            raise RuntimeError(f"{dst} exists with different content than {src}")
        return dst
    shutil.copy2(src, dst)
    meta = src.with_suffix(".json")
    if meta.exists():
        shutil.copy2(meta, dst.with_suffix(".json"))
    return dst



#: Windows STATUS_DLL_INIT_FAILED (0xC0000142): a child python sometimes fails
#: to start while the machine is busy (seen 3 times on 2026-12-12; 3 x 30 s was
#: not enough at 22:31, so 5 retries 2 min apart since then).  Retried.
_TRANSIENT_EXIT_CODES = {3221225794, -1073741502}


def _run(cmd: list[str], attempts: int = 6, wait_s: float = 120.0) -> None:
    """subprocess.run(check=True), retrying a transient start failure."""
    import time
    for attempt in range(1, attempts + 1):
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc == 0:
            return
        if rc not in _TRANSIENT_EXIT_CODES or attempt == attempts:
            raise subprocess.CalledProcessError(rc, cmd)
        print(f"child failed to start (exit {rc}); retry {attempt}/{attempts - 1} in {wait_s:.0f} s",
              flush=True)
        time.sleep(wait_s)

def _load_ledger(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {"schema": "gsb.auto_strength.v1", "comparisons": [], "champion_history": [], "done": []}


def _write_summary(out_dir: Path, ledger: dict[str, Any]) -> None:
    lines = [f"champion: {ledger.get('champion_label')} ({ledger.get('champion')})", ""]
    for c in ledger["comparisons"]:
        lines.append(
            f"{c['label']}: vs champion {c['vs_champion']:.3f}, vs base {c['vs_base']:.3f}, "
            f"strong bots (situations) {c['scripted_situations']:.3f}, kickoff {c['scripted_kickoff']:.3f}"
            + (f", drills: saves {c['drill_defence']:.3f} high shots {c['drill_attack']:.3f}"
               if "drill_defence" in c else "")
            + (f", school {c['school_mean']:.3f} ({c['school_line']})" if "school_mean" in c else "")
            + f"{'  -> NEW CHAMPION' if c['promoted'] else ''}")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")


def compare(new: Path, label: str, base: Path, champion: Path, champion_label: str,
            episodes: int, workers: int, out_dir: Path, extra: list[str] | None = None) -> dict[str, Any]:
    out = out_dir / f"{label}.json"
    ckpts = [f"base={base}", f"{label}={new}"]
    if champion_label not in ("base", label):
        ckpts.insert(1, f"{champion_label}={champion}")
    cmd = [sys.executable, str(ROOT / "evaluation" / "strength_suite.py"),
           *[a for c in ckpts for a in ("--ckpt", c)],
           "--focus", label, "--episodes", str(episodes), "--workers", str(workers), "--out", str(out), *(extra or [])]
    _run(cmd)
    res = json.loads(out.read_text())
    h2h = res["head_to_head"][label]
    vs_champion = h2h[champion_label]["score"] if champion_label in h2h else 0.5
    return {
        "label": label, "checkpoint": str(new), "result": str(out),
        "vs_base": h2h["base"]["score"], "vs_champion": vs_champion,
        "champion_before": champion_label,
        "scripted_kickoff": res["vs_scripted"][label]["kickoff"]["all"]["score"],
        "scripted_situations": res["vs_scripted"][label]["situations"]["all"]["score"],
        "elo": res["elo"],
    }


def drills(new: Path, label: str, episodes: int, workers: int, out_dir: Path) -> dict[str, Any]:
    """GSB-DRILLS.md: save / high-shot success of the new checkpoint (reported, not a gate)."""
    out = out_dir / f"{label}_drills.json"
    cmd = [sys.executable, str(ROOT / "evaluation" / "drill_suite.py"), "--ckpt", f"{label}={new}",
           "--episodes", str(episodes), "--workers", str(workers), "--out", str(out)]
    _run(cmd)
    res = json.loads(out.read_text(encoding="utf-8"))["results"][label]
    return {"drill_defence": res["defence_all"]["success_rate"],
            "drill_attack": res["attack_all"]["success_rate"], "drill_result": str(out)}


def school(new: Path, label: str, episodes: int, workers: int, out_dir: Path) -> dict[str, Any]:
    """GSB-SKILLS-SCHOOL.md: success in every school drill at level 3 (reported, not a gate)."""
    out = out_dir / f"{label}_school.json"
    cmd = [sys.executable, str(ROOT / "evaluation" / "school_suite.py"), "--ckpt", f"{label}={new}",
           "--episodes", str(episodes), "--workers", str(workers), "--level", "3", "--out", str(out)]
    _run(cmd)
    res = json.loads(out.read_text(encoding="utf-8"))["results"][label]
    line = " ".join(f"{d[7:]} {v['success_rate']:.2f}" for d, v in res.items() if d.startswith("school_"))
    return {"school_mean": res["mean_success"], "school_line": line,
            "school_result": str(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--champion", type=Path, default=None, help="initial champion (default: the base)")
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--promote", type=float, default=0.55)
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--once", action="store_true", help="compare what is due now and exit")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--episode-seconds", type=float, default=30.0)
    ap.add_argument("--max-goals", type=int, default=2)
    ap.add_argument("--drills", type=int, default=0,
                    help="also run the drill suite with this many episodes per drill and opponent (0 = off)")
    ap.add_argument("--school", type=int, default=0,
                    help="also run the school suite (level 3) with this many episodes per drill (0 = off)")
    ap.add_argument("--start-after", type=int, default=0,
                    help="ignore checkpoints up to this iteration (already compared by hand)")
    args = ap.parse_args(argv)

    run = (ROOT / args.run).resolve() if not args.run.is_absolute() else args.run
    base = (ROOT / args.base).resolve() if not args.base.is_absolute() else args.base
    out_dir = args.out_root / run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ledger_path = out_dir / "ledger.json"
    ledger = _load_ledger(ledger_path)
    if "champion" not in ledger:
        if args.champion:
            src = (ROOT / args.champion).resolve() if not args.champion.is_absolute() else args.champion
            champ = _copy_checkpoint(src, ckpt_dir, name=f"champion_{src.parent.parent.name}_{src.name}")
            ledger["champion"], ledger["champion_label"] = str(champ), f"init{_iter_of(champ)}"
        else:
            ledger["champion"], ledger["champion_label"] = str(base), "base"
        ledger["champion_history"].append({"label": ledger["champion_label"], "since": time.strftime("%Y-%m-%d %H:%M")})
        ledger_path.write_text(json.dumps(ledger, indent=2))
    print(f"watching {run}; champion {ledger['champion_label']}", flush=True)

    while True:
        due = sorted((p for p in (run / "checkpoints").glob("iter_*.npz")
                      if _iter_of(p) > max(0, args.start_after) and _iter_of(p) % args.every == 0
                      and p.name not in ledger["done"]), key=_iter_of)
        for src in due:
            label = f"it{_iter_of(src)}"
            new = _copy_checkpoint(src, ckpt_dir)
            print(f"{time.strftime('%H:%M')} comparing {label} with {ledger['champion_label']} and base", flush=True)
            c = compare(new, label, base, Path(ledger["champion"]), ledger["champion_label"],
                        args.episodes, args.workers, out_dir,
                        ["--episode-seconds", str(args.episode_seconds), "--max-goals", str(args.max_goals)])
            if args.drills > 0:
                c.update(drills(new, label, args.drills, args.workers, out_dir))
            if args.school > 0:
                c.update(school(new, label, args.school, args.workers, out_dir))
            c["promoted"] = c["vs_champion"] >= args.promote
            c["at"] = time.strftime("%Y-%m-%d %H:%M")
            if c["promoted"]:
                ledger["champion"], ledger["champion_label"] = str(new), label
                ledger["champion_history"].append({"label": label, "since": c["at"],
                                                   "vs_previous": c["vs_champion"]})
            ledger["comparisons"].append(c)
            ledger["done"].append(src.name)
            ledger_path.write_text(json.dumps(ledger, indent=2))
            _write_summary(out_dir, ledger)
            print(f"  vs champion {c['vs_champion']:.3f}, vs base {c['vs_base']:.3f}"
                  f"{' -> new champion' if c['promoted'] else ''}", flush=True)
        if args.once:
            return 0
        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
