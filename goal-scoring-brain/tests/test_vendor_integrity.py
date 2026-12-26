from __future__ import annotations

import hashlib
import json
from pathlib import Path

from project_paths import PROJECT_ROOT, VENDOR_ROOT, ensure_vendor_on_path



def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_copy_manifest_has_no_mismatches():
    summary = json.loads(
        (PROJECT_ROOT / "integration_artifacts" / "sha256_verification.json").read_text(
            encoding="utf-8-sig"
        )
    )
    assert summary["source_files"] == 33
    assert summary["vendor_files"] == 33
    assert summary["compared"] == 33
    assert summary["mismatches"] == 0
    assert summary["copy_exit_code"] <= 7


def test_vendor_files_match_manifest_after_copy():
    manifest = _manifest(PROJECT_ROOT / "integration_artifacts" / "vendor_sha256_after.json")
    for item in manifest:
        path = VENDOR_ROOT / item["relative_path"]
        assert path.is_file(), item["relative_path"]
        assert path.stat().st_size == item["size"]
        assert _sha(path) == item["sha256"]


def test_no_game_archives_were_copied():
    forbidden = {".apk", ".pak", ".obb", ".zip"}
    assert not [
        p for p in VENDOR_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in forbidden
    ]


def test_vendor_imports_and_reports_version():
    ensure_vendor_on_path()
    import sideswipe

    assert sideswipe.__version__ == "0.2.0"
