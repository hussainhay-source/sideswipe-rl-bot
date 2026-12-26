"""RAM-only menu navigation helper for the BlueStacks Sideswipe client.

Nothing here writes an image, a frame or a video: the screen is captured into
RAM by ``live/screen_probe.ps1`` and the recognised words are returned as
JSON.  Taps are sent with the BlueStacks ADB ``input tap`` command.

The helper is only used to reach an **offline** mode of the game (Training /
Free Play).  It refuses to touch the online playlists.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROBE = ROOT / "screen_probe.ps1"
ADB = Path(r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe")
SERIAL = "emulator-5554"

GUEST_WIDTH = 1280
GUEST_HEIGHT = 720


@dataclass(frozen=True)
class Word:
    text: str
    rect: tuple[float, float, float, float]  # host window l, t, w, h

    @property
    def center(self) -> tuple[float, float]:
        return (self.rect[0] + self.rect[2] / 2.0, self.rect[1] + self.rect[3] / 2.0)


def probe_words(timeout_s: float = 60.0) -> dict[str, Any]:
    """Run the RAM-only OCR probe and return its parsed JSON."""
    result = subprocess.run(
        [
            "powershell",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PROBE),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    payload = result.stdout.strip().splitlines()[-1]
    # The OCR text can contain raw control characters from the game's logo.
    return json.loads(payload, strict=False)


def words(probe: dict[str, Any]) -> list[Word]:
    return [Word(w["text"], tuple(w["rect"])) for w in probe.get("words", [])]


def find_word(probe: dict[str, Any], needle: str) -> Word | None:
    for word in words(probe):
        if word.text.strip().lower() == needle.strip().lower():
            return word
    for word in words(probe):
        if needle.strip().lower() in word.text.strip().lower():
            return word
    return None


def host_to_guest(x: float, y: float, probe: dict[str, Any]) -> tuple[int, int]:
    """Map a host-window pixel to the guest Android screen pixel."""
    crop_x, crop_y, crop_w, crop_h = probe["game_crop"]
    gx = (x - crop_x) * GUEST_WIDTH / max(1, crop_w)
    gy = (y - crop_y) * GUEST_HEIGHT / max(1, crop_h)
    return (
        max(0, min(GUEST_WIDTH - 1, int(round(gx)))),
        max(0, min(GUEST_HEIGHT - 1, int(round(gy)))),
    )


def tap_guest(x: int, y: int, timeout_s: float = 30.0) -> None:
    subprocess.run(
        [str(ADB), "-s", SERIAL, "shell", "input", "tap", str(int(x)), str(int(y))],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def tap_word(probe: dict[str, Any], needle: str) -> bool:
    word = find_word(probe, needle)
    if word is None:
        return False
    gx, gy = host_to_guest(*word.center, probe)
    tap_guest(gx, gy)
    return True


def navigate_to_exhibition_match() -> dict[str, Any]:
    """Drive the menus into an **offline** 1v1 Exhibition Match against the bot.

    Path: (post-match summary -> NEXT ->) main menu -> TRAINING ->
    "Create an offline match against bots" -> EXHIBITION MATCH (Team Size 1v1,
    Bot Difficulty Novice) -> START MATCH.

    No online playlist is ever entered: the only entries that are tapped are
    the TRAINING menu, the offline exhibition tile and the post-match NEXT
    button.
    """
    steps: list[dict[str, Any]] = []

    def probe() -> dict[str, Any]:
        return probe_words()

    def tap(probe_now: dict[str, Any], needle: str) -> bool:
        return tap_word(probe_now, needle)

    # 1. dismiss a post-match summary if one is on screen
    current = probe()
    labels = [w.text for w in words(current)]
    if any(label in labels for label in ("SUMMARY", "NEXT", "GOALS", "SHOTS")):
        ok = tap(current, "NEXT")
        steps.append({"step": "dismiss_summary", "tapped": ok, "screen": labels[:12]})
        time.sleep(2.0)
        current = probe()

    # 2. main menu -> TRAINING
    if not tap(current, "TRAINING"):
        steps.append({"step": "main_menu", "tapped": False, "screen": [w.text for w in words(current)][:12]})
        return {"ok": False, "steps": steps}
    steps.append({"step": "main_menu", "tapped": True})
    time.sleep(2.5)

    # 3. TRAINING -> the offline bot match tile
    current = probe()
    if not tap(current, "offline"):
        steps.append({"step": "training_modes", "tapped": False, "screen": [w.text for w in words(current)][:12]})
        return {"ok": False, "steps": steps}
    steps.append({"step": "training_modes", "tapped": True})
    time.sleep(2.5)

    # 4. EXHIBITION MATCH -> START MATCH
    current = probe()
    if not tap(current, "START"):
        steps.append({"step": "exhibition_setup", "tapped": False, "screen": [w.text for w in words(current)][:14]})
        return {"ok": False, "steps": steps}
    steps.append({"step": "exhibition_setup", "tapped": True, "screen": [w.text for w in words(current)][:14]})
    time.sleep(1.0)
    return {"ok": True, "steps": steps}


def match_is_running() -> dict[str, Any]:
    """Detect whether a match is already on screen (ball + at least one car).

    RAM only: one frame is captured, classified with the project's existing
    YOLO weights and reduced to counts.
    """
    import numpy as np  # noqa: F401

    from bsc.capture import PrintWindowSource
    from bsc.vision import YoloDetector

    source = PrintWindowSource()
    source.open()
    try:
        detector = YoloDetector(device=0)
        packet = source.read()
        if packet is None:
            return {"running": False, "ball": 0, "car": 0}
        vision = detector.infer(packet)
        balls = sum(1 for o in vision.objects if o.class_name == "ball")
        cars = sum(1 for o in vision.objects if o.class_name == "car")
        return {"running": bool(balls >= 1 and cars >= 1), "ball": balls, "car": cars}
    finally:
        source.close()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        probe = probe_words()
        print(json.dumps(probe, indent=2, ensure_ascii=False))
        return 0
    if argv[0] == "tap" and len(argv) >= 2:
        probe = probe_words()
        ok = tap_word(probe, argv[1])
        print("tapped" if ok else "word not found")
        return 0 if ok else 1
    if argv[0] == "exhibition":
        result = navigate_to_exhibition_match()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("ok") else 1
    print("usage: screen_probe.py [tap <word> | exhibition]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
