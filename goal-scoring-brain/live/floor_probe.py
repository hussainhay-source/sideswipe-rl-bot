"""Floor probe: numbers-only row profiles of the game frame (GSB-VERTICAL-REFERENCE.md).

Purpose: find a vertical reference that is visible when no goal is on screen
(the S.C. Field calibration then has no ground line and the bot stops:
HORIZONTAL_ONLY, up to 51 % of a run).  The candidate is the far edge of the
pitch floor, which spans the whole width of the screen.

This module only MEASURES.  Per processed frame it reduces the image to two
short row profiles over the central columns - the share of "grass" pixels
(green clearly above red and blue) and the mean brightness - each a list of
integers.  No image, crop or pixel row is stored.  The live runner records the
profiles next to the calibration's ground line (when a goal gave one), so the
relation can be fitted offline (evaluation/floor_edge_fit.py).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

ROW_STRIDE = 4          # one profile entry per 4 image rows
COL_STRIDE = 4
COL_RANGE = (0.15, 0.85)  # central columns (the HUD sits at the edges)
GRASS_MARGIN = 12         # G must exceed max(R, B) by this much


def row_profiles(frame_bgr: Any) -> Optional[dict[str, Any]]:
    """{'stride', 'grass' (0-100 per row band), 'luma' (0-255 per row band)} or None."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return None
    h, w = frame_bgr.shape[:2]
    c0, c1 = int(w * COL_RANGE[0]), int(w * COL_RANGE[1])
    sub = frame_bgr[::ROW_STRIDE, c0:c1:COL_STRIDE, :3].astype(np.int16)
    b, g, r = sub[..., 0], sub[..., 1], sub[..., 2]
    grass = (g - np.maximum(r, b)) > GRASS_MARGIN
    luma = (0.114 * b + 0.587 * g + 0.299 * r)
    return {
        "stride": ROW_STRIDE,
        "grass": [int(v) for v in np.round(grass.mean(axis=1) * 100.0)],
        "luma": [int(v) for v in np.round(luma.mean(axis=1))],
    }


def floor_edge_row(profile: dict[str, Any], min_grass: int = 20, run: int = 3) -> Optional[float]:
    """The image row where the floor starts: the first row band (from the top)
    that begins ``run`` consecutive bands with at least ``min_grass`` % grass."""
    g = profile.get("grass") or []
    s = int(profile.get("stride", ROW_STRIDE))
    for i in range(len(g) - run + 1):
        if all(v >= min_grass for v in g[i:i + run]):
            return float(i * s)
    return None
