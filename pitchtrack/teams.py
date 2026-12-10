"""Team assignment by kit colour.

For every detection we take the median chroma (Lab a*, b*) of its kit pixels:
bright, saturated pixels, which leaves out turf, shadow, skin, hair and dark
shorts. Lightness is ignored because it changes with shadow, not with the
shirt. Each track gets the median over its life, tracks are clustered with
k-means, and the two most populated clusters are the two teams; the others
hold goalkeepers (and referees). A track with no kit pixels at all is not a
player (corner flags, cones) and is dropped by the caller.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans


def kit_colour(frame: np.ndarray, box: np.ndarray, min_px: int = 5) -> np.ndarray:
    """Median Lab (a*, b*) of the kit pixels inside a box, or NaNs if there are too few."""
    x1, y1, x2, y2 = np.round(box).astype(int)
    h, w = frame.shape[:2]
    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return np.full(2, np.nan)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    kit = (hsv[:, 1] > 90) & (hsv[:, 2] > 90)
    if kit.sum() < min_px:
        return np.full(2, np.nan)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab[kit][:, 1:].astype(np.float32), axis=0)


def _display_colour(ab: np.ndarray) -> tuple[int, int, int]:
    lab = np.uint8([[[175, *np.clip(ab, 0, 255)]]])
    hsv = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV).astype(int)
    hsv[..., 1] = np.minimum(255, hsv[..., 1] * 1.5 + 60)  # punchier for drawing
    hsv[..., 2] = np.maximum(225, hsv[..., 2])
    return tuple(int(v) for v in cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0])


def hue_deg(ab: np.ndarray) -> np.ndarray:
    """Hue angle in the a*b* plane. Light and shadow change chroma, much less the hue."""
    ab = np.atleast_2d(ab)
    return np.degrees(np.arctan2(ab[:, 1] - 128.0, ab[:, 0] - 128.0))


def colour_name(ab: np.ndarray) -> str:
    """Rough name of a kit colour from its a*b* hue (for legends)."""
    a, b = float(ab[0]) - 128, float(ab[1]) - 128
    if np.hypot(a, b) < 10:
        return "White/grey"
    h = float(np.degrees(np.arctan2(b, a)))
    for lo, hi, name in [(-45, 25, "Pink"), (25, 60, "Orange"), (60, 115, "Yellow"), (115, 200, "Green"),
                         (-135, -45, "Blue"), (-200, -135, "Teal")]:
        if lo <= h < hi or lo <= h + 360 < hi:
            return name
    return "Kit"


def assign_teams(track_colours: dict[int, np.ndarray], min_deg: float = 25.0, spread_k: float = 2.5,
                 seed: int = 0):
    """track id -> median (a*, b*).  Returns (track -> group, group -> BGR colour, group -> name).

    Two outfield teams are two clusters of kit hue; goalkeepers (and referees) wear
    colours of their own, so they are outliers rather than a cluster. Fit 2-means on
    the hue circle, flag tracks whose hue is further from their team's than
    max(min_deg, spread_k x the team's median deviation), refit without them, repeat.
    Groups 0 and 1 are the teams (larger first); each outlier gets its own group
    2, 3, ... and its own display colour.
    """
    ids = list(track_colours)
    ab = np.array([track_colours[t] for t in ids], np.float64)
    h = hue_deg(ab)
    U = np.c_[np.cos(np.radians(h)), np.sin(np.radians(h))]
    inlier = np.ones(len(ids), bool)
    for _ in range(3):
        km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(U[inlier])
        lab = km.predict(U)
        centre_h = np.degrees(np.arctan2(km.cluster_centers_[:, 1], km.cluster_centers_[:, 0]))
        d = np.abs((h - centre_h[lab] + 180) % 360 - 180)
        thr = np.array([max(min_deg, spread_k * np.median(d[inlier & (lab == c)])) for c in (0, 1)])
        inlier = d <= thr[lab]

    big = int(np.argmax(np.bincount(lab[inlier], minlength=2)))
    team_of = {big: 0, 1 - big: 1}
    groups, colours, names = {}, {}, {}
    for c, g in team_of.items():
        centre = np.median(ab[inlier & (lab == c)], axis=0)
        colours[g] = _display_colour(centre)
        names[g] = colour_name(centre)
    if names[0] == names[1]:  # two similar kits: fall back to neutral labels
        names = {0: "Team A", 1: "Team B"}
    g_next = 2
    for i, t in enumerate(ids):
        if inlier[i]:
            groups[t] = team_of[int(lab[i])]
        else:
            groups[t], colours[g_next], names[g_next] = g_next, _display_colour(ab[i]), "Keeper"
            g_next += 1
    return groups, colours, names
