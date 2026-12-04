#!/usr/bin/env python3
"""Figure 1, schematic row: the rig (a), the task (b) and why the background sets the best wait (c).

a  The rig in a 3/4 (oblique) view: a head-fixed mouse (head bar clamped from above) in a clear tube,
   facing a large screen straight ahead, licking a short spout pointed at its mouth. The screen is drawn green, as at cue on.
b  One example trial per cohort, to scale from cue on (Long on top, where the events are labeled;
   Short below on the same time axis). Cue on turns the screen green and starts the background; a
   lick in the background restarts it from that lick; after the drawn background (Short 0.8-1.2 s,
   Long 4-6 s, 0.1 s steps) the screen turns black (cue off) and the wait starts; the decision lick
   ends the wait and is rewarded (5 ul) with probability p(wait); 3 s of consumption; the next trial
   starts with no inter-trial interval. Example times are illustrative (one restart per trial;
   waits near each cohort's mean). Period colors are Figure 3's.
c  top: P(reward) = 0.9 (1 - exp(-t / 3)), the same for both cohorts. Bottom: the reward rate this gives,
   p(t) R / (t_bg + t + 3 s), at each cohort's mean drawn background (1 s, 5 s); dot and dashed line = the
   rate-maximizing wait. fig1.py j redraws the rate per mouse at the background it experienced.

Screen colors are the task program's (krave `hardware/visual.py`): fill (0, 255, 0) at cue on,
(0, 0, 0) at cue off.


Run:  python analysis/paper/fig1_task.py     -> <data>/paper/figures/fig1_schematic.png (preview of row 1)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon,
                                Rectangle)
from matplotlib.transforms import Affine2D
from scipy.spatial import ConvexHull

import paper_style as S
from paper_style import C

H = 0.62                      # bar height (seconds of x, since panel b is drawn at equal aspect)
TRIALS = {                    # from cue on (s): background lick, drawn background, wait
    "l": dict(lick=1.6, drawn=5.0, wait=3.6, drawn_txt="drawn 4–6 s"),
    "s": dict(lick=0.55, drawn=1.0, wait=2.2, drawn_txt="drawn 0.8–1.2 s"),
}
ROW_Y = {"l": 0.0, "s": -2.75}
LICK_BG = "#4d4d4d"

SCREEN_ON, SCREEN_OFF, BEZEL = "#00ff00", "#000000", "#1a1a1a"   # krave visual.py
FUR, FUR_EDGE, PINK, PINK_EDGE = "#6b6771", "#4a4750", "#eaa9b4", "#cf8595"
METAL, METAL_EDGE = "#c3c6ca", "#7f8388"
TUBE, TUBE_EDGE = "#d6e2ea", "#8fa3b3"


# --------------------------------------------------------------------------------------------
# icons (panels a and b are drawn at equal aspect, so circles stay round)
# --------------------------------------------------------------------------------------------
def screen_icon(ax, x, y, on, w=0.66, h=0.44):
    """The cue: the screen, green at cue on, black at cue off."""
    if on:
        ax.add_patch(FancyBboxPatch((x - w / 2 - 0.13, y - h / 2 - 0.13), w + 0.26, h + 0.26,
                                    boxstyle="round,pad=0,rounding_size=0.12", fc=SCREEN_ON, ec="none",
                                    alpha=0.2, zorder=5))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=SCREEN_ON if on else SCREEN_OFF, ec=BEZEL, lw=0.9, zorder=7))
    ax.plot([x, x], [y - h / 2, y - h / 2 - 0.1], color=BEZEL, lw=0.9, zorder=6)
    ax.plot([x - 0.13, x + 0.13], [y - h / 2 - 0.1] * 2, color=BEZEL, lw=0.9, solid_capstyle="round", zorder=6)


def drop(ax, x, y, r, z=7):
    """Water drop, pointed end up; (x, y) is its center."""
    t = np.linspace(0, 2 * np.pi, 120)
    xs = x + r * np.sin(t) * np.sin(t / 2) ** 1.1
    ys = y + 1.25 * r * np.cos(t)
    ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, fc=S.OUTCOME[1], ec="#174f86", lw=0.6, zorder=z))
    ax.add_patch(Circle((x - 0.32 * r, y - 0.1 * r), 0.2 * r, fc="white", ec="none", alpha=0.75, zorder=z + 0.5))


def spout_drop(ax, x, y, r=0.17):
    """Lick spout with a water drop (the reward); (x, y) is the drop's center."""
    ax.add_patch(Rectangle((x - 0.07, y + 1.35 * r), 0.14, 0.42, fc="#b9b9b9", ec="#8a8a8a", lw=0.5, zorder=6))
    drop(ax, x, y, r)


# --------------------------------------------------------------------------------------------
# panel a: the rig
# --------------------------------------------------------------------------------------------
def _curve(start, segs, closed=True):
    verts, codes = [start], [Path.MOVETO]
    for c1, c2, p in segs:
        verts += [c1, c2, p]
        codes += [Path.CURVE4] * 3
    if closed:
        verts.append(start)
        codes.append(Path.CLOSEPOLY)
    return Path(verts, codes)


# Rig coordinates: x along the mouse (screen at x = 0), y up, z depth (away from the viewer).
# Oblique projection: depth recedes up and to the right, so the screen's face (the x = 0 plane, facing
# the mouse) shows as a slanted panel and the mouse's side profile keeps its true shape.
KX, KY = 0.5 * np.cos(np.deg2rad(35)), 0.5 * np.sin(np.deg2rad(35))
MOUSE_AT = (3.0, 1.0, 3.0)          # where the mouse drawing's origin (its nose) sits
BASE_Y = 0.58                       # top of the base plate; the tube rests on it


def P(x, y, z):
    return (x + KX * z, y + KY * z)


def _poly(pts, **kw):
    return Polygon([P(*q) for q in pts], closed=True, **kw)


def _cylinder(ax, x0, x1, yc, zc, r, fc, ec, lw, alpha, z, ends=True):
    """A cylinder along x: the hull of its two end circles, plus the end outlines."""
    phi = np.linspace(0, 2 * np.pi, 90)
    rims = [np.array([P(x, yc + r * np.sin(f), zc + r * np.cos(f)) for f in phi]) for x in (x0, x1)]
    pts = np.vstack(rims)
    ax.add_patch(Polygon(pts[ConvexHull(pts).vertices], fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))
    if ends:
        for rim in rims:
            ax.add_patch(Polygon(rim, fc="none", ec=ec, lw=lw, zorder=z + 0.05))


def mouse(ax, tr):
    """Side view, facing left, nose at the origin of `tr`."""
    k = dict(transform=tr)
    body = _curve((0.0, 0.25), [
        ((0.3, 0.55), (0.75, 0.95), (1.3, 1.05)),      # snout to forehead
        ((1.9, 1.18), (2.6, 1.55), (3.4, 1.6)),        # to the shoulders
        ((4.4, 1.68), (5.5, 1.55), (5.95, 1.05)),      # back to rump
        ((6.25, 0.7), (6.3, 0.35), (6.1, 0.15)),       # rump
        ((5.6, -0.12), (4.5, -0.12), (3.6, -0.05)),    # belly
        ((2.9, 0.0), (2.2, -0.08), (1.5, -0.05)),      # chest
        ((1.0, -0.03), (0.5, 0.02), (0.18, 0.12)),     # chin
        ((0.08, 0.16), (0.02, 0.2), (0.0, 0.25)),
    ])
    tail = _curve((6.05, 0.32), [((6.7, 0.3), (7.3, 0.05), (7.7, -0.45))], closed=False)
    ax.add_patch(PathPatch(tail, fc="none", ec="#cf9fa8", lw=1.4, capstyle="round", zorder=2, **k))
    # far ear, peeking out behind the head (one head-width deeper)
    ax.add_patch(Ellipse((2.36, 1.56), 0.56, 0.74, angle=-15, fc=FUR_EDGE, ec=FUR_EDGE, lw=0.5, zorder=2.9, **k))
    ax.add_patch(Ellipse((2.38, 1.55), 0.3, 0.44, angle=-15, fc=PINK_EDGE, ec="none", zorder=2.95, **k))
    # tongue out to the spout's tip (drawn under the head, so it leaves from the mouth)
    ax.add_patch(Ellipse((0.02, 0.06), 0.36, 0.13, angle=12, fc=PINK, ec=PINK_EDGE, lw=0.4, zorder=2.8, **k))
    ax.add_patch(PathPatch(body, fc=FUR, ec=FUR_EDGE, lw=0.5, zorder=3, **k))
    haunch = _curve((4.45, 0.02), [((4.55, 0.75), (5.25, 1.0), (5.75, 0.72))], closed=False)
    ax.add_patch(PathPatch(haunch, fc="none", ec=FUR_EDGE, lw=0.5, alpha=0.7, zorder=3.2, **k))
    ax.add_patch(Ellipse((2.02, 1.33), 0.6, 0.8, angle=-15, fc=FUR, ec=FUR_EDGE, lw=0.5, zorder=3.4, **k))
    ax.add_patch(Ellipse((2.04, 1.31), 0.34, 0.5, angle=-15, fc=PINK, ec="none", zorder=3.5, **k))
    ax.add_patch(Ellipse((2.2, -0.09), 0.36, 0.13, fc=PINK, ec=PINK_EDGE, lw=0.3, zorder=3.3, **k))   # forepaw
    ax.add_patch(Ellipse((4.95, -0.11), 0.58, 0.14, fc=PINK, ec=PINK_EDGE, lw=0.3, zorder=3.3, **k))  # hind foot
    ax.add_patch(Circle((0.86, 0.64), 0.1, fc="#151515", ec="none", zorder=4, **k))
    ax.add_patch(Circle((0.83, 0.67), 0.032, fc="white", ec="none", zorder=4.1, **k))
    ax.add_patch(Circle((0.03, 0.25), 0.07, fc=PINK, ec=PINK_EDGE, lw=0.3, zorder=4, **k))
    for y1 in (0.62, 0.38, 0.12):
        ax.plot([0.34, -0.55], [0.3, y1], color="#a3a3a3", lw=0.35, zorder=4, **k)


def rig(ax):
    mx, my, mz = MOUSE_AT

    # the screen: large, straight ahead; dark frame, thin white line, inner dark line, green face
    y0, y1, z0, z1, d = -0.8, 4.6, -0.5, 6.5, 0.28
    frame = "#3d3a3a"
    ax.add_patch(_poly([(-d, y0, z0), (0, y0, z0), (0, y1, z0), (-d, y1, z0)], fc="#262323", ec="none", zorder=1))
    ax.add_patch(_poly([(-d, y1, z0), (0, y1, z0), (0, y1, z1), (-d, y1, z1)], fc="#262323", ec="none", zorder=1))
    for inset, fc in ((0.0, frame), (0.2, "white"), (0.25, frame), (0.33, SCREEN_ON)):
        zi = 2 * inset                     # depth is drawn at half scale; keep the bands even
        ax.add_patch(_poly([(0, y0 + inset, z0 + zi), (0, y1 - inset, z0 + zi), (0, y1 - inset, z1 - zi),
                            (0, y0 + inset, z1 - zi)], fc=fc, ec="none", zorder=1.1 + inset))

    # base plate under the tube and the spout
    xb0, xb1, zb0, zb1, yb = 1.75, 9.9, 1.3, 4.7, BASE_Y - 0.2
    ax.add_patch(_poly([(xb0, BASE_Y, zb0), (xb1, BASE_Y, zb0), (xb1, BASE_Y, zb1), (xb0, BASE_Y, zb1)],
                       fc="#b9bdc2", ec="none", zorder=1.5))
    ax.add_patch(_poly([(xb0, yb, zb0), (xb1, yb, zb0), (xb1, BASE_Y, zb0), (xb0, BASE_Y, zb0)],
                       fc="#7d8186", ec="none", zorder=1.5))
    ax.add_patch(_poly([(xb1, yb, zb0), (xb1, yb, zb1), (xb1, BASE_Y, zb1), (xb1, BASE_Y, zb0)],
                       fc="#94989d", ec="none", zorder=1.5))

    # head fixation: a head bar across the skull, clamped at both ends in a bracket from above
    xh, yh, zn, zf = mx + 1.6, my + 1.15, mz - 0.95, mz + 0.95
    ytop = yh + 2.0
    for zz, zo in ((zf, 2.0), (zn, 6.2)):            # far post behind the head and ear, near post in front
        ax.plot(*zip(P(xh, yh, zz), P(xh, ytop, zz)), color=METAL_EDGE, lw=2.6, solid_capstyle="butt", zorder=zo)
        ax.plot(*zip(P(xh, yh, zz), P(xh, ytop, zz)), color=METAL, lw=1.7, solid_capstyle="butt", zorder=zo + 0.01)
        cx, cy = P(xh, yh, zz)
        ax.add_patch(FancyBboxPatch((cx - 0.14, cy - 0.12), 0.28, 0.26, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#6b6f74", ec="#4f5358", lw=0.4, zorder=zo + 0.02))
    ax.plot(*zip(P(xh, ytop, zn), P(xh, ytop, zf)), color=METAL_EDGE, lw=2.6, solid_capstyle="round", zorder=2.1)
    ax.plot(*zip(P(xh, ytop, zn), P(xh, ytop, zf)), color=METAL, lw=1.7, solid_capstyle="round", zorder=2.11)
    # the bar itself: near half over the head, far half under the ear
    ax.plot(*zip(P(xh, yh, zn), P(xh, yh, mz)), color="#4f5358", lw=2.4, solid_capstyle="butt", zorder=4.9)
    ax.plot(*zip(P(xh, yh, mz), P(xh, yh, zf)), color="#4f5358", lw=2.4, solid_capstyle="butt", zorder=3.3)

    mouse(ax, Affine2D().translate(*P(mx, my, mz)) + ax.transData)

    # the clear tube around the body, resting on the base, with the head out of its front end
    r = 1.16
    _cylinder(ax, mx + 1.95, mx + 6.55, BASE_Y + r, mz, r, TUBE, TUBE_EDGE, 0.7, 0.4, 5)
    ax.plot(*zip(P(mx + 2.4, BASE_Y + 1.85 * r, mz - 0.45 * r), P(mx + 6.1, BASE_Y + 1.85 * r, mz - 0.45 * r)),
            color="white", lw=0.9, alpha=0.85, solid_capstyle="round", zorder=5.2)

    # lick spout: short, straight at the mouth, on a post from the base
    ys = my + 0.06
    _cylinder(ax, mx - 0.98, mx - 0.5, ys, mz, 0.16, "#eef0f2", "#8a8f94", 0.5, 1.0, 6)
    ax.plot(*zip(P(mx - 0.5, ys, mz), P(mx - 0.13, ys, mz)), color=METAL_EDGE, lw=1.1, solid_capstyle="round",
            zorder=6.1)
    ax.plot(*zip(P(mx - 0.74, BASE_Y, mz), P(mx - 0.74, ys - 0.16, mz)), color=METAL_EDGE, lw=1.4, zorder=5.9)

    ax.set_xlim(-0.75, 12.2)
    ax.set_ylim(-1.1, 6.6)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.axis("off")


# --------------------------------------------------------------------------------------------
# panel b: the trial
# --------------------------------------------------------------------------------------------
def trial_row(ax, g, annotate):
    t = TRIALS[g]
    y = ROW_Y[g]
    a = t["lick"]
    off = a + t["drawn"]
    dec = off + t["wait"]
    end = dec + 3.0
    top, low = y + H / 2, y - H / 2

    # the row is one rounded bar; the periods are clipped to it, separated by thin white lines
    clip = FancyBboxPatch((0, low), end, H, boxstyle="round,pad=0,rounding_size=0.16",
                          fc="none", ec="none", transform=ax.transData)
    ax.add_patch(clip)
    segs = [(0, off, S.PERIOD_FILL["background"]), (off, dec, S.PERIOD_FILL["wait"]),
            (dec, end, S.PERIOD_FILL["consumption"])]
    for x0, x1, fc in segs:
        r = Rectangle((x0, low), x1 - x0, H, fc=fc, ec="none", zorder=2)
        ax.add_patch(r)
        r.set_clip_path(clip)
    for x in (off, dec):
        ax.plot([x, x], [low, top], color="white", lw=1.0, zorder=3)

    # period names inside the bar, where they fit
    kw = dict(ha="center", va="center", fontsize=6.5, zorder=4)
    if annotate:
        ax.text((a + off) / 2, y, "background", color=S.PERIOD_TXT["background"], **kw)
    ax.text((off + dec) / 2, y, "wait", color=S.PERIOD_TXT["wait"], **kw)
    ax.text((dec + end) / 2, y, "consumption", color=S.PERIOD_TXT["consumption"], **kw)

    # licks, as ticks on the bar's top edge
    y0 = top + 0.06
    ax.plot([a, a], [y0, y0 + 0.28], color=LICK_BG, lw=1.0, solid_capstyle="butt", zorder=4)
    ax.plot([dec, dec], [y0, y0 + 0.42], color=S.INK, lw=1.5, solid_capstyle="butt", zorder=4)
    for k in range(1, 10):
        x = dec + 0.155 * k
        ax.plot([x, x], [y0, y0 + 0.22], color=S.PERIOD_TXT["consumption"], lw=0.7, solid_capstyle="butt", zorder=4)

    # a background lick restarts the background: arrow back to the start of the bar
    if annotate:
        yb = low - 0.07
        ax.add_patch(FancyArrowPatch((a - 0.03, yb), (0.1, yb), connectionstyle="arc3,rad=-0.55",
                                     arrowstyle="-|>,head_length=2.6,head_width=1.5", lw=0.8,
                                     color=S.PERIOD_TXT["background"], zorder=4))

    # the drawn background (from the last background lick) and the 3 s of consumption, bracketed under the bar
    yk = low - 0.2
    for x0, x1, txt in ((a, off, t["drawn_txt"]), (dec, end, "3 s")):
        ax.plot([x0, x0, x1, x1], [yk + 0.08, yk, yk, yk + 0.08], color=S.GRAY, lw=0.6, zorder=3)
        ax.text((x0 + x1) / 2, yk - 0.1, txt, ha="center", va="top", fontsize=6, color=S.GRAY)

    # the next trial starts at once
    ax.add_patch(FancyArrowPatch((end + 0.08, y), (end + 0.55, y), arrowstyle="-|>,head_length=2.4,head_width=1.4",
                                 lw=0.7, color=S.GRAY, zorder=3))

    ax.text(-0.45, y, S.GROUP_NAME[g], ha="right", va="center", fontsize=7, fontweight="bold", color=S.GROUP[g])

    if annotate:
        ax.text(a / 2, low - 0.62, "lick restarts\nbackground", ha="center", va="top", fontsize=5.6,
                color=S.PERIOD_TXT["background"], linespacing=1.05)
        ax.text(end + 0.65, y, "next\ntrial", ha="left", va="center", fontsize=5.6, color=S.GRAY, linespacing=1.05)
        # events: icon, then label, over the event time
        yi = top + 1.0
        events = [(0.0, "cue on", lambda x: screen_icon(ax, x, yi, on=True)),
                  (off, "cue off", lambda x: screen_icon(ax, x, yi, on=False)),
                  (dec, "decision lick", lambda x: spout_drop(ax, x, yi - 0.05))]
        for x, lab, draw in events:
            draw(x)
            ax.text(x, yi + 0.68, lab, ha="center", va="bottom", fontsize=6.5, color=S.INK)
            ax.plot([x, x], [top + 0.04, yi - 0.45], color=S.LIGHT, lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
        ax.text(dec + 0.38, yi - 0.05, "5 µl with\nprobability p(wait)", ha="left", va="center", fontsize=5.6,
                color=S.OUTCOME[1], linespacing=1.05)
        ax.text(a, top + 0.4, "lick", ha="center", va="bottom", fontsize=5.6, color=LICK_BG)

    return end


def panel_trial(ax):
    ends = [trial_row(ax, g, annotate=(g == "l")) for g in ("l", "s")]
    # 1 s scale bar under the Short row, right side
    x1 = max(ends)
    ys = ROW_Y["s"] - H / 2 - 0.55
    ax.plot([x1 - 1, x1], [ys, ys], color=S.INK, lw=1.0, solid_capstyle="butt")
    ax.text(x1 - 0.5, ys - 0.12, "1 s", ha="center", va="top", fontsize=6)
    ax.set_xlim(-1.75, x1 + 1.6)
    ax.set_ylim(ys - 0.55, ROW_Y["l"] + H / 2 + 2.05)
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.axis("off")


# --------------------------------------------------------------------------------------------
# panel c: the reward function (top) and the reward rate it gives each cohort (bottom). The rate here uses the
# drawn background (mean 1 s / 5 s); fig1.py j redraws it per mouse at the background each mouse experienced.
# --------------------------------------------------------------------------------------------
def panel_prob(ax, xlabel=True):
    t = np.linspace(0, 12, 600)
    ax.axhline(0.9, color=S.LIGHT, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.plot(t, C.reward_prob(t), color=S.INK, lw=1.2, zorder=3)
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 0.9])
    ax.set_yticklabels(["0", "0.5", "0.9"])
    ax.set_ylabel("P(reward)")
    if xlabel:
        ax.set_xlabel("wait (s)")
    else:
        ax.tick_params(labelbottom=False)


def panel_rate(ax):
    t = np.linspace(0.01, 12, 600)
    for g, (tx, ty) in (("s", (12, 0.43)), ("l", (12, 0.14))):
        tbg = C.BG_MEAN_S[g]
        col = S.GROUP[g]
        ax.plot(t, C.reward_rate(t, tbg), color=col, lw=1.2, zorder=3)
        t_opt, r_max = C.optimal_wait(tbg)
        ax.plot([t_opt, t_opt], [0, r_max], color=col, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
        ax.plot(t_opt, r_max, "o", ms=2.8, mfc=col, mec=S.INK, mew=0.4, zorder=4)
        ax.text(tx, ty, S.GROUP_NAME[g], ha="right", va="center", fontsize=6, color=col, fontweight="bold")
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(0, 0.47)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_yticklabels(["0", "0.2", "0.4"])
    ax.set_ylabel("reward rate (µl/s)")
    ax.set_xlabel("wait (s)")


def main():
    """Preview of the schematic row alone (the full figure is fig1.py)."""
    S.use()
    fig = plt.figure(figsize=(S.W_IN, 2.15))
    ax_rig = fig.add_axes([0.005, 0.1, 0.205, 0.8])
    ax_trial = fig.add_axes([0.24, 0.03, 0.58, 0.94])
    ax_p = fig.add_axes([0.87, 0.6, 0.12, 0.33])
    ax_r = fig.add_axes([0.87, 0.17, 0.12, 0.33])
    rig(ax_rig)
    panel_trial(ax_trial)
    panel_prob(ax_p, xlabel=False)
    panel_rate(ax_r)
    for x, s in ((0.012, "a"), (0.225, "b"), (0.82, "c")):
        fig.text(x, 0.965, s, fontsize=8, fontweight="bold", ha="left", va="top")
    S.save(fig, "fig1_schematic")


if __name__ == "__main__":
    main()
