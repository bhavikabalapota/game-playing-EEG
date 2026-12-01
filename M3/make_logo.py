"""Draw the Team Beans logo (three coffee beans, transparent background)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D

OUT = Path(__file__).resolve().parent / "figures" / "beans_logo.png"


def bean(ax, x, y, w, h, angle, body, edge, crease):
    tr = Affine2D().rotate_deg(angle).translate(x, y) + ax.transData
    # soft shadow
    ax.add_patch(Ellipse((0.04 * w, -0.05 * h), w, h, transform=tr, color="black", alpha=0.18, lw=0))
    ax.add_patch(Ellipse((0, 0), w, h, transform=tr, facecolor=edge, lw=0))
    ax.add_patch(Ellipse((-0.03 * w, 0.03 * h), w * 0.9, h * 0.88, transform=tr, facecolor=body, lw=0))
    # highlight
    ax.add_patch(Ellipse((-0.18 * w, 0.2 * h), w * 0.35, h * 0.22, transform=tr, facecolor="white", alpha=0.22, lw=0))
    # S-shaped crease along the long axis
    t = np.linspace(-0.42, 0.42, 60)
    xs = t * w
    ys = 0.09 * h * np.sin(t / 0.42 * np.pi)
    verts = np.c_[xs, ys]
    ax.add_patch(PathPatch(MPath(verts), transform=tr, fill=False, lw=w * 6, edgecolor=crease, capstyle="round"))


fig = plt.figure(figsize=(3, 2.2), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 3); ax.set_ylim(0, 2.2); ax.axis("off")
bean(ax, 0.95, 1.05, 1.25, 0.82, 35, "#8B5A2B", "#5C3A1A", "#3B2410")
bean(ax, 2.05, 1.30, 1.15, 0.76, -25, "#A0662F", "#6B4220", "#3B2410")
bean(ax, 1.55, 0.55, 1.05, 0.70, 5, "#7A4B22", "#4E3016", "#2E1B0B")
fig.savefig(OUT, transparent=True, bbox_inches="tight", pad_inches=0.02)
print("saved", OUT)
