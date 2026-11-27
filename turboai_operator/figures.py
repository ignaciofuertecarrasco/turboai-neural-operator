"""Figures: field comparison on an unseen blade and an out-of-family blade, and the error summary.

    bash scripts/run.sh python -m turboai_operator.figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from turboai_operator import RESULTS  # noqa: E402

FIG = RESULTS / "figures"
MGN = Path(__file__).resolve().parents[2] / "turboai-shape-ml" / "results" / "gnn" / "metrics.json"


def _show(ax, x, y, img, mask, cmap, vmin, vmax, title):
    a = np.ma.masked_where(mask < 0.5, img)
    im = ax.pcolormesh(x, y, a, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    ax.set_facecolor("0.75")
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title, fontsize=9.5)
    return im


def fields():
    p = np.load(RESULTS / "predictions.npz", allow_pickle=True)
    b = np.load(RESULTS / "baseline_predictions.npz", allow_pickle=True)
    x, y = p["x"] * 1e3, p["y"] * 1e3
    cases = [("te0021", "unseen blade of the family"), ("od0011", "out-of-family blade (local bump)")]
    fig, axs = plt.subplots(len(cases), 4, figsize=(14.5, 7.4))
    for row, (cid, label) in zip(axs, cases):
        i = list(p["ids"]).index(cid)
        j = list(b["ids"]).index(cid)
        t, f, g, m = p["true"][i, 0], p["pred"][i, 0], b["pred"][j, 0], p["mask"][i]
        im0 = _show(row[0], x, y, t, m, "turbo", 0, 1.2, f"CFD (OpenFOAM), {cid}\n{label}")
        _show(row[1], x, y, f, m, "turbo", 0, 1.2, "neural operator (PhysicsNeMo FNO)")
        im2 = _show(row[2], x, y, np.abs(f - t), m, "magma_r", 0, 0.15, "|error|, neural operator")
        _show(row[3], x, y, np.abs(g - t), m, "magma_r", 0, 0.15, "|error|, POD-GP baseline")
    fig.subplots_adjust(left=0.02, right=0.9, top=0.9, bottom=0.03, wspace=0.08, hspace=0.25)
    c1 = fig.add_axes([0.915, 0.55, 0.012, 0.33])
    fig.colorbar(im0, cax=c1, label="Mach number")
    c2 = fig.add_axes([0.915, 0.1, 0.012, 0.33])
    fig.colorbar(im2, cax=c2, label="absolute error in Mach number")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fields.png", dpi=150)
    plt.close(fig)


def summary():
    fno = json.loads((RESULTS / "metrics.json").read_text())
    pod = json.loads((RESULTS / "baseline_podgp.json").read_text())
    mgn = json.loads(MGN.read_text()) if MGN.exists() else None
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    labels = ["test blades\n(in the family)", "out-of-family blades\n(local bumps)"]
    w = 0.26
    for k, (name, src, col) in enumerate((("POD-GP (needs the shape parameters)", pod, "C7"),
                                          ("neural operator (reads the geometry)", fno, "C0"))):
        v = [src[s]["rel_l2"]["Mach"] for s in ("test", "ood")]
        ax[0].bar(np.arange(2) + (k - 0.5) * w, v, w, color=col, label=name)
        u = [src[s]["mae_mach_near_wall"] for s in ("test", "ood")]
        ax[1].bar(np.arange(2) + (k - 0.5) * w, u, w, color=col, label=name)
    if mgn:
        v = [mgn["test"]["rel_l2"]["Mach"], mgn["ood"]["rel_l2"]["Mach"]]
        ax[0].bar(np.arange(2) + 1.5 * w, v, w, color="C2", label="MeshGraphNet (turboai-shape-ml, on its mesh)")
    for a in ax:
        a.set_xticks(np.arange(2) + (0.25 * w if a is ax[0] and mgn else 0), labels)
        a.grid(axis="y", alpha=0.3)
        a.set_axisbelow(True)
    ax[0].set_ylabel("relative L2 error of the Mach field")
    ax[0].set_title("Whole passage", fontsize=10)
    ax[1].set_ylabel("mean |error| of the Mach number")
    ax[1].set_title("Within 2 mm of the blade surface", fontsize=10)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "errors.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fields()
    summary()
    print("figures in", FIG)
