"""CFD fields of the shape data set on a regular, periodic grid.

The neural operator works on a regular grid. Each OpenFOAM solution (cell centres of one blade passage) is
interpolated onto a grid of one pitch in y and 70 mm in x around the blade. The cascade is periodic in y, so the
cell centres are repeated one pitch up and down before interpolating, and the Fourier layers see a field that is
genuinely periodic in that direction.

Inputs per grid point: signed distance to the blade (negative inside), a fluid mask, and the exit isentropic Mach
number and inlet angle as constant channels. The shape parameters are not inputs: the operator only sees the
geometry, so it can be applied to any outline, including blades with local bumps.

Outputs: Mach number, p / P0, Ux / a0 and Uy / a0 (as for the MeshGraphNet of turboai-shape-ml).

    bash scripts/run.sh python -m turboai_operator.grid          # writes the cache in $TURBOAI_RUNS/operator/
"""
from __future__ import annotations

import json
import math

import numpy as np
from matplotlib.path import Path as MPath
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

NX, NY = 128, 104                       # grid points along x and y (about 0.55 mm spacing)
X0, X1 = -0.015, 0.055                  # [m], 15 mm upstream of the leading edge to 18 mm behind the trailing edge
Y0 = -0.015                             # [m], lower edge of the periodic window
GAMMA, R_GAS = 1.4, 287.0
FIELDS = ["Mach", "p/P0", "Ux/a0", "Uy/a0"]


def grid_axes():
    from turboai.config import PITCH
    x = np.linspace(X0, X1, NX)
    y = Y0 + np.arange(NY) * PITCH / NY          # periodic: the last point is one step before Y0 + pitch
    return x, y


def _copies(blade, pitch):
    return [blade + [0.0, k * pitch] for k in (-1, 0, 1, 2)]


def geometry_channels(blade):
    """Signed distance to the blade (in pitches, negative inside) and fluid mask on the grid.

    ``blade`` are the wall face centres of the CFD case; they come in patch order, not along the surface, so they
    are first ordered into a closed outline (otherwise the inside test is meaningless).
    """
    from turboai.config import PITCH
    from turboai.post.post import order_outline
    blade = order_outline(np.asarray(blade, float))
    blade = np.vstack([blade, blade[:1]])
    x, y = grid_axes()
    X, Y = np.meshgrid(x, y)
    pts = np.c_[X.ravel(), Y.ravel()]
    inside = np.zeros(len(pts), bool)
    dense = []
    for b in _copies(blade, PITCH):
        inside |= MPath(b).contains_points(pts)
        seg = np.linspace(0, 1, 6)[:-1, None]
        dense.append((b[:-1, None, :] * (1 - seg) + b[1:, None, :] * seg).reshape(-1, 2))
    dist, _ = cKDTree(np.vstack(dense)).query(pts)
    sdf = np.where(inside, -dist, dist) / PITCH
    return sdf.reshape(NY, NX).astype(np.float32), (~inside).reshape(NY, NX).astype(np.float32)


def fields_on_grid(f):
    """Interpolate one solution (fields.npz) onto the grid; zero inside the blade."""
    from turboai.config import PITCH
    from turboai.dataset.phase2_campaign import P0_FIXED, T0_FIXED
    a0 = math.sqrt(GAMMA * R_GAS * T0_FIXED)
    xy = f["xy"]
    vals = np.c_[f["Mach"], f["p"] / P0_FIXED, f["Ux"] / a0, f["Uy"] / a0]
    xy3 = np.vstack([xy + [0.0, k * PITCH] for k in (-1, 0, 1)])
    v3 = np.tile(vals, (3, 1))
    x, y = grid_axes()
    X, Y = np.meshgrid(x, y)
    out = LinearNDInterpolator(xy3, v3, fill_value=np.nan)(X, Y)          # (NY, NX, 4)
    sdf, mask = geometry_channels(f["blade_xy"])
    out = np.nan_to_num(out, nan=0.0) * mask[..., None]
    return np.moveaxis(out, -1, 0).astype(np.float32), sdf, mask


def build(name="geo_v1"):
    from turboai.config import RUNS
    d = RUNS / "datasets" / name
    plan = json.loads((d / "plan.json").read_text())
    Y, SDF, MASK, cond, ids, split = [], [], [], [], [], []
    for row in plan:
        res = d / "cases" / row["id"] / "results" / "fields.npz"
        if not res.exists():
            continue
        y, sdf, mask = fields_on_grid(np.load(res))
        Y.append(y), SDF.append(sdf), MASK.append(mask)
        cond.append([row["M2is"], row["alpha_in_deg"]])
        ids.append(row["id"]), split.append(row["split"])
        print(row["id"], flush=True)
    out = RUNS / "operator"
    out.mkdir(parents=True, exist_ok=True)
    x, yy = grid_axes()
    np.savez_compressed(out / f"{name}_grid.npz", Y=np.array(Y), sdf=np.array(SDF), mask=np.array(MASK),
                        cond=np.array(cond, np.float32), ids=np.array(ids), split=np.array(split), x=x, y=yy,
                        fields=np.array(FIELDS))
    return out / f"{name}_grid.npz"


if __name__ == "__main__":
    print("wrote", build())
