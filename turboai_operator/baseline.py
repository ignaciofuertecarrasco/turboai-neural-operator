"""POD-GP baseline on the same grid: principal modes of the fields + one Gaussian process per mode.

It needs the shape parameters of the blade and cannot see a local bump: for the out-of-family blades it is given
the parameters of the nominal shape underneath the bump, which is exactly the information it would have in practice.

    bash scripts/run.sh python -m turboai_operator.baseline
"""
from __future__ import annotations

import json

import numpy as np

from turboai_operator import RESULTS
from turboai_operator.grid import FIELDS
from turboai_operator.train import load, rel_l2, wall_mae

PARAMS = ["a1", "a2", "a3", "b1", "b2", "dstagger", "M2is", "alpha_in_deg"]


def main(n_modes=16):
    from turboai.config import RUNS
    from turboai.ml.surrogates import PODGP

    d = load()
    plan = {r["id"]: r for r in json.loads((RUNS / "datasets" / "geo_v1" / "plan.json").read_text())}
    X = np.array([[plan[str(i)][k] for k in PARAMS] for i in d["ids"]])
    Y, M = d["Y"], d["mask"]
    tr = d["split"] == "train"
    pod = PODGP(n_modes=n_modes, feat="raw").fit(X[tr], Y[tr].reshape(tr.sum(), -1))
    P = pod.predict(X, return_std=False).reshape(Y.shape) * M[:, None]
    err = rel_l2(P, Y, M)
    mae = (np.abs(P[:, 0] - Y[:, 0]) * M).sum((1, 2)) / M.sum((1, 2))
    mae_wall = wall_mae(P, d)
    out = dict(model=f"POD ({n_modes} modes) + Gaussian processes on the 8 shape and operating parameters",
               energy=float(pod.energy[-1]))
    for s in ("train", "test", "ood"):
        k = d["split"] == s
        out[s] = dict(n=int(k.sum()), rel_l2={f: float(err[k, i].mean()) for i, f in enumerate(FIELDS)},
                      mae_mach=float(mae[k].mean()), mae_mach_near_wall=float(mae_wall[k].mean()))
        print(s, {f: round(v, 4) for f, v in out[s]["rel_l2"].items()}, "Mach MAE", round(out[s]["mae_mach"], 4),
              "near wall", round(out[s]["mae_mach_near_wall"], 4))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baseline_podgp.json").write_text(json.dumps(out, indent=1))
    sel = [list(d["ids"]).index(c) for c in ("te0002", "te0021", "od0010", "od0011")]
    np.savez_compressed(RESULTS / "baseline_predictions.npz", ids=d["ids"][sel], pred=P[sel])
    return out


if __name__ == "__main__":
    main()
