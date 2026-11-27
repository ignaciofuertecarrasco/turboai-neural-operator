"""Train a PhysicsNeMo Fourier neural operator on the cascade fields and evaluate it.

Input channels: signed distance to the blade, fluid mask, exit isentropic Mach number and inlet angle (both as
constant channels); the FNO adds the grid coordinates itself. Output channels: Mach, p/P0, Ux/a0, Uy/a0,
standardised with the training statistics. The loss is the mean squared error over fluid points only.

    bash scripts/run.sh python -m turboai_operator.train --epochs 300
    bash scripts/run.sh python -m turboai_operator.train --evaluate-only

Writes results/fno.pt, results/metrics.json and results/predictions.npz (a few cases, for the figures).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from turboai_operator import RESULTS

FIG_CASES = ("te0002", "te0021", "od0010", "od0011")
WALL_BAND = 0.002                      # [m] near-wall band for the local error metric


def wall_mae(P, d):
    """Mean absolute error of the Mach number within WALL_BAND of the blade surface, per case."""
    from turboai.config import PITCH
    band = d["mask"] * (d["sdf"] < WALL_BAND / PITCH)
    return (np.abs(P[:, 0] - d["Y"][:, 0]) * band).sum((1, 2)) / band.sum((1, 2))


def load(name="geo_v1"):
    from turboai.config import RUNS
    return np.load(RUNS / "operator" / f"{name}_grid.npz", allow_pickle=True)


def inputs(d):
    """(N, 4, NY, NX): signed distance, mask, normalised exit Mach number and inlet angle."""
    n, _, ny, nx = d["Y"].shape
    c = d["cond"]
    m = np.broadcast_to(((c[:, 0] - 0.875) / 0.1)[:, None, None], (n, ny, nx))
    a = np.broadcast_to((c[:, 1] / 10.0)[:, None, None], (n, ny, nx))
    return np.stack([d["sdf"] * 5.0, d["mask"], m, a], 1).astype(np.float32)


def model(args=None):
    from physicsnemo.models.fno import FNO
    return FNO(in_channels=4, out_channels=4, dimension=2, latent_channels=32, num_fno_layers=4,
               num_fno_modes=[16, 16], padding=8, decoder_layers=1, decoder_layer_size=64, coord_features=True)


def stats(Y, mask):
    """Mean and standard deviation of each output over the fluid points of the training set."""
    w = mask[:, None]
    mean = (Y * w).sum((0, 2, 3)) / w.sum((0, 2, 3))
    var = (((Y - mean[None, :, None, None]) ** 2) * w).sum((0, 2, 3)) / w.sum((0, 2, 3))
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def rel_l2(pred, true, mask):
    """Relative L2 error of each field over the fluid points, per case: shape (N, 4)."""
    w = mask[:, None]
    num = np.sqrt(((pred - true) ** 2 * w).sum((2, 3)))
    den = np.sqrt((true ** 2 * w).sum((2, 3)))
    return num / den


def train(epochs=300, batch=8, lr=2e-3, threads=10, seed=0):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    d = load()
    X, Y, M = inputs(d), d["Y"], d["mask"]
    tr = d["split"] == "train"
    mean, std = stats(Y[tr], M[tr])
    Yn = (Y - mean[None, :, None, None]) / std[None, :, None, None]
    xt, yt, mt = map(torch.from_numpy, (X[tr], Yn[tr].astype(np.float32), M[tr].astype(np.float32)))
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(tr.sum() / batch)))
    history, t0 = [], time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        loss_sum = 0.0
        for i in range(0, len(xt), batch):
            j = perm[i:i + batch]
            out = net(xt[j])
            w = mt[j][:, None]
            loss = (((out - yt[j]) ** 2) * w).sum() / (w.sum() * out.shape[1])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss) * len(j)
        history.append([ep, loss_sum / len(xt), time.time() - t0])
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep:4d}  loss {loss_sum / len(xt):.5f}  {time.time() - t0:7.0f} s", flush=True)
    RESULTS.mkdir(exist_ok=True)
    torch.save(dict(state=net.state_dict(), mean=mean, std=std), RESULTS / "fno.pt")
    (RESULTS / "train_history.json").write_text(json.dumps(history))
    return net


def predict(net=None):
    import torch

    d = load()
    ck = torch.load(RESULTS / "fno.pt", weights_only=False)
    if net is None:
        net = model()
        net.load_state_dict(ck["state"])
    net.eval()
    X = inputs(d)
    with torch.no_grad():
        P = np.concatenate([net(torch.from_numpy(X[i:i + 16])).numpy() for i in range(0, len(X), 16)])
    P = P * ck["std"][None, :, None, None] + ck["mean"][None, :, None, None]
    return d, P * d["mask"][:, None]


def evaluate(net=None):
    from turboai_operator.grid import FIELDS
    d, P = predict(net)
    t0 = time.time()
    _ = predict(net)
    ms = (time.time() - t0) / len(P) * 1e3
    err = rel_l2(P, d["Y"], d["mask"])
    mae_mach = (np.abs(P[:, 0] - d["Y"][:, 0]) * d["mask"]).sum((1, 2)) / d["mask"].sum((1, 2))
    mae_wall = wall_mae(P, d)
    out = dict(model="PhysicsNeMo FNO, 4 Fourier layers, 16 x 16 modes, 32 channels",
               n_parameters=int(sum(p.numel() for p in model().parameters())), ms_per_case=ms)
    for s in ("train", "test", "ood"):
        k = d["split"] == s
        out[s] = dict(n=int(k.sum()), rel_l2={f: float(err[k, i].mean()) for i, f in enumerate(FIELDS)},
                      mae_mach=float(mae_mach[k].mean()), mae_mach_near_wall=float(mae_wall[k].mean()),
                      per_case_rel_l2_mach={str(c): float(e) for c, e in zip(d["ids"][k], err[k, 0])})
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=1))
    sel = [list(d["ids"]).index(c) for c in FIG_CASES if c in list(d["ids"])]
    np.savez_compressed(RESULTS / "predictions.npz", ids=d["ids"][sel], true=d["Y"][sel], pred=P[sel],
                        mask=d["mask"][sel], sdf=d["sdf"][sel], x=d["x"], y=d["y"], cond=d["cond"][sel])
    for s in ("test", "ood"):
        print(s, {f: round(v, 4) for f, v in out[s]["rel_l2"].items()}, "Mach MAE", round(out[s]["mae_mach"], 4),
              "near wall", round(out[s]["mae_mach_near_wall"], 4))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--evaluate-only", action="store_true")
    a = ap.parse_args()
    evaluate(None if a.evaluate_only else train(a.epochs, threads=a.threads))
