"""EXPLORATORY (2026-12-02; not frozen protocol; no model training; test people untouched).
Does the current-frame feature predict a manipulation onset in the next 0.5 s, and which object?

  python hot3d_tools/onset_probe.py <lance_dir> <emb_root> <out_dir> [--fig-dir D]     (GPU optional)

People: the 7 GT people of the old train + val tables (6 v4-train + P0001). Test people (P0003, P0010) never loaded.
Onset events (object poses, world frame, raw 30 fps rows):
  speed v[i, o] = |p(i+1) - p(i-1)| / (t(i+1) - t(i-1)) in cm/s; NaN if the object is invalid at i-1 or i+1 or a raw
  step > 50 ms. Per object a state machine: "armed" once the speed has been < 2 cm/s for >= 0.5 s without a break
  (NaN disarms and resets); speeds in [2, 5] keep the armed state; the first row with v > 5 while armed = onset, disarm.
Frames: every 3rd raw row of each recording (10 fps), only if raw rows [r-15, r+15] have no step > 50 ms.
Label: onset (any object) in raw rows (r, r+15] (next 0.5 s), yes / no; object = the first onset there.
Features at frame r:
  lewm_s<seed>  LeWM head v4 (11-person) encoder z (192) of frame r, seeds 3072 / 3073 / 3074;
  dino          DINOv2-small CLS + 2x2 grid (1920);
  motion        last 0.5 s = 5 steps of 100 ms (raw rows r-15..r): head translation speed, head rotation speed, left and
                right wrist speed (wrist = world motion, from the `action` column), wrist valid flags; gaze yaw, pitch,
                depth at r, r-3, .., r-15 + gaze_valid. Invalid parts = 0 with flag 0 (never a fake value).
  motion + each image feature (concatenated).
Probes: logistic regression (L2), inputs standardized on the training fold. Leave one person out over the 7 people.
  lambda in {1e-4, 1e-3, 1e-2, 1e-1} chosen by an inner hold-out of one training person (the next one in the list),
  then refit on all 6. Onset: AUC on the held-out person. Object: multinomial on positive frames only, logits limited
  to the objects valid at frame r; accuracy vs chance = uniform over the valid objects, and vs "most frequent training
  object among the valid ones".
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

PEOPLE = ("P0001", "P0002", "P0009", "P0011", "P0012", "P0014", "P0015")
SEEDS = (3072, 3073, 3074)
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
STILL, MOVE, STILL_S, AHEAD, FS = 2.0, 5.0, 0.5, 15, 3
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(lance_dir, cols):
    import lance
    import pyarrow as pa
    out = {c: [] for c in cols}; tab, trow = [], []
    for k, s in enumerate(("train", "val")):
        t = lance.dataset(f"{lance_dir}/hot3d_{s}_fov110.lance").to_table(columns=cols)
        for c in cols:
            a = t[c].combine_chunks()
            if pa.types.is_fixed_size_list(a.type):
                out[c].append(np.asarray(a.flatten()).reshape(len(a), -1))
            elif pa.types.is_string(a.type):
                out[c].append(np.asarray(a.to_pylist()).astype(str))
            else:
                out[c].append(np.asarray(a))
        tab.append(np.full(t.num_rows, k)); trow.append(np.arange(t.num_rows))
    D = {c: np.concatenate(v) for c, v in out.items()}
    D["table"], D["table_row"] = np.concatenate(tab), np.concatenate(trow)
    return D


def onsets(p, ok, t):
    """p [n, O, 3] cm, ok [n, O] valid, t [n] s for one recording -> onset bool [n, O], speed [n, O]."""
    n, O = ok.shape
    v = np.full((n, O), np.nan)
    if n < 3:
        return np.zeros((n, O), bool), v
    dt = np.diff(t); stepok = dt <= 0.05
    good = ok[2:] & ok[:-2] & (stepok[1:] & stepok[:-1])[:, None]
    sp = np.linalg.norm(p[2:] - p[:-2], axis=2) / (t[2:] - t[:-2])[:, None]
    v[1:-1] = np.where(good, sp, np.nan)
    on = np.zeros((n, O), bool)
    for o in range(O):
        if not ok[:, o].any():
            continue
        armed, still_t0 = False, None
        for i in range(n):
            x = v[i, o]
            if not np.isfinite(x):
                armed, still_t0 = False, None
                continue
            if x < STILL:
                still_t0 = t[i] if still_t0 is None else still_t0
                if t[i] - still_t0 >= STILL_S:
                    armed = True
            else:
                still_t0 = None
                if x > MOVE and armed:
                    on[i, o] = True; armed = False
    return on, v


def emb_map(d, N, table, trow, n_train):
    """cat-row -> embedding (float32), NaN rows where missing."""
    X = None
    for k, s in enumerate(("train", "val")):
        E = np.load(f"{d}/emb_{s}.npy", mmap_mode="r"); R = np.load(f"{d}/rows_{s}.npy")
        if X is None:
            X = np.full((N, E.shape[1]), np.nan, np.float32)
        X[R + (0 if k == 0 else n_train)] = np.asarray(E, np.float32)
    return X


def fit_lr(X, y, lam, ncls=None, mask=None, iters=200):
    """X [n, d] standardized torch, y long. Binary if ncls None. Returns (W, b)."""
    d = X.shape[1]; c = 1 if ncls is None else ncls
    W = torch.zeros(d, c, device=dev, requires_grad=True); b = torch.zeros(c, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ W + b
        if ncls is None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], y.float())
        else:
            loss = torch.nn.functional.cross_entropy(z.masked_fill(~mask, -1e9), y)
        loss = loss + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def auc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def std(Xtr, *Xs):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    T = lambda A: torch.from_numpy(((A - mu) / sd).astype(np.float32)).to(dev)
    return [T(Xtr)] + [T(A) for A in Xs]


def run_onset(X, y, per, P):
    tr, te = per != P, per == P
    inner = PEOPLE[(PEOPLE.index(P) + 1) % 7]
    itr, iva = tr & (per != inner), per == inner
    t = lambda a: torch.from_numpy(a).to(dev)

    def score(Xa, ya, Xb, yb, lam):
        A, B = std(Xa, Xb)
        W, b = fit_lr(A, t(ya), lam)
        return auc((B @ W + b).cpu().numpy()[:, 0], yb)
    best = max(LAMS, key=lambda l: score(X[itr], y[itr], X[iva], y[iva], l))
    return score(X[tr], y[tr], X[te], y[te], best), best


def run_obj(X, obj, valid, per, P, O):
    tr, te = per != P, per == P
    inner = PEOPLE[(PEOPLE.index(P) + 1) % 7]
    itr, iva = tr & (per != inner), per == inner
    t = lambda a: torch.from_numpy(a).to(dev)

    def acc(Xa, ya, ma, Xb, yb, mb, lam):
        A, B = std(Xa, Xb)
        W, b = fit_lr(A, t(ya), lam, O, t(ma))
        pr = (B @ W + b).masked_fill(~t(mb), -1e9).argmax(1).cpu().numpy()
        return float((pr == yb).mean())
    best = max(LAMS, key=lambda l: acc(X[itr], obj[itr], valid[itr], X[iva], obj[iva], valid[iva], l))
    a = acc(X[tr], obj[tr], valid[tr], X[te], obj[te], valid[te], best)
    freq = np.bincount(obj[tr], minlength=O).astype(float)
    pf = np.argmax(np.where(valid[te], freq[None] + 1e-9 * np.random.default_rng(0).random(valid[te].shape), -1), 1)
    return a, float((pf == obj[te]).mean()), float((1.0 / valid[te].sum(1)).mean()), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lance_dir"); ap.add_argument("emb_root"); ap.add_argument("out_dir"); ap.add_argument("--fig-dir", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    D = load(a.lance_dir, ["recording", "episode_idx", "t_sec", "obj_pose", "obj_valid", "action", "action_valid",
                           "gaze_ypd", "gaze_valid"])
    rec = D["recording"]; per_all = np.array([r.split("_")[0] for r in rec])
    assert set(per_all) == set(PEOPLE), set(per_all)
    N = len(rec); n_train = int((D["table"] == 0).sum())
    t = D["t_sec"].reshape(-1).astype(np.float64)
    O = D["obj_valid"].shape[1]
    pos = D["obj_pose"].reshape(N, O, 7)[:, :, :3].astype(np.float64) * 100
    ov = D["obj_valid"] > 0.5
    key = D["table"] * 10_000 + D["episode_idx"].reshape(-1)
    cuts = np.flatnonzero(np.diff(key)) + 1
    eps = np.split(np.arange(N), cuts)
    ON = np.zeros((N, O), bool)
    for e in eps:
        ON[e], _ = onsets(pos[e], ov[e], t[e])
    # frames
    act = D["action"].astype(np.float64); av = D["action_valid"] > 0.5
    gz = D["gaze_ypd"].astype(np.float64); gv = D["gaze_valid"].reshape(-1) > 0.5
    frames, y, yobj = [], [], []
    for e in eps:
        s0, s1 = e[0], e[-1]
        bad = np.r_[np.diff(t[e]) > 0.05, False]           # bad[i]: step i -> i+1 > 50 ms
        cb = np.r_[0, np.cumsum(bad)]
        for r in range(s0 + AHEAD, s1 - AHEAD + 1, FS):
            i = r - s0
            if cb[i + AHEAD] - cb[i - AHEAD] > 0:
                continue
            fut = ON[r + 1:r + AHEAD + 1]
            frames.append(r); hit = fut.any()
            y.append(hit)
            yobj.append(int(np.argwhere(fut)[0, 1]) if hit else -1)
    R = np.array(frames); y = np.array(y); yobj = np.array(yobj)
    per = per_all[R]
    # motion features
    M = []
    for k in range(5):
        rows = R[:, None] - FS * (k + 1) + np.arange(FS)[None]          # raw rows of the 100 ms step ending at r - 3k
        A = act[rows]; V = av[rows]                                      # [n, 3, 15], [n, 3, 3]
        dt = t[rows[:, -1] + 1] - t[rows[:, 0]]
        hv = V[:, :, 0].all(1); lv = V[:, :, 1].all(1); rv = V[:, :, 2].all(1)
        S = A.sum(1)
        M += [np.where(hv, np.linalg.norm(S[:, 0:3], axis=1) / dt, 0), np.where(hv, np.linalg.norm(S[:, 3:6], axis=1) / dt, 0),
              np.where(lv, np.linalg.norm(S[:, 6:9], axis=1) / dt, 0), np.where(rv, np.linalg.norm(S[:, 9:12], axis=1) / dt, 0),
              hv.astype(float), lv.astype(float), rv.astype(float)]
    for k in range(6):
        rr = R - FS * k
        M += [np.where(gv[rr], gz[rr, j], 0) for j in range(3)] + [gv[rr].astype(float)]
    MOT = np.stack(M, 1).astype(np.float32)
    feats = {"motion": MOT}
    Z = emb_map(f"{a.emb_root}/dinov2s_v4", N, D["table"], D["table_row"], n_train)[R]
    feats["dino"] = Z; feats["motion+dino"] = np.concatenate([MOT, Z], 1)
    for s in SEEDS:
        Z = emb_map(f"{a.emb_root}/v4b11_lewm_head_s{s}", N, D["table"], D["table_row"], n_train)[R]
        feats[f"lewm_s{s}"] = Z; feats[f"motion+lewm_s{s}"] = np.concatenate([MOT, Z], 1)
    keep = np.all([np.isfinite(F).all(1) for F in feats.values()], 0)
    print(f"frames {len(R)}, with all features {keep.sum()}; positives {y[keep].sum()} ({y[keep].mean():.4f})", flush=True)
    R, y, yobj, per = R[keep], y[keep], yobj[keep], per[keep]
    feats = {k: v[keep] for k, v in feats.items()}
    # event stats per person
    stats = {}
    for P in PEOPLE:
        m = per_all == P
        mins = sum(t[e[-1]] - t[e[0]] for e in eps if per_all[e[0]] == P) / 60
        stats[P] = dict(frames=int((per == P).sum()), pos_rate=float(y[per == P].mean()), onsets=int(ON[m].sum()),
                        onsets_per_min=float(ON[m].sum() / mins), objects=int(len(set(yobj[(per == P) & y].tolist()))))
        print(P, stats[P], flush=True)
    vmask = ov[R]
    pos_ = y & vmask[np.arange(len(R)), np.maximum(yobj, 0)]
    res = {}
    for name, X in feats.items():
        res[name] = {}
        for P in PEOPLE:
            au, lo = run_onset(X, y, per, P)
            m = pos_
            ac, cf, cu, lb = run_obj(X[m], yobj[m], vmask[m], per[m], P, O)
            res[name][P] = dict(auc=au, lam_onset=lo, obj_acc=ac, chance_freq=cf, chance_uniform=cu, lam_obj=lb,
                                n_pos=int((per[m] == P).sum()))
            print(name, P, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[name][P].items()}, flush=True)
    J = dict(stats=stats, res=res, n_frames=int(len(R)), pos_rate=float(y.mean()), n_obj_classes=int(len(set(yobj[y].tolist()))))
    json.dump(J, open(f"{a.out_dir}/onset_probe.json", "w"), indent=1)
    report(J, a.out_dir, a.fig_dir or a.out_dir)


def report(J, out, fig_dir):
    res, stats = J["res"], J["stats"]
    groups = [("motion only", ["motion"]), ("DINOv2", ["dino"]), ("motion + DINOv2", ["motion+dino"]),
              ("LeWM head (3 seeds)", [f"lewm_s{s}" for s in SEEDS]),
              ("motion + LeWM head (3 seeds)", [f"motion+lewm_s{s}" for s in SEEDS])]

    def agg(keys, f):
        v = np.array([[f(res[k][P]) for P in PEOPLE] for k in keys])     # [seeds, folds]
        return v.mean(), v.std(), v.mean(1).std() if len(keys) > 1 else float("nan"), v
    L = ["# EXPLORATORY: manipulation-onset probes (2026-12-02)", "",
         "Not frozen protocol; no model training; test people untouched. 7 GT people (6 v4-train + P0001), leave one person "
         "out. Onset = an object still (< 2 cm/s for >= 0.5 s) starts moving (> 5 cm/s); label = onset in the next 0.5 s. "
         "Logistic regression on the current-frame feature; lambda by an inner person hold-out. Spread = SD over the 7 folds "
         "(LeWM: over 7 folds x 3 seeds; seed SD = SD of the 3 seed means).", "",
         f"Frames (10 fps) {J['n_frames']}, onset-in-0.5 s rate {J['pos_rate']:.3f}; {J['n_obj_classes']} different objects "
         "among positives.", "", "## Event rate per person", "",
         "| person | frames | positive rate | onsets | onsets / min | objects |", "|---|---|---|---|---|---|"]
    for P in PEOPLE:
        s = stats[P]
        L.append(f"| {P} | {s['frames']} | {s['pos_rate']:.3f} | {s['onsets']} | {s['onsets_per_min']:.1f} | {s['objects']} |")
    L += ["", "## Results (mean ± SD over folds)", "",
          "| features | onset AUC | seed SD | object acc | chance (uniform over valid objects) | chance (most frequent train object) |",
          "|---|---|---|---|---|---|"]
    rows = []
    for lab, keys in groups:
        a_ = agg(keys, lambda d: d["auc"]); o_ = agg(keys, lambda d: d["obj_acc"])
        cu = agg(keys, lambda d: d["chance_uniform"]); cf = agg(keys, lambda d: d["chance_freq"])
        sd = f"{a_[2]:.3f}" if np.isfinite(a_[2]) else "—"
        L.append(f"| {lab} | {a_[0]:.3f} ± {a_[1]:.3f} | {sd} | {o_[0]:.3f} ± {o_[1]:.3f} | {cu[0]:.3f} | {cf[0]:.3f} ± {cf[1]:.3f} |")
        rows.append((lab, a_[3], o_[3], cu[0], cf[0]))
    L += ["", "## Per fold (held-out person): onset AUC / object acc", "",
          "| features | " + " | ".join(PEOPLE) + " |", "|---" * 8 + "|"]
    for k in res:
        L.append(f"| {k} | " + " | ".join(f"{res[k][P]['auc']:.3f} / {res[k][P]['obj_acc']:.2f}" for P in PEOPLE) + " |")
    open(f"{out}/onset_probe.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    rng = np.random.default_rng(0)
    for j, (lab, A_, Ob, cu, cf) in enumerate(rows):
        for Axx, V in ((ax[0], A_), (ax[1], Ob)):
            Axx.bar(j, V.mean(), color="C0" if "LeWM" not in lab else "C1", alpha=0.6)
            Axx.scatter(j + rng.uniform(-0.25, 0.25, V.size), V.reshape(-1), s=10, c="k")
    ax[0].axhline(0.5, color="r", lw=1, label="chance 0.5"); ax[0].set_ylabel("onset AUC (held-out person)")
    ax[1].axhline(rows[0][3], color="r", lw=1, label="chance: uniform over valid objects")
    ax[1].axhline(rows[0][4], color="m", lw=1, ls="--", label="chance: most frequent train object")
    ax[1].set_ylabel("which-object accuracy (positive frames)")
    for Axx in ax:
        Axx.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=20, fontsize=8); Axx.legend(fontsize=7); Axx.grid(alpha=0.3, axis="y")
    fig.suptitle(f"EXPLORATORY: manipulation onset in the next 0.5 s, LOPO over 7 people (dots = folds x seeds); "
                 f"event rate {J['pos_rate']:.3f}", fontsize=10)
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(f"{fig_dir}/onset_probe.png", dpi=90)
    print("ONSET OK")


if __name__ == "__main__":
    main()
