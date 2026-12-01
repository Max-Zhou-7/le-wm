"""POST HOC (2026-12-01, after the LeWM head test run; NOT frozen protocol; no training; test choices unchanged).
Per test recording (21): familiarity vs LeWM head's whole-frame advantage over DepthWarp-fill.

  python hot3d_tools/posthoc_familiar.py <lance_dir> <dino_dir> <aria_dir> <out_dir> --samples s=npz ... [--fig-dir D]

Familiarity (training people = the 11 people LeWM head was trained on: 6 GT train people + 5 no-GT people; never P0001,
never the test people):
  feat_dist = median over the recording's frames (every 5th raw row) of the cosine distance (1 - cos) from the frame's
              DINOv2-small cls_grid feature (1920-d, L2-normalized) to its NEAREST training-person frame (every 10th raw
              row of every training recording);
  objects   (metadata.json object_uids): seen = share of the recording's objects that appear in any training recording;
              max_jacc = largest Jaccard overlap with one training recording; mean_jacc = mean Jaccard over training recordings.
Advantage = per recording, mean over its windows of dec(DepthWarp-fill) - dec(LeWM head), pooled over the 3 seeds
(each seed in its own pipeline). > 0 = LeWM better. Per gap and averaged over the 6 gaps.
Spearman rho over 21 recordings, p from scipy and from 10,000 permutations within person (keeps the person split);
also rho inside each person (P0003 n = 8, P0010 n = 13).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v4 import person_of  # noqa: E402

GAPS = (1, 2, 4, 8, 16, 32)
MS = tuple(100 * g for g in GAPS)
TEST_PEOPLE = ("P0003", "P0010")
VAL_PERSON = "P0001"


def rank(x):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):                      # average ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spear(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def perm_p(x, y, grp, n=10000, seed=0):
    rho = spear(x, y)
    if not np.isfinite(rho):
        return float("nan")
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(n):
        yp = y.copy()
        for g in np.unique(grp):
            i = np.flatnonzero(grp == g); yp[i] = y[rng.permutation(i)]
        cnt += abs(spear(x, yp)) >= abs(rho) - 1e-12
    return (cnt + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lance_dir"); ap.add_argument("dino_dir"); ap.add_argument("aria_dir"); ap.add_argument("out_dir")
    ap.add_argument("--samples", nargs="+", required=True); ap.add_argument("--fig-dir", default="")
    a = ap.parse_args()
    import lance
    import torch
    torch.set_num_threads(os.cpu_count() or 8)
    os.makedirs(a.out_dir, exist_ok=True)
    recs = {}
    for s in ("train", "val", "nogt", "test"):
        recs[s] = np.asarray(lance.dataset(f"{a.lance_dir}/hot3d_{s}_fov110.lance").to_table(columns=["recording"])
                             ["recording"].to_pylist()).astype(str)

    def feats(split, stride):
        E = np.load(f"{a.dino_dir}/emb_{split}.npy", mmap_mode="r"); R = np.load(f"{a.dino_dir}/rows_{split}.npy")
        assert len(E) == len(R)
        rr = recs[split][R]
        keep = np.zeros(len(R), bool)
        for r in np.unique(rr):                 # every <stride>-th row inside each recording
            i = np.flatnonzero(rr == r); keep[i[::stride]] = True
        X = torch.from_numpy(np.asarray(E[keep], np.float32))
        return torch.nn.functional.normalize(X, dim=1), rr[keep]

    tr = [feats(s, 10) for s in ("train", "val", "nogt")]
    Xtr = torch.cat([t[0] for t in tr]); rtr = np.concatenate([t[1] for t in tr])
    ptr = person_of(rtr)
    m = (ptr != VAL_PERSON) & ~np.isin(ptr, TEST_PEOPLE)
    Xtr, rtr = Xtr[torch.from_numpy(m)], rtr[m]
    train_recs = sorted(set(rtr.tolist()))
    Xte, rte = feats("test", 5)
    print(f"train pool {len(Xtr)} frames, {len(train_recs)} recs, {len(set(person_of(rtr)))} people; test {len(Xte)} frames", flush=True)
    nn = torch.empty(len(Xte))
    for i in range(0, len(Xte), 1024):
        nn[i:i + 1024] = 1 - (Xte[i:i + 1024] @ Xtr.T).max(1).values
    nn = nn.numpy()
    # objects
    obj = lambda r: set(json.load(open(f"{a.aria_dir}/{r}/metadata.json"))["object_uids"])
    tro = {r: obj(r) for r in train_recs}
    allo = set().union(*tro.values())
    # advantage
    S0 = None; adv = {}
    for spec in a.samples:
        n, p = spec.split("=", 1); S = np.load(p)
        fk = [k[:-len("|g1|dec")] for k in S.files if k.startswith("fc_") and k.endswith("|g1|dec")][0]
        if S0 is None:
            S0 = S["rec"].astype(str)
        assert (S["rec"].astype(str) == S0).all()
        for g in GAPS:
            adv.setdefault(g, []).append(S[f"dw|g{g}|dec"].astype(np.float64) - S[f"{fk}|g{g}|dec"].astype(np.float64))
    adv = {g: np.mean(v, 0) for g, v in adv.items()}
    test_recs = sorted(set(S0.tolist()))
    assert len(test_recs) == 21 and set(test_recs) == set(rte.tolist())
    rows = []
    for r in test_recs:
        o = obj(r); w = S0 == r
        jac = [len(o & t) / len(o | t) for t in tro.values()]
        rows.append(dict(rec=r, person=r.split("_")[0], windows=int(w.sum()), frames=int((rte == r).sum()),
                         feat_dist=float(np.median(nn[rte == r])), n_obj=len(o), seen=len(o & allo) / len(o),
                         max_jacc=float(max(jac)), mean_jacc=float(np.mean(jac)),
                         n_same_set=int(sum(o == t for t in tro.values())),
                         adv={g: float(np.nanmean(adv[g][w])) for g in GAPS}))
        rows[-1]["adv_mean"] = float(np.mean(list(rows[-1]["adv"].values())))
    grp = np.array([d["person"] for d in rows])
    J = {"rows": rows, "train_recs": len(train_recs), "corr": {}}
    scores = [("feat_dist", "DINOv2 nearest-training-frame distance (median, 1 - cos)"),
              ("max_jacc", "object set: max Jaccard with one training recording"),
              ("mean_jacc", "object set: mean Jaccard over training recordings"), ("seen", "object set: share seen in training")]
    try:
        from scipy.stats import spearmanr
    except ImportError:
        spearmanr = None
    for k, _ in scores:
        x = np.array([d[k] for d in rows]); J["corr"][k] = {}
        for g in GAPS + ("mean",):
            y = np.array([d["adv_mean"] if g == "mean" else d["adv"][g] for d in rows])
            c = dict(rho=spear(x, y), p_perm_within_person=perm_p(x, y, grp))
            if spearmanr is not None and np.std(x) > 0:
                c["p_scipy"] = float(spearmanr(x, y).pvalue)
            for P in TEST_PEOPLE:
                c[f"rho_{P}"] = spear(x[grp == P], y[grp == P])
            J["corr"][k][str(g)] = c
    json.dump(J, open(f"{a.out_dir}/familiar_test.json", "w"), indent=1, default=float)
    L = ["# POST HOC: familiarity vs LeWM head advantage over DepthWarp-fill, per test recording (2026-12-01)", "",
         "Not frozen protocol; no training; after the test run. Advantage = dec(DW-fill) − dec(LeWM head), whole frame, mean over "
         "the recording's windows, pooled over 3 seeds; > 0 = LeWM better. Training people = the 11 LeWM head was trained on "
         f"({len(train_recs)} recordings). DINOv2-small cls_grid, L2-normalized, cosine distance; test frames every 5th row, "
         "training frames every 10th.", "",
         "## Per recording", "",
         "| recording | windows | feat dist | objects | seen | max Jacc | mean Jacc | same set | adv 100 ms | adv 800 ms | adv 3200 ms | adv mean |",
         "|---" * 12 + "|"]
    for d in sorted(rows, key=lambda d: (d["person"], d["feat_dist"])):
        L.append(f"| {d['rec']} | {d['windows']} | {d['feat_dist']:.3f} | {d['n_obj']} | {d['seen']:.2f} | {d['max_jacc']:.2f} | "
                 f"{d['mean_jacc']:.2f} | {d['n_same_set']} | {d['adv'][1]:+.2f} | {d['adv'][8]:+.2f} | {d['adv'][32]:+.2f} | "
                 f"{d['adv_mean']:+.2f} |")
    for P in TEST_PEOPLE:
        sel = [d for d in rows if d["person"] == P]
        L.append(f"| **{P} mean** | | {np.mean([d['feat_dist'] for d in sel]):.3f} | | | {np.mean([d['max_jacc'] for d in sel]):.2f} | "
                 f"{np.mean([d['mean_jacc'] for d in sel]):.2f} | | | | | {np.mean([d['adv_mean'] for d in sel]):+.2f} |")
    for k, title in scores:
        L += ["", f"## Spearman: {title} vs advantage", "",
              "| gap | rho (21 recs) | p scipy | p perm within person | rho P0003 (8) | rho P0010 (13) |", "|---" * 6 + "|"]
        for g in GAPS + ("mean",):
            c = J["corr"][k][str(g)]
            lab = "mean of gaps" if g == "mean" else f"{100 * g} ms"
            L.append(f"| {lab} | {c['rho']:+.2f} | {c.get('p_scipy', float('nan')):.3f} | {c['p_perm_within_person']:.3f} | "
                     f"{c['rho_P0003']:+.2f} | {c['rho_P0010']:+.2f} |")
    open(f"{a.out_dir}/familiar_test.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    y = np.array([d["adv_mean"] for d in rows])
    for A, (k, lab) in zip(ax, [("feat_dist", "DINOv2 distance to nearest training frame (median)"),
                                ("max_jacc", "object set: max Jaccard with a training rec"),
                                ("mean_jacc", "object set: mean Jaccard over training recs")]):
        x = np.array([d[k] for d in rows])
        for P, c in zip(TEST_PEOPLE, ("C0", "C3")):
            A.scatter(x[grp == P], y[grp == P], c=c, label=P)
        A.axhline(0, color="k", lw=0.8)
        cc = J["corr"][k]["mean"]
        A.set_title(f"rho {cc['rho']:+.2f} (perm-in-person p {cc['p_perm_within_person']:.2f}); "
                    f"P0003 {cc['rho_P0003']:+.2f}, P0010 {cc['rho_P0010']:+.2f}", fontsize=9)
        A.set_xlabel(lab, fontsize=9); A.grid(alpha=0.3)
    ax[0].set_ylabel("LeWM head advantage over DW-fill\n(mean over gaps, > 0 = LeWM better)")
    ax[0].legend()
    fig.suptitle("POST HOC: per test recording, familiarity vs LeWM head advantage over DepthWarp-fill (3 seeds)")
    fig.tight_layout()
    fd = a.fig_dir or a.out_dir
    os.makedirs(fd, exist_ok=True)
    fig.savefig(f"{fd}/familiar_test.png", dpi=90)
    print("FAMILIAR OK")


if __name__ == "__main__":
    main()
