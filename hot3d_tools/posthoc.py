"""POST-HOC diagnostics after the single test run (2026-11-28). NOT part of the frozen protocol; the frozen
test numbers are not changed. Every output is written under ~/hot3d_results/v3_posthoc/ and labelled post hoc.

  speed   <lance_dir> <out_dir>
          Wrist / head motion statistics per participant for train, val and test (GT poses only, no model):
          10 fps wrist speed (world frame, cm/s; both rows valid, no raw step > 50 ms in between),
          800 ms wrist displacement in the CAMERA frame (= the GT error of repeat-last at 800 ms, no probe),
          800 ms wrist displacement in the world frame, head rotation speed (deg/s).
          95% CIs: recording-level bootstrap within each participant / split (B = 1000, seed 0).
  person  <v3_dir> <out_dir>
          Per-participant test breakdown (P0003, P0010) of the frozen test samples: boot.gap_tables run on the
          windows of one participant (bootstrap over that participant's recordings), with the segment split.
  lopo    <person> <lopo_policy> <full_policy> <feat_dir> <lance_dir> <out_dir>
          Person-generalization check (NO test data): DINOv2 head+hands predictor retrained without <person>
          (train_feat.py --exclude-person), evaluated on that person's train+val recordings (gap_eval windows).
          Wrist probe = ridge on DINOv2 features refit without <person> (lambda on val without <person>), the same
          probe for every method. Methods: oracle, repeat-last, forecast by the LOPO model, forecast by the frozen
          model (which saw this person in training: in-person reference). Samples in gap_eval format -> boot.
  lopoboot <out_dir> <person...>   bootstrap tables + figure of the lopo runs.
  rq2boot <dir> <out.md>  bootstrap tables of the post-hoc budget-matched RQ2 runs (rq2.py --posthoc-match).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from boot import G, MODELS, Boot, f, gap_tables, rq2_tables  # noqa: E402
from gap_eval import FS, GAPS, anchors, load_split, to_cam  # noqa: E402
from windows import valid_starts  # noqa: E402

TAG = "POST HOC (not part of the frozen protocol)"


def person_of(rec):
    return np.array([str(r).split("_")[0] for r in rec])


class Sub:
    """npz-like view of a subset of windows (first axis) of a samples file."""
    def __init__(self, S, m):
        self.d = {k: (S[k][m] if S[k].ndim and len(S[k]) == len(m) else S[k]) for k in S.files}
        self.files = list(self.d)

    def __getitem__(self, k):
        return self.d[k]


# ---------------------------------------------------------------- speed
def speed(a):
    splits = json.load(open(f"{HERE}/splits.json"))
    rows_out, samp = [], {}
    for split in ["train", "val", "test"]:
        D = load_split(a.lance_dir, split, 110)
        t, ep = D["t"], D["ep"]
        r0, r1, r8 = [], [], []
        for e in np.unique(ep):
            idx = np.flatnonzero(ep == e)
            ok1 = valid_starts(t[idx], FS + 1)
            r0.append(idx[:len(ok1)][ok1])
            ok8 = valid_starts(t[idx], 8 * FS + 1)
            r8.append(idx[:len(ok8)][ok8][::FS])
        r0 = np.concatenate([x[::FS] for x in r0])      # 10 fps grid
        r8 = np.concatenate(r8)
        # 10 fps wrist speed (world)
        v = D["hav"][r0] & D["hav"][r0 + FS]
        dt = (t[r0 + FS] - t[r0])[:, None]
        sp = np.linalg.norm(D["wrist_w"][r0 + FS] - D["wrist_w"][r0], axis=-1) * 100 / dt
        sp = np.where(v, sp, np.nan)
        # head rotation speed
        Rr, Rs = D["Rwc"][r0], D["Rwc"][r0 + FS]
        tr = np.einsum("nij,nij->n", Rr, Rs)
        hs = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))) / dt[:, 0]
        hs = np.where(D["hv"][r0] & D["hv"][r0 + FS], hs, np.nan)
        # 800 ms displacement (world, camera)
        e8 = r8 + 8 * FS
        v8 = D["hav"][r8] & D["hav"][e8] & (D["hv"][r8] & D["hv"][e8])[:, None]
        dw = np.where(v8, np.linalg.norm(D["wrist_w"][e8] - D["wrist_w"][r8], axis=-1) * 100, np.nan)
        dc = np.where(v8, np.linalg.norm(to_cam(D, e8, D["wrist_w"][e8]) - to_cam(D, r8, D["wrist_w"][r8]), axis=-1), np.nan)
        rec0, rec8 = D["rec"][r0], D["rec"][r8]
        samp[split] = dict(sp=sp, hs=hs, dw=dw, dc=dc, p0=person_of(rec0), p8=person_of(rec8), rec0=rec0, rec8=rec8)
        groups = sorted(set(person_of(rec0))) + ["ALL"]
        for P in groups:
            m0 = np.ones(len(r0), bool) if P == "ALL" else person_of(rec0) == P
            m8 = np.ones(len(r8), bool) if P == "ALL" else person_of(rec8) == P
            bt = Boot(list(rec0[m0]) + list(rec8[m8]))
            ri0, ri8 = bt.rid(rec0[m0]), bt.rid(rec8[m8])
            x = sp[m0]
            fin = x[np.isfinite(x)]
            rows_out.append(dict(split=split, person=P, n_recs=len(bt.names), n_steps=int(np.isfinite(x).sum()),
                                 speed_mean=bt.stat(x, ri0), speed_median=float(np.median(fin)),
                                 speed_p90=float(np.percentile(fin, 90)),
                                 frac_fast30=bt.stat(np.where(np.isfinite(x), (x > 30).astype(float), np.nan), ri0),
                                 disp800_cam=bt.stat(dc[m8], ri8), disp800_world=bt.stat(dw[m8], ri8),
                                 head_deg_s=bt.stat(hs[m0], ri0)))
        print(split, "done", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(rows_out, open(f"{a.out_dir}/wrist_speed.json", "w"), indent=1)
    L = [f"# Wrist and head motion per participant ({TAG}; GT poses, no model)\n",
         "mean [95% CI over recordings]. Speed: 10 fps, world frame, both hands pooled. 800 ms displacement in the CAMERA "
         "frame = the error of repeat-last on GT wrists at 800 ms (no probe).\n",
         "| split | person | recs | wrist speed cm/s | median | p90 | share > 30 cm/s | 800 ms disp. camera cm | "
         "800 ms disp. world cm | head deg/s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows_out:
        L.append(f"| {r['split']} | {r['person']} | {r['n_recs']} | {f(r['speed_mean'])} | {r['speed_median']:.1f} | "
                 f"{r['speed_p90']:.1f} | {f(r['frac_fast30'], 2)} | {f(r['disp800_cam'])} | {f(r['disp800_world'])} | "
                 f"{f(r['head_deg_s'])} |")
    open(f"{a.out_dir}/wrist_speed.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"train": "tab:blue", "val": "tab:green", "test": "tab:red"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for j, (key, pkey, ttl) in enumerate([("sp", "p0", "wrist speed, 10 fps, world (cm/s)"),
                                          ("dc", "p8", "800 ms wrist displacement, camera frame (cm)\n= repeat-last error on GT wrists"),
                                          ("hs", "p0", "head rotation speed (deg/s)")]):
        data, labels, colors = [], [], []
        for split in ["train", "val", "test"]:
            s = samp[split]
            for P in sorted(set(s[pkey])):
                x = s[key][s[pkey] == P].reshape(-1)
                data.append(x[np.isfinite(x)]); labels.append(f"{P}\n{split}"); colors.append(col[split])
        bp = ax[j].boxplot(data, showfliers=False, patch_artist=True, showmeans=True,
                           meanprops=dict(marker="o", markerfacecolor="k", markeredgecolor="k", markersize=3))
        for b, c in zip(bp["boxes"], colors):
            b.set_facecolor(c); b.set_alpha(0.45)
        ax[j].set_xticks(range(1, len(labels) + 1)); ax[j].set_xticklabels(labels, fontsize=6.5)
        ax[j].set_title(ttl, fontsize=9)
    fig.suptitle(f"Motion per participant (blue train, green val, red test). Box 25-75%, whiskers 1.5 IQR, dot = mean. {TAG}", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{a.out_dir}/wrist_speed.png", dpi=110)
    print("SAVED", a.out_dir)


# ---------------------------------------------------------------- per-participant test breakdown
def person(a):
    os.makedirs(a.out_dir, exist_ok=True)
    seg = np.load(f"{a.v3_dir}/segments_test.npz")
    L = [f"# Per-participant test breakdown ({TAG})\n",
         "Frozen test samples, split by participant. Bootstrap over that participant's recordings (B = 1000, seed 0).\n"]
    for m in MODELS:
        S = np.load(f"{a.v3_dir}/{m}/gap_eval_test_k32_samples.npz")
        pp = person_of(S["rec"])
        for P in sorted(set(pp)):
            msk = pp == P
            Ss, sg = Sub(S, msk), Sub(seg, msk)
            bt = Boot(list(Ss["rec"]))
            L.append(f"\n# {P}: {len(bt.names)} recordings, {int(msk.sum())} windows")
            gap_tables(f"{m}, {P}", Ss, bt, L, f"{a.out_dir}/boot_{m}_{P}.json", sg)
        print("done", m, flush=True)
    open(f"{a.out_dir}/person_test.md", "w").write("\n".join(L) + "\n")
    print("SAVED", a.out_dir)


# ---------------------------------------------------------------- leave-one-person-out
def ridge(X, Y, lam):
    A = X.T @ X + lam * len(X) * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ Y)


def lopo(a):
    import warnings
    from lewm_forecast import Forecaster, raw_actions
    os.makedirs(a.out_dir, exist_ok=True)
    LAM = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]
    Dd, Zd, Md = {}, {}, {}
    for split in ["train", "val"]:
        D = load_split(a.lance_dir, split, 110, extra=["action"])
        Z = np.load(f"{a.feat_dir}/emb_{split}.npy").astype(np.float32)[:, :1920]
        rows = np.load(f"{a.feat_dir}/rows_{split}.npy")
        assert len(rows) == D["N"] and (rows == np.arange(D["N"])).all()
        Dd[split], Zd[split] = D, Z
        Md[split] = person_of(D["rec"]) == a.person
        print(split, D["N"], "rows;", int(Md[split].sum()), "of", a.person, flush=True)
    # wrist probes without the person (train fit, lambda on val), camera frame of each frame
    tgt, X = {}, {}
    for split in ["train", "val"]:
        D = Dd[split]
        rows = np.flatnonzero(~Md[split])
        y = to_cam(D, rows, D["wrist_w"][rows])                                 # [n,2,3]
        ok = D["hav"][rows] & D["hv"][rows][:, None]
        tgt[split] = (rows, y, ok)
    mu = Zd["train"][tgt["train"][0]].astype(np.float64).mean(0)
    sd = Zd["train"][tgt["train"][0]].astype(np.float64).std(0) + 1e-6
    Xs = lambda z: np.concatenate([(np.asarray(z, np.float64) - mu) / sd, np.ones((len(z), 1))], 1)
    W, lam_rep = {}, {}
    Xtr = Xs(Zd["train"][tgt["train"][0]]); Xva = Xs(Zd["val"][tgt["val"][0]])
    for k, name in enumerate(["left", "right"]):
        mt, mv = tgt["train"][2][:, k], tgt["val"][2][:, k]
        A = Xtr[mt].T @ Xtr[mt]; b = Xtr[mt].T @ tgt["train"][1][mt, k]
        best = None
        for lam in LAM:
            w = np.linalg.solve(A + lam * mt.sum() * np.eye(len(A)), b)
            e = np.linalg.norm(Xva[mv] @ w - tgt["val"][1][mv, k], axis=-1).mean()
            if best is None or e < best[0]:
                best = (e, lam, w)
        W[name], lam_rep[name] = best[2], dict(lam=best[1], val_err_without_person=float(best[0]))
        print("probe", name, lam_rep[name], flush=True)
    del Xtr, Xva
    np.savez(f"{a.out_dir}/probe_lopo_{a.person}.npz", mu=mu, sd=sd, wrist_left=W["left"], wrist_right=W["right"])
    probe = lambda z: np.stack([Xs(z) @ W["left"], Xs(z) @ W["right"]], 1)
    # windows of the held-out person (train + val tables), gap_eval anchors
    K = max(GAPS) + 1
    F_lopo = Forecaster(a.lopo_policy, "head_hands", a.lance_dir)
    F_full = Forecaster(a.full_policy, "head_hands", a.lance_dir)
    SAMP, recs, Rall = {}, [], []
    for split in ["train", "val"]:
        D, Z = Dd[split], Zd[split]
        R = anchors(D, 15)
        R = R[person_of(D["rec"][R]) == a.person]
        if len(R) == 0:
            continue
        print(split, len(R), "windows of", a.person, flush=True)
        zh = np.stack([Z[R - 2 * FS], Z[R - FS], Z[R]], 1)
        acts = raw_actions(D, R, K)
        zf = {"M_lewm_head_hands_lopo": F_lopo.rollout(zh, acts, K), "M_lewm_head_hands_frozen": F_full.rollout(zh, acts, K)}
        recs += list(D["rec"][R]); Rall += list(R)
        for g in GAPS:
            tg = R + FS * g
            ok = D["hav"][tg] & D["hv"][tg][:, None]
            gt = to_cam(D, tg, D["wrist_w"][tg])
            err = lambda z: np.where(ok, np.linalg.norm(probe(z) - gt, axis=-1), np.nan).astype(np.float32)
            meth = {"oracle": Z[tg], "B0_repeat": Z[R]}
            meth.update({k: v[:, g - 1] for k, v in zf.items()})
            fl = err(meth["oracle"])
            for m, z in meth.items():
                e = err(z)
                SAMP.setdefault(f"methods|{m}|g{g}|wrist", []).append(e)
                SAMP.setdefault(f"methods|{m}|g{g}|wrist_above_floor", []).append(e - fl)
    arrs = {k: np.concatenate(v) for k, v in SAMP.items()}
    np.savez_compressed(f"{a.out_dir}/lopo_{a.person}_samples.npz", rec=np.asarray(recs).astype(str),
                        R=np.asarray(Rall), **arrs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summ = {m: {g: float(np.nanmean(arrs[f"methods|{m}|g{g}|wrist"])) for g in GAPS}
                for m in ["oracle", "B0_repeat", "M_lewm_head_hands_lopo", "M_lewm_head_hands_frozen"]}
    json.dump(dict(person=a.person, lopo_policy=a.lopo_policy, full_policy=a.full_policy, probe=lam_rep,
                   n_windows=len(recs), n_recordings=len(set(recs)), wrist_mean_cm=summ, note=TAG),
              open(f"{a.out_dir}/lopo_{a.person}.json", "w"), indent=1)
    for m, v in summ.items():
        print(f"{m:28s} " + " ".join(f"{100 * g}ms {x:5.2f}" for g, x in v.items()))
    print("LOPO OK", a.person)


def lopoboot(a):
    L = [f"# Person-generalization check: DINOv2 head+hands predictor retrained without one participant ({TAG})\n",
         "Evaluated on the held-out participant's train+val recordings (no test data). Wrist probe refit without that "
         "participant. M_lewm_head_hands_lopo = retrained without the person; M_lewm_head_hands_frozen = the frozen model "
         "(trained WITH this person: in-person reference). Bootstrap over that person's recordings.\n"]
    res = {}
    for P in a.persons:
        S = np.load(f"{a.out_dir}/lopo_{P}_samples.npz")
        bt = Boot(list(S["rec"]))
        L.append(f"\n# {P}: {len(bt.names)} recordings, {len(S['rec'])} windows")
        res[P] = gap_tables(f"held out {P}", S, bt, L, f"{a.out_dir}/boot_lopo_{P}.json")
    open(f"{a.out_dir}/lopo.md", "w").write("\n".join(L) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(a.persons), figsize=(6.5 * len(a.persons), 4.3), squeeze=False)
    nm = {"B0_repeat": ("repeat last frame", "tab:gray"), "M_lewm_head_hands_lopo": ("forecast, retrained WITHOUT person", "tab:red"),
          "M_lewm_head_hands_frozen": ("forecast, frozen model (saw person)", "tab:blue")}
    for j, P in enumerate(a.persons):
        r = res[P]
        x = np.array(G) * 100
        for m, (lab, c) in nm.items():
            st = [r.get(f"methods|{m}|g{g}|wrist", {}).get("diff_vs_repeat") if m != "B0_repeat" else
                  dict(mean=0, lo=0, hi=0) for g in G]
            y = [s["mean"] for s in st]
            ax[0, j].plot(x, y, "o-", color=c, label=lab)
            ax[0, j].fill_between(x, [s["lo"] for s in st], [s["hi"] for s in st], color=c, alpha=0.15)
        ax[0, j].axhline(0, color="k", lw=0.6); ax[0, j].set_xscale("log")
        ax[0, j].set_xticks(x); ax[0, j].set_xticklabels([str(v) for v in x])
        ax[0, j].set_xlabel("gap (ms)"); ax[0, j].set_ylabel("wrist error − repeat-last (cm), 95% CI")
        ax[0, j].set_title(f"held-out {P} (train+val recordings)", fontsize=9); ax[0, j].legend(fontsize=7)
    fig.suptitle(f"Person generalization, DINOv2 head+hands. {TAG}", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{a.out_dir}/lopo.png", dpi=110)
    print("SAVED", a.out_dir)


def rq2boot(a):
    L = [f"# RQ2 capture, budget-matched ON TEST ({TAG})\n",
         "Thresholds set on test so each policy's kept fraction matches the fixed-rate budget. Bootstrap over test "
         "recordings; Δ vs fixed rate at the same budget.\n"]
    for m in MODELS:
        p = f"{a.dir}/{m}/rq2_test_matched_samples.npz"
        if not os.path.exists(p):
            continue
        S = np.load(p)
        bt = Boot(list(S["p1_rec"]) + list(S["p2_rec"]))
        rq2_tables(f"{m} (budget-matched on test, post hoc)", S, bt, L, f"{a.dir}/{m}/boot_rq2_test_matched.json")
        js = json.load(open(f"{a.dir}/{m}/rq2_test_matched.json"))["part2"]["results"]
        L.append("\nkept fraction per policy and budget: " + "; ".join(
            f"{r['kind']} {r['budget']} {r['kept_frac']:.3f}" for r in js))
    open(a.md, "w").write("\n".join(L) + "\n")
    print("SAVED", a.md)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("speed"); p.add_argument("lance_dir"); p.add_argument("out_dir")
    p = sp.add_parser("person"); p.add_argument("v3_dir"); p.add_argument("out_dir")
    p = sp.add_parser("lopo")
    for k in ["person", "lopo_policy", "full_policy", "feat_dir", "lance_dir", "out_dir"]:
        p.add_argument(k)
    p = sp.add_parser("lopoboot"); p.add_argument("out_dir"); p.add_argument("persons", nargs="+")
    p = sp.add_parser("rq2boot"); p.add_argument("dir"); p.add_argument("md")
    a = ap.parse_args()
    dict(speed=speed, person=person, lopo=lopo, lopoboot=lopoboot, rq2boot=rq2boot)[a.cmd](a)


if __name__ == "__main__":
    main()
