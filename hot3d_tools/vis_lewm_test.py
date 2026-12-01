"""POST HOC visualization (2026-12-01, after the LeWM head test run; no metric changes, no training).

  V4_SPLIT=test python hot3d_tools/vis_lewm_test.py <lance_dir> <tw_dir> <dwf_dir> <out_dir> --seed-samples s=npz ... \
        --dino-samples <v4b test samples_test.npz> [--seed 3072]        (GPU)

1) Figures. Per test person (P0003, P0010), 3 windows chosen by rule from seed 3072's frozen test samples: window advantage
   = mean over the gaps 400 / 800 / 1600 ms of dec(DepthWarp-fill) - dec(LeWM head) (whole frame, > 0 = LeWM better);
   the windows closest to that person's 25th percentile, median and 75th percentile. One figure per person x gap
   (400 / 800 / 1600 ms), rows = the 3 windows, columns:
   last real frame | TimeWarp-fill | DepthWarp-fill | decoded LeWM head forecast | decoded DepthWarp-fill |
   decoded real target | real target.  Decoded = seed 3072's decoder on seed 3072's LeWM features (the forecast;
   DepthWarp-fill re-encoded with the LeWM encoder; the real target's stored LeWM embedding). Forecast = real 3-frame
   history + GT actions, as in the eval. Frames rotated 90 deg cw for display only.
2) Baselines per person (whole frame, Δ vs repeat-last, recording-bootstrap 95% CI, B = 1000, seed 0):
   DepthWarp-fill and TimeWarp-fill, (a) decoded metric in the LeWM pipelines (3 seeds pooled), (b) decoded metric in the
   frozen v4b DINOv2 pipeline, (c) pixel MAE /255 (no decoder).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gap_eval import FS, GAPS  # noqa: E402
from v4_eval import DecScorer, V4Forecaster, frames, load_data, load_tw, raw_actions2  # noqa: E402
from v4b import load_dw, load_feats_cat  # noqa: E402
from v4b_eval import lewm_feats_model  # noqa: E402

PEOPLE = ("P0003", "P0010")
SHOW = (4, 8, 16)
QS = (("25th pct", 25), ("median", 50), ("75th pct", 75))


def person(rec):
    return np.array([str(r).split("_")[0] for r in rec])


def baselines(a):
    from boot import Boot
    out, L = {}, []
    seeds = [np.load(s.split("=", 1)[1]) for s in a.seed_samples]
    Dn = np.load(a.dino_samples)
    rec = seeds[0]["rec"].astype(str)
    assert all((S["R"] == seeds[0]["R"]).all() for S in seeds) and (Dn["R"] == seeds[0]["R"]).all()
    srcs = [("LeWM pipelines, decoded (3 seeds pooled)", lambda m, g: np.mean([S[f"{m}|g{g}|dec"] for S in seeds], 0)),
            ("frozen v4b DINOv2 pipeline, decoded", lambda m, g: Dn[f"{m}|g{g}|dec"]),
            ("pixel MAE /255 (no decoder)", lambda m, g: Dn[f"{m}|g{g}|pix"])]
    hdr = "| | " + " | ".join(f"{100 * g} ms" for g in GAPS) + " |"
    sep = "|---" * (len(GAPS) + 1) + "|"
    L += ["# POST HOC: warp baselines vs repeat-last per test person (whole frame; < 0 = warp better than repeat)", "",
          "Paired per-window Δ, mean [95% recording-bootstrap CI]. Repeat-last level shown for scale.", ""]
    for sname, get in srcs:
        L += [f"## {sname}", "", hdr, sep]
        for P in PEOPLE:
            m = person(rec) == P
            bt = Boot(rec[m]); rid = bt.rid(rec[m])
            for meth, lab in (("dw", "DepthWarp-fill − repeat"), ("tw_fill", "TimeWarp-fill − repeat"), ("repeat", "repeat-last level")):
                cells = []
                for g in GAPS:
                    x = (get(meth, g) - (0 if meth == "repeat" else get("repeat", g))).astype(np.float64)[m]
                    r = bt.stat(x, rid)
                    out[f"{sname}|{P}|{meth}|g{g}"] = r
                    f = "{:.2f}" if meth == "repeat" else "{:+.2f}"
                    cells.append(f"{f.format(r['mean'])} [{f.format(r['lo'])}, {f.format(r['hi'])}]")
                L.append(f"| {P}: {lab} | " + " | ".join(cells) + " |")
        L.append("")
    open(f"{a.out_dir}/baselines_by_person.md", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{a.out_dir}/baselines_by_person.json", "w"), indent=1, default=float)
    print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("lance_dir", "tw_dir", "dwf_dir", "out_dir"):
        ap.add_argument(k)
    ap.add_argument("--seed-samples", nargs="+", required=True)
    ap.add_argument("--dino-samples", required=True)
    ap.add_argument("--seed", default="3072")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    baselines(a)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = dict(np.load(dict(s.split("=", 1) for s in a.seed_samples)[a.seed]))
    fk = [k[:-len("|g1|dec")] for k in S if k.startswith("fc_") and k.endswith("|g1|dec")][0]
    adv = np.mean([S[f"dw|g{g}|dec"] - S[f"{fk}|g{g}|dec"] for g in SHOW], 0)
    rec = S["rec"].astype(str)
    pick = []
    for P in PEOPLE:
        idx = np.flatnonzero(person(rec) == P)
        for lab, q in QS:
            v = np.percentile(adv[idx], q)
            i = idx[np.argmin(np.abs(adv[idx] - v))]
            pick.append(dict(person=P, q=lab, i=int(i), R=int(S["R"][i]), rec=rec[i], adv=float(adv[i]), q_value=float(v),
                             adv_g={g: float(S[f"dw|g{g}|dec"][i] - S[f"{fk}|g{g}|dec"][i]) for g in SHOW},
                             theta={g: float(S[f"theta|g{g}"][i]) for g in SHOW}, fast={g: bool(S[f"fast|g{g}"][i]) for g in SHOW}))
    print(json.dumps(pick, indent=1), flush=True)
    D = load_data(a.lance_dir)
    R = np.array([p["R"] for p in pick])
    name = f"v4b11_lewm_head_s{a.seed}"
    ck = f"{os.environ['STABLEWM_HOME']}/checkpoints/{name}_ep40"
    Z = load_feats_cat(f"/scratch/{os.environ['USER']}/hot3d/emb/{name}", D)
    hist = np.stack([Z(R - 2 * FS), Z(R - FS), Z(R)], 1)
    fc = V4Forecaster(ck, dev).rollout(hist, raw_actions2(D, R))                  # [n, G, d]
    last = frames(D, R)
    tgt = np.stack([frames(D, R + FS * g) for g in GAPS], 1)
    _, twf, _ = load_tw(a.tw_dir, R, D)
    dw, _, _ = load_dw(a.dwf_dir, R, D)
    enc = lewm_feats_model(ck, dev)
    sc = DecScorer(f"{os.environ['STABLEWM_HOME']}/checkpoints/decoder_{name}", dev)

    @torch.no_grad()
    def decode(z):
        y = sc.dec(torch.from_numpy(np.asarray(z, np.float32)).to(dev)).clamp(0, 1)
        return (y.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["last real frame", "TimeWarp-fill", "DepthWarp-fill", "decoded LeWM head\nforecast",
            "decoded DepthWarp-fill", "decoded real target", "real target"]
    up = lambda im: np.rot90(im, k=-1)
    saved = []
    for P in PEOPLE:
        rows = [k for k, p in enumerate(pick) if p["person"] == P]
        for g in SHOW:
            j = GAPS.index(g)
            d_fc = decode(fc[rows, j])
            d_dw = decode(enc(dw[rows, j]))
            d_tg = decode(Z(R[rows] + FS * g))
            fig, ax = plt.subplots(len(rows), 7, figsize=(17.5, 2.75 * len(rows) + 0.9))
            for r_, k in enumerate(rows):
                p = pick[k]
                ims = [last[k], twf[k, j], dw[k, j], d_fc[r_], d_dw[r_], d_tg[r_], tgt[k, j]]
                for c, im in enumerate(ims):
                    A = ax[r_, c]; A.imshow(up(im)); A.set_xticks([]); A.set_yticks([])
                    if r_ == 0:
                        A.set_title(cols[c], fontsize=9)
                ax[r_, 0].set_ylabel(f"{p['q']}: {p['rec']}\nrow {p['R']}\nadv {p['adv_g'][g]:+.1f} at {100 * g} ms "
                                     f"(mean {p['adv']:+.1f})\nhead turn {p['theta'][g]:.0f} deg", fontsize=7.5)
            fig.suptitle(f"POST HOC, TEST {P}, gap {100 * g} ms. Windows by rule: closest to the 25th pct / median / 75th pct "
                         f"of {P}'s advantage dec(DW-fill) − dec(LeWM head), mean of 400/800/1600 ms, seed {a.seed} "
                         "(> 0 = LeWM better). Decoded with seed 3072's decoder. Rotated upright for display only.", fontsize=8.5)
            fig.tight_layout()
            f = f"{a.out_dir}/vis_{P}_g{100 * g}ms.png"
            fig.savefig(f, dpi=80); plt.close(fig); saved.append(f)
    json.dump(dict(picks=pick, figures=saved), open(f"{a.out_dir}/vis_info.json", "w"), indent=1, default=float)
    print("\n".join(saved)); print("VIS OK")


if __name__ == "__main__":
    main()
