"""Experiment v4 report: paired differences vs repeat-last WITHIN each run's group, averaged over seeds.

Rule (user, 2026-11-29): decoders differ across runs (LeWM: one per run), so variants are compared ONLY via
per-window differences vs repeat-last computed inside the same group, averaged over seeds; the DINOv2 track is
reported the same way so the two tracks are parallel.

For a variant V with seeds s: d_s(window) = metric(fc_V_s) - metric(repeat) [same group as fc_V_s];
  seed-averaged difference d(window) = mean_s d_s(window)  -> recording bootstrap (B 1000, seed 0, 95% pct CI)
  spread across seeds = per-seed means of d_s (min..max, SD)
Baselines tw / tw_fill: d = metric(tw) - metric(repeat) in each group, averaged over the groups of the track.
Variant contrasts (e.g. all - head): mean over seeds of d_s(V1) minus mean over seeds of d_s(V2), per window.
Metrics: dec (main; DINOv2-base on decoded images), feat (own space = TRAINING OBJECTIVE, favours forecasts),
up (head-tilt probe, deg; oracle floor listed), pix (pixel MAE /255, baselines only, absolute).

Usage: python hot3d_tools/v4_report.py <out_dir> --dino <samples.npz> [--lewm <samples_run1.npz> ...]
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boot import Boot  # noqa: E402

GAPS = [1, 2, 4, 8, 16, 32]
MS = [100 * g for g in GAPS]
METRICS = {"dec": "decoded, DINOv2-base L2 (main)", "feat": "own feature space, normalized (training objective)",
           "up": "head-tilt probe (deg)"}
DINO_VARS = ["none", "head", "head_wrists", "head_wrists_fingers", "head_gaze", "all"]
CONTRASTS = [("head", "none"), ("head_wrists", "head"), ("head_wrists_fingers", "head_wrists"),
             ("head_gaze", "head"), ("all", "head"), ("all", "head_wrists_fingers")]


def runs_of(S):
    """forecast methods in a samples file -> {variant: {seed: method}}"""
    out = {}
    for k in S:
        m = re.match(r"(fc_.*)\|g1\|dec$", k)
        if m:
            name = m.group(1)
            mm = re.match(r"fc_v4_(?:dino|lewm)_(.+)_s(\d+)$", name)
            v, s = (mm.group(1), int(mm.group(2))) if mm else (name[3:], 0)
            out.setdefault(v, {})[s] = name
    return out


def fmt(x, sign=True, nd=3):
    if x is None:
        return "–"
    f = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"{f(x['mean'])} [{f(x['lo'])}, {f(x['hi'])}]"


def track(groups, name, bt, rid, L, R_):
    """groups: list of samples dicts (DINOv2: 1 group; LeWM: 1 per run). Writes tables to L, returns summary."""
    V = {}                                       # variant -> list of (group index, seed, method)
    for gi, S in enumerate(groups):
        for v, ss in runs_of(S).items():
            for s, m in ss.items():
                V.setdefault(v, []).append((gi, s, m))
    order = [v for v in DINO_VARS if v in V] + [v for v in V if v not in DINO_VARS]
    nd = dict(dec=3, feat=3, up=2)
    summ = {}
    hdr = "| method | " + " | ".join(f"{m} ms" for m in MS) + " |"
    sep = "|---" * (len(MS) + 1) + "|"
    for met, title in METRICS.items():
        L += [f"### {name}: {title}", ""]
        if met == "feat":
            L += ["*Own feature space = the predictor's training objective; it favours the forecasts.*", ""]
        if len(groups) == 1:
            S = groups[0]
            L += ["Absolute (mean [95% CI]):", "", hdr, sep]
            rows = [("repeat-last", "repeat"), ("TimeWarp", "tw"), ("TimeWarp-fill", "tw_fill")]
            if met == "up":
                rows = [("oracle floor (real target)", "oracle")] + rows
            for lab, m in rows:
                L.append(f"| {lab} | " + " | ".join(fmt(bt.stat(S[f'{m}|g{g}|{met}'], rid[0]), False, nd[met])
                                                     for g in GAPS) + " |")
            for v in order:
                x = {g: np.mean([groups[gi][f"{m}|g{g}|{met}"] for gi, s, m in V[v]], 0) for g in GAPS}
                L.append(f"| forecast {v} (mean of {len(V[v])} seeds) | " +
                         " | ".join(fmt(bt.stat(x[g], rid[0]), False, nd[met]) for g in GAPS) + " |")
            L.append("")
        L += ["Difference vs repeat-last, paired within each run, seed-averaged (< 0 = better than repeat-last):", "",
              hdr, sep]
        res = {}
        for lab, m in [("TimeWarp", "tw"), ("TimeWarp-fill", "tw_fill")]:
            d = {g: np.mean([S[f"{m}|g{g}|{met}"] - S[f"repeat|g{g}|{met}"] for S in groups], 0) for g in GAPS}
            res[m] = {g: bt.stat(d[g], rid[0]) for g in GAPS}
            L.append(f"| {lab} | " + " | ".join(fmt(res[m][g], True, nd[met]) for g in GAPS) + " |")
        dv = {}
        for v in order:
            per = {g: [groups[gi][f"{m}|g{g}|{met}"] - groups[gi][f"repeat|g{g}|{met}"] for gi, s, m in V[v]]
                   for g in GAPS}
            dv[v] = {g: np.mean(per[g], 0) for g in GAPS}
            res[v] = {g: bt.stat(dv[v][g], rid[0]) for g in GAPS}
            seedm = {g: [float(np.nanmean(x)) for x in per[g]] for g in GAPS}
            res[v + "_seeds"] = {g: dict(means=seedm[g], sd=float(np.std(seedm[g], ddof=1)) if len(seedm[g]) > 1 else 0.0)
                                 for g in GAPS}
            L.append(f"| forecast {v} | " + " | ".join(fmt(res[v][g], True, nd[met]) for g in GAPS) + " |")
        L += ["", "Spread across seeds of the difference vs repeat-last (per-seed means: min .. max, SD):", "", hdr, sep]
        for v in order:
            c = []
            for g in GAPS:
                m_ = res[v + "_seeds"][g]["means"]
                c.append(f"{min(m_):+.{nd[met]}f} .. {max(m_):+.{nd[met]}f} (SD {res[v + '_seeds'][g]['sd']:.{nd[met]}f}, "
                         f"n={len(m_)})")
            L.append(f"| forecast {v} | " + " | ".join(c) + " |")
        L += ["", "Variant contrasts (difference of the seed-averaged differences; < 0 = first is better):", "", hdr, sep]
        for x, y in CONTRASTS:
            if x in dv and y in dv:
                k = f"{x} − {y}"
                res[k] = {g: bt.stat(dv[x][g] - dv[y][g], rid[0]) for g in GAPS}
                L.append(f"| {k} | " + " | ".join(fmt(res[k][g], True, nd[met]) for g in GAPS) + " |")
        L.append("")
        summ[met] = res
    return summ, order


def pixel_table(S, bt, rid, L):
    hdr = "| method | " + " | ".join(f"{m} ms" for m in MS) + " |"
    sep = "|---" * (len(MS) + 1) + "|"
    L += ["### Pixel MAE (/255) vs the real target frame (baselines; same for both tracks)", "", hdr, sep]
    res = {}
    for lab, m in [("repeat-last", "repeat"), ("TimeWarp (black uncovered)", "tw"), ("TimeWarp-fill", "tw_fill")]:
        res[m] = {g: bt.stat(S[f"{m}|g{g}|pix"] * 255, rid) for g in GAPS}
        L.append(f"| {lab} | " + " | ".join(fmt(res[m][g], False, 2) for g in GAPS) + " |")
    L += ["", "Difference vs repeat-last (/255):", "", hdr, sep]
    for lab, m in [("TimeWarp", "tw"), ("TimeWarp-fill", "tw_fill")]:
        res[m + "_d"] = {g: bt.diff(S[f"{m}|g{g}|pix"] * 255, S[f"repeat|g{g}|pix"] * 255, rid) for g in GAPS}
        L.append(f"| {lab} | " + " | ".join(fmt(res[m + "_d"][g], True, 2) for g in GAPS) + " |")
    L.append("")
    return res


def figure(summ, order, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"none": "#7f7f7f", "head": "#1f77b4", "head_wrists": "#2ca02c", "head_wrists_fingers": "#9467bd",
            "head_gaze": "#ff7f0e", "all": "#d62728", "tw": "black", "tw_fill": "#8c564b"}
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(GAPS))
    for ax, (met, t) in zip(axs, METRICS.items()):
        res = summ[met]
        for k in ["tw", "tw_fill"] + order:
            if k not in res:
                continue
            m = np.array([res[k][g]["mean"] for g in GAPS]); lo = np.array([res[k][g]["lo"] for g in GAPS])
            hi = np.array([res[k][g]["hi"] for g in GAPS])
            ls = "--" if k in ("tw", "tw_fill") else "-"
            lab = {"tw": "TimeWarp", "tw_fill": "TimeWarp-fill"}.get(k, k)
            ax.plot(x, m, ls, marker="o", ms=3, color=cols.get(k), label=lab)
            ax.fill_between(x, lo, hi, color=cols.get(k), alpha=.12)
            if k + "_seeds" in res:
                for i, g in enumerate(GAPS):
                    ax.plot([i] * len(res[k + "_seeds"][g]["means"]), res[k + "_seeds"][g]["means"], ".",
                            color=cols.get(k), ms=3, alpha=.6)
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks(x); ax.set_xticklabels(MS); ax.set_xlabel("gap (ms)")
        ax.set_title(t + (" — TRAINING OBJECTIVE" if met == "feat" else ""), fontsize=9)
        ax.set_ylabel("difference vs repeat-last (< 0 = better)")
        ax.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=115)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--dino", default="")
    ap.add_argument("--lewm", nargs="*", default=[])
    ap.add_argument("--split", default="val")
    ap.add_argument("--fig-dir", default="figs/v4")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.fig_dir, exist_ok=True)
    L = [f"# Experiment v4 ({a.split}): view forecasting with wearer-motion actions", "",
         "Val person P0001 (whole person held out; trained on the other 6). Recording bootstrap (B 1000, seed 0), "
         "95% CIs. Differences are per window vs repeat-last INSIDE the same run (same encoder/decoder), then "
         "averaged over seeds. `dec` (decoded images scored with DINOv2-base) is the main metric; `feat` is the "
         "predictor's own training objective (favours forecasts).", ""]
    J = {}
    if a.dino:
        S = dict(np.load(a.dino))
        bt = Boot(S["rec"]); rid = bt.rid(S["rec"])
        L += [f"Windows: {len(S['R'])}, recordings: {len(set(S['rec']))}.", "", "## DINOv2 track (frozen DINOv2-small, "
              "one decoder for every method and the target)", ""]
        J["pix"] = pixel_table(S, bt, rid, L)
        summ, order = track([S], "DINOv2", bt, [rid], L, None)
        J["dino"] = summ
        figure(summ, order, f"{a.fig_dir}/v4_dino_{a.split}.png",
               f"v4 DINOv2 track ({a.split}, P0001): difference vs repeat-last, seed-averaged, 95% CI; dots = seeds")
    if a.lewm:
        G = [dict(np.load(p)) for p in a.lewm]
        assert all((g["R"] == G[0]["R"]).all() for g in G)
        bt = Boot(G[0]["rec"]); rid = bt.rid(G[0]["rec"])
        L += ["## LeWM track (end to end; one encoder + decoder per run; differences only)", ""]
        summ, order = track(G, "LeWM", bt, [rid], L, None)
        J["lewm"] = summ
        figure(summ, order, f"{a.fig_dir}/v4_lewm_{a.split}.png",
               f"v4 LeWM track ({a.split}, P0001): difference vs repeat-last within each run, seed-averaged")
    open(f"{a.out_dir}/v4_{a.split}.md", "w").write("\n".join(L))
    json.dump(J, open(f"{a.out_dir}/v4_{a.split}.json", "w"), indent=1, default=float)
    print("\n".join(L[:12]))
    print("V4 REPORT OK")


if __name__ == "__main__":
    main()
