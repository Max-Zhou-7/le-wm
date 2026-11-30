"""Experiment v4b report (val, P0001): tables with recording-bootstrap CIs and seed spread + figures.

All forecast numbers: per-window difference vs repeat-last (same decoder / feature space), averaged over the 3 seeds
of a variant; CI = recording bootstrap (B 1000, seed 0, 95% percentile); spread = per-seed means (min..max, SD).
Groups: "6p" = v4 predictors (6 train people), "11p" = v4b predictors (+ 5 no-GT people). Both scored with the SAME
(new, 11-person) decoder.

Usage: python hot3d_tools/v4b_report.py <samples.npz> <out_dir> --geom-json .. --rot-json .. --dw-json .. [--fig-dir figs/v4b]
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
VARS6 = ["none", "head", "head_wrists", "head_wrists_fingers", "head_gaze", "all"]
VARS_BOTH = ["none", "head", "head_gaze", "all"]
BASE = [("identity-warp control", "repeat_id"), ("TimeWarp", "tw"), ("TimeWarp-fill", "tw_fill"),
        ("DepthWarp-fill", "dw"), ("DepthWarp-fill v1 (224 source)", "dw_v1")]
LABEL = {"repeat_id": "identity-warp control", "tw": "TimeWarp", "tw_fill": "TimeWarp-fill", "dw": "DepthWarp-fill",
         "dw_v1": "DepthWarp-fill v1"}
HDR = "| method | " + " | ".join(f"{m} ms" for m in MS) + " |"
SEP = "|---" * (len(MS) + 1) + "|"


def runs_of(S):
    out = {}
    for k in S:
        m = re.match(r"(fc_.*)\|g1\|dec$", k)
        if m:
            mm = re.match(r"fc_(v4_dino|v4b11_dino)_(.+)_s(\d+)$", m.group(1))
            grp = {"v4_dino": "6p", "v4b11_dino": "11p"}[mm.group(1)]
            out.setdefault((grp, mm.group(2)), {})[int(mm.group(3))] = m.group(1)
    return out


def fmt(x, sign=True, nd=2):
    if x is None:
        return "–"
    f = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"{f(x['mean'])} [{f(x['lo'])}, {f(x['hi'])}]"


class Rep:
    def __init__(self, S):
        self.S = S
        self.bt = Boot(S["rec"])
        self.rid = self.bt.rid(S["rec"])
        self.runs = runs_of(S)
        self.L = []

    def x(self, m, g, met):
        return self.S[f"{m}|g{g}|{met}"].astype(np.float64)

    def diff_fc(self, key, g, met, sub=None):
        """seed-averaged per-window difference vs repeat (NaN where any seed / repeat is NaN), per-seed means."""
        per = [self.x(m, g, met) - self.x("repeat", g, met) for s, m in sorted(self.runs[key].items())]
        d = np.mean(per, 0)
        if sub is not None:
            d = np.where(sub, d, np.nan)
            per = [np.where(sub, p, np.nan) for p in per]
        return d, [float(np.nanmean(p)) for p in per]

    def diff_base(self, m, g, met, sub=None):
        d = self.x(m, g, met) - self.x("repeat", g, met)
        return d if sub is None else np.where(sub, d, np.nan)

    def st(self, x):
        return self.bt.stat(x, self.rid)

    # ------------------------------------------------------------ tables
    def abs_table(self, met, nd, extra=()):
        L = self.L
        L += ["Absolute (mean [95% CI]):", "", HDR, SEP]
        rows = list(extra) + [("repeat-last", "repeat")] + BASE
        for lab, m in rows:
            if f"{m}|g1|{met}" in self.S:
                L.append(f"| {lab} | " + " | ".join(fmt(self.st(self.x(m, g, met)), False, nd) for g in GAPS) + " |")
        for key in self.order():
            x = {g: np.mean([self.x(m, g, met) for m in self.runs[key].values()], 0) for g in GAPS}
            L.append(f"| forecast {key[0]} {key[1]} (mean of {len(self.runs[key])} seeds) | " +
                     " | ".join(fmt(self.st(x[g]), False, nd) for g in GAPS) + " |")
        L.append("")

    def order(self, keys=None):
        ks = [("6p", v) for v in VARS6] + [("11p", v) for v in VARS6]
        return [k for k in ks if k in self.runs and (keys is None or k in keys)]

    def diff_table(self, met, nd, sub=None, keys=None, with_spread=True, title=None):
        L, res = self.L, {}
        if title:
            L += [title, ""]
        L += [HDR, SEP]
        for lab, m in BASE:
            if f"{m}|g1|{met}" in self.S:
                res[m] = {g: self.st(self.diff_base(m, g, met, None if sub is None else sub[g])) for g in GAPS}
                L.append(f"| {lab} | " + " | ".join(fmt(res[m][g], True, nd) for g in GAPS) + " |")
        spread = {}
        for key in self.order(keys):
            dd = {g: self.diff_fc(key, g, met, None if sub is None else sub[g]) for g in GAPS}
            res[key] = {g: self.st(dd[g][0]) for g in GAPS}
            spread[key] = {g: dd[g][1] for g in GAPS}
            L.append(f"| forecast {key[0]} {key[1]} | " + " | ".join(fmt(res[key][g], True, nd) for g in GAPS) + " |")
        L.append("")
        if with_spread and spread:
            L += ["Spread across seeds (per-seed means of the difference: min .. max, SD):", "", HDR, SEP]
            for key, sp in spread.items():
                L.append(f"| forecast {key[0]} {key[1]} | " + " | ".join(
                    f"{min(sp[g]):+.{nd}f} .. {max(sp[g]):+.{nd}f} (SD {np.std(sp[g], ddof=1):.{nd}f})" for g in GAPS) + " |")
            L.append("")
        return res, spread

    def contrast_table(self, met, nd, pairs):
        L, res = self.L, {}
        L += ["Contrasts (difference of the seed-averaged differences vs repeat; < 0 = first is better):", "", HDR, SEP]
        for a_, b_ in pairs:
            if a_ in self.runs and b_ in self.runs:
                k = f"{a_[0]} {a_[1]} − {b_[0]} {b_[1]}"
                res[k] = {g: self.st(self.diff_fc(a_, g, met)[0] - self.diff_fc(b_, g, met)[0]) for g in GAPS}
                L.append(f"| {k} | " + " | ".join(fmt(res[k][g], True, nd) for g in GAPS) + " |")
        L.append("")
        return res

    def split_table(self, met, nd, subsets, keys):
        """one table: rows = method x subset (difference vs repeat, seed-averaged)."""
        L, res = self.L, {}
        L += [HDR, SEP]
        for sname, sub in subsets.items():
            for lab, m in BASE:
                r = {g: self.st(self.diff_base(m, g, met, sub[g])) for g in GAPS}
                res[(sname, m)] = r
                L.append(f"| {lab} · {sname} | " + " | ".join(fmt(r[g], True, nd) for g in GAPS) + " |")
            for key in self.order(keys):
                r = {g: self.st(self.diff_fc(key, g, met, sub[g])[0]) for g in GAPS}
                res[(sname, key)] = r
                L.append(f"| forecast {key[0]} {key[1]} · {sname} | " + " | ".join(fmt(r[g], True, nd) for g in GAPS) + " |")
        L.append("")
        return res


def figure(rep, panels, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"repeat_id": "#9467bd", "dw_v1": "#aec7e8", "tw": "black", "tw_fill": "#8c564b", "dw": "#17becf", ("6p", "head"): "#1f77b4", ("11p", "head"): "#1f77b4",
            ("6p", "none"): "#7f7f7f", ("11p", "none"): "#7f7f7f", ("6p", "all"): "#d62728", ("11p", "all"): "#d62728",
            ("6p", "head_gaze"): "#ff7f0e", ("11p", "head_gaze"): "#ff7f0e"}
    nc = min(3, len(panels)); nr = (len(panels) + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(6 * nc, 4.3 * nr), squeeze=False)
    x = np.arange(len(GAPS))
    for ax, (ptitle, res) in zip(axs.flat, panels):
        for key, r in res.items():
            if not isinstance(r, dict) or r.get(GAPS[0]) is None:
                continue
            m = np.array([r[g]["mean"] if r[g] else np.nan for g in GAPS])
            lo = np.array([r[g]["lo"] if r[g] else np.nan for g in GAPS]); hi = np.array([r[g]["hi"] if r[g] else np.nan for g in GAPS])
            ls = (":" if isinstance(key, str) else ("--" if key[0] == "6p" else "-"))
            lab = LABEL.get(key) if isinstance(key, str) else " ".join(key)
            ax.plot(x, m, ls, marker="o", ms=3, color=cols.get(key, None), label=lab)
            ax.fill_between(x, lo, hi, color=cols.get(key, "gray"), alpha=.1)
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks(x); ax.set_xticklabels(MS); ax.set_xlabel("gap (ms)"); ax.grid(alpha=.3)
        ax.set_title(ptitle, fontsize=9)
        ax.legend(fontsize=6)
    for ax in list(axs.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples"); ap.add_argument("out_dir")
    ap.add_argument("--geom-json", required=True); ap.add_argument("--rot-json", required=True)
    ap.add_argument("--dw-json", required=True); ap.add_argument("--fig-dir", default="figs/v4b")
    ap.add_argument("--v1-samples", default="", help="samples of the v1 run: its DepthWarp rows are shown as dw_v1")
    ap.add_argument("--v1-dw-json", default="")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    global WHO
    WHO = "val, P0001" if a.split == "val" else "TEST, P0003 + P0010 (single run)"
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.fig_dir, exist_ok=True)
    S = dict(np.load(a.samples))
    if a.v1_samples:
        V1 = np.load(a.v1_samples)
        assert (V1["R"] == S["R"]).all()
        for k in V1.files:
            if k.startswith("dw|"):
                S["dw_v1|" + k[3:]] = V1[k]
    rep = Rep(S)
    gj, rj, dj = json.load(open(a.geom_json)), json.load(open(a.rot_json)), json.load(open(a.dw_json))
    L = rep.L
    J = {}
    L += [f"# Experiment v4b ({WHO}): more people, DepthWarp, breakdowns", "",
          f"Windows: {len(S['R'])}, recordings: {len(set(S['rec']))}. One decoder (11 people) for every method and the "
          "reference. Forecast rows = per-window difference vs repeat-last, averaged over 3 seeds; [95% recording-"
          "bootstrap CI]. 6p = predictors trained on 6 people (v4), 11p = + the 62 no-GT recordings (5 people; wrist/"
          "finger inputs flagged missing there). `<` 0 = better than repeat-last.", ""]
    # ---------------- DepthWarp sanity
    L += ["## DepthWarp: model, speed, sanity checks", "",
          f"- Version: {dj.get('version', 'v1: colour from the stored 224 frame')}.",
          "- Geometry: depth of frame r, every 224 px split into 4x4 sub-points, moved with the TRUE head rotation and "
          "movement into the target camera, z-buffered on a 448 grid (nearest wins). v2 then samples each covered 448 "
          "cell BACKWARD: cell ray x its splatted depth -> source camera -> Fisheye624 (online calib of frame r) -> "
          "bilinear in the 512 fisheye, box-averaged to 224 like TimeWarp; uncovered = unwarped last frame "
          "(TimeWarp-fill rule). v1 (kept as `DepthWarp-fill v1`) copied the colour of the stored 224 frame "
          "(nearest) and box-averaged: two resamplings of an already resampled frame.",
          f"- Depth model: `{dj['depth_model']}` (transformers, lewm env; no new package). Input: {dj['depth_input']}; "
          f"output used as {dj['depth_assumed']}.",
          f"- Speed on {dj['gpu']}: depth {dj['depth_fps']:.0f} frames/s (batch 64, fp32); warp {dj['warp_ms_per_image']:.1f} ms "
          f"per image; whole {a.split} run {dj['total_s'] / 60:.1f} min for {dj['windows']} windows x 6 gaps."]
    if "identity_vs_timewarp_identity_mean_abs" in dj:
        L += [f"- Zero motion: v2 equals TimeWarp with R = I (same fisheye sampling): mean abs difference "
              f"{dj['identity_vs_timewarp_identity_mean_abs']:.3f}/255 (max {dj['identity_vs_timewarp_identity_max_abs']:.0f}, "
              f"lens-corner rim); vs the stored frame {dj['identity_vs_stored_frame_mean_abs']:.2f}/255 (= the resampling "
              f"cost the identity-warp control measures). Torch vs numpy Fisheye624: max {dj['proj_torch_vs_numpy_max_px']:.1e} px.",
              f"- Coverage (newly visible / covered regions): v2 agrees with v1 on {dj.get('cov_agreement_with_v1', float('nan')):.4f} "
              "of pixels; the regions are still defined by v1 coverage, so forecast region scores did not need a rerun."]
    else:
        L += [f"- Zero motion: max abs difference to the last frame {dj['identity_max_abs_err']:.1f}/255; mean coverage "
              f"outside the lens corners {dj['identity_cov_outside_corners_mean']:.4f}."]
    if "repeat_id|g1|dec" in S:
        L += ["- Identity-warp control = the last real frame passed through the v2 pipeline with zero motion (fisheye -> "
              "pinhole resampling only), scored exactly like the warps. Its difference vs repeat-last is the resampling "
              "cost alone; `warp − control` rows below remove it."]
    L += [""]
    L += ["DepthWarp vs TimeWarp on pixels BOTH cover (pixel MAE /255, DepthWarp − TimeWarp; < 0 = DepthWarp better):", ""]
    subs = {"all windows": {g: None for g in GAPS},
            "slow turns": {g: ~S[f"fast|g{g}"] for g in GAPS}, "fast turns": {g: S[f"fast|g{g}"] for g in GAPS},
            "rotation-heavy": {g: ~S[f"move_heavy|g{g}"] for g in GAPS},
            "movement-heavy": {g: S[f"move_heavy|g{g}"] for g in GAPS}}
    L += [HDR, SEP]
    J["dw_vs_tw_both"] = {}
    for sname, sub in subs.items():
        r = {}
        for g in GAPS:
            d = (rep.x("dw", g, "pix_both") - rep.x("tw", g, "pix_both")) * 255
            r[g] = rep.st(d if sub[g] is None else np.where(sub[g], d, np.nan))
        J["dw_vs_tw_both"][sname] = r
        L.append(f"| {sname} | " + " | ".join(fmt(r[g], True, 2) for g in GAPS) + " |")
    L += ["", "Absolute on pixels both cover (/255):", "", HDR, SEP]
    for lab, m in [("repeat-last", "repeat"), ("TimeWarp", "tw"), ("DepthWarp", "dw")]:
        L.append(f"| {lab} | " + " | ".join(fmt(rep.st(rep.x(m, g, "pix_both") * 255), False, 2) for g in GAPS) + " |")
    L += ["", "Share of the view DepthWarp leaves uncovered (newly visible), mean: " +
          ", ".join(f"{ms} ms {np.mean(S[f'uncov_frac|g{g}']):.3f}" for g, ms in zip(GAPS, MS)), ""]
    # ---------------- pixel table
    L += ["## Pixel MAE (/255) vs the real target (warp baselines)", "", HDR, SEP]
    for lab, m in [("repeat-last", "repeat")] + BASE:
        L.append(f"| {lab} | " + " | ".join(fmt(rep.st(rep.x(m, g, "pix") * 255), False, 2) for g in GAPS) + " |")
    L += ["", "Difference vs repeat-last (/255):", "", HDR, SEP]
    J["pix"] = {}
    for lab, m in BASE:
        J["pix"][m] = {g: rep.st(rep.diff_base(m, g, "pix") * 255) for g in GAPS}
        L.append(f"| {lab} | " + " | ".join(fmt(J["pix"][m][g], True, 2) for g in GAPS) + " |")
    L.append("")
    # ---------------- main
    L += ["## Main: decoded whole frame, DINOv2-base L2", ""]
    rep.abs_table("dec", 2)
    L += ["Difference vs repeat-last:", ""]
    J["dec"], _ = rep.diff_table("dec", 2)
    if "repeat_id|g1|dec" in S:
        L += ["Warp minus identity-warp control (gain from moving the view, with the resampling cost removed; < 0 = the "
              "warp is better than the resampled last frame):", "", HDR, SEP]
        J["dec_vs_control"] = {}
        for lab, m in BASE:
            if m != "repeat_id" and f"{m}|g1|dec" in S:
                r = {g: rep.st(rep.x(m, g, "dec") - rep.x("repeat_id", g, "dec")) for g in GAPS}
                J["dec_vs_control"][m] = r
                L.append(f"| {lab} − control | " + " | ".join(fmt(r[g], True, 2) for g in GAPS) + " |")
        L.append("")
    if "dw|g1|dec" in S and "tw_fill|g1|dec" in S:
        L += ["DepthWarp-fill minus TimeWarp-fill (paired, same windows; < 0 = DepthWarp better):", "", HDR, SEP]
        J["dw_vs_twfill"] = {}
        for met in ["dec"] + [f"dec_{k}" for k in ("uncov", "cov", "hand", "bg")]:
            if f"dw|g1|{met}" not in S:
                continue
            r = {}
            for g in GAPS:
                d = rep.x("dw", g, met) - rep.x("tw_fill", g, met)
                r[g] = rep.st(d)
            J["dw_vs_twfill"][met] = r
            L.append(f"| {met} | " + " | ".join(fmt(r[g], True, 2) for g in GAPS) + " |")
        L.append("")
    pairs = [(("11p", v), ("6p", v)) for v in VARS_BOTH] + [
        (("11p", "head"), ("11p", "none")), (("11p", "head_gaze"), ("11p", "head")), (("11p", "all"), ("11p", "head")),
        (("6p", "head"), ("6p", "none")), (("6p", "head_gaze"), ("6p", "head")), (("6p", "all"), ("6p", "head"))]
    J["dec_contrasts"] = rep.contrast_table("dec", 2, pairs)
    # ---------------- breakdowns
    keys = [("6p", v) for v in VARS_BOTH] + [("11p", v) for v in VARS_BOTH]
    th = gj["thresholds"]
    L += ["## Breakdown 1: rotation-heavy vs movement-heavy windows (decoded whole frame, difference vs repeat)", "",
          "Split per gap by camera movement / rotation (cm per deg) at the TRAIN median (6 train people): " +
          ", ".join(f"{ms} ms {th[f'g{g}']['ratio_cm_per_deg']:.2f}" for g, ms in zip(GAPS, MS)) + f". {a.split.capitalize()} share movement-heavy: " +
          ", ".join(f"{gj['val_shares'][f'g{g}']['move_heavy']:.2f}" for g in GAPS) + ".", ""]
    J["b_motion"] = rep.split_table("dec", 2, {"rotation-heavy": subs["rotation-heavy"], "movement-heavy": subs["movement-heavy"]}, keys)
    L += ["## Breakdown 2: slow vs fast turns (decoded whole frame, difference vs repeat)", "",
          "Split per gap at the TRAIN median head rotation (deg): " +
          ", ".join(f"{ms} ms {th[f'g{g}']['theta_deg']:.1f}" for g, ms in zip(GAPS, MS)) + f". {a.split.capitalize()} share fast: " +
          ", ".join(f"{gj['val_shares'][f'g{g}']['fast']:.2f}" for g in GAPS) + ".", ""]
    J["b_turn"] = rep.split_table("dec", 2, {"slow": subs["slow turns"], "fast": subs["fast turns"]}, keys)
    for title, regs, jk in [("Breakdown 3: newly visible vs covered area", ("uncov", "cov"), "b_newvis"),
                            ("Breakdown 4: hand area vs background", ("hand", "bg"), "b_hand")]:
        L += [f"## {title}", "",
              "Decoded comparison restricted to the region: mean over DINOv2-base patch tokens (16x16 grid; a patch "
              "counts if >= 50% of its pixels are in the region) of ||token(decoded method) − token(decoded target)||. "
              "Newly visible = target pixels DepthWarp could not fill from the last frame (cov < 0.5); hand = HOT3D 2D "
              "hand boxes of the target frame (box2d_hands.csv) mapped into the pinhole view. Windows with no patch "
              "in a region are skipped for that region.", ""]
        J[jk] = {}
        for rg in regs:
            L += [f"### {rg}: absolute", ""]
            rep.abs_table(f"dec_{rg}", 2)
            L += [f"### {rg}: difference vs repeat-last", ""]
            J[jk][rg], _ = rep.diff_table(f"dec_{rg}", 2, keys=keys, with_spread=False)
        L += [f"Pixel MAE (/255) by region (warp baselines):", "", "| method · region | " +
              " | ".join(f"{m} ms" for m in MS) + " |", SEP]
        for rg in regs:
            for lab, m in [("repeat-last", "repeat")] + BASE:
                L.append(f"| {lab} · {rg} | " + " | ".join(fmt(rep.st(rep.x(m, g, f"pix_{rg}") * 255), False, 2) for g in GAPS) + " |")
        L.append("")
    # ---------------- secondary
    L += ["## Secondary: own feature space (TRAINING OBJECTIVE of the predictors; favours forecasts)", ""]
    J["feat"], _ = rep.diff_table("feat", 3, with_spread=False)
    L += ["## Secondary: head-tilt probe (deg)", ""]
    rep.abs_table("up", 2, extra=[("oracle (real target)", "oracle")])
    J["up"], _ = rep.diff_table("up", 2, with_spread=False)
    # ---------------- rotation readout
    L += ["## Secondary check: head-rotation readout (deg; not a main metric: the probe is weak, see oracle vs zero)", "",
          "Ridge probe per gap on REAL frame pairs (t, t+k) of the 6 train people, input [z_t, z_{t+k} − z_t] "
          "(DINOv2-small), lambda by leave-one-person-out on train. Applied as [z_r, z_hat − z_r]. Error = "
          "||rotation vector − true|| (deg). Oracle = probe on the real target frame; zero = predicting no rotation.",
          "", "Probe quality: " + "; ".join(f"{ms} ms LOPO {rj[f'g{g}']['lopo_err']:.1f} vs mean {rj[f'g{g}']['train_mean_baseline']:.1f} "
                                           f"(val real pairs {rj[f'g{g}']['val_real_pairs_err']:.1f})" for g, ms in zip(GAPS, MS)), ""]
    rep.abs_table("rot", 2, extra=[("oracle (real target)", "oracle"), ("zero rotation", "zero")])
    L += ["Difference vs repeat-last:", ""]
    J["rot"], _ = rep.diff_table("rot", 2)
    open(f"{a.out_dir}/v4b_{a.split}.md", "w").write("\n".join(L))
    def strkeys(o):
        if isinstance(o, dict):
            return {(" ".join(map(str, k)) if isinstance(k, tuple) else str(k)): strkeys(v) for k, v in o.items()}
        return o
    json.dump(strkeys(J), open(f"{a.out_dir}/v4b_{a.split}.json", "w"), indent=1, default=str)
    # ---------------- figures
    sel = lambda res, ks: {k: res[k] for k in ks if k in res}
    main_keys = ["repeat_id", "tw", "tw_fill", "dw", "dw_v1", ("6p", "head"), ("11p", "head"), ("6p", "all"), ("11p", "all"), ("6p", "none"), ("11p", "none")]
    figure(rep, [("decoded whole frame (main)", sel(J["dec"], main_keys)),
                 ("pixel MAE /255 (warps)", J["pix"])],
           f"{a.fig_dir}/v4b_main_{a.split}.png", f"v4b {WHO}: difference vs repeat-last (< 0 = better), 95% CI; "
           "solid 11p, dashed 6p, dotted warps")
    bk = ["repeat_id", "dw", "tw_fill", ("6p", "head"), ("11p", "head"), ("11p", "all")]
    pan = []
    for jk, regs in [("b_motion", ("rotation-heavy", "movement-heavy")), ("b_turn", ("slow", "fast"))]:
        for rg in regs:
            pan.append((f"{rg} (decoded)", {k[1]: v for k, v in J[jk].items() if k[0] == rg and k[1] in bk}))
    for jk, regs in [("b_newvis", ("uncov", "cov")), ("b_hand", ("hand", "bg"))]:
        for rg in regs:
            pan.append((f"{rg} (decoded patches)", sel(J[jk][rg], bk)))
    figure(rep, pan, f"{a.fig_dir}/v4b_breakdowns_{a.split}.png",
           f"v4b {WHO}: breakdowns, difference vs repeat-last (< 0 = better), 95% CI")
    print("\n".join(L[:30]))
    print("V4B REPORT OK")


if __name__ == "__main__":
    main()
