"""POST HOC (not part of the frozen protocol), test split, frozen models, no tuning.

  feat   <lance_dir> <fisheye_dir> <out_dir>   (GPU)
         Recomputes, for the frozen test windows (gap_eval.anchors, every 15) and all 6 models:
           forecasts (Forecaster rollout, same as gap_eval) and TimeWarp-fill features (same warp as gap_eval;
           every warped image is made once and encoded by the 3 LeWM encoders and DINOv2).
         Per method (oracle, B0_repeat, B2_timewarp_fill, M_lewm_<V>) and gap:
           emb_re   feature error recomputed (sanity check against the frozen samples)
           nn_ms    nearest-real-frame time offset: the real 10 fps frame (rows r-27 .. r+99 of the window, all valid
                    by the 50 ms rule) nearest to the predicted feature (L2), minus the target time, in ms
                    (0 = looks like the target frame; -100 g = looks like the last real frame)
           lead     (nearest row - r) / (3 g): 0 = last real frame, 1 = target frame
           obj3d / obj2d  (DINOv2 only) object position through the FROZEN DINOv2 probe (probes.npz, fit on train,
                    lambda on val; never refit): 3D error cm in camera(target), 2D error px (GT origin inside the
                    image and lens limit; prediction in front of the camera); per (window, fitted object)
         -> <out_dir>/<NAME>_test_samples.npz
  report <out_dir> [--lopo <obj_lopo_dinov2.json>]
         Recording bootstrap (boot.Boot, B = 1000, seed 0): feature error from the FROZEN test samples
         (~/hot3d_results/v3/<NAME>/gap_eval_test_k32_samples.npz), nearest-frame offsets, objects.
         -> <out_dir>/posthoc2_test.md, figure figs/posthoc/feat_offset_test.png
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gap_eval import FS, GAPS, Probes, anchors, load_split, to_cam  # noqa: E402

TAG = "POST HOC (not part of the frozen protocol)"
V3 = os.path.expanduser("~/hot3d_results/v3")
EMB = "/scratch/zhou.zilu/hot3d/emb"
VARS = ["none", "head", "head_hands"]
MODELS = {f"lewm_{v}": dict(policy=f"hot3d_{v}/weights_epoch_40.pt", variant=v, emb=f"{EMB}/hot3d_{v}_ep40", enc=f"lewm_{v}")
          for v in VARS}
MODELS.update({f"dino_best_{v}": dict(policy=f"feat:dino_best_{v}", variant=v, emb=f"{EMB}/dinov2s_all", enc="dino")
               for v in VARS})
CAND = np.arange(-9, 34)        # candidate real frames r + 3k: rows r-27 .. r+99
IMG, LENS = 224, 1.0


def project(P, K):
    z = P[..., 2]
    zs = np.where(z > 1e-6, z, 1.0)
    uv = np.stack([K[0, 0] * P[..., 0] / zs + K[0, 2], K[1, 1] * P[..., 1] / zs + K[1, 2]], -1)
    ang = np.arccos(np.clip(z / np.linalg.norm(P, axis=-1).clip(1e-9), -1, 1))
    ins = (z > 1e-6) & (uv[..., 0] >= 0) & (uv[..., 0] < IMG) & (uv[..., 1] >= 0) & (uv[..., 1] < IMG) & (ang < LENS)
    return uv, ins, z > 1.0


def feat(a):
    import torch
    from torchvision.io import decode_jpeg
    from encode import MEAN, STD, load_model
    from fisheye import FisheyeRecording
    from lewm_forecast import Forecaster, raw_actions
    from timewarp import Warper
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    D = load_split(a.lance_dir, "test", 110, extra=["action"])
    R = anchors(D, 15)
    K_ = np.asarray(json.load(open(f"{a.lance_dir}/hot3d_fov110_meta.json"))["K"])
    froz = {n: np.load(f"{V3}/{n}/gap_eval_test_k32_samples.npz") for n in MODELS}
    for n, s in froz.items():
        assert (s["R"] == R).all(), f"{n}: windows differ from the frozen run"
    print(f"test: {len(R)} windows ({time.time() - t0:.0f}s)", flush=True)
    Zs = {}
    for n, m in MODELS.items():
        if m["emb"] not in Zs:
            Zs[m["emb"]] = np.load(f"{m['emb']}/emb_test.npy").astype(np.float32)
            assert len(Zs[m["emb"]]) == D["N"]
    # TimeWarp-fill features: one warp, all encoders
    encs = {}
    for n, m in MODELS.items():
        if m["enc"] not in encs:
            encs[m["enc"]] = load_model(m["policy"]).to(dev).eval()
    tw = {e: np.zeros((len(GAPS), len(R), Zs[MODELS[[n for n in MODELS if MODELS[n]["enc"] == e][0]]["emb"]].shape[1]),
                      np.float32) for e in encs}
    W = Warper(fov=110)
    dec = lambda b: decode_jpeg(torch.frombuffer(bytearray(b), dtype=torch.uint8)).permute(1, 2, 0).numpy()
    cache = {}
    for i, r in enumerate(R):
        rec = D["rec"][r]
        if rec not in cache:
            cache.clear()
            cache[rec] = FisheyeRecording(f"{a.fisheye_dir}/{rec}.npz")
        f = cache[rec]
        s = int(D["step"][r])
        assert abs(f.ts[s] / 1e9 - f.ts[0] / 1e9 - D["t"][r]) < 1e-3
        img = f.image(s)
        last = dec(D["ds"].take([int(r)], columns=["pixels"])["pixels"].to_pylist()[0])
        args = (f.d["proj_params"][s], int(f.d["full_size"]))
        kw = dict(valid_radius=f.d["valid_radius"][s], max_angle=float(f.d["max_solid_angle"][s]))
        outs = [W(img, *args, D["Rwc"][r].T @ D["Rwc"][r + FS * g], fill=last, **kw) for g in GAPS]
        x = torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2)
        x = ((x.float() / 255 - MEAN) / STD).to(dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            for e, mdl in encs.items():
                tw[e][:, i] = mdl.encode({"pixels": x[:, None]})["emb"][:, 0].float().cpu().numpy()
        if i % 500 == 0:
            print(f"timewarp {i}/{len(R)} ({time.time() - t0:.0f}s)", flush=True)
    del encs
    C = R[:, None] + FS * CAND[None]                                   # [n,43]
    Kmax = max(GAPS) + 1
    for n, m in MODELS.items():
        Z = Zs[m["emb"]]
        zscale = float(np.linalg.norm(Z - Z.mean(0), axis=1).mean())
        Fc = Forecaster(m["policy"], m["variant"], a.lance_dir, dev=dev)
        zf = Fc.rollout(np.stack([Z[R - 2 * FS], Z[R - FS], Z[R]], 1), raw_actions(D, R, Kmax), Kmax)
        del Fc
        P = Probes(f"{m['emb']}/probes.npz") if n.startswith("dino") else None
        out = dict(rec=np.asarray(D["rec"][R]).astype(str), R=R)
        Zc = torch.from_numpy(Z[C]).to(dev)                            # [n,43,D]
        for gi, g in enumerate(GAPS):
            tgt = R + FS * g
            meth = {"oracle": Z[tgt], "B0_repeat": Z[R], "B2_timewarp_fill": tw[m["enc"]][gi], f"M_lewm_{m['variant']}": zf[:, g - 1]}
            for mn, zh in meth.items():
                k = f"methods|{mn}|g{g}|"
                out[k + "emb_re"] = (np.linalg.norm(zh - Z[tgt], axis=1) / zscale).astype(np.float32)
                d = torch.cdist(torch.from_numpy(zh).to(dev)[:, None], Zc)[:, 0]       # [n,43]
                j = d.argmin(1).cpu().numpy()
                nn_row = C[np.arange(len(R)), j]
                out[k + "nn_ms"] = ((nn_row - tgt) / FS * 100.0).astype(np.float32)
                out[k + "lead"] = ((nn_row - R) / (FS * g)).astype(np.float32)
                if P is not None:
                    ok = D["ov"][tgt] & D["hv"][tgt][:, None] & P.P["obj_fitted"][None]
                    gt = to_cam(D, tgt, D["obj_w"][tgt])
                    pr = P.obj(zh)
                    e3 = np.linalg.norm(pr - gt, axis=-1)
                    out[k + "obj3d"] = np.where(ok, e3, np.nan).astype(np.float32)
                    uvg, ing, _ = project(gt, K_)
                    uvp, _, front = project(pr, K_)
                    e2 = np.linalg.norm(uvp - uvg, axis=-1)
                    out[k + "obj2d"] = np.where(ok & ing & front, e2, np.nan).astype(np.float32)
                    out[k + "obj2d_n_behind"] = np.asarray((ok & ing & ~front).sum(), np.int64)
            # sanity: recomputed vs frozen feature error
            for mn in ["B2_timewarp_fill", f"M_lewm_{m['variant']}"]:
                fr = froz[n][f"methods|{mn}|g{g}|emb"]
                re = out[f"methods|{mn}|g{g}|emb_re"]
                print(f"{n} {mn} g{g}: frozen emb {fr.mean():.4f} recomputed {re.mean():.4f} "
                      f"max|diff| {np.abs(fr - re).max():.4f}", flush=True)
        del Zc
        np.savez_compressed(f"{a.out_dir}/{n}_test_samples.npz", **out)
        print(f"SAVED {n} ({time.time() - t0:.0f}s)", flush=True)
    print("FEAT OK")


def fmt(s, d=3, sign=False):
    if s is None:
        return "–"
    q = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{q.format(s['mean'])} [{q.format(s['lo'])}, {q.format(s['hi'])}]"


def report(a):
    from boot import Boot
    L = [f"# {TAG}: feature-space forecast error, nearest-real-frame offset, object probes (test)\n",
         "Frozen test run, frozen models, no tuning. 95% CIs: recording bootstrap (B = 1000, seed 0, 21 recordings; "
         "paired differences per window). Feature error = ||z_hat - z|| / mean ||z - mean z||, each model in its own "
         "feature space; it is the predictor's own training objective, so it favours the forecast.\n"]
    res = {}
    for n, m in MODELS.items():
        F = np.load(f"{V3}/{n}/gap_eval_test_k32_samples.npz")
        S = np.load(f"{a.out_dir}/{n}_test_samples.npz")
        bt = Boot(list(F["rec"]))
        rid = bt.rid(F["rec"])
        fc = f"M_lewm_{m['variant']}"
        r = res[n] = dict(emb={}, d_rep={}, d_tw={}, nn={}, lead={}, obj={})
        for g in GAPS:
            e = {k: F[f"methods|{k}|g{g}|emb"] for k in ["B0_repeat", "B2_timewarp_fill", fc]}
            r["emb"][g] = {k: bt.stat(v, rid) for k, v in e.items()}
            r["d_rep"][g] = bt.diff(e[fc], e["B0_repeat"], rid)
            r["d_tw"][g] = bt.diff(e[fc], e["B2_timewarp_fill"], rid)
            for k in ["B0_repeat", "B2_timewarp_fill", fc, "oracle"]:
                r["nn"].setdefault(g, {})[k] = bt.stat(S[f"methods|{k}|g{g}|nn_ms"], rid)
                r["lead"].setdefault(g, {})[k] = bt.stat(S[f"methods|{k}|g{g}|lead"], rid)
            if n.startswith("dino"):
                for k in ["oracle", "B0_repeat", "B2_timewarp_fill", fc]:
                    r["obj"].setdefault(g, {})[k] = dict(
                        d3=bt.stat(S[f"methods|{k}|g{g}|obj3d"], rid), d2=bt.stat(S[f"methods|{k}|g{g}|obj2d"], rid))
                for k in [fc, "B2_timewarp_fill"]:
                    r["obj"][g][k]["dd3"] = bt.diff(S[f"methods|{k}|g{g}|obj3d"], S[f"methods|B0_repeat|g{g}|obj3d"], rid)
                    r["obj"][g][k]["dd2"] = bt.diff(S[f"methods|{k}|g{g}|obj2d"], S[f"methods|B0_repeat|g{g}|obj2d"], rid)
            re = S[f"methods|{fc}|g{g}|emb_re"]
            r.setdefault("sanity", {})[g] = float(np.abs(re - e[fc]).max())

        def largest(both_every):
            best = 0
            for g in GAPS:
                ok = r["d_rep"][g]["hi"] < 0 and r["d_tw"][g]["hi"] < 0
                if ok:
                    best = 100 * g
                elif both_every:
                    break
            return best
        r["largest_any"], r["largest_every"] = largest(False), largest(True)

    L.append("## Context (history) setting of each predictor\n")
    L.append("Both predictors see the same 3-frame context: the latents of the last 3 frames at 10 fps (rows r-6, r-3, r "
             "= 200 ms span; LeWM: config.json predictor.num_frames = 3, training history_size = 3, num_preds = 1, "
             "frameskip 3; DINOv2 predictor: config.json history = 3, training clips of 4 frames at frameskip 3) plus the "
             "3 matching actions (each 45 numbers = 3 raw 30 fps steps x 15). Rollout is autoregressive: each forecast "
             "is appended and the last 3 latents are used for the next step (lewm_forecast.Forecaster). In the gap eval "
             "all 3 context frames are real.\n")

    L.append("## 1. Feature-space forecast error vs repeat-last and TimeWarp-fill (frozen test samples)\n")
    L.append("Δ = forecast - baseline (negative = forecast better). Largest gap where the forecast beats BOTH baselines "
             "with the 95% CI of both differences below 0: 'any' = largest such gap; 'every' = largest g such that it "
             "holds at every gap up to g.\n")
    L.append("| model | largest gap (any) | largest gap (every gap up to it) |\n|---|---|---|")
    for n in MODELS:
        L.append(f"| {n}{' (head-motion forecast)' if n.endswith('_head') else ''} | {res[n]['largest_any']} ms | "
                 f"{res[n]['largest_every']} ms |")
    L.append("")
    for n, m in MODELS.items():
        r = res[n]; fc = f"M_lewm_{m['variant']}"
        L.append(f"### {n}\n")
        L.append("| gap | repeat-last | TimeWarp-fill | forecast | Δ vs repeat | Δ vs TimeWarp-fill |\n|---|---|---|---|---|---|")
        for g in GAPS:
            e = r["emb"][g]
            L.append(f"| {100 * g} ms | {fmt(e['B0_repeat'])} | {fmt(e['B2_timewarp_fill'])} | {fmt(e[fc])} | "
                     f"{fmt(r['d_rep'][g], sign=True)} | {fmt(r['d_tw'][g], sign=True)} |")
        L.append("")

    L.append("## 2. Nearest-real-frame time offset\n")
    L.append("For each predicted feature: the nearest (L2) real 10 fps frame among rows r-27 .. r+99 of the window "
             "(r = last real frame), in that model's feature space. Offset = its time minus the target time (ms; 0 = "
             "looks like the target, -100 g = looks like the last real frame). 'lead' = (nearest - r) / gap "
             "(0 = last real frame, 1 = target). Repeat-last is -100 g / lead 0 by construction (sanity).\n")
    for n, m in MODELS.items():
        r = res[n]; fc = f"M_lewm_{m['variant']}"
        L.append(f"### {n}\n")
        L.append("| gap | TimeWarp-fill offset ms | forecast offset ms | TimeWarp-fill lead | forecast lead | oracle offset ms |\n"
                 "|---|---|---|---|---|---|")
        for g in GAPS:
            nn, ld = r["nn"][g], r["lead"][g]
            L.append(f"| {100 * g} ms | {fmt(nn['B2_timewarp_fill'], 0, True)} | {fmt(nn[fc], 0, True)} | "
                     f"{fmt(ld['B2_timewarp_fill'], 2)} | {fmt(ld[fc], 2)} | {fmt(nn['oracle'], 0, True)} |")
        L.append("")

    L.append("## 3. Object position (DINOv2)\n")
    lop = json.load(open(a.lopo)) if a.lopo else None
    if lop:
        L.append("Leave-one-participant-out linear object probes on the DINOv2 features (cls_grid, 1920-d; train table "
                 "stride 3 + val stride 3, 7 GT training participants; inner participant picks lambda; objects seen "
                 ">= 50 frames by >= 3 participants). Error averaged over folds and objects (frame-weighted) vs "
                 "guess-the-average (training people's mean position of that object).\n")
        L.append("| target | objects | LOPO probe | LOPO guess-average | objects where probe better |\n|---|---|---|---|---|")
        for t, u in [("objects_3d", "cm"), ("objects_2d", "px")]:
            q = lop["reg"][t]
            L.append(f"| {t[-2:].upper()} ({u}) | {q['n_objects']} | {q['lopo']['probe']:.1f} | {q['lopo']['guess_mean']:.1f} | "
                     f"{q['lopo']['objects_probe_better']}/{q['n_objects']} |")
        beat = all(lop["reg"][t]["lopo"]["probe"] < lop["reg"][t]["lopo"]["guess_mean"] for t in ["objects_3d", "objects_2d"])
        L.append(f"\nProbe beats guess-the-average in LOPO (3D and 2D): **{'yes' if beat else 'no'}**.\n")
    else:
        beat = False
    if beat:
        L.append("Test scoring of the DINOv2 forecasts on object position, through the FROZEN DINOv2 object probe "
                 "(probes.npz: fit on train, lambda on val; not refit). Per (window, object); 2D only where the GT "
                 "origin is inside the image and the prediction is in front of the camera. oracle = probe on the real "
                 "target frame (floor).\n")
        for n, m in MODELS.items():
            if not n.startswith("dino"):
                continue
            r = res[n]; fc = f"M_lewm_{m['variant']}"
            L.append(f"### {n}\n")
            L.append("| gap | oracle 3D cm | repeat 3D | TW-fill 3D | forecast 3D | Δ forecast vs repeat 3D | oracle 2D px | "
                     "repeat 2D | forecast 2D | Δ forecast vs repeat 2D |\n|---|---|---|---|---|---|---|---|---|---|")
            for g in GAPS:
                o = r["obj"][g]
                L.append(f"| {100 * g} ms | {fmt(o['oracle']['d3'], 1)} | {fmt(o['B0_repeat']['d3'], 1)} | "
                         f"{fmt(o['B2_timewarp_fill']['d3'], 1)} | {fmt(o[fc]['d3'], 1)} | {fmt(o[fc]['dd3'], 1, True)} | "
                         f"{fmt(o['oracle']['d2'], 1)} | {fmt(o['B0_repeat']['d2'], 1)} | {fmt(o[fc]['d2'], 1)} | "
                         f"{fmt(o[fc]['dd2'], 1, True)} |")
            L.append("")
    elif lop:
        L.append("So the DINOv2 forecasts are NOT scored on object position on test (as specified).\n")
    L.append("Sanity: max |recomputed - frozen| forecast feature error per model: " +
             ", ".join(f"{n} {max(res[n]['sanity'].values()):.1e}" for n in MODELS) + "\n")
    open(f"{a.out_dir}/posthoc2_test.md", "w").write("\n".join(L) + "\n")
    json.dump({n: {k: v for k, v in r.items() if k in ("largest_any", "largest_every")} for n, r in res.items()},
              open(f"{a.out_dir}/posthoc2_summary.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    x = np.array([100 * g for g in GAPS])
    for col, n in enumerate(["lewm_head", "dino_best_head"]):
        r = res[n]; fc = f"M_lewm_{MODELS[n]['variant']}"
        for k, lab, c in [("B0_repeat", "repeat-last", "gray"), ("B2_timewarp_fill", "TimeWarp-fill", "tab:orange"),
                          (fc, "forecast (head motion)", "tab:blue")]:
            s = [r["emb"][g][k] for g in GAPS]
            ax[0, col].errorbar(x, [v["mean"] for v in s], yerr=[[v["mean"] - v["lo"] for v in s], [v["hi"] - v["mean"] for v in s]],
                                marker="o", capsize=3, color=c, label=lab)
            if k != "B0_repeat":
                s = [r["lead"][g][k] for g in GAPS]
                ax[1, col].errorbar(x, [v["mean"] for v in s], yerr=[[v["mean"] - v["lo"] for v in s], [v["hi"] - v["mean"] for v in s]],
                                    marker="o", capsize=3, color=c, label=lab)
        ax[0, col].set_title(f"{n}: feature error (own space; favours the forecast)\nlargest gap beating both: "
                             f"{r['largest_any']} ms", fontsize=9)
        ax[1, col].axhline(0, color="gray", lw=.8); ax[1, col].axhline(1, color="k", lw=.8, ls="--")
        ax[1, col].set_title(f"{n}: nearest real frame, lead (0 = last real frame, 1 = target)", fontsize=9)
        for rr in (0, 1):
            ax[rr, col].set_xscale("log"); ax[rr, col].set_xticks(x, [str(v) for v in x]); ax[rr, col].set_xlabel("gap (ms)")
            ax[rr, col].legend(fontsize=8); ax[rr, col].grid(alpha=.3)
    fig.suptitle(f"{TAG}: test, 95% recording-bootstrap CIs", fontsize=10)
    fig.tight_layout()
    os.makedirs(a.fig_dir, exist_ok=True)
    fig.savefig(f"{a.fig_dir}/feat_offset_test.png", dpi=110)
    print("REPORT OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("feat"); p.add_argument("lance_dir"); p.add_argument("fisheye_dir"); p.add_argument("out_dir")
    p = sp.add_parser("report"); p.add_argument("out_dir"); p.add_argument("--lopo", default="")
    p.add_argument("--fig-dir", default="figs/posthoc")
    a = ap.parse_args()
    {"feat": feat, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
