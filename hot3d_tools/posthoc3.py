"""POST HOC (not part of the frozen protocol), test split, no tuning.

  score <seed> <lance_dir> <out_dir>      (GPU)
        DINOv2 predictors none / head / head_hands trained with the FROZEN config but another seed
        (checkpoints dino_seed<seed>_<V>; seed 3072 = the frozen dino_best_<V>). Forecast wrist error on the frozen
        test windows exactly as gap_eval method M (real 3-frame history r-6, r-3, r; GT actions; frozen DINOv2 probe).
        For seed 3072 the result must equal the frozen samples (checked). -> <out_dir>/seed<seed>_samples.npz
  report <out_dir> --fig-dir figs/posthoc
        Recording bootstrap (boot.Boot, B = 1000, seed 0) of
          (1) wrist-noise check: frozen test samples of dino_best_head_hands (M_lewm_head_hands_noise0.5/1/2 were run
              in the frozen test run; nothing is recomputed);
          (2) motion inputs none / head / head+hands: wrist error vs gap, frozen test samples (DINOv2 and LeWM);
          (3) seeds: per variant and seed, wrist error and difference vs repeat-last at every gap; spread over the 3 seeds.
        -> <out_dir>/posthoc3_test.md, posthoc3_summary.json, figs: wrist_noise_test.png, motion_input_test.png,
           seeds_test.png
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gap_eval import FS, GAPS, Probes, anchors, load_split, to_cam  # noqa: E402

TAG = "POST HOC (not part of the frozen protocol)"
V3 = os.path.expanduser("~/hot3d_results/v3")
FEAT = "/scratch/zhou.zilu/hot3d/emb/dinov2s_all"
VARS = ["none", "head", "head_hands"]
VNAME = dict(none="no motion input", head="head motion", head_hands="head + hand motion")
SEEDS = [3072, 3073, 3074]
FROZEN_SEED = 3072


def policy(seed, v):
    return f"feat:dino_best_{v}" if seed == FROZEN_SEED else f"feat:dino_seed{seed}_{v}"


def score(a):
    import torch
    from lewm_forecast import Forecaster, raw_actions
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    D = load_split(a.lance_dir, "test", 110, extra=["action"])
    R = anchors(D, 15)
    Z = np.load(f"{FEAT}/emb_test.npy").astype(np.float32)
    assert len(Z) == D["N"]
    P = Probes(f"{FEAT}/probes.npz")
    K = max(GAPS)
    out = dict(rec=np.asarray(D["rec"][R]).astype(str), R=R)
    acts = raw_actions(D, R, K)
    hist = np.stack([Z[R - 2 * FS], Z[R - FS], Z[R]], 1)
    for v in VARS:
        froz = np.load(f"{V3}/dino_best_{v}/gap_eval_test_k32_samples.npz")
        assert (froz["R"] == R).all(), "windows differ from the frozen run"
        Fc = Forecaster(policy(a.seed, v), v, a.lance_dir, dev=dev)
        zf = Fc.rollout(hist, acts, K)
        del Fc
        for g in GAPS:
            tgt = R + FS * g
            ok = D["hav"][tgt] & D["hv"][tgt][:, None]
            gt = to_cam(D, tgt, D["wrist_w"][tgt])
            e = np.linalg.norm(P.wrist(zf[:, g - 1]) - gt, axis=-1)
            out[f"{v}|g{g}|wrist"] = np.where(ok, e, np.nan).astype(np.float32)
            fr = froz[f"methods|M_lewm_{v}|g{g}|wrist"]
            d = np.nanmax(np.abs(out[f"{v}|g{g}|wrist"] - fr))
            if a.seed == FROZEN_SEED:
                print(f"check seed {a.seed} {v} g{g}: max |diff| vs frozen {d:.2e} cm", flush=True)
                assert d < 0.05, "does not reproduce the frozen samples"
            else:
                print(f"seed {a.seed} {v} g{g}: mean {np.nanmean(out[f'{v}|g{g}|wrist']):.2f} "
                      f"(frozen seed {np.nanmean(fr):.2f})", flush=True)
    np.savez_compressed(f"{a.out_dir}/seed{a.seed}_samples.npz", **out)
    print(f"SCORE OK seed {a.seed}")


def f(s, d=1, sign=False):
    if s is None:
        return "–"
    fm = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{fm.format(s['mean'])} [{fm.format(s['lo'])}, {fm.format(s['hi'])}]"


def report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from boot import Boot
    ms = [100 * g for g in GAPS]
    L = [f"# {TAG}: wrist-noise check, motion inputs, training seeds (test)", "",
         "Test split, frozen windows (4764 windows, 21 recordings), recording bootstrap (B = 1000, seed 0), 95% CIs. "
         "Wrist error = cm, L+R pooled, valid GT only, through the frozen probe of each feature space. "
         "Differences are paired per sample. Nothing was tuned on test.", ""]
    S = {}
    fr = {n: np.load(f"{V3}/{n}/gap_eval_test_k32_samples.npz") for n in
          [f"dino_best_{v}" for v in VARS] + [f"lewm_{v}" for v in VARS]}
    bt = Boot(fr["dino_best_head_hands"]["rec"])
    rid = bt.rid(fr["dino_best_head_hands"]["rec"])
    for n, s in fr.items():
        assert (s["R"] == fr["dino_best_head_hands"]["R"]).all()
    W = lambda s, m, g: s[f"methods|{m}|g{g}|wrist"]
    hdr = "| method | " + " | ".join(f"{x} ms" for x in ms) + " |"
    sep = "|---" * (len(ms) + 1) + "|"

    # (1) wrist noise
    s = fr["dino_best_head_hands"]
    rows = [("oracle floor", "oracle"), ("repeat-last", "B0_repeat"), ("forecast, clean wrist input", "M_lewm_head_hands")] + \
           [(f"forecast, wrist noise {x} cm", f"M_lewm_head_hands_noise{x}") for x in ["0.5", "1", "2"]]
    L += ["## 1. Wrist-noise check (DINOv2 head + hands, frozen model)", "",
          "These numbers come from the FROZEN test run (the noise check was part of the frozen protocol: Gaussian noise "
          "sigma per axis per raw frame on the world wrist positions, wrist-motion input recomputed, seed 0). They are "
          "restated here; nothing was rerun.", "", "Wrist error (cm):", "", hdr, sep]
    S["noise"] = {}
    for lab, m in rows:
        st = [bt.stat(W(s, m, g), rid) for g in GAPS]
        S["noise"][m] = st
        L.append(f"| {lab} | " + " | ".join(f(x) for x in st) + " |")
    L += ["", "Difference vs the clean forecast (cm; > 0 = noise hurts):", "", hdr, sep]
    S["noise_d_clean"] = {}
    for lab, m in rows[3:]:
        st = [bt.diff(W(s, m, g), W(s, "M_lewm_head_hands", g), rid) for g in GAPS]
        S["noise_d_clean"][m] = st
        L.append(f"| {lab} | " + " | ".join(f(x, sign=True) for x in st) + " |")
    L += ["", "Difference vs repeat-last (cm; < 0 = better than repeating the last frame):", "", hdr, sep]
    S["noise_d_rep"] = {}
    for lab, m in rows[2:]:
        st = [bt.diff(W(s, m, g), W(s, "B0_repeat", g), rid) for g in GAPS]
        S["noise_d_rep"][m] = st
        L.append(f"| {lab} | " + " | ".join(f(x, sign=True) for x in st) + " |")
    L.append("")

    # (2) motion inputs
    L += ["## 2. Motion inputs: none / head / head + hands (frozen models, frozen test samples)", ""]
    S["motion"] = {}
    for fam, pre, lab in [("dino", "dino_best_", "DINOv2 predictor"), ("lewm", "lewm_", "LeWM (own encoder)")]:
        L += [f"### {lab}", "", "Wrist error (cm):", "", hdr, sep]
        base = fr[f"{pre}head_hands"]
        res = {"oracle floor": [bt.stat(W(base, "oracle", g), rid) for g in GAPS],
               "repeat-last": [bt.stat(W(base, "B0_repeat", g), rid) for g in GAPS]}
        for v in VARS:
            res[VNAME[v]] = [bt.stat(W(fr[pre + v], f"M_lewm_{v}", g), rid) for g in GAPS]
        for k, st in res.items():
            L.append(f"| {k} | " + " | ".join(f(x) for x in st) + " |")
        L += ["", "Difference vs repeat-last (cm):", "", hdr, sep]
        dres = {}
        for v in VARS:
            dres[VNAME[v]] = [bt.diff(W(fr[pre + v], f"M_lewm_{v}", g), W(base, "B0_repeat", g), rid) for g in GAPS]
            L.append(f"| {VNAME[v]} | " + " | ".join(f(x, sign=True) for x in dres[VNAME[v]]) + " |")
        L += ["", "Paired differences between motion inputs (cm; < 0 = the richer input is better):", "", hdr, sep]
        pres = {}
        for x, y in [("head", "none"), ("head_hands", "head"), ("head_hands", "none")]:
            k = f"{VNAME[x]} − {VNAME[y]}"
            pres[k] = [bt.diff(W(fr[pre + x], f"M_lewm_{x}", g), W(fr[pre + y], f"M_lewm_{y}", g), rid) for g in GAPS]
            L.append(f"| {k} | " + " | ".join(f(z, sign=True) for z in pres[k]) + " |")
        L.append("")
        if fam == "lewm":
            L += ["LeWM's wrist probe is at the predict-the-mean level (its z does not encode the hands), so these "
                  "LeWM wrist numbers say little about motion inputs; the DINOv2 panel is the meaningful one.", ""]
        S["motion"][fam] = dict(abs=res, d_rep=dres, pair=pres)

    # (3) seeds
    seed_files = {sd: f"{a.out_dir}/seed{sd}_samples.npz" for sd in SEEDS}
    have = {sd: np.load(p) for sd, p in seed_files.items() if os.path.exists(p)}
    S["seeds"] = {}
    if have:
        for sd, x in have.items():
            assert (x["R"] == base["R"]).all()
        rep = {g: W(fr["dino_best_head_hands"], "B0_repeat", g) for g in GAPS}
        L += ["## 3. Training seeds (DINOv2 predictors, frozen config, seeds " + ", ".join(map(str, sorted(have))) + ")", "",
              f"Seed {FROZEN_SEED} = the frozen model. Other seeds: same data, config, early stopping on the val table "
              "(epochs 12, patience 3); the seed sets the weight init, batch order and the 10% hold-out split. Scored "
              "exactly as gap_eval method M (seed 3072 reproduces the frozen samples).", ""]
        for gsel in [4, 8]:
            L += [f"### {100 * gsel} ms", "", "| motion input | seed | wrist cm | Δ vs repeat-last | best val-table loss | best epoch |",
                  "|---|---|---|---|---|---|"]
            for v in VARS:
                means, dmeans = [], []
                for sd in sorted(have):
                    e = have[sd][f"{v}|g{gsel}|wrist"]
                    st, dt = bt.stat(e, rid), bt.diff(e, rep[gsel], rid)
                    means.append(st["mean"]); dmeans.append(dt["mean"])
                    hp = os.path.expanduser(f"~/hot3d_results/v3_posthoc3/seeds/train_hist_seed{sd}_{v}.json") \
                        if sd != FROZEN_SEED else os.path.expanduser(f"~/lewm_checkpoints/dino_best_{v}/train_hist.json")
                    try:
                        h = json.load(open(hp)); vt, be = f"{h['best_val_table']:.4f}", str(h["best_epoch"])
                    except Exception:
                        vt, be = "–", "–"
                    S["seeds"].setdefault(v, {}).setdefault(f"g{gsel}", {})[sd] = dict(wrist=st, d_rep=dt, val_table=vt)
                    L.append(f"| {VNAME[v]} | {sd}{' (frozen)' if sd == FROZEN_SEED else ''} | {f(st)} | {f(dt, sign=True)} | {vt} | {be} |")
                sp = dict(wrist_min=min(means), wrist_max=max(means), wrist_sd=float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
                          d_min=min(dmeans), d_max=max(dmeans), d_sd=float(np.std(dmeans, ddof=1)) if len(dmeans) > 1 else 0.0)
                S["seeds"][v][f"g{gsel}"]["spread"] = sp
                L.append(f"| {VNAME[v]} | **spread** | {sp['wrist_min']:.2f}–{sp['wrist_max']:.2f} (SD {sp['wrist_sd']:.2f}) | "
                         f"{sp['d_min']:+.2f} to {sp['d_max']:+.2f} (SD {sp['d_sd']:.2f}) | | |")
            L.append("")
        L += ["All gaps, mean wrist error per seed (cm):", "", "| motion input | seed | " + " | ".join(f"{x} ms" for x in ms) + " |",
              "|---|---" + "|---" * len(ms) + "|"]
        for v in VARS:
            for sd in sorted(have):
                L.append(f"| {VNAME[v]} | {sd} | " + " | ".join(f"{np.nanmean(have[sd][f'{v}|g{g}|wrist']):.2f}" for g in GAPS) + " |")
        L.append("")
    open(f"{a.out_dir}/posthoc3_test.md", "w").write("\n".join(L))
    json.dump(S, open(f"{a.out_dir}/posthoc3_summary.json", "w"), indent=1, default=str)

    # figures
    os.makedirs(a.fig_dir, exist_ok=True)
    x = np.arange(len(GAPS))

    def band(ax, st, lab, c, ls="-", off=0.0):
        m = np.array([s["mean"] for s in st]); lo = np.array([s["lo"] for s in st]); hi = np.array([s["hi"] for s in st])
        ax.errorbar(x + off, m, yerr=[m - lo, hi - m], fmt="o" + ls, color=c, label=lab, capsize=3, lw=1.6, ms=4)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    cols = dict(oracle="0.6", B0_repeat="tab:red", M_lewm_head_hands="tab:blue")
    nc = {"0.5": "#7fb2e5", "1": "#3d7fc4", "2": "#173f73"}
    for lab, m in rows:
        c = cols.get(m) or nc[m.split("noise")[1]]
        band(axs[0], S["noise"][m], lab, c, "--" if "noise" in m else "-")
    for i, (lab, m) in enumerate(rows[2:]):
        c = cols.get(m) or nc[m.split("noise")[1]]
        band(axs[1], S["noise_d_rep"][m], lab, c, "--" if "noise" in m else "-", off=(i - 1.5) * 0.06)
    axs[1].axhline(0, color="tab:red", lw=1, label="repeat-last")
    for ax, t in zip(axs, ["wrist error (cm)", "difference vs repeat-last (cm, < 0 = better)"]):
        ax.set_xticks(x); ax.set_xticklabels([f"{m}" for m in ms]); ax.set_xlabel("gap (ms)"); ax.set_ylabel(t)
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle(f"Wrist-noise check, DINOv2 head+hands, test (frozen run samples). {TAG}. 95% recording-bootstrap CIs.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{a.fig_dir}/wrist_noise_test.png", dpi=120); fig.savefig(f"{a.out_dir}/wrist_noise_test.png", dpi=120)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    vc = {VNAME["none"]: "tab:gray", VNAME["head"]: "tab:orange", VNAME["head_hands"]: "tab:blue"}
    for r_, (fam, lab) in enumerate([("dino", "DINOv2 predictor"), ("lewm", "LeWM (own encoder; wrist probe ~ mean level)")]):
        M = S["motion"][fam]
        band(axs[r_, 0], M["abs"]["oracle floor"], "oracle floor", "0.6")
        band(axs[r_, 0], M["abs"]["repeat-last"], "repeat-last", "tab:red")
        for i, v in enumerate(VARS):
            band(axs[r_, 0], M["abs"][VNAME[v]], f"forecast, {VNAME[v]}", vc[VNAME[v]], off=(i - 1) * 0.06)
            band(axs[r_, 1], M["d_rep"][VNAME[v]], f"forecast, {VNAME[v]}", vc[VNAME[v]], off=(i - 1) * 0.06)
        axs[r_, 1].axhline(0, color="tab:red", lw=1, label="repeat-last")
        axs[r_, 0].set_title(f"{lab}: wrist error (cm)", fontsize=10)
        axs[r_, 1].set_title(f"{lab}: difference vs repeat-last (cm, < 0 = better)", fontsize=10)
        for ax in axs[r_]:
            ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_xlabel("gap (ms)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle(f"Motion inputs (none / head / head+hands), test, frozen models. {TAG}. 95% recording-bootstrap CIs.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{a.fig_dir}/motion_input_test.png", dpi=120); fig.savefig(f"{a.out_dir}/motion_input_test.png", dpi=120)
    plt.close(fig)

    if have:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
        mk = {3072: "o", 3073: "s", 3074: "^"}
        for ax, v in zip(axs, VARS):
            for i, sd in enumerate(sorted(have)):
                st = [bt.diff(have[sd][f"{v}|g{g}|wrist"], W(fr["dino_best_head_hands"], "B0_repeat", g), rid) for g in GAPS]
                m = np.array([s["mean"] for s in st]); lo = np.array([s["lo"] for s in st]); hi = np.array([s["hi"] for s in st])
                ax.errorbar(x + (i - 1) * 0.08, m, yerr=[m - lo, hi - m], fmt=mk.get(sd, "o") + "-", capsize=3, ms=4,
                            label=f"seed {sd}{' (frozen)' if sd == FROZEN_SEED else ''}")
            ax.axhline(0, color="tab:red", lw=1)
            ax.set_title(f"DINOv2 forecast, {VNAME[v]}", fontsize=10)
            ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_xlabel("gap (ms)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
        axs[0].set_ylabel("wrist error minus repeat-last (cm, < 0 = better)")
        fig.suptitle(f"Training seeds, test. {TAG}. 95% recording-bootstrap CIs (per seed).", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{a.fig_dir}/seeds_test.png", dpi=120); fig.savefig(f"{a.out_dir}/seeds_test.png", dpi=120)
        plt.close(fig)
    print("REPORT OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    s.add_argument("seed", type=int); s.add_argument("lance_dir"); s.add_argument("out_dir")
    r = sp.add_parser("report")
    r.add_argument("out_dir"); r.add_argument("--fig-dir", default="figs/posthoc")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else report(a)


if __name__ == "__main__":
    main()
