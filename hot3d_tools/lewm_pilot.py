"""v4b LeWM pilot (val P0001 only): speed/size benchmark, wrist probes, summary report.

  bench <lewm_policy> <dino_featwm_dir> <out.json>          (GPU node; times GPU and CPU)
      Parameters, numbers per frame, and time per step (batch 1, median of 50 after 10 warm-ups):
      encode one 224 frame, predict one step (history 3), and the sum (= one forecast step that also encodes the new
      real frame). GPU: bf16 autocast (as the evaluation); CPU: fp32, torch threads as set (--cpu-threads).
  probe <lance_dir> <out.json> --feat name=dir ...           (CPU)
      Wrist probe per feature space: ridge on standardized features (+bias), target = left / right wrist position in
      the camera frame (cm; valid = hand_valid & head_valid). Rows: the old train + val tables at stride 3.
      Train = the v4 train people WITH hand GT (the 6 GT people; the 5 no-GT people have no wrist labels), lambda by
      leave-one-person-out over them; test = P0001. Baseline = the train mean ("guess the average").
  report <out_dir> --lewm name=samples.npz ... --dino samples_val_v2.npz --bench .. --probe ..
      Summary tables (md + json) and figures: paired differences vs repeat-last WITHIN each pipeline
      (LeWM: its own encoder + decoder; DINOv2: DINOv2-small features + the 11p DINOv2 decoder), recording bootstrap
      (B 1000, seed 0). LeWM's own feature error = its training objective (favours its forecasts; flagged).
  seeds <out_dir> --samples seed=samples.npz ... --dino samples_val_v2.npz [--split val]
      LeWM head over several seeds (each its own encoder + decoder): paired per-window differences of the forecast vs
      repeat-last, TimeWarp-fill and DepthWarp-fill inside each seed's pipeline; pooled = per-window mean over seeds,
      then the recording bootstrap; also per-seed means and the SD over seeds. Fast/slow flags from the DINOv2 samples.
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

GAPS = [1, 2, 4, 8, 16, 32]
MS = [100 * g for g in GAPS]
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


# ---------------------------------------------------------------- bench
def run_bench(a):
    import torch
    from encode import load_model
    from dino_encode import feats, load_dino
    res = dict(cpu_threads=a.cpu_threads)
    lewm = load_model(a.lewm).eval()
    fw = load_model("feat:" + a.dino).eval()
    dino = load_dino("facebook/dinov2-small").eval()
    npar = lambda m: int(sum(p.numel() for p in m.parameters()))
    res["params"] = dict(
        lewm_total=npar(lewm), lewm_encoder=npar(lewm.encoder), lewm_projector=npar(lewm.projector),
        lewm_predictor=npar(lewm.predictor) + npar(lewm.pred_proj), lewm_action_encoder=npar(lewm.action_encoder),
        dino_encoder=npar(dino), dino_predictor_total=npar(fw))
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        zl = lewm.encode({"pixels": x[:, None]})["emb"]
        zd = feats(dino, x)
    res["numbers_per_frame"] = dict(lewm=int(zl.shape[-1]), dino=int(zd.shape[-1]))
    A = 3 * 66

    def timer(fn, dev, n=50, warm=10):
        for _ in range(warm):
            fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return float(np.median(ts) * 1000)

    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        if dev == "cpu":
            torch.set_num_threads(a.cpu_threads)
        ac = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
        L, F, Dn = lewm.to(dev), fw.to(dev), dino.to(dev)
        xi = x.to(dev)
        act = torch.randn(1, 3, A, device=dev)
        hl = torch.randn(1, 3, res["numbers_per_frame"]["lewm"], device=dev)
        hd = torch.randn(1, 3, res["numbers_per_frame"]["dino"], device=dev)

        @torch.no_grad()
        def enc_l():
            with torch.autocast(**ac):
                return L.encode({"pixels": xi[:, None]})["emb"]

        @torch.no_grad()
        def pred_l():
            with torch.autocast(**ac):
                return L.predict(hl, L.action_encoder(act))[:, -1:]

        @torch.no_grad()
        def enc_d():
            with torch.autocast(**ac):
                return feats(Dn, xi)

        @torch.no_grad()
        def pred_d():
            with torch.autocast(**ac):
                return F.predict(hd, F.action_encoder(act))[:, -1:]

        r = dict(lewm_encode_ms=timer(enc_l, dev), lewm_predict_ms=timer(pred_l, dev),
                 dino_encode_ms=timer(enc_d, dev), dino_predict_ms=timer(pred_d, dev))
        r["lewm_step_ms"] = r["lewm_encode_ms"] + r["lewm_predict_ms"]
        r["dino_step_ms"] = r["dino_encode_ms"] + r["dino_predict_ms"]
        res[dev] = r
        print(dev, json.dumps(r), flush=True)
    if torch.cuda.is_available():
        res["gpu"] = torch.cuda.get_device_name(0)
    res["cpu_model"] = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("BENCH OK")


# ---------------------------------------------------------------- probe
def run_probe(a):
    from actions import pose7_to_Rt
    from v4 import TABLES, VAL_PERSON, load_cat, person_of
    C = load_cat(a.lance_dir, ["recording", "T_world_device", "T_device_camera", "head_valid", "hand_wrist",
                               "hand_valid"], TABLES)
    N = len(C["recording"])
    rows = np.arange(0, N, 3)
    pers = person_of(C["recording"][rows])
    Rwd, twd = pose7_to_Rt(C["T_world_device"][rows].astype(np.float64))
    Rdc, tdc = pose7_to_Rt(C["T_device_camera"][rows].astype(np.float64))
    Rwc, twc = Rwd @ Rdc, twd + np.einsum("nij,nj->ni", Rwd, tdc)
    RcT = np.swapaxes(Rwc, -1, -2)
    hw = C["hand_wrist"][rows].reshape(-1, 2, 7).astype(np.float64)
    Y = np.stack([np.einsum("nij,nj->ni", RcT, hw[:, h, :3] - twc) * 100 for h in (0, 1)], 1)   # [n,2,3] cm
    ok = (C["hand_valid"][rows].reshape(-1, 2) > 0.5) & (C["head_valid"][rows].reshape(-1, 1) > 0.5)
    tr = pers != VAL_PERSON
    trp = sorted(set(pers[tr]))
    out = dict(train_people=trp, test_person=VAL_PERSON, stride=3,
               n_train=int(tr.sum()), n_test=int((~tr).sum()), feats={})
    tab = {"train": 0, "val": 1}
    for spec in a.feat:
        name, d = spec.split("=", 1)
        Fs = [np.load(f"{d}/emb_{t}.npy", mmap_mode="r") for t in TABLES]
        for t, F_ in zip(TABLES, Fs):
            assert len(F_) == int((C["table"] == tab[t]).sum()), f"{name}: emb_{t} must be stride 1"
        X = np.zeros((len(rows), Fs[0].shape[1]), np.float64)
        for k in (0, 1):
            sel = np.flatnonzero(C["table"][rows] == k)
            X[sel] = Fs[k][C["table_row"][rows[sel]]]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        X = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
        r = {}
        for h, hn in ((0, "left"), (1, "right")):
            m_tr, m_te = tr & ok[:, h], ~tr & ok[:, h]
            # lambda by leave-one-person-out over the train people
            cv = {}
            for lam in LAMBDAS:
                errs = []
                for p in trp:
                    fi, fo = m_tr & (pers != p), m_tr & (pers == p)
                    A = X[fi].T @ X[fi] + lam * fi.sum() * np.eye(X.shape[1])
                    W = np.linalg.solve(A, X[fi].T @ Y[fi, h])
                    errs.append(np.linalg.norm(X[fo] @ W - Y[fo, h], axis=1).mean())
                cv[lam] = float(np.mean(errs))
            lam = min(cv, key=cv.get)
            A = X[m_tr].T @ X[m_tr] + lam * m_tr.sum() * np.eye(X.shape[1])
            W = np.linalg.solve(A, X[m_tr].T @ Y[m_tr, h])
            e = np.linalg.norm(X[m_te] @ W - Y[m_te, h], axis=1)
            e0 = np.linalg.norm(Y[m_tr, h].mean(0) - Y[m_te, h], axis=1)
            r[hn] = dict(lam=lam, lopo_cv=cv[lam], test_probe_cm=float(e.mean()), test_mean_cm=float(e0.mean()),
                         gain_pct=float(100 * (1 - e.mean() / e0.mean())), n_test=int(m_te.sum()))
            print(f"{name} {hn}: lambda {lam} | P0001 probe {e.mean():.2f} cm vs mean {e0.mean():.2f} cm", flush=True)
        out["feats"][name] = dict(dir=d, dim=int(Fs[0].shape[1]), **r)
    json.dump(out, open(a.out, "w"), indent=1)
    print("PROBE OK")


# ---------------------------------------------------------------- report
def run_report(a):
    from boot import Boot
    os.makedirs(a.out_dir, exist_ok=True)
    D = np.load(a.dino)
    pipes = {"DINOv2": D}
    for spec in a.lewm:
        n, p = spec.split("=", 1)
        pipes[n] = np.load(p)
    R0 = D["R"]
    for n, S in pipes.items():
        assert (S["R"] == R0).all(), n
    bt = Boot(D["rec"])
    rid = bt.rid(D["rec"])
    st = lambda x: bt.stat(x, rid)          # dict(mean, lo, hi, n)
    x = lambda S, k: S[k].astype(np.float64)
    # rows: (label, pipeline, method key)
    rows = []
    for n, S in pipes.items():
        if n == "DINOv2":
            rows += [("DINOv2 head (s3072)", n, "fc_v4b11_dino_head_s3072"), ("DINOv2 all (s3072)", n, "fc_v4b11_dino_all_s3072"),
                     ("TimeWarp-fill [DINOv2 pipeline]", n, "tw_fill"), ("DepthWarp-fill [DINOv2 pipeline]", n, "dw")]
        else:
            fk = [k[:-len("|g1|dec")] for k in S.files if k.startswith("fc_") and k.endswith("|g1|dec")]
            assert len(fk) == 1, fk
            rows += [(f"{n} (s3072)", n, fk[0]), (f"TimeWarp-fill [{n} pipeline]", n, "tw_fill"),
                     (f"DepthWarp-fill [{n} pipeline]", n, "dw")]
    fast = {g: D[f"fast|g{g}"].astype(bool) for g in GAPS}
    METS = [("dec", "decoded whole frame", None), ("dec_uncov", "newly visible area", None),
            ("dec_hand", "hand area", None), ("dec_bg", "background", None),
            ("dec", "slow turns (whole frame)", "slow"), ("dec", "fast turns (whole frame)", "fast")]
    J, L = {"diff": {}}, []
    L += ["# v4b LeWM pilot (val P0001 only; nothing on test)", "",
          f"Windows {len(R0)}, recordings {len(set(D['rec'].tolist()))}. Every number: paired per-window difference vs "
          "repeat-last WITHIN its pipeline (same encoder + decoder for the method and for repeat-last), mean [95% "
          "recording-bootstrap CI]; < 0 = better than repeat-last. LeWM pipelines: the run's own encoder and its own "
          "decoder (warps re-encoded with that encoder). DINOv2 pipeline: DINOv2-small features + the 11p DINOv2 "
          "decoder (numbers = v4b val v2). Decoded images are scored with DINOv2-base (CLS + 2x2), as in v4b.", ""]
    hdr = "| method | " + " | ".join(f"{m} ms" for m in MS) + " |"
    sep = "|---" * (len(MS) + 1) + "|"
    fmt = lambda r: f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
    for met, title, sub in METS:
        key = f"{met}|{sub or 'all'}"
        J["diff"][key] = {}
        L += [f"## {title}: difference vs repeat-last", "", hdr, sep]
        for lab, n, m in rows:
            S = pipes[n]
            if f"{m}|g1|{met}" not in S.files:
                continue
            rr = {}
            for g in GAPS:
                d = x(S, f"{m}|g{g}|{met}") - x(S, f"repeat|g{g}|{met}")
                if sub == "slow":
                    d = np.where(~fast[g], d, np.nan)
                elif sub == "fast":
                    d = np.where(fast[g], d, np.nan)
                rr[g] = st(d)
            J["diff"][key][lab] = rr
            L.append(f"| {lab} | " + " | ".join(fmt(rr[g]) for g in GAPS) + " |")
        L.append("")
    # decision rule: LeWM all - LeWM head
    names = [n for n in pipes if n != "DINOv2"]
    hn = next((n for n in names if "head" in n and "all" not in n), None)
    an = next((n for n in names if "all" in n), None)
    if hn and an:
        L += [f"## Decision rule: {an} − {hn} (each vs its own repeat-last; < 0 = all better)", "", hdr, sep]
        fk = lambda n: [k[:-len("|g1|dec")] for k in pipes[n].files if k.startswith("fc_") and k.endswith("|g1|dec")][0]
        rr, wins = {}, 0
        for g in GAPS:
            dA = x(pipes[an], f"{fk(an)}|g{g}|dec") - x(pipes[an], f"repeat|g{g}|dec")
            dH = x(pipes[hn], f"{fk(hn)}|g{g}|dec") - x(pipes[hn], f"repeat|g{g}|dec")
            rr[g] = st(dA - dH)
            wins += rr[g]["mean"] < -1.0
        J["decision"] = dict(contrast=rr, gaps_all_better_by_1=int(wins), propose_more_seeds=bool(wins >= 2))
        L.append(f"| all − head | " + " | ".join(fmt(rr[g]) for g in GAPS) + " |")
        L += ["", f"Gaps where 'all' beats 'head' by more than 1.0: {wins} -> "
              + ("PROPOSE 2 more seeds per variant." if wins >= 2 else "rule not met: STOP."), ""]
    # own feature-space error (training objective)
    L += ["## Feature-space error (each model's OWN space; for LeWM this is its TRAINING OBJECTIVE and favours its "
          "forecasts): ||z_hat − z|| / mean ||z − mean z||, absolute", "", hdr, sep]
    J["feat"] = {}
    for n, S in pipes.items():
        for lab, m in [("repeat-last", "repeat"), ("TimeWarp-fill", "tw_fill"), ("DepthWarp-fill", "dw")] + \
                [(k[3:-len("|g1|feat")], k[:-len("|g1|feat")]) for k in S.files if k.startswith("fc_") and k.endswith("|g1|feat")
                 and (n != "DINOv2" or k.split("|")[0] in ("fc_v4b11_dino_head_s3072", "fc_v4b11_dino_all_s3072"))]:
            rr = {g: st(x(S, f"{m}|g{g}|feat")) for g in GAPS}
            J["feat"][f"{n}: {lab}"] = rr
            L.append(f"| {n}: {lab} | " + " | ".join(f"{rr[g]['mean']:.3f} [{rr[g]['lo']:.3f}, {rr[g]['hi']:.3f}]" for g in GAPS) + " |")
    L.append("")
    if a.bench:
        B = json.load(open(a.bench))
        P = B["params"]
        L += ["## Speed and size (batch 1; median of 50)", "",
              f"GPU {B.get('gpu', '?')} (bf16 autocast); CPU {B['cpu_model']} ({B['cpu_threads']} threads, fp32).", "",
              "| | LeWM | DINOv2 encoder + predictor |", "|---|---|---|",
              f"| parameters | {P['lewm_total'] / 1e6:.1f} M (encoder {P['lewm_encoder'] / 1e6:.1f} M, projector "
              f"{P['lewm_projector'] / 1e6:.2f} M, predictor {P['lewm_predictor'] / 1e6:.1f} M, action enc "
              f"{P['lewm_action_encoder'] / 1e6:.2f} M) | {(P['dino_encoder'] + P['dino_predictor_total']) / 1e6:.1f} M "
              f"(encoder {P['dino_encoder'] / 1e6:.1f} M, predictor incl. action enc {P['dino_predictor_total'] / 1e6:.1f} M) |",
              f"| numbers per frame | {B['numbers_per_frame']['lewm']} | {B['numbers_per_frame']['dino']} |"]
        for dev in ("cuda", "cpu"):
            if dev in B:
                r = B[dev]
                lab = "GPU" if dev == "cuda" else "CPU"
                L += [f"| {lab} encode one frame (ms) | {r['lewm_encode_ms']:.2f} | {r['dino_encode_ms']:.2f} |",
                      f"| {lab} predict one step (ms) | {r['lewm_predict_ms']:.2f} | {r['dino_predict_ms']:.2f} |",
                      f"| {lab} forecast step = encode + predict (ms) | {r['lewm_step_ms']:.2f} | {r['dino_step_ms']:.2f} |"]
        L.append("")
        J["bench"] = B
    if a.probe:
        Pj = json.load(open(a.probe))
        L += ["## Wrist probe on the features (train: " + ", ".join(Pj["train_people"]) + "; test P0001; stride 3; "
              "lambda by leave-one-person-out on train). The 5 no-GT people have no wrist labels, so the probe trains "
              "on the 6 GT people.", "", "| features | dim | left probe / mean (cm) | right probe / mean (cm) | gain vs mean |",
              "|---|---|---|---|---|"]
        for n, r in Pj["feats"].items():
            L.append(f"| {n} | {r['dim']} | {r['left']['test_probe_cm']:.1f} / {r['left']['test_mean_cm']:.1f} | "
                     f"{r['right']['test_probe_cm']:.1f} / {r['right']['test_mean_cm']:.1f} | "
                     f"L {r['left']['gain_pct']:+.0f}%, R {r['right']['gain_pct']:+.0f}% |")
        L.append("")
        J["probe"] = Pj
    open(f"{a.out_dir}/lewm_pilot_val.md", "w").write("\n".join(L))
    json.dump(J, open(f"{a.out_dir}/lewm_pilot_val.json", "w"), indent=1, default=float)
    figures(a, J, rows)
    print("\n".join(L))
    print("PILOT REPORT OK")


def figures(a, J, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("dec|all", "decoded whole frame"), ("dec_uncov|all", "newly visible area"), ("dec_hand|all", "hand area"),
              ("dec_bg|all", "background"), ("dec|slow", "slow turns"), ("dec|fast", "fast turns")]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
    col = {}
    pal = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (lab, n, m) in enumerate(rows):
        col[lab] = pal[i % len(pal)]
    for k, (key, title) in enumerate(panels):
        A = ax.flat[k]
        for lab, n, m in rows:
            if lab not in J["diff"].get(key, {}):
                continue
            rr = J["diff"][key][lab]
            y = [rr[g]["mean"] for g in GAPS]
            lo = [rr[g]["lo"] for g in GAPS]
            hi = [rr[g]["hi"] for g in GAPS]
            ls = "-" if "LeWM" in n or n != "DINOv2" else "--"
            ls = ":" if "Warp" in lab else ls
            A.plot(range(len(GAPS)), y, ls, marker="o", ms=3, color=col[lab], label=lab)
            A.fill_between(range(len(GAPS)), lo, hi, color=col[lab], alpha=0.12)
        A.axhline(0, color="k", lw=0.8)
        A.set_title(title)
        A.set_xticks(range(len(GAPS)), [str(m) for m in MS])
        A.grid(alpha=0.3)
        if k >= 3:
            A.set_xlabel("gap (ms)")
    ax.flat[0].legend(fontsize=7)
    fig.suptitle("v4b LeWM pilot (val P0001): difference vs repeat-last within each pipeline (< 0 = better), 95% CI. "
                 "Solid = LeWM pipelines, dashed = DINOv2, dotted = warps")
    fig.tight_layout()
    os.makedirs(a.fig_dir, exist_ok=True)
    fig.savefig(f"{a.fig_dir}/lewm_pilot_val.png", dpi=90)
    # feature error figure
    fig, A = plt.subplots(1, 1, figsize=(8, 5))
    for k, rr in J["feat"].items():
        A.plot(range(len(GAPS)), [rr[g]["mean"] for g in GAPS], marker="o", ms=3, label=k,
               ls="--" if k.startswith("DINOv2") else "-")
    A.set_xticks(range(len(GAPS)), [str(m) for m in MS])
    A.set_xlabel("gap (ms)")
    A.set_ylabel("feature error (own space)")
    A.set_title("Feature-space error in each model's own space (LeWM: its training objective)")
    A.grid(alpha=0.3)
    A.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{a.fig_dir}/lewm_pilot_feat_val.png", dpi=90)
    print("figures in", a.fig_dir)


# ---------------------------------------------------------------- seeds
def run_seeds(a):
    from boot import Boot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out_dir, exist_ok=True)
    D = np.load(a.dino)
    seeds = {}
    for spec in a.samples:
        n, p = spec.split("=", 1)
        S = np.load(p)
        assert (S["R"] == D["R"]).all(), n
        fk = [k[:-len("|g1|dec")] for k in S.files if k.startswith("fc_") and k.endswith("|g1|dec")]
        assert len(fk) == 1, fk
        seeds[n] = (S, fk[0])
    # POST HOC (2026-12-01): --person P keeps only that person's windows (same tables, bootstrap over that person's recordings)
    rec_all = D["rec"].astype(str)
    m = np.char.startswith(rec_all, a.person + "_") if a.person else np.ones(len(rec_all), bool)
    assert m.any(), a.person
    seeds = {n: ({k: S[k][m] for k in S.files if len(np.shape(S[k])) and np.shape(S[k])[0] == len(m)}, fk)
             for n, (S, fk) in seeds.items()}
    bt = Boot(rec_all[m]); rid = bt.rid(rec_all[m])
    fast = {g: D[f"fast|g{g}"].astype(bool)[m] for g in GAPS}
    nwin, nrec = int(m.sum()), len(set(rec_all[m].tolist()))
    REFS = [("repeat", "repeat-last"), ("tw_fill", "TimeWarp-fill"), ("dw", "DepthWarp-fill")]
    METS = [("dec", "all", "decoded whole frame"), ("dec_uncov", "all", "newly visible area"),
            ("dec_hand", "all", "hand area"), ("dec_bg", "all", "background"),
            ("dec", "slow", "slow turns (whole frame)"), ("dec", "fast", "fast turns (whole frame)")]
    who = "val P0001" if a.split == "val" else "TEST P0003 + P0010"
    if a.person:
        who = f"POST HOC, {a.split} {a.person} only"

    def diff(S, fk, ref, met, sub, g):
        d = S[f"{fk}|g{g}|{met}"].astype(np.float64) - S[f"{ref}|g{g}|{met}"].astype(np.float64)
        if sub == "slow":
            d = np.where(~fast[g], d, np.nan)
        elif sub == "fast":
            d = np.where(fast[g], d, np.nan)
        return d

    J = {"seeds": list(seeds), "split": a.split, "diff": {}}
    hdr = "| | " + " | ".join(f"{m} ms" for m in MS) + " |"
    sep = "|---" * (len(MS) + 1) + "|"
    f2 = lambda r: f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
    for met, sub, title in METS:
        for ref, rname in REFS:
            key = f"{met}|{sub}|{ref}"
            rr = {"pooled": {}, "per_seed": {n: {} for n in seeds}, "sd": {}}
            for g in GAPS:
                ds = np.stack([diff(S, fk, ref, met, sub, g) for S, fk in seeds.values()])
                rr["pooled"][g] = bt.stat(ds.mean(0), rid)
                for n, d in zip(seeds, ds):
                    rr["per_seed"][n][g] = float(np.nanmean(d))
                rr["sd"][g] = float(np.std([rr["per_seed"][n][g] for n in seeds], ddof=1)) if len(seeds) > 1 else float("nan")
            J["diff"][key] = rr
    L = [f"# LeWM head, {len(seeds)} seeds ({who})", "",
         f"Seeds: {', '.join(seeds)}. Windows {nwin}, recordings {nrec}. Every number: paired "
         "per-window difference forecast − reference INSIDE each seed's own pipeline (its encoder, its decoder; the warps "
         "re-encoded and decoded with the same seed's models). Pooled = per-window mean over seeds, mean [95% recording-"
         "bootstrap CI]. < 0 = LeWM head better. Decoded images scored with DINOv2-base (CLS + 2x2), as in v4b.", ""]
    k = "dec_uncov|all|dw"
    L += ["## KEY: LeWM head − DepthWarp-fill, newly visible area", "", hdr, sep,
          "| pooled | " + " | ".join(f2(J["diff"][k]["pooled"][g]) for g in GAPS) + " |"]
    for n in seeds:
        L.append(f"| {n} | " + " | ".join(f"{J['diff'][k]['per_seed'][n][g]:+.2f}" for g in GAPS) + " |")
    L += ["| SD over seeds | " + " | ".join(f"{J['diff'][k]['sd'][g]:.2f}" for g in GAPS) + " |", ""]
    for met, sub, title in METS:
        L += [f"## {title}", "", hdr, sep]
        for ref, rname in REFS:
            rr = J["diff"][f"{met}|{sub}|{ref}"]
            L.append(f"| vs {rname} (pooled) | " + " | ".join(f2(rr["pooled"][g]) for g in GAPS) + " |")
            L.append(f"| vs {rname}: seeds | " + " | ".join(
                "/".join(f"{rr['per_seed'][n][g]:+.1f}" for n in seeds) + f" (SD {rr['sd'][g]:.2f})" for g in GAPS) + " |")
        L.append("")
    # own feature space (training objective)
    L += ["## Feature error in each seed's OWN space (LeWM's TRAINING OBJECTIVE: favours its forecasts), pooled over seeds",
          "", hdr, sep]
    J["feat"] = {}
    for lab, m in [("repeat-last", None), ("TimeWarp-fill", "tw_fill"), ("DepthWarp-fill", "dw"), ("LeWM head", "fc")]:
        rr = {}
        for g in GAPS:
            v = np.stack([S[f"{(fk if m == 'fc' else (m or 'repeat'))}|g{g}|feat"].astype(np.float64)
                          for S, fk in seeds.values()]).mean(0)
            rr[g] = bt.stat(v, rid)
        J["feat"][lab] = rr
        L.append(f"| {lab} | " + " | ".join(f"{rr[g]['mean']:.3f} [{rr[g]['lo']:.3f}, {rr[g]['hi']:.3f}]" for g in GAPS) + " |")
    L.append("")
    tag = a.split + (f"_{a.person}" if a.person else "")
    open(f"{a.out_dir}/lewm_seeds_{tag}.md", "w").write("\n".join(L))
    json.dump(J, open(f"{a.out_dir}/lewm_seeds_{tag}.json", "w"), indent=1, default=float)
    # figure
    panels = [("dec|all|repeat", "whole frame vs repeat-last"), ("dec|all|tw_fill", "whole frame vs TimeWarp-fill"),
              ("dec|all|dw", "whole frame vs DepthWarp-fill"), ("dec_uncov|all|dw", "KEY: newly visible vs DepthWarp-fill"),
              ("dec_hand|all|dw", "hand area vs DepthWarp-fill"), ("dec_bg|all|dw", "background vs DepthWarp-fill"),
              ("dec|slow|dw", "slow turns vs DepthWarp-fill"), ("dec|fast|dw", "fast turns vs DepthWarp-fill")]
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True)
    x = range(len(GAPS))
    for A, (key, title) in zip(ax.flat, panels):
        rr = J["diff"][key]
        for n in seeds:
            A.plot(x, [rr["per_seed"][n][g] for g in GAPS], "-", lw=0.8, alpha=0.6, label=f"seed {n}")
        A.plot(x, [rr["pooled"][g]["mean"] for g in GAPS], "k-o", ms=4, lw=2, label="pooled")
        A.fill_between(x, [rr["pooled"][g]["lo"] for g in GAPS], [rr["pooled"][g]["hi"] for g in GAPS], color="k", alpha=0.15)
        A.axhline(0, color="r", lw=0.8)
        A.set_title(title, fontsize=10)
        A.set_xticks(list(x), [str(m) for m in MS])
        A.grid(alpha=0.3)
    for A in ax[1]:
        A.set_xlabel("gap (ms)")
    ax.flat[0].legend(fontsize=7)
    fig.suptitle(f"LeWM head, {len(seeds)} seeds ({who}): forecast − reference on the decoded metric, inside each seed's "
                 "pipeline (< 0 = LeWM better); pooled mean with 95% recording-bootstrap CI")
    fig.tight_layout()
    fd = a.fig_dir or a.out_dir
    os.makedirs(fd, exist_ok=True)
    fig.savefig(f"{fd}/lewm_seeds_{tag}.png", dpi=90)
    print("\n".join(L))
    print("SEEDS REPORT OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("bench")
    b.add_argument("lewm"); b.add_argument("dino"); b.add_argument("out")
    b.add_argument("--cpu-threads", type=int, default=8)
    p = sp.add_parser("probe")
    p.add_argument("lance_dir"); p.add_argument("out"); p.add_argument("--feat", nargs="+", required=True)
    r = sp.add_parser("report")
    r.add_argument("out_dir"); r.add_argument("--lewm", nargs="+", required=True); r.add_argument("--dino", required=True)
    r.add_argument("--bench", default=""); r.add_argument("--probe", default=""); r.add_argument("--fig-dir", default="")
    q = sp.add_parser("seeds")
    q.add_argument("out_dir"); q.add_argument("--samples", nargs="+", required=True); q.add_argument("--dino", required=True)
    q.add_argument("--split", default="val", choices=["val", "test"]); q.add_argument("--fig-dir", default="")
    q.add_argument("--person", default="", help="POST HOC: only this person's windows (e.g. P0003)")
    a = ap.parse_args()
    if a.cmd == "report" and not a.fig_dir:
        a.fig_dir = a.out_dir
    {"bench": run_bench, "probe": run_probe, "report": run_report, "seeds": run_seeds}[a.cmd](a)


if __name__ == "__main__":
    main()
