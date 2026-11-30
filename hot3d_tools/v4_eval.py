"""Experiment v4 evaluation on the v4 VAL person (P0001) -- per-window samples; v4_report.py does CIs / differences.

Windows: the v3 gap-eval rule (gap_eval.anchors): anchors every 15 raw rows, history 1 s at 10 fps, gaps
k = 1, 2, 4, 8, 16, 32 steps (100 .. 3200 ms), 50 ms rule on the whole span, head pose valid on every 10 fps step.

A "group" = one feature space with its own image encoder, decoder and head-tilt probe:
  DINOv2 track: ONE group (frozen DINOv2-small CLS+2x2 grid, decoder_v4_dino, probe on the 6 train people),
                forecasts of every variant x seed in it.
  LeWM track:   one group PER RUN (that run's encoder, decoder and probe), one forecast in it.
Methods per group and gap:
  repeat    last real frame r (feature z_r; image = frame r)
  tw        TimeWarp: fisheye at r warped into the view of the target with the TRUE head rotation (black where
            the old fisheye never saw), encoded with the group's encoder
  tw_fill   same, uncovered pixels = last real frame
  fc_<run>  forecast: real 3-frame history (r-6, r-3, r), ground-truth action2 for the whole gap (variant mask)
  oracle    the real target feature (only for the probe floor)
Metrics per window (samples saved, nothing averaged here):
  dec   L2 distance in DINOv2-BASE CLS+2x2-grid space (3840-d) between decode(method feature) and
        decode(target feature) [target feature = encoder(real target frame)]; same decoder for every method and
        the reference inside the group. Main metric. Compare only WITHIN a group (paired vs repeat).
  feat  ||z_hat - z_target|| / zscale in the group's own space (zscale = mean ||z - mean z|| over v4-train frames).
        This is the predictor's TRAINING OBJECTIVE (favours the forecasts): secondary, always flag it.
  up    head-tilt probe error (deg): angle between probe(z_hat) and the true world-up direction in the target
        camera (world +Z up); oracle = probe(real target feature).
  pix   pixel MAE /255 vs the real target frame (repeat, tw, tw_fill only).

Usage (GPU):
  python hot3d_tools/v4_eval.py probe <feat_dir> <lance_dir> <out.npz>                 (DINOv2 probe; CPU ok)
  python hot3d_tools/v4_eval.py tw <lance_dir> <fisheye_dir> <tw_dir> --index <i>     (CPU, one val recording)
  python hot3d_tools/v4_eval.py dino <lance_dir> <tw_dir> <out.npz> --probe .. --decoder .. --models v4_dino_all_s3072 ...
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from actions import pose7_to_Rt  # noqa: E402
from actions_v2 import DIM  # noqa: E402
from gap_eval import FS, GAPS, HIST, anchors  # noqa: E402
from v4 import EVAL_PEOPLE, EVAL_TABLES, SPLIT, ActionTransformV2, VAL_PERSON, episodes, load_cat, person_of, split_masks  # noqa: E402

K = max(GAPS)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


# ---------------------------------------------------------------- data
def load_data(lance_dir):
    import lance
    cols = ["episode_idx", "step_idx", "t_sec", "recording", "T_world_device", "T_device_camera", "head_valid",
            "action2"]
    C = load_cat(lance_dir, cols, EVAL_TABLES)
    N = len(C["t_sec"])
    Rwd, twd = pose7_to_Rt(C["T_world_device"].astype(np.float64))
    Rdc, tdc = pose7_to_Rt(C["T_device_camera"].astype(np.float64))
    D = dict(N=N, table=C["table"], table_row=C["table_row"],
             ep=C["table"] * 10_000 + C["episode_idx"].reshape(-1), step=C["step_idx"].reshape(-1),
             t=C["t_sec"].astype(np.float64).reshape(-1), rec=C["recording"].reshape(-1),
             Rwc=Rwd @ Rdc, twc=twd + np.einsum("nij,nj->ni", Rwd, tdc),
             hv=C["head_valid"].reshape(-1) > 0.5, action2=C["action2"].astype(np.float32))
    D["ds"] = [lance.dataset(f"{lance_dir}/hot3d_{s}_fov110.lance") for s in EVAL_TABLES]
    D["tables"] = EVAL_TABLES
    D["train_mask"], D["val_mask"] = split_masks(D["rec"])
    return D


def val_anchors(D):
    """gap_eval.anchors on the VAL person's recordings only (cat rows)."""
    sub = np.flatnonzero(D["val_mask"])
    Dv = dict(ep=D["ep"][sub], t=D["t"][sub], hv=D["hv"][sub])
    r_local = anchors(Dv, 15)
    R = sub[r_local]
    # sub is contiguous inside each recording, so the span rows of an anchor stay inside its recording
    assert (D["ep"][R - HIST * FS] == D["ep"][R]).all() and (D["ep"][R + (K + 1) * FS] == D["ep"][R]).all()
    return R


def frames(D, rows):
    from torchvision.io import decode_jpeg
    out = [None] * len(rows)
    rows = np.asarray(rows)
    for k in range(len(D["ds"])):
        sel = np.flatnonzero(D["table"][rows] == k)
        if len(sel):
            blobs = D["ds"][k].take(D["table_row"][rows[sel]].tolist(), columns=["pixels"])["pixels"].to_pylist()
            for i, b in zip(sel, blobs):
                out[i] = decode_jpeg(torch.frombuffer(bytearray(b), dtype=torch.uint8)).permute(1, 2, 0).numpy()
    return np.stack(out)


def up_target(D, rows):
    RcT = np.swapaxes(D["Rwc"][rows], -1, -2)
    return np.einsum("nij,j->ni", RcT, np.array([0.0, 0.0, 1.0]))


def ang(P, Y):
    P = P / np.linalg.norm(P, axis=-1, keepdims=True).clip(1e-9)
    Y = Y / np.linalg.norm(Y, axis=-1, keepdims=True).clip(1e-9)
    return np.degrees(np.arccos(np.clip((P * Y).sum(-1), -1, 1)))


# ---------------------------------------------------------------- head-tilt probe (v4 split)
def fit_probe(Z, D, stride=3):
    """ridge probe world-up-in-camera on v4-train frames (stride 3), lambda by angle error on the val person
    (stride 3). Returns dict(mu, sd, W, lam, val_err, mean_baseline)."""
    rows_tr = np.flatnonzero(D["train_mask"] & D["hv"] & (np.arange(D["N"]) % stride == 0))
    rows_va = np.flatnonzero(D["val_mask"] & D["hv"] & (np.arange(D["N"]) % stride == 0))
    Xtr = np.asarray(Z[rows_tr], np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    x = lambda X: np.concatenate([(np.asarray(X, np.float64) - mu) / sd, np.ones((len(X), 1))], 1)
    Xtr, Xva = x(Xtr), x(Z[rows_va])
    Ytr, Yva = up_target(D, rows_tr), up_target(D, rows_va)
    A0, B = Xtr.T @ Xtr, Xtr.T @ Ytr
    best = None
    for lam in LAMBDAS:
        W = np.linalg.solve(A0 + lam * len(Xtr) * np.eye(len(A0)), B)
        e = ang(Xva @ W, Yva).mean()
        print(f"probe lambda {lam:g}: val {e:.2f} deg", flush=True)
        if best is None or e < best[0]:
            best = (e, lam, W)
    e0 = ang(np.broadcast_to(Ytr.mean(0), Yva.shape), Yva).mean()
    return dict(mu=mu, sd=sd, W=best[2], lam=best[1], val_err=best[0], mean_baseline=e0,
                n_train=len(rows_tr), n_val=len(rows_va))


def probe_up(P, Z):
    X = np.concatenate([(np.asarray(Z, np.float64) - P["mu"]) / P["sd"], np.ones((len(Z), 1))], 1)
    return X @ P["W"]


# ---------------------------------------------------------------- models
def dino_feats_model(name="facebook/dinov2-small", dev="cuda"):
    from dino_encode import feats, load_dino
    m = load_dino(name).to(dev).eval()

    @torch.no_grad()
    def f(imgs_u8, batch=128):
        out = []
        for b in range(0, len(imgs_u8), batch):
            x = torch.as_tensor(imgs_u8[b:b + batch]).to(dev).permute(0, 3, 1, 2).float() / 255
            x = (x - MEAN.to(dev)) / STD.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                out.append(feats(m, x).float().cpu())
        return torch.cat(out).numpy()
    return f


class V4Forecaster:
    def __init__(self, ckpt_dir, dev="cuda"):
        from encode import load_model
        v = json.load(open(f"{ckpt_dir}/v4.json"))
        self.variant = v["variant"]
        self.tf = ActionTransformV2(np.array(v["action_mean"]), np.array(v["action_std"]), v["variant"])
        self.model = load_model("feat:" + ckpt_dir if os.path.exists(f"{ckpt_dir}/featwm.pt") else ckpt_dir).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def rollout(self, z_hist, acts, batch=256):
        """z_hist [n,3,D] raw features, acts raw action2 [n, 2+K, 3*66] -> forecasts at GAPS [n, len(GAPS), D]."""
        out = []
        for b in range(0, len(z_hist), batch):
            z = torch.from_numpy(np.asarray(z_hist[b:b + batch], np.float32)).to(self.dev)
            a = torch.from_numpy(np.asarray(acts[b:b + batch], np.float32))
            n, S, A = a.shape
            a = self.tf(a.reshape(n * S * FS, DIM)).reshape(n, S, A).to(self.dev)
            ae = self.model.action_encoder(a)
            preds = []
            for k in range(K):
                p = self.model.predict(z[:, -3:], ae[:, k:k + 3])[:, -1:]
                z = torch.cat([z, p], 1)
                preds.append(p)
            P = torch.cat(preds, 1).float().cpu().numpy()                     # [B, K, D]
            out.append(P[:, [g - 1 for g in GAPS]])
        return np.concatenate(out)


def raw_actions2(D, R):
    steps = np.arange(-2, K)
    rows = R[:, None, None] + FS * steps[None, :, None] + np.arange(FS)[None, None, :]
    return D["action2"][rows].reshape(len(R), len(steps), FS * DIM)


# ---------------------------------------------------------------- TimeWarp images (+ pixel errors)
def timewarp(D, R, fisheye_dir, fov=110):
    """returns tw, tw_fill uint8 [n, G, 224, 224, 3] (memory: ~n*G*150 KB each) and pix dict."""
    from fisheye import FisheyeRecording
    from timewarp import Warper
    W = Warper(fov=fov)
    n, G = len(R), len(GAPS)
    tw = np.zeros((n, G, 224, 224, 3), np.uint8); twf = np.zeros_like(tw)
    pix = {m: np.zeros((n, G), np.float32) for m in ("repeat", "tw", "tw_fill")}
    cache, t0 = {}, time.time()
    for i, r in enumerate(R):
        rec = str(D["rec"][r])
        if rec not in cache:
            cache.clear(); cache[rec] = FisheyeRecording(f"{fisheye_dir}/{rec}.npz")
        f = cache[rec]
        s = int(D["step"][r])
        assert abs(f.ts[s] / 1e9 - f.ts[0] / 1e9 - D["t"][r]) < 1e-3, "fisheye/lance timestamps differ"
        img = f.image(s)
        fr = frames(D, [r] + [r + FS * g for g in GAPS]).astype(np.float32)
        last, refs = fr[0].astype(np.uint8), fr[1:]
        args = (f.d["proj_params"][s], int(f.d["full_size"]))
        kw = dict(valid_radius=f.d["valid_radius"][s], max_angle=float(f.d["max_solid_angle"][s]))
        for j, g in enumerate(GAPS):
            Rsd = D["Rwc"][r].T @ D["Rwc"][r + FS * g]
            tw[i, j] = W(img, *args, Rsd, **kw)
            twf[i, j] = W(img, *args, Rsd, fill=last, **kw)
            pix["repeat"][i, j] = np.abs(fr[0] - refs[j]).mean() / 255
            pix["tw"][i, j] = np.abs(tw[i, j].astype(np.float32) - refs[j]).mean() / 255
            pix["tw_fill"][i, j] = np.abs(twf[i, j].astype(np.float32) - refs[j]).mean() / 255
        if i % 200 == 0:
            print(f"timewarp {i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return tw, twf, pix


# ---------------------------------------------------------------- decoded comparison
class DecScorer:
    """decode features with the group's decoder, embed the decoded images with DINOv2-base (CLS + 2x2 grid)."""

    def __init__(self, decoder_dir, dev="cuda"):
        os.environ["DECODER_CKPT"] = os.path.dirname(decoder_dir)
        from decoder import load_decoder
        from dino_encode import feats, load_dino
        self.dec = load_decoder(os.path.basename(decoder_dir).replace("decoder_", "", 1), dev)
        self.base = load_dino("facebook/dinov2-base").to(dev).eval()
        self.feats, self.dev = feats, dev

    @torch.no_grad()
    def embed(self, Z, batch=256):
        dev = self.dev
        out = []
        for b in range(0, len(Z), batch):
            z = torch.from_numpy(np.asarray(Z[b:b + batch], np.float32)).to(self.dev)
            y = (self.dec(z) * 255).round() / 255                    # decoded image as stored uint8 levels
            x = (y - MEAN.to(self.dev)) / STD.to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                out.append(self.feats(self.base, x).float().cpu())
        return torch.cat(out).numpy()


# ---------------------------------------------------------------- main: DINOv2 track
def run_dino(a):
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = load_data(a.lance_dir)
    R = val_anchors(D)
    if a.smoke:      # smoke test: first N windows of the first (sorted) val recording
        first = sorted(set(D["rec"][R].tolist()))[0]
        R = R[D["rec"][R] == first][:a.smoke]
    print(f"{SPLIT} people {EVAL_PEOPLE}: {len(R)} windows, {len(np.unique(D['rec'][R]))} recordings", flush=True)
    Fs = [np.load(f"{a.feat_dir}/emb_{s}.npy", mmap_mode="r") for s in ("train", "val")]
    def Z(rows):
        rows = np.asarray(rows)
        out = np.zeros((len(rows), Fs[0].shape[1]), np.float32)
        for k in (0, 1):
            sel = np.flatnonzero(D["table"][rows] == k)
            if len(sel):
                tr_ = D["table_row"][rows[sel]]
                o = np.argsort(tr_)
                out[sel[o]] = Fs[k][tr_[o]]
        return out
    # zscale on v4-train frames (stride 3)
    tr = np.flatnonzero(D["train_mask"] & (np.arange(D["N"]) % 3 == 0))
    Ztr = Z(tr)
    zscale = float(np.linalg.norm(Ztr - Ztr.mean(0), axis=1).mean())
    del Ztr
    P = dict(np.load(a.probe))
    tg = {g: R + FS * g for g in GAPS}
    Zr = Z(R)
    Zt = {g: Z(tg[g]) for g in GAPS}
    S = dict(R=R, rec=D["rec"][R], zscale=zscale)
    up_gt = {g: up_target(D, tg[g]) for g in GAPS}
    feats_small = dino_feats_model("facebook/dinov2-small", dev)
    # sanity: re-encoding real frames reproduces the stored features
    chk = feats_small(frames(D, R[:64]))
    rel = np.linalg.norm(chk - Zr[:64], axis=1) / np.linalg.norm(Zr[:64], axis=1)
    print(f"re-encode check: median rel diff {np.median(rel):.4f} (bf16)", flush=True)
    assert np.median(rel) < 0.05
    # method features [n, G, D]
    feat = {"repeat": np.repeat(Zr[:, None], len(GAPS), 1)}
    tw, twf, pix = load_tw(a.tw_dir, R, D)
    for m, imgs in (("tw", tw), ("tw_fill", twf)):
        feat[m] = feats_small(imgs.reshape(-1, 224, 224, 3)).reshape(len(R), len(GAPS), -1)
    del tw, twf
    print(f"timewarp features done ({time.time() - t0:.0f}s)", flush=True)
    hist = np.stack([Z(R - 2 * FS), Z(R - FS), Zr], 1)
    acts = raw_actions2(D, R)
    for name in a.models:
        ck = name if os.path.isabs(name) else f"{os.environ['STABLEWM_HOME']}/checkpoints/{name}"
        fc = V4Forecaster(ck, dev)
        feat["fc_" + os.path.basename(name)] = fc.rollout(hist, acts)
        print(f"forecast {name} ({fc.variant}) done ({time.time() - t0:.0f}s)", flush=True)
        del fc
        torch.cuda.empty_cache()
    sc = DecScorer(a.decoder, dev)
    bt = {g: sc.embed(Zt[g]) for g in GAPS}                         # decoded target -> DINOv2-base
    for m, Fm in feat.items():
        for j, g in enumerate(GAPS):
            S[f"{m}|g{g}|dec"] = np.linalg.norm(sc.embed(Fm[:, j]) - bt[g], axis=1).astype(np.float32)
            S[f"{m}|g{g}|feat"] = (np.linalg.norm(Fm[:, j] - Zt[g], axis=1) / zscale).astype(np.float32)
            S[f"{m}|g{g}|up"] = ang(probe_up(P, Fm[:, j]), up_gt[g]).astype(np.float32)
            if m in pix:
                S[f"{m}|g{g}|pix"] = pix[m][:, j]
        print(f"scored {m} ({time.time() - t0:.0f}s)", flush=True)
    for g in GAPS:
        S[f"oracle|g{g}|up"] = ang(probe_up(P, Zt[g]), up_gt[g]).astype(np.float32)
    S["dec_scale"] = float(np.mean([np.linalg.norm(bt[g] - bt[g].mean(0), axis=1).mean() for g in GAPS]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **S)
    print(f"SAVED {a.out}: {len(R)} windows, {len(feat)} methods ({time.time() - t0:.0f}s)")
    print("V4 EVAL OK")


def run_tw(a):
    """CPU: TimeWarp images + pixel errors for the val windows of ONE recording -> <out_dir>/tw_<rec>.npz"""
    D = load_data(a.lance_dir)
    R = val_anchors(D)
    recs = sorted(set(D["rec"][R].tolist()))
    if a.rec == "" and a.index >= len(recs):
        print(f"TW: index {a.index} >= {len(recs)} recordings with windows; nothing to do")
        return
    rec = recs[a.index] if a.rec == "" else a.rec
    Rr = R[D["rec"][R] == rec]
    tw, twf, pix = timewarp(D, Rr, a.fisheye_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez(f"{a.out_dir}/tw_{rec}.tmp.npz", R=Rr, tw=tw, tw_fill=twf, **{f"pix_{k}": v for k, v in pix.items()})
    os.replace(f"{a.out_dir}/tw_{rec}.tmp.npz", f"{a.out_dir}/tw_{rec}.npz")
    print(f"TW OK {rec}: {len(Rr)} windows")


def load_tw(tw_dir, R, D):
    recs = sorted(set(D["rec"][R].tolist()))
    parts = [np.load(f"{tw_dir}/tw_{r}.npz") for r in recs]
    Rc = np.concatenate([p["R"] for p in parts])
    pos = {r: i for i, r in enumerate(Rc)}
    idx = np.array([pos[r] for r in R])
    cat = lambda k: np.concatenate([p[k] for p in parts])[idx]
    return cat("tw"), cat("tw_fill"), {m: cat(f"pix_{m}") for m in ("repeat", "tw", "tw_fill")}


def run_probe(a):
    D = load_data(a.lance_dir)
    Fs = [np.load(f"{a.feat_dir}/emb_{s}.npy", mmap_mode="r") for s in ("train", "val")]
    Zall = np.concatenate([np.asarray(F, np.float32) for F in Fs])
    assert len(Zall) == D["N"]
    P = fit_probe(Zall, D)
    np.savez(a.out, **P)
    rep = {k: (float(v) if np.ndim(v) == 0 else None) for k, v in P.items() if np.ndim(v) == 0}
    json.dump(rep, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print("PROBE", json.dumps(rep))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("probe")
    p.add_argument("feat_dir"); p.add_argument("lance_dir"); p.add_argument("out")
    t = sp.add_parser("tw")
    t.add_argument("lance_dir"); t.add_argument("fisheye_dir"); t.add_argument("out_dir")
    t.add_argument("--index", type=int, default=0, help="recording index (sorted val recordings)")
    t.add_argument("--rec", default="")
    d = sp.add_parser("dino")
    d.add_argument("lance_dir"); d.add_argument("tw_dir"); d.add_argument("out")
    d.add_argument("--models", nargs="+", required=True)
    d.add_argument("--feat-dir", default="/scratch/zhou.zilu/hot3d/emb/dinov2s_all")
    d.add_argument("--probe", required=True)
    d.add_argument("--decoder", required=True, help="folder decoder_<name> with decoder.pt")
    d.add_argument("--smoke", type=int, default=0, help="smoke test: N windows of one recording")
    a = ap.parse_args()
    {"probe": run_probe, "dino": run_dino, "tw": run_tw}[a.cmd](a)


if __name__ == "__main__":
    main()
