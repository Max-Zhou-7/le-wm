"""Experiment v4b evaluation on the v4 VAL person (P0001): per-window samples; v4b_report.py does CIs / tables.

Same windows as v4 (v4_eval.val_anchors, 3796 windows, gaps 100 .. 3200 ms). ONE feature space (frozen DINOv2-small
cls_grid) and ONE decoder for every method and the reference (default decoder_v4b11_dino, trained on 11 people).
Methods: repeat (last real frame r), tw / tw_fill (TimeWarp, v4_eval tw), dw (DepthWarp-fill, v4b.py depthwarp),
fc_<model> (forecasts: 6-person v4_dino_* and 11-person v4b11_dino_*; real 3-frame history + GT action2).
Images (warps) are encoded with DINOv2-small; forecasts are features already.

Per window x gap metrics (samples saved, nothing averaged here):
  dec          whole frame: L2 in DINOv2-base CLS+2x2-grid space between decode(method) and decode(target) (main)
  dec_<region> mean over the 16x16 DINOv2-base PATCH tokens of the region of ||tok(decode(method)) -
               tok(decode(target))||; a patch is in the region if >= 50% of its pixels are. NaN if no patch.
               regions: uncov = newly visible (target pixels DepthWarp could not cover, cov < .5), cov = covered,
                        hand = HOT3D 2D hand boxes of the target frame (v4b.py geom), bg = not hand.
               (all regions exclude the fixed black lens corners)
  feat         ||z_hat - z|| / zscale (own space; the predictors' TRAINING OBJECTIVE, favours forecasts)
  up           head-tilt probe error (deg) (v4 probe)
  rot          head-rotation readout error (deg): v4b rotprobe on [z_r, z_hat - z_r] vs the true rotation r -> r+3g
  pix, pix_<region>, pix_both  pixel MAE /255 vs the real target (repeat, tw, tw_fill, dw only);
               both = pixels covered by BOTH TimeWarp (non-black) and DepthWarp (for the DepthWarp-vs-TimeWarp check)
Window labels copied from geom.npz: theta, dc, move_heavy, fast, hand_frac, plus uncov_frac.

Usage (GPU): python hot3d_tools/v4b_eval.py <lance_dir> <tw_dir> <dw_dir> <geom.npz> <rotprobe.npz> <out.npz>
                 --probe <up probe> --decoder <decoder dir> --models <ckpt names...>
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gap_eval import FS, GAPS  # noqa: E402
from v4 import EVAL_PEOPLE, SPLIT  # noqa: E402
from v4_eval import (MEAN, STD, DecScorer, V4Forecaster, ang, dino_feats_model, frames, load_data, load_tw,  # noqa: E402
                     probe_up, raw_actions2, up_target, val_anchors)
from v4b import corner_mask, hand_masks, load_dw, load_feats_cat, rot_predict  # noqa: E402

REGIONS = ("uncov", "cov", "hand", "bg")


@torch.no_grad()
def embed_tok(sc, Z, batch=128):
    """decode features, DINOv2-base -> pooled CLS+2x2 grid [n,3840] (float32) and patch tokens [n,256,768] (fp16)."""
    pooled, toks = [], []
    dev = sc.dev
    for b in range(0, len(Z), batch):
        z = torch.from_numpy(np.asarray(Z[b:b + batch], np.float32)).to(dev)
        y = (sc.dec(z) * 255).round() / 255
        x = (y - MEAN.to(dev)) / STD.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
            h = sc.base(pixel_values=x).last_hidden_state.float()
        cls, p = h[:, 0], h[:, 1:]
        B, N, Dd = p.shape
        g = int(round(N ** 0.5))
        grid = p.reshape(B, 2, g // 2, 2, g // 2, Dd).mean((2, 4)).reshape(B, 4 * Dd)
        pooled.append(torch.cat([cls, grid], 1).cpu())
        toks.append(p.half().cpu())
    return torch.cat(pooled).numpy(), torch.cat(toks)


def patch_regions(mask):
    """pixel masks [n,224,224] bool -> patch masks [n,256] (>= 50% of the 14x14 pixels)."""
    m = torch.as_tensor(mask, dtype=torch.float32)[:, None]
    return (torch.nn.functional.avg_pool2d(m, 14)[:, 0].reshape(len(mask), -1) >= 0.5).numpy()


def region_mean(dist, pm):
    """dist [n,256], pm [n,256] bool -> [n] (NaN if no patch)."""
    c = pm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, (dist * pm).sum(1) / np.maximum(c, 1), np.nan).astype(np.float32)


def pix_region(img, tgt, mask):
    """img/tgt [n,224,224,3] uint8, mask [n,224,224] -> MAE/255 over the mask [n] (NaN if empty)."""
    e = np.abs(img.astype(np.int16) - tgt.astype(np.int16)).mean(-1)
    c = mask.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, (e * mask).sum((1, 2)) / np.maximum(c, 1) / 255, np.nan).astype(np.float32)


def lewm_feats_model(policy, dev="cuda"):
    """uint8 frames [n,224,224,3] -> LeWM encoder + projector embedding (same path as encode.py, bf16)."""
    from encode import load_model
    m = load_model(policy).to(dev).eval()

    @torch.no_grad()
    def f(imgs_u8, batch=256):
        out = []
        for b in range(0, len(imgs_u8), batch):
            x = torch.as_tensor(np.ascontiguousarray(imgs_u8[b:b + batch])).to(dev).permute(0, 3, 1, 2).float() / 255
            x = (x - MEAN.to(dev)) / STD.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                out.append(m.encode({"pixels": x[:, None]})["emb"][:, 0].float().cpu())
        return torch.cat(out).numpy()
    return f


def load_rid(dw_dir, R, D):
    recs = sorted(set(D["rec"][R].tolist()))
    parts = [np.load(f"{dw_dir}/dw_{r}.npz") for r in recs]
    if "rid" not in parts[0].files:
        return None
    Rc = np.concatenate([p["R"] for p in parts])
    pos = {r: i for i, r in enumerate(Rc)}
    return np.concatenate([p["rid"] for p in parts])[np.array([pos[r] for r in R])]


def main():
    ap = argparse.ArgumentParser()
    for k in ("lance_dir", "tw_dir", "dw_dir", "geom", "rotprobe", "out"):
        ap.add_argument(k)
    ap.add_argument("--probe", required=True, help="up probe npz ('' = skip the up / rotation metrics, e.g. LeWM)")
    ap.add_argument("--encoder", default="dinov2", help="feature space of feat-dir: 'dinov2' (DINOv2-small cls_grid) or "
                    "'lewm:<policy>' (LeWM encoder + projector, as encode.py); warps are re-encoded with it")
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--base", default="", help="warps-only rerun: copy every key not recomputed (forecasts) from this "
                    "samples file; with --models omitted only the warp methods are scored")
    ap.add_argument("--region-dw", default="", help="DepthWarp dir whose coverage defines the newly-visible / covered "
                    "regions (default: dw_dir). v2 keeps the v1 regions so forecast region scores stay valid")
    ap.add_argument("--feat-dir", default="/scratch/zhou.zilu/hot3d/emb/dinov2s_v4")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = load_data(a.lance_dir)
    R = val_anchors(D)
    Gm = dict(np.load(a.geom))
    assert (Gm["R"] == R).all()
    hands_all = hand_masks(Gm)
    if a.smoke:
        first = sorted(set(D["rec"][R].tolist()))[0]
        sel = np.flatnonzero(D["rec"][R] == first)[:a.smoke]
    else:
        sel = np.arange(len(R))
    R = R[sel]
    hands = hands_all[sel]
    del hands_all
    n, G = len(R), len(GAPS)
    print(f"{SPLIT} people {EVAL_PEOPLE}: {n} windows, {len(np.unique(D['rec'][R]))} recordings", flush=True)
    Z = load_feats_cat(a.feat_dir, D)
    tr = np.flatnonzero(D["train_mask"] & (np.arange(D["N"]) % 3 == 0))
    Ztr = Z(tr)
    zscale = float(np.linalg.norm(Ztr - Ztr.mean(0), axis=1).mean())
    del Ztr
    use_probes = bool(a.probe)
    P = dict(np.load(a.probe)) if use_probes else None
    PR = dict(np.load(a.rotprobe)) if use_probes and a.rotprobe else None
    Zr = Z(R)
    Zt = {g: Z(R + FS * g) for g in GAPS}
    S = dict(R=R, rec=D["rec"][R], zscale=zscale)
    for k in Gm:
        if "|g" in k and not k.startswith("rotvec"):
            S[k] = Gm[k][sel]
    # images: last, targets, warps
    last = frames(D, R)
    tgt = np.stack([frames(D, R + FS * g) for g in GAPS], 1)                 # [n,G,224,224,3]
    tw, twf, pix_tw = load_tw(a.tw_dir, R, D)
    dw, cov, _ = load_dw(a.dw_dir, R, D)
    if a.region_dw and os.path.abspath(a.region_dw) != os.path.abspath(a.dw_dir):
        cov_own = cov
        _, cov, _ = load_dw(a.region_dw, R, D)
        print(f"regions from {a.region_dw}; agreement with own coverage "
              f"{((cov_own >= 128) == (cov >= 128)).mean():.4f}", flush=True)
        del cov_own
    rid = load_rid(a.dw_dir, R, D)
    print(f"images loaded ({time.time() - t0:.0f}s)", flush=True)
    corner = corner_mask()
    imgs = {"repeat": None, "tw": tw, "tw_fill": twf, "dw": dw}
    if rid is not None:   # identity-warp control: the last frame through the DepthWarp pipeline with zero motion
        imgs["repeat_id"] = np.broadcast_to(rid[:, None], (len(rid), len(GAPS)) + rid.shape[1:])
    region_px, region_pm = {}, {}
    for j, g in enumerate(GAPS):
        valid = ~corner[None]
        unc = (cov[:, j] < 128) & valid
        rm = dict(uncov=unc, cov=(cov[:, j] >= 128) & valid, hand=hands[:, j] & valid, bg=~hands[:, j] & valid)
        region_px[g] = rm
        region_pm[g] = {k: patch_regions(v) for k, v in rm.items()}
        S[f"uncov_frac|g{g}"] = (unc.sum((1, 2)) / valid.sum()).astype(np.float32)
        both = rm["cov"] & (tw[:, j].max(-1) > 0)
        for m, I in imgs.items():
            im = last if I is None else I[:, j]
            S[f"{m}|g{g}|pix"] = (np.abs(im.astype(np.int16) - tgt[:, j].astype(np.int16)).mean((1, 2, 3)) / 255).astype(np.float32)
            for k, v in rm.items():
                S[f"{m}|g{g}|pix_{k}"] = pix_region(im, tgt[:, j], v)
            S[f"{m}|g{g}|pix_both"] = pix_region(im, tgt[:, j], both)
        assert np.allclose(S[f"tw|g{g}|pix"], pix_tw["tw"][:, j], atol=2e-3)       # same as v4_eval tw
    del tgt
    print(f"pixel metrics done ({time.time() - t0:.0f}s)", flush=True)
    feats_small = (dino_feats_model("facebook/dinov2-small", dev) if a.encoder == "dinov2"
                   else lewm_feats_model(a.encoder.split(":", 1)[1], dev))
    chk = feats_small(last[:64])
    rel = np.linalg.norm(chk - Zr[:64], axis=1) / np.linalg.norm(Zr[:64], axis=1)
    print(f"re-encode check: median rel diff {np.median(rel):.4f} (bf16)", flush=True)
    assert np.median(rel) < 0.05
    feat = {"repeat": np.repeat(Zr[:, None], G, 1)}
    for m in imgs:
        if m == "repeat":
            continue
        if m == "repeat_id":
            feat[m] = np.repeat(feats_small(rid)[:, None], G, 1)
        else:
            feat[m] = feats_small(imgs[m].reshape(-1, 224, 224, 3)).reshape(n, G, -1)
    del tw, twf, dw, imgs, last, rid
    print(f"warp features done ({time.time() - t0:.0f}s)", flush=True)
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
    up_gt = {g: up_target(D, R + FS * g) for g in GAPS}
    rot_gt = {g: Gm[f"rotvec|g{g}"][sel] for g in GAPS}
    dec_scale = []
    for j, g in enumerate(GAPS):
        bt, btok = embed_tok(sc, Zt[g])
        dec_scale.append(np.linalg.norm(bt - bt.mean(0), axis=1).mean())
        for m, Fm in feat.items():
            pm_, tok = embed_tok(sc, Fm[:, j])
            S[f"{m}|g{g}|dec"] = np.linalg.norm(pm_ - bt, axis=1).astype(np.float32)
            dist = np.concatenate([(tok[b:b + 512].float() - btok[b:b + 512].float()).norm(dim=-1).numpy()
                                   for b in range(0, n, 512)])
            for k in REGIONS:
                S[f"{m}|g{g}|dec_{k}"] = region_mean(dist, region_pm[g][k])
            S[f"{m}|g{g}|feat"] = (np.linalg.norm(Fm[:, j] - Zt[g], axis=1) / zscale).astype(np.float32)
            if P is not None:
                S[f"{m}|g{g}|up"] = ang(probe_up(P, Fm[:, j]), up_gt[g]).astype(np.float32)
            if PR is not None:
                S[f"{m}|g{g}|rot"] = np.linalg.norm(rot_predict(PR, g, Zr, Fm[:, j]) - rot_gt[g], axis=1).astype(np.float32)
        if P is not None:
            S[f"oracle|g{g}|up"] = ang(probe_up(P, Zt[g]), up_gt[g]).astype(np.float32)
        if PR is not None:
            S[f"oracle|g{g}|rot"] = np.linalg.norm(rot_predict(PR, g, Zr, Zt[g]) - rot_gt[g], axis=1).astype(np.float32)
            S[f"zero|g{g}|rot"] = np.linalg.norm(rot_gt[g], axis=1).astype(np.float32)
        print(f"scored gap {g} ({time.time() - t0:.0f}s)", flush=True)
    S["dec_scale"] = float(np.mean(dec_scale))
    if a.base:
        B0 = np.load(a.base)
        pos = {r: i for i, r in enumerate(B0["R"])}
        ix = np.array([pos[r] for r in S["R"]])
        nb = len(B0["R"])
        sub = lambda x: x[ix] if (x.ndim >= 1 and len(x) == nb) else x
        # Decoded scores carry bf16 noise (~0.4% per window; batch size / GPU type differ between runs). To keep every
        # paired difference exact, each copied decoded score is shifted by (repeat here - repeat in the base) for the same
        # window and key: copied methods keep the base run's Δ vs repeat; new methods are paired with this run's repeat.
        for g in GAPS:
            d = sub(B0[f"repeat|g{g}|dec"]) - S[f"repeat|g{g}|dec"]
            rel = np.median(np.abs(d) / np.maximum(np.abs(S[f"repeat|g{g}|dec"]), 1e-6))
            print(f"base check g{g}: repeat dec diff mean {d.mean():+.4f} |mean| {np.abs(d).mean():.4f} "
                  f"max {np.abs(d).max():.4f} median rel {rel:.4f}")
            assert rel < 0.02, "base run scored differently"
        kept = [k for k in B0.files if k not in S]
        nshift = 0
        for k in kept:
            S[k] = sub(B0[k])
            parts = k.split("|")
            if len(parts) == 3 and parts[2].startswith("dec") and f"repeat|{parts[1]}|{parts[2]}" in S:
                rk = f"repeat|{parts[1]}|{parts[2]}"
                S[k] = (S[k] - sub(B0[rk]) + S[rk]).astype(np.float32)
                nshift += 1
        print(f"shifted {nshift} copied decoded keys onto this run's repeat")
        print(f"copied {len(kept)} keys from {a.base} (forecasts not rerun)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **S)
    print(f"SAVED {a.out}: {n} windows, {len(feat)} methods ({time.time() - t0:.0f}s)")
    print("V4B EVAL OK")


if __name__ == "__main__":
    main()
