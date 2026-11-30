"""Experiment v4b (val = P0001 only): window geometry + breakdown labels, hand masks, head-rotation readout probe,
and the DepthWarp baseline.

  geom <lance_dir> <fisheye_dir> <aria_dir> <out_dir>     (CPU)
      Per window and gap (val windows = v4_eval.val_anchors; train windows = the same rule on the 6 v4-train people):
        theta  head rotation between r and r+3g (deg); dc = camera-centre movement (cm);
        ratio  = dc / max(theta, 0.1)  (cm per deg)
      Thresholds = MEDIANS over the TRAIN windows, per gap (never val):
        move_heavy = ratio > thr_ratio (else rotation-heavy); fast = theta > thr_theta (else slow).
      Hand mask of every val target frame r+3g (224 px, stored pinhole view): union of the HOT3D 2D hand boxes
      (box2d_hands.csv, stream 214-1, raw 1408 fisheye pixels, matched by exact timestamp) mapped into the pinhole
      view: a pinhole pixel is "hand" if its ray projects (Fisheye624, that frame's online calib) inside a box.
      -> geom.npz (labels, thresholds, packed masks), geom.json (thresholds, shares).
  rotprobe <feat_dir> <lance_dir> <out.npz>                (CPU)
      Head-rotation readout: ridge, one per gap, on real frame pairs (t, t+3g) of the 6 TRAIN people (train windows,
      every 6 raw rows). Input [z_t, z_{t+3g} - z_t] (DINOv2-small cls_grid, standardized), target = rotation
      vector of R_c(t)^T R_c(t+3g) in camera(t) axes (deg). Lambda by leave-one-person-out over the 6 train people
      (never val). Applied to forecasts / warps as [z_r, z_hat - z_r]; error = ||rotvec_hat - rotvec|| (deg).
  depthwarp <lance_dir> <out_dir> [--smoke N]              (GPU)
      DepthWarp: full 6-DoF reprojection of the last real frame r (stored 224 pinhole, f = 78.42, c = 111.5) into
      the view of r+3g with the TRUE head rotation AND movement, using metric depth of frame r from
      Depth Anything V2 metric-indoor small (HF transformers, depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf;
      input 518x518, output treated as z-depth in metres). Forward splatting: every 224 px is split into 4x4
      sub-points (colour = that pixel, depth bilinear), moved into the target camera, z-buffered (nearest point
      wins) on a 448 grid, then box-averaged to 224 with coverage cov in [0,1];
      dw_fill = warped + (1 - cov) * last frame (the TimeWarp-fill rule). Target corners outside the 1 rad lens
      limit stay black like the stored frames. Zero motion reproduces the frame exactly (checked, saved).
      -> <out_dir>/dw_<rec>.npz (R, dw_fill uint8 [n,G,224,224,3], cov uint8 0..255 [n,G,224,224],
         depth float16 [n,224,224]) + depthwarp_info.json (model, speed, identity check).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gap_eval import FS, GAPS, HIST, anchors  # noqa: E402
from v4 import person_of  # noqa: E402
from v4_eval import frames, load_data, val_anchors  # noqa: E402

F224 = 112 / math.tan(math.radians(55))      # stored pinhole: 110 deg FOV, 224 px
C224 = 111.5
MAX_ANGLE = 1.0                              # projectaria max_solid_angle (rad): black corners of the stored frames
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
K = max(GAPS)


def train_anchors(D, every=15):
    sub = np.flatnonzero(D["train_mask"])
    r = anchors(dict(ep=D["ep"][sub], t=D["t"][sub], hv=D["hv"][sub]), every)
    R = sub[r]
    assert (D["ep"][R - HIST * FS] == D["ep"][R]).all() and (D["ep"][R + (K + 1) * FS] == D["ep"][R]).all()
    return R


def rotvec(Rm):
    """[...,3,3] -> rotation vectors [...,3] (rad)."""
    w = 0.5 * np.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1]], -1)
    c = np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    s = np.linalg.norm(w, axis=-1)
    f = np.where(s > 1e-9, th / np.maximum(s, 1e-12), 1.0)
    return w * f[..., None]


def motion(D, R, g):
    """theta (deg), dc (cm), rel rotvec in camera(r) axes (deg) for windows R at gap g."""
    t = R + FS * g
    Rrel = np.swapaxes(D["Rwc"][R], -1, -2) @ D["Rwc"][t]
    rv = np.degrees(rotvec(Rrel))
    return np.linalg.norm(rv, axis=-1), 100 * np.linalg.norm(D["twc"][t] - D["twc"][R], axis=-1), rv


def corner_mask(size=224):
    """True where the stored pinhole frame is black (ray > MAX_ANGLE off-axis)."""
    u = np.arange(size)
    f, c = size / 2 / math.tan(math.radians(55)), (size - 1) / 2
    x, y = np.meshgrid((u - c) / f, (u - c) / f)
    return 1 / np.sqrt(1 + x * x + y * y) < math.cos(MAX_ANGLE)


# ---------------------------------------------------------------- geom
def run_geom(a):
    import csv
    from fisheye import FisheyeRecording
    from timewarp import fisheye624_project, pinhole_rays
    D = load_data(a.lance_dir)
    Rv, Rt = val_anchors(D), train_anchors(D)
    print(f"windows: val {len(Rv)}, train {len(Rt)} ({len(set(person_of(D['rec'][Rt])))} people)", flush=True)
    out, info = dict(R=Rv, rec=D["rec"][Rv]), dict(thresholds={}, val_shares={}, train_n=len(Rt))
    for g in GAPS:
        th_t, dc_t, _ = motion(D, Rt, g)
        th_v, dc_v, rv = motion(D, Rv, g)
        thr_ratio = float(np.median(dc_t / np.maximum(th_t, 0.1)))
        thr_theta = float(np.median(th_t))
        mh = dc_v / np.maximum(th_v, 0.1) > thr_ratio
        fast = th_v > thr_theta
        out.update({f"theta|g{g}": th_v, f"dc|g{g}": dc_v, f"rotvec|g{g}": rv, f"move_heavy|g{g}": mh, f"fast|g{g}": fast})
        info["thresholds"][f"g{g}"] = dict(ratio_cm_per_deg=thr_ratio, theta_deg=thr_theta,
                                           train_median_dc_cm=float(np.median(dc_t)))
        info["val_shares"][f"g{g}"] = dict(move_heavy=float(mh.mean()), fast=float(fast.mean()),
                                           median_theta=float(np.median(th_v)), median_dc=float(np.median(dc_v)))
        print(f"g{g}: train medians theta {thr_theta:.2f} deg, dc {np.median(dc_t):.2f} cm, ratio {thr_ratio:.3f} cm/deg;"
              f" val move_heavy {mh.mean():.2f} fast {fast.mean():.2f}", flush=True)
    # hand masks of the val targets
    rays = pinhole_rays(110, 224)
    corner = corner_mask()
    masks = np.zeros((len(Rv), len(GAPS), 224, 224), bool)
    matched, total = 0, 0
    t0 = time.time()
    for rec in sorted(set(D["rec"][Rv].tolist())):
        fe = FisheyeRecording(f"{a.fisheye_dir}/{rec}.npz")
        boxes = {}
        with open(f"{a.aria_dir}/{rec}/box2d_hands.csv") as fh:
            for row in csv.DictReader(fh):
                if row["stream_id"] != "214-1":
                    continue
                v = [row[k] for k in ("x_min[pixel]", "x_max[pixel]", "y_min[pixel]", "y_max[pixel]")]
                if any(x.strip() == "" for x in v):          # hand not visible in this frame: empty box
                    continue
                b = [float(x) for x in v]
                if all(np.isfinite(b)):
                    boxes.setdefault(int(row["timestamp[ns]"]), []).append(b)
        ts_set = set(boxes)
        hit = sum(int(t) in ts_set for t in fe.ts)
        print(f"{rec}: {len(boxes)} box timestamps; {hit}/{len(fe.ts)} frames have a hand box", flush=True)
        for i in np.flatnonzero(D["rec"][Rv] == rec):
            for j, g in enumerate(GAPS):
                t = Rv[i] + FS * g
                s = int(D["step"][t])
                assert abs(fe.ts[s] / 1e9 - fe.ts[0] / 1e9 - D["t"][t]) < 1e-3
                total += 1
                bl = boxes.get(int(fe.ts[s]))
                if not bl:
                    continue
                matched += 1
                uv, ok = fisheye624_project(rays, fe.d["proj_params"][s].astype(np.float64))
                m = np.zeros((224, 224), bool)
                for x0, x1, y0, y1 in bl:
                    m |= (uv[..., 0] >= x0) & (uv[..., 0] <= x1) & (uv[..., 1] >= y0) & (uv[..., 1] <= y1)
                masks[i, j] = m & ok & ~corner
    if a.ref_json:      # test: thresholds are the frozen train medians (same train windows -> must be identical)
        ref = json.load(open(a.ref_json))["thresholds"]
        for g in GAPS:
            for k, v in info["thresholds"][f"g{g}"].items():
                assert abs(v - ref[f"g{g}"][k]) < 1e-9, f"threshold {k} g{g} differs from frozen: {v} vs {ref[f'g{g}'][k]}"
        print("thresholds identical to", a.ref_json, flush=True)
    info["hand_box_frames"] = dict(with_box=matched, total=total)
    hand_frac = masks.mean((2, 3))
    for j, g in enumerate(GAPS):
        out[f"hand_frac|g{g}"] = hand_frac[:, j].astype(np.float32)
    info["hand_area_share_mean"] = float(hand_frac.mean())
    print(f"hand masks: {matched}/{total} targets have a box; mean hand area {hand_frac.mean():.3f} ({time.time() - t0:.0f}s)")
    out["hand_mask_bits"] = np.packbits(masks, axis=-1)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez_compressed(f"{a.out_dir}/geom.npz", **out)
    json.dump(info, open(f"{a.out_dir}/geom.json", "w"), indent=1)
    print("GEOM OK")


def hand_masks(G):
    return np.unpackbits(G["hand_mask_bits"], axis=-1)[..., :224].astype(bool)


# ---------------------------------------------------------------- rotation readout probe
ROT_LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def load_feats_cat(feat_dir, D):
    tabs = D.get("tables", ("train", "val"))
    Fs = [np.load(f"{feat_dir}/emb_{s}.npy", mmap_mode="r") for s in tabs]
    for s_, F_ in zip(tabs, Fs):
        assert len(F_) == int((D["table"] == tabs.index(s_)).sum()), f"emb_{s_} rows != table rows"

    def Z(rows):
        rows = np.asarray(rows)
        out = np.zeros((len(rows), Fs[0].shape[1]), np.float32)
        for k in range(len(Fs)):
            sel = np.flatnonzero(D["table"][rows] == k)
            if len(sel):
                tr_ = D["table_row"][rows[sel]]
                o = np.argsort(tr_)
                out[sel[o]] = Fs[k][tr_[o]]
        return out
    return Z


def rot_x(z0, z1):
    return np.concatenate([z0, z1 - z0], 1)


def run_rotprobe(a):
    import torch
    torch.set_num_threads(os.cpu_count() or 8)
    D = load_data(a.lance_dir)
    Z = load_feats_cat(a.feat_dir, D)
    Rt = train_anchors(D, every=6)
    Rv = val_anchors(D)
    pers = person_of(D["rec"][Rt])
    P = sorted(set(pers))
    print(f"rot probe: {len(Rt)} train pairs per gap, people {P}; val (info only) {len(Rv)}", flush=True)
    Z0, Zv0 = Z(Rt), Z(Rv)
    out, info = {}, {}
    for g in GAPS:
        X = rot_x(Z0, Z(Rt + FS * g)).astype(np.float64)
        Y = motion(D, Rt, g)[2]
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xs = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
        Xt = torch.from_numpy(Xs); Yt = torch.from_numpy(Y)
        grams = {p: (Xt[pers == p].T @ Xt[pers == p], Xt[pers == p].T @ Yt[pers == p]) for p in P}
        A_all = sum(v[0] for v in grams.values()); B_all = sum(v[1] for v in grams.values())
        n = len(Xs)
        eye = torch.eye(A_all.shape[0], dtype=torch.float64)
        errs = {}
        for lam in ROT_LAMBDAS:
            e = []
            for p in P:
                A, B = A_all - grams[p][0], B_all - grams[p][1]
                W = torch.linalg.solve(A + lam * n * eye, B)
                m = pers == p
                e.append(np.linalg.norm((Xt[m] @ W).numpy() - Y[m], axis=1))
            errs[lam] = float(np.concatenate(e).mean())
        lam = min(errs, key=errs.get)
        W = torch.linalg.solve(A_all + lam * n * eye, B_all).numpy()
        Xv = rot_x(Zv0, Z(Rv + FS * g)).astype(np.float64)
        Yv = motion(D, Rv, g)[2]
        ev = np.linalg.norm(np.concatenate([(Xv - mu) / sd, np.ones((len(Xv), 1))], 1) @ W - Yv, axis=1).mean()
        e0 = float(np.linalg.norm(Y - Y.mean(0), axis=1).mean())
        out.update({f"mu|g{g}": mu, f"sd|g{g}": sd, f"W|g{g}": W})
        info[f"g{g}"] = dict(lam=lam, lopo_err=errs[lam], lopo_by_lam=errs, train_mean_baseline=e0,
                             val_real_pairs_err=float(ev), val_mean_baseline=float(np.linalg.norm(Yv - Y.mean(0), axis=1).mean()),
                             train_median_theta=float(np.median(np.linalg.norm(Y, axis=1))))
        print(f"g{g}: lambda {lam:g}  LOPO {errs[lam]:.2f} deg (mean baseline {e0:.2f}); val real pairs {ev:.2f} deg "
              f"(info only)", flush=True)
    np.savez(a.out, **out)
    json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print("ROTPROBE OK")


def rot_predict(Pz, g, z0, z1):
    X = rot_x(np.asarray(z0, np.float64), np.asarray(z1, np.float64))
    X = np.concatenate([(X - Pz[f"mu|g{g}"]) / Pz[f"sd|g{g}"], np.ones((len(X), 1))], 1)
    return X @ Pz[f"W|g{g}"]


# ---------------------------------------------------------------- DepthWarp
class DepthWarper:
    def __init__(self, dev="cuda", sub=4, render=448):
        import torch
        from transformers import AutoModelForDepthEstimation
        self.torch, self.dev, self.sub, self.render = torch, dev, sub, render
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(dev).eval()
        S = 224 * sub
        u = (torch.arange(S, device=dev, dtype=torch.float64) + 0.5) / sub - 0.5      # sub-points in 224 px coords
        yy, xx = torch.meshgrid(u, u, indexing="ij")
        self.ray = torch.stack([(xx - C224) / F224, (yy - C224) / F224, torch.ones_like(xx)], -1).reshape(-1, 3)
        self.src_ok = (1 / self.ray.norm(dim=-1)) >= math.cos(MAX_ANGLE)
        # target render grid corners (same rule)
        v = (torch.arange(render, device=dev, dtype=torch.float64) + 0.5) * 224 / render - 0.5
        ty, tx = torch.meshgrid(v, v, indexing="ij")
        self.tgt_ok = (1 / torch.sqrt(1 + ((tx - C224) / F224) ** 2 + ((ty - C224) / F224) ** 2) >= math.cos(MAX_ANGLE)).reshape(-1)
        self.tray = torch.stack([(tx - C224) / F224, (ty - C224) / F224, torch.ones_like(tx)], -1).reshape(-1, 3)  # unit-z

    def depth(self, imgs_u8, batch=32):
        """[n,224,224,3] uint8 -> metric depth [n,224*sub,224*sub] (torch float32, on dev) and [n,224,224] float16."""
        torch = self.torch
        F = torch.nn.functional
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        outs = []
        for b in range(0, len(imgs_u8), batch):
            x = torch.as_tensor(imgs_u8[b:b + batch]).to(self.dev).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(518, 518), mode="bicubic", align_corners=False).clamp(0, 1)
            with torch.no_grad():
                d = self.model(pixel_values=(x - mean) / std).predicted_depth          # [B,518,518] metres
            outs.append(d.float())
        return torch.cat(outs)

    def warp(self, last_u8, dep518, Rts, tts):
        """last [B,224,224,3] uint8 (torch, dev), dep518 [B,518,518], Rts [B,3,3], tts [B,3] (target <- source,
        metres). Returns dw_fill uint8 [B,224,224,3], cov float [B,224,224]."""
        torch = self.torch
        F = torch.nn.functional
        B, S, Rr = len(last_u8), 224 * self.sub, self.render
        d = F.interpolate(dep518[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0].reshape(B, -1).double()
        col = last_u8.float().repeat_interleave(self.sub, 1).repeat_interleave(self.sub, 2).reshape(B, -1, 3)
        P = self.ray[None] * d[..., None]                                             # [B,N,3] source camera
        Pt = torch.einsum("bij,bnj->bni", Rts.double(), P) + tts.double()[:, None]
        Zt = Pt[..., 2]
        u = F224 * Pt[..., 0] / Zt.clamp_min(1e-6) + C224
        v = F224 * Pt[..., 1] / Zt.clamp_min(1e-6) + C224
        ju = torch.floor((u + 0.5) * Rr / 224).long(); jv = torch.floor((v + 0.5) * Rr / 224).long()
        ok = self.src_ok[None] & (d > 0) & (Zt > 0.05) & (ju >= 0) & (ju < Rr) & (jv >= 0) & (jv < Rr)
        bi = torch.arange(B, device=self.dev)[:, None].expand_as(ju)
        idx = (bi * Rr * Rr + jv * Rr + ju)[ok]
        z = Zt[ok].float(); c = col[ok]
        zmin = torch.full((B * Rr * Rr,), float("inf"), device=self.dev).scatter_reduce(0, idx, z, "amin")
        win = z <= zmin[idx] * (1 + 1e-6)
        acc = torch.zeros(B * Rr * Rr, 3, device=self.dev).index_add_(0, idx[win], c[win])
        cnt = torch.zeros(B * Rr * Rr, device=self.dev).index_add_(0, idx[win], torch.ones_like(z[win]))
        covered = (cnt > 0) & self.tgt_ok.repeat(B)
        img = torch.where(covered[:, None], acc / cnt.clamp_min(1)[:, None], torch.zeros_like(acc))
        img = img.reshape(B, Rr, Rr, 3).permute(0, 3, 1, 2)
        cov = covered.float().reshape(B, 1, Rr, Rr)
        k = Rr // 224
        w = F.avg_pool2d(img, k)                                                      # uncovered sub-pixels = 0
        cv = F.avg_pool2d(cov, k)
        out = w + (1 - cv) * last_u8.permute(0, 3, 1, 2).float()
        return (out + 0.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1), cv[:, 0]

    def warp_fish(self, last_u8, dep518, Rts, tts, fish_u8, prm, full_size, max_angle):
        """DepthWarp v2: same depth + forward splat as warp() (gives the target depth of every covered 448 cell, z-buffer
        nearest), then BACKWARD sampling like TimeWarp: target cell ray x target depth -> source camera -> Fisheye624
        projection (that frame's online calib) -> bilinear in the 512 fisheye of frame r. Covered = splat hit & target
        inside the lens limit & source point inside the lens limit. Box to 224 and fill exactly like TimeWarp-fill.
        fish_u8 [B,512,512,3] uint8, prm [B,15] (full-res calib), max_angle [B]. Returns out uint8, cov [B,224,224]."""
        torch = self.torch
        F = torch.nn.functional
        B, S, Rr = len(last_u8), 224 * self.sub, self.render
        d = F.interpolate(dep518[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0].reshape(B, -1).double()
        P = self.ray[None] * d[..., None]
        Pt = torch.einsum("bij,bnj->bni", Rts.double(), P) + tts.double()[:, None]
        Zt = Pt[..., 2]
        u = F224 * Pt[..., 0] / Zt.clamp_min(1e-6) + C224
        v = F224 * Pt[..., 1] / Zt.clamp_min(1e-6) + C224
        ju = torch.floor((u + 0.5) * Rr / 224).long(); jv = torch.floor((v + 0.5) * Rr / 224).long()
        ok = self.src_ok[None] & (d > 0) & (Zt > 0.05) & (ju >= 0) & (ju < Rr) & (jv >= 0) & (jv < Rr)
        bi = torch.arange(B, device=self.dev)[:, None].expand_as(ju)
        idx = (bi * Rr * Rr + jv * Rr + ju)[ok]
        zmin = torch.full((B * Rr * Rr,), float("inf"), device=self.dev, dtype=torch.float64).scatter_reduce(
            0, idx, Zt[ok], "amin").reshape(B, Rr * Rr)
        hit = torch.isfinite(zmin) & self.tgt_ok[None]
        Ptc = self.tray[None] * torch.where(hit, zmin, torch.ones_like(zmin))[..., None]   # target camera [B,M,3]
        Ps = torch.einsum("bji,bnj->bni", Rts.double(), Ptc - tts.double()[:, None])       # source = Rts^T (Pt - tts)
        uv, okp = fisheye624_project_t(Ps, prm.double())
        src_in = Ps[..., 2] / Ps.norm(dim=-1) >= torch.cos(max_angle.double())[:, None]
        covered = hit & okp & src_in
        s = fish_u8.shape[1] / full_size
        uv = (uv + 0.5) * s - 0.5
        Hf = fish_u8.shape[1]
        grid = ((uv + 0.5) / Hf * 2 - 1).float().reshape(B, Rr, Rr, 2)
        img = F.grid_sample(fish_u8.permute(0, 3, 1, 2).float(), grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
        cov = covered.float().reshape(B, 1, Rr, Rr)
        k = Rr // 224
        w = F.avg_pool2d(img * cov, k)
        cv = F.avg_pool2d(cov, k)
        out = w + (1 - cv) * last_u8.permute(0, 3, 1, 2).float()
        return (out + 0.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1), cv[:, 0]


def fisheye624_project_t(P, params):
    """torch port of timewarp.fisheye624_project. P [B,M,3], params [B,15] -> uv [B,M,2], ok [B,M]."""
    import torch
    f, cx, cy = params[:, 0:1], params[:, 1:2], params[:, 2:3]
    k = params[:, 3:9]
    p0, p1 = params[:, 9:10], params[:, 10:11]
    s = params[:, 11:15]
    z = P[..., 2]
    ok = z > 1e-9
    zs = torch.where(ok, z, torch.ones_like(z))
    a, b = P[..., 0] / zs, P[..., 1] / zs
    r = torch.sqrt(a * a + b * b)
    th = torch.atan(r)
    th2 = th * th
    poly = torch.ones_like(th); thp = torch.ones_like(th)
    for i in range(6):
        thp = thp * th2
        poly = poly + k[:, i:i + 1] * thp
    thd = th * poly
    big = r > 1e-12
    scale = torch.where(big, thd / torch.where(big, r, torch.ones_like(r)), torch.ones_like(r))
    x, y = a * scale, b * scale
    rr = x * x + y * y
    t = 2 * (x * p0 + y * p1)
    xd = x * (t + 1) + rr * p0
    yd = y * (t + 1) + rr * p1
    xd = xd + s[:, 0:1] * rr + s[:, 1:2] * rr * rr
    yd = yd + s[:, 2:3] * rr + s[:, 3:4] * rr * rr
    return torch.stack([f * xd + cx, f * yd + cy], -1), ok


def run_depthwarp_fish(a):
    """DepthWarp v2 (fisheye colour) + the identity-warp control (repeat_id = last frame through the same pipeline
    with zero motion = fisheye -> pinhole resampling only). -> <out_dir>/dw_<rec>.npz (R, dw_fill, cov, rid)."""
    import torch
    from fisheye import FisheyeRecording
    from timewarp import Warper, fisheye624_project
    dev = "cuda"
    D = load_data(a.lance_dir)
    R = val_anchors(D)
    if a.smoke:
        R = R[:a.smoke]
    G = len(GAPS)
    W = DepthWarper(dev)
    info = dict(version="v2: colour sampled from the 512 fisheye (bilinear, like TimeWarp); depth + splat as v1",
                depth_model=DEPTH_MODEL, depth_input="224 stored frame -> bicubic 518x518, ImageNet norm (as v1)",
                depth_assumed="z-depth (metres)", sub_points=W.sub, render=W.render, gpu=torch.cuda.get_device_name(0))
    os.makedirs(a.out_dir, exist_ok=True)
    TW = Warper(fov=110)
    checks = dict(proj_max_px=0.0, id_vs_tw_mean=[], id_vs_tw_max=[], id_vs_stored_mean=[], cov_agree_v1=[])
    t0 = time.time(); tw_ms = []
    for rec in sorted(set(D["rec"][R].tolist())):
        Rr = R[D["rec"][R] == rec]
        n = len(Rr)
        f = FisheyeRecording(f"{a.fisheye_dir}/{rec}.npz")
        full = int(f.d["full_size"])
        v1 = np.load(f"{a.v1_dir}/dw_{rec}.npz") if a.v1_dir else None
        v1cov = None
        if v1 is not None:
            pos1 = {r: i for i, r in enumerate(v1["R"])}
            v1cov = v1["cov"][np.array([pos1[r] for r in Rr])]
        dwf = np.zeros((n, G, 224, 224, 3), np.uint8); cov = np.zeros((n, G, 224, 224), np.uint8)
        rid = np.zeros((n, 224, 224, 3), np.uint8)
        for b in range(0, n, 16):
            rr = Rr[b:b + 16]
            st = D["step"][rr].astype(int)
            for r_, s_ in zip(rr, st):
                assert abs(f.ts[s_] / 1e9 - f.ts[0] / 1e9 - D["t"][r_]) < 1e-3, "fisheye/lance timestamps differ"
            img = frames(D, rr)
            fish = torch.as_tensor(np.stack([f.image(s_) for s_ in st])).to(dev)
            prm = torch.as_tensor(f.d["proj_params"][st].astype(np.float64), device=dev)
            mxa = torch.as_tensor(f.d["max_solid_angle"][st].astype(np.float64), device=dev)
            if b == 0:   # torch projection == numpy projection
                Pq = torch.randn(1, 500, 3, device=dev, dtype=torch.float64); Pq[..., 2] = Pq[..., 2].abs() + 0.3
                uvt, _ = fisheye624_project_t(Pq, prm[:1])
                uvn, _ = fisheye624_project(Pq[0].cpu().numpy(), f.d["proj_params"][st[0]].astype(np.float64))
                checks["proj_max_px"] = max(checks["proj_max_px"], float(np.abs(uvt[0].cpu().numpy() - uvn).max()))
            last = torch.as_tensor(img).to(dev)
            dep = W.depth(img)
            B = len(rr)
            I = torch.eye(3, device=dev, dtype=torch.float64).expand(B, 3, 3); z0 = torch.zeros(B, 3, device=dev)
            o, _ = W.warp_fish(last, dep, I, z0, fish, prm, full, mxa)
            rid[b:b + B] = o.cpu().numpy()
            for j, g in enumerate(GAPS):
                t = rr + FS * g
                Rs, Rt_ = D["Rwc"][rr], D["Rwc"][t]
                Rts = np.swapaxes(Rt_, -1, -2) @ Rs
                tts = np.einsum("nji,nj->ni", Rt_, D["twc"][rr] - D["twc"][t])
                torch.cuda.synchronize(); tw0 = time.time()
                o, c = W.warp_fish(last, dep, torch.as_tensor(Rts, device=dev), torch.as_tensor(tts, device=dev),
                                   fish, prm, full, mxa)
                torch.cuda.synchronize(); tw_ms.append(1000 * (time.time() - tw0) / B)
                dwf[b:b + B, j] = o.cpu().numpy()
                cov[b:b + B, j] = (c * 255 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
            if b == 0:   # identity control vs TimeWarp with R = I (same fisheye sampling), and vs the stored frame
                for i in range(min(4, B)):
                    s_ = st[i]
                    twi = TW(fish[i].cpu().numpy(), f.d["proj_params"][s_], full, np.eye(3),
                             valid_radius=f.d["valid_radius"][s_], max_angle=float(f.d["max_solid_angle"][s_]), fill=img[i])
                    dd = np.abs(rid[b + i].astype(float) - twi.astype(float))
                    checks["id_vs_tw_mean"].append(float(dd.mean())); checks["id_vs_tw_max"].append(float(dd.max()))
                    checks["id_vs_stored_mean"].append(float(np.abs(rid[b + i].astype(float) - img[i].astype(float)).mean()))
        if v1 is not None:
            checks["cov_agree_v1"].append(float(((cov >= 128) == (v1cov >= 128)).mean()))
        np.savez(f"{a.out_dir}/dw_{rec}.tmp.npz", R=Rr, dw_fill=dwf, cov=cov, rid=rid)
        os.replace(f"{a.out_dir}/dw_{rec}.tmp.npz", f"{a.out_dir}/dw_{rec}.npz")
        print(f"{rec}: {n} windows, mean cov g8 {cov[:, 3].mean() / 255:.3f} ({time.time() - t0:.0f}s)", flush=True)
    info["warp_ms_per_image"] = float(np.median(tw_ms))
    info["proj_torch_vs_numpy_max_px"] = checks["proj_max_px"]
    info["identity_vs_timewarp_identity_mean_abs"] = float(np.mean(checks["id_vs_tw_mean"]))
    info["identity_vs_timewarp_identity_max_abs"] = float(np.max(checks["id_vs_tw_max"]))
    info["identity_vs_stored_frame_mean_abs"] = float(np.mean(checks["id_vs_stored_mean"]))
    if checks["cov_agree_v1"]:
        info["cov_agreement_with_v1"] = float(np.mean(checks["cov_agree_v1"]))
    if a.v1_dir and os.path.exists(f"{a.v1_dir}/depthwarp_info.json"):
        info["depth_fps"] = json.load(open(f"{a.v1_dir}/depthwarp_info.json"))["depth_fps"]
    info["total_s"] = time.time() - t0
    info["windows"] = len(R)
    print(json.dumps(info), flush=True)
    assert info["proj_torch_vs_numpy_max_px"] < 1e-6
    assert info["identity_vs_timewarp_identity_mean_abs"] < 0.5
    json.dump(info, open(f"{a.out_dir}/depthwarp_info.json", "w"), indent=1)
    print("DEPTHWARP FISH OK")


def run_depthwarp(a):
    import torch
    dev = "cuda"
    D = load_data(a.lance_dir)
    R = val_anchors(D)
    if a.smoke:
        R = R[:a.smoke]
    G = len(GAPS)
    W = DepthWarper(dev)
    info = dict(depth_model=DEPTH_MODEL, depth_input="224 stored frame -> bicubic 518x518, ImageNet norm",
                depth_assumed="z-depth (metres)", sub_points=W.sub, render=W.render, gpu=torch.cuda.get_device_name(0))
    # speed: depth model alone
    x = frames(D, R[:64])
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(3):
        W.depth(x)
    torch.cuda.synchronize()
    info["depth_fps"] = 3 * len(x) / (time.time() - t0)
    # identity check: zero motion must give back the same frame
    last = torch.as_tensor(x).to(dev)
    dep = W.depth(x)
    I = torch.eye(3, device=dev).expand(len(x), 3, 3); z0 = torch.zeros(len(x), 3, device=dev)
    torch.cuda.synchronize(); t0 = time.time()
    dwi, cvi = W.warp(last, dep, I, z0)
    torch.cuda.synchronize()
    info["warp_ms_per_image"] = 1000 * (time.time() - t0) / len(x)
    corner = torch.as_tensor(corner_mask(), device=dev)
    info["identity_max_abs_err"] = float((dwi.float() - last.float()).abs().max())
    info["identity_cov_outside_corners_mean"] = float(cvi[:, ~corner].mean())   # < 1 only on the corner rim
    print(json.dumps(info), flush=True)
    assert info["identity_max_abs_err"] <= 1.0 and info["identity_cov_outside_corners_mean"] > 0.99
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    for rec in sorted(set(D["rec"][R].tolist())):
        Rr = R[D["rec"][R] == rec]
        n = len(Rr)
        dwf = np.zeros((n, G, 224, 224, 3), np.uint8); cov = np.zeros((n, G, 224, 224), np.uint8)
        depth = np.zeros((n, 224, 224), np.float16)
        for b in range(0, n, 16):
            rr = Rr[b:b + 16]
            img = frames(D, rr)
            last = torch.as_tensor(img).to(dev)
            dep = W.depth(img)
            depth[b:b + len(rr)] = torch.nn.functional.interpolate(dep[:, None], size=(224, 224), mode="area")[:, 0].cpu().numpy()
            for j, g in enumerate(GAPS):
                t = rr + FS * g
                Rs, Rt_ = D["Rwc"][rr], D["Rwc"][t]
                Rts = np.swapaxes(Rt_, -1, -2) @ Rs
                tts = np.einsum("nji,nj->ni", Rt_, D["twc"][rr] - D["twc"][t])
                o, c = W.warp(last, dep, torch.as_tensor(Rts, device=dev), torch.as_tensor(tts, device=dev))
                dwf[b:b + len(rr), j] = o.cpu().numpy()
                cov[b:b + len(rr), j] = (c * 255 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
        np.savez(f"{a.out_dir}/dw_{rec}.tmp.npz", R=Rr, dw_fill=dwf, cov=cov, depth=depth)
        os.replace(f"{a.out_dir}/dw_{rec}.tmp.npz", f"{a.out_dir}/dw_{rec}.npz")
        print(f"{rec}: {n} windows, median depth {np.median(depth[depth > 0]):.2f} m, mean cov g8 "
              f"{cov[:, 3].mean() / 255:.3f} ({time.time() - t0:.0f}s)", flush=True)
    info["total_s"] = time.time() - t0
    info["windows"] = len(R)
    json.dump(info, open(f"{a.out_dir}/depthwarp_info.json", "w"), indent=1)
    print("DEPTHWARP OK")


def load_dw(dw_dir, R, D):
    recs = sorted(set(D["rec"][R].tolist()))
    parts = [np.load(f"{dw_dir}/dw_{r}.npz") for r in recs]
    Rc = np.concatenate([p["R"] for p in parts])
    pos = {r: i for i, r in enumerate(Rc)}
    idx = np.array([pos[r] for r in R])
    cat = lambda k: np.concatenate([p[k] for p in parts])[idx]
    dep = cat("depth") if "depth" in parts[0].files else None   # v2 (fisheye) files store no depth
    return cat("dw_fill"), cat("cov"), dep


def run_fig(a):
    """check figure: val target frames with the hand mask (red) and, if dw_dir is given, DepthWarp-fill + the newly
    visible area (cyan) at 800 ms. Rotated 90 deg cw for display only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = load_data(a.lance_dir)
    Gm = dict(np.load(a.geom))
    R = Gm["R"]
    H = hand_masks(Gm)
    j = GAPS.index(8)
    pick = np.linspace(0, len(R) - 1, 8).astype(int)
    has_dw = bool(a.dw_dir)
    if has_dw:
        dwf, cov, dep = load_dw(a.dw_dir, R[pick], D)
    rows = 4 if has_dw else 1
    fig, axs = plt.subplots(rows, len(pick), figsize=(2.2 * len(pick), 2.3 * rows), squeeze=False)
    rot = lambda x: np.rot90(x, -1)
    last = frames(D, R[pick]); tgt = frames(D, R[pick] + FS * 8)
    for c, i in enumerate(pick):
        im = tgt[c].astype(float) / 255
        ov = im.copy(); ov[H[i, j]] = 0.5 * ov[H[i, j]] + 0.5 * np.array([1, 0, 0])
        axs[0, c].imshow(rot(ov)); axs[0, c].set_title(f"target 800 ms\nhand {H[i, j].mean():.3f}", fontsize=7)
        if has_dw:
            axs[1, c].imshow(rot(last[c])); axs[1, c].set_title("last real", fontsize=7)
            d = dwf[c, j].astype(float) / 255
            unc = (cov[c, j] < 128) & ~corner_mask()
            d2 = d.copy(); d2[unc] = 0.5 * d2[unc] + 0.5 * np.array([0, 1, 1])
            axs[2, c].imshow(rot(d2)); axs[2, c].set_title(f"DepthWarp-fill\nnew {unc.mean():.2f}", fontsize=7)
            axs[3, c].imshow(rot(dep[c].astype(float)), cmap="magma"); axs[3, c].set_title(
                f"depth (m) med {np.median(dep[c]):.2f}", fontsize=7)
    for ax in axs.flat:
        ax.axis("off")
    fig.suptitle("v4b check (val P0001, 800 ms): red = hand boxes mapped to the pinhole view; cyan = newly visible "
                 "(DepthWarp could not cover); rotated 90 deg cw for display", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("FIG OK", a.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("geom")
    p.add_argument("lance_dir"); p.add_argument("fisheye_dir"); p.add_argument("aria_dir"); p.add_argument("out_dir")
    p.add_argument("--ref-json", default="", help="frozen geom.json: thresholds must match exactly (test run)")
    p = sp.add_parser("rotprobe")
    p.add_argument("feat_dir"); p.add_argument("lance_dir"); p.add_argument("out")
    p = sp.add_parser("depthwarp")
    p.add_argument("lance_dir"); p.add_argument("out_dir"); p.add_argument("--smoke", type=int, default=0)
    p = sp.add_parser("depthwarp_fish")
    p.add_argument("lance_dir"); p.add_argument("fisheye_dir"); p.add_argument("out_dir")
    p.add_argument("--v1-dir", default=""); p.add_argument("--smoke", type=int, default=0)
    p = sp.add_parser("fig")
    p.add_argument("lance_dir"); p.add_argument("geom"); p.add_argument("out"); p.add_argument("--dw-dir", default="")
    a = ap.parse_args()
    {"geom": run_geom, "rotprobe": run_rotprobe, "depthwarp": run_depthwarp, "depthwarp_fish": run_depthwarp_fish, "fig": run_fig}[a.cmd](a)


if __name__ == "__main__":
    main()
