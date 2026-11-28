"""Demo video (test split, frozen models, no tuning): 1 real frame then 7 dropped (800 ms gaps) at 10 fps.

  python hot3d_tools/demo.py <lance_dir> <fisheye_dir> <out_dir> [--seconds 15] [--gif-seconds 5]

Clips (chosen by rule from the frozen test samples, gap 800 ms = g8):
  for segment in (head_only, interaction): among test windows with that segment label at g8, the window whose
  DINOv2 head+hands forecast wrist error (mean of the valid hands, gap_eval_test_k32_samples.npz) is closest to
  the segment median. The clip starts 5 cycles (4 s) before that window's anchor (shifted by whole cycles if the
  recording or the 50 ms rule needs it), so the anchor is a real frame.
Simulated capture: real frames every 8th 10 fps step, continuously (2 warm-up cycles before the clip start).
  repeat-last   : last real frame; wrist = probe(z_real) (as B0_repeat).
  TimeWarp-fill : ORIGINAL fisheye of the last real frame warped into the current view with the true head
                  rotation; uncovered pixels = unwarped last frame (as B2_timewarp_fill).
  forecast      : DINOv2 head+hands predictor (dino_best_head_hands), rollout from the last real frame, GT head +
                  ORACLE hand motion as actions; wrist = probe(forecast). History (3 steps) = the last real frame
                  and the two steps before it, which in this pattern are the model's own earlier forecasts (in
                  gap_eval all history frames are real). Warm-up history is real.
  damped Kalman : constant-velocity filter on GT wrists (world), observed only at real frames in the last 1 s
                  (10 steps, as gap_eval), (q, r, phi) = the frozen val choice for g8, extrapolated j steps.
  true          : GT wrists (green). All markers are projected with the pinhole K of the stored frames.
  decoded forecast panel (3rd): the shown DINOv2 latent (real frame at real steps, the head+hands forecast at
                  dropped steps) through the DINOv2 frame decoder (decoder.py, train split only). Visualization only.
Frames are rotated 90 deg clockwise for display only.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gap_eval import FS, Probes, kalman_extrap, kalman_filter, load_split, to_cam  # noqa: E402

V3 = os.path.expanduser("~/hot3d_results/v3")
FEAT = "/scratch/zhou.zilu/hot3d/emb/dinov2s_all"
POLICY, VARIANT = "feat:dino_best_head_hands", "head_hands"
CYC = 8                     # 1 real + 7 dropped
PANEL = 400
COL = dict(true=(40, 200, 40), repeat=(230, 40, 40), forecast=(40, 110, 255), kalman=(255, 210, 0))  # RGB
NAMES = dict(true="true (GT)", repeat="repeat-last (probe on last real frame)",
             forecast="DINOv2 head+hands forecast (probe)", kalman="damped Kalman (GT wrists at real frames)")


def pick_windows():
    s = np.load(f"{V3}/dino_best_head_hands/gap_eval_test_k32_samples.npz")
    g = np.load(f"{V3}/segments_test.npz")
    assert (g["R"] == s["R"]).all()
    with np.errstate(all="ignore"):
        e = np.nanmean(s["methods|M_lewm_head_hands|g8|wrist"], 1)
    out = {}
    for name, lab in [("head_only", 2), ("interaction", 1)]:
        m = (g["lab_g8"] == lab) & np.isfinite(e)
        med = np.median(e[m])
        i = np.flatnonzero(m)[np.argmin(np.abs(e[m] - med))]
        out[name] = dict(i=int(i), R=int(s["R"][i]), rec=str(s["rec"][i]), err=float(e[i]), median=float(med),
                         n=int(m.sum()))
    return out


def clip_start(D, r, n_steps):
    """First real row s0 = r - 24c; needs warm-up (2 cycles + 2 steps) before and n_steps after inside the
    recording, no raw step > 50 ms, head valid at every 10 fps step."""
    ep = D["ep"][r]
    idx = np.flatnonzero(D["ep"] == ep)
    lo, hi = idx[0], idx[-1]
    for c in [5, 4, 6, 3, 7, 2, 8, 1, 9, 0] + list(range(10, 19)):
        s0 = r - FS * CYC * c
        a, b = s0 - FS * (2 * CYC + 2), s0 + FS * n_steps
        if a < lo or b > hi:
            continue
        if np.diff(D["t"][a:b + 1]).max() > 0.05 or not D["hv"][a:b + 1:FS].all():
            continue
        return s0, c
    raise RuntimeError("no valid clip start")


def simulate(D, Z, P, Fc, kp, s0, n_steps):
    """Returns per-step dict arrays for display steps 0..n_steps-1 (rows s0 + 3i)."""
    W = 2 * CYC
    steps = np.arange(-W, n_steps)
    rows = s0 + FS * steps
    real = (steps % CYC) == 0
    zcur = {}                       # step -> latent shown (real z or forecast)
    wr = {k: np.full((len(steps), 2, 3), np.nan) for k in ["repeat", "forecast", "kalman"]}
    last_real = np.zeros(len(steps), np.int64)
    j_since = np.zeros(len(steps), np.int64)
    q, rr, phi = kp
    for k, st in enumerate(steps):
        row = rows[k]
        if real[k]:
            zcur[st] = Z[row]
            # forecast for the next 7 steps from history [st-2, st-1, st]
            hz = np.stack([zcur.get(st - 2, Z[row - 2 * FS]), zcur.get(st - 1, Z[row - FS]), Z[row]])[None]
            from lewm_forecast import raw_actions
            zf = Fc.rollout(hz, raw_actions(D, np.array([row]), CYC - 1), CYC - 1)[0]
            for j in range(1, CYC):
                zcur[st + j] = zf[j - 1]
            # Kalman: GT obs at real steps within the last 10 steps (incl. this one)
            hs = np.arange(k - 9, k + 1)
            hs_ok = hs >= 0
            hrows = np.where(hs_ok, rows[np.clip(hs, 0, None)], rows[k])
            obs = D["wrist_w"][hrows] * 100.0                       # [10,2,3]
            ok = D["hav"][hrows] & (hs_ok & real[np.clip(hs, 0, None)])[:, None]
            kstate = np.stack([kalman_filter(obs[None, :, h], ok[None, :, h], q, rr)[0] for h in range(2)])
            anchor = k
        j = k - anchor
        last_real[k] = rows[anchor]
        j_since[k] = j
        zr = Z[rows[anchor]]
        wr["repeat"][k] = P.wrist(zr[None])[0]                       # camera(anchor) frame, as B0_repeat
        wr["forecast"][k] = P.wrist(zcur[st][None])[0]
        kw = kalman_extrap(kstate, j, phi) / 100.0                    # world m
        wr["kalman"][k] = to_cam(D, np.array([row]), kw[None])[0]
    gt = to_cam(D, rows, D["wrist_w"][rows])
    gok = D["hav"][rows] & D["hv"][rows][:, None]
    err = {}
    for m in wr:
        e = np.linalg.norm(wr[m] - gt, axis=-1)
        e[~gok] = np.nan
        with np.errstate(all="ignore"):
            err[m] = np.nanmean(e, 1)
    sl = slice(W, None)
    zs = np.stack([zcur[st] for st in steps[sl]])
    return dict(z=zs, rows=rows[sl], real=real[sl], last=last_real[sl], j=j_since[sl], gt=gt[sl], gok=gok[sl],
                wr={m: v[sl] for m, v in wr.items()}, err={m: v[sl] for m, v in err.items()})


def project(K, p):
    """camera cm [2,3] -> pixel uv [2,2] in the 224 frame, NaN if behind the camera."""
    z = p[:, 2]
    uv = np.stack([K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]], 1)
    uv[~(z > 1.0)] = np.nan
    return uv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lance_dir"); ap.add_argument("fisheye_dir"); ap.add_argument("out_dir")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--gif-seconds", type=float, default=5.0)
    ap.add_argument("--fov", type=int, default=110)
    a = ap.parse_args()
    import cv2
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from torchvision.io import decode_jpeg
    from fisheye import FisheyeRecording
    from lewm_forecast import Forecaster
    from timewarp import Warper
    from decoder import decode, load_decoder
    os.makedirs(a.out_dir, exist_ok=True)
    decm = load_decoder("dino", "cpu")

    picks = pick_windows()
    print(json.dumps(picks, indent=1), flush=True)
    D = load_split(a.lance_dir, "test", a.fov, extra=["action"])
    Z = np.load(f"{FEAT}/emb_test.npy").astype(np.float32)
    assert len(Z) == D["N"]
    P = Probes(f"{FEAT}/probes.npz")
    Fc = Forecaster(POLICY, VARIANT, a.lance_dir, dev="cpu")
    kp = json.load(open(f"{V3}/dino_best_head_hands/gap_eval_val_k32.json"))["kalman_params"]["kalman_damped_gt"]["g8"]
    meta = json.load(open(f"{a.lance_dir}/hot3d_fov{a.fov}_meta.json"))
    K = np.asarray(meta["K"])
    S0 = int(K[0, 2] * 2 + 1)                                     # 224
    sc = PANEL / S0
    warper = Warper(fov=a.fov)
    n_steps = int(round(a.seconds * 10))
    dec = lambda b: decode_jpeg(torch.frombuffer(bytearray(b), dtype=torch.uint8)).permute(1, 2, 0).numpy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    info = dict(kalman_damped_gt_g8=kp, picks=picks, policy=POLICY, clips={})

    for seg, pk in picks.items():
        r = pk["R"]
        s0, c = clip_start(D, r, n_steps)
        sim = simulate(D, Z, P, Fc, kp, s0, n_steps)
        rows = sim["rows"]
        rec = D["rec"][r]
        fish = FisheyeRecording(f"{a.fisheye_dir}/{rec}.npz")
        imgs = {}
        need = sorted(set(rows.tolist()) | set(sim["last"].tolist()))
        blobs = D["ds"].take([int(x) for x in need], columns=["pixels"])["pixels"].to_pylist()
        for x, b in zip(need, blobs):
            imgs[x] = dec(b)
        sel = (rows >= r) & (rows <= r + FS * CYC)                # the selected window (anchor .. 800 ms)
        segname = "Head-only" if seg == "head_only" else "Interaction"
        title = (f"{segname} segment (test, {rec}); selected window: forecast wrist error "
                 f"{pk['err']:.1f} cm = closest to the segment median {pk['median']:.1f} cm (n={pk['n']})")

        # static error plot + timeline strip (matplotlib), cursor drawn per frame
        W_img = 4 * PANEL + 5 * 10
        dimg = decode(decm, sim["z"], "cpu")                        # decoded latent per display step
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(W_img / 100, 2.6), dpi=100,
                                       gridspec_kw=dict(height_ratios=[1, 4]), sharex=True)
        tt = np.arange(len(rows)) / 10.0
        for i in range(len(rows)):
            ax0.axvspan(tt[i] - .05, tt[i] + .05, color="0.15" if sim["real"][i] else "0.85", lw=0)
        ax0.axvspan(tt[sel][0] - .05, tt[sel][-1] + .05, ymin=0, ymax=1, fill=False, ec="m", lw=2)
        ax0.set_yticks([]); ax0.set_ylabel("real", rotation=0, ha="right", va="center", fontsize=8)
        ax0.set_title("timeline: dark = real frame, light = dropped; magenta = selected window", fontsize=8)
        for m in ["repeat", "kalman", "forecast"]:
            ax1.plot(tt, sim["err"][m], color=np.array(COL[m]) / 255, lw=1.6, label=NAMES[m])
        ax1.set_ylabel("wrist error (cm)", fontsize=8); ax1.set_xlabel("time (s)", fontsize=8)
        ax1.tick_params(labelsize=7); ax1.grid(alpha=.3)
        ax1.legend(fontsize=7, loc="upper left", ncol=3)
        ax1.set_xlim(tt[0] - .1, tt[-1] + .1)
        fig.tight_layout(pad=0.4)
        fig.canvas.draw()
        strip = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        x_of = lambda t: ax1.transData.transform((t, 0))[0]
        H_fig = strip.shape[0]
        y_top = H_fig - ax0.transAxes.transform((0, 1))[1]
        y_bot = H_fig - ax1.transAxes.transform((0, 0))[1]
        plt.close(fig)

        frames = []
        for i, row in enumerate(rows):
            lr = sim["last"][i]
            j = sim["j"][i]
            true = imgs[row]
            rep = imgs[lr]
            if j == 0:
                tw = true
            else:
                s = int(D["step"][lr])
                Rsd = D["Rwc"][lr].T @ D["Rwc"][row]
                tw = warper(fish.image(s), fish.d["proj_params"][s], int(fish.d["full_size"]), Rsd,
                            valid_radius=fish.d["valid_radius"][s], max_angle=float(fish.d["max_solid_angle"][s]),
                            fill=rep)
            pans = []
            for im in (rep, tw, dimg[i], true):
                im = cv2.resize(im, (PANEL, PANEL), interpolation=cv2.INTER_CUBIC)
                pans.append(np.ascontiguousarray(np.rot90(im, k=-1)))   # 90 deg clockwise, display only
            # markers on the true frame (coordinates rotated the same way: (u, v) -> (S-1-v, u))
            pt = pans[3]
            marks = [("kalman", sim["wr"]["kalman"][i]), ("repeat", sim["wr"]["repeat"][i]),
                     ("forecast", sim["wr"]["forecast"][i]), ("true", np.where(sim["gok"][i][:, None], sim["gt"][i], np.nan))]
            for m, p in marks:
                uv = project(K, p) * sc
                for h, lab in enumerate("LR"):
                    if not np.isfinite(uv[h]).all():
                        continue
                    x, y = PANEL - 1 - uv[h, 1], uv[h, 0]
                    inside = 0 <= x < PANEL and 0 <= y < PANEL
                    x, y = int(np.clip(x, 6, PANEL - 7)), int(np.clip(y, 6, PANEL - 7))
                    cv2.circle(pt, (x, y), 9 if m == "true" else 7, COL[m], -1 if inside else 2, cv2.LINE_AA)
                    cv2.circle(pt, (x, y), 9 if m == "true" else 7, (0, 0, 0), 1, cv2.LINE_AA)
                    if m == "true":
                        cv2.putText(pt, lab, (x + 10, y + 5), font, 0.5, COL[m], 2, cv2.LINE_AA)
            for p_, lab in zip(pans, ["Repeat-last", "TimeWarp-fill", "Decoded DINOv2 forecast",
                                      "True frame (reference only)"]):
                cv2.rectangle(p_, (0, 0), (PANEL, 24), (0, 0, 0), -1)
                cv2.putText(p_, lab, (6, 17), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                if j == 0:
                    if p_ is pans[2]:
                        cv2.putText(p_, "decoded real", (PANEL - 120, 17), font, 0.55, (90, 255, 90), 2, cv2.LINE_AA)
                        continue
                    cv2.putText(p_, "REAL", (PANEL - 60, 17), font, 0.55, (90, 255, 90), 2, cv2.LINE_AA)
                else:
                    cv2.putText(p_, f"DROPPED +{100 * j} ms", (PANEL - 190, 17), font, 0.55, (255, 120, 120), 2,
                                cv2.LINE_AA)
            body = np.full((PANEL, W_img, 3), 255, np.uint8)
            for k, p_ in enumerate(pans):
                x0 = 10 + k * (PANEL + 10)
                body[:, x0:x0 + PANEL] = p_
            head = np.full((56, W_img, 3), 255, np.uint8)
            cv2.putText(head, title, (10, 20), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(head, f"t = {i / 10:4.1f} s   capture: 1 real frame, then 7 dropped (800 ms gaps), real-time "
                        f"10 fps   |   frames rotated upright for display", (10, 44), font, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
            leg = np.full((30, W_img, 3), 255, np.uint8)
            x = 10
            for m in ["true", "repeat", "forecast", "kalman"]:
                cv2.circle(leg, (x + 8, 15), 7, COL[m], -1, cv2.LINE_AA)
                cv2.circle(leg, (x + 8, 15), 7, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.putText(leg, NAMES[m], (x + 20, 20), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                x += 30 + cv2.getTextSize(NAMES[m], font, 0.45, 1)[0][0]
            cv2.putText(leg, "hollow = off-image", (x, 20), font, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
            st = strip.copy()
            xc = int(round(x_of(i / 10)))
            cv2.line(st, (xc, int(y_top)), (xc, int(y_bot)), (0, 0, 0), 2)
            frame = np.concatenate([head, body, leg, st], 0)
            frames.append(frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2])
        mp4 = f"{a.out_dir}/demo_{seg}.mp4"
        imageio.mimwrite(mp4, frames, fps=10, codec="libx264", quality=6, macro_block_size=1, pixelformat="yuv420p")
        cv2.imwrite(f"{a.out_dir}/demo_{seg}_still.png", cv2.cvtColor(frames[int(np.flatnonzero(sel)[4])], cv2.COLOR_RGB2BGR))
        # GIF for slides: the selected window +- 2 cycles, half size
        k0 = int(np.flatnonzero(sel)[0])
        g0 = max(0, k0 - 2 * CYC)
        gif = [cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)
               for f in frames[g0:g0 + int(a.gif_seconds * 10)]]
        from PIL import Image
        pil = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=128) for f in gif]
        pil[0].save(f"{a.out_dir}/demo_{seg}.gif", save_all=True, append_images=pil[1:], duration=100, loop=0)
        with np.errstate(all="ignore"):
            mean_err = {m: float(np.nanmean(v[~sim["real"]])) for m, v in sim["err"].items()}
            win_err = {m: float(np.nanmean(v[sel & ~sim["real"]])) for m, v in sim["err"].items()}
        info["clips"][seg] = dict(rec=rec, anchor_row=r, clip_start_row=int(s0), cycles_before=c,
                                  n_frames=len(frames), mean_wrist_err_dropped=mean_err,
                                  selected_window_err_dropped=win_err)
        print(seg, json.dumps(info["clips"][seg]), flush=True)
    json.dump(info, open(f"{a.out_dir}/demo_info.json", "w"), indent=1)
    print("DEMO OK")


if __name__ == "__main__":
    main()
