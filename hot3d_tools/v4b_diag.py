"""v4b diagnostic (val P0001 only): why DepthWarp-fill is good in pixels but poor on the decoded metric at 100 ms.

Controls on the decoded whole-frame metric (same decoder / DINOv2-base scoring as v4b_eval), gaps 100 and 800 ms:
  repeat      stored feature of the last real frame (what v4b_eval uses for repeat-last)
  repeat_re   last real frame RE-ENCODED with DINOv2-small in bf16 (the path every warp image goes through)
  last_shift  last frame resampled by a half-pixel shift (bilinear) -> resampling blur with ~no geometry change
  dw          DepthWarp-fill (from the dw dir)
Prints means (all / slow / fast windows) and saves a figure of the slow 100 ms windows where dw loses most.

Usage (GPU): python hot3d_tools/v4b_diag.py <lance_dir> <dw_dir> <samples_val.npz> <decoder dir> <fig.png>
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gap_eval import FS  # noqa: E402
from v4_eval import DecScorer, dino_feats_model, frames, load_data, val_anchors  # noqa: E402
from v4b import load_dw, load_feats_cat  # noqa: E402
from v4b_eval import embed_tok  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("lance_dir", "dw_dir", "samples", "decoder", "fig"):
        ap.add_argument(k)
    a = ap.parse_args()
    dev = "cuda"
    D = load_data(a.lance_dir)
    R = val_anchors(D)
    S = np.load(a.samples)
    assert (S["R"] == R).all()
    Z = load_feats_cat("/scratch/zhou.zilu/hot3d/emb/dinov2s_v4", D)
    last = frames(D, R)
    dw, cov, _ = load_dw(a.dw_dir, R, D)
    fs = dino_feats_model("facebook/dinov2-small", dev)
    sc = DecScorer(a.decoder, dev)
    x = torch.from_numpy(last).permute(0, 3, 1, 2).float()
    xp = torch.nn.functional.pad(x, (0, 1, 0, 1), mode="replicate")
    sh = (xp[:, :, :-1, :-1] + xp[:, :, :-1, 1:] + xp[:, :, 1:, :-1] + xp[:, :, 1:, 1:]) / 4   # bilinear (0.5, 0.5) px shift
    shift = (sh + 0.5).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    Zre = fs(last)
    Zsh = fs(shift)
    res = {}
    for j, g in ((0, 1), (3, 8)):
        bt, _ = embed_tok(sc, Z(R + FS * g))
        e = {}
        for name, F in (("repeat", Z(R)), ("repeat_re", Zre), ("last_shift", Zsh), ("dw", fs(dw[:, j]))):
            p, _ = embed_tok(sc, F)
            e[name] = np.linalg.norm(p - bt, axis=1)
        chk = np.abs(e["dw"] - S[f"dw|g{g}|dec"]).max()
        fast = S[f"fast|g{g}"].astype(bool)
        print(f"g{g}: dw recompute max diff {chk:.3f}")
        for name, v in e.items():
            print(f"  {name:10s} all {v.mean():6.2f}  slow {v[~fast].mean():6.2f}  fast {v[fast].mean():6.2f}"
                  f"   diff vs repeat: all {(v - e['repeat']).mean():+.2f} slow {(v - e['repeat'])[~fast].mean():+.2f}"
                  f" fast {(v - e['repeat'])[fast].mean():+.2f}")
        res[g] = (e, fast)
    # figure: slow 100 ms windows where dw loses most vs repeat
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e, fast = res[1]
    d = np.where(~fast, e["dw"] - e["repeat"], -np.inf)
    pick = np.argsort(-d)[:6]
    tgt = frames(D, R[pick] + FS)
    cols = ["last real", "DepthWarp-fill", "target 100 ms", "|DW - last| x4", "|DW - target| x4", "cov < 1 (white)"]
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(2.6 * len(cols), 2.6 * len(pick)))
    rot = lambda im: np.rot90(im, -1)
    for i, w in enumerate(pick):
        ims = [last[w], dw[w, 0], tgt[i],
               np.clip(np.abs(dw[w, 0].astype(int) - last[w].astype(int)) * 4, 0, 255).astype(np.uint8),
               np.clip(np.abs(dw[w, 0].astype(int) - tgt[i].astype(int)) * 4, 0, 255).astype(np.uint8),
               ((cov[w, 0] < 255) * 255).astype(np.uint8)]
        for c, im in enumerate(ims):
            ax[i, c].imshow(rot(im), cmap="gray" if im.ndim == 2 else None)
            ax[i, c].axis("off")
            if i == 0:
                ax[i, c].set_title(cols[c], fontsize=9)
        ax[i, 0].set_ylabel(f"{d[w]:+.1f}")
        ax[i, 0].set_title(f"{cols[0]}\ndw-repeat {d[w]:+.1f}, rot {S['theta|g1'][w]:.1f} deg", fontsize=8)
    fig.suptitle("v4b diag (val P0001, 100 ms, slow turns): DepthWarp-fill windows that lose most on the decoded metric "
                 "(rotated 90 deg cw for display)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, dpi=90)
    print("DIAG OK", a.fig)


if __name__ == "__main__":
    main()
