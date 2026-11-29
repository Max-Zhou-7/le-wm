"""Experiment v4: predictor on FROZEN DINOv2 features with action2 (all wearer motion signals), person split.

Same model, loss, schedule and early stopping rule as train_feat.py (frozen v3 sweep-winner config by default:
hidden 384, depth 6, mlp 2048, dropout 0.3, wd 1e-3, lr 3e-4, batch 256, epochs 12, patience 3), except:
  data   = cat rows of the old train + val tables (v4.py); train = 6 people, val = VAL_PERSON (P0001, whole person)
  action = action2 (66 per raw row) through v4.ActionTransformV2(<variant>); act_dim = 3 * 66 = 198
  feature mean/std = v4-train rows; action stats = v4-train valid rows
  early stopping on the v4-val loss (all P0001 clips); the 10% train hold-out is logged only.
Clips: 4 frames at 10 fps (rows s, s+3, s+6, s+9), 50 ms rule on [s, s+12) as before.

Usage (GPU): python hot3d_tools/train_feat_v4.py <feat_dir> <lance_dir> <out_dir> --variant all --seed 3072
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from actions_v2 import DIM  # noqa: E402
from featwm import VERSIONS, FeatWM  # noqa: E402
from v4 import TABLES, TABLES_NOGT, ActionTransformV2, action2_norm, episodes, load_cat, person_of, split_masks  # noqa: E402
from windows import valid_starts  # noqa: E402

FS, T = 3, 4


def load_feats(feat_dir, Dm, tables=TABLES):
    Fs = []
    for s in tables:
        rows = np.load(f"{feat_dir}/rows_{s}.npy")
        assert (rows == np.arange(len(rows))).all(), "need stride-1 features"
        Fs.append(np.load(f"{feat_dir}/emb_{s}.npy", mmap_mode="r")[:, :Dm])
    return np.concatenate(Fs)


def clip_starts(D, mask):
    """valid clip starts (cat rows) of the recordings in mask."""
    out = []
    for idx in episodes(D["table"], D["episode_idx"]):
        if not mask[idx[0]]:
            continue
        ok = valid_starts(D["t_sec"][idx], T * FS)
        out.append(idx[:len(ok)][ok])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir"); ap.add_argument("lance_dir"); ap.add_argument("out_dir")
    ap.add_argument("--version", default="cls_grid", choices=list(VERSIONS))
    ap.add_argument("--variant", default="all")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--mlp-dim", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--nogt", action="store_true", help="v4b: + the no-GT recordings (5 people; wrist/finger "
                    "parts are already invalid there: flag 0, value 0) in TRAIN -> 11 people")
    a = ap.parse_args()
    tables = TABLES_NOGT if a.nogt else TABLES
    dev = "cuda"
    bf16 = torch.cuda.is_bf16_supported()
    print("GPU", torch.cuda.get_device_name(0), "bf16" if bf16 else "fp32", flush=True)
    torch.manual_seed(a.seed)
    Dm = VERSIONS[a.version]
    D = load_cat(a.lance_dir, ["episode_idx", "t_sec", "action2", "recording"], tables)
    D["t_sec"] = D["t_sec"].astype(np.float64).reshape(-1)
    act = D["action2"].astype(np.float32).reshape(-1, DIM)
    trm, vam = split_masks(D["recording"])
    F = load_feats(a.feat_dir, Dm, tables)
    assert len(F) == len(act), (len(F), len(act))
    Ft = torch.from_numpy(np.ascontiguousarray(F)).to(dev)
    tri = torch.from_numpy(np.flatnonzero(trm)).to(dev)
    mu = torch.zeros(Dm, device=dev); sq = torch.zeros(Dm, device=dev)
    for b in range(0, len(tri), 65536):
        x = Ft[tri[b:b + 65536]].float(); mu += x.sum(0); sq += (x * x).sum(0)
    mu /= len(tri); sd = (sq / len(tri) - mu * mu).clamp_min(0).sqrt() + 1e-6
    am, asd = action2_norm(act, trm)
    tf = ActionTransformV2(am, asd, a.variant)
    A = tf(torch.from_numpy(act)).to(dev)
    st_tr, st_va = clip_starts(D, trm), clip_starts(D, vam)
    print(f"v4 split: train {trm.sum()} rows / {len(st_tr)} clips ({len(set(person_of(D['recording'][trm])))} people), val {vam.sum()} rows / {len(st_va)} clips "
          f"(P0001); variant {a.variant}", flush=True)
    model = FeatWM(version=a.version, act_dim=FS * DIM, hidden=a.hidden, depth=a.depth, mlp_dim=a.mlp_dim,
                   dropout=a.dropout).to(dev)
    model.mu.copy_(mu); model.sd.copy_(sd)
    os.makedirs(a.out_dir, exist_ok=True)      # action normalizer + variant: needed to roll the model out
    json.dump(dict(variant=a.variant, action_mean=am.tolist(), action_std=asd.tolist(), seed=a.seed, tables=list(tables)),
              open(f"{a.out_dir}/v4.json", "w"), indent=1)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(st_tr))
    nho = len(st_tr) // 10
    tr_idx, ho_idx = st_tr[perm[nho:]], st_tr[perm[:nho]]

    def batch(s):
        s = torch.from_numpy(s).to(dev)
        fr = s[:, None] + FS * torch.arange(T, device=dev)[None]
        z = (Ft[fr].float() - mu) / sd
        ar = s[:, None] + torch.arange(T * FS, device=dev)[None]
        return z, A[ar].reshape(len(s), T, FS * DIM)

    def loss_of(z, acts):
        pred = model.predict_std(z[:, :3], model.action_encoder(acts)[:, :3])
        return (pred - z[:, 1:]).pow(2).mean()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_ep = len(tr_idx) // a.batch
    total = steps_ep * a.epochs
    warm = min(2000, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(i, total) / total)))

    @torch.no_grad()
    def evaluate(idx, n=None):
        model.eval()
        if n:
            idx = idx[np.random.default_rng(0).permutation(len(idx))[:n]]
        tot = 0.0
        for b in range(0, len(idx), 1024):
            z, acts = batch(idx[b:b + 1024])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                tot += loss_of(z, acts).float().item() * len(z)
        model.train()
        return tot / len(idx)

    hist, t0 = [], time.time()
    best, best_ep, bad = float("inf"), 0, 0
    for ep in range(a.epochs):
        p = np.random.default_rng(a.seed + ep).permutation(len(tr_idx))
        run = 0.0
        for i in range(steps_ep):
            z, acts = batch(tr_idx[p[i * a.batch:(i + 1) * a.batch]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = loss_of(z, acts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run += loss.item()
        h = dict(epoch=ep + 1, train=run / steps_ep, holdout=evaluate(ho_idx, 20000), val=evaluate(st_va),
                 sec=time.time() - t0)
        hist.append(h)
        print(f"epoch {ep + 1}/{a.epochs} train {h['train']:.4f} holdout {h['holdout']:.4f} val(P0001) {h['val']:.4f} "
              f"({h['sec']:.0f}s)", flush=True)
        if h["val"] < best:
            best, best_ep, bad = h["val"], ep + 1, 0
            model.save(a.out_dir)
        else:
            bad += 1
        if bad >= a.patience:
            print(f"early stop: best val {best:.4f} at epoch {best_ep}", flush=True)
            break
    json.dump(dict(args=vars(a), hist=hist, best_epoch=best_ep, best_val=best),
              open(f"{a.out_dir}/train_hist.json", "w"), indent=1)
    print(f"best val {best:.4f} at epoch {best_ep}")
    print("TRAIN FEAT V4 OK", a.out_dir)


if __name__ == "__main__":
    main()
