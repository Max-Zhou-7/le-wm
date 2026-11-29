"""Decoders from frozen embeddings to 224x224 frames (VISUALIZATION ONLY: decoded images are never scored).

  train <name> <lance_dir> [--max-hours 3.5] [--max-train N (smoke)]       (GPU)
        name = lewm_head (emb hot3d_head_ep40, z 192-d) or dino (dinov2s_all, CLS + 2x2 grid, 1920-d).
        Train split only (rows of emb_train at stride 3 = the LeWM train rows; DINOv2 uses the same rows),
        early stopping on val (rows at stride 6). Loss = L1 (pixels in [0,1]) + W_PERC * perceptual, where
        perceptual = MSE between frozen DINOv2-small token features (last_hidden_state, all 257 tokens) of the
        decoded and the real frame (no VGG/LPIPS weights on the cluster; DINOv2-small is cached).
        -> $STABLEWM_HOME/checkpoints/decoder_<name>/decoder.pt (+ history.json), figs/decoder_<name>_train.png
  figs <lance_dir> <fisheye_dir> <out_dir>                     (GPU or CPU)
        Same test windows as the demo video (demo.pick_windows), gaps 400 / 800 / 1600 ms. Per window and model,
        rows = gaps, columns: last real frame | TimeWarp-fill | decoded forecast (head model, real 3-frame history,
        GT head actions, as gap_eval) | decoded real target | real target. Rotated 90 deg cw for display only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

EMB = "/scratch/zhou.zilu/hot3d/emb"
CKPT = os.path.join(os.environ.get("STABLEWM_HOME", "/scratch/zhou.zilu/stable-wm"), "checkpoints")
SRC = dict(lewm_head=f"{EMB}/hot3d_head_ep40", dino=f"{EMB}/dinov2s_all")
HEAD_POLICY = dict(lewm_head="hot3d_head/weights_epoch_40.pt", dino="feat:dino_best_head")
W_PERC = 0.05
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Up(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(ci, co, 3, padding=1), nn.Conv2d(co, co, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, co), nn.GroupNorm(8, co)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.gelu(self.n1(self.c1(x)))
        return F.gelu(self.n2(self.c2(x)))


class Decoder(nn.Module):
    """[B, D] -> [B, 3, 224, 224] in [0, 1]. Input is standardized with the train mean/std."""

    def __init__(self, dim, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.fc = nn.Sequential(nn.Linear(dim, 1024), nn.GELU(), nn.Linear(1024, 256 * 7 * 7))
        ch = [256, 256, 128, 64, 32, 32]
        self.ups = nn.Sequential(*[Up(ch[i], ch[i + 1]) for i in range(5)])   # 7 -> 224
        self.out = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, z):
        x = self.fc((z - self.mu) / self.sd).view(-1, 256, 7, 7)
        return torch.sigmoid(self.out(self.ups(x)))


def load_decoder(name, dev="cpu"):
    ck = torch.load(f"{os.environ.get('DECODER_CKPT', CKPT)}/decoder_{name}/decoder.pt", map_location="cpu")
    m = Decoder(ck["dim"], ck["mu"], ck["sd"])
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return m.to(dev).eval()


@torch.no_grad()
def decode(m, Z, dev, batch=64):
    out = []
    for i in range(0, len(Z), batch):
        z = torch.from_numpy(np.asarray(Z[i:i + batch], np.float32)).to(dev)
        out.append((m(z) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def read_blobs(path, rows, chunk=2000):
    import lance
    ds = lance.dataset(path)
    out = []
    for i in range(0, len(rows), chunk):
        out += ds.take(rows[i:i + chunk].tolist(), columns=["pixels"])["pixels"].to_pylist()
    return [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in out]


def train(a):
    from torchvision.io import ImageReadMode, decode_jpeg
    from transformers import Dinov2Model
    t0 = time.time()
    dev = "cuda"
    torch.manual_seed(0)
    np.random.seed(0)
    src = a.src or SRC[a.name]
    data = {}
    if a.v4:
        # experiment v4: person split over the old train + val tables (v4.py): train = 6 people at stride 3,
        # val = VAL_PERSON at stride 6 (same strides and rule as the v3 decoders).
        # --nogt (v4b): the 62 no-GT recordings (5 more people) join TRAIN at stride 3; they never hold P0001.
        import lance
        from v4 import person_of, VAL_PERSON
        parts = {"train": ([], []), "val": ([], [])}
        for tab in ("train", "val") + (("nogt",) if a.nogt else ()):
            E = np.load(f"{src}/emb_{tab}.npy", mmap_mode="r")
            rows_e = np.load(f"{src}/rows_{tab}.npy")
            rec = np.asarray(lance.dataset(f"{a.lance_dir}/hot3d_{tab}_fov110.lance").to_table(
                columns=["recording"])["recording"].to_pylist())
            isval = person_of(rec[rows_e]) == VAL_PERSON
            assert tab != "nogt" or not isval.any()
            for split, stride, m in [("train", 3, ~isval), ("val", 6, isval)]:
                pos = np.flatnonzero(m & (rows_e % stride == 0))
                if a.max_train:
                    n = a.max_train if split == "train" else a.max_train // 4
                    pos = pos[np.linspace(0, len(pos) - 1, min(n, len(pos))).astype(int)]
                if len(pos):
                    parts[split][0].append(torch.from_numpy(np.asarray(E[pos], np.float32)))
                    parts[split][1].extend(read_blobs(f"{a.lance_dir}/hot3d_{tab}_fov110.lance", rows_e[pos]))
        for split, (Zs, B) in parts.items():
            data[split] = (torch.cat(Zs), B)
            print(f"v4 {split}: {len(B)} frames, dim {data[split][0].shape[1]} ({time.time() - t0:.0f}s)", flush=True)
    for split, stride in ([] if a.v4 else [("train", 3), ("val", 6)]):
        E = np.load(f"{src}/emb_{split}.npy", mmap_mode="r")
        rows_e = np.load(f"{src}/rows_{split}.npy")
        pos = np.flatnonzero(rows_e % stride == 0)
        if a.max_train:
            pos = pos[np.linspace(0, len(pos) - 1, a.max_train if split == "train" else a.max_train // 4).astype(int)]
        rows = rows_e[pos]
        Z = torch.from_numpy(np.asarray(E[pos], np.float32))
        blobs = read_blobs(f"{a.lance_dir}/hot3d_{split}_fov110.lance", rows)
        data[split] = (Z, blobs)
        print(f"{split}: {len(rows)} frames, dim {Z.shape[1]} ({time.time() - t0:.0f}s)", flush=True)
    Ztr = data["train"][0]
    mu, sd = Ztr.mean(0), Ztr.std(0).clamp_min(1e-4)
    dec = Decoder(Ztr.shape[1], mu, sd).to(dev)
    print(f"decoder params {sum(p.numel() for p in dec.parameters()) / 1e6:.1f} M", flush=True)
    dino = Dinov2Model.from_pretrained("facebook/dinov2-small").to(dev).eval()
    for p in dino.parameters():
        p.requires_grad_(False)
    mean, std = MEAN.to(dev), STD.to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_ep = len(Ztr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_ep, pct_start=0.03)

    def batch_loss(z, blobs):
        x = torch.stack(decode_jpeg(blobs, mode=ImageReadMode.RGB, device=dev)).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = dec(z.to(dev, non_blocking=True))
            l1 = (y.float() - x).abs().mean()
            fy = dino(pixel_values=(y - mean) / std).last_hidden_state
            with torch.no_grad():
                fx = dino(pixel_values=(x - mean) / std).last_hidden_state
            perc = F.mse_loss(fy.float(), fx.float())
        return l1, perc, y

    def evaluate():
        dec.eval()
        Z, B = data["val"]
        s = np.zeros(2)
        with torch.no_grad():
            for i in range(0, len(Z), a.batch):
                l1, perc, _ = batch_loss(Z[i:i + a.batch], B[i:i + a.batch])
                s += np.array([l1.item(), perc.item()]) * len(Z[i:i + a.batch])
        dec.train()
        return s / len(Z)

    out = f"{CKPT}/decoder_{a.out_name or a.name}"
    os.makedirs(out, exist_ok=True)
    hist, best, bad = [], 1e9, 0
    for ep in range(a.epochs):
        perm = torch.randperm(len(Ztr))
        s, n = np.zeros(2), 0
        for k in range(steps_ep):
            idx = perm[k * a.batch:(k + 1) * a.batch]
            l1, perc, _ = batch_loss(Ztr[idx], [data["train"][1][i] for i in idx.tolist()])
            loss = l1 + W_PERC * perc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            s += np.array([l1.item(), perc.item()])
            n += 1
            if k % 200 == 0:
                print(f"ep {ep} step {k}/{steps_ep} l1 {l1.item():.4f} perc {perc.item():.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        v = evaluate()
        tr = s / n
        vl = v[0] + W_PERC * v[1]
        hist.append(dict(epoch=ep + 1, train_l1=tr[0], train_perc=tr[1], val_l1=v[0], val_perc=v[1], val_loss=vl,
                         time_s=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)
        if vl < best:
            best, bad = vl, 0
            torch.save(dict(dim=Ztr.shape[1], mu=mu, sd=sd, name=a.name, src=src, epoch=ep + 1, w_perc=W_PERC,
                            state={k: v.half() if v.is_floating_point() else v for k, v in dec.state_dict().items()}),
                       f"{out}/decoder.pt")
        else:
            bad += 1
        json.dump(dict(hist=hist, best_val_loss=best), open(f"{out}/history.json", "w"), indent=1)
        hrs = (time.time() - t0) / 3600
        if bad >= a.patience:
            print(f"early stop at epoch {ep + 1}", flush=True)
            break
        if hrs * (ep + 2) / (ep + 1) > a.max_hours:
            print(f"time limit: stop after epoch {ep + 1} ({hrs:.2f} h)", flush=True)
            break
    fig_train(a.out_name or a.name, hist, data["val"], out)
    print("TRAIN OK")


def fig_train(name, hist, val, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torchvision.io import ImageReadMode, decode_jpeg
    m = load_decoder(name, "cuda")
    Z, B = val
    idx = np.linspace(0, len(Z) - 1, 6).astype(int)
    real = torch.stack(decode_jpeg([B[i] for i in idx], mode=ImageReadMode.RGB)).permute(0, 2, 3, 1).numpy()
    rec = decode(m, Z[idx].numpy(), "cuda")
    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(2, 1, 1)
    ep = [h["epoch"] for h in hist]
    for k, st in [("train_l1", "--"), ("val_l1", "-")]:
        ax.plot(ep, [h[k] for h in hist], st, color="C0", label=k)
    ax2 = ax.twinx()
    for k, st in [("train_perc", "--"), ("val_perc", "-")]:
        ax2.plot(ep, [h[k] for h in hist], st, color="C1", label=k)
    ax.set_xlabel("epoch"); ax.set_ylabel("L1 (pixels in [0,1])", color="C0"); ax2.set_ylabel("perceptual (DINOv2 tokens)", color="C1")
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    best = min(hist, key=lambda h: h["val_loss"])
    ax.set_title(f"decoder_{name}: best epoch {best['epoch']} (val L1 {best['val_l1']:.4f}); visualization only")
    # image grid below: 2 rows (real, decoded) x 6 val frames, rotated cw for display
    gs = fig.add_gridspec(2, 6, top=0.42, bottom=0.01, hspace=0.05, wspace=0.03)
    fig.subplots_adjust(top=0.95)
    ax.set_position([0.07, 0.55, 0.85, 0.38])
    for j in range(6):
        for r_, (im, lab) in enumerate([(real[j], "real val"), (rec[j], "decoded")]):
            a_ = fig.add_subplot(gs[r_, j])
            a_.imshow(np.rot90(im, k=-1)); a_.set_xticks([]); a_.set_yticks([])
            if j == 0:
                a_.set_ylabel(lab)
    os.makedirs("figs", exist_ok=True)
    fig.savefig(f"figs/decoder_{name}_train.png", dpi=110)
    fig.savefig(f"{out}/decoder_{name}_train.png", dpi=110)
    plt.close(fig)


def figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torchvision.io import decode_jpeg
    from demo import pick_windows
    from fisheye import FisheyeRecording
    from gap_eval import FS, load_split
    from lewm_forecast import Forecaster, raw_actions
    from timewarp import Warper
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    picks = pick_windows()
    D = load_split(a.lance_dir, "test", 110, extra=["action"])
    gaps = [4, 8, 16]
    R = np.array([p["R"] for p in picks.values()])
    W = Warper(fov=110)
    dec = lambda r: decode_jpeg(torch.frombuffer(bytearray(D["ds"].take([int(r)], columns=["pixels"])["pixels"]
                                                         .to_pylist()[0]), dtype=torch.uint8)).permute(1, 2, 0).numpy()
    info = dict(note="VISUALIZATION ONLY: decoded images are not scored", gaps_ms=[100 * g for g in gaps], windows={})
    imgs = {}
    for (seg, pk), r in zip(picks.items(), R):
        fish = FisheyeRecording(f"{a.fisheye_dir}/{D['rec'][r]}.npz")
        s = int(D["step"][r])
        last = dec(r)
        imgs[seg] = dict(last=last, tw={}, real={})
        for g in gaps:
            imgs[seg]["tw"][g] = W(fish.image(s), fish.d["proj_params"][s], int(fish.d["full_size"]),
                                   D["Rwc"][r].T @ D["Rwc"][r + FS * g], valid_radius=fish.d["valid_radius"][s],
                                   max_angle=float(fish.d["max_solid_angle"][s]), fill=last)
            imgs[seg]["real"][g] = dec(r + FS * g)
        info["windows"][seg] = dict(rec=str(D["rec"][r]), anchor_row=int(r), **{k: pk[k] for k in ["err", "median", "n"]})
    for name, label in [("lewm_head", "LeWM head"), ("dino", "DINOv2 head")]:
        Z = np.load(f"{SRC[name]}/emb_test.npy").astype(np.float32)
        assert len(Z) == D["N"]
        Fc = Forecaster(HEAD_POLICY[name], "head", a.lance_dir, dev=dev)
        zf = Fc.rollout(np.stack([Z[R - 2 * FS], Z[R - FS], Z[R]], 1), raw_actions(D, R, max(gaps)), max(gaps))
        m = load_decoder(name, dev)
        for i, seg in enumerate(picks):
            r = R[i]
            fc = decode(m, np.stack([zf[i, g - 1] for g in gaps]), dev)
            dr = decode(m, np.stack([Z[r + FS * g] for g in gaps]), dev)
            fig, axs = plt.subplots(len(gaps), 5, figsize=(13, 2.75 * len(gaps) + 0.6))
            cols = ["last real frame", "TimeWarp-fill", f"decoded forecast\n({label})", "decoded real target",
                    "real target (reference)"]
            for gi, g in enumerate(gaps):
                row = [imgs[seg]["last"], imgs[seg]["tw"][g], fc[gi], dr[gi], imgs[seg]["real"][g]]
                for c, im in enumerate(row):
                    ax = axs[gi, c]
                    ax.imshow(np.rot90(im, k=-1)); ax.set_xticks([]); ax.set_yticks([])
                    if gi == 0:
                        ax.set_title(cols[c], fontsize=10)
                    if c == 0:
                        ax.set_ylabel(f"gap {100 * g} ms", fontsize=11)
            segname = "Head-only" if seg == "head_only" else "Interaction"
            fig.suptitle(f"{segname} window (test, {info['windows'][seg]['rec']}, anchor row {int(r)}): "
                         f"decoded forecasts, {label}. Visualization only (decoded images are not scored). "
                         f"Rotated upright for display.", fontsize=9.5)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            p = f"{a.out_dir}/decoded_{seg}_{name}.png"
            fig.savefig(p, dpi=110)
            plt.close(fig)
            print("saved", p, flush=True)
    json.dump(info, open(f"{a.out_dir}/decoded_info.json", "w"), indent=1)
    print("FIGS OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("name", choices=list(SRC)); t.add_argument("lance_dir")
    t.add_argument("--v4", action="store_true", help="experiment v4 person split (train 6 people, val P0001)")
    t.add_argument("--nogt", action="store_true", help="v4b: add the no-GT recordings (5 people) to train")
    t.add_argument("--src", default="", help="embedding dir (default: SRC[name])")
    t.add_argument("--out-name", default="", help="checkpoint folder decoder_<out-name> (default: name)")
    t.add_argument("--epochs", type=int, default=40); t.add_argument("--patience", type=int, default=4)
    t.add_argument("--batch", type=int, default=128); t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--max-hours", type=float, default=3.5)
    t.add_argument("--max-train", type=int, default=0, help="smoke test: use only this many train frames")
    f = sp.add_parser("figs")
    f.add_argument("lance_dir"); f.add_argument("fisheye_dir"); f.add_argument("out_dir")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else figs(a)


if __name__ == "__main__":
    main()
