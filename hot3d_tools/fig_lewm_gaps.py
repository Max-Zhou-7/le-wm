"""Report figure (2026-12-06): LeWM head (3 frozen seeds) vs baselines over gaps, with 95% recording-bootstrap intervals.
Same numbers as lewm_pilot.py seeds (per-window mean over seeds of the paired difference inside each seed's pipeline;
boot.Boot over recordings, B = 1000, seed 0). Nothing re-run; saved samples only.

  python hot3d_tools/fig_lewm_gaps.py <out.pdf> --val s=npz s=npz s=npz --test s=npz s=npz s=npz

(a) test: vs repeat-last, vs TimeWarp-fill (whole frame), vs DepthWarp-fill (newly visible), vs DepthWarp-fill (fast turns).
(b) vs DepthWarp-fill, newly visible area: validation person vs test people.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from boot import Boot  # noqa: E402

GAPS = (1, 2, 4, 8, 16, 32)


def pooled(specs, ref, met, sub=None):
    S = [np.load(s.split("=", 1)[1]) for s in specs]
    rec = S[0]["rec"].astype(str)
    fk = [[k[:-len("|g1|dec")] for k in s.files if k.startswith("fc_") and k.endswith("|g1|dec")][0] for s in S]
    bt = Boot(rec); rid = bt.rid(rec)
    out = []
    for g in GAPS:
        d = np.mean([s[f"{f}|g{g}|{met}"].astype(np.float64) - s[f"{ref}|g{g}|{met}"].astype(np.float64) for s, f in zip(S, fk)], 0)
        if sub == "fast":
            d = np.where(S[0][f"fast|g{g}"].astype(bool), d, np.nan)
        out.append(bt.stat(d, rid))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--val", nargs=3, required=True); ap.add_argument("--test", nargs=3, required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    A = [("vs. repeat-last", pooled(a.test, "repeat", "dec"), "C0", "o"),
         ("vs. TimeWarp-fill", pooled(a.test, "tw_fill", "dec"), "C1", "s"),
         ("vs. DepthWarp-fill, newly visible", pooled(a.test, "dw", "dec_uncov"), "C2", "^"),
         ("vs. DepthWarp-fill, fast turns", pooled(a.test, "dw", "dec", "fast"), "C3", "D")]
    B = [("validation person (P0001)", pooled(a.val, "dw", "dec_uncov"), "C3", "o"),
         ("test people (P0003+P0010)", A[2][1], "C2", "^")]
    x = np.arange(len(GAPS))
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.05))
    J = {}
    for axx, rows, dx in ((ax[0], A, 0.12), (ax[1], B, 0.08)):
        for i, (lab, R, c, m) in enumerate(rows):
            mu = np.array([r["mean"] for r in R]); lo = np.array([r["lo"] for r in R]); hi = np.array([r["hi"] for r in R])
            off = (i - (len(rows) - 1) / 2) * dx
            axx.errorbar(x + off, mu, yerr=[mu - lo, hi - mu], color=c, marker=m, ms=3.2, lw=1.0, elinewidth=0.8, capsize=1.5,
                         label=lab)
            J[f"{'a' if axx is ax[0] else 'b'}|{lab}"] = R
        axx.axhline(0, color="gray", ls="--", lw=0.7)
        axx.set_xticks(x, [f"{g / 10:g}" for g in GAPS]); axx.set_xlabel("gap (s)")
    ax[0].set_ylabel("LeWM − method (decoded)"); ax[1].set_ylabel("LeWM − DepthWarp-fill")
    ax[0].set_title("(a) Test (P0003+P0010), 3 seeds", fontsize=8.5); ax[1].set_title("(b) Newly visible area: val vs. test", fontsize=8.5)
    ax[0].set_ylim(-11, 4.5)
    ax[0].legend(fontsize=6, ncol=2, frameon=False, loc="lower left", columnspacing=0.8, handlelength=1.6)
    ax[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(a.out); fig.savefig(a.out.replace(".pdf", ".png"), dpi=200)
    json.dump(J, open(a.out.replace(".pdf", ".json"), "w"), indent=1)
    for k, R in J.items():
        print(k, " ".join(f"{r['mean']:+.2f}[{r['lo']:+.2f},{r['hi']:+.2f}]" for r in R))
    print("FIG OK")


if __name__ == "__main__":
    main()
