"""POST HOC (2026-12-06, after the LeWM head test run; existing samples only; no training; test choices unchanged).
LeWM head (3 frozen seeds, pooled per window) vs DepthWarp-fill and vs repeat-last, whole frame (dec) and newly visible area
(dec_uncov), split by person (P0003, P0010) x slow / fast turn (fast|g flags = head rotation over the gap > TRAIN median).
Paired per-window differences, < 0 = LeWM head better; 95% recording-bootstrap CI (boot.Boot over that person's recordings,
B = 1000, seed 0); n = windows with a finite value in the cell.

  python hot3d_tools/posthoc_person_turn.py <out_dir> s3072=<npz> s3073=<npz> s3074=<npz>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from boot import Boot  # noqa: E402

GAPS = (1, 2, 4, 8, 16, 32)
PEOPLE = ("P0003", "P0010")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    S = {k: np.load(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])}
    S0 = next(iter(S.values()))
    rec = S0["rec"].astype(str)
    for s in S.values():
        assert (s["rec"].astype(str) == rec).all() and (s["R"] == S0["R"]).all()
    fk = {n: [k[:-len("|g1|dec")] for k in s.files if k.startswith("fc_") and k.endswith("|g1|dec")][0] for n, s in S.items()}
    per = np.array([r.split("_")[0] for r in rec])
    J, L = {}, ["# POST HOC: LeWM head by person x turn speed, TEST (2026-12-06)", "",
                "Existing frozen test samples only; no training; nothing changed. LeWM head = 3 frozen seeds (3072/3073/3074), "
                "per-window mean of the seeds' paired differences (each seed in its own pipeline). Decoded DINOv2-base metric. "
                "Slow / fast = head rotation over the gap <= / > the TRAIN median (frozen v4b thresholds). < 0 = LeWM head better. "
                "Cells: mean [95% recording-bootstrap CI] (n windows).", ""]
    for met, mname in (("dec", "whole frame"), ("dec_uncov", "newly visible area")):
        for ref, rname in (("dw", "DepthWarp-fill"), ("repeat", "repeat-last")):
            L += [f"## LeWM head − {rname}, {mname}", "",
                  "| person, turns | " + " | ".join(f"{100 * g} ms" for g in GAPS) + " |", "|---" * (len(GAPS) + 1) + "|"]
            for P in PEOPLE:
                pm = per == P
                bt = Boot(rec[pm]); rid = bt.rid(rec[pm])
                for sub in ("slow", "fast"):
                    cells = []
                    for g in GAPS:
                        d = np.mean([s[f"{fk[n]}|g{g}|{met}"].astype(np.float64) - s[f"{ref}|g{g}|{met}"].astype(np.float64)
                                     for n, s in S.items()], 0)
                        fast = S0[f"fast|g{g}"].astype(bool)
                        d = np.where(fast if sub == "fast" else ~fast, d, np.nan)[pm]
                        r = bt.stat(d, rid)
                        J[f"{met}|{ref}|{P}|{sub}|g{g}"] = r
                        cells.append("—" if r is None else f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] ({r['n']})")
                    L.append(f"| {P}, {sub} | " + " | ".join(cells) + " |")
            L.append("")
    open(f"{out}/person_turn_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(f"{out}/person_turn_test.json", "w"), indent=1)
    print("\n".join(L)); print("PERSON TURN OK")


if __name__ == "__main__":
    main()
