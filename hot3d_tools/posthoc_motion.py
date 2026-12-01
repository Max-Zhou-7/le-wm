"""POST HOC (2026-12-01, after the LeWM head test run; not frozen protocol; no training, no test choice changed).
Motion of the val person (P0001) vs the test people (P0003, P0010), with the 6 v4-train people as reference.

  python hot3d_tools/posthoc_motion.py <lance_dir> <val_geom.npz> <test_geom.npz> <geom.json> <out_dir> [--fig-dir D]

Per-frame speeds (raw 30 fps rows, step <= 50 ms, both rows valid):
  head rotation speed (deg/s) = |head rotvec| / dt and head movement speed (cm/s) = |head transl| / dt, from the
  `action` column (motion from row t to t+1, flag head_valid);
  wrist speed (cm/s, WORLD frame, so it does not include head motion) = |Δ hand_wrist translation| / dt (hand_valid at t and t+1).
Window shares (the frozen v4b windows, per gap, thresholds = medians over the TRAIN windows, from geom.json):
  fast turn = head rotation over the gap > train median; movement-heavy = camera cm per deg > train median;
  also: camera moves more than the train median distance.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v4 import load_cat, person_of  # noqa: E402

GAPS = (1, 2, 4, 8, 16, 32)
MS = tuple(100 * g for g in GAPS)
TRAIN6 = ("P0002", "P0009", "P0011", "P0012", "P0014", "P0015")


def q(x):
    x = x[np.isfinite(x)]
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lance_dir"); ap.add_argument("val_geom"); ap.add_argument("test_geom"); ap.add_argument("geom_json")
    ap.add_argument("out_dir"); ap.add_argument("--fig-dir", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    C = load_cat(a.lance_dir, ["recording", "episode_idx", "t_sec", "action", "action_valid", "hand_wrist", "hand_valid"],
                 ("train", "val", "test"))
    rec = C["recording"].astype(str); per = person_of(rec)
    key = C["table"] * 10_000 + C["episode_idx"].reshape(-1)
    same = key[1:] == key[:-1]
    dt = np.diff(C["t_sec"].reshape(-1).astype(np.float64))
    ok = same & (dt > 0) & (dt <= 0.05)
    act = C["action"].astype(np.float64).reshape(len(rec), -1)[:-1]
    hv = C["action_valid"].reshape(len(rec), -1)[:-1, 0] > 0.5
    hrot = np.linalg.norm(act[:, 3:6], axis=1) / np.where(ok, dt, 1)
    hmov = np.linalg.norm(act[:, 0:3], axis=1) / np.where(ok, dt, 1)
    W = C["hand_wrist"].astype(np.float64).reshape(len(rec), 2, 7)[:, :, :3] * 100      # [N, 2, 3] cm, world
    V = C["hand_valid"].reshape(len(rec), 2).astype(bool)
    wsp = np.linalg.norm(W[1:] - W[:-1], axis=2) / np.where(ok, dt, 1)[:, None]   # [N-1, 2]
    wok = ok[:, None] & V[1:] & V[:-1]
    pp = per[:-1]
    groups = {"train 6 (ref)": np.isin(pp, TRAIN6), "P0001 (val)": pp == "P0001",
              "P0003 (test)": pp == "P0003", "P0010 (test)": pp == "P0010"}
    J = {"frames": {}, "windows": {}}
    for gname, gm in groups.items():
        J["frames"][gname] = dict(
            head_rot_deg_s=q(np.where(gm & ok & hv, hrot, np.nan)),
            head_move_cm_s=q(np.where(gm & ok & hv, hmov, np.nan)),
            wrist_cm_s=q(np.where((gm[:, None] & wok), wsp, np.nan).reshape(-1)),
            wrist_L_cm_s=q(np.where(gm & wok[:, 0], wsp[:, 0], np.nan)),
            wrist_R_cm_s=q(np.where(gm & wok[:, 1], wsp[:, 1], np.nan)),
            recordings=int(len(set(rec[:-1][gm].tolist()))))
    th = json.load(open(a.geom_json))["thresholds"]
    for gname, path, P in [("P0001 (val)", a.val_geom, "P0001"), ("P0003 (test)", a.test_geom, "P0003"),
                           ("P0010 (test)", a.test_geom, "P0010")]:
        G = np.load(path)
        m = person_of(G["rec"].astype(str)) == P
        r = {"windows": int(m.sum())}
        for g in GAPS:
            t_, d_ = G[f"theta|g{g}"][m], G[f"dc|g{g}"][m]
            r[g] = dict(fast=float(G[f"fast|g{g}"][m].mean()), move_heavy=float(G[f"move_heavy|g{g}"][m].mean()),
                        moves_more=float((d_ > th[f"g{g}"]["train_median_dc_cm"]).mean()),
                        median_theta=float(np.median(t_)), median_dc=float(np.median(d_)))
        J["windows"][gname] = r
    J["train_thresholds"] = th
    json.dump(J, open(f"{a.out_dir}/motion_people.json", "w"), indent=1)
    L = ["# POST HOC: motion of the val person vs the test people (2026-12-01)", "",
         "Not part of the frozen protocol; no training; computed after the LeWM head test run. Per-frame speeds on raw 30 fps rows "
         "(step <= 50 ms, valid flags only); wrist speed in the WORLD frame (no head motion). Window shares on the frozen v4b "
         "windows with the TRAIN-median thresholds (train share = 0.50 by definition).", "",
         "## Per-frame speeds: median / mean / 90th percentile", "",
         "| group | recs | head rotation (deg/s) | head movement (cm/s) | wrist L+R (cm/s) | wrist L | wrist R |", "|---" * 7 + "|"]
    f = lambda d: f"{d['median']:.1f} / {d['mean']:.1f} / {d['p90']:.1f}"
    for gname, d in J["frames"].items():
        L.append(f"| {gname} | {d['recordings']} | {f(d['head_rot_deg_s'])} | {f(d['head_move_cm_s'])} | {f(d['wrist_cm_s'])} | "
                 f"{f(d['wrist_L_cm_s'])} | {f(d['wrist_R_cm_s'])} |")
    hdr = "| person | " + " | ".join(f"{m} ms" for m in MS) + " |"
    sep = "|---" * (len(MS) + 1) + "|"
    for k, title, fmt in [("fast", "Share of fast-turn windows (head rotation > train median)", "{:.2f}"),
                          ("move_heavy", "Share of movement-heavy windows (camera cm per deg > train median)", "{:.2f}"),
                          ("moves_more", "Share of windows where the camera moves more than the train median", "{:.2f}"),
                          ("median_theta", "Median head rotation over the gap (deg)", "{:.1f}"),
                          ("median_dc", "Median camera movement over the gap (cm)", "{:.1f}")]:
        L += ["", f"## {title}", "", hdr, sep]
        if k == "median_theta":
            L.append("| train median | " + " | ".join(f"{th[f'g{g}']['theta_deg']:.1f}" for g in GAPS) + " |")
        if k == "median_dc":
            L.append("| train median | " + " | ".join(f"{th[f'g{g}']['train_median_dc_cm']:.1f}" for g in GAPS) + " |")
        for gname, r in J["windows"].items():
            L.append(f"| {gname} ({r['windows']} win) | " + " | ".join(fmt.format(r[g][k]) for g in GAPS) + " |")
    open(f"{a.out_dir}/motion_people.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    names = list(J["frames"])
    for A, (k, lab) in zip(ax[:2], [("head_rot_deg_s", "head rotation (deg/s)"), ("head_move_cm_s", "head movement (cm/s)")]):
        A.bar(names, [J["frames"][n][k]["median"] for n in names], color="C0", label="median")
        A.plot(names, [J["frames"][n][k]["p90"] for n in names], "kD", label="90th pct")
        A.set_title(lab); A.tick_params(axis="x", rotation=20); A.legend(fontsize=7)
    A = ax[2]
    A.bar(names, [J["frames"][n]["wrist_cm_s"]["median"] for n in names], color="C2", label="median")
    A.plot(names, [J["frames"][n]["wrist_cm_s"]["p90"] for n in names], "kD", label="90th pct")
    A.set_title("wrist speed, world frame (cm/s)"); A.tick_params(axis="x", rotation=20); A.legend(fontsize=7)
    A = ax[3]
    for gname, r in J["windows"].items():
        A.plot(MS, [r[g]["fast"] for g in GAPS], "-o", label=f"{gname} fast")
        A.plot(MS, [r[g]["move_heavy"] for g in GAPS], "--s", label=f"{gname} move-heavy")
    A.axhline(0.5, color="k", lw=0.8); A.set_xscale("log"); A.set_xticks(MS, [str(m) for m in MS])
    A.set_title("window shares (train = 0.5)"); A.set_xlabel("gap (ms)"); A.legend(fontsize=6)
    fig.suptitle("POST HOC: motion of P0001 (val) vs P0003 / P0010 (test), 6 train people as reference")
    fig.tight_layout()
    fd = a.fig_dir or a.out_dir
    os.makedirs(fd, exist_ok=True)
    fig.savefig(f"{fd}/motion_people.png", dpi=90)
    print("MOTION OK")


if __name__ == "__main__":
    main()
