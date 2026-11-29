"""Aria MPS eye gaze -> per-frame columns of the HOT3D Lance tables (30 fps rows, stream 214-1).

Source (HOT3D toolkit, data_loaders/AriaDataProvider.py, get_eye_gaze / _get_gaze_vector_reprojection):
  frame TIME_CODE ns -> DEVICE_TIME ns (vrs convert_from_timecode_to_device_time_ns), gaze samples are in
  DEVICE_TIME (tracking_timestamp); gaze 3D point in CPF = get_eyegaze_point_at_depth(yaw, pitch, depth or 1.0);
  T_camera_cpf = T_device_camera(CAD).inverse() @ T_device_cpf  ("We use CAD value ... factory calibration would lead
  to less accurate EyeGaze reprojection"). We do the same, but take the NEAREST gaze sample ourselves and keep it only
  if |dt| <= 50 ms (otherwise invalid). The toolkit prefers personalized gaze; here GENERAL is the main signal and
  personalized is stored too, for a later check.
  The stored pinhole frames are undistorted in the same camera frame as the fisheye (no extra rotation), so the
  camera-frame point is projected with the stored K (224 px, not rotated).

Columns added (0 where invalid, per the Lance no-NaN rule; always check the flags):
  gaze_ypd [3]      general: yaw (rad, CPF), pitch (rad, CPF), depth (m; 0 if the sample had none -> 1 m used)
  gaze_dir_cam [3]  general: unit vector from the camera to the gaze point at that depth, camera frame
  gaze_px [2]       general: projection into the stored 224 px pinhole frame (u, v); may lie outside the image
  gaze_valid        1 if a general sample is within 50 ms of the frame
  gaze_in_image     1 if valid and the projection is in front of the camera and inside [0, 224)
  gaze_dt_ms        frame minus sample time (ms) of the general sample used (0 if none)
  gaze_p_ypd [3], gaze_p_px [2], gaze_p_valid       the same for personalized gaze

Usage:
  extract (hot3d env, PYTHONPATH=<hot3d>/hot3d):  python hot3d_tools/gaze.py extract <seq_dir> <assets> <out.npz>
  add     (lewm env):  python hot3d_tools/gaze.py add <lance_dir> <gaze_npz_dir> [--splits train,val,test,nogt]
  stats   (lewm env):  python hot3d_tools/gaze.py stats <lance_dir>
  fig     (lewm env):  python hot3d_tools/gaze.py fig <lance_dir> figs/gaze_check.png
"""
import argparse
import json
import math
import os

import numpy as np

MAX_DT_NS = 50_000_000
SIZE, FOV = 224, 110.0
GEN, PER = "general_eye_gaze.csv", "personalized_eye_gaze.csv"


def nearest(sample_ns, query_ns):
    """index of the nearest sample for each query, and query - sample (ns)."""
    j = np.clip(np.searchsorted(sample_ns, query_ns), 1, len(sample_ns) - 1)
    left = sample_ns[j - 1]
    right = sample_ns[j]
    j = np.where(np.abs(query_ns - left) <= np.abs(right - query_ns), j - 1, j)
    return j, query_ns - sample_ns[j]


def extract(a):
    from dataset_api import Hot3dDataProvider
    from data_loaders.loader_object_library import load_object_library
    from projectaria_tools.core import mps
    from projectaria_tools.core.sensor_data import TimeDomain
    from projectaria_tools.core.stream_id import StreamId

    RGB = StreamId("214-1")
    p = Hot3dDataProvider(sequence_folder=a.seq, object_library=load_object_library(object_library_folderpath=a.assets),
                          mano_hand_model=None)
    dev = p.device_data_provider
    ts = np.array(dev.get_sequence_timestamps(RGB), dtype=np.int64)
    dts = np.array([dev._timestamp_convert(int(t), TimeDomain.TIME_CODE, TimeDomain.DEVICE_TIME) for t in ts], np.int64)
    calib = dev.get_device_calibration()
    label = dev.get_image_stream_label(RGB)
    T_cam_cpf = (calib.get_transform_device_sensor(label, True).inverse() @ calib.get_transform_device_cpf()).to_matrix()
    f = (SIZE / 2) / math.tan(math.radians(FOV / 2))
    c = (SIZE - 1) / 2
    out = dict(timestamps_ns=ts, device_ns=dts, T_cam_cpf_cad=T_cam_cpf)
    # online extrinsics (what the stored image was undistorted with), for a check of the CAD choice only
    T_cam_cpf_on = []
    for t in ts[:: max(1, len(ts) // 20)]:
        Tdc, _ = dev.get_online_camera_calibration(RGB, timestamp_ns=int(t))
        T_cam_cpf_on.append((Tdc.inverse() @ calib.get_transform_device_cpf()).to_matrix())
    out["T_cam_cpf_online_sub"] = np.array(T_cam_cpf_on)
    for name, key in [(GEN, ""), (PER, "p_")]:
        path = f"{a.seq}/mps/eye_gaze/{name}"
        T = len(ts)
        ypd, dirc, px = np.zeros((T, 3), np.float32), np.zeros((T, 3), np.float32), np.zeros((T, 2), np.float32)
        valid, inimg, dtms = np.zeros(T, np.float32), np.zeros(T, np.float32), np.zeros(T, np.float32)
        n = 0
        if os.path.exists(path):
            g = mps.read_eyegaze(path)
            n = len(g)
        if n >= 2:
            g_ns = np.array([int(e.tracking_timestamp.total_seconds() * 1e6) * 1000 for e in g], np.int64)
            order = np.argsort(g_ns, kind="stable")
            g = [g[i] for i in order]
            g_ns = g_ns[order]
            j, dt = nearest(g_ns, dts)
            ok = np.abs(dt) <= MAX_DT_NS
            for i in np.flatnonzero(ok):
                e = g[j[i]]
                d = e.depth if (e.depth and np.isfinite(e.depth) and e.depth > 0) else 0.0
                if not (np.isfinite(e.yaw) and np.isfinite(e.pitch)):
                    continue
                pc = np.asarray(mps.get_eyegaze_point_at_depth(e.yaw, e.pitch, d or 1.0)).reshape(3)
                pk = T_cam_cpf[:3, :3] @ pc + T_cam_cpf[:3, 3]
                ypd[i] = (e.yaw, e.pitch, d)
                dirc[i] = pk / np.linalg.norm(pk)
                valid[i] = 1
                dtms[i] = dt[i] / 1e6
                if pk[2] > 1e-6:
                    u, v = f * pk[0] / pk[2] + c, f * pk[1] / pk[2] + c
                    px[i] = (u, v)
                    inimg[i] = float(-0.5 <= u < SIZE - 0.5 and -0.5 <= v < SIZE - 0.5)
        out.update({f"gaze_{key}ypd": ypd, f"gaze_{key}px": px, f"gaze_{key}valid": valid, f"gaze_{key}n": n})
        if not key:
            out.update(gaze_dir_cam=dirc, gaze_in_image=inimg, gaze_dt_ms=dtms)
    np.savez_compressed(a.out, **out)
    print(f"SAVED {a.out}: {len(ts)} frames, general n={out['gaze_n']} valid {out['gaze_valid'].mean():.3f} "
          f"in-image {out['gaze_in_image'].mean():.3f}, personalized n={out['gaze_p_n']} valid {out['gaze_p_valid'].mean():.3f}",
          flush=True)


COLS = ["gaze_ypd", "gaze_dir_cam", "gaze_px", "gaze_valid", "gaze_in_image", "gaze_dt_ms",
        "gaze_p_ypd", "gaze_p_px", "gaze_p_valid"]


def table_gaze(ds, gdir):
    tab = ds.to_table(columns=["episode_idx", "step_idx", "t_sec", "recording"])
    ep = np.asarray(tab["episode_idx"].to_pylist()).reshape(-1)
    st = np.asarray(tab["step_idx"].to_pylist()).reshape(-1)
    order = np.lexsort((st, ep))
    assert (order == np.arange(len(order))).all(), "rows are not in (episode, step) order"
    t_sec = np.asarray(tab["t_sec"].to_pylist(), np.float64).reshape(-1)
    rec = np.asarray(tab["recording"].to_pylist()).reshape(-1)
    out = {c: None for c in COLS}
    cuts = np.flatnonzero(np.diff(ep)) + 1
    for idx in np.split(np.arange(len(ep)), cuts):
        r = str(rec[idx[0]])
        assert (rec[idx] == r).all()
        g = np.load(f"{gdir}/{r}.npz")
        ts = g["timestamps_ns"]
        assert len(ts) == len(idx), f"{r}: {len(ts)} gaze rows vs {len(idx)} table rows"
        err = np.abs((ts - ts[0]) / 1e9 - t_sec[idx]).max()
        assert err < 1e-4, f"{r}: t_sec mismatch {err}"
        for c in COLS:
            v = g[c].astype(np.float32)
            if out[c] is None:
                out[c] = np.zeros((len(ep),) + v.shape[1:], np.float32)
            out[c][idx] = v
    return out


def add(a):
    import lance
    import pyarrow as pa
    for split in a.splits.split(","):
        path = f"{a.lance_dir}/hot3d_{split}_fov{a.fov}.lance"
        ds = lance.dataset(path)
        if "gaze_valid" in ds.schema.names:
            print(f"{split}: already has gaze columns, skip", flush=True)
            continue
        cols = table_gaze(ds, a.gaze_dir)
        arr = {}
        for c, v in cols.items():
            assert np.isfinite(v).all(), c
            arr[c] = (pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), pa.float32()), v.shape[1])
                      if v.ndim == 2 else pa.array(v, pa.float32()))
        new = pa.table(arr)
        ds.add_columns(pa.RecordBatchReader.from_batches(new.schema, new.to_batches(max_chunksize=65536)))
        ds = lance.dataset(path)
        back = ds.to_table(columns=COLS)
        for c in COLS:
            assert np.array_equal(np.asarray(back[c].to_pylist(), np.float32).reshape(cols[c].shape), cols[c]), c
        print(f"{split}: added gaze ({len(cols['gaze_valid'])} rows), general valid {cols['gaze_valid'].mean():.3f} "
              f"in-image {cols['gaze_in_image'].mean():.3f}, personalized valid {cols['gaze_p_valid'].mean():.3f}",
              flush=True)


def stats(a):
    import lance
    res = {}
    for split in a.splits.split(","):
        ds = lance.dataset(f"{a.lance_dir}/hot3d_{split}_fov{a.fov}.lance")
        t = ds.to_table(columns=["recording", "gaze_valid", "gaze_in_image", "gaze_p_valid", "gaze_dt_ms", "gaze_px",
                                 "gaze_p_px", "gaze_ypd"])
        rec = np.asarray(t["recording"].to_pylist())
        v = np.asarray(t["gaze_valid"].to_pylist(), bool)
        pv = np.asarray(t["gaze_p_valid"].to_pylist(), bool)
        ii = np.asarray(t["gaze_in_image"].to_pylist(), bool)
        dt = np.abs(np.asarray(t["gaze_dt_ms"].to_pylist()))
        px = np.asarray(t["gaze_px"].to_pylist())
        ppx = np.asarray(t["gaze_p_px"].to_pylist())
        d = np.asarray(t["gaze_ypd"].to_pylist())[:, 2]
        per_rec = {r: float(v[rec == r].mean()) for r in np.unique(rec)}
        both = v & pv
        res[split] = dict(rows=int(len(v)), valid=float(v.mean()), in_image=float(ii.mean()),
                          in_image_of_valid=float(ii[v].mean()) if v.any() else 0.0, personalized_valid=float(pv.mean()),
                          dt_ms_median=float(np.median(dt[v])) if v.any() else None,
                          dt_ms_max=float(dt[v].max()) if v.any() else None,
                          depth_zero_share=float((d[v] == 0).mean()) if v.any() else None,
                          general_vs_personalized_px_median=float(np.median(np.linalg.norm(px[both] - ppx[both], axis=1)))
                          if both.any() else None,
                          recordings=len(per_rec), recordings_without_gaze=[r for r, x in per_rec.items() if x == 0],
                          recordings_valid_below_0_9={r: round(x, 3) for r, x in per_rec.items() if 0 < x < 0.9})
        print(split, json.dumps(res[split], indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def fig(a):
    import lance
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io import BytesIO
    from PIL import Image
    ds = lance.dataset(f"{a.lance_dir}/hot3d_val_fov{a.fov}.lance")
    t = ds.to_table(columns=["recording", "gaze_valid", "gaze_in_image", "gaze_px", "gaze_p_px", "gaze_p_valid",
                             "gaze_dt_ms", "gaze_ypd"])
    rec = np.asarray(t["recording"].to_pylist())
    v = np.asarray(t["gaze_valid"].to_pylist(), bool)
    ii = np.asarray(t["gaze_in_image"].to_pylist(), bool)
    px = np.asarray(t["gaze_px"].to_pylist())
    ppx = np.asarray(t["gaze_p_px"].to_pylist())
    pv = np.asarray(t["gaze_p_valid"].to_pylist(), bool)
    rng = np.random.default_rng(0)
    pick = rng.choice(np.flatnonzero(ii), 8, replace=False)
    imgs = ds.take(sorted(pick.tolist()), columns=["pixels"]).to_pylist()
    pick = np.sort(pick)
    fig = plt.figure(figsize=(16, 9.5))
    for k, (i, im) in enumerate(zip(pick, imgs)):
        ax = fig.add_subplot(3, 4, k + 1)
        x = im["pixels"]
        img = np.asarray(Image.open(BytesIO(x if isinstance(x, (bytes, bytearray)) else bytes(x))))
        # display only: rotate 90 deg cw; a point (u, v) moves to (H-1-v, u)
        ax.imshow(np.rot90(img, -1))
        u, w = px[i]
        ax.plot(SIZE - 1 - w, u, "o", ms=12, mfc="none", mec="lime", mew=2, label="general")
        if pv[i]:
            ax.plot(SIZE - 1 - ppx[i, 1], ppx[i, 0], "+", ms=12, color="magenta", mew=2, label="personalized")
        ax.set_title(f"{rec[i]} row {i}", fontsize=8)
        ax.axis("off")
        if k == 0:
            ax.legend(fontsize=7, loc="lower left")
    ax = fig.add_subplot(3, 4, 9)
    ax.hist(np.abs(np.asarray(t["gaze_dt_ms"].to_pylist()))[v], bins=50)
    ax.set_xlabel("|frame - gaze sample| (ms), valid rows")
    ax.set_title("time to nearest general sample", fontsize=9)
    ax = fig.add_subplot(3, 4, 10)
    hb = np.zeros((SIZE, SIZE))
    q = px[ii].astype(int)
    np.add.at(hb, (q[:, 0], q[:, 1]), 1)  # hb[u, v]
    ax.imshow(np.rot90(hb.T, -1) ** 0.5, cmap="magma")
    ax.set_title(f"gaze density in image (upright), in-image {ii[v].mean():.2f} of valid", fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(3, 4, 11)
    both = v & pv
    ax.hist(np.linalg.norm(px[both] - ppx[both], axis=1), bins=60, range=(0, 30))
    ax.set_xlabel("general vs personalized (px, 224 image)")
    ax.set_title("general vs personalized", fontsize=9)
    ax = fig.add_subplot(3, 4, 12)
    d = np.asarray(t["gaze_ypd"].to_pylist())[:, 2][v]
    ax.hist(d[d > 0], bins=60, range=(0, 3))
    ax.set_xlabel("gaze depth (m)")
    ax.set_title(f"depth (0 / missing: {(d == 0).mean():.2f})", fontsize=9)
    fig.suptitle(f"Eye gaze (MPS general) on val frames: valid {v.mean():.3f}; frames rotated 90 deg cw for display",
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("saved", a.out)


def _selftest():
    s = np.array([0, 100, 200, 300], np.int64)
    j, dt = nearest(s, np.array([-10, 49, 51, 150, 350], np.int64))
    assert j.tolist() == [0, 0, 1, 1, 3] and dt.tolist() == [-10, 49, -49, 50, 50], (j, dt)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("seq"); e.add_argument("assets"); e.add_argument("out")
    for name in ("add", "stats", "fig"):
        s = sp.add_parser(name)
        s.add_argument("lance_dir")
        if name == "add":
            s.add_argument("gaze_dir")
        if name in ("stats", "fig"):
            s.add_argument("out", nargs="?" if name == "stats" else None, default=None)
        s.add_argument("--splits", default="train,val,test,nogt")
        s.add_argument("--fov", type=int, default=110)
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"extract": extract, "add": add, "stats": stats, "fig": fig, "selftest": lambda a: _selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
