"""HOT3D action column v2 (experiment v4): all wearer motion signals per 30 fps step.

Same conventions as actions.py (v1): action2[t] = motion from raw row t to t+1, in CAMERA(t) axes
(camera = RGB 214-1 as stored: x right / y down / z forward); with frameskip 3 the model sees rows s, s+1, s+2.
A part is valid only if its signal is valid at t AND t+1 and t+1 - t <= 50 ms (parts that need camera(t) axes
also need the head at t). Invalid parts are 0 with flag 0; the last row of a recording is all 0.

action2 [66]:
   0:3   head (camera) translation, cm                        (= v1 action[0:3])
   3:6   head (camera) rotation, rotation vector, deg         (= v1 action[3:6])
   6:9   left wrist displacement, world motion in camera(t) axes, cm   (= v1 action[6:9])
   9:12  right wrist displacement, cm                         (= v1 action[9:12])
  12:15  left wrist rotation: R_w(t+1) R_w(t)^T (world) as a rotation vector, in camera(t) axes, deg
  15:18  right wrist rotation, deg
  18:38  left finger joint angles (UmeTrack joint_angles 0..19), change t -> t+1, deg
  38:58  right finger joint angles, change, deg
  58:60  eye gaze at t+1 (MPS general): eye-in-head direction in camera(t+1) axes, yaw = atan2(x, z),
         pitch = atan2(y, hypot(x, z)), deg  (a direction, not a change: gaze samples are 10 Hz, so 2 of 3 raw
         changes would be 0; the head part carries the head motion)
  60:66  flags: head, left wrist (position + rotation), right wrist, left fingers, right fingers, gaze
action2_valid [6] = action2[60:66].

UmeTrack joint_angles has 22 slots; the last 2 are always 0 in HOT3D (checked on all GT tables), so 20 per hand.

Usage (lewm env, short node with --constraint=ib):
  python hot3d_tools/actions_v2.py add <lance_dir> [--splits train,val,test,nogt]
  python hot3d_tools/actions_v2.py stats <lance_dir>
  python hot3d_tools/actions_v2.py selftest
"""
import argparse

import numpy as np

from actions import MAX_DT_S, compute_actions, mat_to_rotvec, pose7_to_Rt

DIM = 66
NJ = 20
FLAG0 = 60
PARTS = ["head", "left_wrist", "right_wrist", "left_fingers", "right_fingers", "gaze"]
# numeric dims of each part (for normalizers and variant masks); flag index = FLAG0 + part
PART_DIMS = {"head": list(range(0, 6)), "left_wrist": list(range(6, 9)) + list(range(12, 15)),
             "right_wrist": list(range(9, 12)) + list(range(15, 18)), "left_fingers": list(range(18, 38)),
             "right_fingers": list(range(38, 58)), "gaze": [58, 59]}
VARIANTS = {"none": [], "head": ["head"], "head_wrists": ["head", "left_wrist", "right_wrist"],
            "head_wrists_fingers": ["head", "left_wrist", "right_wrist", "left_fingers", "right_fingers"],
            "head_gaze": ["head", "gaze"], "all": PARTS}


def compute_actions_v2(t_sec, T_world_device, T_device_camera, head_valid, hand_wrist, hand_valid, hand_joints,
                       hand_joints_valid, gaze_dir_cam, gaze_valid, max_dt=MAX_DT_S):
    """One recording. hand_joints [T, 2*22] (or [T,2,22]), hand_joints_valid [T,2], gaze_dir_cam [T,3],
    gaze_valid [T]. Returns [T, 66] float32."""
    t = np.asarray(t_sec, np.float64).reshape(-1)
    T = len(t)
    out = np.zeros((T, DIM), np.float64)
    if T < 2:
        return out.astype(np.float32)
    v1 = compute_actions(t, T_world_device, T_device_camera, head_valid, hand_wrist, hand_valid, max_dt).astype(np.float64)
    out[:, 0:12] = v1[:, 0:12]
    out[:, FLAG0:FLAG0 + 3] = v1[:, 12:15]
    Rwd, _ = pose7_to_Rt(np.asarray(T_world_device, np.float64))
    Rdc, _ = pose7_to_Rt(np.asarray(T_device_camera, np.float64))
    Rwc = Rwd @ Rdc
    a, b = slice(0, T - 1), slice(1, T)
    RcT = np.swapaxes(Rwc[a], -1, -2)
    step_ok = np.diff(t) <= max_dt
    # wrist rotation (same validity as the wrist displacement = v1 flags)
    Rh, _ = pose7_to_Rt(np.asarray(hand_wrist, np.float64).reshape(T, 2, 7))
    for k in range(2):
        ok = out[a, FLAG0 + 1 + k] > 0.5
        dR = Rh[b, k] @ np.swapaxes(Rh[a, k], -1, -2)                  # world-frame change
        dRc = RcT @ dR @ Rwc[a]                                          # same rotation, camera(t) axes
        out[a, 12 + 3 * k:15 + 3 * k] = np.degrees(mat_to_rotvec(dRc)) * ok[:, None]
    # fingers
    J = np.asarray(hand_joints, np.float64).reshape(T, 2, -1)[..., :NJ]
    jv = np.asarray(hand_joints_valid).reshape(T, 2) > 0.5
    for k in range(2):
        ok = jv[a, k] & jv[b, k] & step_ok
        out[a, 18 + NJ * k:18 + NJ * (k + 1)] = np.degrees(J[b, k] - J[a, k]) * ok[:, None]
        out[a, FLAG0 + 3 + k] = ok
    # gaze direction at t+1 (eye-in-head, camera(t+1) axes)
    g = np.asarray(gaze_dir_cam, np.float64).reshape(T, 3)
    gv = np.asarray(gaze_valid).reshape(-1) > 0.5
    ok = gv[b] & step_ok
    x, y, z = g[b, 0], g[b, 1], g[b, 2]
    out[a, 58] = np.degrees(np.arctan2(x, z)) * ok
    out[a, 59] = np.degrees(np.arctan2(y, np.hypot(x, z))) * ok
    out[a, FLAG0 + 5] = ok
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)


COLS = ["episode_idx", "step_idx", "t_sec", "T_world_device", "T_device_camera", "head_valid", "hand_wrist",
        "hand_valid", "hand_joints", "hand_joints_valid", "gaze_dir_cam", "gaze_valid"]


def table_actions_v2(ds):
    tab = ds.to_table(columns=COLS)
    ep = np.asarray(tab["episode_idx"].to_pylist()).reshape(-1)
    st = np.asarray(tab["step_idx"].to_pylist()).reshape(-1)
    order = np.lexsort((st, ep))
    assert (order == np.arange(len(order))).all(), "rows are not in (episode, step) order"
    cols = {c: np.asarray(tab[c].to_pylist(), np.float64) for c in COLS[2:]}
    act = np.zeros((len(ep), DIM), np.float32)
    cuts = np.flatnonzero(np.diff(ep)) + 1
    for idx in np.split(np.arange(len(ep)), cuts):
        act[idx] = compute_actions_v2(*(cols[c][idx] for c in COLS[2:]))
    return act


def add(a):
    import lance
    import pyarrow as pa
    for split in a.splits.split(","):
        path = f"{a.lance_dir}/hot3d_{split}_fov{a.fov}.lance"
        ds = lance.dataset(path)
        if "action2" in ds.schema.names:
            print(f"{split}: already has action2, skip", flush=True)
            continue
        act = table_actions_v2(ds)
        # v1 parts must match the stored v1 column exactly
        v1 = np.asarray(ds.to_table(columns=["action"])["action"].to_pylist(), np.float32)
        assert np.array_equal(act[:, 0:12], v1[:, 0:12]) and np.array_equal(act[:, 60:63], v1[:, 12:15]), "v1 mismatch"
        new = pa.table({"action2": pa.FixedSizeListArray.from_arrays(pa.array(act.reshape(-1), pa.float32()), DIM),
                        "action2_valid": pa.FixedSizeListArray.from_arrays(
                            pa.array(act[:, FLAG0:].reshape(-1), pa.float32()), len(PARTS))})
        ds.add_columns(pa.RecordBatchReader.from_batches(new.schema, new.to_batches(max_chunksize=65536)))
        chk = np.asarray(lance.dataset(path).to_table(columns=["action2"])["action2"].to_pylist(), np.float32)
        assert np.array_equal(chk, act), "action2 read back differs"
        print(f"{split}: added action2 {act.shape}, valid " +
              " ".join(f"{p} {v:.3f}" for p, v in zip(PARTS, act[:, FLAG0:].mean(0))), flush=True)


def stats(a):
    import lance
    for split in a.splits.split(","):
        act = np.asarray(lance.dataset(f"{a.lance_dir}/hot3d_{split}_fov{a.fov}.lance").to_table(
            columns=["action2"])["action2"].to_pylist(), np.float32)
        print(f"== {split}: {len(act)} rows")
        for p_i, p in enumerate(PARTS):
            m = act[:, FLAG0 + p_i] > 0.5
            x = act[m][:, PART_DIMS[p]]
            if not m.any():
                print(f"  {p:14s} valid 0")
                continue
            print(f"  {p:14s} valid {m.mean():.3f}  mean|x| {np.abs(x).mean():.3f}  std {x.std():.3f}  "
                  f"p99|x| {np.percentile(np.abs(x), 99):.3f}  max|x| {np.abs(x).max():.2f}")


def _selftest():
    from actions import quat_to_mat
    T = 40
    t = np.arange(T) / 30.0
    t[25:] += 0.1                                      # one gap between rows 24 and 25
    Twd = np.tile([0, 0, 0, 1, 0, 0, 0], (T, 1)).astype(float)
    Tdc = Twd.copy()
    # camera fixed (identity); left wrist rotates 3 deg / frame about world z; right wrist fixed
    ang = np.radians(3.0) * np.arange(T)
    hw = np.zeros((T, 2, 7))
    hw[:, 0, 3], hw[:, 0, 6] = np.cos(ang / 2), np.sin(ang / 2)
    hw[:, 1, 3] = 1
    hv = np.ones(T); hav = np.ones((T, 2))
    J = np.zeros((T, 2, 22)); J[:, 1, 4] = np.radians(2.0) * np.arange(T)   # right finger joint 4: +2 deg / frame
    jv = np.ones((T, 2)); jv[10, 0] = 0
    # gaze 10 deg to the right of the optical axis (x right, z forward) and 5 deg down (y down)
    yaw, pit = np.radians(10.0), np.radians(5.0)
    d = np.array([np.sin(yaw) * np.cos(pit), np.sin(pit), np.cos(yaw) * np.cos(pit)])
    g = np.tile(d, (T, 1)); gv = np.ones(T); gv[30] = 0
    A = compute_actions_v2(t, Twd, Tdc, hv, hw.reshape(T, 14), hav, J.reshape(T, 44), jv, g, gv)
    assert np.allclose(A[0, 12:15], [0, 0, 3.0], atol=1e-6), A[0, 12:15]
    assert np.allclose(A[0, 15:18], 0)
    assert np.allclose(A[0, 38 + 4], 2.0, atol=1e-6) and np.allclose(A[0, 18:38], 0)
    assert A[9, 63] == 0 and A[10, 63] == 0 and A[11, 63] == 1, "left fingers invalid at 10"
    assert np.allclose(A[0, 58:60], [10.0, 5.0], atol=1e-6), A[0, 58:60]
    assert A[29, 65] == 0 and A[30, 65] == 1, "gaze invalid at 30 -> step 29 invalid"
    assert A[24].sum() == 0, "gap step must be all 0"
    assert A[-1].sum() == 0
    # rotation seen from a rotated camera: camera yawed 90 deg about world z -> world-z rotation stays about camera z
    q90 = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    Twd2 = np.tile(np.concatenate([[0, 0, 0], q90]), (T, 1))
    A2 = compute_actions_v2(t, Twd2, Tdc, hv, hw.reshape(T, 14), hav, J.reshape(T, 44), jv, g, gv)
    assert np.allclose(A2[0, 12:15], [0, 0, 3.0], atol=1e-6)
    # camera pitched 90 deg about world x: world z axis becomes camera -y (or +y) axis
    qx = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0])
    Twd3 = np.tile(np.concatenate([[0, 0, 0], qx]), (T, 1))
    A3 = compute_actions_v2(t, Twd3, Tdc, hv, hw.reshape(T, 14), hav, J.reshape(T, 44), jv, g, gv)
    Rx = quat_to_mat(qx)
    assert np.allclose(A3[0, 12:15], Rx.T @ [0, 0, 3.0], atol=1e-6), A3[0, 12:15]
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["add", "stats", "selftest"])
    ap.add_argument("lance_dir", nargs="?")
    ap.add_argument("--fov", type=int, default=110)
    ap.add_argument("--splits", default="train,val,test,nogt")
    a = ap.parse_args()
    {"add": add, "stats": stats, "selftest": lambda a: _selftest()}[a.cmd](a)
