"""Experiment v4 (egocentric view forecasting with all wearer motion signals): split + action transform.

Split (user, 2026-11-29): the 7 GT training participants of the old train+val tables; hold out ONE whole person as
val (rule: the median-size participant by frames -> P0001, 16 recordings); train on the other 6. Test is unchanged
(P0003 + P0010, the old test table) and is NOT used until the user says so.

Rows live in the old Lance tables "train" and "val"; v4 works on their concatenation (train rows first, then val
rows), "cat rows". DINOv2 features (dinov2s_all: emb_train + emb_val, stride 1) concatenate the same way.

Action: action2 (actions_v2.py, 66 per raw row). Normalizer: z-score of every numeric dim with mean/std over the
v4-TRAIN rows where that part is valid; flags stay 0/1; invalid parts are put back to exactly 0; then the variant
keeps only its parts (and their flags). Variants: none, head, head_wrists, head_wrists_fingers, head_gaze, all.
"""
import os

import numpy as np
import torch

from actions_v2 import DIM, FLAG0, PART_DIMS, PARTS, VARIANTS

VAL_PERSON = "P0001"
TEST_PEOPLE = ("P0003", "P0010")
TABLES = ("train", "val")
TABLES_NOGT = ("train", "val", "nogt")   # v4b: + the 62 no-GT recordings (P0004 P0005 P0008 P0016 P0020) -> train
FOV = 110
# Evaluation split (user OK for the single v4 test run, 2026-11-29). "val" (default): eval person = P0001, tables
# train + val. "test": eval people = P0003 + P0010 from the old test table, appended AFTER train + val, so every
# train / val cat-row index (normalizers, probes, thresholds, training) is unchanged. Training never uses "test".
SPLIT = os.environ.get("V4_SPLIT", "val")
assert SPLIT in ("val", "test")
EVAL_PEOPLE = TEST_PEOPLE if SPLIT == "test" else (VAL_PERSON,)
EVAL_TABLES = TABLES + (("test",) if SPLIT == "test" else ())


def load_cat(lance_dir, columns, tables=TABLES):
    """Concatenate columns of the old train + val (+ nogt) tables. Returns dict of numpy arrays + 'table' +
    'table_row'. nogt rows come LAST, so the train/val cat-row indices are the same with or without them."""
    import lance
    out = {c: [] for c in columns}
    tab_id, tab_row = [], []
    for k, s in enumerate(tables):
        t = lance.dataset(f"{lance_dir}/hot3d_{s}_fov{FOV}.lance").to_table(columns=columns)
        n = t.num_rows
        for c in columns:
            out[c].append(np.asarray(t[c].to_pylist()))
        tab_id.append(np.full(n, k)); tab_row.append(np.arange(n))
    out = {c: np.concatenate(v) for c, v in out.items()}
    out["table"], out["table_row"] = np.concatenate(tab_id), np.concatenate(tab_row)
    return out


def person_of(rec):
    return np.array([str(r).split("_")[0] for r in np.asarray(rec).reshape(-1)])


def split_masks(rec):
    """bool masks over cat rows: v4 train (6 people) and v4 val (VAL_PERSON)."""
    p = person_of(rec)
    if SPLIT == "val":
        assert not np.isin(p, TEST_PEOPLE).any()
        val = p == VAL_PERSON
        return ~val, val
    ev = np.isin(p, TEST_PEOPLE)
    return ~ev & (p != VAL_PERSON), ev     # test mode: train = the same 6 people; "val_mask" = the test people


def episodes(table, ep):
    """list of index arrays (cat rows), one per recording, in order."""
    key = np.asarray(table) * 10_000 + np.asarray(ep).reshape(-1)
    cuts = np.flatnonzero(np.diff(key)) + 1
    return np.split(np.arange(len(key)), cuts)


def action2_norm(act, train_mask):
    """mean/std [66] from valid v4-train rows of each part (flags: mean 0, std 1)."""
    mean, std = np.zeros(DIM, np.float32), np.ones(DIM, np.float32)
    for i, p in enumerate(PARTS):
        m = train_mask & (act[:, FLAG0 + i] > 0.5)
        d = PART_DIMS[p]
        mean[d] = act[m][:, d].mean(0)
        std[d] = np.maximum(act[m][:, d].std(0, ddof=1), 1e-6)
    return mean, std


class ActionTransformV2:
    """per raw row [.., 66] -> normalized, masked, variant-selected [.., 66] (torch)."""

    def __init__(self, mean, std, variant):
        assert variant in VARIANTS, variant
        self.mean, self.std = torch.as_tensor(mean).float(), torch.as_tensor(std).float()
        keep = torch.zeros(DIM)
        part_mask = torch.zeros(len(PARTS), DIM)
        for i, p in enumerate(PARTS):
            part_mask[i, PART_DIMS[p]] = 1
        for p in VARIANTS[variant]:
            i = PARTS.index(p)
            keep[PART_DIMS[p]] = 1
            keep[FLAG0 + i] = 1
        self.keep, self.part_mask, self.variant = keep, part_mask, variant

    def __call__(self, x):
        x = torch.nan_to_num(x.float(), 0.0)
        sh = x.shape
        a = x.reshape(-1, DIM).clone()
        flags = a[:, FLAG0:].clone()
        a = (a - self.mean.to(a.device)) / self.std.to(a.device)
        valid_dims = flags @ self.part_mask.to(a.device)            # 1 on numeric dims of valid parts
        a[:, :FLAG0] = a[:, :FLAG0] * valid_dims[:, :FLAG0]
        a[:, FLAG0:] = flags
        a = a * self.keep.to(a.device)
        return a.reshape(sh)


def _selftest():
    rng = np.random.default_rng(0)
    act = rng.normal(size=(100, DIM)).astype(np.float32) * 3 + 1
    act[:, FLAG0:] = 1
    act[:10, FLAG0 + 1] = 0
    act[:10, PART_DIMS["left_wrist"]] = 0
    m, s = action2_norm(act, np.ones(100, bool))
    assert np.allclose(m[FLAG0:], 0) and np.allclose(s[FLAG0:], 1)
    assert np.isclose(m[6], act[10:, 6].mean(), atol=1e-5)
    tf = ActionTransformV2(m, s, "all")
    y = tf(torch.from_numpy(act)).numpy()
    assert np.allclose(y[:10, PART_DIMS["left_wrist"]], 0) and np.allclose(y[:10, FLAG0 + 1], 0)
    assert abs(y[10:, 6].mean()) < 1e-4
    y = ActionTransformV2(m, s, "head_gaze")(torch.from_numpy(act)).numpy()
    keep = PART_DIMS["head"] + PART_DIMS["gaze"] + [FLAG0, FLAG0 + 5]
    assert np.allclose(np.delete(y, keep, axis=1), 0) and not np.allclose(y[:, keep], 0)
    assert np.allclose(ActionTransformV2(m, s, "none")(torch.from_numpy(act)).numpy(), 0)
    print("v4 SELFTEST OK")


if __name__ == "__main__":
    _selftest()
