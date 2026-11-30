import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from module import SIGReg
from utils import get_column_normalizer, get_hot3d_action_transform, get_img_preprocessor, SaveCkptCallback


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]  

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output

class MultiSubset(torch.utils.data.Dataset):
    """Several swm datasets, each restricted to a list of clip indices, as one dataset (keeps swm's batched
    __getitems__ per table)."""

    def __init__(self, parts):
        import numpy as np
        self.parts = parts                                     # [(dataset, idx list)]
        self.cum = np.cumsum([0] + [len(i) for _, i in parts])

    def __len__(self):
        return int(self.cum[-1])

    def _loc(self, i):
        import numpy as np
        k = int(np.searchsorted(self.cum, i, side="right") - 1)
        return k, self.parts[k][1][i - self.cum[k]]

    def __getitem__(self, i):
        k, j = self._loc(i)
        return self.parts[k][0][j]

    def __getitems__(self, indices):
        out = [None] * len(indices)
        groups = {}
        for pos, i in enumerate(indices):
            k, j = self._loc(i)
            groups.setdefault(k, []).append((pos, j))
        for k, lst in groups.items():
            res = self.parts[k][0].__getitems__([j for _, j in lst])
            for (pos, _), r in zip(lst, res):
                out[pos] = r
        return out


def load_hot3d_v4(cfg):
    """Experiment v4b LeWM pilot: the 11-person v4 split. Tables train + val + nogt (old HOT3D tables), every clip of
    the held-out person (P0001) removed; 50 ms rule as v3. Input = action2 (66 per raw row; loaded under the name
    'action' so swm stacks it by frameskip), normalized with the SAME stats as the 11p DINOv2 predictors (v4.json),
    variant mask applied; no-GT wrist/finger parts are already flagged missing in action2."""
    import json
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "hot3d_tools"))
    from v4 import ActionTransformV2, person_of
    from hot3d_tools.windows import swm_valid_indices
    from stable_pretraining import data as dt
    h = cfg.data.hot3d
    norm = json.load(open(h.v4.norm_json))
    tf_act = dt.transforms.WrapTorchTransform(
        ActionTransformV2(np.array(norm["action_mean"]), np.array(norm["action_std"]), h.action_variant),
        source="action", target="action")
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    parts, first = [], None
    for tab in h.v4.tables:
        kw = {k: (list(v) if isinstance(v, list) else v) for k, v in dataset_cfg.items()}   # swm keeps the lists
        ds = swm.data.load_dataset(f"hot3d_{tab}_fov110.lance", transform=None, cache_dir=cache_dir, **kw)
        ds._cache["action"] = ds._cache["action2"]           # the model input is action2
        del ds._cache["action2"]
        ds._keys.remove("action2")
        ds._update_fetch_columns()
        assert ds.get_dim("action") == 66
        rec = np.asarray(ds.get_col_data("recording")).reshape(-1)
        keep = swm_valid_indices(ds, ds.get_col_data("t_sec"), max_dt=h.max_dt)
        ep_person = np.array([person_of([rec[off]])[0] for off in ds.offsets])
        keep = [i for i in keep if ep_person[ds.clip_indices[i][0]] != h.v4.exclude_person]
        ds.transform = spt.data.transforms.Compose(
            get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size), tf_act)
        print(f"v4 {tab}: {len(keep)}/{len(ds)} clips kept (50 ms rule, without {h.v4.exclude_person}); "
              f"people {sorted(set(ep_person) - {h.v4.exclude_person})}", flush=True)
        parts.append((ds, keep))
        first = first or ds
    print(f"v4 total {sum(len(k) for _, k in parts)} clips; action variant {h.action_variant}", flush=True)
    return MultiSubset(parts), first


@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################
    hot3d = cfg.data.get("hot3d")
    if hot3d and hot3d.get("v4"):
        split_source, dataset = load_hot3d_v4(cfg)
        with open_dict(cfg):
            cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")
    else:
        split_source = load_default(cfg)
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        split_source, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )
    return run_rest(cfg, train_set, val_set, rnd_gen)


def load_default(cfg):
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    hot3d = cfg.data.get("hot3d")
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            if hot3d and col == "action":
                # valid-rows-only normalizer + action variant (none / head / head_hands)
                transforms.append(get_hot3d_action_transform(dataset, hot3d.action_variant))
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    split_source = dataset
    if hot3d:
        # RULE: skip clips whose raw frames contain a time step > 50 ms
        from hot3d_tools.windows import swm_valid_indices
        keep = swm_valid_indices(dataset, dataset.get_col_data("t_sec"), max_dt=hot3d.max_dt)
        print(f"hot3d: {len(keep)}/{len(dataset)} clips pass the {hot3d.max_dt * 1000:.0f} ms rule; "
              f"action variant {hot3d.action_variant}", flush=True)
        split_source = torch.utils.data.Subset(dataset, keep)
    return split_source


def run_rest(cfg, train_set, val_set, rnd_gen):
    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    # workers start one at a time (~35 s each, spawn + heavy imports): keep the val loader small
    val_loader_cfg = {**cfg.loader, "num_workers": cfg.get("val_num_workers", cfg.loader.num_workers)}
    val = torch.utils.data.DataLoader(val_set, **val_loader_cfg, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    resume = cfg.get("resume_from")       # Lightning last.ckpt of an earlier job: full state (epoch, optimizer, LR)
    if resume:
        print(f"RESUME from {resume} (full state)", flush=True)
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=resume if resume else (ckpt_path if ckpt_path.exists() else None),
        weights_only=False if resume else True,
    )

    manager()
    return


if __name__ == "__main__":
    run()
