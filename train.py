import os
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from tqdm import tqdm

import pytorch_lightning as pl
from pytorch_lightning import Trainer
import pytorch_lightning.callbacks as plc
from pytorch_lightning.loggers import TensorBoardLogger

import swanlab
from swanlab.integration.pytorch_lightning import SwanLabLogger
from core.callbacks.basic import RecoverCallback, GradientClip, NormalizerCallback, EMACallback
from pytorch_lightning.callbacks import ModelCheckpoint,ModelSummary

from core.datasets.data_interface import DInterface
from core.models.bfn_net import SBDDTrainLoop
from core.models.model_interface import MInterface
import logging
import warnings
from core.callbacks.validation_callback import ValidationCallback

warnings.filterwarnings("ignore", message="There is a swanlab experiment already in progress")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True



# logger
def get_logger(cfg):
    os.makedirs(cfg.accounting.swanlab_logdir, exist_ok=True)
    # TODO save code
    if cfg.debug:
        cfg.project_name = "debug"
        cfg.no_swan = True
    # mode选"cloud"、"local"、"offline"、"disabled"，默认设置为"cloud"。
    """
    cloud：将实验上传到云端。（公有云和私有化部署）
    offline：仅将实验数据保存到本地。
    local：不上传到云端，但会记录实验数据和一些可被swanlab watch打开的数据到本地。
    disabled：不上传也不记录。
    """
    swanlab_mode = "disabled" if cfg.no_swan else "cloud"
    swanlab_logger = SwanLabLogger(project=cfg.project_name, 
                                   logdir=cfg.accounting.swanlab_logdir,
                                   mode=swanlab_mode,
                                   experiment_name=f"{cfg.exp_name}_{cfg.revision}")
    return swanlab_logger

@hydra.main(version_base="1.3", config_path="configs", config_name="train_dna2mol")
def main(cfg: DictConfig):
    pl.seed_everything(cfg.seed, workers=True)
    swanlab_logger = get_logger(cfg)
    data_module = DInterface(cfg)
    # debug for dataset
    data_module.setup('fit')
    # train_loader = data_module.train_dataloader()
    # print(train_loader)
    # batch = next(iter(train_loader))
    # print("\n=== One batch summary ===")
    # print(batch[0]) # []
    # print(batch[1]) # [target]
    model = SBDDTrainLoop(config=cfg)
    ckpt_path = cfg.get("ckpt_path", None) 
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location=lambda storage, loc: storage)
        ckpt_state = ckpt['state_dict']
        model_state = model.state_dict()

        # Keep only parameters with matching names and shapes.
        filtered_state = {}
        dropped = []
        for k, v in ckpt_state.items():
            if k not in model_state:
                dropped.append((k, 'missing_in_model'))
                continue
            if model_state[k].shape != v.shape:
                dropped.append((k, f"shape {tuple(v.shape)} -> {tuple(model_state[k].shape)}"))
                continue
            filtered_state[k] = v

        if dropped:
            logging.warning(f"Dropping {len(dropped)} incompatible checkpoint params")
            for name, reason in dropped[:20]:
                logging.warning(f"  - {name}: {reason}")
            if len(dropped) > 20:
                logging.warning(f"  ... and {len(dropped)-20} more")

        missing, unexpected = model.load_state_dict(filtered_state, strict=False)
        if missing:
            logging.warning(f"Missing params after checkpoint load: {len(missing)}")
        if unexpected:
            logging.warning(f"Unexpected params after checkpoint load: {len(unexpected)}")
    callbacks=[
            ModelCheckpoint(
                monitor="loss",
                every_n_epochs=cfg.train.ckpt_freq,
                dirpath=cfg.accounting.checkpoint_dir,
                filename="epoch{epoch:02d}-vina{loss:.2f}",
                save_top_k=20,
                mode="min",
                auto_insert_metric_name=False,
                save_last=True,
            ),
            NormalizerCallback(normalizer_dict=cfg.data.normalizer_dict),
            ModelSummary(max_depth=2),
            # ValidationCallback(
            #     dataset=None,  # TODO: implement CrossDockGen & NewBenchmark
            #     atom_decoder=cfg.data.atom_decoder,
            #     atom_enc_mode=cfg.data.transform.ligand_atom_mode,
            #     atom_type_one_hot=False,
            #     single_bond=True,
            #     docking_config=cfg.docking_config,
            #     val_freq=4,
            #     # single_bond=cfg.evaluation.single_bond,  # TODO: check compatibility
            # )
            ]

    trainer = pl.Trainer(
        strategy='ddp_find_unused_parameters_true', # 并非每步都用到所有参数时必须\
        # strategy='ddp',
        default_root_dir=cfg.accounting.logdir, # 默认日志与checkpoint的根目录
        max_epochs=cfg.train.epochs,
        check_val_every_n_epoch=cfg.train.ckpt_freq,  # 每隔多少个 epoch 跑一次 validation_step
        devices=cfg.devices,
        logger=swanlab_logger,
        num_sanity_val_steps=cfg.get('num_sanity_val_steps', 0),  # 默认关闭 sanity val 以降低启动显存压力
        inference_mode=not cfg.test_only,
        callbacks = callbacks,
        # gradient_clip_val=1,

    )
    if not cfg.test_only:
        trainer.fit(model, data_module)
        # ckpt_path can be 'best', 'last', or a specific path
        trainer.test(model, data_module)
    else:
        trainer.test(model, data_module)

if __name__ == "__main__":
    main()