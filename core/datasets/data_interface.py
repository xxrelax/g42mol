from functools import partial
import inspect
import importlib
import os
import pickle as pkl
import random
import numpy as np

from omegaconf import DictConfig
import pytorch_lightning as pl
import torch
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset

from core.datasets.pl_data import FOLLOW_BATCH
from core.datasets.dna_mol_dataset import DnaMolDataset

def _filter_to_init_kwargs(cls, kwargs: dict) -> dict:
    """只保留数据集 __init__ 接受的参数；如含 **kwargs 则直接放行（去掉 None）。"""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    # __init__(..., **kwargs) -> 不过滤，只去掉 None
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in kwargs.items() if v is not None}
    allowed = {k for k in params if k != "self"}
    return {k: v for k, v in kwargs.items() if (k in allowed and v is not None)}


def _instantiate_hydra(obj):
    """若值是 Hydra 的 _target_ 规范，则尝试实例化；否则原样返回。"""
    if isinstance(obj, DictConfig) and "_target_" in obj:
        try:
            from hydra.utils import instantiate
        except Exception as e:
            raise RuntimeError(
                "检测到 Hydra _target_ 规范，但未能导入 hydra.utils.instantiate 。"
            ) from e
        return instantiate(obj)
    return obj


class DInterface(pl.LightningDataModule):
    def __init__(self, config=None):
        super().__init__()
        self.config = config
        self.num_workers = config.dataset.num_workers
        self.dataset_name = config.dataset.data_model_name
        self.batch_size = config.dataset.batch_size

        # 加载数据集类
        self.load_data_module()

        # 加载蛋白划分（train/val/test by index）
        # 【修改】split_path 支持从 config 读取，否则使用默认值
        split_path = config.dataset.get("split_path", "/root/project/merged_meta_final/split_by_name.pt")
        self.split = torch.load(split_path)
        # 只保留真正用来索引的 key，过滤掉 meta 等
        self.index_splits = {
            k: v for k, v in self.split.items() if k in ("train", "val", "test")
        }

        # collate 时要忽略的 key
        self.collate_exclude_keys = ["ligand_nbh_list"]

    # ----------------- PL 生命周期 -----------------
    def setup(self, stage=None):
        # split_by_name.pt 里保存的是 (pocket_path, ligand_path) 元组列表，不是整数索引。
        # 先把所有样本合并成一个主数据集，再把各个 split 映射回这个主数据集里的位置。
        all_samples = []
        seen_samples = set()
        for split_name in ("train", "val", "test"):
            for sample in self.index_splits.get(split_name, []):
                sample = tuple(sample)
                if sample in seen_samples:
                    continue
                seen_samples.add(sample)
                all_samples.append(sample)

        ds = self.instancialize(split=None, data=all_samples)
        sample_to_idx = {sample: idx for idx, sample in enumerate(ds.data)}

        # 检查索引是否越界
        # for name, idxs in self.index_splits.items():
        #     mx = int(max(idxs))
        #     mn = int(min(idxs))
        #     print(name, "len=", len(idxs), "min=", mn, "max=", mx, "vs ds_len=", len(ds))
        #     assert mn >= 0 and mx < len(ds), f"{name} 索引越界: [{mn}, {mx}] vs len={len(ds)}"

        self.dataset = ds

        subsets = {
            k: Subset(self.dataset, indices=[sample_to_idx[tuple(sample)] for sample in v])
            for k, v in self.index_splits.items()
        }

        lmdb_available_idx = None
        if getattr(self.dataset, "reader", None) is not None:
            _ = len(self.dataset.reader)  # ensure DB connection and key cache
            lmdb_available_idx = {
                int(k.decode()) for k in self.dataset.reader.keys
            }

            def _filter_missing(indices, split_name):
                kept = [i for i in indices if i in lmdb_available_idx]
                dropped = len(indices) - len(kept)
                if dropped > 0:
                    print(f"[LMDB Filter] {split_name}: dropped {dropped} missing samples")
                return kept

            subsets = {
                k: Subset(self.dataset, indices=_filter_missing(v.indices, k))
                for k, v in subsets.items()
            }

        # train_subset = subsets["train"]
        # orig_indices = train_subset.indices  # 原始 index 列表

        # # 跳过前 10 个样本
        # new_indices = orig_indices[:10]

        # self.trainset = Subset(train_subset.dataset, new_indices)
        self.trainset = subsets["train"]

        # ------------------ Val: 每个 pocket 只保留一个样本 ------------------
        # 如果 split 里没有 'val'，就用 'test' 作为 val
        # 【修改】index_splits 中的值是 (path, path) 元组列表，需要先映射到整数索引
        if "val" in self.index_splits:
            raw_val_samples = self.index_splits["val"]
        else:
            raw_val_samples = self.index_splits["test"]

        raw_val_indices = [sample_to_idx[tuple(sample)] for sample in raw_val_samples]
        if lmdb_available_idx is not None:
            raw_val_indices = [i for i in raw_val_indices if i in lmdb_available_idx]

        seen_pockets = set()
        unique_val_idx = []

        for idx in raw_val_indices:
            data = self.dataset[idx]
            # Use parent folder name as pocket id to avoid absolute-path prefix collapse.
            pocket_id = os.path.basename(os.path.dirname(data.dna_filename))
            if pocket_id in seen_pockets:
                continue
            seen_pockets.add(pocket_id)
            unique_val_idx.append(idx)

        print(f"Val 原始样本数: {len(raw_val_indices)}, 按 pocket 去重后: {len(unique_val_idx)}")

        self.valset = Subset(self.dataset, indices=unique_val_idx[:10])

        # ------------------ Test: 保持原样 ------------------
        # 【修改】同样需要将元组样本映射到整数索引
        test_samples = self.index_splits["test"]
        test_indices = [sample_to_idx[tuple(sample)] for sample in test_samples]
        if lmdb_available_idx is not None:
            test_indices = [i for i in test_indices if i in lmdb_available_idx][:5]
        self.testset = Subset(self.dataset, indices=test_indices[:10])

        # collate 时要忽略的 key
        self.collate_exclude_keys = ["ligand_nbh_list"]

    def train_dataloader(self):
        return DataLoader(
            self.trainset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=False,
            follow_batch=FOLLOW_BATCH,
            exclude_keys=self.collate_exclude_keys,
        )

    def val_dataloader(self):
        val_batch_size = self.config.dataset.get('val_batch_size', max(1, self.batch_size))
        return DataLoader(
            self.valset,
            batch_size=val_batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            follow_batch=FOLLOW_BATCH,
            exclude_keys=self.collate_exclude_keys,
        )

    def test_dataloader(self, batch_size=None):
        if not batch_size:
            batch_size = self.config.dataset.get('test_batch_size', self.batch_size)
        return DataLoader(
            self.testset,
            batch_size=batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=False,
            drop_last=False,
            follow_batch=FOLLOW_BATCH,
            exclude_keys=self.collate_exclude_keys,
        )

    def loader_sampling(self):
        """用于可视化/采样，一个一个样本地迭代 val/test。"""
        return DataLoader(
            self.valset,
            batch_size=1,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            drop_last=False,
            follow_batch=FOLLOW_BATCH,
            exclude_keys=self.collate_exclude_keys,
        )

    # ----------------- 数据集加载 & 实例化 -----------------
    def load_data_module(self):
        """根据 config.dataset.data_model_name 动态导入数据集类。"""
        name = self.dataset_name
        camel_name = "".join([i.capitalize() for i in name.split("_")])
        try:
            # 假设你的包结构是 datasets/<name>.py 里有 class <CamelName>
            # 如果这个文件在别的 package 里，需要改 __package__ 或直接写全路径
            self.data_module = getattr(
                importlib.import_module("." + name, package=__package__), camel_name
            )
        except Exception:
            raise ValueError(
                f"Invalid Dataset File Name or Invalid Class Name data.{name}.{camel_name}"
            )

    def instancialize(self, split, **other_args):
        """
        使用 self.config.dataset 的参数实例化数据集类。
        你可以通过 other_args 覆盖默认配置。
        """
        ds_cfg = self.config.dataset
        kwargs = dict(ds_cfg)
        kwargs.update(other_args)
        kwargs["split"] = split  # 目前你用 Subset 切，所以这里传 None 即可

        # Hydra 对象实例化
        for k, v in list(kwargs.items()):
            kwargs[k] = _instantiate_hydra(v)

        # 只保留 __init__ 接受的参数
        kwargs = _filter_to_init_kwargs(self.data_module, kwargs)
        return self.data_module(**kwargs)
