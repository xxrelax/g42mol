# -*- coding: utf-8 -*-
import os
import sys
import pickle
import lmdb
import numpy as np
import multiprocessing as mp

from pathlib import Path
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

# 项目路径
sys.path.append("/root/project/ecust/g42mol/")

from core.datasets.data import PDBDNA, parse_sdf_file
from core.datasets.pl_data import DNALigandData, torchify_dict
import core.utils.transformers as trans
from torch_geometric.transforms import Compose


def _resolve_path(path_like, raw_path):
    """Resolve sample paths to absolute paths."""
    path_str = str(path_like)
    if os.path.isabs(path_str):
        return path_str

    # Prefer resolving relative paths against dataset root, then cwd fallback.
    candidate = os.path.join(raw_path, path_str)
    if os.path.exists(candidate):
        return candidate
    return os.path.abspath(path_str)


def _build_data_item(pocket_path, ligand_path):
    """Build one DNALigandData sample in-process (non-LMDB path)."""
    pocket_dict = PDBDNA(pocket_path).to_dict_atom()
    pos_key = "dna_pos" if "dna_pos" in pocket_dict else "pos"
    if pocket_dict[pos_key].shape[0] == 0:
        raise ValueError(f"no atoms in {pocket_path}")

    ligand_dict = parse_sdf_file(ligand_path)
    data = DNALigandData.from_dna_ligand_dicts(
        dna_dict=torchify_dict(pocket_dict),
        ligand_dict=torchify_dict(ligand_dict),
    )
    data.dna_filename = pocket_path
    data.ligand_filename = ligand_path
    return data


# ============================================================
# 单样本构建函数（给多进程用）
# ============================================================
def _build_one_sample(args):
    """
    args = (idx, pocket_path, ligand_path)
    【修改】增加检查逻辑，跳过含 Br/I/Si 的配体
    """
    idx, pocket_path, ligand_path = args
    try:
        # ---------- 1) 解析 DNA / pocket ----------
        pocket_dict = PDBDNA(pocket_path).to_dict_atom()
        pos_key = "dna_pos" if "dna_pos" in pocket_dict else "pos"
        if pocket_dict[pos_key].shape[0] == 0:
            return idx, None, f"no atoms in {pocket_path}"

        # ---------- 2) 解析配体 ----------
        ligand_dict = parse_sdf_file(ligand_path)
        
        # parse_sdf_file already rejects ligands containing Br/B/I/Si
        # ---------- 3) 组装 DNALigandData ----------
        data = DNALigandData.from_dna_ligand_dicts(
            dna_dict=torchify_dict(pocket_dict),
            ligand_dict=torchify_dict(ligand_dict),
        )
        data.dna_filename = pocket_path
        data.ligand_filename = ligand_path

        # ---------- 4) 序列化 ----------
        data_dict = data.to_dict()
        data_bytes = pickle.dumps(data_dict)

        return idx, data_bytes, None

    except Exception as e:
        return idx, None, f"{pocket_path} / {ligand_path}: {repr(e)}"


# ============================================================
# LMDB 读取器
# ============================================================
class DBReader:
    def __init__(self, path) -> None:
        self.path = path
        self.db = None
        self.keys = None
        self.key_set = None

    def _connect_db(self):
        """
        建立只读 LMDB 连接
        """
        assert self.db is None, "A connection has already been opened."
        self.db = lmdb.open(
            self.path,
            map_size=10 * (1024 * 1024 * 1024),  # 10GB
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.db.begin() as txn:
            self.keys = list(txn.cursor().iternext(values=False))
            self.key_set = set(self.keys)

    def _close_db(self):
        if self.db is not None:
            self.db.close()
        self.db = None
        self.keys = None
        self.key_set = None

    def __del__(self):
        if self.db is not None:
            self._close_db()

    def __len__(self):
        if self.db is None:
            self._connect_db()
        return len(self.keys)

    def __getitem__(self, idx):
        if self.db is None:
            self._connect_db()
        key = str(idx).encode()
        data_bytes = self.db.begin().get(key)
        if data_bytes is None:
            raise KeyError(f"LMDB sample key not found: {idx}")
        data_dict = pickle.loads(data_bytes)
        data = DNALigandData(**data_dict)
        data.id = idx
        # DNA 侧坐标检查（字段名根据你的 DNALigandData 决定）
        assert hasattr(data, "dna_pos") and data.dna_pos.size(0) > 0
        return data

    def has_index(self, idx: int) -> bool:
        if self.db is None:
            self._connect_db()
        return str(idx).encode() in self.key_set


# ============================================================
# 主数据集
# ============================================================
class DnaMolDataset(Dataset):
    def __init__(self, raw_path, data=None, transform=None, emb_path=None, heavy_only=False, use_lmdb=True):
        """
        raw_path:
          /root/project/ecust/g42mol/data/GatherPairData
        data:
          样本列表，每个元素至少包含 (pocket_path, ligand_path)
        """
        super().__init__()
        self.raw_path = raw_path.rstrip("/")
        self.data = self._normalize_data(data)
        self.use_lmdb = use_lmdb
        # e.g. GatherPairData_final.lmdb
        self.processed_path = os.path.join(
            self.raw_path,
            os.path.basename(self.raw_path) + "_final.lmdb",
        )

        # ---------- 特征变换 ----------
        protein_featurizer = trans.FeaturizeDNAAtom()

        # transform 参数如果是一个 config，里面可能有 ligand_atom_mode
        if transform is not None and hasattr(transform, "ligand_atom_mode"):
            ligand_featurizer = trans.FeaturizeLigandAtom(transform.ligand_atom_mode)
        else:
            # 假设 FeaturizeLigandAtom 有默认模式
            ligand_featurizer = trans.FeaturizeLigandAtom()

        self.transform = Compose([
            protein_featurizer,
            ligand_featurizer,
        ])

        self.reader = None
        if self.use_lmdb:
            if not os.path.exists(self.processed_path):
                print(f"{self.processed_path} does not exist, begin processing data")
                self._process()

            self.reader = DBReader(self.processed_path)

    def _normalize_data(self, data):
        if data is None:
            return []

        normalized = []
        for item in data:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise ValueError(f"Each sample must contain at least (pocket_path, ligand_path), got: {item}")
            normalized.append((item[0], item[1]))
        return normalized

    # ----------------- LMDB 构建（多进程） -----------------
    def _process(self, num_workers: int = 32, commit_interval: int = 1000):
        if num_workers is None:
            num_workers = max(1, mp.cpu_count() - 1)

        tasks = []
        for idx, item in enumerate(self.data):
            pocket_path, ligand_path = item
            pocket_path = _resolve_path(pocket_path, self.raw_path)
            ligand_path = _resolve_path(ligand_path, self.raw_path)
            tasks.append((idx, pocket_path, ligand_path))

        print(f"Total used samples to process: {len(tasks)}, using {num_workers} workers")

        env = lmdb.open(
            self.processed_path,
            map_size=10 * (1024 ** 3),
            create=True,
            subdir=False,
            readonly=False,
        )

        num_skipped = 0
        num_written = 0
        txn = env.begin(write=True, buffers=True)

        try:
            with mp.Pool(processes=num_workers) as pool:
                for idx, data_bytes, err in tqdm(
                    pool.imap_unordered(_build_one_sample, tasks, chunksize=32),
                    total=len(tasks),
                    desc="Building LMDB",
                ):
                    if data_bytes is None:
                        num_skipped += 1
                        if err is not None:
                            print(f"[Skip {num_skipped}] {err}")
                        continue

                    key = str(idx).encode()
                    txn.put(key, data_bytes)
                    num_written += 1

                    if num_written % commit_interval == 0:
                        txn.commit()
                        txn = env.begin(write=True, buffers=True)

            txn.commit()
        finally:
            env.close()

        print(f"Finished LMDB build. Written: {num_written}, skipped: {num_skipped}")
    # ----------------- PyTorch Dataset 接口 -----------------
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pocket_path, ligand_path = self.data[idx]
        pocket_path = _resolve_path(pocket_path, self.raw_path)
        ligand_path = _resolve_path(ligand_path, self.raw_path)

        if self.reader is not None:
            data = self.reader[idx]
            data.dna_filename = pocket_path
            data.ligand_filename = ligand_path
        else:
            data = _build_data_item(pocket_path, ligand_path)

        if self.transform is not None:
            data = self.transform(data)
        return data


# ============================================================
# 简单测试
# ============================================================
if __name__ == "__main__":
    ds_root = "/root/project/ecust/g42mol/data/GatherPairData"
    dataset = DnaMolDataset(ds_root, data=[], transform=None, use_lmdb=False)
    print("Dataset length:", len(dataset))
    print("Dataset is ready; pass a data list to fetch samples.")
