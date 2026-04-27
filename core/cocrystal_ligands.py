#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import argparse
from pathlib import Path
from collections import defaultdict

# 常见需要排除的“非配体”类别：水、常见离子、小溶剂、常见修饰氨基酸等
EXCLUDE_RESNAMES = {
    # 水
    "HOH", "WAT", "H2O",
    # 单/多原子离子 & 常见盐/缓冲剂/溶剂
    "NA", "CL", "K", "ZN", "MG", "MN", "CA", "CU", "FE", "CO", "NI", "CD",
    "BR", "I", "F",
    "SO4", "PO4", "CO3", "NO3", "SCN", "ACY", "ACT", "FMT", "EDO", "GOL",
    "PEG", "PGE", "TRS", "MES", "HEP", "CIT",
    # 常见氨基酸修饰（有时以HET记录出现）
    "MSE", "SEP", "TPO", "PTR", "CSD", "KCX", "CSO", "CSX",
}

DEFAULT_MIN_HEAVY_ATOMS = 6  # 认为是“配体”的最小重原子数

def parse_pdb_for_ligands(pdb_path: Path, min_heavy_atoms: int):
    """
    返回该 PDB 中的配体信息列表：
    每个元素为 dict：{resname, chain, resseq, icode, heavy_atoms}
    仅统计 HETATM 残基，且排除 EXCLUDE_RESNAMES，并要求重原子数≥min_heavy_atoms
    """
    group_counts = defaultdict(int)  # key: (resname, chainID, resSeq, iCode) -> heavy_atom_count

    try:
        with pdb_path.open("r", errors="ignore") as f:
            for line in f:
                if not line.startswith("HETATM"):
                    continue

                # PDB 固定列宽
                resname = line[17:20].strip()
                chain = line[21:22].strip()
                resseq = line[22:26].strip()
                icode = line[26:27].strip()
                element = line[76:78].strip().upper() if len(line) >= 78 else ""

                if resname in EXCLUDE_RESNAMES:
                    continue

                # 统计重原子（忽略氢）
                if element != "H":
                    key = (resname, chain, resseq, icode)
                    group_counts[key] += 1
    except Exception as e:
        print(f"[WARN] 读取失败：{pdb_path} ({e})")

    ligands = []
    for (resname, chain, resseq, icode), heavy_cnt in group_counts.items():
        if heavy_cnt >= min_heavy_atoms:
            ligands.append({
                "resname": resname,
                "chain": chain or "",
                "resseq": resseq,
                "icode": icode or "",
                "heavy_atoms": heavy_cnt,
            })
    return ligands


def main():
    parser = argparse.ArgumentParser(
        description="遍历目录，判断哪些 PDB 含有共结晶化合物（排除水/离子/修饰AA，小分子需≥N个重原子）"
    )
    parser.add_argument(
        "--root",
        type=str,
        default="/root/project/ecust/g42mol/data/g4DNA_PDB/pdb_downloads",
        help="pdb_downloads 目录路径",
    )
    parser.add_argument(
        "--min_heavy_atoms",
        type=int,
        default=DEFAULT_MIN_HEAVY_ATOMS,
        help=f"判定为‘配体’所需的最小重原子数（默认{DEFAULT_MIN_HEAVY_ATOMS}）",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="cocrystal_ligands.csv",
        help="结果导出 CSV 文件名",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERROR] 目录不存在：{root}")
        return

    pdb_files = sorted([p for p in root.glob("*.pdb") if p.is_file()])
    if not pdb_files:
        print(f"[WARN] 目录下未找到 .pdb 文件：{root}")
        return

    results = []
    has_ligand_ids = []

    for pdb_path in pdb_files:
        ligs = parse_pdb_for_ligands(pdb_path, args.min_heavy_atoms)
        pdb_id = pdb_path.stem.lower()
        if ligs:
            has_ligand_ids.append(pdb_id)
            for lig in ligs:
                results.append({
                    "pdb_id": pdb_id,
                    "resname": lig["resname"],
                    "chain": lig["chain"],
                    "resseq": lig["resseq"],
                    "icode": lig["icode"],
                    "heavy_atoms": lig["heavy_atoms"],
                    "pdb_file": str(pdb_path),
                })
        else:
            results.append({
                "pdb_id": pdb_id,
                "resname": "",
                "chain": "",
                "resseq": "",
                "icode": "",
                "heavy_atoms": 0,
                "pdb_file": str(pdb_path),
            })

    # 打印简要报告
    print("====== 含共结晶配体的 PDB ID ======")
    if has_ligand_ids:
        print(", ".join(has_ligand_ids))
    else:
        print("(无)")

    # 导出 CSV 明细
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pdb_id", "resname", "chain", "resseq", "icode", "heavy_atoms", "pdb_file"],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\n明细已导出：{args.csv}")
    print("说明：若某行 resname 为空且 heavy_atoms=0，表示该 PDB 未检测到符合条件的配体。")


if __name__ == "__main__":
    main()
