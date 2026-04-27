#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 .../docking/<PDB>/<ligand>/best_pose_<score>.sdf[.gz] 生成汇总 CSV：
列：PDB,ligand,r_i_docking_score
"""

from pathlib import Path
import argparse, csv, re, sys
from typing import Dict, Tuple

# 捕获文件名里的分数：best_pose_-6.61199.sdf 或 best_pose_-6.61199.sdf.gz
SCORE_PAT = re.compile(r"best_pose_([+-]?\d+(?:\.\d+)?)(?:\.sdf(?:\.gz)?)?$", re.IGNORECASE)

def scan_best_poses(root: Path) -> Dict[Tuple[str, str], str]:
    """
    返回 {(PDB, ligand): score_str}
    """
    results: Dict[Tuple[str, str], str] = {}

    # 同时匹配 .sdf 与 .sdf.gz
    candidates = list(root.rglob("best_pose_*.sdf")) + list(root.rglob("best_pose_*.sdf.gz"))
    if not candidates:
        print(f"[WARN] 未找到 best_pose_*.sdf[.gz] 于目录：{root}", file=sys.stderr)

    for p in sorted(candidates):
        m = SCORE_PAT.match(p.name)
        if not m:
            # 跳过无法解析分数的文件名
            continue
        score_str = m.group(1)

        # 假定目录结构为 .../docking/<PDB>/<ligand>/<file>
        try:
            ligand_dir = p.parent
            pdb_dir = ligand_dir.parent
            pdb = pdb_dir.name
            ligand = ligand_dir.name
        except Exception:
            print(f"[SKIP] 无法从路径解析 PDB/ligand：{p}", file=sys.stderr)
            continue

        key = (pdb, ligand)

        # 若同一目录出现多个 best_pose_*（极少见），保留分数更低（更好）的一条
        if key in results:
            try:
                if float(score_str) < float(results[key]):
                    results[key] = score_str
            except Exception:
                # 如果有非数字的情况，保持原值
                pass
        else:
            results[key] = score_str

    return results

def write_csv(results: Dict[Tuple[str, str], str], out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PDB", "ligand", "r_i_docking_score"])
        for (pdb, ligand), score in sorted(results.items()):
            w.writerow([pdb, ligand, score])

def main():
    ap = argparse.ArgumentParser(description="汇总 best_pose_<score>.sdf 到 CSV（PDB, ligand, r_i_docking_score）")
    ap.add_argument("root", help="docking 根目录或具体的 PDB/ligand 目录")
    ap.add_argument("-o", "--out", default="final_docking_results.csv", help="输出 CSV 路径（默认：当前目录）")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[ERR] 路径不存在：{root}", file=sys.stderr)
        sys.exit(1)

    # 如果给的是具体文件，也能处理：取其父级作为根
    if root.is_file():
        root = root.parent

    results = scan_best_poses(root)
    if not results:
        print("[WARN] 没有可写入的结果。", file=sys.stderr)
        sys.exit(1)

    out_csv = Path(args.out)
    write_csv(results, out_csv)
    print(f"[OK] 已写出：{out_csv.resolve()}  （共 {len(results)} 条）")

if __name__ == "__main__":
    main()
