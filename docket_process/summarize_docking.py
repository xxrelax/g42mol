#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

# 根目录与输出
DOCKING_ROOT = Path("/root/project/ecust/g42mol/batch_runs/docking")
SUMMARY_OUT  = Path("/root/project/ecust/g42mol/batch_runs/summary/docking_scores.csv")

def find_csvs(root: Path):
    # 查找所有 glide-dock_SP.csv
    return root.glob("*/*/glide-dock_SP.csv")

def read_one(csv_path: Path):
    """
    读取单个 glide-dock_SP.csv，返回列表[ {PDB, SMILES, title, r_i_docking_score}, ... ]
    兼容可能的列名大小写差异或备用列（glide-score等）。
    """
    rows = []
    pdb = csv_path.parents[1].name  # docking/<PDB>/<ligandId>/glide-dock_SP.csv
    with open(csv_path, newline="") as f:
        rdr = csv.DictReader(f)
        # 规范化列名（小写映射）
        cols = {k.lower(): k for k in rdr.fieldnames or []}
        def get(r, key):
            # 支持主备列名
            for cand in (
                key,
                key.lower(),
            ):
                if cand in r: 
                    return r[cand]
            # 允许某些备选字段名
            aliases = {
                "r_i_docking_score": ["r_i_docking_score", "r_i_glide_gscore", "glide_score", "docking_score"],
                "smiles": ["SMILES"],
                "title": ["title", "name"]
            }
            for a in aliases.get(key, []):
                if a in r: 
                    return r[a]
                if a.lower() in r:
                    return r[a.lower()]
            return ""
        for r in rdr:
            rows.append({
                "PDB": pdb,
                "SMILES": get(r, "SMILES"),
                "title": get(r, "title"),
                "r_i_docking_score": get(r, "r_i_docking_score"),
            })
    return rows

def main():
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for csv_file in find_csvs(DOCKING_ROOT):
        try:
            all_rows.extend(read_one(csv_file))
        except Exception as e:
            print(f"[WARN] 读取失败：{csv_file} -> {e}", file=sys.stderr)
    # 按 PDB、docking_score（数值升序）排序
    def score_val(x):
        try:
            return float(x.get("r_i_docking_score","inf"))
        except:
            return float("inf")
    all_rows.sort(key=lambda x: (x["PDB"], score_val(x)))

    # 写出
    with open(SUMMARY_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["PDB","SMILES","title","r_i_docking_score"])
        w.writeheader()
        w.writerows(all_rows)
    print(f"[OK] 汇总完成：{SUMMARY_OUT}（共 {len(all_rows)} 行）")

if __name__ == "__main__":
    main()
