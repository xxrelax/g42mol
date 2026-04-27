#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 Glide 对接输出的 SDF/SDF.GZ 中选出全局最低分的 pose，
并保存为 best_pose_<score>.sdf

依赖：
  - RDKit     conda install -c conda-forge rdkit
  - tqdm（进度条）  pip install tqdm
"""

from pathlib import Path
from typing import Optional, Tuple, List
import argparse, gzip, sys, os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from rdkit import Chem

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

# 优先用 r_i_docking_score，找不到时退到 r_i_glide_gscore
SCORE_KEYS: Tuple[str, ...] = (
    "r_i_docking_score",
    "r_i_glide_gscore",
)

def _read_supplier(in_path: Path):
    """返回一个可迭代的 RDKit 分子读取器，兼容 .sdf 与 .sdf.gz。"""
    if str(in_path).endswith(".gz"):
        fh = gzip.open(str(in_path), "rb")
    else:
        fh = open(str(in_path), "rb")
    # sanitize=False 更稳（一些 pose 可能有结构瑕疵）
    return Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=False), fh

def pick_best_mol(in_path: Path):
    """
    在 in_path 中挑出分数最低的分子。
    返回 (best_mol, best_score)；若没有可用分数则 (None, None)。
    """
    suppl, fh = _read_supplier(in_path)
    best_mol = None
    best_score: Optional[float] = None
    try:
        for mol in suppl:
            if mol is None:
                continue
            props = mol.GetPropsAsDict(includePrivate=True, includeComputed=True)
            score = None
            for k in SCORE_KEYS:
                if k in props:
                    try:
                        score = float(str(props[k]))
                        break
                    except Exception:
                        pass
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score = score
                best_mol = mol
    finally:
        fh.close()
    return best_mol, best_score

def score_to_fname(score: Optional[float], decimals: int = 5) -> str:
    """把分数格式化为适合文件名的字符串。"""
    if score is None:
        return "NA"
    s = f"{score:.{decimals}f}"
    return s

def write_single_sdf(mol: Chem.Mol, out_path: Path):
    w = Chem.SDWriter(str(out_path))
    w.write(mol)
    w.close()

def process_file(in_path: Path) -> Tuple[Path, Optional[float], str, bool]:
    """
    处理单个 SDF 文件：挑出最低分并写成 best_pose_<score>.sdf
    返回 (path, score, message, ok)
    """
    try:
        mol, score = pick_best_mol(in_path)
        if mol is None:
            msg = f"[SKIP] {in_path} -> 未找到可用分数字段 {SCORE_KEYS}"
            return in_path, None, msg, False
        out_name = f"best_pose_{score_to_fname(score)}.sdf"
        out_path = in_path.with_name(out_name)
        write_single_sdf(mol, out_path)
        msg = f"[OK] {in_path} -> {out_path.name} (score={score})"
        return in_path, score, msg, True
    except Exception as e:
        return in_path, None, f"[ERR ] 处理失败：{in_path} -> {e}", False

def find_targets(root: Path) -> List[Path]:
    """
    在目录下查找目标文件：
    - glide-dock_SP_lib.sdf
    - glide-dock_SP_lib.sdf.gz
    """
    files = []
    files += list(root.rglob("glide-dock_SP_lib.sdf"))
    files += list(root.rglob("glide-dock_SP_lib.sdf.gz"))
    return files

def expand_inputs(paths: List[str]) -> List[Path]:
    """把输入的路径（文件或目录）展开成待处理的 SDF 文件列表"""
    tasks: List[Path] = []
    for pstr in paths:
        p = Path(pstr)
        if not p.exists():
            print(f"[WARN] 路径不存在：{p}", file=sys.stderr)
            continue
        if p.is_file():
            tasks.append(p)
        else:
            targets = find_targets(p)
            if not targets:
                print(f"[WARN] 未在目录下找到 glide-dock_SP_lib.sdf[.gz]：{p}", file=sys.stderr)
                continue
            tasks.extend(sorted(targets))
    return tasks

def main():
    ap = argparse.ArgumentParser(description="Pick lowest docking score pose and save as best_pose_<score>.sdf")
    ap.add_argument("paths", nargs="+", help="SDF 文件或目录（目录将递归查找 glide-dock_SP_lib.sdf[.gz]）")
    ap.add_argument("--no-progress", action="store_true", help="关闭进度条显示")
    ap.add_argument("--jobs", "-j", type=int, default=max(1, mp.cpu_count() - 1),
                    help="并行进程数（默认：CPU核数-1，至少1）")
    args = ap.parse_args()

    tasks = expand_inputs(args.paths)
    if not tasks:
        sys.exit(1)

    # 防止负值或0
    jobs = max(1, args.jobs)

    any_ok = False
    if jobs == 1:
        # 串行路径（便于调试）
        iterator = tasks if args.no_progress else tqdm(tasks, desc="Processing", unit="file")
        for f in iterator:
            _, _, msg, ok = process_file(f)
            print(msg if ok else msg, file=sys.stderr if not ok else sys.stdout)
            any_ok = any_ok or ok
    else:
        # 并行：每个文件一个任务
        pbar = None if args.no_progress else tqdm(total=len(tasks), desc=f"Processing (j={jobs})", unit="file")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            future_map = {ex.submit(process_file, f): f for f in tasks}
            try:
                for fut in as_completed(future_map):
                    path, score, msg, ok = fut.result()
                    (print if ok else lambda *a, **k: print(*a, **k, file=sys.stderr))(msg)
                    any_ok = any_ok or ok
                    if pbar is not None:
                        pbar.update(1)
            except KeyboardInterrupt:
                # 尽力优雅中断
                for fut in future_map:
                    fut.cancel()
                raise
            finally:
                if pbar is not None:
                    pbar.close()

    sys.exit(0 if any_ok else 1)

if __name__ == "__main__":
    # 建议在 Linux/Mac 保持默认，在 Windows 上强制 spawn
    if os.name == "nt":
        mp.set_start_method("spawn", force=True)
    main()
