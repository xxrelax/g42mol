#!/usr/bin/env python
"""
processed_data中的所有数据复制到docking中
"""
import os
import shutil
from pathlib import Path
from collections import defaultdict
import time

def main():
    processed_data_root = Path("batch_runs_new/docking/processed_data")
    docking_root = Path("batch_runs_new/docking")
    
    stats = {
        "total_proteins": 0,
        "total_pdb_entries": 0,
        "copied_to_existing": 0,
        "created_new_pdb": 0,
        "files_copied": 0,
        "dirs_created": 0,
        "skipped": 0,
        "errors": []
    }
    
    start_time = time.time()
    
    print("\n" + "="*70)
    print("开始复制processed_data到docking中...")
    print("="*70)
    
    # 遍历processed_data中的所有蛋白质目录
    for protein_dir in sorted(processed_data_root.iterdir()):
        if not protein_dir.is_dir():
            continue
        
        protein_name = protein_dir.name
        stats["total_proteins"] += 1
        
        if stats["total_proteins"] % 100 == 0:
            print(f"已处理 {stats['total_proteins']} 个蛋白质目录...")
        
        # 遍历每个蛋白质下的PDB子目录
        for pdb_dir in sorted(protein_dir.iterdir()):
            if not pdb_dir.is_dir():
                continue
            
            pdb_id = pdb_dir.name.upper()
            stats["total_pdb_entries"] += 1
            
            # 目标路径：docking/PDB_ID/蛋白质_PDB/
            target_pdb_root = docking_root / pdb_id
            
            # 如果docking中不存在该PDB目录，创建它
            if not target_pdb_root.exists():
                target_pdb_root.mkdir(parents=True, exist_ok=True)
                stats["created_new_pdb"] += 1
                stats["dirs_created"] += 1
            else:
                stats["copied_to_existing"] += 1
            
            # 创建子目录名称
            subdir_name = f"{protein_name}_{pdb_id}"
            target_protein_dir = target_pdb_root / subdir_name
            
            # 检查是否已存在
            if target_protein_dir.exists():
                stats["skipped"] += 1
                continue
            
            # 创建目标子目录
            try:
                target_protein_dir.mkdir(parents=True, exist_ok=True)
                stats["dirs_created"] += 1
            except Exception as e:
                stats["errors"].append(f"Failed to create dir {target_protein_dir}: {e}")
                continue
            
            # 复制pdb_dir中的所有文件
            try:
                for file in pdb_dir.iterdir():
                    if file.is_file():
                        target_file = target_protein_dir / file.name
                        shutil.copy2(file, target_file)
                        stats["files_copied"] += 1
            except Exception as e:
                stats["errors"].append(f"Failed to copy from {pdb_dir}: {e}")
    
    elapsed_time = time.time() - start_time
    
    # 打印统计信息
    print("\n" + "="*70)
    print("复制完成！")
    print("="*70)
    print(f"耗时: {elapsed_time:.2f} 秒")
    print(f"处理的蛋白质目录: {stats['total_proteins']}")
    print(f"处理的PDB条目: {stats['total_pdb_entries']}")
    print(f"已有PDB中添加数据: {stats['copied_to_existing']}")
    print(f"新创建的PDB目录: {stats['created_new_pdb']}")
    print(f"创建的子目录: {stats['dirs_created']}")
    print(f"复制的文件总数: {stats['files_copied']}")
    print(f"跳过的（已存在）: {stats['skipped']}")
    print(f"错误数: {len(stats['errors'])}")
    
    if stats['errors'][:5]:
        print("\n错误样例:")
        for err in stats['errors'][:5]:
            print(f"  - {err}")

if __name__ == "__main__":
    main()
