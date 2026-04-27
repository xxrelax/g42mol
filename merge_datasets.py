#!/usr/bin/env python
"""
python -m code.train --data_dir data --fusion_mode middle --output_dir outputs_middle_balanced --device 7 --epochs 15 --batch_size 16 --train_sampling weighted --loss_fn focal --focal_gamma 2.0 --class_weighting inverse_sqrt_freq --label_smoothing 0.0 --print_cm --eval_ablation
- docking：已对接的结果（PDB_ID/蛋白质ID/对接结果）
- processed_data：蛋白质和PDB结构（蛋白质ID/PDB_ID/结构文件）

python -m code.train --data_dir data --fusion_mode middle --output_dir outputs_middle_balanced --device 7 --epochs 15 --batch_size 16 --train_sampling weighted --loss_fn focal --focal_gamma 2.0 --class_weighting inverse_sqrt_freq --label_smoothing 0.0 --print_cm --eval_ablationprocessed_data中的结构文件复制到docking中的对应目录
"""
import os
import shutil
from pathlib import Path
from collections import defaultdict

def main():
    processed_data_root = Path("batch_runs_new/docking/processed_data")
    docking_root = Path("batch_runs_new/docking")
    
    stats = {
        "total_proteins": 0,
        "total_pdb_entries": 0,
        "copied_to_existing_pdb": 0,
        "created_new_pdb_dirs": 0,
        "files_copied": 0,
        "mapping": defaultdict(list)
    }
    
    # 遍历processed_data中的所有蛋白质目录
    for protein_dir in sorted(processed_data_root.iterdir()):
        if not protein_dir.is_dir():
            continue
        
        protein_name = protein_dir.name
        stats["total_proteins"] += 1
        
        # 遍历每个蛋白质下的PDB子目录
        for pdb_dir in sorted(protein_dir.iterdir()):
            if not pdb_dir.is_dir():
                continue
            
            pdb_id = pdb_dir.name.upper()
            stats["total_pdb_entries"] += 1
            
            # 目标路径：docking/PDB_ID/蛋白质_PDB/
            target_pdb_root = docking_root / pdb_id
            
            if target_pdb_root.exists():
                # PDB目录已存在，创建蛋白质_PDB子目录
                subdir_name = f"{protein_name}_{pdb_id}"
                target_protein_dir = target_pdb_root / subdir_name
                
                if not target_protein_dir.exists():
                    target_protein_dir.mkdir(exist_ok=True)
                    stats["created_new_pdb_dirs"] += 1
                
                # 复制pdb_dir中的所有文件
                for file in pdb_dir.iterdir():
                    if file.is_file():
                        target_file = target_protein_dir / file.name
                        try:
                            shutil.copy2(file, target_file)
                            stats["files_copied"] += 1
                        except Exception as e:
                            print(f"  ✗ Error copying {file.name}: {e}")
                
                stats["mapping"][pdb_id].append(protein_name)
                stats["copied_to_existing_pdb"] += 1
            else:
                # PDB目录不存在，创建新目录
                target_pdb_root.mkdir(exist_ok=True)
                subdir_name = f"{protein_name}_{pdb_id}"
                target_protein_dir = target_pdb_root / subdir_name
                target_protein_dir.mkdir(exist_ok=True)
                
                # 复制所有文件
                for file in pdb_dir.iterdir():
                    if file.is_file():
                        target_file = target_protein_dir / file.name
                        try:
                            shutil.copy2(file, target_file)
                            stats["files_copied"] += 1
                        except Exception as e:
                            pass
                
                stats["mapping"][pdb_id].append(protein_name)
    
    # 打印统计信息
    print("\n" + "="*70)
    print("数据集融合完成！")
    print("="*70)
    print(f"处理的蛋白质目录: {stats['total_proteins']}")
    print(f"处理的PDB条目: {stats['total_pdb_entries']}")
    print(f"已有PDB目录中添加数据: {stats['copied_to_existing_pdb']}")
    print(f"新创建的PDB目录: {stats['created_new_pdb_dirs']}")
    print(f"复制的文件总数: {stats['files_copied']}")
    print(f"新增PDB ID总数: {len([p for p in stats['mapping'].values() if p])}")
    
    print("\n" + "="*70)
    print("样例映射（前10个PDB ID）:")
    print("="*70)
    for pdb_id, proteins in sorted(list(stats['mapping'].items())[:10]):
        print(f"{pdb_id:6s}: {len(proteins):4d} 个蛋白质")
        if proteins[:3]:
            for p in proteins[:3]:
                print(f"         - {p}")
        if len(proteins) > 3:
            print(f"         - ... 还有 {len(proteins) - 3} 个")

if __name__ == "__main__":
    main()
