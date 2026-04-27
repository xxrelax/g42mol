#!/usr/bin/env python
"""
False because False 
processed_data中的数据通过符号链接添加到docking中
"""
import os
from pathlib import Path
from collections import defaultdict

def main():
    processed_data_root = Path("batch_runs_new/docking/processed_data")
    docking_root = Path("batch_runs_new/docking")
    
    stats = {
        "total_proteins": 0,
        "total_pdb_entries": 0,
        "linked_to_existing": 0,
        "created_new_pdb": 0,
        "links_created": 0,
        "errors": []
    }
    
    for protein_dir in sorted(processed_data_root.iterdir()):
        if not protein_dir.is_dir():
            continue
        
        protein_name = protein_dir.name
        stats["total_proteins"] += 1
        
        for pdb_dir in sorted(protein_dir.iterdir()):
            if not pdb_dir.is_dir():
                continue
            
            pdb_id = pdb_dir.name.upper()
            stats["total_pdb_entries"] += 1
            
            target_pdb_root = docking_root / pdb_id
            
            if not target_pdb_root.exists():
                target_pdb_root.mkdir(exist_ok=True, parents=True)
                stats["created_new_pdb"] += 1
            else:
                stats["linked_to_existing"] += 1
            
            # 创建符号链接目录
            subdir_name = f"{protein_name}_{pdb_id}"
            link_path = target_pdb_root / subdir_name
            
            if not link_path.exists():
                try:
                    # 创建相对符号链接
                    rel_path = os.path.relpath(pdb_dir, target_pdb_root)
                    os.symlink(rel_path, link_path)
                    stats["links_created"] += 1
                except Exception as e:
                    stats["errors"].append(f"{subdir_name}: {str(e)}")
    
    print("\n" + "="*70)
    print("符号链接融合完成！")
    print("="*70)
    print(f"处理的蛋白质目录: {stats['total_proteins']}")
    print(f"处理的PDB条目: {stats['total_pdb_entries']}")
    print(f"创建的符号链接: {stats['links_created']}")
    print(f"已有PDB目录: {stats['linked_to_existing']}")
    print(f"新创建的PDB目录: {stats['created_new_pdb']}")
    print(f"错误数: {len(stats['errors'])}")
    
    if stats['errors'][:5]:
        print("\n错误样例:")
        for err in stats['errors'][:5]:
            print(f"  - {err}")

if __name__ == "__main__":
    main()
