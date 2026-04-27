#!/usr/bin/env python
import os
import shutil
from pathlib import Path
from collections import defaultdict

def main():
    processed_data_root = Path("batch_runs_new/docking/processed_data")
    docking_root = Path("batch_runs_new/docking")
    
    stats = {
        "total_protein_dirs": 0,
        "total_pdb_dirs": 0,
        "copied_files": 0,
        "skipped": [],
        "created_links": defaultdict(list)
    }
    
    for protein_dir in sorted(processed_data_root.iterdir()):
        if not protein_dir.is_dir():
            continue
        
        stats["total_protein_dirs"] += 1
        
        for pdb_dir in sorted(protein_dir.iterdir()):
            if not pdb_dir.is_dir():
                continue
            
            pdb_id = pdb_dir.name.upper()
            stats["total_pdb_dirs"] += 1
            
            target_pdb_root = docking_root / pdb_id
            
            if target_pdb_root.exists():
                for file in pdb_dir.iterdir():
                    if file.is_file():
                        target_file = target_pdb_root / file.name
                        try:
                            shutil.copy2(file, target_file)
                            stats["copied_files"] += 1
                        except Exception as e:
                            pass
                
                stats["created_links"][pdb_id].append(protein_dir.name)
            else:
                stats["skipped"].append(f"{pdb_id} ({protein_dir.name})")
    
    print("\n" + "="*60)
    print("统计信息:")
    print("="*60)
    print(f"蛋白质目录总数: {stats['total_protein_dirs']}")
    print(f"PDB子目录总数: {stats['total_pdb_dirs']}")
    print(f"已复制文件数: {stats['copied_files']}")
    print(f"跳过的PDB目录数: {len(stats['skipped'])}")
    
    if stats['skipped'][:5]:
        print("\n跳过的PDB目录样例:")
        for skip in stats['skipped'][:5]:
            print(f"  - {skip}")

if __name__ == "__main__":
    main()
