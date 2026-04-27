#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path


def main() -> None:
    docking_root = Path("batch_runs_new/docking")
    link_paths = [p for p in docking_root.glob("*/*") if p.is_symlink()]

    converted = 0
    failed = 0

    for link in link_paths:
        try:
            target = link.resolve(strict=True)
            link.unlink()
            link.mkdir(parents=True, exist_ok=False)

            for item in target.iterdir():
                dst = link / item.name
                if item.is_dir():
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)

            converted += 1
        except Exception:
            failed += 1

    print(f"total_links={len(link_paths)}")
    print(f"converted={converted}")
    print(f"failed={failed}")


if __name__ == "__main__":
    main()
