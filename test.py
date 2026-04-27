import os
import pickle
import random
import torch

# 配置 —— 修改为你的路径
INDEX_PKL = "/root/project/ecust/g42mol/data/GatherPairData/index.pkl"
OUT_SPLIT = "/root/project/ecust/g42mol/data/GatherPairData/split.pt"
TEST_FRAC = 0.03
SEED = 42

def get_pdb_group(pocket_fn: str):
    if not pocket_fn:
        return None
    pf = pocket_fn.replace('\\', '/')
    if '/' in pf:
        return pf.split('/')[0]
    base = os.path.basename(pf)
    name = os.path.splitext(base)[0]
    if '_' in name:
        return name.split('_')[0]
    return name

def make_split(index_path=INDEX_PKL, out_path=OUT_SPLIT, test_frac=TEST_FRAC, seed=SEED, verbose=True):
    # load index (list of tuples)
    with open(index_path, 'rb') as f:
        index = pickle.load(f)

    # map group -> list of original indices
    groups = {}
    for idx, entry in enumerate(index):
        if not entry:
            continue
        pocket_fn = entry[0]
        grp = get_pdb_group(pocket_fn) or "UNKNOWN"
        groups.setdefault(grp, []).append(idx)

    group_keys = list(groups.keys())
    rnd = random.Random(seed)
    rnd.shuffle(group_keys)

    n_groups = len(group_keys)
    n_test_groups = max(1, int(round(n_groups * test_frac))) if n_groups > 1 else 0

    test_groups = set(group_keys[:n_test_groups])
    train_groups = set(group_keys[n_test_groups:])

    train_indices = []
    test_indices = []
    for g in train_groups:
        train_indices.extend(groups[g])
    for g in test_groups:
        test_indices.extend(groups[g])

    # sort indices (optional, keeps order deterministic)
    train_indices.sort()
    test_indices.sort()

    split = {
        "train": train_indices,
        "test": test_indices
    }

    torch.save(split, out_path)
    if verbose:
        print(f"Saved split to {out_path}")
        print("Groups total:", n_groups)
        print("Train groups:", len(train_groups), "-> train samples:", len(train_indices))
        print("Test groups:", len(test_groups), "-> test samples:", len(test_indices))
        print("Example test groups (first 10):", list(test_groups)[:10])

    return split

if __name__ == "__main__":
    make_split()