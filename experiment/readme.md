# Task
给定DNA结构，生成能够与之配对的光控分子

<img src="image-6.png" alt="Alt text" width="300">
<img src="image-7.png" alt="Alt text" width="300">

# Dataset
## G4ldb http://www.g4ldb.com

All nums: 12083
ligand nums: 4926
DNA Sequence Nums: 1171

### 数据模式

<img src="image.png" alt="Alt text" width="500">
以及分子的 `.mol` 文件

## DSSR—G4DB http://g4.x3dna.org/DSSR-G4DB.html
DNA PDB nums: 544。其中 174 个DNA结构含有ligand
ligand nums: 736 (存在smiles重复，但是结构不重复)

<img src="image-1.png" alt="Alt text" width="300">

### 数据模式
dna 结构 和 ligand 结构 配对，共736条数据

## https://ericlarg4.github.io/G4_database.html
27 条 DNA pdb 数据, 只有两个含有 ligand

<img src="image-2.png" alt="Alt text" width="300">

## https://www.rcsb.org/
知道 pdb 名称，可以通过该网址下载对应 pdb。

# Example

<img src="image-3.png" alt="Alt text" width="300">

有一些pdb文件ligand 是和蛋白质结合，这些数据是否需要排除?

<img src="image-4.png" alt="Alt text" width="300">

<img src="image-5.png" alt="Alt text" width="300">

# Task 1 给定DNA结构生成对应的分子

## 数据集构建

### 数据来源

将三类数据源融合为一个统一数据集，统一保存为 `(pocket_path, ligand_path)` 元组格式：

| 数据源 | 来源 | 特点 |
|--------|------|------|
| **DNA/G4 数据** | G4DB、DSSR-G4DB、自己收集的 PDB | 只含 DNA 口袋，无蛋白背景 |
| **CrossDOCK (cross10)** | `/root/project/drug/datasets/crossdocked_v1.1_rmsd1.0_pocket10/` | 蛋白质-配体口袋，有完整蛋白背景 |
| **PhotoSmiles** | `/root/project/photoSmiles/` 等目录 | 光控配体分子 |

split 文件位于 `/root/project/merged_meta_final/split_by_name.pt`，格式为：
```python
{"train": [(pocket_path, ligand_path), ...], "val": [...], "test": [...]}
```

---

### 代码改造：兼容多数据源

#### 1. `core/datasets/data.py` — PDBDNA 类

**统一残基类型空间（0-24，共 25 类）：**
```python
# 核酸 0-4
DNA_NAME_NUMBER = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 4, ...}
# 氨基酸 5-24（新增）
AA_NAME_NUMBER = {"ALA": 5, "CYS": 6, ..., "TYR": 24}
OTHER_NT_ID = 4   # 未知核酸
OTHER_AA_ID = 24  # 未知氨基酸
```
新增 `_map_residue_to_type()` 方法，将任意 PDB 残基名映射到统一空间：

```python
def _map_residue_to_type(self, residue_name: str) -> int:
    # 优先核酸（A/C/G/T/U），其次蛋白（ALA/CYS/...）
    # 支持 PDB 常见前缀变体（如 "ADE" → A，"DC" → C）
    # 未知残基归入核酸或氨基酸的 "other" 类别，保证不越界
```

**蛋白质主链识别（新增）：**
```python
PROTEIN_BACKBONE = ["CA", "C", "N", "O"]   # 原来只有 DNA_BACKBONE
is_backbone = (atom_name in DNA_BACKBONE) or (atom_name in PROTEIN_BACKBONE)
```

**金属/离子原子过滤（新增）：**
```python
IGNORE_ATOMIC_NUMBERS = {11, 12, 17, 19, 20, 30}  # Na, Mg, Cl, K, Ca, Zn
```
解析 PDB 时跳过这些原子，使 DNA 口袋和蛋白质口袋使用同一套解析逻辑。

**配体跳过元素（新增）：**
```python
skip_elements = {5, 14, 35, 53}  # B, Si, Br, I
```
`parse_sdf_file()` 中对含这些元素的配体直接抛异常跳过，避免特殊元素干扰生成模型。

---

#### 2. `core/datasets/data_interface.py` — DInterface 类

**从整数索引改为元组路径：**
```python
# 原版：LMDB 索引（整数）
ds = self.instancialize(split=None)
indices = self.index_splits["train"]  # 整数列表

# 新版：(pocket_path, ligand_path) 元组
all_samples = list of (pocket_path, ligand_path)
ds = self.instancialize(split=None, data=all_samples)
sample_to_idx = {sample: idx for idx, sample in enumerate(ds.data)}
subsets = {k: Subset(ds, indices=[sample_to_idx[tuple(s)] for s in v]) ...}
```

**split_path 可配置：**
```python
split_path = config.dataset.get("split_path",
    "/root/project/merged_meta_final/split_by_name.pt")
```

**LMDB 缺失样本过滤（新增）：**
```python
lmdb_available_idx = {int(k.decode()) for k in self.dataset.reader.keys}
# 排除 split 中指向不存在 LMDB key 的样本，防止越界
```

**pocket ID 提取方式改进：**
```python
# 原版：取路径第一个分段
pocket_id = data.dna_filename.split("/")[0]  # "2L7V"

# 新版：取口袋目录名（避免绝对路径前缀冲突）
pocket_id = os.path.basename(os.path.dirname(data.dna_filename))
```

**val/test 批大小可配置：**
```python
val_batch_size = config.dataset.get('val_batch_size', max(1, self.batch_size))
test_batch_size = config.dataset.get('test_batch_size', self.batch_size)
```

---

#### 3. `core/datasets/dna_mol_dataset.py` — Dataset 类

**双模式支持（LMDB / 实时解析）：**
- 原有模式：从 LMDB 读取序列化的 `DNALigandData`
- 新增模式：`data=list of (pocket_path, ligand_path)` 时，实时调用 `_build_data_item()` 解析 PDB + SDF，绕过 LMDB

**路径解析增强：**
```python
def _resolve_path(path_like, raw_path):
    # 支持相对路径，自动加上 raw_path 前缀
    # 优先 dataset root，fallback 到 cwd
```

**DBReader 键编码改为字符串：**
```python
# 原版：用列表下标
key = self.keys[idx]
# 新版：LMDB key 为字符串 "123"
key = str(idx).encode()
```
增加了 `has_index(idx)` 方法，方便外部检查 key 是否存在。

---

#### 4. `core/utils/transformers.py` — Featurize*

**FeaturizeDNAAtom：增加 K、Na 原子类型：**
```python
# 原版：atomic_numbers = [1, 6, 7, 8, 15, 16, 34]  # H, C, N, O, P, S, Se
# 新版：atomic_numbers = [1, 6, 7, 8, 11, 15, 16, 19, 34]  # + Na, K
```

**FeaturizeLigandAtom：跳过 Br/B/I/Si 配体：**
```python
skip_elements = {5, 14, 35, 53}  # B, Si, Br, I
# 若配体含这些元素，直接 raise ValueError 跳过
```

---

#### 5. 配置文件改动

`configs/datasets/dna2mol.yaml`：
```yaml
val_batch_size: 1
test_batch_size: 1
```

`configs/models/score_diff_net.yaml`：
```yaml
dna_atom_feature_dim: 35  # 原为 17，新增原子类型 + 25 类残基
```

`configs/train_dna2mol.yaml`：
```yaml
sample_steps: 1000
val_sample_steps: 200
test_sample_steps: 1000
sample_num_atoms: ref  # 以参考配体原子数驱动采样
num_sanity_val_steps: 0
```


## 模型架构 
