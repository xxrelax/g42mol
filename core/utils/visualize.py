import os
import py3Dmol

def _read_maybe_file(path_or_block: str) -> str:
    """如果是路径就读文件，否则直接返回字符串内容"""
    if path_or_block is None:
        return ""
    if os.path.exists(path_or_block):
        with open(path_or_block, 'r') as f:
            return f.read()
    return path_or_block

import py3Dmol
from rdkit import Chem


def _read_maybe_file(path_or_block: str) -> str:
    """你原来的实现，这里只是示意：字符串既可能是文件路径也可能是内容本身"""
    if path_or_block is None:
        return ""
    path_or_block = str(path_or_block)
    try:
        # 尝试当文件路径
        with open(path_or_block, "r") as f:
            return f.read()
    except (OSError, IOError):
        # 当作内容本身
        return path_or_block


def _ligand_to_block(ligand) -> str:
    """
    将各种配体输入统一转换为 mol/sdf 文本：
    - str: 视为路径或文本，用 _read_maybe_file
    - RDKit Mol: 用 Chem.MolToMolBlock
    - dict 且含 'mol' 键: 对其中的 Mol 做转换
    """
    if ligand is None:
        return ""

    # 1. 字符串：路径或文本
    if isinstance(ligand, str):
        return _read_maybe_file(ligand)

    # 2. dict: 尝试从 'mol' 键里取 RDKit Mol
    if isinstance(ligand, dict) and "mol" in ligand:
        ligand = ligand["mol"]

    # 3. RDKit Mol
    if isinstance(ligand, Chem.Mol):
        block = Chem.MolToMolBlock(ligand)
        if not block.strip():
            raise ValueError("传入的 RDKit Mol 无法转换为 mol block（MolToMolBlock 结果为空）")
        return block

    raise TypeError(
        f"不支持的 ligand 类型: {type(ligand)}，"
        "请传入 str(路径或文本)、RDKit Mol，或包含 'mol' 键且值为 RDKit Mol 的 dict。"
    )


import py3Dmol
from rdkit import Chem


def _read_maybe_file(path_or_block: str) -> str:
    """简单版：字符串既可能是文件路径也可能是内容本身"""
    if path_or_block is None:
        return ""
    path_or_block = str(path_or_block)
    try:
        with open(path_or_block, "r") as f:
            return f.read()
    except (OSError, IOError):
        return path_or_block


def visualize_complex(
    pdb_block_or_path: str,
    ligand_block_or_path: str = None,
    *,
    mol: Chem.Mol = None,          # ✅ 新增：直接传 RDKit Mol
    show_protein_surface: bool = False,
    show_protein_cartoon: bool = True,
    show_ligand: bool = True,
    show_ligand_surface: bool = False,
    width: int = 700,
    height: int = 500
):
    """
    简单可靠的复合体可视化：
    - pdb_block_or_path: pdb 文件路径或 pdb 文本
    - ligand_block_or_path: sdf/mol 路径或文本（可选）
    - mol: RDKit Mol（可选，优先级高于 ligand_block_or_path）
    """
    pdb_block = _read_maybe_file(pdb_block_or_path)
    if not pdb_block.strip():
        raise ValueError(f"传入的 pdb 内容为空（路径可能错误或文件为空）：{pdb_block_or_path}")

    # --- 处理配体 ---
    ligand_block = ""
    if mol is not None:  # 如果提供了 RDKit Mol，就用它
        ligand_block = Chem.MolToMolBlock(mol)
    elif ligand_block_or_path is not None:
        ligand_block = _read_maybe_file(ligand_block_or_path)

    view = py3Dmol.view(width=width, height=height)

    # 蛋白是 model 0
    view.addModel(pdb_block, 'pdb')
    if show_protein_cartoon:
        view.setStyle({'model': 0}, {'cartoon': {'color': 'spectrum'}})
    else:
        view.setStyle({'model': 0}, {'line': {}})

    if show_protein_surface:
        try:
            view.addSurface(py3Dmol.VDW, {'opacity': 0.7, 'color': 'white'}, {'model': 0})
        except Exception as e:
            print("Protein surface 生成失败（跳过）。错误：", e)

    # 配体是 model 1
    if ligand_block.strip() and show_ligand:
        view.addModel(ligand_block, 'sdf')
        view.setStyle({'model': 1}, {'stick': {}, 'sphere': {'radius': 0.35}})
        if show_ligand_surface:
            try:
                view.addSurface(py3Dmol.VDW, {'opacity': 0.8}, {'model': 1})
            except Exception as e:
                print("Ligand surface 生成失败（跳过）。错误：", e)

    try:
        view.zoomTo()
    except Exception:
        view.zoomTo({'model': 0})

    return view