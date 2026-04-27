import sys
from io import StringIO

import torch
from rdkit.Chem.rdchem import BondType, HybridizationType
from torch_scatter import scatter
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig

ATOM_FAMILIES = ['Acceptor', 'Donor', 'Aromatic', 'Hydrophobe', 'LumpedHydrophobe', 'NegIonizable', 'PosIonizable',
                 'ZnBinder']
ATOM_FAMILIES_ID = {s: i for i, s in enumerate(ATOM_FAMILIES)}
BOND_TYPES = {
    BondType.UNSPECIFIED: 0,
    BondType.SINGLE: 1,
    BondType.DOUBLE: 2,
    BondType.TRIPLE: 3,
    BondType.AROMATIC: 4,
}
BOND_NAMES = {v: str(k) for k, v in BOND_TYPES.items()}
HYBRIDIZATION_TYPE = ['S', 'SP', 'SP2', 'SP3', 'SP3D', 'SP3D2']
HYBRIDIZATION_TYPE_ID = {s: i for i, s in enumerate(HYBRIDIZATION_TYPE)}



class PDBDNA:
    """
    针对 DNA / G4-DNA 的 PDB 解析器（碱基级 base-level）：
    - 支持从 .pdb 路径或字符串 block 初始化
    - 输出每个原子的：
        dna_element (Z), dna_pos, dna_is_backbone, dna_atom_name, dna_atom_to_dna_type

    - 输出碱基级（base-level）信息：
        dna_bases: 每个 base 的属性（名称、原子索引、链、碱基中心等）
        dna_base_center: 每个 base 的中心点（几何质心）
        dna_backbone_pos: 主链原子在各 base 的坐标
    """

    # DNA / RNA 主链原子
    DNA_BACKBONE = ["P", "C1'", "C2'", "C3'", "C4'", "O3'", "O5'"]
    # 蛋白主链原子
    PROTEIN_BACKBONE = ["CA", "C", "N", "O"]
    # 蛋白中可直接忽略的金属/离子元素
    IGNORE_ATOMIC_NUMBERS = {11, 12, 17, 19, 20, 30}  # Na, Mg, Cl, K, Ca, Zn

    # 核酸类别映射：A/C/G/T/U/other (0-4)
    DNA_NAME_NUMBER = {
        "A": 0, "DA": 0, "0A": 0,
        "C": 1, "DC": 1, "0C": 1,
        "G": 2, "DG": 2, "0G": 2,
        "T": 3, "DT": 3, "0T": 3,
        "U": 4, "DU": 4, "0U": 4,
    }

    # 蛋白 20 种标准氨基酸映射 (5-24)
    AA_NAME_NUMBER = {
        "ALA": 5, "CYS": 6, "ASP": 7, "GLU": 8, "PHE": 9,
        "GLY": 10, "HIS": 11, "ILE": 12, "LYS": 13, "LEU": 14,
        "MET": 15, "ASN": 16, "PRO": 17, "GLN": 18, "ARG": 19,
        "SER": 20, "THR": 21, "VAL": 22, "TRP": 23, "TYR": 24,
    }

    # 未知核酸归为 U/other；未知蛋白归为 TYR 索引保证不越界（但不会影响标准 ALA/GLY）
    OTHER_NT_ID = 4
    OTHER_AA_ID = 24

    def __init__(self, pdb_path_or_block, mode: str = "auto"):
        if (isinstance(pdb_path_or_block, str)
                and pdb_path_or_block.lower().endswith(".pdb")
                and mode == "auto") or mode == "path":
            with open(pdb_path_or_block, "r") as f:
                self.block = f.read()
        else:
            self.block = str(pdb_path_or_block)

        self.ptable = Chem.GetPeriodicTable()

        # ---------- 原子级 ----------
        self.title = None
        self.atoms = []
        self.dna_pos = []
        self.dna_atom_name = []
        self.dna_element = []
        self.dna_is_backbone = []
        self.dna_atom_to_dna_type = []
        self.base_name_list = []    # 记录每个原子属于哪个 base 名称

        # ---------- base（碱基）级 ----------
        self.dna_bases = []         # 每个 base 是一个 dict：name, atoms, chain, center
        self.dna_base_center = []   # 每个 base 的中心点
        self.dna_backbone_pos = {name: [] for name in self.DNA_BACKBONE}

        # 解析
        self._parse()

    def _map_residue_to_type(self, residue_name: str) -> int:
        """Map nucleotide/protein residue names into a shared 25-class index space."""
        name = residue_name.strip().upper()
        if name in self.DNA_NAME_NUMBER:
            return self.DNA_NAME_NUMBER[name]
        if name in self.AA_NAME_NUMBER:
            return self.AA_NAME_NUMBER[name]

        # Common prefixes in PDB for modified residues, prefer nucleic acid bucket when possible.
        if name.startswith('D') and len(name) >= 2 and name[1] in ('A', 'C', 'G', 'T', 'U'):
            return self.DNA_NAME_NUMBER.get(name[1], self.OTHER_NT_ID)
        if name in ('ADE', 'CYT', 'GUA', 'THY', 'URA'):
            base = {'ADE': 'A', 'CYT': 'C', 'GUA': 'G', 'THY': 'T', 'URA': 'U'}[name]
            return self.DNA_NAME_NUMBER.get(base, self.OTHER_NT_ID)

        return self.OTHER_NT_ID

    # ====================================================
    # Parsing
    # ====================================================
    def _parse(self):
        base_tmp = {}

        for line in self.block.splitlines():
            if line.startswith("ATOM") or line.startswith("HETATM"):
                atom_name = line[12:16].strip()
                base_name = line[17:20].strip()

                chain = line[21:22].strip()
                base_id = int(line[22:26])
                base_insert_id = line[26:27].strip()

                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])

                element_symb = line[76:78].strip().capitalize()
                if len(element_symb) == 0:
                    name_field = line[12:16].strip()
                    element_symb = name_field[0] if name_field else "C"

                # ---------- 原子级存储 ----------
                atomic_number = self.ptable.GetAtomicNumber(element_symb)
                if atomic_number in self.IGNORE_ATOMIC_NUMBERS:
                    continue

                self.base_name_list.append(base_name)
                self.atoms.append(line)
                self.dna_atom_name.append(atom_name)
                self.dna_pos.append(np.array([x, y, z], dtype=np.float32))
                self.dna_element.append(atomic_number)
                is_backbone = (atom_name in self.DNA_BACKBONE) or (atom_name in self.PROTEIN_BACKBONE)
                self.dna_is_backbone.append(is_backbone)

                # Unified residue type id: nucleic acids (0-4) + amino acids (5-24)
                residue_type_id = self._map_residue_to_type(base_name)
                self.dna_atom_to_dna_type.append(residue_type_id)

                # ---------- base 聚类 ----------
                chain_base_id = f"{chain}_{base_id}_{base_insert_id}"
                if chain_base_id not in base_tmp:
                    base_tmp[chain_base_id] = {
                        "name": base_name,
                        "atoms": [len(self.atoms) - 1],
                        "chain": chain,
                    }
                else:
                    base_tmp[chain_base_id]["atoms"].append(len(self.atoms) - 1)

            elif line.startswith("HEADER"):
                self.title = line[10:].strip()

        # ---------- 整理 base 列表 ----------
        self.dna_bases = list(base_tmp.values())

        # ---------- base 中心点 + 主链骨架 ----------
        for base in self.dna_bases:
            atom_indices = base["atoms"]
            pos_sum = np.zeros(3, dtype=np.float32)
            for idx in atom_indices:
                pos_sum += self.dna_pos[idx]
            base_center = pos_sum / len(atom_indices)

            base["center_of_mass"] = base_center
            self.dna_base_center.append(base_center)

            # backbone 原子位置（缺失则使用 base 中心）
            for name in self.DNA_BACKBONE:
                backbone_atoms = [
                    idx for idx in atom_indices
                    if self.dna_atom_name[idx] == name
                ]
                if backbone_atoms:
                    self.dna_backbone_pos[name].append(self.dna_pos[backbone_atoms[0]])
                else:
                    self.dna_backbone_pos[name].append(base_center)

    # ====================================================
    # Export (给 dataset / featurizer)
    # ====================================================
    def to_dict_atom(self):
        return {
            "element": np.array(self.dna_element, dtype=np.int32),
            "molecule_name": self.title,
            "pos": np.array(self.dna_pos, dtype=np.float32),
            "is_backbone": np.array(self.dna_is_backbone, dtype=np.bool_),
            "atom_name": self.dna_atom_name,
            "atom_to_dna_type": np.array(self.dna_atom_to_dna_type, dtype=np.int64),
        }

    # ====================================================
    # 导出某些 base 为 PDB block
    # ====================================================
    def bases_to_pdb_block(self, bases, name="DNA_FRAGMENT"):
        block = f"HEADER    {name}\nCOMPND    {name}\n"
        for base in bases:
            for idx in base["atoms"]:
                block += self.atoms[idx] + "\n"
        block += "END\n"
        return block

    # ====================================================
    # 基于配体选择附近的 base
    # ====================================================
    def query_bases_ligand(self, ligand, radius, criterion="center_of_mass"):
        """
        在 radius Å 范围内筛选靠近配体的 nucleotide bases
        """
        selected = []
        used = set()

        for lig_atom in ligand["pos"]:
            for i, base in enumerate(self.dna_bases):
                dist = np.linalg.norm(base[criterion] - lig_atom)
                if dist < radius and i not in used:
                    selected.append(base)
                    used.add(i)

        return selected
    
def parse_sdf_file_mol(path, heavy_only=True, mol=None):
    if mol is None:
        if path.endswith('.sdf'):
            mol = Chem.MolFromMolFile(path, sanitize=False)
        elif path.endswith('.mol2'):
            mol = Chem.MolFromMol2File(path, sanitize=False)
        else:
            raise ValueError
        Chem.SanitizeMol(mol)
        if heavy_only:
            mol = Chem.RemoveHs(mol)


def parse_sdf_file(path):
    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
    if isinstance(path, str):
        # read mol
        if path.endswith('.sdf'):
            rdmol = Chem.MolFromMolFile(path, sanitize=False)
        elif path.endswith('.mol2'):
            rdmol = Chem.MolFromMol2File(path, sanitize=False)
        else:
            raise ValueError
    elif isinstance(path, Chem.rdchem.Mol):
        rdmol = path
    else:
        raise ValueError('Unknown type of path: %s' % type(path))
    Chem.SanitizeMol(rdmol)
    rdmol = Chem.RemoveHs(rdmol)

    # Remove Hydrogens.
    # rdmol = next(iter(Chem.SDMolSupplier(path, removeHs=True)))
    rd_num_atoms = rdmol.GetNumAtoms()
    feat_mat = np.zeros([rd_num_atoms, len(ATOM_FAMILIES)], dtype=np.compat.long)
    for feat in factory.GetFeaturesForMol(rdmol):
        feat_mat[feat.GetAtomIds(), ATOM_FAMILIES_ID[feat.GetFamily()]] = 1

    # Get hybridization in the order of atom idx.
    hybridization = []
    for atom in rdmol.GetAtoms():
        hybr = str(atom.GetHybridization())
        idx = atom.GetIdx()
        hybridization.append((idx, hybr))
    hybridization = sorted(hybridization)
    hybridization = [v[1] for v in hybridization]

    ptable = Chem.GetPeriodicTable()

    pos = np.array(rdmol.GetConformers()[0].GetPositions(), dtype=np.float32)
    element = []
    accum_pos = 0
    accum_mass = 0
    for atom_idx in range(rd_num_atoms):
        atom = rdmol.GetAtomWithIdx(atom_idx)
        atom_num = atom.GetAtomicNum()
        element.append(atom_num)
        atom_weight = ptable.GetAtomicWeight(atom_num)
        accum_pos += pos[atom_idx] * atom_weight
        accum_mass += atom_weight

    # 含有 Br / B / I / Si 的配体直接跳过
    skip_elements = {5, 14, 35, 53}
    if any(atom_num in skip_elements for atom_num in element):
        raise ValueError(f"Ligand contains skip element(s): {sorted(set(element) & skip_elements)}")

    center_of_mass = accum_pos / accum_mass
    element = np.array(element, dtype=np.int32)

    # in edge_type, we have 1 for single bond, 2 for double bond, 3 for triple bond, and 4 for aromatic bond.
    row, col, edge_type = [], [], []
    for bond in rdmol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        row += [start, end]
        col += [end, start]
        edge_type += 2 * [BOND_TYPES[bond.GetBondType()]]

    edge_index = np.array([row, col], dtype=np.float32)
    edge_type = np.array(edge_type, dtype=np.float32)

    perm = (edge_index[0] * rd_num_atoms + edge_index[1]).argsort()
    edge_index = edge_index[:, perm]
    edge_type = edge_type[perm]

    data = {
        'smiles': Chem.MolToSmiles(rdmol),
        'element': element,
        'pos': pos,
        'bond_index': edge_index,
        'bond_type': edge_type,
        'center_of_mass': center_of_mass,
        'atom_feature': feat_mat,
        'hybridization': hybridization
    }
    return data