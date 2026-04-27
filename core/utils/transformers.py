import torch
import torch.nn.functional as F
import numpy as np

from core.datasets.pl_data import DNALigandData
from core.datasets import data as utils_data

AROMATIC_FEAT_MAP_IDX = utils_data.ATOM_FAMILIES_ID['Aromatic']

# only atomic number 1, 6, 7, 8, 9, 15, 16, 17,35,53,5 exist
MAP_ATOM_TYPE_FULL_TO_INDEX = {
    # H
    (1, "S", False): 0,

    # C
    (6, "SP",  False): 1,
    (6, "SP2", False): 2,
    (6, "SP2", True):  3,
    (6, "SP3", False): 4,

    # N
    (7, "SP",  False): 5,
    (7, "SP2", False): 6,
    (7, "SP2", True):  7,
    (7, "SP3", False): 8,

    # O
    (8, "SP2", False): 9,
    (8, "SP2", True):  10,
    (8, "SP3", False): 11,

    # F
    (9, "SP3", False): 12,

    # P
    (15, "SP2", False): 13,
    (15, "SP2", True):  14,
    (15, "SP3", False): 15,
    (15, "SP3D", False): 16,

    # S
    (16, "SP2", False): 17,
    (16, "SP2", True):  18,
    (16, "SP3", False): 19,
    (16, "SP3D", False): 20,
    (16, "SP3D2", False): 21,

    # Cl
    (17, "SP3", False): 22,

    # Br
    (35, "SP3", False): 23,

    # I
    (53, "SP3", False): 24,

    # B（硼），一般出现在 SP2 / SP3，先给一个最常见的 SP2
    (5, "SP2", False): 25,
}

1, 6, 7, 8, 9, 15, 16, 17 
MAP_ATOM_TYPE_ONLY_TO_INDEX = {
    1: 0,   # H
    5: 1,   # B #
    6: 2,   # C
    7: 3,   # N
    8: 4,   # O
    9: 5,   # F
    15: 6,  # P
    16: 7,  # S
    17: 8,  # Cl
    35: 9,  # Br #
    53: 10, # I #
}


MAP_ATOM_TYPE_AROMATIC_TO_INDEX = {
    (1, False): 0, # H
    (6, False): 1, # C
    (6, True): 2,  # C
    (7, False): 3, # N
    (7, True): 4,  # N
    (8, False): 5, # O
    (8, True): 6, # O
    (9, False): 7, # F
    (15, False): 8,# P
    (15, True): 9, # P
    (16, False): 10, # S
    (16, True): 11, # S
    (17, False): 12, # Cl
    (35, False): 13, # Br   
    (53, False): 14, # I
    (5, False): 15 #P

}

MAP_INDEX_TO_ATOM_TYPE_ONLY = {v: k for k, v in MAP_ATOM_TYPE_ONLY_TO_INDEX.items()}
MAP_INDEX_TO_ATOM_TYPE_AROMATIC = {v: k for k, v in MAP_ATOM_TYPE_AROMATIC_TO_INDEX.items()}
MAP_INDEX_TO_ATOM_TYPE_FULL = {v: k for k, v in MAP_ATOM_TYPE_FULL_TO_INDEX.items()}


def get_atomic_number_from_index(index, mode):
    if mode == 'basic':
        atomic_number = [MAP_INDEX_TO_ATOM_TYPE_ONLY[i] for i in index.tolist()]
    elif mode == 'add_aromatic':
        atomic_number = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][0] for i in index.tolist()]
    elif mode == 'full':
        atomic_number = [MAP_INDEX_TO_ATOM_TYPE_FULL[i][0] for i in index.tolist()]
    else:
        raise ValueError
    return atomic_number

def get_protein_atomic_number_from_index(index):
    atomic_numbers = torch.tensor([1, 6, 7, 8, 16, 34], dtype=torch.long, device="cuda")  # H, C, N, O, S, Se
    return atomic_numbers[index].tolist()

def is_aromatic_from_index(index, mode):
    if mode == 'add_aromatic':
        is_aromatic = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][1] for i in index.tolist()]
    elif mode == 'full':
        is_aromatic = [MAP_INDEX_TO_ATOM_TYPE_FULL[i][2] for i in index.tolist()]
    elif mode == 'basic':
        is_aromatic = None
    else:
        raise ValueError
    return is_aromatic


def get_hybridization_from_index(index, mode):
    if mode == 'full':
        hybridization = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][1] for i in index.tolist()]
    else:
        raise ValueError
    return hybridization


def get_index(atom_num, hybridization, is_aromatic, mode):
    if mode == 'basic':
        return MAP_ATOM_TYPE_ONLY_TO_INDEX[int(atom_num)]
    elif mode == 'add_aromatic':
        # self.atomic_numbers = torch.LongTensor([1, 6, 7, 8, 9, 15, 16, 17])  # H, C, N, O, F, P, S, Cl
        if (int(atom_num), bool(is_aromatic)) in MAP_ATOM_TYPE_AROMATIC_TO_INDEX:
            return MAP_ATOM_TYPE_AROMATIC_TO_INDEX[int(atom_num), bool(is_aromatic)]
        else:
            print(int(atom_num), bool(is_aromatic))
            return MAP_ATOM_TYPE_AROMATIC_TO_INDEX[(1, False)]
    else:
        return MAP_ATOM_TYPE_FULL_TO_INDEX[(int(atom_num), str(hybridization), bool(is_aromatic))]


# ==================== DNA 原子特征 ====================
class FeaturizeDNAAtom(object):
    """
    针对 G4-DNA 的原子特征：
    - 元素 one-hot：H, C, N, O, P, S, Se, K, Na
      【修改】增加 K(19) 和 Na(11)；Mg/Ca/Cl/Zn 等忽略
    - DNA 类型 one-hot：默认 4 类 (A, C, G, T， U)，可通过 num_nt_types 修改
    - 是否主链：糖-磷酸骨架标记 (0/1)
    """

    def __init__(self, num_nt_types: int = 25):
        super().__init__()
        # H, C, N, O, P, S, Se, K, Na
        # Z: 1, 6, 7, 8, 15, 16, 34, 19, 11
        # 【修改】增加 K(19) 和 Na(11)
        self.atomic_numbers = torch.LongTensor([1, 6, 7, 8, 11, 15, 16, 19, 34])
        self.max_num_nt = num_nt_types  # 4: A,C,G,T 或 5+: A,C,G,T,其他

    @property
    def feature_dim(self):
        # atom one-hot + base one-hot + 是否主链(1)
        return self.atomic_numbers.size(0) + self.max_num_nt + 1

    def __call__(self, data):  # -> DNALigandData
        # 1) 元素 one-hot (N_atoms, N_elements)
        element = (data.dna_element.view(-1, 1)
                   == self.atomic_numbers.view(1, -1))

        # 2) DNA 类型 one-hot (N_atoms, max_num_nt)
        # 假设 DNA_atom_to_dna_type ∈ [0, max_num_nt-1]
        nt_type = F.one_hot(
            data.dna_atom_to_dna_type,
            num_classes=self.max_num_nt
        )

        is_backbone = data.dna_is_backbone.view(-1, 1).long()

        x = torch.cat([element, nt_type, is_backbone], dim=-1).float()

        data.dna_atom_feature = x
        return data


# ==================== 配体原子特征 ====================
class FeaturizeLigandAtom(object):
    """
    【修改】配体原子特征化：
    - 检查未知元素（Br/I/Si），对含这些元素的分子跳过处理
    - 其他未知元素给予警告但继续处理
    """

    def __init__(self, mode='basic'):
        super().__init__()
        assert mode in ['basic', 'add_aromatic', 'full']
        self.mode = mode
        # 【新增】跳过列表：这些元素出现时完全跳过该分子
        self.skip_elements = {5, 14, 35, 53}  # B, Si, Br, I

    @property
    def feature_dim(self):
        if self.mode == 'basic':
            return len(MAP_ATOM_TYPE_ONLY_TO_INDEX)
        elif self.mode == 'add_aromatic':
            return len(MAP_ATOM_TYPE_AROMATIC_TO_INDEX)
        else:
            return len(MAP_ATOM_TYPE_FULL_TO_INDEX)

    def __call__(self, data: DNALigandData):
        element_list = data.ligand_element
        hybridization_list = data.ligand_hybridization
        aromatic_list = [v[AROMATIC_FEAT_MAP_IDX] for v in data.ligand_atom_feature]

        # 【新增】检查是否含有需要跳过的元素
        for elem in element_list:
            if elem in self.skip_elements:
                raise ValueError(f"Ligand contains skip element {elem}, skipping this sample")

        x = [get_index(e, h, a, self.mode) for e, h, a in zip(element_list, hybridization_list, aromatic_list)]
        x = torch.tensor(x)
        data.ligand_atom_feature_full = x
        return data


class FeaturizeLigandBond(object):

    def __init__(self):
        super().__init__()

    def __call__(self, data: DNALigandData):
        data.ligand_bond_feature = F.one_hot(data.ligand_bond_type - 1, num_classes=len(utils_data.BOND_TYPES))
        return data


class RandomRotation(object):

    def __init__(self):
        super().__init__()

    def __call__(self,  data: DNALigandData):
        M = np.random.randn(3, 3)
        Q, __ = np.linalg.qr(M)
        Q = torch.from_numpy(Q.astype(np.float32))
        data.ligand_pos = data.ligand_pos @ Q
        data.protein_pos = data.protein_pos @ Q
        return data
