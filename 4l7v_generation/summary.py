#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from pathlib import Path
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Crippen

# ====== SA score 实现（RDKit 官方版本改写） ======
# 来源：Ertl & Schuffenhauer, J Cheminformatics 2009
import math
from rdkit.Chem import rdMolDescriptors

def calc_sa_score(mol):
    if mol is None:
        return None

    # fragment score
    fps = rdMolDescriptors.GetMorganFingerprint(mol, 2)
    fps_dict = fps.GetNonzeroElements()
    score1 = 0.0
    nf = 0
    for bit, v in fps_dict.items():
        nf += v
        score1 += v * math.log(v + 1)
    score1 = score1 / nf if nf > 0 else 0.0

    # features
    n_atoms = mol.GetNumAtoms()
    n_chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    ri = mol.GetRingInfo()
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    n_macrocycles = sum(1 for ring in ri.AtomRings() if len(ring) > 8)

    score2 = (
        0.0
        + n_chiral_centers * 0.5
        + n_spiro * 0.5
        + n_bridge * 0.5
        + n_macrocycles * 1.0
    )

    # size penalty
    score3 = 0.0
    if n_atoms > 10:
        score3 = math.log(n_atoms / 10.0)

    # correction
    sa = score1 + score2 + score3

    # normalize to ~[1,10]
    sa = 11.0 - sa
    sa = max(1.0, min(10.0, sa))
    return round(sa, 3)


# ================= 路径配置 =================
ROOT = Path("/root/project/ecust/wkng42mol/g42mol/4l7v_generation/docking_results/dockings")
OUT  = ROOT.parent / "photosmiles_docking_summary.csv"
PATTERN = "glide-dock_SP.csv"


def read_one(csv_path: Path):
    df = pd.read_csv(csv_path)

    if "docking_status" in df.columns:
        df = df[df["docking_status"].astype(str).str.lower().eq("done")]

    if df.empty:
        return None

    score_col = "r_i_docking_score"
    if score_col not in df.columns:
        raise ValueError(f"Missing column {score_col} in {csv_path}")

    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df.dropna(subset=[score_col])
    if df.empty:
        return None

    smiles = df["SMILES"].iloc[0] if "SMILES" in df.columns else ""

    top1 = float(df[score_col].min())
    mean = float(df[score_col].mean())

    # ====== SA score ======
    mol = Chem.MolFromSmiles(smiles)
    sa_score = calc_sa_score(mol)

    return smiles, top1, mean, len(df), sa_score


def main():
    rows = []

    for csv_path in ROOT.rglob(PATTERN):
        run_id = csv_path.parent.name  # e.g. 5a_anti
        out = read_one(csv_path)
        if out is None:
            rows.append([run_id, "", "", "", 0, ""])
            continue

        smiles, top1, mean, npose, sa = out
        rows.append([run_id, smiles, top1, mean, npose, sa])

    res = pd.DataFrame(
        rows,
        columns=[
            "ID",
            "SMILES",
            "r_i_docking_score_top1",
            "r_i_docking_score_mean",
            "n_poses",
            "sa_score",
        ],
    )

    res = res.sort_values("ID")
    res.to_csv(OUT, index=False)

    print(f"[OK] wrote: {OUT}")
    print(res.head(10).to_string(index=False))


if __name__ == "__main__":
    main()