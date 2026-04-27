#!/usr/bin/env bash
set -Eeuo pipefail

######### 可配置参数 ##########
export SCHRODINGER="${SCHRODINGER:-/opt/schrodinger2024-1}"
PDBID="${PDBID:-3R6R}"
DEST="${DEST:-/root/project/ecust/g42mol/docked_script/raw_pdb}"

# 网格盒子
INNERBOX="${INNERBOX:-10, 10, 10}"
OUTERBOX="${OUTERBOX:-36, 36, 36}"

# 白名单（保留的 HET 残基名：水+金属+辅因子等）
KEEP_RESN_CSV="${KEEP_RESN_CSV:-HOH,WAT,H2O,SOL,DOD,ZN,MG,MN,FE,CA,NA,K,CL,CO,CU,NI,HEM,HEC,FAD,FMN,NAD,NAP,COA,SAH,SAM,PLP,ADP,ATP,GDP,GTP}"
################################

# 路径
WORKDIR="${DEST}/${PDBID}"
mkdir -p "$WORKDIR"

RAW_PDB="${WORKDIR}/${PDBID}.pdb"
CLEAN_PDB="${WORKDIR}/${PDBID}_clean.pdb"          # 仅保留：蛋白/核酸/白名单HET + “最大配体”
PREP_IN_MAE="${WORKDIR}/prep_in.mae"               # CLEAN_PDB 转为 MAE
OUT_MAE="${WORKDIR}/complex_prepped.mae"           # PrepWizard 输出
OUT_PDB="${WORKDIR}/complex_prepped.pdb"           # 仅为检查用
GRID_IN="${WORKDIR}/glide-grid.in"
GRID_ZIP="${WORKDIR}/glide-grid.zip"
DOCK_IN="${WORKDIR}/glide-dock_SP.in"

# echo "=== 准备目录：${WORKDIR}"

########## 1) 下载 PDB ##########
if [[ ! -f "$RAW_PDB" ]]; then
  echo "=== 下载 PDB: ${PDBID}"
  ( cd "$WORKDIR" && "$SCHRODINGER"/utilities/getpdb "$PDBID" )
fi
if [[ -f "${RAW_PDB}.gz" && ! -f "$RAW_PDB" ]]; then
  gunzip -c "${RAW_PDB}.gz" > "${RAW_PDB}"
fi
[[ -f "$RAW_PDB" ]] || { echo "ERROR: 未获得 ${RAW_PDB}"; exit 1; }

########## 2) 在原始 PDB 中选择“最大配体”，并删除其余配体 ##########
# 输出：chosen 配体 (RESN, CHAIN, RESI)，并据此构建 CLEAN_PDB
echo "=== 在原始 PDB 中选择最大配体，并清理其它配体"
read -r CHOSEN_RESN CHOSEN_CHAIN CHOSEN_RESI <<<"$(
python3 - <<'PY' "$RAW_PDB"
import sys
pdb=sys.argv[1]
water={"HOH","WAT","H2O","SOL","DOD"}
ligs={}
with open(pdb) as f:
  for line in f:
    if not line.startswith("HETATM"): continue
    resn=line[17:20].strip().upper()
    if resn in water: continue
    atom=line[12:16].strip().upper()
    if atom.startswith("H"): continue
    alt=line[16].strip()
    if alt not in ("","A"): continue
    chain=line[21].strip()
    resi=line[22:26].strip()
    key=(resn,chain,resi)
    ligs.setdefault(key,0)
    ligs[key]+=1
if not ligs:
  print("", end=""); sys.exit(1)
# 最大重原子数的 HET 残基
best=max(ligs.items(), key=lambda kv: kv[1])[0]
print(*best)
PY
)" || true

if [[ -z "${CHOSEN_RESN:-}" ]]; then
  echo "ERROR: 未找到可用的配体（非水 HET）。请检查原始 PDB。"; exit 1
fi
echo ">> 选中最大配体：${CHOSEN_RESN} ${CHOSEN_CHAIN} ${CHOSEN_RESI}"

# 生成 CLEAN_PDB：保留蛋白/核酸 + 白名单HET + 选中的配体，删除其它配体
python3 - <<'PY' "$RAW_PDB" "$CLEAN_PDB" "$KEEP_RESN_CSV" "$CHOSEN_RESN" "$CHOSEN_CHAIN" "$CHOSEN_RESI"
import sys
raw_pdb, out_pdb, keep_csv, kresn, kchain, kresi = sys.argv[1:7]
keep=set(r.strip().upper() for r in keep_csv.split(",") if r.strip())
def ok(line):
  rec=line[0:6].strip()
  if rec not in ("ATOM","HETATM"): return False
  resn=line[17:20].strip().upper()
  chain=line[21].strip()
  resi=line[22:26].strip()
  # ATOM: 全保留（蛋白/核酸）
  if rec=="ATOM": return True
  # HETATM:
  # 1) 白名单（含水/金属/辅因子）保留
  if resn in keep: return True
  # 2) 选中的最大配体保留
  if (resn,chain,resi)==(kresn,kchain,kresi): return True
  # 3) 其它配体删除
  return False

with open(raw_pdb) as f, open(out_pdb,"w") as w:
  for line in f:
    if len(line)<6: continue
    if ok(line): w.write(line)
print(f"[OK] wrote CLEAN PDB: {out_pdb}")
PY

########## 3) CLEAN_PDB → MAE，PrepWizard ##########
"$SCHRODINGER"/utilities/structconvert "$CLEAN_PDB" "$PREP_IN_MAE"

if [[ ! -f "$OUT_MAE" ]]; then
  echo "=== PrepWizard：${PREP_IN_MAE} → ${OUT_MAE}"
  "$SCHRODINGER"/utilities/prepwizard \
    -fillsidechains \
    -disulfides \
    -assign_all_residues \
    -rehtreat \
    -max_states 1 \
    -epik_pH 7.4 \
    -epik_pHt 2.0 \
    -antibody_cdr_scheme Kabat \
    -samplewater \
    -include_epik_states \
    -propka_pH 7.4 \
    -f S-OPLS \
    -rmsd 0.3 \
    -watdist 5.0 \
    -JOBNAME "proteinprep_${PDBID}" \
    -WAIT \
    "$PREP_IN_MAE" "$OUT_MAE"
fi
echo "[OK] Prepped MAE: $OUT_MAE"

#（可选）转成 PDB 便于人工检查
# "$SCHRODINGER"/utilities/structconvert "$OUT_MAE" "$OUT_PDB" >/dev/null 2>&1 || true

########## 4) 在 MAE 中再次定位“最大配体”的 molecule 编号 & 中心 ##########
read -r LIG_MOL CENTER <<<"$(
"$SCHRODINGER"/run python3 - <<'PY' "$OUT_MAE"
import sys, math
from schrodinger.structure import StructureReader
from schrodinger.structutils import analyze
mae=sys.argv[1]
st=next(StructureReader(mae))

# ASL 集合
water=set(analyze.evaluate_asl(st,"water"))
protein=set(analyze.evaluate_asl(st,"protein"))

# 简单核酸识别（残基名法）
dna={"DA","DC","DG","DT","DI"}; rna={"A","C","G","U","I"}
nucleic=set(i for i,a in enumerate(st.atom,1) if (a.pdbres or "").strip().upper() in dna|rna)

# 按 molecule 编号统计“非蛋白/非核酸/非水”的重原子数
mol_to_atoms={}
for i,a in enumerate(st.atom,1):
  molno=getattr(a,"molecule_number", a.property.get("i_m_molecule",0))
  if i in protein or i in water or i in nucleic: continue
  if a.atomic_number<=1: continue
  if molno<=0: continue
  mol_to_atoms.setdefault(molno,[]).append(i)

if not mol_to_atoms:
  print("", end=""); sys.exit(1)

# 取重原子最多的 molecule 作为配体
lig_mol=max(mol_to_atoms.items(), key=lambda kv: len(kv[1]))[0]
idxs=mol_to_atoms[lig_mol]
xs=[st.atom[i].x for i in idxs]; ys=[st.atom[i].y for i in idxs]; zs=[st.atom[i].z for i in idxs]
cx=sum(xs)/len(xs); cy=sum(ys)/len(ys); cz=sum(zs)/len(zs)

print(lig_mol, f"{cx:.5f},{cy:.5f},{cz:.5f}")
PY
)" || true

if [[ -z "${LIG_MOL:-}" ]]; then
  echo "ERROR: 在 MAE 中未找到配体 molecule。"; exit 1
fi
echo ">> LIGAND_MOLECULE = ${LIG_MOL}"
echo ">> Ligand center    = ${CENTER}"

########## 5) 写 Grid 输入卡（以配体做参考），并生成网格 ##########
cat > "$GRID_IN" <<EOF
FORCEFIELD OPLS_2005
RECEP_FILE ${OUT_MAE}
LIGAND_MOLECULE ${LIG_MOL}
GRIDFILE ${GRID_ZIP}
EOF

echo "=== 运行 Glide 生成网格…"
"$SCHRODINGER"/glide "$GRID_IN" -OVERWRITE -HOST localhost -TMPLAUNCHDIR -WAIT
[[ -f "$GRID_ZIP" ]] && echo "[OK] 网格已生成：$GRID_ZIP" || { echo "ERROR: 未找到 $GRID_ZIP"; exit 1; }


$SCHRODINGER/ligprep \
  -WAIT \
  -ismi /root/project/ecust/g42mol/docked_script/raw_pdb/3R6R/ligs_lp.smi \
  -omae /root/project/ecust/g42mol/docked_script/raw_pdb/3R6R/ligs_lp.mae \
  -s 1
######### 6) （可选）对接模板 —— 你已有 ligs_lp.mae 则可直接对接 ##########
# 这里仅给模板，按需启用：

cat > "$DOCK_IN" <<EOF
FORCEFIELD   OPLS_2005
GRIDFILE ${GRID_ZIP}
LIGANDFILE /root/project/ecust/g42mol/docked_script/raw_pdb/3R6R/ligs_lp.mae
PRECISION SP
EOF
"$SCHRODINGER"/glide "$DOCK_IN" -OVERWRITE -adjust -HOST localhost:1 -TMPLAUNCHDIR -WAIT
echo "=== 完成。关键输出："
echo " - 选中配体：${CHOSEN_RESN} ${CHOSEN_CHAIN} ${CHOSEN_RESI}（原始PDB里的最大配体）"
echo " - 预处理结构：${OUT_MAE}"
echo " - LIGAND_MOLECULE：${LIG_MOL}（Prep 后的 molecule 编号）"
echo " - 网格文件：${GRID_ZIP}"
