import sys
from schrodinger import adapter
from schrodinger.structure import StructureWriter

if len(sys.argv) < 3:
    raise SystemExit("usage: <smiles> <outpath> [title]")

smiles  = sys.argv[1]
outpath = sys.argv[2]
title   = sys.argv[3] if len(sys.argv) > 3 else ""

# 先严格，再放宽立体化学
try:
    st = adapter.smiles_to_3d_structure(smiles, require_stereo=True)
except Exception:
    st = adapter.smiles_to_3d_structure(smiles, require_stereo=False)

if title:
    try:
        st.title = title
    except Exception:
        pass

with StructureWriter(outpath) as w:
    w.append(st)