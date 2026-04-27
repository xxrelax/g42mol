#!/usr/bin/env python3
import os
import sys
import gzip
import shutil
import time
import datetime
import subprocess
from pathlib import Path
from subprocess import run, PIPE, STDOUT, CalledProcessError
from multiprocessing import Pool
from typing import Optional, Tuple, List, Dict


# =========================
# 基础配置
# =========================

SCHRO = os.environ.get("SCHRODINGER", "/opt/schrodinger2024-1")

BASE_DIR = Path(os.environ.get(
    "BASE_DIR",
    "/root/project/ecust/wkng42mol/g42mol/4l7v_generation"
))

RECEPTOR_PDB = Path(os.environ.get(
    "RECEPTOR_PDB",
    str(BASE_DIR / "2l7v_only_pdb.pdb")
))

SDF_DIR = Path(os.environ.get(
    "SDF_DIR",
    str(BASE_DIR / "output")
))

WORK_DIR = Path(os.environ.get(
    "WORK_DIR",
    str(BASE_DIR / "docking_results")
))

HOST_OPT = os.environ.get("HOST_OPT", "-HOST localhost:1")
N_PROCS = int(os.environ.get("N_PROCS", "8"))

PH = os.environ.get("PH", "7.4")
PHT = os.environ.get("PHT", "2.0")

GRID_INNERBOX = os.environ.get("GRID_INNERBOX", "15, 15, 15")
GRID_OUTERBOX = os.environ.get("GRID_OUTERBOX", "30, 30, 30")

# 如果 PDB 中没有原配体，可以手动指定：
# export GRID_CENTER="12.3, 45.6, 78.9"
GRID_CENTER_ENV = os.environ.get("GRID_CENTER")

MAX_CLEAN_ATOMS = int(os.environ.get("MAX_CLEAN_ATOMS", "200000"))

KEEP_WATERS = os.environ.get("KEEP_WATERS", "0") == "1"


UTIL = {
    "structconvert": f"{SCHRO}/utilities/structconvert",
    "prepwizard":    f"{SCHRO}/utilities/prepwizard",
    "glide":         f"{SCHRO}/glide",
    "ligprep":       f"{SCHRO}/ligprep",
}


RECEPTOR_DIR = WORK_DIR / "receptor"
DOCKING_DIR = WORK_DIR / "dockings"
SUMMARY_DIR = WORK_DIR / "summary"

for d in (RECEPTOR_DIR, DOCKING_DIR, SUMMARY_DIR):
    d.mkdir(parents=True, exist_ok=True)

PROCESS_LOG = SUMMARY_DIR / "process.log"
SUCCESS_LOG = SUMMARY_DIR / "success.log"
FAILED_LOG = SUMMARY_DIR / "failed.log"


# =========================
# 日志
# =========================

def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_log(path: Path, line: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def log_process(msg: str, ctx: Optional[dict] = None):
    ctx = ctx or {}
    extra = " ".join(f"{k}={v}" for k, v in ctx.items())
    append_log(PROCESS_LOG, f"[{now()}][PID={os.getpid()}] {msg} {extra}")


def log_success(msg: str, ctx: Optional[dict] = None):
    ctx = ctx or {}
    extra = " ".join(f"{k}={v}" for k, v in ctx.items())
    append_log(SUCCESS_LOG, f"[{now()}] {msg} {extra}")


def log_failed(reason: str, msg: str, ctx: Optional[dict] = None):
    ctx = ctx or {}
    extra = " ".join(f"{k}={v}" for k, v in ctx.items())
    append_log(FAILED_LOG, f"[{now()}][{reason}] {msg} {extra}")


# =========================
# 工具函数
# =========================

class StageError(Exception):
    def __init__(self, stage: str, reason: str, detail: str = ""):
        super().__init__(f"{stage}:{reason}")
        self.stage = stage
        self.reason = reason
        self.detail = detail


class FileLock:
    def __init__(self, path: Path, poll: float = 0.25, timeout: int = 600, max_age: int = 3600):
        self.lock = Path(str(path) + ".lock")
        self.poll = poll
        self.timeout = timeout
        self.max_age = max_age
        self._fd = None

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except Exception:
            return False

    def _break_stale(self):
        try:
            if not self.lock.exists():
                return

            age = time.time() - self.lock.stat().st_mtime
            if age > self.max_age:
                self.lock.unlink(missing_ok=True)
                return

            try:
                pid_txt = self.lock.read_text().strip()
                pid = int(pid_txt) if pid_txt.isdigit() else -1
            except Exception:
                pid = -1

            if pid <= 0 or not self._pid_alive(pid):
                self.lock.unlink(missing_ok=True)

        except Exception:
            pass

    def acquire(self):
        start = time.time()
        while True:
            try:
                self.lock.parent.mkdir(parents=True, exist_ok=True)
                self._fd = os.open(str(self.lock), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self._fd, str(os.getpid()).encode())
                return
            except FileExistsError:
                self._break_stale()
                if time.time() - start > self.timeout:
                    raise TimeoutError(f"Timeout waiting for lock: {self.lock}")
                time.sleep(self.poll)

    def release(self):
        try:
            if self._fd is not None:
                os.close(self._fd)
            self.lock.unlink(missing_ok=True)
        except Exception:
            pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


def sh(cmd: List[str], cwd: Optional[Path] = None, check: bool = True,
       capture: bool = True, timeout: int = 12000) -> str:
    try:
        res = run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=PIPE if capture else None,
            stderr=STDOUT if capture else None,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        raise CalledProcessError(-9, cmd, out + "\n[TIMEOUT] command exceeded timeout") from None

    if check and res.returncode != 0:
        raise CalledProcessError(res.returncode, cmd, res.stdout or "")

    return res.stdout or ""


def safe_name(path: Path) -> str:
    name = path.stem
    for ch in ["/", ":", ";", " ", "\t", "\n", "\\"]:
        name = name.replace(ch, "_")
    return name


def count_atoms_in_pdb(pdb_path: Path) -> int:
    n = 0
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                n += 1
    return n


def parse_grid_center_env() -> Optional[Tuple[float, float, float]]:
    if not GRID_CENTER_ENV:
        return None

    parts = [x.strip() for x in GRID_CENTER_ENV.split(",")]
    if len(parts) != 3:
        raise ValueError("GRID_CENTER 格式应为：x,y,z，例如 12.3,45.6,78.9")

    return float(parts[0]), float(parts[1]), float(parts[2])


# =========================
# PDB 处理
# =========================

WATER_RESN = {"HOH", "WAT", "H2O", "SOL", "DOD"}

AA_RESN = {
    "ALA", "ARG", "ASN", "ASP", "ASX", "CYS", "GLN", "GLU", "GLX", "GLY",
    "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
    "TYR", "VAL", "MSE", "HIE", "HID", "HIP", "CYX", "CYM",
}

NUC_RESN = {
    "A", "C", "G", "U", "I",
    "DA", "DC", "DG", "DT", "DI", "DU",
    "ADE", "CYT", "GUA", "URI", "THY",
}


def select_largest_hetatm_ligand(pdb_path: Path) -> Tuple[str, str, str]:
    """
    从 PDB 中选择重原子数最多的 HETATM 残基作为参考配体。
    返回：resn, chain, resi
    """
    lig_counts: Dict[Tuple[str, str, str], int] = {}

    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("HETATM"):
                continue
            if len(line) < 54:
                continue

            resn = line[17:20].strip().upper()
            if resn in WATER_RESN:
                continue

            atom_name = line[12:16].strip().upper()
            if atom_name.startswith("H"):
                continue

            alt = line[16].strip()
            if alt not in ("", "A"):
                continue

            chain = line[21].strip()
            resi = line[22:26].strip()

            key = (resn, chain, resi)
            lig_counts[key] = lig_counts.get(key, 0) + 1

    if not lig_counts:
        raise StageError(
            "GRID",
            "NO_REFERENCE_LIGAND",
            "PDB 中没有可用于确定口袋中心的 HETATM 配体。请手动设置 GRID_CENTER='x,y,z'"
        )

    chosen, natoms = max(lig_counts.items(), key=lambda kv: kv[1])
    log_process("reference ligand selected", {
        "resn": chosen[0],
        "chain": chosen[1],
        "resi": chosen[2],
        "heavy_atoms": natoms,
    })
    return chosen


def compute_ligand_center(pdb_path: Path, chosen: Tuple[str, str, str]) -> Tuple[float, float, float]:
    kresn, kchain, kresi = chosen
    xs, ys, zs = [], [], []

    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("HETATM"):
                continue
            if len(line) < 54:
                continue

            resn = line[17:20].strip().upper()
            chain = line[21].strip()
            resi = line[22:26].strip()

            if (resn, chain, resi) != (kresn, kchain, kresi):
                continue

            atom_name = line[12:16].strip().upper()
            if atom_name.startswith("H"):
                continue

            alt = line[16].strip()
            if alt not in ("", "A"):
                continue

            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            xs.append(x)
            ys.append(y)
            zs.append(z)

    if not xs:
        raise StageError("GRID", "LIGAND_CENTER_EMPTY", f"chosen={chosen}")

    return sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)


def write_clean_receptor_pdb(raw_pdb: Path, clean_pdb: Path,
                             reference_ligand: Optional[Tuple[str, str, str]]) -> None:
    """
    生成受体 PDB：
    - 保留蛋白 ATOM
    - 保留核酸 ATOM/HETATM
    - 删除参考配体
    - 默认删除水
    - 保留金属离子和其它非水 HETATM
    """
    with open(raw_pdb, "r", errors="ignore") as fin, open(clean_pdb, "w") as fout:
        for line in fin:
            if len(line) < 54:
                continue

            rec = line[0:6].strip().upper()
            if rec not in ("ATOM", "HETATM"):
                continue

            resn = line[17:20].strip().upper()
            chain = line[21].strip()
            resi = line[22:26].strip()

            if reference_ligand is not None and (resn, chain, resi) == reference_ligand:
                continue

            if resn in WATER_RESN and not KEEP_WATERS:
                continue

            # 保留蛋白和核酸
            if rec == "ATOM":
                fout.write(line)
                continue

            # 保留核酸 HETATM
            if resn in NUC_RESN:
                fout.write(line)
                continue

            # 保留非水 HETATM，例如金属、辅因子
            if rec == "HETATM" and resn not in WATER_RESN:
                fout.write(line)
                continue

        fout.write("END\n")


# =========================
# Receptor + Grid
# =========================

def prepare_receptor_and_grid() -> Path:
    """
    准备 receptor_for_grid.mae 和 glide-grid.zip。
    如果已经存在 glide-grid.zip，则直接复用。
    """
    if not RECEPTOR_PDB.exists():
        raise FileNotFoundError(f"找不到受体 PDB：{RECEPTOR_PDB}")

    grid_zip = RECEPTOR_DIR / "glide-grid.zip"
    if grid_zip.exists():
        return grid_zip

    with FileLock(grid_zip):
        if grid_zip.exists():
            return grid_zip

        log_process("prepare receptor/grid start", {"pdb": RECEPTOR_PDB})

        clean_pdb = RECEPTOR_DIR / "receptor_clean.pdb"
        prep_in_mae = RECEPTOR_DIR / "prep_in.mae"
        receptor_mae = RECEPTOR_DIR / "receptor_for_grid.mae"
        grid_in = RECEPTOR_DIR / "glide-grid.in"

        try:
            manual_center = parse_grid_center_env()

            reference_ligand = None
            if manual_center is not None:
                center = manual_center
                log_process("use manual grid center", {
                    "center": f"{center[0]:.3f},{center[1]:.3f},{center[2]:.3f}"
                })
            else:
                reference_ligand = select_largest_hetatm_ligand(RECEPTOR_PDB)
                center = compute_ligand_center(RECEPTOR_PDB, reference_ligand)
                log_process("computed grid center", {
                    "center": f"{center[0]:.3f},{center[1]:.3f},{center[2]:.3f}",
                    "lig": f"{reference_ligand[0]} {reference_ligand[1]} {reference_ligand[2]}",
                })

            write_clean_receptor_pdb(RECEPTOR_PDB, clean_pdb, reference_ligand)

            natoms = count_atoms_in_pdb(clean_pdb)
            log_process("clean receptor atoms", {"natoms": natoms})

            if natoms <= 0:
                raise StageError("RECEPTOR", "EMPTY_RECEPTOR", "清洗后 receptor_clean.pdb 没有 ATOM/HETATM")
            if natoms > MAX_CLEAN_ATOMS:
                raise StageError(
                    "RECEPTOR",
                    "TOO_MANY_ATOMS",
                    f"clean receptor atoms={natoms}, threshold={MAX_CLEAN_ATOMS}"
                )

            # PDB -> MAE
            out = sh(
                [UTIL["structconvert"], clean_pdb.name, prep_in_mae.name],
                cwd=RECEPTOR_DIR,
                capture=True
            )
            (RECEPTOR_DIR / "structconvert_receptor.log").write_text(out or "")

            # Protein Preparation Wizard
            prep_cmd = [
                UTIL["prepwizard"],
                "-fillsidechains",
                "-disulfides",
                "-assign_all_residues",
                "-rehtreat",
                "-max_states", "1",
                "-epik_pH", str(PH),
                "-epik_pHt", str(PHT),
                "-propka_pH", str(PH),
                "-f", "S-OPLS",
                "-rmsd", "0.3",
                "-watdist", "5.0",
                "-JOBNAME", "proteinprep_local",
                "-WAIT",
                prep_in_mae.name,
                receptor_mae.name,
            ]

            out = sh(prep_cmd, cwd=RECEPTOR_DIR, capture=True)
            (RECEPTOR_DIR / "prepwizard.log").write_text(out or "")

            if not receptor_mae.exists():
                raise StageError("RECEPTOR", "PREPWIZARD_NO_OUTPUT", str(receptor_mae))

            cx, cy, cz = center

            grid_in.write_text(
                "FORCEFIELD OPLS_2005\n"
                f"RECEP_FILE {receptor_mae}\n"
                f"GRID_CENTER {cx:.3f}, {cy:.3f}, {cz:.3f}\n"
                f"INNERBOX {GRID_INNERBOX}\n"
                f"OUTERBOX {GRID_OUTERBOX}\n"
                f"GRIDFILE {grid_zip}\n"
            )

            cmd = [UTIL["glide"], str(grid_in), "-OVERWRITE", "-TMPLAUNCHDIR", "-WAIT"]
            if HOST_OPT.strip():
                cmd += HOST_OPT.split()

            out = sh(cmd, cwd=RECEPTOR_DIR, capture=True)
            (RECEPTOR_DIR / "glide-grid.log").write_text(out or "")

            if not grid_zip.exists():
                raise StageError("GRID", "GRID_NOT_CREATED", str(grid_zip))

            log_process("prepare receptor/grid done", {"grid": grid_zip})

        except CalledProcessError as e:
            raise StageError(
                "GRID",
                "CMD_FAIL",
                f"cmd={' '.join(e.cmd)}\nreturncode={e.returncode}\nlast_out:\n{(e.stdout or '')[-4000:]}"
            )

    return grid_zip


# =========================
# LigPrep for SDF
# =========================

def ligprep_sdf(sdf_path: Path) -> Path:
    """
    对单个 SDF 做 LigPrep，输出 maegz。
    如果你确认 output/*.sdf 已经完全适合 Glide，也可以跳过 LigPrep；
    但一般建议先做 LigPrep。
    """
    ligand_name = safe_name(sdf_path)
    lig_dir = WORK_DIR / "ligprep" / ligand_name
    lig_dir.mkdir(parents=True, exist_ok=True)

    out_mae = lig_dir / "ligs_lp.maegz"
    if out_mae.exists():
        return out_mae

    with FileLock(out_mae):
        if out_mae.exists():
            return out_mae

        local_sdf = lig_dir / sdf_path.name
        if not local_sdf.exists():
            shutil.copy2(sdf_path, local_sdf)

        ligprep_in = lig_dir / "ligprep.in"
        ligprep_in.write_text(
            f"INPUT_FILE_NAME   {local_sdf.name}\n"
            "MAX_ATOMS   500\n"
            "FORCE_FIELD   16\n"
            "EPIKX   no\n"
            "EPIK   yes\n"
            "EPIK_METAL_BINDING   no\n"
            "INCLUDE_ORIGINAL_STATE   no\n"
            "DETERMINE_CHIRALITIES   no\n"
            "IGNORE_CHIRALITIES   no\n"
            "NUM_STEREOISOMERS   32\n"
            f"OUT_MAE   {out_mae.name}\n"
        )

        cmd = [
            UTIL["ligprep"],
            "-WAIT",
            "-inp", ligprep_in.name,
            "-JOBNAME", f"ligprep_{ligand_name}",
        ]

        if PH:
            cmd += ["-ph", str(PH)]
        if PHT:
            cmd += ["-pht", str(PHT)]
        if HOST_OPT.strip():
            cmd += HOST_OPT.split()

        try:
            log_process("ligprep start", {"sdf": sdf_path.name})
            out = sh(cmd, cwd=lig_dir, capture=True)
            (lig_dir / "ligprep.log").write_text(out or "")

            if not out_mae.exists():
                raise StageError("LIGPREP", "NO_OUTPUT", str(out_mae))

            log_process("ligprep done", {"sdf": sdf_path.name, "out": out_mae})

        except CalledProcessError as e:
            raise StageError(
                "LIGPREP",
                "CMD_FAIL",
                f"sdf={sdf_path}\ncmd={' '.join(e.cmd)}\nreturncode={e.returncode}\nlast_out:\n{(e.stdout or '')[-4000:]}"
            )

    return out_mae


# =========================
# Glide Docking
# =========================

def glide_no_pose_in_log(log_text: str) -> bool:
    if not log_text:
        return False
    txt = log_text.lower()
    keys = [
        "no good poses found",
        "0 poses",
        "no valid poses",
        "no conformations were generated",
    ]
    return any(k in txt for k in keys)


def run_glide_sp(grid_zip: Path, lig_mae: Path, sdf_path: Path) -> Optional[Path]:
    ligand_name = safe_name(sdf_path)
    out_dir = DOCKING_DIR / ligand_name
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = list(out_dir.glob("*_lib.sdf.gz")) + list(out_dir.glob("*_lib.sd.gz"))
    if existing:
        log_process("dock skip existing pose", {"sdf": sdf_path.name, "pose": existing[0].name})
        return existing[0]

    local_lig = out_dir / "ligs_lp.maegz"
    if not local_lig.exists():
        shutil.copy2(lig_mae, local_lig)

    jobname = "glide-dock_SP"
    dock_in = out_dir / f"{jobname}.in"

    dock_in.write_text(
        "FORCEFIELD   OPLS_2005\n"
        f"GRIDFILE {grid_zip}\n"
        f"LIGANDFILE {local_lig}\n"
        "PRECISION SP\n"
        "POSE_OUTTYPE ligandlib_sd\n"
    )

    cmd = [UTIL["glide"], str(dock_in), "-OVERWRITE", "-TMPLAUNCHDIR", "-WAIT"]
    if HOST_OPT.strip():
        cmd += HOST_OPT.split()

    try:
        log_process("glide dock start", {"sdf": sdf_path.name})
        out = sh(cmd, cwd=out_dir, capture=True)
        log_file = out_dir / f"{jobname}.log"
        log_file.write_text(out or "")

    except CalledProcessError as e:
        raise StageError(
            "GLIDE_SP",
            "CMD_FAIL",
            f"sdf={sdf_path}\ncmd={' '.join(e.cmd)}\nreturncode={e.returncode}\nlast_out:\n{(e.stdout or '')[-4000:]}"
        )

    hits = list(out_dir.glob("*_lib.sdf.gz")) + list(out_dir.glob("*_lib.sd.gz"))
    if not hits:
        log_text = ""
        try:
            log_text = (out_dir / f"{jobname}.log").read_text(errors="ignore")
        except Exception:
            pass

        if glide_no_pose_in_log(log_text):
            log_process("glide dock done no pose", {"sdf": sdf_path.name})
            return None

        listing = "\n".join(sorted(p.name for p in out_dir.iterdir()))
        raise StageError("GLIDE_SP", "NO_SDF_OUTPUT", f"sdf={sdf_path}\nfiles:\n{listing}")

    pose_gz = hits[0]

    # 转成普通 sdf，方便后续查看
    out_sdf = out_dir / pose_gz.name.replace(".sdf.gz", ".sdf").replace(".sd.gz", ".sdf")
    try:
        sh([UTIL["structconvert"], pose_gz.name, out_sdf.name], cwd=out_dir, capture=True)
    except CalledProcessError as e:
        log_process("structconvert pose failed", {
            "sdf": sdf_path.name,
            "code": e.returncode,
        })

    log_process("glide dock done", {"sdf": sdf_path.name, "pose": pose_gz.name})
    return pose_gz


# =========================
# 单个 SDF 任务
# =========================

def dock_one_sdf(sdf_path_str: str):
    sdf_path = Path(sdf_path_str)

    try:
        grid_zip = prepare_receptor_and_grid()
        lig_mae = ligprep_sdf(sdf_path)
        pose = run_glide_sp(grid_zip, lig_mae, sdf_path)

        if pose is None:
            log_success("OK_NO_POSE", {"sdf": sdf_path.name})
        else:
            log_success("OK", {"sdf": sdf_path.name, "pose": pose})

    except StageError as e:
        msg = f"SDF={sdf_path} STAGE={e.stage} REASON={e.reason}"
        if e.detail:
            msg += f"\nDETAIL:\n{e.detail[-4000:]}"
        log_failed(e.reason, msg, {"sdf": sdf_path.name})

    except Exception as e:
        msg = f"SDF={sdf_path} EXC={type(e).__name__} MSG={e}"
        log_failed("UNKNOWN", msg, {"sdf": sdf_path.name})


# =========================
# 主程序
# =========================

def main():
    if not RECEPTOR_PDB.exists():
        print(f"找不到 receptor pdb: {RECEPTOR_PDB}")
        sys.exit(1)

    if not SDF_DIR.exists():
        print(f"找不到 SDF 目录: {SDF_DIR}")
        sys.exit(1)

    sdf_files = sorted(SDF_DIR.glob("*.sdf"))
    if not sdf_files:
        print(f"{SDF_DIR} 中没有找到 .sdf 文件")
        sys.exit(1)

    print(f"受体 PDB: {RECEPTOR_PDB}")
    print(f"SDF 目录: {SDF_DIR}")
    print(f"输出目录: {WORK_DIR}")
    print(f"SDF 数量: {len(sdf_files)}")
    print(f"并发进程: {N_PROCS}")

    log_process("batch start", {
        "receptor": RECEPTOR_PDB,
        "sdf_dir": SDF_DIR,
        "nsdf": len(sdf_files),
        "nprocs": N_PROCS,
    })

    # 先在主进程准备 receptor/grid，避免多个 worker 同时抢
    try:
        prepare_receptor_and_grid()
    except Exception as e:
        log_failed("GRID_PREP_FAIL", f"{type(e).__name__}: {e}")
        raise

    if N_PROCS <= 1:
        for sdf in sdf_files:
            dock_one_sdf(str(sdf))
    else:
        with Pool(processes=N_PROCS) as pool:
            for _ in pool.imap_unordered(dock_one_sdf, [str(p) for p in sdf_files]):
                pass

    log_process("batch done", {"nsdf": len(sdf_files)})

    print("\n=== 完成 ===")
    print(f"过程日志: {PROCESS_LOG}")
    print(f"成功日志: {SUCCESS_LOG}")
    print(f"失败日志: {FAILED_LOG}")
    print(f"对接结果: {DOCKING_DIR}")


if __name__ == "__main__":
    main()