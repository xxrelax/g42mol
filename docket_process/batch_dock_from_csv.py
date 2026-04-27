#!/usr/bin/env python3
import os, sys, csv, ast, shutil, gzip, time, datetime
from pathlib import Path
from subprocess import run, CalledProcessError, PIPE, STDOUT
from typing import List, Tuple, Dict, Optional
from multiprocessing import Pool
import multiprocessing as mp

# ===== 配置（可用环境变量覆盖） =====
SCHRO = os.environ.get("SCHRODINGER", "/opt/schrodinger2024-1")
CSV_PATH = os.environ.get("CSV", "/root/project/ecust/g42mol/data/g4ldb/cocrystal_pdb_and_smiles_by_sequence.csv")
# CSV_PATH = os.environ.get("CSV", "/root/project/ecust/g42mol/data/g4ldb/example.csv")
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/root/project/ecust/g42mol/batch_runs"))
HOST_OPT = os.environ.get("HOST_OPT", "-HOST localhost:1")
PH  = os.environ.get("PH")     # 例如 "7.4"5
PHT = os.environ.get("PHT")    # 例如 "2.0"
N_PROCS = int(os.environ.get("N_PROCS", "32"))
MAX_CLEAN_ATOMS = int(os.environ.get("MAX_CLEAN_ATOMS", "4000"))  # ★ 清洗后原子数阈值
NET_TIMEOUT = float(os.environ.get("NET_TIMEOUT", "25"))          # ★ 网络下载超时(s)

KEEP_RESN_CSV = os.environ.get(
    "KEEP_RESN_CSV",
    "HOH,WAT,H2O,SOL,DOD,ZN,MG,MN,FE,CA,NA,K,CL,CO,CU,NI,HEM,HEC,FAD,FMN,NAD,NAP,COA,SAH,SAM,PLP,ADP,ATP,GDP,GTP",
)

# 配体残基名白名单（始终当作配体加入候选）
LIG_RESN_WHITELIST = {r.strip().upper() for r in os.environ.get("LIG_RESN", "EWV").split(",") if r.strip()}

# 标准氨基酸三字码（蛋白质）
_AA_RES = {
    "ALA","ARG","ASN","ASP","ASX","CYS","GLN","GLU","GLX","GLY",
    "HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
    # 常见修饰/别名（按需可增补）
    "MSE","HIE","HID","HIP","CYX","CYM"
}
_NUC_RES = {"A","C","G","U","I","DA","DC","DG","DT","DI","DU","ADE","CYT","GUA","URI","THY"}

UTIL = {
    "getpdb":        f"{SCHRO}/utilities/getpdb",
    "structconvert": f"{SCHRO}/utilities/structconvert",
    "prepwizard":    f"{SCHRO}/utilities/prepwizard",
    "glide":         f"{SCHRO}/glide",
    "ligprep":       f"{SCHRO}/ligprep",
    "sdsubset":      f"{SCHRO}/utilities/sdsubset",
    "run_py":        f"{SCHRO}/run",
}

RECEPTORS_DIR = PROJECT_ROOT / "receptors"
DOCKING_DIR   = PROJECT_ROOT / "docking"
SUMMARY_DIR   = PROJECT_ROOT / "summary"
LIGAND_DIR    = PROJECT_ROOT / "ligand"
for d in (RECEPTORS_DIR, DOCKING_DIR, SUMMARY_DIR, LIGAND_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ===== 三类日志路径 =====
PROCESS_LOG = SUMMARY_DIR / "process.log"
SUCCESS_LOG = SUMMARY_DIR / "success.log"
FAILED_LOG  = SUMMARY_DIR / "failed.log"

# ===== tqdm（可选，未安装则优雅降级） =====
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x=None, total=None, desc=None, dynamic_ncols=None):
        return x if x is not None else range(total or 0)

# ===== 高性能日志：单独进程 + 队列，无需锁 =====
import json
import io

GRID_INNERBOX = os.environ.get("GRID_INNERBOX", "15, 15, 15")
GRID_OUTERBOX = os.environ.get("GRID_OUTERBOX", "30, 30, 30")

_LOG_MAXLEN = 2000
_LOG_QUEUE_MAXSIZE = int(os.environ.get("LOG_QUEUE_MAXSIZE", "10000"))


def glide_no_pose_in_log(log_text: str) -> bool:
    """根据 Glide 日志判断是否‘无可用构象’（不视为异常）"""
    if not log_text:
        return False
    txt = log_text.lower()
    keys = [
        "no good poses found",
        "0 poses",                  # 常见提示
        "no valid poses",           # 有些版本用这个
        "no conformations were generated",
    ]
    return any(k in txt for k in keys)


def compute_ligand_center(pdb_path: Path, chosen: Tuple[str, str, str]) -> Tuple[float, float, float]:
    """
    从原始/单模型 PDB 中，按 (resn, chain, resi) 精确匹配目标配体，
    计算其重原子（非氢）的几何中心 (x, y, z)。
    """
    kresn, kchain, kresi = chosen
    xs, ys, zs = [], [], []
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("HETATM"):
                continue
            if len(line) < 54:
                continue
            resn  = line[17:20].strip().upper()
            chain = line[21].strip()
            resi  = line[22:26].strip()
            if (resn, chain, resi) != (kresn, kchain, kresi):
                continue
            atom_name = line[12:16].strip().upper()
            if atom_name.startswith("H"):
                continue
            alt = line[16].strip()
            if alt not in ("", "A"):
                continue
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            xs.append(x); ys.append(y); zs.append(z)
    if not xs:
        raise StageError("GRID", "LIG_CENTER_EMPTY", f"pdb={pdb_path.name} chosen={kresn},{kchain},{kresi}")
    cx = sum(xs)/len(xs); cy = sum(ys)/len(ys); cz = sum(zs)/len(zs)
    return (cx, cy, cz)



def _fmt_time():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _truncate(s: str, n: int = _LOG_MAXLEN) -> str:
    if s is None:
        return ""
    s = str(s)
    return s if len(s) <= n else s[-n:]

def _open_append(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
    return fd

def _logger_worker(queue, process_path: str, success_path: str, failed_path: str):
    fds = {
        "process": _open_append(Path(process_path)),
        "success": _open_append(Path(success_path)),
        "failed":  _open_append(Path(failed_path)),
    }
    try:
        while True:
            item = queue.get()
            if item is None:
                break
            level = item.get("level")
            line = item.get("line", "")
            fd = fds.get(level)
            if fd is None:
                continue
            data = (line.rstrip() + "\n").encode("utf-8", "ignore")
            os.write(fd, data)
    except Exception:
        try:
            data = (f"[{_fmt_time()}][LOGGER_CRASH] logger worker crashed\n").encode("utf-8")
            os.write(fds["failed"], data)
        except Exception:
            pass
    finally:
        for fd in fds.values():
            try:
                os.close(fd)
            except Exception:
                pass

_LOG_QUEUE: Optional[mp.Queue] = None
_LOG_PROC: Optional[mp.Process] = None

def start_logger():
    global _LOG_QUEUE, _LOG_PROC
    if _LOG_QUEUE is not None:
        return
    _LOG_QUEUE = mp.Queue(maxsize=_LOG_QUEUE_MAXSIZE)
    _LOG_PROC = mp.Process(
        target=_logger_worker,
        args=(_LOG_QUEUE, str(PROCESS_LOG), str(SUCCESS_LOG), str(FAILED_LOG)),
        daemon=True
    )
    _LOG_PROC.start()

def stop_logger():
    global _LOG_QUEUE, _LOG_PROC
    try:
        if _LOG_QUEUE is not None:
            try:
                _LOG_QUEUE.put_nowait(None)
            except Exception:
                pass
    except Exception:
        pass
    if _LOG_PROC is not None:
        _LOG_PROC.join(timeout=5)
    _LOG_QUEUE = None
    _LOG_PROC = None

def _enqueue(level: str, line: str):
    try:
        if _LOG_QUEUE is not None:
            _LOG_QUEUE.put_nowait({"level": level, "line": line})
            return
    except Exception:
        pass
    path = {"process": PROCESS_LOG, "success": SUCCESS_LOG, "failed": FAILED_LOG}[level]
    try:
        fd = _open_append(path)
        os.write(fd, (line.rstrip() + "\n").encode("utf-8", "ignore"))
        os.close(fd)
    except Exception:
        pass

def log_process(msg: str, ctx: Optional[dict] = None):
    ctx = ctx or {}
    short = {k: _truncate(v) for k, v in ctx.items()}
    line = f"[{_fmt_time()}][PID={os.getpid()}] {msg}"
    if short:
        line += " | " + " ".join(f"{k}={v}" for k, v in short.items())
    _enqueue("process", line)

def log_success(msg: str, ctx: Optional[dict] = None):
    ctx = ctx or {}
    short = {k: _truncate(v) for k, v in ctx.items()}
    line = f"[{_fmt_time()}] {msg}"
    if short:
        line += " | " + " ".join(f"{k}={v}" for k, v in short.items())
    _enqueue("success", line)

def log_failed(reason: str, msg: str, ctx: Optional[dict] = None):
    ctx = ctx or {}
    short = {k: _truncate(v) for k, v in ctx.items()}
    line = f"[{_fmt_time()}][{reason}] {msg}"
    if short:
        line += " | " + " ".join(f"{k}={v}" for k, v in short.items())
    _enqueue("failed", line)

# ---------- 执行器 ----------
import subprocess  # 加这一行

def sh(cmd: List[str], cwd: Optional[Path] = None, check=True, capture=True, timeout: Optional[int] = 6000) -> str:
    try:
        res = run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=PIPE if capture else None,
            stderr=STDOUT if capture else None,
            text=True,
            timeout=timeout
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        raise CalledProcessError(-9, cmd, out + "\n[TIMEOUT] command exceeded timeout") from None
    if check and res.returncode != 0:
        out = res.stdout if res.stdout is not None else ""
        raise CalledProcessError(res.returncode, cmd, out)
    return res.stdout if capture else ""
# ---------- 预期跳过 ----------
class SkipTask(Exception):
    pass

# ---------- 阶段异常 ----------
class StageError(Exception):
    def __init__(self, stage: str, reason: str, detail: str = ""):
        super().__init__(f"{stage}:{reason}")
        self.stage = stage
        self.reason = reason
        self.detail = detail

# ---------- 简易文件锁（仅用于生成产物） ----------
class FileLock:
    def __init__(self, path: Path, poll=0.25, timeout=300, max_age=200):
        # max_age: 锁文件最大允许存在时间(s)，超过视为陈旧锁并清理
        self.lock = Path(str(path) + ".lock")
        self.poll = poll
        self.timeout = timeout
        self.max_age = max_age
        self._fh = None

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except Exception:
            return False

    def _maybe_break_stale(self):
        try:
            if not self.lock.exists():
                return
            # 1) mtime 太久：清理
            if (time.time() - self.lock.stat().st_mtime) > self.max_age:
                self.lock.unlink(missing_ok=True)
                return
            # 2) 读取 PID，不存在则清理
            try:
                with open(self.lock, "r") as f:
                    pid_txt = f.read().strip()
                    pid = int(pid_txt) if pid_txt.isdigit() else -1
            except Exception:
                pid = -1
            if pid <= 0 or (not self._pid_alive(pid)):
                self.lock.unlink(missing_ok=True)
        except Exception:
            # 任意失败不影响后续重试
            pass

    def acquire(self):
        start = time.time()
        while True:
            try:
                self.lock.parent.mkdir(parents=True, exist_ok=True)
                self._fh = os.open(str(self.lock), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self._fh, str(os.getpid()).encode())
                return
            except FileExistsError:
                # 检查陈旧锁
                self._maybe_break_stale()
                if time.time() - start > self.timeout:
                    raise TimeoutError(f"Timeout waiting for lock: {self.lock}")
                time.sleep(self.poll)

    def release(self):
        try:
            if self._fh is not None:
                os.close(self._fh)
            if self.lock.exists():
                self.lock.unlink(missing_ok=True)
        except Exception:
            pass

    def __enter__(self): self.acquire(); return self
    def __exit__(self, exc_type, exc, tb): self.release()

# ---------- 解析 CSV ----------
def parse_csv_rows(csv_path: Path) -> List[Tuple[str, str, List[str]]]:
    rows_out = []
    with open(csv_path, newline='') as f:
        rdr = csv.reader(f)
        rows = list(rdr)
    if not rows:
        return rows_out

    header = rows[0]
    def col_idx(name, default=None):
        name = name.lower()
        for i, h in enumerate(header):
            if h and str(h).strip().lower() == name:
                return i
        return default

    smiles_i  = col_idx("smiles", 1)
    ligand_i  = col_idx("ligandid", 2)  # 统一小写匹配
    matches_i = col_idx("matches", 4)

    start = 1 if any(h and str(h).lower()=="smiles" for h in header) else 0

    for row in rows[start:]:
        if len(row) <= max(smiles_i or 0, ligand_i or 0, matches_i or 0):
            continue
        smiles  = row[smiles_i].strip().strip('"')
        ligand  = row[ligand_i].strip().strip('"')
        matches = row[matches_i].strip()
        if not smiles or not ligand or not matches:
            continue
        try:
            lst = ast.literal_eval(matches)
            pdbs = [x.strip().upper() for x in lst if isinstance(x, str)]
        except Exception:
            pdbs = [x.strip().upper() for x in matches.replace('[','').replace(']','').replace("'","").split(',') if x.strip()]
        if pdbs:
            rows_out.append((smiles, ligand, pdbs))
    return rows_out

# ---------- 多模型 PDB -> 单模型 ----------
MODEL_IDX = int(os.environ.get("MODEL_IDX", "1"))  # 默认取第1个模型（1-based）

def ensure_single_model(raw_pdb: Path, model_idx: int = MODEL_IDX) -> Path:
    lines = raw_pdb.read_text(errors="ignore").splitlines(True)
    blocks = []
    cur = None
    for i, ln in enumerate(lines):
        rec = ln[:6].strip().upper()
        if rec == "MODEL":
            if cur is not None:
                blocks.append(cur)
            cur = {"start": i, "end": None}
        elif rec == "ENDMDL":
            if cur is not None:
                cur["end"] = i
                blocks.append(cur)
                cur = None
    if cur is not None:
        blocks.append(cur)
    if not blocks:
        return raw_pdb
    idx = max(1, min(model_idx, len(blocks))) - 1
    b = blocks[idx]
    s = b["start"]; e = b["end"] if b["end"] is not None else s
    header = []
    for ln in lines:
        rec = ln[:6].strip().upper()
        if rec in ("MODEL", "ATOM", "HETATM", "ANISOU", "TER"):
            break
        header.append(ln)
    model_chunk = lines[s:e+1] if e >= s else lines[s:s+1]
    out = raw_pdb.with_name(raw_pdb.stem + f"_model{idx+1}.pdb")
    with open(out, "w") as fout:
        fout.writelines(header)
        fout.writelines(model_chunk)
        if (not model_chunk) or (not str(model_chunk[-1]).startswith("END")):
            fout.write("END\n")
    return out

# ---------- 实用：统计 PDB 原子行 ----------
def count_atoms_in_pdb(pdb_path: Path) -> int:
    n = 0
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                n += 1
    return n

# ---------- CIF 下载 + 转换 ----------
def _http_download(url: str, out_path: Path, timeout: float = NET_TIMEOUT) -> bool:
    import urllib.request
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(out_path, "wb") as fout:
            shutil.copyfileobj(resp, fout)
        return True
    except Exception as e:
        log_process("http download fail", {"url": url, "err": str(e)})
        return False

def fetch_cif_then_make_pdb(pdbid: str, pdbdir: Path) -> Optional[Path]:
    """
    兜底策略：从 RCSB 拉取 .cif.gz / .cif，优先 .cif.gz
    下载后用 structconvert 转成 PDB，返回这个 PDB 路径；失败返回 None
    """
    pdbid = pdbid.upper()
    cif_gz = pdbdir / f"{pdbid}.cif.gz"
    cif    = pdbdir / f"{pdbid}.cif"
    out_pdb= pdbdir / f"{pdbid}_fromcif.pdb"

    if out_pdb.exists():
        return out_pdb

    ok = False
    if not cif_gz.exists():
        url_gz = f"https://files.rcsb.org/download/{pdbid}.cif.gz"
        log_process("download cif.gz", {"pdb": pdbid, "url": url_gz})
        ok = _http_download(url_gz, cif_gz)
    else:
        ok = True
    if ok and not cif.exists():
        try:
            with gzip.open(cif_gz, "rb") as fin, open(cif, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        except Exception as e:
            log_process("gunzip cif.gz fail", {"pdb": pdbid, "err": str(e)})
            ok = False

    if not ok:
        if not cif.exists():
            url = f"https://files.rcsb.org/download/{pdbid}.cif"
            log_process("download cif", {"pdb": pdbid, "url": url})
            ok = _http_download(url, cif)
        else:
            ok = True

    if not ok or not cif.exists():
        log_process("cif fallback fail", {"pdb": pdbid})
        return None

    try:
        sh([UTIL["structconvert"], str(cif.name), str(out_pdb.name)], cwd=pdbdir, capture=True)
    except CalledProcessError as e:
        (pdbdir / "cif2pdb.err.log").write_text(e.stdout or "")
        log_process("cif2pdb fail", {"pdb": pdbid, "code": e.returncode})
        return None

    if not out_pdb.exists():
        log_process("cif2pdb missing out", {"pdb": pdbid})
        return None

    log_process("cif fallback ok", {"pdb": pdbid, "pdb_from": str(out_pdb)})
    return out_pdb

# ---------- 受体 + 网格 ----------
def get_pdb_or_cif_as_pdb(pdbid: str) -> Optional[Path]:
    """
    优先 getpdb 获取 .pdb；失败则下载 .cif(.gz) 并 structconvert → .pdb
    成功返回一个存在的 .pdb 路径；失败返回 None
    """
    pdbid = pdbid.upper()
    pdbdir = RECEPTORS_DIR / pdbid
    pdbdir.mkdir(parents=True, exist_ok=True)
    raw_pdb = pdbdir / f"{pdbid}.pdb"

    # 1) 尝试 getpdb
    if not raw_pdb.exists():
        log_process("getpdb start", {"pdb": pdbid})
        try:
            sh([UTIL["getpdb"], pdbid], cwd=pdbdir, check=True, capture=True)
        except CalledProcessError as e:
            (pdbdir / "getpdb.err.log").write_text(e.stdout or "")
            log_process("getpdb fail", {"pdb": pdbid, "code": e.returncode})
        gz = raw_pdb.with_suffix(".pdb.gz")
        if gz.exists() and not raw_pdb.exists():
            try:
                with gzip.open(gz, "rb") as fin, open(raw_pdb, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            except Exception as e:
                log_process("gunzip pdb.gz fail", {"pdb": pdbid, "err": str(e)})
        if raw_pdb.exists():
            log_process("getpdb done", {"pdb": pdbid})

    if raw_pdb.exists():
        return raw_pdb

    # 2) 兜底 CIF
    return fetch_cif_then_make_pdb(pdbid, pdbdir)

def select_max_ligand_from_pdb(pdb_path: Path) -> Tuple[str, str, str]:
    water = {"HOH","WAT","H2O","SOL","DOD"}
    lig_counts: Dict[Tuple[str,str,str], int] = {}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("HETATM"):
                continue
            resn = line[17:20].strip().upper()
            if resn in water: continue
            atom = line[12:16].strip().upper()
            if atom.startswith("H"): continue
            alt = line[16].strip()
            if alt not in ("","A"): continue
            chain = line[21].strip()
            resi  = line[22:26].strip()
            key = (resn, chain, resi)
            lig_counts[key] = lig_counts.get(key, 0) + 1
    if not lig_counts:
        raise StageError("GRID", "NO_LIGAND_IN_PDB", f"pdb={pdb_path.name}")
    (resn, chain, resi), _ = max(lig_counts.items(), key=lambda kv: kv[1])
    return resn, chain, resi

# ---------- 清洗PDB：去除氨基酸（ATOM），仅保留白名单HETATM & 目标配体 ----------
def write_clean_pdb(raw_pdb: Path, out_pdb: Path, keep_resn_csv: str,
                    chosen: Tuple[str,str,str]) -> None:
    """
    输出一个“只含核酸 + 白名单HETATM（离子/辅因子/水等，不含目标配体）”的 PDB：
      - 丢弃所有蛋白氨基酸（_AA_RES）
      - 保留所有核酸残基（_NUC_RES）
      - 保留 KEEP_RESN_CSV 白名单 HETATM（离子/辅因子/水等）
      - ★ 不保留选中的目标配体 (resn/chain/resi)
      - 其它一律丢弃
    """
    keep = {r.strip().upper() for r in keep_resn_csv.split(",") if r.strip()}
    kresn, kchain, kresi = chosen

    with open(raw_pdb, "r", errors="ignore") as fin, open(out_pdb, "w") as fou:
        for line in fin:
            if len(line) < 6:
                continue
            rec = line[0:6].strip().upper()
            if rec not in ("ATOM", "HETATM"):
                continue

            resn  = line[17:20].strip().upper()
            chain = line[21].strip()
            resi  = line[22:26].strip()

            # 核酸直接保留
            if resn in _NUC_RES:
                fou.write(line); continue
            # ★ 目标配体：现在不再保留
            if (resn, chain, resi) == (kresn, kchain, kresi):
                continue
            # 白名单 HETATM（离子/辅因子/水等）
            if rec == "HETATM" and resn in keep:
                fou.write(line); continue
            # 其它丢弃
            continue


def prep_receptor_and_grid(pdbid: str) -> Path:
    pdbdir = RECEPTORS_DIR / pdbid
    pdbdir.mkdir(parents=True, exist_ok=True)
    raw_pdb = get_pdb_or_cif_as_pdb(pdbid)
    if raw_pdb is None:
        raise SkipTask(f"GETSTRUCT_404: {pdbid} cannot fetch PDB or CIF")

    single_pdb = ensure_single_model(raw_pdb)

    grid_zip = pdbdir / "glide-grid.zip"
    if grid_zip.exists():
        return grid_zip

    with FileLock(grid_zip):
        if grid_zip.exists():
            return grid_zip

        clean_pdb   = pdbdir / f"{pdbid}_clean.pdb"
        prep_in_mae = pdbdir / "prep_in.mae"
        out_mae     = pdbdir / "receptor_for_grid.mae"
        grid_in     = pdbdir / "glide-grid.in"

        log_process("grid start", {"pdb": pdbid})
        try:
            # 1) 先选“最大”配体，并计算其中心（在清洗前完成）
            resn, chain, resi = select_max_ligand_from_pdb(single_pdb)
            lig_center = compute_ligand_center(single_pdb, (resn, chain, resi))
            log_process("grid choose_lig", {"pdb": pdbid, "lig": f"{resn} {chain} {resi}",
                                            "center": f"{lig_center[0]:.3f},{lig_center[1]:.3f},{lig_center[2]:.3f}"})

            # 2) 清洗受体：不包含目标配体，但保留核酸与白名单 HETATM
            write_clean_pdb(single_pdb, clean_pdb, KEEP_RESN_CSV, (resn, chain, resi))

            clean_atoms = count_atoms_in_pdb(clean_pdb)
            if clean_atoms > MAX_CLEAN_ATOMS:
                msg = f"CLEAN_ATOMS_GT_THRESHOLD: {pdbid} clean_atoms={clean_atoms} threshold={MAX_CLEAN_ATOMS}"
                log_failed("SKIP", msg, {"pdb": pdbid, "clean_atoms": clean_atoms, "th": MAX_CLEAN_ATOMS})
                log_process("task skip", {"pdb": pdbid, "reason": msg})
                raise SkipTask(msg)

            # 3) PDB → MAE，预处理（仅受体，无配体）
            sh([UTIL["structconvert"], str(clean_pdb.name), str(prep_in_mae.name)], cwd=pdbdir, capture=True)

            prep_cmd = [
                UTIL["prepwizard"],
                "-fillsidechains","-disulfides","-assign_all_residues","-rehtreat",
                "-max_states","1","-epik_pH", PH or "7.4","-epik_pHt", PHT or "2.0",
                "-antibody_cdr_scheme","Kabat","-samplewater","-include_epik_states",
                "-propka_pH", PH or "7.4","-f","S-OPLS","-rmsd","0.3","-watdist","5.0",
                "-JOBNAME", f"proteinprep_{pdbid}",
                "-WAIT", str(prep_in_mae.name), str(out_mae.name)
            ]
            sh(prep_cmd, cwd=pdbdir)

            # 4) 生成 Glide grid 输入：用中心 + 盒，而非 LIGAND_MOLECULE
            cx, cy, cz = lig_center
            grid_in.write_text(
                "FORCEFIELD OPLS_2005\n"
                f"RECEP_FILE {out_mae}\n"
                f"GRID_CENTER {cx:.3f}, {cy:.3f}, {cz:.3f}\n"
                f"INNERBOX {GRID_INNERBOX}\n"
                f"OUTERBOX {GRID_OUTERBOX}\n"
                f"GRIDFILE {grid_zip}\n"
            )

            cmd = [UTIL["glide"], str(grid_in), "-OVERWRITE", "-TMPLAUNCHDIR", "-WAIT"]
            if HOST_OPT.strip():
                cmd += HOST_OPT.split()
            log_process("grid glide_grid_run", {"pdb": pdbid})
            out = sh(cmd, cwd=pdbdir, capture=True)
            (pdbdir / "glide-grid.log").write_text(out or "")

            if not grid_zip.exists():
                raise StageError("GRID", "GRID_FAIL", "glide-grid.zip not created")

            log_process("grid done", {"pdb": pdbid})
        except StageError:
            raise
        except CalledProcessError as e:
            raise StageError("GRID", "GRID_CMD_FAIL",
                             f"cmd={' '.join(e.cmd)}\nlast_out:\n{(e.stdout or '')[-2000:]}")
        except Exception as e:
            raise StageError("GRID", "GRID_UNKNOWN", str(e))
    return grid_zip


# ---------- LigPrep 缓存 ----------
def get_or_make_ligprep_mae(ligand_id: str, smiles: str) -> Path:
    lig_dir = LIGAND_DIR / ligand_id.replace("/", "_").replace(":", "_").replace(";", "_").replace(" ", "_")
    lig_dir.mkdir(parents=True, exist_ok=True)

    ligs_raw = lig_dir / "ligs_raw.maegz"   # 先生成的 3D 容器
    ligs_lp_maegz = lig_dir / "ligs_lp.maegz"  # LigPrep 最终输出
    if ligs_lp_maegz.exists():
        return ligs_lp_maegz

    with FileLock(ligs_lp_maegz):
        if ligs_lp_maegz.exists():
            return ligs_lp_maegz
        log_process("ligprep start", {"lig": ligand_id})
        try:
            # ① 用 Schrödinger Python 把 SMILES → 3D → 写成 .maegz
            smiles2mae_code = r"""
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
"""

            # 用 $SCHRODINGER/run 调用 Python，argv 传参最安全
            sh([UTIL["run_py"], "python3", "-c", smiles2mae_code, smiles, ligs_raw.name, ligand_id],
               cwd=lig_dir, capture=True)
            if not ligs_raw.exists():
                raise StageError("LIGPREP", "RAW3D_MISSING",
                                 f"lig={ligand_id} | failed to write {ligs_raw.name} from SMILES")

            # ② 准备 LigPrep 输入文件，并运行 LigPrep
            ligprep_in = lig_dir / "ligs_lp.in"
            ligprep_in.write_text(
                f"INPUT_FILE_NAME   {ligs_raw.name}\n"
                "MAX_ATOMS   500\n"
                "FORCE_FIELD   16\n"
                "EPIKX   no\n"
                "EPIK   yes\n"
                "EPIK_METAL_BINDING   no\n"
                "INCLUDE_ORIGINAL_STATE   no\n"
                "DETERMINE_CHIRALITIES   no\n"
                "IGNORE_CHIRALITIES   no\n"
                "NUM_STEREOISOMERS   32\n"
                f"OUT_MAE   {ligs_lp_maegz.name}\n"
            )

            cmd = [UTIL["ligprep"], "-WAIT", "-inp", ligprep_in.name, "-JOBNAME", "ligprep_1"]
            if PH:  cmd += ["-ph", str(PH)]
            if PHT: cmd += ["-pht", str(PHT)]
            if HOST_OPT.strip():
                cmd += HOST_OPT.split()

            out = sh(cmd, cwd=lig_dir, capture=True)
            (lig_dir / "ligprep.log").write_text(out or "")

            if not ligs_lp_maegz.exists():
                raise StageError("LIGPREP", "NO_OUTPUT_MAE", f"lig={ligand_id}")

            log_process("ligprep done", {"lig": ligand_id})
        except CalledProcessError as e:
            raise StageError("LIGPREP", "LIGPREP_CMD_FAIL",
                             f"lig={ligand_id}\ncmd={' '.join(e.cmd)}\nlast_out:\n{(e.stdout or '')[-2000:]}")
        except StageError:
            raise
        except Exception as e:
            raise StageError("LIGPREP", "LIGPREP_UNKNOWN", f"lig={ligand_id} detail={e}")

    return ligs_lp_maegz


# ---------- Glide 对接 ----------
def run_glide_sp(grid_zip: Path, ligprep_mae: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    jobname = "glide-dock_SP"
    dock_in = out_dir / f"{jobname}.in"
    existing = list(out_dir.glob("*_lib.sdf.gz")) + list(out_dir.glob("*_lib.sd.gz"))
    if existing:
        log_process("glide_sp skip (pose exists)", {"out": str(out_dir), "pose": existing[0].name})
        return existing[0]
    dock_in.write_text(
        "FORCEFIELD   OPLS_2005\n"
        f"GRIDFILE {grid_zip}\n"
        f"LIGANDFILE {ligprep_mae}\n"
        "PRECISION SP\n"
        "POSE_OUTTYPE ligandlib_sd\n"
    )
    cmd = [UTIL["glide"], str(dock_in), "-OVERWRITE", "-TMPLAUNCHDIR", "-WAIT"]
    if HOST_OPT.strip():
        cmd += HOST_OPT.split()
    log_process("glide_sp start", {"out": str(out_dir)})

    try:
        logtxt = sh(cmd, cwd=out_dir, capture=True)
        (out_dir / f"{jobname}.log").write_text(logtxt or "")
    except CalledProcessError as e:
        raise StageError("GLIDE_SP", "GLIDE_CMD_FAIL",
                         f"out={out_dir}\ncmd={' '.join(e.cmd)}\nlast_out:\n{(e.stdout or '')[-2000:]}")

    # 先尝试找输出（两类后缀都兼容）
    candidates = [
        out_dir / f"{jobname}_lib.sdfgz",
        out_dir / f"{jobname}_lib.sd.gz",
        out_dir / "glide-dock_lib.sdf.gz",
        out_dir / "glide-dock_lib.sd.gz",
    ]
    sdf_gz = next((p for p in candidates if p.exists()), None)
    if not sdf_gz:
        hits = list(out_dir.glob("*_lib.sdf.gz")) + list(out_dir.glob("*_lib.sd.gz"))
        sdf_gz = hits[0] if hits else None

    # 如果没有文件，但 log 显示 no poses —— 记状态，不抛异常
    if not sdf_gz or not sdf_gz.exists():
        try:
            log_text = (out_dir / f"{jobname}.log").read_text(errors="ignore")
        except Exception:
            log_text = ""
        if glide_no_pose_in_log(log_text):
            log_success("GLIDE_NO_POSE", {"out": str(out_dir)})
            log_process("glide_sp done (no poses)", {"out": str(out_dir)})
            return None  # 用 None 表示无 pose，但流程成功结束
        # 否则，确实是异常
        listing = "\n".join(sorted(p.name for p in out_dir.iterdir())) if out_dir.exists() else ""
        raise StageError("GLIDE_SP", "NO_SDF_OUTPUT", f"out={out_dir}\nfiles:\n{listing}")

    # 有输出：转成未压缩 .sdf（方便下游）
    out_sdf = out_dir / (sdf_gz.name.replace(".sdfgz", ".sdf").replace(".sdf.gz", ".sdf"))
    try:
        sh([UTIL["structconvert"], sdf_gz.name, out_sdf.name], cwd=out_dir, capture=True)
    except CalledProcessError as e:
        log_process("structconvert fail (pose gz -> sdf)", {"dir": str(out_dir), "code": e.returncode})

    log_process("glide_sp done", {"out": str(out_dir), "pose_gz": sdf_gz.name, "pose_sdf": out_sdf.name})
    return sdf_gz


# ---------- 单条目 ----------
def docking_one(task):
    pdbid, ligand_id, smiles = task
    safe_lig = ligand_id.replace("/", "_").replace(":", "_").replace(";", "_").replace(" ", "_")
    ldir = DOCKING_DIR / pdbid / safe_lig
    (ldir / "logs").mkdir(parents=True, exist_ok=True)

    ctx_base = {"pdb": pdbid, "lig": ligand_id}
    log_process("task start", ctx_base)

    try:
        grid_zip = (RECEPTORS_DIR / pdbid / "glide-grid.zip")
        if not grid_zip.exists():
            grid_zip = prep_receptor_and_grid(pdbid)

        ligs_lp_mae = get_or_make_ligprep_mae(ligand_id, smiles)

        ligs_lp_local = ldir / "ligs_lp.maegz"
        if not ligs_lp_local.exists():
            try:
                shutil.copy2(ligs_lp_mae, ligs_lp_local)
            except Exception:
                ligs_lp_local = ligs_lp_mae
        log_process("copy ligand mae", {"src": str(ligs_lp_mae), "dst": str(ligs_lp_local), **ctx_base})

        sdfgz = run_glide_sp(grid_zip, ligs_lp_local, ldir)

        recep_src = RECEPTORS_DIR / pdbid / "receptor_for_grid.mae"
        recep_dst = ldir / "receptor.mae"
        if recep_src.exists() and not recep_dst.exists():
            shutil.copy2(recep_src, recep_dst)
            try:
                sh([UTIL["structconvert"], recep_dst.name, "receptor.pdb"], cwd=ldir, capture=True)
            except CalledProcessError:
                log_process("structconvert fail (receptor mae->pdb)", {"dir": str(ldir)})

        if sdfgz is None:
            # 正常完成但无 pose
            log_success("OK_NO_POSE", {"pdb": pdbid, "lig": ligand_id, "status": "NO GOOD POSES FOUND"})
        else:
            log_success("OK", {"pdb": pdbid, "lig": ligand_id, "sdfgz": str(sdfgz)})
    except SkipTask as e:
        log_failed("SKIP", f"PDB={pdbid} LIG={ligand_id} -> {e}", ctx_base)
        log_process("task skip", {**ctx_base, "reason": str(e)})

    except StageError as e:
        msg = f"PDB={pdbid} LIG={ligand_id} STAGE={e.stage} REASON={e.reason}"
        if e.detail:
            tail = e.detail[-2000:] if isinstance(e.detail, str) else str(e.detail)
            msg += f" DETAIL:\n{tail}"
        log_failed(e.reason, msg, ctx_base)
        log_process("task fail", {**ctx_base, "stage": e.stage, "reason": e.reason})

    except Exception as e:
        reason = "UNKNOWN"
        msg = f"PDB={pdbid} LIG={ligand_id} EXC={type(e).__name__} MSG={e}"
        log_failed(reason, msg, ctx_base)
        log_process("task fail", {**ctx_base, "stage": "UNKNOWN", "reason": type(e).__name__})

# ---------- 主程序 ----------
def main():
    rows = parse_csv_rows(Path(CSV_PATH))
    if not rows:
        print("CSV 中未解析到有效行。"); sys.exit(1)

    tasks = []
    for smiles, ligand_id, pdb_list in rows:
        for pdbid in pdb_list:
            # docking_one((pdbid.upper(), ligand_id, smiles)) # for test
            tasks.append((pdbid.upper(), ligand_id, smiles))

    print(f"总任务数：{len(tasks)} | 并发进程：{N_PROCS}")

    start_logger()
    log_process("batch start", {"ntasks": len(tasks), "nprocs": N_PROCS})
    try:
        with Pool(processes=N_PROCS) as pool:
            for _ in tqdm(pool.imap_unordered(docking_one, tasks),
                          total=len(tasks), desc="Docking", dynamic_ncols=True):
                pass
        log_process("batch done", {"ntasks": len(tasks)})
    finally:
        stop_logger()

    print("\n=== 全部完成 ===")
    print(f" - 过程日志：  {PROCESS_LOG}")
    print(f" - 成功清单：  {SUCCESS_LOG}")
    print(f" - 失败清单：  {FAILED_LOG}")

if __name__ == "__main__":
    main()
