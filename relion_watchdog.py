#!/usr/bin/env python3
"""
relion_watchdog.py  —  Live monitor for RELION helical refinement

Connects via SSH, reads run.out + model.star, plots convergence in real time.
Class maps are rendered on the server (no X11 needed) and downloaded as PNGs.

INSTALL (once):
    local:  pip install matplotlib numpy
    server: python3 with mrcfile, numpy, matplotlib (for class-map PNGs)

USAGE:
    python relion_watchdog.py [--job-dir /path/to/Class3D/jobNNN] [--interval 60]

Last job_dir is cached in <tmpdir>/relion_watchdog.json (no credentials).

CONTROLS:
    || Pause / > Resume  — suspend / restart polling
    View Maps            — generate class-map PNGs on server, download, display
    Download Maps        — copy latest reconstruction MRCs to ./<project>_<job>/ (cwd)
    Quit                 — clean exit
"""

import os, sys, re, json, time, io, queue, threading, tempfile, argparse
import shlex, subprocess
from pathlib import Path

# ── dependency check ──────────────────────────────────────────────────────────
_missing = []
for _p in ('matplotlib', 'numpy'):
    try:
        __import__(_p)
    except ImportError:
        _missing.append(_p)
if _missing:
    print(f'Install: pip install {" ".join(_missing)}')
    sys.exit(1)

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.animation as animation
from matplotlib.widgets import Button

# ── constants ─────────────────────────────────────────────────────────────────
DEFAULT_HOST     = 'HOST'
DEFAULT_USER     = 'USER'
DEFAULT_INTERVAL = 60
CONFIG_PATH      = Path(tempfile.gettempdir()) / 'relion_watchdog.json'
REMOTE_PNG_DIR   = '/tmp/relion_watchdog_pngs'   # on the server

COLORS  = {'c1': '#3266ad', 'c2': '#c45b1e', 'c3': '#2a7f4e',
           'c4': '#8b4a8b', 'c5': '#c4a21e', 'c6': '#1ea4c4'}
LSTYLES = {'c1': '-',       'c2': '--',       'c3': ':',
           'c4': '-.',      'c5': '-',        'c6': '--'}
MARKERS = {'c1': 'o',       'c2': 's',        'c3': '^',
           'c4': 'D',       'c5': 'v',        'c6': '<'}

# ── Python script that runs ON THE SERVER to generate class-map PNGs ──────────
_SERVER_SCRIPT = r'''
import sys, os, mrcfile, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

job_dir, iter_str, n_cls_str, outdir, half_str = sys.argv[1:]
n         = int(iter_str)
n_cls     = int(n_cls_str)
use_half  = (half_str == '1')
os.makedirs(outdir, exist_ok=True)

for cls in range(1, n_cls + 1):
    if use_half:
        path = f"{job_dir}/run_it{n:03d}_half1_class{cls:03d}.mrc"
    else:
        path = f"{job_dir}/run_it{n:03d}_class{cls:03d}.mrc"
    outpath = f"{outdir}/it{n:03d}_cls{cls:03d}.png"
    try:
        with mrcfile.open(path, mode='r', permissive=True) as mf:
            data = mf.data.copy().astype(float)
        nz, ny, nx = data.shape

        # Average a thin central slab (boosts SNR vs. a single noisy slice)
        def slab(axis, c, half=2):
            sl = [slice(None)] * 3
            sl[axis] = slice(max(c - half, 0), c + half + 1)
            return data[tuple(sl)].mean(axis=axis)

        slices = [
            (slab(0, nz//2), f"XY  z={nz//2}"),
            (slab(1, ny//2), f"XZ  y={ny//2}"),
            (slab(2, nx//2), f"YZ  x={nx//2}"),
        ]

        # Light 3x3 smoothing (numpy only) to suppress speckle
        def smooth(a):
            p = np.pad(a, 1, mode='edge')
            return sum(p[i:i + a.shape[0], j:j + a.shape[1]]
                       for i in range(3) for j in range(3)) / 9.0
        slices = [(smooth(s), l) for s, l in slices]

        # One shared window for all three views, from robust stats of the
        # central slabs: black = solvent level, white = bright protein density.
        allv = np.concatenate([s.ravel() for s, _ in slices])
        lo = np.percentile(allv, 20)          # ~solvent / background
        hi = np.percentile(allv, 99.7)        # near-peak density
        if hi <= lo:
            lo, hi = allv.min(), allv.max() + 1e-9
        GAMMA = 0.8                           # <1 brightens mid-densities

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor='#111')
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.93, wspace=0.02)
        for ax, (sl, lbl) in zip(axes, slices):
            img = np.clip((sl - lo) / (hi - lo), 0, 1) ** GAMMA
            ax.imshow(img, cmap='gray', vmin=0, vmax=1, origin='lower',
                      aspect='equal', interpolation='bicubic')
            ax.set_title(lbl, color='#ccc', fontsize=11, pad=3)
            ax.axis('off')
        plt.savefig(outpath, dpi=130, bbox_inches='tight', pad_inches=0.02,
                    facecolor='#111')
        plt.close()
        print(f"OK {outpath}", flush=True)
    except Exception as e:
        print(f"ERR cls {cls}: {e}", file=sys.stderr, flush=True)
'''

# ── config ────────────────────────────────────────────────────────────────────
def load_cfg() -> dict:
    if CONFIG_PATH.exists():
        try: return json.loads(CONFIG_PATH.read_text())
        except Exception: pass
    return {}

def save_cfg(d: dict):
    d = {k: v for k, v in d.items() if k != '_pw'}   # never store credentials
    CONFIG_PATH.write_text(json.dumps(d, indent=2))
    CONFIG_PATH.chmod(0o600)

# ── run.out parsers ───────────────────────────────────────────────────────────
def _parse_run_out_class3d(text: str) -> list:
    """
    3D Classification: split on 'Expectation iteration N of M'.
    Each block yields resolution, accuracy, and per-class twist/rise.
    """
    iters = []
    parts = re.split(r'Expectation iteration (\d+) of \d+', text)
    i = 1
    while i + 1 < len(parts):
        n   = int(parts[i])
        blk = parts[i + 1]
        entry = {'iter': n}

        res = re.findall(r'CurrentResolution=\s*([\d.]+)\s*Angstroms', blk)
        if res:
            entry['resolution'] = float(res[0])

        m = re.search(
            r'[Aa]ccuracy angles=\s*([\d.]+)\s*degrees[^;]*;\s*offsets=\s*([\d.]+)',
            blk)
        if m:
            entry['acc_angles']  = float(m.group(1))
            entry['acc_offsets'] = float(m.group(2))

        cls_hits = re.findall(
            r'\(Class (\d+)\)[^\n]*twist\s*=\s*([-\d.]+)\s*degrees,\s*rise\s*=\s*([\d.]+)',
            blk)
        if cls_hits:
            for cid, tw, ri in cls_hits:
                entry[f'twist_c{cid}'] = float(tw)
                entry[f'rise_c{cid}']  = float(ri)
        else:
            m2 = re.search(
                r'helical twist\s*=\s*([-\d.]+)\s*degrees,\s*rise\s*=\s*([\d.]+)', blk)
            if m2:
                entry['twist_c1'] = float(m2.group(1))
                entry['rise_c1']  = float(m2.group(2))

        iters.append(entry)
        i += 2

    return sorted(iters, key=lambda x: x['iter'])


def _parse_run_out_refine(text: str) -> list:
    """
    3D Auto-Refine: parse line-by-line.

    Key differences from classification:
      - Blocks split on 'Auto-refine: Iteration= N' (not 'Expectation iteration N of M')
      - Resolution and accuracy for iteration N appear at the START of iteration N+1's block
      - Twist/rise for iteration N appears AFTER 'Expectation iteration N':
          iter 1:  "For all classes, helical twist = X degrees, rise = Y Angstroms."
          iter 2+: "Averaged helical twist = X degrees, rise = Y Angstroms."
      - CurrentResolution= used as fallback resolution for the last (still-running) iteration
    """
    iters: dict = {}
    ar_iter  = None   # current 'Auto-refine: Iteration= N'
    exp_iter = None   # current 'Expectation iteration N'

    for raw in text.splitlines():
        line = raw.strip()

        # ── New auto-refine iteration header ──────────────────────────────
        m = re.match(r'Auto-refine:\s*Iteration=\s*(\d+)', line)
        if m:
            ar_iter = int(m.group(1))
            iters.setdefault(ar_iter, {'iter': ar_iter})
            continue

        # ── Resolution (result of previous iteration) ─────────────────────
        m = re.match(r'Auto-refine:\s*Resolution=\s*([\d.]+)', line)
        if m and ar_iter is not None and ar_iter > 1:
            prev = ar_iter - 1
            iters.setdefault(prev, {'iter': prev})
            iters[prev].setdefault('resolution', float(m.group(1)))
            continue

        # ── Accuracy angles + offsets (result of previous iteration) ──────
        m = re.match(
            r'Auto-refine:\s*Estimated accuracy angles=\s*([\d.]+)\s*degrees;\s*offsets=\s*([\d.]+)',
            line)
        if m and ar_iter is not None and ar_iter > 1:
            prev = ar_iter - 1
            iters.setdefault(prev, {'iter': prev})
            iters[prev]['acc_angles']  = float(m.group(1))
            iters[prev]['acc_offsets'] = float(m.group(2))
            continue

        # ── Expectation step marker ───────────────────────────────────────
        m = re.match(r'Expectation iteration\s+(\d+)\s*$', line)
        if m:
            exp_iter = int(m.group(1))
            iters.setdefault(exp_iter, {'iter': exp_iter})
            continue

        # ── Twist / rise iter 1: "For all classes, helical twist = X ..." ─
        m = re.match(
            r'For all classes,\s*helical twist\s*=\s*([-\d.]+)\s*degrees,\s*rise\s*=\s*([\d.]+)',
            line)
        if m and exp_iter is not None:
            iters.setdefault(exp_iter, {'iter': exp_iter})
            iters[exp_iter]['twist_c1'] = float(m.group(1))
            iters[exp_iter]['rise_c1']  = float(m.group(2))
            continue

        # ── Twist / rise iter 2+: "Averaged helical twist = X ..." ────────
        m = re.match(
            r'Averaged helical twist\s*=\s*([-\d.]+)\s*degrees,\s*rise\s*=\s*([\d.]+)',
            line)
        if m and exp_iter is not None:
            iters.setdefault(exp_iter, {'iter': exp_iter})
            iters[exp_iter]['twist_c1'] = float(m.group(1))
            iters[exp_iter]['rise_c1']  = float(m.group(2))
            continue

        # ── CurrentResolution: fallback for last (still-running) iteration ─
        m = re.match(r'CurrentResolution=\s*([\d.]+)\s*Angstroms', line)
        if m and ar_iter is not None:
            iters.setdefault(ar_iter, {'iter': ar_iter})
            iters[ar_iter].setdefault('resolution', float(m.group(1)))
            continue

    return sorted(iters.values(), key=lambda x: x['iter'])


def parse_run_out(text: str, job_type: str = 'classification') -> list:
    """Dispatch to the correct parser based on job type."""
    if job_type == 'refine':
        return _parse_run_out_refine(text)
    return _parse_run_out_class3d(text)

# ── model.star parser ─────────────────────────────────────────────────────────
def parse_model_star(text: str) -> list:
    classes, headers, active = [], [], False
    for raw in text.splitlines():
        line = raw.strip()
        if 'data_model_classes' in line:
            active = True; headers = []; continue
        if not active: continue
        if line in ('loop_', ''): continue
        if line.startswith('data_'): break
        if line.startswith('_rln'):
            headers.append(line.split('#')[0].strip()); continue
        if headers:
            vals = line.split()
            if len(vals) >= len(headers):
                classes.append(dict(zip(headers, vals[:len(headers)])))
    return classes

def attach_class_res(remote, iters: list, cache: dict, job_type: str):
    """Add res_c<i> (= _rlnEstimatedResolution per class, from each iteration's
    model.star) to every iteration entry. Finished iterations are cached."""
    if job_type == 'refine' or not iters:
        return
    last_it = iters[-1]['iter']
    for e in iters:
        n = e['iter']
        res = cache.get(n)
        if res is None or n >= last_it:
            try:
                cl = parse_model_star(remote.read_model_star_head(n))
                new = [float(c.get('_rlnEstimatedResolution', 'nan')) for c in cl]
                if new:
                    res = new; cache[n] = new
            except Exception as ex:
                if n >= last_it:                  # still running: model.star not written yet
                    pass
                elif ('err', n) not in cache:     # report each failing iter once
                    cache[('err', n)] = True
                    print(f'[res] iter {n}: model.star not readable ({ex})')
        for ci, v in enumerate(res or [], 1):
            if v == v and v > 0:
                e[f'res_c{ci}'] = v

# ── SSH remote (OpenSSH + ControlMaster; no stored password) ──────────────────
class Remote:
    def __init__(self, host, user, job_dir, use_half_maps: bool = False):
        self.host = host; self.user = user
        self.job_dir = job_dir.rstrip('/')
        self.use_half_maps = use_half_maps   # True for Refine3D (half1_class001.mrc)
        self.target = f'{user}@{host}'
        self._lock = threading.Lock()        # kept for API compatibility
        cp = os.path.expanduser('~/.ssh/cm-%r@%h:%p')
        self._opts = ['-o', f'ControlPath={cp}', '-o', 'ControlMaster=auto',
                      '-o', 'ControlPersist=12h', '-o', 'ServerAliveInterval=30']

    # -- low level ---------------------------------------------------------
    def _ssh(self, cmd: str, data: bytes = None, timeout: float = 300,
             stdout=subprocess.PIPE):
        """Run cmd remotely through the shared connection (never prompts)."""
        return subprocess.run(['ssh', *self._opts, '-o', 'BatchMode=yes',
                               self.target, cmd],
                              input=data, stdout=stdout, stderr=subprocess.PIPE,
                              timeout=timeout)

    def _out(self, cmd: str, **kw) -> bytes:
        r = self._ssh(cmd, **kw)
        if r.returncode != 0:
            raise IOError(r.stderr.decode(errors='replace').strip()
                          or f'remote command failed ({r.returncode}): {cmd}')
        return r.stdout

    def connect(self):
        """Open (or reuse) the shared connection. May prompt for the password
        once in this terminal if no master connection exists yet."""
        if self.is_alive():
            return
        r = subprocess.run(['ssh', *self._opts, self.target, 'true'], timeout=120)
        if r.returncode != 0 or not self.is_alive():
            raise ConnectionError(f'ssh to {self.target} failed')

    def reconnect(self):
        self.connect()

    def disconnect(self):
        pass   # leave the shared connection open for other tools / next run

    def is_alive(self):
        try:
            return subprocess.run(['ssh', *self._opts, '-O', 'check', self.target],
                                  capture_output=True, timeout=15).returncode == 0
        except Exception:
            return False

    def listdir(self, path: str) -> list:
        return self._out(f'ls -1 {shlex.quote(path)}').decode().split()

    def size(self, path: str) -> int:
        return int(self._out(f'stat -c %s {shlex.quote(path)}').decode().strip())

    def _read(self, path):
        return self._out(f'cat {shlex.quote(path)}').decode('utf-8', errors='replace')

    def read_run_out(self):     return self._read(f'{self.job_dir}/run.out')

    def read_model_star(self, n):
        """Read the model.star for iteration n (half1_model.star for refine jobs)."""
        if self.use_half_maps:
            return self._read(f'{self.job_dir}/run_it{n:03d}_half1_model.star')
        return self._read(f'{self.job_dir}/run_it{n:03d}_model.star')

    def read_model_star_head(self, n, nbytes=32768):
        """Only the first nbytes of model.star (data_model_classes is at the top;
        the full file is >1 MB because of FSC tables / orientation PDFs)."""
        name = (f'run_it{n:03d}_half1_model.star' if self.use_half_maps
                else f'run_it{n:03d}_model.star')
        return self._out(f'head -c {int(nbytes)} '
                         f'{shlex.quote(self.job_dir + "/" + name)}'
                         ).decode('utf-8', errors='replace')

    def latest_iter(self):
        """Highest iteration with any star file (model, optimiser, or half1_model)."""
        try: files = self.listdir(self.job_dir)
        except Exception: return None
        nums = [int(m.group(1)) for f in files
                if (m := re.match(r'run_it(\d+)_(model|optimiser|half1_model)\.star$', f))]
        return max(nums) if nums else None

    def latest_model_star_iter(self):
        """Highest iteration that has a model.star (or half1_model.star for refine)."""
        try: files = self.listdir(self.job_dir)
        except Exception: return None
        if self.use_half_maps:
            pat = r'run_it(\d+)_half1_model\.star$'
        else:
            pat = r'run_it(\d+)_model\.star$'
        nums = [int(m.group(1)) for f in files if (m := re.match(pat, f))]
        return max(nums) if nums else None

    def latest_iter_with_maps(self):
        """Highest iteration that has a class map MRC on disk (ready to render)."""
        try: files = self.listdir(self.job_dir)
        except Exception: return None
        if self.use_half_maps:
            pat = re.compile(r'run_it(\d+)_half1_class001\.mrc$')
        else:
            pat = re.compile(r'run_it(\d+)_class001\.mrc$')
        nums = [int(m.group(1)) for f in files if (m := pat.match(f))]
        return max(nums) if nums else None

    def write_script(self, remote_path: str, content: str):
        self._out(f'cat > {shlex.quote(remote_path)}', data=content.encode())

    def exec_wait(self, cmd: str) -> tuple:
        """Run cmd on remote, wait for completion, return (stdout, stderr, exit_code)."""
        r = self._ssh(cmd)
        return (r.stdout.decode(errors='replace'),
                r.stderr.decode(errors='replace'), r.returncode)

    def download(self, remote_path: str, local_path: str):
        tmp = local_path + '.part'
        try:
            with open(tmp, 'wb') as fh:
                r = self._ssh(f'cat {shlex.quote(remote_path)}', stdout=fh,
                              timeout=3600)
            if r.returncode != 0:
                raise IOError(r.stderr.decode(errors='replace').strip()
                              or f'download failed: {remote_path}')
            os.replace(tmp, local_path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def remote_exists(self, path: str) -> bool:
        return self._ssh(f'test -e {shlex.quote(path)}').returncode == 0

    def detect_n_classes(self) -> int:
        """Count classes from the highest iteration that has class MRC files.

        Strategy:
        1. Find the latest iteration with the anchor file (class001.mrc or half1_class001.mrc).
        2. Count all classXXX files for that iteration using the same naming pattern.
        """
        try: files = self.listdir(self.job_dir)
        except Exception: return 3

        if self.use_half_maps:
            anchor_re = re.compile(r'run_it(\d+)_half1_class001\.mrc$')
        else:
            anchor_re = re.compile(r'run_it(\d+)_class001\.mrc$')

        latest = None
        for f in files:
            m = anchor_re.match(f)
            if m:
                n = int(m.group(1))
                if latest is None or n > latest:
                    latest = n

        if latest is None:
            return 3

        if self.use_half_maps:
            count_re = re.compile(rf'run_it{latest:03d}_half1_class(\d+)\.mrc$')
        else:
            count_re = re.compile(rf'run_it{latest:03d}_class(\d+)\.mrc$')

        count = sum(1 for f in files if count_re.match(f))
        print(f'[detect] iter {latest:03d}: found {count} class MRC file(s)')
        return count if count > 0 else 3

# ── generate class-map PNGs on the server ────────────────────────────────────
def generate_server_pngs(remote: Remote, n: int, n_classes: int,
                          local_dir: str) -> list:
    """
    Upload a small Python script, run it on the server, download the PNGs.
    Returns list of local PNG paths (one per class) that exist after the call.
    """
    remote_script = f'{REMOTE_PNG_DIR}/make_pngs.py'

    # Ensure remote dir exists, then write script
    remote.exec_wait(f'mkdir -p "{REMOTE_PNG_DIR}"')
    remote.write_script(remote_script, _SERVER_SCRIPT)

    # Execute and print all output for debugging
    half_flag = '1' if remote.use_half_maps else '0'
    cmd = (f'python3 {remote_script} '
           f'"{remote.job_dir}" {n} {n_classes} "{REMOTE_PNG_DIR}" {half_flag}')
    stdout, stderr, code = remote.exec_wait(cmd)
    if stdout.strip():
        print(f'[server stdout] {stdout.strip()}')
    if stderr.strip():
        print(f'[server stderr] {stderr.strip()}')
    if code != 0:
        print(f'[server] script exited with code {code}')

    # Download available PNGs
    local_paths = []
    for cls in range(1, n_classes + 1):
        remote_png = f'{REMOTE_PNG_DIR}/it{n:03d}_cls{cls:03d}.png'
        local_png  = os.path.join(local_dir, f'it{n:03d}_cls{cls:03d}.png')
        try:
            remote.download(remote_png, local_png)
            local_paths.append(local_png)
        except Exception as e:
            print(f'[download] class {cls}: {e}')
            local_paths.append(None)

    return local_paths

# ── window sizing ─────────────────────────────────────────────────────────────
WINDOW_FRACTION = 0.75  # default report window = 75 % of screen width AND height

import functools

@functools.lru_cache(maxsize=1)
def _screen_size() -> tuple:
    """Main-monitor size. Never opens a Tk window (that caused a stray window)."""
    if sys.platform == 'darwin':
        try:                               # pure ctypes, no GUI toolkit
            import ctypes
            cg = ctypes.CDLL('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
            cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
            d = cg.CGMainDisplayID()
            w, h = int(cg.CGDisplayPixelsWide(d)), int(cg.CGDisplayPixelsHigh(d))
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
        try:
            import subprocess
            out = subprocess.run(
                ['osascript', '-e',
                 'tell application "Finder" to get bounds of window of desktop'],
                capture_output=True, text=True, timeout=5).stdout
            x0, y0, x1, y1 = [int(v) for v in out.split(',')]
            return x1 - x0, y1 - y0
        except Exception:
            pass
    else:
        try:
            import tkinter
            r = tkinter.Tk(); r.withdraw()
            w, h = r.winfo_screenwidth(), r.winfo_screenheight()
            r.destroy()
            return int(w), int(h)
        except Exception:
            pass
    return 1920, 1080

def _default_figsize() -> tuple:
    sw, sh = _screen_size()
    dpi = plt.rcParams['figure.dpi']
    return (sw * WINDOW_FRACTION / dpi, sh * WINDOW_FRACTION / dpi)

def _fs(x: float) -> float:
    """Font size scaled to window width (reference design width: 16 in)."""
    return x * max(0.7, min(1.0, _default_figsize()[0] / 16.0))

# ── download reconstructions ─────────────────────────────────────────────────
def project_job_name(job_dir: str) -> str:
    """'/.../MyProject/Class3D/job012/' -> 'MyProject_job012'."""
    parts = [p for p in job_dir.replace('\\', '/').split('/') if p]
    job = next((p for p in reversed(parts) if re.fullmatch(r'job\d+', p)), parts[-1])
    jt = next((i for i, p in enumerate(parts)
               if p in ('Class3D', 'Refine3D', 'InitialModel', 'Class2D')), None)
    if jt is not None and jt > 0:
        project = parts[jt - 1]
    else:
        ji = parts.index(job)
        project = parts[ji - 2] if ji >= 2 else 'relion'
    return re.sub(r'[^\w.\-]+', '_', f'{project}_{job}')

def download_reconstructions(remote: Remote, n: int, local_root: Path,
                             progress=None) -> tuple:
    """
    Download the reconstruction MRCs of iteration n (plus final-run maps and the
    model.star, when present) into <local_root>/<project>_<job>/.
    Returns (folder, [files]). Existing files of identical size are skipped.
    """
    dest = Path(local_root) / project_job_name(remote.job_dir)
    dest.mkdir(parents=True, exist_ok=True)

    files = remote.listdir(remote.job_dir)

    it = f'run_it{n:03d}_'
    wanted = [f for f in files if
              (f.startswith(it) and (f.endswith('.mrc') or f.endswith('_model.star')))
              or re.fullmatch(r'run(_half\d)?_class\d+(_unfil)?\.mrc', f)
              or f in ('run_data.star', 'run_model.star')]
    wanted.sort()
    got = []
    for k, f in enumerate(wanted, 1):
        rp, lp = f'{remote.job_dir}/{f}', dest / f
        try:
            size = remote.size(rp)
            if lp.exists() and lp.stat().st_size == size:
                got.append(str(lp)); continue
            if progress: progress(f'downloading {k}/{len(wanted)}: {f}')
            remote.download(rp, str(lp))
            got.append(str(lp))
        except Exception as e:
            print(f'[download] {f}: {e}')
    return dest, got

# ── live plot ─────────────────────────────────────────────────────────────────
class LivePlot:
    def __init__(self, n_classes: int = 3, job_type: str = 'classification'):
        self.n_classes = n_classes
        self.job_type  = job_type   # 'classification' or 'refine'
        self.data      : list        = []
        self.star_cls  : list        = []
        self.paused    : bool        = False
        self._ts       : str         = '—'
        self._status   : str         = 'starting…'
        self._q        : queue.Queue = queue.Queue()   # (data, star_cls, status)
        self._map_q    : queue.Queue = queue.Queue()   # list of local PNG paths

        plt.rcParams.update({'font.size': _fs(9)})

        type_lbl = '3D Auto-Refine' if job_type == 'refine' else '3D Classification'
        fw, fh = _default_figsize()
        self.fig = plt.figure(figsize=(fw, fh))
        self.fig.suptitle(f'RELION Watchdog  —  {type_lbl}',
                          fontsize=_fs(12), weight='bold', y=0.99)

        # Give more vertical space to the map panel when there is only one class
        map_h = 13 if n_classes == 1 else 10
        outer = self.fig.add_gridspec(
            3, 1,
            height_ratios=[8, map_h, 0.6],
            hspace=0.35,
            left=0.09, right=0.92, top=0.91, bottom=0.10)

        # Row 0: 2×2 data plots
        top = outer[0].subgridspec(2, 2, hspace=0.75, wspace=0.50)
        self.axes = {
            'res'  : self.fig.add_subplot(top[0, 0]),
            'acc'  : self.fig.add_subplot(top[0, 1]),
            'twist': self.fig.add_subplot(top[1, 0]),
            'rise' : self.fig.add_subplot(top[1, 1]),
        }
        self._acc2 = None    # twin y-axis for accuracy (recreated each draw)

        # Row 1: class-map thumbnails (image) + metadata text row below each
        bb = outer[1].get_position(self.fig)
        n_rows = -(-n_classes // 3)                    # ceil(n/3), max 3 per row
        n_cols = -(-n_classes // n_rows)               # balanced columns
        maps_outer = self.fig.add_gridspec(
            2 * n_rows, n_cols,
            height_ratios=[6, 2.2] * n_rows,
            left=0.01, right=0.99, bottom=bb.y0, top=bb.y1,
            hspace=0.30, wspace=0.02)
        self.map_axes = [self.fig.add_subplot(maps_outer[2 * (i // n_cols), i % n_cols])
                         for i in range(n_classes)]
        self.map_text_axes = [self.fig.add_subplot(maps_outer[2 * (i // n_cols) + 1, i % n_cols])
                               for i in range(n_classes)]
        for i, (ax, tax) in enumerate(zip(self.map_axes, self.map_text_axes)):
            ax.axis('off')
            ax.set_facecolor('#111')
            ax.set_title(f'Class {i+1}', fontsize=_fs(9), pad=3)
            ax.text(0.5, 0.5, 'no map yet', ha='center', va='center',
                    transform=ax.transAxes, fontsize=_fs(8), color='#888')
            tax.axis('off')

        # Row 2: info bar
        self.ax_info = self.fig.add_subplot(outer[2])
        self.ax_info.axis('off')

        # ── buttons ──────────────────────────────────────────────────────
        btn_specs = [
            (0.20, 0.13, '|| Pause',     '_btn_pause', self._toggle_pause),
            (0.35, 0.16, 'View Maps',   '_btn_mrc',   None),
            (0.53, 0.20, 'Download Maps', '_btn_dl',  None),
            (0.75, 0.10, 'Quit',        '_btn_quit',  self._quit),
        ]
        for x, w, lbl, attr, fn in btn_specs:
            bax = self.fig.add_axes([x, 0.015, w, 0.045])
            btn = Button(bax, lbl, color='#e8e8e8', hovercolor='#c8d4ec')
            btn.label.set_fontsize(9)
            if fn: btn.on_clicked(fn)
            setattr(self, attr, btn)

        self.fig.canvas.mpl_connect('close_event', lambda _: sys.exit(0))

    # ── button callbacks ──────────────────────────────────────────────────
    def set_mrc_cb(self, fn):  self._btn_mrc.on_clicked(fn)
    def set_dl_cb(self, fn):   self._btn_dl.on_clicked(fn)

    def _toggle_pause(self, _):
        self.paused = not self.paused
        self._btn_pause.label.set_text('> Resume' if self.paused else '|| Pause')
        self.fig.canvas.draw_idle()

    def _quit(self, _):
        plt.close('all'); sys.exit(0)

    # ── thread-safe data push ─────────────────────────────────────────────
    def push(self, data, star_cls, status):
        self._q.put((data, star_cls, status))

    def push_maps(self, paths):
        self._map_q.put(paths)

    def _drain(self):
        updated = False
        try:
            while True:
                self.data, self.star_cls, self._status = self._q.get_nowait()
                self._ts = time.strftime('%H:%M:%S')
                updated = True
        except queue.Empty: pass
        try:
            while True:
                paths = self._map_q.get_nowait()
                self._show_maps(paths)
        except queue.Empty: pass
        return updated

    # ── animation tick (main thread only) ────────────────────────────────
    def refresh(self, _frame=None):
        if self._drain() or not self.data:
            self._draw()

    # ── class map display ─────────────────────────────────────────────────
    def _show_maps(self, paths):
        for i, (ax, tax, path) in enumerate(
                zip(self.map_axes, self.map_text_axes, paths)):
            # ── image ──────────────────────────────────────────────────
            ax.cla()
            ax.axis('off')
            ax.set_facecolor('#111')
            ax.set_title(f'Class {i+1}', fontsize=_fs(9), pad=3)
            if path and os.path.exists(path):
                try:
                    ax.imshow(plt.imread(path), aspect='equal')
                except Exception as e:
                    ax.text(0.5, 0.5, f'Error: {e}', ha='center', va='center',
                            transform=ax.transAxes, fontsize=_fs(7), color='red')
            else:
                ax.text(0.5, 0.5, 'not available', ha='center', va='center',
                        transform=ax.transAxes, fontsize=_fs(8), color='#888')

            # ── per-class metadata from model.star ─────────────────────
            tax.cla()
            tax.axis('off')
            sc = self.star_cls[i] if i < len(self.star_cls) else {}
            if sc:
                def _f(key, fmt='.4f', scale=1.0):
                    v = sc.get(key, '')
                    try: return format(float(v) * scale, fmt)
                    except ValueError: return '—'

                pop  = _f('_rlnClassDistribution', '.1f', scale=100) + '%'  # e.g. 33.4%
                res  = _f('_rlnEstimatedResolution', '.2f') + ' A'
                tw   = _f('_rlnHelicalTwist',  '.4f') + 'deg'
                ri   = _f('_rlnHelicalRise',   '.4f') + ' A'
                acc_r = _f('_rlnAccuracyRotations',        '.2f') + 'deg'
                acc_t = _f('_rlnAccuracyTranslationsAngst', '.2f') + ' A'

                line0 = f'Class {i+1}'
                line1 = f'Pop {pop}   Res {res}'
                line2 = f'Twist {tw}   Rise {ri}'
                line3 = f'AccRot {acc_r}   AccTrans {acc_t}'
                label = f'{line0}\n{line1}\n{line2}\n{line3}'
            else:
                label = 'no metadata'

            tax.text(0.5, 0.97, label, ha='center', va='top',
                     transform=tax.transAxes,
                     fontsize=_fs(7), linespacing=1.6,
                     fontfamily='monospace')

        self.fig.canvas.draw_idle()

    # ── main draw (matches first-conversation Chart.js widget exactly) ────
    def _draw(self):
        if not self.data:
            return

        iters = [d['iter'] for d in self.data]

        def vals(key):
            return [d.get(key) for d in self.data]

        def xy(ys):
            """Return (x_list, y_list) filtering out None."""
            pairs = [(x, y) for x, y in zip(iters, ys) if y is not None]
            if not pairs: return [], []
            a, b = zip(*pairs)
            return list(a), list(b)

        # ── Resolution ───────────────────────────────────────────────────
        ax = self.axes['res']
        ax.cla()
        plotted = False
        if self.n_classes > 1:
            for i in range(1, self.n_classes + 1):
                cn = f'c{i}'
                xi, yi = xy(vals(f'res_{cn}'))
                if xi:
                    ax.plot(xi, yi, marker=MARKERS[cn], ls=LSTYLES[cn],
                            color=COLORS[cn], lw=2, ms=5, label=f'Class {i}')
                    plotted = True
            if plotted:
                ax.legend(fontsize=_fs(7), loc='best', framealpha=0.7)
        if not plotted:                      # refine job, or per-class data missing
            xi, yi = xy(vals('resolution'))
            if xi:
                ax.plot(xi, yi, 'o-', color='#3266ad', lw=2, ms=5)
                plotted = True
        if plotted:
            ax.invert_yaxis()
        ax.set_title('Resolution (Å)', fontsize=_fs(10), pad=4)
        ax.set_xlabel('Iteration', fontsize=_fs(8), labelpad=2)
        ax.set_ylabel('Å', fontsize=_fs(8))
        ax.tick_params(labelsize=_fs(8))
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)

        # ── Accuracy (dual y-axis, matching first widget) ─────────────────
        ax = self.axes['acc']
        ax.cla()
        # Recreate twin axis cleanly to avoid cla() artefacts
        if self._acc2 is not None:
            try: self._acc2.remove()
            except Exception: pass
        self._acc2 = ax.twinx()
        ax2 = self._acc2
        ax2.spines['right'].set_visible(True)
        ax2.spines['top'].set_visible(False)

        xi,  yi  = xy(vals('acc_angles'))
        xi2, yi2 = xy(vals('acc_offsets'))
        if xi:
            ax.plot(xi,  yi,  'o-',  color='#3266ad', lw=2, ms=5, label='Angles (°)')
        if xi2:
            ax2.plot(xi2, yi2, 's--', color='#c45b1e', lw=2, ms=4, label='Offsets (Å)')

        ax.set_title('Accuracy', fontsize=_fs(10), pad=4)
        ax.set_xlabel('Iteration', fontsize=_fs(8), labelpad=2)
        ax.set_ylabel('Angles (°)',  fontsize=_fs(8), color='#3266ad')
        ax2.set_ylabel('Offsets (Å)', fontsize=_fs(8), color='#c45b1e')
        ax.tick_params(axis='y', labelcolor='#3266ad', labelsize=_fs(8))
        ax2.tick_params(axis='y', labelcolor='#c45b1e', labelsize=_fs(8))
        ax.tick_params(axis='x', labelsize=_fs(8))
        ax.set_ylim(bottom=0)
        ax2.set_ylim(bottom=0)
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=_fs(7), loc='upper right', framealpha=0.7)

        # ── Helical twist per class ────────────────────────────────────────
        ax = self.axes['twist']
        ax.cla()
        for i in range(1, self.n_classes + 1):
            cn = f'c{i}'
            xi, yi = xy(vals(f'twist_{cn}'))
            if xi:
                lbl = 'Twist' if self.n_classes == 1 else f'Class {i}'
                ax.plot(xi, yi, marker=MARKERS[cn], ls=LSTYLES[cn],
                        color=COLORS[cn], lw=2, ms=5, label=lbl)
        ax.set_title('Helical twist (°)', fontsize=_fs(10), pad=4)
        ax.set_xlabel('Iteration', fontsize=_fs(8), labelpad=2)
        ax.set_ylabel('°', fontsize=_fs(8))
        ax.tick_params(labelsize=_fs(8))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))
        if self.n_classes > 1:
            ax.legend(fontsize=_fs(7), loc='best', framealpha=0.7)
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)

        # ── Helical rise per class ─────────────────────────────────────────
        ax = self.axes['rise']
        ax.cla()
        for i in range(1, self.n_classes + 1):
            cn = f'c{i}'
            xi, yi = xy(vals(f'rise_{cn}'))
            if xi:
                lbl = 'Rise' if self.n_classes == 1 else f'Class {i}'
                ax.plot(xi, yi, marker=MARKERS[cn], ls=LSTYLES[cn],
                        color=COLORS[cn], lw=2, ms=5, label=lbl)
        ax.set_title('Helical rise (Å)', fontsize=_fs(10), pad=4)
        ax.set_xlabel('Iteration', fontsize=_fs(8), labelpad=2)
        ax.set_ylabel('Å', fontsize=_fs(8))
        ax.tick_params(labelsize=_fs(8))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f'))
        if self.n_classes > 1:
            ax.legend(fontsize=_fs(7), loc='best', framealpha=0.7)
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)

        # ── Info bar ──────────────────────────────────────────────────────
        ax = self.ax_info
        ax.cla(); ax.axis('off')

        last = self.data[-1] if self.data else {}
        pop_str = ''
        if self.star_cls:
            fracs = []
            for i, sc in enumerate(self.star_cls, 1):
                frac = sc.get('_rlnClassDistribution', '')
                if frac:
                    try: fracs.append(f'C{i}: {float(frac)*100:.1f}%')
                    except ValueError: pass
            if fracs: pop_str = '  ·  ' + '  '.join(fracs)

        status_sym = '[PAUSED]' if self.paused else '[LIVE]'
        status_col = '#c45b1e' if self.paused else '#2a7f4e'

        if last:
            rc = [v for k, v in last.items() if k.startswith('res_c')]
            if not rc and 'resolution' in last: rc = [last['resolution']]
            res = f"{min(rc):.3f} Å" if rc else '—'
            ang = f"{last['acc_angles']:.3f}°"  if 'acc_angles'  in last else '—'
            info = (f"Iter {last.get('iter','—')}  ·  Res {res}"
                    f"  ·  Accuracy {ang}{pop_str}"
                    f"  ·  {self._ts}  ·  {self._status}")
        else:
            info = self._status

        ax.text(0.01, 0.5, status_sym, ha='left', va='center',
                transform=ax.transAxes, fontsize=_fs(10),
                color=status_col, weight='bold')
        ax.text(0.10, 0.5, info, ha='left', va='center',
                transform=ax.transAxes, fontsize=_fs(8.5))

        self.fig.canvas.draw_idle()

# ── polling thread ────────────────────────────────────────────────────────────
class Poller(threading.Thread):
    def __init__(self, remote: Remote, plot: LivePlot,
                 interval: int, n_classes: int, local_dir: str,
                 job_type: str = 'classification'):
        super().__init__(daemon=True, name='relion-poller')
        self.remote    = remote
        self.plot      = plot
        self.interval  = interval
        self.n_classes = n_classes
        self.local_dir = local_dir
        self.job_type  = job_type
        self._stop     = threading.Event()
        self._last_map_iter  = None   # iter for which maps are current
        self._map_generating = False
        self._downloading    = False
        self._res_cache      = {}   # iter -> [res per class]

    def run(self):
        while not self._stop.is_set():
            if not self.plot.paused:
                self._poll()
            self._stop.wait(self.interval)

    def _poll(self):
        try:
            if not self.remote.is_alive():
                self.plot.push(self.plot.data, self.plot.star_cls, 'reconnecting…')
                self.remote.reconnect()

            text  = self.remote.read_run_out()
            iters = parse_run_out(text, self.job_type)

            star_cls = self.plot.star_cls
            n_model = self.remote.latest_model_star_iter()
            if n_model is not None:
                try:
                    star_cls = parse_model_star(self.remote.read_model_star(n_model))
                except Exception:
                    pass

            # Per-class resolution (run.out only reports the best class)
            attach_class_res(self.remote, iters, self._res_cache, self.job_type)

            n_iters = len(iters)
            self.plot.push(iters, star_cls,
                           f'polled {time.strftime("%H:%M:%S")} — {n_iters} iters')

            # Auto-update class maps when a new iteration's MRC files are ready
            # Use latest_iter_with_maps() — checks class001.mrc, not model.star,
            # so it catches iterations where optimiser.star + MRCs exist but model.star lags
            n_maps = self.remote.latest_iter_with_maps()
            if n_maps is not None and n_maps != self._last_map_iter and not self._map_generating:
                self._map_generating = True   # set BEFORE thread starts (prevents race)
                threading.Thread(target=self._auto_maps, args=(n_maps,),
                                  daemon=True).start()

        except Exception as e:
            self.plot.push(self.plot.data, self.plot.star_cls, f'error: {e}')

    def _auto_maps(self, n: int):
        # _map_generating already set True by caller before this thread was started
        try:
            self.plot.push(self.plot.data, self.plot.star_cls,
                           f'generating maps for iter {n}…')
            paths = generate_server_pngs(self.remote, n, self.n_classes, self.local_dir)
            self.plot.push_maps(paths)
            self._last_map_iter = n
            self.plot.push(self.plot.data, self.plot.star_cls,
                           f'maps updated — iter {n}')
        except Exception as e:
            self.plot.push(self.plot.data, self.plot.star_cls, f'map error: {e}')
            print(f'[maps] {e}')
        finally:
            self._map_generating = False

    def force_maps(self, n: int):
        """Called from button click — always regenerate even if iter unchanged."""
        if not self._map_generating:
            self._map_generating = True   # set BEFORE thread starts
            threading.Thread(target=self._auto_maps, args=(n,), daemon=True).start()

    def download_maps(self):
        """Button handler: fetch latest reconstructions to ./<project>_<job>/."""
        if self._downloading:
            return
        n = self.remote.latest_iter_with_maps()
        if n is None:
            self.plot.push(self.plot.data, self.plot.star_cls, 'download: no maps found')
            return
        self._downloading = True
        def work():
            try:
                say = lambda m: self.plot.push(self.plot.data, self.plot.star_cls, m)
                say(f'downloading iter {n} reconstructions…')
                dest, got = download_reconstructions(
                    self.remote, n, Path.cwd(), progress=say)
                say(f'downloaded {len(got)} files → {dest}')
                print(f'[download] {len(got)} files → {dest}')
            except Exception as e:
                self.plot.push(self.plot.data, self.plot.star_cls, f'download error: {e}')
                print(f'[download] {e}')
            finally:
                self._downloading = False
        threading.Thread(target=work, daemon=True).start()

    def stop(self): self._stop.set()

# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description='Live monitor for RELION Class3D / Refine3D jobs')
    ap.add_argument('--job-dir', help='absolute RELION job directory on the server')
    ap.add_argument('--host', default=DEFAULT_HOST)
    ap.add_argument('--user', default=DEFAULT_USER)
    ap.add_argument('--interval', type=int, default=DEFAULT_INTERVAL,
                    help=f'polling interval in s [default {DEFAULT_INTERVAL}]')
    args = ap.parse_args()

    print('╔════════════════════╗')
    print('║  RELION Watchdog   ║')
    print('╚════════════════════╝\n')

    cfg  = load_cfg()
    host, user = args.host, args.user

    # Job directory — from --job-dir, else prompt with saved default
    job_dir = args.job_dir
    if not job_dir:
        default_dir = cfg.get('job_dir', '')
        prompt = f'RELION job directory [{default_dir}]: ' if default_dir else 'RELION job directory: '
        job_dir = input(prompt).strip() or default_dir
    if not job_dir:
        print('Job directory required.'); sys.exit(1)

    save_cfg({'job_dir': job_dir})   # also purges any old stored password

    # Detect job type from directory name
    if 'Refine3D' in job_dir:
        job_type = 'refine'
    elif 'Class3D' in job_dir:
        job_type = 'classification'
    else:
        # Fall back: check directory basename
        job_type = 'refine' if 'refine' in job_dir.lower() else 'classification'
    print(f'Job type: {job_type}')

    # Connect
    use_half_maps = (job_type == 'refine')
    print(f'Connecting to {user}@{host}…')
    remote = Remote(host, user, job_dir, use_half_maps=use_half_maps)
    try:
        remote.connect()
        print('Connected.')
    except Exception as e:
        print(f'Connection failed: {e}'); sys.exit(1)

    # Number of classes
    if job_type == 'refine':
        n_classes = 1
        print('Auto-refine: 1 class.')
    else:
        n_classes = remote.detect_n_classes()
        print(f'Detected {n_classes} class(es).')

    interval = args.interval

    # Initial data load
    try:
        iters = parse_run_out(remote.read_run_out(), job_type)
        print(f'Loaded {len(iters)} iterations from run.out')
    except Exception as e:
        print(f'Could not read run.out: {e}'); iters = []

    star_cls = []
    n_model = remote.latest_model_star_iter()
    if n_model:
        try:
            star_cls = parse_model_star(remote.read_model_star(n_model))
            print(f'Loaded model.star iter {n_model} ({len(star_cls)} classes)')
        except Exception as e:
            print(f'model.star: {e}')

    # Local temp dir for downloaded PNGs
    local_png_dir = tempfile.mkdtemp(prefix='relion_pngs_')

    # Build plot
    plot   = LivePlot(n_classes=n_classes, job_type=job_type)
    poller = Poller(remote, plot, interval, n_classes, local_png_dir, job_type)

    if iters:
        try:
            attach_class_res(remote, iters, poller._res_cache, job_type)
        except Exception as e:
            print(f'[res] {e}')
        plot.push(iters, star_cls, f'initial — {len(iters)} iters')
        plot.refresh()

    # "View Maps" button → force-regenerate class maps on server now
    def view_maps_cb(_):
        latest = remote.latest_iter_with_maps()
        if latest is None:
            print('No class MRC files found on remote.'); return
        print(f'Requesting class maps for iter {latest}…')
        poller.force_maps(latest)

    plot.set_mrc_cb(view_maps_cb)
    plot.set_dl_cb(lambda _: poller.download_maps())

    # Start poller
    poller.start()
    print(f'Watchdog running — polling every {interval}s')
    print('Class maps auto-update when a new iteration is detected.\n')

    _ani = animation.FuncAnimation(
        plot.fig, plot.refresh,
        interval=5000,
        cache_frame_data=False)

    try:
        plt.show()
    finally:
        poller.stop()
        remote.disconnect()
        print('Watchdog stopped.')

if __name__ == '__main__':
    main()
