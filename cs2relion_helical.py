#!/usr/bin/env python3
"""
cs2relion_helical.py
==========================
Standalone CryoSPARC 4.x filament/helical particles → RELION 5 helical STAR file.

Requires ONLY: numpy, pandas  (no pyem, no IMOD, no special environment)

TYPICAL USAGE
-------------
  python cs2relion_helical.py \\
      --cs-refinement   J429/J429_011_particles.cs \\
      --cs-passthrough  J429/J429_passthrough_particles.cs \\
      --cs-filament     J12/J12_passthrough_particles.cs \\
      --cs-project-dir  /data/cryosparc/P415 \\
      --output          particles_helical.star

  --cs-refinement   : REQUIRED. Main output .cs from a 3D/2D refinement or
                      extraction job. Must contain blob/, ctf/, location/ fields.
  --cs-passthrough  : Optional. Passthrough .cs from the same job (adds extra
                      metadata; merged by particle UID).
  --cs-filament     : Optional. Passthrough .cs from the Filament Tracer job
                      (picked_particles.cs). Only needed if the refinement .cs
                      does NOT already contain filament/ fields.
  --cs-project-dir  : Prefix prepended to all CryoSPARC-relative paths in the
                      output STAR file. Must be the cryoSPARC project root.
                      If omitted, paths are left as CryoSPARC project-relative
                      (only works if RELION is run from the same directory).

OPTIONAL FLAGS
--------------
  --psi-flip-ratio 0.5  Bimodal psi prior (0.5 = unknown polarity; use 0.0 if
                         polarity is known from e.g. a known structure reference)
  --tilt-prior 90.0     rlnAngleTiltPrior in degrees (90° = flat in ice plane)
  --reinit-angles       Discard CryoSPARC alignments; set Rot=0, Tilt=90,
                         Psi=filament prior, zero shifts (for de novo RELION
                         refinement only). Default: import refined alignments.
  --keep-mrc-ext        Do NOT rename .mrc → .mrcs in image paths. Use only if
                         your RELION version accepts .mrc particle stacks.
  --swap-xy             Swap X/Y coordinates (rarely needed; try if 2D classes
                         look rotated 90°)
  --inspect FILE.cs     Print all fields in a .cs file then exit.
  --check-star F.star   Verify a STAR file has all 5 required helical columns.

WHAT THIS SCRIPT DOES
---------------------
1.  Loads the main refinement .cs file directly (numpy.load).
2.  Optionally merges passthrough and filament .cs files by particle UID.
3.  Writes a RELION 5 two-block STAR file (data_optics + data_particles)
    from scratch — no pyem required.
4.  Adds all 5 helical prior columns required by RELION helical refinement:
      _rlnAngleTiltPrior          90.0° (all in-plane filaments)
      _rlnAnglePsiPrior           -deg(filament_pose) = helix in-plane direction
      _rlnHelicalTrackLengthAngst filament/position_A  (Å along tube)
      _rlnHelicalTubeID           re-encoded as compact per-micrograph integers
      _rlnAnglePsiFlipRatio       0.5 (bimodal; unknown polarity for amyloids)
5.  Imports the refined CryoSPARC alignments: alignments3D/pose (Rodrigues
    vector) → RELION ZYZ Euler of the transposed rotation; alignments3D/shift
    (px) → rlnOriginX/YAngst. Tilt/Psi priors are set to the refined angles.
    relion_reconstruct on the output reproduces the CryoSPARC map.
    (--reinit-angles instead resets to filament geometry for de novo work.)
6.  rlnRandomSubset = CryoSPARC alignments3D/split + 1 (else per filament).
7.  Renames .mrc → .mrcs in image paths (RELION ≤4 silently misinterprets .mrc
    particle stacks as 3D volumes; create symlinks or rename on disk to match).

ANGLE CONVENTIONS
-----------------
CryoSPARC filament_pose: angle of helical axis from +X, counter-clockwise, radians.
RELION AnglePsiPrior:     in-plane rotation of the image, clockwise, degrees.
Conversion: psi_prior = -degrees(filament_pose)
  filament_pose=0    (horizontal filament) → psi_prior=0°   ✓
  filament_pose=π/2  (vertical filament)   → psi_prior=-90° ✓
No 90° offset is applied: CryoSPARC does NOT pre-rotate extracted boxes.
"""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2.2.0"


# ============================================================================
# .cs file utilities
# ============================================================================

def load_cs(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        sys.exit(f"ERROR: file not found: {p}")
    arr = np.load(str(p), mmap_mode="r")  # memory-map: picks files can be GBs
    print(f"  loaded {p.name:60s}  {len(arr):>9,} rows  {len(arr.dtype.names)} fields")
    return arr


def has(cs: np.ndarray, field: str) -> bool:
    return field in cs.dtype.names


def get(cs: np.ndarray, field: str, default=None):
    """Return cs[field] or default (None → raises if missing)."""
    if field in cs.dtype.names:
        return cs[field]
    if default is None:
        raise KeyError(f"Field '{field}' not found in .cs file. "
                       f"Available: {list(cs.dtype.names)}")
    return np.full(len(cs), default)


def decode_str_field(arr) -> list[str]:
    """Decode a numpy byte-string array to a plain Python str list."""
    return [v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
            for v in arr]


def uid_idx(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """For each primary row, the row index in secondary with the same uid (-1 if none)."""
    s = pd.Series(np.arange(len(secondary)), index=secondary["uid"].astype(np.uint64))
    s = s[~s.index.duplicated(keep="first")]
    return s.reindex(primary["uid"].astype(np.uint64)).fillna(-1).to_numpy().astype(np.int64)


def coord_idx(primary: np.ndarray, secondary: np.ndarray):
    """
    Row index in secondary for each primary row, matched on
    (location/micrograph_uid, center_x_frac, center_y_frac). Needed because
    extraction assigns new particle uids, so Filament Tracer picks never
    uid-match the extracted particles, but the pick coordinates are preserved
    exactly. Returns None if the location fields are missing.
    """
    need = ("location/micrograph_uid", "location/center_x_frac",
            "location/center_y_frac")
    if not all(has(primary, f) and has(secondary, f) for f in need):
        return None

    def keys(a):
        return pd.DataFrame({
            "m": np.asarray(a[need[0]]).astype(np.uint64),
            "x": np.asarray(a[need[1]]).astype(np.float32),
            "y": np.asarray(a[need[2]]).astype(np.float32),
        })

    s = keys(secondary)
    s["row"] = np.arange(len(s), dtype=np.int64)
    s = s.drop_duplicates(subset=["m", "x", "y"], keep="first")
    p = keys(primary)
    out = p.merge(s, on=["m", "x", "y"], how="left")["row"]
    return out.fillna(-1).to_numpy().astype(np.int64)


def merge_cs_by_uid(primary: np.ndarray, secondary: np.ndarray,
                    label: str = "secondary") -> dict:
    """Report uid overlap between primary and secondary (returns a truthy dict if usable)."""
    if not has(secondary, "uid") or not has(primary, "uid"):
        print(f"  WARN: {label}: missing 'uid' — cannot uid-align.")
        return {}
    n_match = int((uid_idx(primary, secondary) >= 0).sum())
    print(f"  uid-match {label}: {n_match:,} / {len(primary):,} rows matched")
    return {"n_match": n_match}


def track_length_from_coords(mic: np.ndarray, tube: np.ndarray,
                             x_A: np.ndarray, y_A: np.ndarray) -> np.ndarray:
    """
    Cumulative distance (Å) along each filament, starting at 0, computed from
    segment centre coordinates. Segments are ordered along each filament's
    principal axis (robust to extraction order), then neighbour distances
    are accumulated.
    """
    df = pd.DataFrame({"mic": list(mic), "tube": tube, "x": x_A, "y": y_A,
                       "row": np.arange(len(x_A))})
    out = np.zeros(len(df), dtype=np.float64)
    for _, g in df.groupby(["mic", "tube"], sort=False):
        if len(g) < 2:
            continue
        xy = g[["x", "y"]].to_numpy()
        c = xy - xy.mean(axis=0)
        # principal axis via SVD
        axis = np.linalg.svd(c, full_matrices=False)[2][0]
        order = np.argsort(c @ axis)
        xs = xy[order]
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xs, axis=0).T))]
        out[g["row"].to_numpy()[order]] = d
    return out


def field_from_secondary(primary: np.ndarray, secondary: np.ndarray,
                          uid_map: dict, field: str,
                          default=np.nan) -> np.ndarray:
    """
    Extract secondary[field] aligned to primary rows using uid_map.
    Falls back to positional alignment if uid_map is empty and sizes match.
    """
    if not has(secondary, field):
        raise KeyError(f"Field '{field}' not found in secondary .cs file.")
    raw = secondary[field]
    n = len(primary)
    out = np.full(n, default, dtype=np.float64)

    if uid_map and has(primary, "uid"):
        miss = 0
        for i, u in enumerate(primary["uid"]):
            idx = uid_map.get(int(u), -1)
            if idx >= 0:
                out[i] = float(raw[idx]) if raw.ndim == 1 else float("nan")
            else:
                miss += 1
        if miss:
            print(f"    WARN: {miss}/{n} particles unmatched for '{field}'")
        return out

    # positional fallback
    if len(secondary) != n:
        raise ValueError(
            f"Cannot positionally align: primary has {n:,} rows, "
            f"secondary has {len(secondary):,} rows."
        )
    print(f"    WARN: positional alignment used for '{field}'")
    return raw.astype(np.float64) if raw.ndim == 1 else np.full(n, default)


# ============================================================================
# Rotation helpers (CryoSPARC Rodrigues vector → RELION ZYZ Euler)
# ============================================================================

def expmap(rvec: np.ndarray) -> np.ndarray:
    """Rodrigues rotation vectors (N,3) → rotation matrices (N,3,3)."""
    r = np.asarray(rvec, dtype=np.float64).reshape(-1, 3)
    theta = np.linalg.norm(r, axis=1)
    k = np.zeros_like(r)
    nz = theta > 1e-12
    k[nz] = r[nz] / theta[nz, None]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = np.sin(theta)[:, None, None], np.cos(theta)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def relion_euler2matrix(rot, tilt, psi) -> np.ndarray:
    """RELION Euler_angles2matrix (degrees in, (N,3,3) out)."""
    a, b, g = (np.radians(np.asarray(x, dtype=np.float64)) for x in (rot, tilt, psi))
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    A = np.empty(np.shape(a) + (3, 3))
    A[..., 0, 0] = cg * cc - sg * sa
    A[..., 0, 1] = cg * cs + sg * ca
    A[..., 0, 2] = -cg * sb
    A[..., 1, 0] = -sg * cc - cg * sa
    A[..., 1, 1] = -sg * cs + cg * ca
    A[..., 1, 2] = sg * sb
    A[..., 2, 0] = sc
    A[..., 2, 1] = ss
    A[..., 2, 2] = cb
    return A


def relion_matrix2euler(A: np.ndarray):
    """RELION Euler_matrix2angles, vectorised. Returns (rot, tilt, psi) in degrees."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3, 3)
    eps = np.finfo(np.float32).eps
    abs_sb = np.hypot(A[:, 0, 2], A[:, 1, 2])
    gen = abs_sb > 16 * eps
    gamma = np.arctan2(A[:, 1, 2], -A[:, 0, 2])
    alpha = np.arctan2(A[:, 2, 1], A[:, 2, 0])
    sg = np.sin(gamma)
    with np.errstate(divide="ignore", invalid="ignore"):
        sign_sb = np.where(np.abs(sg) < eps,
                           np.sign(-A[:, 0, 2] / np.cos(gamma)),
                           np.where(sg > 0, np.sign(A[:, 1, 2]), -np.sign(A[:, 1, 2])))
    beta = np.arctan2(sign_sb * abs_sb, A[:, 2, 2])
    # degenerate (tilt ≈ 0 or 180)
    pos = A[:, 2, 2] > 0
    alpha = np.where(gen, alpha, 0.0)
    beta = np.where(gen, beta, np.where(pos, 0.0, np.pi))
    gamma = np.where(gen, gamma,
                     np.where(pos, np.arctan2(-A[:, 1, 0], A[:, 0, 0]),
                              np.arctan2(A[:, 1, 0], -A[:, 0, 0])))
    return np.degrees(alpha), np.degrees(beta), np.degrees(gamma)


def cs_pose_to_relion(pose: np.ndarray, transpose: bool = True):
    """
    CryoSPARC alignments3D/pose → RELION (rot, tilt, psi) degrees.

    RELION's Euler matrix is the TRANSPOSE (inverse) of the CryoSPARC
    rotation exp(pose). Verified on J1155 (helical, 50k particles):
    relion_reconstruct with R^T reproduces the CryoSPARC map (CC 0.986,
    FSC>0.9 to 3.0 Å); with R the map is wrong (CC 0.37).
    Shifts: rlnOriginXAngst/YAngst = +alignments3D/shift × psize_A.
    """
    R = expmap(pose)
    if transpose:
        R = np.transpose(R, (0, 2, 1))
    return relion_matrix2euler(R)


# ============================================================================
# Helical geometry helpers
# ============================================================================

def reencode_tube_ids(filament_uids: np.ndarray,
                      micrograph_names: np.ndarray) -> np.ndarray:
    """
    Map raw 64-bit CryoSPARC filament UIDs → compact 1-based integers
    scoped per-micrograph.

    RELION stores rlnHelicalTubeID as EMDL_INT (signed 32-bit).
    Raw CryoSPARC UIDs are uint64 and regularly exceed 2^31, causing silent
    overflow in RELION (and collisions can destroy tube assignments).

    We convert UIDs to hex strings before grouping to avoid any int overflow
    — even uint64 values that would wrap on int64 cast are handled safely.
    """
    # Use hex-string representation so Python doesn't need to handle >int64
    uid_strs = np.array([hex(int(u)) for u in filament_uids], dtype=object)
    tmp = pd.DataFrame({
        "mic": list(micrograph_names),
        "uid": uid_strs,
    })
    # factorize within each micrograph → 0-based then +1
    tmp["tube_id"] = tmp.groupby("mic")["uid"].transform(
        lambda x: pd.factorize(x)[0] + 1
    )
    return tmp["tube_id"].values.astype(np.int32)


def psi_prior_from_filament_pose(pose_rad: np.ndarray) -> np.ndarray:
    """
    CryoSPARC filament_pose (radians, CCW from +X, per-segment)
    → RELION rlnAnglePsiPrior (degrees, CW from +X).

    Derivation:
      CryoSPARC stores the angle of the helical axis w.r.t. the micrograph
      +X axis, measured counter-clockwise (as confirmed by the cryoSPARC dev
      team). Extracted boxes are NOT pre-rotated — the particle image is
      stored in the original micrograph orientation.

      RELION psi is the clockwise rotation that maps the RELION reference
      (helix horizontal, along +X) to the observed particle image orientation.

      Because the programs use opposite handedness, the conversion is:
          psi_prior_deg = -degrees(filament_pose)

      filament_pose =  0         (horizontal) → psi_prior =   0°  ✓
      filament_pose = +π/2       (vertical  ) → psi_prior = -90°  ✓
      filament_pose = -π/2       (vertical  ) → psi_prior = +90°  ✓

      No +90° offset is needed. That offset was a pyem-era assumption that
      CryoSPARC pre-rotates boxes to be vertical (Y-aligned); it does not.
    """
    return np.degrees(-pose_rad.astype(np.float64))


def assign_subsets_by_filament(tube_ids: np.ndarray,
                                micrograph_names: np.ndarray) -> np.ndarray:
    """
    Assign rlnRandomSubset ∈ {1, 2} so that ALL segments from one filament
    belong to the SAME half-set. Adjacent segments are highly correlated;
    per-particle random assignment severely biases the gold-standard FSC.
    """
    tmp = pd.DataFrame({
        "mic": list(micrograph_names),
        "tube": tube_ids.astype(np.int32),
    })
    unique = tmp.drop_duplicates().reset_index(drop=True)
    unique["subset"] = (unique.index % 2 + 1).astype(np.int32)
    merged = tmp.merge(unique, on=["mic", "tube"], how="left")
    return merged["subset"].values.astype(np.int32)


# ============================================================================
# STAR file writer
# ============================================================================

def _fmt(v) -> str:
    """Format a single value for STAR output."""
    if isinstance(v, float) or isinstance(v, np.floating):
        if np.isnan(v):
            return "0.000000"
        return f"{v:.6f}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def write_star(path: str | Path,
               optics_df: pd.DataFrame,
               particles_df: pd.DataFrame) -> None:
    """
    Write a RELION 5–compatible two-block STAR file.

    Format:
      # version 30001
      data_optics
      loop_
      _rlnXxx #1
      ...
      values...

      # version 30001
      data_particles
      loop_
      _rlnYyy #1
      ...
      values...
    """
    with open(path, "w") as fh:
        # ── optics block ──────────────────────────────────────────────────
        fh.write("# version 30001\n\ndata_optics\n\nloop_\n")
        for i, col in enumerate(optics_df.columns, 1):
            fh.write(f"_{col} #{i}\n")
        for _, row in optics_df.iterrows():
            fh.write(" ".join(_fmt(v) for v in row.values) + "\n")

        # ── particles block ───────────────────────────────────────────────
        fh.write("\n# version 30001\n\ndata_particles\n\nloop_\n")
        for i, col in enumerate(particles_df.columns, 1):
            fh.write(f"_{col} #{i}\n")
        for _, row in particles_df.iterrows():
            fh.write(" ".join(_fmt(v) for v in row.values) + "\n")

    print(f"  wrote {len(particles_df):,} particles → {path}")


# ============================================================================
# Main conversion
# ============================================================================

def convert(
    cs_ref_path: str,
    cs_passthrough_paths: list[str],
    cs_filament_paths: list[str],
    output_path: str,
    cs_project_dir: str = "",
    tilt_prior: float = 90.0,
    psi_flip_ratio: float = 0.5,
    swap_xy: bool = False,
    reinit_angles: bool = False,
    rename_mrc: bool = True,
    pose_transpose: bool = True,
    shift_sign: float = 1.0,
) -> None:

    sep = "=" * 65

    # ── Step 1: load .cs files ──────────────────────────────────────────
    print(f"\n{sep}\n  Step 1 — loading .cs files\n{sep}")

    cs_ref = load_cs(cs_ref_path)

    # Check the refinement file has the minimum required fields
    for req in ("blob/path", "blob/idx", "blob/psize_A", "blob/shape",
                "ctf/accel_kv", "ctf/cs_mm", "ctf/amp_contrast",
                "ctf/df1_A", "ctf/df2_A", "ctf/df_angle_rad",
                "location/micrograph_path", "location/micrograph_shape",
                "location/center_x_frac", "location/center_y_frac"):
        if not has(cs_ref, req):
            sys.exit(f"ERROR: required field '{req}' missing from "
                     f"--cs-refinement file. Is this really an extraction "
                     f"or refinement job output?")

    # Load passthrough files (optional; merged by uid for extra columns)
    passthroughs: list[tuple[np.ndarray, dict]] = []
    for pt_path in cs_passthrough_paths:
        if not Path(pt_path).exists():
            print(f"  WARN: passthrough not found, skipping: {pt_path}")
            continue
        pt = load_cs(pt_path)
        uid_map = merge_cs_by_uid(cs_ref, pt, label=Path(pt_path).name)
        passthroughs.append((pt, uid_map))

    # Find the .cs file containing filament/ fields
    fcs: np.ndarray | None = None
    fcs_uid_map: dict = {}
    _filament_required = ("filament/filament_uid",
                          "filament/position_A",
                          "filament/filament_pose")

    # Search: main ref first, then passthroughs, then dedicated filament .cs
    # Filament Tracer picks go FIRST: their pose/position_A are the smooth
    # tracer values (they agree with the actual segment geometry to ~1°,
    # vs ~4° median / much larger tails for the per-particle values stored
    # by extraction), and position_A exists only there.
    candidates = []
    for fp in cs_filament_paths:
        if Path(fp).exists():
            fc = load_cs(fp)
            um = merge_cs_by_uid(cs_ref, fc, label=Path(fp).name)
            candidates.append((fc, um, Path(fp).name))
    candidates += [(cs_ref, {}, "refinement (main)")]
    candidates += [(pt, um, "passthrough") for pt, um in passthroughs]

    # Per-field source resolution. Extracted-particle .cs files normally carry
    # filament/filament_uid + filament/filament_pose but NOT filament/position_A
    # (that lives only in the picker output, whose uids differ from the
    # extracted-particle uids and therefore never match). So each field is
    # taken from the first source that has it AND matches the particles;
    # position_A is computed from coordinates if no matching source has it.
    _idx_cache: dict = {}

    def align_idx(arr, label, min_match):
        """Row index in arr for each cs_ref row: by uid, else by micrograph+coords."""
        key = id(arr)
        if key in _idx_cache:
            return _idx_cache[key]
        result = None
        if has(cs_ref, "uid") and has(arr, "uid"):
            idx = uid_idx(cs_ref, arr)
            frac = float((idx >= 0).mean())
            if frac >= min_match:
                result = (idx, "uid")
            else:
                print(f"  note: {label}: only {frac:.1%} uid match; "
                      f"trying micrograph+coordinate match")
        if result is None:
            idx = coord_idx(cs_ref, arr)
            if idx is not None:
                frac = float((idx >= 0).mean())
                print(f"  coord-match {label}: {int((idx >= 0).sum()):,} / "
                      f"{len(cs_ref):,} rows ({frac:.1%})")
                if frac >= min_match:
                    result = (idx, "micrograph+coords")
        _idx_cache[key] = result
        return result

    def find_field(field: str, min_match: float = 0.99):
        """Return (array aligned to cs_ref rows, label) or (None, None)."""
        for arr, uid_map, label in candidates:
            if not has(arr, field):
                continue
            if arr is cs_ref:
                return np.asarray(arr[field]), label
            r = align_idx(arr, label, min_match)
            if r is not None:
                idx, how = r
                return np.asarray(arr[field][idx]), f"{label} (matched by {how})"
            print(f"  note: '{field}' in {label} could not be matched to the "
                  f"particles — not used")
        return None, None

    raw_fil_uid, src_uid = find_field("filament/filament_uid")
    raw_fil_pose, src_pose = find_field("filament/filament_pose")
    raw_pos_A, src_pos = find_field("filament/position_A")
    if raw_fil_uid is None or raw_fil_pose is None:
        print("  ERROR: filament_uid / filament_pose not found in any .cs file "
              "that uid-matches the particles.")
        print("  They should be in the refinement or passthrough .cs of the "
              "extraction/refinement job.")
        sys.exit(1)
    print(f"  filament_uid  source: {src_uid}")
    print(f"  filament_pose source: {src_pose}")
    print(f"  position_A    source: "
          f"{src_pos or 'none — will compute from particle coordinates'}")

    N = len(cs_ref)
    print(f"\n  Working with {N:,} particles")

    # ── Step 2: build particles DataFrame ──────────────────────────────
    print(f"\n{sep}\n  Step 2 — building particles table\n{sep}")

    rows: dict[str, np.ndarray] = {}

    # ── image name (blob) ────────────────────────────────────────────────
    blob_paths = decode_str_field(get(cs_ref, "blob/path"))
    blob_idx   = get(cs_ref, "blob/idx").astype(np.int64)   # 0-based in CryoSPARC

    if rename_mrc:
        # RELION ≤4 treats .mrc as a 3D volume; particle stacks must be .mrcs
        blob_paths = [p[:-4] + ".mrcs" if p.endswith(".mrc") else p
                      for p in blob_paths]

    if cs_project_dir:
        prefix = cs_project_dir.rstrip("/") + "/"
        blob_paths = [prefix + p if not os.path.isabs(p) else p
                      for p in blob_paths]

    # RELION rlnImageName = "000001@path/stack.mrcs"  (1-based index)
    rows["rlnImageName"] = np.array(
        [f"{int(idx)+1:06d}@{path}"
         for idx, path in zip(blob_idx, blob_paths)],
        dtype=object,
    )
    print(f"  rlnImageName     sample: {rows['rlnImageName'][0]}")

    # ── micrograph name ──────────────────────────────────────────────────
    mic_paths = decode_str_field(get(cs_ref, "location/micrograph_path"))
    if cs_project_dir:
        prefix = cs_project_dir.rstrip("/") + "/"
        mic_paths = [prefix + p if not os.path.isabs(p) else p
                     for p in mic_paths]
    rows["rlnMicrographName"] = np.array(mic_paths, dtype=object)

    # ── pixel size (for this optics group) ──────────────────────────────
    psize_A = get(cs_ref, "blob/psize_A").astype(np.float64)
    box_shape = get(cs_ref, "blob/shape")  # shape (N, 2) = [box_y, box_x]

    # ── optics group ID ──────────────────────────────────────────────────
    # CryoSPARC ctf/exp_group_id → remap to consecutive 1-based RELION IDs
    exp_group_ids = get(cs_ref, "ctf/exp_group_id").astype(np.int64)
    unique_groups  = np.unique(exp_group_ids)
    group_remap    = {int(g): i + 1 for i, g in enumerate(unique_groups)}
    rows["rlnOpticsGroup"] = np.array(
        [group_remap[int(g)] for g in exp_group_ids], dtype=np.int32
    )
    print(f"  rlnOpticsGroup   {len(unique_groups)} group(s): "
          f"csparc IDs {list(unique_groups)} → RELION IDs {list(group_remap.values())}")

    # ── coordinates (fractional → pixels) ────────────────────────────────
    # CryoSPARC: micrograph_shape = [nrows, ncols] = [height, width]
    # center_x_frac ∈ [0,1] → column direction → multiply by ncols (shape[1])
    # center_y_frac ∈ [0,1] → row    direction → multiply by nrows (shape[0])
    mic_shape = get(cs_ref, "location/micrograph_shape")   # (N, 2)
    cx_frac   = get(cs_ref, "location/center_x_frac").astype(np.float64)
    cy_frac   = get(cs_ref, "location/center_y_frac").astype(np.float64)

    coord_x = cx_frac * mic_shape[:, 1].astype(np.float64)
    coord_y = cy_frac * mic_shape[:, 0].astype(np.float64)

    if swap_xy:
        coord_x, coord_y = coord_y, coord_x

    rows["rlnCoordinateX"] = coord_x
    rows["rlnCoordinateY"] = coord_y

    # ── CTF parameters ───────────────────────────────────────────────────
    rows["rlnDefocusU"]     = get(cs_ref, "ctf/df1_A").astype(np.float64)
    rows["rlnDefocusV"]     = get(cs_ref, "ctf/df2_A").astype(np.float64)
    rows["rlnDefocusAngle"] = np.degrees(
        get(cs_ref, "ctf/df_angle_rad").astype(np.float64)
    )
    rows["rlnPhaseShift"]   = np.degrees(
        get(cs_ref, "ctf/phase_shift_rad", default=0.0).astype(np.float64)
    )
    rows["rlnCtfBfactor"]     = get(cs_ref, "ctf/bfactor",     default=0.0).astype(np.float64)
    rows["rlnCtfScalefactor"] = get(cs_ref, "ctf/scale",       default=1.0).astype(np.float64)
    rows["rlnCtfMaxResolution"] = np.zeros(N, dtype=np.float64)  # not in CryoSPARC; RELION ignores 0

    # ── Euler angles ──────────────────────────────────────────────────────
    # CryoSPARC alignments3D/pose = Rodrigues rotation vector (radians).
    # RELION Euler = matrix2euler(exp(pose)^T); see cs_pose_to_relion().
    # Step 4 overwrites these only if --reinit-angles is given.
    has_align = has(cs_ref, "alignments3D/pose") and has(cs_ref, "alignments3D/shift")
    if has_align:
        rot, tilt, psi = cs_pose_to_relion(get(cs_ref, "alignments3D/pose"),
                                           transpose=pose_transpose)
        rows["rlnAngleRot"], rows["rlnAngleTilt"], rows["rlnAnglePsi"] = rot, tilt, psi
        # CryoSPARC shift is in pixels of alignments3D/psize_A
        shift = np.asarray(get(cs_ref, "alignments3D/shift"), dtype=np.float64)
        a_psize = get(cs_ref, "alignments3D/psize_A",
                      default=float(psize_A[0])).astype(np.float64)
        rows["rlnOriginXAngst"] = shift_sign * shift[:, 0] * a_psize
        rows["rlnOriginYAngst"] = shift_sign * shift[:, 1] * a_psize
        print(f"  ✓ imported alignments3D angles + shifts  "
              f"tilt mean={tilt.mean():.1f}°")
    else:
        print("  ○ no alignments3D in --cs-refinement — angles will be "
              "initialised from filament geometry")
        reinit_angles = True
        rows["rlnAngleRot"]  = np.zeros(N, dtype=np.float64)
        rows["rlnAngleTilt"] = np.full(N, tilt_prior, dtype=np.float64)
        rows["rlnAnglePsi"]  = np.zeros(N, dtype=np.float64)
        rows["rlnOriginXAngst"] = np.zeros(N, dtype=np.float64)
        rows["rlnOriginYAngst"] = np.zeros(N, dtype=np.float64)

    # ── Step 3: helical prior columns ─────────────────────────────────
    print(f"\n{sep}\n  Step 3 — helical prior columns\n{sep}")

    # 3a. filament_uid → rlnHelicalTubeID  (re-encoded, int32-safe)
    try:
        # Keep as uint64, never cast via float64 (precision loss) or int64.
        tube_ids = reencode_tube_ids(raw_fil_uid, rows["rlnMicrographName"])
        rows["rlnHelicalTubeID"] = tube_ids
        n_unique_global  = len(np.unique(
            [f"{m}::{t}" for m, t in zip(rows["rlnMicrographName"], tube_ids)]
        ))
        print(f"  ✓ rlnHelicalTubeID          {n_unique_global:,} unique (mic,tube) pairs  "
              f"max_per_mic={tube_ids.max()}  "
              f"(re-encoded per-micrograph from 64-bit UIDs, int32-safe)")
    except Exception as e:
        sys.exit(f"ERROR building rlnHelicalTubeID: {e}")

    # 3b. filament_pose → rlnAnglePsiPrior
    try:
        pose_rad = raw_fil_pose.astype(np.float64)
        psi_prior = psi_prior_from_filament_pose(pose_rad)
        rows["rlnAnglePsiPrior"] = psi_prior
        print(f"  ✓ rlnAnglePsiPrior          mean={psi_prior.mean():.1f}°  "
              f"std={psi_prior.std():.1f}°  "
              f"[-deg(filament_pose); no +90° offset]")
    except Exception as e:
        sys.exit(f"ERROR building rlnAnglePsiPrior: {e}")

    # 3c. rlnAngleTiltPrior — fixed 90° for cryo-EM fibrils
    rows["rlnAngleTiltPrior"] = np.full(N, tilt_prior, dtype=np.float64)
    print(f"  ✓ rlnAngleTiltPrior         {tilt_prior}°  (flat in ice)")

    # 3d. position_A → rlnHelicalTrackLengthAngst  (already Å in CryoSPARC)
    try:
        if raw_pos_A is not None:
            pos_A = raw_pos_A.astype(np.float64)
            how = "from filament/position_A"
        else:
            mic_psize = get(cs_ref, "location/micrograph_psize_A",
                            default=1.0).astype(np.float64)
            pos_A = track_length_from_coords(
                rows["rlnMicrographName"], tube_ids,
                coord_x * mic_psize, coord_y * mic_psize)
            how = "computed from particle coordinates (position_A not available)"
        rows["rlnHelicalTrackLengthAngst"] = pos_A
        print(f"  ✓ rlnHelicalTrackLengthAngst  "
              f"range [{pos_A.min():.0f}, {pos_A.max():.0f}] Å  ({how})")
    except Exception as e:
        sys.exit(f"ERROR building rlnHelicalTrackLengthAngst: {e}")

    # 3e. rlnAnglePsiFlipRatio
    rows["rlnAnglePsiFlipRatio"] = np.full(N, psi_flip_ratio, dtype=np.float64)
    label = "bimodal/unknown polarity" if psi_flip_ratio == 0.5 else "known polarity"
    print(f"  ✓ rlnAnglePsiFlipRatio      {psi_flip_ratio}  ({label})")

    # 3f. rlnRandomSubset — per filament, not per particle
    if has(cs_ref, "alignments3D/split"):
        # keep CryoSPARC's own half-sets (they are per filament in helical refine)
        rows["rlnRandomSubset"] = get(cs_ref, "alignments3D/split").astype(np.int32) + 1
    else:
        rows["rlnRandomSubset"] = assign_subsets_by_filament(
            rows["rlnHelicalTubeID"], rows["rlnMicrographName"]
        )
    c1 = int((rows["rlnRandomSubset"] == 1).sum())
    c2 = int((rows["rlnRandomSubset"] == 2).sum())
    print(f"  ✓ rlnRandomSubset           half1={c1:,}  half2={c2:,}  "
          f"({'CryoSPARC alignments3D/split' if has(cs_ref, 'alignments3D/split') else 'assigned per filament'})")

    # ── Step 4: angle initialisation ───────────────────────────────────
    print(f"\n{sep}\n  Step 4 — Euler angle initialisation\n{sep}")

    if reinit_angles:
        rows["rlnAnglePsi"]  = rows["rlnAnglePsiPrior"].copy()
        rows["rlnAngleTilt"] = np.full(N, tilt_prior, dtype=np.float64)
        rows["rlnAngleRot"]  = np.zeros(N, dtype=np.float64)
        rows["rlnOriginXAngst"] = np.zeros(N, dtype=np.float64)
        rows["rlnOriginYAngst"] = np.zeros(N, dtype=np.float64)
        print(f"  ✓ AnglePsi  ← PsiPrior = -deg(filament_pose)")
        print(f"  ✓ AngleTilt ← {tilt_prior}°")
        print(f"  ✓ AngleRot  ← 0°  (RELION searches this freely)")
        print(f"  ✓ OriginX/Y ← 0 Å  (CryoSPARC shifts were under random psi)")
        print(f"\n  All {N:,} particles reinitialised to filament geometry.")
    else:
        # Keep refined CryoSPARC angles/shifts; priors follow the refined
        # angles (what RELION itself writes after helical refinement).
        rows["rlnAngleTiltPrior"] = rows["rlnAngleTilt"].copy()
        rows["rlnAnglePsiPrior"]  = rows["rlnAnglePsi"].copy()
        dpsi = (rows["rlnAnglePsi"] - psi_prior + 180.0) % 360.0 - 180.0
        dpsi = np.minimum(np.abs(dpsi), 180.0 - np.abs(dpsi))  # polarity-agnostic
        print(f"  ✓ CryoSPARC refined angles + shifts kept")
        print(f"  ✓ Tilt/Psi priors ← refined Tilt/Psi")
        print(f"    |psi − filament direction| (mod 180): median={np.median(dpsi):.1f}°  "
              f"95%={np.percentile(dpsi, 95):.1f}°")

    # ── Step 5: build optics table ──────────────────────────────────────
    print(f"\n{sep}\n  Step 5 — building optics table\n{sep}")

    optics_rows = []
    for cs_gid, rl_gid in group_remap.items():
        mask = (exp_group_ids == cs_gid)
        # Take first particle from this group to get representative values
        first = np.where(mask)[0][0]

        # Pixel size of extracted particles (blob/psize_A)
        img_psize = float(psize_A[first])

        # Original (raw movie) pixel size
        orig_psize = float(get(cs_ref, "location/micrograph_psize_A",
                               default=img_psize)[first])

        # Box size in pixels (blob/shape = [box_y, box_x]; take box_y = box_x)
        img_size = int(box_shape[first, 0]) if box_shape.ndim == 2 else int(
            box_shape[first])

        voltage = float(get(cs_ref, "ctf/accel_kv")[first])
        cs_mm   = float(get(cs_ref, "ctf/cs_mm")[first])
        amp_con = float(get(cs_ref, "ctf/amp_contrast")[first])

        optics_rows.append({
            "rlnOpticsGroup":             rl_gid,
            "rlnOpticsGroupName":         f"opticsGroup{rl_gid}",
            "rlnVoltage":                 voltage,
            "rlnSphericalAberration":     cs_mm,
            "rlnAmplitudeContrast":       amp_con,
            "rlnBeamTiltX":               0.0,
            "rlnBeamTiltY":               0.0,
            "rlnMicrographOriginalPixelSize": orig_psize,
            "rlnImagePixelSize":          img_psize,
            "rlnImageSize":               img_size,
            "rlnImageDimensionality":     2,
        })
        print(f"  opticsGroup {rl_gid:2d}  (cryoSPARC exp_group={cs_gid:3d}):  "
              f"{img_size}px  {img_psize:.4f} Å/px  "
              f"{voltage:.0f}kV  Cs={cs_mm:.2f}mm  "
              f"AC={amp_con:.3f}")

    optics_df = pd.DataFrame(optics_rows)

    # ── Step 6: assemble particles DataFrame ────────────────────────────
    print(f"\n{sep}\n  Step 6 — assembling particles table\n{sep}")

    # Column order: mimics RELION 5 standard output order for clarity
    col_order = [
        "rlnImageName",
        "rlnMicrographName",
        "rlnOpticsGroup",
        "rlnCoordinateX",
        "rlnCoordinateY",
        "rlnAngleRot",
        "rlnAngleTilt",
        "rlnAnglePsi",
        "rlnOriginXAngst",
        "rlnOriginYAngst",
        "rlnAngleTiltPrior",
        "rlnAnglePsiPrior",
        "rlnAnglePsiFlipRatio",
        "rlnHelicalTubeID",
        "rlnHelicalTrackLengthAngst",
        "rlnDefocusU",
        "rlnDefocusV",
        "rlnDefocusAngle",
        "rlnPhaseShift",
        "rlnCtfBfactor",
        "rlnCtfScalefactor",
        "rlnCtfMaxResolution",
        "rlnRandomSubset",
    ]

    particles_df = pd.DataFrame({c: rows[c] for c in col_order})
    print(f"  {len(particles_df):,} particles × {len(particles_df.columns)} columns")

    # ── Step 7: validate ─────────────────────────────────────────────────
    print(f"\n{sep}\n  Step 7 — validation\n{sep}")

    helical_required = [
        "rlnHelicalTubeID",
        "rlnAngleTiltPrior",
        "rlnAnglePsiPrior",
        "rlnAnglePsiFlipRatio",
        "rlnHelicalTrackLengthAngst",
    ]
    all_ok = True
    for col in helical_required:
        if col in particles_df.columns and not particles_df[col].isna().all():
            try:
                print(f"  ✓  {col:<40s} mean={float(particles_df[col].mean()):.3f}")
            except Exception:
                print(f"  ✓  {col}")
        else:
            print(f"  ✗  {col:<40s}  *** MISSING ***")
            all_ok = False

    # Check TubeID int32 safety
    max_tube = int(particles_df["rlnHelicalTubeID"].max())
    if max_tube > 2**31 - 1:
        print(f"  ✗  rlnHelicalTubeID max_per_mic={max_tube} EXCEEDS int32 — RELION will overflow!")
        all_ok = False
    else:
        n_tubes_global = len(set(
            zip(particles_df["rlnMicrographName"], particles_df["rlnHelicalTubeID"])
        ))
        print(f"  ✓  rlnHelicalTubeID int32-safe  "
              f"({n_tubes_global:,} unique filaments total, max_per_mic={max_tube})")

    # Check rlnImageName format
    sample_img = str(particles_df["rlnImageName"].iloc[0])
    if "@" not in sample_img:
        print(f"  ✗  rlnImageName has no '@' separator: {sample_img}")
        all_ok = False
    elif rename_mrc and sample_img.endswith(".mrc"):
        print(f"  ⚠  rlnImageName still ends in .mrc (expected .mrcs after rename)")
    else:
        print(f"  ✓  rlnImageName format OK: {sample_img}")

    if all_ok:
        print(f"\n  ✓ All checks passed — ready for RELION 5 helical refinement")
    else:
        print(f"\n  *** Checks FAILED — fix issues above before running RELION")

    # ── Step 8: write STAR file ──────────────────────────────────────────
    print(f"\n{sep}\n  Step 8 — writing STAR file\n{sep}")

    write_star(output_path, optics_df, particles_df)

    print(f"""
{sep}
  DONE
{sep}
  Output STAR: {output_path}
  Particles:   {len(particles_df):,}

  IMPORTANT — before running RELION:
  ───────────────────────────────────
  1. Particle stacks named .mrc must be accessible as .mrcs
     (RELION ≤4 treats .mrc as 3D volume).  Either:
       a) ln -s original.mrc original.mrcs   (symlink, recommended)
       b) mv original.mrc original.mrcs      (rename, destructive)
     Run this in the CryoSPARC extract directory, e.g.:
       find {cs_project_dir or '/your/cs/project'} -name '*_particles.mrc' \\
         | while read f; do ln -s "$f" "${{f%.mrc}}.mrcs"; done

  2. RELION 5 → 3D auto-refine → Helix tab:
     rlnHelicalRise   →  from CryoSPARC result or literature (Å)
     rlnHelicalTwist  →  from CryoSPARC result or literature (°)
     Tilt search range  →  ±15°
     Psi  search range  →  ±10° (NOT 180°; bimodal prior handles polarity)
     Use bimodal angular priors → YES
     Local helical averaging    → YES  (3–5 boxes)

  3. Quick sanity check on the output STAR:
       grep "^_rln" {output_path} | grep -iE "helical|psi|tilt|tube"
       python3 {Path(__file__).name} --check-star {output_path}
""")


# ============================================================================
# Diagnostics
# ============================================================================

def cmd_inspect_cs(path: str) -> None:
    cs = load_cs(path)
    print(f"\nAll fields in {Path(path).name}  ({len(cs):,} rows):\n")
    for field in sorted(cs.dtype.names):
        dt = cs.dtype[field]
        sample = list(cs[field][:3])
        print(f"  {field:<55s}  dtype={str(dt):<20s}  sample={sample}")


def cmd_check_star(path: str) -> None:
    print(f"\nChecking {path} ...")
    # Minimal STAR reader (handles two-block format)
    optics = {}
    particles = {}
    current_block = None
    columns: list[str] = []
    data_rows: list[list[str]] = []

    with open(path) as fh:
        in_loop = False
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("data_"):
                # Save previous block
                if columns and data_rows:
                    df = pd.DataFrame(data_rows, columns=columns)
                    if current_block == "optics":
                        optics = df
                    else:
                        particles = df
                current_block = "optics" if "optic" in line else "particles"
                columns = []
                data_rows = []
                in_loop = False
                continue
            if line == "loop_":
                in_loop = True
                continue
            if in_loop and line.startswith("_"):
                col = line.split()[0].lstrip("_")
                columns.append(col)
                continue
            if in_loop and columns:
                data_rows.append(line.split())

    # Save last block
    if columns and data_rows:
        df = pd.DataFrame(data_rows, columns=columns)
        if current_block == "optics":
            optics = df
        else:
            particles = df

    if isinstance(particles, pd.DataFrame) and len(particles):
        print(f"  data_particles: {len(particles):,} rows × {len(particles.columns)} cols")
    else:
        print("  ✗ No data_particles block found!")
        return

    if isinstance(optics, pd.DataFrame) and len(optics):
        print(f"  data_optics:    {len(optics):,} rows × {len(optics.columns)} cols")
    else:
        print("  ✗ No data_optics block found — required for RELION 5!")

    required = [
        "rlnHelicalTubeID",
        "rlnAngleTiltPrior",
        "rlnAnglePsiPrior",
        "rlnAnglePsiFlipRatio",
        "rlnHelicalTrackLengthAngst",
    ]
    print()
    all_ok = True
    for col in required:
        if col in particles.columns:
            try:
                vals = particles[col].astype(float)
                print(f"  ✓  {col:<45s}  mean={vals.mean():.3f}  "
                      f"range=[{vals.min():.1f},{vals.max():.1f}]")
            except Exception:
                print(f"  ✓  {col}")
        else:
            print(f"  ✗  {col:<45s}  MISSING")
            all_ok = False

    if "rlnHelicalTubeID" in particles.columns:
        try:
            maxv = int(particles["rlnHelicalTubeID"].astype(float).max())
            if maxv > 2**31 - 1:
                print(f"\n  ✗ rlnHelicalTubeID max={maxv} EXCEEDS int32!")
                all_ok = False
            else:
                print(f"\n  rlnHelicalTubeID int32-safe  (max={maxv:,})")
        except Exception:
            pass

    if "rlnImageName" in particles.columns:
        sample = str(particles["rlnImageName"].iloc[0])
        print(f"  rlnImageName sample: {sample}")
        if ".mrc@" in sample or sample.split("@")[-1].endswith(".mrc"):
            print(f"  ⚠  Image path ends in .mrc — rename/symlink to .mrcs on disk!")

    print()
    if all_ok:
        print("  ✓ All 5 helical columns present — STAR file looks good.")
    else:
        print("  ✗ Problems found — re-run cs2relion_helical.py.")


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    p = argparse.ArgumentParser(
        prog="cs2relion_helical.py",
        description="CryoSPARC 4.x → RELION 5 helical STAR file (standalone, no pyem)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Diagnostic modes
    diag = p.add_mutually_exclusive_group()
    diag.add_argument("--inspect", metavar="FILE.cs",
                      help="Print all fields in a .cs file and exit.")
    diag.add_argument("--check-star", metavar="FILE.star",
                      help="Check a STAR file for required helical columns and exit.")

    # Inputs
    p.add_argument("--cs-refinement", metavar="FILE.cs",
                   help="REQUIRED. Main .cs from refinement or extraction job "
                        "(must contain blob/, ctf/, location/ fields).")
    p.add_argument("--cs-passthrough", nargs="+", default=[], metavar="FILE.cs",
                   help="Optional passthrough .cs file(s) (merged by particle UID).")
    p.add_argument("--cs-filament", nargs="+", default=[], metavar="FILE.cs",
                   help="Optional Filament Tracer passthrough .cs file(s) "
                        "(only needed if --cs-refinement lacks filament/ fields).")
    p.add_argument("--cs-project-dir", default="", metavar="DIR",
                   help="CryoSPARC project root directory.  All .mrc paths in the "
                        "STAR file will be prefixed with this path.")

    # Output
    p.add_argument("--output", "-o", default="particles_helical.star", metavar="FILE.star",
                   help="Output STAR file  [default: particles_helical.star]")

    # Helical parameters
    p.add_argument("--tilt-prior", type=float, default=90.0, metavar="DEG",
                   help="rlnAngleTiltPrior in degrees  [default: 90.0]")
    p.add_argument("--psi-flip-ratio", type=float, default=0.5, metavar="RATIO",
                   help="rlnAnglePsiFlipRatio: 0.5=bimodal/unknown polarity (default), "
                        "0.0=known polarity")

    # Behaviour flags
    p.add_argument("--reinit-angles", action="store_true",
                   help="Discard CryoSPARC alignments and initialise angles from "
                        "filament geometry (Rot=0, Tilt=90, Psi=prior, no shifts). "
                        "Use only for de novo RELION refinement; relion_reconstruct "
                        "on such a file cannot reproduce the CryoSPARC map.")
    p.add_argument("--no-reinit-angles", action="store_true",
                   help=argparse.SUPPRESS)  # legacy; now the default

    p.add_argument("--keep-mrc-ext", action="store_true",
                   help="Do NOT rename .mrc→.mrcs in rlnImageName paths.")
    p.add_argument("--swap-xy", action="store_true",
                   help="Swap X/Y coordinates (try if 2D classes look rotated 90°).")

    args = p.parse_args()

    if args.inspect:
        cmd_inspect_cs(args.inspect)
        return
    if args.check_star:
        cmd_check_star(args.check_star)
        return

    if not args.cs_refinement:
        p.error("--cs-refinement is required. Run with --help for usage.")

    print(f"\ncs2relion_helical.py  v{__version__}  —  "
          f"CryoSPARC → RELION 5 helical converter")
    print(f"numpy {np.__version__}  pandas {pd.__version__}")

    convert(
        cs_ref_path          = args.cs_refinement,
        cs_passthrough_paths = args.cs_passthrough,
        cs_filament_paths    = args.cs_filament,
        output_path          = args.output,
        cs_project_dir       = args.cs_project_dir,
        tilt_prior           = args.tilt_prior,
        psi_flip_ratio       = args.psi_flip_ratio,
        swap_xy              = args.swap_xy,
        reinit_angles        = args.reinit_angles,
        rename_mrc           = not args.keep_mrc_ext,
    )


if __name__ == "__main__":
    main()


