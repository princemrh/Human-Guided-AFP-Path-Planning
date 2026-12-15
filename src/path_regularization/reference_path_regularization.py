""" Generalized human-guided path regularization for planar AFP molds.

Reconstruct a prescribed straight, variable-angle-tow (VAT), or imported
planar fiber path at a measured location. Project recorded TCP positions onto
its centerline in mold XY and export pointwise deviations and reconstructed
TCP poses.

Dependencies: numpy, pandas, scipy, matplotlib, openpyxl.
Units: positions in m, rotation vectors in rad, time in s; errors in mm.
Edit USER INPUTS, then run: python path_regularization.py
"""

import json
import hashlib
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation


# ============================================================
# 1. USER INPUTS
# ============================================================
# ============================================================
# INPUT AND OUTPUT PATHS
# ============================================================

# Directory containing this Python script
BASE_DIR = Path(__file__).resolve().parent

# Input human-guided reference path
HUMAN_GUIDED_FILE = BASE_DIR / "data" / "Human_Guided_Raw_Path.json"

# Output directory
OUTPUT_FOLDER_NAME = BASE_DIR / "results" / "Path_Regularization"
PATH_TYPE = "ANGLE"  # ANGLE, VAT, or CUSTOM
HG_START_INDEX = 0   # inclusive, zero-based
HG_END_INDEX = None  # exclusive; e.g. 131 selects through index 130

# Measured mold-frame points in robot base [m]. Replace for a new setup.
P0_B = np.array([-0.34323, -0.28510, 0.02325])
Px_B = np.array([-0.34324, -0.56537, 0.02713])
Py_B = np.array([-0.04431, -0.28509, 0.02402])

# Anchor the known design at the first selected contact point, or use a
# separately measured design start in mold XY. No free rotation or fitting.
ANCHOR_MODE = "first_point"  # first_point or fixed_mold
FIXED_START_XY_M = None     # e.g. [0.240, 0.183]; required for fixed ANGLE/VAT
REFERENCE_SHIFT_X_M = 0.0  # optional design translation [m]
REFERENCE_SHIFT_Y_M = 0.0
# Constant TCP height from selected first contact, as in the original VAT code.
# Set a numeric mold Z [m] only if independently verified.
FIXED_Z_M = None

# ANGLE: 0 = +Y_M, +45 = +X/+Y, -45 = -X/+Y, 90 = +X_M.
FIBER_ANGLE_DEG = 45.0
# None: extend the line over the selected demonstration's projected range.
# Numeric: prescribed finite length starting at the design anchor.
STRAIGHT_LENGTH_M = None

# VAT: angles measured toward the right of the progression direction.
# For +Y progression, positive angle points toward +X_M (same as ANGLE).
# IMPORTANT: signs are OPPOSITE to THETA_* in your original VAT scripts.
PROGRESSION_DIRECTION = "+Y"  # +X, -X, +Y, -Y
VAT_EDGE_ANGLE_DEG = 10.0
VAT_MIDDLE_ANGLE_DEG = 30.0
# RAW_SPAN: use the demonstrated progression span, independent of mold size.
# MOLD: use the verified mold dimension along progression.
# EXPLICIT: use the prescribed steering-law span below.
VAT_LENGTH_MODE = "RAW_SPAN"
VAT_EXPLICIT_LENGTH_M = 0.240
ORIGINAL_MOLD_LENGTH = None  # resolved internally
SMOOTH_EPS = 0.05
AREA_INCREASE = 0.0  # legacy design-span enlargement, not physical mold
VAT_DESIGN_END_EXTENSION_M = 0.0  # optional constant-edge-angle extension at both ends [m]
INCLUDE_START_EXTENSION = False  # True for both ends, False for end only

# CUSTOM: ordered CSV with x_M,y_M columns in meters (one open centerline).
# first_point translates the first CSV vertex to the first contact;
# fixed_mold uses CSV coordinates as supplied, plus optional XY shift.
DESIGNED_PATH_FILE = Path(r"designed_path_mold.csv")

# Dense reference geometry for projection; output sample count is separate.
N_DESIGN = 2001
N_REFERENCE = 170
DT = 0.015  # output timestamp increment [s]; not a commanded robot speed
# full_design: full prescribed centerline; measured_span: only projected extent
OUTPUT_SPAN = "full_design"
# Match seed TCP attitude to the design tangent at the first projected point.
# If the seed is a known different orientation, enter its absolute fiber angle
# from +Y_M (e.g. 0.0 for a 0-deg seed used to generate a +45-deg line).
SEED_FIBER_ANGLE_DEG = None
LOCAL_TCP_Z_SIGN = -1.0  # old VAT: R_seed @ Rz(-delta conventional heading)

# Physical mold geometry: specify once for each physical setup.
# MANUAL: measured bounds in calibrated mold coordinates.
# CORNERS: four independently measured physical corners in robot base [m].
# RAW_ANCHOR: known dimensions and independently verified raw-point offset
# from the lower-X/lower-Y corner. A single fiber alone cannot identify a mold.
# AUTO selects a required rectangular laminate region centered on the raw path.
# It does not measure the physical tooling boundary.
MOLD_MODE = "AUTO"  # AUTO, MANUAL, RAW_ANCHOR, CORNERS
PLATE_LENGTH_X_M = 0.180
PLATE_LENGTH_Y_M = 0.240
# FIRST_POINT_EDGE: first selected raw point lies on entry edge.
# RAW_PATH_CENTER: previous bounding-box centering.
MOLD_CENTERING_METHOD = "FIRST_POINT_EDGE"
# AUTO prefers an edge PARALLEL to the selected axis in original mold XY.
# For X preference, this means Y_MIN or Y_MAX (not X_MIN/X_MAX).
# VAT uses its prescribed progression direction. Other paths use the initial
# meaningful raw travel direction; near-parallel paths use an alternative edge.
# Override with X_MIN, X_MAX, Y_MIN or Y_MAX if the entry edge is known.
MOLD_ENTRY_EDGE = "AUTO"
PREFERRED_ENTRY_AXIS = "X"  # edge parallel to X or Y
ALLOW_ALTERNATIVE_EDGE = True
ENTRY_PARALLEL_TOLERANCE_DEG = 5.0  # near-parallel threshold
ENTRY_DIRECTION_PROBE_M = 0.005  # ignore initial stationary jitter [m]
MOLD_SHIFT_X_M = 0.0  # moves the plate only, not the reference path
MOLD_SHIFT_Y_M = 0.0
# MOLD_BOUNDS_M = (0.240, 0.420, 0.180, 0.420)  # example; verify for this setup
# Provisional bounds from the earlier VAT setup; replace with measured bounds.
# These are not inferred from the single raw fiber trajectory.
MOLD_BOUNDS_M = (0.210, 0.390, 0.0170961069, 0.2570961069)
MOLD_BOUNDS_VERIFIED = False  # True only after independent physical verification
MOLD_CORNERS_B_M = None  # four [x,y,z] corner positions, not arbitrary TCP offsets
MOLD_CORNER_TOLERANCE_M = 0.001
MOLD_LENGTH_X = 0.180
MOLD_LENGTH_Y = 0.240
RAW_ANCHOR_INDEX = 0  # index within selected raw path
RAW_ANCHOR_OFFSET_XY_M = None  # measured [x,y] offset from min/min corner
RAW_BOUNDARY_TOLERANCE_M = 0.015  # diagnostic only
SHOW_PLOTS = True
PLOT_Y_HORIZONTAL = False  # Figure 1: X_M horizontal, Y_M vertical
SHOW_PROJECTION_DETAILS = True  # optional projected points and error connectors
# Figure 2 always rotates Figure 1 physical XY clockwise: (Y_M, -X_M).

POSE_COLUMNS = ["time", "x", "y", "z", "rx", "ry", "rz"]


# ============================================================
# 2. FRAME AND INPUT
# ============================================================
def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("Cannot normalize a zero or invalid vector.")
    return v / n


def mold_frame(p0, px, py):
    x = unit(px - p0)
    z = unit(np.cross(x, py - p0))
    y = unit(np.cross(z, x))
    return np.column_stack((x, y, z))


def base_to_mold(points, origin, rotation):
    return (np.asarray(points) - origin) @ rotation


def mold_to_base(points, origin, rotation):
    return np.asarray(points) @ rotation.T + origin


def load_human_guided_json(file):
    with open(file, encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "poses", "trajectory", "records", "path", "points"):
            if key in data:
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError("JSON must contain a list of pose records.")
    df = pd.DataFrame(data)
    df.columns = df.columns.str.strip().str.lower()
    if not set(POSE_COLUMNS).issubset(df.columns):
        raise ValueError(f"Missing pose columns: {set(POSE_COLUMNS) - set(df.columns)}")
    if HG_START_INDEX < 0 or (HG_END_INDEX is not None and HG_END_INDEX <= HG_START_INDEX):
        raise ValueError("Invalid human-guided index range.")
    if HG_END_INDEX is not None and HG_END_INDEX > len(df):
        raise ValueError("HG_END_INDEX exceeds input length.")
    # Select BEFORE validating so original source indices are retained.
    df = df.iloc[HG_START_INDEX:HG_END_INDEX][POSE_COLUMNS].copy()
    df = df.apply(pd.to_numeric, errors="raise")
    if len(df) < 2 or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Select at least two finite contact pose records.")
    if np.any(np.diff(df.time) < 0):
        raise ValueError("Recorded time must be nondecreasing.")
    return df


# ============================================================
# 3. DESIGNED PATH GEOMETRY (ONLY PATH-SPECIFIC SECTION)
# ============================================================
def design_anchor(human_xy):
    shift = np.array([REFERENCE_SHIFT_X_M, REFERENCE_SHIFT_Y_M], dtype=float)
    if ANCHOR_MODE == "first_point":
        return human_xy[0] + shift
    if ANCHOR_MODE == "fixed_mold" and FIXED_START_XY_M is not None:
        p = np.asarray(FIXED_START_XY_M, dtype=float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError("FIXED_START_XY_M must contain two finite coordinates.")
        return p + shift
    raise ValueError("Set a valid ANCHOR_MODE and, when needed, FIXED_START_XY_M.")


def generate_design(human_xy):
    """Return ordered design XY and optional exact vertex heading from +X."""
    if PATH_TYPE.upper() == "ANGLE":
        anchor = design_anchor(human_xy)
        theta = np.deg2rad(FIBER_ANGLE_DEG)
        tangent = np.array([np.sin(theta), np.cos(theta)])
        if STRAIGHT_LENGTH_M is None:
            q = (human_xy - anchor) @ tangent
            start, end = q.min(), q.max()
        else:
            start, end = 0.0, float(STRAIGHT_LENGTH_M)
        if end - start <= 1e-9:
            raise ValueError("Straight design length must be positive.")
        xy = anchor + np.array([start, end])[:, None] * tangent
        heading = np.full(2, np.arctan2(tangent[1], tangent[0]))
        return xy, heading

    if PATH_TYPE.upper() == "VAT":
        anchor = design_anchor(human_xy)
        directions = {"+X": [1., 0.], "-X": [-1., 0.],
                      "+Y": [0., 1.], "-Y": [0., -1.]}
        if PROGRESSION_DIRECTION not in directions:
            raise ValueError("Invalid VAT progression direction.")
        if (ORIGINAL_MOLD_LENGTH <= 0 or AREA_INCREASE < 0 or SMOOTH_EPS < 0
                or N_DESIGN < 5 or max(abs(VAT_EDGE_ANGLE_DEG),
                                       abs(VAT_MIDDLE_ANGLE_DEG)) >= 90):
            raise ValueError("Invalid VAT geometry parameters.")
        forward = np.array(directions[PROGRESSION_DIRECTION])
        right = np.array([forward[1], -forward[0]])
        length = ORIGINAL_MOLD_LENGTH
        extra = length * (np.sqrt(1 + AREA_INCREASE) - 1) / 2
        if not np.isfinite(VAT_DESIGN_END_EXTENSION_M) or VAT_DESIGN_END_EXTENSION_M < 0:
            raise ValueError("Invalid VAT_DESIGN_END_EXTENSION_M.")
        lo = -(extra if INCLUDE_START_EXTENSION else 0.0) - VAT_DESIGN_END_EXTENSION_M
        hi = length + extra + VAT_DESIGN_END_EXTENSION_M
        # Include original entry, center and exit exactly.
        q = np.unique(np.r_[np.linspace(lo, hi, N_DESIGN), 0., length/2, length])
        # Remove effectively duplicated landmarks (floating-point roundoff).
        q = q[np.r_[True, np.diff(q) > 1e-12]]
        eta = 2 * np.clip(q, 0, length) / length - 1
        smooth_abs = (np.sqrt(eta**2 + SMOOTH_EPS**2) - SMOOTH_EPS)
        smooth_abs /= np.sqrt(1 + SMOOTH_EPS**2) - SMOOTH_EPS
        theta = np.deg2rad(VAT_MIDDLE_ANGLE_DEG +
                           (VAT_EDGE_ANGLE_DEG - VAT_MIDDLE_ANGLE_DEG)*smooth_abs)
        transverse = cumulative_trapezoid(np.tan(theta), q, initial=0.)
        transverse -= np.interp(0., q, transverse)
        xy = anchor + q[:, None]*forward + transverse[:, None]*right
        heading = np.arctan2(forward[1], forward[0]) - theta
        return xy, heading

    if PATH_TYPE.upper() == "CUSTOM":
        xy = pd.read_csv(DESIGNED_PATH_FILE)[["x_M", "y_M"]].to_numpy(float)
        if len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError("Custom path needs at least two finite XY points.")
        shift = np.array([REFERENCE_SHIFT_X_M, REFERENCE_SHIFT_Y_M])
        if ANCHOR_MODE == "first_point":
            xy = xy - xy[0] + human_xy[0] + shift
        elif ANCHOR_MODE == "fixed_mold":
            xy = xy + shift
        else:
            raise ValueError("Invalid ANCHOR_MODE.")
        # Remove consecutive duplicates; keep the supplied path order.
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-12]]
        return xy, None
    raise ValueError("PATH_TYPE must be ANGLE, VAT, or CUSTOM.")


# ============================================================
# 4. COMMON CONTINUOUS PROJECTION AND REGULARIZATION
# ============================================================
def path_geometry(xy, heading=None):
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError("Design must have at least two finite vertices.")
    v = np.diff(xy, axis=0)
    lengths = np.linalg.norm(v, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("Design contains a zero-length segment.")
    s = np.r_[0., np.cumsum(lengths)]
    tangents = v / lengths[:, None]
    if heading is None:
        # Average adjacent unit tangents for smooth custom-path orientations.
        # Sharp corners and reversals require separate motion planning.
        tv = np.vstack((tangents[0], tangents[:-1] + tangents[1:], tangents[-1]))
        if np.any(np.linalg.norm(tv, axis=1) < 1e-8):
            raise ValueError("Custom path has a 180-degree reversal; split it.")
        heading = np.arctan2(tv[:, 1], tv[:, 0])
    return v, lengths, s, np.unwrap(heading)


def project_to_path(human_xy, xy, v, lengths, s):
    """Closest point on finite line segments, not nearest sampled vertex.

    Return projected XY, arc length, segment index, segment fraction,
    signed right-normal error and absolute XY distance. Work in batches.
    """
    segments, fractions = [], []
    batch = max(1, min(256, 500_000 // len(v)))
    for start in range(0, len(human_xy), batch):
        h = human_xy[start:start+batch]
        d = h[:, None, :] - xy[:-1]
        u = np.clip(np.einsum("bsi,si->bs", d, v) / lengths**2, 0., 1.)
        residual = d - u[:, :, None]*v
        d2 = np.einsum("bsi,bsi->bs", residual, residual)
        j = np.argmin(d2, axis=1)
        segments.extend(j)
        fractions.extend(u[np.arange(len(h)), j])
    j = np.asarray(segments, dtype=int)
    u = np.asarray(fractions)
    matched = xy[j] + u[:, None]*v[j]
    along = s[j] + u*lengths[j]
    tangent = v[j] / lengths[j, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    error = human_xy - matched
    signed = np.einsum("ij,ij->i", error, normal)*1000
    absolute = np.linalg.norm(error, axis=1)*1000
    return matched, along, j, u, signed, absolute


def sample_path(xy, s, heading, query_s):
    positions = np.column_stack([np.interp(query_s, s, xy[:, i]) for i in (0, 1)])
    return positions, np.interp(query_s, s, heading)


def reconstruct_poses(xy, headings, z, seed_rotvec, seed_heading, frame, times):
    """Preserve seed TCP tilt; steer by relative local TCP-Z rotation."""
    delta = headings - seed_heading
    seed = Rotation.from_rotvec(seed_rotvec)
    rot = seed * Rotation.from_rotvec(np.column_stack((np.zeros(len(delta)), np.zeros(len(delta)), LOCAL_TCP_Z_SIGN*delta)))
    p_m = np.column_stack((xy, np.full(len(xy), z)))
    p_b = mold_to_base(p_m, P0_B, frame)
    rv = rot.as_rotvec()
    df = pd.DataFrame(np.column_stack((times, p_b, rv)), columns=POSE_COLUMNS)
    # Report orientation diagnostics without modifying the seed attitude.
    axes_m = np.einsum("ij,njk->nik", frame.T, rot.as_matrix())
    tangent = np.column_stack((np.cos(headings), np.sin(headings), np.zeros(len(xy))))
    df[["x_M", "y_M", "z_M"]] = p_m
    df["fiber_angle_deg_from_plus_Y"] = np.rad2deg(np.pi/2 - headings)
    df["tcp_x_to_tangent_deg"] = np.rad2deg(np.arccos(np.clip(
        np.sum(axes_m[:, :, 0]*tangent, axis=1), -1., 1.)))
    df["tcp_minus_x_to_tangent_deg"] = 180 - df["tcp_x_to_tangent_deg"]
    df["tcp_y_perpendicular_error_deg"] = np.abs(90 - np.rad2deg(np.arccos(np.clip(
        np.sum(axes_m[:, :, 1]*tangent, axis=1), -1., 1.))))
    df["tcp_z_normal_error_deg"] = np.rad2deg(np.arccos(np.clip(
        np.abs(axes_m[:, 2, 2]), 0., 1.)))
    return df


# ============================================================
# 5. IN-PLANE ERROR RECORDING (SAME FOR ALL PATH TYPES)
# ============================================================
def inplane_tables(df, human_xy, matched, along, j, u, signed, absolute, total_s):
    error = (human_xy - matched)*1000
    table = pd.DataFrame({
        "point": np.arange(1, len(df)+1),
        "time_s": df.time.to_numpy(),
        "distance_along_designed_mm": along*1000,
        "human_x_M_mm": human_xy[:, 0]*1000,
        "human_y_M_mm": human_xy[:, 1]*1000,
        "designed_x_M_mm": matched[:, 0]*1000,
        "designed_y_M_mm": matched[:, 1]*1000,
        "error_x_M_mm": error[:, 0], "error_y_M_mm": error[:, 1],
        "signed_inplane_error_mm": signed,
        "absolute_inplane_error_mm": absolute,
        "source_index": df.index.to_numpy(),
        "matched_segment_index": j, "segment_fraction": u,
        "at_design_endpoint": (along <= 1e-9) | (along >= total_s - 1e-9),
    })
    stats = pd.DataFrame([
        ("Number of recorded points", len(df)),
        ("Mean signed in-plane deviation [mm]", np.mean(signed)),
        ("Standard deviation signed in-plane deviation [mm]", np.std(signed, ddof=1)),
        ("Mean absolute in-plane deviation [mm]", np.mean(absolute)),
        ("Standard deviation absolute in-plane deviation [mm]", np.std(absolute, ddof=1)),
        ("In-plane RMSE [mm]", np.sqrt(np.mean(absolute**2))),
        ("Maximum absolute in-plane deviation [mm]", np.max(absolute)),
        ("Minimum signed in-plane deviation [mm]", np.min(signed)),
        ("Maximum signed in-plane deviation [mm]", np.max(signed)),
        ("Designed path length [mm]", total_s*1000),
        ("Measured projected path coverage [mm]", np.ptp(along)*1000),
        ("Number of matches at design endpoints", int(table.at_design_endpoint.sum())),
    ], columns=["metric", "value"])
    return table, stats


# ============================================================
# 6. EXPORT AND PLOTS
# ============================================================
def save_pose_json(df, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(df[POSE_COLUMNS].to_dict(orient="records"), f, indent=4, allow_nan=False)


def save_plots(out, human, design, matched, table):
    plt.rcParams.update({"font.size": 12, "font.family": "serif", "savefig.dpi": 300})
    def plot_xy(xy):
        xy = xy*1000
        # Display (Y_M, X_M) without changing the physical mold coordinates.
        return xy[:, [1, 0]] if PLOT_Y_HORIZONTAL else xy
    raw, ref, proj = map(plot_xy, (human, design, matched))
    design_label = "Designed VAT path" if PATH_TYPE.upper() == "VAT" else "Designed path"
    fig, ax = plt.subplots(figsize=(7, 6))
    if MOLD_BOUNDS_M is not None:
        xmin, xmax, ymin, ymax = MOLD_BOUNDS_M
        mold = plot_xy(np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax],[xmin,ymin]]))
        ax.plot(*mold.T, color="black", linestyle="-", lw=3, label="Mold boundary" if MOLD_MODE.upper() == "AUTO" else ("Mold boundary" if MOLD_BOUNDS_VERIFIED else "Provisional mold boundary"))
    ax.plot(*raw.T, color="blue", linestyle="-", marker="o", markersize=3, lw=2, label="Raw human-guided path")
    ax.plot(*ref.T, color="red", linestyle="-", lw=3, label=design_label)
    stride = max(1, len(raw)//60)
    if SHOW_PROJECTION_DETAILS:
        ax.scatter(*proj.T, s=12, color="blue", alpha=1.0, label="Projected points")
        for k in range(0, len(raw), stride):
            ax.plot([raw[k,0],proj[k,0]], [raw[k,1],proj[k,1]], color="0.65", lw=.6)
    ax.set(xlabel=r"$Y_M$ [mm]" if PLOT_Y_HORIZONTAL else r"$X_M$ [mm]",
           ylabel=r"$X_M$ [mm]" if PLOT_Y_HORIZONTAL else r"$Y_M$ [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=10)
    ax.grid(color="0.7", alpha=.7)
    fig.tight_layout()
    fig.savefig(out/"Human_Guided_vs_Regularized_Path.png", bbox_inches="tight")

    # Additional view: +Y_M right, -X_M up (90-degree clockwise rotation of XY).
    # The physical mold frame, projection and reconstructed poses are unchanged.
    def reflected_xy(xy):
        return np.column_stack((xy[:, 1], -xy[:, 0])) * 1000

    raw_r, ref_r, proj_r = map(reflected_xy, (human, design, matched))
    fig_r, ax_r = plt.subplots(figsize=(7, 6))
    if MOLD_BOUNDS_M is not None:
        xmin, xmax, ymin, ymax = MOLD_BOUNDS_M
        mold_r = reflected_xy(np.array([[xmin,ymin],[xmax,ymin],
                                        [xmax,ymax],[xmin,ymax],[xmin,ymin]]))
        ax_r.plot(*mold_r.T, color="black", linestyle="-", lw=3, label="Mold boundary" if MOLD_MODE.upper() == "AUTO" else ("Mold boundary" if MOLD_BOUNDS_VERIFIED else "Provisional mold boundary"))
    ax_r.plot(*raw_r.T, color="blue", linestyle="-", marker="o", markersize=3, lw=2, label="Raw human-guided path")
    ax_r.plot(*ref_r.T, color="red", linestyle="-", lw=3, label=design_label)
    if SHOW_PROJECTION_DETAILS:
        ax_r.scatter(*proj_r.T, s=12, color="blue", alpha=1.0, label="Projected points")
        for k in range(0, len(raw_r), stride):
            ax_r.plot([raw_r[k,0],proj_r[k,0]], [raw_r[k,1],proj_r[k,1]],
                      color="0.65", lw=.6)
    ax_r.set(xlabel=r"$Y_M$ [mm]", ylabel=r"$-X_M$ [mm]")
    ax_r.set_aspect("equal", adjustable="box")
    ax_r.legend(loc="best", fontsize=10)
    ax_r.grid(color="0.7", alpha=.7)
    fig_r.tight_layout()
    fig_r.savefig(out/"Human_Guided_vs_Regularized_Path_Reflected.png", bbox_inches="tight")

    # Verify the pointwise error in the reflected display coordinates.
    # A rigid display rotation preserves Euclidean distance; signed normal errors remain
    # defined in the original physical mold frame, not in the display frame.
    delta_r = raw_r - proj_r
    error_r = np.linalg.norm(delta_r, axis=1)
    np.testing.assert_allclose(error_r, table.absolute_inplane_error_mm,
                               rtol=1e-10, atol=1e-9)
    reflected_table = pd.DataFrame({
        "point": table.point,
        "source_index": table.source_index,
        "time_s": table.time_s,
        "error_horizontal_Y_M_mm": delta_r[:, 0],
        "error_vertical_minus_X_M_mm": delta_r[:, 1],
        "signed_inplane_error_mm": table.signed_inplane_error_mm,
        "absolute_inplane_error_mm": error_r,
    })
    reflected_table.to_csv(out/"InPlane_Error_Reflected.csv", index=False)
    print("\nREFLECTED VIEW ERROR VERIFICATION")
    print(f"Mean absolute deviation [mm]: {np.mean(error_r):.6f}")
    print(f"In-plane RMSE [mm]: {np.sqrt(np.mean(error_r**2)):.6f}")
    print(f"Maximum absolute deviation [mm]: {np.max(error_r):.6f}")

    # Absolute in-plane deviation along the designed path.
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ordered = table.sort_values("distance_along_designed_mm", kind="stable")
    ax2.plot(
        ordered.distance_along_designed_mm,
        ordered.absolute_inplane_error_mm,
        color="blue", linestyle="-", marker="o",
        markersize=3, linewidth=2,
        label="Human-guided path deviation"
    )
    ax2.axhline(
        y=0, color="black", linestyle="--", linewidth=1,
        label="Designed reference path"
    )
    ax2.set_xlabel("Distance along designed path [mm]")
    ax2.set_ylabel("In-plane deviation [mm]")
    ax2.set_ylim(bottom=-0.5)  # visual gap below zero; deviations remain non-negative
    ax2.grid(True, color="0.7", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=10)
    fig2.tight_layout()
    fig2.savefig(out/"InPlane_Error_vs_Distance.png", dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close("all")


def select_entry_edge(human):
    """Select an entry edge in original mold XY, not the rotated plot."""
    edge = MOLD_ENTRY_EDGE.upper()
    valid = ("X_MIN", "X_MAX", "Y_MIN", "Y_MAX")
    if edge != "AUTO":
        if edge not in valid:
            raise ValueError("Invalid MOLD_ENTRY_EDGE.")
        return edge
    preferred = PREFERRED_ENTRY_AXIS.upper()
    if preferred not in ("X", "Y"):
        raise ValueError("PREFERRED_ENTRY_AXIS must be X or Y.")
    if not np.isfinite(ENTRY_PARALLEL_TOLERANCE_DEG) or not 0 <= ENTRY_PARALLEL_TOLERANCE_DEG < 45:
        raise ValueError("ENTRY_PARALLEL_TOLERANCE_DEG must be in [0,45).")
    if not np.isfinite(ENTRY_DIRECTION_PROBE_M) or ENTRY_DIRECTION_PROBE_M <= 0:
        raise ValueError("ENTRY_DIRECTION_PROBE_M must be positive.")
    if PATH_TYPE.upper() == "VAT":
        # The steering law defines the longitudinal entry direction.
        edge = {"+X":"X_MIN", "-X":"X_MAX", "+Y":"Y_MIN", "-Y":"Y_MAX"}.get(PROGRESSION_DIRECTION)
        if edge is None:
            raise ValueError("Invalid VAT progression direction.")
        return edge
    delta = human[:, :2] - human[0, :2]
    distances = np.linalg.norm(delta, axis=1)
    candidates = np.flatnonzero(distances >= ENTRY_DIRECTION_PROBE_M)
    i = int(candidates[0]) if len(candidates) else int(np.argmax(distances))
    if distances[i] < 1e-9:
        raise ValueError("No meaningful raw travel; specify MOLD_ENTRY_EDGE.")
    raw_direction = unit(delta[i])
    direction = raw_direction
    if PATH_TYPE.upper() == "ANGLE":
        theta = np.deg2rad(FIBER_ANGLE_DEG)
        direction = np.array([np.sin(theta), np.cos(theta)])
        if np.dot(direction, raw_direction) < 0:
            direction = -direction
    # The preferred edge's normal is the OTHER coordinate axis.
    axis = 1 if preferred == "X" else 0
    threshold = np.sin(np.deg2rad(ENTRY_PARALLEL_TOLERANCE_DEG))
    if abs(direction[axis]) <= max(threshold, 1e-12):
        if ALLOW_ALTERNATIVE_EDGE:
            axis = 1 - axis
        else:
            warnings.warn("Path is nearly parallel to preferred edge; using it as requested.")
    component = raw_direction[axis] if abs(raw_direction[axis]) > 1e-9 else direction[axis]
    return "XY"[axis] + ("_MIN" if component >= 0 else "_MAX")


def resolve_mold_geometry(human, frame):
    mode = MOLD_MODE.upper()
    if mode == "AUTO":
        dims = np.asarray([PLATE_LENGTH_X_M, PLATE_LENGTH_Y_M], float)
        shift = np.asarray([MOLD_SHIFT_X_M, MOLD_SHIFT_Y_M], float)
        if not np.isfinite(dims).all() or np.any(dims <= 0) or not np.isfinite(shift).all():
            raise ValueError("AUTO needs positive finite plate dimensions and finite plate shifts.")
        center = (human[:, :2].min(axis=0) + human[:, :2].max(axis=0)) / 2 + shift
        lo, hi = center - dims/2, center + dims/2
        method = MOLD_CENTERING_METHOD.upper()
        if method == "FIRST_POINT_EDGE":
            first = human[0, :2]
            edge = select_entry_edge(human)
            axis = 0 if edge.startswith("X") else 1
            other = 1-axis
            # Center transversely, but ensure the first raw point is on the finite edge.
            lo[other] = np.clip(lo[other]-shift[other], first[other]-dims[other], first[other]) + shift[other]
            hi[other] = lo[other]+dims[other]
            lo[axis] = first[axis] - (dims[axis] if edge.endswith("MAX") else 0.) + shift[axis]
            hi[axis] = lo[axis]+dims[axis]
            if np.any(shift != 0):
                warnings.warn("Manual plate shift may move the first raw point off the entry edge.")
        elif method != "RAW_PATH_CENTER":
            raise ValueError("Invalid MOLD_CENTERING_METHOD.")
        b = np.array([lo[0], hi[0], lo[1], hi[1]])
    elif mode == "MANUAL":
        b = np.asarray(MOLD_BOUNDS_M, float)
    elif mode == "CORNERS":
        pts = np.asarray(MOLD_CORNERS_B_M, float)
        if pts.shape != (4, 3) or not np.isfinite(pts).all():
            raise ValueError("Supply four independently measured physical corners in robot base.")
        xy = base_to_mold(pts, P0_B, frame)
        if np.ptp(xy[:,2]) > MOLD_CORNER_TOLERANCE_M:
            raise ValueError("Measured corners are not coplanar in the calibrated frame.")
        lo, hi = xy[:,:2].min(axis=0), xy[:,:2].max(axis=0)
        expected = np.array([[lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]])
        distances = np.linalg.norm(xy[:,None,:2]-expected[None,:,:],axis=2)
        if np.any(distances.min(axis=0)>MOLD_CORNER_TOLERANCE_M):
            raise ValueError("Corners must form a rectangle aligned with the calibrated mold axes. Recalibrate for a rotated mold.")
        b = np.array([lo[0],hi[0],lo[1],hi[1]])
    elif mode == "RAW_ANCHOR":
        offset = np.asarray(RAW_ANCHOR_OFFSET_XY_M,float)
        dims = np.array([MOLD_LENGTH_X,MOLD_LENGTH_Y],float)
        if offset.shape!=(2,) or not np.isfinite(offset).all() or not np.isfinite(dims).all() or np.any(dims<=0) or np.any(offset<0) or np.any(offset>dims):
            raise ValueError("RAW_ANCHOR needs known positive dimensions and measured in-mold XY offset of the selected raw point.")
        if not isinstance(RAW_ANCHOR_INDEX,int) or not 0<=RAW_ANCHOR_INDEX<len(human):
            raise ValueError("Invalid RAW_ANCHOR_INDEX.")
        lo = human[RAW_ANCHOR_INDEX,:2]-offset
        hi = lo+dims
        b = np.array([lo[0],hi[0],lo[1],hi[1]])
    else:
        raise ValueError("MOLD_MODE must be AUTO, MANUAL, CORNERS or RAW_ANCHOR.")
    if b.shape!=(4,) or not np.isfinite(b).all() or b[1]<=b[0] or b[3]<=b[2]:
        raise ValueError("Invalid physical mold bounds.")
    dx,dy=b[1]-b[0],b[3]-b[2]
    tol=RAW_BOUNDARY_TOLERANCE_M
    if np.any((human[:,0]<b[0]-tol)|(human[:,0]>b[1]+tol)|(human[:,1]<b[2]-tol)|(human[:,1]>b[3]+tol)):
        warnings.warn("Raw reference extends beyond selected region by more than tolerance; overhang may be intentional, but verify registration and physical support.")
    return dict(schema_version=1, mold_mode=mode, bounds_m=b.tolist(), length_x_m=float(dx),length_y_m=float(dy),area_m2=float(dx*dy),p0_B_m=P0_B.tolist(),px_B_m=Px_B.tolist(),py_B_m=Py_B.tolist(),R_BM=frame.tolist(),raw_xy_min_m=human[:,:2].min(axis=0).tolist(),raw_xy_max_m=human[:,:2].max(axis=0).tolist(),raw_anchor_index=RAW_ANCHOR_INDEX if mode=="RAW_ANCHOR" else None,raw_anchor_offset_xy_m=list(RAW_ANCHOR_OFFSET_XY_M) if mode=="RAW_ANCHOR" else None)


def main():
    global MOLD_BOUNDS_M, ORIGINAL_MOLD_LENGTH
    if N_REFERENCE < 2 or DT <= 0 or LOCAL_TCP_Z_SIGN not in (-1., 1.):
        raise ValueError("Invalid N_REFERENCE, DT or LOCAL_TCP_Z_SIGN.")
    df = load_human_guided_json(HUMAN_GUIDED_FILE)
    frame = mold_frame(P0_B, Px_B, Py_B)
    human = base_to_mold(df[["x", "y", "z"]].to_numpy(), P0_B, frame)
    geometry = resolve_mold_geometry(human, frame)
    MOLD_BOUNDS_M = tuple(geometry["bounds_m"])
    if PATH_TYPE.upper() == "VAT":
        directions = {"+X": [1., 0.], "-X": [-1., 0.], "+Y": [0., 1.], "-Y": [0., -1.]}
        if PROGRESSION_DIRECTION not in directions:
            raise ValueError("Invalid VAT progression direction.")
        forward = np.asarray(directions[PROGRESSION_DIRECTION])
        progress = (human[:, :2] - design_anchor(human[:, :2])) @ forward
        mode = VAT_LENGTH_MODE.upper()
        if mode == "RAW_SPAN":
            # Design q=0 is the selected anchor, so use its forward extent.
            # No curve fitting, scaling of XY samples, or master translation.
            ORIGINAL_MOLD_LENGTH = float(progress.max())
            if progress[-1] < progress[0] or progress.min() < -0.005:
                warnings.warn("Raw path extends backward from the design anchor; check progression and anchor.")
        elif mode == "MOLD":
            ORIGINAL_MOLD_LENGTH = geometry["length_y_m"] if PROGRESSION_DIRECTION in ("+Y", "-Y") else geometry["length_x_m"]
        elif mode == "EXPLICIT":
            ORIGINAL_MOLD_LENGTH = float(VAT_EXPLICIT_LENGTH_M)
        else:
            raise ValueError("VAT_LENGTH_MODE must be RAW_SPAN, MOLD or EXPLICIT.")
        if not np.isfinite(ORIGINAL_MOLD_LENGTH) or ORIGINAL_MOLD_LENGTH <= 0:
            raise ValueError("Invalid VAT progression length; check raw path direction.")
        print(f"VAT steering-law span ({mode}): {ORIGINAL_MOLD_LENGTH*1000:.3f} mm")
    geometry["bounds_verified"] = bool(MOLD_BOUNDS_VERIFIED)
    geometry["region_type"] = "planned_laminate" if MOLD_MODE.upper() == "AUTO" else "specified_mold"
    if MOLD_MODE.upper() == "AUTO":
        geometry["centering_method"] = MOLD_CENTERING_METHOD
        geometry["entry_edge_setting"] = MOLD_ENTRY_EDGE
        geometry["preferred_entry_axis"] = PREFERRED_ENTRY_AXIS
        geometry["selected_entry_edge"] = (select_entry_edge(human)
                                            if MOLD_CENTERING_METHOD.upper() == "FIRST_POINT_EDGE" else None)
        print(f"Selected entry edge (original mold XY): {geometry['selected_entry_edge']}")
        geometry["first_raw_point_xy_m"] = human[0,:2].tolist()
        geometry["plate_shift_xy_m"] = [MOLD_SHIFT_X_M, MOLD_SHIFT_Y_M]
        geometry["plate_center_xy_m"] = [(MOLD_BOUNDS_M[0]+MOLD_BOUNDS_M[1])/2, (MOLD_BOUNDS_M[2]+MOLD_BOUNDS_M[3])/2]
        print("AUTO: selected laminate rectangle; independently verify physical tooling support.")
    if not MOLD_BOUNDS_VERIFIED:
        warnings.warn("Mold bounds are provisional: verify before neighboring tow generation or robot execution.")
    xy, exact_heading = generate_design(human[:, :2])
    v, lengths, s, heading = path_geometry(xy, exact_heading)
    matched, along, j, u, signed, absolute = project_to_path(human[:, :2], xy, v, lengths, s)
    if np.ptp(along) < 1e-8:
        raise ValueError("Demonstration has no projected path coverage; check alignment.")
    if np.any(np.diff(along) < -0.001):
        warnings.warn("Projected points backtrack by >1 mm. Check recording direction or ambiguous matches. "
                      "Pointwise export preserves original order; resampled path follows design order.")
    if along[-1] < along[0]:
        warnings.warn("Demonstration is reversed relative to design. Check progression and seed orientation.")
    if np.max(absolute) > 20:
        warnings.warn("Maximum XY error exceeds 20 mm (diagnostic only); check path registration.")
    z = human[0,2] if FIXED_Z_M is None else float(FIXED_Z_M)
    seed_rotvec = df[["rx", "ry", "rz"]].iloc[0].to_numpy()
    seed_heading = np.interp(along[0], s, heading)
    if SEED_FIBER_ANGLE_DEG is not None:
        h = np.deg2rad(90 - SEED_FIBER_ANGLE_DEG)
        seed_heading = h + 2*np.pi*round((seed_heading-h)/(2*np.pi))

    # Exact projection of every original measurement. Original time retained.
    proj_heading = np.interp(along, s, heading)
    projected = reconstruct_poses(matched, proj_heading, z, seed_rotvec,
                                  seed_heading, frame, df.time.to_numpy())
    # Reconstruct uniformly sampled designed path (no human-motion jitter).
    if OUTPUT_SPAN == "full_design":
        lo, hi = 0., s[-1]
    elif OUTPUT_SPAN == "measured_span":
        lo, hi = along.min(), along.max()
    else:
        raise ValueError("OUTPUT_SPAN must be full_design or measured_span.")
    sample_s = np.linspace(lo, hi, N_REFERENCE)
    # Include custom corners exactly so the output does not cut across vertices.
    if PATH_TYPE.upper() == "CUSTOM":
        sample_s = np.unique(np.r_[sample_s, s[(s > lo) & (s < hi)]])
    ref_xy, ref_heading = sample_path(xy, s, heading, sample_s)
    regularized = reconstruct_poses(ref_xy, ref_heading, z, seed_rotvec,
                                    seed_heading, frame, np.arange(len(sample_s))*DT)
    regularized["distance_along_designed_mm"] = sample_s*1000
    if (regularized.tcp_z_normal_error_deg.max() > 5 or
            regularized.tcp_y_perpendicular_error_deg.max() > 5):
        warnings.warn("TCP orientation diagnostic exceeds 5 degrees; check seed and steering convention.")
    table, stats = inplane_tables(df, human[:, :2], matched, along, j, u, signed, absolute, s[-1])
    out = Path(HUMAN_GUIDED_FILE).parent / OUTPUT_FOLDER_NAME
    out.mkdir(parents=True, exist_ok=True)
    save_pose_json(projected, out/"Projected_Human_Guided_Path.json")
    save_pose_json(regularized, out/"Regularized_Reference_Path.json")
    regularized.to_csv(out/"Regularized_Reference_Path.csv", index=False)
    table.to_csv(out/"InPlane_Error.csv", index=False)
    with pd.ExcelWriter(out/"InPlane_Error.xlsx", engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="InPlane_Data", index=False)
        stats.to_excel(writer, sheet_name="InPlane_Statistics", index=False)
        regularized.to_excel(writer, sheet_name="Regularized_Path", index=False)
        projected.to_excel(writer, sheet_name="Projected_Poses", index=False)
    metadata = {
        "path_type": PATH_TYPE, "input_file": Path(HUMAN_GUIDED_FILE).name,
        "source_indices": [int(df.index[0]), int(df.index[-1])],
        "anchor_mode": ANCHOR_MODE, "xy_shift_m": [REFERENCE_SHIFT_X_M, REFERENCE_SHIFT_Y_M],
        "design_start_xy_m": xy[0].tolist(), "design_end_xy_m": xy[-1].tolist(),
        "fixed_start_xy_m": FIXED_START_XY_M, "tcp_height_m": z,
        "p0_B_m": P0_B.tolist(), "px_B_m": Px_B.tolist(), "py_B_m": Py_B.tolist(),
        "R_BM": frame.tolist(), "fiber_angle_deg": FIBER_ANGLE_DEG,
        "straight_length_m": STRAIGHT_LENGTH_M,
        "vat_edge_angle_deg": VAT_EDGE_ANGLE_DEG, "vat_middle_angle_deg": VAT_MIDDLE_ANGLE_DEG,
        "progression_direction": PROGRESSION_DIRECTION, "original_mold_length_m": ORIGINAL_MOLD_LENGTH,
        "vat_length_mode": VAT_LENGTH_MODE, "vat_design_progression_length_m": ORIGINAL_MOLD_LENGTH if PATH_TYPE.upper() == "VAT" else None,
        "smooth_eps": SMOOTH_EPS, "area_increase": AREA_INCREASE,
        "include_start_extension": INCLUDE_START_EXTENSION, "vat_design_end_extension_m": VAT_DESIGN_END_EXTENSION_M,
        "custom_design_file": Path(DESIGNED_PATH_FILE).name,
        "n_design_vertices": len(xy), "n_reference_output": len(sample_s),
        "output_span": OUTPUT_SPAN, "dt_s": DT, "seed_rotvec_rad": seed_rotvec.tolist(),
        "seed_heading_from_plus_X_rad": seed_heading, "local_tcp_z_sign": LOCAL_TCP_Z_SIGN,
        "error_sign": "right normal [Ty,-Tx] in increasing design direction",
    }
    # Bind metadata to the actual exported reference, preventing stale pair reuse.
    digest = hashlib.sha256((out/"Regularized_Reference_Path.json").read_bytes()).hexdigest()
    metadata.update(reference_sha256=digest, mold_bounds_m=geometry["bounds_m"], mold_geometry_file="Mold_Geometry.json")
    geometry["reference_sha256"] = digest
    (out/"Mold_Geometry.json").write_text(json.dumps(geometry,indent=4,allow_nan=False),encoding="utf-8")
    print(f"Selected region: {geometry['length_x_m']*1000:.3f} x {geometry['length_y_m']*1000:.3f} mm; area {geometry['area_m2']*1e6:.3f} mm^2")
    with open(out/"Regularization_Settings.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, allow_nan=False)
    pd.DataFrame({"x_M": xy[:,0], "y_M": xy[:,1], "z_M": z,
                  "distance_along_designed_mm": s*1000}).to_csv(out/"Designed_Centerline.csv", index=False)
    print("\nIN-PLANE ERROR STATISTICS\n", stats.to_string(index=False))
    print(f"\nResults saved to: {out.resolve()}")
    print("Offline geometric output only. Verify TCP, bounds, IK, collision, speed and force before use.")
    save_plots(out, human[:, :2], xy, matched, table)
    return table, stats, regularized


if __name__ == "__main__":
    main()
