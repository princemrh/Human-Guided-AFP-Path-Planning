"""Human-Guided Reference Path Regularization.

Reconstruct the prescribed fiber-path geometry on the physical mold using
the initial demonstrated TCP position and orientation as reference values.
The reconstructed path follows the prescribed local fiber directions rather
than the geometric fluctuations introduced during manual guidance.

This implementation generates a reference trajectory in the mold coordinate
system from a prescribed fiber-angle distribution. A constant fiber angle
represents a straight path; a spatially varying angle represents a curved
path. The surface-normal position is held at the initial demonstrated value,
and the TCP orientation is adjusted relative to the initial demonstrated
orientation according to the prescribed fiber-angle variation.

The recorded path is compared with the reconstructed path using nearest
sampled in-plane points. These matches are used for deviation analysis only,
not for point-by-point projection or generation of the regularized path.
The generated TCP poses are transformed to the robot base frame and exported
with the comparison data and diagnostic plots.
"""

import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree


# ============================================================
# USER INPUTS
# ============================================================

# 1. INPUT HUMAN-GUIDED JSON FILE
# ============================================================

# Specify the path to the recorded human-guided reference data.
HUMAN_GUIDED_FILE = Path(__file__).resolve().parent / "data" / "human_guided_reference_path.json"

# 2. OUTPUT FOLDER
# ============================================================

OUTPUT_FOLDER_NAME = "Regularized_Reference_Path"

# 3. HUMAN-GUIDED DATA RANGE
# ============================================================

# Select the portion of the recorded data corresponding
# to the reference path. The end index is exclusive.
HG_START_INDEX = 47
HG_END_INDEX = 131

# 4. MEASURED MOLD POINTS IN ROBOT BASE
# ============================================================

P0_B = np.array([
    -0.34323,
    -0.28510,
     0.02325
])

Px_B = np.array([
    -0.34324,
    -0.56537,
     0.02713
])

Py_B = np.array([
    -0.04431,
    -0.28509,
     0.02402
])


# 5. PATH PROGRESSION DIRECTION ON THE MOLD
# ============================================================

PROGRESSION_DIRECTION = "+Y"

# 6. PROJECTED PATH LENGTH
# ============================================================

# Original VAT region stays fixed in physical mold coordinates.
ORIGINAL_MOLD_LENGTH = 0.240  # [m] along PROGRESSION_DIRECTION
ORIGINAL_MOLD_WIDTH = 0.180   # [m] transverse to progression
AREA_INCREASE = 0.12          # 12% area increase, same aspect ratio
SCALE_FACTOR = np.sqrt(1.0 + AREA_INCREASE)
PATH_AXIS_LENGTH = ORIGINAL_MOLD_LENGTH * SCALE_FACTOR
ENLARGED_MOLD_WIDTH = ORIGINAL_MOLD_WIDTH * SCALE_FACTOR
EXTRA_HALF_LENGTH = (PATH_AXIS_LENGTH - ORIGINAL_MOLD_LENGTH) / 2.0
EXTRA_HALF_WIDTH = (ENLARGED_MOLD_WIDTH - ORIGINAL_MOLD_WIDTH) / 2.0

# First selected human-guided point remains the path intersection with
# the ORIGINAL start boundary, NOT the new enlarged start boundary.
# Locate the rectangle transverse center relative to that point.
# Default: original path start is centered across the 180-mm width.
# Set this offset if you know a different measured mold-center position.
MOLD_CENTER_TRANSVERSE_OFFSET = 0.000  # [m], positive local transverse axis

# Independent translations of BOTH mold boundaries, in mold coordinates.
# With +Y progression, positive X shifts the boundaries right on an X_M/Y_M plot.
# These shifts do NOT move the generated VAT paths or robot TCP poses.
MOLD_SHIFT_X_M = 0.000  # [m] +10 mm toward +X_M
MOLD_SHIFT_Y_M = 0.000  # [m] no shift in Y_M

if AREA_INCREASE < 0 or ORIGINAL_MOLD_LENGTH <= 0 or ORIGINAL_MOLD_WIDTH <= 0:
    raise ValueError("Mold dimensions must be positive and area increase nonnegative.")

# 7. VAT ANGLE
# ============================================================

THETA_START_END_DEG = -10.0
THETA_MIDDLE_DEG = -30.0

# 8. SMOOTHING
# ============================================================

SMOOTH_EPS = 0.05

# 9. NUMBER OF OUTPUT POINTS
# ============================================================

N_REFERENCE = 170


# ============================================================
# 10. ROBOT TIME INTERVAL
# ============================================================

DT = 0.015      # [s]


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

INPUT_PATH = Path(HUMAN_GUIDED_FILE)

OUTPUT_DIRECTORY = (
    INPUT_PATH.parent
    /
    OUTPUT_FOLDER_NAME
)

OUTPUT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# ============================================================
# BUILD MEASURED MOLD FRAME
# ============================================================
# ============================================================


# ============================================================
# +X_M
# ============================================================

X_M_B = (
    Px_B
    -
    P0_B
)

X_M_B = (
    X_M_B
    /
    np.linalg.norm(X_M_B)
)


# ============================================================
# APPROXIMATE +Y_M
# ============================================================

Y_TEMP_B = (
    Py_B
    -
    P0_B
)


# ============================================================
# +Z_M
# ============================================================

Z_M_B = np.cross(
    X_M_B,
    Y_TEMP_B
)

Z_M_B = (
    Z_M_B
    /
    np.linalg.norm(Z_M_B)
)


# ============================================================
# EXACT +Y_M
# ============================================================

Y_M_B = np.cross(
    Z_M_B,
    X_M_B
)

Y_M_B = (
    Y_M_B
    /
    np.linalg.norm(Y_M_B)
)


# ============================================================
# MOLD ROTATION MATRIX RELATIVE TO ROBOT BASE
# ============================================================

R_BM = np.column_stack([
    X_M_B,
    Y_M_B,
    Z_M_B
])


print()
print("====================================================")
print("MEASURED MOLD FRAME")
print("====================================================")

print("\nX_M expressed in base:")
print(X_M_B)

print("\nY_M expressed in base:")
print(Y_M_B)

print("\nZ_M expressed in base:")
print(Z_M_B)

print("\nR_BM:")
print(R_BM)

print(
    "\ndet(R_BM) =",
    np.linalg.det(R_BM)
)


# ============================================================
# ============================================================
# COORDINATE TRANSFORMATIONS
# ============================================================
# ============================================================


def mold_to_base(P_M):

    P_M = np.asarray(
        P_M,
        dtype=float
    )

    return (
        P_M
        @
        R_BM.T
        +
        P0_B
    )


def base_to_mold(P_B):

    P_B = np.asarray(
        P_B,
        dtype=float
    )

    return (
        P_B
        -
        P0_B
    ) @ R_BM


# ============================================================
# ============================================================
# PATH PROGRESSION ANGLE
# ============================================================
# ============================================================


def progression_angle(direction):

    direction = (
        direction
        .strip()
        .upper()
    )

    if direction == "+X":

        return np.deg2rad(0.0)

    elif direction == "+Y":

        return np.deg2rad(90.0)

    elif direction == "-X":

        return np.deg2rad(180.0)

    elif direction == "-Y":

        return np.deg2rad(-90.0)

    else:

        raise ValueError(
            "PROGRESSION_DIRECTION must be "
            "'+X', '-X', '+Y', or '-Y'."
        )


PHI_PATH = progression_angle(
    PROGRESSION_DIRECTION
)


# ============================================================
# ============================================================
# LOAD HUMAN-GUIDED JSON
# ============================================================
# ============================================================


def load_human_guided_json(file_path):

    with open(
        file_path,
        "r"
    ) as f:

        data = json.load(f)


    # --------------------------------------------------------
    # Support wrapped JSON
    # --------------------------------------------------------

    if isinstance(data, dict):

        for key in [
            "data",
            "poses",
            "trajectory",
            "records",
            "path",
            "points"
        ]:

            if key in data:

                data = data[key]

                break


    if not isinstance(data, list):

        raise ValueError(
            "JSON must contain a list of pose records."
        )


    df = pd.DataFrame(data)


    df.columns = [
        str(column)
        .strip()
        .lower()

        for column in df.columns
    ]


    required = [
        "time",
        "x",
        "y",
        "z",
        "rx",
        "ry",
        "rz"
    ]


    missing = [
        column

        for column in required

        if column not in df.columns
    ]


    if missing:

        raise ValueError(
            f"Missing columns in JSON: {missing}"
        )


    return (
        df[required]
        .dropna()
        .reset_index(drop=True)
    )


# ============================================================
# LOAD INPUT
# ============================================================

df_raw = load_human_guided_json(
    HUMAN_GUIDED_FILE
)


df_hg = (
    df_raw
    .iloc[
        HG_START_INDEX:
        HG_END_INDEX
    ]
    .copy()
    .reset_index(drop=True)
)


if len(df_hg) < 2:

    raise ValueError(
        "Need at least two selected human-guided points."
    )


print()
print("====================================================")
print("INPUT HUMAN-GUIDED DATA")
print("====================================================")

print(
    f"Total input points : {len(df_raw)}"
)

print(
    f"Selected points    : {len(df_hg)}"
)


# ============================================================
# HUMAN-GUIDED POSITION IN BASE
# ============================================================

P_HG_B = (
    df_hg[
        [
            "x",
            "y",
            "z"
        ]
    ]
    .to_numpy(dtype=float)
)


# ============================================================
# HUMAN-GUIDED POSITION IN MOLD
# ============================================================

P_HG_M = base_to_mold(
    P_HG_B
)


# ============================================================
# ============================================================
# INITIAL HUMAN-GUIDED ORIENTATION
# ============================================================
# ============================================================
#
# IMPORTANT:
#
# The FIRST selected point from the uploaded JSON is used
# automatically as the initial/reference TCP orientation.
#
# ============================================================

INITIAL_ROTVEC_B = (
    df_hg.loc[
        0,
        [
            "rx",
            "ry",
            "rz"
        ]
    ]
    .to_numpy(dtype=float)
)


INITIAL_RX = INITIAL_ROTVEC_B[0]
INITIAL_RY = INITIAL_ROTVEC_B[1]
INITIAL_RZ = INITIAL_ROTVEC_B[2]


print()
print("====================================================")
print("INITIAL HUMAN-GUIDED UR ORIENTATION")
print("====================================================")

print(
    f"rx0 = {INITIAL_RX:.12f} rad"
)

print(
    f"ry0 = {INITIAL_RY:.12f} rad"
)

print(
    f"rz0 = {INITIAL_RZ:.12f} rad"
)


# ============================================================
# INITIAL TCP ROTATION MATRIX RELATIVE TO BASE
# ============================================================
#
# UR rotation vector:
#
# [rx0, ry0, rz0]
#
#             |
#             v
#
#        R_BC_INITIAL
#
# ============================================================

R_BC_INITIAL = (
    Rotation
    .from_rotvec(
        INITIAL_ROTVEC_B
    )
    .as_matrix()
)


print()
print("====================================================")
print("INITIAL TCP ROTATION MATRIX R_BC_INITIAL")
print("====================================================")

print(R_BC_INITIAL)


# ============================================================
# INITIAL TCP AXES IN BASE
# ============================================================

INITIAL_X_TCP_B = R_BC_INITIAL[:, 0]

INITIAL_Y_TCP_B = R_BC_INITIAL[:, 1]

INITIAL_Z_TCP_B = R_BC_INITIAL[:, 2]


# ============================================================
# INITIAL TCP AXES IN MOLD
# ============================================================

INITIAL_X_TCP_M = (
    R_BM.T
    @
    INITIAL_X_TCP_B
)

INITIAL_Y_TCP_M = (
    R_BM.T
    @
    INITIAL_Y_TCP_B
)

INITIAL_Z_TCP_M = (
    R_BM.T
    @
    INITIAL_Z_TCP_B
)


print()
print("====================================================")
print("INITIAL TCP AXES IN MOLD FRAME")
print("====================================================")

print("\n+X_TCP:")
print(INITIAL_X_TCP_M)

print("\n+Y_TCP:")
print(INITIAL_Y_TCP_M)

print("\n+Z_TCP:")
print(INITIAL_Z_TCP_M)

print("\n-X_TCP:")
print(-INITIAL_X_TCP_M)


# ============================================================
# ============================================================
# DEMONSTRATED REFERENCE POSITION FOR PATH REGULARIZATION
# ============================================================
# ============================================================

PATH_START_M = (
    P_HG_M[0]
    .copy()
)


# ============================================================
# ============================================================
# RECONSTRUCT PRESCRIBED FIBER-PATH GEOMETRY
# ============================================================
# ============================================================


def generate_analytical_path():

    # --------------------------------------------------------
    # Progression coordinate
    # --------------------------------------------------------

    q = np.linspace(
        0.0,
        PATH_AXIS_LENGTH,
        N_REFERENCE
    )


    # --------------------------------------------------------
    # Normalized coordinate
    #
    # start  = -1
    # middle =  0
    # end    = +1
    # --------------------------------------------------------

    # Insert original boundary crossings and center exactly in the
    # existing sample count so exported poses contain 10, 30, 10 degrees.
    if N_REFERENCE < 5:
        raise ValueError("N_REFERENCE must be at least 5.")
    for landmark in (EXTRA_HALF_LENGTH, PATH_AXIS_LENGTH / 2.0,
                     PATH_AXIS_LENGTH - EXTRA_HALF_LENGTH):
        nearest = 1 + np.argmin(np.abs(q[1:-1] - landmark))
        q[nearest] = landmark
    q = np.sort(q)
    if np.any(np.diff(q) <= 0):
        raise ValueError("Increase N_REFERENCE to resolve the mold landmarks.")

    q_original = q - EXTRA_HALF_LENGTH
    q_vat = np.clip(q_original, 0.0, ORIGINAL_MOLD_LENGTH)
    eta = 2.0 * q_vat / ORIGINAL_MOLD_LENGTH - 1.0

    # --------------------------------------------------------
    # Smooth absolute function
    # --------------------------------------------------------

    smooth_abs = (
        np.sqrt(
            eta**2
            +
            SMOOTH_EPS**2
        )
        -
        SMOOTH_EPS
    )


    smooth_abs /= (
        np.sqrt(
            1.0
            +
            SMOOTH_EPS**2
        )
        -
        SMOOTH_EPS
    )


    # --------------------------------------------------------
    # VAT angle:
    #
    # 10 -> 30 -> 10 deg
    # --------------------------------------------------------

    theta_start = np.deg2rad(
        THETA_START_END_DEG
    )


    theta_middle = np.deg2rad(
        THETA_MIDDLE_DEG
    )


    theta_local = (
        theta_middle
        -
        (
            theta_middle
            -
            theta_start
        )
        *
        smooth_abs
    )


    # --------------------------------------------------------
    # Analytical slope
    # --------------------------------------------------------

    slope = np.tan(
        theta_local
    )


    # --------------------------------------------------------
    # Integrate transverse displacement
    # --------------------------------------------------------

    transverse = cumulative_trapezoid(
        slope,
        q,
        initial=0.0
    )


    # Preserve the ORIGINAL human-guided boundary point after extending.
    # Extra start segment is straight at the boundary angle.
    transverse -= EXTRA_HALF_LENGTH * np.tan(theta_start)
    q_position = q - EXTRA_HALF_LENGTH

    # --------------------------------------------------------
    # Local path
    # --------------------------------------------------------

    P_LOCAL = np.column_stack([
        q_position,
        transverse
    ])


    # --------------------------------------------------------
    # Rotate path according to progression direction
    # --------------------------------------------------------

    R_PATH = np.array([
        [
            np.cos(PHI_PATH),
            -np.sin(PHI_PATH)
        ],
        [
            np.sin(PHI_PATH),
             np.cos(PHI_PATH)
        ]
    ])


    P_XY = (
        P_LOCAL
        @
        R_PATH.T
    )


    # --------------------------------------------------------
    # Move to first human-guided point
    # --------------------------------------------------------

    P_XY[:, 0] += PATH_START_M[0]

    P_XY[:, 1] += PATH_START_M[1]


    # --------------------------------------------------------
    # Complete XYZ path
    # --------------------------------------------------------

    P_M = np.column_stack([
        P_XY[:, 0],
        P_XY[:, 1],
        np.full(
            N_REFERENCE,
            PATH_START_M[2]
        )
    ])


    return (
        P_M,
        q,
        theta_local
    )


(
    P_ANALYTICAL_M,
    Q,
    THETA_LOCAL_RAD

) = generate_analytical_path()


THETA_LOCAL_DEG = np.rad2deg(
    THETA_LOCAL_RAD
)


# Both rectangles share the original physical center. These are design
# boundaries; transverse placement is controlled by the offset above.
PROGRESSION_UNIT_M = np.array([np.cos(PHI_PATH), np.sin(PHI_PATH), 0.0])
TRANSVERSE_UNIT_M = np.array([-np.sin(PHI_PATH), np.cos(PHI_PATH), 0.0])
MOLD_CENTER_M = (PATH_START_M + 0.5 * ORIGINAL_MOLD_LENGTH * PROGRESSION_UNIT_M
                 + MOLD_CENTER_TRANSVERSE_OFFSET * TRANSVERSE_UNIT_M
                 + np.array([MOLD_SHIFT_X_M, MOLD_SHIFT_Y_M, 0.0]))


def mold_boundary(length, width):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    return (MOLD_CENTER_M + corners[:, 0, None] * length / 2 * PROGRESSION_UNIT_M
            + corners[:, 1, None] * width / 2 * TRANSVERSE_UNIT_M)


ORIGINAL_BOUNDARY_M = mold_boundary(ORIGINAL_MOLD_LENGTH, ORIGINAL_MOLD_WIDTH)
ENLARGED_BOUNDARY_M = mold_boundary(PATH_AXIS_LENGTH, ENLARGED_MOLD_WIDTH)
print(f"Original mold: {ORIGINAL_MOLD_LENGTH*1000:.3f} x {ORIGINAL_MOLD_WIDTH*1000:.3f} mm")
print(f"Enlarged mold: {PATH_AXIS_LENGTH*1000:.3f} x {ENLARGED_MOLD_WIDTH*1000:.3f} mm")
print(f"Area increase: {AREA_INCREASE*100:.6f}%")

with open(OUTPUT_DIRECTORY / "mold_boundaries_and_VAT_definition.json", "w") as f:
    json.dump({
        "area_increase_fraction": AREA_INCREASE,
        "original_length_m": ORIGINAL_MOLD_LENGTH,
        "original_width_m": ORIGINAL_MOLD_WIDTH,
        "enlarged_length_m": PATH_AXIS_LENGTH,
        "enlarged_width_m": ENLARGED_MOLD_WIDTH,
        "original_boundary_mold_m": ORIGINAL_BOUNDARY_M.tolist(),
        "enlarged_boundary_mold_m": ENLARGED_BOUNDARY_M.tolist(),
        "original_boundary_base_m": mold_to_base(ORIGINAL_BOUNDARY_M).tolist(),
        "enlarged_boundary_base_m": mold_to_base(ENLARGED_BOUNDARY_M).tolist(),
        "outside_original_angle_deg": THETA_START_END_DEG,
        "original_path_start_mold_m": PATH_START_M.tolist(),
        "progression_direction": PROGRESSION_DIRECTION,
        "center_transverse_offset_m": MOLD_CENTER_TRANSVERSE_OFFSET,
        "mold_shift_x_m": MOLD_SHIFT_X_M,
        "mold_shift_y_m": MOLD_SHIFT_Y_M
    }, f, indent=4)


# ============================================================
# ============================================================
# CALCULATE REGULARIZED REFERENCE PATH TANGENT
# ============================================================
# ============================================================

DX = np.gradient(
    P_ANALYTICAL_M[:, 0],
    Q
)

DY = np.gradient(
    P_ANALYTICAL_M[:, 1],
    Q
)

DZ = np.gradient(
    P_ANALYTICAL_M[:, 2],
    Q
)


TANGENT_M = np.column_stack([
    DX,
    DY,
    DZ
])


TANGENT_M /= np.linalg.norm(
    TANGENT_M,
    axis=1
)[:, None]


# ============================================================
# FIBER TANGENT ANGLE
# ============================================================

FIBER_TANGENT_ANGLE_DEG = np.rad2deg(
    np.unwrap(
        np.arctan2(
            TANGENT_M[:, 1],
            TANGENT_M[:, 0]
        )
    )
)


# ============================================================
# ============================================================
# LOCAL -Z_TCP ORIENTATION TRANSFORMATION
# ============================================================
# ============================================================
#
# EXPERIMENTALLY VERIFIED:
#
# Rotation about local -Z_TCP produces the correct
# roller steering.
#
#
# Initial VAT condition:
#
#       theta_0 = 10 deg
#
# Initial human-guided orientation:
#
#       R_BC_INITIAL
#
#
# For every analytical point:
#
#       a_i = theta_i - theta_0
#
#
# Therefore:
#
#       10 -> 30 -> 10 deg
#
# becomes:
#
#        0 -> 20 -> 0 deg
#
#
# Local -Z_TCP rotation:
#
#
#              [ cos(a)   sin(a)   0 ]
# Rz(-a) =     [-sin(a)   cos(a)   0 ]
#              [   0        0      1 ]
#
#
# Final Base-frame TCP orientation:
#
#       R_BC(i) = R_BC_INITIAL @ Rz(-a_i)
#
#
# Then:
#
#       R_BC(i)
#
#          |
#          v
#
#       [rx_i, ry_i, rz_i]
#
# ============================================================


# ============================================================
# ANGLE CHANGE RELATIVE TO INITIAL 10-DEG CONDITION
# ============================================================

DELTA_THETA_DEG = (
    THETA_LOCAL_DEG
    -
    THETA_START_END_DEG
)


DELTA_THETA_RAD = np.deg2rad(
    DELTA_THETA_DEG
)


# ============================================================
# STORAGE
# ============================================================

R_BC_EXEC = np.zeros(
    (
        N_REFERENCE,
        3,
        3
    )
)


ROTVEC_EXEC = np.zeros(
    (
        N_REFERENCE,
        3
    )
)


# ============================================================
# APPLY LOCAL -Z_TCP ROTATION AT EVERY POINT
# ============================================================

for i in range(N_REFERENCE):

    # --------------------------------------------------------
    # Local steering angle
    # --------------------------------------------------------

    a = DELTA_THETA_RAD[i]


    # --------------------------------------------------------
    # Rotation about LOCAL -Z_TCP
    #
    # Rz(-a)
    # --------------------------------------------------------

    R_Z_TCP_MINUS = np.array([
        [
             np.cos(a),
             np.sin(a),
             0.0
        ],
        [
            -np.sin(a),
             np.cos(a),
             0.0
        ],
        [
             0.0,
             0.0,
             1.0
        ]
    ])


    # --------------------------------------------------------
    # Apply LOCAL TCP rotation
    #
    # IMPORTANT:
    #
    # RIGHT multiplication:
    #
    # R_BC_NEW = R_BC_INITIAL @ Rz(-a)
    #
    # --------------------------------------------------------

    R_BC_NEW = (
        R_BC_INITIAL
        @
        R_Z_TCP_MINUS
    )


    # --------------------------------------------------------
    # Save rotation matrix
    # --------------------------------------------------------

    R_BC_EXEC[i] = (
        R_BC_NEW
    )


    # --------------------------------------------------------
    # Convert Base-frame rotation matrix back to
    # UR rotation vector
    #
    # [rx_i, ry_i, rz_i]
    # --------------------------------------------------------

    ROTVEC_EXEC[i] = (
        Rotation
        .from_matrix(
            R_BC_NEW
        )
        .as_rotvec()
    )


# ============================================================
# FINAL UR ROTATION VECTOR COMPONENTS
# ============================================================

RX_EXEC = (
    ROTVEC_EXEC[:, 0]
)

RY_EXEC = (
    ROTVEC_EXEC[:, 1]
)

RZ_EXEC = (
    ROTVEC_EXEC[:, 2]
)


# ============================================================
# CHECK START AND END
# ============================================================

print()
print("====================================================")
print("LOCAL -Z_TCP TRANSFORMATION")
print("====================================================")

print("\nInitial human-guided rotation vector:")

print(INITIAL_ROTVEC_B)


print("\nGenerated START rotation vector:")

print(
    ROTVEC_EXEC[0]
)


print("\nGenerated MIDDLE rotation vector:")

print(
    ROTVEC_EXEC[
        N_REFERENCE // 2
    ]
)


print("\nGenerated END rotation vector:")

print(
    ROTVEC_EXEC[-1]
)


print()
print(
    "Start orientation difference =",
    np.linalg.norm(
        ROTVEC_EXEC[0]
        -
        INITIAL_ROTVEC_B
    )
)


print(
    "End orientation difference   =",
    np.linalg.norm(
        ROTVEC_EXEC[-1]
        -
        INITIAL_ROTVEC_B
    )
)


# ============================================================
# ============================================================
# ACTUAL TCP AXES IN ROBOT BASE
# ============================================================
# ============================================================

X_TCP_B = (
    R_BC_EXEC[:, :, 0]
)

Y_TCP_B = (
    R_BC_EXEC[:, :, 1]
)

Z_TCP_B = (
    R_BC_EXEC[:, :, 2]
)


# ============================================================
# ============================================================
# TCP AXES IN MOLD FRAME
# ============================================================
# ============================================================

X_TCP_M = (
    X_TCP_B
    @
    R_BM
)

Y_TCP_M = (
    Y_TCP_B
    @
    R_BM
)

Z_TCP_M = (
    Z_TCP_B
    @
    R_BM
)


# ============================================================
# ============================================================
# CHECK +X_TCP AND -X_TCP AGAINST PATH TANGENT
# ============================================================
# ============================================================

PLUS_X_DOT = np.sum(
    X_TCP_M
    *
    TANGENT_M,
    axis=1
)


MINUS_X_DOT = np.sum(
    (-X_TCP_M)
    *
    TANGENT_M,
    axis=1
)


PLUS_X_DOT = np.clip(
    PLUS_X_DOT,
    -1.0,
    1.0
)


MINUS_X_DOT = np.clip(
    MINUS_X_DOT,
    -1.0,
    1.0
)


PLUS_X_TANGENT_ANGLE_DEG = np.rad2deg(
    np.arccos(
        PLUS_X_DOT
    )
)


MINUS_X_TANGENT_ANGLE_DEG = np.rad2deg(
    np.arccos(
        MINUS_X_DOT
    )
)


# ============================================================
# ============================================================
# Y_TCP VS PATH
# ============================================================
# ============================================================

Y_TANGENT_DOT = np.sum(
    Y_TCP_M
    *
    TANGENT_M,
    axis=1
)


Y_TANGENT_DOT = np.clip(
    Y_TANGENT_DOT,
    -1.0,
    1.0
)


Y_TANGENT_ANGLE_DEG = np.rad2deg(
    np.arccos(
        Y_TANGENT_DOT
    )
)


Y_PERP_ERROR_DEG = np.abs(
    Y_TANGENT_ANGLE_DEG
    -
    90.0
)


# ============================================================
# ============================================================
# Z_TCP VS MOLD NORMAL
# ============================================================
# ============================================================

MOLD_NORMAL_M = np.array([
    0.0,
    0.0,
    1.0
])


Z_NORMAL_DOT = (
    Z_TCP_M
    @
    MOLD_NORMAL_M
)


Z_NORMAL_ALIGNMENT_ERROR_DEG = np.rad2deg(
    np.arccos(
        np.clip(
            np.abs(
                Z_NORMAL_DOT
            ),
            -1.0,
            1.0
        )
    )
)


# ============================================================
# ============================================================
# RELATIVE ROTATION FROM INITIAL TCP
# ============================================================
# ============================================================
#
# Since our commanded rotation is local:
#
#     R_NEW = R_INITIAL @ Rz(-a)
#
# the relative local rotation can be recovered from:
#
#     R_REL_LOCAL = R_INITIAL.T @ R_NEW
#
# This should equal Rz(-a).
#
# ============================================================

RELATIVE_ROTATION_ANGLE_DEG = np.zeros(
    N_REFERENCE
)


RELATIVE_ROTATION_AXIS_TCP = np.zeros(
    (
        N_REFERENCE,
        3
    )
)


for i in range(N_REFERENCE):

    R_REL_LOCAL = (
        R_BC_INITIAL.T
        @
        R_BC_EXEC[i]
    )


    relative_rotvec = (
        Rotation
        .from_matrix(
            R_REL_LOCAL
        )
        .as_rotvec()
    )


    relative_angle = np.linalg.norm(
        relative_rotvec
    )


    RELATIVE_ROTATION_ANGLE_DEG[i] = (
        np.rad2deg(
            relative_angle
        )
    )


    if relative_angle > 1e-12:

        RELATIVE_ROTATION_AXIS_TCP[i] = (
            relative_rotvec
            /
            relative_angle
        )

    else:

        RELATIVE_ROTATION_AXIS_TCP[i] = np.array([
            0.0,
            0.0,
            -1.0
        ])


# ============================================================
# ============================================================
# REGULARIZED REFERENCE PATH -> ROBOT BASE
# ============================================================
# ============================================================

P_ANALYTICAL_B = mold_to_base(
    P_ANALYTICAL_M
)


# ============================================================
# ============================================================
# RECORDED VS REGULARIZED REFERENCE PATH: DEVIATION ANALYSIS
# ============================================================
# ============================================================

TREE_ANALYTICAL = cKDTree(
    P_ANALYTICAL_M[:, :2]
)


DISTANCE, NEAREST_INDEX = (
    TREE_ANALYTICAL.query(
        P_HG_M[:, :2]
    )
)


MATCHED_ANALYTICAL_M = (
    P_ANALYTICAL_M[
        NEAREST_INDEX
    ]
)


ERROR_VECTOR_M = (
    P_HG_M
    -
    MATCHED_ANALYTICAL_M
)


ERROR_XY_MM = (
    np.linalg.norm(
        ERROR_VECTOR_M[:, :2],
        axis=1
    )
    *
    1000.0
)


MEAN_ERROR_MM = np.mean(
    ERROR_XY_MM
)


RMSE_ERROR_MM = np.sqrt(
    np.mean(
        ERROR_XY_MM**2
    )
)


MAX_ERROR_MM = np.max(
    ERROR_XY_MM
)


# ============================================================
# ============================================================
# TIME
# ============================================================
# ============================================================

TIME_EXEC = (
    np.arange(
        N_REFERENCE
    )
    *
    DT
)


# ============================================================
# ============================================================
# FINAL ROBOT DATA
# ============================================================
# ============================================================

df_robot = pd.DataFrame({

    "point":
        np.arange(
            N_REFERENCE
        ),

    "time":
        TIME_EXEC,


    # --------------------------------------------------------
    # ROBOT BASE POSITION
    # --------------------------------------------------------

    "x":
        P_ANALYTICAL_B[:, 0],

    "y":
        P_ANALYTICAL_B[:, 1],

    "z":
        P_ANALYTICAL_B[:, 2],


    # --------------------------------------------------------
    # MOLD POSITION
    # --------------------------------------------------------

    "x_M":
        P_ANALYTICAL_M[:, 0],

    "y_M":
        P_ANALYTICAL_M[:, 1],

    "z_M":
        P_ANALYTICAL_M[:, 2],


    # --------------------------------------------------------
    # VAT ANGLE
    # --------------------------------------------------------

    "q_from_enlarged_start_m": Q,
    "q_from_original_start_m": Q - EXTRA_HALF_LENGTH,
    "inside_original_progression_region":
        (Q >= EXTRA_HALF_LENGTH) & (Q <= PATH_AXIS_LENGTH - EXTRA_HALF_LENGTH),
    "vat_angle_deg":
        THETA_LOCAL_DEG,

    "local_minus_Z_TCP_rotation_deg":
        DELTA_THETA_DEG,


    # --------------------------------------------------------
    # PATH TANGENT
    # --------------------------------------------------------

    "fiber_tangent_angle_M_deg":
        FIBER_TANGENT_ANGLE_DEG,

    "tangent_x_M":
        TANGENT_M[:, 0],

    "tangent_y_M":
        TANGENT_M[:, 1],

    "tangent_z_M":
        TANGENT_M[:, 2],


    # --------------------------------------------------------
    # FINAL UR ROTATION VECTOR
    # --------------------------------------------------------

    "rx":
        RX_EXEC,

    "ry":
        RY_EXEC,

    "rz":
        RZ_EXEC,


    # --------------------------------------------------------
    # TCP +X IN MOLD FRAME
    # --------------------------------------------------------

    "X_TCP_x_M":
        X_TCP_M[:, 0],

    "X_TCP_y_M":
        X_TCP_M[:, 1],

    "X_TCP_z_M":
        X_TCP_M[:, 2],


    # --------------------------------------------------------
    # TCP +Y IN MOLD FRAME
    # --------------------------------------------------------

    "Y_TCP_x_M":
        Y_TCP_M[:, 0],

    "Y_TCP_y_M":
        Y_TCP_M[:, 1],

    "Y_TCP_z_M":
        Y_TCP_M[:, 2],


    # --------------------------------------------------------
    # TCP +Z IN MOLD FRAME
    # --------------------------------------------------------

    "Z_TCP_x_M":
        Z_TCP_M[:, 0],

    "Z_TCP_y_M":
        Z_TCP_M[:, 1],

    "Z_TCP_z_M":
        Z_TCP_M[:, 2],


    # --------------------------------------------------------
    # ORIENTATION DIAGNOSTICS
    # --------------------------------------------------------

    "plus_X_to_tangent_angle_deg":
        PLUS_X_TANGENT_ANGLE_DEG,

    "minus_X_to_tangent_angle_deg":
        MINUS_X_TANGENT_ANGLE_DEG,

    "Y_to_tangent_angle_deg":
        Y_TANGENT_ANGLE_DEG,

    "Y_perpendicular_error_deg":
        Y_PERP_ERROR_DEG,

    "Z_normal_alignment_error_deg":
        Z_NORMAL_ALIGNMENT_ERROR_DEG,


    # --------------------------------------------------------
    # LOCAL RELATIVE ROTATION
    # --------------------------------------------------------

    "relative_rotation_angle_deg":
        RELATIVE_ROTATION_ANGLE_DEG,

    "relative_axis_x_TCP":
        RELATIVE_ROTATION_AXIS_TCP[:, 0],

    "relative_axis_y_TCP":
        RELATIVE_ROTATION_AXIS_TCP[:, 1],

    "relative_axis_z_TCP":
        RELATIVE_ROTATION_AXIS_TCP[:, 2]

})


# ============================================================
# ============================================================
# HUMAN-GUIDED COMPARISON TABLE
# ============================================================
# ============================================================

df_comparison = pd.DataFrame({

    "human_point":
        np.arange(
            len(P_HG_M)
        ),

    "human_time":
        df_hg[
            "time"
        ].to_numpy(),

    "human_x_B":
        P_HG_B[:, 0],

    "human_y_B":
        P_HG_B[:, 1],

    "human_z_B":
        P_HG_B[:, 2],

    "human_x_M":
        P_HG_M[:, 0],

    "human_y_M":
        P_HG_M[:, 1],

    "human_z_M":
        P_HG_M[:, 2],

    "human_rx":
        df_hg[
            "rx"
        ].to_numpy(),

    "human_ry":
        df_hg[
            "ry"
        ].to_numpy(),

    "human_rz":
        df_hg[
            "rz"
        ].to_numpy(),

    "nearest_analytical_point":
        NEAREST_INDEX,

    "analytical_x_M":
        MATCHED_ANALYTICAL_M[:, 0],

    "analytical_y_M":
        MATCHED_ANALYTICAL_M[:, 1],

    "analytical_z_M":
        MATCHED_ANALYTICAL_M[:, 2],

    "xy_error_mm":
        ERROR_XY_MM

})


# ============================================================
# REPRESENTATIVE POINTS
# ============================================================

CHECK_INDICES = sorted(
    set([
        0,
        N_REFERENCE // 4,
        N_REFERENCE // 2,
        3 * N_REFERENCE // 4,
        N_REFERENCE - 1
    ])
)


# ============================================================
# ============================================================
# SUMMARY TABLE
# ============================================================
# ============================================================

df_summary = pd.DataFrame({

    "parameter": [

        "Orientation method",

        "Progression direction",

        "VAT start angle [deg]",

        "VAT middle angle [deg]",

        "VAT end angle [deg]",

        "Maximum local -Z_TCP rotation [deg]",

        "Initial rx [rad]",

        "Initial ry [rad]",

        "Initial rz [rad]",

        "Generated start rx [rad]",

        "Generated start ry [rad]",

        "Generated start rz [rad]",

        "Middle rx [rad]",

        "Middle ry [rad]",

        "Middle rz [rad]",

        "Generated end rx [rad]",

        "Generated end ry [rad]",

        "Generated end rz [rad]",

        "Mean path error [mm]",

        "RMSE path error [mm]",

        "Maximum path error [mm]",

        "Mean +X/tangent angle [deg]",

        "Mean -X/tangent angle [deg]",

        "Mean Y/tangent angle [deg]",

        "Maximum Y perpendicular error [deg]",

        "Maximum Z-normal error [deg]"

    ],

    "value": [

        "R_BC = R_BC_initial @ Rz(-a)",

        PROGRESSION_DIRECTION,

        THETA_START_END_DEG,

        THETA_MIDDLE_DEG,

        THETA_START_END_DEG,

        np.max(
            DELTA_THETA_DEG
        ),

        INITIAL_RX,

        INITIAL_RY,

        INITIAL_RZ,

        RX_EXEC[0],

        RY_EXEC[0],

        RZ_EXEC[0],

        RX_EXEC[
            N_REFERENCE // 2
        ],

        RY_EXEC[
            N_REFERENCE // 2
        ],

        RZ_EXEC[
            N_REFERENCE // 2
        ],

        RX_EXEC[-1],

        RY_EXEC[-1],

        RZ_EXEC[-1],

        MEAN_ERROR_MM,

        RMSE_ERROR_MM,

        MAX_ERROR_MM,

        np.mean(
            PLUS_X_TANGENT_ANGLE_DEG
        ),

        np.mean(
            MINUS_X_TANGENT_ANGLE_DEG
        ),

        np.mean(
            Y_TANGENT_ANGLE_DEG
        ),

        np.max(
            Y_PERP_ERROR_DEG
        ),

        np.max(
            Z_NORMAL_ALIGNMENT_ERROR_DEG
        )

    ]

})


# ============================================================
# ============================================================
# SAVE EXCEL
# ============================================================
# ============================================================

EXCEL_FILE = (
    OUTPUT_DIRECTORY
    /
    "VAT_10_30_10_LOCAL_MINUS_Z_TCP_analysis.xlsx"
)


with pd.ExcelWriter(
    EXCEL_FILE,
    engine="openpyxl"
) as writer:

    df_robot.to_excel(
        writer,
        sheet_name="Robot_Path",
        index=False
    )

    df_comparison.to_excel(
        writer,
        sheet_name="Path_Comparison",
        index=False
    )

    df_summary.to_excel(
        writer,
        sheet_name="Summary",
        index=False
    )


# ============================================================
# ============================================================
# SAVE ROBOT-READY JSON
# ============================================================
# ============================================================

JSON_FILE = (
    OUTPUT_DIRECTORY
    /
    "VAT_10_30_10_LOCAL_MINUS_Z_TCP_robot_path.json"
)


robot_json = (
    df_robot[
        [
            "time",
            "x",
            "y",
            "z",
            "rx",
            "ry",
            "rz"
        ]
    ]
    .to_dict(
        orient="records"
    )
)


with open(
    JSON_FILE,
    "w"
) as f:

    json.dump(
        robot_json,
        f,
        indent=4
    )


# ============================================================
# ============================================================
# PRINT REPRESENTATIVE ORIENTATIONS
# ============================================================
# ============================================================

print()
print("====================================================")
print("VAT -> LOCAL -Z_TCP -> UR ROTATION VECTOR")
print("====================================================")

print(
    df_robot.loc[
        CHECK_INDICES,
        [
            "point",
            "vat_angle_deg",
            "local_minus_Z_TCP_rotation_deg",
            "rx",
            "ry",
            "rz",
            "relative_rotation_angle_deg",
            "relative_axis_x_TCP",
            "relative_axis_y_TCP",
            "relative_axis_z_TCP"
        ]
    ]
    .to_string(
        index=False
    )
)


# ============================================================
# VERIFY LOCAL ROTATION AXIS
# ============================================================

print()
print("====================================================")
print("LOCAL ROTATION AXIS CHECK")
print("====================================================")

middle = (
    N_REFERENCE // 2
)

print(
    "At middle point:"
)

print(
    "VAT angle =",
    THETA_LOCAL_DEG[middle],
    "deg"
)

print(
    "Applied local rotation =",
    DELTA_THETA_DEG[middle],
    "deg"
)

print(
    "Relative local axis =",
    RELATIVE_ROTATION_AXIS_TCP[middle]
)

print(
    "\nExpected approximately:"
)

print(
    "[0, 0, -1]"
)


# ============================================================
# ============================================================
# TCP ROLLING DIRECTION DIAGNOSTIC
# ============================================================
# ============================================================

MEAN_PLUS_X_ERROR = np.mean(
    PLUS_X_TANGENT_ANGLE_DEG
)

MEAN_MINUS_X_ERROR = np.mean(
    MINUS_X_TANGENT_ANGLE_DEG
)


print()
print("====================================================")
print("TCP ROLLING DIRECTION DIAGNOSTIC")
print("====================================================")

print(
    f"Mean angle between +X_TCP and tangent = "
    f"{MEAN_PLUS_X_ERROR:.6f} deg"
)

print(
    f"Mean angle between -X_TCP and tangent = "
    f"{MEAN_MINUS_X_ERROR:.6f} deg"
)


if (
    MEAN_MINUS_X_ERROR
    <
    MEAN_PLUS_X_ERROR
):

    print(
        "\n-X_TCP is closer to the fiber travel direction."
    )

else:

    print(
        "\n+X_TCP is closer to the fiber travel direction."
    )


# ============================================================
# ============================================================
# ROLLER AXLE DIAGNOSTIC
# ============================================================
# ============================================================

print()
print("====================================================")
print("ROLLER AXLE DIAGNOSTIC")
print("====================================================")

print(
    f"Mean Y_TCP / tangent angle = "
    f"{np.mean(Y_TANGENT_ANGLE_DEG):.6f} deg"
)

print(
    f"Maximum deviation from 90 deg = "
    f"{np.max(Y_PERP_ERROR_DEG):.6f} deg"
)


# ============================================================
# ============================================================
# TCP NORMAL DIAGNOSTIC
# ============================================================
# ============================================================

print()
print("====================================================")
print("TCP NORMAL DIAGNOSTIC")
print("====================================================")

print(
    f"Maximum Z_TCP / mold-normal error = "
    f"{np.max(Z_NORMAL_ALIGNMENT_ERROR_DEG):.6f} deg"
)


# ============================================================
# ============================================================
# PATH ERROR
# ============================================================
# ============================================================

print()
print("====================================================")
print("PATH COMPARISON")
print("====================================================")

print(
    f"Mean error    = "
    f"{MEAN_ERROR_MM:.3f} mm"
)

print(
    f"RMSE error    = "
    f"{RMSE_ERROR_MM:.3f} mm"
)

print(
    f"Maximum error = "
    f"{MAX_ERROR_MM:.3f} mm"
)


# ============================================================
# OUTPUT FILES
# ============================================================

print()
print("====================================================")
print("OUTPUT FILES")
print("====================================================")

print(
    f"\nExcel:\n{EXCEL_FILE}"
)

print(
    f"\nJSON:\n{JSON_FILE}"
)


# ============================================================
# ============================================================
# ONLY PLOT:
#
# RECORDED HUMAN-GUIDED PATH
# VS
# REGULARIZED REFERENCE PATH
# ============================================================
# ============================================================

plt.figure(
    figsize=(9, 7)
)


plt.plot(
    P_HG_M[:, 0]
    *
    1000.0,

    P_HG_M[:, 1]
    *
    1000.0,

    linewidth=2.0,

    marker="o",

    markersize=3,

    label="Recorded human-guided path"
)


plt.plot(
    P_ANALYTICAL_M[:, 0]
    *
    1000.0,

    P_ANALYTICAL_M[:, 1]
    *
    1000.0,

    linewidth=3.0,

    label="Regularized reference path"
)


# plt.scatter(
#     P_ANALYTICAL_M[0, 0]
#     *
#     1000.0,
#
#     P_ANALYTICAL_M[0, 1]
#     *
#     1000.0,
#
#     s=100,
#
#     label="Start"
# )


plt.plot(ORIGINAL_BOUNDARY_M[:, 0]*1000, ORIGINAL_BOUNDARY_M[:, 1]*1000,
         color="black", linewidth=2, label="Original mold: 240 x 180 mm")
plt.plot(ENLARGED_BOUNDARY_M[:, 0]*1000, ENLARGED_BOUNDARY_M[:, 1]*1000,
         color="red", linestyle="--", linewidth=2,
         label=f"Enlarged mold (+{AREA_INCREASE*100:g}% area)")
# plt.scatter(PATH_START_M[0]*1000, PATH_START_M[1]*1000,
#             marker="x", s=100, color="black", label="Original boundary anchor")
plt.xlabel(
    r"$X_M$ [mm]"
)

plt.ylabel(
    r"$Y_M$ [mm]"
)

plt.title(
    "Human-Guided Reference Path Regularization"
)

# plt.axis(
#     "equal"
# )
#
# plt.grid(
#     True
# )
#
# plt.legend()
#
# plt.tight_layout()

# ============================================================
# FIXED X AND Y AXIS LIMITS
# ============================================================

X_MIN = 120   # mm
X_MAX = 350   # mm

Y_MIN = -80   # mm
Y_MAX = 200    # mm

plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)

# Maintain equal X/Y scale
plt.gca().set_aspect("equal", adjustable="box")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_DIRECTORY / "VAT_path_two_mold_boundaries.png", dpi=200)

# ============================================================
# EXTRA FIGURE: SAME AXIS ORIENTATION AS PHYSICAL VAT TAPE
# Display only: horizontal = Y_M, vertical = positive X_M
# Note: swapping axes is a reflection, NOT a true 90 deg rotation.
# Robot path data and original figure are not changed.
# ============================================================

fig_rotated, ax_rotated = plt.subplots(figsize=(9, 7))

ax_rotated.plot(
    P_HG_M[:, 1] * 1000.0,
    P_HG_M[:, 0] * 1000.0,
    linewidth=2.0,
    marker="o",
    markersize=3,
    label="Recorded human-guided path"
)

ax_rotated.plot(
    P_ANALYTICAL_M[:, 1] * 1000.0,
    P_ANALYTICAL_M[:, 0] * 1000.0,
    linewidth=3.0,
    label="Regularized reference path"
)

ax_rotated.plot(
    ORIGINAL_BOUNDARY_M[:, 1] * 1000.0,
    ORIGINAL_BOUNDARY_M[:, 0] * 1000.0,
    color="black", linewidth=2,
    label="Original mold: 240 x 180 mm"
)

ax_rotated.plot(
    ENLARGED_BOUNDARY_M[:, 1] * 1000.0,
    ENLARGED_BOUNDARY_M[:, 0] * 1000.0,
    color="red", linestyle="--", linewidth=2,
    label=f"Enlarged mold (+{AREA_INCREASE*100:g}% area)"
)

ax_rotated.set_xlabel(r"$Y_M$ [mm]")
ax_rotated.set_ylabel(r"$X_M$ [mm]")
ax_rotated.set_title("Human-Guided Reference Path Regularization")

# Same positive X_M frame as the physical VAT tape figure.
ax_rotated.set_xlim(Y_MIN, Y_MAX)
ax_rotated.set_ylim(X_MIN, X_MAX)
ax_rotated.set_aspect("equal", adjustable="box")
ax_rotated.grid(True)
ax_rotated.legend()
fig_rotated.tight_layout()

POSITIVE_XM_PLOT = OUTPUT_DIRECTORY / "VAT_path_two_mold_boundaries_positive_XM.png"
fig_rotated.savefig(POSITIVE_XM_PLOT, dpi=200)

print("\nOriginal plot:", OUTPUT_DIRECTORY / "VAT_path_two_mold_boundaries.png")
print("Axes-swapped plot (positive X_M):", POSITIVE_XM_PLOT)


fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(Q*1000, THETA_LOCAL_DEG, linewidth=2, color="blue")
ax.axvspan(0, EXTRA_HALF_LENGTH*1000, color="gray", alpha=0.2,
           label=f"Extra region: {THETA_START_END_DEG:g} deg")
ax.axvspan((PATH_AXIS_LENGTH-EXTRA_HALF_LENGTH)*1000,
           PATH_AXIS_LENGTH*1000, color="gray", alpha=0.2)
for location, label in [(EXTRA_HALF_LENGTH, "Original start"),
                        (PATH_AXIS_LENGTH/2, "Original center"),
                        (PATH_AXIS_LENGTH-EXTRA_HALF_LENGTH, "Original end")]:
    idx = np.argmin(np.abs(Q-location))
    ax.axvline(location*1000, color="black", linestyle="--", alpha=0.5)
    ax.scatter(Q[idx]*1000, THETA_LOCAL_DEG[idx], color="black")
    ax.annotate(f"{label}: {THETA_LOCAL_DEG[idx]:g} deg",
                (Q[idx]*1000, THETA_LOCAL_DEG[idx]),
                xytext=(0, 10), textcoords="offset points", ha="center")
ax.set(xlabel="Progression from enlarged start [mm]", ylabel="VAT angle [deg]",
       title="Prescribed Fiber Orientation along the Reference Path")
ax.set_ylim(min(THETA_START_END_DEG, THETA_MIDDLE_DEG)-3,
            max(THETA_START_END_DEG, THETA_MIDDLE_DEG)+5)
ax.grid(True)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIRECTORY / "VAT_angle_original_and_extra_regions.png", dpi=200)
plt.show()
