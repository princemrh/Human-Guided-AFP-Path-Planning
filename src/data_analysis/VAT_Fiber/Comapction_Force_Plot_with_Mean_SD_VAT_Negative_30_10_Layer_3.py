import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from matplotlib import cm, colors
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

# ============================================================
# 1. FILE PATHS
# ============================================================

excel_file = (
        r"C:\Users\Folder_Name\Layer_Name.xlsx"
)

save_folder = (
    r"C:\Users\Save_folder\file_name"
)

os.makedirs(save_folder, exist_ok=True)

# ============================================================
# 2. USER SETTINGS
# ============================================================

TARGET_FORCE = 80.0

# Convert robot coordinates from meters to mm
POSITION_SCALE = 1.0  # Excel X_mm and Y_mm are already millimeters

# Shift coordinates so the minimum recorded XY position is zero
USE_RELATIVE_XY = True

# ============================================================
# 3. AXIS ARRANGEMENT
# ============================================================

# Desired figure:
#
# Plot X-axis = Mold X (short edge, 225 mm)
# Plot Y-axis = Mold Y (long edge, 300 mm)
# Plot Z-axis = Compaction force Fz (N)
#
# Mapping for this Layer 3 Excel dataset:
# Mold X = -Robot Y  (reversed direction)
# Mold Y =  Robot X
# After mapping, shift the minimum X/Y to zero.
# This is a visualization-coordinate transformation, not a
# verified robot-to-tooling calibration transformation.
SWAP_ROBOT_XY = True
REVERSE_MOLD_X = True
REVERSE_MOLD_Y = False

# ============================================================
# 4. MANUAL AXIS LIMITS
# ============================================================

X_LIM = (0, 220)      # Mold X, mm (data spans about 214 mm)
Y_LIM = (-10, 300)    # Mold Y, mm (data spans about 251 mm)
Z_LIM = (0, 100)      # Compaction force, N

# Use None for automatic limits
# X_LIM = None
# Y_LIM = None
# Z_LIM = None

X_TICK_STEP = 25
Y_TICK_STEP = 50
Z_TICK_STEP = 10

# ============================================================
# 5. FORCE COLOR SETTINGS
# ============================================================

COLOR_FORCE_MIN = 60
COLOR_FORCE_MAX = 100

COLORMAP = "viridis"

LINE_WIDTH = 2.5

# Connect every consecutive measurement within a strip.
# Note: merged recordings may contain large position jumps.
# No distance threshold is applied; all consecutive samples are connected.

# ============================================================
# 6. TARGET FORCE PLANE
# ============================================================

SHOW_TARGET_PLANE = True

TARGET_PLANE_COLOR = "red"
TARGET_PLANE_ALPHA = 0.12

# ============================================================
# 7. FIGURE SETTINGS
# ============================================================

FIG_SIZE = (13, 9)

VIEW_ELEV = 23
VIEW_AZIM = -65

# X is shorter, Y is longer
BOX_ASPECT = (200, 260, 100)

SHOW_GRID = True
SHOW_COLORBAR = True
SHOW_LEGEND = True

SAVE_PNG = True
SAVE_PDF = True

DPI = 300

# ============================================================
# STRIP NUMBERS (ADDED; ALL ORIGINAL SETTINGS UNCHANGED)
# ============================================================

SHOW_STRIP_NUMBERS = True
STRIP_LABEL_FONTSIZE = 7
STRIP_LABEL_COLOR = "black"
STRIP_LABEL_Z = 93.0
STRIP_LABEL_POSITION = 0.9
STRIP_LABEL_X_SHIFT = 0.0
# Match the working Layer 2 plot: use the Excel Strip ID by default.
# "serial" displays 1, 2, 3... in sorted Excel-ID order.
# "reverse_serial" displays N, N-1, ..., 1 in that same order.
STRIP_LABEL_MODE = "serial"

# Statistics: population std (ddof=0), matching the original code.
# Set to 1 for sample standard deviation.
STD_DDOF = 0
SAVE_STATISTICS_EXCEL = True
SAVE_STATISTICS_PLOT = True
# Independent figures (width, height) in inches.
STATISTICS_FIG_SIZE = (4, 3)
STD_FIG_SIZE = (4, 3)

# Standard deviation bar-chart Y-axis controls (in newtons).
# Set STD_Y_LIM = None for automatic scaling.
STD_Y_LIM = (0, 10)
STD_Y_TICK_STEP = 2  # Set to None for automatic tick intervals.

# With 45 strips and a small figure, display every fifth x-axis label.
STATISTICS_LABEL_INTERVAL = 5  # Legacy setting; use requested_strip_ticks below


# ============================================================
# 8. LOAD EXCEL
# ============================================================

df = pd.read_excel(excel_file, sheet_name=0)

required_columns = ["Time_s", "Layer", "Strip", "X_mm", "Y_mm", "Force_N"]
missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing Excel columns: {missing}")

print("=" * 65)
print("COMBINED 3D COMPACTION FORCE ANALYSIS")
print("=" * 65)
print("Total Excel samples:", len(df))

# ============================================================
# 9. FILTER VALID MEASUREMENTS
# ============================================================

# Excel was exported from the placement records, and does not
# contain a Phase column. Filter by phase only if it exists.
if "Phase" in df.columns:
    df = df[df["Phase"] == "placement"].copy()

for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required_columns).copy()

if df.empty:
    raise ValueError("No valid placement data found in Excel.")

print("Valid placement samples:", len(df))

# The original 3D plot is unaffected by the additional statistics.
# For the corrected Layer 3, point excel_file at
# Layer_3_45_Strips_Overlap_Removed_Gap_Filled.xlsx.
# A generated/interpolated strip may be present; stats are descriptive,
# and it must not be presented as an independent experimental observation.


# ============================================================
# 10. IDENTIFY ALL STRIPS
# ============================================================

strip_keys = sorted(set(zip(df["Layer"], df["Strip"])))
statistics_records = []
print("Total strip groups:", len(strip_keys))

# ============================================================
# 11. ROBOT COORDINATES (ALREADY IN MILLIMETERS)
# ============================================================

robot_X = df["X_mm"].to_numpy(dtype=float)
robot_Y = df["Y_mm"].to_numpy(dtype=float)
all_Fz = df["Force_N"].to_numpy(dtype=float)

# ============================================================
# ============================================================
# 12. ROBOT TO PLOT AXIS MAPPING
# ============================================================

if SWAP_ROBOT_XY:

    # The Excel robot Y axis runs opposite to mold X.
    plot_X_raw = robot_Y.copy()
    plot_Y_raw = robot_X.copy()

    X_LABEL = "Mold X Direction (mm)"
    Y_LABEL = "Mold Y Direction (mm)"

else:

    plot_X_raw = robot_X.copy()
    plot_Y_raw = robot_Y.copy()

    X_LABEL = "Robot X Position (mm)"
    Y_LABEL = "Robot Y Position (mm)"

# Reverse axes as needed *before* subtracting the origin.
# The default (-Robot Y, Robot X) maps Strip 1 close to mold X=0.
if REVERSE_MOLD_X:
    plot_X_raw = -plot_X_raw
if REVERSE_MOLD_Y:
    plot_Y_raw = -plot_Y_raw

# ============================================================
# 13. RELATIVE COORDINATE ORIGIN
# ============================================================

if USE_RELATIVE_XY:

    X_OFFSET = np.min(plot_X_raw)
    Y_OFFSET = np.min(plot_Y_raw)

else:

    X_OFFSET = 0.0
    Y_OFFSET = 0.0

plot_X = plot_X_raw - X_OFFSET
plot_Y = plot_Y_raw - Y_OFFSET

# ============================================================
# 14. AXIS LIMITS
# ============================================================

if X_LIM is None:

    x_min = np.min(plot_X)
    x_max = np.max(plot_X)

else:

    x_min, x_max = X_LIM

if Y_LIM is None:

    y_min = np.min(plot_Y)
    y_max = np.max(plot_Y)

else:

    y_min, y_max = Y_LIM

if Z_LIM is None:

    z_min = np.min(all_Fz)
    z_max = np.max(all_Fz)

    z_margin = max(
        1.0,
        0.05 * (z_max - z_min)
    )

    z_min -= z_margin
    z_max += z_margin

else:

    z_min, z_max = Z_LIM

if x_max <= x_min:
    raise ValueError("Invalid X_LIM.")

if y_max <= y_min:
    raise ValueError("Invalid Y_LIM.")

if z_max <= z_min:
    raise ValueError("Invalid Z_LIM.")

# ============================================================
# 15. FORCE COLOR NORMALIZATION
# ============================================================

norm = colors.Normalize(
    vmin=COLOR_FORCE_MIN,
    vmax=COLOR_FORCE_MAX
)

cmap = plt.get_cmap(COLORMAP)

# ============================================================
# 16. CREATE 3D FIGURE
# ============================================================

fig = plt.figure(
    figsize=FIG_SIZE
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

# ============================================================
# 17. PLOT ALL STRIPS
# ============================================================

# Preserve Excel row order, since continued recordings may reset their timestamps.
for serial_no, (layer_no, strip_no) in enumerate(strip_keys, start=1):

    strip_data = df[(df["Layer"] == layer_no) & (df["Strip"] == strip_no)].copy()
    strip_data = strip_data.sort_index()

    rx = strip_data["X_mm"].to_numpy(dtype=float)
    ry = strip_data["Y_mm"].to_numpy(dtype=float)
    Fz = strip_data["Force_N"].to_numpy(dtype=float)

    if SWAP_ROBOT_XY:
        x_raw = ry
        y_raw = rx
    else:
        x_raw = rx
        y_raw = ry

    # Apply exactly the same mapping used for global axis limits.
    if REVERSE_MOLD_X:
        x_raw = -x_raw
    if REVERSE_MOLD_Y:
        y_raw = -y_raw

    X = x_raw - X_OFFSET
    Y = y_raw - Y_OFFSET

    if len(X) < 2:
        continue

    # Build a continuous curve through all available samples in this strip.
    # No XY-distance filtering: no line segments are discarded.
    points = np.column_stack((X, Y, Fz))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    segment_force = 0.5 * (Fz[:-1] + Fz[1:])

    if len(segments) > 0:
        line = Line3DCollection(
            segments,
            cmap=COLORMAP,
            norm=norm,
            linewidths=LINE_WIDTH
        )
        line.set_array(segment_force)
        ax.add_collection3d(line)

    # --------------------------------------------------------
    # STRIP LABELS: same placement and numbering as working Layer 2 code
    # --------------------------------------------------------

    if SHOW_STRIP_NUMBERS:
        # Place each number at a consistent Mold Y fraction on the strip.
        # This is independent of the direction in which the robot traveled.
        label_y = np.min(Y) + STRIP_LABEL_POSITION * (np.max(Y) - np.min(Y))
        near_idx = np.argmin(np.abs(Y - label_y))
        label_x = X[near_idx]

        if STRIP_LABEL_MODE == "reverse_serial":
            label_text = str(len(strip_keys) - serial_no + 1)
        elif STRIP_LABEL_MODE == "serial":
            label_text = str(serial_no)
        elif STRIP_LABEL_MODE == "strip":
            label_text = str(int(strip_no)) if float(strip_no).is_integer() else str(strip_no)
        else:
            raise ValueError(
                "STRIP_LABEL_MODE must be 'reverse_serial', 'serial', or 'strip'"
            )

        ax.text(
            label_x + STRIP_LABEL_X_SHIFT,
            label_y,
            STRIP_LABEL_Z,
            label_text,
            color=STRIP_LABEL_COLOR,
            fontsize=STRIP_LABEL_FONTSIZE,
            ha="center",
            va="center",
            fontweight="bold",
            zorder=10
        )

    # --------------------------------------------------------
    # FORCE STATISTICS
    # --------------------------------------------------------

    min_force = float(np.min(Fz))
    max_force = float(np.max(Fz))
    mean_force = float(np.mean(Fz))
    std_force = float(np.std(Fz, ddof=STD_DDOF)) if len(Fz) > STD_DDOF else np.nan
    statistics_records.append({
        "Layer": layer_no,
        "Strip": int(strip_no),
        "Samples": len(Fz),
        "Min_Force_N": min_force,
        "Max_Force_N": max_force,
        "Mean_Force_N": mean_force,
        "Std_Force_N": std_force,
        "Estimated_Or_Measured": "See provenance in source workbook",
    })
    print(
        f"Layer {layer_no}, Strip {int(strip_no):02d}: "
        f"Min = {min_force:.2f} N, Max = {max_force:.2f} N, "
        f"Mean = {mean_force:.2f} N, Std = {std_force:.2f} N, "
        f"Samples = {len(Fz)}"
    )

# ============================================================
# 18. APPLY AXIS LIMITS
# ============================================================

ax.set_xlim(
    x_min,
    x_max
)

ax.set_ylim(
    y_min,
    y_max
)

ax.set_zlim(
    z_min,
    z_max
)

# ============================================================
# 19. AXIS TICKS
# ============================================================

if X_TICK_STEP is not None:

    ax.set_xticks(
        np.arange(
            x_min,
            x_max + X_TICK_STEP * 0.5,
            X_TICK_STEP
        )
    )

if Y_TICK_STEP is not None:

    ax.set_yticks(
        np.arange(
            y_min,
            y_max + Y_TICK_STEP * 0.5,
            Y_TICK_STEP
        )
    )

if Z_TICK_STEP is not None:

    ax.set_zticks(
        np.arange(
            z_min,
            z_max + Z_TICK_STEP * 0.5,
            Z_TICK_STEP
        )
    )

# ============================================================
# 20. TARGET FORCE PLANE
# ============================================================

if SHOW_TARGET_PLANE:

    X_plane, Y_plane = np.meshgrid(
        np.linspace(x_min, x_max, 2),
        np.linspace(y_min, y_max, 2)
    )

    Z_plane = np.full_like(
        X_plane,
        TARGET_FORCE
    )

    ax.plot_surface(
        X_plane,
        Y_plane,
        Z_plane,
        color=TARGET_PLANE_COLOR,
        alpha=TARGET_PLANE_ALPHA,
        shade=False
    )

# ============================================================
# 21. AXIS LABELS
# ============================================================

ax.set_xlabel(
    X_LABEL,
    fontsize=12,
    labelpad=15
)

ax.set_ylabel(
    Y_LABEL,
    fontsize=12,
    labelpad=15
)

ax.zaxis.set_rotate_label(False)

ax.set_zlabel(
    r"Compaction Force, $F_z$ (N)",
    fontsize=12,
    labelpad=15,
    rotation=90
)

# ============================================================
# 22. FIGURE TITLE
# ============================================================

ax.set_title(
    "3D Compaction Force Distribution Across All Strips\n"
    f"Target Force = {TARGET_FORCE:.0f} N",
    fontsize=14,
    pad=22
)

# ============================================================
# 23. COLORBAR
# ============================================================

if SHOW_COLORBAR:

    sm = cm.ScalarMappable(
        norm=norm,
        cmap=cmap
    )

    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        shrink=0.68,
        pad=0.06,
        aspect=25
    )

    cbar.set_label(
        r"Compaction Force, $F_z$ (N)",
        fontsize=12
    )

# ============================================================
# 24. LEGEND
# ============================================================

if SHOW_LEGEND and SHOW_TARGET_PLANE:

    legend_elements = [
        Line2D(
            [0],
            [0],
            color=TARGET_PLANE_COLOR,
            linewidth=2,
            label=f"Target Force = {TARGET_FORCE:.0f} N"
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(0.12, 0.82),
        fontsize=10
    )

# ============================================================
# 25. CAMERA AND 3D BOX
# ============================================================

ax.view_init(
    elev=VIEW_ELEV,
    azim=VIEW_AZIM
)

ax.set_box_aspect(
    BOX_ASPECT
)

ax.grid(
    SHOW_GRID
)

# ============================================================
# 26. SAVE FIGURE
# ============================================================

plt.tight_layout()

base_name = os.path.join(
    save_folder,
    "Combined_3D_Force_All_Strips_From_Excel"
)

if SAVE_PNG:

    plt.savefig(
        base_name + ".png",
        dpi=DPI,
        bbox_inches="tight"
    )

if SAVE_PDF:

    plt.savefig(
        base_name + ".pdf",
        bbox_inches="tight"
    )

# ============================================================
# 27. DISPLAY
# ============================================================

plt.show()
plt.close(fig)

print("\n" + "=" * 65)
print("COMBINED 3D FORCE PLOT COMPLETED")
print("=" * 65)

print("X limits:", (x_min, x_max))
print("Y limits:", (y_min, y_max))
print("Z limits:", (z_min, z_max))
print("Saved in:", save_folder)

# ============================================================
# 28. SAVE STATISTICS AND STATISTICS FIGURE
# ============================================================

stats_df = pd.DataFrame(statistics_records)
# Overall statistics are computed across ALL samples, not by
# averaging strip statistics. The number of samples can vary.
overall_df = pd.DataFrame([{
    "Samples": len(all_Fz),
    "Min_Force_N": float(np.min(all_Fz)),
    "Max_Force_N": float(np.max(all_Fz)),
    "Mean_Force_N": float(np.mean(all_Fz)),
    "Std_Force_N": float(np.std(all_Fz, ddof=STD_DDOF)),
    "Target_Force_N": TARGET_FORCE,
    "Mean_Error_N": float(np.mean(all_Fz) - TARGET_FORCE),
    "RMSE_From_Target_N": float(np.sqrt(np.mean((all_Fz-TARGET_FORCE)**2))),
}])

print("\n" + "="*65)
print("OVERALL COMPACTION FORCE STATISTICS (all samples)")
print(overall_df.round(3).to_string(index=False))

if SAVE_STATISTICS_EXCEL:
    stats_file = os.path.join(save_folder, "Compaction_Force_Statistics.xlsx")
    with pd.ExcelWriter(stats_file, engine="openpyxl") as writer:
        stats_df.to_excel(writer, sheet_name="By_Strip", index=False)
        overall_df.to_excel(writer, sheet_name="Overall", index=False)
    print("Saved statistics Excel:", stats_file)

if SAVE_STATISTICS_PLOT:
    # Distinct Layer+Strip labels in case more than one layer is included.
    xs = np.arange(len(stats_df))
    mins = stats_df["Min_Force_N"].to_numpy()
    maxs = stats_df["Max_Force_N"].to_numpy()
    means = stats_df["Mean_Force_N"].to_numpy()
    stds = stats_df["Std_Force_N"].to_numpy()
    labels = [str(int(x)) for x in stats_df["Strip"]] if stats_df["Layer"].nunique() == 1 else [
        f"{int(l)}-{int(s)}" for l, s in zip(stats_df["Layer"], stats_df["Strip"])
    ]

    # ========================================================
    # FIGURE 1: Force statistics (independent 4 x 3 inch plot)
    # ========================================================
    fig_stats, ax_mean = plt.subplots(figsize=STATISTICS_FIG_SIZE)
    ax_mean.vlines(xs, mins, maxs, color="lightgray", lw=1.5,
                   label="Min–max", zorder=1)
    ax_mean.plot(xs, means, "o-", color="teal", markersize=2.1,
                 lw=1.0, label="Mean", zorder=3)
    ax_mean.fill_between(xs, means-stds, means+stds, color="teal",
                         alpha=0.17, label="Mean ± SD", zorder=2)
    ax_mean.axhline(TARGET_FORCE, color="red", linestyle="--", lw=1.2,
                    label=f"Target = {TARGET_FORCE:g} N")
    ax_mean.set_xlabel("Strip number", fontsize=12)
    ax_mean.set_ylabel("Compaction force (N)", fontsize=12)
    # ax_mean.set_title("Compaction force by strip", fontsize=12)
    # Custom strip numbers shown on the x-axis (including strip 45).
    requested_strip_ticks = [1, 4, 10, 15, 20, 25, 30, 35, 40, 45]
    ticks = [i for i, value in enumerate(stats_df["Strip"].astype(int))
             if value in requested_strip_ticks]
    ax_mean.set_xticks(ticks, [labels[i] for i in ticks])
    ax_mean.tick_params(axis="both", labelsize=12)
    ax_mean.set_xlim(-0.7, len(xs)-0.3)
    ax_mean.grid(alpha=0.25)
    ax_mean.legend(loc="best", fontsize=9, ncol=2)
    fig_stats.tight_layout()
    stats_base = os.path.join(save_folder, "Compaction_Force_Min_Max_Mean_SD")
    fig_stats.savefig(stats_base + ".png", dpi=DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig_stats.savefig(stats_base + ".pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig_stats)

    # ========================================================
    # FIGURE 2: Standard deviation ONLY (independent 4 x 3)
    # ========================================================
    fig_std, ax_std = plt.subplots(figsize=STD_FIG_SIZE)
    ax_std.bar(xs, stds, width=0.8, color="steelblue")
    ax_std.set_ylabel("Standard deviation (N)", fontsize=12)
    ax_std.set_xlabel("Strip number", fontsize=12)
    # ax_std.set_title("Force standard deviation by strip", fontsize=12)
    ax_std.set_xticks(ticks, [labels[i] for i in ticks])
    ax_std.tick_params(axis="both", labelsize=12)
    ax_std.grid(axis="y", alpha=0.25)
    ax_std.set_xlim(-0.7, len(xs)-0.3)

    # Standard deviation Y limits and tick intervals.
    if STD_Y_LIM is not None:
        sd_ymin, sd_ymax = STD_Y_LIM
        if sd_ymax <= sd_ymin:
            raise ValueError("STD_Y_LIM upper value must exceed lower value.")
        if np.nanmax(stds) > sd_ymax:
            print(f"WARNING: Maximum strip SD ({np.nanmax(stds):.2f} N) "
                  f"exceeds STD_Y_LIM maximum ({sd_ymax:.2f} N); bars will be clipped.")
        ax_std.set_ylim(sd_ymin, sd_ymax)
        if STD_Y_TICK_STEP is not None:
            if STD_Y_TICK_STEP <= 0:
                raise ValueError("STD_Y_TICK_STEP must be positive.")
            ax_std.set_yticks(np.arange(sd_ymin, sd_ymax + 1e-9, STD_Y_TICK_STEP))
    elif STD_Y_TICK_STEP is not None:
        # Allow a custom tick step even when the limit is automatic.
        sd_ymin, sd_ymax = ax_std.get_ylim()
        ax_std.set_yticks(np.arange(0, sd_ymax + 1e-9, STD_Y_TICK_STEP))

    fig_std.tight_layout()
    std_base = os.path.join(save_folder, "Compaction_Force_Standard_Deviation")
    fig_std.savefig(std_base + ".png", dpi=DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig_std.savefig(std_base + ".pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig_std)

print("Finished all plots and statistics.")
