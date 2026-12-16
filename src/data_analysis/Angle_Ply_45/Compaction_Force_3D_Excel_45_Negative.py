
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib import cm, colors
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

# ============================================================
# 1. FILE PATHS
# ============================================================

excel_file = (
    r"C:\Users\mdprinc\OneDrive - Oklahoma A and M System\Desktop\Fall_2026\Research_CRAFT\11_10_2026_Force_Data_Analysis\Angle_Ply_45\Updated_File_And_Data\Layer_2\Layer_2.xlsx"

)

save_folder = (
    r"C:\Users\mdprinc\OneDrive - Oklahoma A and M System\Desktop\Fall_2026\Research_CRAFT\11_10_2026_Force_Data_Analysis\Angle_Ply_45\Updated_File_And_Data\Layer_2"
    r"\11_25_2026_3D_Force_Plots_45_Layer_2"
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
# Assumed robot-to-mold mapping:
# Mold X = Robot Y
# Mold Y = Robot X
#
# Note: This is an axis mapping for visualization.
# Confirm the actual robot-to-mold transformation before
# interpreting it as calibrated mold coordinates.

SWAP_ROBOT_XY = True

# ============================================================
# 4. MANUAL AXIS LIMITS
# ============================================================

X_LIM = (0, 220)      # Mold X, mm
Y_LIM = (-10, 300)      # Mold Y, mm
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
# FORCE STATISTICS: SEPARATE 4 x 3 INCH FIGURES
# ============================================================
STD_DDOF = 0  # Population SD; set to 1 for sample SD
SAVE_STATISTICS_EXCEL = True
SAVE_STATISTICS_PLOTS = True
MEAN_FIG_SIZE = (4, 3)  # width x height, inches
STD_FIG_SIZE = (4, 3)
STATISTICS_FONT_SIZE = 12
STATISTICS_TICKS = [1, 4, 10, 15, 20, 25, 30, 35, 40, 45]

# Standard-deviation graph Y-axis controls (newtons)
STD_Y_LIM = (0, 10)    # Set to None for automatic scaling
STD_Y_TICK_STEP = 2   # Set to None for automatic tick spacing


# ============================================================
# STRIP NUMBERS (ADDED; ALL ORIGINAL SETTINGS UNCHANGED)
# ============================================================

SHOW_STRIP_NUMBERS = True
STRIP_LABEL_FONTSIZE = 10
STRIP_LABEL_COLOR = "black"
STRIP_LABEL_Z = 93.0
STRIP_LABEL_POSITION = -0.4
STRIP_LABEL_X_SHIFT = 0.0
# Numbering across parallel strips (not along the length of a strip).
# For this -45 degree layout, strip 1 is at high plotted Mold X.
NUMBERING_AXIS = "X"  # "X" or "Y" in the displayed mold frame
NUMBERING_DESCENDING = False  # Reverse previous numbering direction
# Place number at high-Y end of its ACTUAL strip (not the median-Y line).
LABEL_AT_HIGH_Y_END = True
STRIP_LABEL_Y_SHIFT = 0.0  # mm
# The above controls affect text labels only, not forces or trajectories.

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

# ============================================================
# 10. IDENTIFY ALL STRIPS
# ============================================================

strip_keys = sorted(set(zip(df["Layer"], df["Strip"])))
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

    # Mold X = Robot Y
    # Mold Y = Robot X
    plot_X_raw = robot_Y.copy()
    plot_Y_raw = robot_X.copy()

    X_LABEL = "Mold X Direction (mm)"
    Y_LABEL = "Mold Y Direction (mm)"

else:

    plot_X_raw = robot_X.copy()
    plot_Y_raw = robot_Y.copy()

    X_LABEL = "Robot X Position (mm)"
    Y_LABEL = "Robot Y Position (mm)"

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

# Sort strips across the layup, not by median Mold Y along a diagonal path.
# For diagonal paths, median Y can change with strip length and swap neighbors.
# Sorting by the transverse Mold X position gives consistent numbering here.
strip_spatial_coordinate = {}
for layer_no, strip_no in strip_keys:
    group = df[(df["Layer"] == layer_no) & (df["Strip"] == strip_no)]
    if NUMBERING_AXIS.upper() == "X":
        source_column = "Y_mm" if SWAP_ROBOT_XY else "X_mm"
    elif NUMBERING_AXIS.upper() == "Y":
        source_column = "X_mm" if SWAP_ROBOT_XY else "Y_mm"
    else:
        raise ValueError("NUMBERING_AXIS must be 'X' or 'Y'")
    strip_spatial_coordinate[(layer_no, strip_no)] = float(group[source_column].median())

ordered_keys = sorted(
    strip_keys,
    key=lambda key: (strip_spatial_coordinate[key], key[1]),
    reverse=NUMBERING_DESCENDING
)
serial_numbers = {key: index for index, key in enumerate(ordered_keys, start=1)}
print("Strip label mapping (source -> displayed):")
for key in ordered_keys:
    print(f"  Layer {key[0]:g}, Excel Strip {key[1]:g} -> {serial_numbers[key]}")

for layer_no, strip_no in strip_keys:

    strip_data = df[(df["Layer"] == layer_no) & (df["Strip"] == strip_no)]

    # Chronological order. Stable sort preserves original
    # sample order when timestamps are repeated.
    strip_data = strip_data.sort_values("Time_s", kind="stable")

    rx = strip_data["X_mm"].to_numpy(dtype=float)
    ry = strip_data["Y_mm"].to_numpy(dtype=float)
    Fz = strip_data["Force_N"].to_numpy(dtype=float)

    # --------------------------------------------------------
    # AXIS MAPPING
    # --------------------------------------------------------

    if SWAP_ROBOT_XY:

        X = ry - X_OFFSET
        Y = rx - Y_OFFSET

    else:

        X = rx - X_OFFSET
        Y = ry - Y_OFFSET

    if len(X) < 2:
        continue

    # --------------------------------------------------------
    # 3D LINE SEGMENTS
    # --------------------------------------------------------

    points = np.column_stack(
        (X, Y, Fz)
    )

    segments = np.stack(
        (
            points[:-1],
            points[1:]
        ),
        axis=1
    )

    segment_force = (
        Fz[:-1] + Fz[1:]
    ) / 2.0

    line = Line3DCollection(
        segments,
        cmap=COLORMAP,
        norm=norm,
        linewidths=LINE_WIDTH
    )

    line.set_array(
        segment_force
    )

    ax.add_collection3d(line)

    # --------------------------------------------------------
    # SERIAL STRIP NUMBER: 1, 2, 3, ... (LABEL ONLY)
    # --------------------------------------------------------

    if SHOW_STRIP_NUMBERS:
        # Place the number at a real endpoint of its own measured strip.
        # Avoid combining a point's X with the whole strip's median Y.
        end_idx = int(np.argmax(Y) if LABEL_AT_HIGH_Y_END else np.argmin(Y))
        label_x = X[end_idx]
        label_y = Y[end_idx] + STRIP_LABEL_Y_SHIFT

        ax.text(
            label_x + STRIP_LABEL_X_SHIFT,
            label_y,
            STRIP_LABEL_Z,
            str(serial_numbers[(layer_no, strip_no)]),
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

    mean_force = np.mean(Fz)
    std_force = np.std(Fz)

    print(
        f"Layer {layer_no}, Strip {strip_no:02d}: "
        f"Mean = {mean_force:.2f} N, "
        f"Std = {std_force:.2f} N, "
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
# 28. STRIP AND OVERALL COMPACTION-FORCE STATISTICS
# ============================================================
# Use the SAME spatial numbering as the existing 3D strip labels.
# No force readings or original X/Y/time values are altered.
statistics_records = []
for (layer_no, strip_no), strip_data in df.groupby(["Layer", "Strip"], sort=True):
    force = strip_data["Force_N"].to_numpy(dtype=float)
    statistics_records.append({
        "Layer": int(layer_no),
        "Strip": int(strip_no),
        "Displayed_Strip_Number": serial_numbers[(layer_no, strip_no)],
        "Samples": len(force),
        "Min_Force_N": float(np.min(force)),
        "Max_Force_N": float(np.max(force)),
        "Mean_Force_N": float(np.mean(force)),
        "Std_Force_N": (float(np.std(force, ddof=STD_DDOF))
                        if len(force) > STD_DDOF else np.nan),
    })

stats_df = pd.DataFrame(statistics_records).sort_values(
    ["Layer", "Displayed_Strip_Number"]
).reset_index(drop=True)

overall_df = pd.DataFrame([{
    "Samples": len(all_Fz),
    "Min_Force_N": float(np.min(all_Fz)),
    "Max_Force_N": float(np.max(all_Fz)),
    "Mean_Force_N": float(np.mean(all_Fz)),
    "Std_Force_N": float(np.std(all_Fz, ddof=STD_DDOF)),
    "Target_Force_N": TARGET_FORCE,
    "Mean_Error_N": float(np.mean(all_Fz) - TARGET_FORCE),
    "RMSE_From_Target_N": float(np.sqrt(np.mean((all_Fz - TARGET_FORCE) ** 2))),
}])

print("\nSTRIP-BY-STRIP FORCE STATISTICS (SPATIAL NUMBER ORDER)")
print(stats_df.round(3).to_string(index=False))
print("\nOVERALL FORCE STATISTICS (ALL SAMPLES)")
print(overall_df.round(3).to_string(index=False))

if SAVE_STATISTICS_EXCEL:
    stats_path = os.path.join(save_folder, "Compaction_Force_Statistics.xlsx")
    with pd.ExcelWriter(stats_path, engine="openpyxl") as writer:
        stats_df.to_excel(writer, sheet_name="By_Strip", index=False)
        overall_df.to_excel(writer, sheet_name="Overall", index=False)
    print("Saved statistics Excel:", stats_path)

# ============================================================
# 29. TWO INDEPENDENT STATISTICS PLOTS (4 x 3 INCHES)
# ============================================================
if SAVE_STATISTICS_PLOTS:
    for layer_no, subset in stats_df.groupby("Layer", sort=True):
        subset = subset.sort_values("Displayed_Strip_Number")
        x = subset["Displayed_Strip_Number"].to_numpy(dtype=int)
        mins = subset["Min_Force_N"].to_numpy(dtype=float)
        maxs = subset["Max_Force_N"].to_numpy(dtype=float)
        means = subset["Mean_Force_N"].to_numpy(dtype=float)
        stds = subset["Std_Force_N"].to_numpy(dtype=float)
        ticks = [tick for tick in STATISTICS_TICKS if tick in set(x)]
        if not ticks:
            ticks = x[::max(1, len(x) // 10)].tolist()

        # Figure A: min/max, mean +/- standard deviation and target force
        fig_mean, ax_mean = plt.subplots(figsize=MEAN_FIG_SIZE)
        ax_mean.vlines(x, mins, maxs, color="0.70", linewidth=1.2,
                       label="Min–max", zorder=1)
        ax_mean.fill_between(x, means - stds, means + stds,
                             color="teal", alpha=0.18,
                             label="Mean ± SD", zorder=2)
        ax_mean.plot(x, means, "o-", color="teal", markersize=2.5,
                     linewidth=1.1, label="Mean", zorder=3)
        ax_mean.axhline(TARGET_FORCE, color="red", linestyle="--",
                        linewidth=1.2, label=f"Target ({TARGET_FORCE:g} N)")
        ax_mean.set_xlabel("Strip number", fontsize=STATISTICS_FONT_SIZE)
        ax_mean.set_ylabel("Compaction force (N)", fontsize=STATISTICS_FONT_SIZE)
        ax_mean.set_xticks(ticks)
        ax_mean.set_xlim(min(x) - 1, max(x) + 1)
        ax_mean.tick_params(axis="both", labelsize=STATISTICS_FONT_SIZE)
        ax_mean.grid(alpha=0.2)
        ax_mean.legend(fontsize=10, frameon=False, ncol=2, loc="best")
        fig_mean.tight_layout(pad=0.7)
        mean_file = os.path.join(save_folder, f"Layer_{layer_no}_Force_Min_Max_Mean_SD")
        if SAVE_PNG:
            fig_mean.savefig(mean_file + ".png", dpi=DPI, bbox_inches="tight")
        if SAVE_PDF:
            fig_mean.savefig(mean_file + ".pdf", bbox_inches="tight")
        plt.show()
        plt.close(fig_mean)

        # Figure B: separate standard-deviation bar chart
        fig_std, ax_std = plt.subplots(figsize=STD_FIG_SIZE)
        ax_std.bar(x, stds, width=0.8, color="steelblue")
        ax_std.set_xlabel("Strip number", fontsize=STATISTICS_FONT_SIZE)
        ax_std.set_ylabel("Standard deviation (N)", fontsize=STATISTICS_FONT_SIZE)
        ax_std.set_xticks(ticks)
        ax_std.set_xlim(min(x) - 1, max(x) + 1)
        ax_std.tick_params(axis="both", labelsize=STATISTICS_FONT_SIZE)
        ax_std.grid(axis="y", alpha=0.2)

        if STD_Y_TICK_STEP is not None and STD_Y_TICK_STEP <= 0:
            raise ValueError("STD_Y_TICK_STEP must be positive or None.")
        if STD_Y_LIM is not None:
            lower, upper = STD_Y_LIM
            if upper <= lower:
                raise ValueError("STD_Y_LIM upper bound must exceed lower bound.")
            if np.any(stds > upper) or np.any(stds < lower):
                print(f"WARNING: Layer {layer_no} SD values extend beyond "
                      f"STD_Y_LIM={STD_Y_LIM}; some bars may be clipped.")
            ax_std.set_ylim(lower, upper)
            if STD_Y_TICK_STEP is not None:
                ax_std.set_yticks(np.arange(lower, upper + 1e-9, STD_Y_TICK_STEP))
        elif STD_Y_TICK_STEP is not None:
            # Custom tick step with automatically determined vertical limits.
            _, upper = ax_std.get_ylim()
            ax_std.set_yticks(np.arange(0, upper + STD_Y_TICK_STEP, STD_Y_TICK_STEP))
            ax_std.set_ylim(bottom=0)

        fig_std.tight_layout(pad=0.7)
        std_file = os.path.join(save_folder, f"Layer_{layer_no}_Force_Standard_Deviation")
        if SAVE_PNG:
            fig_std.savefig(std_file + ".png", dpi=DPI, bbox_inches="tight")
        if SAVE_PDF:
            fig_std.savefig(std_file + ".pdf", bbox_inches="tight")
        plt.show()
        plt.close(fig_std)

print("Completed 3D plot, statistical summaries, and two separate statistics figures.")
