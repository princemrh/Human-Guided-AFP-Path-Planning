
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# Keep the original coordinate mapping
USE_RELATIVE_XY = True
SWAP_ROBOT_XY = True

# Manual axis limits
X_LIM = (0, 200)      # Mold X, mm
Y_LIM = (-10, 260)      # Mold Y, mm
Z_LIM = (0, 100)      # Compaction force, N

# Axis ticks
X_TICK_STEP = 25
Y_TICK_STEP = 50
Z_TICK_STEP = 10

# ============================================================
# 3. FORCE COLOR SETTINGS
# ============================================================

COLOR_FORCE_MIN = 60
COLOR_FORCE_MAX = 100

COLORMAP = "viridis"
LINE_WIDTH = 2.5

# ============================================================
# STRIP NUMBER LABELS
# ============================================================

SHOW_STRIP_NUMBERS = True
STRIP_LABEL_FONTSIZE = 10
STRIP_LABEL_COLOR = "black"
STRIP_LABEL_Z = 95.0  # N, label height above 80 N target plane
STRIP_LABEL_POSITION = 0.10  # 0 = low-Y end, 1 = high-Y end
STRIP_LABEL_X_SHIFT = 13.0  # mm: positive moves labels along +plot X
# Use "strip" for labels matching the Excel Strip column.
# Use "serial" for 1, 2, 3... regardless of Excel identifiers.
STRIP_LABEL_MODE = "strip"

# ============================================================
# 4. TARGET FORCE PLANE
# ============================================================

SHOW_TARGET_PLANE = True

TARGET_PLANE_COLOR = "red"
TARGET_PLANE_ALPHA = 0.12

# ============================================================
# 5. FIGURE SETTINGS
# ============================================================

FIG_SIZE = (13, 9)

VIEW_ELEV = 23
VIEW_AZIM = 65

BOX_ASPECT = (200, 260, 100)

SHOW_GRID = True
SHOW_COLORBAR = True
SHOW_LEGEND = True

SAVE_PNG = True
SAVE_PDF = True

DPI = 300

# ============================================================
# ADDITIONAL FORCE STATISTICS SETTINGS (LAYERS 1 / 4)
# ============================================================

STD_DDOF = 0  # 0: population SD, 1: sample SD
SAVE_STATISTICS_EXCEL = True
SAVE_STATISTICS_PLOTS = True
MEAN_FIG_SIZE = (4, 3)  # width, height in inches
STD_FIG_SIZE = (4, 3)
STATISTICS_TICKS = [1, 4, 10, 15, 20, 25, 30, 35, 40, 45]
STATISTICS_FONT_SIZE = 12

# Standard deviation figure Y-axis controls (N)
# Set STD_Y_LIM = None for automatic scaling.
STD_Y_LIM = (0, 10)
STD_Y_TICK_STEP = 2  # None for automatic ticks
# Statistics plots use the actual Excel strip numbers (not the 3D label mode).

# ============================================================
# 6. LOAD EXCEL
# ============================================================

df = pd.read_excel(excel_file, sheet_name=0)

required_columns = [
    "Time_s",
    "Layer",
    "Strip",
    "X_mm",
    "Y_mm",
    "Force_N"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing Excel columns: {missing}"
    )

if "Phase" in df.columns:
    df = df[df["Phase"] == "placement"].copy()

for col in required_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required_columns).copy()

if df.empty:
    raise ValueError("No valid Excel samples found.")

print("=" * 65)
print("3D COMPACTION FORCE ANALYSIS")
print("=" * 65)

print("Total valid samples:", len(df))

# ============================================================
# 7. IDENTIFY ALL STRIPS
# ============================================================

strip_keys = sorted(
    set(zip(df["Layer"], df["Strip"]))
)

print("Total strip groups:", len(strip_keys))

# ============================================================
# 8. ROBOT COORDINATES
# ============================================================

# Excel coordinates are already in millimeters

robot_X = df["X_mm"].to_numpy(dtype=float)
robot_Y = df["Y_mm"].to_numpy(dtype=float)
all_Fz = df["Force_N"].to_numpy(dtype=float)

# ============================================================
# 9. ROBOT TO PLOT AXIS MAPPING
# ============================================================

if SWAP_ROBOT_XY:

    plot_X_raw = robot_Y.copy()
    plot_Y_raw = robot_X.copy()

else:

    plot_X_raw = robot_X.copy()
    plot_Y_raw = robot_Y.copy()

# ============================================================
# 10. RELATIVE COORDINATE ORIGIN
# ============================================================

if USE_RELATIVE_XY:

    X_OFFSET = np.min(plot_X_raw)
    Y_OFFSET = np.min(plot_Y_raw)

else:

    X_OFFSET = 0.0
    Y_OFFSET = 0.0

plot_X = plot_X_raw - X_OFFSET
plot_Y = plot_Y_raw - Y_OFFSET

# No coordinate reversal applied

# ============================================================
# 11. AXIS LIMITS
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

if not (
    x_min < x_max
    and y_min < y_max
    and z_min < z_max
):
    raise ValueError("Invalid axis limits.")

# ============================================================
# 12. FORCE COLOR NORMALIZATION
# ============================================================

norm = colors.Normalize(
    vmin=COLOR_FORCE_MIN,
    vmax=COLOR_FORCE_MAX
)

cmap = plt.get_cmap(COLORMAP)

# ============================================================
# 13. CREATE 3D FIGURE
# ============================================================

fig = plt.figure(figsize=FIG_SIZE)

ax = fig.add_subplot(
    111,
    projection="3d"
)

# ============================================================
# 14. PLOT ALL STRIPS
# ============================================================

for serial_no, (layer_no, strip_no) in enumerate(strip_keys, start=1):

    strip_data = df[
        (df["Layer"] == layer_no)
        & (df["Strip"] == strip_no)
    ]

    # Preserve chronological order
    strip_data = strip_data.sort_values(
        "Time_s",
        kind="stable"
    )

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
        (points[:-1], points[1:]),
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

    line.set_array(segment_force)

    ax.add_collection3d(line)

    # --------------------------------------------------------
    # NUMBER EACH STRIP ON THE PLOT
    # --------------------------------------------------------

    if SHOW_STRIP_NUMBERS:
        # Position labels at a consistent physical location along
        # the strip, rather than depending on travel direction.
        label_y = np.min(Y) + STRIP_LABEL_POSITION * (np.max(Y) - np.min(Y))
        near_idx = np.argmin(np.abs(Y - label_y))
        label_x = X[near_idx]

        if STRIP_LABEL_MODE == "serial":
            label_text = str(serial_no)
        else:
            label_text = str(int(strip_no)) if float(strip_no).is_integer() else str(strip_no)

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

    mean_force = np.mean(Fz)
    std_force = np.std(Fz)

    print(
        f"Layer {layer_no:g}, Strip {strip_no:g}: "
        f"Mean = {mean_force:.2f} N, "
        f"Std = {std_force:.2f} N, "
        f"Samples = {len(Fz)}"
    )

# ============================================================
# 15. APPLY AXIS LIMITS AND TICKS
# ============================================================

ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_zlim(z_min, z_max)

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
# 16. TARGET FORCE PLANE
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
# 17. UPDATED AXIS LABELS
# ============================================================

ax.set_xlabel(
    "Mold X Direction (mm)",
    fontsize=12,
    labelpad=15
)

ax.set_ylabel(
    "Mold Y Direction (mm)",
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
# 18. FIGURE TITLE
# ============================================================

ax.set_title(
    "3D Compaction Force Distribution Across All Strips\n"
    f"Target Force = {TARGET_FORCE:.0f} N",
    fontsize=14,
    pad=22
)

# ============================================================
# 19. COLORBAR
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
        pad=0.02,
        aspect=25
    )

    cbar.set_label(
        r"Compaction Force, $F_z$ (N)",
        fontsize=12
    )

# ============================================================
# 20. LEGEND
# ============================================================

if SHOW_LEGEND and SHOW_TARGET_PLANE:

    legend_elements = [
        Line2D(
            [0], [0],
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
# 21. CAMERA AND 3D BOX
# ============================================================

ax.view_init(
    elev=VIEW_ELEV,
    azim=VIEW_AZIM
)

ax.set_box_aspect(BOX_ASPECT)
ax.grid(SHOW_GRID)

# ============================================================
# 22. SAVE FIGURE
# ============================================================

plt.tight_layout()

base_name = os.path.join(
    save_folder,
    "Combined_3D_Force_All_Strips_Numbered"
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
# 23. DISPLAY
# ============================================================

plt.show()
plt.close(fig)

print("=" * 65)
print("3D FORCE PLOT COMPLETED")
print("=" * 65)
print("Saved in:", save_folder)




# ============================================================
# 24. STATISTICS FOR EVERY STRIP AND THE WHOLE LAYER
# ============================================================

# Calculations use the original force measurements, not mapped XY values.
# Do not treat generated/interpolated rows as independently measured data.
stats_rows = []
for (layer_no, strip_no), part in df.groupby(["Layer", "Strip"], sort=True):
    force = part["Force_N"].to_numpy(dtype=float)
    stats_rows.append({
        "Layer": int(layer_no),
        "Strip": int(strip_no),
        "Samples": len(force),
        "Min_Force_N": float(np.min(force)),
        "Max_Force_N": float(np.max(force)),
        "Mean_Force_N": float(np.mean(force)),
        "Std_Force_N": float(np.std(force, ddof=STD_DDOF))
            if len(force) > STD_DDOF else np.nan,
    })

stats_df = pd.DataFrame(stats_rows)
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

print("\n" + "=" * 65)
print("COMPACTION FORCE STATISTICS BY STRIP")
print("=" * 65)
print(stats_df.round(3).to_string(index=False))
print("\nOVERALL FORCE STATISTICS (ALL SAMPLES)")
print(overall_df.round(3).to_string(index=False))

if SAVE_STATISTICS_EXCEL:
    stats_path = os.path.join(save_folder, "Compaction_Force_Statistics.xlsx")
    with pd.ExcelWriter(stats_path, engine="openpyxl") as writer:
        stats_df.to_excel(writer, sheet_name="By_Strip", index=False)
        overall_df.to_excel(writer, sheet_name="Overall", index=False)
    print("Saved:", stats_path)

# ============================================================
# 25. TWO INDEPENDENT STATISTICS GRAPHS (4 x 3 IN EACH)
# ============================================================

if SAVE_STATISTICS_PLOTS:
    # This file can be reused for Layer 1 or Layer 4. When multiple layers are
    # present, a separate pair of plots is saved for each layer.
    for layer_no, part in stats_df.groupby("Layer", sort=True):
        part = part.sort_values("Strip")
        strips = part["Strip"].to_numpy(dtype=int)
        mins = part["Min_Force_N"].to_numpy(dtype=float)
        maxs = part["Max_Force_N"].to_numpy(dtype=float)
        means = part["Mean_Force_N"].to_numpy(dtype=float)
        stds = part["Std_Force_N"].to_numpy(dtype=float)
        ticks = [v for v in STATISTICS_TICKS if v in set(strips)]
        if not ticks:
            ticks = strips[::max(1, len(strips) // 10)].tolist()

        # Figure 1: Min-max ranges, means, and ±1 standard deviation.
        fig_mean, ax_mean = plt.subplots(figsize=MEAN_FIG_SIZE)
        ax_mean.vlines(strips, mins, maxs, color="0.70", linewidth=1.3,
                       label="Min–max", zorder=1)
        ax_mean.fill_between(strips, means - stds, means + stds,
                             color="teal", alpha=0.2,
                             label="Mean ± SD", zorder=2)
        ax_mean.plot(strips, means, color="teal", marker="o",
                     markersize=2.4, linewidth=1.1,
                     label="Mean", zorder=3)
        ax_mean.axhline(TARGET_FORCE, color="red", ls="--", lw=1.1,
                        label=f"Target ({TARGET_FORCE:g} N)")
        ax_mean.set_xlabel("Strip number", fontsize=STATISTICS_FONT_SIZE)
        ax_mean.set_ylabel("Compaction force (N)", fontsize=STATISTICS_FONT_SIZE)
        ax_mean.set_xticks(ticks)
        ax_mean.set_xlim(min(strips) - 1, max(strips) + 1)
        ax_mean.tick_params(axis="both", labelsize=STATISTICS_FONT_SIZE)
        ax_mean.grid(alpha=0.2)
        ax_mean.legend(fontsize=10, loc="best", frameon=False, ncol=2)
        fig_mean.tight_layout(pad=0.7)
        mean_base = os.path.join(save_folder,
                                 f"Layer_{layer_no}_Force_Min_Max_Mean_SD")
        if SAVE_PNG:
            fig_mean.savefig(mean_base + ".png", dpi=DPI, bbox_inches="tight")
        if SAVE_PDF:
            fig_mean.savefig(mean_base + ".pdf", bbox_inches="tight")
        plt.show()
        plt.close(fig_mean)

        # Figure 2: Standalone standard-deviation bar chart.
        fig_std, ax_std = plt.subplots(figsize=STD_FIG_SIZE)
        ax_std.bar(strips, stds, color="steelblue", width=0.8)
        ax_std.set_xlabel("Strip number", fontsize=STATISTICS_FONT_SIZE)
        ax_std.set_ylabel("Standard deviation (N)", fontsize=STATISTICS_FONT_SIZE)
        ax_std.set_xticks(ticks)
        ax_std.set_xlim(min(strips) - 1, max(strips) + 1)

        # Optional fixed SD Y-axis range and tick spacing.
        if STD_Y_LIM is not None:
            sd_y_min, sd_y_max = STD_Y_LIM
            if sd_y_min < 0 or sd_y_max <= sd_y_min:
                raise ValueError("STD_Y_LIM must be (min, max) with 0 <= min < max.")
            ax_std.set_ylim(sd_y_min, sd_y_max)
            if np.isfinite(stds).any() and np.nanmax(stds) > sd_y_max:
                print(f"WARNING: Layer {layer_no} max SD "
                      f"({np.nanmax(stds):.2f} N) exceeds SD_Y_LIM upper "
                      f"bound ({sd_y_max:g} N); bars may be clipped.")
        if STD_Y_TICK_STEP is not None:
            if STD_Y_TICK_STEP <= 0:
                raise ValueError("STD_Y_TICK_STEP must be positive.")
            ylo, yhi = ax_std.get_ylim()
            tick_start = np.ceil(ylo / STD_Y_TICK_STEP) * STD_Y_TICK_STEP
            ax_std.set_yticks(np.arange(tick_start, yhi + 1e-9, STD_Y_TICK_STEP))

        ax_std.tick_params(axis="both", labelsize=STATISTICS_FONT_SIZE)
        ax_std.grid(axis="y", alpha=0.2)
        fig_std.tight_layout(pad=0.7)
        std_base = os.path.join(save_folder,
                                f"Layer_{layer_no}_Force_Standard_Deviation")
        if SAVE_PNG:
            fig_std.savefig(std_base + ".png", dpi=DPI, bbox_inches="tight")
        if SAVE_PDF:
            fig_std.savefig(std_base + ".pdf", bbox_inches="tight")
        plt.show()
        plt.close(fig_std)

print("Finished 3D plot, force statistics and standalone statistics plots.")

