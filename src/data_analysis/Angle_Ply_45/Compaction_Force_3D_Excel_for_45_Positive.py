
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

folder = (
    r"C:\Users\mdprinc\OneDrive - Oklahoma A and M System\Desktop\Fall_2026\Research_CRAFT\11_10_2026_Force_Data_Analysis\Angle_Ply_45\Updated_File_And_Data\Layer_3"

)

excel_file = os.path.join(
    folder,
    "Layer_3.xlsx"
)

save_folder = os.path.join(folder, "11_25_2026_3D_Force_Plots_45_layer_3")
os.makedirs(save_folder, exist_ok=True)


excel_file = (
    r"C:\UsersC:\Users\Folder_name\File_Name\Layer_Name.xlsx"

)

save_folder = (
    r"C:\Users\Folder_name\File_Name"
)

# ============================================================
# 2. USER SETTINGS
# ============================================================

TARGET_FORCE = 80.0

# Keep the original coordinate mapping
USE_RELATIVE_XY = True
SWAP_ROBOT_XY = True

# Manual axis limits
X_LIM = (0, 220)      # Mold X, mm
Y_LIM = (-10, 300)      # Mold Y, mm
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
STRIP_LABEL_Z = 100.0  # N, label height above 80 N target plane
STRIP_LABEL_POSITION = 0.15  # 0 = low-Y end, 1 = high-Y end
STRIP_LABEL_X_SHIFT = -10.0  # mm: positive moves labels along +plot X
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
# FORCE STATISTICS AND SEPARATE FIGURES
# ============================================================
STD_DDOF = 0                 # 0: population SD; 1: sample SD
SAVE_STATISTICS_EXCEL = True
SAVE_STATISTICS_PLOTS = True
MEAN_FIG_SIZE = (4, 3)       # inches
STD_FIG_SIZE = (4, 3)        # inches
STATISTICS_TICKS = [1, 4, 10, 15, 20, 25, 30, 35, 40, 45]
STATISTICS_FONT_SIZE = 12

# Standalone standard-deviation chart Y-axis settings.
# Set STD_Y_LIM = None for automatic limits.
STD_Y_LIM = (0, 10)          # N
STD_Y_TICK_STEP = 2          # N; None = automatic tick spacing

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
# 24. COMPACTION-FORCE STATISTICS BY STRIP AND WHOLE LAYER
# ============================================================
# Force statistics are derived from the unchanged Excel Force_N values.
# The plot orientation and coordinate mapping do not affect statistics.
# If a source workbook includes estimated strips, their values are also
# included; distinguish these from experimental measurements in a paper.
statistics_rows = []
for (layer_no, strip_no), group in df.groupby(["Layer", "Strip"], sort=True):
    force = group["Force_N"].to_numpy(dtype=float)
    statistics_rows.append({
        "Layer": int(layer_no),
        "Strip": int(strip_no),
        "Samples": len(force),
        "Min_Force_N": float(np.min(force)),
        "Max_Force_N": float(np.max(force)),
        "Mean_Force_N": float(np.mean(force)),
        "Std_Force_N": float(np.std(force, ddof=STD_DDOF))
            if len(force) > STD_DDOF else np.nan,
    })

stats_df = pd.DataFrame(statistics_rows)
overall_force = df["Force_N"].to_numpy(dtype=float)
overall_df = pd.DataFrame([{
    "Samples": len(overall_force),
    "Min_Force_N": float(np.min(overall_force)),
    "Max_Force_N": float(np.max(overall_force)),
    "Mean_Force_N": float(np.mean(overall_force)),
    "Std_Force_N": float(np.std(overall_force, ddof=STD_DDOF)),
    "Target_Force_N": TARGET_FORCE,
    "Mean_Error_N": float(np.mean(overall_force) - TARGET_FORCE),
    "RMSE_From_Target_N": float(np.sqrt(np.mean((overall_force - TARGET_FORCE)**2))),
}])

print("\n" + "=" * 65)
print("STRIP-BY-STRIP FORCE STATISTICS")
print(stats_df.round(3).to_string(index=False))
print("\nOVERALL FORCE STATISTICS (weighted by measured sample count)")
print(overall_df.round(3).to_string(index=False))

if SAVE_STATISTICS_EXCEL:
    stats_file = os.path.join(save_folder, "Compaction_Force_Statistics.xlsx")
    with pd.ExcelWriter(stats_file, engine="openpyxl") as writer:
        stats_df.to_excel(writer, sheet_name="By_Strip", index=False)
        overall_df.to_excel(writer, sheet_name="Overall", index=False)
    print("Saved statistics Excel:", stats_file)

# ============================================================
# 25. TWO SEPARATE 4 x 3 INCH STATISTICS FIGURES
# ============================================================
if SAVE_STATISTICS_PLOTS:
    for layer_no, part in stats_df.groupby("Layer", sort=True):
        part = part.sort_values("Strip")
        strips = part["Strip"].to_numpy(dtype=int)
        mins = part["Min_Force_N"].to_numpy(dtype=float)
        maxs = part["Max_Force_N"].to_numpy(dtype=float)
        means = part["Mean_Force_N"].to_numpy(dtype=float)
        stds = part["Std_Force_N"].to_numpy(dtype=float)
        # All strips plotted; only these chosen tick labels are shown.
        tick_numbers = [v for v in STATISTICS_TICKS if v in set(strips)]
        if not tick_numbers:
            tick_numbers = strips[::max(1, len(strips)//10)].tolist()

        # Figure 1: min/max range, mean and mean +/- 1 SD.
        fig_mean, ax_mean = plt.subplots(figsize=MEAN_FIG_SIZE)
        ax_mean.vlines(strips, mins, maxs, color="0.72", linewidth=1.2,
                       label="Min–max", zorder=1)
        ax_mean.fill_between(strips, means-stds, means+stds,
                             color="teal", alpha=0.18, label="Mean ± SD", zorder=2)
        ax_mean.plot(strips, means, "o-", color="teal", markersize=2.4,
                     linewidth=1.1, label="Mean", zorder=3)
        ax_mean.axhline(TARGET_FORCE, color="red", linestyle="--", linewidth=1.1,
                        label=f"Target ({TARGET_FORCE:g} N)")
        ax_mean.set_xlabel("Strip number", fontsize=STATISTICS_FONT_SIZE)
        ax_mean.set_ylabel("Compaction force (N)", fontsize=STATISTICS_FONT_SIZE)
        ax_mean.set_xticks(tick_numbers)
        ax_mean.set_xlim(min(strips)-1, max(strips)+1)
        ax_mean.tick_params(axis="both", labelsize=STATISTICS_FONT_SIZE)
        ax_mean.grid(alpha=0.2)
        ax_mean.legend(fontsize=10, loc="best", ncol=2, frameon=False)
        fig_mean.tight_layout(pad=0.7)
        mean_base = os.path.join(save_folder, f"Layer_{int(layer_no)}_Force_Min_Max_Mean_SD")
        if SAVE_PNG:
            fig_mean.savefig(mean_base + ".png", dpi=DPI, bbox_inches="tight")
        if SAVE_PDF:
            fig_mean.savefig(mean_base + ".pdf", bbox_inches="tight")
        plt.show()
        plt.close(fig_mean)

        # Figure 2: standard deviation alone, with adjustable Y axis.
        fig_std, ax_std = plt.subplots(figsize=STD_FIG_SIZE)
        ax_std.bar(strips, stds, width=0.8, color="steelblue")
        ax_std.set_xlabel("Strip number", fontsize=STATISTICS_FONT_SIZE)
        ax_std.set_ylabel("Standard deviation (N)", fontsize=STATISTICS_FONT_SIZE)
        ax_std.set_xticks(tick_numbers)
        ax_std.set_xlim(min(strips)-1, max(strips)+1)
        ax_std.tick_params(axis="both", labelsize=STATISTICS_FONT_SIZE)
        ax_std.grid(axis="y", alpha=0.2)

        if STD_Y_LIM is not None:
            sd_min, sd_max = STD_Y_LIM
            if sd_max <= sd_min:
                raise ValueError("STD_Y_LIM upper bound must exceed lower bound")
            if np.nanmax(stds) > sd_max or np.nanmin(stds) < sd_min:
                print(f"WARNING: Layer {int(layer_no)} SD data exceeds "
                      f"selected Y range {STD_Y_LIM}; some bars may be clipped.")
            ax_std.set_ylim(sd_min, sd_max)
            if STD_Y_TICK_STEP is not None:
                if STD_Y_TICK_STEP <= 0:
                    raise ValueError("STD_Y_TICK_STEP must be positive")
                ax_std.set_yticks(np.arange(sd_min, sd_max + 1e-9, STD_Y_TICK_STEP))
        elif STD_Y_TICK_STEP is not None:
            if STD_Y_TICK_STEP <= 0:
                raise ValueError("STD_Y_TICK_STEP must be positive")
            _, auto_max = ax_std.get_ylim()
            # Round upper limit up to ensure the top tick covers all values.
            top = np.ceil(auto_max / STD_Y_TICK_STEP) * STD_Y_TICK_STEP
            ax_std.set_yticks(np.arange(0, top + STD_Y_TICK_STEP/2, STD_Y_TICK_STEP))
            ax_std.set_ylim(0, top)

        fig_std.tight_layout(pad=0.7)
        std_base = os.path.join(save_folder, f"Layer_{int(layer_no)}_Force_Standard_Deviation")
        if SAVE_PNG:
            fig_std.savefig(std_base + ".png", dpi=DPI, bbox_inches="tight")
        if SAVE_PDF:
            fig_std.savefig(std_base + ".pdf", bbox_inches="tight")
        plt.show()
        plt.close(fig_std)

print("Finished all 3D and force-statistics plots.")
