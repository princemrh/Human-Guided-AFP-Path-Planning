"""Extract time and TCP pose data from a recorded reference path.

Reads the original reference path JSON file and exports the time and six
TCP pose components (x, y, z, rx, ry, rz) to a separate JSON file.
Joint configurations and force/torque data are excluded.

Before running, replace the input file path with the location of your
recorded reference path JSON file.
"""

import json
from pathlib import Path

# ============================================================
# INPUT JSON FILE
# ============================================================
input_file = Path(
    r"path/to/recorded_reference_path.json"
)

# ============================================================
# OUTPUT JSON FILE
# ============================================================
output_file = input_file.parent / f"{input_file.stem}_time_pose_only.json"

# ============================================================
# READ ORIGINAL JSON
# ============================================================
with open(input_file, "r") as f:
    records = json.load(f)

# ============================================================
# EXTRACT TIME + POSE ONLY
# ============================================================
output_data = []

for record in records:

    pose = record["pose"]

    output_data.append({
        "time": record["time"],
        "x": pose[0],
        "y": pose[1],
        "z": pose[2],
        "rx": pose[3],
        "ry": pose[4],
        "rz": pose[5]
    })

# ============================================================
# SAVE NEW JSON
# ============================================================
with open(output_file, "w") as f:
    json.dump(output_data, f, indent=4)

print("Done!")
print(f"Number of poses extracted: {len(output_data)}")
print(f"Output file: {output_file}")
