"""Force-controlled robotic automated fiber placement (AFP).

Execute predefined straight or curved tow trajectories with tangent-based
path tracking, full TCP orientation control, force-controlled compaction,
synchronized feeding/cutting, and experimental data recording.

The controller assumes placement in the robot base XY plane with Z contact
approach. Motion, I/O and force settings are specific to the experimental
work cell. Review and validate them before running on physical hardware.
"""

import json
import math
import socket
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface



# Robot connection
# Set True only after reviewing work-cell settings and completing safe validation.
WORKCELL_SETTINGS_REVIEWED = False
ROBOT_IP = "YOUR_ROBOT_IP"
SECONDARY_CLIENT_PORT = 30002
SECONDARY_SOCKET_TIMEOUT = 1.0
ENSURE_ANALOG_OUTPUT_VOLTAGE_DOMAIN = True


# Input and output paths
BASE_DIR = Path(__file__).resolve().parent
TOW_POSE_FOLDER = BASE_DIR / "input" / "tow_poses"
# Read one JSON per tow, in natural filename order.
POSE_FILE_PATTERN = '*.json'
OUTPUT_LOG_FILE = BASE_DIR / "output" / "placement_log.json"


# Placement groups are independent of fiber orientation. The logging axis is
# retained only to preserve the legacy signed velocity component in the JSON.
PLACEMENT_SEQUENCE = ["TOW"]
PLACEMENT_CONFIGS = {
    "TOW": {
        "pose_folder": TOW_POSE_FOLDER,
        "velocity_log_axis": "X",
        "tow_offset_axis": "x",
        "tow_offset_m": 0.0,
    },
}


def build_placement_courses():
    """Build an ordered list of tow placement groups from the configuration."""
    courses = []
    group_counts = {}
    for step_index, group_token in enumerate(PLACEMENT_SEQUENCE, start=1):
        group = str(group_token).upper().strip()
        if group not in PLACEMENT_CONFIGS:
            raise ValueError(f"Unknown placement group: {group!r}")
        group_counts[group] = group_counts.get(group, 0) + 1
        cfg = PLACEMENT_CONFIGS[group].copy()
        cfg["group"] = group
        cfg["name"] = f"Step_{step_index:02d}_{group}_group_{group_counts[group]:02d}"
        cfg["sequence_step"] = step_index
        cfg["group_index"] = group_counts[group]
        courses.append(cfg)
    if not courses:
        raise ValueError("PLACEMENT_SEQUENCE must contain at least one placement group.")
    return courses


COURSES = build_placement_courses()


# Logging
SAVE_OUTPUT_AFTER_EACH_TOW = True


# AFP head and I/O
PISTON_DO = 0
PISTON_ON_STATE = True
PISTON_SETTLE_TIME = 0.5
CUTTER_DO = 2
FEED_DO = 3
SERVO_DO_1 = 4
SERVO_DO_2 = 5
AO_DC = 0
AO_SERVO = 1
# Normalized analog output ratio (0–1), not volts.
RUN_V_SERVO = 0.18
# Normalized analog output ratio (0–1), not volts.
RUN_V_DC = 0.15


# Tow feeding and cutting
CUT_DWELL_S = 1.0
# Settling delay; does not verify that motors have physically stopped.
SETTLE_BEFORE_CUT_S = 1.1
CUTTER_RETRACT_WAIT_S = 1.0
PREFEED_AFTER_TOW_S = 1.5
# Cutter-to-nip distance [m]; cut this far before the imported endpoint.
CUTTER_TO_NIP_M = 0.06


# Home and robot motion
# Robot-specific joint coordinates [rad]; verify for the work cell.
HOME_JOINTS = [-1.9681, -1.9395, -0.904, -1.8558, 1.5694, -0.398]
LIFT_AFTER_RUN = 0.08
HOME_SPEED = 0.5
HOME_ACCEL = 1.0
# Base-frame X translation [m].
PATH_X_SHIFT_M = 0.0
# Base-frame Y translation [m]; experimental setup-specific offset.
PATH_Y_SHIFT_M = 0.038
START_LIFT = 0.08
MOVE_START_SPEED = 0.35
MOVE_START_ACCEL = 0.7
# Nominal placement speed [m/s].
PATH_SPEED = 0.08
PATH_ACCEL = 0.3
# Requested command-loop interval [s], not a guaranteed sample period.
CMD_DT = 0.012
SPEED_TIME = 0.12
MOTOR_START_DELAY_S = 0.5


# Trajectory processing
DOWNSAMPLE = 1
PATH_POINT_SPACING = 0.0015
SMOOTH_WINDOW = 25


# Path tracking
TANGENT_LOOKAHEAD_DISTANCE_M = 0.01
CLOSEST_SEARCH_BACK_POINTS = 25
CLOSEST_SEARCH_FORWARD_POINTS = 120
CROSS_TRACK_GAIN = 0.65
MAX_CROSS_TRACK_SPEED = 0.005
CROSS_TRACK_DEADBAND = 0.0015
VEL_FILTER_ALPHA = 0.1
SPEED_RAMP_TIME = 0.75


# Endpoint protection
# XY endpoint tolerance [m].
END_TOLERANCE = 0.005
END_SLOWDOWN_DISTANCE_M = 0.05
# Planning deceleration estimate [m/s²].
END_BRAKE_ACCEL_MPS2 = 0.12
# Maximum accepted endpoint-plane overshoot [m].
END_MAX_OVERSHOOT_M = 0.003
END_MAX_LATERAL_ERROR_M = 0.008
END_APPROACH_TIMEOUT_S = 25.0
END_MIN_COMMAND_MPS = 0.004
END_SLOWDOWN_START_PAD_M = 0.008


# TCP orientation control
USE_FULL_ORIENTATION_FOLLOWING = True
ROT_GAIN = 2.5
# Angular velocity limit [rad/s].
ROT_MAX_SPEED = 0.6
ROT_DEADBAND = np.deg2rad(0.2)
ROT_FILTER_ALPHA = 0.15
ORIENTATION_LOOKAHEAD_DISTANCE_M = 0.006


# Contact approach
PRE_CONTACT_GAP = 0.002
PRE_CONTACT_MOVE_SPEED = 0.05
PRE_CONTACT_MOVE_ACCEL = 0.08
APPROACH_DIRECTION = -1
APPROACH_SPEED = 0.002
APPROACH_ACCEL = 0.005
# Contact threshold [N] in the original experiment.
CONTACT_FORCE_THRESHOLD = 5.0
MAX_APPROACH_DISTANCE = 0.05


# Compaction force control
# Target compaction force [N].
TARGET_FORCE = 80.0
FORCE_TYPE = 2
SELECTION_VECTOR = [0, 0, 1, 0, 0, 0]
WRENCH = [0.0, 0.0, TARGET_FORCE, 0.0, 0.0, 0.0]
# UR force-mode limits; verify frame and axis conventions.
FORCE_LIMITS = [0.03, 0.03, 0.015, 0.05, 0.05, 0.05]
FORCE_TOLERANCE = 5.0
FORCE_SETTLE_TIMEOUT = 30.0
FORCE_STABLE_TIME = 1.0
MAX_FORCE_ALLOWED = 150.0
RECONTACT_DROP_FORCE = 0.6 * TARGET_FORCE
OVER_FORCE = TARGET_FORCE + 30.0
REAPPROACH_STEP = 0.003
BACKOFF_STEP = 0.004
TOOL_REL_SPEED = 0.02
FZ_FILTER_ALPHA = 0.2


fz_filtered_global = None


# General helpers

def vec_len3(v):
    return math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)


def reset_force_filter():
    global fz_filtered_global
    fz_filtered_global = None


def clamp(value, low, high):
    return max(low, min(high, value))


def limit_vector_norm(vec, max_norm):
    vec = np.array(vec, dtype=float)
    n = float(np.linalg.norm(vec))
    if n < 1e-12:
        return vec
    if n > max_norm:
        return vec * (max_norm / n)
    return vec


def make_json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    return obj


def natural_sort_key(path_obj):
    """Sort filenames naturally so Tow_2 comes before Tow_10."""
    import re
    name = Path(path_obj).name
    return [int(text) if text.isdigit() else text.lower() for text in re.split('(\\d+)', name)]


def find_pose_json_files(folder_path, pattern=POSE_FILE_PATTERN):
    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise FileNotFoundError(f'Pose folder not found: {folder_path}')
    if not folder_path.is_dir():
        raise NotADirectoryError(f'Pose folder path is not a directory: {folder_path}')
    files = [p for p in folder_path.glob(pattern) if p.is_file() and (not p.name.startswith('.')) and (not p.name.lower().endswith('.tmp'))]
    files = sorted(files, key=natural_sort_key)
    if not files:
        raise FileNotFoundError(f'No JSON pose files found in {folder_path} using pattern {pattern!r}')
    return files


RUN_START_WALL_TIME = time.strftime('%Y-%m-%d %H:%M:%S')


RUN_START_EPOCH = time.time()


# JSON logging

def save_json_atomic(file_path, payload):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = file_path.with_suffix(file_path.suffix + '.tmp')
    with open(tmp_path, 'w') as f:
        json.dump(make_json_safe(payload), f, indent=4)
    tmp_path.replace(file_path)


def log_event(event_type, **info):
    print(f'[EVENT] {event_type}: {info}')


def build_run_summary(status, log_data, **extra):
    summary = {
        'status': str(status),
        'robot_ip': ROBOT_IP,
        'run_start_wall_time': RUN_START_WALL_TIME,
        'run_elapsed_s': float(time.time() - RUN_START_EPOCH),
        'target_force_N': float(TARGET_FORCE),
        'placement_sequence': [course['velocity_log_axis'] for course in COURSES],
        'placement_groups': PLACEMENT_SEQUENCE,
        'data_count': int(len(log_data)),
        'data': log_data,
    }
    summary.update(make_json_safe(extra))
    return summary


def save_progress_log(log_data, status='running', **extra):
    payload = build_run_summary(status, log_data, **extra)
    save_json_atomic(OUTPUT_LOG_FILE, payload)
    print(f'Saved log to: {OUTPUT_LOG_FILE} | points={len(log_data)} | status={status}')


def save_checkpoint(log_data, status='running', **extra):
    if SAVE_OUTPUT_AFTER_EACH_TOW:
        save_progress_log(log_data, status=status, **extra)


def append_point_log(log_data, point_record):
    log_data.append(make_json_safe(point_record))


# Trajectory preparation

def load_pose_trajectory(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f'Pose file not found: {file_path}')
    with open(file_path, 'r') as f:
        data = json.load(f)
    pose_list = []
    for item in data:
        if 'pose' in item and len(item['pose']) == 6:
            pose_list.append(item['pose'])
        elif all((k in item for k in ['x', 'y', 'z', 'rx', 'ry', 'rz'])):
            pose_list.append([item['x'], item['y'], item['z'], item['rx'], item['ry'], item['rz']])
    pose_array = np.array(pose_list, dtype=float)
    if len(pose_array) < 2:
        raise ValueError('Pose file does not contain enough pose points. Use calibrated pose JSON, not only joint-angle JSON.')
    return pose_array


def resample_pose_path_by_distance(pose_path, spacing_m=0.002):
    pose_path = np.array(pose_path, dtype=float)
    if len(pose_path) < 2:
        return pose_path
    xy = pose_path[:, :2]
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.insert(np.cumsum(ds), 0, 0.0)
    keep = np.concatenate(([True], np.diff(s) > 1e-09))
    pose_path = pose_path[keep]
    s = s[keep]
    if len(pose_path) < 2:
        return pose_path
    if s[-1] < spacing_m:
        return pose_path
    s_new = np.arange(0.0, s[-1], spacing_m)
    if len(s_new) == 0 or s_new[-1] < s[-1]:
        s_new = np.append(s_new, s[-1])
    new_path = np.zeros((len(s_new), 6), dtype=float)
    for j in range(3):
        new_path[:, j] = np.interp(s_new, s, pose_path[:, j])
    # Interpolate complete UR rotation vectors with SLERP.
    original_rotations = Rotation.from_rotvec(pose_path[:, 3:6])
    slerp = Slerp(s, original_rotations)
    interpolated_rotations = slerp(s_new)
    new_path[:, 3:6] = interpolated_rotations.as_rotvec()
    # Preserve exact endpoint orientations.
    new_path[0, 3:6] = pose_path[0, 3:6]
    new_path[-1, 3:6] = pose_path[-1, 3:6]
    return new_path


def smooth_pose_path(pose_array, window=11):
    pose_array = np.array(pose_array, dtype=float)
    if window < 3 or len(pose_array) < 3:
        return pose_array
    if window % 2 == 0:
        window += 1
    if window >= len(pose_array):
        window = len(pose_array) - 1
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return pose_array
    pose_smooth = pose_array.copy()
    half = window // 2
    kernel = np.ones(window) / window
    for j in range(3):
        padded = np.pad(pose_array[:, j], (half, half), mode='edge')
        pose_smooth[:, j] = np.convolve(padded, kernel, mode='valid')
    # Smooth position only; do not average rotation-vector components.
    pose_smooth[:, 3:6] = pose_array[:, 3:6]
    pose_smooth[0, :] = pose_array[0, :]
    pose_smooth[-1, :] = pose_array[-1, :]
    return pose_smooth


def calculate_full_orientation_velocity(current_rotvec, target_rotvec, previous_omega):
    """Compute base-frame angular velocity [rad/s] and orientation error [deg] from UR rotation vectors."""
    current_rotvec = np.asarray(current_rotvec, dtype=float)
    target_rotvec = np.asarray(target_rotvec, dtype=float)
    previous_omega = np.asarray(previous_omega, dtype=float)
    R_current = Rotation.from_rotvec(current_rotvec).as_matrix()
    R_target = Rotation.from_rotvec(target_rotvec).as_matrix()
    # Base-frame orientation error: R_error @ R_current = R_target.
    R_error = R_target @ R_current.T
    rotvec_error = Rotation.from_matrix(R_error).as_rotvec()
    error_angle = float(np.linalg.norm(rotvec_error))
    orientation_error_deg = np.rad2deg(error_angle)
    if error_angle < ROT_DEADBAND:
        omega_raw = np.zeros(3, dtype=float)
    else:
        omega_raw = ROT_GAIN * rotvec_error
    omega_raw = limit_vector_norm(omega_raw, ROT_MAX_SPEED)
    omega_cmd = ROT_FILTER_ALPHA * omega_raw + (1.0 - ROT_FILTER_ALPHA) * previous_omega
    return (omega_cmd, orientation_error_deg)


def axis_to_index(axis):
    axis = str(axis).lower().strip()
    if axis == 'x':
        return 0
    if axis == 'y':
        return 1
    if axis == 'z':
        return 2
    raise ValueError(f"Unsupported axis: {axis}. Use 'x', 'y', or 'z'.")


def apply_axis_offset(pose_path, axis, offset_m):
    offset_path = pose_path.copy()
    offset_path[:, axis_to_index(axis)] += float(offset_m)
    return offset_path


def load_and_prepare_pose_path(file_path):
    pose_path = load_pose_trajectory(file_path)
    print(f'Original pose points loaded: {len(pose_path)}')
    pose_path = pose_path[::DOWNSAMPLE]
    pose_path = resample_pose_path_by_distance(pose_path, spacing_m=PATH_POINT_SPACING)
    pose_path = smooth_pose_path(pose_path, window=SMOOTH_WINDOW)
    original_start_x = float(pose_path[0, 0])
    original_start_y = float(pose_path[0, 1])
    pose_path[:, 0] += PATH_X_SHIFT_M
    pose_path[:, 1] += PATH_Y_SHIFT_M
    shifted_start_y = float(pose_path[0, 1])
    print(f'Applied global X path shift: {PATH_X_SHIFT_M * 1000.0:+.1f} mm')
    print(f'Start X before / after shift: {original_start_x:.6f} / {pose_path[0, 0]:.6f} m')
    print(f'Applied global Y path shift: {PATH_Y_SHIFT_M * 1000.0:+.1f} mm')
    print(f'Start Y before shift: {original_start_y:.6f} m')
    print(f'Start Y after shift : {shifted_start_y:.6f} m')
    print(f'Pose points after resampling/smoothing: {len(pose_path)}')
    return pose_path


# Path geometry and tracking

def compute_cumulative_xy_distance(pose_path):
    xy = np.array(pose_path[:, :2], dtype=float)
    if len(xy) < 2:
        return np.zeros(len(xy), dtype=float)
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.insert(np.cumsum(ds), 0, 0.0)
    return s


def find_closest_path_index(current_xy, path_xy, previous_index):
    n = len(path_xy)
    i0 = max(0, int(previous_index) - CLOSEST_SEARCH_BACK_POINTS)
    i1 = min(n, int(previous_index) + CLOSEST_SEARCH_FORWARD_POINTS)
    if i1 <= i0 + 1:
        i0 = 0
        i1 = n
    local = path_xy[i0:i1]
    diff = local - current_xy.reshape(1, 2)
    dist2 = np.sum(diff * diff, axis=1)
    return i0 + int(np.argmin(dist2))


def index_at_distance(cumulative_s, target_s):
    idx = int(np.searchsorted(cumulative_s, target_s, side='left'))
    return max(0, min(idx, len(cumulative_s) - 1))


def get_tangent_unit(path_xy, cumulative_s, closest_index):
    current_s = cumulative_s[closest_index]
    ahead_s = current_s + TANGENT_LOOKAHEAD_DISTANCE_M
    ahead_index = index_at_distance(cumulative_s, ahead_s)
    if ahead_index <= closest_index:
        ahead_index = min(closest_index + 1, len(path_xy) - 1)
    tangent = path_xy[ahead_index] - path_xy[closest_index]
    if np.linalg.norm(tangent) < 1e-09:
        if closest_index > 0:
            tangent = path_xy[closest_index] - path_xy[closest_index - 1]
        else:
            tangent = path_xy[min(1, len(path_xy) - 1)] - path_xy[0]
    n = np.linalg.norm(tangent)
    if n < 1e-09:
        return np.array([1.0, 0.0], dtype=float)
    return tangent / n


def compute_cross_track_correction(current_xy, closest_xy, tangent_unit):
    error_xy = closest_xy - current_xy
    along_error = float(np.dot(error_xy, tangent_unit))
    lateral_error = error_xy - along_error * tangent_unit
    lateral_norm = float(np.linalg.norm(lateral_error))
    if lateral_norm < CROSS_TRACK_DEADBAND:
        return (np.array([0.0, 0.0], dtype=float), lateral_norm)
    correction = CROSS_TRACK_GAIN * lateral_error
    correction = limit_vector_norm(correction, MAX_CROSS_TRACK_SPEED)
    return (correction, lateral_norm)


# Force and velocity feedback

def get_fz(rtde_r):
    global fz_filtered_global
    force = rtde_r.getActualTCPForce()
    fz_raw = force[2]
    if fz_filtered_global is None:
        fz_filtered_global = fz_raw
    else:
        fz_filtered_global = FZ_FILTER_ALPHA * fz_raw + (1.0 - FZ_FILTER_ALPHA) * fz_filtered_global
    return (fz_filtered_global, force)


def get_actual_tcp_velocity(rtde_r):
    try:
        return rtde_r.getActualTCPSpeed()
    except Exception as e:
        print('Actual TCP speed read warning:', e)
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def get_direction_axis_index(placement_direction):
    d = str(placement_direction).upper().strip()
    if d == 'X':
        return 0
    if d in ('Y', '90'):
        return 1
    raise ValueError(f'Unsupported placement direction for velocity logging: {placement_direction}')


def select_direction_velocity(velocity_vector, placement_direction):
    axis_index = get_direction_axis_index(placement_direction)
    return float(velocity_vector[axis_index])


# Secondary-client URScript I/O

def bool_to_urscript(value):
    return 'True' if bool(value) else 'False'


def clamp0_1(v):
    return max(0.0, min(1.0, float(v)))


def send_secondary_urscript(script, host=ROBOT_IP, port=SECONDARY_CLIENT_PORT):
    if not script.endswith('\n'):
        script += '\n'
    with socket.create_connection((host, port), timeout=SECONDARY_SOCKET_TIMEOUT) as s:
        s.settimeout(SECONDARY_SOCKET_TIMEOUT)
        s.sendall(script.encode('ascii'))
        try:
            s.recv(128)
        except socket.timeout:
            pass
        except Exception:
            pass


def send_secondary_io_lines(lines):
    if isinstance(lines, str):
        lines = [lines]
    script_lines = ['sec pc_io_cmd():']
    for line in lines:
        script_lines.append(f'  {line}')
    script_lines.append('end')
    send_secondary_urscript('\n'.join(script_lines) + '\n')


def send_secondary_io_line(line):
    send_secondary_io_lines([line])


def set_do(rtde_io, pin, state):
    send_secondary_io_line(f'set_standard_digital_out({int(pin)}, {bool_to_urscript(state)})')


def configure_analog_output_domains():
    if not ENSURE_ANALOG_OUTPUT_VOLTAGE_DOMAIN:
        return
    send_secondary_io_lines([
        f'set_analog_outputdomain({int(AO_DC)}, 1)',
        f'set_analog_outputdomain({int(AO_SERVO)}, 1)',
    ])
    time.sleep(0.1)


def set_standard_analog_ratio(channel, ratio):
    relative_value = clamp0_1(ratio)
    send_secondary_io_line(f'set_standard_analog_out({int(channel)}, {relative_value:.6f})')


# Piston control

def piston_on(rtde_io):
    print('Turning piston ON...')
    set_do(rtde_io, PISTON_DO, PISTON_ON_STATE)
    time.sleep(PISTON_SETTLE_TIME)


def piston_off(rtde_io):
    print('Turning piston OFF...')
    set_do(rtde_io, PISTON_DO, not PISTON_ON_STATE)
    time.sleep(PISTON_SETTLE_TIME)


# AFP head control

def cutter_on(rtde_io):
    set_do(rtde_io, CUTTER_DO, True)


def cutter_off(rtde_io):
    set_do(rtde_io, CUTTER_DO, False)


def feed_on(rtde_io):
    set_do(rtde_io, FEED_DO, True)


def feed_off(rtde_io):
    set_do(rtde_io, FEED_DO, False)


def set_servo_voltage(rtde_io, v):
    set_standard_analog_ratio(AO_SERVO, v)


def set_dc_voltage(rtde_io, v):
    set_standard_analog_ratio(AO_DC, v)


def set_run_speeds(rtde_io):
    set_servo_voltage(rtde_io, RUN_V_SERVO)
    set_dc_voltage(rtde_io, RUN_V_DC)


def stop_all_motors(rtde_io):
    send_secondary_io_lines([
        f'set_standard_analog_out({int(AO_SERVO)}, 0.000000)',
        f'set_standard_analog_out({int(AO_DC)}, 0.000000)',
    ])


def afp_head_init(rtde_io):
    print('Initializing AFP head I/O using secondary client...')
    configure_analog_output_domains()
    cutter_off(rtde_io)
    feed_off(rtde_io)
    set_do(rtde_io, SERVO_DO_1, False)
    set_do(rtde_io, SERVO_DO_2, False)
    stop_all_motors(rtde_io)
    time.sleep(0.2)


def do_cut(rtde_io, motors_already_stopped=False):
    print('Preparing to cut tape...')
    if not motors_already_stopped:
        stop_all_motors(rtde_io)
    time.sleep(SETTLE_BEFORE_CUT_S)
    print('Cutter ON...')
    cutter_on(rtde_io)
    time.sleep(CUT_DWELL_S)
    print('Cutter OFF...')
    cutter_off(rtde_io)
    time.sleep(CUTTER_RETRACT_WAIT_S)
    print('Cut completed and cutter retracted.')


def prefeed_tape_sync(rtde_io, duration_s=2.0, servo_v=None, dc_v=None):
    if servo_v is None:
        servo_v = RUN_V_SERVO
    if dc_v is None:
        dc_v = RUN_V_DC
    print(f'Prefeeding tape for {duration_s:.2f} s...')
    set_servo_voltage(rtde_io, servo_v)
    set_dc_voltage(rtde_io, dc_v)
    time.sleep(max(0.0, float(duration_s)))
    stop_all_motors(rtde_io)
    cutter_off(rtde_io)
    print('Prefeed completed.')


# Motion stop routines

def stop_motion_and_force_mode(rtde_c):
    if rtde_c is None:
        return
    try:
        rtde_c.speedStop(0.2)
        time.sleep(0.2)
    except Exception as e:
        print('speedStop warning:', e)
    try:
        rtde_c.forceModeStop()
        time.sleep(0.3)
    except Exception as e:
        print('forceModeStop warning:', e)


def stop_robot_safely(rtde_c):
    if rtde_c is None:
        return
    try:
        rtde_c.speedStop(0.2)
        time.sleep(0.1)
    except Exception:
        pass
    try:
        rtde_c.forceModeStop()
        time.sleep(0.1)
    except Exception:
        pass
    try:
        rtde_c.stopScript()
    except Exception:
        pass


# Contact and force control

def start_force_mode(rtde_c, rtde_r):
    # Use the current TCP pose as the force-mode task frame.
    task_frame = rtde_r.getActualTCPPose()
    rtde_c.forceMode(task_frame, SELECTION_VECTOR, WRENCH, FORCE_TYPE, FORCE_LIMITS)


def move_to_start_pose(rtde_c, pose_start):
    pose_above = pose_start.copy()
    pose_above[2] += START_LIFT
    pose_pre_contact = pose_start.copy()
    pose_pre_contact[2] += PRE_CONTACT_GAP
    print('Moving above start pose...')
    rtde_c.moveL(pose_above.tolist(), MOVE_START_SPEED, MOVE_START_ACCEL)
    time.sleep(0.3)
    print('Moving to pre-contact pose slowly...')
    rtde_c.moveL(pose_pre_contact.tolist(), PRE_CONTACT_MOVE_SPEED, PRE_CONTACT_MOVE_ACCEL)
    time.sleep(0.5)


def lift_after_tow(rtde_c, rtde_r):
    print('Lifting after tow...')
    stop_motion_and_force_mode(rtde_c)
    current_pose = np.array(rtde_r.getActualTCPPose(), dtype=float)
    lift_pose = current_pose.copy()
    lift_pose[2] += START_LIFT
    rtde_c.moveL(lift_pose.tolist(), speed=0.05, acceleration=0.1)
    time.sleep(0.5)


def slow_approach_until_contact(rtde_c, rtde_r):
    print('Starting slow approach until contact...')
    moved_distance = 0.0
    while moved_distance < MAX_APPROACH_DISTANCE:
        fz, force = get_fz(rtde_r)
        print(f'Approach | Fz = {fz:.2f} N | moved = {moved_distance * 1000:.1f} mm')
        if abs(fz) >= CONTACT_FORCE_THRESHOLD:
            print('Contact detected.')
            rtde_c.speedStop(0.2)
            return True
        if abs(fz) > MAX_FORCE_ALLOWED:
            print(f'Force too high during approach: Fz = {fz:.2f} N')
            rtde_c.speedStop(0.2)
            return False
        rtde_c.speedL(
            [0.0, 0.0, APPROACH_DIRECTION * APPROACH_SPEED, 0.0, 0.0, 0.0],
            APPROACH_ACCEL,
            SPEED_TIME,
        )
        time.sleep(CMD_DT)
        moved_distance += APPROACH_SPEED * CMD_DT
    rtde_c.speedStop(0.2)
    print('Contact was not detected within maximum approach distance.')
    print('Check APPROACH_DIRECTION or increase MAX_APPROACH_DISTANCE.')
    return False


def wait_for_target_force(rtde_c, rtde_r):
    print('Waiting for target force...')
    t0 = time.time()
    stable_start = None
    while True:
        now = time.time()
        elapsed = now - t0
        fz, force = get_fz(rtde_r)
        force_error = abs(abs(fz) - abs(TARGET_FORCE))
        start_force_mode(rtde_c, rtde_r)
        print(f'Force settling | Fz = {fz:.2f} N | Target = {TARGET_FORCE:.2f} N | Error = {force_error:.2f} N')
        if abs(fz) > MAX_FORCE_ALLOWED:
            print(f'Force too high during settling: Fz = {fz:.2f} N')
            return False
        if force_error <= FORCE_TOLERANCE:
            if stable_start is None:
                stable_start = now
            if now - stable_start >= FORCE_STABLE_TIME:
                print('Target force reached and stable.')
                return True
        else:
            stable_start = None
        if elapsed > FORCE_SETTLE_TIMEOUT:
            print('Target force was not reached within timeout.')
            print('If force stays near zero, change TARGET_FORCE sign or check contact.')
            return False
        time.sleep(0.02)


def reapproach_if_force_dropped(rtde_c, rtde_r):
    print('Force dropped. Reapproaching surface slowly...')
    t_needed = REAPPROACH_STEP / TOOL_REL_SPEED
    t_elapsed = 0.0
    while t_elapsed < t_needed:
        rtde_c.speedL(
            [0.0, 0.0, APPROACH_DIRECTION * TOOL_REL_SPEED, 0.0, 0.0, 0.0],
            0.05,
            SPEED_TIME,
        )
        time.sleep(CMD_DT)
        t_elapsed += CMD_DT
        fz, force = get_fz(rtde_r)
        if abs(fz) >= abs(TARGET_FORCE) - FORCE_TOLERANCE:
            break
        if abs(fz) > MAX_FORCE_ALLOWED:
            break
    rtde_c.speedStop(0.2)
    time.sleep(0.05)


def backoff_if_force_high(rtde_c, rtde_r):
    print('Force too high. Backing off slightly...')
    t_needed = BACKOFF_STEP / TOOL_REL_SPEED
    t_elapsed = 0.0
    while t_elapsed < t_needed:
        rtde_c.speedL(
            [0.0, 0.0, -APPROACH_DIRECTION * TOOL_REL_SPEED, 0.0, 0.0, 0.0],
            0.05,
            SPEED_TIME,
        )
        time.sleep(CMD_DT)
        t_elapsed += CMD_DT
        fz, force = get_fz(rtde_r)
        if abs(fz) <= abs(TARGET_FORCE) + FORCE_TOLERANCE:
            break
    rtde_c.speedStop(0.2)
    time.sleep(0.05)


# Force-controlled tow tracking

def follow_path_with_constant_force(
    rtde_c,
    rtde_r,
    rtde_io,
    pose_path,
    course_name,
    placement_direction,
    sequence_step,
    group_index,
    tow_number,
    offset_axis,
    offset_value_m,
):
    """Track XY path tangent and full TCP orientation under force-controlled compaction."""
    log_data = []
    t0 = time.time()
    motion_t0 = time.time()
    print(f'Starting FULL-ORIENTATION path following | course={course_name} | velocity_log_axis={placement_direction} | strip={tow_number}')
    pose_path = np.asarray(pose_path, dtype=float)
    path_xy = np.array(pose_path[:, :2], dtype=float)
    cumulative_s = compute_cumulative_xy_distance(pose_path)
    total_path_length = float(cumulative_s[-1])
    # Derive the endpoint plane from the final path tangent.
    final_tangent = path_xy[-1] - path_xy[-2]
    final_tangent_norm = float(np.linalg.norm(final_tangent))
    if final_tangent_norm < 1e-09:
        raise ValueError('Final two pose points must have distinct XY positions')
    final_tangent = final_tangent / final_tangent_norm
    end_xy = path_xy[-1].copy()
    endpoint_phase_start = None
    endpoint_status = None
    if total_path_length <= CUTTER_TO_NIP_M:
        raise ValueError(f'Imported path is too short for cutter-to-nip offset: path={total_path_length * 1000.0:.2f} mm, offset={CUTTER_TO_NIP_M * 1000.0:.2f} mm')
    # Cut upstream of the imported endpoint, then follow the remaining path.
    cut_target_s = total_path_length - CUTTER_TO_NIP_M
    cut_target_index = index_at_distance(cumulative_s, cut_target_s)
    cut_done = False
    print('\n====================================================')
    print('AUTOMATIC CUT LOCATION')
    print('====================================================')
    print(f'Imported path length : {total_path_length * 1000.0:.2f} mm')
    print(f'Cutter-to-nip offset : {CUTTER_TO_NIP_M * 1000.0:.2f} mm')
    print(f'Cut target distance  : {cut_target_s * 1000.0:.2f} mm')
    print(f'Cut target index     : {cut_target_index}/{len(pose_path) - 1}')
    print(f'Remaining after cut  : {CUTTER_TO_NIP_M * 1000.0:.2f} mm')
    print('====================================================\n')
    last_print_time = time.time()
    motors_started = False
    robot_motion_start_time = None
    prev_cmd_vec = np.zeros(3, dtype=float)
    prev_omega = np.zeros(3, dtype=float)
    closest_index = 0
    last_closest_index = 0
    while True:
        loop_start = time.time()
        current_pose = np.array(rtde_r.getActualTCPPose(), dtype=float)
        current_xyz = current_pose[:3]
        current_xy = current_pose[:2]
        current_rotvec = current_pose[3:6]
        closest_index = find_closest_path_index(
            current_xy=current_xy,
            path_xy=path_xy,
            previous_index=last_closest_index,
        )
        if closest_index < last_closest_index - 3:
            closest_index = last_closest_index
        last_closest_index = closest_index
        closest_xy = path_xy[closest_index]
        end_xy = path_xy[-1]
        distance_to_end = float(np.linalg.norm(end_xy - current_xy))
        current_path_s = float(cumulative_s[closest_index])
        path_remaining = total_path_length - current_path_s
        if not cut_done and closest_index >= cut_target_index:
            print('\n====================================================')
            print('CUT POSITION REACHED')
            print('====================================================')
            print(f'Path progress        : {current_path_s * 1000.0:.2f} mm')
            print(f'Target cut distance  : {cut_target_s * 1000.0:.2f} mm')
            print(f'Remaining path       : {path_remaining * 1000.0:.2f} mm')
            print('Stopping tape feed BEFORE robot braking for cutter...')
            print('====================================================\n')
            # Request feed stop before robot braking; verify physical coast-down separately.
            feed_stop_request_time = time.monotonic()
            tcp_before_stop = np.asarray(rtde_r.getActualTCPPose()[:3], dtype=float)
            stop_all_motors(rtde_io)
            motors_started = False
            rtde_c.speedStop(0.15)
            time.sleep(0.15)
            tcp_after_stop = np.asarray(rtde_r.getActualTCPPose()[:3], dtype=float)
            print(f'TCP displacement while stopping [mm]: {((tcp_after_stop - tcp_before_stop) * 1000.0).round(3).tolist()}')
            print(f'Time since motor stop command: {time.monotonic() - feed_stop_request_time:.3f} s')
            print('WARNING: Motor stop command does not confirm zero roller speed.')
            # Cut only after the configured settling delay.
            do_cut(rtde_io, motors_already_stopped=True)
            # Keep the feed motors off after cutting.
            cut_done = True
            motors_started = False
            prev_cmd_vec[:] = 0.0
            prev_omega[:] = 0.0
            motion_t0 = time.time()
            robot_motion_start_time = None
            print(f'Cut complete. Continuing along imported path for the final {path_remaining * 1000.0:.2f} mm...')
            continue
        # Positive remaining distance is before the final endpoint plane.
        end_delta = end_xy - current_xy
        remaining_along = float(np.dot(end_delta, final_tangent))
        lateral_to_endpoint = float(abs(final_tangent[0] * end_delta[1] - final_tangent[1] * end_delta[0]))
        # Use the endpoint region for convergence protection.
        if remaining_along <= END_SLOWDOWN_DISTANCE_M:
            if endpoint_phase_start is None:
                endpoint_phase_start = time.monotonic()
            if time.monotonic() - endpoint_phase_start > END_APPROACH_TIMEOUT_S:
                rtde_c.speedStop(0.15)
                print(f'[ENDPOINT FAULT] remaining={remaining_along * 1000:.2f} mm, XY error={distance_to_end * 1000:.2f} mm, lateral={lateral_to_endpoint * 1000:.2f} mm')
                raise RuntimeError('Endpoint approach timed out; placement incomplete')
        # Treat excessive overshoot as a fault.
        if remaining_along < -END_MAX_OVERSHOOT_M:
            rtde_c.speedStop(0.15)
            raise RuntimeError(f'Endpoint overshoot: {-remaining_along * 1000:.2f} mm beyond plane')
        if remaining_along <= END_SLOWDOWN_DISTANCE_M and lateral_to_endpoint > END_MAX_LATERAL_ERROR_M:
            rtde_c.speedStop(0.15)
            raise RuntimeError(f'Endpoint lateral deviation: {lateral_to_endpoint * 1000:.2f} mm')
        # Stop at tolerance or plane crossing, and verify the stopped TCP.
        if cut_done and (distance_to_end <= END_TOLERANCE or remaining_along <= 0.0):
            endpoint_status = 'endpoint_tolerance' if distance_to_end <= END_TOLERANCE else 'endpoint_plane'
            rtde_c.speedStop(0.15)
            time.sleep(0.2)
            stopped_xy = np.asarray(rtde_r.getActualTCPPose()[:2], dtype=float)
            stopped_delta = stopped_xy - end_xy
            stopped_along = float(np.dot(stopped_delta, final_tangent))
            print(f'[ENDPOINT] {endpoint_status}; final TCP XY error [mm]: {stopped_delta * 1000.0}; along-track [mm]: {stopped_along * 1000.0:+.2f}')
            if stopped_along > END_MAX_OVERSHOOT_M or np.linalg.norm(stopped_delta) > END_MAX_LATERAL_ERROR_M:
                raise RuntimeError('Stopped TCP exceeds endpoint safety tolerance')
            break
        fz, force = get_fz(rtde_r)
        if abs(fz) > MAX_FORCE_ALLOWED:
            print(f'Emergency stop: force too high. Fz={fz:.2f} N')
            rtde_c.speedStop(0.2)
            stop_all_motors(rtde_io)
            raise RuntimeError('Placement stopped: TCP force exceeded MAX_FORCE_ALLOWED; final prefeed prohibited.')
        if abs(fz) < RECONTACT_DROP_FORCE:
            rtde_c.speedStop(0.2)
            stop_all_motors(rtde_io)
            reapproach_if_force_dropped(rtde_c, rtde_r)
            start_force_mode(rtde_c, rtde_r)
            motors_started = False
            prev_cmd_vec[:] = 0.0
            prev_omega[:] = 0.0
            continue
        if abs(fz) > OVER_FORCE:
            rtde_c.speedStop(0.2)
            stop_all_motors(rtde_io)
            backoff_if_force_high(rtde_c, rtde_r)
            start_force_mode(rtde_c, rtde_r)
            motors_started = False
            prev_cmd_vec[:] = 0.0
            prev_omega[:] = 0.0
            continue
        tangent_unit = get_tangent_unit(
            path_xy=path_xy,
            cumulative_s=cumulative_s,
            closest_index=closest_index,
        )
        cross_correction, lateral_error_norm = compute_cross_track_correction(
            current_xy=current_xy,
            closest_xy=closest_xy,
            tangent_unit=tangent_unit,
        )
        ramp = min(1.0, (time.time() - motion_t0) / SPEED_RAMP_TIME)
        # Limit forward speed with a braking envelope near the endpoint.
        remaining_for_braking = max(0.0, remaining_along - END_TOLERANCE)
        brake_speed = math.sqrt(2.0 * END_BRAKE_ACCEL_MPS2 * max(
            0.0,
            remaining_for_braking - END_SLOWDOWN_START_PAD_M,
        ))
        linear_speed = PATH_SPEED * min(1.0, max(0.0, remaining_along) / END_SLOWDOWN_DISTANCE_M)
        if remaining_along > END_TOLERANCE:
            forward_speed = min(
                PATH_SPEED * ramp,
                max(END_MIN_COMMAND_MPS, min(brake_speed, linear_speed)),
            )
        else:
            forward_speed = 0.0
        cmd_xy_raw = forward_speed * tangent_unit + cross_correction
        cmd_xy_raw = limit_vector_norm(cmd_xy_raw, PATH_SPEED + MAX_CROSS_TRACK_SPEED)
        cmd_vec_raw = np.array([cmd_xy_raw[0], cmd_xy_raw[1], 0.0])
        cmd_vec = VEL_FILTER_ALPHA * cmd_vec_raw + (1.0 - VEL_FILTER_ALPHA) * prev_cmd_vec
        if remaining_along <= END_SLOWDOWN_DISTANCE_M:
            along_cmd = float(np.dot(cmd_vec[:2], final_tangent))
            if along_cmd > forward_speed:
                cmd_vec[:2] -= (along_cmd - forward_speed) * final_tangent
            if remaining_along <= END_TOLERANCE:
                along_cmd = float(np.dot(cmd_vec[:2], final_tangent))
                if along_cmd > 0.0:
                    cmd_vec[:2] -= along_cmd * final_tangent
        prev_cmd_vec = cmd_vec.copy()
        vx = float(cmd_vec[0])
        vy = float(cmd_vec[1])
        vz = 0.0
        target_orientation_s = cumulative_s[closest_index] + ORIENTATION_LOOKAHEAD_DISTANCE_M
        orientation_index = index_at_distance(cumulative_s, target_orientation_s)
        target_rotvec = np.array(pose_path[orientation_index, 3:6], dtype=float)
        if USE_FULL_ORIENTATION_FOLLOWING:
            omega_cmd, orientation_error_deg = calculate_full_orientation_velocity(
                current_rotvec=current_rotvec,
                target_rotvec=target_rotvec,
                previous_omega=prev_omega,
            )
        else:
            omega_cmd = np.zeros(3, dtype=float)
            orientation_error_deg = 0.0
        prev_omega = omega_cmd.copy()
        wx = float(omega_cmd[0])
        wy = float(omega_cmd[1])
        wz = float(omega_cmd[2])
        if robot_motion_start_time is None:
            robot_motion_start_time = time.time()
            print(f'Robot path movement started. Motors start after {MOTOR_START_DELAY_S:.2f} s.')
        rtde_c.speedL([vx, vy, vz, wx, wy, wz], PATH_ACCEL, SPEED_TIME)
        robot_motion_elapsed_s = time.time() - robot_motion_start_time
        if not motors_started and (not cut_done) and (robot_motion_elapsed_s >= MOTOR_START_DELAY_S):
            print('Starting servo and DC motors...')
            set_run_speeds(rtde_io)
            motors_started = True
        actual_q = rtde_r.getActualQ()
        actual_pose = rtde_r.getActualTCPPose()
        actual_force = rtde_r.getActualTCPForce()
        actual_tcp_velocity = get_actual_tcp_velocity(rtde_r)
        cmd_velocity_vector = [vx, vy, vz]
        cmd_direction_velocity = select_direction_velocity(cmd_velocity_vector, placement_direction)
        actual_direction_velocity = select_direction_velocity(
            actual_tcp_velocity,
            placement_direction,
        )
        cmd_speed = vec_len3([vx, vy, vz])
        point_record = {
            'time': float(time.time() - t0),
            'phase': 'placement',
            'layer': int(sequence_step),
            'strip': int(tow_number),
            'direction': str(placement_direction),
            'offset': float(offset_value_m),
            'path_index': int(closest_index),
            'orientation_target_index': int(orientation_index),
            'target_force': float(TARGET_FORCE),
            'cmd_velocity': float(cmd_direction_velocity),
            'actual_velocity': float(actual_direction_velocity),
            'target_rx': float(target_rotvec[0]),
            'target_ry': float(target_rotvec[1]),
            'target_rz': float(target_rotvec[2]),
            'cmd_wx': wx,
            'cmd_wy': wy,
            'cmd_wz': wz,
            'orientation_error_deg': float(orientation_error_deg),
            'joint': actual_q,
            'pose': actual_pose,
            'force': actual_force,
            'motor_state': 'cut_complete_motors_off' if cut_done else 'running' if motors_started else 'delayed_start',
            'cut_done': bool(cut_done),
            'cut_target_distance_m': float(cut_target_s),
            'path_progress_m': float(current_path_s),
            'path_remaining_m': float(path_remaining),
            'endpoint_remaining_along_m': float(remaining_along),
            'endpoint_lateral_error_m': float(lateral_to_endpoint),
            'json_endpoint_xy_m': end_xy.tolist(),
            'motor_start_delay_s': float(MOTOR_START_DELAY_S),
            'robot_motion_elapsed_s': float(robot_motion_elapsed_s),
        }
        append_point_log(log_data, point_record)
        now = time.time()
        if now - last_print_time >= 0.5:
            fz_now = actual_force[2]
            print(f'{course_name} | Tow {tow_number} | path={closest_index}/{len(pose_path) - 1} | lateral={lateral_error_norm * 1000:.2f} mm | Fz={fz_now:.2f} N | orientation error={orientation_error_deg:.3f} deg | ω=[{wx:.3f}, {wy:.3f}, {wz:.3f}] rad/s')
            last_print_time = now
        elapsed = time.time() - loop_start
        sleep_time = CMD_DT - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
    stop_all_motors(rtde_io)
    rtde_c.speedStop(0.15)
    time.sleep(0.15)
    print('Finished full-orientation tangent-following.')
    return log_data


# Home and force-sensor zeroing

def move_home_and_zero_sensor(rtde_c, rtde_r, rtde_io, prefeed_before_home=False):
    print(f'[PREFEED DIAGNOSTIC] Entering reference HOME routine; prefeed_before_home={bool(prefeed_before_home)}, RTDE receive available={rtde_r is not None}')
    if not prefeed_before_home:
        print('[PREFEED DIAGNOSTIC] This reference routine will SKIP final prefeed because normal completion was not confirmed. Review the earlier exception or endpoint-stop message.')
    if rtde_c is None:
        return
    print('Preparing to move home...')
    stop_motion_and_force_mode(rtde_c)
    lifted_safely = False
    if rtde_r is not None:
        try:
            current_pose = np.array(rtde_r.getActualTCPPose(), dtype=float)
            lift_pose = current_pose.copy()
            lift_pose[2] += LIFT_AFTER_RUN
            print('Lifting tool away from surface...')
            rtde_c.moveL(lift_pose.tolist(), speed=0.05, acceleration=0.1)
            time.sleep(0.5)
            lifted_safely = True
            print('Force after lift:', rtde_r.getActualTCPForce())
        except Exception as e:
            print('Lift warning:', e)
    # Final prefeed is allowed only after normal placement completion and a successful lift call.
    if prefeed_before_home and lifted_safely:
        try:
            print('Normal completion: final prefeed before HOME movement...')
            prefeed_tape_sync(rtde_io, duration_s=PREFEED_AFTER_TOW_S)
        except Exception as e:
            print('Final prefeed warning:', e)
        finally:
            stop_all_motors(rtde_io)
    elif prefeed_before_home:
        print('Final prefeed skipped: safe lift was not confirmed.')
    else:
        print('Final prefeed skipped: run was interrupted or incomplete.')
    try:
        piston_off(rtde_io)
    except Exception as e:
        print('Piston OFF warning:', e)
    try:
        print('Moving robot to home position...')
        rtde_c.moveJ(HOME_JOINTS, speed=HOME_SPEED, acceleration=HOME_ACCEL)
        time.sleep(1.0)
    except Exception as e:
        print('Home movement error:', e)
    try:
        print('Zeroing force sensor at home...')
        rtde_c.zeroFtSensor()
        time.sleep(1.0)
        if rtde_r is not None:
            print('Force after zeroing:', rtde_r.getActualTCPForce())
    except Exception as e:
        print('Could not zero force sensor:', e)


# RTDE cleanup

def release_rtde_interfaces(rtde_c=None, rtde_r=None, rtde_io=None):
    print('Releasing RTDE interfaces...')
    if rtde_c is not None:
        try:
            rtde_c.speedStop(0.2)
            time.sleep(0.2)
        except Exception as e:
            print('speedStop release warning:', e)
        try:
            rtde_c.servoStop()
            time.sleep(0.2)
        except Exception:
            pass
        try:
            rtde_c.forceModeStop()
            time.sleep(0.3)
        except Exception as e:
            print('forceModeStop release warning:', e)
        try:
            rtde_c.stopScript()
            time.sleep(1.0)
        except Exception as e:
            print('stopScript release warning:', e)
    if rtde_io is not None:
        try:
            rtde_io.disconnect()
            time.sleep(0.3)
        except Exception as e:
            print('RTDEIO disconnect warning:', e)
    if rtde_r is not None:
        try:
            rtde_r.disconnect()
            time.sleep(0.3)
        except Exception as e:
            print('RTDEReceive disconnect warning:', e)
    if rtde_c is not None:
        try:
            rtde_c.disconnect()
            time.sleep(0.5)
        except Exception as e:
            print('RTDEControl disconnect warning:', e)
    print('RTDE released.')


# Placement orchestration

def has_more_work(course_index, tow_index):
    if tow_index < int(COURSES[course_index]['num_tows']) - 1:
        return True
    if course_index < len(COURSES) - 1:
        return True
    return False


def validate_configuration():
    """Check local inputs without connecting to or commanding the robot."""
    if not WORKCELL_SETTINGS_REVIEWED:
        raise RuntimeError("Review work-cell settings and validate safety before enabling execution.")
    if not ROBOT_IP.strip() or ROBOT_IP == "YOUR_ROBOT_IP":
        raise ValueError("Configure ROBOT_IP before running the script.")
    if not np.isfinite(HOME_JOINTS).all() or len(HOME_JOINTS) != 6:
        raise ValueError("HOME_JOINTS must contain six finite joint angles in radians.")
    if not isinstance(DOWNSAMPLE, int) or DOWNSAMPLE < 1:
        raise ValueError("DOWNSAMPLE must be a positive integer.")
    if not np.isfinite([PATH_X_SHIFT_M, PATH_Y_SHIFT_M, PATH_POINT_SPACING,
                        CUTTER_TO_NIP_M]).all():
        raise ValueError("Trajectory settings must be finite.")
    if PATH_POINT_SPACING <= 0 or CUTTER_TO_NIP_M <= 0:
        raise ValueError("Path spacing and cutter-to-nip distance must be positive.")
    for course in COURSES:
        get_direction_axis_index(course["velocity_log_axis"])
        axis_to_index(course["tow_offset_axis"])
        for file_path in find_pose_json_files(course["pose_folder"], POSE_FILE_PATTERN):
            if file_path.resolve() == OUTPUT_LOG_FILE.resolve():
                raise ValueError("The output log must not overwrite an input pose file.")
            poses = load_pose_trajectory(file_path)
            if poses.ndim != 2 or poses.shape[1] != 6 or not np.isfinite(poses).all():
                raise ValueError(f"Invalid TCP pose data: {file_path}")
            # Validate the same trajectory preparation used in the execution loop.
            prepared = resample_pose_path_by_distance(poses[::DOWNSAMPLE], PATH_POINT_SPACING)
            prepared = smooth_pose_path(prepared, SMOOTH_WINDOW)
            if len(prepared) < 2:
                raise ValueError(f"Too few prepared pose points: {file_path}")
            if compute_cumulative_xy_distance(prepared)[-1] <= CUTTER_TO_NIP_M:
                raise ValueError(f"Path is too short for cutter-to-nip distance: {file_path}")
            if np.linalg.norm(prepared[-1, :2] - prepared[-2, :2]) < 1e-9:
                raise ValueError(f"Final two prepared XY points must be distinct: {file_path}")
    print("Input validation passed. This does not verify robot reachability or collision safety.")


def run_constant_force_path():
    validate_configuration()
    rtde_c = None
    rtde_r = None
    rtde_io = None
    log_data = []
    run_completed_normally = False
    completion_status = 'incomplete'
    try:
        log_event('run_start', placement_sequence=PLACEMENT_SEQUENCE)
        print('Connecting to robot with upper-range RTDE registers...')
        RTDE_FLAGS = RTDEControlInterface.FLAGS_DEFAULT | RTDEControlInterface.FLAG_UPPER_RANGE_REGISTERS
        rtde_c = RTDEControlInterface(ROBOT_IP, -1.0, RTDE_FLAGS)
        rtde_r = RTDEReceiveInterface(ROBOT_IP, -1.0, [], False, True)
        rtde_io = None
        print('RTDE connected. I/O will use secondary client port 30002.')
        log_event('rtde_connected', robot_ip=ROBOT_IP)
        afp_head_init(rtde_io)
        feed_on(rtde_io)
        piston_on(rtde_io)
        for course_index, course in enumerate(COURSES):
            course_name = course['name']
            direction = course['velocity_log_axis']
            sequence_step = int(course['sequence_step'])
            group_index = int(course['group_index'])
            pose_folder = course['pose_folder']
            tow_pose_files = find_pose_json_files(pose_folder, POSE_FILE_PATTERN)
            num_tows = len(tow_pose_files)
            course['num_tows'] = num_tows
            offset_axis = course['tow_offset_axis']
            tow_offset_m = float(course['tow_offset_m'])
            print('\n' + '#' * 80)
            print(f'Starting course: {course_name}')
            print(f'Legacy velocity logging axis: {direction}')
            print(f'Sequence step: {sequence_step}/{len(COURSES)}')
            print(f'Placement group: {course["group"]} #{group_index}')
            print(f'Pose folder: {pose_folder}')
            print(f'JSON pattern: {POSE_FILE_PATTERN}')
            print(f'Detected tows: {num_tows}')
            print('Files will be processed in this order:')
            for i_file, f in enumerate(tow_pose_files, start=1):
                print(f'  Tow {i_file:02d}: {f.name}')
            print('#' * 80)
            log_event(
                'course_start',
                course=course_name,
                direction=direction,
                sequence_step=int(sequence_step),
                num_strips=int(num_tows),
                pose_folder=str(pose_folder),
                pose_files=[str(p) for p in tow_pose_files],
            )
            for tow_idx, pose_file in enumerate(tow_pose_files):
                tow_number = tow_idx + 1
                offset_value_m = tow_idx * tow_offset_m
                print('\n' + '=' * 70)
                print(f'Course {course_index + 1}/{len(COURSES)}: {course_name}')
                print(f'Running tow {tow_number}/{num_tows}')
                print(f'Input pose JSON: {pose_file.name}')
                print(f'Tow offset: {offset_axis} = {offset_value_m * 1000.0:.2f} mm')
                print('=' * 70)
                log_event(
                    'strip_start',
                    course=course_name,
                    direction=direction,
                    sequence_step=int(sequence_step),
                    strip=int(tow_number),
                    pose_file=str(pose_file),
                    offset_axis=offset_axis,
                    offset_m=float(offset_value_m),
                )
                pose_path = load_and_prepare_pose_path(pose_file)
                tow_pose_path = apply_axis_offset(pose_path, offset_axis, offset_value_m)
                reset_force_filter()
                pose_start = tow_pose_path[0]
                move_to_start_pose(rtde_c, pose_start)
                print('Start actual pose:', rtde_r.getActualTCPPose())
                print('Start actual force:', rtde_r.getActualTCPForce())
                contact_ready = slow_approach_until_contact(rtde_c, rtde_r)
                if not contact_ready:
                    completion_status = 'stopped_no_contact'
                    print('Contact was not detected. Ending run.')
                    log_event(
                        'stopped_no_contact',
                        course=course_name,
                        direction=direction,
                        strip=int(tow_number),
                    )
                    save_checkpoint(
                        log_data,
                        status='stopped_no_contact',
                        current_course=course_name,
                        current_direction=direction,
                        current_strip=int(tow_number),
                    )
                    return
                print('Starting force mode...')
                start_force_mode(rtde_c, rtde_r)
                force_ready = wait_for_target_force(rtde_c, rtde_r)
                if not force_ready:
                    completion_status = 'stopped_force_not_ready'
                    print('Target force was not obtained. Ending run.')
                    log_event(
                        'stopped_force_not_ready',
                        course=course_name,
                        direction=direction,
                        strip=int(tow_number),
                    )
                    save_checkpoint(
                        log_data,
                        status='stopped_force_not_ready',
                        current_course=course_name,
                        current_direction=direction,
                        current_strip=int(tow_number),
                    )
                    return
                tow_log = follow_path_with_constant_force(
                    rtde_c,
                    rtde_r,
                    rtde_io,
                    tow_pose_path,
                    course_name,
                    direction,
                    sequence_step,
                    group_index,
                    tow_number,
                    offset_axis,
                    offset_value_m,
                )
                log_data.extend(tow_log)
                commanded_end = np.asarray(tow_pose_path[-1, :3], dtype=float)
                stopped_tcp = np.asarray(rtde_r.getActualTCPPose()[:3], dtype=float)
                endpoint_error_mm = (stopped_tcp - commanded_end) * 1000.0
                print(f'[TOW END] JSON XYZ [m]: {commanded_end.tolist()}')
                print(f'[TOW END] TCP  XYZ [m]: {stopped_tcp.tolist()}')
                print(f'[TOW END] XYZ ERROR [mm]: {endpoint_error_mm.tolist()}')
                log_event(
                    'strip_endpoint_measured',
                    strip=tow_number,
                    expected_xyz=commanded_end.tolist(),
                    actual_xyz=stopped_tcp.tolist(),
                    error_xyz_mm=endpoint_error_mm.tolist(),
                )
                stop_all_motors(rtde_io)
                try:
                    rtde_c.speedStop(0.15)
                    time.sleep(0.15)
                except Exception as e:
                    print('speedStop after imported path warning:', e)
                print(f'{course_name} tow {tow_number}: reached original imported-path endpoint; no additional extra-roll motion commanded.')
                try:
                    save_checkpoint(
                        log_data,
                        status='checkpoint_after_strip_at_imported_endpoint',
                        current_course=course_name,
                        current_direction=direction,
                        current_sequence_step=int(sequence_step),
                        current_strip=int(tow_number),
                    )
                except Exception as checkpoint_error:
                    print('Checkpoint log warning:', checkpoint_error)
                stop_motion_and_force_mode(rtde_c)
                stop_all_motors(rtde_io)
                cutter_off(rtde_io)
                print(f'{course_name} tow {tow_number} completed.')
                log_event(
                    'strip_completed',
                    course=course_name,
                    direction=direction,
                    sequence_step=int(sequence_step),
                    strip=int(tow_number),
                    total_data_points=len(log_data),
                )
                if has_more_work(course_index, tow_idx):
                    lift_after_tow(rtde_c, rtde_r)
                    prefeed_tape_sync(rtde_io, duration_s=PREFEED_AFTER_TOW_S)
        print('All placement groups and tows completed.')
        log_event('all_courses_completed', total_data_points=len(log_data))
        run_completed_normally = True
        completion_status = 'placement_completed'
        print(f'[FINAL PREFEED] NORMAL FINISH confirmed: lift, prefeed {PREFEED_AFTER_TOW_S:.2f} s, then HOME.')
    except KeyboardInterrupt:
        completion_status = 'keyboard_interrupt'
        run_completed_normally = False
        print('Keyboard interrupt received. Stopping run. Final prefeed DISABLED.')
        log_event('keyboard_interrupt', total_data_points=len(log_data))
        try:
            save_checkpoint(log_data, status='keyboard_interrupt')
        except Exception as checkpoint_error:
            print('KeyboardInterrupt checkpoint warning:', checkpoint_error)
    except Exception as e:
        run_completed_normally = False
        completion_status = 'exception'
        print('Error:', e)
        log_event('exception', error=str(e), total_data_points=len(log_data))
        try:
            save_checkpoint(log_data, status='exception', error=str(e))
        except Exception as checkpoint_error:
            print('Exception checkpoint warning:', checkpoint_error)
    finally:
        print('Run ended. Preparing shutdown / HOME sequence...')
        print(f'[FINAL PREFEED] Eligibility before HOME: run_completed_normally={run_completed_normally}')
        try:
            stop_all_motors(rtde_io)
            cutter_off(rtde_io)
        except Exception as e:
            print('Initial AFP shutdown warning:', e)
        try:
            if rtde_c is not None:
                move_home_and_zero_sensor(
                    rtde_c,
                    rtde_r,
                    rtde_io,
                    prefeed_before_home=run_completed_normally is True,
                )
        except Exception as home_error:
            print('Could not complete home/zero routine:', home_error)
            try:
                piston_off(rtde_io)
            except Exception:
                pass
            try:
                stop_robot_safely(rtde_c)
            except Exception:
                pass
        try:
            stop_all_motors(rtde_io)
            cutter_off(rtde_io)
            feed_off(rtde_io)
            set_do(rtde_io, SERVO_DO_1, False)
            set_do(rtde_io, SERVO_DO_2, False)
        except Exception as io_error:
            print('AFP head shutdown warning:', io_error)
        try:
            final_summary = build_run_summary(
                'final',
                log_data,
                completion_status=completion_status,
            )
            save_json_atomic(OUTPUT_LOG_FILE, final_summary)
            log_event('final_log_saved', file=str(OUTPUT_LOG_FILE), total_data_points=len(log_data))
            print(f'Saved one combined final log to: {OUTPUT_LOG_FILE}')
        except Exception as log_error:
            print('Could not save final log:', log_error)
            try:
                save_checkpoint(log_data, status='final_save_failed', error=str(log_error))
            except Exception as checkpoint_error:
                print('Backup checkpoint after final save failure also failed:', checkpoint_error)
        release_rtde_interfaces(rtde_c, rtde_r, rtde_io)
        rtde_c = None
        rtde_r = None
        rtde_io = None
        time.sleep(2.0)
        print('RTDE release routine finished; verify system state before restarting.')


if __name__ == "__main__":
    run_constant_force_path()
