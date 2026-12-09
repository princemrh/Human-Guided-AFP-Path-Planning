"""Human-Guided Reference Path Demonstration and Recording.

This script enables an operator to physically guide a robot end-effector
along a reference path using freedrive mode for automated fiber placement
(AFP). TCP poses, joint configurations, and force/torque measurements are
recorded through RTDE and exported in JSON and Excel formats for subsequent
path processing and trajectory generation.
"""

import socket
import time
import json
import threading
from pathlib import Path
from datetime import datetime

import pandas as pd

from rtde_receive import RTDEReceiveInterface


# ================= ROBOT SETTINGS =================
ROBOT_IP = "YOUR_ROBOT_IP"

SCRIPT_PORT = 30001       # URScript port
DASHBOARD_PORT = 29999    # Dashboard stop/start port

DT = 0.15                 # recording time step, second
FORCE_TRIGGER = 5        # recording waits until |Fz| >= this value


# ================= AUTO SAVE PATH =================
SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_FOLDER = SCRIPT_DIR / "Human_guided_path_selection_8"
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)


def make_save_path():
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    return SAVE_FOLDER / f"Human_guided_Positive_45_{timestamp}.json"


# ================= USER AXIS SELECTION =================
def get_user_axes():
    print("\nSelect free axes (1 = free, 0 = locked):")

    x = int(input("X  (0/1): "))
    y = int(input("Y  (0/1): "))
    z = int(input("Z  (0/1): "))
    rx = int(input("Rx (0/1): "))
    ry = int(input("Ry (0/1): "))
    rz = int(input("Rz (0/1): "))

    axes = [x, y, z, rx, ry, rz]

    print("Selected axes:", axes)
    return axes


def get_feature_frame():
    print("\nSelect reference frame:")
    print("1 -> base")
    print("2 -> tool")

    choice = input("Enter choice: ").strip()

    if choice == "2":
        return "tool"
    else:
        return "base"


# ================= SOCKET / ROBOT HELPERS =================
def send_urscript(program):
    """
    Sends a URScript program to the robot through port 30001.
    This does NOT use RTDE input registers.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(3.0)
        s.connect((ROBOT_IP, SCRIPT_PORT))
        s.sendall(program.encode("utf-8"))


def dashboard_command(command):
    """
    Sends command to dashboard server.
    Example command: 'stop'
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(3.0)
            s.connect((ROBOT_IP, DASHBOARD_PORT))

            # Read dashboard welcome message
            try:
                s.recv(1024)
            except:
                pass

            s.sendall((command + "\n").encode("utf-8"))

            try:
                response = s.recv(1024).decode("utf-8", errors="ignore").strip()
                if response:
                    print("Dashboard:", response)
            except:
                pass

    except Exception as e:
        print("Dashboard warning:", e)


def dashboard_stop_program():
    """
    Stops any previous robot-side URScript program.
    This is important if an old freedrive script is still running.
    """
    dashboard_command("stop")
    time.sleep(0.3)


# ================= FREEDRIVE URSCRIPT =================
def generate_freedrive_script(free_axes, feature):
    """
    Starts freedrive and keeps it alive with a robot-side loop.
    No RTDE input register is used.
    """
    return f"""
def freedrive_hold():
  freedrive_mode({free_axes}, "{feature}")
  while True:
    sync()
  end
end
freedrive_hold()
"""


def start_freedrive(free_axes, feature):
    """
    Stop old robot program first, then start fresh freedrive program.
    """
    print("Stopping old robot-side program...")
    dashboard_stop_program()

    print("Starting freedrive...")
    script = generate_freedrive_script(free_axes, feature)
    send_urscript(script)

    time.sleep(0.5)
    print("Freedrive enabled. Move robot.")


def stop_freedrive():
    """
    Stop freedrive by stopping the robot-side URScript program.
    """
    print("Stopping freedrive...")
    dashboard_stop_program()
    print("Freedrive stopped.")


# ================= RECORDER =================
class Recorder:

    def __init__(self, rtde):
        self.rtde = rtde
        self.samples = []
        self.thread = None
        self.stop_flag = False
        self.triggered = False
        self.record_enabled = False
        self.saved_once = False

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            print("Recorder already running.")
            return

        self.samples = []
        self.stop_flag = False
        self.triggered = False
        self.record_enabled = False
        self.saved_once = False

        self.thread = threading.Thread(target=self.record_loop)
        self.thread.daemon = True
        self.thread.start()

        print(f"Waiting for contact force ≥ {FORCE_TRIGGER} N...")

    def stop(self, save=True):
        if self.thread is None:
            print("Recorder was not started.")
            return

        if not self.thread.is_alive():
            print("Recorder already stopped.")
            return

        self.stop_flag = True
        self.thread.join(timeout=3.0)

        if save and not self.saved_once:
            self.save_json_and_excel()
            self.saved_once = True

    def mark_start(self):
        if self.thread is None or not self.thread.is_alive():
            print("Recorder is not running. Use 'teach' first.")
            return

        self.record_enabled = True
        print("Recording STARTED")

    def mark_stop(self):
        self.record_enabled = False
        print("Recording PAUSED")

    def record_loop(self):
        next_time = time.perf_counter()
        index = 0

        while not self.stop_flag:

            now = time.perf_counter()

            if now >= next_time:

                try:
                    pose = self.rtde.getActualTCPPose()
                    force = self.rtde.getActualTCPForce()
                    joint = self.rtde.getActualQ()
                except Exception as e:
                    print("RTDE receive warning:", e)
                    time.sleep(0.1)
                    continue

                if not pose or not force or not joint:
                    time.sleep(0.01)
                    continue

                fz = force[2]

                if not self.triggered and abs(fz) >= FORCE_TRIGGER:
                    self.triggered = True
                    index = 0
                    print("Contact detected")

                if self.triggered and self.record_enabled:
                    self.samples.append({
                        "time": round(index * DT, 6),
                        "joint": joint,
                        "pose": pose,
                        "force": force
                    })

                    index += 1

                next_time += DT

            else:
                time.sleep(0.001)

    def save_json_and_excel(self):
        save_path = make_save_path()

        with open(save_path, "w") as f:
            json.dump(self.samples, f, indent=2)

        print("JSON saved:", save_path)

        self.save_excel(save_path)

    def save_excel(self, save_path):
        rows = []

        for s in self.samples:
            q = s["joint"]
            p = s["pose"]
            f = s["force"]

            rows.append({
                "time": s["time"],

                "q1": q[0],
                "q2": q[1],
                "q3": q[2],
                "q4": q[3],
                "q5": q[4],
                "q6": q[5],

                "x": p[0],
                "y": p[1],
                "z": p[2],
                "rx": p[3],
                "ry": p[4],
                "rz": p[5],

                "Fx": f[0],
                "Fy": f[1],
                "Fz": f[2],
                "Tx": f[3],
                "Ty": f[4],
                "Tz": f[5]
            })

        columns = [
            "time",
            "q1", "q2", "q3", "q4", "q5", "q6",
            "x", "y", "z", "rx", "ry", "rz",
            "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"
        ]

        df = pd.DataFrame(rows, columns=columns)

        excel_file = save_path.with_suffix(".xlsx")
        df.to_excel(excel_file, index=False)

        print("Excel saved:", excel_file)


# ================= MAIN =================
def main():

    free_axes = get_user_axes()
    feature = get_feature_frame()

    rtde = None
    recorder = None
    freedrive_is_on = False

    try:
        # Stop any previous robot-side script before opening RTDE
        dashboard_stop_program()

        print("Connecting RTDEReceiveInterface...")
        rtde = RTDEReceiveInterface(ROBOT_IP)
        print("RTDE receive connected.")

        recorder = Recorder(rtde)

        print("\nCommands:")
        print("teach     -> Freedrive ON")
        print("startrec  -> Start recording after contact is detected")
        print("stoprec   -> Pause recording")
        print("stop      -> Freedrive OFF and save data")
        print("q         -> Freedrive OFF, save if needed, and quit\n")

        while True:

            cmd = input("> ").strip().lower()

            if cmd == "teach":
                start_freedrive(free_axes, feature)
                freedrive_is_on = True
                recorder.start()

            elif cmd == "startrec":
                recorder.mark_start()

            elif cmd == "stoprec":
                recorder.mark_stop()

            elif cmd == "stop":
                if freedrive_is_on:
                    stop_freedrive()
                    freedrive_is_on = False

                if recorder is not None:
                    recorder.stop(save=True)

            elif cmd == "q":
                break

            else:
                print("Unknown command")

    except KeyboardInterrupt:
        print("\nKeyboard interrupted.")

    except Exception as e:
        print("Error:", e)

    finally:
        print("Cleaning up...")

        try:
            if recorder is not None:
                recorder.mark_stop()
                recorder.stop(save=True)
        except:
            pass

        try:
            stop_freedrive()
        except:
            pass

        try:
            if rtde is not None:
                rtde.disconnect()
        except:
            pass

        print("Cleanup done.")
        print("Now check with:")
        print(f'netstat -ano | findstr "{ROBOT_IP}"')


if __name__ == "__main__":
    main()
