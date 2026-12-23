import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

WINDOWS = os.name == "nt"
NEW_GROUP = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}


def user_folder(path):
    """The environment that makes a program take this as the user's folder."""
    if not WINDOWS:
        return {"HOME": str(path)}
    return {"USERPROFILE": str(path), "APPDATA": str(path / "AppData/Roaming"), "PYTHONUTF8": "1"}


def kill_group(process):
    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        os.killpg(process.pid, signal.SIGKILL)


def interrupt(process):
    """What the controller does to end a helper."""
    process.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGINT)
