#!/usr/bin/env python3
"""READ-ONLY live joint readout (motors are never enabled or commanded): to put the arm back to the zero pose by hand.

    python real/read_joints.py          # Ctrl+C to quit
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from drivers import _load_sdk_rebotarm_class, read_motor_angles  # noqa: E402

from rebot_lab import spec  # noqa: E402

TOL = 0.15  # rad, the zero-pose tolerance of goto_pose.py / balance_ball.py


def main() -> None:
    r = _load_sdk_rebotarm_class(spec.SDK_ROOT)(str(spec.HW_YAML))
    r.connect()
    print(f"{spec.ARM_NAME} (REBOT_ARM={spec.ARM}), read only: the motors stay disabled. Move the arm by hand until "
          "every joint shows OK. Ctrl+C to quit.")
    try:
        while True:
            q, _ = read_motor_angles(r)  # this project's joint convention (B601-DM: sign-flipped SDK angles)
            cells = [f"{n[-1]}:{np.degrees(x):+6.1f}{'' if abs(x) <= TOL else '!'}" for n, x in zip(spec.JOINT_NAMES, q)]
            ok = np.all(np.abs(q) <= TOL)
            print("\r deg  " + "  ".join(cells) + ("   -> ZERO POSE OK " if ok else "   -> not at zero  "), end="",
                  flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        for c in r._ctrl_map.values():
            try:
                c.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
