"""Interactive, single-owner bounce session. The servo thread remains owned by the driver."""
from __future__ import annotations

import os
import select
import sys
import time
from contextlib import contextmanager

import numpy as np


@contextmanager
def quit_key():
    """Enter cbreak after the initial authorization. Keep terminal signals (including Ctrl+C)."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)

    def pressed():
        if not select.select([fd], [], [], 0)[0]:
            return False
        data = os.read(fd, 128)
        if not data:
            raise OSError("operator terminal closed")
        return b"q" in data.lower()

    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield pressed
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


class StartupStop(Exception):
    """Operator requested a normal return before READY."""


class BounceSession:
    """One confirmed real session. A stop request stays latched throughout the return."""

    def __init__(self, pressed, clock=time.monotonic):
        self.pressed = pressed
        self.clock = clock
        self.stopping = False
        self.reference = None
        self.number = 0

    def poll(self):
        if not self.stopping and self.pressed():
            self.stop()
        return self.stopping

    def stop(self):
        self.stopping = True
        print("\n[STOP] 收到 q，停止接新球，反馈正常时尝试回程。", flush=True)

    def check_startup(self):
        if self.poll():
            raise StartupStop()

    def confirm(self, prompt, check):
        """Read the explicit yes in cbreak mode. Keep checking feedback on partial input."""
        fd = sys.stdin.fileno()
        reply = bytearray()
        print(f"{prompt} [请输入 yes 确认] ", end="", flush=True)
        while True:
            check()
            if not select.select([fd], [], [], .01)[0]:
                continue
            char = os.read(fd, 1)
            if not char:
                raise OSError("operator terminal closed")
            if char.lower() == b"q":
                self.stop()
                return False
            if char in (b"\r", b"\n", b"\x04"):
                print(flush=True)
                check()
                return char != b"\x04" and reply.strip().lower() == b"yes"
            if char in (b"\x08", b"\x7f"):
                if reply:
                    reply.pop()
                    print("\b \b", end="", flush=True)
            else:
                reply.extend(char)
                if 32 <= char[0] <= 126:
                    print(chr(char[0]), end="", flush=True)

    @staticmethod
    def occupied(bouncer, q):
        """Drain pending vision. Only a fresh, plausible point in the start zone matters."""
        now = bouncer.now()
        messages = bouncer.src.messages(now)
        if not messages:
            return False
        c, rotation = bouncer.pad_frame(q)
        for m in messages:
            if not 0 <= now - float(m["t"]) <= 0.15:
                continue
            z = bouncer.to_base(m)
            if z is None or bouncer.plausible(z[0], c, rotation) is not None:
                continue
            rel = z[0] - c
            if np.linalg.norm(rel[:2]) < 0.06 and -0.005 < rel[2] < 0.60:
                return True
        return False

    def wait_ready(self, bouncer, home):
        """Check the actual held pose, allowing for the measured static PD sag.

        A camera packet cannot restart the convergence timer. Drain old packets
        here and discard delayed exposures at the subsequent READY boundary.
        """
        bouncer._phase("settle")
        start = self.clock()
        next_report = start + 1.0
        stable_since = None
        last_occupied = -np.inf
        if not self.stopping:
            print("[WAIT] 等待工作位稳定，电机仍使能，按 q 结束。", flush=True)
        while True:
            self.poll()
            bouncer.send(home, True)
            bouncer.arm.tick()
            q, dq = bouncer.state_q()
            now = self.clock()
            if self.occupied(bouncer, q):
                last_occupied = now
            # The first hold is already loaded (3 s empty-paddle learning).
            # After a miss, compare with that hold, not a zero-gravity pose.
            err = np.degrees(q - (home if self.reference is None else self.reference))
            speed = np.degrees(dq)
            close = np.max(np.abs(err)) <= (5.0 if self.reference is None else 2.0)
            if close and np.max(np.abs(speed)) <= 3.0:
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= 0.30:
                    if self.reference is None:
                        self.reference = q.copy()
                    if self.poll():
                        return False
                    if now - last_occupied >= 0.15:
                        return True
                    if now >= next_report:
                        print("[WAIT] 工作位已稳定，启动区仍有目标。电机仍使能，按 q 结束。", flush=True)
                        next_report = now + 2.0
                    start = now  # Only renewed by stable joint feedback, never by a camera observation.
                    continue
            else:
                stable_since = None
            if now >= next_report or now - start >= 3.0:
                details = f"关节偏差（°）{err.round(2)}，关节速度（°/s）{speed.round(2)}"
                if now - start >= 3.0:
                    raise RuntimeError(f"工作位未收敛，停止连续会话。{details}")
                print(f"[WAIT] 未稳定，{details}", flush=True)
                next_report = now + 1.0
