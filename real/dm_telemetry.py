"""Append-only B601-DM trace. No device access. The driver is the sole data producer."""
from collections import deque
import json
import os
from pathlib import Path
import queue
import struct
import threading
import time

PHASES = ("initial", "entry", "setup", "confirm", "settle", "wait", "run", "home", "exit_home", "fold",
          "before_enable", "after_enable", "fault", "disable")
# First 25 fields are the existing servo NPZ loop, expressed in project joint convention.
GROUPS = ("sent_rad", "measured_rad", "torque_Nm", "rotor_C", "goal_rad",
          "sent_vel_rad_s", "feedforward_Nm", "motor_vel_rad_s", "mos_C", "status", "encoder_rad")
COLUMNS = ["monotonic_s"] + [f"J{i}_{key}" for key in GROUPS for i in range(1, 7)] + ["phase", "sample"]
COLUMNS += [f"J{i}_age_s" for i in range(1, 7)]
ROW = struct.Struct(f"<{len(COLUMNS)}d")
assert len(COLUMNS) == 75


class LiveTrace:
    """Bounded queue, never write files or wait for the disk on the motor thread."""

    def __init__(self, path, metadata):
        self.path = Path(path)
        self.header = self.path.with_suffix(".json")
        self.meta = dict(metadata, columns=COLUMNS, phases=PHASES, format="<75d", pid=os.getpid(),
                         started=time.time(), monotonic=time.perf_counter(), complete=False)
        # Optional single-producer, read-only view of the very same immutable
        # telemetry tuples. Consumers limit it to the last committed arm.state().
        self.paddle_rows = deque(maxlen=64) if metadata.get("paddle_state") in ("observer", "compare") else None
        self.queue = queue.Queue(maxsize=2048)
        self.error = None
        self.index = 0
        self.dropped = 0
        self.done = threading.Event()
        self.file = self.path.open("xb")
        try:
            self._metadata()
            self.thread = threading.Thread(target=self._write, name="dm-trace-writer", daemon=True)
            self.thread.start()
        except BaseException:
            self.file.close()
            raise

    def _metadata(self):
        temp = self.header.with_suffix(".json.tmp")
        temp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))
        temp.replace(self.header)

    def push(self, phase, values, ages):
        self.index += 1
        if self.error:
            self.dropped += 1
            return
        try:
            row = (*values, PHASES.index(phase), self.index, *ages)
            self.queue.put_nowait(row)
            if self.paddle_rows is not None:
                self.paddle_rows.append(row)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            with self.file as f:
                flushed = time.monotonic()
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        values = self.queue.get(timeout=0.05)
                        f.write(ROW.pack(*values))
                    except queue.Empty:
                        pass
                    now = time.monotonic()
                    if now - flushed >= 0.05:
                        f.flush()
                        flushed = now
        except Exception as exc:
            self.error = str(exc)

    def close(self, fault=None):
        self.done.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            self.error = "trace writer did not finish"
        self.meta.update(complete=not self.thread.is_alive(), ended=time.time(), samples=self.index,
                         dropped=self.dropped, recorder_error=self.error, feedback_fault=fault)
        try:
            self._metadata()
        except OSError as exc:
            self.error = str(exc)
        if self.error or self.dropped:
            print(f"[TRACE] 记录异常，丢弃 {self.dropped} 帧，{self.error}", flush=True)
