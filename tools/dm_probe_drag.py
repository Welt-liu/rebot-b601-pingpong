"""Receive-only Linux monitor extracted from the DM calibration utility."""
import os
import socket
import struct
import threading
from collections import deque
from pathlib import Path

import numpy as np
from rebot_lab.urdf_fk import UrdfChain

ADDRESS = f"\0dm_probe_{os.getuid()}"
PACKET = struct.Struct("<d6d?")
SDK_URDF = Path(__file__).resolve().parents[1] / "external/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf"
JOINT_LIMITS = np.array([[-2.8, 2.8], [-3.14, 0], [-3.14, 0], [-1.87, 1.57], [-1.57, 1.57], [-3.14, 3.14]])
CHAIN = UrdfChain(SDK_URDF, "end_link")


def snapshot(history, start, end):
    samples = np.array([r for r in history if start - 0.15 <= r[0] <= end], float)
    if len(samples) < 3 or samples[0, 0] > start - 0.10 or samples[-1, 0] < end - 0.05:
        raise ValueError("反馈未覆盖取帧窗口")
    dt = np.diff(samples[:, 0])
    if min(dt) <= 0 or max(dt) > 0.05:
        raise ValueError(f"反馈间隔异常 {max(dt) * 1000:.1f} ms")
    if not samples[:, 7].all():
        raise ValueError("等待连续 LOCKED")
    q = samples[:, 1:7]
    if not np.isfinite(q).all() or np.max(np.ptp(q, axis=0)) > 0.003:
        axis = int(np.argmax(np.ptp(q, axis=0)))
        raise ValueError(
            f"J{axis + 1} 波动 {np.ptp(q[:, axis]) * 1000:.2f} mrad，等待静止"
        )
    return {
        "tool": "ball_probe_tcp",
        "q_rad": np.median(q, axis=0).tolist(),
        "feedback_perf_s_q_locked": samples.tolist(),
        "capture_perf_s": [start, end],
    }


class Drag:
    def __init__(self):
        self.history = deque(maxlen=3000)
        self.stop = threading.Event()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.settimeout(0.1)

    def receive(self):
        while not self.stop.is_set():
            try:
                data = self.sock.recv(256)
            except TimeoutError:
                continue
            if data == b"ready":
                self.history.clear()
            elif len(data) == PACKET.size:
                self.history.append(PACKET.unpack(data))

    def __enter__(self):
        try:
            self.sock.bind(ADDRESS)
        except OSError:
            self.sock.close()
            raise
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sock.close()
        print("相机采集结束。重力补偿独立运行，须在 SDK 终端正常退出。")
