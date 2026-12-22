"""Read DM feedback ages from the optional MotorBridge 0.5.0 state-age extension.

Use only on the SDK connection that owns the serial bus. snapshot/check access
the receive cache. request/refresh also query the six motors on that connection.
"""
from __future__ import annotations

import ctypes
import math
import time

import numpy as np


# Observation points from the disabled MIT probe. Neither extends a deadline.
PROBE_AFTER_S = .003
LAST_TX_OBSERVE_S = .001


class MissingDMState(RuntimeError):
    def __init__(self, reason, sample=None):
        super().__init__(reason)
        self.sample = sample


class FeedbackFault(RuntimeError):
    def __init__(self, reason, sample):
        super().__init__(reason)
        self.sample = sample


class FeedbackLoss(FeedbackFault):
    """Fresh feedback unavailable. A fault code or position jump is a different fault."""


class LinkIntegrityFault(FeedbackLoss):
    """Ambiguous wire state. No automatic power cut or return."""


class FeedbackSnapshot(tuple):
    """Keep the existing (states, ages) interface and the clock used for those ages."""

    def __new__(cls, states, decoded_at):
        age_at = time.perf_counter()
        snap = super().__new__(cls, (tuple(states), age_at - np.asarray(decoded_at)))
        snap.age_at = age_at
        return snap


class DMFeedback:
    """A snapshot of each joint's last decoded status and its age on the host."""

    @classmethod
    def if_available(cls, robot):
        """Return None for stock MotorBridge. Call after connecting the six motors."""
        from motorbridge.abi import get_abi

        if not hasattr(get_abi().lib, "rebot_dm_state_age"):
            return None
        return cls(robot)

    def __init__(self, robot):
        from motorbridge import __version__, abi_version
        from motorbridge.abi import CState, get_abi

        abi = get_abi()
        if __version__ != "0.5.0" or abi_version() != "0.5.0":
            raise RuntimeError("DM age reader requires MotorBridge 0.5.0")
        self._read = getattr(abi.lib, "rebot_dm_state_age", None)
        if self._read is None:
            raise RuntimeError("MotorBridge lacks rebot_dm_state_age")
        self._read.argtypes = [ctypes.c_void_p, ctypes.POINTER(CState), ctypes.POINTER(ctypes.c_double)]
        self._read.restype = ctypes.c_int
        self._state = CState
        self._joints = tuple(robot._all_joints)
        if (len(self._joints) != 6 or any(j.vendor != "damiao" or j.motor_id != i
                                         for i, j in enumerate(self._joints, 1))
                or len({j.feedback_id for j in self._joints}) != 6):
            raise RuntimeError("Expected DM J1-J6 with unique feedback IDs")
        self._motors = tuple(robot._motor_map[j.name] for j in self._joints)
        if any(motor._abi is not abi for motor in self._motors):
            raise RuntimeError("DM motor handle belongs to a different ABI")
        self._pair = getattr(abi.lib, "rebot_dm_frame_pair_v2", None)
        if self._pair is not None:
            self._pair.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.POINTER(ctypes.c_uint64)]
            self._pair.restype = ctypes.c_int
        # Same optional MotorBridge extension as rebot_grasp/tools/aruco_servo/direct_bus.py.
        self._counts = getattr(abi.lib, "rebot_dm_serial_counts", None)
        if self._counts is not None:
            self._counts.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint64)]
            self._counts.restype = ctypes.c_int
            self._ids = (ctypes.c_uint16 * 6)(*(j.feedback_id for j in self._joints))

    def serial_snapshot(self):
        """Read process-wide receive counters. Does not send or poll the bus."""
        if getattr(self, "_counts", None) is None:
            return None
        values = (ctypes.c_uint64 * 9)()
        if self._counts(self._ids, values) != 0:
            return None
        return values

    def snapshot(self, *, since=None):
        """Return (six CState objects in motor coordinates, six ages in seconds).

        The SDK timestamps decoded feedback. Include time spent reading the
        remaining joints so an early sample cannot appear younger than it is.
        """
        states = []
        stamps = []
        for j, motor in zip(self._joints, self._motors):
            state, age = self._state(), ctypes.c_double()
            before = time.perf_counter()
            rc = self._read(motor._require_open(), ctypes.byref(state), ctypes.byref(age))
            if rc != 1 or state.has_value != 1:
                raise MissingDMState(f"{j.name} missing DM status (rc={rc})")
            if state.can_id != j.motor_id or state.arbitration_id != j.feedback_id:
                raise RuntimeError(f"{j.name} DM feedback ID mismatch")
            if age.value < 0 or not all(map(math.isfinite, (
                    age.value, state.pos, state.vel, state.torq, state.t_mos, state.t_rotor))):
                raise RuntimeError(f"{j.name} invalid DM feedback or age")
            states.append(state)
            stamps.append(before - age.value)
        sample = FeedbackSnapshot(states, stamps)
        if since is not None and any(t < start for t, start in zip(stamps, since)):
            missing = ", ".join(f"J{i}" for i, (t, start) in enumerate(zip(stamps, since), 1) if t < start)
            raise MissingDMState(f"等待新反馈 {missing}", sample)
        return sample

    def _pair_tail(self, i, total, sent, query, expires, sample, enabled):
        """Return the verified last payload, or None while SDK dispatch is behind."""
        if self._pair is None:
            raise LinkIntegrityFault("缺少同轴双帧记录，无法确认补查", sample)
        result = (ctypes.c_uint64 * 7)()
        handle = self._motors[i]._require_open()
        before = time.perf_counter()
        if self._pair(handle, self._ids[i], result) != 0 or result[0] != total:
            raise LinkIntegrityFault(f"J{i+1} 补查计数变化", sample)
        _, a, b, age_a, age_b, separate_reads, decoded = result
        if not (sent <= before-age_a*1e-9 < before-age_b*1e-9 < expires
                and before-age_b*1e-9 >= query):
            raise LinkIntegrityFault(f"J{i+1} 双帧时序异常", sample)
        first, last = a.to_bytes(8, "little"), b.to_bytes(8, "little")
        expected_id_status = (int(enabled) << 4) | (i+1)
        if any(f[0] != expected_id_status for f in (first, last)):
            raise FeedbackFault(f"J{i+1} 补查双帧状态异常", sample)
        # Resting axes often report identical bytes. Two parser timestamps alone
        # cannot show that the frames arrived in separate serial reads.
        if a == b and separate_reads != 1:
            raise LinkIntegrityFault(f"J{i+1} 补查两帧完全相同且无法确认分次接收", sample)
        return last if decoded == 1 else None

    @staticmethod
    def _verify_cache(i, last, sample):
        # Compare the SDK cache to the last serial frame, not just to its counter.
        # MotorBridge 0.5.0 DM encoding ranges, NOT torque limits.
        v_max, t_max = (10., 28.) if i < 3 else (30., 10.)
        state = sample[0][i]
        cache = (round((state.pos/12.5+1)*65535/2), round((state.vel/v_max+1)*4095/2),
                 round((state.torq/t_max+1)*4095/2), state.t_mos, state.t_rotor)
        raw = (last[1]*256+last[2], last[3]*16+(last[4] >> 4),
               (last[4] & 15)*256+last[5], last[6], last[7])
        if cache != raw:
            raise LinkIntegrityFault(f"J{i+1} 最新解码与补查末帧不一致", sample)

    def wait_mit(self, controller, since, max_age_s, deadline, *, stopping, tick, before,
                 expires, queries, enabled=True, probe_row=None):
        """One MIT batch. Wait for 1 response per MIT plus 1 per missing-axis query."""
        if len(since) != 6 or len(expires) != 6 or queries:
            raise ValueError("需要六轴 MIT 时刻、原始期限及空补查记录")
        probe_at = max(tick + PROBE_AFTER_S, time.perf_counter() + LAST_TX_OBSERVE_S)
        expected = [1] * 6
        while True:
            if stopping():
                return None
            controller.poll_feedback_once()
            counts = tuple(self.serial_snapshot())
            rx, invalid, errors, *received = (b-a for a, b in zip(before, counts))
            sampled = time.perf_counter()
            try:
                sample = self.snapshot(since=since)
                complete = True
            except MissingDMState as exc:
                if exc.sample is None:
                    raise
                sample, complete = exc.sample, False
            states, ages = self.validate(sample, max_age_s, enabled=enabled)
            now = time.perf_counter()
            if stopping():
                return None
            if now >= deadline:
                raise FeedbackLoss("servo interval exceeded while waiting for MIT feedback", sample)
            if (invalid or errors or rx < 0 or rx > 16*sum(expected)
                    or any(n < 0 or n > k for n, k in zip(received, expected))):
                raise LinkIntegrityFault(f"重复帧或串口异常，逐轴回复 {received}，期望 {expected}", sample)
            for i, n in enumerate(received):
                if now >= expires[i] and (i in queries or n < expected[i] or now-ages[i] >= expires[i]):
                    if i in queries and n == expected[i]:
                        raise LinkIntegrityFault(f"J{i+1} 原期限内已收双帧，未确认最新解码", sample)
                    raise FeedbackLoss(f"J{i+1} 原期限内未收齐新反馈，收到 {n}/{expected[i]}", sample)
                if probe_row is not None:
                    probe_row.setdefault(f"J{i+1}_immediate", int(n > 0))
                    if n:
                        probe_row.setdefault(f"J{i+1}_first_ms", (now-tick)*1000)
            if complete and all(received):
                if probe_row is not None:
                    probe_row.setdefault("first_six_ms", (now-tick)*1000)
                if (received == expected and rx == sum(expected)*16
                        and all(sampled-ages[i] >= q for i, q in queries.items())):
                    if queries:
                        tails = {i: self._pair_tail(i, counts[i+3], since[i], q, expires[i],
                                                    sample, enabled) for i, q in queries.items()}
                        if None in tails.values():
                            # Never credit the first decode as the second. Reuse
                            # the original deadlines and do not send another query.
                            time.sleep(.0001)
                            continue
                        # Snapshot after the SDK has dispatched every queried tail.
                        sample = self.snapshot(since=since)
                        self.validate(sample, max_age_s, enabled=enabled)
                        for i, last in tails.items():
                            if self._pair_tail(i, counts[i+3], since[i], queries[i],
                                               expires[i], sample, enabled) != last:
                                raise LinkIntegrityFault(f"J{i+1} 读取期间补查末帧或解码顺序改变", sample)
                            self._verify_cache(i, last, sample)
                    if tuple(self.serial_snapshot()) != counts:
                        raise LinkIntegrityFault("整轮收齐后又收到额外数据", sample)
                    verified = time.perf_counter()
                    if any(verified >= expires[i] for i in queries):
                        raise LinkIntegrityFault("补查核验超过原反馈期限", sample)
                    if verified >= deadline:
                        raise FeedbackLoss("servo interval exceeded during MIT verification", sample)
                    return sample, counts
            if now >= probe_at:
                missing = next((i for i, n in enumerate(received) if n == 0 and i not in queries), None)
                if missing is not None and rx == 16*sum(received):
                    # Poll again before issuing a query. A late MIT may already be available.
                    controller.poll_feedback_once()
                    if tuple(self.serial_snapshot()) != counts:
                        continue
                    if stopping():
                        return None
                    stamp = time.perf_counter()
                    if stamp >= deadline or any(stamp >= expires[i] for i, n in enumerate(received)
                                                if n < expected[i]):
                        raise FeedbackLoss("原期限已到，不再补查", sample)
                    self._motors[missing].request_feedback()
                    queries[missing] = stamp
                    expected[missing] += 1
                    if probe_row is not None:
                        probe_row[f"J{missing+1}_query_ms"] = (stamp-tick)*1000
                    continue
            time.sleep(.0001)

    def check(self, max_age_s: float, *, enabled: bool = True):
        """Fail on stale feedback or a status that differs from the expected mode."""
        return self.validate(self.snapshot(), max_age_s, enabled=enabled)

    def validate(self, sample, max_age_s, *, enabled=True):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be positive and finite")
        states, ages = sample
        stale = [f"{j.name} {age * 1000:.1f} ms"
                 for j, age in zip(self._joints, ages) if age > max_age_s]
        if stale:
            raise FeedbackLoss("stale DM feedback: " + ", ".join(stale), sample)
        for j, state in zip(self._joints, states):
            if state.status_code != int(enabled):
                raise FeedbackFault(f"{j.name} DM status 0x{state.status_code:X}", sample)
        return sample

    def request(self, controller, *, since=None):
        """One six-joint request, as in the SDK's get_positions, propagating I/O errors."""
        for motor in self._motors:
            if since is not None:
                since.append(time.perf_counter())
            motor.request_feedback()
        controller.poll_feedback_once()

    def refresh(self, controller, max_age_s, *, enabled):
        """Require six newly decoded states at a connection or enable/disable boundary."""
        start = time.perf_counter()
        since = []
        self.request(controller, since=since)
        reason = "no new frames"
        sample = None
        while time.perf_counter() < start + max_age_s:
            try:
                sample = self.snapshot(since=since)
            except MissingDMState as exc:
                reason = str(exc)
            else:
                states, ages = sample
                for i, state in enumerate(states, 1):
                    if state.status_code not in (0, 1):
                        raise FeedbackFault(f"J{i} status 0x{state.status_code:X}", sample)
                missing = [f"J{i} status={s.status_code}" for i, s in enumerate(states, 1)
                           if s.status_code != int(enabled)]
                if not missing and time.perf_counter() - start <= max_age_s:
                    return self.validate(sample, max_age_s, enabled=enabled)
                reason = ", ".join(missing) or "late response"
            time.sleep(.0003)
            controller.poll_feedback_once()
        raise FeedbackLoss(f"没有收到六轴新反馈，期望状态 {int(enabled)}。{reason}", sample)
