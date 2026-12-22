"""Offline HDSC bulk stream parser, extracted from the DM diagnostics. No hardware access."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    index: int
    host_ns: int
    offset: int
    raw: bytes

    @property
    def can_id(self):
        return int.from_bytes(self.raw[3:7], 'little')

    @property
    def data(self):
        return self.raw[7:15]

    @property
    def flags(self):
        return self.raw[2]

    def classification(self, motor_id=4, feedback_id=0x14):
        if self.flags & 0xC0 or self.flags & 0x3F != 8:
            return 'not_standard_data8'
        if self.can_id != feedback_id:
            return 'other_can_id'
        if self.data[0] & 15 != motor_id:
            return 'other_motor_id'
        # 先排除寄存器回复/ACK；宁可标为不确定，不把它们当作运动反馈。
        if self.data[1] <= 15 and self.data[2] in (0x33, 0x55):
            return 'register_like_excluded'
        return 'j4_state'


class FrameParser:
    """支持拆包、粘包和垃圾字节；offset指向serial_rx.bin中的原始位置。"""
    def __init__(self):
        self.buffer = bytearray()
        self.offset = 0
        self.frames = []
        self.discarded = 0

    def feed(self, chunk, host_ns):
        self.buffer.extend(chunk)
        result = []
        while self.buffer:
            if self.buffer[0] != 0xAA:
                del self.buffer[0]
                self.offset += 1
                self.discarded += 1
                continue
            if len(self.buffer) < 16:
                break
            raw = bytes(self.buffer[:16])
            flags = raw[2]
            can_id = int.from_bytes(raw[3:7], 'little')
            valid = (raw[1] == 0x11 and raw[-1] == 0x55 and flags & 0x3F <= 8
                     and can_id <= (0x1FFFFFFF if flags & 0x40 else 0x7FF))
            if not valid:
                del self.buffer[0]
                self.offset += 1
                self.discarded += 1
                continue
            frame = Frame(len(self.frames), host_ns, self.offset, raw)
            self.frames.append(frame)
            result.append(frame)
            del self.buffer[:16]
            self.offset += 16
        return result
