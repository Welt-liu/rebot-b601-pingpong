"""Offline evidence for USB state transitions and MIT demand queries."""
import csv
import json
from dm_usb_probe import records
from dm_usb_frames import FrameParser
from dm_vibration_report import PHASES


def stop_evidence(folder, m):
    """Observe host USB status and disable order even when the servo trace stops first."""
    dev = json.loads((folder/"device.json").read_text())
    tx, rx = bytearray(), FrameParser()
    axes = [dict(status_counts={}, first_disable_out_us=None,
                 first_off_after_enabled_in_us=None) for _ in range(6)]
    with (folder/"usb.pcap").open("rb") as f:
        for us, _, event, incoming, status, _, payload in records(f, dev):
            if not payload or not m["started"] <= us/1e6 <= m["ended"]:
                continue
            if incoming and event == b"C" and not status:
                for frame in rx.feed(payload, us*1000):
                    j = frame.can_id - 16
                    if j not in range(1, 7) or frame.classification(j, j+16) != "j4_state":
                        continue
                    a, code = axes[j-1], frame.data[0] >> 4
                    counts = a["status_counts"]
                    counts[code] = counts.get(code, 0) + 1
                    if code == 0 and 1 in counts and a["first_off_after_enabled_in_us"] is None:
                        a["first_off_after_enabled_in_us"] = us
                    if code > 1:
                        a.setdefault("first_fault", dict(usb_in_us=us, code=code, raw=frame.raw.hex()))
                rx.frames.clear()
            elif not incoming and event == b"S":
                tx.extend(payload)
                while len(tx) >= 30:
                    if tx[:4] != b"\x55\xaa\x1e\x03":
                        del tx[0]
                        continue
                    packet = tx[:30]
                    del tx[:30]
                    j = int.from_bytes(packet[13:17], "little")
                    if (j in range(1, 7) and packet[18] == 8 and packet[21:29] == b"\xff"*7+b"\xfd"
                            and axes[j-1]["first_disable_out_us"] is None):
                        axes[j-1]["first_disable_out_us"] = us
    for a in axes:
        off, sent = a["first_off_after_enabled_in_us"], a["first_disable_out_us"]
        a["off_minus_disable_us"] = off - sent if off is not None and sent is not None else None
    return axes


def write_packets(path, commands, packets):
    """Join by verified round, not by nearest timestamp. Keep both replies to a query."""
    table = path.with_suffix(".usb.csv")
    with table.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "phase", "round", "joint", "event", "usb_wall_us", "raw_hex"])
        for number, joint, event, stamp, raw in packets:
            row = commands[number-1]
            w.writerow([int(row[68]), PHASES[int(row[67])], number, joint, event, stamp, raw])
    return str(table)
