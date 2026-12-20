"""USB bulk counters for the wall-clock window of one empty-paddle session."""
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .dm_usb_probe import kernel_drops, records
else:
    from dm_usb_probe import kernel_drops, records


def summarize_usb(folder, start_wall, end_wall):
    """Count in-window events. Kernel drops cover the whole pcap, not just this run.

    OUT submissions and completions are paired by URB tag within the window.
    Successful USB completions cannot establish downstream CAN delivery.
    """
    folder = Path(folder)
    dev = json.loads((folder / "device.json").read_text())
    if dev.get("experiment") != "passive":
        raise ValueError("请选择本场 --passive-s 旁路抓包目录")
    drops = kernel_drops((folder / "tcpdump.log").read_text(errors="replace"))
    first = last = capture_first = capture_last = None
    events = submitted = completed = received = cancelled = short = unmatched = 0
    errors, pending = Counter(), {}
    with (folder / "usb.pcap").open("rb") as stream:
        for stamp, tag, event, incoming, status, length, _ in records(stream, dev):
            wall = stamp / 1e6
            if capture_first is None:
                capture_first = wall
            capture_last = wall
            if not start_wall <= wall <= end_wall:
                continue
            if first is None:
                first = wall
            last = wall
            events += 1
            if event == b"S":
                if not incoming:
                    submitted += length
                    unmatched += int(tag in pending)
                    pending[tag] = length
                continue
            if not incoming:
                expected = pending.pop(tag, None)
                unmatched += int(expected is None)
            if incoming and event == b"C" and status == -2 and not length:
                cancelled += 1
            elif event != b"C" or status:
                errors[f"{'IN' if incoming else 'OUT'} {event.decode()} {status}"] += 1
            elif incoming:
                received += length
            else:
                completed += length
                short += int(expected is not None and length < expected)
    return dict(out_submitted_bytes=submitted, out_completed_bytes=completed, in_bytes=received,
                errors=dict(errors), in_cancelled=cancelled, short_writes=short,
                out_pending=len(pending), unmatched=unmatched, captured_drops=drops, events=events,
                first_wall=first, last_wall=last, capture_first_wall=capture_first,
                capture_last_wall=capture_last)
