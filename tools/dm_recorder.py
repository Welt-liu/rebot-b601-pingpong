"""Bounded diagnostic writer. No hardware dependencies or control decisions."""

import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from types import SimpleNamespace

import numpy as np


def metadata():
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git = None
    return {
        "commit": git,
        "argv": sys.argv,
        "wall": time.time(),
        "mono": time.perf_counter(),
    }


def encode(x):
    if isinstance(x, (np.generic, np.ndarray)):
        return x.tolist()
    raise TypeError(type(x).__name__)


class Recorder:
    def __init__(self, folder, name="events", capacity=8192):
        self.path = Path(folder) / name
        self.log = self.path.with_suffix(".jsonl").open("x")
        self.queue = Queue(capacity)
        self.seq = self.drops = self.saved = 0
        self.error = None
        self.clock = time.perf_counter
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, item):
        try:
            self.queue.put_nowait(item)
        except Full:
            self.drops += 1

    def csv(self, file):
        writer = csv.writer(file)
        return SimpleNamespace(writerow=lambda row: self.put((writer, row)))

    def emit(self, kind, **values):
        self.seq += 1
        self.put(
            (
                None,
                dict(
                    kind=kind,
                    seq=self.seq,
                    t=self.clock(),
                    host_mono=time.perf_counter(),
                    **values,
                ),
            )
        )

    def _run(self):
        while (item := self.queue.get()) is not None:
            writer, row = item
            if self.error:
                self.drops += 1
                continue
            try:
                if writer is None:
                    self.log.write(
                        json.dumps(row, default=encode, allow_nan=False) + "\n"
                    )
                    self.saved += 1
                else:
                    writer.writerow(row)
            except (OSError, ValueError, TypeError, csv.Error) as exc:
                self.error = str(exc)
                self.drops += 1
                print(f"记录 {self.path.name} 写入失败，{exc}", file=sys.stderr)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.queue.put(None)
        self.thread.join()
        try:
            self.log.close()
            self.path.with_suffix(".summary.json").write_text(
                json.dumps(
                    {
                        "events": self.saved,
                        "queue_drops": self.drops,
                        "error": self.error,
                    }
                )
            )
        except OSError as exc:
            print(f"关闭记录 {self.path.name} 或保存汇总失败，{exc}", file=sys.stderr)
