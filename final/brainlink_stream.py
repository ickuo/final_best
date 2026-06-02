"""
brainlink_stream.py
====================================================================
Real-time EEG acquisition for the BCI Reader (Task 2).

This replaces the old file-watcher approach. Instead of waiting for
brainlink.exe to write a 20-second .txt file, we connect directly to the
BrainLink device via the Macrotellect BrainLinkParser SDK and receive the
raw 512 Hz sample stream continuously. A rolling buffer is classified on a
sliding window, so the reader reacts within a couple of seconds of a state
change rather than after a full task recording.

Two backends, same interface (both push 1-D numpy windows to a Queue):

  1. BrainLinkStream      — real hardware via BrainLinkParser + cushy_serial
  2. SimulatedStream      — replays dataset .txt files as a fake raw stream,
                            so the whole pipeline can be exercised WITHOUT a
                            device (useful for development and for the demo
                            video fallback).

SDK reference (https://github.com/Macrotellect/BrainLinkParser-Python):
    from BrainLinkParser import BrainLinkParser
    parser = BrainLinkParser(onEEG, onExtendEEG, onGyro, onRR, onRaw)
    serial = CushySerial('/dev/cu.BrainLink_Pro', 115200)   # COM3 on Windows
    @serial.on_message()
    def handle(msg: bytes): parser.parse(msg)

  - onRaw(raw:int)  -> single raw EEG sample at ~512 Hz   (what we buffer)
  - onEEG(data)     -> band powers + attention/meditation at ~1 Hz (optional)

The SDK is Windows/macOS only and needs a physical BrainLink Lite/Pro.
On Linux or without a device, use SimulatedStream.
"""
import os
import glob
import queue
import random
import threading
import time
from typing import Optional

import numpy as np

FS = 512                       # BrainLink raw sample rate


class BaseStream:
    """
    Common rolling-buffer logic. Subclasses feed samples via _push_sample().
    Every `step_sec` seconds, the most recent `window_sec` seconds of samples
    are emitted to `out_q` as a 1-D float numpy array for classification.
    """
    def __init__(self, out_q: queue.Queue,
                 window_sec: float = 4.0, step_sec: float = 2.0,
                 fs: int = FS):
        self.out_q = out_q
        self.fs = fs
        self.window_n = int(window_sec * fs)
        self.step_n = int(step_sec * fs)
        self._buf = np.zeros(0, dtype=float)
        self._since_emit = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._samples_seen = 0

    # ---- called by backends for each incoming raw sample ----
    def _push_sample(self, value: float):
        with self._lock:
            self._buf = np.append(self._buf, float(value))
            # keep buffer bounded to one window
            if len(self._buf) > self.window_n:
                self._buf = self._buf[-self.window_n:]
            self._samples_seen += 1
            self._since_emit += 1
            # emit a window once we have enough new samples AND a full window
            if (self._since_emit >= self.step_n
                    and len(self._buf) >= self.window_n):
                window = self._buf.copy()
                self._since_emit = 0
                # tag source so the GUI can show it
                self.out_q.put(("<stream>", window))

    def samples_seen(self):
        return self._samples_seen

    def start(self):
        raise NotImplementedError

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------- #
# Real hardware backend
# ---------------------------------------------------------------- #
class BrainLinkStream(BaseStream):
    """
    Connect to a real BrainLink device and stream raw samples.

    Parameters
    ----------
    port : serial port of the BrainLink *output* COM port.
           Windows: e.g. 'COM3'   macOS: '/dev/cu.BrainLink_Pro'
    """
    def __init__(self, out_q, port: str = "COM3", baud: int = 115200,
                 window_sec: float = 4.0, step_sec: float = 2.0):
        super().__init__(out_q, window_sec, step_sec)
        self.port = port
        self.baud = baud
        self._serial = None
        self._parser = None

    def _on_raw(self, raw):
        # raw is one integer EEG sample at ~512 Hz
        self._push_sample(raw)

    @staticmethod
    def _noop(*args, **kwargs):
        return

    def start(self):
        # Imports are local so the rest of the app runs on Linux / no-SDK.
        try:
            from BrainLinkParser import BrainLinkParser
            from cushy_serial import CushySerial
        except Exception as e:
            raise RuntimeError(
                "BrainLinkParser / cushy_serial not available. "
                "Install the Macrotellect SDK (.pyd/.so) and `pip install "
                "cushy-serial`, or use SimulatedStream / --simulate.\n"
                f"Import error: {e}")

        # raw_callback is the last positional arg in the SDK constructor
        self._parser = BrainLinkParser(
            self._noop,   # eeg_callback (band powers @ ~1 Hz) — unused here
            self._noop,   # eeg_extend_callback
            self._noop,   # gyro_callback
            self._noop,   # rr_callback
            self._on_raw  # raw_callback -> our 512 Hz sample stream
        )
        self._serial = CushySerial(self.port, self.baud)

        parser = self._parser

        @self._serial.on_message()
        def _handle(msg: bytes):
            parser.parse(msg)

        # CushySerial reads in its own thread once constructed/opened.
        # Keep a lightweight watchdog thread alive until stop().
        def _idle():
            while not self._stop.is_set():
                time.sleep(0.2)
            try:
                self._serial.close()
            except Exception:
                pass

        self._thread = threading.Thread(target=_idle, daemon=True)
        self._thread.start()
        return self


# ---------------------------------------------------------------- #
# Simulation backend (no hardware needed)
# ---------------------------------------------------------------- #
class SimulatedStream(BaseStream):
    """
    Replay dataset .txt files as a fake raw sample stream, so the full
    classify -> action pipeline can run without a BrainLink device.

    It picks files (optionally only from chosen classes / a chosen subject)
    and streams their samples at `speed`x real time. Set speed>1 to make the
    demo react faster than 512 Hz wall-clock.
    """
    def __init__(self, out_q, data_root: str,
                 window_sec: float = 4.0, step_sec: float = 2.0,
                 speed: float = 8.0, subject: Optional[str] = None,
                 sequence=None):
        super().__init__(out_q, window_sec, step_sec)
        self.data_root = data_root
        self.speed = speed
        self.subject = subject
        # sequence: optional explicit list of file class indices (1/2/3) to play
        self.sequence = sequence

    def _gather_files(self):
        subj_glob = self.subject or "S*"
        files_by_class = {1: [], 2: [], 3: []}
        for fp in glob.glob(os.path.join(self.data_root, subj_glob, "S*.txt")):
            base = os.path.basename(fp).replace(".txt", "")
            parts = base.split("_")
            if len(parts) >= 3:
                try:
                    c = int(parts[-2])
                except ValueError:
                    continue
                if c in files_by_class:
                    files_by_class[c].append(fp)
        return files_by_class

    def _loop(self):
        files_by_class = self._gather_files()
        if not any(files_by_class.values()):
            print(f"[SimulatedStream] no files under {self.data_root}")
            return

        # Build a playlist of file paths
        playlist = []
        if self.sequence:
            for c in self.sequence:
                pool = files_by_class.get(c, [])
                if pool:
                    playlist.append(random.choice(pool))
        else:
            # default: random shuffle across all classes, looping
            allf = [f for fs in files_by_class.values() for f in fs]
            random.shuffle(allf)
            playlist = allf

        sample_dt = 1.0 / (self.fs * max(self.speed, 0.1))
        idx = 0
        while not self._stop.is_set() and playlist:
            fp = playlist[idx % len(playlist)]
            idx += 1
            try:
                sig = np.loadtxt(fp)
            except Exception:
                continue
            cls = os.path.basename(fp).split("_")[-2]
            print(f"[SimulatedStream] streaming {os.path.basename(fp)} "
                  f"(class {cls})")
            for v in sig:
                if self._stop.is_set():
                    break
                self._push_sample(v)
                time.sleep(sample_dt)
            if not self.sequence and idx >= len(playlist):
                random.shuffle(playlist)
                idx = 0

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self
