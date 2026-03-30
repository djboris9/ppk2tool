#!/usr/bin/env python3
"""
PPK2 (.ppk2) file reader for Nordic Power Profiler Kit 2.

File format (ZIP archive):
  metadata.json  – {metadata: {samplesPerSecond, startSystemTime}, formatVersion}
  session.raw    – 6-byte frames, repeating:
                     bytes 0-3  float32 LE  current in µA
                     bytes 4-5  uint16 BE   8 digital channel states (2 bits each)
  minimap.raw    – JSON with downsampled min/max overview data

Digital channel encoding (per Nordic source, globals.ts / bitConversion.ts):
  The uint16 holds 8 × 2-bit averaged states, one per digital channel.
  For channel n: state = (b16 >> (2*n)) & 3
    0 – invalid / no data
    1 – was always LOW  (0)
    2 – was always HIGH (1)
    3 – transitioned between LOW and HIGH within the sample window
  Bit ordering: channel 0 in bits [1:0], channel 7 in bits [15:14].
"""

import io
import json
import zipfile
from typing import Iterator, Optional, Tuple

import numpy as np

FRAME_BYTES = 6          # 4 bytes current + 2 bytes digital channels
N_DIGITAL_CH = 8


class PPK2:
    """Reader for Nordic Power Profiler Kit 2 (.ppk2) recordings.

    Usage::

        with PPK2("recording.ppk2") as ppk:
            current = ppk.read_all()           # float32 array, µA
            digital = ppk.read_digital_all()   # uint8 array, shape (N, 8), values 0-3
            t = ppk.time_axis()                # float64 seconds since recording start
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._zf = zipfile.ZipFile(path, "r")

        raw_meta = json.loads(self._zf.read("metadata.json"))
        meta = raw_meta.get("metadata", raw_meta)
        self.sample_rate: int = meta["samplesPerSecond"]    # Hz
        self.start_time_ms: int = meta["startSystemTime"]  # Unix ms
        self.format_version: int = raw_meta.get("formatVersion", 1)

        self._session_info = self._zf.getinfo("session.raw")
        if self._session_info.file_size % FRAME_BYTES != 0:
            raise ValueError(
                f"session.raw size {self._session_info.file_size} is not a "
                f"multiple of {FRAME_BYTES}"
            )
        self.n_samples: int = self._session_info.file_size // FRAME_BYTES

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def duration_s(self) -> float:
        """Recording duration in seconds."""
        return self.n_samples / self.sample_rate

    # ------------------------------------------------------------------
    # Low-level frame parsers
    # ------------------------------------------------------------------

    @staticmethod
    def _frames_to_current(buf: bytes) -> np.ndarray:
        """Extract float32 current values (µA) from a raw frame buffer."""
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, FRAME_BYTES)
        return np.frombuffer(arr[:, :4].tobytes(), dtype="<f4")

    @staticmethod
    def _frames_to_digital_raw(buf: bytes) -> np.ndarray:
        """Extract the raw uint16 digital word from each frame.

        Returns shape (N,) uint16 big-endian values.
        """
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, FRAME_BYTES)
        return np.frombuffer(arr[:, 4:6].tobytes(), dtype=">u2")

    @staticmethod
    def _digital_raw_to_states(b16: np.ndarray) -> np.ndarray:
        """Decode a (N,) uint16 array into (N, 8) uint8 state array.

        State values per channel:
          0 – invalid, 1 – always LOW, 2 – always HIGH, 3 – transitioning
        """
        shifts = np.arange(N_DIGITAL_CH, dtype=np.uint16) * 2   # 0,2,4,...,14
        # b16[:, None] shape (N,1), broadcast shift over 8 channels
        return ((b16[:, None] >> shifts) & 3).astype(np.uint8)

    # ------------------------------------------------------------------
    # Current reading
    # ------------------------------------------------------------------

    def read_all(self) -> np.ndarray:
        """Load all current samples as float32 (µA)."""
        with self._zf.open("session.raw") as f:
            raw = f.read()
        return self._frames_to_current(raw)

    def read_slice(self, start: int = 0, stop: Optional[int] = None) -> np.ndarray:
        """Read current samples[start:stop] as float32 (µA).

        Because ZIP deflate streams are not seekable, reaching *start* costs
        O(start) decompression work.  Use :meth:`iter_chunks` for sequential
        full-file processing.
        """
        start, stop, raw = self._read_raw_slice(start, stop)
        return self._frames_to_current(raw)

    # ------------------------------------------------------------------
    # Digital channel reading
    # ------------------------------------------------------------------

    def read_digital_all(self) -> np.ndarray:
        """Load all digital channel states as uint8 array of shape (N, 8).

        Values: 0=invalid, 1=LOW, 2=HIGH, 3=transitioning.
        """
        with self._zf.open("session.raw") as f:
            raw = f.read()
        return self._digital_raw_to_states(self._frames_to_digital_raw(raw))

    def read_digital_slice(
        self, start: int = 0, stop: Optional[int] = None
    ) -> np.ndarray:
        """Read digital states[start:stop] as uint8 array of shape (N, 8)."""
        _, _, raw = self._read_raw_slice(start, stop)
        return self._digital_raw_to_states(self._frames_to_digital_raw(raw))

    # ------------------------------------------------------------------
    # Combined reading
    # ------------------------------------------------------------------

    def read_slice_full(
        self, start: int = 0, stop: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Read both current (µA) and digital states for samples[start:stop].

        Returns (current float32 (N,), digital uint8 (N, 8)).
        """
        _, _, raw = self._read_raw_slice(start, stop)
        return (
            self._frames_to_current(raw),
            self._digital_raw_to_states(self._frames_to_digital_raw(raw)),
        )

    def iter_chunks(
        self, chunk_samples: int = 100_000
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Stream (current, digital, time) tuples chunk by chunk.

        Yields:
          current  – float32 (M,)  µA
          digital  – uint8   (M, 8)  channel states 0-3
          time     – float64 (M,)  seconds since recording start

        This is the memory-efficient path for processing a full recording
        without loading everything at once.
        """
        chunk_bytes = chunk_samples * FRAME_BYTES
        sample_idx = 0
        dt = 1.0 / self.sample_rate

        with self._zf.open("session.raw") as f:
            while True:
                raw = f.read(chunk_bytes)
                if not raw:
                    break
                n = len(raw) // FRAME_BYTES
                raw = raw[: n * FRAME_BYTES]
                current = self._frames_to_current(raw)
                digital = self._digital_raw_to_states(
                    self._frames_to_digital_raw(raw)
                )
                t = np.arange(sample_idx, sample_idx + n, dtype=np.float64) * dt
                yield current, digital, t
                sample_idx += n

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def time_axis(self, n: Optional[int] = None) -> np.ndarray:
        """Return a float64 array of sample times in seconds (0-based)."""
        n = self.n_samples if n is None else n
        return np.arange(n, dtype=np.float64) / self.sample_rate

    def minimap(self) -> dict:
        """Return the parsed minimap JSON (downsampled min/max overview)."""
        return json.loads(self._zf.read("minimap.raw"))

    def stats(self) -> dict:
        """Compute basic statistics in a single streaming pass (low memory)."""
        n = 0
        s = 0.0
        s2 = 0.0
        vmin = np.inf
        vmax = -np.inf
        # digital: count samples where each channel was HIGH or transitioning
        dig_high = np.zeros(N_DIGITAL_CH, dtype=np.int64)

        for current, digital, _ in self.iter_chunks():
            n += len(current)
            s += float(current.sum())
            s2 += float((current.astype(np.float64) ** 2).sum())
            vmin = min(vmin, float(current.min()))
            vmax = max(vmax, float(current.max()))
            dig_high += (digital >= 2).sum(axis=0)

        mean = s / n if n else float("nan")
        std = max(0.0, s2 / n - mean**2) ** 0.5 if n else float("nan")
        return {
            "n_samples": n,
            "min_uA": vmin,
            "max_uA": vmax,
            "mean_uA": mean,
            "std_uA": std,
            "digital_high_fraction": (dig_high / n).tolist() if n else [0] * N_DIGITAL_CH,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_raw_slice(
        self, start: int, stop: Optional[int]
    ) -> Tuple[int, int, bytes]:
        if stop is None:
            stop = self.n_samples
        start = max(0, start)
        stop = min(stop, self.n_samples)
        n = stop - start
        if n <= 0:
            return start, stop, b""
        with self._zf.open("session.raw") as f:
            if start:
                _skip(f, start * FRAME_BYTES)
            raw = f.read(n * FRAME_BYTES)
        return start, stop, raw

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "PPK2":
        return self

    def __exit__(self, *_) -> None:
        self._zf.close()

    def close(self) -> None:
        self._zf.close()

    def __repr__(self) -> str:
        return (
            f"PPK2({self._path!r}, "
            f"n_samples={self.n_samples}, "
            f"sample_rate={self.sample_rate} Hz, "
            f"duration={self.duration_s:.1f} s)"
        )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _skip(f: io.IOBase, n_bytes: int, _buf_size: int = 1 << 20) -> None:
    """Discard n_bytes from a non-seekable file-like object efficiently."""
    while n_bytes > 0:
        chunk = f.read(min(_buf_size, n_bytes))
        if not chunk:
            break
        n_bytes -= len(chunk)


# ------------------------------------------------------------------
# CLI demo
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a PPK2 recording file.")
    parser.add_argument("file", help=".ppk2 file path")
    parser.add_argument(
        "--stats", action="store_true", help="Print streaming statistics (low memory)"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Plot current vs. time (requires matplotlib)"
    )
    parser.add_argument(
        "--histogram", action="store_true", help="Plot current histogram (requires matplotlib)"
    )
    parser.add_argument(
        "--bins", type=int, default=200, help="Number of histogram bins (default: 200)"
    )
    parser.add_argument(
        "--start", type=float, default=0.0, help="Plot start time in seconds"
    )
    parser.add_argument(
        "--end", type=float, default=None, help="Plot end time in seconds"
    )
    args = parser.parse_args()

    with PPK2(args.file) as ppk:
        print(ppk)
        print(f"  start_time : {ppk.start_time_ms} ms (Unix)")
        print(f"  duration   : {ppk.duration_s:.1f} s")
        print(f"  format_ver : {ppk.format_version}")

        if args.stats:
            print("\nComputing statistics (streaming) …")
            st = ppk.stats()
            print(f"  samples : {st['n_samples']:,}")
            print(f"  min     : {st['min_uA']:.4f} µA")
            print(f"  max     : {st['max_uA']:.4f} µA")
            print(f"  mean    : {st['mean_uA']:.4f} µA")
            print(f"  std     : {st['std_uA']:.4f} µA")
            fracs = st["digital_high_fraction"]
            print("  digital channel HIGH fraction:")
            for i, f in enumerate(fracs):
                print(f"    ch{i}: {f*100:.2f}%")

        if args.histogram:
            import matplotlib.pyplot as plt

            sr = ppk.sample_rate
            i_start = int(args.start * sr)
            i_end = int(args.end * sr) if args.end is not None else ppk.n_samples
            i_end = min(i_end, ppk.n_samples)

            print(f"\nBuilding histogram for samples [{i_start}:{i_end}] …")
            current = ppk.read_slice(i_start, i_end)

            fig, axes = plt.subplots(1, 2, figsize=(13, 4))

            # Linear scale
            ax = axes[0]
            ax.hist(current, bins=args.bins, color="steelblue", edgecolor="none")
            ax.set_xlabel("Current (µA)")
            ax.set_ylabel("Sample count")
            ax.set_title("Current histogram (linear)")

            # Log Y scale – useful when sleep and active currents coexist
            ax = axes[1]
            counts, edges = np.histogram(current, bins=args.bins)
            centers = (edges[:-1] + edges[1:]) / 2
            mask = counts > 0
            ax.bar(
                centers[mask], counts[mask],
                width=np.diff(edges)[mask],
                color="steelblue", edgecolor="none", log=True,
            )
            ax.set_xlabel("Current (µA)")
            ax.set_ylabel("Sample count (log)")
            ax.set_title("Current histogram (log Y)")

            fig.suptitle(f"PPK2 – {args.file}", y=1.01)
            plt.tight_layout()
            plt.show()

        if args.plot:
            import matplotlib.pyplot as plt

            sr = ppk.sample_rate
            i_start = int(args.start * sr)
            i_end = int(args.end * sr) if args.end is not None else ppk.n_samples
            i_end = min(i_end, ppk.n_samples)

            print(f"\nLoading samples [{i_start}:{i_end}] …")
            current, digital = ppk.read_slice_full(i_start, i_end)
            t = np.arange(len(current), dtype=np.float64) / sr + args.start

            active_ch = [i for i in range(N_DIGITAL_CH) if (digital[:, i] >= 2).any()]
            n_plots = 1 + len(active_ch)
            fig, axes = plt.subplots(
                n_plots, 1, figsize=(12, 2 + 1.5 * n_plots), sharex=True
            )
            if n_plots == 1:
                axes = [axes]

            axes[0].plot(t, current, linewidth=0.5)
            axes[0].set_ylabel("Current (µA)")
            axes[0].set_title(f"PPK2 – {args.file}")

            for ax, ch in zip(axes[1:], active_ch):
                ax.step(t, digital[:, ch] >= 2, where="post", linewidth=0.8)
                ax.set_ylabel(f"DIG {ch}")
                ax.set_ylim(-0.1, 1.1)
                ax.set_yticks([0, 1])

            axes[-1].set_xlabel("Time (s)")
            plt.tight_layout()
            plt.show()
