# ppk2tool

A Python library and CLI for reading `.ppk2` recording files produced by the
[Nordic Power Profiler Kit 2 (PPK2)](https://www.nordicsemi.com/Products/Development-hardware/Power-Profiler-Kit-2).

## Features

- Read current measurements (µA) and 8 digital channel states
- Memory-efficient streaming via `iter_chunks()`
- Single-pass statistics (min, max, mean, std, digital HIGH fractions)
- Time-windowed slicing by sample index
- Access to minimap (downsampled overview data)
- CLI with optional `--stats`, `--plot`, and `--histogram` modes

## Requirements

- Python 3.8+
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/) *(optional, for `--plot` / `--histogram`)*

## Installation

No package installation needed, just copy `ppk2.py` into your project.

```bash
pip install numpy          # required
pip install matplotlib     # optional, for plotting
```

## Usage

### As a library

```python
from ppk2 import PPK2

with PPK2("recording.ppk2") as ppk:
    print(ppk)
    # PPK2('recording.ppk2', n_samples=16624167, sample_rate=100 Hz, duration=166241.7 s)

    # Load all current samples (float32, µA)
    current = ppk.read_all()

    # Load all digital channel states: shape (N, 8), values 0-3
    digital = ppk.read_digital_all()

    # Time axis in seconds
    t = ppk.time_axis()

    # Slice by sample index (returns current and digital together)
    current_slice, digital_slice = ppk.read_slice_full(start=0, stop=1000)
```

### Streaming large files

```python
from ppk2 import PPK2

with PPK2("recording.ppk2") as ppk:
    for current, digital, time in ppk.iter_chunks(chunk_samples=100_000):
        # current: float32 (M,) µA
        # digital: uint8 (M, 8), values 0=invalid, 1=LOW, 2=HIGH, 3=transitioning
        # time:    float64 (M,) seconds since recording start
        pass
```

### Streaming statistics

```python
from ppk2 import PPK2

with PPK2("recording.ppk2") as ppk:
    st = ppk.stats()
    print(f"mean: {st['mean_uA']:.2f} µA")
    print(f"max:  {st['max_uA']:.2f} µA")
    print(f"digital ch0 HIGH: {st['digital_high_fraction'][0]*100:.1f}%")
```

`stats()` returns:

| Key | Description |
|-----|-------------|
| `n_samples` | Total sample count |
| `min_uA` | Minimum current (µA) |
| `max_uA` | Maximum current (µA) |
| `mean_uA` | Mean current (µA) |
| `std_uA` | Standard deviation (µA) |
| `digital_high_fraction` | List of 8 fractions: proportion of samples where each channel was HIGH or transitioning |

### CLI

```
python3 ppk2.py <file.ppk2> [options]

Options:
  --stats              Print streaming statistics (low memory)
  --plot               Plot current and active digital channels vs. time
  --histogram          Plot current distribution (linear + log Y)
  --bins N             Number of histogram bins (default: 200)
  --start SECONDS      Window start time for plot/histogram
  --end SECONDS        Window end time for plot/histogram
```

Examples:

```bash
# Print file info
python3 ppk2.py recording.ppk2

# Print statistics
python3 ppk2.py recording.ppk2 --stats

# Plot the first 10 seconds
python3 ppk2.py recording.ppk2 --plot --start 0 --end 10

# Histogram of a specific window
python3 ppk2.py recording.ppk2 --histogram --start 5 --end 60
```

## File Format

`.ppk2` files are ZIP archives containing three entries:

| File | Description |
|------|-------------|
| `metadata.json` | Sample rate, recording start time (Unix ms), format version |
| `session.raw` | Binary frames: 4-byte float32 LE (µA) + 2-byte uint16 BE (digital channels) = **6 bytes/frame** |
| `minimap.raw` | JSON with downsampled min/max overview for fast overview rendering |

### Digital channel encoding

The 2-byte digital word holds 8 channels × 2 bits each.
For channel `n`: `state = (word >> (2*n)) & 3`

| State | Meaning |
|-------|---------|
| 0 | Invalid / no data |
| 1 | Was always LOW |
| 2 | Was always HIGH |
| 3 | Transitioned between LOW and HIGH |

## API Reference

| Method | Description |
|--------|-------------|
| `PPK2(path)` | Open a `.ppk2` file |
| `ppk.read_all()` | All current samples as float32 (µA) |
| `ppk.read_slice(start, stop)` | Current samples by index range |
| `ppk.read_digital_all()` | All digital states, shape `(N, 8)` |
| `ppk.read_digital_slice(start, stop)` | Digital states by index range |
| `ppk.read_slice_full(start, stop)` | Both current and digital for a range |
| `ppk.iter_chunks(chunk_samples)` | Streaming generator of `(current, digital, time)` |
| `ppk.time_axis()` | Float64 array of sample times in seconds |
| `ppk.stats()` | Streaming single-pass statistics |
| `ppk.minimap()` | Parsed minimap dict |
| `ppk.n_samples` | Total number of samples |
| `ppk.sample_rate` | Samples per second (Hz) |
| `ppk.duration_s` | Recording duration in seconds |
| `ppk.start_time_ms` | Recording start as Unix milliseconds |

## License

MIT
