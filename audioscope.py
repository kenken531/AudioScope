"""
AudioScope  —  Windows Edition
================================
Capture microphone audio in real time. Apply FFT to each chunk.
Display a live frequency spectrum with labeled bands.
Watch your voice or music split into its frequency components.

Install dependencies:
    pip install pyaudio numpy matplotlib

Usage:
    python audioscope.py
    python audioscope.py --device 1      # use a specific mic device index
    python audioscope.py --fft 1024      # smaller FFT = faster, less resolution
    python audioscope.py --list-devices  # list all audio input devices
"""

import argparse
import sys
import threading
import time
import numpy as np

import matplotlib
matplotlib.use("TkAgg")   # force interactive window — avoids Spyder inline issues
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from collections import deque

try:
    import pyaudio
except ImportError:
    print("ERROR: pyaudio not installed. Run: pip install pyaudio")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────

SAMPLE_RATE  = 44100
CHUNK        = 2048        # audio frames per buffer (increase if laggy)
CHANNELS     = 1
FORMAT       = pyaudio.paFloat32

# Display
HISTORY      = 80          # how many FFT frames to keep for waterfall
DB_FLOOR     = -90         # minimum dB shown on spectrum
DB_CEIL      = 0           # maximum dB (0 dBFS = full scale)
SMOOTH_ALPHA = 0.25        # exponential smoothing (0=frozen, 1=raw)
FPS          = 30          # animation frame rate

# ── Frequency bands ───────────────────────────────────────────────────────────
#
# Standard audio band definitions used in pro audio and EQ design.
# Each entry: (name, low_hz, high_hz, colour)

BANDS = [
    ("Sub-bass",  20,    60,   "#1a1aff"),   # deep rumble, kick drum body
    ("Bass",      60,    250,  "#0099ff"),   # bass guitar, male vocal body
    ("Low-mid",   250,   500,  "#00cc88"),   # warmth, muddiness
    ("Mid",       500,   2000, "#66dd00"),   # most instruments, vowels
    ("High-mid",  2000,  4000, "#ffcc00"),   # presence, clarity, consonants
    ("Presence",  4000,  6000, "#ff8800"),   # attack, definition
    ("Brilliance",6000,  12000,"#ff4400"),   # air, sibilance
    ("Air",       12000, 20000,"#ff0066"),   # ultra-high, cymbals
]

# ── Shared audio buffer ───────────────────────────────────────────────────────

_audio_lock   = threading.Lock()
_audio_chunk  = np.zeros(CHUNK, dtype=np.float32)
_new_data     = False
_running      = True

# ── Audio capture thread ──────────────────────────────────────────────────────

def list_devices():
    """Print all available input devices."""
    pa = pyaudio.PyAudio()
    print("\n  Available audio input devices:\n")
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            print(f"  [{i}]  {info['name']}")
    print()
    pa.terminate()


def audio_thread(device_index):
    """Continuously reads audio from the microphone into the shared buffer."""
    global _audio_chunk, _new_data, _running

    pa = pyaudio.PyAudio()

    kwargs = {
        "format":             FORMAT,
        "channels":           CHANNELS,
        "rate":               SAMPLE_RATE,
        "input":              True,
        "frames_per_buffer":  CHUNK,
    }
    if device_index is not None:
        kwargs["input_device_index"] = device_index

    try:
        stream = pa.open(**kwargs)
    except Exception as e:
        print(f"\n  ERROR: Cannot open microphone: {e}")
        print("  Try: python audioscope.py --list-devices")
        print("  Then: python audioscope.py --device <index>")
        _running = False
        pa.terminate()
        return

    print(f"  Microphone open. Listening...")

    while _running:
        try:
            raw  = stream.read(CHUNK, exception_on_overflow=False)
            data = np.frombuffer(raw, dtype=np.float32).copy()
            with _audio_lock:
                _audio_chunk = data
                _new_data    = True
        except Exception:
            pass

    stream.stop_stream()
    stream.close()
    pa.terminate()

# ── FFT engine ────────────────────────────────────────────────────────────────

def compute_fft(samples: np.ndarray, sample_rate: int) -> tuple:
    """
    Apply a Hann window and compute one-sided FFT magnitude spectrum.

    Steps:
      1. Apply Hann window to reduce spectral leakage at chunk boundaries.
      2. Compute FFT of windowed signal (numpy.fft.rfft gives one-sided output).
      3. Compute magnitude spectrum: |FFT(x)| / N
      4. Convert to dBFS: 20 * log10(magnitude + epsilon)

    Returns (freqs, db_magnitudes) where freqs are in Hz.
    """
    n      = len(samples)
    window = np.hanning(n)
    windowed = samples * window

    # rfft gives only the first N//2 + 1 points (positive frequencies)
    spectrum = np.fft.rfft(windowed)
    freqs    = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    # Amplitude-accurate normalisation:
    # Divide by window sum (not N) to compensate for Hann window gain loss.
    # Multiply by 2 for one-sided energy conservation.
    # This gives ~0 dBFS for a full-scale sine wave.
    win_sum = window.sum()
    mag     = (2.0 / win_sum) * np.abs(spectrum)
    mag[0]  /= 2    # DC bin — don't double
    mag[-1] /= 2    # Nyquist bin — don't double

    # Convert to dBFS (full scale = 1.0 peak sine → 0 dBFS)
    db = 20.0 * np.log10(np.maximum(mag, 1e-10))

    return freqs, db


def band_energy(freqs: np.ndarray, db: np.ndarray,
                low_hz: float, high_hz: float) -> float:
    """Return the mean dB energy within a frequency band."""
    mask = (freqs >= low_hz) & (freqs < high_hz)
    if not np.any(mask):
        return DB_FLOOR
    return float(np.mean(db[mask]))

# ── Matplotlib UI ─────────────────────────────────────────────────────────────

def build_figure():
    """Build the figure layout: spectrum + band meters + waterfall."""
    fig = plt.figure(figsize=(14, 8), facecolor="#0a0a10")
    fig.canvas.manager.set_window_title(
        "AudioScope  —  Day 15 | BUILDCORED ORCAS"
    )

    gs = GridSpec(
        3, 1, figure=fig,
        left=0.07, right=0.97,
        top=0.92,  bottom=0.07,
        hspace=0.45,
    )

    # ── Spectrum plot ──────────────────────────────────────────────────────────
    ax_spec = fig.add_subplot(gs[0])
    ax_spec.set_facecolor("#0d0d1a")
    ax_spec.set_xlim(20, 20000)
    ax_spec.set_xscale("log")
    ax_spec.set_ylim(DB_FLOOR, DB_CEIL + 5)
    ax_spec.set_xlabel("Frequency (Hz)", color="#888", fontsize=9)
    ax_spec.set_ylabel("Amplitude (dBFS)", color="#888", fontsize=9)
    ax_spec.set_title("Live FFT Spectrum", color="#00e5ff",
                      fontsize=11, fontweight="bold", pad=8)
    ax_spec.tick_params(colors="#666", labelsize=8)
    ax_spec.spines[:].set_color("#222")
    ax_spec.grid(True, which="both", color="#1a1a2e", linewidth=0.6,
                 linestyle="--")

    # Frequency band shading
    for name, lo, hi, color in BANDS:
        ax_spec.axvspan(lo, hi, alpha=0.06, color=color)

    # Band boundary lines + labels
    prev_hi = BANDS[0][1]
    for name, lo, hi, color in BANDS:
        ax_spec.axvline(lo, color=color, linewidth=0.8, alpha=0.4,
                        linestyle=":")
        # Label at top of band
        label_x = 10 ** ((np.log10(lo) + np.log10(hi)) / 2)
        ax_spec.text(label_x, DB_CEIL - 2, name,
                     color=color, fontsize=6.5,
                     ha="center", va="top", alpha=0.9,
                     rotation=0)

    # Main spectrum line (will be updated)
    line_spec, = ax_spec.plot([], [], color="#00e5ff", linewidth=1.2,
                              alpha=0.9)
    fill_spec   = [None]   # mutable ref for fill_between

    # Peak hold line
    line_peak, = ax_spec.plot([], [], color="#ff4081", linewidth=0.8,
                              alpha=0.6, linestyle="--")

    # dBFS reference line
    ax_spec.axhline(-6,  color="#333", linewidth=0.6, linestyle=":")
    ax_spec.axhline(-20, color="#333", linewidth=0.6, linestyle=":")
    ax_spec.axhline(-40, color="#333", linewidth=0.6, linestyle=":")

    # ── Band meter bars ────────────────────────────────────────────────────────
    ax_bands = fig.add_subplot(gs[1])
    ax_bands.set_facecolor("#0d0d1a")
    ax_bands.set_ylim(DB_FLOOR, DB_CEIL)
    ax_bands.set_xlim(-0.5, len(BANDS) - 0.5)
    ax_bands.set_title("Band Energy Meters", color="#888",
                       fontsize=9, pad=6)
    ax_bands.tick_params(colors="#666", labelsize=7)
    ax_bands.spines[:].set_color("#222")
    ax_bands.set_xticks(range(len(BANDS)))
    ax_bands.set_xticklabels([b[0] for b in BANDS],
                              rotation=20, ha="right", fontsize=7,
                              color="#aaa")
    ax_bands.set_ylabel("dBFS", color="#888", fontsize=8)
    ax_bands.axhline(-20, color="#333", linewidth=0.6, linestyle="--")
    ax_bands.axhline(-40, color="#333", linewidth=0.6, linestyle="--")

    bars = ax_bands.bar(
        range(len(BANDS)),
        [DB_FLOOR] * len(BANDS),
        color=[b[3] for b in BANDS],
        width=0.6,
        bottom=DB_FLOOR,
        alpha=0.85,
    )
    # Correct bar heights (bars start at DB_FLOOR)
    for bar in bars:
        bar.set_height(0)

    # ── Waterfall (spectrogram) ────────────────────────────────────────────────
    ax_water = fig.add_subplot(gs[2])
    ax_water.set_facecolor("#000")
    ax_water.set_title("Spectrogram (time scrolls left)", color="#888",
                       fontsize=9, pad=6)
    ax_water.set_xlabel("Time (frames)", color="#888", fontsize=8)
    ax_water.set_ylabel("Frequency (Hz)", color="#888", fontsize=8)
    ax_water.tick_params(colors="#666", labelsize=7)
    ax_water.spines[:].set_color("#222")

    # Placeholder waterfall image — will be replaced each frame
    waterfall_data = np.full((CHUNK // 2 + 1, HISTORY), DB_FLOOR,
                             dtype=np.float32)
    img_water = ax_water.imshow(
        waterfall_data,
        aspect="auto",
        origin="lower",
        extent=[0, HISTORY, 20, SAMPLE_RATE / 2],
        vmin=DB_FLOOR, vmax=DB_CEIL,
        cmap="inferno",
        interpolation="bilinear",
    )
    ax_water.set_yscale("log")
    ax_water.set_ylim(20, SAMPLE_RATE / 2)

    plt.colorbar(img_water, ax=ax_water, pad=0.01,
                 label="dBFS").ax.tick_params(labelsize=7, colors="#666")

    # Title
    fig.text(0.5, 0.97, "AudioScope", ha="center", va="top",
             fontsize=16, fontweight="bold", color="#00e5ff",
             fontfamily="monospace")
    fig.text(0.5, 0.945, "Real-time FFT Spectrum Analyzer  ·  Day 15 — BUILDCORED ORCAS",
             ha="center", va="top", fontsize=8, color="#555")

    handles = dict(
        fig=fig,
        ax_spec=ax_spec,
        ax_bands=ax_bands,
        ax_water=ax_water,
        line_spec=line_spec,
        line_peak=line_peak,
        fill_spec=fill_spec,
        bars=bars,
        img_water=img_water,
        waterfall_data=waterfall_data,
    )
    return handles

# ── Animation update ──────────────────────────────────────────────────────────

def make_update(handles):
    smooth_db   = None                       # exponential smoothing state
    peak_db     = None                       # peak hold
    peak_decay  = 0.3                        # dB/frame decay for peak hold
    waterfall   = handles["waterfall_data"]  # (freqs, history) array

    def update(frame):
        nonlocal smooth_db, peak_db

        global _new_data
        with _audio_lock:
            if not _new_data:
                return
            samples   = _audio_chunk.copy()
            _new_data = False

        # ── FFT ──────────────────────────────────────────────────────────────
        freqs, db = compute_fft(samples, SAMPLE_RATE)

        # Exponential smoothing (reduces jitter)
        if smooth_db is None:
            smooth_db = db.copy()
        else:
            smooth_db = SMOOTH_ALPHA * db + (1 - SMOOTH_ALPHA) * smooth_db

        # Clip to display range
        display_db = np.clip(smooth_db, DB_FLOOR, DB_CEIL)

        # ── Spectrum line ─────────────────────────────────────────────────────
        handles["line_spec"].set_data(freqs, display_db)

        # Replace fill
        if handles["fill_spec"][0] is not None:
            try:
                handles["fill_spec"][0].remove()
            except Exception:
                pass
        handles["fill_spec"][0] = handles["ax_spec"].fill_between(
            freqs, DB_FLOOR, display_db,
            color="#00e5ff", alpha=0.12
        )

        # ── Peak hold ─────────────────────────────────────────────────────────
        if peak_db is None:
            peak_db = display_db.copy()
        else:
            peak_db = np.where(display_db > peak_db,
                               display_db,
                               peak_db - peak_decay)
            peak_db = np.clip(peak_db, DB_FLOOR, DB_CEIL)

        handles["line_peak"].set_data(freqs, peak_db)

        # ── Band meters ───────────────────────────────────────────────────────
        for i, (name, lo, hi, color) in enumerate(BANDS):
            energy = band_energy(freqs, display_db, lo, hi)
            energy = max(energy, DB_FLOOR)
            bar    = handles["bars"][i]
            # Bar height = energy - DB_FLOOR (bar bottom is at DB_FLOOR)
            bar.set_height(energy - DB_FLOOR)

        # ── Waterfall (scroll left, add new column on right) ──────────────────
        waterfall[:, :-1] = waterfall[:, 1:]   # scroll left
        col_len = min(len(display_db), waterfall.shape[0])
        waterfall[:col_len, -1] = display_db[:col_len]
        handles["img_water"].set_array(waterfall)

    return update

# ── Banner ────────────────────────────────────────────────────────────────────

def print_banner(device_index, fft_size):
    print("\n" + "─" * 56)
    print("  AudioScope  ·  Real-time FFT Spectrum Analyzer")
    print("  Day 15 — BUILDCORED ORCAS")
    print("─" * 56)
    print(f"  Sample rate : {SAMPLE_RATE} Hz")
    print(f"  FFT size    : {fft_size} samples  "
          f"(resolution: {SAMPLE_RATE / fft_size:.1f} Hz/bin)")
    print(f"  Mic device  : {device_index if device_index is not None else 'default'}")
    print(f"  Bands       : {len(BANDS)}")
    print("─" * 56)
    print("  Close the window to stop.")
    print("─" * 56 + "\n")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global CHUNK, _running

    parser = argparse.ArgumentParser(
        description="AudioScope — real-time FFT spectrum analyzer"
    )
    parser.add_argument("--device", "-d", type=int, default=None,
                        help="Microphone device index (default: system default)")
    parser.add_argument("--fft", type=int, default=CHUNK,
                        help=f"FFT chunk size (default: {CHUNK})")
    parser.add_argument("--list-devices", action="store_true",
                        help="List available input devices and exit")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    CHUNK = args.fft
    print_banner(args.device, CHUNK)

    # Start audio thread
    t = threading.Thread(
        target=audio_thread, args=(args.device,), daemon=True
    )
    t.start()
    time.sleep(0.5)   # let mic warm up

    if not _running:
        sys.exit(1)

    # Build figure
    handles = build_figure()
    update  = make_update(handles)

    # Keep animation alive in a variable — critical, or it gets GC'd
    anim = animation.FuncAnimation(
        handles["fig"],
        update,
        interval=1000 // FPS,
        blit=False,
        cache_frame_data=False,
    )

    try:
        plt.show(block=True)
    finally:
        _running = False
        print("\n  AudioScope stopped.\n")


if __name__ == "__main__":
    main()