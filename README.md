# AudioScope 🎵

AudioScope is a **real-time FFT spectrum analyzer**: it captures microphone audio, applies a Fast Fourier Transform to each chunk, and displays a live frequency spectrum with 8 labeled bands — sub-bass, bass, low-mid, mid, high-mid, presence, brilliance, and air. Watch your voice, music, or any sound split into its frequency components in real time. It's built for the **BUILDCORED ORCAS — Day 15** challenge.

## How it works

- Uses **PyAudio** to continuously capture microphone input at 44100 Hz in 2048-sample chunks on a background thread.
- Applies a **Hann window** to each chunk before the FFT to reduce spectral leakage at chunk boundaries — the same technique used in every hardware and software spectrum analyzer.
- Computes a **one-sided FFT** using `numpy.fft.rfft`, which returns only the positive frequencies (0 Hz to Nyquist). The negative-frequency mirror is discarded.
- Normalises magnitude by the window sum for **amplitude-accurate dBFS readings** — a full-scale sine wave reads ~0 dBFS.
- Applies **exponential smoothing** between frames to reduce jitter without introducing significant lag.
- Maintains a **peak hold** line (shown in pink) that tracks the maximum level at each frequency bin and decays slowly.
- Renders three panels: the live **FFT spectrum** (log frequency scale), **8 band energy meters**, and a scrolling **spectrogram waterfall**.

## Frequency bands

| Band | Range | What you hear |
|---|---|---|
| Sub-bass | 20–60 Hz | Deep rumble, kick drum body |
| Bass | 60–250 Hz | Bass guitar, male vocal body |
| Low-mid | 250–500 Hz | Warmth, muddiness |
| Mid | 500–2000 Hz | Most instruments, vowels |
| High-mid | 2000–4000 Hz | Presence, clarity, consonants |
| Presence | 4000–6000 Hz | Attack, definition |
| Brilliance | 6000–12000 Hz | Air, sibilance, detail |
| Air | 12000–20000 Hz | Ultra-high, cymbals, breath |

## Requirements

- Python 3.10.x
- A working microphone

## Python packages:

```bash
pip install pyaudio numpy matplotlib
```

## Setup

1. Install the required Python packages (see above or run:
```
pip install -r requirements.txt
```
after downloading `requirements.txt`)
2. Make sure your microphone is set as the default input in Windows Sound Settings.

## Usage

From the project folder:

```bash
python audioscope.py
```

With options:

```bash
python audioscope.py --list-devices      # show all available input devices
python audioscope.py --device 1          # use a specific mic by index
python audioscope.py --fft 1024          # smaller FFT = faster, less resolution
python audioscope.py --fft 4096          # larger FFT = slower, more resolution
```

- The spectrum window opens and updates in real time.
- Speak into the mic, play music, or snap your fingers to see the response.
- Close the window to stop.

## Common fixes

**Spectrum is flat / no response** — your microphone may not be the default input device. Run `--list-devices` to see all options, then use `--device <index>` to select the correct one.

**FFT output is mirrored** — the code already uses `numpy.fft.rfft` which only returns positive frequencies. If you modify the code to use `numpy.fft.fft`, only use the first half of the output.

**Display is laggy** — reduce the FFT size: `--fft 1024`. This halves frequency resolution but doubles frame rate.

**No audio on Windows** — try running the terminal as Administrator. Some Windows setups restrict microphone access for non-admin processes.

**PyAudio install fails on Windows** — try `pip install pipwin` then `pipwin install pyaudio`, or download a prebuilt wheel from [Christoph Gohlke's repository](https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio).

## Hardware concept

AudioScope implements **spectrum analysis** — the same math inside every hardware spectrum analyzer IC, every audio EQ, every RF analyzer, and every vibration monitor. The FFT decomposes a time-domain signal into its frequency components. The Hann window is a filter that prevents energy from one frequency bin leaking into adjacent bins. The 8 frequency bands mirror the filter banks in a hardware graphic equalizer: each band is a band-pass filter implemented here in software by masking FFT bins. When you look at the spectrum, you're seeing what every audio IC, DSP chip, and embedded sensor processor computes on every frame.

## Credits

- Audio capture: [PyAudio](https://people.csail.mit.edu/hubert/pyaudio/)
- FFT and signal processing: [NumPy](https://numpy.org/)
- Visualization: [Matplotlib](https://matplotlib.org/)

Built as part of the **BUILDCORED ORCAS — Day 15: AudioScope** challenge.
