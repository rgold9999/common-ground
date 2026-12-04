"""One-off generator for the background music loops in this folder --
seamless, procedurally synthesized ambient loops (no external samples, no
copyright concerns), used as background music while a round is actively
playing. Three tempo tiers so the music can speed up with playback speed:
calm (1x-2x), medium (4x), fast (8x-16x) -- same key and loop length in
all three (so swapping tracks mid-round stays musically coherent), just a
denser tracking "tick" and a faster pad "breathing" rate at each tier.

Not imported by the game at runtime; run this manually if the loops ever
need to be regenerated:

    .venv/bin/python assets/audio/generate_background_loop.py
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
LOOP_SECONDS = 8.0
OUT_DIR = Path(__file__).resolve().parent

# (tier name, tick interval in seconds, breathing cycles per loop, pad gain)
TIERS = [
    ("calm", 0.5, 2.0, 1.0),
    ("medium", 0.3077, 3.0, 1.08),  # 0.3077s * 26 ticks = 8.0s exactly
    ("fast", 0.2, 4.0, 1.18),  # 0.2s * 40 ticks = 8.0s exactly
]


def _sine(freq: float, t: np.ndarray, amp: float) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * t)


def generate(tick_interval_s: float, breathe_cycles: float, pad_gain: float) -> np.ndarray:
    n = int(SAMPLE_RATE * LOOP_SECONDS)
    t = np.arange(n) / SAMPLE_RATE

    # A soft A-minor pad (sub bass + triad), all frequencies chosen as
    # exact multiples of 1/LOOP_SECONDS so every component completes a
    # whole number of cycles -- no phase jump where the loop repeats.
    pad = (
        _sine(110.000, t, 0.22 * pad_gain)  # A2 sub bass
        + _sine(220.000, t, 0.14 * pad_gain)  # A3
        + _sine(261.625, t, 0.10 * pad_gain)  # ~C4
        + _sine(329.625, t, 0.08 * pad_gain)  # ~E4
    )
    # Amplitude "breathing" so the pad feels alive rather than a flat
    # drone; breathe_cycles is a whole number so this stays periodic too.
    breathe = 0.85 + 0.15 * np.sin(2 * np.pi * (breathe_cycles / LOOP_SECONDS) * t)
    pad *= breathe

    # A soft tracking "tick" every tick_interval_s, evenly spaced across
    # the whole loop (so the pattern is periodic) -- a short decaying
    # noise burst, suggestive of a camera/sensor scanning, not a musical
    # beat. tick_interval_s must divide LOOP_SECONDS evenly (see TIERS).
    tick = np.zeros(n)
    tick_decay_s = 0.06
    rng = np.random.default_rng(seed=7)
    for tick_t in np.arange(0.0, LOOP_SECONDS, tick_interval_s):
        start = int(round(tick_t * SAMPLE_RATE))
        length = int(tick_decay_s * SAMPLE_RATE)
        end = min(start + length, n)
        if end <= start:
            continue
        local_t = np.arange(end - start) / SAMPLE_RATE
        envelope = np.exp(-local_t / (tick_decay_s / 4.0))
        burst = rng.standard_normal(end - start) * envelope * 0.05
        tick[start:end] += burst

    mono = pad + tick
    return np.clip(mono, -1.0, 1.0)


def write_wav(mono: np.ndarray, out_path: Path) -> None:
    stereo = np.stack([mono, mono], axis=1)
    pcm16 = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(out_path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm16.tobytes())


def main() -> None:
    for name, tick_interval_s, breathe_cycles, pad_gain in TIERS:
        mono = generate(tick_interval_s, breathe_cycles, pad_gain)
        out_path = OUT_DIR / f"background_loop_{name}.wav"
        write_wav(mono, out_path)
        print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {LOOP_SECONDS}s loop)")


if __name__ == "__main__":
    main()
