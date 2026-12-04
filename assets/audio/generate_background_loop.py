"""One-off generator for assets/audio/background_loop.wav -- a seamless,
procedurally synthesized ambient loop (no external samples, no copyright
concerns) used as background music while a round is actively playing.

Not imported by the game at runtime; run this manually if the loop ever
needs to be regenerated:

    .venv/bin/python assets/audio/generate_background_loop.py
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
LOOP_SECONDS = 8.0
OUT_PATH = Path(__file__).resolve().parent / "background_loop.wav"


def _sine(freq: float, t: np.ndarray, amp: float) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * t)


def main() -> None:
    n = int(SAMPLE_RATE * LOOP_SECONDS)
    t = np.arange(n) / SAMPLE_RATE

    # A soft A-minor pad (sub bass + triad), all frequencies chosen as
    # exact multiples of 1/LOOP_SECONDS so every component completes a
    # whole number of cycles -- no phase jump where the loop repeats.
    pad = (
        _sine(110.000, t, 0.22)  # A2 sub bass
        + _sine(220.000, t, 0.14)  # A3
        + _sine(261.625, t, 0.10)  # ~C4
        + _sine(329.625, t, 0.08)  # ~E4
    )
    # Slow amplitude breathing (2 full cycles per loop) so the pad feels
    # alive rather than a flat drone; also periodic at the loop boundary.
    breathe = 0.85 + 0.15 * np.sin(2 * np.pi * (2.0 / LOOP_SECONDS) * t)
    pad *= breathe

    # A soft tracking "tick" every 0.5s (16 per loop, evenly spaced so the
    # pattern is periodic too) -- a short decaying noise burst, suggestive
    # of a camera/sensor scanning rather than a musical beat.
    tick = np.zeros(n)
    tick_interval_s = 0.5
    tick_decay_s = 0.06
    rng = np.random.default_rng(seed=7)
    for tick_t in np.arange(0.0, LOOP_SECONDS, tick_interval_s):
        start = int(tick_t * SAMPLE_RATE)
        length = int(tick_decay_s * SAMPLE_RATE)
        end = min(start + length, n)
        if end <= start:
            continue
        local_t = np.arange(end - start) / SAMPLE_RATE
        envelope = np.exp(-local_t / (tick_decay_s / 4.0))
        burst = rng.standard_normal(end - start) * envelope * 0.05
        tick[start:end] += burst

    mono = pad + tick
    mono = np.clip(mono, -1.0, 1.0)
    stereo = np.stack([mono, mono], axis=1)
    pcm16 = (stereo * 32767.0).astype(np.int16)

    with wave.open(str(OUT_PATH), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm16.tobytes())

    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes, {LOOP_SECONDS}s loop)")


if __name__ == "__main__":
    main()
