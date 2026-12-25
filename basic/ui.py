"""Original UI cues made with additive oscillators and smooth envelopes."""

from numbers import Integral, Real

import numpy as np
from scipy.io import wavfile


def _number(value, name, minimum=None, strict=False):
    """Validate real finite controls without accepting booleans or numeric strings."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if minimum is not None and (value < minimum or (strict and value == minimum)):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {relation} {minimum}")
    return value


def _count(value, name):
    """Accept nonnegative integer counts; zero means no events."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _frequency(value, sample_rate):
    value = _number(value, "frequency", 0, strict=True)
    if value >= sample_rate / 2:
        raise ValueError("frequency must be below Nyquist (sample_rate / 2)")
    return value


class BasicUISoundSynthesizer:
    def __init__(self, sample_rate=44100):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

    def _generate_pure_tone(self, freq, duration_sec, fade_ms=5):
        duration_sec = _number(duration_sec, "duration_sec", 0)
        return self._tone(freq, duration_sec * 1000, harmonics=((1, 1.0),),
                          attack_ms=fade_ms, release_ms=fade_ms)

    def _samples(self, duration_ms):
        """Round once to the sample grid; reject positive sub-sample durations."""
        duration_ms = _number(duration_ms, "duration_ms", 0)
        length = int(round(self.sample_rate * duration_ms / 1000.0))
        if duration_ms > 0 and length == 0:
            raise ValueError("positive duration must round to at least one sample")
        return length

    def _envelope(self, duration_ms, attack_ms=7, release_ms=18):
        """Use bounded, overlapping fades for short tones and exact zero endpoints."""
        length = self._samples(duration_ms)
        attack_ms = _number(attack_ms, "attack_ms", 0)
        release_ms = _number(release_ms, "release_ms", 0)
        envelope = np.ones(length, dtype=float)
        attack_len = min(int(round(attack_ms * self.sample_rate / 1000)), length)
        release_len = min(int(round(release_ms * self.sample_rate / 1000)), length)
        if attack_len:
            x = np.linspace(0.0, 1.0, attack_len)
            envelope[:attack_len] *= np.sin(x * np.pi / 2) ** 1.7
        if release_len:
            x = np.linspace(0.0, 1.0, release_len)
            envelope[-release_len:] *= np.cos(x * np.pi / 2) ** 1.7
        if length:
            envelope[0] = envelope[-1] = 0.0
        return envelope

    def _tone(self, freq, duration_ms, harmonics=((1, 1.0),), attack_ms=7, release_ms=18):
        """Bound the oscillator by its coefficient sum before envelope and gain.

        Omitting an out-of-band harmonic does not renormalize the remaining
        components. The reference does not depend on duration or sampled phase.
        """
        freq = _frequency(freq, self.sample_rate)
        coefficients = [(_number(k, "harmonic", 0, strict=True),
                         _number(a, "harmonic amplitude")) for k, a in harmonics]
        reference = sum(abs(a) for _, a in coefficients)
        if not reference or not np.isfinite(reference):
            raise ValueError("harmonics must have a finite, nonzero amplitude sum")
        t = np.arange(self._samples(duration_ms), dtype=float) / self.sample_rate
        wave = np.zeros_like(t)
        for multiplier, amplitude in coefficients:
            if freq * multiplier < self.sample_rate / 2:
                wave += amplitude * np.sin(2 * np.pi * freq * multiplier * t)
        return wave / reference * self._envelope(duration_ms, attack_ms, release_ms)

    def generate_startup(self):
        tone_1 = self._generate_pure_tone(261.63, 0.2)
        gap = np.zeros(int(0.075 * self.sample_rate))
        tone_2 = self._generate_pure_tone(329.63, 0.2)
        tone_3 = self._generate_pure_tone(392.00, 0.45)
        return np.concatenate([tone_1, gap, tone_2, gap, tone_3]) * 0.32

    def generate_click_normal(self):
        return self._generate_pure_tone(400, 0.03, fade_ms=2) * 0.18

    def generate_click_success(self):
        tone_1 = self._generate_pure_tone(800, 0.08)
        gap = np.zeros(int(0.04 * self.sample_rate))
        tone_2 = self._generate_pure_tone(1000, 0.12)
        return np.concatenate([tone_1, gap, tone_2]) * 0.35

    def generate_click_error(self):
        """Keep the low buzzer character without hard-clipping a sine wave.

        Explicit odd harmonics avoid the unlimited spectrum introduced by
        clipping. The waveform is an original UI cue, not a device recording.
        """
        return self._tone(150, 200, harmonics=((1, 1.0), (3, 0.12), (5, 0.035)),
                          attack_ms=10, release_ms=10) * 0.42

    def generate_system_notification(self):
        tone_1 = self._generate_pure_tone(600, 0.2)
        tone_2 = self._generate_pure_tone(800, 0.4)
        return np.concatenate([tone_1, tone_2]) * 0.30

    def export_audio(self, wave_data, filename, peak=None, *, gain_db=0.0):
        """Write mono PCM16 without normalization or filename-dependent gain.

        ``gain_db`` is an additional amplitude gain in decibels. The legacy
        ``peak`` argument is now an optional linear attenuation in [0, 1],
        not a target peak. Oversized signals are rejected instead of clipped.
        ``filename`` may be a string, pathlib.Path, or binary file object.
        """
        data = np.asarray(wave_data)
        if data.ndim != 1 or data.dtype.kind not in "fiu":
            raise ValueError("wave_data must be a one-dimensional real numeric array")
        data = data.astype(np.float64)
        if not np.all(np.isfinite(data)):
            raise ValueError("wave_data must contain only finite samples")
        attenuation = 1.0 if peak is None else _number(peak, "peak", 0)
        if attenuation > 1:
            raise ValueError("peak must be in [0, 1]; use gain_db for amplification")
        gain_db = _number(gain_db, "gain_db")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            gain = np.power(10.0, gain_db / 20.0) * attenuation
            data = data * gain
        if not np.isfinite(gain) or not np.all(np.isfinite(data)):
            raise ValueError("gain_db produces non-finite samples")
        if data.size and np.max(np.abs(data)) > 1.0:
            raise ValueError("audio exceeds digital full scale; reduce gain_db or mix gains")
        pcm = np.rint(data * 32767.0).astype(np.int16)
        wavfile.write(filename, self.sample_rate, pcm)
        print(f"Exported: {filename}")
