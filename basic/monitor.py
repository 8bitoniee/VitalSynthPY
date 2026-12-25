"""Synthetic pulse feedback; pitch mapping and scenarios are project presets."""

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


class HeartbeatSoundSynthesizer:
    def __init__(self, sample_rate=44100):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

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

    def generate_single_beat(self, spo2, hr):
        """Render one beat interval, including trailing silence, at gain 0.35."""
        spo2 = _number(spo2, "spo2", 0)
        if spo2 > 100:
            raise ValueError("spo2 must be in [0, 100]")
        hr = _number(hr, "hr", 0, strict=True)
        interval_samples = self._samples(60000.0 / hr)
        pulse_samples = self._samples(60)
        if interval_samples < pulse_samples:
            raise ValueError("heart-rate interval is shorter than the pulse")
        freq = max(200.0, 800.0 - (100.0 - spo2) * 15.0)
        wave = self._tone(freq, 60, harmonics=((1, 1.0),), attack_ms=10, release_ms=10)
        return np.concatenate([wave * 0.35, np.zeros(interval_samples - len(wave))])

    def generate_deteriorating_spo2_hr_sequence(self):
        """Return a fictional ten-beat demonstration, not a physiological model."""
        patient_vitals = [
            {"spo2": 100, "hr": 60},
            {"spo2": 100, "hr": 62},
            {"spo2": 98, "hr": 65},
            {"spo2": 95, "hr": 75},
            {"spo2": 92, "hr": 85},
            {"spo2": 90, "hr": 95},
            {"spo2": 88, "hr": 105},
            {"spo2": 85, "hr": 115},
            {"spo2": 83, "hr": 125},
            {"spo2": 82, "hr": 140},
        ]

        segments = []
        for vitals in patient_vitals:
            segments.append(self.generate_single_beat(spo2=vitals["spo2"], hr=vitals["hr"]))

        return np.concatenate(segments)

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
