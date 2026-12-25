"""Approximate LIFEPAK-series defibrillator tones.

The tonal family is based on public LIFEPAK operating instructions:
- LIFEPAK 20e tone assignments for alarm priorities and prompt tones
- LIFEPAK 20e operating instructions, Appendix A-11 (2019)

Charging and charge-complete cues are original synthesis approximations.
Their exact waveforms are not specified by the cited tone assignment table.
See README.md for source links and the evidence boundary.
"""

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


class LifePakSeriesDefibrillatorSoundSynthesizer:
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

    def _time_vector(self, duration_ms):
        length = self._samples(duration_ms)
        if length <= 0:
            return np.array([], dtype=float)
        return np.arange(length, dtype=float) / self.sample_rate

    def _silence(self, duration_ms):
        return np.zeros(self._samples(duration_ms), dtype=float)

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

    def _tone(self, freq, duration_ms, harmonics=((1, 1.0),), attack_ms=8, release_ms=12):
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

    def _chirp(self, start_freq, end_freq, duration_ms,
               harmonics=((1, 1.0), (2, 0.26)), attack_ms=70, release_ms=120):
        """Integrate a linear frequency ramp and omit out-of-band harmonics."""
        start_freq = _frequency(start_freq, self.sample_rate)
        end_freq = _frequency(end_freq, self.sample_rate)
        if max(start_freq, end_freq) + 4.5 >= self.sample_rate / 2:
            raise ValueError("chirp fundamental and modulation must stay below Nyquist")
        t = np.arange(self._samples(duration_ms), dtype=float) / self.sample_rate
        envelope = self._envelope(duration_ms, attack_ms, release_ms)
        if not len(t):
            return t
        slope = (end_freq - start_freq) / (len(t) / self.sample_rate)
        phase = 2 * np.pi * (start_freq * t + 0.5 * slope * t**2)
        wave = np.zeros_like(t)
        coefficients = [(_number(k, "harmonic", 0, strict=True),
                         _number(a, "harmonic amplitude")) for k, a in harmonics]
        reference = sum(abs(a) for _, a in coefficients)
        if not reference or not np.isfinite(reference):
            raise ValueError("harmonics must have a finite, nonzero amplitude sum")
        for multiplier, amplitude in coefficients:
            if max(start_freq, end_freq) * multiplier + 4.5 < self.sample_rate / 2:
                wave += amplitude * np.sin(phase * multiplier)
        # Fixed modulation headroom keeps the oscillator bounded by unity.
        wave *= (1.0 + 0.02 * np.sin(2 * np.pi * 4.5 * t)) / 1.02
        return wave / reference * envelope

    def generate_priority1_alarm_loop_once(self, duration_sec=4.0):
        """Alternate 440/880 Hz in 125 ms segments (four full cycles per second)."""
        duration_sec = _number(duration_sec, "duration_sec", 0)
        total_samples = self._samples(duration_sec * 1000)
        segment_samples = self._samples(125)
        segments = []
        for index, start in enumerate(range(0, total_samples, segment_samples)):
            length = min(segment_samples, total_samples - start)
            segments.append(self._tone(
                440.0 if index % 2 == 0 else 880.0,
                length * 1000.0 / self.sample_rate,
                harmonics=((1, 1.0), (2, 0.12)), attack_ms=5, release_ms=6,
            ) * 0.85)
        return np.concatenate(segments) if segments else np.array([], dtype=float)

    def generate_priority1_alarm(self, duration_sec=4.0):
        return self.generate_priority1_alarm_loop_once(duration_sec=duration_sec)

    def generate_priority1_alarm_loop(self, repeats=3, duration_sec=4.0):
        repeats = _count(repeats, "repeats")
        duration_sec = _number(duration_sec, "duration_sec", 0)
        if repeats == 0:
            return np.array([], dtype=float)
        loop_once = self.generate_priority1_alarm_loop_once(duration_sec=duration_sec)
        if repeats == 1:
            return loop_once

        return np.concatenate([loop_once for _ in range(repeats)])

    def generate_priority2_alarm(self, duration_sec=4.0):
        duration_sec = _number(duration_sec, "duration_sec", 0)
        return self._tone(
            698.46,
            duration_sec * 1000,
            harmonics=((1, 1.0), (2, 0.08)),
            attack_ms=20,
            release_ms=24,
        ) * 0.76

    def generate_priority3_alarm(self, repeats=1, interval_sec=20.0):
        """Place pulses at 0/250/500 ms in an exact 800 ms notification."""
        repeats = _count(repeats, "repeats")
        interval_sec = _number(interval_sec, "interval_sec", 0, strict=True)
        if interval_sec < 0.8:
            raise ValueError("interval_sec must accommodate the 0.8-second burst")
        if repeats == 0:
            return np.array([], dtype=float)
        tone = self._tone(1046.5, 100, harmonics=((1, 1.0), (3, 0.16)),
                          attack_ms=6, release_ms=8) * 0.66
        burst = np.zeros(self._samples(800))
        for offset_ms in (0, 250, 500):
            start = self._samples(offset_ms)
            burst[start:start + len(tone)] = tone
        interval_samples = interval_sec * self.sample_rate
        result = np.zeros(int(round((repeats - 1) * interval_samples)) + len(burst))
        for index in range(repeats):
            start = int(round(index * interval_samples))
            result[start:start + len(burst)] = burst
        return result

    def generate_priority4_qrs(self):
        return self._tone(
            1397.0,
            100,
            harmonics=((1, 1.0), (3, 0.15)),
            attack_ms=4,
            release_ms=6,
        ) * 0.35

    def generate_key_click(self):
        return self._tone(
            1319.0,
            4,
            harmonics=((1, 1.0),),
            attack_ms=1,
            release_ms=1,
        ) * 0.18

    def generate_alert_tone(self):
        beep = self._tone(
            1000.0,
            100,
            harmonics=((1, 1.0), (3, 0.28), (5, 0.12)),
            attack_ms=4,
            release_ms=6,
        )
        return np.concatenate([beep, self._silence(100), beep, self._silence(140)]) * 0.50

    def generate_charge_tone(self, duration_sec=2.8):
        duration_sec = _number(duration_sec, "duration_sec", 0)
        return self._chirp(
            440.0,
            1397.0,
            duration_sec * 1000,
            harmonics=((1, 0.92), (2, 0.28)),
            attack_ms=80,
            release_ms=140,
        ) * 0.65

    def generate_charge_complete(self):
        first = self._tone(
            1397.0,
            120,
            harmonics=((1, 1.0), (3, 0.12)),
            attack_ms=5,
            release_ms=10,
        )
        second = self._tone(
            1046.5,
            90,
            harmonics=((1, 1.0),),
            attack_ms=5,
            release_ms=10,
        )
        return np.concatenate([first, self._silence(60), second * 0.72]) * 0.75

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
