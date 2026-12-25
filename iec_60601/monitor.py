"""IEC-inspired alarm experiments, not a certified IEC 60601-1-8 implementation.

Melodies, tempo scaling and priority gains are retained project presets. See
README.md for the standard edition and the limits of the available evidence.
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


class IEC60601SoundSynthesizer:
    def __init__(self, sample_rate=44100):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

        self.FREQS = {
            "C4": 261.63,
            "D4": 293.66,
            "E4": 329.63,
            "F4": 349.23,
            "G4": 392.00,
            "A4": 440.00,
            "B4": 493.88,
            "C5": 523.25,
            "D5": 587.33,
            "E5": 659.25,
            "F5": 698.46,
            "G5": 783.99,
        }

        self.MELODIES = {
            "General": ["C4", "C4", "C4", "C4", "C4"],
            "Cardiovascular": ["C4", "E4", "G4", "G4", "C5"],
            "Ventilation": ["C4", "A4", "F4", "A4", "F4"],
            "Oxygen": ["C4", "B4", "A4", "G4", "F4"],
            "Temperature": ["C4", "D4", "E4", "F4", "G4"],
            "DrugDelivery": ["C4", "D4", "G4", "C4", "D4"],
        }

    def _generate_pulse(self, freq, duration_ms, pitch_factor=1.0):
        pitch_factor = _number(pitch_factor, "pitch_factor", 0, strict=True)
        return self._tone(freq * pitch_factor, duration_ms,
                          harmonics=((1, 1.0), (2, 0.6), (3, 0.4), (4, 0.3), (5, 0.2)),
                          attack_ms=15, release_ms=15)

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

    def generate_alarm(self, alarm_type="General", urgency="high", bpm=120, pitch=1.0):
        if not isinstance(alarm_type, str) or alarm_type not in self.MELODIES:
            raise ValueError("unknown alarm_type")
        urgency = urgency.lower() if isinstance(urgency, str) else None
        if urgency not in ("high", "medium", "low"):
            raise ValueError("urgency must be high, medium or low")
        bpm = _number(bpm, "bpm", 0, strict=True)
        pitch = _number(pitch, "pitch", 0, strict=True)
        melody_keys = self.MELODIES[alarm_type]
        beat_ms = 60000 / bpm

        if urgency == "low":
            pulse_len = beat_ms * 0.50
        elif urgency == "medium":
            pulse_len = beat_ms * 0.35
        else:
            pulse_len = beat_ms * 0.25

        gap_ms = beat_ms * 0.15
        segments = []

        if urgency == "high":
            unit = []
            for index in range(3):
                unit.append(
                    self._generate_pulse(self.FREQS[melody_keys[index]], pulse_len, pitch)
                )
                unit.append(np.zeros(self._samples(gap_ms)))

            unit.append(np.zeros(self._samples(beat_ms * 0.5)))

            for index in range(3, 5):
                unit.append(
                    self._generate_pulse(self.FREQS[melody_keys[index]], pulse_len, pitch)
                )
                unit.append(np.zeros(self._samples(gap_ms)))

            segments.extend(unit)
            segments.append(np.zeros(self._samples(beat_ms * 1.5)))
            segments.extend(unit)
        elif urgency == "medium":
            for index in range(3):
                segments.append(
                    self._generate_pulse(self.FREQS[melody_keys[index]], pulse_len, pitch)
                )
                segments.append(np.zeros(self._samples(gap_ms)))
        else:
            for _ in range(2):
                segments.append(
                    self._generate_pulse(self.FREQS[melody_keys[0]], pulse_len, pitch)
                )
                segments.append(np.zeros(self._samples(gap_ms * 2)))

        return np.concatenate(segments) * {"high": 0.86, "medium": 0.76, "low": 0.66}[urgency]

    def create_alarm(self, config):
        wave_data = self.generate_alarm(
            alarm_type=config.get("type", "General"),
            urgency=config.get("urgency", "high"),
            bpm=config.get("bpm", 120),
            pitch=config.get("pitch", 1.0),
        )
        self.export_audio(wave_data, config["name"], gain_db=config.get("gain_db", 0.0))
        print(
            f"Exported: {config['name']} | "
            f"Type: {config.get('type', 'General')} | "
            f"Urgency: {config.get('urgency', 'high')}"
        )
        return wave_data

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
