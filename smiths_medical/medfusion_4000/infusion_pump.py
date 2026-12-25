"""Approximate Medfusion 4000 syringe pump audible cues.

The public operator manual describes alarm priorities and audible behavior:
- high priority: repeating audible signal
- medium priority: repeating audible signal
- low priority: non-repeating audible signal
- limit priority: three-tone non-repeating signal tied to key-click loudness
- selected system or motor faults: continuous two-tone audible alarm

The manual does not publish exact pitches or waveforms. These tones are
synthetic approximations for simulation, education, and UI prototyping. They
are not Medfusion device recordings.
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


class Medfusion4000PumpSoundSynthesizer:
    def __init__(self, sample_rate=48000):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

        self.alarm_profiles = {
            "high": {
                "frequencies": (1318.5, 1318.5, 1568.0, 1318.5, 1046.5),
                "beep_ms": 115,
                "gap_ms": 75,
                "group_pause_after": 2,
                "group_pause_ms": 220,
                "phrase_gap_ms": 850,
                "default_repeats": 5,
                "gain": 0.86,
                "sweep_cents": 12.0,
            },
            "medium": {
                "frequencies": (988.0, 1174.7, 988.0),
                "beep_ms": 125,
                "gap_ms": 125,
                "phrase_gap_ms": 2550,
                "default_repeats": 4,
                "gain": 0.76,
                "sweep_cents": 8.0,
            },
            "low": {
                "frequencies": (784.0, 659.25),
                "beep_ms": 150,
                "gap_ms": 170,
                "default_repeats": 1,
                "gain": 0.66,
                "sweep_cents": -5.0,
            },
            "limit": {
                "frequencies": (880.0, 1108.7, 880.0),
                "beep_ms": 70,
                "gap_ms": 55,
                "default_repeats": 1,
                "gain": 0.5,
                "sweep_cents": 4.0,
            },
        }

        # Historical name: these entries are linear gains, not measured peaks.
        self.key_click_peaks = {
            2: 0.18,
            3: 0.26,
            4: 0.34,
            5: 0.42,
        }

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

    def _tone(
        self, freq, duration_ms,
        harmonics=((1, 1.0), (2, 0.18), (3, 0.08), (5, 0.025)),
        attack_ms=5, release_ms=14, sweep_cents=0.0,
        tremolo_hz=0.0, tremolo_depth=0.0,
    ):
        """Build a bounded additive oscillator before envelope and event gain.

        The coefficient sum is a fixed amplitude reference, independent of
        duration, phase, gain and omitted harmonics. This is not loudness
        normalization. A harmonic is omitted for the entire sweep if its
        highest frequency, including tremolo sidebands, reaches Nyquist.
        """
        freq = _frequency(freq, self.sample_rate)
        sweep_cents = _number(sweep_cents, "sweep_cents")
        tremolo_hz = _number(tremolo_hz, "tremolo_hz", 0)
        tremolo_depth = _number(tremolo_depth, "tremolo_depth", 0)
        if tremolo_depth > 1:
            raise ValueError("tremolo_depth must be in [0, 1]")
        if abs(sweep_cents) > 12000:
            raise ValueError("sweep_cents must be within +/-12000 cents")
        start_freq = freq * 2 ** (sweep_cents / 1200.0)
        end_freq = freq * 2 ** (-sweep_cents / 1200.0)
        max_freq = _frequency(max(start_freq, end_freq), self.sample_rate)
        sideband = tremolo_hz if tremolo_depth else 0.0
        if max_freq + sideband >= self.sample_rate / 2:
            raise ValueError("fundamental and tremolo sidebands must stay below Nyquist")
        harmonics = tuple(harmonics)
        coefficients = [(_number(k, "harmonic", 0, strict=True),
                         _number(a, "harmonic amplitude")) for k, a in harmonics]
        reference = sum(abs(a) for _, a in coefficients)
        if not reference or not np.isfinite(reference):
            raise ValueError("harmonics must have a finite, nonzero amplitude sum")
        t = np.arange(self._samples(duration_ms), dtype=float) / self.sample_rate
        envelope = self._envelope(duration_ms, attack_ms, release_ms)
        if not len(t):
            return t
        slope = (end_freq - start_freq) / (len(t) / self.sample_rate)
        phase_cycles = start_freq * t + 0.5 * slope * t**2
        wave = np.zeros_like(t)
        for multiplier, amplitude in coefficients:
            if max_freq * multiplier + sideband < self.sample_rate / 2:
                wave += amplitude * np.sin(2 * np.pi * phase_cycles * multiplier)
        wave /= reference
        if tremolo_hz and tremolo_depth:
            wave *= (1.0 + tremolo_depth * np.sin(2 * np.pi * tremolo_hz * t)) / (1.0 + tremolo_depth)
        return wave * envelope

    def _beep_sequence(self, profile):
        segments = []
        frequencies = profile["frequencies"]

        for index, freq in enumerate(frequencies):
            segments.append(
                self._tone(
                    freq,
                    profile["beep_ms"],
                    sweep_cents=profile.get("sweep_cents", 0.0),
                )
            )

            if index < len(frequencies) - 1:
                if profile.get("group_pause_after") == index:
                    segments.append(self._silence(profile["group_pause_ms"]))
                else:
                    segments.append(self._silence(profile["gap_ms"]))

        return np.concatenate(segments) if segments else np.array([], dtype=float)

    def _fit_length(self, wave_data, target_length):
        """Fit a periodic cue and fade a truncated ending without rescaling gain."""
        target_length = _count(target_length, "target_length")
        if target_length == 0:
            return np.array([], dtype=float)
        if len(wave_data) == 0:
            return np.zeros(target_length, dtype=float)
        repeats = (target_length + len(wave_data) - 1) // len(wave_data)
        fitted = np.tile(wave_data, repeats)[:target_length]
        if fitted[-1] != 0:
            fade_len = min(target_length, max(2, int(round(self.sample_rate * 0.005))))
            fitted[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)
        fitted[-1] = 0.0
        return fitted

    def _key_level(self, level):
        """Parse documented key levels without truncating floats or accepting bools."""
        if level is None or (isinstance(level, str) and level.lower() == "off"):
            return 0
        if isinstance(level, str) and level in ("0", "2", "3", "4", "5"):
            level = int(level)
        level = _count(level, "key_click_level")
        if level != 0 and level not in self.key_click_peaks:
            raise ValueError("key_click_level must be off, 0, 2, 3, 4 or 5")
        return level

    def generate_alarm_loop_once(self, priority="high"):
        priority = priority.lower() if isinstance(priority, str) else None
        if priority not in self.alarm_profiles:
            raise ValueError("priority must be one of: high, medium, low, limit")

        profile = self.alarm_profiles[priority]
        sequence = self._beep_sequence(profile) * profile["gain"]

        if priority in ("high", "medium"):
            return np.concatenate([sequence, self._silence(profile["phrase_gap_ms"])])
        return sequence

    def generate_alarm(self, priority="high", repeats=None):
        priority = priority.lower() if isinstance(priority, str) else None
        if priority not in self.alarm_profiles:
            raise ValueError("priority must be one of: high, medium, low, limit")

        repeat_count = repeats
        if repeat_count is None:
            repeat_count = self.alarm_profiles[priority]["default_repeats"]

        repeat_count = _count(repeat_count, "repeats")
        if repeat_count == 0:
            return np.array([], dtype=float)
        loop_once = self.generate_alarm_loop_once(priority)
        if repeat_count == 1:
            return loop_once

        if priority in ("low", "limit"):
            gap = self._silence(1100 if priority == "low" else 180)
            segments = []
            for index in range(repeat_count):
                segments.append(loop_once)
                if index < repeat_count - 1:
                    segments.append(gap)
            return np.concatenate(segments)

        return np.concatenate([loop_once for _ in range(repeat_count)])

    def generate_high_priority_alarm(self, repeats=5):
        return self.generate_alarm("high", repeats=repeats)

    def generate_medium_priority_alarm(self, repeats=4):
        return self.generate_alarm("medium", repeats=repeats)

    def generate_low_priority_alarm(self):
        return self.generate_alarm("low", repeats=1)

    def generate_limit_alert(self, key_click_level=4):
        """Tie limit-alert gain to the same level ratios as the key click."""
        level = self._key_level(key_click_level)
        if level == 0:
            return np.array([], dtype=float)
        profile = self.alarm_profiles["limit"]
        return (self._beep_sequence(profile) * profile["gain"]
                * self.key_click_peaks[level] / self.key_click_peaks[4])

    def generate_key_click(self, level=3):
        level = self._key_level(level)
        if level == 0:
            return np.array([], dtype=float)

        click = self._tone(
            1760.0,
            22,
            harmonics=((1, 1.0), (2, 0.22), (4, 0.08)),
            attack_ms=1.4,
            release_ms=5,
            sweep_cents=18.0,
        )
        return click * self.key_click_peaks[level]

    def generate_user_callback_alarm(self):
        return self.generate_alarm("medium", repeats=2)

    def generate_syringe_near_empty_alarm(self, priority="medium"):
        priority = priority.lower() if isinstance(priority, str) else None
        if priority not in ("medium", "low"):
            raise ValueError("priority must be medium or low")

        repeats = 2 if priority == "medium" else 1
        return self.generate_alarm(priority, repeats=repeats)

    def generate_syringe_volume_near_empty_alarm(self):
        return self.generate_alarm("medium", repeats=2)

    def generate_syringe_empty_alarm(self):
        return self.generate_alarm("high", repeats=3)

    def generate_kvo_in_progress_alarm(self):
        return self.generate_alarm("medium", repeats=2)

    def generate_system_advisory_alarm(self):
        return self.generate_alarm("low", repeats=1)

    def generate_continuous_two_tone_alarm(
        self, duration_sec=8.0, low_freq=620.0, high_freq=932.3, segment_ms=230,
    ):
        """Alternate two synthetic tones on an integer sample grid."""
        duration_sec = _number(duration_sec, "duration_sec", 0)
        segment_ms = _number(segment_ms, "segment_ms", 0, strict=True)
        low_freq = _frequency(low_freq, self.sample_rate)
        high_freq = _frequency(high_freq, self.sample_rate)
        total_samples = self._samples(duration_sec * 1000)
        segment_samples = self._samples(segment_ms)
        segments = []
        for index, start in enumerate(range(0, total_samples, segment_samples)):
            length = min(segment_samples, total_samples - start)
            freq = low_freq if index % 2 == 0 else high_freq
            segments.append(self._tone(
                freq, length * 1000.0 / self.sample_rate,
                harmonics=((1, 1.0), (2, 0.24), (3, 0.12), (5, 0.04)),
                attack_ms=3, release_ms=4, sweep_cents=3.0,
                tremolo_hz=10.0, tremolo_depth=0.05,
            ) * 0.88)
        return np.concatenate(segments) if segments else np.array([], dtype=float)

    def generate_system_fault_alarm(self, duration_sec=8.0):
        return self.generate_continuous_two_tone_alarm(duration_sec=duration_sec)

    def generate_motor_fault_alarm(self, duration_sec=8.0):
        """Layer two-tone and high-priority cues as a synthetic scenario preset."""
        duration_sec = _number(duration_sec, "duration_sec", 0)
        base = self.generate_continuous_two_tone_alarm(
            duration_sec=duration_sec,
            low_freq=554.37,
            high_freq=880.0,
            segment_ms=190,
        )
        high_alarm = self._fit_length(
            self.generate_alarm("high", repeats=max(1, int(np.ceil(duration_sec / 2)))),
            len(base),
        )
        return base * 0.80 + high_alarm * 0.20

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


MedfusionModel4000PumpSoundSynthesizer = Medfusion4000PumpSoundSynthesizer
