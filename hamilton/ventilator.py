"""Approximate Hamilton Medical ventilator audible cues.

The alarm cadence follows public HAMILTON-C1 operator manual descriptions:
- high priority: a 5-beep sequence, repeated until reset
- medium priority: a 3-beep sequence, repeated periodically
- low priority: two beep sequences, not repeated
- technical fault: high-priority alarm when possible, at minimum a continuous buzzer

The exact pitches and timbre are synthetic approximations for simulation and UI
prototyping. No proprietary Hamilton recordings are used or redistributed.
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


class HamiltonVentilatorSoundSynthesizer:
    def __init__(self, sample_rate=48000):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

        self.alarm_profiles = {
            "high": {
                "frequencies": (1046.5, 1046.5, 1046.5, 932.3, 1046.5),
                "beep_ms": 105,
                "gap_ms": 78,
                "group_pause_after": 2,
                "group_pause_ms": 260,
                "phrase_gap_ms": 1050,
                "default_repeats": 4,
                "gain": 0.86,
                "sweep_cents": 10.0,
            },
            "medium": {
                "frequencies": (880.0, 880.0, 784.0),
                "beep_ms": 125,
                "gap_ms": 120,
                "phrase_gap_ms": 3750,
                "default_repeats": 3,
                "gain": 0.76,
                "sweep_cents": 7.0,
            },
            "low": {
                "frequencies": (659.25, 659.25),
                "beep_ms": 140,
                "gap_ms": 125,
                "sequence_gap_ms": 620,
                "default_repeats": 1,
                "gain": 0.68,
                "sweep_cents": 5.0,
            },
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
        harmonics=((1, 1.0), (2, 0.18), (3, 0.08)),
        attack_ms=7, release_ms=18, sweep_cents=0.0,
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

    def _beep_sequence(self, frequencies, beep_ms, gap_ms, sweep_cents=0.0, **kwargs):
        segments = []
        group_pause_after = kwargs.get("group_pause_after")
        group_pause_ms = kwargs.get("group_pause_ms", gap_ms)

        for index, freq in enumerate(frequencies):
            segments.append(
                self._tone(
                    freq,
                    beep_ms,
                    attack_ms=kwargs.get("attack_ms", 6),
                    release_ms=kwargs.get("release_ms", 18),
                    sweep_cents=sweep_cents,
                )
            )

            if index < len(frequencies) - 1:
                if group_pause_after == index:
                    segments.append(self._silence(group_pause_ms))
                else:
                    segments.append(self._silence(gap_ms))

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

    def generate_alarm_loop_once(self, priority="high"):
        priority = priority.lower() if isinstance(priority, str) else None
        if priority not in self.alarm_profiles:
            raise ValueError("priority must be one of: high, medium, low")

        profile = self.alarm_profiles[priority]

        if priority == "low":
            first = self._beep_sequence(
                profile["frequencies"],
                profile["beep_ms"],
                profile["gap_ms"],
                sweep_cents=profile["sweep_cents"],
            )
            second = self._beep_sequence(
                profile["frequencies"],
                profile["beep_ms"],
                profile["gap_ms"],
                sweep_cents=profile["sweep_cents"],
            )
            return np.concatenate(
                [first, self._silence(profile["sequence_gap_ms"]), second]
            ) * profile["gain"]

        phrase = self._beep_sequence(
            profile["frequencies"],
            profile["beep_ms"],
            profile["gap_ms"],
            group_pause_after=profile.get("group_pause_after"),
            group_pause_ms=profile.get("group_pause_ms", profile["gap_ms"]),
            sweep_cents=profile["sweep_cents"],
        )
        return np.concatenate([phrase, self._silence(profile["phrase_gap_ms"])]) * profile["gain"]

    def generate_alarm(self, priority="high", repeats=None):
        priority = priority.lower() if isinstance(priority, str) else None
        if priority not in self.alarm_profiles:
            raise ValueError("priority must be one of: high, medium, low")

        repeat_count = repeats
        if repeat_count is None:
            repeat_count = self.alarm_profiles[priority]["default_repeats"]

        repeat_count = _count(repeat_count, "repeats")
        if repeat_count == 0:
            return np.array([], dtype=float)
        loop_once = self.generate_alarm_loop_once(priority)
        if repeat_count == 1:
            return loop_once

        return np.concatenate([loop_once for _ in range(repeat_count)])

    def generate_high_priority_alarm(self, repeats=4):
        return self.generate_alarm("high", repeats=repeats)

    def generate_medium_priority_alarm(self, repeats=3):
        return self.generate_alarm("medium", repeats=repeats)

    def generate_low_priority_alarm(self):
        return self.generate_alarm("low", repeats=1)

    def generate_continuous_buzzer(self, duration_sec=8.0):
        duration_sec = _number(duration_sec, "duration_sec", 0)
        return self._tone(
            620.0,
            duration_sec * 1000,
            harmonics=((1, 1.0), (3, 0.34), (5, 0.12)),
            attack_ms=45,
            release_ms=90,
            tremolo_hz=7.5,
            tremolo_depth=0.12,
        ) * 0.88

    def generate_technical_fault(self, duration_sec=8.0, include_high_alarm=True):
        """Optionally layer alarm and buzzer for an explicitly synthetic fault scene.

        The manual does not specify this mix ratio. Set include_high_alarm=False
        for the standalone fallback buzzer. Mix weights reserve digital headroom.
        """
        duration_sec = _number(duration_sec, "duration_sec", 0)
        if not isinstance(include_high_alarm, (bool, np.bool_)):
            raise ValueError("include_high_alarm must be a boolean")
        buzzer = self.generate_continuous_buzzer(duration_sec=duration_sec)
        if not include_high_alarm:
            return buzzer

        high_repeats = max(1, int(np.ceil(duration_sec / 2.0)))
        high_alarm = self.generate_high_priority_alarm(repeats=high_repeats)
        high_alarm = self._fit_length(high_alarm, len(buzzer))

        return buzzer * 0.60 + high_alarm * 0.40

    def generate_touch_key(self):
        return self._tone(
            1280.0,
            42,
            harmonics=((1, 1.0), (2, 0.09)),
            attack_ms=3,
            release_ms=8,
            sweep_cents=3.0,
        ) * 0.34

    def generate_screen_locked_beep(self):
        beep = self._tone(
            960.0,
            95,
            harmonics=((1, 1.0), (2, 0.12), (3, 0.06)),
            attack_ms=5,
            release_ms=18,
            sweep_cents=4.0,
        )
        return beep * 0.52

    def generate_prompt_confirm(self):
        first = self._tone(
            960.0,
            72,
            harmonics=((1, 1.0), (2, 0.1)),
            attack_ms=5,
            release_ms=12,
            sweep_cents=4.0,
        )
        second = self._tone(
            1280.0,
            92,
            harmonics=((1, 1.0), (2, 0.08)),
            attack_ms=5,
            release_ms=16,
            sweep_cents=4.0,
        )
        return np.concatenate([first * 0.38, self._silence(58), second * 0.4])

    def generate_prompt_warning(self):
        first = self._tone(
            780.0,
            120,
            harmonics=((1, 1.0), (2, 0.14), (3, 0.06)),
            attack_ms=7,
            release_ms=20,
            sweep_cents=-4.0,
        )
        second = self._tone(
            620.0,
            150,
            harmonics=((1, 1.0), (2, 0.12), (3, 0.07)),
            attack_ms=7,
            release_ms=24,
            sweep_cents=-5.0,
        )
        return np.concatenate([first * 0.46, self._silence(95), second * 0.46])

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


HamiltonMedicalVentilatorSoundSynthesizer = HamiltonVentilatorSoundSynthesizer
