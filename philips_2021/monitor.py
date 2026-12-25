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


class Philips2021SoundSynthesizer:
    """
    Synthesize Philips-style audible alarms using retained approximation presets.

    Earlier project notes report this mapping; source samples are not bundled:
    - high: repeated 960 Hz + strong 2880 Hz tone, about every 1 second
    - medium: repeated 720 Hz near-pure tone, about every 4 seconds
    - low: repeated 480 Hz near-pure tone, about every 6 seconds

    This is an approximation for simulation and UI prototyping. It does not use
    or redistribute proprietary Philips samples.
    """

    def __init__(self, sample_rate=48000):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

        self.priority_profiles = {
            "high": {
                "fundamental": 960.0,
                "period_ms": 1000,
                "start_delay_ms": 500,
                "repeats": 7,
                "harmonics": ((1, 0.82), (3, 1.0)),
                "attack_ms": 48,
                "hold_ms": 230,
                "release_decay": 1.05,
                "gain": 0.9,
            },
            "medium": {
                "fundamental": 720.0,
                "duration_ms": 1200,
                "period_ms": 4000,
                "start_delay_ms": 500,
                "repeats": 5,
                "harmonics": ((1, 1.0),),
                "attack_ms": 34,
                "hold_ms": 55,
                "release_decay": 3.3,
                "gain": 0.78,
            },
            "low": {
                "fundamental": 480.0,
                "duration_ms": 1700,
                "period_ms": 6000,
                "start_delay_ms": 500,
                "repeats": 4,
                "harmonics": ((1, 1.0),),
                "attack_ms": 55,
                "hold_ms": 340,
                "release_decay": 3.7,
                "gain": 0.72,
            },
        }

    def _time_vector(self, duration_ms):
        length = self._samples(duration_ms)
        if length <= 0:
            return np.array([], dtype=float)
        return np.arange(length, dtype=float) / self.sample_rate

    def _silence(self, duration_ms):
        length = self._samples(duration_ms)
        return np.zeros(max(0, length), dtype=float)

    def _philips_2021_envelope(self, duration_ms, attack_ms, hold_ms, release_decay):
        """Smooth attack, hold and exponential/cosine tail with zero endpoints.

        Short events proportionally shorten attack and hold to reserve a tail.
        One- and two-sample events are silent because both endpoints are zero.
        """
        length = self._samples(duration_ms)
        attack_ms = _number(attack_ms, "attack_ms", 0)
        hold_ms = _number(hold_ms, "hold_ms", 0)
        release_decay = _number(release_decay, "release_decay", 0)
        if length < 3:
            return np.zeros(length, dtype=float)
        attack_len = int(round(self.sample_rate * attack_ms / 1000))
        hold_len = int(round(self.sample_rate * hold_ms / 1000))
        if attack_len + hold_len > length - 2:
            scale = (length - 2) / (attack_len + hold_len)
            attack_len = int(attack_len * scale)
            hold_len = int(hold_len * scale)
        hold_end = attack_len + hold_len
        envelope = np.ones(length, dtype=float)
        if attack_len:
            x = np.linspace(0.0, 1.0, attack_len)
            envelope[:attack_len] = np.sin(x * np.pi / 2) ** 1.7
        x = np.linspace(0.0, 1.0, length - hold_end)
        envelope[hold_end:] = np.exp(-release_decay * x) * np.cos(x * np.pi / 2) ** 0.62
        envelope[0] = envelope[-1] = 0.0
        return envelope

    def _priority_tone(self, profile):
        """Shape the timbre at a fixed harmonic reference before applying gain."""
        duration_ms = profile.get("duration_ms", profile.get("period_ms"))
        fundamental = _frequency(profile["fundamental"], self.sample_rate)
        if fundamental + 5 >= self.sample_rate / 2:
            raise ValueError("fundamental and modulation sidebands must stay below Nyquist")
        coefficients = [(_number(k, "harmonic", 0, strict=True),
                         _number(a, "harmonic amplitude")) for k, a in profile["harmonics"]]
        reference = sum(abs(a) for _, a in coefficients)
        if not reference or not np.isfinite(reference):
            raise ValueError("harmonics must have a finite, nonzero amplitude sum")
        t = self._time_vector(duration_ms)
        wave = np.zeros_like(t)
        for harmonic, amplitude in coefficients:
            if fundamental * harmonic + 5 < self.sample_rate / 2:
                wave += amplitude * np.sin(2 * np.pi * fundamental * harmonic * t)
        # The modulation is a design choice, not a measured clinical requirement.
        wave *= (1.0 + 0.004 * np.sin(2 * np.pi * 5.0 * t)) / (1.004 * reference)
        return wave * self._philips_2021_envelope(
            duration_ms, profile["attack_ms"], profile["hold_ms"], profile["release_decay"]
        )

    def _samples(self, duration_ms):
        """Round once to the sample grid; reject positive sub-sample durations."""
        duration_ms = _number(duration_ms, "duration_ms", 0)
        length = int(round(self.sample_rate * duration_ms / 1000.0))
        if duration_ms > 0 and length == 0:
            raise ValueError("positive duration must round to at least one sample")
        return length

    def _profile(self, priority):
        priority = priority.lower() if isinstance(priority, str) else None
        if priority not in self.priority_profiles:
            raise ValueError("priority must be high, medium or low")
        return self.priority_profiles[priority]

    def _pulse_train(self, tone, heart_rate, beats):
        """Schedule beat onsets cumulatively to avoid per-beat rounding drift."""
        heart_rate = _number(heart_rate, "heart_rate", 0, strict=True)
        beats = _count(beats, "beats")
        interval_samples = self.sample_rate * 60.0 / heart_rate
        if interval_samples < len(tone):
            raise ValueError("heart-rate interval is shorter than the pulse")
        length = int(round(beats * interval_samples))
        result = np.zeros(length, dtype=float)
        for index in range(beats):
            start = int(round(index * interval_samples))
            result[start:start + len(tone)] = tone
        return result

    def generate_alarm(self, priority="high", repeats=None, include_initial_delay=True):
        """Render a finite preview; disable the 500 ms lead-in for event playback.

        Zero repeats return no samples. The preview omits the final period gap;
        use generate_alarm_loop_once for cyclic playback.
        """
        profile = self._profile(priority)
        count = _count(profile["repeats"] if repeats is None else repeats, "repeats")
        if not isinstance(include_initial_delay, (bool, np.bool_)):
            raise ValueError("include_initial_delay must be a boolean")
        if count == 0:
            return np.array([], dtype=float)
        tone = self._priority_tone(profile) * profile["gain"]
        period_samples = self._samples(profile["period_ms"])
        if period_samples < len(tone):
            raise ValueError("alarm period must accommodate the tone")
        gap = np.zeros(period_samples - len(tone))
        segments = []
        if include_initial_delay:
            segments.append(self._silence(profile["start_delay_ms"]))
        for index in range(count):
            segments.append(tone)
            if index < count - 1:
                segments.append(gap)
        return np.concatenate(segments)

    def generate_alarm_loop_once(self, priority="high"):
        """Return exactly one period, including silence and excluding preview delay."""
        profile = self._profile(priority)
        tone = self._priority_tone(profile) * profile["gain"]
        period_samples = self._samples(profile["period_ms"])
        if period_samples < len(tone):
            raise ValueError("alarm period must accommodate the tone")
        return np.concatenate([tone, np.zeros(period_samples - len(tone))])

    def generate_spo2_pulse(self, spo2=98, heart_rate=72, beats=12):
        """
        Philips 2021 alarm samples are priority tones, not SpO2 beeps. This keeps
        the project utility sound but maps it to the same pure, rounded family.
        """
        spo2 = _number(spo2, "spo2", 0)
        if spo2 > 100:
            raise ValueError("spo2 must be in [0, 100]")
        pulse_ms = 90
        freq = min(960.0, max(480.0, 900.0 - (100 - spo2) * 18.0))

        profile = {
            "fundamental": freq,
            "duration_ms": pulse_ms,
            "harmonics": ((1, 1.0),),
            "attack_ms": 18,
            "hold_ms": 20,
            "release_decay": 3.5,
        }

        tone = self._priority_tone(profile) * 0.48
        return self._pulse_train(tone, heart_rate, beats)

    def generate_qrs_beep(self, heart_rate=75, beats=10):
        pulse_ms = 60
        profile = {
            "fundamental": 720.0,
            "duration_ms": pulse_ms,
            "harmonics": ((1, 1.0),),
            "attack_ms": 12,
            "hold_ms": 12,
            "release_decay": 4.2,
        }

        tone = self._priority_tone(profile) * 0.42
        return self._pulse_train(tone, heart_rate, beats)

    def generate_prompt_ok(self):
        first = self._priority_tone(
            {
                "fundamental": 720.0,
                "duration_ms": 95,
                "harmonics": ((1, 1.0),),
                "attack_ms": 18,
                "hold_ms": 25,
                "release_decay": 3.4,
            }
        )
        second = self._priority_tone(
            {
                "fundamental": 960.0,
                "duration_ms": 120,
                "harmonics": ((1, 0.9), (3, 0.22)),
                "attack_ms": 20,
                "hold_ms": 34,
                "release_decay": 3.2,
            }
        )
        return np.concatenate([first * 0.42, self._silence(55), second * 0.42])

    def generate_prompt_error(self):
        first = self._priority_tone(
            {
                "fundamental": 480.0,
                "duration_ms": 180,
                "harmonics": ((1, 1.0),),
                "attack_ms": 28,
                "hold_ms": 60,
                "release_decay": 2.2,
            }
        )
        second = self._priority_tone(
            {
                "fundamental": 360.0,
                "duration_ms": 210,
                "harmonics": ((1, 1.0),),
                "attack_ms": 30,
                "hold_ms": 70,
                "release_decay": 2.0,
            }
        )
        return np.concatenate([first * 0.5, self._silence(90), second * 0.48])

    def generate_prompt_key(self):
        profile = {
            "fundamental": 720.0,
            "duration_ms": 45,
            "harmonics": ((1, 1.0),),
            "attack_ms": 8,
            "hold_ms": 10,
            "release_decay": 5.0,
        }
        return self._priority_tone(profile) * 0.28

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


PhilipsMonitorSoundSynthesizer = Philips2021SoundSynthesizer
