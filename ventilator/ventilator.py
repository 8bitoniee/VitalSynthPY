"""Mechanical ventilator breath cues built from resonators and modulated noise.

Decaying sine waves model the pump impact; randomly modulated oscillators
generate airflow and valve noise, with separate decay times for different
frequency bands. Timing, frequency bands and envelopes follow a public
reference recording for sound design only. No audio samples are bundled, no
room reverb is added, and the cues are not a certified device emulation.
"""

import math
import random
from numbers import Integral, Real

import numpy as np
from scipy.io import wavfile

TAU = math.tau
BPM = 17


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


class VentilatorSoundSynthesizer:
    def __init__(self, sample_rate=48000):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

    def _frames(self, ms):
        return round(ms * self.sample_rate / 1000)

    def _band_noise(self, rng, count, center, width):
        """Modulate two quadrature oscillators with smooth random signals.

        This produces band-limited airflow noise without sustained tones.
        """
        step = complex(math.cos(TAU * center / self.sample_rate),
                       math.sin(TAU * center / self.sample_rate))
        carrier = 1 + 0j
        span = max(2, round(.7 * self.sample_rate / width))
        weights = [.5 - .5 * math.cos(math.pi * k / span) for k in range(span)]

        def point():
            return complex(rng.gauss(0, 1), rng.gauss(0, 1))

        prev = point()
        while count > 0:
            nxt = point()
            delta = nxt - prev
            for w in weights[:count]:
                yield (carrier * (prev + delta * w)).real
                carrier *= step
            count -= span
            prev = nxt

    def _layer(self, mix, rng, start, shape, bands, gain):
        """Use (ms, amplitude) envelope points and (center Hz, bandwidth Hz, RMS dB) bands."""
        length = self._frames(shape[-1][0])
        sound = [0.] * length
        for freq, width, db in bands:
            # Cosine interpolation reduces the variance to 3/4 of its original value.
            amp = 10 ** (db / 20) / math.sqrt(.75)
            for i, v in enumerate(self._band_noise(rng, length, freq, width)):
                sound[i] += v * amp
        for (a, v), (b, end) in zip(shape, shape[1:]):
            first, last = self._frames(a), self._frames(b)
            slope = (end - v) / (last - first)
            for i in range(first, last):
                mix[start + i] += gain * sound[i] * (v + slope * (i - first))

    def _pump(self, mix, rng, gain):
        """Model the pump impact and casing vibration with independently decaying resonances."""
        start = self._frames(36)
        detune = rng.uniform(.985, 1.015)
        for hz, volume, decay in [(204, .38, .014), (79, .145, .021),
                                  (66, .068, .078), (222, .052, .068),
                                  (390, .035, .009), (367, .014, .074),
                                  (1020, .044, .011), (1390, .031, .008)]:
            phase = TAU * hz * detune / self.sample_rate
            for i in range(round(9 * decay * self.sample_rate)):
                t = i / self.sample_rate
                attack = min(1., t / .002)
                mix[start + i] += gain * volume * attack * math.sin(i * phase) * math.exp(-t / decay)
        self._layer(mix, rng, start,
                    [(0, 0), (3, 1), (9, .6), (26, .22), (90, .1),
                     (155, .035), (310, 0)],
                    [(560, 215, -43), (1110, 340, -33), (1510, 390, -34),
                     (2430, 450, -38), (3970, 1150, -42)], gain)

    def _intake(self, mix, rng, scale, gain):
        # Combine a steady hiss with lower frequencies as the valve opens and closes.
        hold = 1530 * scale
        start = self._frames(52)
        env = [(0, 0), (40, .95), (95, 1.45), (195, 1.12), (320, .96)]
        t = 370
        while t < hold - 85:
            env.append((t, rng.uniform(.88, 1.1)))
            t += rng.uniform(42, 105)
        env.extend([(hold - 60, 1), (hold - 33, .86), (hold - 18, .25),
                    (hold + 35, .13), (hold + 110, .06), (hold + 185, 0)])
        self._layer(mix, rng, start, env,
                    [(2180, 205, -54), (2690, 170, -56), (3180, 520, -59),
                     (3830, 410, -56), (4620, 330, -51), (4910, 310, -52),
                     (5840, 410, -57), (6940, 290, -51), (7450, 135, -56),
                     (8650, 1200, -61), (10300, 1250, -65)], gain)
        self._layer(mix, rng, start,
                    [(0, 0), (69, 1), (170, .69), (360, .1),
                     (.65 * hold, .04), (.79 * hold, .77),
                     (.87 * hold, .27), (hold - 110, .58), (hold, 0)],
                    [(2120, 130, -53), (2780, 240, -54), (4700, 185, -54)], gain)

    def _exhaust(self, mix, rng, start, gain):
        # A low valve knock precedes the burst of air; highs fade before the tube resonance.
        self._layer(mix, rng, start,
                    [(0, 0), (16, .18), (42, .78), (65, .72), (100, .52), (142, .32),
                     (202, .15), (300, .055), (440, .021), (680, 0)],
                    [(206, 97, -29), (420, 170, -40), (785, 205, -42)], gain)
        self._layer(mix, rng, start,
                    [(0, 0), (18, .08), (42, .38), (60, 1), (80, .87), (105, .58),
                     (145, .38), (210, .22), (290, .15), (370, .09), (495, .053),
                     (610, .029), (760, .011), (910, .002), (1100, 0)],
                    [(820, 240, -37), (1130, 390, -39), (1600, 440, -36),
                     (2100, 530, -40), (2490, 180, -30), (2800, 340, -35),
                     (3350, 360, -37), (4110, 365, -36), (4670, 480, -42)], gain)
        self._layer(mix, rng, start,
                    [(0, 0), (17, .08), (46, .33), (63, 1), (74, .75),
                     (85, .15), (104, .064), (177, .016), (260, .006), (430, 0)],
                    [(3890, 1390, -35), (6100, 220, -37), (6690, 175, -31),
                     (8050, 2100, -39), (10250, 465, -26), (12800, 2300, -38)], gain)
        # Add a brief high-pitched valve whistle near the end of the burst.
        self._layer(mix, rng, start, [(0, 0), (56, .15), (75, 1), (86, .81),
                                      (97, .19), (142, .035), (230, 0)],
                    [(4900, 290, -33), (5160, 175, -29)], gain)
        for i in range(self._frames(520)):
            t = i / self.sample_rate
            pressure = (min(t / .13, 1) * math.exp(-max(0, t - .13) / .082)
                        * min(1, (.52 - t) / .08))
            mix[start + i] += gain * .035 * math.sin(TAU * 63 * t) * pressure

    def _cycle(self, rng, bpm, thump, air, release):
        samples = [0.] * round(self.sample_rate * 60 / bpm)
        scale = BPM / bpm
        self._pump(samples, rng, thump * rng.uniform(.94, 1.06))
        self._intake(samples, rng, scale, air * rng.uniform(.77, .89))
        self._exhaust(samples, rng, self._frames(1740 * scale + rng.uniform(-4, 4)),
                      release)
        return samples

    def _synthesize(self, cycles, bpm, seed, thump, air, release):
        """Return (loop_samples, single_length) at unit scale."""
        rng = random.Random(seed)
        data = []
        for _ in range(cycles):
            data.extend(self._cycle(rng, bpm, thump, air, release))
        # Apply the same gain to both files so the first cycle has the same level in each.
        peak = max(.001, max(map(abs, data)))
        scale = min(1.45, .88 / peak)
        return np.asarray(data, dtype=float) * scale, len(data) // cycles

    def _validate(self, bpm, cycles, thump, air, release):
        bpm = _number(bpm, "bpm")
        cycles = _count(cycles, "cycles")
        thump = _number(thump, "thump", 0)
        air = _number(air, "air", 0)
        release = _number(release, "release", 0)
        if not 8 <= bpm <= 26:
            raise ValueError("bpm must be between 8 and 26")
        if not 1 <= cycles <= 30:
            raise ValueError("cycles must be between 1 and 30")
        if not all(0 <= v <= 3 for v in (thump, air, release)):
            raise ValueError("thump, air and release must each be between 0 and 3")
        return bpm, cycles, thump, air, release

    def generate_single(self, bpm=BPM, seed=17, thump=1., air=1., release=1.):
        """The first cycle, including the pause after the exhaust burst."""
        bpm, _, thump, air, release = self._validate(bpm, 1, thump, air, release)
        wave, single = self._synthesize(1, bpm, seed, thump, air, release)
        return self._zero_endpoints(wave[:single].copy())

    def generate_loop(self, cycles=4, bpm=BPM, seed=17, thump=1., air=1.,
                      release=1.):
        """Several cycles with subtle airflow variations for continuous playback."""
        bpm, cycles, thump, air, release = self._validate(
            bpm, cycles, thump, air, release)
        wave, _ = self._synthesize(cycles, bpm, seed, thump, air, release)
        return self._zero_endpoints(wave)

    @staticmethod
    def _zero_endpoints(samples):
        if len(samples):
            samples[0] = 0.
            samples[-1] = 0.
        return samples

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


MechanicalVentilatorSoundSynthesizer = VentilatorSoundSynthesizer
