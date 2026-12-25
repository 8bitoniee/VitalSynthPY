"""Doppler-inspired flow sound effects built from oscillator clouds and noise.

Preset names describe sound-design targets only. No medical measurement is
inferred from them, and the cues are not intended for clinical identification.
Every oscillator and noise source is synthesized from scratch; no recordings
are bundled. The six profiles combine a low-rate oscillator bus, bandpass
filtered noise, and a slow breathing modulation.
"""

import math
import random
from numbers import Integral, Real

import numpy as np
from scipy.io import wavfile

TAU = math.tau
BASE = 8000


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


class DopplerSoundSynthesizer:
    """Render the six Doppler presets as standalone triggers or seamless loops.

    Each stream is a sequence of (time, amplitude, center Hz, spread Hz) points
    with time running from 0 to 1000 per cycle. Frequency does not scale with
    tempo. These contours are hand-designed, not sampled or replayed waveforms.
    """

    def __init__(self, sample_rate=48000):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")
        if self.sample_rate % BASE:
            raise ValueError("sample_rate must be a multiple of 8000")
        self._factor = self.sample_rate // BASE

        self.profiles = {
            # KPF-233: low leading rush, then a shorter, brighter pulse.
            "mitral": [
                [(30, 0, 120, 45), (82, .24, 220, 36), (112, .14, 117, 39),
                 (165, .52, 122, 42), (221, 1, 146, 56), (274, .52, 143, 48),
                 (337, .23, 107, 32), (431, 0, 81, 30)],
                [(485, 0, 76, 25), (565, .18, 105, 42), (625, .4, 147, 55),
                 (674, .68, 261, 94), (724, .32, 168, 43), (803, 0, 89, 34)],
                [(150, 0, 285, 76), (220, .38, 380, 100), (298, 0, 192, 59)],
            ],
            # SPF-0: a softer low doublet, with subtle breathing modulation.
            "tricuspid": [
                [(20, 0, 78, 27), (69, .31, 139, 61), (143, .39, 75, 28),
                 (215, .91, 99, 33), (283, .58, 86, 30), (398, 0, 66, 21)],
                [(432, 0, 66, 28), (506, .37, 83, 29), (576, 1, 111, 54),
                 (630, .61, 154, 64), (741, .18, 89, 33), (843, 0, 66, 22)],
                [(460, 0, 258, 78), (546, .32, 304, 118), (626, .53, 504, 127),
                 (732, 0, 167, 67)],
            ],
            # KSF-343: borrow the bright rising jet and long descending edge.
            "aortic": [
                [(26, 0, 161, 54), (62, .23, 278, 106), (96, .78, 566, 154),
                 (129, 1, 686, 153), (176, .86, 637, 139), (241, .61, 498, 104),
                 (301, .32, 267, 60), (358, .12, 197, 42), (419, 0, 110, 30)],
                [(13, 0, 106, 36), (71, .34, 161, 40), (142, .28, 191, 53),
                 (301, 0, 127, 42)],
                [(361, 0, 125, 44), (400, .32, 191, 33), (442, .18, 178, 45),
                 (522, 0, 100, 34)],
            ],
            # KSF-211: a rounder sweep over a sustained low-frequency current.
            "pulmonary": [
                [(36, 0, 127, 40), (85, .34, 216, 93), (132, .63, 314, 142),
                 (222, 1, 591, 172), (262, .85, 478, 169), (308, .77, 305, 108),
                 (370, .38, 213, 61), (470, 0, 117, 36)],
                [(14, 0, 83, 28), (104, .39, 91, 40), (207, .41, 103, 47),
                 (297, .23, 109, 35), (538, 0, 72, 21)],
            ],
            # KPF-332: two broad swells and a smaller, split accent.
            "pulmonary_vein": [
                [(20, 0, 74, 22), (91, .49, 97, 34), (158, .58, 127, 46),
                 (224, .38, 112, 30), (319, .14, 76, 27), (378, 0, 65, 19)],
                [(364, 0, 77, 23), (407, .46, 105, 39), (464, 1, 230, 71),
                 (505, .74, 198, 62), (591, .23, 99, 31), (660, 0, 85, 27)],
                [(722, 0, 146, 50), (785, .66, 384, 120), (815, .46, 266, 116),
                 (842, .53, 484, 136), (897, 0, 180, 52)],
            ],
            # SSF-0: brief broadband swish with a soft low after-pulse.
            "subclavian": [
                [(46, 0, 268, 74), (76, .37, 574, 187), (113, .78, 731, 211),
                 (164, .52, 690, 210), (208, .32, 438, 154),
                 (257, .23, 314, 94), (332, 0, 164, 61)],
                [(22, 0, 64, 17), (89, .47, 83, 28), (180, .32, 77, 41),
                 (264, .42, 59, 22), (304, .82, 47, 13), (356, 0, 53, 13)],
            ],
        }

        # Low background frequency, low and high background gains, breathing depth.
        self.textures = {
            "mitral": (97, .064, .047, .07),
            "tricuspid": (63, .145, .043, .22),
            "aortic": (142, .126, .023, .05),
            "pulmonary": (83, .181, .052, .10),
            "pulmonary_vein": (76, .029, .017, .13),
            "subclavian": (54, .24, .049, .19),
        }

    def _add_stream(self, dst, shape, rng, pitch, amount, shift, particles=36):
        """Integrate a cloud of frequencies through the velocity contour."""
        waves = [(max(-2.3, min(2.3, rng.gauss(0, 1))), rng.random() * TAU)
                 for _ in range(particles)]
        norm = amount * math.sqrt(2 / particles)
        unit = TAU * pitch / BASE
        for (t, a, f, w), (end, b, g, v) in zip(shape, shape[1:]):
            start = round((t + shift) * len(dst) / 1000)
            count = round((end + shift) * len(dst) / 1000) - start
            acc = [0.] * count
            for j, (z, phase) in enumerate(waves):
                z1 = .78 * z + .62 * rng.gauss(0, 1)
                step = unit * max(26, f + w * z)
                slope = (unit * max(26, g + v * z1) - step) / count
                for i in range(count):
                    acc[i] += math.sin(phase)
                    phase += step
                    step += slope
                waves[j] = z1, phase % TAU
            for i, val in enumerate(acc):
                u = i / count
                dst[start + i] += norm * val * (a + (b - a) * u * u * (3 - 2 * u))

    def _add_noise(self, dst, excitation, center, width, gain):
        """Bandpass white noise to keep flow texture free of sustained tones."""
        if not gain:
            return
        r = math.exp(-math.pi * width / BASE)
        a = 2 * r * math.cos(TAU * center / BASE)
        b = r * r
        scale = math.sqrt(1.5 * (1 - b)) * gain
        x1 = x2 = y1 = y2 = 0.
        # Prime the filter with the loop tail until its initial state decays.
        warmup = math.ceil(20 * BASE / (math.pi * width))
        for i in range(-warmup, len(dst)):
            x = excitation[i % len(dst)]
            y = x - x2 + a * y1 - b * y2
            if i >= 0:
                dst[i] += scale * y
            x2, x1, y2, y1 = x1, x, y1, y

    def _beat(self, name, rng, length, index, bpm, pitch):
        dst = [0.] * length
        depth = self.textures[name][3]
        breath = math.sin(TAU * (index * 60 / bpm / 4.6 + .08))
        amount = (1 + depth * breath) * rng.uniform(.93, 1.07)
        pitch = pitch * rng.uniform(.963, 1.037)
        for shape in self.profiles[name]:
            self._add_stream(dst, shape, rng, pitch,
                             amount * rng.uniform(.91, 1.09), rng.uniform(-8, 8))
        return dst

    def _interpolate(self, src, frames, circular=False):
        """Cubic interpolation with exact frame counts and optional wraparound."""
        n = len(src)
        padded = [src[-1]] + src + src[:2] if circular else [0.] + src + [0., 0.]
        for k in range(frames):
            i, remainder = divmod(k * n, frames)
            t = remainder / frames
            a, b, c, d = padded[i:i + 4]
            p = .5 * (c - a)
            q = .5 * (2 * a - 5 * b + 4 * c - d)
            r = .5 * (3 * (b - c) + d - a)
            yield b + t * (p + t * (q + t * r))

    def _render(self, name, bpm, cycles, variation, pitch, ambience, seed):
        """Return (loop_samples, single_length) as unit-scale floating point."""
        # Use identical beat timing for all presets at the same seed and tempo.
        clock = random.Random(seed)
        rng = random.Random(f"{seed}:{name}")
        period = self.sample_rate * 60 / bpm
        jitter = [clock.uniform(-variation, variation) for _ in range(cycles)]
        mean = sum(jitter) / len(jitter)
        pos = 0.
        samples = []
        low, rumble, hiss, _ = self.textures[name]
        bands = [(low, .83 * low, rumble), (760, 930, hiss)]
        if name == "tricuspid":
            bands.append((1060, 94, .056))
        noise = [[] for _ in bands] if ambience else []
        single = 0
        for i, offset in enumerate(jitter):
            pos += period * (1 + offset - mean)
            end = round(pos)
            count = end - len(samples)
            n = round(count / self._factor)
            samples.extend(self._interpolate(
                self._beat(name, rng, n, i, bpm, pitch), n * self._factor))
            # Preserve the original random draw order for every pulse.
            for channel in noise:
                channel.extend(rng.uniform(-1, 1) for _ in range(n))
            # Resolve fractional bus frames at the silent boundary.
            if len(samples) > end:
                del samples[end:]
            elif len(samples) < end:
                samples.extend([0.] * (end - len(samples)))
            samples[-1] = 0.
            if i == 0:
                single = len(samples)
        if noise:
            bed = [0.] * len(noise[0])
            for channel, (center, width, level) in zip(noise, bands):
                self._add_noise(bed, channel, center, width, level * ambience)
            for i, value in enumerate(
                    self._interpolate(bed, len(samples), circular=True)):
                samples[i] += value
        rms = math.sqrt(sum(v * v for v in samples) / len(samples))
        gain = min(.079 / rms, .86 / max(map(abs, samples)))
        return np.asarray(samples, dtype=float) * gain, single

    def _fade_edges(self, samples):
        """Apply a 5 ms cosine edge fade to a standalone trigger."""
        fade = round(.005 * self.sample_rate)
        for i in range(fade):
            weight = .5 - .5 * math.cos(math.pi * i / (fade - 1))
            samples[i] *= weight
            samples[-1 - i] *= weight
        return samples

    def _zero_endpoints(self, samples):
        if len(samples):
            samples[0] = 0.
            samples[-1] = 0.
        return samples

    def _validate(self, profile, bpm, cycles, variation, pitch, ambience):
        if profile not in self.profiles:
            raise ValueError(
                "profile must be one of: " + ", ".join(self.profiles))
        bpm = _number(bpm, "bpm")
        cycles = _count(cycles, "cycles")
        variation = _number(variation, "variation", 0)
        pitch = _number(pitch, "pitch")
        ambience = _number(ambience, "ambience", 0)
        if not 30 <= bpm <= 180:
            raise ValueError("bpm must be between 30 and 180")
        if not 1 <= cycles <= 60:
            raise ValueError("cycles must be between 1 and 60")
        if not 0 <= variation <= .15:
            raise ValueError("variation must be between 0 and 0.15")
        if not .5 <= pitch <= 1.5:
            raise ValueError("pitch must be between 0.5 and 1.5")
        if not 0 <= ambience <= 3:
            raise ValueError("ambience must be between 0 and 3")
        return bpm, cycles, variation, pitch, ambience

    def generate_pair(self, profile, *, bpm=66, cycles=11, variation=.04,
                      pitch=1., ambience=1., seed=42):
        """Render a profile once and return (single_trigger, loop) arrays."""
        bpm, cycles, variation, pitch, ambience = self._validate(
            profile, bpm, cycles, variation, pitch, ambience)
        loop, single = self._render(
            profile, bpm, cycles, variation, pitch, ambience, seed)
        trigger = self._fade_edges(loop[:single].copy())
        return self._zero_endpoints(trigger), self._zero_endpoints(loop.copy())

    def generate_single(self, profile, *, bpm=66, cycles=11, variation=.04,
                        pitch=1., ambience=1., seed=42):
        return self.generate_pair(
            profile, bpm=bpm, cycles=cycles, variation=variation,
            pitch=pitch, ambience=ambience, seed=seed)[0]

    def generate_loop(self, profile, *, bpm=66, cycles=11, variation=.04,
                      pitch=1., ambience=1., seed=42):
        return self.generate_pair(
            profile, bpm=bpm, cycles=cycles, variation=variation,
            pitch=pitch, ambience=ambience, seed=seed)[1]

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


DopplerFlowSoundSynthesizer = DopplerSoundSynthesizer
