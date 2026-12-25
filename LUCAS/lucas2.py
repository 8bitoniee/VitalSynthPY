"""LUCAS 2-style mechanical chest-compression cues built from resonators and noise.

Noise drives resonators to simulate casing vibration and friction; a sliding
oscillator and rapidly decaying sine waves recreate the drive mechanism and
impacts. Timing and spectrum were guided by public demonstration material for
sound design only. No device recordings are used or redistributed, and the cues
are not a certified emulation of any resuscitation device.
"""

import math
import random
from numbers import Integral, Real

import numpy as np
from scipy.io import wavfile

TAU = math.tau
DEFAULT_ROOM = 0.10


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


class Lucas2SoundSynthesizer:
    def __init__(self, sample_rate=48000):
        self.sample_rate = _count(sample_rate, "sample_rate")
        if self.sample_rate == 0:
            raise ValueError("sample_rate must be a positive integer")

    def _envelope(self, length, points):
        """Build a piecewise linear envelope with times in milliseconds."""
        out = [0.] * length
        for (ms, v), (end, target) in zip(points, points[1:]):
            i = round(ms * self.sample_rate / 1000)
            j = round(end * self.sample_rate / 1000)
            slope = (target - v) / (j - i)
            for k in range(i, min(j, length)):
                out[k] = v + slope * (k - i)
        return out

    def _resonance(self, out, noise, env, freq, bandwidth, level):
        """Drive a two-pole bandpass filter with white noise and compensate for bandwidth."""
        r = math.exp(-math.pi * bandwidth / self.sample_rate)
        a = 2 * r * math.cos(TAU * freq / self.sample_rate)
        b = r * r
        gain = math.sqrt((1 - b) / 2) * level
        offset = int(freq) % len(noise)
        y1 = y2 = x1 = x2 = 0.
        for i, amp in enumerate(env):
            x = noise[i - offset]
            y = (x - x2) + a * y1 - b * y2
            out[i] += gain * amp * y
            x2, x1 = x1, x
            y2, y1 = y1, y

    def _stroke(self, rng, second, whine):
        n = round(.32 * self.sample_rate)
        out = [0.] * n
        noise = [rng.uniform(-1.732, 1.732) for _ in range(n)]
        pitch = rng.uniform(.989, 1.011)
        # Friction builds as the stroke begins. The casing and frame resonate briefly at reversal.
        body = self._envelope(n, [(0, 0), (25, .18), (43, .36), (79, .32),
                                  (93, .6), (101, 1), (117, .85), (138, .51),
                                  (179, .32), (227, .13), (310, 0)])
        modes = [
            (116, 30, .76), (231, 42, 1.18), (362, 67, .5),
            (467, 52, .48 if second else .74), (632, 115, .63 if second else .41),
            (836, 130, .42), (1100, 140, .12), (1440, 160, .09),
            (2450, 430, .18 if second else .12), (5550, 1400, .13),
        ]
        for f, width, level in modes:
            self._resonance(out, noise, body, f * pitch, width, level)

        # Gear friction remains audible between impacts.
        air = self._envelope(n, [(0, 0), (38, .65), (90, 1), (142, .83),
                                 (238, .55), (295, .46), (319, 0)])
        for f, width, level in [(245, 60, .29), (495, 65, .21), (2580, 520, .17),
                                (3780, 1050, .11), (6850, 2800, .19)]:
            self._resonance(out, noise, air, f, width, level)

        # The pitch of the gear whine rises more noticeably on the return stroke.
        drive = self._envelope(n, [(0, 0), (18, .11), (43, .4), (67, .53),
                                   (87, .94), (101, 1), (117, .83), (143, .46),
                                   (164, .11), (210, 0)])
        gain = whine * (1.32 if second else .83)
        self._resonance(out, noise, drive[:self.sample_rate // 4],
                        1820 * pitch, 105, gain * .78)
        hz = self._envelope(n, [(0, 1760 if second else 1810),
                                (61, 1770 if second else 1850),
                                (87, 1790), (116, 1860), (154, 1870), (210, 1820)])
        phase = rng.random() * TAU
        for i in range(round(.21 * self.sample_rate)):
            phase += TAU / self.sample_rate * (
                hz[i] * pitch + 19 * math.sin(TAU * 48 * i / self.sample_rate))
            out[i] += gain * .84 * drive[i] * math.sin(phase)

        # Offset the impact and rebound times for each direction of travel.
        for ms, level in ([(72, .75), (94, 1)] if second else [(90, 1), (112, .38)]):
            pos = ms + rng.uniform(-2, 2)
            snap = self._envelope(n, [(pos, 0), (pos + 1, 1), (pos + 5, .63),
                                      (pos + 12, .32), (pos + 35, .1), (pos + 72, 0)])
            for f, width, amp in [(3390, 410, .52), (4300, 760, .40), (8150, 2400, .28)]:
                self._resonance(out, noise, snap[:self.sample_rate // 5],
                                f * pitch, width, amp * level)
            start = round(pos * self.sample_rate / 1000)
            for i in range(round(.085 * self.sample_rate)):
                t = i / self.sample_rate
                out[start + i] += level * math.exp(-530 * t) * (
                    1.45 * math.sin(TAU * 3630 * pitch * t)
                    + .86 * math.sin(TAU * 7310 * t))
                out[start + i] += level * math.exp(-62 * t) * (
                    1.65 * math.sin(TAU * 234 * pitch * t)
                    + 1.12 * math.sin(TAU * 463 * t))
        # Attenuate high frequencies radiated by the casing.
        low = 0.
        for i, v in enumerate(out):
            low += .46 * (v - low)
            out[i] = low
        return out

    def _synthesize(self, cycles=1, bpm=102, seed=42, whine=1.,
                    room=DEFAULT_ROOM, loop=False):
        """Return unit-scale mono samples; in loop mode, mix the tail into the start."""
        rng = random.Random(seed)
        beat = self.sample_rate * 60 / bpm
        size = round(cycles * beat)
        mix = [0.] * (size + round(.5 * self.sample_rate))
        for i in range(cycles * 2):
            start = round(i * beat / 2)
            gain = rng.uniform(.94, 1.06)
            for j, sample in enumerate(self._stroke(rng, i % 2, whine)):
                mix[start + j] += sample * gain

        if room:
            dry = mix.copy()
            # Keep early reflections subtle so they fade before the next stroke.
            for ms, gain in [(7.7, .29), (13.1, -.24), (21.4, .19)]:
                delay = round(ms * self.sample_rate / 1000)
                for i in range(len(mix) - delay):
                    mix[i + delay] += dry[i] * gain * room
        if loop:
            for i in range(size, len(mix)):
                mix[i % size] += mix[i]
            del mix[size:]
        else:
            del mix[max(size, round((cycles - .5) * beat + .345 * self.sample_rate)):]
        scale = .89 / max(map(abs, mix))
        return np.asarray(mix, dtype=float) * scale

    def _validate(self, bpm, cycles, whine, room):
        bpm = _number(bpm, "bpm")
        cycles = _count(cycles, "cycles")
        whine = _number(whine, "whine", 0)
        room = _number(room, "room", 0)
        if not 30 <= bpm <= 200:
            raise ValueError("bpm must be between 30 and 200")
        if not 1 <= cycles <= 100:
            raise ValueError("cycles must be between 1 and 100")
        if not 0 <= whine <= 3:
            raise ValueError("whine must be between 0 and 3")
        if not 0 <= room <= 1:
            raise ValueError("room must be between 0 and 1")
        return bpm, cycles, whine, room

    def generate_single(self, bpm=102, seed=42, whine=1., room=DEFAULT_ROOM):
        """One compression and return stroke with extra decay for a trigger."""
        bpm, _, whine, room = self._validate(bpm, 1, whine, room)
        wave = self._synthesize(1, bpm, seed, whine, room, loop=False)
        return self._zero_endpoints(wave)

    def generate_loop(self, cycles=17, bpm=102, seed=42, whine=1.,
                      room=DEFAULT_ROOM):
        """A seamless loop that wraps the final decay into the beginning."""
        bpm, cycles, whine, room = self._validate(bpm, cycles, whine, room)
        wave = self._synthesize(cycles, bpm, seed, whine, room, loop=True)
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


Lucas2MechanicalCompressionSoundSynthesizer = Lucas2SoundSynthesizer
