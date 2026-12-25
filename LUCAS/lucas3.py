"""LUCAS 3-style mechanical chest-compression cues built from resonators and noise.

Each stroke has two contacts. Damped oscillators and noise-driven resonators
simulate casing vibration, with a brief gear sound between contacts. Timing and
timbre were guided by public demonstration material for sound design only. No
device recordings are used or redistributed, and the cues are not a certified
emulation of any resuscitation device.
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


class Lucas3SoundSynthesizer:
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
        # The return stroke starts with a harder knock and rebounds more softly.
        n = round(.28 * self.sample_rate)
        out = [0.] * n
        noise = [rng.uniform(-1.732, 1.732) for _ in range(n)]
        pitch = rng.uniform(.98, 1.02)
        gap = (92 if second else 71) + rng.uniform(-4, 4)
        for rebound, (ms, gain) in enumerate([(9, 1.05 if second else .94),
                                              (9 + gap, .47 if second else 1.15)]):
            # Brief contact and slower decay of the frame.
            body = self._envelope(n, [(ms, 0), (ms + 3, 1), (ms + 11, .77),
                                      (ms + 21, .35), (ms + 42, .24),
                                      (ms + 83, .085), (ms + 154, 0)])
            modes = [(225, 42, .28), (271, 35, .48),
                     (365, 32, .72 if rebound or second else .36),
                     (463, 53, .31 if rebound else .7), (592, 60, .31),
                     (735, 84, .25), (995, 134, .12), (1460, 155, .14)]
            for f, width, strength in modes:
                self._resonance(out, noise, body, f * pitch, width, strength * gain)
            click = self._envelope(n, [(ms, 0), (ms + 1, 1), (ms + 6, .51),
                                       (ms + 18, .12), (ms + 38, 0)])
            for f, width, strength in [(810, 240, .45), (1620, 340, .3),
                                       (2560, 520, .16)]:
                self._resonance(out, noise, click, f * pitch, width, strength * gain)
            start = round(ms * self.sample_rate / 1000)
            for i in range(round(.096 * self.sample_rate)):
                t = i / self.sample_rate
                hz = (382 if rebound else 476) * pitch
                out[start + i] += gain * math.exp(-84 * t) * (
                    .66 * math.sin(TAU * hz * t) + .42 * math.sin(TAU * 276 * t))

        # Short gear noise between the two contacts.
        drive = self._envelope(n, [(0, 0), (21, .25), (gap - 19, 1), (gap, .73),
                                   (gap + 22, .26), (gap + 70, 0)])
        for f, width, level in [(1460, 90, .09), (1920, 88, .22),
                                (2140, 170, .075), (3770, 610, .105)]:
            self._resonance(out, noise, drive, f * pitch, width, whine * level)
        low = 0.
        for i, v in enumerate(out):
            low += .40 * (v - low)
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
            gain = rng.uniform(.88, 1.12)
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
            del mix[max(size, round((cycles - .5) * beat + .303 * self.sample_rate)):]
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


Lucas3MechanicalCompressionSoundSynthesizer = Lucas3SoundSynthesizer
