"""Audio regression checks. Run with: python -m unittest -v test_audio."""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

from basic.monitor import HeartbeatSoundSynthesizer
from basic.ui import BasicUISoundSynthesizer
from doppler.doppler import DopplerSoundSynthesizer
from hamilton.ventilator import HamiltonVentilatorSoundSynthesizer
from iec_60601.defib import DefibrillatorSoundSynthesizer
from iec_60601.monitor import IEC60601SoundSynthesizer
from lifepak.defib import LifePakSeriesDefibrillatorSoundSynthesizer
from LUCAS.lucas2 import Lucas2SoundSynthesizer
from LUCAS.lucas3 import Lucas3SoundSynthesizer
from philips_2021.monitor import Philips2021SoundSynthesizer
from smiths_medical.medfusion_4000.infusion_pump import Medfusion4000PumpSoundSynthesizer
from ventilator.ventilator import VentilatorSoundSynthesizer


SYNTHESIZERS = (
    HeartbeatSoundSynthesizer, BasicUISoundSynthesizer,
    HamiltonVentilatorSoundSynthesizer, DefibrillatorSoundSynthesizer,
    IEC60601SoundSynthesizer, LifePakSeriesDefibrillatorSoundSynthesizer,
    Philips2021SoundSynthesizer, Medfusion4000PumpSoundSynthesizer,
    DopplerSoundSynthesizer, Lucas2SoundSynthesizer, Lucas3SoundSynthesizer,
    VentilatorSoundSynthesizer,
)


def encode(synth, data, **kwargs):
    """Exercise the real writer and decode the resulting PCM samples."""
    stream = io.BytesIO()
    with contextlib.redirect_stdout(io.StringIO()):
        synth.export_audio(data, stream, **kwargs)
    stream.seek(0)
    return wavfile.read(stream)[1].astype(float)


class ExportTests(unittest.TestCase):
    def test_writer_preserves_samples_and_external_attenuation(self):
        data = np.array([0.0, 0.125, -0.25, 0.5, -1.0, 1.0])
        for cls in SYNTHESIZERS:
            with self.subTest(synth=cls.__name__):
                synth = cls()
                np.testing.assert_array_equal(encode(synth, data), np.rint(data * 32767))
                np.testing.assert_allclose(
                    encode(synth, data * 0.1), data * 0.1 * 32767, atol=0.5,
                )

    def test_gain_db_and_legacy_linear_attenuation(self):
        data = np.linspace(-0.4, 0.4, 97)
        for cls in SYNTHESIZERS:
            with self.subTest(synth=cls.__name__):
                synth = cls()
                half = encode(synth, data, gain_db=20 * np.log10(0.5))
                np.testing.assert_allclose(half, data * 0.5 * 32767, atol=0.5)
                np.testing.assert_array_equal(half, encode(synth, data, peak=0.5))
                twice = encode(synth, data, gain_db=20 * np.log10(2.0))
                np.testing.assert_allclose(twice, data * 2 * 32767, atol=0.5)
                np.testing.assert_array_equal(encode(synth, data, peak=0), np.zeros(97))

    def test_empty_and_silent_waves(self):
        for cls in SYNTHESIZERS:
            with self.subTest(synth=cls.__name__):
                self.assertEqual(len(encode(cls(), [])), 0)
                np.testing.assert_array_equal(encode(cls(), np.zeros(50)), np.zeros(50))

    def test_invalid_pcm_and_gain_are_rejected(self):
        bad = ([np.nan], [np.inf], [complex(1, 1)], [[0.1]], [1.1], ['0.1'])
        for cls in SYNTHESIZERS:
            for data in bad:
                with self.subTest(synth=cls.__name__, data=data), self.assertRaises(ValueError):
                    encode(cls(), data)
            for kwargs in ({'gain_db': np.nan}, {'gain_db': np.inf}, {'peak': -0.1},
                           {'peak': 1.1}, {'gain_db': 10000}, {'gain_db': 7}):
                with self.subTest(synth=cls.__name__, kwargs=kwargs), self.assertRaises(ValueError):
                    encode(cls(), [0.5], **kwargs)

    def test_filename_never_selects_gain_and_pathlib_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            for cls in SYNTHESIZERS:
                synth = cls()
                outputs = []
                for name in ('plain.wav', 'alarm_high.wav', 'key_click_level2.wav', 'motor_fault.wav'):
                    path = Path(folder) / name
                    with contextlib.redirect_stdout(io.StringIO()):
                        synth.export_audio(np.array([0.2, -0.3]), path)
                    outputs.append(wavfile.read(path)[1])
                for output in outputs[1:]:
                    np.testing.assert_array_equal(outputs[0], output)

    def test_key_and_limit_level_ratios_survive_export(self):
        synth = Medfusion4000PumpSoundSynthesizer()
        for generate in (synth.generate_key_click, synth.generate_limit_alert):
            low, high = generate(2), generate(5)
            ratio = 0.42 / 0.18
            np.testing.assert_allclose(high, low * ratio, atol=1e-15)
            np.testing.assert_allclose(encode(synth, high), encode(synth, low) * ratio, atol=2)
            for off in (0, 'off', 'OFF', None):
                self.assertEqual(len(encode(synth, generate(off))), 0)

    def test_export_gain_preserves_timbre(self):
        synth = Philips2021SoundSynthesizer()
        wave = synth.generate_alarm_loop_once('high')
        original, quiet = encode(synth, wave), encode(synth, wave, gain_db=-6)
        frequencies = np.fft.rfftfreq(len(wave), 1 / synth.sample_rate)
        spectra = [np.abs(np.fft.rfft(x)) for x in (original, quiet)]
        indexes = [np.argmin(abs(frequencies - hz)) for hz in (960, 2880)]
        ratios = [s[indexes[1]] / s[indexes[0]] for s in spectra]
        self.assertAlmostEqual(ratios[0], ratios[1], places=4)


class GenerationTests(unittest.TestCase):
    def test_sample_rate_validation(self):
        for cls in SYNTHESIZERS:
            for rate in (0, -44100, 44100.5, True, np.nan, np.inf, '44100'):
                with self.subTest(synth=cls.__name__, rate=rate), self.assertRaises(ValueError):
                    cls(rate)

    def test_zero_and_invalid_counts(self):
        methods = (
            HamiltonVentilatorSoundSynthesizer().generate_alarm,
            Medfusion4000PumpSoundSynthesizer().generate_alarm,
            Philips2021SoundSynthesizer().generate_alarm,
            DefibrillatorSoundSynthesizer().generate_stand_clear,
            LifePakSeriesDefibrillatorSoundSynthesizer().generate_priority1_alarm_loop,
            LifePakSeriesDefibrillatorSoundSynthesizer().generate_priority3_alarm,
        )
        for generate in methods:
            with self.subTest(method=generate.__qualname__):
                self.assertEqual(len(generate(repeats=0)), 0)
                for count in (-1, 1.5, True, np.nan, np.inf):
                    with self.assertRaises(ValueError):
                        generate(repeats=count)
        synth = Philips2021SoundSynthesizer()
        for generate in (synth.generate_spo2_pulse, synth.generate_qrs_beep):
            self.assertEqual(len(generate(beats=0)), 0)
            for beats in (-1, 1.5, True, np.nan):
                with self.assertRaises(ValueError):
                    generate(beats=beats)

    def test_priority_and_vital_validation(self):
        for cls in (Philips2021SoundSynthesizer, HamiltonVentilatorSoundSynthesizer,
                    Medfusion4000PumpSoundSynthesizer):
            for priority in ('hihg', '', None, []):
                with self.subTest(synth=cls.__name__), self.assertRaises(ValueError):
                    cls().generate_alarm(priority)
        iec = IEC60601SoundSynthesizer()
        for kwargs in ({'urgency': 'hihg'}, {'alarm_type': 'Other'}, {'bpm': 0},
                       {'pitch': 0}, {'bpm': np.nan}, {'pitch': np.inf}):
            with self.assertRaises(ValueError):
                iec.generate_alarm(**kwargs)
        basic, philips = HeartbeatSoundSynthesizer(), Philips2021SoundSynthesizer()
        for hr in (0, -1, np.nan, np.inf, True, 2000):
            for generate in (lambda: basic.generate_single_beat(98, hr),
                             lambda: philips.generate_spo2_pulse(heart_rate=hr),
                             lambda: philips.generate_qrs_beep(heart_rate=hr)):
                with self.assertRaises(ValueError):
                    generate()
        for spo2 in (-1, 101, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                basic.generate_single_beat(spo2, 60)
            with self.assertRaises(ValueError):
                philips.generate_spo2_pulse(spo2=spo2)

    def test_invalid_segment_lengths_fail_before_entering_loop(self):
        synth = Medfusion4000PumpSoundSynthesizer()
        for segment in (0, -1, np.nan, np.inf, True, 0.00001):
            with self.subTest(segment=segment), self.assertRaises(ValueError):
                synth.generate_continuous_two_tone_alarm(duration_sec=0.01, segment_ms=segment)
        for level in (2.5, -1, True, 1, np.nan, 'invalid'):
            for generate in (synth.generate_key_click, synth.generate_limit_alert):
                with self.assertRaises(ValueError):
                    generate(level)

    def test_short_charging_tones_and_exact_endpoints(self):
        for rate in (8000, 44100, 48000):
            synth = DefibrillatorSoundSynthesizer(rate)
            for seconds in (0, 1/rate, 2/rate, 0.001, 0.01, 0.1, 4.001):
                wave = synth.generate_charging(seconds)
                self.assertEqual(len(wave), round(seconds * rate))
                if len(wave):
                    self.assertEqual(wave[0], 0)
                    self.assertEqual(wave[-1], 0)
            for seconds in (-1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    synth.generate_charging(seconds)

    def test_loop_lengths_gain_and_repeat_join(self):
        for rate in (8000, 22050, 44100, 48000):
            philips = Philips2021SoundSynthesizer(rate)
            for priority, seconds in (('high', 1), ('medium', 4), ('low', 6)):
                loop = philips.generate_alarm_loop_once(priority)
                self.assertEqual(len(loop), rate * seconds)
                self.assertEqual(loop[0], 0)
                self.assertEqual(loop[-1], 0)
                full = philips.generate_alarm(priority, repeats=2, include_initial_delay=False)
                np.testing.assert_array_equal(full[:len(loop)], loop)
            for cls in (HamiltonVentilatorSoundSynthesizer, Medfusion4000PumpSoundSynthesizer):
                synth = cls(rate)
                for priority in ('high', 'medium'):
                    loop = synth.generate_alarm_loop_once(priority)
                    full = synth.generate_alarm(priority, repeats=3)
                    np.testing.assert_array_equal(full, np.tile(loop, 3))
                    self.assertEqual(loop[0], 0)
                    self.assertEqual(loop[-1], 0)

    def test_fractional_duration_and_beat_timing(self):
        for rate in (22050, 44100, 48000):
            pump = Medfusion4000PumpSoundSynthesizer(rate)
            for seconds in (0, 0.0003, 0.123456, 1.00123):
                wave = pump.generate_continuous_two_tone_alarm(seconds, segment_ms=13.37)
                self.assertEqual(len(wave), round(seconds * rate))
                if len(wave):
                    self.assertEqual(wave[-1], 0)
            philips = Philips2021SoundSynthesizer(rate)
            self.assertEqual(len(philips.generate_qrs_beep(heart_rate=73, beats=300)),
                             round(rate * 60 * 300 / 73))
            life = LifePakSeriesDefibrillatorSoundSynthesizer(rate)
            self.assertEqual(len(life.generate_priority1_alarm_loop_once(0.123456)),
                             round(rate * 0.123456))

    def test_out_of_band_harmonics_do_not_fold(self):
        synth = Philips2021SoundSynthesizer(4000)
        wave = synth.generate_alarm_loop_once('high')
        spectrum = abs(np.fft.rfft(wave))
        # At 4 kHz, the old 2880 Hz component incorrectly folded to 1120 Hz.
        self.assertLess(spectrum[1120] / spectrum[960], 0.005)
        for cls in (DefibrillatorSoundSynthesizer, LifePakSeriesDefibrillatorSoundSynthesizer):
            synth = cls(4000)
            kwargs = dict(start_freq=800, end_freq=1200, duration_ms=1000)
            mixed = synth._chirp(**kwargs, harmonics=((1, 1.0), (3, 0.4)))
            pure = synth._chirp(**kwargs, harmonics=((1, 1.0),))
            np.testing.assert_allclose(mixed, pure / 1.4, atol=1e-15)
        for cls in (HamiltonVentilatorSoundSynthesizer, Medfusion4000PumpSoundSynthesizer):
            synth = cls(4000)
            # The second harmonic starts above Nyquist, although its center is below it.
            mixed = synth._tone(980, 100, harmonics=((1, 1), (2, 0.5)), sweep_cents=100)
            pure = synth._tone(980, 100, harmonics=((1, 1),), sweep_cents=100)
            np.testing.assert_allclose(mixed, pure / 1.5, atol=1e-15)

    def test_priority3_boundary_interval_and_nyquist_rejection(self):
        for rate in (8000, 22050, 44100, 48000):
            synth = LifePakSeriesDefibrillatorSoundSynthesizer(rate)
            burst = synth.generate_priority3_alarm()
            self.assertEqual(len(burst), round(0.8 * rate))
            repeated = synth.generate_priority3_alarm(repeats=2, interval_sec=0.8)
            np.testing.assert_array_equal(repeated, np.tile(burst, 2))
        with self.assertRaises(ValueError):
            LifePakSeriesDefibrillatorSoundSynthesizer(2800).generate_charge_tone()
        with self.assertRaises(ValueError):
            DefibrillatorSoundSynthesizer(4000).generate_charging(end_freq=2000)

    def test_profile_gain_scales_samples_not_harmonic_ratios(self):
        for cls in (Philips2021SoundSynthesizer, HamiltonVentilatorSoundSynthesizer,
                    Medfusion4000PumpSoundSynthesizer):
            synth = cls()
            profiles = synth.priority_profiles if isinstance(synth, Philips2021SoundSynthesizer) else synth.alarm_profiles
            original = synth.generate_alarm_loop_once('high')
            profiles['high']['gain'] *= 0.5
            quiet = synth.generate_alarm_loop_once('high')
            np.testing.assert_allclose(quiet, original * 0.5, atol=1e-15)

    def test_fault_mixes_are_bounded_and_end_at_zero(self):
        for generate in (HamiltonVentilatorSoundSynthesizer().generate_technical_fault,
                         Medfusion4000PumpSoundSynthesizer().generate_motor_fault_alarm):
            for seconds in (0, 0.12345, 1.05, 2.345):
                wave = generate(seconds)
                self.assertTrue(np.isfinite(wave).all())
                if len(wave):
                    self.assertLessEqual(max(abs(wave)), 1)
                    self.assertEqual(wave[-1], 0)

    def test_all_default_exports(self):
        from output import generate_examples
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                with contextlib.redirect_stdout(io.StringIO()):
                    generate_examples()
                files = list(Path('output').rglob('*.wav'))
                self.assertEqual(len(files), 97)
                for path in files:
                    rate, data = wavfile.read(path)
                    with self.subTest(file=str(path)):
                        self.assertIn(rate, (44100, 48000))
                        self.assertEqual(data.dtype, np.dtype('int16'))
                        self.assertEqual(data.ndim, 1)
                        self.assertGreater(len(data), 0)
                        self.assertGreater(max(abs(data.astype(float))), 0)
                        self.assertEqual(data[0], 0)
                        self.assertEqual(data[-1], 0)
            finally:
                os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
