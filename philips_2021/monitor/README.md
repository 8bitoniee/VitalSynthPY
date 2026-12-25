# Philips-style monitor presets

These are parameterized simulation sounds, not verified recordings or a device
alarm configuration. Historical source samples and analysis scripts are absent.
The frequencies and envelopes below are retained project approximation values.

## Alarm parameters

| Priority | Oscillator weights | Event length | Period | Attack / hold | Decay coefficient | Linear gain |
| --- | --- | --- | --- | --- | --- | --- |
| High | 960 Hz: 0.82; 2880 Hz: 1.0 | 1000 ms | 1000 ms | 48 / 230 ms | 1.05 | 0.90 |
| Medium | 720 Hz: 1.0 | 1200 ms | 4000 ms | 34 / 55 ms | 3.3 | 0.78 |
| Low | 480 Hz: 1.0 | 1700 ms | 6000 ms | 55 / 340 ms | 3.7 | 0.72 |

Each oscillator sum is divided by the sum of absolute harmonic weights. The
5 Hz, depth-0.004 amplitude modulation reserves its own headroom. The envelope
uses a sine-power attack, a hold, and an exponential/cosine tail. Both endpoints
are exactly zero. Harmonics reaching Nyquist, including modulation sidebands,
are omitted without boosting the remaining components.

The default finite previews contain a 500 ms lead-in and 7/5/4 events for
high/medium/low. Use `include_initial_delay=False` for immediate playback.
Zero repeats produce an empty wave, including no lead-in.

`generate_alarm_loop_once(priority)` includes exactly one period with trailing
silence where applicable, and no initial delay. Loop durations are 1, 4 and 6
seconds. Finite previews omit the final period silence and should not be used as
a substitute for the loop assets.

## Auxiliary cues

- SpO2 pulse: 90 ms, gain 0.48, frequency
  `min(960, max(480, 900 - (100-SpO2)*18))` Hz. Input SpO2 must be in `[0, 100]`.
- QRS: 60 ms at 720 Hz, gain 0.42.
- Key: 45 ms at 720 Hz, gain 0.28.
- Confirmation: 720 then 960 Hz with a 55 ms gap, each using gain 0.42.
- Error: 480 then 360 Hz with a 90 ms gap and gains 0.50/0.48.

These auxiliary cues are original project designs. Pulse trains use cumulative
sample-grid scheduling; a heart-rate interval shorter than the event is rejected.
The shared 720 Hz frequency among QRS, keys and medium alarms requires
recognition testing under masking and overlapping playback.

## Export

```python
from philips_2021 import Philips2021SoundSynthesizer

synth = Philips2021SoundSynthesizer()
wave = synth.generate_alarm_loop_once("medium")
synth.export_audio(wave, "medium_loop.wav", gain_db=-3.0)
```

Exports preserve the generated gain. The filename has no audio effect. The
legacy `peak` keyword is now a linear attenuation, not a normalization target.
Out-of-range PCM is rejected rather than wrapped, clipped or automatically
rescaled. Digital gain does not establish equal perceptual loudness or SPL.

See [the family guide](../README.md) for references and
[the root guide](../../README.md) for signal processing and migration details.
