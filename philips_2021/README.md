# Philips-style sound synthesis

This module retains the project's Philips 2021-style approximation parameters.
It generates oscillators rather than replaying manufacturer audio. The `2021`
name is a project label, not a verified mapping to every Philips model or
software release.

Earlier notes attributed the coefficients to analysis of local
`source/updated_sound_high.wav`, `source/updated_sound_medium.wav`, and
`source/updated_sound_low.wav`. Those recordings and their analysis scripts are
not present. Treat the coefficients as retained presets, not independently
verified measurements.

## Usage

Run `python -m philips_2021.output` from the project root. Examples are written
to `output/philips/monitor`. The root `python output.py` entry point also includes
these sounds.

```python
from pathlib import Path
from philips_2021 import Philips2021SoundSynthesizer

synth = Philips2021SoundSynthesizer()
out = Path("output/philips/monitor")
out.mkdir(parents=True, exist_ok=True)
wave = synth.generate_alarm("high", repeats=3, include_initial_delay=False)
synth.export_audio(wave, out / "preview.wav", gain_db=-6.0)
```

## Synthesis and gain

Harmonic weights define timbre. Their absolute sum provides a fixed oscillator
amplitude reference. Smooth attack/hold/decay envelopes shape events; profile
`gain` values then scale the waveform. Export applies `gain_db`, checks full
scale and rounds to PCM16 without peak normalization or filename heuristics.
This preserves QRS, SpO2 and key attenuation as well as custom volume changes.
Equal gains are not a guarantee of equal perceived loudness or physical SPL.

See [the monitor presets](monitor/README.md) for frequencies, timing and
auxiliary cues, and [the root guide](../README.md) for validation rules, export
migration, signal processing details and regression checks.

## References and evidence limits

- [Philips Sounds](https://www.usa.philips.com/healthcare/technology/patient-monitoring-sounds)
  describes the manufacturer's design context, not this implementation's exact
  oscillator coefficients.
- [Hunn et al., Healthcare 2025, 13(23), 3033](https://pmc.ncbi.nlm.nih.gov/articles/PMC12692177/)
  evaluates a redesign. Improved comfort did not uniformly improve recognition;
  low/medium-priority recognition decreased while high-priority recognition
  improved. This does not validate the project's approximations.

The near-pure medium/low tones and brighter high tone remain design presets.
Test them together with QRS, pulse and UI cues on the intended playback hardware
before drawing conclusions about distinguishability or auditory comfort.
