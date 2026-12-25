# VitalSynthPY

Parameter-based synthesis of medical-device-style audible cues for simulation,
education, interaction prototypes, and audio previews. The project generates
mono WAV files from oscillators; it does not bundle manufacturer recordings.
These presets are not a certified alarm system or verified device emulation.

## Setup and existing entry points

Install NumPy and SciPy in a virtual environment, then run from the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python output.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.
The existing entry point produces 97 examples under `output/`. Individual
families remain independently selectable:

```bash
python -m basic.output
python -m iec_60601.output
python -m hamilton.output
python -m lifepak.output
python -m philips_2021.output
python -m smiths_medical.medfusion_4000.output
python -m doppler.output
python -m LUCAS.output
python -m ventilator.output
```

The current module layout, class aliases, and output directories are retained.
Small validation and PCM-writing helpers remain local to each synthesizer to
avoid introducing a new shared package during this revision.

## Timbre, envelope, and gain

Every generator returns a one-dimensional floating-point array. Its samples
already include the cue's gain. The processing order is:

1. Integrate oscillator phase on the sample grid, including any frequency sweep.
2. Add the specified harmonics and divide by the sum of their absolute weights.
3. Apply bounded modulation and a smooth envelope with exact zero endpoints.
4. Apply the cue's linear gain and, where needed, explicit mixing weights.
5. Apply optional export gain and convert to signed 16-bit PCM.

For harmonic weights `a[k]`, the oscillator reference is:

```text
reference = sum(abs(a[k]))
oscillator[n] = sum(a[k] * sin(phase[k, n])) / reference
wave[n] = oscillator[n] * envelope[n] * cue_gain
export[n] = wave[n] * 10**(gain_db / 20) * legacy_attenuation
pcm[n] = round(export[n] * 32767)
```

This analytical reference bounds the oscillator without measuring the peak of
each rendered file. Duration, inserted silence, filenames, and repeated events
do not change that reference. Harmonic ratios define timbre; cue and export
gains scale all components together. Modulated oscillators also reserve
headroom for their modulation depth. Mix weights are chosen conservatively so
all built-in examples stay within digital full scale.

A `gain` value such as `0.86` is a linear multiplier, **not a measured peak or a
loudness target**. Equal gains or peaks do not imply equal RMS, equal perceived
loudness, or equal physical sound pressure across timbres. Changing the envelope
or spectrum can change perceived loudness. This revision preserves controllable
amplitude relationships; it does not perform perceptual loudness matching,
LUFS normalization, speaker calibration, or true-peak limiting.

## Export and volume control

All synthesizers provide the same export interface:

```python
export_audio(wave_data, filename, peak=None, *, gain_db=0.0)
```

- `gain_db=0.0` preserves the generated amplitude. Negative values attenuate.
- `gain_db=-6.0206` approximately halves amplitude; `+6.0206` approximately doubles it.
- The historical `peak` argument now means an additional linear attenuation
  between 0 and 1. It no longer normalizes a file to a target peak. Prefer
  `gain_db` for new code. `peak=None` and `peak=1.0` both mean unity attenuation.
- Filenames never select gain. Strings, `pathlib.Path`, and binary file objects
  are supported. For paths, create the parent directory before export.
- Empty and silent arrays can be exported. Non-finite, complex, non-mono, and
  nonnumeric input is rejected.
- Exported samples outside `[-1, 1]` raise `ValueError` before writing. Reduce
  gain or mix weights explicitly; the writer neither clips nor renormalizes.
- Integer arrays, if supplied, are interpreted as unit-scale sample values,
  not as previously encoded PCM. Decode PCM to floating point first.

Example: preserve the pump's key-volume relationship while reducing both files
by the same amount:

```python
from pathlib import Path
from smiths_medical.medfusion_4000 import Medfusion4000PumpSoundSynthesizer

synth = Medfusion4000PumpSoundSynthesizer()
out = Path("output/custom")
out.mkdir(parents=True, exist_ok=True)

for level in (2, 5):
    click = synth.generate_key_click(level=level)
    synth.export_audio(click, out / f"click_{level}.wav", gain_db=-6.0)
    limit = synth.generate_limit_alert(key_click_level=level)
    synth.export_audio(limit, out / f"limit_{level}.wav", gain_db=-6.0)
```

The level-5/level-2 amplitude ratio is `0.42 / 0.18`, approximately 2.333 or
7.36 dB, for each of these cue types, apart from PCM quantization. This is a
project gain curve, not a measured manufacturer volume calibration.
`generate_limit_alert()` links limit volume to the key level;
`generate_alarm("limit")` is a fixed level-4-style preview with gain 0.5.

For custom mixes, scale each already-generated waveform, align their lengths,
and add them. Keep the sum within full scale. Do not normalize each component
or each completed scene independently: that would erase relative volume choices.

## Timing and parameters

- Sample rates must be positive integers. The defaults are 44.1 or 48 kHz;
  lower rates may omit harmonics and consequently change timbre.
- Base frequencies must be positive and below Nyquist. Harmonics whose highest
  sweep frequency reaches Nyquist are omitted for the entire event. Tremolo
  sidebands are included in that check. The omitted components are still counted
  in the fixed amplitude reference, so remaining components are not boosted.
- This prevents direct oscillator foldover; finite envelopes and discrete
  synthesis are not an ideal brick-wall bandlimiting system.
- Durations are finite and nonnegative. Zero duration returns an empty wave.
  Positive durations that round to zero samples are rejected. A one- or two-
  sample tone is silent because both endpoints must be zero.
- Repetition and beat counts must be nonnegative integers, excluding booleans.
  Zero means no events and no preview delay. Negative or fractional counts fail.
- Heart rates must be finite and positive, with an interval long enough to fit
  the pulse. SpO2 must be in `[0, 100]`; its pitch mapping is a simulation preset.
- Invalid priorities raise `ValueError` rather than falling back to another
  alarm. Priority strings accept either case; IEC category names use their
  documented case, such as `Cardiovascular`.
- Long Philips pulse trains use cumulatively rounded onsets to avoid accumulating
  one rounding error per beat. Alternating fault tones use integer sample counts.

Finite previews and loop assets have different endings. In particular:

```python
from philips_2021 import Philips2021SoundSynthesizer

synth = Philips2021SoundSynthesizer()
# Immediate finite preview: no initial delay, no final period gap.
event = synth.generate_alarm("medium", repeats=2, include_initial_delay=False)
# One complete 4-second period, including its trailing silence.
loop = synth.generate_alarm_loop_once("medium")
```

The Philips default finite preview retains its 500 ms lead-in for compatibility.
Loop assets contain no lead-in. Hamilton and Medfusion high/medium loops contain
phrase silence. Their low-priority outputs are single notifications, not a
prescription to repeat them continuously. For LIFEPAK priority 1, use the default
4-second loop or another duration divisible by 250 ms to preserve alternating
pitch order across loop boundaries; arbitrary durations are finite excerpts.

## Synthesis methods and preset provenance

| Family | Synthesis implementation | Evidence and limitations |
| --- | --- | --- |
| Basic UI | Sine tones, smooth fades, rising confirmation cues; error cue uses explicit odd harmonics rather than hard clipping. | Original project designs. Gains: startup 0.32, normal click 0.18, success 0.35, error 0.42, notification 0.30. |
| Basic pulse | A 60 ms pulse; `max(200, 800 - 15*(100-SpO2))` Hz; gain 0.35. | Original simulation mapping. The ten-beat deterioration sequence is fictional, not a physiological prediction. |
| IEC-inspired monitor | Five-harmonic pulses; category melodies; tempo-derived grouped high, medium and low sequences. Gains 0.86/0.76/0.66. | Retained project presets, not verified standard tables. All low categories intentionally share the first-note pair; they do not identify the category by sound. |
| IEC-directory defibrillator | Integrated linear charging chirp, sustained ready pulse, repeated stand-clear pulses. Gains 0.65/0.75/0.80. | Original cues. The historical directory and `_generate_standard_pulse` name do not imply normative IEC waveforms. |
| Hamilton | Slightly swept harmonic beeps; high five-beep groups, medium three-beep groups, low two groups; modulated fallback buzzer. | C1 v2.2.x manual supports the broad cadence. Exact frequencies, gaps, fades, gains and mix weights are project approximations. |
| Medfusion 4000 | Swept harmonic sequences; low and limit notifications; linked key/limit gains; alternating fault tones. | V1.1 manual supports priority behavior, key/limit linkage and selected two-tone faults. Exact pitches, cadences and gain curves are project approximations. |
| LIFEPAK | Alternating 440/880 Hz priority 1, sustained approximately 698 Hz priority 2, three 1046 Hz pulses for priority 3, short QRS/key cues. | Main frequency/timing assignments follow LIFEPAK 20e Appendix A-11. Added harmonics, fades, digital gains, charging and completion sounds are approximations, not verified across the series. |
| Philips-style | High 960+2880 Hz, medium 720 Hz, low 480 Hz; shaped decaying envelopes and periods of 1/4/6 seconds. Gains 0.90/0.78/0.72. | Retained approximation parameters described by earlier project notes. Their source WAVs, hashes and analysis scripts are absent, so the reported measurements are not independently reproducible here. Auxiliary pulse/UI tones are original designs. |
| Doppler flow | Six presets integrate 36-oscillator clouds through hand-designed velocity contours, with bandpass-filtered noise texture and slow breathing modulation; single triggers get 5 ms edge fades. | Creative sound-design effects ported from the project's `doppler_sfx` generator. Preset names describe intended impressions only and do not identify a valve or recording region. Not for clinical identification or training. |
| LUCAS 2 | Noise-driven two-pole resonators model casing vibration and friction; a sliding oscillator and decaying sines recreate the drive mechanism and impacts, with subtle early reflections. | Ported from the project's `lucas2_sfx` generator. Timing and spectrum were guided by public demonstration material for sound design only; no device recordings are used. Not a certified device emulation. |
| LUCAS 3 | Two contacts per stroke (about 71 ms compression, 92 ms return) with damped oscillators, noise-driven resonators, and a brief gear sound between contacts. | Ported from the project's `lucas3_sfx` generator. Timbre was guided by public demonstration material for sound design only; no device recordings are used. Not a certified device emulation. |
| Ventilator | Decaying sines model the pump impact; quadrature-modulated oscillators generate band-limited intake and exhaust airflow with per-band decay. | Ported from the project's `ventilator_sfx` generator. Timing, bands and envelopes follow a public reference recording for sound design only; no audio samples or room reverb are bundled. |

Hamilton technical-fault layering is an explicit synthetic scene:
`generate_technical_fault(include_high_alarm=True)` mixes the buzzer and high
alarm with weights 0.60/0.40; `False` renders the fallback buzzer alone. The
manual does not specify those weights. Medfusion's motor-fault scene likewise
uses an original 0.80/0.20 two-tone/high-alarm mix. Truncated layered alarms fade
at the requested endpoint without changing total duration.

The `iec_60601` presets have no verified compliance profile in this revision.
IEC 60601-1-8:2006 with AMD1:2012 and AMD2:2020 is a reference for future
clause-by-clause validation, not a conformity claim. Exact melodies, pulse
widths, group intervals, spectra and repetition behavior must be checked against
the applicable full text before identifying a configuration as compliant.

## Verification and further sound evaluation

Run the regression checks without an additional test framework:

```bash
python -m unittest -v test_audio
```

Checks cover all 97 exports, PCM gain preservation, key/limit level ratios,
filename independence, harmonic-ratio preservation under gain, invalid controls,
short charging tones, sample-accurate durations, loop joins and oscillator
aliasing regressions. Generated test WAVs are confined to temporary directories.

These checks establish digital behavior. To evaluate usability, compare cues
on the intended speaker with representative noise and overlapping sounds.
Measure priority confusion, response time, annoyance and physical output level.
The Philips redesign study reported better comfort but mixed recognition
results; softness alone should not be treated as proof of better alarm design.

For future source analysis, record the exact device/software version, document
page or source URL, recording conditions, sample hash, analysis script,
measurement uncertainty, and which parameters are measured versus invented.
Do not describe unbundled historical samples as reproducible evidence.

## References

- [IEC 60601-1-8:2006 and its amendments](https://www.iso.org/standard/41986.html):
  alarm-system scope and edition history; full normative verification is pending.
- [IEC 60601-1-8 AMD2:2020](https://webstore.iec.ch/en/publication/59648):
  amendment identification.
- [HAMILTON-C1 operator manual, software v2.2.x, document 10078281.00](https://www.hamilton-medical.com/dam/jcr%3Afb63acb2-87c1-477d-add9-21fe559bf9e9/HAMILTON-C1_v2.2.x_ops-manual_en_us_10078281.00.pdf):
  Table 9-1, printed page 169, describes priority cadence and technical faults.
- [Medfusion Model 4000 operator manual, software V1.1, September 2011](https://infusystem.com/images/catalog_manuals/English/Syringe_Pump_Manuals/Medfusion_4000_Operators_Manual_V1.1_2011-09.pdf):
  manufacturer-authored manual hosted by InfuSystem; printed pages 99-108 describe
  alarm behavior and selected failures. Exact synthesis parameters are not claimed
  to be published waveform specifications.
- [LIFEPAK 20e with CodeManagement Module operating instructions, 3340417-001, 2019](https://www.stryker.com/content/dam/stryker/ems/resources/operating-instructions/3340417-001_lifepak_20e_with_cmm_operating_instructions.pdf):
  Appendix A-11 supplies the main tone assignments.
- [Philips Sounds technology](https://www.usa.philips.com/healthcare/technology/patient-monitoring-sounds):
  manufacturer design context, not a specification of this project's coefficients.
- [Hunn et al., User-Centered Redesign of Monitoring Alarms, Healthcare 2025, 13(23), 3033](https://pmc.ncbi.nlm.nih.gov/articles/PMC12692177/):
  evaluation of comfort and recognizability; DOI 10.3390/healthcare13233033.
- [FDA human factors considerations](https://www.fda.gov/medical-devices/human-factors-and-medical-devices/human-factors-considerations):
  intended users, environments and interfaces, including noise and alarm distinction.
