import os

from .ventilator import VentilatorSoundSynthesizer


def generate_examples(output_dir=os.path.join("output", "ventilator")):
    synth = VentilatorSoundSynthesizer()
    os.makedirs(output_dir, exist_ok=True)

    tasks = {
        "ventilator_single.wav": synth.generate_single(),
        "ventilator_loop.wav": synth.generate_loop(),
    }

    for filename, wave_data in tasks.items():
        synth.export_audio(wave_data, os.path.join(output_dir, filename))

    print(f"All ventilator examples generated in directory: {output_dir}")


if __name__ == "__main__":
    generate_examples()
