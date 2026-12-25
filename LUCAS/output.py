import os

from .lucas2 import Lucas2SoundSynthesizer
from .lucas3 import Lucas3SoundSynthesizer


def generate_examples(output_dir=os.path.join("output", "LUCAS")):
    os.makedirs(output_dir, exist_ok=True)

    lucas2 = Lucas2SoundSynthesizer()
    lucas3 = Lucas3SoundSynthesizer()

    tasks = {
        "lucas2_single.wav": lucas2.generate_single(),
        "lucas2_loop.wav": lucas2.generate_loop(),
        "lucas3_single.wav": lucas3.generate_single(),
        "lucas3_loop.wav": lucas3.generate_loop(),
    }

    for filename, wave_data in tasks.items():
        (lucas2 if filename.startswith("lucas2") else lucas3).export_audio(
            wave_data, os.path.join(output_dir, filename))

    print(f"All LUCAS compression examples generated in directory: {output_dir}")


if __name__ == "__main__":
    generate_examples()
