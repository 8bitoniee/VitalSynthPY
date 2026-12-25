import os

from .doppler import DopplerSoundSynthesizer


def generate_examples(output_dir=os.path.join("output", "doppler")):
    synth = DopplerSoundSynthesizer()
    os.makedirs(output_dir, exist_ok=True)

    for profile in synth.profiles:
        single, loop = synth.generate_pair(profile)
        synth.export_audio(
            single, os.path.join(output_dir, f"doppler_{profile}_single.wav"))
        synth.export_audio(
            loop, os.path.join(output_dir, f"doppler_{profile}_loop.wav"))

    print(f"All Doppler sound effects generated in directory: {output_dir}")


if __name__ == "__main__":
    generate_examples()
