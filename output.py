from basic.output import generate_examples as generate_basic_examples
from iec_60601.output import generate_examples as generate_iec_examples
from hamilton.output import generate_examples as generate_hamilton_examples
from lifepak.output import generate_examples as generate_lifepak_examples
from philips_2021.output import generate_examples as generate_philips_examples
from smiths_medical.medfusion_4000.output import (
    generate_examples as generate_medfusion_examples,
)
from doppler.output import generate_examples as generate_doppler_examples
from LUCAS.output import generate_examples as generate_lucas_examples
from ventilator.output import generate_examples as generate_ventilator_examples


def generate_examples():
    generate_philips_examples()
    generate_hamilton_examples()
    generate_medfusion_examples()
    generate_iec_examples()
    generate_lifepak_examples()
    generate_basic_examples()
    generate_doppler_examples()
    generate_lucas_examples()
    generate_ventilator_examples()


if __name__ == "__main__":
    generate_examples()
