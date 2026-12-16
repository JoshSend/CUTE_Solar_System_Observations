"""
Driver for CUTE related analysis of the Solar System Campaign.
Bandpass: Near-Ultraviolet (2500-3300 Angstroms)
Targets: Mars, Uranus, Jupiter, Venus

In this driver, there is:
Subtraction and Albedo logic, Solar System mapping,
CUTE Tracking outputs, and statistical diagnostic plots.

Relevant logic is present in the utils file.

@author: joshua.sendgikoski@lasp.colorado.edu
"""

from pathlib import Path

utils_dir = Path(__file__).parent / "utils"  # directory for main utilities folder
from utils.utilities import utils

# Notes:
#   For "albedo" mode to work, the spectra data must have MEAN = False and NORMALIZE = True
Planet: str = "mars"  # Mars | Jupiter | Uranus
MODE: str = (
    "dayglow"  # subtract | albedo | dayglow | solar_system | tracking | diagnostic
)
SAVE: bool = True  # True: writes to output; False: Show on screen

"""
Planets:
    Three planets are available, however only Mars and Uranus are currently functional.
    Specific observational data is in .../utils/utilities.py.
    Raw observation files are in the .../PLANET_analysis2026/CUTE_observations folder as fits data.

Modes:
    All computation/logic files are in the CUTE_Solar_system_Observations/utils folder
    - Subtract; subtraction.py
        wasd
    - Albedo; albedo.py
        wasd
    - Dayglow; dayglow.py
        wasd
    - Solar_System; solar_system.py
        wasd
    - Tracking; tracking.py
        wasd
    - Diagnostic; diagnostic.py
        wasd

SAVE:
    Outputs to an 'outputs' folder in a respective planet analysis folder,
    .../PLANET_analysis2026/outputs
"""


# ===================================================================================
def main():
    query = utils(
        planet=Planet,
        mode=MODE,
        save=SAVE,
    )
    query.run()


if __name__ == "__main__":
    main()
