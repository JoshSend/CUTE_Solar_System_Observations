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

# User Inputs
Planet: str = "uranus"  # Mars | Jupiter | Uranus
MODE: str = (
    "subtract"  # subtract | albedo | dayglow | solar_system | tracking | diagnostic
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
        Summary: Performs background subtraction from raw CUTE data files, and saves flux(wavelength)
        CSVs and generates images for individual frames, viists, and all visits in Planet data.

            Background subtraction defines two regions: a science region around the observed spectra,
        and a geometrically equivalent dark region offset from the spectra. Hot pixels are detected
        using a pulse height analysis algorithm, and replaced with estimated values based on neighboring
        pixels with a cross pixel dispersion. Wavelength is interpreted from column data and CUTE's w
        avelength solution, and flux is derived from electron counts and converted to units of 
        10^{-9} erg s^{-1} cm^{-2} Angstrom^{-1}. Flux(wavelength) is interpreted as the average per 
        column and accounts for the listed exposure time in the header files of observation data, 
        and is normalized by the distance to the planet  (cancelling out the 1/r^2 depreciation factor). 
        The flux is boxcar smoothed up to 15pts.
            From integrating the total flux values of each frame in a visit, a "brightest frame" is
        derived and interpreted as the "best" frame of observation. To maximize signal, each other
        frame is linearly fitted to their visit's respective "brightest frame".

            When the program is called, for every frame of a visit there is a 1D spectrum PNG, 
        a trace-region PNG, and a CSV file outputted. There are two CSVs, one being pre-fitting 
        and the other being post-fitting for later statistical analysis.

    - Albedo; albedo.py
        Summary: wasd
        For "albedo" mode to work, the spectra data must have MEAN = False and NORMALIZE = True
    - Dayglow; dayglow.py
        Summary: wasd
    - Solar_System; solar_system.py
        Summary: Using UTC data from the first exposure file header from each visit, generates a 
        stereographic projection plot of the solar system with planetary positions labeled.

    - Tracking; tracking.py
        Summary: wasd
    - Diagnostic; diagnostic.py
        Summary: wasd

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
