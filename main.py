"""
Driver for subtraction and albedo logic that can be applied to all visits for all planets.

@author: jose5987
"""

from pathlib import Path

utils_dir = Path(__file__).parent / 'utils'    # directory for main utilities folder
from utils.albedo import Albedo
from utils.subtraction import Subtraction
from utils.diagnostic import Diagnostic

# Notes:
#   For "albedo" mode to work, the spectra data must have MEAN = False and NORMALIZE = True
Planet:str = "Uranus"         # Mars | Jupiter | Uranus
MODE:str   = "albedo"     # subtract | albedo | diagnostic
SAVE:bool  = True          # True: writes to output; False: Show on screen

# ===================================================================================

def main():

    # ---- frames to exclude ----
    SKIP_FRMID = {
        'mars':    {4929},     # Mars not in frame
        'uranus':  set(),
        'jupiter': set(),
    }
    # ---- brightest frames ----
    BRIGHTEST_MARS = {
        'Visit1': 3735, 'Visit2': 4869, 'Visit3': 4925, 
        'Visit4': 4985, 'Visit5': 5037, 'Visit7': 5145, 
        'Visit8': 5213, 'Visit9': 5261
    }
    BRIGHTEST_URANUS = {
        'Visit3': 2142, 'Visit5': 3154
    }
    BRIGHTEST_JUPITER = {}
    BRIGHTEST = {
        'mars': BRIGHTEST_MARS, 
        'uranus': BRIGHTEST_URANUS,
        'jupiter': BRIGHTEST_JUPITER
    }
    # ---- Planetary Geometries ----
    MARS_EARTH_AU = {
        'Visit1': 0.69, 'Visit2': 0.64, 'Visit3': 0.65, 'Visit4': 0.67,
        'Visit5': 0.69, 'Visit7': 0.77, 'Visit8': 0.87, 'Visit9': 1.12,
    }
    MARS_SUN_AU = {
        'Visit1': 1.60, 'Visit2': 1.62, 'Visit3': 1.63, 'Visit4': 1.64,
        'Visit5': 1.64, 'Visit7': 1.65, 'Visit8': 1.66, 'Visit9': 1.66,
    }
    MARS_PHASE_ANGLE = {
        'Visit1': 20.05, 'Visit2': 4.22, 'Visit3': 3.72, 'Visit4': 9.56,
        'Visit5': 14.75, 'Visit7': 23.45, 'Visit8': 29.26, 'Visit9': 35.72,
    }
    URANUS_EARTH_AU = {
        'Visit3': 18.9373, 'Visit5': 18.6806,
    }
    URANUS_SUN_AU = {
        'Visit3': 19.5693, 'Visit5': 19.5653,
        }
    URANUS_PHASE_ANGLE = {
        'Visit3': 2.32, 'Visit5': 1.37,
        }
    JUPITER_EARTH_AU = {}
    JUPITER_SUN_AU = {}
    JUPITER_PHASE_ANGLE = {}
    EARTH_AU    = {'mars': MARS_EARTH_AU,    'uranus': URANUS_EARTH_AU,    'jupiter': JUPITER_EARTH_AU}
    SUN_AU      = {'mars': MARS_SUN_AU,      'uranus': URANUS_SUN_AU,      'jupiter': JUPITER_SUN_AU}
    PHASE_ANGLE = {'mars': MARS_PHASE_ANGLE, 'uranus': URANUS_PHASE_ANGLE, 'jupiter': JUPITER_PHASE_ANGLE}

    # ------ directories ------
    wv_soln_dir = utils_dir / 'flight_quad_wavelength_solution_final.dat'   # wavelength solution directory
    root_dir    = Path(__file__).parent
    base_dir    = root_dir / f'{Planet.capitalize()}_analysis_2026'

    p = Planet.lower()
    if MODE.lower() == 'subtract':
        if p == 'jupiter':
            eff_area_dir = utils_dir / 'cute_recalculated_effa_2026.txt'
        else:
            eff_area_dir = utils_dir / 'cute_recalculated_effa_2025.txt'

        # Initialize subtraction class
        sub = Subtraction(
            planet       = p,
            obs_dir      = base_dir / 'CUTE_observations',
            output_dir   = base_dir / 'outputs' / 'Spectra',
            wv_soln_dir  = wv_soln_dir,
            eff_area_dir = eff_area_dir,
            save         = SAVE,
            brightest    = BRIGHTEST.get(p, {}),
            skip         = SKIP_FRMID.get(p, set()),
            earth_au     = EARTH_AU.get(p, {}),
            sun_au       = SUN_AU.get(p, {}),
            phase_angle  = PHASE_ANGLE.get(p, {}),
        )
        sub.run_spectra() # computes 1D spectra; plots + generates CSVs

    elif MODE.lower() == 'albedo':
        alb = Albedo(
            planet       = p,
            obs_dir      = base_dir / 'CUTE_observations',
            output_dir   = base_dir / 'outputs' / 'Albedo',
            csv_dir      = base_dir / 'outputs'/ 'Spectra',
            sol_dir      = base_dir / 'Solar_spectra',
            save         = SAVE,
            brightest    = BRIGHTEST.get(p, {}),
            skip         = SKIP_FRMID.get(p, set()),
            earth_au     = EARTH_AU.get(p, {}),
            sun_au       = SUN_AU.get(p, {}),
            phase_angle  = PHASE_ANGLE.get(p, {}),
        )
        alb.run_spectra()

    elif MODE.lower() == 'diagnostic':
        diag = Diagnostic(
            planet       = p,
            obs_dir      = base_dir / 'CUTE_observations',
            output_dir   = base_dir / 'outputs' / 'Albedo',
            csv_dir      = base_dir / 'outputs'/ 'Spectra',
            sol_dir      = base_dir / 'Solar_spectra',
            save         = SAVE,
            brightest    = BRIGHTEST.get(p, {}),
            skip         = SKIP_FRMID.get(p, set()),
            earth_au     = EARTH_AU.get(p, {}),
            sun_au       = SUN_AU.get(p, {}),
            phase_angle  = PHASE_ANGLE.get(p, {}),
        )
        diag.run_diagnostic()

    else:
        print("that's not finished yet.")

if __name__ == "__main__":
    main()