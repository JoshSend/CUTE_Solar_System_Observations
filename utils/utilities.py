"""
Query hub for main.py.

@author: joshua.sendgikoski@lasp.colorado.edu
"""

from pathlib import Path

from utils.albedo import Albedo
from utils.dayglow import Dayglow
from utils.diagnostic import Diagnostic
from utils.planet_in_slit import Tracking
from utils.plot_solar_system import Solar_System
from utils.subtraction import Subtraction

# ====== Visit Info dictionary ======
# ---- frames to exclude ----
SKIP_FRMID = {
    'mars':    {4929},     # Mars not in frame
    'uranus':  {3152},     # Uranus not in frame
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


class utils:
    def __init__(self, planet: str, mode: str, save: bool = True):
        self.p    = planet.lower()
        self.mode = mode.lower()
        self.SAVE = save

        # ---- Directories ----
        # utilities.py lives in <root>/utils/, so THIS file's folder IS utils_dir
        # and the project root is one level up.  (main.py sits at the root, which
        # is why its Path(__file__).parent logic cannot be copied here verbatim.)
        self.utils_dir    = Path(__file__).resolve().parent            # <root>/utils
        self.root_dir     = self.utils_dir.parent                      # <root>
        self.base_dir     = self.root_dir / f'{self.p.capitalize()}_analysis_2026'
        self.wv_soln_dir  = self.utils_dir / 'flight_quad_wavelength_solution_final.dat'
        self.eff_area_dir = self._get_eff_area_dir()

        # ---- Dictionaries ----
        self.SKIP_FRMID   = SKIP_FRMID
        self.BRIGHTEST    = BRIGHTEST
        self.EARTH_AU     = EARTH_AU
        self.SUN_AU       = SUN_AU
        self.PHASE_ANGLE  = PHASE_ANGLE

    def _get_eff_area_dir(self):
        name = ('cute_recalculated_effa_2026.txt' if self.p == 'jupiter'
                else 'cute_recalculated_effa_2025.txt')
        return self.utils_dir / name

    def run(self):
        p = self.p   # local alias so every branch can use `p` safely

        if self.mode == 'subtract':
            sub = Subtraction(
                planet       = p,
                obs_dir      = self.base_dir / 'CUTE_observations',
                output_dir   = self.base_dir / 'outputs' / 'Spectra',
                wv_soln_dir  = self.wv_soln_dir,
                eff_area_dir = self.eff_area_dir,
                save         = self.SAVE,
                brightest    = self.BRIGHTEST.get(p, {}),
                skip         = self.SKIP_FRMID.get(p, set()),
                earth_au     = self.EARTH_AU.get(p, {}),
                sun_au       = self.SUN_AU.get(p, {}),
                phase_angle  = self.PHASE_ANGLE.get(p, {}),
            )
            sub.run_spectra()

        elif self.mode == 'albedo':
            alb = Albedo(
                planet       = p,
                obs_dir      = self.base_dir / 'CUTE_observations',
                output_dir   = self.base_dir / 'outputs' / 'Albedo',
                csv_dir      = self.base_dir / 'outputs' / 'Spectra',
                sol_dir      = self.base_dir / 'Solar_spectra',
                save         = self.SAVE,
                brightest    = self.BRIGHTEST.get(p, {}),
                skip         = self.SKIP_FRMID.get(p, set()),
                earth_au     = self.EARTH_AU.get(p, {}),
                sun_au       = self.SUN_AU.get(p, {}),
                phase_angle  = self.PHASE_ANGLE.get(p, {}),
            )
            alb.run_spectra()

        elif self.mode == 'dayglow':
            dglw = Dayglow(
                planet       = p,
                obs_dir      = self.base_dir / 'CUTE_observations',
                output_dir   = self.base_dir / 'outputs' / 'Dayglow',
                csv_dir      = self.base_dir / 'outputs' / 'Spectra',
                sol_dir      = self.base_dir / 'Solar_spectra',
                save         = self.SAVE,
                brightest    = self.BRIGHTEST.get(p, {}),
                skip         = self.SKIP_FRMID.get(p, set()),
                earth_au     = self.EARTH_AU.get(p, {}),
                sun_au       = self.SUN_AU.get(p, {}),
                phase_angle  = self.PHASE_ANGLE.get(p, {}),
            )
            dglw.run_spectra()

        elif self.mode == 'diagnostic':
            diag = Diagnostic(
                planet       = p,
                obs_dir      = self.base_dir / 'CUTE_observations',
                output_dir   = self.base_dir / 'outputs' / 'Diagnostic',
                csv_dir      = self.base_dir / 'outputs' / 'Spectra',
                sol_dir      = self.base_dir / 'Solar_spectra',
                save         = self.SAVE,
                brightest    = self.BRIGHTEST.get(p, {}),
                skip         = self.SKIP_FRMID.get(p, set()),
                earth_au     = self.EARTH_AU.get(p, {}),
                sun_au       = self.SUN_AU.get(p, {}),
                phase_angle  = self.PHASE_ANGLE.get(p, {}),
            )
            diag.run_diagnostic()

        elif self.mode == 'tracking':
            track = Tracking(
                planet       = p,
                obs_dir      = self.base_dir / 'CUTE_observations',
                output_dir   = self.base_dir / 'outputs' / 'Planet_Tracking',
                csv_dir      = self.base_dir / 'outputs' / 'Spectra',
                sol_dir      = self.base_dir / 'Solar_spectra',
                save         = self.SAVE,
                brightest    = self.BRIGHTEST.get(p, {}),
                skip         = self.SKIP_FRMID.get(p, set()),
                earth_au     = self.EARTH_AU.get(p, {}),
                sun_au       = self.SUN_AU.get(p, {}),
                phase_angle  = self.PHASE_ANGLE.get(p, {}),
            )
            track.run()

        elif self.mode == 'solar_system':
            solsystem = Solar_System(
                planet       = p,
                obs_dir      = self.base_dir / 'CUTE_observations',
                output_dir   = self.base_dir / 'outputs' / 'Solar_System',
                csv_dir      = self.base_dir / 'outputs' / 'Spectra',
                save         = self.SAVE,
            )
            solsystem.map_solar_system()

        else:
            print("that's not finished yet.")