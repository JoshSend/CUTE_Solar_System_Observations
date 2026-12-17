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
PLANETS = [
    "mars",
    "uranus",
    "jupiter",
]
SKIP_FRMID = {
    "mars": {4929},  # Mars not in frame
    "uranus": {3152},  # Uranus not in frame
    "jupiter": set(),
}
# ---- brightest frames ----
BRIGHTEST_MARS = {
    "Visit1": 3735,
    "Visit2": 4869,
    "Visit3": 4925,
    "Visit4": 4985,
    "Visit5": 5037,
    "Visit7": 5145,
    "Visit8": 5213,
    "Visit9": 5261,
}
BRIGHTEST_URANUS = {"Visit3": 2142, "Visit5": 3154}
BRIGHTEST_JUPITER = {}
BRIGHTEST = {
    "mars": BRIGHTEST_MARS,
    "uranus": BRIGHTEST_URANUS,
    "jupiter": BRIGHTEST_JUPITER,
}
# ---- Planetary Geometries ----
MARS_EARTH_AU = {
    "Visit1": 0.69,
    "Visit2": 0.64,
    "Visit3": 0.65,
    "Visit4": 0.67,
    "Visit5": 0.69,
    "Visit7": 0.77,
    "Visit8": 0.87,
    "Visit9": 1.12,
}
MARS_SUN_AU = {
    "Visit1": 1.60,
    "Visit2": 1.62,
    "Visit3": 1.63,
    "Visit4": 1.64,
    "Visit5": 1.64,
    "Visit7": 1.65,
    "Visit8": 1.66,
    "Visit9": 1.66,
}
MARS_PHASE_ANGLE = {
    "Visit1": 20.05,
    "Visit2": 4.22,
    "Visit3": 3.72,
    "Visit4": 9.56,
    "Visit5": 14.75,
    "Visit7": 23.45,
    "Visit8": 29.26,
    "Visit9": 35.72,
}
URANUS_EARTH_AU = {
    "Visit3": 18.9373,
    "Visit5": 18.6806,
}
URANUS_SUN_AU = {
    "Visit3": 19.5693,
    "Visit5": 19.5653,
}
URANUS_PHASE_ANGLE = {
    "Visit3": 2.32,
    "Visit5": 1.37,
}
JUPITER_EARTH_AU = {}
JUPITER_SUN_AU = {}
JUPITER_PHASE_ANGLE = {}
EARTH_AU = {
    "mars": MARS_EARTH_AU,
    "uranus": URANUS_EARTH_AU,
    "jupiter": JUPITER_EARTH_AU,
}
SUN_AU = {"mars": MARS_SUN_AU, "uranus": URANUS_SUN_AU, "jupiter": JUPITER_SUN_AU}
PHASE_ANGLE = {
    "mars": MARS_PHASE_ANGLE,
    "uranus": URANUS_PHASE_ANGLE,
    "jupiter": JUPITER_PHASE_ANGLE,
}
MARS_LONGITUDE = {
    "Visit1": 13.91,
    "Visit2": 2.35,
    "Visit3": -1.58,
    "Visit4": -6.06,
    "Visit5": -10.04,
    "Visit7": -18.02,
    "Visit8": -25.46,
    "Visit9": -41.16,
}
URANUS_LONGITUDE = {
    "Visit3": 49.74,
    "Visit5": 26.50,
}
JUPITER_LONGITUDE = {}
LONGITUDE = {
    "mars": MARS_LONGITUDE,
    "uranus": URANUS_LONGITUDE,
    "jupiter": JUPITER_LONGITUDE,
}


class utils:
    def __init__(self, planet: str, mode: str, wv_range: tuple, save: bool = True):
        self.p = planet.lower()
        self.mode = mode.lower()
        self.wv_range = wv_range
        self.SAVE = save

        # ---- Directories ----
        # utilities.py lives in <root>/utils/, so THIS file's folder IS utils_dir
        # and the project root is one level up.  (main.py sits at the root, which
        # is why its Path(__file__).parent logic cannot be copied here verbatim.)
        self.utils_dir = Path(__file__).resolve().parent  # <root>/utils
        self.root_dir = self.utils_dir.parent  # <root>
        self.base_dir = self.root_dir / f"{self.p.capitalize()}_analysis_2026"
        self.wv_soln_dir = self.utils_dir / "flight_quad_wavelength_solution_final.dat"
        self.eff_area_dir = self._get_eff_area_dir()

        self.planets = PLANETS
        # ---- Dictionaries ----
        self.SKIP_FRMID = SKIP_FRMID
        self.BRIGHTEST = BRIGHTEST
        self.EARTH_AU = EARTH_AU
        self.SUN_AU = SUN_AU
        self.PHASE_ANGLE = PHASE_ANGLE
        self.LONGITUDE = LONGITUDE

    def _get_eff_area_dir(self):
        if self.p == "jupiter":
            name = "cute_recalculated_effa_2026.txt"
        else:
            name = "cute_recalculated_effa_2025.txt"
        return self.utils_dir / name

    def _check_planet(self):
        if self.p not in self.planets:
            print(f"ERROR: {self.p} is not a valid planet input.")
        else:
            pass

    def _longitudes(self, p):
        """Heliographic longitudes for the diagnostic summary's albedo-vs-longitude
        panel: the hand-filled LONGITUDE override if present, else computed from sunpy
        via plot_solar_system. Returns {} (panel is skipped) if neither is available."""
        lon = dict(self.LONGITUDE.get(p, {}))
        if lon:
            return lon
        try:
            return Solar_System.planet_longitudes(p)
        except Exception as e:
            print(
                f"  could not compute {p} longitudes via sunpy ({e}); "
                f"the albedo-vs-longitude panel will be skipped"
            )
            return {}

    def run(self):
        self._check_planet()
        p = self.p  # local alias so every branch can use `p` safely

        if self.mode == "all":
            sub = Subtraction(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Spectra",
                wv_soln_dir=self.wv_soln_dir,
                eff_area_dir=self.eff_area_dir,
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            alb = Albedo(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Albedo",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            dglw = Dayglow(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Dayglow",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            diag = Diagnostic(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Diagnostic",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
                longitude=self._longitudes(p),
            )
            print(
                "==============================================================================================\n"
                + "Running Subtraction, Albedo, Dayglow, and Diagnostic computations\n(This may take a while)\n"
            )
            print("Running subtractions...")
            sub.run_spectra()
            print("Subtraction complete. \n" + "\n" + "Running albedo...")
            alb.run_spectra()
            print("Albedo complete. \n" + "\n" + "Running dayglow...")
            dglw.run_spectra()
            print("Dayglow complete. \n" + "\n" + "Running diagnostic...")
            diag.run_diagnostic()

        elif self.mode == "subtract":
            sub = Subtraction(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Spectra",
                wv_soln_dir=self.wv_soln_dir,
                eff_area_dir=self.eff_area_dir,
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            sub.run_spectra()

        elif self.mode == "albedo":
            alb = Albedo(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Albedo",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            alb.run_spectra()

        elif self.mode == "dayglow":
            dglw = Dayglow(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Dayglow",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            dglw.run_spectra()

        elif self.mode == "diagnostic":
            diag = Diagnostic(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Diagnostic",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
                longitude=self._longitudes(p),
            )
            diag.run_diagnostic()

        elif self.mode == "tracking":
            track = Tracking(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Planet_Tracking",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                sol_dir=self.base_dir / "Solar_spectra",
                save=self.SAVE,
                brightest=self.BRIGHTEST.get(p, {}),
                skip=self.SKIP_FRMID.get(p, set()),
                earth_au=self.EARTH_AU.get(p, {}),
                sun_au=self.SUN_AU.get(p, {}),
                phase_angle=self.PHASE_ANGLE.get(p, {}),
                wv_range=self.wv_range,
            )
            track.run()

        elif self.mode == "solar_system":
            solsystem = Solar_System(
                planet=p,
                obs_dir=self.base_dir / "CUTE_observations",
                output_dir=self.base_dir / "outputs" / "Solar_System",
                csv_dir=self.base_dir / "outputs" / "Spectra",
                save=self.SAVE,
            )
            solsystem.map_solar_system()

        else:
            print(f"ERROR: {self.mode} is not a valid MODE input.")
