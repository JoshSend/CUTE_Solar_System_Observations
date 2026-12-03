"""
Albedo Calculation logic for main.py that is able to applied to ALL planets
in the CUTE solar system observation campaign.

@author: jose5987
"""

# ---- Mars-Earth-Sun Geometry ----
# Mars-Earth distance in AU
MARS_EARTH_AU = {
    'Visit1': 0.69, 'Visit2': 0.64, 'Visit3': 0.65, 'Visit4': 0.67,
    'Visit5': 0.69, 'Visit7': 0.77, 'Visit8': 0.87, 'Visit9': 1.12,
}
# Mars-Sun (heliocentric) distance in AU per visit
MARS_SUN_AU = {
    'Visit1': None, 'Visit2': None, 'Visit3': None, 'Visit4': None,
    'Visit5': None, 'Visit7': None, 'Visit8': None, 'Visit9': None,
}
MARS_PHASE_ANGLE = {
    'Visit1': 20.05, 'Visit2': 4.22, 'Visit3': 3.72, 'Visit4': 9.56,
    'Visit5': 14.75, 'Visit7': 23.45, 'Visit8': 29.26, 'Visit9': 35.72,
}
# ---- Uranus-Earth-Sun Geometry ----
URANUS_EARTH_AU = {}
URANUS_SUN_AU = {}
URANUS_PHASE_ANGLE = {}
# ---- Jupiter-Earth-Sun Geometry ----
JUPITER_EARTH_AU = {}
JUPITER_SUN_AU = {}
JUPITER_PHASE_ANGLE = {}

class Albedo:

    def __init__(self, planet:str, output_dir:str, obs_dir:str,
                 csv_dir:str, sol_dir:str, save:bool = False,
                 brightest=None, skip=None, earth_au=None, sun_au=None, phase_angle=None):
        self.save         = save
        self.planet       = planet                  # selected planet
        self.output_dir   = output_dir              # output directory for CSV and images
        self.obs_dir      = obs_dir                 # observation directory
        self.csv_dir      = csv_dir                 # computed flux csv directory
        self.sol_dir      = sol_dir                 # Solar spectra from TSIS-HSRS directory

        # ---- per-planet data passed in from main.py ----
        self.brightest   = brightest or {}
        self.skip        = skip or set()
        self.earth_au    = earth_au or {}
        self.sun_au      = sun_au or {}
        self.phase_angle = phase_angle or {}
        self._bright_cache = {}

    def run_spectra(self):
        print("Not yet!")