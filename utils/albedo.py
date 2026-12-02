"""
Albedo Calculation logic for main.py that is able to applied to ALL planets
in the CUTE solar system observation campaign.

@author: jose5987
"""

class Albedo:

    def __init__(self, planet:str, output_dir:str, obs_dir:str,
                 save:bool = False,):
        self.save         = save
        self.planet       = planet                  # selected planet
        self.output_dir   = output_dir              # output directory for CSV and images
        self.obs_dir      = obs_dir                 # observation directory

    def run_spectra(self):
        print("Not yet!")