"""
Statistics plots for generated albedo and spectra from planet targets.
Leave on out, standard deviation analysis, planet in slit analysis,
correlation analysis to brightest frames, etc.

@author: joshua.sendgikoski@lasp.colorado.edu
"""

import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

class Diagnostic:

    def __init__(self, planet:str, output_dir:str, obs_dir:str,
                 csv_dir:str, sol_dir:str, save:bool = False,
                 brightest=None, skip=None, earth_au=None, sun_au=None,
                 phase_angle=None, slit_offsets=None):
        self.save         = save
        self.planet       = planet.lower()          # selected planet
        self.output_dir   = str(output_dir)         # output directory for CSV and images
        self.obs_dir      = str(obs_dir)            # observation directory
        self.csv_dir      = str(csv_dir)            # subtraction.py flux CSV root
        self.sol_dir      = str(sol_dir)            # sun_rotation.py solar spectra

        # ---- per-planet data passed in from main.py ----
        self.brightest   = brightest or {}
        self.skip        = skip or set()
        self.earth_au    = earth_au or {}
        self.sun_au      = sun_au or {}
        self.phase_angle = phase_angle or {}
        # optional {visit: (across_arcsec, along_arcsec)} for the slit-fill fraction;
        # absent -> f_slit = 1 (disk assumed fully inside the slit)
        self.slit_offsets = slit_offsets or {}

    # --------------------------- file lookup ---------------------------
    def _all_csvs(self, root):
        return sorted(set(glob.glob(os.path.join(root, '*.csv')) +
                          glob.glob(os.path.join(root, '**', '*.csv'), recursive=True)))

    @staticmethod
    def _visit_match(path, visit):
        """True if `path` (dir or file) belongs to `visit`, case-insensitively, and
        tolerant of 'Visit3' vs 'visit3' and frmid-only basenames."""
        pl = path.lower()
        vl = visit.lower()
        if vl in pl:
            return True
        m = re.search(r'(\d+)', visit)
        return bool(m and re.search(rf'visit[_\-]?{m.group(1)}\b', pl))

    def _find_csv(self, visit):
        """The brightest frame's flux CSV for `visit` (cols: wave, flux, ...).
        subtraction.py writes <csv_dir>/<Visit>/frmid_<id>[_FIT-...].csv, so the
        visit lives in the path and the frame id in the basename."""
        cands = [p for p in self._all_csvs(self.csv_dir) if self._visit_match(p, visit)]
        if not cands:
            raise FileNotFoundError(
                f"no flux CSV for {visit} under {self.csv_dir} "
                f"(run subtraction.py first)")
        fid = self.brightest.get(visit)
        if fid is not None:
            hit = [p for p in cands
                   if re.search(rf'frmid[_\-]?0*{int(fid)}(?!\d)',
                                os.path.basename(p).lower())]
            if hit:
                return hit[0]
            print(f"  {visit}: brightest frmid {fid} not found among {len(cands)} "
                  f"CSV(s); using {os.path.basename(cands[0])}")
        return cands[0]

    def _find_solar(self, visit):
        """The sun_rotation.py solar spectrum for `visit` (one file per visit)."""
        cands = [p for p in self._all_csvs(self.sol_dir)
                 if self._visit_match(p, visit)
                 and 'phasing_summary' not in os.path.basename(p).lower()]
        if not cands:
            raise FileNotFoundError(
                f"no solar spectrum for {visit} under {self.sol_dir} "
                f"(run utils/sun_rotation.py for {self.planet} first)")
        # prefer a basename that actually says 'solar'
        solar = [p for p in cands if 'solar' in os.path.basename(p).lower()]
        return (solar or cands)[0]

    def run_diagnostic(self):
        """
        Makes (and saves) diagnostic plots
        """

        print('Hello!')