"""
Planetary position generator at specific UTC time.
Plots a top-down heliocentric 2D map of the solar system.
Current dictionary is of the first exposure for each visit.

Dependencies: astropy, numpy. matplotlib, sunpy

@author: jose5987
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time
from sunpy.coordinates import get_body_heliographic_stonyhurst


class Solar_System:
    PLANET_COLORS = {
        "sun": "gold",
        "mercury": "brown",
        "venus": "green",
        "earth": "mediumblue",
        "mars": "firebrick",
        "jupiter": "darkred",
        "saturn": "peru",
        "neptune": "darkblue",
        "uranus": "teal",
        # "pluto": "gray",
    }

    VISIT_CONFIGS = {
        "mars": {
            "visits": {
                "Visit1_frmid_3726": "2024-12-22 3:49:26",
                "Visit2_frmid_4860": "2025-01-12 4:32:26",
                "Visit3_frmid_4923": "2025-01-19 5:09:26",
                "Visit4_frmid_4973": "2025-01-27 3:39:46",
                "Visit5_frmid_5029": "2025-02-03 3:58:41",
                "Visit7_frmid_5143": "2025-02-17 4:41:11",
                "Visit8_frmid_5209": "2025-03-02 5:45:26",
                "Visit9_frmid_5253": "2025-03-30 3:13:01",
            },
            "bodies": ["sun", "mercury", "venus", "earth", "mars"],
        },
        "uranus": {
            "visits": {
                "Visit3_frmid_2143": "2024-09-27 12:46:00",
                "Visit5_frmid_3149": "2024-10-21 05:48:36",
            },
            "bodies": ["sun", "earth", "jupiter", "saturn", "neptune", "uranus"],
        },
    }

    def __init__(
        self,
        planet: str,
        output_dir: str | Path,
        obs_dir: str | Path | None = None,
        csv_dir: str | Path | None = None,
        save: bool = False,
    ):
        self.planet = planet.lower()
        self.output_dir = Path(output_dir)
        self.obs_dir = Path(obs_dir) if obs_dir is not None else None
        self.csv_dir = Path(csv_dir) if csv_dir is not None else None
        self.save = save

        if self.planet not in self.VISIT_CONFIGS:
            supported = ", ".join(self.VISIT_CONFIGS.keys())
            raise ValueError(
                f"Unsupported planet '{planet}'. Expected one of: {supported}"
            )

        config = self.VISIT_CONFIGS[self.planet]
        self.visits = config["visits"]
        self.planet_list = config["bodies"]

    def plot_system(self, label: str, utc_string: str):
        obs_time = Time(utc_string)
        planet_coord = [
            get_body_heliographic_stonyhurst(p, time=obs_time) for p in self.planet_list
        ]

        fig = plt.figure(figsize=(8, 8))
        ax1 = plt.subplot(1, 1, 1, projection="polar")

        r_max = max(c.radius.value for c in planet_coord)
        r_pad = 0.1 * r_max

        for this_planet, this_coord in zip(self.planet_list, planet_coord):
            theta = np.deg2rad(this_coord.lon.value)
            r = this_coord.radius.value
            color = self.PLANET_COLORS[this_planet]

            ax1.plot(theta, r, "o", color=color)

            if this_planet != "sun":
                ax1.text(
                    theta,
                    r + r_pad,
                    this_planet.capitalize(),
                    color=color,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )

        label_strip = label.replace("_", " ")
        ax1.set_title(f"{label_strip}\n{obs_time}")

        if self.save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.output_dir / f"{label}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        return fig

    @classmethod
    def planet_longitudes(cls, planet, verbose=True):
        """Heliographic Stonyhurst longitude (deg) of `planet` at each visit's
        first-exposure UTC, keyed by the short visit label (Visit1, Visit3, ...).
        This is the planet's position around the Sun (for seasonal context) -- the
        same quantity the heliocentric map uses -- and feeds diagnostic.py's
        albedo-vs-longitude panel. {} for a planet with no VISIT_CONFIGS entry.

        With verbose=True it also prints the result as a paste-ready dict block for
        the *_LONGITUDE dicts in utilities.py. sunpy + astropy (imported at module
        top) are required."""
        from astropy.time import Time
        from sunpy.coordinates import get_body_heliographic_stonyhurst

        planet = planet.lower()
        if planet not in cls.VISIT_CONFIGS:
            if verbose:
                print(f"  no VISIT_CONFIGS entry for '{planet}'; no longitudes")
            return {}
        out = {}
        for label, utc_string in cls.VISIT_CONFIGS[planet]["visits"].items():
            m = re.match(r"(Visit\d+)", label)
            short = m.group(1) if m else label
            coord = get_body_heliographic_stonyhurst(planet, time=Time(utc_string))
            out[short] = float(coord.lon.value)

        if verbose:
            var = f"{planet.upper()}_LONGITUDE"
            print(
                f"\n# heliographic (Stonyhurst) longitudes for {planet} "
                f"(deg) -- paste into {var} in utilities.py"
            )
            print(f"{var} = {{")
            for v in sorted(out, key=lambda s: int(re.search(r"\d+", s).group())):
                print(f'    "{v}": {out[v]:.2f},')
            print("}\n")
        return out

    def map_solar_system(self):
        figures = []
        for label, utc_string in self.visits.items():
            fig = self.plot_system(label=label, utc_string=utc_string)
            figures.append(fig)

        # print the target's per-visit heliographic longitudes as a paste-ready
        # dict block for the *_LONGITUDE dicts in utilities.py
        self.planet_longitudes(self.planet, verbose=True)

        if not self.save:
            plt.show()
        else:
            print(f"Successfully saved to {self.output_dir}")

        return figures
