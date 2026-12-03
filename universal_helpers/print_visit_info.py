"""
Given per-visit UTC start times, prints Elongation, Phase Angle, and the
Sun-planet / Earth-planet distances for Mars, Uranus, or Jupiter.

@author: jose5987
"""

from skyfield.api import Loader
from pathlib import Path

# ---- select the planet ----
PLANET = "Jupiter"          # Mars | Uranus | Jupiter

# ---- per-planet visit start times (UTC): (year, month, day, hour, minute, second) ----
UTC_DATES = {
    'mars': {
        'Visit1': (2024, 12, 22, 3, 49, 26),
        'Visit2': (2025,  1, 12, 4, 32, 26),
        'Visit3': (2025,  1, 19, 5,  9, 26),
        'Visit4': (2025,  1, 27, 3, 39, 46),
        'Visit5': (2025,  2,  3, 3, 58, 41),
        'Visit7': (2025,  2, 17, 4, 41, 11),
        'Visit8': (2025,  3,  2, 5, 45, 26),
        'Visit9': (2025,  3, 30, 3, 13,  1),
    },
    'uranus': {
        'Visit3': (2024, 9, 27, 12, 46, 0),
        'Visit5': (2024, 10, 21, 5, 48, 36),
    },
    'jupiter': {
        'Visit1': (2026, 1, 25, 16, 46, 35),
        'Visit4': (2026, 2, 19, 23, 21, 10),
        'Visit7': (2026, 3, 13, 1, 7, 47),
    }
}

# ---- ephemeris ----
try:
    base_dir = Path(__file__).resolve().parent
except NameError:
    base_dir = Path.cwd()

loader = Loader(base_dir)
eph = loader('de421.bsp')
ts  = loader.timescale()
sun, earth = eph['sun'], eph['earth']

def _body(name):
    """de421 lists the outer planets as barycenters; fall back to '<name> barycenter'."""
    for key in (name, f'{name} barycenter'):
        try:
            return eph[key]
        except (KeyError, ValueError):
            continue
    raise KeyError(f"'{name}' not found in de421")

def main():
    planet = PLANET.lower()
    dates = UTC_DATES.get(planet, {})
    if not dates:
        print(f"No UTC dates for {PLANET} yet — add them to UTC_DATES['{planet}'].")
        return
    body = _body(planet)
    name = PLANET.capitalize()

    hdr = (f"{'UTC Start Date & Time':<22} | {'Elongation':<11} | {'Phase Angle (θ)':<16} | "
           f"{f'Sun-{name} (AU)':<15} | {f'Earth-{name} (AU)':<16}")
    print(hdr); print("-" * len(hdr))

    earth_au, sun_au, phase = {}, {}, {}
    for visit, date in dates.items():
        t = ts.utc(*date)
        body_from_earth = earth.at(t).observe(body).apparent()
        sun_from_earth  = earth.at(t).observe(sun).apparent()

        elongation = sun_from_earth.separation_from(body_from_earth).degrees
        theta      = earth.at(t).observe(body).phase_angle(sun).degrees
        d_sun      = sun.at(t).observe(body).distance().au
        d_earth    = earth.at(t).observe(body).distance().au

        date_str = f"{date[0]}-{date[1]:02d}-{date[2]:02d} {date[3]:02d}:{date[4]:02d}:{date[5]:02d}"
        print(f"{date_str:<22} | {elongation:>9.2f}° | {theta:>14.2f}° | "
              f"{d_sun:>13.4f} | {d_earth:>14.4f}")

        earth_au[visit] = round(float(d_earth), 4)
        sun_au[visit]   = round(float(d_sun), 4)
        phase[visit]    = round(float(theta), 2)

    # ---- ready-to-paste dicts for main.py ----
    print(f"\n{name.upper()}_EARTH_AU = {earth_au}")
    print(f"{name.upper()}_SUN_AU = {sun_au}")
    print(f"{name.upper()}_PHASE_ANGLE = {phase}")

if __name__ == '__main__':
    main()
