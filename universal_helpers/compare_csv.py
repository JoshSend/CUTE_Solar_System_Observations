"""
Find the brightest frame per visit (by INTEGRATED flux) for each planet, from the
subtraction.py output CSVs. Paste the printed dict into subtraction.py.

@author: jose5987
"""
import re
from pathlib import Path
import pandas as pd

PLANETS = ['Mars', 'Uranus','Jupiter']          # 'Jupiter' missing

def _spectra_dir(planet: str) -> Path:
    try:
        root = Path(__file__).resolve().parent.parent        # CUTE_Solar_System_Observations
    except NameError:
        root = Path.cwd()
    return root / f'{planet.capitalize()}_analysis_2026' / 'outputs'

def load_csv(spectra_dir: Path) -> pd.DataFrame:
    all_dfs = []
    csv_paths = sorted(spectra_dir.glob('Visit*/*.csv'))     # subtraction.py: outputs/<Visit>/<stem>.csv
    if not csv_paths:
        print(f'  No CSVs under {spectra_dir} — run subtraction.py for this planet first.')
        return pd.DataFrame()
    for path in csv_paths:
        df = pd.read_csv(path)
        df['visit'] = path.parent.name
        m = re.search(r'frmid[_-]?(\d+)', path.name)         # matches "frmid_3726.csv"
        df['frmid'] = int(m.group(1)) if m else None
        all_dfs.append(df)
    return pd.concat(all_dfs, ignore_index=True)

def brightest_per_visit(df: pd.DataFrame) -> pd.DataFrame:
    """Brightest frame = highest INTEGRATED flux (summed over wavelength), not the
    single highest pixel — so a residual spike can't win."""
    integ = df.groupby(['visit', 'frmid'])['flux'].sum().reset_index()
    idx = integ.groupby('visit')['flux'].idxmax()
    return integ.loc[idx].sort_values('visit').reset_index(drop=True)

def main():
    for planet in PLANETS:
        d = _spectra_dir(planet)
        print(f'\n=== {planet} ===  reading from {d}')
        df = load_csv(d)
        if df.empty:
            continue
        summary = brightest_per_visit(df)
        print(summary.to_string(index=False))
        bright = {row.visit: int(row.frmid) for row in summary.itertuples()}
        print(f"\nBRIGHTEST_{planet.upper()} = {bright}")

if __name__ == '__main__':
    main()