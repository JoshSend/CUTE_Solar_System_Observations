"""
Planetmapper wireframe images of a CUTE target (Mars or Uranus; Jupiter skipped).

Its one job: for every science frame, render the planet's apparent disc with
PlanetMapper (SPICE) and write a navigated FITS with a WCS, in two FOVs:
    frmid<id>_5x5MR.fits        5 planet radii across   (constant resolution in radii)
    frmid<id>_23x23arcmin.fits  23 arcmin across        (fixed angular field)
into  <out_dir>/<Visit>/.

This is a generalization of the Mars-only mapper: `generate()` is the entry point
planet_in_slit.py calls (header-driven -- UTC comes from each observation FITS'
DATE-OBS, so no separate headers CSV is needed). The standalone main() keeps the
original CSV-driven path for one-off runs.

Inputs : UTC per frame (from the observation FITS headers)
Outputs: two wireframe FITS per frame (primary = INCIDENCE backplane + WCS, with
         EMISSION / LON-GRAPHIC / LAT-GRAPHIC as extra HDUs)
Depends: planetmapper (pip install) and the relevant SPICE kernels for the target.

@author: jose5987  /  joshua.sendgikoski@lasp.colorado.edu
"""

import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")            # non-interactive backend (safe inside an IDE)

# ------------------------------------------------------------------ config ---
OBSERVER   = "earth"     # CUTE is in LEO; Earth-centre parallax on these targets is tiny
ABERRATION = "CN"        # SPICE aberration correction: 'CN' (default), 'LT+S', 'CN+S', ...
NPIX       = 256         # image is NPIX x NPIX pixels (bump up for a finer disc)
OVERWRITE  = True
KERNEL_PATH = None       # None -> rely on planetmapper's configured kernel path

PRIMARY_BACKPLANE = "INCIDENCE"                          # image in the primary HDU
EXTRA_BACKPLANES  = ["EMISSION", "LON-GRAPHIC", "LAT-GRAPHIC"]

DEFAULT_FOVS = ["5x5MR", "23x23arcmin"]
SKIP_PLANETS = {"jupiter"}       # not handled yet

# standalone (CSV) mode column names
COL_VISIT, COL_FRAME, COL_DATE = "Visit#", "frameid", "date (UTC)"


# --------------------------------------------------------------- helpers ---
def parse_utc(date_str):
    """'2024-12-22 3:49:26' (non-padded hour ok) -> ISO 'YYYY-MM-DDTHH:MM:SS'."""
    dt = datetime.strptime(str(date_str).strip(), "%Y-%m-%d %H:%M:%S")
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _utc_from_header(value):
    """Normalise a FITS DATE-OBS to an ISO string planetmapper accepts."""
    return str(value).strip().replace(' ', 'T')


def _fov_arcsec(fov, body):
    """Angular width (arcsec) of the full array for a named FOV.
       '5x5MR' tracks the apparent size (5 planet radii across = 2.5 diameters);
       '23x23arcmin' is a fixed 23' field."""
    if fov == '5x5MR':
        return 2.5 * body.target_diameter_arcsec       # 5 planet radii across
    if fov == '23x23arcmin':
        return 23 * 60.0
    raise ValueError(f"unknown FOV {fov!r} (known: {DEFAULT_FOVS})")


def build_wcs_from_backplanes(ra_img, dec_img):
    """WCS from PlanetMapper's own per-pixel RA/Dec, via the local gradient at the
    image centre -- so the WCS reproduces PlanetMapper's pixel->sky mapping exactly
    (linear is essentially exact over these small fields)."""
    ny, nx = ra_img.shape
    jc, ic = ny // 2, nx // 2
    ra0, dec0 = float(ra_img[jc, ic]), float(dec_img[jc, ic])
    cosd = np.cos(np.radians(dec0))
    ra_rel = (((ra_img - ra0 + 180.0) % 360.0) - 180.0) * cosd
    dec_rel = dec_img - dec0
    gj_ra, gi_ra = np.gradient(ra_rel)
    gj_dec, gi_dec = np.gradient(dec_rel)
    cd = np.array([[gi_ra[jc, ic], gj_ra[jc, ic]],
                   [gi_dec[jc, ic], gj_dec[jc, ic]]])
    w = WCS(naxis=2)
    w.wcs.crpix = [ic + 1.0, jc + 1.0]
    w.wcs.crval = [ra0, dec0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.cd = cd
    return w


def save_navigated_fits(body, utc, fov_arcsec, out_path, object_name, npix=NPIX,
                        overwrite=OVERWRITE):
    """Build a BodyXY with PlanetMapper's native orientation and write a WCS FITS."""
    import planetmapper
    scale = fov_arcsec / npix                             # arcsec / pixel
    r0 = (body.target_diameter_arcsec / 2.0) / scale      # planet radius in pixels

    print(f"     {out_path.name}: navigating (native orientation)...", flush=True)
    bxy = planetmapper.BodyXY.from_body(body)
    bxy.set_img_size(npix, npix)
    bxy.set_r0(r0)
    bxy.set_x0((npix - 1) / 2.0)
    bxy.set_y0((npix - 1) / 2.0)
    bxy.rotate_north_to_top()                             # SPICE orientation (like plot_wireframe)

    print(f"     {out_path.name}: backplanes...", flush=True)
    primary_arr = bxy.get_backplane_img(PRIMARY_BACKPLANE).astype("float32")
    wcs = build_wcs_from_backplanes(bxy.get_ra_img(), bxy.get_dec_img())
    header = wcs.to_header()

    primary = fits.PrimaryHDU(data=primary_arr, header=header)
    primary.header["OBJECT"]   = object_name
    primary.header["DATE-OBS"] = utc
    primary.header["BACKPLNE"] = PRIMARY_BACKPLANE
    hdus = [primary]

    for name in EXTRA_BACKPLANES:
        try:
            arr = bxy.get_backplane_img(name).astype("float32")
            hdus.append(fits.ImageHDU(data=arr, header=header.copy(), name=name))
        except Exception as e:
            print(f"       (skipped {name}: {e})", flush=True)

    try:
        c = npix // 2
        phase = float(bxy.get_backplane_img("INCIDENCE")[c, c])
        illum = 0.5 * (1.0 + np.cos(np.radians(phase)))
    except Exception:
        phase = illum = float("nan")

    print(f"     {out_path.name}: writing...", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(out_path, overwrite=overwrite)
    return phase, illum


# ----------------------------------------------------------------- driver ---
def _science_frames(obs_dir, skip):
    """(visit_folder, frmid, path) for every science FITS under obs_dir."""
    out = []
    for p in sorted(Path(obs_dir).glob('Visit*/**/*.fits')):
        m = re.search(r'frmid[_-]?(\d+)', p.name)
        if not m:
            continue
        fid = int(m.group(1))
        if fid in skip:
            continue
        visit = next((part for part in p.parts if part.lower().startswith('visit')),
                     p.parent.name)
        out.append((visit, fid, p))
    return out


def generate(planet, obs_dir, out_dir, fovs=None, skip=None, overwrite=False,
             observer=OBSERVER, aberration=ABERRATION, npix=NPIX,
             kernel_path=KERNEL_PATH):
    """Generate the wireframe FITS for every science frame of `planet`.

    planet    : 'mars' | 'uranus'  (jupiter is skipped)
    obs_dir   : CUTE_observations root (Visit*/*.fits) -- UTC read from DATE-OBS
    out_dir   : where to write <Visit>/frmid<id>_<fov>.fits
    fovs      : list of FOV names (default both); skip: frmids to skip
    overwrite : regenerate FITS that already exist
    """
    planet = planet.lower()
    if planet in SKIP_PLANETS:
        print(f"  planet_mapper: {planet} is not supported yet; skipping."); return

    try:
        import planetmapper
    except ImportError:
        raise ImportError("planet_mapper needs the 'planetmapper' package "
                          "(pip install planetmapper) and the target's SPICE kernels.")
    if kernel_path:
        planetmapper.set_kernel_path(kernel_path)

    fovs = list(fovs) if fovs else list(DEFAULT_FOVS)
    skip = {int(s) for s in (skip or [])}
    out_root = Path(out_dir)
    obj = planet.upper()
    frames = _science_frames(obs_dir, skip)
    if not frames:
        print(f"  planet_mapper: no science FITS under {obs_dir}."); return

    print(f"  planet_mapper: {planet} -> {out_root}  ({len(frames)} frame(s), "
          f"FOVs {fovs}, observer={observer})", flush=True)
    n_ok = n_skip = n_fail = 0
    for i, (visit, fid, path) in enumerate(frames, 1):
        # which FOVs still need writing for this frame?
        targets = {fov: out_root / visit / f"frmid{fid}_{fov}.fits" for fov in fovs}
        todo = {fov: dst for fov, dst in targets.items() if overwrite or not dst.exists()}
        n_skip += len(targets) - len(todo)
        if not todo:
            continue
        try:
            utc = _utc_from_header(fits.getheader(str(path))['DATE-OBS'])
            body = planetmapper.Body(planet, utc, observer=observer,
                                     aberration_correction=aberration)
            print(f"[{i:>3}/{len(frames)}] {visit} frmid{fid} {utc}  "
                  f"RA={body.target_ra:.6f} Dec={body.target_dec:.6f}  "
                  f"diam={body.target_diameter_arcsec:.2f}\"", flush=True)
            for fov, dst in todo.items():
                save_navigated_fits(body, utc, _fov_arcsec(fov, body), dst, obj,
                                    npix=npix, overwrite=True)
                n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"[{i:>3}/{len(frames)}] {visit} frmid{fid}  FAILED: {e}", flush=True)
    print(f"  planet_mapper: {n_ok} written, {n_skip} already present, {n_fail} failed.",
          flush=True)


# ------------------------------------------------------- standalone (CSV) ---
def main():
    """One-off CSV-driven run (the original Mars workflow), generalized by --planet.
        python3 planet_mapper.py                      # Mars, default paths
        python3 planet_mapper.py uranus OBS_DIR OUT_DIR   # header-driven generate()
    """
    import sys
    if len(sys.argv) >= 4:                     # header-driven generate()
        generate(sys.argv[1], sys.argv[2], sys.argv[3],
                 fovs=sys.argv[4:] or None, overwrite=OVERWRITE)
        return

    # original CSV path (Mars), kept for backward compatibility
    planet = (sys.argv[1] if len(sys.argv) > 1 else 'mars').lower()
    codes_dir = Path(__file__).resolve().parent
    project_dir = codes_dir.parent
    csv_path = project_dir / "CUTE_observations" / f"CUTE_{planet}_headers.csv"
    out_dir = codes_dir / "output" / f"{planet.capitalize()}_Fits"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    import planetmapper
    if KERNEL_PATH:
        planetmapper.set_kernel_path(KERNEL_PATH)
    df = pd.read_csv(csv_path).drop_duplicates(subset=[COL_VISIT, COL_FRAME, COL_DATE])
    print(f"{len(df)} observations to process -> {out_dir}", flush=True)
    obj = planet.upper(); n_ok = n_fail = 0
    for i, (_, r) in enumerate(df.iterrows(), 1):
        visit = str(r[COL_VISIT]).strip(); frameid = str(r[COL_FRAME]).strip()
        try:
            utc = parse_utc(r[COL_DATE])
            body = planetmapper.Body(planet, utc, observer=OBSERVER,
                                     aberration_correction=ABERRATION)
            vdir = out_dir / f"Visit{visit}"
            save_navigated_fits(body, utc, _fov_arcsec('5x5MR', body),
                                vdir / f"frmid{frameid}_5x5MR.fits", obj)
            save_navigated_fits(body, utc, _fov_arcsec('23x23arcmin', body),
                                vdir / f"frmid{frameid}_23x23arcmin.fits", obj)
            n_ok += 1
            print(f"[{i:>3}/{len(df)}] Visit{visit} frmid{frameid} {utc} OK", flush=True)
        except Exception as e:
            n_fail += 1
            print(f"[{i:>3}/{len(df)}] Visit{visit} frmid{frameid} FAILED: {e}", flush=True)
    print(f"\nDone. {n_ok} written, {n_fail} failed. Output: {out_dir}", flush=True)


if __name__ == "__main__":
    main()