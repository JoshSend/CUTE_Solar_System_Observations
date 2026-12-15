"""
Generates images and gifs for the planetary position within the instrument slit
for CUTE observations ("target in slit" analysis), applicable to Mars and Uranus
(Jupiter is skipped for now).

Ported from the Mars-only NEWslit_overlay_plot.py and made planet-flexible.

What run() does
---------------
1. Boresight pointing: for every science FITS in obs_dir, derive the telescope
   boresight RA / Dec / Roll from the attitude quaternion in the header
   (XB1_AQ0..3) via cutepoint -- no external pointing CSV is needed. The derived
   table is also cached to <output_dir>/Slit_Overlay/<planet>_pointing.csv.
2. Wireframe FITS: checks for the per-frame planet images under
   <base>/<Planet>_Fits/<Visit>/frmid<id>_<fov>.fits. If they are missing it
   calls planet_mapper.generate() to make them (that file's only job).
3. Overlays (when SAVE): one PNG per frame with the CUTE slit drawn over the
   planet image, plus one GIF per visit/FOV.
4. Attitude analysis (always): where the planet sat relative to the boresight
   per frame -> a CSV, a per-visit summary CSV, an offset-vs-time plot, and the
   slit-filling fraction per frame (reusing albedo.slit_fill_fraction).

Grid/row conventions follow the instrument, not the planet: the CUTE slit
outline is fixed; only the body radius (for the slit-fill fraction) and the
plotted field of view differ per target.

@author: joshua.sendgikoski@lasp.colorado.edu
"""

import os
import re
import io
import time
import traceback
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# astropy + PIL are needed at run time (lab environment)
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

# cutepoint (quaternion -> RA/Dec/Roll) and the planet-flexible slit-fill helper
try:
    from . import cutepoint as cp
except ImportError:
    import cutepoint as cp
try:
    from .albedo import slit_fill_fraction, R_BODY_KM
except ImportError:
    from albedo import slit_fill_fraction, R_BODY_KM


# ------------------------------- slit outline ------------------------------
# arcsec in the slit frame. px = across-slit, py = along-slit. Instrument-fixed,
# identical for every target.
SLIT_PX = [-60.0, 60.0, 60.0, 30.0, 30.0, 15.0, 15.0, -15.0, -15.0, -30.0, -30.0, -60.0, -60.0]
SLIT_PY = [-591.807, -591.807, -351.805, -351.805, 351.805, 351.805, 680.817, 680.817,
           351.805, 351.805, -351.805, -351.805, -591.807]


def slit_polygon(ra, dec, theta):
    """CUTE slit outline as a closed (14, 2) array of [RA, Dec] in degrees.
    ra, dec, theta are SCALARS (one frame). The slit long axis (+py) sits at
    position angle -theta east of north (the amsu4591 convention)."""
    ct = np.cos(np.deg2rad(theta)); st = np.sin(np.deg2rad(theta))
    cosd = np.cos(np.deg2rad(dec))                      # RA compressed at high |dec|
    coord = []
    for i in range(len(SLIT_PX)):
        d_ra = (SLIT_PX[i] / 3600 * ct - SLIT_PY[i] / 3600 * st) / cosd
        d_dec = SLIT_PY[i] / 3600 * ct + SLIT_PX[i] / 3600 * st
        coord.append([ra + d_ra, dec + d_dec])
    coord.append(coord[0])                             # close the loop
    return np.array(coord)


def _safe(text):
    """date_obs contains ':' which some filesystems reject in a filename."""
    return str(text).replace(':', '-')


def _visit_key(name):
    """Sort Visit2 before Visit10."""
    m = re.search(r'(\d+)', str(name))
    return (int(m.group(1)) if m else 10 ** 9, str(name))


def _angular_sep(ra1, dec1, ra2, dec2):
    """Great-circle separation (deg) between two sky positions."""
    def unit(a, d):
        a, d = np.radians(a), np.radians(d)
        return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    return float(np.degrees(np.arccos(np.clip(unit(ra1, dec1) @ unit(ra2, dec2), -1, 1))))


class Tracking:

    # boresight vector in the S/C body frame (nominal +X + measured misalignment);
    # identical to mars_pointing.py so the pointing matches that pipeline.
    REV_ROT_VEC = [0.999919, -0.000289, -0.012762]

    # ---- products ----
    DO_OVERLAY_PNG = True     # one slit-overlay PNG per frame (only when SAVE)
    DO_OVERLAY_GIF = True     # one GIF per visit/FOV (only when SAVE)
    DO_ATTITUDE    = True     # attitude CSV + summary + offset plot + slit-fill
    OVERWRITE      = True     # redo PNG/GIFs that already exist

    # ---- which FOV's WCS gives the planet position (and gets overlaid) ----
    ATT_FOV = '5x5MR'
    FOVS    = None            # None -> every FOV present on disk; else e.g. ['5x5MR']

    # Plotted field of view, HALF-width in arcsec about the boresight; None = the
    # native array extent. Instrument FOV, so shared across targets.
    VIEW_ARCSEC = {'5x5MR': 35.0, '23x23arcmin': None}

    # ---- attitude plot ----
    ATT_REF_ARCSEC = 30.0     # half-width of the 60" science band (reference line)
    ATT_GAP_MIN    = 15.0     # break a visit's line across gaps longer than this (min)
    ATT_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100',
                  '#e87ba4', '#008300', '#4a3aa7', '#e34948']
    INK, INK_2, GRID = '#0b0b0b', '#52514e', '#d8d7d2'

    # ---- animation / figure ----
    GIF_MS = 500; GIF_LOOP = 0; GIF_MIN_FRAMES = 2
    FIG_INCHES = 9.0; GIF_DPI = 100; PNG_DPI = 150

    def __init__(self, planet: str, output_dir: str, obs_dir: str,
                 csv_dir: str, sol_dir: str, save: bool = False,
                 brightest=None, skip=None, earth_au=None, sun_au=None,
                 phase_angle=None, slit_offsets=None):
        self.save       = save
        self.planet     = planet.lower()
        self.output_dir = str(output_dir)
        self.obs_dir    = str(obs_dir)
        self.csv_dir    = str(csv_dir)
        self.sol_dir    = str(sol_dir)

        self.brightest   = brightest or {}
        self.skip        = {int(s) for s in (skip or [])}
        self.earth_au    = earth_au or {}
        self.sun_au      = sun_au or {}
        self.phase_angle = phase_angle or {}

        # ---- derived directories ----
        self.base_dir  = Path(self.obs_dir).parent                 # <root>/<Planet>_analysis_2026
        self.fits_dir  = self.base_dir / f'{self.planet.capitalize()}_Fits'   # wireframe FITS
        self.slit_out  = Path(self.output_dir)
        self.slit_out.mkdir(parents=True, exist_ok=True)

        if self.planet == 'jupiter':
            print("  (Jupiter tracking is skipped for now.)")

    # ----------------------------- pointing ----------------------------
    def _frame_pointing(self, path, visit):
        """Boresight RA/Dec/Roll for one science frame, from its attitude quaternion."""
        h = fits.getheader(path)
        ra_sc, dec_sc, roll = cp.sc_ra_dec_roll_from_sc_quat(
            h['XB1_AQ0'], h['XB1_AQ1'], h['XB1_AQ2'], h['XB1_AQ3'])
        ra, dec = cp.rotate_coordinates(ra_sc, dec_sc, roll, self.REV_ROT_VEC)
        return dict(visit=visit, frmid=int(h['FRM_ID']),
                    date_obs=h.get('DATE-OBS', ''), tai=float(h.get('XB1_TAI', np.nan)),
                    exptime=float(h.get('EXPTIME', np.nan)),
                    ra=float(ra), dec=float(dec), roll=float(roll))

    def _science_fits(self):
        """Every science FITS in obs_dir, as (visit, path), skip-frames removed."""
        out = []
        for p in sorted(Path(self.obs_dir).glob('Visit*/**/*.fits')):
            m = re.search(r'frmid[_-]?(\d+)', p.name)
            if m and int(m.group(1)) in self.skip:
                continue
            # visit = the Visit* folder in the path
            visit = next((part for part in p.parts if part.lower().startswith('visit')), p.parent.name)
            out.append((visit, p))
        return out

    def _build_pointing(self):
        """frmid -> pointing row for every science frame; also cached to CSV."""
        pointing = {}
        for visit, p in self._science_fits():
            try:
                row = self._frame_pointing(str(p), visit)
            except Exception:
                print(f"  pointing failed for {p.name}"); traceback.print_exc(); continue
            pointing[row['frmid']] = row
        # cache a CSV for reference / other tools
        if pointing:
            cols = ['visit', 'frmid', 'date_obs', 'tai', 'exptime', 'ra', 'dec', 'roll']
            csv_path = self.slit_out / f'{self.planet}_pointing.csv'
            with open(csv_path, 'w') as fh:
                fh.write('visit,frmid,date_obs (UTC),tai (s),exptime (ms),'
                         'ra (deg),dec (deg),roll (deg)\n')
                for r in sorted(pointing.values(), key=lambda r: (_visit_key(r['visit']), r['frmid'])):
                    fh.write(','.join(str(r[c]) if isinstance(r[c], str) else
                                      ('%d' % r[c] if c == 'frmid' else '%.6f' % r[c])
                                      for c in cols) + '\n')
            print(f"  wrote {csv_path}")
        return pointing

    # --------------------------- wireframe FITS ------------------------
    @staticmethod
    def _fov_of(stem):
        """frmid<id>_<fov> -> fov (the discover_fits naming)."""
        m = re.match(r'^frmid[_-]?\d+[_-](.+)$', stem, re.IGNORECASE)
        return m.group(1) if m else None

    def _discover_wireframes(self):
        """Every wireframe FITS, as (visit_folder, frmid, fov, path)."""
        found = []
        for p in sorted(self.fits_dir.rglob('*.fits')):
            m = re.match(r'^frmid[_-]?(\d+)[_-](.+)$', p.stem, re.IGNORECASE)
            if not m:
                continue
            folder = p.parent.name
            found.append(dict(folder=folder if folder.lower().startswith('visit') else None,
                              frmid=int(m.group(1)), fov=m.group(2), path=p))
        return found

    def _ensure_wireframes(self, pointing):
        """Make sure a wireframe FITS exists for every science frame; if any are
        missing, hand off to planet_mapper to generate them."""
        have = {(w['frmid'], w['fov']) for w in self._discover_wireframes()}
        want_frmids = set(pointing)
        have_frmids = {fid for fid, _ in have}
        missing = want_frmids - have_frmids
        if not have or missing:
            print(f"  {len(missing) or 'all'} frame(s) have no wireframe FITS under "
                  f"{self.fits_dir}; calling planet_mapper...")
            try:
                try:
                    from . import planet_mapper
                except ImportError:
                    import planet_mapper
                planet_mapper.generate(
                    planet=self.planet, obs_dir=self.obs_dir, out_dir=str(self.fits_dir),
                    fovs=self.FOVS, skip=self.skip, overwrite=False)
            except Exception:
                print("  planet_mapper failed -- wireframe FITS could not be generated:")
                traceback.print_exc()
        else:
            print(f"  wireframe FITS present for all {len(want_frmids)} frame(s).")

    def _collect(self, pointing):
        """Wireframe FITS joined to their pointing row, grouped by (visit, fov)."""
        groups = defaultdict(list); missing = []
        for entry in self._discover_wireframes():
            row = pointing.get(entry['frmid'])
            if row is None:
                missing.append(entry['path'].name); continue
            if self.FOVS is not None and entry['fov'] not in self.FOVS:
                continue
            groups[(row['visit'], entry['fov'])].append((entry, row))
        for key in groups:
            groups[key].sort(key=lambda pair: pair[0]['frmid'])
        return groups, missing

    # ------------------------------ overlays ---------------------------
    def _plot_frame(self, entry, row, capture):
        """Draw the slit over one planet image. Returns (png_path_or_None, PIL_or_None)."""
        visit, frmid, fov = row['visit'], entry['frmid'], entry['fov']
        ra, dec, theta = row['ra'], row['dec'], row['roll']
        name = (f'overlay_{visit}_frmid{frmid}_{_safe(row["date_obs"])}'
                f'_ra{ra:.4f}_dec{dec:.4f}_roll{theta:.4f}_{fov}.png')
        visit_dir = self.slit_out / visit
        dest = visit_dir / name
        write_png = self.DO_OVERLAY_PNG and self.save and (self.OVERWRITE or not dest.exists())
        if not write_png and not capture:
            return None, None

        with fits.open(entry['path']) as hdul:
            data = hdul[0].data
            wcs = WCS(hdul[0].header)

        fig = plt.figure(figsize=(self.FIG_INCHES, self.FIG_INCHES))
        ax = fig.add_subplot(projection=wcs)
        ax.imshow(data, origin='lower', cmap='hot_r')
        ax.set_xlabel('RA (deg)'); ax.set_ylabel('Dec (deg)'); ax.set_autoscale_on(False)

        coord = slit_polygon(ra, dec, theta)
        ax.add_patch(Polygon(coord, closed=True, edgecolor='k', facecolor='none', lw=1.5,
                             transform=ax.get_transform('world')))
        ax.plot(ra, dec, '+', color='deepskyblue', ms=14, mew=2, alpha=0.5,
                transform=ax.get_transform('world'))

        half = self.VIEW_ARCSEC.get(fov)
        if half is not None:
            scale = np.hypot(*wcs.pixel_scale_matrix[:, 0]) * 3600.0     # arcsec/pixel
            xb, yb = wcs.wcs_world2pix(ra, dec, 0)
            ax.set_xlim(float(xb) - half / scale, float(xb) + half / scale)
            ax.set_ylim(float(yb) - half / scale, float(yb) + half / scale)

        ax.set_title(f'{visit}  frmid {frmid}  {row["date_obs"]}\n'
                     f'ra={ra:.5f}  dec={dec:.5f}  roll={theta:.4f}  {fov} FOV'
                     + (f'  view ±{half:.0f}″' if half else ''))

        frame = None
        if capture:
            buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=self.GIF_DPI)
            buf.seek(0); frame = Image.open(buf).convert('RGB')
        written = None
        if write_png:
            visit_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(dest, dpi=self.PNG_DPI, bbox_inches='tight'); written = dest
        plt.close(fig)
        return written, frame

    def _write_gif(self, visit, fov, frames):
        frames = sorted(frames, key=lambda f: f[0])
        if len(frames) < self.GIF_MIN_FRAMES:
            print(f'  {visit} [{fov}]: only {len(frames)} frame(s), no GIF'); return None
        sizes = {im.size for _, im in frames}
        if len(sizes) > 1:
            w = min(s[0] for s in sizes); h = min(s[1] for s in sizes)
            frames = [(i, im.resize((w, h), Image.LANCZOS)) for i, im in frames]
        visit_dir = self.slit_out / visit; visit_dir.mkdir(parents=True, exist_ok=True)
        dest = visit_dir / f'animation_{visit}_{fov}.gif'
        images = [im for _, im in frames]
        images[0].save(dest, save_all=True, append_images=images[1:],
                       duration=self.GIF_MS, loop=self.GIF_LOOP, disposal=2, optimize=False)
        print(f'  {visit} [{fov}]: wrote {dest.name} ({len(images)} frames)')
        return dest

    def _run_overlays(self, groups):
        for (visit, fov) in sorted(groups, key=lambda k: (_visit_key(k[0]), k[1])):
            frames = []
            for entry, row in groups[(visit, fov)]:
                try:
                    _png, frame = self._plot_frame(entry, row, capture=self.DO_OVERLAY_GIF)
                except Exception:
                    print(f"  ERROR overlay {entry['path'].name}"); traceback.print_exc(); continue
                if frame is not None:
                    frames.append((entry['frmid'], frame))
            if self.DO_OVERLAY_GIF and frames:
                self._write_gif(visit, fov, frames)

    # ------------------------- attitude analysis -----------------------
    @staticmethod
    def _body_centre(wcs, shape):
        """Sky position (deg) of the planet centre: the array centre through the WCS,
        NOT CRVAL (the generator may offset CRPIX by half a pixel)."""
        ny, nx = shape
        ra, dec = wcs.wcs_pix2world((nx - 1) / 2.0, (ny - 1) / 2.0, 0)
        return float(ra), float(dec)

    def _measure_attitude(self, groups):
        """One row per frame: where the planet sat relative to the boresight."""
        keys = [k for k in groups if k[1] == self.ATT_FOV] or list(groups)
        rows = []
        for key in sorted(keys, key=lambda k: (_visit_key(k[0]), k[1])):
            visit, fov = key
            for entry, row in groups[key]:
                try:
                    with fits.open(entry['path']) as hdul:
                        wcs = WCS(hdul[0].header); data = hdul[0].data
                    mra, mdec = self._body_centre(wcs, data.shape)
                    ra, dec, theta = row['ra'], row['dec'], row['roll']
                    east = (mra - ra) * np.cos(np.radians(dec)) * 3600.0
                    north = (mdec - dec) * 3600.0
                    t = np.radians(-theta); c, sn = np.cos(t), np.sin(t)
                    across = east * c - north * sn
                    along  = east * sn + north * c
                    ea = self.earth_au.get(visit)
                    try:
                        fsl = (slit_fill_fraction(self.planet, across, along, ea)
                               if ea is not None else np.nan)
                    except Exception:
                        fsl = np.nan
                    rows.append(dict(
                        visit=visit, frmid=entry['frmid'], fov=fov, date_obs=row['date_obs'],
                        tai_s=row['tai'], boresight_ra_deg=ra, boresight_dec_deg=dec,
                        roll_deg=theta, body_ra_deg=mra, body_dec_deg=mdec,
                        offset_arcsec=_angular_sep(ra, dec, mra, mdec) * 3600.0,
                        offset_east_arcsec=east, offset_north_arcsec=north,
                        offset_across_slit_arcsec=across, offset_along_slit_arcsec=along,
                        f_slit=fsl))
                except Exception:
                    print(f"  ERROR measuring {entry['path'].name}"); traceback.print_exc()
        if not rows:
            return None
        import pandas as pd
        out = pd.DataFrame(rows)
        out['t_min'] = np.nan
        for _, g in out.groupby('visit'):
            g = g.sort_values('tai_s')
            out.loc[g.index, 't_min'] = (g['tai_s'] - g['tai_s'].iloc[0]) / 60.0
        return out.sort_values(['visit', 'frmid']).reset_index(drop=True)

    def _summarise(self, out):
        import pandas as pd
        g = out.groupby('visit')['offset_arcsec']
        s = pd.DataFrame({
            'n_frames': g.size(),
            'duration_min': out.groupby('visit')['t_min'].max(),
            'mean_offset_arcsec': g.mean(), 'std_offset_arcsec': g.std(ddof=0),
            'median_offset_arcsec': g.median(), 'min_offset_arcsec': g.min(),
            'max_offset_arcsec': g.max(),
            'mean_across_slit_arcsec': out.groupby('visit')['offset_across_slit_arcsec'].mean(),
            'mean_along_slit_arcsec': out.groupby('visit')['offset_along_slit_arcsec'].mean(),
            'mean_f_slit': out.groupby('visit')['f_slit'].mean(),
        })
        return s.reindex(sorted(s.index, key=_visit_key))

    def _plot_attitude(self, out, summary, dest):
        visits = sorted(out['visit'].unique(), key=_visit_key)
        if len(visits) > len(self.ATT_COLORS):
            print(f"  {len(visits)} visits > {len(self.ATT_COLORS)} colours; cycling")
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.set_facecolor('#fcfcfb'); ax.grid(True, color=self.GRID, lw=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(self.GRID)
        ax.tick_params(colors=self.INK_2, labelsize=10)
        for i, v in enumerate(visits):
            g = out[out['visit'] == v].sort_values('t_min')
            x = g['t_min'].to_numpy(float); y = g['offset_arcsec'].to_numpy(float)
            if self.ATT_GAP_MIN:
                brk = np.nonzero(np.diff(x) > self.ATT_GAP_MIN)[0] + 1
                x = np.insert(x, brk, np.nan); y = np.insert(y, brk, np.nan)
            mean = summary.loc[v, 'mean_offset_arcsec']
            ax.plot(x, y, '-o', lw=2, ms=6, color=self.ATT_COLORS[i % len(self.ATT_COLORS)],
                    mec='#fcfcfb', mew=1.0, label=f'{v}  (mean {mean:.1f}″)')
        ax.axhline(self.ATT_REF_ARCSEC, color=self.INK_2, lw=1.2, ls='--', alpha=0.7)
        ax.annotate(f'{self.ATT_REF_ARCSEC:.0f}″ — edge of the 60″ science band',
                    xy=(0.995, self.ATT_REF_ARCSEC), xycoords=('axes fraction', 'data'),
                    ha='right', va='bottom', fontsize=9, color=self.INK_2)
        ax.set_xlabel('minutes since first frame of the visit', color=self.INK_2, fontsize=11)
        ax.set_ylabel(f'{self.planet.capitalize()} centre to boresight (arcsec)',
                      color=self.INK_2, fontsize=11)
        ax.set_title(f'CUTE {self.planet.capitalize()} campaign — pointing offset',
                     color=self.INK, fontsize=14, loc='left')
        ymax = float(np.nanmax(out['offset_arcsec']))
        ax.set_ylim(0, max(ymax * 1.45, self.ATT_REF_ARCSEC * 1.12))
        ax.legend(frameon=False, ncol=min(len(visits), 4), fontsize=9.5,
                  labelcolor=self.INK_2, loc='upper left')
        if self.save:
            fig.savefig(dest, dpi=self.PNG_DPI, bbox_inches='tight', facecolor='white')
            plt.close(fig); print(f"  wrote {dest}")
        return dest

    def _run_attitude(self, groups):
        out = self._measure_attitude(groups)
        if out is None:
            print("  attitude: no frames measured"); return
        summary = self._summarise(out)
        base = self.slit_out / f'CUTE_{self.planet}_attitude_error'
        if self.save:
            out.to_csv(f'{base}.csv', index=False)
            summary.to_csv(f'{base}_summary.csv', index_label='visit')
            print(f"  wrote {base}.csv and {base}_summary.csv")
        self._plot_attitude(out, summary, f'{base}.png')
        cols = ['n_frames', 'duration_min', 'mean_offset_arcsec',
                'std_offset_arcsec', 'max_offset_arcsec', 'mean_f_slit']
        print(summary[cols].round(3).to_string())

    # -------------------------------- driver ---------------------------
    def run(self):
        if self.planet == 'jupiter':
            print("Jupiter is skipped for tracking."); return
        if not self.save:
            # a batch of per-frame overlays is useless on screen; show only the
            # attitude plot interactively.
            self.DO_OVERLAY_PNG = False
            matplotlib.use(matplotlib.get_backend())   # keep whatever is set
        print(f"{self.planet.capitalize()} tracking -> {self.slit_out}")

        t0 = time.time()
        pointing = self._build_pointing()
        if not pointing:
            print("  no science frames found; nothing to do."); return
        self._ensure_wireframes(pointing)
        groups, missing = self._collect(pointing)
        if not groups:
            print(f"  no wireframe FITS to overlay under {self.fits_dir}.");
        else:
            if self.save and (self.DO_OVERLAY_PNG or self.DO_OVERLAY_GIF):
                self._run_overlays(groups)
            if self.DO_ATTITUDE:
                self._run_attitude(groups)
        if missing:
            print(f"  {len(missing)} wireframe FITS had no pointing row (skipped).")
        if not self.save:
            plt.show()
        print(f"  done in {time.time() - t0:.1f}s")