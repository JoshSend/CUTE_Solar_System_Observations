"""
Subtraction logicfor main.py that is able to applied to ALL planets
in the CUTE solar system observation campaign.

2D Extraction via specreduce Horne Extract method (fits cross-dispersion profile
per col, rejects hot pixels), 1D spectra via specutils

Assumes exposure time is 100s constant
(and normalizes flux to that assumption)

@author: jose5987
"""

import csv
import glob
import os
import re

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

# matplotlib.use('Agg')
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import gaussian_filter1d, median_filter

# Turn off matplotlib's auto interpolation for all images
plt.rcParams["image.interpolation"] = "none"

# --- specreduce / specutils ---
from specutils import Spectrum
from specutils.manipulation import gaussian_smooth

# ---- frames to exclude ----
SKIP_FRMID = {
    "mars": {4929},  # Mars not in frame
    "uranus": set(),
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
# ---- Earth-Planet distances ----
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
URANUS_EARTH_AU = {}
JUPITER_EARTH_AU = {}


class Subtraction:
    MEAN = False  # True: per-pixel aperture mean (current). False: aperture sum (cute_mars2025 scale)
    FIT = True  # True: fits flux to brightest frames
    FIT_METHOD = "linear"  # 'linear' | 'scale' | 'ratio' | 'median'
    FIT_BAND = (2490, 3250)  # wavelength band the fit is computed over
    NORMALIZE = True  # Normalize each visit to account for the change in distance between CUTE and the planet.

    # ---- instrument constants ----
    GAIN = 1.5  # e-/DN
    READ_NOISE = 3.6  # e-/pixel
    H = 6.626075540e-27
    C = 2.99792458e10

    N_SCI_COL = 2048  # science columns
    XLO_OFF = 2100  # science cols = [nx-2100 : nx-52] -> 2048
    XHI_OFF = 52

    APERTURE = 1.4  # science half-height = APERTURE * (measured FWHM / 2) when WIDEN
    SCI_HALF = None  # fixed science half-height (rows); None -> adaptive / nominal
    WIDEN = True  # widen the aperture to the measured FWHM
    TRACK = True  # measure & apply the global row offset (False -> nominal position)

    HOT_WIN = 7  # Hot pixel window
    HOT_SIGMA = 5.0  # Hot pixel std dev allowance

    # per-planet settings
    PLANET_CFG = {
        "mars": dict(aper=18, bkg_sep=25, bkg_w=15),
        "uranus": dict(aper=18, bkg_sep=25, bkg_w=15),
        "jupiter": dict(aper=18, bkg_sep=25, bkg_w=15),  # eff. area still WIP
    }

    # # ---- trace / background geometry ----
    # TRACE_WINDOW = 22          # rows searched around the peak when tracing
    # BKG_SEP      = 25          # rows from trace center to the dark strip
    # BKG_WIDTH    = 15          # dark-strip height (rows)
    # APER_WIDTH   = 18          # science aperture height fed to Horne (≈6σ)

    def __init__(
        self,
        planet: str,
        output_dir: str,
        obs_dir: str,
        wv_soln_dir: str,
        eff_area_dir: str,
        wv_range: tuple[int, int],
        save: bool = False,
        brightest=None,
        skip=None,
        earth_au=None,
        sun_au=None,
        phase_angle=None,
    ):
        self.save = save
        self.planet = planet  # selected planet
        self.wv_range = wv_range  # wavelength range
        self.output_dir = output_dir  # output directory for CSV and images
        self.obs_dir = obs_dir  # observation directory
        self.eff_area_dir = eff_area_dir  # effective area directory
        self.wv_soln_dir = wv_soln_dir  # wavelength solution directory

        self.cfg = self.PLANET_CFG[planet]  # planet-specific geometry
        self.wv_soln = self._get_wv_soln()  # wavelength solution array
        self.eff_area = self._get_effective_area()  # effective area array

        # ---- per-planet data passed in from main.py ----
        self.brightest = brightest or {}
        self.skip = skip or set()
        self.earth_au = earth_au or {}
        self.sun_au = sun_au or {}
        self.phase_angle = phase_angle or {}
        self._bright_cache = {}

    def _get_wv_soln(self):
        path = self.wv_soln_dir
        wave = []
        with open(path) as f:
            for i, line in enumerate(f):
                if i > 0:
                    wave.append(float(line.split()[0]))
        return np.array(wave)

    def _get_effective_area(self):
        path = self.eff_area_dir
        eff, wave = [], []
        with open(path) as f:
            for i, line in enumerate(f):
                if i > 1:
                    st = line.split()
                    eff.append(float(st[0]))
                    wave.append(float(st[1]))
        return np.interp(self.wv_soln, np.array(wave), np.array(eff))

    def _load_frame(self, path):
        with fits.open(path) as hdul:
            hdr = hdul[0].header
            img = np.fliplr(hdul[0].data.astype(float))
            for k in ("EXPTIME", "EXPOSURE", "EXPCMD"):
                if k in hdr:
                    exptime = float(hdr[k]) / 1000.0
                    break
            else:
                raise KeyError(f"no exposure keyword in {path}")
        return img, exptime

    def _visits(self):
        return sorted(
            os.path.basename(p)
            for p in glob.glob(f"{self.obs_dir}/Visit*")
            if os.path.isdir(p)
        )

    def _frame_paths(self, visit):
        out = []
        for p in sorted(glob.glob(f"{self.obs_dir}/{visit}/**/*.fits", recursive=True)):
            m = re.search(r"frmid[_-]?(\d+)", os.path.basename(p))
            if m and int(m.group(1)) in self.skip:
                continue
            out.append(p)
        return out

    # ------------------ Reduction ------------------

    def _hot_mask(self, img):
        w = max(int(self.HOT_WIN) | 1, 3)
        medf = median_filter(img, size=(1, w), mode="nearest")
        resid = img - medf
        mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
        return resid > self.HOT_SIGMA * 1.4826 * mad, medf

    def _build_regions(self, nx, row_shift=0.0, sci_grow=0.0, row_tilt=0.0):
        """Fixed geometric science/dark bands (cute_mars2025 geometry). row_shift moves
        every edge up(+)/down(-); sci_grow widens the science box."""
        s, g = row_shift, sci_grow
        y1_sc, y2_sc = (
            37 - 1 + s - g,
            69 - 1 + s - g,
        )  # science lower edge (left, right)
        y3_sc, y4_sc = 59 - 1 + s + g, 88 - 1 + s + g  # science upper edge
        y1_dk, y2_dk = 7 - 1 + s - g, 39 - 1 + s - g  # dark lower edge
        y3_dk, y4_dk = 29 - 1 + s + g, 58 - 1 + s + g  # dark upper edge
        x_left = nx - 1 - (52 - 1)
        x_right = nx - 1 - (2099 - 1)
        span = x_right - x_left
        xval = np.arange(nx - 2100, nx - 52, 1, dtype=int)
        tilt = row_tilt * (xval - xval[len(xval) // 2])  # extra slope about mid-column
        sci_lo = y1_sc + ((y2_sc - y1_sc) / span) * (xval - x_left) + tilt
        sci_hi = y3_sc + ((y4_sc - y3_sc) / span) * (xval - x_left) + tilt
        dk_lo = y1_dk + ((y2_dk - y1_dk) / span) * (xval - x_left) + tilt
        dk_hi = y3_dk + ((y4_dk - y3_dk) / span) * (xval - x_left) + tilt
        return xval, sci_lo, sci_hi, dk_lo, dk_hi

    def _measure_trace(self, img, xval, sci_lo, sci_hi, nbin=12, frac=0.5):
        """Trace offset AND slope (relative to the nominal band) from binned median
        centroids. Hot-suppressed and robust on faint targets. Returns
        (row_shift_at_center, extra_slope, fwhm); (0,0,0) if no signal is found."""
        if self.planet == "uranus":
            nbin = 6
        m = median_filter(img, size=(1, 7), mode="nearest")  # suppress hot pixels
        rows = np.arange(img.shape[0])
        edges = np.linspace(xval[0], xval[-1], nbin + 1).astype(int)
        bc, bcen, bw = [], [], []
        for k in range(nbin):
            lo, hi = edges[k], edges[k + 1]
            prof = np.median(m[:, lo:hi], axis=1).astype(float)
            prof -= np.median(prof)
            prof = np.clip(prof, 0, None)
            if prof.max() <= 0:
                continue
            mask = prof >= frac * prof.max()
            wgt = np.where(mask, prof, 0.0)
            bc.append(0.5 * (lo + hi))
            bcen.append((rows * wgt).sum() / wgt.sum())
            bw.append(mask.sum())
        if len(bc) < 2:
            return 0.0, 0.0, 0.0
        bc = np.array(bc, float)
        bcen = np.array(bcen, float)
        a, b = np.polyfit(bc, bcen, 1)  # measured center = a*col + b
        nom_mid = 0.5 * (sci_lo + sci_hi)
        i_mid = len(xval) // 2
        x_mid = xval[i_mid]
        nom_slope = (nom_mid[-1] - nom_mid[0]) / (xval[-1] - xval[0])
        offset = (a * x_mid + b) - nom_mid[i_mid]
        dslope = a - nom_slope
        return offset, dslope, float(np.median(bw))

    def _regions(self, img):
        nx = img.shape[1]
        xval, sci_lo, sci_hi, _, _ = self._build_regions(nx)  # nominal
        off, dslope, fwhm = (
            self._measure_trace(img, xval, sci_lo, sci_hi)
            if self.TRACK
            else (0.0, 0.0, 0.0)
        )
        i_mid = len(xval) // 2
        h0 = 0.5 * (sci_hi[i_mid] - sci_lo[i_mid])
        if self.SCI_HALF is not None:
            target_half = self.SCI_HALF
        elif self.WIDEN and fwhm > 0:
            target_half = self.APERTURE * (fwhm / 2.0)
        else:
            target_half = h0
        sci_grow = max(target_half - h0, 1 - h0)
        return self._build_regions(nx, off, sci_grow, dslope)

    def _to_flux(self, dn, exptime):
        wave_cm = self.wv_soln * 1.0e-8
        conv = (
            (self.GAIN / exptime)
            * (self.H * self.C)
            / (wave_cm * self.eff_area)
            / 1.0e-9
        )
        return dn * conv

    def _fit_tag(self):
        return f"_FIT-{self.FIT_METHOD}" if self.FIT else ""

    def _brightest_flux(self, visit):
        """Un-fitted flux of the visit's brightest frame (the FIT reference), cached."""
        if visit in self._bright_cache:
            return self._bright_cache[visit]
        fid = self.brightest.get(visit)
        path = None
        if fid is not None:
            for p in self._frame_paths(visit):
                m = re.search(r"frmid[_-]?(\d+)", os.path.basename(p))
                if m and int(m.group(1)) == fid:
                    path = p
                    break
        if path is None:
            print(
                f"  {visit}: brightest frame {fid} not found; FIT skipped for this visit"
            )
            self._bright_cache[visit] = None
            return None
        self._bright_cache[visit] = self.extract(path, diag=False)["spec"].flux.value
        return self._bright_cache[visit]

    def _apply_fit(self, spec, bright_flux):
        """Scale a frame's flux onto the brightest frame's flux over FIT_BAND."""
        flux = spec.flux.value
        wave = spec.spectral_axis.value
        lo, hi = self.FIT_BAND
        band = (
            (wave >= lo) & (wave <= hi) & np.isfinite(flux) & np.isfinite(bright_flux)
        )
        x, y = flux[band], bright_flux[band]
        if self.FIT_METHOD == "linear":
            a, b = np.linalg.lstsq(np.vstack([x, np.ones_like(x)]).T, y, rcond=None)[0]
        elif self.FIT_METHOD == "scale":
            a, b = float(np.dot(x, y) / np.dot(x, x)), 0.0
        elif self.FIT_METHOD == "ratio":
            a, b = float(np.median(y / x)), 0.0
        else:  # 'median'
            a, b = float(np.median(y) / np.median(x)), 0.0
        return Spectrum(
            spectral_axis=spec.spectral_axis, flux=(a * flux + b) * spec.flux.unit
        )

    def _norm_factor(self, visit):
        """Distance normalization to a common 1 AU geometry so visits are comparable:
        multiply by (Earth-planet AU)^2 (undoes 1/Delta^2) and (Sun-planet AU)^2 (undoes
        the 1/d_sun^2 drop in incident sunlight). Missing distances are skipped."""
        if not self.NORMALIZE:
            return 1.0
        f = 1.0
        de = self.earth_au.get(visit)
        ds = self.sun_au.get(visit)
        if de is not None:
            f *= float(de) ** 2
        if ds is not None:
            f *= float(ds) ** 2
        return f

    def _profile_inpaint(self, img, hot, cen):
        """Replace each hot pixel with an estimate from an empirical cross-dispersion
        profile: one shared normalized shape (median over columns) scaled by a per-column
        amplitude. Every pixel is kept; only flagged ones are overwritten with the model."""
        ny, nx = img.shape
        a, sep, bw = self.cfg["aper"], self.cfg["bkg_sep"], self.cfg["bkg_w"]
        W = a // 2
        d = np.arange(-W, W + 1)
        out = img.astype(float).copy()

        # per-column background from the dark strip
        bg = np.empty(nx)
        for c in range(nx):
            dkm = int(round(cen[c] - sep))
            lo = max(dkm - bw // 2, 0)
            hi = min(dkm + bw // 2 + 1, ny)
            bg[c] = np.median(img[lo:hi, c]) if hi > lo else 0.0

        # shared normalized profile from bright, hot-free columns
        stack = []
        for c in range(nx):
            c0 = int(round(cen[c]))
            rr = c0 + d
            ok = (rr >= 0) & (rr < ny)
            s = np.clip(img[rr[ok], c] - bg[c], 0, None).astype(float)
            s[hot[rr[ok], c]] = np.nan
            tot = np.nansum(s)
            if tot > 0 and np.isfinite(tot):
                row = np.full(d.size, np.nan)
                row[np.where(ok)[0]] = s / tot
                stack.append(row)
        P = np.nanmedian(np.array(stack), axis=0) if stack else np.ones(d.size)
        P = np.clip(np.nan_to_num(P), 0, None)
        P = P / P.sum() if P.sum() > 0 else P

        # per column: amplitude from hot-free pixels, build model, inpaint the hot ones
        for c in range(nx):
            c0 = int(round(cen[c]))
            rr = c0 + d
            ok = (rr >= 0) & (rr < ny)
            rows = rr[ok]
            Pc = P[ok]
            h = hot[rows, c]
            sig = np.clip(img[rows, c] - bg[c], 0, None)
            denom = np.nansum(np.where(h, np.nan, Pc))
            amp = (np.nansum(np.where(h, np.nan, sig)) / denom) if denom > 0 else 0.0
            model = amp * Pc + bg[c]
            col = img[rows, c].astype(float)
            col[h] = model[h]
            out[rows, c] = col
            # dark strip: replace hot pixels with the local dark median (kills down-spikes)
            dkm = int(round(cen[c] - sep))
            dlo = max(dkm - bw // 2, 0)
            dhi = min(dkm + bw // 2 + 1, ny)
            dcol = img[dlo:dhi, c].astype(float)
            dh = hot[dlo:dhi, c]
            if dh.any():
                dcol[dh] = np.median(dcol[~dh]) if (~dh).any() else np.median(dcol)
                out[dlo:dhi, c] = dcol
        return out

    def extract(self, path, diag: bool = True):
        """One frame -> specutils Spectrum + region edges + per-region hot counts."""
        img, exptime = self._load_frame(path)
        nx, nrows = img.shape[1], img.shape[0]
        xcol = np.arange(nx - self.XLO_OFF, nx - self.XHI_OFF)  # 2048 science cols
        hot, medf = self._hot_mask(img)
        img, exptime = self._load_frame(path)
        nx, nrows = img.shape[1], img.shape[0]
        hot, medf = self._hot_mask(img)
        clean = img.astype(float).copy()
        clean[hot] = medf[
            hot
        ]  # estimate every hot pixel (science & dark) from dispersion neighbors

        xcol, sci_lo, sci_hi, dk_lo, dk_hi = self._regions(
            img
        )  # cute_mars2025-style regions

        # --- diagnostic (interactive only): raw vs inpainted + regions ---
        if diag and not self.save:
            import matplotlib.pyplot as _plt

            print(f"  hot fraction = {100 * hot.mean():.1f}%")
            if self.planet == "uranus":
                _ref = median_filter(
                    img, size=(1, 7)
                )  # suppress hot pixels for the faint trace
                _v = np.percentile(_ref, [50, 99.5])
            else:
                _v = np.percentile(img, [20, 99])
            _f, _ax = _plt.subplots(1, 2, figsize=(13, 4))
            for _a, _im, _t in ((_ax[0], img, "raw"), (_ax[1], clean, "inpainted")):
                _a.imshow(_im, origin="lower", aspect="auto", vmin=_v[0], vmax=_v[1])
                _a.plot(xcol, sci_lo, "r-", lw=0.7)
                _a.plot(xcol, sci_hi, "r-", lw=0.7)
                _a.plot(xcol, dk_lo, "y-", lw=0.7)
                _a.plot(xcol, dk_hi, "y-", lw=0.7)
                _a.set_title(_t)
            _plt.show()
        clamp = lambda v: int(np.clip(v, 0, nrows))
        nhot_sci = np.array(
            [
                hot[clamp(sci_lo[i]) : clamp(sci_hi[i]), xcol[i]].sum()
                for i in range(len(xcol))
            ]
        )
        nhot_dk = np.array(
            [
                hot[clamp(dk_lo[i]) : clamp(dk_hi[i]), xcol[i]].sum()
                for i in range(len(xcol))
            ]
        )

        dn = np.empty(len(xcol))
        for i in range(len(xcol)):
            sci = clean[clamp(sci_lo[i]) : clamp(sci_hi[i]), xcol[i]]
            m_dk = clean[clamp(dk_lo[i]) : clamp(dk_hi[i]), xcol[i]].mean()
            dn[i] = (sci.mean() - m_dk) if self.MEAN else (sci.sum() - m_dk * sci.size)
        flux = self._to_flux(dn, exptime)
        spec = Spectrum(
            spectral_axis=self.wv_soln * u.AA,
            flux=flux * u.Unit("1e-9 erg s-1 cm-2 AA-1"),
        )
        return dict(
            spec=spec,
            img=img,
            xcol=xcol,
            nhot_sci=nhot_sci,
            nhot_dk=nhot_dk,
            sci_lo=sci_lo,
            sci_hi=sci_hi,
            dk_lo=dk_lo,
            dk_hi=dk_hi,
        )

    # ------------------ Outputs ------------------
    @staticmethod
    def _stem(path):
        m = re.search(r"frmid[_-]?(\d+)", os.path.basename(path))
        return (
            f"frmid_{m.group(1)}" if m else os.path.splitext(os.path.basename(path))[0]
        )

    def _emit(self, fig, out):
        if self.save:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            fig.savefig(out, dpi=200, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

    def plot_spectrum(self, R, out, title):

        spec_s = gaussian_smooth(
            R["spec"], stddev=6
        )  # matches cute_mars2025's smooth(flux, 15)
        w = spec_s.spectral_axis.value
        fl = spec_s.flux.value
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(w, fl, color="maroon", lw=0.9)
        ax.set_xlabel("Wavelength (\u00c5)")
        ax.set_ylabel(r"Flux (10$^{-9}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$)")
        ax.set_title(title)
        ax.grid(True, ls="--", lw=0.5, alpha=0.4)
        ax.set_xlim(self.wv_range)
        ax.set_xticks(np.arange(2500, 3301, 100))
        self._emit(fig, out)

    def plot_regions(self, R, out, title):
        img = R["img"]
        x = R["xcol"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        if self.planet == "uranus":
            disp = median_filter(
                img, size=(1, 7)
            )  # suppress hot pixels for the faint trace
            vmn, vmx = np.percentile(
                disp, [50, 99.5]
            )  # stretch to background, not the spikes
        else:
            disp = img
            vmn, vmx = np.percentile(img, [20, 99])  # original stretch
        ax.imshow(
            disp, origin="lower", aspect="auto", vmin=vmn, vmax=vmx, cmap="viridis"
        )
        ax.plot(x, R["sci_lo"], "r-", lw=1)
        ax.plot(x, R["sci_hi"], "r-", lw=1, label="science")
        ax.plot(x, R["dk_lo"], "y-", lw=1)
        ax.plot(x, R["dk_hi"], "y-", lw=1, label="dark")
        ax.legend(loc="upper right")
        ax.set_title(title)
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        self._emit(fig, out)

    def save_csv(self, R, out):
        if not self.save:
            return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        w = R["spec"].spectral_axis.value
        fl = R["spec"].flux.value
        lo, hi = self.wv_range
        b = (w >= lo) & (w <= hi) & np.isfinite(fl)
        _trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        integ = float(_trap(fl[b], w[b])) if b.sum() > 1 else float("nan")
        with open(out, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["wave", "flux", "n_hotsci", "n_hotdk"])
            for row in zip(w, fl, R["nhot_sci"], R["nhot_dk"]):
                wr.writerow(
                    [f"{row[0]:.6e}", f"{row[1]:.6e}", int(row[2]), int(row[3])]
                )
            # integrated flux over wv_range, as a trailing comment so the
            # genfromtxt(names=True) readers in diagnostic.py still parse cleanly
            f.write(f"# integrated_flux_{int(lo)}_{int(hi)}A = {integ:.6e}\n")
        return out

    def _grid_gif(self, visit_specs, fps=2):
        """Animated grid, one panel per visit, stepping through each visit's (fitted)
        frames. Mars -> 4-wide grid; Uranus -> 2 side by side; Jupiter skipped."""
        if self.planet == "jupiter":
            return
        visits = [v for v in sorted(visit_specs) if visit_specs[v]]
        if not visits:
            return
        ncols = 2 if self.planet == "uranus" else 4
        n_panels = len(visits)
        nrows = int(np.ceil(n_panels / ncols))
        n_anim = max(len(visit_specs[v]) for v in visits)
        cmap = plt.colormaps.get_cmap("tab10")
        colors = {v: cmap(i % 10) for i, v in enumerate(visits)}
        wave = self.wv_soln
        band = (wave >= self.wv_range[0]) & (wave <= self.wv_range[1])
        ymax = max(
            np.nanmax(gaussian_filter1d(fl, 6)[band])
            for v in visits
            for _, fl in visit_specs[v]
        )
        ylim = (0.0, 1.15 * ymax)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4 * ncols, 3 * nrows),
            squeeze=False,
            constrained_layout=True,
        )
        axf = axes.ravel()
        for ax in axf[n_panels:]:
            ax.axis("off")
        title: str = (
            f"{self.planet.capitalize()} NUV Spectra with CUTE ({self.wv_range[0]}-{self.wv_range[1]} "
            + r"$\mathrm{\AA}$)"
        )
        fig.suptitle(title, fontsize=16)

        def draw(i):
            for ax, v in zip(axf, visits):
                ax.clear()
                frames = visit_specs[v]
                frmid, fl = frames[
                    min(i, len(frames) - 1)
                ]  # hold last for shorter visits
                ax.plot(wave, gaussian_filter1d(fl, 6), color=colors[v], lw=1.5)
                ax.set_xlim(self.wv_range)
                ax.set_ylim(ylim)
                ax.set_xticks(np.arange(2500, 3301, 100))
                ax.set_xlabel("Wavelength (\u00c5)", fontsize=9)
                ax.set_ylabel(
                    r"Flux (10$^{-9}$ erg s$^{-1}$ cm$^{-2}$ \u00c5$^{-1}$)", fontsize=8
                )
                ax.set_title(f"{v} frmid {frmid}", fontsize=9)
                ax.tick_params()
                ax.grid(True, ls="--", lw=0.4, alpha=0.5)

        anim = FuncAnimation(fig, draw, frames=n_anim, interval=1000 / fps)
        os.makedirs(self.output_dir, exist_ok=True)
        out = os.path.join(self.output_dir, f"grid_spectra{self._fit_tag()}.gif")
        anim.save(out, writer=PillowWriter(fps=fps))
        plt.close(fig)
        print(f"Saved {out}")

    # =============================================================================

    def run_spectra(self):
        """For every frame of every visit: 1-D spectrum PNG, trace-region PNG, CSV.
        Two CSVs are written per frame when FIT is on:
            frmid_<id>.csv              pre-fit  (extracted + distance normalization,
                                        NOT scaled to the brightest frame)
            frmid_<id>_FIT-<method>.csv fitted   (pre-fit, then scaled to brightest)
        so diagnostic.py can read both. With FIT off there is no fit, so only the
        bare frmid_<id>.csv is written (it already holds the un-fitted data).
        When SAVE, also write the per-visit grid animation at the end."""
        from tqdm import tqdm

        visits = self._visits()
        total = sum(len(self._frame_paths(v)) for v in visits)
        visit_specs = {}
        bar = tqdm(
            total=total, desc=f"{self.planet.capitalize()} spectra", unit="frame"
        )
        for visit in visits:
            vdir = os.path.join(self.output_dir, visit)
            bflux = self._brightest_flux(visit) if self.FIT else None
            visit_specs[visit] = []
            for p in self._frame_paths(visit):
                R = self.extract(p)
                stem = self._stem(p)  # plain stem -> plot title
                fstem = stem + self._fit_tag()  # tagged stem -> filenames
                nf = self._norm_factor(visit)

                # --- pre-fit CSV: extracted (+ distance normalization), NO fit ---
                # written to the bare frmid_<id>.csv for the pre-fit diagnostics.
                # Skipped when FIT is off, since the tagged CSV below (fstem == stem)
                # then already IS the un-fitted data -- no duplicate file.
                if self.FIT:
                    pre_spec = R["spec"]
                    if nf != 1.0:
                        pre_spec = Spectrum(
                            spectral_axis=pre_spec.spectral_axis,
                            flux=pre_spec.flux * nf,
                        )
                    R_pre = dict(R)
                    R_pre["spec"] = pre_spec
                    self.save_csv(R_pre, os.path.join(vdir, f"{stem}.csv"))

                # --- fitted (+ normalized) spectrum: PNGs + tagged CSV ---
                if bflux is not None:
                    R["spec"] = self._apply_fit(R["spec"], bflux)
                if nf != 1.0:
                    R["spec"] = Spectrum(
                        spectral_axis=R["spec"].spectral_axis, flux=R["spec"].flux * nf
                    )
                ttl = f"{self.planet.capitalize()} - {visit} {stem}"
                self.plot_spectrum(R, os.path.join(vdir, f"{fstem}_spectrum.png"), ttl)
                self.plot_regions(R, os.path.join(vdir, f"{fstem}_regions.png"), ttl)
                self.save_csv(R, os.path.join(vdir, f"{fstem}.csv"))
                m = re.search(r"(\d+)", stem)
                visit_specs[visit].append(
                    (m.group(1) if m else stem, R["spec"].flux.value)
                )
                tqdm.write(
                    f"  {visit} {stem}: sci_hot={R['nhot_sci'].sum()} dk_hot={R['nhot_dk'].sum()}"
                )
                bar.update(1)
        bar.close()
        if self.save:
            self._grid_gif(visit_specs)
