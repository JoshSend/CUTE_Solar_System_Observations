"""
Albedo (reflectance / I-over-F) logic for main.py, applicable to ALL
planets in the CUTE solar-system observation campaign.

It reads what the rest of the pipeline already wrote to disk -- it does NOT
re-extract from FITS:

  csv_dir : the per-frame 1-D flux CSVs written by subtraction.py, laid out as
            <csv_dir>/<Visit>/frmid_<id>[_FIT-<method>].csv
            columns: wave(A), flux(1e-9 erg/s/cm^2/A), n_hotsci, n_hotdk
            For each visit the BRIGHTEST frame (from the `brightest` dict) is used.
  sol_dir : the solar spectra written by utils/sun_rotation.py, as
            <sol_dir>/<visit>_solar_spectrum.csv
            columns: wavelength_nm, irradiance_at_<planet>, irradiance_1au, unc

For each visit it forms the reflected-light ratio
    p*Phi(a) = F_CUTE / F_solar_predicted,
divides out the Lambert phase function (and, if slit offsets are supplied, the
slit-filling fraction) to recover the albedo p, fits a smooth albedo
curve, and writes a fitted-albedo CSV + PNG per visit plus a grid PNG.

IMPORTANT -- two settings must mirror how subtraction.py produced the CSVs:
  * subtraction.MEAN must be False (aperture SUM, the cute_mars2025 flux-density
    scale). With MEAN=True the flux is a per-pixel average and p comes out too
    small by the aperture row count.
  * FLUX_IS_NORMALIZED below must equal subtraction.NORMALIZE. subtraction's
    distance normalization multiplies each frame by Delta^2 * d_sun^2 (common 1
    AU geometry); the solar prediction here is built in whichever frame matches,
    so the distance terms cancel exactly either way.

@author: joshua.sendgikoski@lasp.colorado.edu
"""

import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.animation import FuncAnimation, PillowWriter
from numpy.polynomial import legendre as _Leg
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter

# ----------------------------- constants -----------------------------
AU_KM = 1.495978707e8
ARCSEC = 206264.806
W_TO_CGS = 100.0  # 1 W/m^2/nm = 100 erg/s/cm^2/A
CUTE_UNIT = 1e-9  # CUTE flux stored in units of 1e-9 erg/s/cm^2/A

_trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# equatorial radii (km) -> apparent disk size and the 1/Delta^2 dilution
R_BODY_KM = {"mars": 3389.5, "uranus": 25362.0, "jupiter": 69911.0}
R_BODY_AU = {p: r / AU_KM for p, r in R_BODY_KM.items()}  # mars -> 2.266e-5

# CUTE slit outline in the slit frame (arcsec): px = across-slit, py = along-slit
SLIT_PX = [
    -60.0,
    60.0,
    60.0,
    30.0,
    30.0,
    15.0,
    15.0,
    -15.0,
    -15.0,
    -30.0,
    -30.0,
    -60.0,
    -60.0,
]
SLIT_PY = [
    -591.807,
    -591.807,
    -351.805,
    -351.805,
    351.805,
    351.805,
    680.817,
    680.817,
    351.805,
    351.805,
    -351.805,
    -351.805,
    -591.807,
]


# ----------------------- shared signal helpers -----------------------
def smooth(y, box_pts):
    box = np.ones(box_pts) / box_pts
    return np.convolve(y, box, mode="same")


def _gsmooth(y, fwhm_pix):
    """Gaussian-smooth y by a kernel of the given FWHM in pixels."""
    sigma = max(fwhm_pix / 2.3548, 1e-6)
    half = int(np.ceil(4 * sigma))
    x = np.arange(-half, half + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.convolve(y, k, mode="same")


def _degrade_to_R(wave, flux, R_from, R_to):
    """Convolve from resolving power R_from down to R_to (constant R = constant
    width in ln-lambda). Returns flux unchanged if R_to >= R_from."""
    flux = np.asarray(flux, float)
    if R_to >= R_from:
        return flux.copy()
    lnw = np.log(wave)
    lnu = np.linspace(lnw[0], lnw[-1], len(wave))
    dln = lnu[1] - lnu[0]
    fu = np.interp(lnu, lnw, flux)
    fwhm_lnw = np.sqrt((1.0 / R_to) ** 2 - (1.0 / R_from) ** 2)
    fs = _gsmooth(fu, fwhm_lnw / dln)
    return np.interp(lnw, lnu, fs)


def _xcorr_shift(wave, a, b, max_lag_pix=40, cont_fwhm_pix=120.0):
    """Wavelength shift (Angstrom) that best aligns template `b` to spectrum `a`,
    from a high-passed integer-lag cross-correlation with parabolic refinement.
    Apply as:  b_aligned = np.interp(wave - shift, wave, b)"""
    hp = lambda y: np.nan_to_num(y - _gsmooth(y, cont_fwhm_pix))
    A, B = hp(a), hp(b)
    lags = np.arange(-max_lag_pix, max_lag_pix + 1)
    cc = np.array([np.sum(A * np.roll(B, k)) for k in lags], float)
    i = int(np.argmax(cc))
    dpix = float(lags[i])
    if 0 < i < len(cc) - 1:
        y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            dpix = lags[i] + 0.5 * (y0 - y2) / den
    return dpix * float(np.median(np.diff(wave)))


def _lambert_phase(alpha_deg):
    """Integral phase function of a Lambert sphere, normalized to 1 at alpha=0:
    Phi(a) = [sin a + (pi - a) cos a] / pi."""
    a = np.radians(float(alpha_deg))
    return (np.sin(a) + (np.pi - a) * np.cos(a)) / np.pi


# --------------------------- disk / slit ------------------------------
def body_radius_arcsec(planet, earth_au):
    """Apparent radius (arcsec) of `planet` at Earth distance Delta (AU)."""
    return R_BODY_KM[planet] / (float(earth_au) * AU_KM) * ARCSEC


def slit_fill_fraction(planet, across_arcsec, along_arcsec, earth_au, n=40000, seed=0):
    """Geometric fraction of the planet's disk that falls inside the CUTE slit.
    Uniform-brightness full disk centred at (across, along) in the slit frame;
    phase illumination is handled separately by the Lambert phase function."""
    from matplotlib.path import Path as _Path

    rho = body_radius_arcsec(planet, earth_au)
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    r = rho * np.sqrt(rng.uniform(0, 1, n))
    pts = np.column_stack([across_arcsec + r * np.cos(t), along_arcsec + r * np.sin(t)])
    poly = _Path(np.column_stack([SLIT_PX, SLIT_PY]))
    return float(poly.contains_points(pts).mean())


# --------------------------- albedo fits ------------------------------
def continuum_bins(
    wave, refl, solar, bin_A=100.0, env_win_A=25.0, clean_frac=0.85, min_pts=5
):
    """Continuum albedo: bin `refl` only where the SOLAR spectrum is near its local
    continuum (line-free). Returns (bin_center, albedo_median, albedo_err)."""
    refl = np.asarray(refl, float)
    solar = np.asarray(solar, float)
    dl = float(np.median(np.diff(wave)))
    win = max(int(round(env_win_A / dl)), 3)
    envelope = gaussian_filter1d(maximum_filter1d(solar, win), win / 2.0)
    clean = np.isfinite(refl) & np.isfinite(solar) & (solar >= clean_frac * envelope)
    edges = np.arange(wave[0], wave[-1] + bin_A, bin_A)
    wb, pb, eb = [], [], []
    for i in range(len(edges) - 1):
        sel = clean & (wave >= edges[i]) & (wave < edges[i + 1])
        k = int(sel.sum())
        if k >= min_pts:
            v = refl[sel]
            wb.append(0.5 * (edges[i] + edges[i + 1]))
            pb.append(float(np.median(v)))
            eb.append(float(np.std(v) / np.sqrt(k)))
    return np.array(wb), np.array(pb), np.array(eb)


def mlr_albedo(
    wave,
    cute,
    solar,
    phase=1.0,
    f_slit=1.0,
    sigma=None,
    albedo_scale_A=80.0,
    spline_k=3,
    n_poly=12,
    include_shift=True,
    include_lsf=True,
    include_mgii=True,
    mgii_A=2800.0,
    mgii_fwhm_A=12.0,
    ridge=0.0,
    n_grid=300,
    band=None,
):
    """Albedo by multi-linear regression. Albedo basis = cubic B-splines
    with knot spacing albedo_scale_A (the finest albedo structure representable);
    solar lines stay in the nuisance terms. albedo_scale_A=None -> Legendre(n_poly).
    Returns (wgrid, p_grid, p_err, coef, model_on_wave, info)."""
    wave = np.asarray(wave, float)
    cute = np.asarray(cute, float)
    solar = np.asarray(solar, float)
    if band is None:
        band = (float(np.nanmin(wave)), float(np.nanmax(wave)))
    lo, hi = band
    D = float(phase) * float(f_slit) * solar
    m = (wave >= lo) & (wave <= hi) & np.isfinite(cute) & np.isfinite(D) & (D > 0)
    w_, y, Dm = wave[m], cute[m], D[m]

    if albedo_scale_A is not None and albedo_scale_A > 0:
        from scipy.interpolate import BSpline

        nseg = max(int(round((hi - lo) / albedo_scale_A)), 1)
        t_int = np.linspace(lo, hi, nseg + 1)[1:-1]
        knots = np.r_[[lo] * (spline_k + 1), t_int, [hi] * (spline_k + 1)]
        basis = lambda ww: BSpline.design_matrix(
            np.clip(ww, lo, hi), knots, spline_k
        ).toarray()
    else:
        basis = lambda ww: _Leg.legvander(
            2.0 * (np.clip(ww, lo, hi) - lo) / (hi - lo) - 1.0, n_poly
        )
    B = basis(w_)
    nsci = B.shape[1]

    cols = [B * Dm[:, None]]
    if include_shift:
        cols.append(np.gradient(Dm, w_)[:, None])
    if include_lsf:
        cols.append(np.gradient(np.gradient(Dm, w_), w_)[:, None])
    if include_mgii:
        sig = mgii_fwhm_A / 2.3548
        cols.append((np.exp(-0.5 * ((w_ - mgii_A) / sig) ** 2) * Dm)[:, None])
    X = np.hstack(cols)

    if sigma is None:
        s0 = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-30
        wt = np.full_like(y, 1.0 / s0**2)
    else:
        s = np.asarray(sigma, float)[m]
        s = np.where(np.isfinite(s) & (s > 0), s, np.inf)
        wt = 1.0 / s**2
    sw = np.sqrt(wt)
    Xw, yw = X * sw[:, None], y * sw

    if ridge > 0:
        A = Xw.T @ Xw + ridge * np.eye(X.shape[1])
        coef = np.linalg.solve(A, Xw.T @ yw)
        XtXinv = np.linalg.inv(A)
    else:
        coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        XtXinv = np.linalg.inv(Xw.T @ Xw)

    resid = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    chi2_red = float(np.sum(wt * resid**2) / dof)
    cov = XtXinv * chi2_red

    a = coef[:nsci]
    Caa = cov[:nsci, :nsci]
    wg = np.linspace(lo, hi, n_grid)
    Bg = basis(wg)
    pg = Bg @ a
    perr = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", Bg, Caa, Bg), 0, None))

    model = np.full(wave.shape, np.nan)
    model[m] = X @ coef
    info = dict(
        chi2_red=chi2_red,
        n_used=int(m.sum()),
        n_param=X.shape[1],
        n_basis=nsci,
        p_on_wave=np.interp(wave, wg, pg),
    )
    return wg, pg, perr, coef, model, info


def logsmooth_albedo(
    wave,
    cute,
    solar,
    phase=1.0,
    f_slit=1.0,
    R_alb=120.0,
    med_A=7.0,
    n_grid=300,
    band=None,
):
    """Albedo by LOG-SPACE constant-resolving-power smoothing. In ln-flux
    the multiplicative solar residual is additive, so a constant-R Gaussian low-pass
    separates the smooth albedo from the sharp solar lines; a median prefilter
    (~med_A) rejects the solar-line spikes first. Returns (wgrid, p_grid, p_err, info)."""
    wave = np.asarray(wave, float)
    cute = np.asarray(cute, float)
    solar = np.asarray(solar, float)
    if band is None:
        band = (float(np.nanmin(wave)), float(np.nanmax(wave)))
    lo, hi = band
    D = float(phase) * float(f_slit) * solar
    m = (
        (wave >= lo)
        & (wave <= hi)
        & np.isfinite(cute)
        & (cute > 0)
        & np.isfinite(D)
        & (D > 0)
    )
    w_ = wave[m]
    R = cute[m] / D[m]
    o = np.argsort(w_)
    w_, R = w_[o], R[o]
    lnw = np.log(w_)
    lnu = np.linspace(lnw[0], lnw[-1], len(w_))
    dln = lnu[1] - lnu[0]
    L = np.log(np.clip(np.interp(lnu, lnw, R), 1e-12, None))
    med = max(int(round((med_A / np.exp(np.median(lnu))) / dln)), 3)
    Lm = median_filter(L, med, mode="nearest")
    sig = (1.0 / R_alb) / 2.3548 / dln
    Llp = gaussian_filter1d(Lm, sig, mode="nearest")
    hp = Lm - Llp
    loc = np.sqrt(np.clip(gaussian_filter1d(hp**2, sig, mode="nearest"), 0, None))
    neff = max(sig * np.sqrt(4 * np.pi), 1.0)
    Lerr = loc / np.sqrt(neff)
    wg = np.linspace(lo, hi, n_grid)
    lng = np.log(wg)
    pg = np.exp(np.interp(lng, lnu, Llp))
    perr = pg * np.interp(lng, lnu, Lerr)
    return wg, pg, perr, dict(n_used=int(m.sum()), R_alb=R_alb)


# ============================== class =================================
class Albedo:
    # ---- must mirror how subtraction.py made the CSVs ----
    FLUX_IS_NORMALIZED = True  # == subtraction.NORMALIZE (flux pre-scaled to 1 AU)

    # ---- analysis knobs (cute_mars2025 defaults) ----
    # XLIM = self.wv_range  # CUTE NUV bandpass (Angstrom)
    METHOD = "logsmooth"  # 'logsmooth' | 'mlr'
    R_ALB = 180.0  # logsmooth albedo resolving power
    MED_A = 7.0  # logsmooth median prefilter width (A)
    ALBEDO_SCALE_A = 80.0  # mlr B-spline knot spacing (A)
    MGII_A = 2800.0
    MATCH_RES = True  # degrade the TSIS-HSRS solar down to CUTE's R (CUTE untouched)
    R_CUTE = 750.0  # CUTE resolving power -- the TARGET; CUTE flux is NOT degraded
    R_HSRS = 2800.0  # TSIS-HSRS solar resolving power (degraded down to R_CUTE)
    ALIGN = True  # cross-correlate solar onto CUTE wavelengths
    MAX_LAG_PIX = 40
    SOLAR_WAVE_UNIT = "nm"  # solar-file wavelength unit (sun_rotation -> nm)
    APPLY_PHASE = True  # divide out the Lambert phase function
    APPLY_SLIT = True  # divide out slit-fill fraction (needs slit_offsets)
    YMAX = 0  # albedo plot y-limit (0 -> autoscale)

    # grid columns per planet (matches the subtraction.py grid layout)
    GRID_NCOLS = {"mars": 4, "uranus": 2, "jupiter": 2}

    def __init__(
        self,
        planet: str,
        output_dir: str,
        obs_dir: str,
        csv_dir: str,
        sol_dir: str,
        wv_range: tuple[int, int],
        save: bool = False,
        brightest=None,
        skip=None,
        earth_au=None,
        sun_au=None,
        phase_angle=None,
        slit_offsets=None,
    ):
        self.save = save
        self.planet = planet.lower()  # selected planet
        self.wv_range = wv_range  # wavelength range
        self.output_dir = str(output_dir)  # output directory for CSV and images
        self.obs_dir = str(obs_dir)  # observation directory
        self.csv_dir = str(csv_dir)  # subtraction.py flux CSV root
        self.sol_dir = str(sol_dir)  # sun_rotation.py solar spectra

        # ---- per-planet data passed in from main.py ----
        self.brightest = brightest or {}
        self.skip = skip or set()
        self.earth_au = earth_au or {}
        self.sun_au = sun_au or {}
        self.phase_angle = phase_angle or {}
        # optional {visit: (across_arcsec, along_arcsec)} for the slit-fill fraction;
        # absent -> f_slit = 1 (disk assumed fully inside the slit)
        self.slit_offsets = slit_offsets or {}

    # --------------------------- file lookup ---------------------------
    def _all_csvs(self, root):
        return sorted(
            set(
                glob.glob(os.path.join(root, "*.csv"))
                + glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
            )
        )

    @staticmethod
    def _visit_match(path, visit):
        """True if `path` (dir or file) belongs to `visit`, case-insensitively, and
        tolerant of 'Visit3' vs 'visit3' and frmid-only basenames."""
        pl = path.lower()
        vl = visit.lower()
        if vl in pl:
            return True
        m = re.search(r"(\d+)", visit)
        return bool(m and re.search(rf"visit[_\-]?{m.group(1)}\b", pl))

    def _find_csv(self, visit):
        """The brightest frame's flux CSV for `visit` (cols: wave, flux, ...).
        subtraction.py writes <csv_dir>/<Visit>/frmid_<id>[_FIT-...].csv, so the
        visit lives in the path and the frame id in the basename."""
        cands = [p for p in self._all_csvs(self.csv_dir) if self._visit_match(p, visit)]
        if not cands:
            raise FileNotFoundError(
                f"no flux CSV for {visit} under {self.csv_dir} "
                f"(run subtraction.py first)"
            )
        # prefer the FITTED CSVs when subtraction wrote both pre-fit and fitted,
        # so every albedo product (brightest PNG/CSV, grid, GIF) uses the same flux.
        fit = [p for p in cands if "fit" in os.path.basename(p).lower()]
        cands = fit or cands
        fid = self.brightest.get(visit)
        if fid is not None:
            hit = [
                p
                for p in cands
                if re.search(
                    rf"frmid[_\-]?0*{int(fid)}(?!\d)", os.path.basename(p).lower()
                )
            ]
            if hit:
                return hit[0]
            print(
                f"  {visit}: brightest frmid {fid} not found among {len(cands)} "
                f"CSV(s); using {os.path.basename(cands[0])}"
            )
        return cands[0]

    def _find_solar(self, visit):
        """The sun_rotation.py solar spectrum for `visit` (one file per visit)."""
        cands = [
            p
            for p in self._all_csvs(self.sol_dir)
            if self._visit_match(p, visit)
            and "phasing_summary" not in os.path.basename(p).lower()
        ]
        if not cands:
            raise FileNotFoundError(
                f"no solar spectrum for {visit} under {self.sol_dir} "
                f"(run utils/sun_rotation.py for {self.planet} first)"
            )
        # prefer a basename that actually says 'solar'
        solar = [p for p in cands if "solar" in os.path.basename(p).lower()]
        return (solar or cands)[0]

    def _f_slit(self, visit):
        """Slit-fill fraction for this visit (1.0 unless slit offsets were given)."""
        if not (self.APPLY_SLIT and visit in self.slit_offsets):
            return 1.0
        ea = self.earth_au.get(visit)
        if ea is None:
            return 1.0
        across, along = self.slit_offsets[visit]
        return slit_fill_fraction(self.planet, across, along, ea)

    # ------------------------- reflectance/albedo -----------------------
    def _cute_and_solar(self, cute_csv, solar_file, earth_au):
        """Read the CUTE flux CSV and build the predicted reflected solar flux on
        the CUTE grid, in the SAME distance frame and units as the CUTE flux:
        degraded from the TSIS-HSRS resolving power down to CUTE's, distance-matched,
        and cross-correlation aligned. Shared by reflectance_curve and band_scalars
        so both see an identical solar prediction.

          FLUX_IS_NORMALIZED (subtraction normalized to 1 AU): use the 1-AU solar
            column and dilute only by R_body^2 (Earth, Sun both at 1 AU).
          else (raw observed flux): use the at-planet solar column and dilute by
            (R_body / Delta)^2.

        Returns (cw, cf, solar_on_cw, shift_A); cf and solar_on_cw are both in
        CUTE units (1e-9 erg/s/cm^2/A)."""
        R_body_au = R_BODY_AU[self.planet]

        # --- CUTE flux CSV (1e-9 erg/s/cm^2/A), native resolution ---
        d = np.genfromtxt(cute_csv, delimiter=",", names=True)
        nmn = d.dtype.names
        cw = np.asarray(d["wave"] if "wave" in nmn else d[nmn[0]], float)
        cf = np.asarray(d["flux"] if "flux" in nmn else d[nmn[1]], float)

        # --- solar spectrum (nm, at_planet, 1au, unc) ---
        s = np.atleast_2d(np.genfromtxt(solar_file, delimiter=",", comments="#"))
        sw = s[:, 0].astype(float)
        has_1au = s.shape[1] > 2
        if self.FLUX_IS_NORMALIZED:
            solar_term = (s[:, 2] if has_1au else s[:, 1]).astype(float)  # at 1 AU
            dilution = R_body_au**2  # Delta = 1 AU
        else:
            solar_term = s[:, 1].astype(float)  # at the planet
            dilution = (R_body_au / float(earth_au)) ** 2
        if str(self.SOLAR_WAVE_UNIT).lower().startswith("nm"):
            sw = sw * 10.0  # nm -> Angstrom
        o = np.argsort(sw)
        sw, solar_term = sw[o], solar_term[o]

        # predicted reflected flux IF p*Phi = 1
        solar_pred = solar_term * dilution * W_TO_CGS / CUTE_UNIT

        # CUTE flux is used at its NATIVE resolution -- never degraded. Only the
        # higher-resolution TSIS-HSRS solar is brought down to CUTE's resolving
        # power (R_HSRS -> R_CUTE) so the solar lines cancel cleanly in the ratio.
        solar_r = (
            _degrade_to_R(sw, solar_pred, self.R_HSRS, self.R_CUTE)
            if self.MATCH_RES
            else solar_pred
        )
        solar_on_cw = np.interp(cw, sw, solar_r)

        sh = 0.0
        if self.ALIGN:
            sh = _xcorr_shift(cw, cf, solar_on_cw, self.MAX_LAG_PIX)
            solar_on_cw = np.interp(cw - sh, cw, solar_on_cw)
        return cw, cf, solar_on_cw, sh

    def reflectance_curve(
        self, cute_csv, solar_file, earth_au, phase_angle=None, f_slit=None
    ):
        """
        Returns (cw, refl, shift_A, fit_wave, fit_albedo, fit_err).
        `refl` is the full F_CUTE/F_pred ratio on the CUTE grid (phase- and
        slit-corrected to albedo p); fit_* is the smooth albedo curve
        with 1-sigma errors on an n_grid grid.
        """
        cw, cf, solar_on_cw, sh = self._cute_and_solar(cute_csv, solar_file, earth_au)
        cute_m = cf

        with np.errstate(divide="ignore", invalid="ignore"):
            refl = cute_m / solar_on_cw
        phase_f = (
            _lambert_phase(phase_angle)
            if (self.APPLY_PHASE and phase_angle is not None)
            else 1.0
        )
        fsl = f_slit if (f_slit is not None and f_slit > 0) else 1.0
        refl = refl / phase_f / fsl  # -> albedo p

        if self.METHOD == "logsmooth":
            wfit, pfit, efit, _info = logsmooth_albedo(
                cw,
                cute_m,
                solar_on_cw,
                phase=phase_f,
                f_slit=fsl,
                band=self.wv_range,
                R_alb=self.R_ALB,
                med_A=self.MED_A,
            )
        else:
            wfit, pfit, efit, _c, _mdl, _info = mlr_albedo(
                cw,
                cute_m,
                solar_on_cw,
                phase=phase_f,
                f_slit=fsl,
                band=self.wv_range,
                albedo_scale_A=self.ALBEDO_SCALE_A,
                mgii_A=self.MGII_A,
            )
        return cw, refl, sh, wfit, pfit, efit

    def _curve_for(self, visit):
        cc = self._find_csv(visit)
        sf = self._find_solar(visit)
        ea = self.earth_au.get(visit)
        if ea is None and not self.FLUX_IS_NORMALIZED:
            raise KeyError(f"no earth_au for {visit} (fill EARTH_AU in main.py)")
        return self.reflectance_curve(
            cc,
            sf,
            ea if ea is not None else 1.0,
            phase_angle=self.phase_angle.get(visit),
            f_slit=self._f_slit(visit),
        )

    # -------------------- per-visit scalar band metrics -----------------
    def band_scalars(self, visit):
        """Single-number summaries for a visit, used by the diagnostic summary plot
        and written into the per-visit albedo CSV header:

          integrated_cute_flux  : integral of F_CUTE over wv_range (CUTE units)
          integrated_solar_flux : integral of the predicted reflected solar flux
                                  over wv_range, in the SAME frame/units as CUTE
                                  (so integrated_cute / integrated_solar ~ albedo)
          band_avg_albedo       : mean of the fitted albedo across wv_range
          albedo_std            : spread (1 sigma) of the fitted albedo across the band
          albedo_var            : albedo_std**2
        """
        cc = self._find_csv(visit)
        sf = self._find_solar(visit)
        ea = self.earth_au.get(visit)
        if ea is None and not self.FLUX_IS_NORMALIZED:
            raise KeyError(f"no earth_au for {visit} (fill EARTH_AU in main.py)")
        ea = ea if ea is not None else 1.0
        cw, cf, solar_on_cw, _sh = self._cute_and_solar(cc, sf, ea)
        lo, hi = self.wv_range
        bc = (cw >= lo) & (cw <= hi) & np.isfinite(cf)
        cute_int = float(_trap(cf[bc], cw[bc])) if bc.sum() > 1 else float("nan")
        bs = (cw >= lo) & (cw <= hi) & np.isfinite(solar_on_cw)
        solar_int = (
            float(_trap(solar_on_cw[bs], cw[bs])) if bs.sum() > 1 else float("nan")
        )
        _cw, _refl, _sh2, wfit, pfit, _efit = self.reflectance_curve(
            cc,
            sf,
            ea,
            phase_angle=self.phase_angle.get(visit),
            f_slit=self._f_slit(visit),
        )
        mb = (wfit >= lo) & (wfit <= hi) & np.isfinite(pfit)
        amean = float(np.nanmean(pfit[mb])) if mb.any() else float("nan")
        astd = float(np.nanstd(pfit[mb])) if mb.any() else float("nan")
        return dict(
            integrated_cute_flux=cute_int,
            integrated_solar_flux=solar_int,
            band_avg_albedo=amean,
            albedo_std=astd,
            albedo_var=astd**2,
        )

    # ------------------------------ plots -------------------------------
    def _draw(self, ax, visit, cw, refl, sh, wfit, pfit, efit, color):
        ax.plot(cw, refl, color=color, lw=0.8, alpha=0.30)  # raw ratio
        ax.fill_between(
            wfit,
            np.clip(pfit - efit, 0, None),
            pfit + efit,
            color=color,
            alpha=0.20,
            lw=0,
        )
        ax.plot(wfit, pfit, color=color, lw=1.6)  # fitted albedo
        pa = self.phase_angle.get(visit)
        ttl = visit if pa is None else f"{visit}  (a={pa:.1f} deg, shift {sh:+.1f} A)"
        ax.set_title(ttl, fontsize=9)
        ax.set_xlim(self.wv_range)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
        ax.grid(True, ls="--", lw=0.5, alpha=0.5)
        if self.YMAX and self.YMAX > 0:
            ax.set_ylim(0, self.YMAX)
        else:
            ax.set_ylim(bottom=0)

    def plot_albedo(self, visit, cw, refl, sh, wfit, pfit, efit):
        fig, ax = plt.subplots(figsize=(9, 5))
        self._draw(ax, visit, cw, refl, sh, wfit, pfit, efit, color="#2a78d6")
        ax.set_xlabel(r"Wavelength ($\AA$)")
        ax.set_ylabel("Albedo  $p$")
        fig.suptitle(f"{self.planet.capitalize()} NUV albedo - {visit}", fontsize=13)
        fig.tight_layout()
        if self.save:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, f"{visit}_albedo.png")
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"Saved {path}")
            plt.close(fig)
        else:
            plt.show()
        return fig, ax

    def plot_grid(self, results):
        """results: {visit: (cw, refl, sh, wfit, pfit, efit)}."""
        if not results:
            return None
        items = list(results.items())
        n = len(items)
        ncols = min(self.GRID_NCOLS.get(self.planet, 4), n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4 * ncols, 3 * nrows),
            squeeze=False,
            sharex=True,
            constrained_layout=True,
        )
        axf = axes.ravel()
        for ax in axf[n:]:
            ax.axis("off")
        cmap = plt.colormaps.get_cmap("tab10")
        for i, (ax, (visit, cur)) in enumerate(zip(axf, items)):
            self._draw(ax, visit, *cur, color=cmap(i % 10))
        for i, ax in enumerate(axf[:n]):
            if i + ncols >= n:
                ax.set_xlabel(r"Wavelength ($\AA$)", fontsize=9)
        for r in range(nrows):
            axes[r, 0].set_ylabel("Albedo", fontsize=9)
        fig.suptitle(
            f"{self.planet.capitalize()} NUV albedo (brightest frames)", fontsize=15
        )
        if self.save:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, "albedo_grid.png")
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"Saved {path}")
            plt.close(fig)
        else:
            plt.show()
        return fig, axes

    def save_csv(self, visit, sh, wfit, pfit, efit):
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, f"{visit}_albedo.csv")
        pa = self.phase_angle.get(visit)

        # per-visit scalar metrics, written into the header so diagnostic.py can
        # read them back instead of recomputing (band-avg albedo, variance, and the
        # integrated CUTE + solar fluxes for the albedo-vs-solar summary plot).
        try:
            ms = self.band_scalars(visit)
        except Exception as e:
            print(f"  {visit}: integrated-flux metrics not computed ({e})")
            lo, hi = self.wv_range
            mb = (wfit >= lo) & (wfit <= hi) & np.isfinite(pfit)
            amean = float(np.nanmean(pfit[mb])) if mb.any() else float("nan")
            astd = float(np.nanstd(pfit[mb])) if mb.any() else float("nan")
            ms = dict(
                integrated_cute_flux=float("nan"),
                integrated_solar_flux=float("nan"),
                band_avg_albedo=amean,
                albedo_std=astd,
                albedo_var=astd**2,
            )
        metrics_line = (
            "metrics: "
            f"band_avg_albedo={ms['band_avg_albedo']:.6e}; "
            f"albedo_std={ms['albedo_std']:.6e}; "
            f"albedo_var={ms['albedo_var']:.6e}; "
            f"integrated_cute_flux={ms['integrated_cute_flux']:.6e}; "
            f"integrated_solar_flux={ms['integrated_solar_flux']:.6e}"
        )
        np.savetxt(
            path,
            np.column_stack([wfit, pfit, efit]),
            delimiter=",",
            header=(
                f"{self.planet} {visit} albedo; method={self.METHOD}; "
                f"phase_angle={pa}; solar shift {sh:+.2f} A; "
                f"normalized_input={self.FLUX_IS_NORMALIZED}; "
                f"band {self.wv_range[0]}-{self.wv_range[1]} A\n"
                f"{metrics_line}\n"
                f"wavelength_A,albedo,albedo_err"
            ),
            comments="# ",
            fmt="%.6e",
        )
        print(f"Saved {path}")
        return path

    # ----------------------- frame-by-frame albedo GIF -----------------------
    def _visit_frame_csvs(self, visit):
        """Every per-frame flux CSV for a visit (FITTED preferred, like the flux the
        brightest-frame albedo uses), skip-frames removed, sorted by frmid."""

        def fid_of(p):
            m = re.search(r"frmid[_-]?(\d+)", os.path.basename(p))
            return int(m.group(1)) if m else -1

        cands = [p for p in self._all_csvs(self.csv_dir) if self._visit_match(p, visit)]
        fit = [p for p in cands if "fit" in os.path.basename(p).lower()]
        chosen = fit or cands
        skip = {int(s) for s in self.skip}
        chosen = [p for p in chosen if fid_of(p) not in skip]
        return sorted(chosen, key=fid_of)

    def _frame_albedo_curves(self):
        """{visit: [(frmid, albedo_fit), ...]} + the shared wavelength grid: one fitted
        albedo per frame (each frame's flux CSV / the visit's solar spectrum)."""
        curves = {}
        wgrid = None
        for visit in self._visits():
            try:
                sf = self._find_solar(visit)
            except FileNotFoundError as e:
                print(f"  {visit}: no solar spectrum, left out of the albedo GIF ({e})")
                continue
            ea = self.earth_au.get(visit)
            ea = ea if ea is not None else 1.0
            pa = self.phase_angle.get(visit)
            fsl = self._f_slit(visit)
            frames = []
            for p in self._visit_frame_csvs(visit):
                m = re.search(r"frmid[_-]?(\d+)", os.path.basename(p))
                fid = m.group(1) if m else os.path.basename(p)
                try:
                    _cw, _refl, _sh, wfit, pfit, _efit = self.reflectance_curve(
                        p, sf, ea, phase_angle=pa, f_slit=fsl
                    )
                except Exception as e:
                    print(f"    {visit} frmid {fid}: albedo failed ({e})")
                    continue
                frames.append((fid, pfit))
                wgrid = wfit
            if frames:
                curves[visit] = frames
        return wgrid, curves

    def _grid_gif(self, wgrid, curves, fps=2):
        """Animated grid, one panel per visit, stepping through each frame's albedo --
        the albedo counterpart of subtraction.py's flux grid GIF. Mars -> 4-wide;
        Uranus -> 2 side by side; Jupiter skipped. Shared y-range across panels."""
        if self.planet == "jupiter":
            return
        visits = [v for v in self._visits() if curves.get(v)]
        if not visits:
            return
        ncols = min(self.GRID_NCOLS.get(self.planet, 4), len(visits))
        n_panels = len(visits)
        nrows = int(np.ceil(n_panels / ncols))
        n_anim = max(len(curves[v]) for v in visits)
        cmap = plt.colormaps.get_cmap("tab10")
        colors = {v: cmap(i % 10) for i, v in enumerate(visits)}
        if self.YMAX and self.YMAX > 0:
            ylim = (0.0, self.YMAX)
        else:
            ymax = max(np.nanmax(pf) for v in visits for _, pf in curves[v])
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
        fig.suptitle(
            f"{self.planet.capitalize()} NUV albedo "
            + f"({self.wv_range[0]}-{self.wv_range[1]}"
            + r"$ \mathrm{\AA}$)"
        )  # fontsize=16

        def draw(i):
            for ax, v in zip(axf, visits):
                ax.clear()
                frames = curves[v]
                fid, pf = frames[
                    min(i, len(frames) - 1)
                ]  # hold last for shorter visits
                ax.plot(wgrid, pf, color=colors[v], lw=1.6)
                ax.set_xlim(self.wv_range)
                ax.set_ylim(ylim)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
                ax.set_xlabel(r"Wavelength ($\AA$)", fontsize=9)
                ax.set_ylabel("Albedo", fontsize=8)
                ax.set_title(f"{v} frmid {fid}", fontsize=9)
                ax.grid(True, ls="--", lw=0.4, alpha=0.5)

        anim = FuncAnimation(fig, draw, frames=n_anim, interval=1000 / fps)
        os.makedirs(self.output_dir, exist_ok=True)
        out = os.path.join(self.output_dir, "albedo_grid.gif")
        anim.save(out, writer=PillowWriter(fps=fps))
        plt.close(fig)
        print(f"Saved {out}")

    def _grid_gif_run(self, fps=2):
        """Build the per-frame albedo curves and write the grid GIF."""
        wgrid, curves = self._frame_albedo_curves()
        if wgrid is not None and curves:
            self._grid_gif(wgrid, curves, fps=fps)
        else:
            print("  albedo GIF: no per-frame curves to animate")

    # ------------------------------ driver ------------------------------
    def _visits(self):
        """Visit labels to process: the brightest-frame keys, else any Visit tokens
        discovered among the flux CSVs."""
        if self.brightest:
            return list(self.brightest.keys())
        labels, seen = [], set()
        for p in self._all_csvs(self.csv_dir):
            m = re.search(r"([Vv]isit[_\-]?\d+)", p)
            if m:
                lbl = m.group(1)
                if lbl.lower() not in seen:
                    seen.add(lbl.lower())
                    labels.append(lbl)
        return labels

    def run_spectra(self):
        from tqdm import tqdm

        visits = self._visits()
        if not visits:
            print(
                f"No visits to process for {self.planet} "
                f"(no brightest dict and no CSVs under {self.csv_dir})."
            )
            return {}
        print(
            f"{self.planet.capitalize()} albedo: {len(visits)} visit(s); "
            f"normalized_input={self.FLUX_IS_NORMALIZED}"
        )
        results = {}
        bar = tqdm(
            total=len(visits), desc=f"{self.planet.capitalize()} albedo", unit="visit"
        )
        for visit in visits:
            try:
                cw, refl, sh, wfit, pfit, efit = self._curve_for(visit)
            except (FileNotFoundError, KeyError) as e:
                tqdm.write(f"  {visit}: skipped ({e})")
                bar.update(1)
                continue
            results[visit] = (cw, refl, sh, wfit, pfit, efit)
            tqdm.write(
                f"  {visit}: solar shift {sh:+.2f} A, "
                f"median p = {np.nanmedian(pfit):.4f}"
            )
            if self.save:
                self.save_csv(visit, sh, wfit, pfit, efit)
                self.plot_albedo(visit, cw, refl, sh, wfit, pfit, efit)
            bar.update(1)
        bar.close()
        if results:
            self.plot_grid(results)
        if self.save:
            self._grid_gif_run()  # frame-by-frame albedo animation
        return results
