"""
For each CUTE visit, determine the Earth date whose solar hemisphere matches the
one illuminating the target planet at the observation time, pull that day's
MEASURED TSIS-1 SIM solar spectrum from LISIRD (LaTiS), re-level the high-res
TSIS-1 HSRS reference to it, scale to the planet's heliocentric distance, trim to
the CUTE NUV band, and save one file per visit to
    <root>\<Planet>_analysis_2026\Solar_spectra\
as  <visit>_solar_spectrum.csv.

PLANET SELECTION:
  Set PLANET = 'mars' | 'uranus' | 'jupiter'.
  Mars has MAVEN watching the Sun from Mars, so it uses the MAVEN cross-correlation
  date method. Uranus and Jupiter have no NUV solar monitor, so they use the
  standard geometric (solar-rotation phasing) method.

DATE SELECTION (two methods, chosen per planet in DATE_METHOD_BY_PLANET):
  'geometric' : sub-observer Carrington-longitude matching (rigid solar rotation).
  'maven'     : MAVEN EUVM measures the Sun AS SEEN FROM MARS (FISM-M, 0-190 nm).
                Its Lyman-alpha (chromospheric, 121.6 nm) time series is cross-
                correlated against the Earth composite Lyman-alpha (LISIRD) to find
                the empirical phasing lag -> the Earth date to pull TSIS from. The
                geometric estimate seeds the lag search; if MAVEN data are missing
                for a visit it falls back to the geometric date for that visit.

Requires:  sunpy, astropy, scipy, numpy, requests[, cdflib for the 'maven' method]
           (pip install sunpy astropy scipy numpy requests cdflib)

Solar source:  TSIS-1 SIM Level-3 24-hour SSI + TSIS-1 HSRS via LISIRD LaTiS.
Mars activity:  MAVEN EUVM Level-3 daily (FISM-M) via PDS-PPI (daily CDF files).
Earth activity: LISIRD composite Lyman-alpha via LaTiS.

@author: jose5987
"""

import os
import io
import numpy as np
import astropy.units as u
from astropy.time import Time
from scipy.optimize import brentq
from scipy.ndimage import median_filter
from sunpy.coordinates import get_body_heliographic_stonyhurst, HeliographicCarrington
import requests

_trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz   # NumPy-version safe

# ============================== CONFIG ==============================

PLANET = "Uranus"          # mars | uranus | jupiter

# {planet : {visit label : observation UTC}}. Edit / add visits here.
OBSERVATIONS = {
    'mars': {
        'visit1': '2024-12-22T04:40:31',
        'visit2': '2025-01-12T05:24:48',
        'visit3': '2025-01-19T05:17:41',
        'visit4': '2025-01-27T04:30:56',
        'visit5': '2025-02-03T04:50:58',
        'visit7': '2025-02-17T05:33:26',
        'visit8': '2025-03-02T05:50:56',
        'visit9': '2025-03-30T04:06:56',
    },
    'uranus': {
        'Visit3_frmid_2143': '2024-09-27 12:46:00',
        'Visit5_frmid_3149': '2024-10-21 05:48:36',
    },
    'jupiter': {
        # fill in when available
    },
}

# Mars has a spacecraft (MAVEN) measuring the Sun from Mars -> cross-correlation.
# Uranus/Jupiter have no such NUV solar monitor -> solar-rotation phasing only.
DATE_METHOD_BY_PLANET = {
    'mars':    'maven',
    'uranus':  'geometric',
    'jupiter': 'geometric',
}

LATIS_BASE = 'https://lasp.colorado.edu/lisird/latis/dap/tsis_ssi_24hr.csv'
BAND_NM    = (200.0, 335.0)       # CUTE NUV band to keep (nm)
SCALE_TO_PLANET = True            # scale 1-AU irradiance to the planet's heliocentric dist

# fixed column order of the tsis_ssi_24hr CSV (parsed by index, not header text)
C_TIME, C_WAVE, C_IRR1AU, C_UNC = 0, 1, 2, 6   # time, wavelength, irr_1au, instr_unc

# this file lives in ...\utils ; the Solar_spectra folders live in the
# <Planet>_analysis_2026 folders one level up (the project root).
_HERE = os.path.dirname(os.path.abspath(__file__))

def output_dir_for(planet):
    """<root>\<Planet>_analysis_2026\Solar_spectra, relative to utils\."""
    return os.path.abspath(os.path.join(
        _HERE, '..', f'{planet.capitalize()}_analysis_2026', 'Solar_spectra'))

HSRS_BASE = 'https://lasp.colorado.edu/lisird/latis/dap/tsis1_hsrs.csv'
R_SIM, R_HSRS = 300.0, 28000.0     # SIM resolution; HSRS native (NUV) ~ R28000

# ---- MAVEN EUVM date selection (Mars only) -------------------------------------
MAVEN_BASE   = 'https://pds-ppi.igpp.ucla.edu/data/maven-euv-modelled/data/daily'
MAVEN_VER    = 'v18_r01'          # PDS version/revision token in the CDF filenames
MAVEN_CACHE  = os.path.join(_HERE, '_maven_cache')   # downloaded daily CDFs cached here
LYA_BASE     = 'https://lasp.colorado.edu/lisird/latis/dap/composite_lyman_alpha.csv'
LYA_NM       = 121.6              # Lyman-alpha bin to pull from FISM-M (0-190 nm)
AU_KM        = 1.495978707e8
XCORR_WIN    = 9.0                # +/- days of Mars pattern used for matching
XCORR_SEARCH = 8.0                # +/- days searched around the geometric lag
MAVEN_WORKERS = 6                 # parallel CDF downloads
# JD of the composite Lyman-alpha epoch '1947-01-01T12:00' (fixed; avoids the
# ERFA pre-1960 'dubious year' UTC warning, and daily data needs only day precision)
JD_LYA_EPOCH = 2432187.0

# ====================================================================


def _gsmooth(y, fwhm_pix):
    sigma = max(fwhm_pix / 2.3548, 1e-6); half = int(np.ceil(4 * sigma))
    x = np.arange(-half, half + 1); k = np.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
    return np.convolve(y, k, mode='same')

def _degrade_to_R(wave, flux, R_from, R_to):
    flux = np.asarray(flux, float)
    if R_to >= R_from: return flux.copy()
    lnw = np.log(wave); lnu = np.linspace(lnw[0], lnw[-1], len(wave)); dln = lnu[1] - lnu[0]
    fu = np.interp(lnu, lnw, flux)
    fwhm = np.sqrt((1.0 / R_to) ** 2 - (1.0 / R_from) ** 2)
    return np.interp(lnw, lnu, _gsmooth(fu, fwhm / dln))

def fetch_hsrs(band_nm, chunk_nm=15.0, timeout=180):
    """Static high-res TSIS-1 HSRS over the band (chunked to avoid size caps)."""
    lo, hi = band_nm
    edges = np.arange(lo, hi + chunk_nm, chunk_nm)
    W, I, U = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        url = f"{HSRS_BASE}?wavelength>={a}&wavelength<{b}"
        arr = np.atleast_2d(np.genfromtxt(io.StringIO(requests.get(url, timeout=timeout).text),
                                          delimiter=',', skip_header=1))
        if arr.size and arr.shape[1] >= 3:
            W.append(arr[:, 0]); I.append(arr[:, 1]); U.append(arr[:, 2])
    wl = np.concatenate(W); irr = np.concatenate(I); unc = np.concatenate(U)
    ok = np.isfinite(wl) & np.isfinite(irr) & (irr > 0)
    wl, irr, unc = wl[ok], irr[ok], unc[ok]
    wl, idx = np.unique(wl, return_index=True)          # sort + dedupe chunk seams
    return wl, irr[idx], unc[idx]

def relevel_hsrs(hw, hirr, sim_w, sim_irr):
    """HSRS high-res shape re-leveled to the day's SIM activity:
       ratio = SIM / (HSRS degraded to SIM res), applied to native HSRS.
       The ratio is a BROADBAND correction, so narrow SIM glitches / channel-
       splice dropouts are sigma-clipped out before they reach the template."""
    hsrs_sim  = _degrade_to_R(hw, hirr, R_HSRS, R_SIM)         # HSRS at SIM resolution
    ratio_sim = sim_irr / np.interp(sim_w, hw, hsrs_sim)       # smooth, on SIM grid

    med   = median_filter(ratio_sim, size=7, mode='nearest')
    resid = ratio_sim - med
    mad   = np.median(np.abs(resid - np.median(resid))) + 1e-30
    bad   = np.abs(resid) > 5.0 * 1.4826 * mad                # robust ~5-sigma
    n_bad = int(bad.sum())
    if n_bad:
        print(f"    (clipped {n_bad} narrow SIM re-level glitch point(s))")
    ratio_sim[bad] = med[bad]

    return hirr * np.interp(hw, sim_w, ratio_sim)             # day-corrected, high-res (1 AU)

# ----------------------- solar-rotation phasing (geometric) ----------------------
def sub_carr_lon(body, t):
    """Sub-observer Carrington longitude (deg) of `body` at time `t`."""
    c = get_body_heliographic_stonyhurst(body, t)
    return c.transform_to(
        HeliographicCarrington(obstime=t, observer='self')).lon.to_value(u.deg) % 360


def matched_earth_date(t_obs, planet, span=18, step=0.5):
    """
    UTC when the sub-Earth Carrington longitude equals the sub-<planet> longitude
    at t_obs. Scans +-span days for the true zero crossing nearest t_obs (robust to
    the +-180 deg wrap that breaks a bare brentq bracket). Works for any body -- it
    is just solar-rotation phasing.
    """
    target = sub_carr_lon(planet, t_obs)

    def resid(dd):
        return (sub_carr_lon('earth', t_obs + dd * u.day) - target + 180) % 360 - 180

    grid = np.arange(-span, span + step, step)
    vals = [resid(dd) for dd in grid]
    roots = []
    for i in range(len(grid) - 1):
        a, b = vals[i], vals[i + 1]
        if a == 0:
            roots.append(grid[i])
        elif a * b < 0 and abs(a - b) < 180:        # real crossing, not a wrap jump
            roots.append(brentq(resid, grid[i], grid[i + 1]))
    if not roots:
        raise RuntimeError(f"no longitude match within +-{span} days of {t_obs.iso}")
    dd = min(roots, key=abs)                          # nearest crossing to t_obs
    return t_obs + dd * u.day, float(dd), target


def helio_dist_au(planet, t):
    """Heliocentric distance (AU) of `planet` at time t."""
    return get_body_heliographic_stonyhurst(planet, t).radius.to_value(u.AU)


# ------------------- MAVEN EUVM / Earth Lyman-alpha date selection ----------------
def fetch_earth_lya(t0, t1, timeout=120):
    """Earth composite Lyman-alpha (LISIRD) over [t0,t1]. Returns (jd, irr) at 1 AU.
       Native time = 'days since 1947-01-01T12:00'."""
    d0 = (t0 - 2 * u.day).datetime.strftime('%Y-%m-%d')
    d1 = (t1 + 2 * u.day).datetime.strftime('%Y-%m-%d')
    txt = requests.get(f"{LYA_BASE}?time>={d0}&time<={d1}", timeout=timeout).text
    arr = np.atleast_2d(np.genfromtxt(io.StringIO(txt), delimiter=',', skip_header=1))
    if arr.size == 0 or arr.shape[1] < 2:
        raise RuntimeError(f"no Earth Lyman-alpha in {d0}..{d1} (check coverage)")
    jd = JD_LYA_EPOCH + arr[:, 0]
    irr = arr[:, 1]
    ok = np.isfinite(jd) & np.isfinite(irr) & (irr > 0)
    o = np.argsort(jd[ok])
    return jd[ok][o], irr[ok][o]


def fetch_maven_lya(t0, t1, cache_dir=MAVEN_CACHE, ver=MAVEN_VER,
                    lya_nm=LYA_NM, timeout=(10, 60), workers=MAVEN_WORKERS):
    """
    Daily MAVEN EUVM (FISM-M) Lyman-alpha at Mars over [t0,t1], scaled to 1-AU
    equivalent using the Sun-MAVEN distance. One daily CDF per day, cached locally;
    missing files are downloaded in parallel with a progress counter.
    Returns (jd, lya_1au). Requires cdflib.
    """
    import cdflib
    from concurrent.futures import ThreadPoolExecutor, as_completed
    os.makedirs(cache_dir, exist_ok=True)
    start = Time(t0.datetime.strftime('%Y-%m-%d'))            # UT midnight of t0's day
    n = int(np.ceil(t1.jd - start.jd)) + 1
    days = [(start + k * u.day).datetime for k in range(n)]

    def _local(dt):
        return os.path.join(cache_dir, f"mvn_euv_l3_daily_{dt:%Y%m%d}_{ver}.cdf")

    # download whatever is not already cached, in parallel
    todo = [dt for dt in days
            if not (os.path.exists(_local(dt)) and os.path.getsize(_local(dt)) > 1000)]
    if todo:
        sess = requests.Session()
        sess.headers.update({'User-Agent': 'CUTE-pipeline/1.0 (research)'})
        print(f"  downloading {len(todo)} MAVEN daily CDFs "
              f"({len(days) - len(todo)} cached) with {workers} workers...")

        def _get(dt):
            url = f"{MAVEN_BASE}/{dt:%Y}/{dt:%m}/mvn_euv_l3_daily_{dt:%Y%m%d}_{ver}.cdf"
            try:
                r = sess.get(url, timeout=timeout)
                if r.status_code == 200 and len(r.content) > 1000:
                    with open(_local(dt), 'wb') as f:
                        f.write(r.content)
                    return True
            except Exception:
                pass
            return False                                     # missing day / error -> skip

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in as_completed([ex.submit(_get, dt) for dt in todo]):
                done += 1
                if done % 10 == 0 or done == len(todo):
                    print(f"    {done}/{len(todo)} files", flush=True)

    # parse Lyman-alpha from every cached day
    jd, lya = [], []
    n_bad = 0
    for dt in days:
        local = _local(dt)
        if not os.path.exists(local):
            continue
        try:
            c = cdflib.CDF(local)
            v = np.asarray(c.varget('v'), float).ravel()             # wavelength (190)
            y = np.asarray(c.varget('y'), float).reshape(-1, v.size)   # (nrec, 190)
            dist = np.asarray(c.varget('maven_sun_distance'), float).ravel()  # km
            flg = np.asarray(c.varget('flag')).ravel()
        except Exception:
            n_bad += 1; continue
        bi = int(np.argmin(np.abs(v - lya_nm)))
        djd = Time(dt.strftime('%Y-%m-%d')).jd + 0.5             # daily value -> noon UT
        for i in range(y.shape[0]):
            if flg.size > i and flg[i] > 1:                      # 0-1 good; 2-3 poor
                continue
            val = y[i, bi]
            dk = dist[i] if dist.size > i else (dist[0] if dist.size else np.nan)
            if not (np.isfinite(val) and val > 0 and np.isfinite(dk)):
                continue
            jd.append(djd)
            lya.append(val * (dk / AU_KM) ** 2)                  # at Mars -> 1-AU equiv
    jd, lya = np.array(jd), np.array(lya)
    if jd.size == 0:
        raise RuntimeError("no usable MAVEN EUVM days (check coverage / cdflib)")
    o = np.argsort(jd)
    print(f"  MAVEN EUVM: {jd.size} usable days"
          + (f" ({n_bad} unreadable files)" if n_bad else ""))
    return jd[o], lya[o]


def maven_phase_lag(t_obs, jd_m, lya_m, jd_e, lya_e, geom_lag,
                    win=XCORR_WIN, search=XCORR_SEARCH, step=0.25, min_pts=6):
    """
    Empirical lag (days) so Earth(t_obs + lag) matches the Mars-side activity at
    t_obs, by cross-correlating MAVEN (Mars) vs composite (Earth) Lyman-alpha over
    a +-win day window, searching +-search days around the geometric lag. Scale/
    offset-insensitive. Falls back to geom_lag if too few MAVEN points in window.
    Returns (lag_days, max_corr, n_mars_points).
    """
    t0 = t_obs.jd
    tau = np.arange(-win, win + step, step)
    m = np.interp(t0 + tau, jd_m, lya_m, left=np.nan, right=np.nan)
    good = np.isfinite(m)
    if good.sum() < min_pts:
        return float(geom_lag), np.nan, int(good.sum())
    tau_g, m = tau[good], m[good]
    m = (m - m.mean()) / (m.std() + 1e-30)
    best_c, best_L = -2.0, float(geom_lag)
    for L in np.arange(geom_lag - search, geom_lag + search + step, step):
        e = np.interp(t0 + tau_g + L, jd_e, lya_e, left=np.nan, right=np.nan)
        if not np.isfinite(e).all():
            continue
        e = (e - e.mean()) / (e.std() + 1e-30)
        c = float(np.mean(m * e))
        if c > best_c:
            best_c, best_L = c, float(L)
    return best_L, best_c, int(good.sum())


# --------------------------- LaTiS / TSIS pull -----------------------
def fetch_solar_day(t_match, band_nm, widen=3, timeout=120, min_pts=50):
    """
    Pull the TSIS-1 SIM 24-hour spectrum for the VALID day nearest t_match over the
    CUTE band. Returns (wavelength_nm, irradiance_1au, uncertainty, used_time).

    Widens the window (0, +-widen, +-3*widen, +-6*widen days) until it finds a day
    that actually has a full spectrum -- not just any rows. `min_pts` = minimum valid
    points for a day to count as a real spectrum.
    """
    jd_target = t_match.jd
    for w in (0, widen, widen * 3, widen * 6):
        d0 = (t_match - w * u.day).datetime.strftime('%Y-%m-%d')
        d1 = (t_match + (w + 1) * u.day).datetime.strftime('%Y-%m-%d')
        url = (f"{LATIS_BASE}?time>={d0}&time<{d1}"
               f"&wavelength>={band_nm[0]}&wavelength<={band_nm[1]}")
        txt = requests.get(url, timeout=timeout).text
        arr = np.atleast_2d(np.genfromtxt(io.StringIO(txt), delimiter=',',
                                          skip_header=1))
        if arr.size == 0 or arr.shape[1] < 7:
            continue
        # keep only valid points (TSIS flags missing data as NaN / fill)
        ok = (np.isfinite(arr[:, C_WAVE]) & np.isfinite(arr[:, C_IRR1AU])
              & (arr[:, C_IRR1AU] > 0))
        if not ok.any():
            continue
        arrv = arr[ok]
        times = arrv[:, C_TIME]
        uniq, counts = np.unique(times, return_counts=True)
        full = uniq[counts >= min_pts]                 # days with a real spectrum
        if full.size == 0:
            continue                                    # widen further
        best = full[np.argmin(np.abs(full - jd_target))]
        sel = times == best
        wl, irr, unc = arrv[sel, C_WAVE], arrv[sel, C_IRR1AU], arrv[sel, C_UNC]
        o = np.argsort(wl)
        if w:
            print(f"    (nearest valid TSIS day {Time(best, format='jd').iso[:10]}, "
                  f"widened +-{w} d)")
        return wl[o], irr[o], unc[o], Time(best, format='jd')
    raise RuntimeError(f"no valid TSIS SIM day within +-{widen * 6} d of "
                       f"{t_match.iso} (product coverage/latency?)")

# ------------------------------- driver ------------------------------
def run(planet=PLANET, band_nm=BAND_NM, scale_to_planet=SCALE_TO_PLANET):
    planet = planet.lower()
    observations = OBSERVATIONS.get(planet, {})
    if not observations:
        raise RuntimeError(f"no observations for {planet}; add them to OBSERVATIONS['{planet}']")
    date_method = DATE_METHOD_BY_PLANET.get(planet, 'geometric')
    output_dir  = output_dir_for(planet)
    name = planet.capitalize()
    os.makedirs(output_dir, exist_ok=True)

    # High-res HSRS is static -- pull it once and reuse for every visit.
    print("fetching TSIS-1 HSRS (high-res reference)...")
    hw, hirr, hunc = fetch_hsrs(band_nm)
    print(f"  HSRS: {hw.size} points, {hw[0]:.3f}-{hw[-1]:.3f} nm "
          f"(~{np.median(np.diff(hw))*1000:.2f} pm sampling)")

    # --- pass 1: geometric phasing for every visit (always; anchors the search) ---
    vis = {}
    for label, obs in observations.items():
        t_obs = obs if isinstance(obs, Time) else Time(obs)
        t_geom, dd_geom, _ = matched_earth_date(t_obs, planet)
        vis[label] = dict(t_obs=t_obs, t_geom=t_geom, dd_geom=dd_geom,
                          dd=dd_geom, t_match=t_geom, xcorr=np.nan, npts=0)

    # --- pass 2 (optional): refine the matched date with MAVEN EUVM (Mars only) ---
    if date_method == 'maven':
        try:
            t_obs_all = [v['t_obs'] for v in vis.values()]
            dd_max = max(v['dd_geom'] for v in vis.values())
            dd_min = min(v['dd_geom'] for v in vis.values())
            t0 = min(t_obs_all) + (min(dd_min, 0) - XCORR_SEARCH - XCORR_WIN - 2) * u.day
            t1 = max(t_obs_all) + (max(dd_max, 0) + XCORR_SEARCH + XCORR_WIN + 2) * u.day
            print("fetching composite Lyman-alpha (Earth, LISIRD)...")
            jd_e, lya_e = fetch_earth_lya(t0, t1)
            print("fetching MAVEN EUVM Lyman-alpha (Mars, PDS daily CDFs)...")
            jd_m, lya_m = fetch_maven_lya(t0, t1)
            for label, v in vis.items():
                L, corr, npts = maven_phase_lag(v['t_obs'], jd_m, lya_m, jd_e, lya_e,
                                                v['dd_geom'])
                v['dd'], v['t_match'] = L, v['t_obs'] + L * u.day
                v['xcorr'], v['npts'] = corr, npts
        except Exception as e:
            print(f"  [maven] failed ({e}); using geometric phasing for all visits")
            date_method = 'geometric'

    summary = []
    print(f"\n{'visit':>12} {'obs UTC':>20} {'-> TSIS date':>13} {'dd':>7} "
          f"{'dd_geom':>8} {'xcorr':>6} {'r/AU':>8} {f'Fsun@{name}':>11}")
    for label, v in vis.items():
        t_obs, t_match, dd = v['t_obs'], v['t_match'], v['dd']

        # TSIS SIM for the matched day -> supplies the daily activity level
        wl, irr1au, unc, used = fetch_solar_day(t_match, band_nm)

        # HSRS high-res shape, re-levelled to the day's SIM level (Mg II etc.)
        solar_1au = relevel_hsrs(hw, hirr, wl, irr1au)

        if scale_to_planet:
            r = helio_dist_au(planet, t_obs)
            solar_planet = solar_1au / r ** 2          # 1 AU -> at the planet
        else:
            r, solar_planet = np.nan, solar_1au.copy()

        flux_planet = float(_trap(solar_planet, hw))   # incident at the planet
        flux_1au    = float(_trap(solar_1au,  hw))     # at 1 AU (reference)

        path = os.path.join(output_dir, f"{label}_solar_spectrum.csv")
        np.savetxt(
            path, np.column_stack([hw, solar_planet, solar_1au, hunc]), delimiter=',',
            header=(f"solar spectrum for {name} {label}; obs {t_obs.iso} UTC; "
                    f"matched TSIS date {used.iso[:10]} (dd {dd:+.2f} d, "
                    f"method={date_method}, dd_geom {v['dd_geom']:+.2f} d, "
                    f"xcorr {v['xcorr']:.3f}); "
                    f"{name} r={r:.4f} AU; band {band_nm[0]}-{band_nm[1]} nm; "
                    f"integrated F_sun@{name}={flux_planet:.4f} W/m^2, "
                    f"F_sun@1AU={flux_1au:.4f} W/m^2; "
                    f"source: TSIS-1 HSRS (high-res) re-levelled to TSIS-1 SIM 24hr "
                    f"({used.iso[:10]})\n"
                    f"wavelength_nm,irradiance_at_{planet}_W_m2_nm,"
                    f"irradiance_1au_W_m2_nm,hsrs_uncertainty_W_m2_nm"),
            comments='# ', fmt='%.6e')

        summary.append((label, t_obs.iso, used.iso[:10], dd, v['dd_geom'],
                        v['xcorr'], r, flux_planet, flux_1au))
        print(f"{label:>12} {t_obs.iso[:19]:>20} {used.iso[:10]:>13} "
              f"{dd:>7.2f} {v['dd_geom']:>8.2f} {v['xcorr']:>6.3f} "
              f"{r:>8.4f} {flux_planet:>11.4f}")

    print(f"\n(date method: {date_method}; dd = matched-date shift from obs, "
          f"dd_geom = geometric-only shift, xcorr = MAVEN match quality)")

    log = os.path.join(output_dir, "phasing_summary.csv")
    with open(log, 'w') as f:
        f.write("visit,obs_utc,tsis_date,dd_days,dd_geom_days,xcorr,"
                f"{planet}_r_au,Fsun_at_{planet}_W_m2,Fsun_1au_W_m2\n")
        for row in summary:
            f.write("{},{},{},{:.3f},{:.3f},{:.3f},{:.4f},{:.5f},{:.5f}\n".format(*row))
    print(f"\nWrote {len(summary)} spectra + phasing_summary.csv -> {output_dir}")


if __name__ == '__main__':
    run()