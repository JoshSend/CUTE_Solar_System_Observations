"""
Statistics plots for generated albedo and spectra from planet targets.
Leave on out, standard deviation analysis, planet in slit analysis,
correlation analysis to brightest frames, etc.

@author: joshua.sendgikoski@lasp.colorado.edu
"""

import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

_trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def smooth(y, box_pts):
    """Boxcar smooth, matching cute_mars2025's smooth()."""
    box = np.ones(box_pts) / box_pts
    return np.convolve(y, box, mode="same")


class Diagnostic:
    # grid columns per planet: Mars 8 visits -> 2x4; Uranus 2 -> 1x2
    GRID_NCOLS = {"mars": 4, "uranus": 2, "jupiter": 2}

    # which diagnostics run_diagnostic() produces (trim to taste)
    PLOTS = (
        "flux_dist",
        "leave_one_out",
        "brightness_correlation",
        "flux_overlay",
        "albedo_overlay",
        "albedo_solar_summary",
    )

    # analysis band for the frame-level integrated-flux diagnostics
    WMIN, WMAX = 2479.0, 3306.0
    # XLIM = (2479, 3306)  # overlay / correlation display band
    BOX_PTS = 15  # boxcar smoothing for overlaid spectra

    # visits left out of the CUTE-vs-solar linear fit (the summary plot's panel 1)
    FLUX_FIT_EXCLUDE = {"mars": ["Visit1"], "uranus": [], "jupiter": []}

    _CORR_COLORS = plt.cm.viridis(np.linspace(0, 0.85, 12))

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
        longitude=None,
    ):
        self.save = save
        self.planet = planet.lower()  # selected planet
        self.wv_range = wv_range  # (lo, hi) analysis/display band (Angstrom)
        self.output_dir = str(output_dir)  # .../outputs/Diagnostic (flat)
        self.obs_dir = str(obs_dir)  # observation directory
        self.csv_dir = str(csv_dir)  # subtraction.py flux CSV root
        self.sol_dir = str(sol_dir)  # sun_rotation.py solar spectra

        # ---- per-planet data passed in from main.py ----
        self.brightest = brightest or {}
        self.skip = skip or set()
        self.earth_au = earth_au or {}
        self.sun_au = sun_au or {}
        self.phase_angle = phase_angle or {}
        self.slit_offsets = slit_offsets or {}
        # {visit: heliographic longitude (deg)} from utilities.py / plot_solar_system
        self.longitude = longitude or {}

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

    @staticmethod
    def _frmid_of(fname):
        m = re.search(r"frmid[_-]?(\d+)", os.path.basename(fname))
        return int(m.group(1)) if m else None

    @staticmethod
    def _is_fitted(path):
        return "fit" in os.path.basename(path).lower()

    def _visit_frame_csvs(self, visit, fitted=True):
        """Per-frame CSVs for one visit, skip-frame ids removed.
        fitted=True  -> the '_FIT-<method>' CSVs (falls back to all if none tagged)
        fitted=False -> the bare pre-fit CSVs (no '_FIT' in the name)."""
        cands = [p for p in self._all_csvs(self.csv_dir) if self._visit_match(p, visit)]
        fit = [p for p in cands if self._is_fitted(p)]
        pre = [p for p in cands if not self._is_fitted(p)]
        chosen = (fit or cands) if fitted else pre
        skip = {int(s) for s in self.skip}
        return [p for p in chosen if (self._frmid_of(p) not in skip)]

    def _find_csv(self, visit, fitted=True):
        """The brightest frame's flux CSV for `visit`."""
        cands = self._visit_frame_csvs(visit, fitted=fitted)
        if not cands:
            raise FileNotFoundError(
                f"no {'fitted' if fitted else 'pre-fit'} flux CSV for {visit} under "
                f"{self.csv_dir} (run subtraction.py first)"
            )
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

    def _albedo_csv_dirs(self):
        """Where albedo.py may have written <visit>_albedo.csv: the sibling 'Albedo'
        folder next to this output dir or next to the Spectra csv_dir, plus output_dir
        itself (in case they were put together)."""
        dirs = [
            os.path.join(os.path.dirname(self.output_dir), "Albedo"),
            os.path.join(os.path.dirname(self.csv_dir), "Albedo"),
            self.output_dir,
        ]
        seen, out = set(), []
        for d in dirs:
            da = os.path.abspath(d)
            if da not in seen and os.path.isdir(da):
                seen.add(da)
                out.append(da)
        return out

    def _find_albedo_csv(self, visit):
        """The <visit>_albedo.csv albedo.py wrote (searched across candidate dirs)."""
        for d in self._albedo_csv_dirs():
            cands = [
                p
                for p in self._all_csvs(d)
                if self._visit_match(p, visit)
                and "albedo" in os.path.basename(p).lower()
            ]
            if cands:
                return cands[0]
        return None

    def _visit_labels(self):
        """Visits to process: the brightest-frame keys, else discovered from CSVs."""
        if self.brightest:
            return list(self.brightest.keys())
        labels, seen = [], set()
        for p in self._all_csvs(self.csv_dir):
            m = re.search(r"([Vv]isit[_\-]?\d+)", p)
            if m and m.group(1).lower() not in seen:
                seen.add(m.group(1).lower())
                labels.append(m.group(1))
        return labels

    def _ncols(self, n):
        return max(1, min(self.GRID_NCOLS.get(self.planet, 4), n))

    def _emit(self, fig, fname):
        """Save straight into output_dir when saving; else leave the figure open."""
        if self.save:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, fname)
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {path}")

    # ----------------------- per-frame CSV readers ----------------------
    @staticmethod
    def _parse_date(s):
        import datetime as _dt

        if not s or str(s).strip().lower() in ("none", "nan", ""):
            return np.nan
        s = str(s).strip().replace("Z", "")
        try:
            return _dt.datetime.fromisoformat(s).timestamp()
        except Exception:
            try:
                return _dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").timestamp()
            except Exception:
                return np.nan

    @staticmethod
    def _read_frame_csv(path):
        """(wave, flux, date_obs) from a per-frame spectrum CSV. Tolerates the
        subtraction.py header (no err/width/DATE_OBS)."""
        date = None
        with open(path) as fh:
            for line in fh:
                if line.lstrip().startswith("#") and "DATE_OBS" in line:
                    date = line.split("=", 1)[1].strip()
                    break
        d = np.genfromtxt(path, delimiter=",", names=True, comments="#")
        nm = d.dtype.names
        wave = np.asarray(d["wave"] if "wave" in nm else d[nm[0]], float)
        flux = np.asarray(d["flux"] if "flux" in nm else d[nm[1]], float)
        return wave, flux, date

    def _visit_frames(self, visit, wmin=None, wmax=None, fitted=True):
        """Per-frame (frmid, time_s, integrated_flux) for a visit, time-sorted
        (falls back to frmid order when DATE_OBS is absent, as it is here)."""
        wmin = self.WMIN if wmin is None else wmin
        wmax = self.WMAX if wmax is None else wmax
        fids, times, flux = [], [], []
        for p in self._visit_frame_csvs(visit, fitted=fitted):
            wave, fx, date = self._read_frame_csv(p)
            b = (wave >= wmin) & (wave <= wmax) & np.isfinite(fx)
            if not b.any():
                continue
            flux.append(float(_trap(fx[b], wave[b])))
            fids.append(self._frmid_of(p) if self._frmid_of(p) is not None else -1)
            times.append(self._parse_date(date))
        fids = np.array(fids)
        times = np.array(times, float)
        flux = np.array(flux)
        if fids.size == 0:
            return fids, times, flux
        key = np.where(np.isfinite(times), times, fids.astype(float))
        o = np.argsort(key)
        return fids[o], times[o], flux[o]

    # ============================ diagnostics ==========================
    def plot_flux_dist(self, nsig=2.0, clip_iter=5, bins=None):
        """Grid, one panel per visit: per-frame integrated flux over the band,
        standardized by iterative nsig-sigma clipping. Histogram + z top axis."""
        visits = self._visit_labels()
        n = len(visits)
        ncols = self._ncols(n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.6 * ncols, 3.3 * nrows), squeeze=False
        )
        axf = axes.ravel()
        for ax in axf[n:]:
            ax.axis("off")
        for ax, label in zip(axf, visits):
            fids, times, flux = self._visit_frames(label)
            if flux.size == 0:
                ax.text(
                    0.5,
                    0.5,
                    f"{label}\n(no CSVs)",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(label, fontsize=9)
                continue
            keep = np.ones(flux.size, bool)
            mu = np.mean(flux)
            sd = np.std(flux) or 1.0
            for _ in range(clip_iter):
                mu = np.mean(flux[keep])
                sd = np.std(flux[keep]) or 1e-30
                nk = np.abs(flux - mu) <= nsig * sd
                if nk.sum() == keep.sum():
                    keep = nk
                    break
                keep = nk
            out = ~keep
            lo, hi = mu - nsig * sd, mu + nsig * sd
            nb = bins or max(6, int(np.sqrt(flux.size)) + 1)
            ax.hist(flux, bins=nb, color="0.80", edgecolor="0.4", lw=0.5)
            ax.plot(flux[keep], np.zeros(keep.sum()), "|", color="navy", ms=12, mew=1.2)
            if out.any():
                ax.plot(flux[out], np.zeros(out.sum()), "|", color="red", ms=15, mew=2)
            ax.axvline(mu, color="red", lw=1.5)
            ax.axvline(lo, color="red", ls="--", lw=1.0)
            ax.axvline(hi, color="red", ls="--", lw=1.0)
            ax.set_xlabel("integrated flux (raw)")
            ax.set_ylabel("frames")
            ax.set_title(
                f"{label}  N={flux.size}, μ={mu:.0f}, σ={sd:.1f}"
                + (f"  [{int(out.sum())} outlier, |z|>{nsig:g}]" if out.any() else ""),
                fontsize=8,
            )
            ax.grid(True, ls="--", lw=0.4, alpha=0.4)
            fwd = lambda x, mu=mu, sd=sd: (x - mu) / sd
            inv = lambda z, mu=mu, sd=sd: mu + z * sd
            axz = ax.secondary_xaxis("top", functions=(fwd, inv))
            axz.set_xticks([-nsig, -1, 0, 1, nsig])
            axz.xaxis.set_major_formatter(
                ticker.FuncFormatter(
                    lambda val, pos: "0" if val == 0 else rf"${val:g}\sigma$"
                )
            )
            axz.tick_params(labelsize=8)
        fig.suptitle(
            f"{self.planet.capitalize()} per-frame flux distribution, standardized "
            f"({self.WMIN:.0f}–{self.WMAX:.0f} Å)\nz = (flux−μ)/σ",
            fontsize=12,
        )
        fig.tight_layout()
        self._emit(fig, "flux_dist.png")
        return fig, axes

    def plot_leave_one_out(self, nsig=3.0, clip_iter=5):
        """Grid, one panel per visit: influence of each frame on the visit mean,
        in units of the mean's standard error. Outliers (iterative clip) in red."""
        visits = self._visit_labels()
        n = len(visits)
        ncols = self._ncols(n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.6 * ncols, 3.2 * nrows), squeeze=False
        )
        axf = axes.ravel()
        for ax in axf[n:]:
            ax.axis("off")
        for ax, label in zip(axf, visits):
            fids, times, flux = self._visit_frames(label)
            if flux.size < 2:
                ax.text(
                    0.5,
                    0.5,
                    f"{label}\n(too few frames)",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(label, fontsize=9)
                continue
            N = flux.size
            mu = flux.mean()
            se = flux.std(ddof=1) / np.sqrt(N) or 1e-30
            infl = ((mu - flux) / (N - 1)) / se
            keep = np.ones(N, bool)
            for _ in range(clip_iter):
                m = flux[keep].mean()
                s = flux[keep].std() or 1e-30
                nk = np.abs(flux - m) <= nsig * s
                if nk.sum() == keep.sum():
                    keep = nk
                    break
                keep = nk
            out = ~keep
            x = fids.astype(float)
            ax.axhline(0, color="0.5", lw=1)
            ax.axhline(1, color="red", ls="--", lw=0.9)
            ax.axhline(-1, color="red", ls="--", lw=0.9)
            ax.vlines(x[~out], 0, infl[~out], color="navy", lw=1.3)
            ax.plot(x[~out], infl[~out], "o", color="navy", ms=5)
            if out.any():
                ax.vlines(x[out], 0, infl[out], color="red", lw=1.8)
                ax.plot(x[out], infl[out], "o", color="red", ms=7)
            ax.set_title(
                f"{label}  N={N}"
                + (f"  [{int(out.sum())} outlier]" if out.any() else ""),
                fontsize=8,
            )
            ax.set_xlabel("frame removed (frmid)")
            ax.set_ylabel("influence")
            ax.grid(True, ls="--", lw=0.4, alpha=0.3)
        fig.suptitle(
            f'{self.planet.capitalize()} "leave-one-out" influence on visit mean '
            f"({self.WMIN:.0f}–{self.WMAX:.0f} Å)",
            fontsize=12,
        )
        fig.tight_layout()
        self._emit(fig, "leave_one_out.png")
        return fig, axes

    def plot_brightness_correlation(
        self, visit, fitted=True, dim_alpha=0.50, bright_color="gold"
    ):
        """Per visit: all frames' flux overlaid (brightest highlighted) + each frame's
        flux vs the brightest frame's flux with Pearson r. `fitted` selects the FITTED
        CSVs or the PRE-FIT CSVs (the latter shows the scatter before the per-frame fit
        aligns the frames)."""
        xlim = self.wv_range
        box_pts = self.BOX_PTS
        tag = "fitted" if fitted else "pre-fit"
        paths = sorted(
            self._visit_frame_csvs(visit, fitted=fitted),
            key=lambda p: self._frmid_of(p) or 0,
        )
        if not paths:
            print(
                f"  {visit}: no {tag} CSVs for correlation"
                + (
                    ""
                    if fitted
                    else " (subtraction.py must also save the pre-fit CSVs)"
                )
            )
            return None
        frames = {}
        for p in paths:
            fid = self._frmid_of(p)
            if fid is None:
                continue
            d = np.genfromtxt(p, delimiter=",", names=True, comments="#")
            nm = d.dtype.names
            wn = "wave" if "wave" in nm else nm[0]
            fn = "flux" if "flux" in nm else nm[1]
            frames[fid] = (np.asarray(d[wn], float), np.asarray(d[fn], float))
        if len(frames) < 2:
            print(f"  {visit}: too few {tag} frames for correlation")
            return None
        bfid = self.brightest.get(visit)
        if bfid not in frames:
            bfid = sorted(frames, key=lambda k: np.nanmax(frames[k][1]))[
                -1
            ]  # fallback: peak
            print(
                f"  {visit}: brightest frmid not in {tag} CSVs; using peak frame {bfid}"
            )
        wv_b, fx_b = frames[bfid]
        fx_b_s = smooth(fx_b, box_pts)
        others = [fid for fid in frames if fid != bfid]
        colors = self._CORR_COLORS

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [1.4, 1.0]}
        )
        for i, fid in enumerate(others):
            wv, fx = frames[fid]
            ax_top.plot(
                wv,
                smooth(fx, box_pts),
                color=colors[i % len(colors)],
                lw=1.0,
                alpha=dim_alpha,
                zorder=2,
                label=f"{fid}",
            )
        ax_top.plot(
            wv_b,
            fx_b_s,
            color=bright_color,
            lw=2.5,
            alpha=1.0,
            zorder=5,
            label=f"{bfid}",
        )
        ax_top.set_xlim(*xlim)
        ax_top.set_xlabel(r"Wavelength [$\AA$]")
        ax_top.set_ylabel(r"Flux [$10^{-9}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]")
        ax_top.set_title(f"{visit}  -  all frames")
        ax_top.grid(True, alpha=0.5)
        ax_top.legend(fontsize=7, ncol=2, loc="upper right")

        band = (wv_b >= xlim[0]) & (wv_b <= xlim[1])
        xb = fx_b_s[band]
        for i, fid in enumerate(others):
            wv, fx = frames[fid]
            fx_s = smooth(fx, box_pts)
            if fx_s.shape != fx_b_s.shape:
                fx_s = np.interp(wv_b, wv, fx_s)
            y = fx_s[band]
            r = np.corrcoef(xb, y)[0, 1]
            ax_bot.scatter(
                xb,
                y,
                s=6,
                color=colors[i % len(colors)],
                alpha=0.5,
                label=f"{fid}  (r={r:.3f})",
            )
        lo, hi = min(xb.min(), 0), xb.max()
        ax_bot.plot([lo, hi], [lo, hi], "k--", lw=1.0, zorder=1, label="1:1")
        ax_bot.set_xlabel(f"frmid {bfid} flux")
        ax_bot.set_ylabel("other-frame flux")
        ax_bot.set_title("Correlation with brightest frame")
        ax_bot.legend(fontsize=7, ncol=2, loc="upper left")
        fig.suptitle(
            f"{self.planet.capitalize()} NUV Spectra with CUTE - {visit} ({tag})",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        suffix = "" if fitted else "_prefit"
        self._emit(fig, f"{visit}_brightness_correlation{suffix}.png")
        return fig

    def plot_flux_overlay(self):
        """Every visit's brightest-frame (fitted) flux on one axes."""
        visits = self._visit_labels()
        cmap = plt.colormaps.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(11, 5))
        plotted = 0
        for i, v in enumerate(visits):
            try:
                cc = self._find_csv(v)
            except FileNotFoundError as e:
                print(f"  {v}: skipped ({e})")
                continue
            d = np.genfromtxt(cc, delimiter=",", names=True, comments="#")
            nm = d.dtype.names
            w = np.asarray(d["wave"] if "wave" in nm else d[nm[0]], float)
            fl = np.asarray(d["flux"] if "flux" in nm else d[nm[1]], float)
            ax.plot(w, smooth(fl, self.BOX_PTS), color=cmap(i % 10), lw=1.4, label=v)
            plotted += 1
        if not plotted:
            print("  flux_overlay: nothing to plot")
            plt.close(fig)
            return None
        ax.set_xlim(self.wv_range)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
        ax.set_xlabel(r"Wavelength ($\AA$)")
        ax.set_ylabel(r"Flux ($10^{-9}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$)")
        ax.set_title(
            f"{self.planet.capitalize()} NUV brightest-frame flux - all visits"
        )
        ax.grid(True, ls="--", lw=0.6, alpha=0.6)
        ax.legend(fontsize=9, ncol=2, loc="upper left")
        fig.tight_layout()
        self._emit(fig, "brightest_flux_overlay.png")
        return fig, ax

    @staticmethod
    def _read_albedo_csv(path):
        """(wave_A, albedo, err) from an albedo.py CSV (all-comment '#' header,
        columns wavelength_A, albedo, albedo_err)."""
        a = np.atleast_2d(np.genfromtxt(path, delimiter=",", comments="#"))
        w = a[:, 0].astype(float)
        p = a[:, 1].astype(float)
        e = a[:, 2].astype(float) if a.shape[1] > 2 else np.zeros_like(w)
        return w, p, e

    def plot_albedo_overlay(self):
        """Every visit's albedo on one axes, read from the <visit>_albedo.csv files
        albedo.py writes to the sibling Albedo folder (run albedo mode, with
        SAVE=True, first)."""
        visits = self._visit_labels()
        cmap = plt.colormaps.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(11, 5))
        plotted = 0
        for i, v in enumerate(visits):
            path = self._find_albedo_csv(v)
            if path is None:
                print(f"  {v}: no albedo CSV found (run albedo mode first)")
                continue
            w, p, e = self._read_albedo_csv(path)
            ax.plot(w, p, color=cmap(i % 10), lw=1.6, label=v)
            ax.fill_between(
                w, np.clip(p - e, 0, None), p + e, color=cmap(i % 10), alpha=0.12, lw=0
            )
            plotted += 1
        if not plotted:
            print("  albedo_overlay: no albedo CSVs found (run albedo mode first)")
            plt.close(fig)
            return None
        ax.set_xlim(self.wv_range)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
        ax.set_xlabel(r"Wavelength ($\AA$)")
        ax.set_ylabel("Albedo  $p$")
        ax.set_ylim(bottom=0)
        ax.set_title(f"{self.planet.capitalize()} NUV albedo - all visits")
        ax.grid(True, ls="--", lw=0.6, alpha=0.6)
        ax.legend(fontsize=9, ncol=2, loc="upper left")
        fig.tight_layout()
        self._emit(fig, "brightest_albedo_overlay.png")
        return fig, ax

    # ------------------- albedo-vs-solar summary (4 panels) -------------------
    _METRIC_KEYS = (
        "integrated_cute_flux",
        "integrated_solar_flux",
        "band_avg_albedo",
        "albedo_std",
        "albedo_var",
    )

    @staticmethod
    def _read_albedo_metrics(path):
        """Parse the 'metrics: key=val; ...' comment line albedo.py writes into
        <visit>_albedo.csv. Returns a dict of the floats it finds (may be partial /
        empty); the caller decides whether to fall back to recomputing."""
        vals = {}
        with open(path) as fh:
            for line in fh:
                if not line.lstrip().startswith("#"):
                    break  # header is done
                if "metrics" not in line and "=" not in line:
                    continue
                for part in line.lstrip("# ").split(";"):
                    if "=" not in part:
                        continue
                    k, _, v = part.partition("=")
                    # drop any leading label like "metrics:" before the key name
                    k = k.strip().split()[-1] if k.strip() else ""
                    if k in Diagnostic._METRIC_KEYS:
                        try:
                            vals[k] = float(v)
                        except ValueError:
                            pass
        return vals

    def _albedo_engine(self):
        """An Albedo instance (save off) to recompute band metrics when a
        <visit>_albedo.csv is missing its metrics header. None if albedo.py can't
        be imported here."""
        try:
            from .albedo import Albedo
        except ImportError:
            try:
                from albedo import Albedo
            except Exception as e:
                print(f"  albedo engine unavailable ({e}); need albedo CSV metrics")
                return None
        try:
            return Albedo(
                planet=self.planet,
                output_dir=self.output_dir,
                obs_dir=self.obs_dir,
                csv_dir=self.csv_dir,
                sol_dir=self.sol_dir,
                wv_range=self.wv_range,
                save=False,
                brightest=self.brightest,
                skip=self.skip,
                earth_au=self.earth_au,
                sun_au=self.sun_au,
                phase_angle=self.phase_angle,
                slit_offsets=self.slit_offsets,
            )
        except Exception as e:
            print(f"  albedo engine could not start ({e})")
            return None

    def _band_metrics_all(self):
        """{visit: metrics dict} for every visit. Prefers the metrics albedo.py wrote
        into <visit>_albedo.csv (so nothing is recomputed); falls back to an Albedo
        instance for any visit whose CSV lacks the full metrics header."""
        visits = self._visit_labels()
        out = {}
        engine = None
        engine_tried = False
        for v in visits:
            m = None
            path = self._find_albedo_csv(v)
            if path is not None:
                parsed = self._read_albedo_metrics(path)
                if all(
                    k in parsed and np.isfinite(parsed[k]) for k in self._METRIC_KEYS
                ):
                    m = parsed
            if m is None:
                if not engine_tried:
                    engine = self._albedo_engine()
                    engine_tried = True
                if engine is not None:
                    try:
                        m = engine.band_scalars(v)
                    except Exception as e:
                        print(f"  {v}: band metrics unavailable ({e})")
                        m = None
            if m is not None:
                out[v] = m
        return out

    @staticmethod
    def _annotate(ax, x, y, label):
        if np.isfinite(x) and np.isfinite(y):
            ax.annotate(
                label, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points"
            )

    def plot_albedo_solar_summary(self):
        """Four-panel per-visit summary over wv_range:
          (1) integrated CUTE flux vs integrated solar flux, with a linear fit whose
              excluded visits come from FLUX_FIT_EXCLUDE (slope ~ band-avg albedo);
          (2) band-avg albedo vs integrated solar flux, with +/-1 sigma bars;
          (3) albedo variance across the band vs integrated solar flux;
          (4) band-avg albedo vs the planet's heliographic longitude (the panel that
              replaces the old albedo-vs-dust placeholder).
        All quantities are read from the albedo CSV metrics headers (recomputed via an
        Albedo instance only where a header is missing)."""
        metrics = self._band_metrics_all()
        if not metrics:
            print(
                "  albedo_solar_summary: no per-visit metrics "
                "(run albedo mode with SAVE=True first)"
            )
            return None
        visits = [v for v in self._visit_labels() if v in metrics]

        def arr(key):
            return np.array([metrics[v].get(key, np.nan) for v in visits], float)

        solar = arr("integrated_solar_flux")
        cute = arr("integrated_cute_flux")
        amean = arr("band_avg_albedo")
        astd = arr("albedo_std")
        avar = arr("albedo_var")
        lon = np.array([self.longitude.get(v, np.nan) for v in visits], float)

        # one consistent colour per visit across all four panels
        cmap = plt.cm.plasma
        n = len(visits)
        colors = {v: cmap(i / max(n - 1, 1)) for i, v in enumerate(visits)}
        if self.planet == "mars":
            figsize = (16, 9)
        figsize = (13, 9)
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        (ax1, ax2), (ax3, ax4) = axes

        # --- panel 1: CUTE flux vs solar flux (+ linear fit) ---
        for v, s, c in zip(visits, solar, cute):
            ax1.scatter(s, c, color=colors[v], s=60, edgecolor="k", lw=0.5, zorder=3)
            self._annotate(ax1, s, c, v)
        excl = set(self.FLUX_FIT_EXCLUDE.get(self.planet, []))
        fit_sel = np.array(
            [
                (v not in excl) and np.isfinite(s) and np.isfinite(c)
                for v, s, c in zip(visits, solar, cute)
            ]
        )
        if fit_sel.sum() >= 2:
            sx, cy = solar[fit_sel], cute[fit_sel]
            slope, intercept = np.polyfit(sx, cy, 1)
            r = np.corrcoef(sx, cy)[0, 1] if sx.size > 1 else np.nan
            xs = np.linspace(np.nanmin(solar), np.nanmax(solar), 100)
            excl_txt = f" (w/o {', '.join(sorted(excl))})" if excl else ""
            ax1.plot(
                xs,
                slope * xs + intercept,
                color="0.4",
                lw=1.5,
                zorder=1,
                label=f"linear fit{excl_txt}: slope={slope:.3f}, r={r:.2f}",
            )
            ax1.legend(loc="upper left", fontsize=9)
        ax1.set_xlabel("integrated solar flux (per visit)")
        ax1.set_ylabel("integrated CUTE flux (corrected)")
        ax1.set_title("CUTE flux vs solar flux")
        ax1.grid(True, ls="--", lw=0.5, alpha=0.5)

        # --- panel 2: band-avg albedo vs solar flux (+/-1 sigma) ---
        for v, s, a, e in zip(visits, solar, amean, astd):
            ax2.errorbar(
                s,
                a,
                yerr=e,
                fmt="o",
                color=colors[v],
                ms=7,
                ecolor="0.6",
                elinewidth=1.2,
                capsize=0,
                mec="k",
                mew=0.5,
                zorder=3,
            )
            self._annotate(ax2, s, a, v)
        ax2.errorbar(
            [],
            [],
            yerr=[],
            fmt="none",
            ecolor="0.6",
            elinewidth=1.2,
            label=r"$\pm1\sigma$",
        )
        ax2.legend(loc="upper left", fontsize=9)
        ax2.set_xlabel("integrated solar flux (per visit)")
        ax2.set_ylabel("band-avg albedo (per visit)")
        ax2.set_title("albedo vs solar flux")
        ax2.grid(True, ls="--", lw=0.5, alpha=0.5)

        # --- panel 3: albedo variance vs solar flux ---
        for v, s, va in zip(visits, solar, avar):
            ax3.scatter(s, va, color=colors[v], s=60, edgecolor="k", lw=0.5, zorder=3)
            self._annotate(ax3, s, va, v)
        ax3.set_xlabel("integrated solar flux (per visit)")
        ax3.set_ylabel("albedo variance across band (per visit)")
        ax3.set_title("albedo variance vs solar flux")
        ax3.grid(True, ls="--", lw=0.5, alpha=0.5)

        # --- panel 4: band-avg albedo vs planetary longitude ---
        if np.isfinite(lon).any():
            for v, l, a, e in zip(visits, lon, amean, astd):
                if not np.isfinite(l):
                    continue
                ax4.errorbar(
                    l,
                    a,
                    yerr=e,
                    fmt="o",
                    color=colors[v],
                    ms=7,
                    ecolor="0.6",
                    elinewidth=1.2,
                    capsize=0,
                    mec="k",
                    mew=0.5,
                    zorder=3,
                )
                self._annotate(ax4, l, a, v)
        else:
            ax4.text(
                0.5,
                0.5,
                "no longitude data\n(fill LONGITUDE in utilities.py\nor install sunpy)",
                ha="center",
                va="center",
                transform=ax4.transAxes,
                fontsize=10,
                color="0.4",
            )
        ax4.set_xlabel("planetary heliographic longitude (deg)")
        ax4.set_ylabel("band-avg albedo (per visit)")
        ax4.set_title("albedo vs longitude")
        ax4.grid(True, ls="--", lw=0.5, alpha=0.5)

        fig.suptitle(
            f"Wavelength Range: {self.wv_range[0]}–{self.wv_range[1]} Å", fontsize=14
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        self._emit(fig, "albedo_solar_summary.png")
        return fig, axes

    # ------------------------------ driver ------------------------------
    def run_diagnostic(self, which=None):
        """Make (and save when SAVE) the diagnostic plots in PLOTS, all into output_dir."""
        which = self.PLOTS if which is None else which
        print(
            f"{self.planet.capitalize()} diagnostics -> {self.output_dir}: "
            f"{', '.join(which)}"
        )
        for name in which:
            try:
                if name == "flux_dist":
                    self.plot_flux_dist()
                elif name == "leave_one_out":
                    self.plot_leave_one_out()
                elif name == "brightness_correlation":
                    for v in self._visit_labels():
                        self.plot_brightness_correlation(v, fitted=True)
                        self.plot_brightness_correlation(v, fitted=False)
                elif name == "flux_overlay":
                    self.plot_flux_overlay()
                elif name == "albedo_overlay":
                    self.plot_albedo_overlay()
                elif name == "albedo_solar_summary":
                    self.plot_albedo_solar_summary()
                else:
                    print(f"  unknown diagnostic {name!r}, skipping")
            except Exception as e:
                print(f"  {name}: failed ({type(e).__name__}: {e})")
        if not self.save:
            plt.show()


# Mars Subclass
class Mars(Diagnostic):
    def __init__(self):
        pass

    def run_mars(self):
        pass


# Uranus Subclass
class Uranus(Diagnostic):
    def __init__(self):
        pass

    def run_uranus(self):
        pass
