"""
Planetary dayglow for main.py (mode 'dayglow'), for all planets in the CUTE
solar-system campaign.

Dayglow = the planet's own NUV emission = F_CUTE minus the REFLECTED SUNLIGHT.
The reflected component is not just the raw solar spectrum -- it is the albedo-
weighted reflected solar model (reflected = p(lambda) * Phi(a) * f_slit * F_solar
_predicted), so a naive F_CUTE - F_solar would over-subtract wherever the albedo
is not 1 (e.g. Uranus, p ~ 0.5). The reflected model reuses the exact albedo
machinery in albedo.py, so this file is almost entirely a thin subclass of Albedo:
same file-finding, same solar handling / degrade / alignment, same plot layout
(per-visit PNG + grid PNG + frame-by-frame GIF) and CSVs -- only the quantity
computed and the labels differ.

    dayglow(lambda) = F_CUTE(lambda) - reflected_model(lambda)

Two subtraction modes (SUBTRACT_MODE):
    'albedo_model' (default) : reflected = p_fit(lambda) * Phi * f_slit * F_solar_pred
                               -- removes the full wavelength-dependent reflected
                               continuum, leaving the emission lines. Best for the
                               molecular analysis.
    'scale'                  : reflected = a * F_solar_pred, a single best-fit scale
                               over the band (the cute_mars2025 'subtraction' panel).

Inputs mirror albedo.py: the per-frame flux CSVs from subtraction.py (csv_dir) and
the per-visit solar spectra from sun_rotation.py (sol_dir). The same two settings
must hold as for albedo (subtraction.MEAN=False, FLUX_IS_NORMALIZED==NORMALIZE).

Flux units are CUTE's 1e-9 erg s^-1 cm^-2 A^-1, in whatever distance frame the
flux CSVs are in (normalized to 1 AU when FLUX_IS_NORMALIZED).

@author: joshua.sendgikoski@lasp.colorado.edu
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.animation import FuncAnimation, PillowWriter

# reuse everything albedo already implements (no written overlap for the heavy lifting)
try:
    from .albedo import (
        CUTE_UNIT,
        R_BODY_AU,
        W_TO_CGS,
        Albedo,
        _degrade_to_R,
        _lambert_phase,
        _xcorr_shift,
        logsmooth_albedo,
        mlr_albedo,
    )
except ImportError:
    from albedo import (
        CUTE_UNIT,
        R_BODY_AU,
        W_TO_CGS,
        Albedo,
        _degrade_to_R,
        _lambert_phase,
        _xcorr_shift,
        logsmooth_albedo,
        mlr_albedo,
    )


class Dayglow(Albedo):
    # ---- dayglow-specific knobs (everything else inherited from Albedo) ----
    SUBTRACT_MODE = (
        "albedo_model"  # 'albedo_model' (p(lambda)*solar) | 'scale' (a*solar)
    )
    SMOOTH_PX = 5  # light boxcar width (px) for the bold dayglow curve
    YMAX = None  # dayglow is +/- -> autoscale (set a float for +/-YMAX)
    DGLOW_COLOR = "#b5179e"  # single-panel colour
    _YLABEL = r"Dayglow flux (10$^{-9}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$)"

    # ----------------------- nan-aware smoothing helpers -----------------------
    @staticmethod
    def _boxsmooth(y, n):
        """Boxcar smooth that ignores NaNs (keeps NaN where the input was NaN)."""
        n = max(int(n) | 1, 1)
        if n <= 1:
            return np.asarray(y, float).copy()
        y = np.asarray(y, float)
        fin = np.isfinite(y)
        yy = np.where(fin, y, 0.0)
        w = fin.astype(float)
        k = np.ones(n) / n
        num = np.convolve(yy, k, mode="same")
        den = np.convolve(w, k, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, num / den, np.nan)
        out[~fin] = np.nan
        return out

    @staticmethod
    def _local_rms(resid, n):
        """Local RMS of a residual over an n-pixel window (NaN-aware)."""
        n = max(int(n) | 1, 3)
        r = np.asarray(resid, float)
        fin = np.isfinite(r)
        rr = np.where(fin, r, 0.0)
        w = fin.astype(float)
        k = np.ones(n) / n
        m2 = np.convolve(rr * rr, k, mode="same")
        den = np.convolve(w, k, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.sqrt(np.clip(np.where(den > 0, m2 / den, np.nan), 0, None))
        out[~fin] = np.nan
        return out

    # ----------------------------- dayglow curve -----------------------------
    def dayglow_curve(
        self, cute_csv, solar_file, earth_au, phase_angle=None, f_slit=None
    ):
        """
        Returns (cw, dglow_raw, shift_A, cw, dglow_smooth, dglow_err).

        Built in the SAME distance frame as the CUTE flux (see albedo.py). The
        reflected sunlight removed is the albedo-weighted solar model, so what is
        left is the planet's emission. Outside wv_range the result is NaN.
        """
        R_body_au = R_BODY_AU[self.planet]

        # --- CUTE flux CSV (native resolution; never degraded) ---
        d = np.genfromtxt(cute_csv, delimiter=",", names=True)
        nmn = d.dtype.names
        cw = np.asarray(d["wave"] if "wave" in nmn else d[nmn[0]], float)
        cf = np.asarray(d["flux"] if "flux" in nmn else d[nmn[1]], float)

        # --- solar spectrum -> predicted reflected flux IF p*Phi*f = 1 ---
        s = np.atleast_2d(np.genfromtxt(solar_file, delimiter=",", comments="#"))
        sw = s[:, 0].astype(float)
        has_1au = s.shape[1] > 2
        if self.FLUX_IS_NORMALIZED:
            solar_term = (s[:, 2] if has_1au else s[:, 1]).astype(float)  # 1 AU column
            dilution = R_body_au**2
        else:
            solar_term = s[:, 1].astype(float)  # at the planet
            dilution = (R_body_au / float(earth_au)) ** 2
        if str(self.SOLAR_WAVE_UNIT).lower().startswith("nm"):
            sw = sw * 10.0
        o = np.argsort(sw)
        sw, solar_term = sw[o], solar_term[o]
        solar_pred = solar_term * dilution * W_TO_CGS / CUTE_UNIT

        cute_m = cf
        solar_r = (
            _degrade_to_R(sw, solar_pred, self.R_HSRS, self.R_CUTE)
            if self.MATCH_RES
            else solar_pred
        )
        solar_on_cw = np.interp(cw, sw, solar_r)
        sh = 0.0
        if self.ALIGN:
            sh = _xcorr_shift(cw, cute_m, solar_on_cw, self.MAX_LAG_PIX)
            solar_on_cw = np.interp(cw - sh, cw, solar_on_cw)
        phase_f = (
            _lambert_phase(phase_angle)
            if (self.APPLY_PHASE and phase_angle is not None)
            else 1.0
        )
        fsl = f_slit if (f_slit is not None and f_slit > 0) else 1.0

        # --- reflected-sunlight model to remove ---
        band = self.wv_range
        if self.SUBTRACT_MODE == "scale":
            m = (
                (cw >= band[0])
                & (cw <= band[1])
                & np.isfinite(cute_m)
                & np.isfinite(solar_on_cw)
                & (solar_on_cw > 0)
            )
            a = (
                float(np.sum(cute_m[m] * solar_on_cw[m]) / np.sum(solar_on_cw[m] ** 2))
                if m.any()
                else 0.0
            )
            reflected = a * solar_on_cw
        else:  # 'albedo_model' -- reuse albedo.py's fit for p(lambda)
            if self.METHOD == "logsmooth":
                wfit, pfit, _efit, _i = logsmooth_albedo(
                    cw,
                    cute_m,
                    solar_on_cw,
                    phase=phase_f,
                    f_slit=fsl,
                    band=band,
                    R_alb=self.R_ALB,
                    med_A=self.MED_A,
                )
            else:
                wfit, pfit, _efit, _c, _m, _i = mlr_albedo(
                    cw,
                    cute_m,
                    solar_on_cw,
                    phase=phase_f,
                    f_slit=fsl,
                    band=band,
                    albedo_scale_A=self.ALBEDO_SCALE_A,
                    mgii_A=self.MGII_A,
                )
            p_on_cw = np.interp(cw, wfit, pfit)
            reflected = p_on_cw * phase_f * fsl * solar_on_cw

        dglow = cute_m - reflected
        inb = (cw >= band[0]) & (cw <= band[1])
        dglow = np.where(inb, dglow, np.nan)  # focus on the bandpass
        dsm = self._boxsmooth(dglow, self.SMOOTH_PX)  # bold curve
        derr = self._local_rms(dglow - dsm, self.SMOOTH_PX * 4)
        return cw, dglow, sh, cw, dsm, derr

    def _curve_for(self, visit):
        cc = self._find_csv(visit)
        sf = self._find_solar(visit)
        ea = self.earth_au.get(visit)
        if ea is None and not self.FLUX_IS_NORMALIZED:
            raise KeyError(f"no earth_au for {visit} (fill EARTH_AU in main.py)")
        return self.dayglow_curve(
            cc,
            sf,
            ea if ea is not None else 1.0,
            phase_angle=self.phase_angle.get(visit),
            f_slit=self._f_slit(visit),
        )

    # ------------------------------ plots -------------------------------
    def _draw(self, ax, visit, cw, draw_raw, sh, wsm, dsm, derr, color):
        ax.axhline(0, color="0.5", lw=0.8, alpha=0.6)
        ax.plot(cw, draw_raw, color=color, lw=0.7, alpha=0.30)  # raw residual
        ax.fill_between(wsm, dsm - derr, dsm + derr, color=color, alpha=0.20, lw=0)
        ax.plot(wsm, dsm, color=color, lw=1.4)  # smoothed dayglow
        pa = self.phase_angle.get(visit)
        ttl = visit if pa is None else f"{visit}  (a={pa:.1f} deg, shift {sh:+.1f} A)"
        ax.set_title(ttl, fontsize=9)
        ax.set_xlim(self.wv_range)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
        ax.grid(True, ls="--", lw=0.5, alpha=0.5)
        if self.YMAX and self.YMAX > 0:
            ax.set_ylim(-self.YMAX, self.YMAX)  # dayglow can be +/-

    def plot_dayglow(self, visit, cur):
        fig, ax = plt.subplots(figsize=(9, 5))
        self._draw(ax, visit, *cur, color=self.DGLOW_COLOR)
        ax.set_xlabel(r"Wavelength ($\AA$)")
        ax.set_ylabel(self._YLABEL)
        fig.suptitle(f"{self.planet.capitalize()} NUV dayglow - {visit}", fontsize=13)
        fig.tight_layout()
        if self.save:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, f"{visit}_dayglow.png")
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"Saved {path}")
            plt.close(fig)
        else:
            plt.show()
        return fig, ax

    def plot_grid(self, results):
        """results: {visit: (cw, dglow, sh, cw, dsm, derr)}."""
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
            axes[r, 0].set_ylabel("Dayglow flux", fontsize=9)
        fig.suptitle(
            f"{self.planet.capitalize()} NUV dayglow (brightest frames)", fontsize=15
        )
        if self.save:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, "dayglow_grid.png")
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"Saved {path}")
            plt.close(fig)
        else:
            plt.show()
        return fig, axes

    def save_csv(self, visit, cur):
        cw, dglow, sh, _wsm, dsm, derr = cur
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, f"{visit}_dayglow.csv")
        pa = self.phase_angle.get(visit)
        np.savetxt(
            path,
            np.column_stack([cw, dglow, dsm, derr]),
            delimiter=",",
            header=(
                f"{self.planet} {visit} dayglow = F_CUTE - reflected sunlight; "
                f"subtract_mode={self.SUBTRACT_MODE}; method={self.METHOD}; "
                f"phase_angle={pa}; solar shift {sh:+.2f} A; "
                f"normalized_input={self.FLUX_IS_NORMALIZED}; "
                f"flux 1e-9 erg/s/cm2/A; band {self.wv_range[0]}-{self.wv_range[1]} A\n"
                f"wavelength_A,dayglow,dayglow_smooth,dayglow_err"
            ),
            comments="# ",
            fmt="%.6e",
        )
        print(f"Saved {path}")
        return path

    # ----------------------- frame-by-frame dayglow GIF -----------------------
    def _frame_albedo_curves(self):
        """Override: one smoothed DAYGLOW curve per frame (name kept so the inherited
        _grid_gif_run drives it). {visit: [(frmid, dglow_smooth), ...]} + wave grid."""
        curves = {}
        wgrid = None
        for visit in self._visits():
            try:
                sf = self._find_solar(visit)
            except FileNotFoundError as e:
                print(
                    f"  {visit}: no solar spectrum, left out of the dayglow GIF ({e})"
                )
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
                    cw, _dg, _sh, _wsm, dsm, _derr = self.dayglow_curve(
                        p, sf, ea, phase_angle=pa, f_slit=fsl
                    )
                except Exception as e:
                    print(f"    {visit} frmid {fid}: dayglow failed ({e})")
                    continue
                frames.append((fid, dsm))
                wgrid = cw
            if frames:
                curves[visit] = frames
        return wgrid, curves

    def _grid_gif(self, wgrid, curves, fps=2):
        """Frame-by-frame dayglow animation (same layout as the albedo GIF)."""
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
            ylim = (-self.YMAX, self.YMAX)
        else:
            amax = max(np.nanmax(np.abs(pf)) for v in visits for _, pf in curves[v])
            amax = amax if np.isfinite(amax) and amax > 0 else 1.0
            ylim = (-1.15 * amax, 1.15 * amax)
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
            f"{self.planet.capitalize()} NUV dayglow ({self.wv_range[0]}-{self.wv_range[1]} "
            + r"$\mathrm{\AA}$)"
        )

        def draw(i):
            for ax, v in zip(axf, visits):
                ax.clear()
                frames = curves[v]
                fid, pf = frames[min(i, len(frames) - 1)]
                ax.axhline(0, color="0.5", lw=0.7, alpha=0.6)
                ax.plot(wgrid, pf, color=colors[v], lw=1.4)
                ax.set_xlim(self.wv_range)
                ax.set_ylim(ylim)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
                ax.set_xlabel(r"Wavelength ($\AA$)", fontsize=9)
                ax.set_ylabel("Dayglow flux", fontsize=8)
                ax.set_title(f"{v} frmid {fid}", fontsize=9)
                ax.grid(True, ls="--", lw=0.4, alpha=0.5)

        anim = FuncAnimation(fig, draw, frames=n_anim, interval=1000 / fps)
        os.makedirs(self.output_dir, exist_ok=True)
        out = os.path.join(self.output_dir, "dayglow_grid.gif")
        anim.save(out, writer=PillowWriter(fps=fps))
        plt.close(fig)
        print(f"Saved {out}")

    # -------------------------------- driver --------------------------------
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
            f"{self.planet.capitalize()} dayglow: {len(visits)} visit(s); "
            f"subtract_mode={self.SUBTRACT_MODE}; normalized_input={self.FLUX_IS_NORMALIZED}"
        )
        results = {}
        bar = tqdm(
            total=len(visits), desc=f"{self.planet.capitalize()} dayglow", unit="visit"
        )
        for visit in visits:
            try:
                cur = self._curve_for(visit)
            except (FileNotFoundError, KeyError) as e:
                tqdm.write(f"  {visit}: skipped ({e})")
                bar.update(1)
                continue
            results[visit] = cur
            cw, dglow, sh, _wsm, dsm, _derr = cur
            tqdm.write(
                f"  {visit}: solar shift {sh:+.2f} A, "
                f"peak dayglow = {np.nanmax(dsm):.4g}, rms = {np.nanstd(dglow):.4g}"
            )
            if self.save:
                self.save_csv(visit, cur)
                self.plot_dayglow(visit, cur)
            bar.update(1)
        bar.close()
        if results:
            self.plot_grid(results)
        if self.save:
            self._grid_gif_run()  # frame-by-frame dayglow animation
        return results
