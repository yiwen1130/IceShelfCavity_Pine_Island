"""
Diagnostics for a 2-D cavity run: is it drifting, where is the grid-scale noise,
is the water column statically unstable, and how cold/fresh is the water at the ice?

    python3 diagnose_run.py <simname> --dir <run folder> [--geometry data/pineislandbath.csv]

Writes <dir>/<simname>_diagnostics.png and prints a short summary.
"""
import os
import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("simname")
ap.add_argument("--dir", default="output")
ap.add_argument("--geometry", default="data/pineislandbath.csv")
ap.add_argument("--last_days", type=float, default=5.0, help="window for time-averaged noise maps")
args = ap.parse_args()

# Model constants (LinearEquationOfState() defaults and the melt liquidus)
g, alphaT, betaS = 9.80665, 1.67e-4, 7.80e-4
lam1, lam2, lam3 = -5.73e-2, 8.32e-2, 7.61e-4

ds = xr.open_dataset(os.path.join(args.dir, f"{args.simname}.nc"), decode_times=False)
ds = ds.squeeze(drop=True)
geo = pd.read_csv(args.geometry)
gx, gtop, gbot = geo["x_km"].values * 1e3, geo["topo"].values, geo["bathy"].values

def dims(da):
    xn = [d for d in da.dims if d.startswith("x")][0]
    zn = [d for d in da.dims if d.startswith("z")][0]
    return xn, zn

def arr(name, it):
    """Field `name` at time index it as a (nz, nx) array, plus its x, z coordinates."""
    da = ds[name]
    xn, zn = dims(da)
    da = da.isel(time=it).transpose(zn, xn)
    return da.values.astype(float), da[xn].values, da[zn].values

def water_mask(x, z):
    top = np.interp(x, gx, gtop)
    bot = np.interp(x, gx, gbot)
    return (z[:, None] < top[None, :]) & (z[:, None] > bot[None, :]), top

def noise_ratio(w, wet):
    """Fraction of w variance at the 2Δx (column-to-column) scale, per column.
    0 = smooth in x, 1 = pure checkerboard. Uses only cells wet in all 3 columns."""
    hp = np.full_like(w, np.nan)
    ok = wet[:, :-2] & wet[:, 1:-1] & wet[:, 2:]
    sm = (w[:, :-2] + 2 * w[:, 1:-1] + w[:, 2:]) / 4
    hp[:, 1:-1] = np.where(ok, w[:, 1:-1] - sm, np.nan)
    ww = np.where(ok, w[:, 1:-1], np.nan)
    r = np.full(w.shape[1], np.nan)
    r[1:-1] = np.nansum(hp[:, 1:-1] ** 2, axis=0) / np.maximum(np.nansum(ww ** 2, axis=0), 1e-30)
    return r

def n2(T, S, z, wet):
    """N² = db/dz between cell centres; NaN where either cell is not water."""
    b = g * (alphaT * T - betaS * S)
    dz = np.diff(z)[:, None]
    N2 = np.diff(b, axis=0) / dz
    ok = wet[:-1] & wet[1:]
    return np.where(ok, N2, np.nan)

def top_cell(a, wet):
    """Value in the highest water cell of each column (the ice-adjacent cell)."""
    nz, nx = wet.shape
    k = np.where(wet.any(axis=0), nz - 1 - np.argmax(wet[::-1, :], axis=0), -1)
    out = np.array([a[k[i], i] if k[i] >= 0 else np.nan for i in range(nx)])
    return out, k

t = ds["time"].values / 86400.0
nt = len(t)

# --- time series -------------------------------------------------------------------
wmax, umax, Tm, Sm, unstab = (np.zeros(nt) for _ in range(5))
T0, x_c, z_c = arr("T", 0)
wet_c, top_c = water_mask(x_c, z_c)
w0, x_w, z_w = arr("w", 0)
wet_w, _ = water_mask(x_w, z_w)
u0, x_u, z_u = arr("u", 0)
wet_u, _ = water_mask(x_u, z_u)
hov = np.full((nt, len(x_w)), np.nan)
for it in range(nt):
    T, _, _ = arr("T", it); S, _, _ = arr("S", it)
    w, _, _ = arr("w", it); u, _, _ = arr("u", it)
    wmax[it] = np.nanmax(np.abs(np.where(wet_w, w, np.nan)))
    umax[it] = np.nanmax(np.abs(np.where(wet_u, u, np.nan)))
    Tm[it] = np.nanmean(np.where(wet_c, T, np.nan))
    Sm[it] = np.nanmean(np.where(wet_c, S, np.nan))
    N2 = n2(T, S, z_c, wet_c)
    unstab[it] = np.nanmean(N2 < -1e-8) * 100 if np.isfinite(N2).any() else np.nan
    hov[it] = noise_ratio(w, wet_w)

# --- last-window and last-snapshot fields -------------------------------------------
sel = t >= t[-1] - args.last_days
noise_x = np.nanmean(hov[sel], axis=0)
T, _, _ = arr("T", nt - 1); S, _, _ = arr("S", nt - 1)
N2 = n2(T, S, z_c, wet_c)
Ttop, ktop = top_cell(T, wet_c)
Stop, _ = top_cell(S, wet_c)
ztop = np.array([z_c[k] if k >= 0 else np.nan for k in ktop])
drive = Ttop - (lam1 * Stop + lam2 + lam3 * ztop)
pond = np.maximum.accumulate(np.nan_to_num(top_c, nan=-1e9)) - top_c > 1.0   # base below the plume path

# --- figure ----------------------------------------------------------------------------
xk = x_c / 1e3
fig, ax = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
a = ax[0, 0]; a.plot(t, wmax, label="max|w|"); a.plot(t, umax, label="max|u|")
a.set_xlabel("day"); a.set_ylabel("m/s"); a.legend(); a.set_title("1. Is it still growing?")
a = ax[0, 1]; a.plot(t, Tm - Tm[0], label="mean T − T(0) [°C]"); a.plot(t, Sm - Sm[0], label="mean S − S(0) [psu]")
a2 = a.twinx(); a2.plot(t, unstab, "k:", label="% cells N² < 0"); a2.set_ylabel("% statically unstable")
a.set_xlabel("day"); a.legend(loc="upper left"); a2.legend(loc="lower right"); a.set_title("2. Drift and static instability")
a = ax[1, 0]
for xi, p in zip(xk, pond):
    if p: a.axvspan(xi - 0.05, xi + 0.05, color="0.85", lw=0)
a.plot(x_w / 1e3, noise_x, "C3"); a.set_ylim(0, 1)
a.set_xlabel("km"); a.set_ylabel("2Δx share of w variance"); a.set_title(f"3. Grid-scale noise (last {args.last_days:g} d; grey = ice-base ponds)")
a = ax[1, 1]
pc = a.pcolormesh(x_w / 1e3, t, hov, vmin=0, vmax=1, cmap="magma", shading="auto")
fig.colorbar(pc, ax=a, label="2Δx share"); a.set_xlabel("km"); a.set_ylabel("day"); a.set_title("4. When and where the stripes start")
a = ax[2, 0]
for xi, p in zip(xk, pond):
    if p: a.axvspan(xi - 0.05, xi + 0.05, color="0.85", lw=0)
a.plot(xk, drive, "C0"); a.axhline(0, color="k", lw=0.8)
a.set_xlabel("km"); a.set_ylabel("T − T_f at the ice (°C)"); a.set_title("5. Thermal driving in the ice-adjacent cell (last time)")
a = ax[2, 1]
zm = 0.5 * (z_c[1:] + z_c[:-1])
pc = a.pcolormesh(xk, zm, np.where(N2 < 0, N2, np.nan), cmap="Blues_r", shading="auto")
a.plot(xk, top_c, "k", lw=0.8); a.plot(xk, np.interp(x_c, gx, gbot), "k", lw=0.8)
fig.colorbar(pc, ax=a, label="N² < 0 (s⁻²)"); a.set_xlabel("km"); a.set_ylabel("z (m)"); a.set_title("6. Statically unstable cells (last time)")
out = os.path.join(args.dir, f"{args.simname}_diagnostics.png")
fig.savefig(out, dpi=130)

# --- summary -----------------------------------------------------------------------------
n = max(1, int(sel.sum()))
print(f"wrote {out}")
print(f"days {t[0]:.1f}–{t[-1]:.1f}, {nt} snapshots")
print(f"max|w| first/last-window mean: {wmax[:n].mean():.3g} / {wmax[sel].mean():.3g} m/s")
print(f"mean T drift {Tm[-1]-Tm[0]:+.3f} °C, mean S drift {Sm[-1]-Sm[0]:+.3f} psu")
print(f"statically unstable cells (last): {unstab[-1]:.2f} %")
print(f"2Δx noise share: median {np.nanmedian(noise_x):.2f}, in ponds {np.nanmean(noise_x[pond[:len(noise_x)]] if len(noise_x)==len(pond) else np.nan):.2f}")
print(f"thermal driving at ice: min {np.nanmin(drive):.2f} °C, in ponds {np.nanmean(drive[pond]):.2f} °C, elsewhere {np.nanmean(drive[~pond]):.2f} °C")