"""Figures of Sect. 3 of RTN-129 illustrating TURBO-GP on a real LSSTCam visit.

The visit (2025052000348, z band, 163 661 sources; data/rubin_visit_2025052000348.npz:
float32 u, v in degrees on the tangent plane, du, dv and their errors du_err, dv_err
in mas) is the one used by the interactive slides https://pfleget.github.io/treegp/.
One component of the residual field is modeled with treegp exactly as in the paper
(10 000 random training sources, seed 1234; TURBO-GP: 20" pixels, +-0.3 deg, Hann
window of radius 0.278 deg with the "auto" anisotropy, S/N threshold 2.5; L21:
anisotropic von Karman kernel fitted to the 21 x 21 correlation map) and the
intermediate products are drawn:

  figures/turbogp_kernel.pdf   the kernel: measured 2-pcf, L21 fit and its residual
                               (top), raw 20" map x window, Fourier power with the
                               kept modes, cleaned map = the TURBO-GP kernel (bottom)
  figures/turbogp_matvec.pdf   the four steps of C y (Eq. 12) on the whole visit
  figures/turbogp_cg.pdf       the conjugate-gradient solve: relative residual with
                               and without the Jacobi preconditioner, and the mean
                               field after 1, 3, 10, 30 iterations and at convergence

The L21 fit is slow (10-25 min per component, bootstrap); its result is cached in
data/cache_l21.pkl (delete it to refit, or --no-l21 to leave the top row of the
kernel figure out). Everything else runs in about a minute.

Usage: python3 make_turbogp_figures.py [--data PATH] [--component u|v]
                                       [--no-l21] [--out DIR]
"""

import argparse
import os
import pickle
import time
import warnings

import matplotlib
import numpy as np
import treegp
from matplotlib import pyplot as plt
from scipy.sparse.linalg import LinearOperator, cg
from treegp.empirical_2pcf import _apod, _corr2power, _power2corr, _threshold

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "data", "rubin_visit_2025052000348.npz")
CACHE_L21 = os.path.join(HERE, "data", "cache_l21.pkl")
FIG_DIR = os.path.join(HERE, "..", "figures")
DATA_KEYS = ("u", "v", "du", "dv", "du_err", "dv_err")

N_TRAIN = 10000
SEED = 1234
PIXEL = 20.0 / 3600.0  # deg
MAX_SEP = 0.3  # deg
APOD_RADIUS = 0.278  # deg
WINDOW = "hann"
THRESHOLD = 2.5
CG_SNAPSHOTS = [1, 3, 10, 30]  # plus the final iterate
DS = 8  # block averaging of the full-grid images for display
ZOOM_DEG = 0.2  # side of the zoom on the grid in the matvec figure

# blue / orange pair (pal2 of the astro-jolie-plot skill), colour-blind safe
BLUE = "#219ebc"
ORANGE = "#e08a00"
CMAP = "seismic"  # diverging, white at zero

# "paper" style of the astro-jolie-plot skill: serif, CM math, grey 4-sided
# frame with inward major and minor ticks, no legend frame
PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "0.55",
    "axes.labelcolor": "0.15",
    "axes.titlesize": 8,
    "text.color": "0.15",
    "xtick.color": "0.55",
    "ytick.color": "0.55",
    "xtick.labelcolor": "0.18",
    "ytick.labelcolor": "0.18",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "legend.frameon": False,
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
}
plt.rcParams.update(PAPER_STYLE)


def load_visit(path):
    """Read the visit from the compact npz or from the original pickle."""
    if path.endswith(".npz"):
        with np.load(path) as z:
            D = {k: z[k] for k in z.files}
    else:
        with open(path, "rb") as f:
            D = pickle.load(f)
    out = {k: np.asarray(D[k], float) for k in DATA_KEYS}
    out["visit"] = str(D["visit"])
    out["band"] = str(D["band"])
    return out


def fit_l21(X, y, yerr, train):
    """L21 anisotropic von Karman fit on the training sample (slow)."""
    gpl = treegp.GPInterpolation(
        kernel="15**2 * AnisotropicVonKarman(invLam=array([[1./0.8**2,0],[0,1./0.8**2]]))",
        optimizer="anisotropic",
        normalize=True,
        nbins=21,
        min_sep=None,
        max_sep=MAX_SEP,
        p0=[0.3, 0.0, 0.0],
    )
    gpl.initialize(X[train], y[train], y_err=yerr[train])
    t0 = time.time()
    gpl.solve()
    t_fit = time.time() - t0
    o2 = gpl._optimizer
    n2 = int(np.sqrt(len(o2._2pcf)))
    vk = dict(
        n=n2,
        lag=((np.arange(n2) - n2 // 2) * (2 * MAX_SEP / n2)).tolist(),
        measured=np.asarray(o2._2pcf).reshape(n2, n2).tolist(),
        fit=np.asarray(o2._2pcf_fit).reshape(n2, n2).tolist(),
        kernel=str(gpl.kernel),
        t_fit=t_fit,
    )
    return dict(vk=vk, vk_info={})


def cg_history(eng, y, yerr, precond=True):
    """Re-run the engine's conjugate gradient, recording the relative
    residual at every iteration and the iterates at a few of them."""
    w = eng._w_train
    noise = yerr**2
    n = len(y)

    def matvec(v):
        field = (w.T @ v).reshape(eng._ny, eng._nx)
        return w @ eng._convolve(field).ravel() + noise * v

    op = LinearOperator((n, n), matvec=matvec, dtype=float)
    M = None
    if precond:
        d = 1.0 / (eng.xi0_eff + noise)
        M = LinearOperator((n, n), matvec=lambda v: d * v, dtype=float)
    yn = np.linalg.norm(y)
    hist = [1.0]
    snaps = {}

    def callback(xk):
        k = len(hist)
        hist.append(float(np.linalg.norm(y - matvec(xk)) / yn))
        if k in CG_SNAPSHOTS:
            snaps[k] = xk.copy()

    alpha, _ = cg(
        op,
        y,
        rtol=eng.cg_rtol,
        atol=0.0,
        maxiter=eng.cg_maxiter,
        M=M,
        callback=callback,
    )
    snaps[len(hist) - 1] = alpha.copy()
    return np.array(hist), snaps


def block_mean(img, ds):
    """Average an image over ds x ds blocks (the remainder is dropped)."""
    ny, nx = ((s // ds) * ds for s in img.shape)
    return img[:ny, :nx].reshape(ny // ds, ds, nx // ds, ds).mean(axis=(1, 3))


def heat(ax, img, extent, zmax, title, cmap=CMAP, cbar_label=None, zmin=None):
    """Image with the origin at the bottom, symmetric diverging scale by default."""
    im = ax.imshow(
        img,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=-zmax if zmin is None else zmin,
        vmax=zmax,
        interpolation="nearest",
        rasterized=True,
        aspect="equal",
    )
    ax.set_title(title)
    if cbar_label is not None:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(cbar_label)
        cb.ax.tick_params(labelsize=6)
    return im


def lag_extent(lag):
    d = lag[1] - lag[0]
    return [lag[0] - d / 2, lag[-1] + d / 2, lag[0] - d / 2, lag[-1] + d / 2]


def fig_kernel(opt, l21, comp, out):
    """The kernel: measured 2-pcf, L21 fit, residual; raw map x window, power, cleaned."""
    npix, pix = opt.npix, opt.pixel_size
    lag = (np.arange(npix) - npix // 2) * pix
    raw, clean = opt._xi, opt._xi_clean
    g1, g2 = opt._apod_g_applied
    window = _apod(raw, r_max=APOD_RADIUS / pix, window=WINDOW, g1=g1, g2=g2)
    pk = _corr2power(raw * window)
    pk_kept = _threshold(pk, n_sigma=THRESHOLD)
    kept = pk_kept > 0
    assert np.allclose(_power2corr(pk_kept), clean, atol=1e-6 * np.abs(clean).max())
    nz = pk[pk != 0]
    hml = np.percentile(nz, (16.0, 50.0, 84.0))
    thresh = hml[1] + THRESHOLD * 0.5 * (hml[2] - hml[0])
    zmax = 1.1 * np.abs(clean).max()  # the raw map has noisier pixels
    print(
        f"kernel figure ({comp}): raw xi(0) {raw[npix // 2, npix // 2]:.1f}, cleaned xi(0) "
        f"{clean[npix // 2, npix // 2]:.1f} mas^2; window g = ({g1:.3f}, {g2:.3f}); "
        f"threshold {thresh:.1f} mas^2 deg^2 (median {hml[1]:.1f}); kept {kept.sum()} of "
        f"{pk.size} modes of the half spectrum ({npix} x {pk.shape[1]})"
    )

    nrow = 2 if l21 else 1
    fig, axes = plt.subplots(
        nrow, 3, figsize=(7.2, 2.35 * nrow), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    unit = r"$\xi$ (mas$^2$)"
    if l21:
        vk = l21["vk"]
        lag21 = np.asarray(vk["lag"])
        meas, fit = np.asarray(vk["measured"]), np.asarray(vk["fit"])
        ext21 = lag_extent(lag21)
        z21 = np.abs(meas).max()
        heat(
            axes[0, 0],
            meas,
            ext21,
            z21,
            r"(a) measured $\xi$, $21\times21$ map (L21)",
            cbar_label=unit,
        )
        heat(
            axes[0, 1],
            fit,
            ext21,
            z21,
            "(b) L21: anisotropic von Kármán fit",
            cbar_label=unit,
        )
        heat(
            axes[0, 2],
            meas - fit,
            ext21,
            z21 / 3,
            "(c) measured $-$ fit",
            cbar_label=unit,
        )
        print(
            f"  L21 kernel: {vk['kernel']}; rms of measured - fit {np.std(meas - fit):.1f} mas^2, "
            f"max |measured - fit| {np.abs(meas - fit).max():.1f} mas^2 (fit {vk['t_fit']:.0f} s)"
        )
    ext = lag_extent(lag)
    r = nrow - 1
    heat(
        axes[r, 0],
        raw * window,
        ext,
        zmax,
        "(d) measured $\\xi$, $20''$ pixels, $\\times$ window",
        cbar_label=unit,
    )
    # low-frequency part of the half spectrum (k_u >= 0): log power, kept modes outlined
    q = npix // 4
    rows = slice(npix // 2 - q, npix // 2 + q)
    lp = np.log10(1.0 + np.abs(pk[rows, :q]))
    ku = np.arange(q) / (npix * pix)
    kv = (np.arange(-q, q)) / (npix * pix)
    dk = 1.0 / (npix * pix)
    ext_k = [ku[0] - dk / 2, ku[-1] + dk / 2, kv[0] - dk / 2, kv[-1] + dk / 2]
    im = axes[r, 1].imshow(
        lp,
        origin="lower",
        extent=ext_k,
        cmap="Blues",
        vmin=0,
        vmax=lp.max(),
        aspect="auto",
        interpolation="nearest",
        rasterized=True,
    )
    axes[r, 1].contour(
        ku,
        kv,
        kept[rows, :q].astype(float),
        levels=[0.5],
        colors=ORANGE,
        linewidths=0.9,
    )
    axes[r, 1].set_title(f"(e) Fourier power, {kept.sum()} modes kept (outlined)")
    axes[r, 1].set_xlabel(r"$k_u$ (deg$^{-1}$)")
    axes[r, 1].set_ylabel(r"$k_v$ (deg$^{-1}$)")
    cb = plt.colorbar(im, ax=axes[r, 1], fraction=0.046, pad=0.03)
    cb.set_label(r"$\log_{10}(1 + |\hat P_k|)$ (mas$^2$ deg$^2$)")
    cb.ax.tick_params(labelsize=6)
    heat(
        axes[r, 2],
        clean,
        ext,
        zmax,
        r"(f) cleaned $\xi$ = the TURBO-GP kernel",
        cbar_label=unit,
    )
    for ax in axes.ravel():
        if ax is not axes[r, 1]:
            ax.set_xlabel(r"$\Delta u$ (deg)")
            ax.set_ylabel(r"$\Delta v$ (deg)")
    path = os.path.join(out, "turbogp_kernel.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("  wrote", path)


def fig_matvec(eng, X, y, sig, comp, out):
    """The four steps of C y: spread on the grid, convolve, read back, add the noise;
    then the same steps applied to alpha, which give y back."""
    w = eng._w_train
    t0 = time.time()
    img = (w.T @ y).reshape(eng._ny, eng._nx)
    fld = eng._convolve(img)
    Ky = w @ fld.ravel()
    Cy = Ky + sig**2 * y
    dt = time.time() - t0
    h, x0, y0 = eng.h, eng._x0, eng._y0
    ks = eng._kernel_image.shape[0]
    print(
        f"matvec figure ({comp}): grid {eng._nx} x {eng._ny} nodes of {h * 3600:.0f}'', padded FFT "
        f"{eng._lx} x {eng._ly}, kernel image {ks} x {ks}; C y in {dt * 1e3:.0f} ms; "
        f"|y| max {np.abs(y).max():.0f} mas, |K y| max {np.abs(Ky).max():.3g} mas^3, "
        f"|D y| max {np.abs(sig**2 * y).max():.3g} mas^3"
    )

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), constrained_layout=True)
    # (a) zoom on the grid around the field centre: W^T y and the stars
    nz = int(round(ZOOM_DEG / h))
    cx, cy = 0.5 * (X[:, 0].min() + X[:, 0].max()), 0.5 * (
        X[:, 1].min() + X[:, 1].max()
    )
    ix0 = int(round((cx - x0) / h)) - nz // 2
    iy0 = int(round((cy - y0) / h)) - nz // 2
    zoom = img[iy0 : iy0 + nz, ix0 : ix0 + nz]
    ext = [
        x0 + (ix0 - 0.5) * h,
        x0 + (ix0 + nz - 0.5) * h,
        y0 + (iy0 - 0.5) * h,
        y0 + (iy0 + nz - 0.5) * h,
    ]
    inside = (
        (X[:, 0] > ext[0])
        & (X[:, 0] < ext[1])
        & (X[:, 1] > ext[2])
        & (X[:, 1] < ext[3])
    )
    zv = np.percentile(np.abs(y), 99)
    heat(
        axes[0, 0],
        zoom,
        ext,
        zv,
        f"(a) step 1: $\\mathbf{{W}}^T\\mathbf{{y}}$, {ZOOM_DEG}° zoom ({inside.sum()} stars)",
        cbar_label=r"$\mathbf{W}^T\mathbf{y}$ (mas)",
    )
    axes[0, 0].scatter(
        X[inside, 0],
        X[inside, 1],
        s=9,
        facecolors="none",
        edgecolors="k",
        linewidths=0.4,
        rasterized=True,
    )
    axes[0, 0].set_xlabel(r"$u$ (deg)")
    axes[0, 0].set_ylabel(r"$v$ (deg)")
    print(
        f"  zoom: {nz} x {nz} nodes, {inside.sum()} training stars, {np.count_nonzero(zoom)} non-zero nodes"
    )
    # (b) the kernel image
    kimg = eng._kernel_image
    extk = [
        -(ks // 2 + 0.5) * h,
        (ks // 2 + 0.5) * h,
        -(ks // 2 + 0.5) * h,
        (ks // 2 + 0.5) * h,
    ]
    heat(
        axes[0, 1],
        kimg,
        extk,
        np.abs(kimg).max(),
        f"(b) kernel image $\\kappa$ ({ks}$\\times${ks} nodes of {h * 3600:.0f}$''$)",
        cbar_label=r"$\kappa$ (mas$^2$)",
    )
    axes[0, 1].set_xlabel(r"$\Delta u$ (deg)")
    axes[0, 1].set_ylabel(r"$\Delta v$ (deg)")
    # (c) the convolution over the whole field
    disp = block_mean(fld, DS) / 1e3
    extf = [
        x0 - h / 2,
        x0 + (disp.shape[1] * DS - 0.5) * h,
        y0 - h / 2,
        y0 + (disp.shape[0] * DS - 0.5) * h,
    ]
    zf = np.percentile(np.abs(Ky), 99.5) / 1e3
    heat(
        axes[0, 2],
        disp,
        extf,
        zf,
        f"(c) step 2: $\\kappa * \\mathbf{{W}}^T\\mathbf{{y}}$, whole grid ({DS}$\\times${DS} mean)",
        cbar_label=r"$\kappa * \mathbf{W}^T\mathbf{y}$ ($10^3$ mas$^3$)",
    )
    axes[0, 2].set_xlabel(r"$u$ (deg)")
    axes[0, 2].set_ylabel(r"$v$ (deg)")
    axes[0, 2].add_patch(
        plt.Rectangle(
            (ext[0], ext[2]),
            ext[1] - ext[0],
            ext[3] - ext[2],
            fill=False,
            ec="k",
            lw=0.6,
        )
    )
    # (d) read back at the stars and add the noise term
    sc = axes[1, 0].scatter(
        X[:, 0],
        X[:, 1],
        c=Cy / 1e3,
        s=1.2,
        cmap=CMAP,
        vmin=-zf,
        vmax=zf,
        linewidths=0,
        rasterized=True,
    )
    axes[1, 0].set_title(r"(d) steps 3-4: read back + noise = $\mathbf{C}\mathbf{y}$")
    axes[1, 0].set_xlabel(r"$u$ (deg)")
    axes[1, 0].set_ylabel(r"$v$ (deg)")
    axes[1, 0].set_aspect("equal")
    axes[1, 0].set_xlim(extf[0], extf[1])
    axes[1, 0].set_ylim(extf[2], extf[3])
    cb = plt.colorbar(sc, ax=axes[1, 0], fraction=0.046, pad=0.03)
    cb.set_label(r"$\mathbf{C}\mathbf{y}$ ($10^3$ mas$^3$)")
    cb.ax.tick_params(labelsize=6)
    # (e) the same four steps applied to alpha give the data back; (f) the data
    alpha = eng._alpha
    Ca = (
        w @ eng._convolve((w.T @ alpha).reshape(eng._ny, eng._nx)).ravel()
        + sig**2 * alpha
    )
    print(
        f"  C alpha vs y: max |C alpha - y| {np.abs(Ca - y).max():.2e} mas, "
        f"relative rms {np.linalg.norm(Ca - y) / np.linalg.norm(y):.1e}"
    )
    for ax, vals, title, lab in (
        (
            axes[1, 1],
            Ca,
            r"(e) the same steps on $\boldsymbol{\alpha}$: $\mathbf{C}\boldsymbol{\alpha}$",
            r"$\mathbf{C}\boldsymbol{\alpha}$ (mas)",
        ),
        (
            axes[1, 2],
            y,
            r"(f) the data $\mathbf{y}$: equal to (e) within $10^{-7}$",
            r"$\mathbf{y}$ (mas)",
        ),
    ):
        sc = ax.scatter(
            X[:, 0],
            X[:, 1],
            c=vals,
            s=1.2,
            cmap=CMAP,
            vmin=-zv,
            vmax=zv,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(title)
        ax.set_xlabel(r"$u$ (deg)")
        ax.set_ylabel(r"$v$ (deg)")
        ax.set_aspect("equal")
        ax.set_xlim(extf[0], extf[1])
        ax.set_ylim(extf[2], extf[3])
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(lab)
        cb.ax.tick_params(labelsize=6)
    path = os.path.join(out, "turbogp_matvec.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("  wrote", path)


def fig_cg(eng, y, sig, comp, out):
    """Conjugate gradient: residual history and mean-field snapshots."""
    t0 = time.time()
    hist_pre, snaps = cg_history(eng, y, sig, precond=True)
    t_pre = time.time() - t0
    hist_nopre, _ = cg_history(eng, y, sig, precond=False)
    n_pre, n_nopre = len(hist_pre) - 1, len(hist_nopre) - 1
    print(
        f"cg figure ({comp}): {n_pre} iterations with the Jacobi preconditioner ({t_pre:.1f} s, "
        f"{t_pre / n_pre / 2 * 1e3:.0f} ms per iteration once the extra product recorded "
        f"per iteration is discounted), {n_nopre} without; rtol {eng.cg_rtol:g}; "
        f"treegp's own solve took {eng.n_iterations} iterations"
    )
    h, x0, y0 = eng.h, eng._x0, eng._y0
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.semilogy(
        np.arange(len(hist_pre)),
        hist_pre,
        color=BLUE,
        lw=1.2,
        label=f"Jacobi preconditioner ({n_pre} it.)",
    )
    ax.semilogy(
        np.arange(len(hist_nopre)),
        hist_nopre,
        color=ORANGE,
        lw=1.2,
        label=f"no preconditioner ({n_nopre} it.)",
    )
    ax.axhline(eng.cg_rtol, color="k", lw=0.5, ls="--")
    for k in CG_SNAPSHOTS:
        ax.plot(k, hist_pre[k], "o", color="k", ms=3.5, mec="w", mew=0.5)
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\|\mathbf{r}_k\| / \|\mathbf{y}\|$")
    ax.set_title("(a) relative residual of the solve")
    ax.legend(loc="upper right")
    ax.set_ylim(0.3 * eng.cg_rtol, 2)
    ks = sorted(snaps)
    zmax = 40.0
    panels = axes.ravel()[1:]
    last = None
    for ax, k in zip(panels, ks):
        field = eng._convolve((eng._w_train.T @ snaps[k]).reshape(eng._ny, eng._nx))
        disp = block_mean(field, DS)
        extf = [
            x0 - h / 2,
            x0 + (disp.shape[1] * DS - 0.5) * h,
            y0 - h / 2,
            y0 + (disp.shape[0] * DS - 0.5) * h,
        ]
        label = chr(ord("b") + ks.index(k))
        what = ", converged" if k == ks[-1] else ", mean field"
        last = heat(
            ax,
            disp,
            extf,
            zmax,
            f"({label}) $k$ = {k}{what}",
        )
        ax.set_xlabel(r"$u$ (deg)")
        ax.set_ylabel(r"$v$ (deg)")
        rms, vmax = np.sqrt(np.mean(field**2)), np.abs(field).max()
        print(
            f"  snapshot k = {k}: field rms {rms:.1f} mas, max |field| {vmax:.1f} mas"
        )
    cb = fig.colorbar(
        last, ax=axes[:, 2].tolist(), fraction=0.046, pad=0.03, shrink=0.9
    )
    cb.set_label(r"$\hat y$ (mas)")
    cb.ax.tick_params(labelsize=6)
    path = os.path.join(out, "turbogp_cg.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("  wrote", path)


N_EIG = 2000  # training sources nearest the field centre for the eigenvalue check
N_EIG_SHOW = 300  # lowest eigenvalues drawn
K_CUT_MAX = 30.0  # cycles/deg shown in the spectrum cut

TEAL, GOLD = BLUE, ORANGE


def grid_kernel_matrix(eng, X):
    """Dense xi = W G W^T of the TURBO-GP grid kernel between the points X,
    from the clipped kernel image on the padded grid (exact node lags)."""
    w = eng._spread_matrix(X).tocsr()
    n = len(X)
    cols = w.indices.reshape(n, 4)
    vals = w.data.reshape(n, 4)
    ix, iy = cols % eng._nx, cols // eng._nx
    img = np.fft.irfft2(eng._spectrum, s=(eng._ly, eng._lx))
    K = np.zeros((n, n))
    for a in range(4):
        for b in range(4):
            dx = (ix[:, a][:, None] - ix[:, b][None, :]) % eng._lx
            dy = (iy[:, a][:, None] - iy[:, b][None, :]) % eng._ly
            K += vals[:, a][:, None] * vals[:, b][None, :] * img[dy, dx]
    return K


def fig_grid(opt, eng, X, comp, out):
    """Sect. 3.3.2: (a) the solver grid and the zero-padded FFT grid on the visit,
    (b) the share of the variance carried by each Fourier mode of the padded kernel
    image before clipping, (c) lowest eigenvalues of the covariance matrix between
    sources, for the truncated tabulated kernel and for the grid kernel."""
    h, x0, y0 = eng.h, eng._x0, eng._y0
    ks = eng._kernel_image.shape[0]
    # (b) spectrum of the padded kernel image before clipping (same as treegp)
    buf = np.zeros((eng._ly, eng._lx))
    buf[:ks, :ks] = eng._kernel_image
    buf = np.roll(buf, (-(ks // 2), -(ks // 2)), axis=(0, 1))
    full = np.fft.fft2(buf).real  # real: the kernel image is point-symmetric
    share = np.sort(full.ravel())[::-1] / full.sum()
    neg = share < 0
    print(
        f"grid figure ({comp}): grid {eng._nx} x {eng._ny} nodes of {h * 3600:.0f}'', padded FFT "
        f"{eng._lx} x {eng._ly}; {neg.sum()} of {share.size} modes negative before clipping, "
        f"most negative share {share.min():.2e}, summed negative share {share[neg].sum():.2e}"
    )
    # (c) eigenvalues on the N_EIG training sources nearest the field centre
    dc = np.hypot(*(X - X.mean(axis=0)).T)
    Xs = X[np.argsort(dc)[:N_EIG]]
    npix = opt.npix
    lag = (np.arange(npix) - npix // 2) * opt.pixel_size
    kern = treegp.EmpiricalCorrelationKernel(
        lag, lag, opt._xi_clean, clip_eigenvalues=False
    )
    ev_tab = np.linalg.eigvalsh(kern(Xs))
    ev_grid = np.linalg.eigvalsh(grid_kernel_matrix(eng, Xs))
    print(
        f"  eigenvalues on {N_EIG} sources (radius {np.sort(dc)[N_EIG - 1]:.2f} deg): tabulated kernel "
        f"{np.sum(ev_tab < 0)} negative, min {ev_tab[0]:.1f} mas^2, max {ev_tab[-1]:.0f}; grid kernel "
        f"min {ev_grid[0]:.2e} mas^2"
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.45), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.0])
    )
    # (a) geometry
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=0.3, color="0.45", lw=0, rasterized=True)
    gx = [x0, x0 + (eng._nx - 1) * h]
    gy = [y0, y0 + (eng._ny - 1) * h]
    ax.plot(
        [gx[0], gx[1], gx[1], gx[0], gx[0]],
        [gy[0], gy[0], gy[1], gy[1], gy[0]],
        color=TEAL,
        lw=1.4,
    )
    px = [x0, x0 + (eng._lx - 1) * h]
    py = [y0, y0 + (eng._ly - 1) * h]
    ax.plot(
        [px[0], px[1], px[1], px[0], px[0]],
        [py[0], py[0], py[1], py[1], py[0]],
        color=GOLD,
        lw=1.4,
        ls="--",
    )
    # kernel extent around the source with the largest u
    c = X[np.argmax(X[:, 0])]  # crosses the solver-grid edge: why the padding
    m = eng.max_sep
    ax.plot(
        [c[0] - m, c[0] + m, c[0] + m, c[0] - m, c[0] - m],
        [c[1] - m, c[1] - m, c[1] + m, c[1] + m, c[1] - m],
        color="0.15",
        lw=1.0,
        ls=":",
    )
    ax.plot(*c, "o", ms=2.5, color="0.15")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$u$ (deg)")
    ax.set_ylabel(r"$v$ (deg)")
    ax.text(gx[0] + 0.08, gy[1] - 0.08, "solver grid", color=TEAL, va="top", fontsize=7)
    ax.text(
        px[0] + 0.08,
        py[1] - 0.08,
        "zero-padded FFT grid",
        color=GOLD,
        va="top",
        fontsize=7,
    )
    ax.text(
        c[0],
        c[1] - m - 0.06,
        "kernel\nextent",
        color="0.15",
        ha="center",
        va="top",
        fontsize=7,
    )
    ax.set_xlim(px[0] - 0.1, px[1] + 0.1)
    ax.set_ylim(py[0] - 0.1, py[1] + 0.1)
    ax.text(0.97, 0.93, "(a)", transform=ax.transAxes, ha="right")
    # (b) cut of the spectrum along k_u (k_v = 0), before clipping
    ax = axes[1]
    ku = np.fft.fftfreq(eng._lx, d=h)  # cycles per degree
    cut = full[0, :] / full.sum()
    sel = (ku >= 0) & (ku <= K_CUT_MAX)
    k, p = ku[sel], cut[sel]
    pos = np.where(p >= 0, p, np.nan)
    negp = np.where(p < 0, p, np.nan)
    ax.plot(k, pos, color=TEAL, lw=1.4, label=r"$\hat{P}_k \geq 0$, kept")
    ax.plot(k, negp, color=GOLD, lw=1.6, label=r"$\hat{P}_k < 0$, clipped to 0")
    ax.axhline(0, color="0.3", lw=0.6, ls=":")
    ax.set_yscale("symlog", linthresh=1e-7)
    ax.set_xlim(0, K_CUT_MAX)
    ax.set_xlabel(r"$k_u$ (cycles/deg), $k_v = 0$")
    ax.set_ylabel(r"share of the variance, $\hat{P}_k / \sum_k \hat{P}_k$")
    ax.legend(loc="lower left", handlelength=1.8)
    ax.text(0.97, 0.93, "(b)", transform=ax.transAxes, ha="right")
    # (c) lowest eigenvalues of the covariance between sources
    ax = axes[2]
    r = np.arange(1, N_EIG_SHOW + 1)
    ax.plot(
        r,
        ev_tab[:N_EIG_SHOW],
        color=GOLD,
        lw=1.6,
        ls="--",
        label="tabulated kernel, truncated",
    )
    ax.plot(
        r,
        ev_grid[:N_EIG_SHOW],
        color=TEAL,
        lw=1.6,
        label=r"grid kernel, $\mathbf{W}\mathbf{G}\mathbf{W}^T$",
    )
    ax.axhline(0, color="0.3", lw=0.6, ls=":")
    ax.set_xlabel("rank of the eigenvalue")
    ax.set_ylabel(r"eigenvalue of $\boldsymbol{\xi}$ (mas$^2$)")
    ax.legend(loc="lower right", handlelength=1.8)
    ax.text(0.03, 0.93, "(c)", transform=ax.transAxes)
    fig.tight_layout(w_pad=1.2)
    path = os.path.join(out, "turbogp_grid.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--data", default=NPZ, help="the visit, .npz (default) or the original .pkl"
    )
    ap.add_argument(
        "--component", default="u", choices=("u", "v"), help="residual component shown"
    )
    ap.add_argument(
        "--no-l21", action="store_true", help="skip the L21 fit if it is not cached"
    )
    ap.add_argument("--out", default=FIG_DIR, help="directory receiving the three PDFs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D = load_visit(args.data)
    comp = args.component
    X = np.vstack([D["u"], D["v"]]).T
    y_all, yerr_all = D["d" + comp], D["d" + comp + "_err"]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X))
    train = perm[:N_TRAIN]
    print(
        f"visit {D['visit']} ({D['band']} band): {len(X)} sources, {N_TRAIN} training sources (seed {SEED}), "
        f"component d{comp}"
    )

    gp = treegp.GPInterpolation(
        optimizer="empirical-2pcf",
        normalize=True,
        max_sep=MAX_SEP,
        pixel_size=PIXEL,
        power_threshold=THRESHOLD,
        apodize=True,
        apod_window=WINDOW,
        apod_radius=APOD_RADIUS,
        apod_anisotropy="auto",
        apod_g_scale=1.0,
        white_noise=0.0,
    )
    gp.initialize(X[train], y_all[train], y_err=yerr_all[train])
    t0 = time.time()
    gp.solve()
    t_solve = time.time() - t0
    t0 = time.time()
    gp.predict(X[train[:10]])  # builds the mean field
    t_pred = time.time() - t0
    opt, eng = gp._optimizer, gp._engine
    y = gp._y - gp._mean - gp._spatial_average  # the centered values the solver sees
    sig = np.asarray(gp._y_err, float)
    print(
        f"TURBO-GP: solve {t_solve:.1f} s, mean field {t_pred:.1f} s; {eng.n_iterations} CG iterations; "
        f"xi(0) raw {opt._xi[opt.npix // 2, opt.npix // 2]:.1f}, cleaned "
        f"{opt._xi_clean[opt.npix // 2, opt.npix // 2]:.1f}, effective {eng.xi0_eff:.1f} mas^2; "
        f"median noise {np.median(sig):.1f} mas"
    )

    cache = {}
    if os.path.exists(CACHE_L21):
        with open(CACHE_L21, "rb") as f:
            cache = pickle.load(f)
    l21 = cache.get(comp)
    if l21 is None and not args.no_l21:
        print("L21 anisotropic fit (slow, 10-25 min)...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            l21 = fit_l21(X, y_all, yerr_all, train)
        cache[comp] = l21
        with open(CACHE_L21, "wb") as f:
            pickle.dump(cache, f)

    fig_kernel(opt, l21, comp, args.out)
    fig_matvec(eng, X[train], y, sig, comp, args.out)
    fig_cg(eng, y, sig, comp, args.out)
    fig_grid(opt, eng, X[train], comp, args.out)


if __name__ == "__main__":
    main()
