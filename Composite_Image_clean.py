#!/usr/bin/env python3
# -*- coding: utf-8 -*-
\"\"\"Composite_Image_clean.py
Cleaned and refactored script to create an HST RGB background with contour
overlays from LOFAR, LoTSS, uGMRT, and X-ray (e.g., Chandra).
Author: Prepared by ChatGPT (for Abdul Gani)
\"\"\"

from typing import Tuple, Optional, Sequence
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.visualization import ImageNormalize
from astropy.stats import median_absolute_deviation as apy_mad
from matplotlib.colors import SymLogNorm
from scipy.ndimage import gaussian_filter
from astropy.coordinates import SkyCoord
import astropy.units as u
import matplotlib.pyplot as plt


def load_fits_data(fits_file: str, index: int = 0) -> Tuple[np.ndarray, WCS]:
    \"\"\"Load a FITS file and return a 2D image and WCS for imaging.

    Handles NAXIS==2/3/4 cases by selecting the first meaningful 2D slice
    when needed and trimming outer rows/columns that are entirely NaN.
    \"\"\"
    with fits.open(fits_file) as hdul:
        hdu = hdul[index]
        header = hdu.header
        data = hdu.data

        if data is None:
            raise ValueError(f\"No data found in {fits_file} HDU {index}\")

        # Handle common multi-axis shapes by picking the first slice(s)
        # Typical shapes: (stokes, freq, ny, nx) or (freq, ny, nx) or (ny, nx)
        naxis = header.get(\"NAXIS\", data.ndim)
        if naxis >= 4 and data.ndim >= 4:
            img = data[0, 0, :, :]
        elif naxis == 3 and data.ndim == 3:
            img = data[0, :, :]
        else:
            img = data

        img = np.squeeze(img)  # ensure 2D if possible
        if img.ndim != 2:
            raise ValueError(f\"Unexpected image dimensions after squeezing: {img.shape}\")


        # Trim rows/cols that are entirely NaN (some FITS include padded NaN regions)
        valid_rows = np.any(~np.isnan(img), axis=1)
        valid_cols = np.any(~np.isnan(img), axis=0)
        img_trimmed = img[valid_rows][:, valid_cols]

        wcs2d = WCS(header, naxis=2)

    return img_trimmed, wcs2d


def log_normalize(
    data: np.ndarray,
    lin_threshold: float = 1e-3,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    \"\"\"Normalize image with a symmetric-log scale and return scaled array.\"\"\"
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError(\"Input data has no finite values\")

    if vmin is None:
        vmin = np.nanpercentile(finite, 1)
    if vmax is None:
        vmax = np.nanpercentile(finite, 99.9)

    norm = SymLogNorm(linthresh=lin_threshold, vmin=vmin, vmax=vmax)
    out = norm(data)
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    return out


def crop_common_fov(rgb_cube: np.ndarray, reference_channel: np.ndarray, wcs: WCS) -> Tuple[np.ndarray, WCS]:
    \"\"\"Crop RGB cube to common FOV defined by reference_channel (same shape).\"\"\"
    mask = reference_channel > 0
    if not np.any(mask):
        return rgb_cube, wcs

    rows, cols = np.where(mask)
    min_r, max_r = rows.min(), rows.max()
    min_c, max_c = cols.min(), cols.max()
    cropped_img = rgb_cube[min_r : max_r + 1, min_c : max_c + 1, :]
    cropped_wcs = wcs.slice((slice(min_r, max_r + 1), slice(min_c, max_c + 1)))
    return cropped_img, cropped_wcs


def define_contours_from_noise(imdata: np.ndarray, noise_rms: float, minsig: int = 3, max_n: int = 12, maxval: float = 0.8) -> np.ndarray:
    \"\"\"Define contour levels from provided noise RMS. Returns an array of levels.\"\"\"
    minlevel = noise_rms * minsig
    dat_max = np.nanmax(imdata) * maxval
    levels = np.array([minlevel])
    while levels[-1] < dat_max:
        levels = np.append(levels, levels[-1] * np.sqrt(2.0))
        if len(levels) > max_n:
            break
    return levels


def define_contours_from_mad(imdata: np.ndarray, nlevels: int = 3, maxval: float = 0.8) -> np.ndarray:
    \"\"\"Estimate contour levels from image median absolute deviation (MAD).\"\"\"
    finite = imdata[np.isfinite(imdata)]
    if finite.size == 0:
        raise ValueError(\"Image contains no finite pixels for MAD estimate\")
    im_mad = apy_mad(finite)
    mylevels = np.array([3.0, 5.0]) * im_mad
    dat_max = np.nanmax(imdata) * maxval
    if dat_max > im_mad * 5:
        step = (dat_max - mylevels[-1]) / nlevels
        for _ in range(nlevels):
            mylevels = np.append(mylevels, mylevels[-1] + step)
    return mylevels


def plot_composite(
    rgb_image: np.ndarray,
    rgb_wcs: WCS,
    radio_data: np.ndarray,
    radio_wcs: WCS,
    radio_contours: Sequence[float],
    xray_data: Optional[np.ndarray] = None,
    xray_wcs: Optional[WCS] = None,
    xray_contours: Optional[Sequence[float]] = None,
    lotss_data: Optional[np.ndarray] = None,
    lotss_wcs: Optional[WCS] = None,
    lotss_contours: Optional[Sequence[float]] = None,
    ugmrt_data: Optional[np.ndarray] = None,
    ugmrt_wcs: Optional[WCS] = None,
    ugmrt_contours: Optional[Sequence[float]] = None,
    figsize: Tuple[int, int] = (12, 12),
):
    \"\"\"Create a composite image: RGB background + contour overlays.\"\"\"
    fig = plt.figure(figsize=figsize)
    ax = plt.subplot(projection=rgb_wcs)
    ax.imshow(rgb_image, origin=\"lower\")
    ax.coords.grid(True, color=\"white\", ls=\"dotted\")
    ax.set_xlabel(\"Right Ascension (J2000)\", fontsize=12)
    ax.set_ylabel(\"Declination (J2000)\", fontsize=12)
    ax.set_xlim(0, rgb_image.shape[1])
    ax.set_ylim(0, rgb_image.shape[0])

    # LOFAR/high-res radio contours (red)
    if radio_contours is not None and radio_data is not None:
        ax.contour(
            radio_data,
            levels=radio_contours,
            colors=\"red\",
            linewidths=1.5,
            transform=ax.get_transform(radio_wcs),
        )

    # LoTSS (white) - optionally smooth first
    if lotss_data is not None and lotss_contours is not None and lotss_wcs is not None:
        smoothed = gaussian_filter(lotss_data, sigma=2)
        ax.contour(
            smoothed,
            levels=lotss_contours,
            colors=\"white\",
            linewidths=1.0,
            transform=ax.get_transform(lotss_wcs),
        )

    # uGMRT contours (green)
    if ugmrt_data is not None and ugmrt_contours is not None and ugmrt_wcs is not None:
        ax.contour(
            ugmrt_data,
            levels=ugmrt_contours,
            colors=\"lime\",
            linewidths=1.5,
            transform=ax.get_transform(ugmrt_wcs),
        )

    # X-ray contours (blue)
    if xray_data is not None and xray_contours is not None and xray_wcs is not None:
        ax.contour(
            xray_data,
            levels=xray_contours,
            colors=\"blue\",
            linewidths=1.25,
            transform=ax.get_transform(xray_wcs),
        )

    plt.tight_layout()
    plt.show()


if __name__ == \"__main__\":
    # ====== Example usage ======
    # Replace these with actual paths in your environment before running.
    path_red = \"/home/abdul-gani/Downloads/hst_mos_0023491_wfc3_ir_f110w_drz.fits\"
    path_green = \"/home/abdul-gani/Downloads/hst_mos_0023491_acs_wfc_f814w_drz.fits\"
    path_blue = \"/home/abdul-gani/Downloads/hst_mos_0023491_acs_wfc_f606w_drz.fits\"

    # Load HST channels and WCS
    red_img, red_wcs = load_fits_data(path_red, index=1)
    green_img, green_wcs = load_fits_data(path_green, index=1)
    blue_img, blue_wcs = load_fits_data(path_blue, index=1)

    # Normalize channels (tweak lin_threshold/vmin/vmax per dataset)
    r_norm = log_normalize(red_img, lin_threshold=0.07, vmin=1e-8, vmax=50)
    g_norm = log_normalize(green_img, lin_threshold=0.05, vmin=1e-8, vmax=20)
    b_norm = log_normalize(blue_img, lin_threshold=0.10, vmin=1e-8, vmax=20)

    rgb = np.stack([r_norm, g_norm, b_norm], axis=-1)
    rgb_masked, rgb_wcs = crop_common_fov(rgb, r_norm, red_wcs)

    # LOFAR / radio / X-ray paths (update as needed)
    path_lofar = \"/home/abdul-gani/LOFAR_plots/temp/selfcal_tec_improv_001-MFS-image-pb.fits\"
    lofar_img, lofar_wcs = load_fits_data(path_lofar, index=0)
    lofar_levels = define_contours_from_mad(lofar_img)

    path_lotss = \"/home/abdul-gani/LoTSS_P207+77.fits\"
    lotss_img, lotss_wcs = load_fits_data(path_lotss, index=0)
    lotss_levels = define_contours_from_noise(lotss_img, noise_rms=5.8e-05, minsig=3)

    path_xray = \"/home/abdul-gani/Xray-image.fits\"
    xray_img, xray_wcs = load_fits_data(path_xray, index=0)
    xray_norm = log_normalize(xray_img, lin_threshold=0.02, vmin=1e-8, vmax=5)
    xray_levels = define_contours_from_mad(xray_norm)

    # Optional: uGMRT (example path). If you have uGMRT image, set path_ugmrt and noise
    path_ugmrt = \"/home/abdul-gani/ugmrt_example.fits\"  # <-- replace with real path
    try:
        ugmrt_img, ugmrt_wcs = load_fits_data(path_ugmrt, index=0)
        ugmrt_levels = define_contours_from_noise(ugmrt_img, noise_rms=1e-4, minsig=3)
    except Exception:
        ugmrt_img = None
        ugmrt_wcs = None
        ugmrt_levels = None

    # Plot composite
    plot_composite(
        rgb_image=rgb_masked,
        rgb_wcs=rgb_wcs,
        radio_data=lofar_img,
        radio_wcs=lofar_wcs,
        radio_contours=lofar_levels,
        xray_data=xray_norm,
        xray_wcs=xray_wcs,
        xray_contours=xray_levels,
        lotss_data=lotss_img,
        lotss_wcs=lotss_wcs,
        lotss_contours=lotss_levels,
        ugmrt_data=ugmrt_img,
        ugmrt_wcs=ugmrt_wcs,
        ugmrt_contours=ugmrt_levels,
        figsize=(14, 14),
    )
