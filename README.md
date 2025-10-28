# Composite Image — README

This repository contains a Python script for creating composite astronomical images
using HST RGB backgrounds and contour overlays from LOFAR, LoTSS, uGMRT, and X-ray data.

## Files Included
- `Composite_Image_clean.py`: Cleaned and well-documented Python script.
- `requirements.txt`: Required Python dependencies.
- `README.md`: Instructions and usage guide.

## Usage
1. Place your FITS files in a `data/` folder or update the file paths inside the script.
2. Install dependencies using:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python Composite_Image_clean.py
   ```

## Features
- Loads FITS images with WCS information (handles NAXIS=2,3,4).
- Normalizes HST data and builds an RGB image.
- Adds contour overlays for LOFAR, LoTSS, uGMRT, and X-ray maps.
- Adjustable contour generation using MAD or RMS-based methods.
- Includes example usage section at the end of the script.

## Notes
- Large FITS data files should not be committed to GitHub — use a `data/` directory and add it to `.gitignore`.
- Example paths are placeholders and must be updated for your environment.

## Acknowledgements
If you use LOFAR, GMRT, or Chandra data, please include their standard acknowledgements.

## Author
Abdul Gani
