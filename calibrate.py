#!/usr/bin/env python3
"""
Stereo calibration from two folders of checkerboard images. CLI help/output is Italian.

Print a checkerboard (e.g. 10x7 squares = 9x6 inner corners), film it from both synced
cameras in 10-20 poses, and save the pairs under matching names (left/01.jpg, right/01.jpg).

    python calibrate.py --left calib/left --right calib/right \\
        --pattern 9x6 --square 25 --out calib.json
"""
from __future__ import annotations
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from core.stereo_calibration import calibrate_from_folders


def main():
    p = argparse.ArgumentParser(description="Calibrazione stereo (scacchiera)")
    p.add_argument("--left", required=True, help="Cartella immagini camera sinistra")
    p.add_argument("--right", required=True, help="Cartella immagini camera destra")
    p.add_argument("--pattern", default="9x6", help="Angoli interni, es. 9x6")
    p.add_argument("--square", type=float, default=25.0,
                   help="Lato quadrato in mm (definisce l'unità di misura del 3D)")
    p.add_argument("--ext", default="jpg", help="Estensione immagini")
    p.add_argument("--out", default="calib.json", help="File calibrazione di output")
    args = p.parse_args()

    cols, rows = (int(x) for x in args.pattern.lower().split("x"))
    print(f"[•] Calibrazione: pattern {cols}x{rows}, quadrato {args.square}mm")
    calib = calibrate_from_folders(args.left, args.right, (cols, rows), args.square, args.ext)
    calib.save(args.out)
    print(f"[✓] Calibrazione salvata in {args.out}")
    print(f"    RMS riproiezione: {calib.rms:.3f} px (buono se < 1.0)")
    import numpy as np
    print(f"    Baseline stimata: {np.linalg.norm(calib.T):.1f} mm")


if __name__ == "__main__":
    main()
