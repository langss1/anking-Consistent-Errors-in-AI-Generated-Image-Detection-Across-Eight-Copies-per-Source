# Forensic score panels

Run these commands from `output/lanjutan` in a separate working copy. The scripts reuse the four saved panels in `bukti` by default. These are `A.npz`, `A3.npz`, `A5.npz`, and `R.npz`.

```sh
python forensik.py dev
python forensik.py uji
python stat_citra.py dev uji
python stres.py
```

To rebuild the panels from QuAD calibration scores, use a fresh working directory with no cached panels in `bukti`. Place the two CSV files listed in [the source manifest](bukti/sumber.csv) in `../../experiments_20261216/data/` relative to this directory. Check their SHA-256 hashes before running the commands above.

The `dev` and `uji` arguments select the development and test stages. Keep the selected method fixed when evaluating the test panels. Timing depends on hardware and system load.

[Return to the main README](../../README.md)
