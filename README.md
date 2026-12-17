# Prioritizing AI Image Detection Errors While Retaining Flagged Authentic Images for Review

**Faisal Ihsan Santoso and Gilang Wasis Wicaksono**

Six detectors assess eight copies of each image. With a fixed review budget, which decisions should a reviewer inspect first? The proposed rule (PA) keeps every synthetic verdict selected by the dissent-count baseline (D). It then ranks the remaining negative verdicts by their estimated likelihood of being synthetic.

## CIFAKE results

Each method received 11,748 review slots for 19,584 test images. Several detectors can make errors on the same image, so the last column counts distinct images with at least one error found.

| Review rule | Authentic images flagged as synthetic | Synthetic images classified as authentic | Total errors found | Distinct images |
|---|---:|---:|---:|---:|
| D · Dissent count | 3,135 | 4,886 | 8,021 | 6,008 |
| PA · Directional retention | 3,135 | 5,180 | 8,315 | 5,514 |
| PR · Retention with unrestricted reranking | 3,154 | 5,161 | 8,315 | 5,502 |
| R · Unrestricted score fusion | 1,658 | 9,158 | 10,816 | 6,552 |

PA found **294 additional errors** compared with D, or 1.50 per 100 source images (95% bootstrap interval 1.26–1.73). It reached 494 fewer distinct images. The retention guarantee applies only to synthetic verdicts already selected by D. These counts describe the review queue before human correction.

[Full results](output/validasi_R6/hasil/F_test.csv) · [By detector](output/validasi_R6/hasil/F_members.csv) · [By panel](output/validasi_R6/hasil/panel2.csv)

## Reproduce the results offline

Use a Python 3.11 virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python verifikasi.py
python verifikasi.py --ulang
```

After installation, both checks run offline. The first verifies the SHA-256 checksums of the numerical files and runs the audits in a temporary directory. The `--ulang` option also regenerates the main tables and compares them with the archived results. Use a separate working copy when running individual experiment scripts directly, as they can overwrite outputs.

The extended check runs `tinjau.py` and [kedua.py](output/validasi_R6/kedua.py) to reconstruct the review panels. The `fokus` function implements PA. [bukti_f.py](output/validasi_R6/bukti_f.py) fits the fusion model to stored calibration logits and reranks decisions in 2,000 paired bootstrap samples drawn by source. [audit.py](output/validasi_R6/audit.py) checks the review budget and retention of individual decisions.

## Study design

| Stage | Purpose |
|---|---|
| [Initial study](output/paper_2/) and [score panels](output/lanjutan/README.md) | Build AncesTree and ReWIND panels while keeping derivatives of each source together. |
| [R3](output/validasi_R3/) and [R4](output/validasi_R4/) | Compare votes, continuous scores, tie handling, and coverage per image. |
| [R5](output/validasi_R5/) | Vary review budgets and assess both error directions under retention constraints. |
| [R6](output/validasi_R6/) | Select a rule on earlier panels and test the locked rule on CIFAKE. |

Across 30 ReWIND panels, score fusion increased error recall by 6.68 percentage points over D (95% interval −0.61 to 14.20). The panels share 162 sources. The interval includes zero, so the advantage on new collections remains uncertain.

## Optional training from pixels

Offline verification uses saved logits. To retrain the six detectors, use a separate environment with compatible NumPy and OpenCV versions. The original setup used OpenCV 4.12.0.88, whose declared dependencies may conflict with NumPy 1.26.4. Offline verification requires no OpenCV installation.

From `output/validasi_R6`, run `python ambil.py` to download CIFAKE if needed. Check the files against the [size and SHA-256 manifest](output/validasi_R6/manifest.csv). Then run `python bank.py`, `python bukti_f.py`, and `python audit.py` in order. The detector bank uses 40,000 training images and the fusion model uses 20,000 separate calibration images.

Earlier panels use [QuAD](https://arxiv.org/abs/2604.15027) scores. See the [source checksums](output/lanjutan/bukti/sumber.csv) and [panel instructions](output/lanjutan/README.md).

## License

Copyright (c) 2026 Faisal Ihsan Santoso and Gilang Wasis Wicaksono

The [MIT License](LICENSE) covers the original code and documentation. Third-party datasets, models, and software retain their own terms. This repository excludes raw datasets and serialized models.
