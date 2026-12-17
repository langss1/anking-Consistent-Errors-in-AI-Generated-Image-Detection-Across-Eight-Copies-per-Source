"""Periksa integritas arsip dan ulangi analisis tanpa mengubah berkas acuan."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
COMMANDS = ['validasi_R3 periksa.py', 'validasi_R4 periksa.py', 'validasi_R5 periksa.py', 'validasi_R6 audit.py']
REPLAY = ['validasi_R6 tinjau.py', 'validasi_R6 kedua.py', 'validasi_R6 bukti_f.py']
TABLES = ['validasi_R6/hasil/panel.csv', 'validasi_R6/hasil/panel2.csv', 'validasi_R6/hasil/F_test.csv', 'validasi_R6/hasil/F_members.csv']


def verify():
    for line in (ROOT / "SHA256.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        with (ROOT / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 tidak cocok untuk {name}")
    print("SHA-256 cocok.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ulang", action="store_true", help="Hitung ulang tabel utama")
    args = parser.parse_args()
    verify()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "output"
        shutil.copytree(ROOT / "output", work, ignore=shutil.ignore_patterns(
            "raw", "__pycache__", "*.joblib", "*.part", "*.log"))
        for command in (REPLAY if args.ulang else []) + COMMANDS:
            folder, *args_cmd = command.split()
            print(command, flush=True)
            subprocess.run([sys.executable, *args_cmd], cwd=work / folder,
                           env=env, check=True)
        if args.ulang:
            import pandas as pd
            for name in TABLES:
                ref = pd.read_csv(ROOT / "output" / name)
                actual = pd.read_csv(work / name)
                pd.testing.assert_frame_equal(ref, actual, rtol=1e-9, atol=1e-9)
                print(f"Cocok {name}")
    print("Semua pemeriksaan selesai.")


if __name__ == "__main__":
    main()
