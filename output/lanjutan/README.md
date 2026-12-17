# Panel skor forensik

Untuk citra, gunakan empat panel NPZ dari paket. Bila memulai dari dua CSV kalibrasi QuAD, sediakan kedua berkas sesuai nama dalam bukti/sumber.csv pada ../../experiments_20261216/data/ terhadap direktori skrip, dengan direktori bukti tanpa panel lama. Kode memprioritaskan panel yang telah ada.

```
python forensik.py dev
python forensik.py uji
python stat_citra.py dev uji
python stres.py
```

Reproduksi waktu bergantung pada perangkat dan beban sistem. Jangan memilih ulang metode berdasarkan data uji tersimpan.
