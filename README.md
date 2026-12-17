# Memprioritaskan galat deteksi citra AI dengan kuota tinjauan tetap

**Faisal Ihsan Santoso dan Gilang Wasis Wicaksono**

Enam detektor menilai delapan salinan setiap citra. Bagaimana memilih putusan untuk diperiksa jika kapasitas terbatas dan foto asli yang keliru ditandai sebagai sintetis perlu diprioritaskan? Metode PA mempertahankan setiap putusan sintetis yang dipilih acuan D, kemudian mengurutkan ulang putusan negatif untuk mengisi sisa kuota.

## Hasil CIFAKE

Pada 19.584 citra uji, setiap metode mendapat 11.748 tempat tinjauan. Satu citra dapat menghasilkan beberapa putusan yang salah.

| Aturan | Salah tuduh yang ditemukan | Citra sintetis yang luput dan ditemukan saat tinjauan | Total galat | Citra unik dengan temuan |
|---|---:|---:|---:|---:|
| D · Jumlah detektor yang berbeda pendapat | 3.135 | 4.886 | 8.021 | 6.008 |
| PA · Perlindungan dan pemeringkatan terarah | 3.135 | 5.180 | 8.315 | 5.514 |
| PR · Perlindungan tanpa batas arah | 3.154 | 5.161 | 8.315 | 5.502 |
| R · Fusi tanpa pembatasan | 1.658 | 9.158 | 10.816 | 6.552 |

PA menemukan 294 galat tambahan dibanding D, setara dengan 1,50 per 100 sumber (interval bootstrap 95% 1,26–1,73). Cakupan menyusut 494 citra unik. Jaminan berlaku untuk putusan yang sudah dipilih D. Penelitian ini mengukur isi antrean sebelum koreksi oleh manusia.

[Lihat tabel lengkap](output/validasi_R6/hasil/F_test.csv) · [Hasil per detektor](output/validasi_R6/hasil/F_members.csv) · [Hasil per panel](output/validasi_R6/hasil/panel2.csv)

## Verifikasi luring

Gunakan Python 3.11 dalam lingkungan virtual. Jalankan dari akar repositori.

```sh
python -m pip install -r requirements.txt
python verifikasi.py
python verifikasi.py --ulang
```

Perintah pertama memasang dependensi. Kedua perintah berikutnya berjalan tanpa jaringan. Pemeriksa mencocokkan sidik SHA-256 berkas numerik dan menjalankan audit pada salinan sementara. Opsi `--ulang` juga menghitung ulang tabel utama dan membandingkannya dengan hasil acuan. Skrip eksperimen yang dijalankan langsung dapat menimpa keluarannya. Gunakan salinan terpisah untuk eksperimen baru.

## Alur analisis

| Lokasi | Fungsi |
|---|---|
| [Studi awal](output/paper_2/) dan [panel skor](output/lanjutan/README.md) | Membentuk panel AncesTree dan ReWIND. Setiap sumber tetap berada dalam kelompok yang sama. |
| [R3](output/validasi_R3/) dan [R4](output/validasi_R4/) | Membandingkan suara, skor kontinu, ikatan peringkat, dan cakupan per foto. |
| [R5](output/validasi_R5/) | Menguji kuota, arah galat, dan perlindungan atas pilihan acuan. |
| [R6](output/validasi_R6/) | Memilih aturan pada panel lama dan menguji aturan terkunci di CIFAKE. |

Dalam [kedua.py](output/validasi_R6/kedua.py), fungsi `fokus` membentuk pilihan PA. [bukti_f.py](output/validasi_R6/bukti_f.py) melatih penggabung dari logit kalibrasi dan mengulang pemeringkatan pada 2.000 sampel bootstrap berpasangan per sumber. [audit.py](output/validasi_R6/audit.py) memeriksa kuota dan retensi per putusan. Opsi `--ulang` juga menjalankan `tinjau.py` dan `kedua.py`.

Pada 30 panel ReWIND, selisih daya tangkap fusi dibanding D sebesar 6,68 poin persentase memiliki interval 95% dari −0,61 sampai 14,20. Ketiga puluh panel berbagi 162 sumber. Hasil tersebut belum memastikan keunggulan fusi pada koleksi baru.

## Pelatihan dari piksel

Verifikasi menggunakan logit tersimpan. Untuk melatih ulang enam detektor, gunakan salinan kerja dan siapkan OpenCV yang kompatibel dengan NumPy secara terpisah. Lingkungan pengukuran memakai OpenCV 4.12.0.88. Konflik dependensi dengan NumPy 1.26.4 dapat terjadi. OpenCV tidak diperlukan untuk verifikasi luring.

Dari `output/validasi_R6`, jalankan `python ambil.py` hanya jika ingin mengunduh CIFAKE. Periksa ukuran dan SHA-256 terhadap [manifest](output/validasi_R6/manifest.csv). Jalankan `python bank.py`, `python bukti_f.py`, lalu `python audit.py`. Pelatihan menggunakan 40.000 citra dan kalibrasi menggunakan 20.000 citra lain. Kode panel lama menggunakan skor [QuAD](https://arxiv.org/abs/2604.15027). Identitas berkas sumber tercatat dalam [sumber.csv](output/lanjutan/bukti/sumber.csv).

## Lisensi

Kode dan dokumentasi asli tersedia di bawah [lisensi MIT](LICENSE). Dataset, model, dan perangkat lunak pihak ketiga tetap mengikuti ketentuan pemiliknya. Repositori ini tidak menyertakan data mentah atau model terserialisasi.
