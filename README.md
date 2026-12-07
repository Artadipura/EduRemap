# EduRemap: Pemetaan Hambatan Pemahaman Limit Fungsi dari Komentar YouTube

EduRemap memetakan hambatan siswa pada materi limit fungsi (kelas XI) dari komentar video pembelajaran di YouTube.
Klasifikasinya dua tahap. Tahap 1 memisahkan komentar Substantif dari Noise. Tahap 2 menggolongkan komentar
Substantif ke dalam empat jenis hambatan: Konsep, Prosedur, Prasyarat, dan Minta contoh. Hasil pemetaan dipakai
aplikasi guru untuk menyusun asesmen diagnostik four-tier dan rencana tindak lanjut.

Proyek ini dibuat untuk DIMAS-TI AMLI 2026, Divisi Penambangan Data, dengan tema *Inovasi Edu-Tech MIPA:
Mengabstraksi Matematika dan Sains melalui Integrasi Sistem Cerdas Menuju Education 5.0*.

## Data

Korpus penelitian berisi 4.071 komentar dari 30 video (25 video latih, 5 video uji, tanpa kanal yang sama antara
latih dan uji). Label awal dibuat dengan LLM. Seluruh data uji kemudian diperiksa manusia.

Data asli (isi folder `data/` dan `app/predictions.csv`) tidak dipublikasikan karena memuat komentar pengguna
YouTube, sebagian di antaranya berisi nama siswa. Sebagai gantinya, `app/contoh_data.csv` berisi 14 komentar
rekaan dengan kolom yang sama agar aplikasi tetap dapat dijalankan. Satu-satunya berkas di `data/` yang ikut
dipublikasikan adalah `simulasi_30_siswa.xlsx`, yaitu jawaban asesmen 30 siswa rekaan untuk demo menu Hasil Kelas.

## Menjalankan aplikasi

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Tanpa `app/predictions.csv`, aplikasi otomatis memakai `app/contoh_data.csv`, sehingga peta hambatan di menu 1
hanya mencerminkan komentar contoh. Metrik di menu 5 tetap hasil penelitian (`app/metrics.json`). Model `.joblib`
dilatih dengan `scikit-learn==1.9.1`, dan versi itu dikunci di `requirements.txt`. Fitur *Uji langsung* di menu 5
memuat model embedding dari `model/` bila tersedia (lihat `model/BACA_SAYA.txt`), atau dari Hugging Face.

Menu aplikasi:

1. Persiapan Mengajar: peta hambatan, kekuatan bukti per kategori, sub-topik, contoh ungkapan, dan ringkasan Word.
2. Buat Asesmen: soal four-tier per sub-materi beserta kunci, panduan, dan template Excel.
3. Hasil Kelas: unggah jawaban siswa, lalu lihat status per soal dan pengelompokan siswa.
4. Tindak Lanjut: kelompok siswa beserta dasar kesimpulannya dan rencana tindak lanjut.
5. Bukti Model: metrik, overfitting, kurva belajar, dan uji langsung.

Notebook 01 mengambil komentar lewat YouTube Data API. Kuncinya dibaca dari variabel lingkungan `YOUTUBE_API_KEY`
(lihat `.env.example`).

## Hasil

Macro-F1 pada data uji. Model dipilih hanya dengan validasi silang berkelompok per video pada data latih.

| Tahap | Model | Macro-F1 uji | Macro-F1 CV |
|---|---|---|---|
| 1. Substantif vs. Noise | IndoBERT + Logistic Regression | 0,958 | 0,948 |
| 2. Jenis hambatan | Ensembel LaBSE + IndoBERT + TF-IDF | 0,764 | 0,709 |

Confusion matrix dan kurva belajar ada di `results/gambar/`, tabel lengkap di `results/tabel_makalah.xlsx`.

## Leaderboard

Semua pendekatan yang dibandingkan, diambil dari `results/metrics.json`. Kolom CV adalah macro-F1 validasi silang
berkelompok per video pada data latih. Kolom lain dihitung pada data uji. Baris tebal adalah model terpilih.

**Tahap 1: Substantif vs. Noise**

| Model | Jenis | Macro-F1 | CV | Accuracy | Weighted-F1 |
|---|---|---|---|---|---|
| Majority class | Baseline aturan | 0,470 | - | 0,886 | 0,833 |
| Aturan kata kunci | Baseline aturan | 0,859 | - | 0,942 | 0,942 |
| TF-IDF + Naive Bayes | Baseline model | 0,958 | 0,928 | 0,983 | 0,983 |
| TF-IDF + Linear SVM | Kandidat | 0,938 | 0,946 | 0,975 | 0,975 |
| TF-IDF + Logistic Regression | Kandidat | 0,945 | 0,945 | 0,978 | 0,978 |
| TF-IDF+Leksikon + Complement NB | Kandidat | 0,886 | 0,911 | 0,946 | 0,950 |
| TF-IDF+Leksikon + Logistic Regression | Kandidat | 0,915 | 0,945 | 0,964 | 0,965 |
| LaBSE+Leksikon + Logistic Regression | Kandidat | 0,924 | 0,943 | 0,967 | 0,968 |
| IndoBERT + Linear SVM | Kandidat | 0,962 | 0,947 | 0,984 | 0,984 |
| **IndoBERT + Logistic Regression** | **Terpilih** | **0,958** | **0,948** | **0,983** | **0,983** |

**Tahap 2: jenis hambatan**

| Model | Jenis | Macro-F1 | CV | Accuracy | Weighted-F1 |
|---|---|---|---|---|---|
| Majority class | Baseline aturan | 0,202 | - | 0,681 | 0,551 |
| Kamus kata kunci | Baseline aturan | 0,483 | - | 0,611 | 0,595 |
| TF-IDF + Naive Bayes | Baseline model | 0,638 | 0,643 | 0,736 | 0,740 |
| TF-IDF + Linear SVM | Kandidat | 0,453 | 0,647 | 0,694 | 0,697 |
| TF-IDF + Logistic Regression | Kandidat | 0,569 | 0,656 | 0,694 | 0,704 |
| TF-IDF+Leksikon + Complement NB | Kandidat | 0,540 | 0,630 | 0,639 | 0,658 |
| TF-IDF+Leksikon + Logistic Regression | Kandidat | 0,637 | 0,655 | 0,722 | 0,731 |
| LaBSE+Leksikon + Logistic Regression | Kandidat | 0,700 | 0,664 | 0,681 | 0,691 |
| IndoBERT + Linear SVM | Kandidat | 0,736 | 0,628 | 0,750 | 0,754 |
| IndoBERT + Logistic Regression | Kandidat | 0,756 | 0,631 | 0,764 | 0,768 |
| **Ensembel LaBSE + IndoBERT + TF-IDF (LR)** | **Terpilih** | **0,764** | **0,709** | **0,750** | **0,764** |

IndoBERT + Linear SVM sedikit lebih tinggi di data uji Tahap 1, tetapi pemilihan model hanya memakai CV, sehingga
skor uji tidak ikut menentukan.

## Pemetaan ke Buku Panduan

Acuan: *Buku Panduan DIMAS-TI AMLI 2026*, bagian Divisi Penambangan Data (poin makalah c.1 sampai c.8, berkas babak
final, serta kriteria penilaian penyisihan dan final).

| Buku Panduan | Letak |
|---|---|
| Makalah, solusi usulan: dataset | dokumentasi penambangan data (berkas terpisah); bagian Data README ini |
| Makalah, metode | dokumentasi penambangan data; `notebooks/03_model_anggota_C.ipynb`; `src/eduremap_ml.py`; `src/eksperimen_tahap2.py` |
| Makalah, perbedaan dengan solusi sebelumnya | Tabel 9 (sentimen negatif dan tanda tanya dibandingkan EduRemap); Tabel 10 (JSD peta) |
| Makalah, metrik evaluasi | dokumentasi penambangan data (precision, recall, macro-F1, accuracy, F1 berbobot, per kelas, IK 95%, κ, JSD) |
| Makalah, hasil eksperimen dan pengujian | `results/tabel_makalah.xlsx` Tabel 7 sampai 19; `results/eksperimen_*.csv`; `results/analisis_uji_final.json`; `results/gambar/` |
| Makalah, analisis hasil | dokumentasi penambangan data; Tabel 14 overfitting; Tabel 15 contoh kesalahan; Tabel 16 per kelas; kurva belajar |
| Makalah, batasan | dokumentasi penambangan data |
| Final, berkas dokumentasi penambangan data | dokumentasi penambangan data (berkas terpisah) |
| Final, berkas source code | `src/`, `notebooks/`, `app/`, `tests/` |
| Final, skor kinerja (leaderboard) | bagian Leaderboard README ini; `results/metrics.json` |
| Final, ketepatan metode | pemisahan per video, CV berkelompok per video, pemilihan model tanpa data uji, baseline, IK 95% |
| Final, presentasi dan demo | `streamlit run app/app.py` (5 menu); `docs/PANDUAN_GURU.md` |

Isi `results/tabel_makalah.xlsx`: Tabel 7 Tahap 1, 8 Tahap 2, 9 Pembanding, 10 Peta dan JSD, 11 Simulasi four-tier,
12 Konsistensi sub-materi, 13 Sub-topik, 14 Overfitting, 15 Contoh kesalahan, 16 Skor per kelas, 17 Semua
pendekatan Tahap 2 (CV), 18 Eksperimen final, 19 CV pembagian video acak, Kurva belajar, dan Alur data.

## Struktur folder

```
EduRemap/
├── app/            aplikasi Streamlit, model_t1/t2.joblib, metrics.json, bank_soal.json, contoh_data.csv
├── data/           hanya simulasi_30_siswa.xlsx (jawaban siswa rekaan untuk demo)
├── docs/           PANDUAN_GURU.md
├── model/          (opsional) checkpoint model lokal, lihat BACA_SAYA.txt
├── notebooks/      01 pengambilan data, 02 pelabelan dan κ, 03 pemodelan dan evaluasi
├── results/        tabel_makalah.xlsx, metrics.json, hasil eksperimen, gambar/
├── src/            pipeline model, eksperimen, peta hambatan, diagnosis, asesmen, dokumen
├── templates/      template Excel jawaban siswa
└── tests/          tes inti, aplikasi, alur, model final, notebook end-to-end
```

`tests/test_model_final.py` dan `tests/test_notebook_e2e.py` membutuhkan data asli di `data/`, jadi hanya berjalan
di salinan yang memiliki data tersebut.
