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

Data asli (folder `data/` dan `app/predictions.csv`) tidak dipublikasikan karena memuat komentar pengguna
YouTube, sebagian di antaranya berisi nama siswa. Sebagai gantinya, `app/contoh_data.csv` berisi 14 komentar
rekaan dengan kolom yang sama agar aplikasi tetap dapat dijalankan.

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
| 1. Substantif vs. Noise | IndoBERT + Logistic Regression | 0,958 | - |
| 2. Jenis hambatan | Ensembel LaBSE + IndoBERT + TF-IDF | 0,764 | 0,709 |

Confusion matrix dan kurva belajar ada di `results/gambar/`, tabel lengkap di `results/tabel_makalah.xlsx`.

## Struktur folder

```
EduRemap/
├── app/            aplikasi Streamlit, model_t1/t2.joblib, metrics.json, bank_soal.json, contoh_data.csv
├── docs/           PANDUAN_GURU.md
├── model/          (opsional) checkpoint model lokal, lihat BACA_SAYA.txt
├── notebooks/      01 pengambilan data, 02 pelabelan dan κ, 03 pemodelan dan evaluasi
├── results/        tabel_makalah.xlsx, metrics.json, hasil eksperimen, gambar/
├── src/            pipeline model, eksperimen, peta hambatan, diagnosis, asesmen, dokumen
├── templates/      template Excel jawaban siswa
└── tests/          tes inti, aplikasi, alur, model final, notebook end-to-end
```

`tests/test_model_final.py` dan `tests/test_notebook_e2e.py` membutuhkan folder `data/`, jadi hanya berjalan di
salinan yang memiliki data asli.
