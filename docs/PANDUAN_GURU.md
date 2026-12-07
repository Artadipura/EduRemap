# Panduan Guru EduRemap

EduRemap dipakai guru untuk menyiapkan pembelajaran limit fungsi dan memeriksa pemahaman siswa. Aplikasi memakai dua
sumber informasi yang dibaca terpisah:

| Bagian | Sumber | Makna |
|---|---|---|
| Peta hambatan (menu 1) | Komentar publik di video YouTube limit fungsi, diklasifikasikan model | Dugaan awal tentang bagian materi yang sering membingungkan, belum diagnosis siswa di kelas. |
| Hasil kelas (menu 3 dan 4) | Jawaban asesmen four-tier dari siswa di kelas | Dasar untuk menyimpulkan kondisi kelas dan menentukan tindak lanjut. |

Aplikasi dijalankan dengan `pip install -r requirements.txt`, lalu `streamlit run app/app.py`.

## Alur kerja

1. Materi dipilih di panel kiri: limit aljabar, limit tak hingga, limit trigonometri, atau semua. Pilihan ini
   berlaku untuk menu 1, 2, dan 4.
2. Menu 1, Persiapan Mengajar, berisi:
   - Prioritas hambatan: kategori yang paling sering muncul di komentar.
   - Seberapa kuat buktinya?: jumlah komentar, jumlah video, dan keandalan model per kategori (Kuat, Sedang, atau
     Terbatas). Kategori dengan bukti Terbatas paling lemah dasarnya.
   - Bagian materi yang paling sering dikeluhkan: sub-topik dari istilah di komentar, misalnya "sekawan" atau
     "nilai trigonometri".
   - Contoh ungkapan siswa: dipilih otomatis, jadi perlu diperiksa sebelum dikutip.
   - Unduhan semua komentar pendukung (CSV). Setiap baris memuat tautan ke komentar asli di YouTube, sehingga setiap
     angka dapat ditelusuri ke buktinya.
   - Ringkasan Persiapan (Word) sebagai bahan RPP atau modul ajar.
3. Menu 2, Buat Asesmen, memilih soal four-tier dari sub-materi yang dipilih (6 soal per sub-materi: 2 Konsep,
   2 Prosedur, 2 Prasyarat) dan mengurutkannya mengikuti prioritas dari komentar. Setiap soal menampilkan indikator
   yang diperiksa. Lembar soal, kunci dan panduan guru, serta template Excel jawaban dapat diunduh.
4. Siswa mengerjakan asesmen dalam sekitar 15 sampai 20 menit. Setiap soal punya 4 tingkat: jawaban, yakin atau
   tidak, alasan, serta yakin atau tidak.
5. Di menu 3, Hasil Kelas, jawaban siswa disalin ke template Excel (semua sel memakai dropdown), lalu diunggah.
6. Menu 4, Tindak Lanjut, menampilkan kelompok siswa dan dasar kesimpulan tiap siswa, beserta rencana tindak lanjut
   dalam format Word.

## Penafsiran jawaban

| Jawaban | Alasan | Yakin keduanya? | Status per soal |
|---|---|---|---|
| Benar | Benar | Ya | Paham |
| Benar | Benar | Ada yang tidak | Paham, belum yakin |
| Benar | Salah | – | Benar kebetulan (hambatan sesuai alasan yang dipilih) |
| Salah | Salah | Ya | Miskonsepsi (hambatan sesuai alasan yang dipilih) |
| Salah | Salah | Ada yang tidak | Belum tahu |
| Salah | Benar | – | Salah prosedur/ceroboh (Ketelitian) |

Siswa dikelompokkan dengan aturan berikut, diperiksa berurutan:

1. Menjawab kurang dari 75% soal (6 soal: minimal 5; 8 soal: minimal 6): Data belum cukup. Tidak ada kesimpulan
   untuk siswa ini sampai jawabannya lengkap atau ada pengamatan di pertemuan berikutnya.
2. Semua soal yang dijawab berstatus Paham: Siap (pengayaan).
3. Status Belum tahu muncul pada sedikitnya separuh soal: Belum tahu (ajar ulang dasar).
4. Alasan dengan jenis hambatan yang sama dipilih sedikitnya 2 kali: Hambatan Konsep, Prosedur, Prasyarat, atau
   Ketelitian.
5. Hambatan hanya muncul sekali: Perlu observasi. Satu jawaban salah tidak dijadikan kesimpulan penyebab kesulitan.

Kolom Dasar kesimpulan mencatat alasan setiap pengelompokan, misalnya "Alasan bertanda Prasyarat dipilih pada
2 soal".

## Batasan

- Peta komentar menggambarkan komentator publik di YouTube, belum tentu kelas tertentu. Grafik "Dugaan dari komentar
  vs. temuan di kelas" di menu 4 hanya menunjukkan keselarasan awal. Bila polanya berbeda, hasil kelas yang dipakai.
- Jenis hambatan dari komentar adalah prediksi awal model. Penyaringan komentar (Tahap 1) cukup andal, sedangkan
  pembedaan jenis hambatan (Tahap 2) masih terbatas. Angka lengkapnya ada di menu 5, Bukti Model.
- Minta contoh menandakan kebutuhan pengajaran, seperti contoh tambahan atau cara penyelesaian lain, bukan
  miskonsepsi. Karena itu kategori ini tidak diuji dengan soal dan hanya dipakai sebagai petunjuk untuk menyiapkan
  contoh dan latihan bertahap.
- Kunci bank soal sudah diperiksa secara simbolik, tetapi validitas empirisnya pada siswa belum diuji. Hasil asesmen
  perlu dibaca bersama pengamatan guru di kelas.
