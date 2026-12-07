# Panduan Guru EduRemap

EduRemap membantu Anda mempersiapkan pembelajaran limit fungsi dan memeriksa pemahaman siswa. Aplikasi ini memakai
dua jenis informasi yang berbeda. Baca keduanya secara terpisah:

| | Asal informasi | Artinya |
|---|---|---|
| Peta hambatan (menu 1) | Komentar publik di video YouTube limit fungsi, diklasifikasikan oleh model | Dugaan awal tentang bagian materi yang sering membingungkan. Informasi ini belum menjadi diagnosis siswa Anda. |
| Hasil kelas (menu 3 dan 4) | Jawaban asesmen four-tier yang dikerjakan siswa Anda | Dasar untuk menyimpulkan kondisi kelas dan menentukan tindak lanjut. |

Menjalankan aplikasi: `pip install -r requirements.txt`, lalu `streamlit run app/app.py`.

## Alur kerja

1. Pilih materi di panel kiri: limit aljabar, limit tak hingga, limit trigonometri, atau semua. Pilihan ini
   memengaruhi menu 1, 2, dan 4.
2. Buka menu 1, Persiapan Mengajar, dan baca bagian berikut.
   - Prioritas hambatan: kategori yang paling sering diungkapkan di komentar.
   - Seberapa kuat buktinya?: jumlah komentar, jumlah video, dan keandalan model per kategori (Kuat, Sedang, atau
     Terbatas). Baca kategori dengan bukti Terbatas dengan sangat hati-hati.
   - Bagian materi yang paling sering dikeluhkan: sub-topik dari istilah di komentar, misalnya "sekawan" atau
     "nilai trigonometri".
   - Contoh ungkapan siswa: aplikasi memilihnya secara otomatis. Periksa dulu sebelum mengutipnya.
   - Unduh semua komentar pendukung (CSV): setiap baris memuat tautan ke komentar asli di YouTube, jadi setiap angka
     dapat ditelusuri ke buktinya.
   - Unduh Ringkasan Persiapan (Word) untuk menyusun RPP atau modul ajar.
3. Buka menu 2, Buat Asesmen. Aplikasi memilih soal four-tier dari sub-materi yang Anda pilih (6 soal per
   sub-materi: 2 Konsep, 2 Prosedur, 2 Prasyarat) dan mengurutkannya mengikuti prioritas dari komentar. Setiap soal
   menampilkan indikator yang diperiksa. Unduh lembar soal, kunci dan panduan guru, serta template Excel jawaban.
4. Minta siswa mengerjakan asesmen (sekitar 15 sampai 20 menit). Setiap soal punya 4 tingkat: jawaban, yakin atau
   tidak, alasan, serta yakin atau tidak.
5. Buka menu 3, Hasil Kelas. Salin jawaban siswa ke template Excel (semua sel memakai dropdown), lalu unggah.
6. Buka menu 4, Tindak Lanjut. Lihat kelompok siswa dan dasar kesimpulan tiap siswa, lalu unduh rencana tindak lanjut.

## Cara jawaban ditafsirkan

| Jawaban | Alasan | Yakin keduanya? | Status per soal |
|---|---|---|---|
| Benar | Benar | Ya | Paham |
| Benar | Benar | Ada yang tidak | Paham, belum yakin |
| Benar | Salah | – | Benar kebetulan (hambatan sesuai alasan yang dipilih) |
| Salah | Salah | Ya | Miskonsepsi (hambatan sesuai alasan yang dipilih) |
| Salah | Salah | Ada yang tidak | Belum tahu |
| Salah | Benar | – | Salah prosedur/ceroboh (Ketelitian) |

Aplikasi mengelompokkan siswa dengan aturan berikut, diperiksa berurutan:

1. Siswa menjawab kurang dari 75% soal (6 soal: minimal 5; 8 soal: minimal 6): Data belum cukup. Aplikasi tidak
   menarik kesimpulan apa pun untuk siswa ini. Minta siswa melengkapi jawabannya, atau amati di pertemuan berikutnya.
2. Semua soal yang dijawab berstatus Paham: Siap (pengayaan).
3. Status Belum tahu muncul pada sedikitnya separuh soal: Belum tahu (ajar ulang dasar).
4. Alasan dengan jenis hambatan yang sama dipilih sedikitnya 2 kali: Hambatan Konsep, Prosedur, Prasyarat, atau
   Ketelitian.
5. Hambatan baru muncul sekali: Perlu observasi. Satu jawaban salah tidak dijadikan kesimpulan penyebab kesulitan.

Kolom Dasar kesimpulan menuliskan alasan setiap pengelompokan, misalnya "Alasan bertanda Prasyarat dipilih pada
2 soal".

## Yang perlu diingat

- Peta komentar menggambarkan komentator publik di YouTube, belum tentu kelas Anda. Grafik "Dugaan dari komentar vs.
  temuan di kelas" di menu 4 hanya menunjukkan keselarasan awal. Bila polanya berbeda, ikuti hasil kelas Anda.
- Jenis hambatan dari komentar adalah prediksi awal model. Penyaringan komentar (Tahap 1) cukup andal, sedangkan
  pembedaan jenis hambatan (Tahap 2) masih terbatas. Angka lengkapnya ada di menu 5, Bukti Model.
- Minta contoh menandakan kebutuhan pengajaran, seperti contoh tambahan atau cara penyelesaian lain, dan tidak
  menandakan miskonsepsi. Karena itu kategori ini tidak diuji dengan soal. Pakai kategori ini sebagai petunjuk untuk
  menyiapkan contoh dan latihan bertahap.
- Tim menyusun bank soal dan memeriksa kuncinya secara simbolik. Validitas empirisnya pada siswa belum diuji, jadi
  baca hasil asesmen bersama pengamatan Anda sendiri di kelas.
