"""Penentuan prioritas hambatan dan pemilihan soal asesmen."""
import pandas as pd

KATEGORI_DIAGNOSIS = ["Konsep", "Prosedur", "Prasyarat"]


def peta_hambatan(pred):
    """Jumlah komentar per kategori Tahap 2 (hanya komentar Substantif), urut terbanyak.

    Bila kolom tahap2_jelas ada, komentar yang ditandai "Belum jelas" tidak dihitung ke kategori mana pun.
    """
    m = pred["tahap1"] == "Substantif"
    if "tahap2_jelas" in pred.columns:
        m &= pred["tahap2_jelas"].astype(str).str.lower().isin(["true", "1"])
    s = pred.loc[m, "tahap2"].dropna()
    s = s[s != ""]
    return s.value_counts()


def kekuatan_bukti(n_komentar, n_video, f1_kelas=None):
    """Label sederhana seberapa kuat bukti dari komentar untuk satu kategori.

    Kuat   : ≥ 50 komentar dari ≥ 5 video dan F1 model untuk kelas itu ≥ 0,6
    Sedang : ≥ 15 komentar dari ≥ 3 video
    Terbatas: selain itu (atau F1 kelas < 0,4 di data uji)
    """
    if f1_kelas is not None and f1_kelas < 0.4:
        return "Terbatas"
    if n_komentar >= 50 and n_video >= 5 and (f1_kelas is None or f1_kelas >= 0.6):
        return "Kuat"
    if n_komentar >= 15 and n_video >= 3:
        return "Sedang"
    return "Terbatas"


def prioritas_diagnosis(pred):
    """Urutan kategori yang dapat didiagnosis dengan soal (Konsep/Prosedur/Prasyarat).

    "Minta contoh" adalah kebutuhan pengajaran, bukan miskonsepsi, sehingga tidak diuji dengan soal.
    Kategori yang tidak muncul di komentar diletakkan paling akhir.
    """
    peta = peta_hambatan(pred)
    ada = [k for k in peta.index if k in KATEGORI_DIAGNOSIS]
    return ada + [k for k in KATEGORI_DIAGNOSIS if k not in ada]


def pilih_soal(soal_list, prioritas, n, urut_subtopik=None, subtopik_soal=None):
    """Memilih n soal secara bergiliran mengikuti prioritas kategori.

    Dengan n >= 6, setiap kategori mendapat minimal dua soal (syarat aturan pengelompokan).
    urut_subtopik: dict kategori -> daftar sub-topik terurut dari yang paling sering di komentar;
    subtopik_soal: dict id soal -> sub-topik. Jika diberikan, di dalam satu kategori soal yang mengukur
    sub-topik terbanyak didahulukan.
    """
    def rank(s):
        if not urut_subtopik or not subtopik_soal:
            return 0
        daftar = list(urut_subtopik.get(s["kategori"], []))
        st = subtopik_soal.get(s["id"])
        return daftar.index(st) if st in daftar else len(daftar)
    antre = {k: sorted([s for s in soal_list if s["kategori"] == k], key=rank) for k in prioritas}
    terpilih = []
    while len(terpilih) < n and any(antre.values()):
        for k in prioritas:
            if antre[k] and len(terpilih) < n:
                terpilih.append(antre[k].pop(0))
    urut = {k: i for i, k in enumerate(prioritas)}
    terpilih.sort(key=lambda s: urut.get(s["kategori"], len(urut)))
    return terpilih


def soal_untuk_materi(soal_list, materi):
    """Kumpulan soal yang sesuai materi pilihan guru.

    Aljabar / Tak hingga / Trigonometri → hanya soal sub-materi itu (masing-masing 6 soal: 2 per kategori).
    Semua / Campuran → seluruh bank. Guru trigonometri tidak pernah mendapat soal aljabar, dan sebaliknya.
    """
    if materi in ("Aljabar", "Tak hingga", "Trigonometri"):
        return [s for s in soal_list if s.get("sub_materi", "Aljabar") == materi]
    return list(soal_list)


def persen(seri):
    tot = seri.sum()
    return (seri / tot * 100).round(1) if tot else seri.astype(float)


def perbandingan_kelas(pred, hasil_kelas, kategori=KATEGORI_DIAGNOSIS):
    """Persentase per kategori: dugaan dari komentar vs. temuan di kelas."""
    peta = peta_hambatan(pred).reindex(kategori).fillna(0)
    tag = pd.Series([t for lst in hasil_kelas["_tags"] for t in lst if t in kategori], dtype="object")
    kelas = tag.value_counts().reindex(kategori).fillna(0)
    return pd.DataFrame({"Dugaan dari komentar (%)": persen(peta), "Temuan di kelas (%)": persen(kelas)})
