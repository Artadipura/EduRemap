"""Pengayaan output peta hambatan: sub-materi video, sub-topik komentar, dan contoh komentar yang mandiri.

Semuanya aturan sederhana di atas prediksi model yang sudah ada (tanpa label atau model baru):
- sub-materi ditentukan dari JUDUL video (bukan komentar), sehingga andal;
- sub-topik ditentukan dari kata kunci di komentar yang sudah diprediksi masuk suatu kategori;
- komentar "mandiri" adalah komentar yang bisa dipahami tanpa menonton video (tanpa "nomor", "menit",
  atau timestamp), sehingga layak ditampilkan sebagai contoh kepada guru.
"""
import re

import pandas as pd

SUB_MATERI = ["Aljabar", "Trigonometri", "Tak hingga", "Campuran"]
_ATURAN_SUB_MATERI = [
    ("Trigonometri", r"trigono|\bsin\b|\bcos\b|\btan\b"),
    ("Tak hingga", r"tak\s*hingga|tak\s*terhingga|pangkat tertinggi|di tak hingga"),
    ("Campuran", r"utbk|snbt|sbmptn|full|bab limit"),
]


def sub_materi(judul):
    """Sub-materi video dari judulnya. Default "Aljabar" (limit x→a bentuk aljabar)."""
    j = str(judul).lower()
    for nama, pola in _ATURAN_SUB_MATERI:
        if re.search(pola, j):
            return nama
    return "Aljabar"


SUBTOPIK = {
    "Prosedur": [
        ("Perkalian sekawan", r"sekawan|merasionalkan|rasionalkan|kali akar"),
        ("L'Hôpital / turunan", r"h[oô]pital|hospital|turunan|diturunkan|turunin|nurunin|penurunan"),
        ("Rumus limit trigonometri", r"\bsin|\bcos|\btan|trigono|identitas|kotak"),
        ("Bagi pangkat tertinggi", r"pangkat tertinggi|dibagi x|bagi x|tak\s*hingga|tak\s*terhingga|∞|~"),
        ("Pemfaktoran", r"faktor|horner|coret"),
        ("Pemisalan / ubah batas limit", r"pemisalan|permisalan|dimisalkan|misal(nya)? x|=\s*1/p|\bsec\b|batas"),
        ("Substitusi", r"substitusi|subtitusi|subsitusi|disubstitusi|dimasukkan|dimasukin|masukin"),
        ("Cara cepat vs. cara biasa", r"cara cepat|cepet|trik|beda.*(jawab|hasil)|hasil.*beda"),
        ("Cek jawaban latihan", r"jawab|bener (ga|gak|nggak|kah)|benar (ga|gak|tidak|kah)|^\s*\d\s*[.)]|dapat(nya)?\s*-?\d|ketemu"),
    ],
    "Prasyarat": [
        ("Nilai & identitas trigonometri", r"\bsin|\bcos|\btan|\bcot|\bsec|π|\bphi\b|\bpi\b|derajat|°"),
        ("Turunan dasar", r"turunan|diturunkan|turunin|nurunin|penurunan"),
        ("Bentuk akar & pecahan", r"akar|√|pecahan|penyebut|pembilang"),
        ("Memfaktorkan / bentuk kuadrat", r"faktor|kuadrat|x²|x\^2|\(x|persamaan"),
        ("Aritmetika & tanda (+/−)", r"\d\s*[\+\-x×\*/]\s*\d|tanda|\bmin\b|minus|negatif|positif|dikali|ditambah|\+|-"),
    ],
    "Konsep": [
        ("Bentuk 0/0 dan tak terdefinisi", r"0\s*/\s*0|tak tentu|terdefinisi|\d\s*/\s*0"),
        ("Limit tak hingga", r"tak\s*hingga|tak\s*terhingga|∞"),
        ("Makna limit, limit kiri/kanan", r"mendekati|kiri|kanan|arti|maksud|makna|coret|ada limit|limit itu ada|tidak ada|apa itu limit|syarat|kontinu|epsilon|delta"),
        ("Pembuktian/dasar rumus", r"bukti|pembuktian|dasar|kenapa rumus"),
    ],
    "Minta contoh": [
        ("Pembahasan langkah demi langkah", r"pembahasan|penjelasan|jelasin|jelaskan|caranya|langkah|bahas"),
        ("Soal latihan tambahan", r"soal|latihan|contoh|link"),
        ("Cara lain / cara cepat", r"cara lain|cara cepat|trik|singkat|l.?h[oô]spital"),
        ("Lanjutan / sub-bab lain", r"part|lanjutan|bagian|materi"),
    ],
}

_KONTEKS = re.compile(r"\b(no|nomor|nomer|nmr|menit|detik|soal ke|yg ke|yang ke)\b|\b\d{1,2}[:.]\d{2}\b|^\d+\s*[.)]")
_ISTILAH = re.compile(
    r"limit|mendekati|tak\s*hingga|tak\s*tentu|0/0|faktor|sekawan|akar|substitusi|subtitusi|turunan|h[oô]pital|"
    r"pangkat|penyebut|pembilang|pecahan|\bsin|\bcos|\btan|trigono|rumus|kuadrat|x²|x\^2|\bx\b")


def subtopik(teks, kategori):
    t = str(teks).lower()
    for nama, pola in SUBTOPIK.get(kategori, []):
        if re.search(pola, t):
            return nama
    return "Lainnya"


def mandiri(teks):
    """True bila komentar dapat dipahami tanpa video: tidak merujuk nomor/menit, cukup panjang, memuat istilah."""
    t = str(teks).lower().strip()
    n = len(t.split())
    return 6 <= n <= 45 and not _KONTEKS.search(t) and bool(_ISTILAH.search(t))


def perkaya(pred, daftar=None):
    """Menambahkan kolom sub_materi, subtopik, dan mandiri ke prediksi korpus.

    pred: DataFrame dengan video_id, teks_bersih, tahap1, tahap2.
    daftar: DataFrame daftar_video (video_id, judul, [sub_materi]). Kolom sub_materi di daftar
    (bila diisi) mengalahkan aturan judul, untuk koreksi manual.
    """
    p = pred.copy()
    if "sub_materi" not in p.columns:
        peta_sm = {}
        if daftar is not None and len(daftar):
            d = daftar.copy()
            otomatis = d["judul"].map(sub_materi) if "judul" in d else pd.Series("Aljabar", index=d.index)
            manual = d["sub_materi"].fillna("").astype(str).str.strip() if "sub_materi" in d else ""
            d["_sm"] = otomatis.where(manual == "", manual) if "sub_materi" in d else otomatis
            peta_sm = dict(zip(d["video_id"], d["_sm"]))
        p["sub_materi"] = p["video_id"].map(peta_sm).fillna("Aljabar")
    if "subtopik" not in p.columns:
        p["subtopik"] = ""
        m = p["tahap1"] == "Substantif"
        p.loc[m, "subtopik"] = [subtopik(t, k) for t, k in zip(p.loc[m, "teks_bersih"], p.loc[m, "tahap2"])]
    if "mandiri" not in p.columns:
        p["mandiri"] = p["teks_bersih"].map(mandiri)
    return p


def saring(pred, materi="Semua"):
    return pred if materi in (None, "", "Semua") else pred[pred["sub_materi"] == materi]


def sebaran_subtopik(pred, kategori):
    s = pred.loc[(pred["tahap1"] == "Substantif") & (pred["tahap2"] == kategori), "subtopik"]
    return s.value_counts()


def contoh_mandiri(pred, kategori, n=3, subtopik_utama=None):
    """Contoh komentar mandiri; pertanyaan didahulukan, subtopik teratas didahulukan, tanpa duplikat."""
    s = pred[(pred["tahap1"] == "Substantif") & (pred["tahap2"] == kategori) & pred["mandiri"]]
    if s.empty:
        return []
    s = s.assign(_tanya=~s["teks_bersih"].str.contains(r"\?"),
                 _utama=(s["subtopik"] != subtopik_utama) if subtopik_utama else False,
                 _pjg=(s["teks_bersih"].str.split().str.len() - 14).abs())
    s = s.sort_values(["_utama", "_tanya", "_pjg"], kind="stable")
    return s["teks_bersih"].drop_duplicates().head(n).tolist()


def konsistensi(pred, kategori=("Konsep", "Prosedur", "Prasyarat", "Minta contoh"), minimal=30):
    """Sebaran kategori (%) per sub-materi + JSD terhadap sebaran keseluruhan."""
    from eduremap_ml import jsd
    s = pred[pred["tahap1"] == "Substantif"]
    rows = []
    for sm in ["Semua"] + [x for x in SUB_MATERI if x in set(s["sub_materi"])]:
        g = s if sm == "Semua" else s[s["sub_materi"] == sm]
        if sm != "Semua" and len(g) < minimal:
            continue
        pr = g["tahap2"].value_counts(normalize=True).reindex(list(kategori)).fillna(0) * 100
        rows.append({"Sub-materi": sm, "Video": int(pred.loc[pred["sub_materi"].eq(sm) | (sm == "Semua"), "video_id"].nunique()),
                     "Komentar hambatan": len(g), **{k: round(float(v), 1) for k, v in pr.items()},
                     "JSD thd keseluruhan": 0.0 if sm == "Semua" else jsd(g["tahap2"], s["tahap2"], list(kategori))})
    return pd.DataFrame(rows)


def pemantik_terpilih(pred, prioritas, meta, n=5):
    """Pertanyaan pemantik yang ditulis tim per sub-topik, dipilih mengikuti sub-topik terbanyak.

    Bergiliran antarkategori sesuai prioritas agar tidak menumpuk di satu kategori.
    """
    bank = meta.get("pemantik_subtopik", {})
    antre = []
    for k in prioritas:
        urut = [st for st in sebaran_subtopik(pred, k).index if st != "Lainnya"]
        kal = [q for st in urut for q in bank.get(k, {}).get(st, [])]
        kal += [q for q in bank.get(k, {}).get("_umum", [])]
        antre.append(kal)
    out = []
    while len(out) < n and any(antre):
        for kal in antre:
            while kal:
                q = kal.pop(0)
                if q not in out:
                    out.append(q)
                    break
            if len(out) >= n:
                break
    return out
