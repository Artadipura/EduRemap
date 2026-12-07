"""Komentar sintetis untuk pengujian kode dan data contoh aplikasi. BUKAN data penelitian."""
import numpy as np
import pandas as pd

POLA = {
    ("Substantif", "Konsep"): [
        "kenapa kalau disubstitusi jadi 0/0 ga bisa langsung dijawab", "kak maksud limit mendekati itu apa sih",
        "kok 0/0 ga bisa jadi jawaban akhirnya", "bentuk tak tentu itu artinya apa kak", "aku masih bingung kenapa limitnya ada padahal f nya ga terdefinisi",
        "tak hingga dibagi tak hingga kok jadi 2", "kenapa limit beda sama nilai fungsinya",
    ],
    ("Substantif", "Prosedur"): [
        "kenapa harus dikali sekawan dulu kak", "bagian kali sekawan aku masih ga ngerti", "kak itu dibagi x pangkat tertinggi kenapa",
        "kok setelah difaktorkan langsung dicoret", "langkah substitusi terakhirnya gimana kak", "sekawan nya kenapa ditaruh di atas dan bawah",
        "cara faktorin penyebutnya gimana kak",
    ],
    ("Substantif", "Prasyarat"): [
        "x kuadrat min 9 itu difaktorkan jadi apa", "aku lupa cara faktorin bentuk kuadrat", "akar x+4 kenapa ga bisa dipisah jadi akar x + 2",
        "pecahan aljabar nyederhanainnya gimana", "x pangkat 3 min 8 faktornya apa kak", "kenapa x kuadrat dibagi x jadi x",
    ],
    ("Substantif", "Minta contoh"): [
        "kak ada contoh yang lebih gampang ga", "minta contoh soal lain dong kak", "bisa kasih cara lain kak", "kak bahas soal yang lebih mudah dulu dong",
        "contoh yang limit tak hingga ada ga kak",
    ],
    ("Noise", None): [
        "makasih kak sangat membantu", "hadir", "keren banget penjelasannya", "kak kapan upload materi turunan?", "mantap jelas sekali",
        "disuruh guru nonton video ini", "absen dulu", "semangat kak", "besok ulangan doain ya", "video kakak enak dipahami",
        "terima kasih banyak kak", "nonton jam 2 malem", "subscribe udah kak",
    ],
}


def buat(n=600, seed=0, p_sub=0.35, p_acak=0.0):
    """p_acak: proporsi label yang sengaja diacak agar skor model tidak sempurna (untuk data contoh)."""
    rng = np.random.default_rng(seed)
    kunci = list(POLA)
    sub = [k for k in kunci if k[0] == "Substantif"]
    rows = []
    for i in range(n):
        k = sub[rng.integers(len(sub))] if rng.random() < p_sub else ("Noise", None)
        t = POLA[k][rng.integers(len(POLA[k]))]
        tambahan = rng.choice(["", " kak", " ya", " makasih", " dong", " deh", "!!", " wkwk"])
        lab, jenis = k[0], k[1] or ""
        if rng.random() < p_acak:
            lab = "Noise" if lab == "Substantif" else "Substantif"
            jenis = "" if lab == "Noise" else sub[rng.integers(len(sub))][1]
        elif lab == "Substantif" and rng.random() < p_acak:
            jenis = sub[rng.integers(len(sub))][1]
        rows.append({"teks": t + tambahan, "label_final": lab, "label_jenis": jenis})
    return pd.DataFrame(rows)
