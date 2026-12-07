"""Membuat data contoh sintetis agar aplikasi bisa dijalankan sebelum hasil penelitian asli ada.

Menghasilkan:
  app/model_t1.joblib, app/model_t2.joblib, app/predictions.csv, app/metrics.json  (bertanda "contoh": true)
  data/simulasi_30_siswa.xlsx   (jawaban four-tier simulasi untuk demo menu Hasil Kelas)
  templates/EduRemap_Template_Jawaban_8soal.xlsx (template kosong 8 soal)

Notebook 03 menimpa semua berkas app/ di atas dengan hasil asli. Angka dari data contoh tidak dipakai di makalah.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import eduremap_ml as ml
import sintetis
from asesmen import pilih_soal, prioritas_diagnosis
from diagnosis import muat_bank
from template_excel import buat_template

PROFIL = ([("Siap", 6), ("Konsep", 8), ("Prosedur", 7), ("Prasyarat", 4), ("Belum tahu", 3), ("Ceroboh", 2)])
NAMA = ["Adit", "Bunga", "Cahya", "Dimas", "Elsa", "Fajar", "Gita", "Hana", "Irfan", "Jihan", "Kevin", "Laras",
        "Maya", "Naufal", "Oki", "Putri", "Qori", "Rafi", "Salsa", "Tegar", "Umi", "Vino", "Wulan", "Xena",
        "Yoga", "Zahra", "Alya", "Bima", "Citra", "Dafa"]


def jawab_simulasi(profil, soal, rng):
    """Satu jawaban four-tier sesuai profil siswa."""
    huruf = list("ABCD")
    salah_j = [h for h in huruf if h != soal["kunci"]]
    salah_a = [h for h in huruf if h != soal["kunci_alasan"]]
    if profil == "Siap":
        return soal["kunci"], rng.choice(["Ya", "Ya", "Ya", "Tidak"]), soal["kunci_alasan"], "Ya"
    if profil == "Belum tahu":
        return rng.choice(huruf), "Tidak", rng.choice(salah_a), "Tidak"
    if profil == "Ceroboh":
        return (rng.choice(salah_j), "Ya", soal["kunci_alasan"], "Ya") if rng.random() < 0.6 else \
            (soal["kunci"], "Ya", soal["kunci_alasan"], "Ya")
    sesuai = [h for h, t in soal["tag_alasan"].items() if t == profil]
    if sesuai and rng.random() < 0.85:
        a = rng.choice(sesuai)
        j = soal["kunci"] if rng.random() < 0.3 else rng.choice(salah_j)
        return j, "Ya", a, "Ya"
    return soal["kunci"], "Ya", soal["kunci_alasan"], rng.choice(["Ya", "Tidak"])


def main():
    rng = np.random.default_rng(42)
    app = ROOT / "app"

    d = sintetis.buat(700, seed=3, p_acak=0.12)
    d["teks_bersih"] = d["teks"].map(ml.bersih)
    tr, te = d.iloc[:500], d.iloc[500:]
    h1, m1, p1 = ml.evaluasi_semua(tr.teks_bersih, tr.label_final, te.teks_bersih, te.label_final,
                                   ("Aturan kata kunci", ml.baseline_kata_kunci(te.teks_bersih)), verbose=False)
    b1 = ml.model_terbaik(h1)
    s_tr, s_te = tr[tr.label_final == "Substantif"], te[te.label_final == "Substantif"]
    mayor = s_tr.label_jenis.value_counts().idxmax()
    h2, m2, p2 = ml.evaluasi_semua(s_tr.teks_bersih, s_tr.label_jenis, s_te.teks_bersih, s_te.label_jenis,
                                   ("Kamus kata kunci", ml.baseline_kamus(s_te.teks_bersih, mayor)), verbose=False)
    b2 = ml.model_terbaik(h2)
    joblib.dump(m1[b1], app / "model_t1.joblib")
    joblib.dump(m2[b2], app / "model_t2.joblib")

    korpus = sintetis.buat(1500, seed=7)
    korpus["video_id"] = [f"CONTOH{(i % 10) + 1:02d}" for i in range(len(korpus))]
    korpus["teks_bersih"] = korpus["teks"].map(ml.bersih)
    korpus["tahap1"] = m1[b1].predict(korpus.teks_bersih)
    mask = korpus.tahap1 == "Substantif"
    korpus["tahap2"] = ""
    korpus.loc[mask, "tahap2"] = m2[b2].predict(korpus.loc[mask, "teks_bersih"])
    korpus[["video_id", "teks_bersih", "tahap1", "tahap2"]].to_csv(app / "predictions.csv", index=False)

    y = te.label_final.values
    metrics = {
        "contoh": True,
        "catatan": "DATA CONTOH dari komentar sintetis. Ganti dengan hasil notebook 03 sebelum dipakai.",
        "data": {"komentar_mentah": int(len(korpus)), "video": 10, "berlabel": int(len(d)),
                 "uji": int(len(te)), "substantif_berlabel": int((d.label_final == "Substantif").sum())},
        "kappa": {"anotator_A_vs_B": 0.78, "llm_vs_final": 0.71, "n_subset": 150},
        "tahap1": h1, "tahap2": h2, "terbaik": {"tahap1": b1, "tahap2": b2},
        "pembanding": {
            "Sentimen negatif (Chalkias et al., 2023)": ml.nilai_biner(y, np.where(
                te.teks_bersih.str.contains("bingung|ga ngerti|lupa"), "Substantif", "Noise")),
            "Tanda tanya (Ming et al., 2025)": ml.nilai_biner(y, np.where(
                te.teks_bersih.str.contains(r"\?"), "Substantif", "Noise")),
            "EduRemap": ml.nilai_biner(y, p1[b1]),
        },
        "jsd": {"Kata kunci mentah": ml.jsd(s_te.label_jenis, ml.baseline_kamus(te.teks_bersih, mayor)),
                "EduRemap": ml.jsd(s_te.label_jenis, m2[b2].predict(te.teks_bersih[p1[b1] == "Substantif"]))},
        "lintas_topik": {"macro_f1": None},
    }
    (app / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    bank, by_id = muat_bank(app / "bank_soal.json")
    import pandas as pd
    pred = pd.read_csv(app / "predictions.csv")
    soal = pilih_soal(bank["soal"], prioritas_diagnosis(pred), 8)
    ids = [s["id"] for s in soal]
    profil = [p for p, n in PROFIL for _ in range(n)]
    rng.shuffle(profil)
    isi = []
    for nama, pf in zip(NAMA, profil):
        isi.append((nama, [tuple(str(v) for v in jawab_simulasi(pf, s, rng)) for s in soal]))
    isi[4][1][7] = (None, None, None, None)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "simulasi_30_siswa.xlsx").write_bytes(buat_template(ids, isi=isi, n_baris=30))
    (ROOT / "data" / "simulasi_profil_KUNCI_UJI.json").write_text(
        json.dumps(dict(zip(NAMA, profil)), indent=2, ensure_ascii=False))
    (ROOT / "templates").mkdir(exist_ok=True)
    (ROOT / "templates" / "EduRemap_Template_Jawaban_8soal.xlsx").write_bytes(buat_template(ids))
    print("Model contoh:", b1, "/", b2)
    print("Urutan soal simulasi:", ids)


if __name__ == "__main__":
    main()
