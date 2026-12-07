"""Analisis data uji SETELAH model final ditetapkan (tidak dipakai untuk memilih model).

1. Sensitivitas label uji: skor model final dengan label uji hasil koreksi tim vs. label LLM sebelum koreksi.
2. Pengaruh kelas sangat kecil: macro-F1 Tahap 2 tanpa kelas Minta contoh (uji hanya 2 komentar).
3. Evaluasi end-to-end Tahap 1 → Tahap 2 (Noise + 4 jenis) pada komentar uji.
4. Pembanding: model Tahap 2 versi sebelumnya (TF-IDF + LR, C=10, balanced) dilatih ulang pada data latih yang sama.
Jalankan: python src/analisis_uji_final.py  → results/analisis_uji_final.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eduremap_ml as ml

KELAS = ["Konsep", "Minta contoh", "Prasyarat", "Prosedur"]


def main():
    lab = pd.read_csv(ROOT / "data/label/label_final.csv", dtype=str).fillna("")
    m1, m2 = joblib.load(ROOT / "app/model_t1.joblib"), joblib.load(ROOT / "app/model_t2.joblib")
    lat, u = lab[lab.split == "latih"], lab[lab.split == "uji"]
    tr2 = lat[(lat.label_final == "Substantif") & (lat.label_jenis != "")]
    lama = make_pipeline(ml.tfidf(), LogisticRegression(C=10, class_weight="balanced", max_iter=3000)).fit(list(tr2.teks_bersih), tr2.label_jenis)
    out = {"sensitivitas_label_uji": {}}
    for nama, rel, jen in (("label final (koreksi tim)", "label_final", "label_jenis"), ("label LLM sebelum koreksi", "label_llm", "label_llm_jenis")):
        t = u[(u[rel] == "Substantif") & (u[jen] != "")]
        y = t[jen].values
        r = {"n": int(len(t)), "distribusi": pd.Series(y).value_counts().to_dict()}
        for mn, m in (("final (ensembel)", m2), ("sebelumnya (TF-IDF+LR)", lama)):
            p = np.asarray(m.predict(list(t.teks_bersih)))
            r[mn] = {"macro_f1": round(float(f1_score(y, p, average="macro")), 3),
                     "macro_f1_tanpa_minta_contoh": round(float(f1_score(y, p, average="macro", labels=[k for k in KELAS if k != "Minta contoh"])), 3),
                     "accuracy": round(float((p == y).mean()), 3)}
        t1 = u[u[rel].isin(["Substantif", "Noise"])]
        r["tahap1_macro_f1"] = round(float(f1_score(t1[rel], m1.predict(list(t1.teks_bersih)), average="macro")), 3)
        out["sensitivitas_label_uji"][nama] = r
    t = u[u.label_final.isin(["Substantif", "Noise"])]
    gold = np.where(t.label_final == "Noise", "Noise", t.label_jenis)
    s1 = np.asarray(m1.predict(list(t.teks_bersih)), dtype=object)
    pred = s1.copy(); mk = s1 == "Substantif"
    pred[mk] = m2.predict(list(t.teks_bersih[mk]))
    out["end_to_end"] = {"n": int(len(t)), "macro_f1_5_kelas": round(float(f1_score(gold, pred, average="macro")), 3),
                         "macro_f1_4_jenis": round(float(f1_score(gold, pred, average="macro", labels=KELAS)), 3),
                         "f1_per_kelas": dict(zip(["Noise"] + KELAS, [round(float(x), 3) for x in f1_score(gold, pred, average=None, labels=["Noise"] + KELAS)])),
                         "substantif_terlewat_tahap1": int(((gold != "Noise") & (s1 == "Noise")).sum()), "substantif_uji": int((gold != "Noise").sum()),
                         "noise_lolos_ke_tahap2": int(((gold == "Noise") & mk).sum())}
    (ROOT / "results/analisis_uji_final.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
