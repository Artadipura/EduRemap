"""Eksperimen pemilihan pendekatan Tahap 2 (jenis hambatan) – HANYA data latih, validasi silang berkelompok per video.

Data uji tidak disentuh di sini. Skrip ini mendokumentasikan semua kandidat yang dicoba saat revisi, termasuk yang
tidak dipilih, agar pemilihan dapat diperiksa ulang.

Jalankan dari folder proyek:
    python src/eksperimen_tahap2.py               # kandidat TF-IDF dan TF-IDF+leksikon (±2 menit)
    python src/eksperimen_tahap2.py --embedding   # + embedding kalimat (unduh model, ±20–40 menit di CPU)
Keluaran: results/eksperimen_tahap2_cv.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eduremap_ml as ml

EMBEDDING = {
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", "query: "),
    "multilingual-e5-large": ("intfloat/multilingual-e5-large", "query: "),
    "paraphrase-multilingual-mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", ""),
    "LaBSE": ("sentence-transformers/LaBSE", ""),
    "all-indo-e5-small": ("LazarusNLP/all-indo-e5-small-v4", ""),
    "indoSBERT-large": ("denaya/indoSBERT-large", ""),
}


def data_latih_t2():
    lab = pd.read_csv(ROOT / "data/label/label_final.csv", dtype=str).fillna("")
    pv = json.loads((ROOT / "data/pembagian_video.json").read_text())
    lab = lab[~lab.video_id.isin(pv["uji"])]
    d = lab[(lab.label_final == "Substantif") & (lab.label_jenis != "")].reset_index(drop=True)
    return d


def cv(fit_pred, d, seeds=(0, 1, 2), k=5):
    skor, akurasi = [], []
    for sd in seeds:
        y_all, p_all = [], []
        for tr, va in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=sd).split(d, d.label_jenis, d.video_id):
            p_all += list(fit_pred(tr, va)); y_all += list(d.label_jenis.iloc[va])
        skor.append(f1_score(y_all, p_all, average="macro"))
        akurasi.append(np.mean(np.array(y_all) == np.array(p_all)))
    return round(float(np.mean(skor)), 3), round(float(np.std(skor)), 3), round(float(np.mean(akurasi)), 3)


def teks(est, d):
    return lambda tr, va: clone(est).fit(d.teks_bersih.iloc[tr], d.label_jenis.iloc[tr]).predict(d.teks_bersih.iloc[va])


def main(pakai_embedding=False):
    d = data_latih_t2()
    print(f"Data latih Tahap 2: {len(d)} komentar, {d.video_id.nunique()} video, {d.label_jenis.value_counts().to_dict()}")
    baris = []

    def catat(kelompok, nama, hasil):
        baris.append({"Kelompok": kelompok, "Kandidat": nama, "Macro-F1 CV": hasil[0], "SD antar-seed": hasil[1],
                      "Accuracy CV": hasil[2]})
        print(f"{kelompok:22s} {nama:48s} {hasil[0]:.3f} ± {hasil[1]:.3f} (acc {hasil[2]:.3f})", flush=True)

    kand = {
        "TF-IDF": {
            "TF-IDF + Naive Bayes (α=0.1)": make_pipeline(ml.tfidf(), MultinomialNB(alpha=0.1)),
            "TF-IDF + Complement NB (α=0.3)": make_pipeline(ml.tfidf(), ComplementNB(alpha=0.3)),
            "TF-IDF + Linear SVM (C=0.5)": make_pipeline(ml.tfidf(), LinearSVC(class_weight="balanced", C=0.5)),
            "TF-IDF + Logistic Regression (C=10)": make_pipeline(ml.tfidf(), LogisticRegression(class_weight="balanced", C=10, max_iter=3000)),
            "TF-IDF karakter saja + NB": make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True), MultinomialNB(alpha=0.1)),
        },
        "TF-IDF + leksikon": {},
    }
    for b in (1.0, 2.0, 3.0):
        for a in (0.1, 0.3, 1.0):
            kand["TF-IDF + leksikon"][f"TF-IDF+Leksikon(b={b}) + Complement NB (α={a})"] = make_pipeline(ml.tfidf_leksikon(b), ComplementNB(alpha=a))
        kand["TF-IDF + leksikon"][f"TF-IDF+Leksikon(b={b}) + Logistic Regression (C=10)"] = make_pipeline(
            ml.tfidf_leksikon(b), LogisticRegression(class_weight="balanced", C=10, max_iter=3000))
        kand["TF-IDF + leksikon"][f"TF-IDF+Leksikon(b={b}) + Linear SVM (C=0.5)"] = make_pipeline(
            ml.tfidf_leksikon(b), LinearSVC(class_weight="balanced", C=0.5))
    for kel, isi in kand.items():
        for nama, est in isi.items():
            catat(kel, nama, cv(teks(est, d), d))

    if pakai_embedding:
        from sentence_transformers import SentenceTransformer
        cache = ROOT / "results/cache_embedding"
        cache.mkdir(parents=True, exist_ok=True)
        for kode, (hf, awalan) in EMBEDDING.items():
            f = cache / f"{kode}_latih_t2.npy"
            if f.exists():
                E = np.load(f)
            else:
                E = SentenceTransformer(hf, device="cpu").encode([awalan + t for t in d.teks_bersih], batch_size=32,
                                                                 normalize_embeddings=True, show_progress_bar=False)
                np.save(f, E)
            for C in (1, 3, 10):
                fp = lambda tr, va, C=C: LogisticRegression(class_weight="balanced", C=C, max_iter=5000).fit(
                    E[tr], d.label_jenis.iloc[tr]).predict(E[va])
                catat("Embedding kalimat", f"{kode} + Logistic Regression (C={C})", cv(fp, d))
            L = ml.FiturLeksikon(1.0)
            Lm = L.transform(d.teks_bersih).toarray()
            fp = lambda tr, va: LogisticRegression(class_weight="balanced", C=10, max_iter=5000).fit(
                np.hstack([E[tr], Lm[tr]]), d.label_jenis.iloc[tr]).predict(np.hstack([E[va], Lm[va]]))
            catat("Embedding + leksikon", f"{kode} + leksikon + Logistic Regression (C=10)", cv(fp, d))

    a = pd.read_excel(ROOT / "data/label/subset_kappa_A.xlsx", dtype=str).fillna("")
    lab = pd.read_csv(ROOT / "data/label/label_final.csv", dtype=str).fillna("")
    m = a.merge(lab, on="comment_id")
    s = m[(m.A_relevansi == "Substantif") & (m.label_final == "Substantif") & (m.A_jenis != "") & (m.label_jenis != "")]
    if len(s) >= 10:
        baris.append({"Kelompok": "Rujukan manusia", "Kandidat": f"Anotator A vs. label acuan (n={len(s)})",
                      "Macro-F1 CV": round(float(f1_score(s.label_jenis, s.A_jenis, average="macro")), 3),
                      "SD antar-seed": None, "Accuracy CV": round(float((s.label_jenis == s.A_jenis).mean()), 3),
                      "Catatan": f"κ = {cohen_kappa_score(s.label_jenis, s.A_jenis):.3f}"})
    out = pd.DataFrame(baris)
    out.to_csv(ROOT / "results/eksperimen_tahap2_cv.csv", index=False)
    print("Tersimpan: results/eksperimen_tahap2_cv.csv")
    return out


if __name__ == "__main__":
    main("--embedding" in sys.argv)
