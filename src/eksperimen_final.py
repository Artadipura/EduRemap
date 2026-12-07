"""Eksperimen pemilihan model Tahap 1 dan Tahap 2 – HANYA data latih, CV berkelompok per video, beberapa seed.

Protokol:
- Data: data/label/label_final.csv (label final hasil pemeriksaan tim), split dari data/pembagian_video.json.
- StratifiedGroupKFold 5 lipatan per video_id, seed 0–4 (pemilihan) dan 10–19 (konfirmasi kandidat teratas).
- TF-IDF dan pengklasifikasi di-fit di lipatan latih saja. Embedding LaBSE/IndoBERT adalah model beku (tidak belajar dari
  data ini) sehingga boleh dihitung sekali untuk semua teks; fitur leksikon tidak belajar.
- Data uji TIDAK dipakai di skrip ini.

Jalankan dari folder proyek:  python src/eksperimen_final.py
Keluaran: results/eksperimen_final_cv.csv (semua kandidat), results/eksperimen_final_cm.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eduremap_ml as ml

CACHE = ROOT / "results/cache_embedding"


def muat():
    lab = pd.read_csv(ROOT / "data/label/label_final.csv", dtype=str).fillna("")
    pv = json.loads((ROOT / "data/pembagian_video.json").read_text())
    lat = lab[~lab.video_id.isin(pv["uji"])]
    d1 = lat[lat.label_final.isin(["Substantif", "Noise"])].reset_index(drop=True).assign(y=lambda d: d.label_final)
    d2 = lat[(lat.label_final == "Substantif") & (lat.label_jenis != "")].reset_index(drop=True).assign(y=lambda d: d.label_jenis)
    return d1, d2


def embed(teks, kode):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{kode}_teks.parquet"
    ada = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["teks", "v"])
    kunci = set(ada.teks)
    baru = [t for t in dict.fromkeys(teks) if t not in kunci]
    if baru:
        if kode == "labse":
            from sentence_transformers import SentenceTransformer
            E = SentenceTransformer(ml.NAMA_EMBEDDING, device="cpu").encode(baru, batch_size=32, normalize_embeddings=True,
                                                                          show_progress_bar=False)
        else:
            E = ml.IndoBERTEmbedder().transform(pd.Series(baru))
        tambah = pd.DataFrame({"teks": baru, "v": list(np.asarray(E, dtype=np.float32))})
        ada = pd.concat([ada, tambah], ignore_index=True) if len(ada) else tambah
        ada.to_parquet(f)
    peta = dict(zip(ada.teks, ada.v))
    return np.vstack([np.asarray(peta[t]) for t in teks])


def lex(teks, b):
    return ml.FiturLeksikon(b).transform(list(teks)).toarray() if b else np.zeros((len(teks), 0))


def fitur(teks, rep, b):
    bag = []
    if "labse" in rep:
        bag.append(embed(list(teks), "labse"))
    if "indobert" in rep:
        bag.append(embed(list(teks), "indobert"))
    bag.append(lex(teks, b))
    return np.hstack(bag)


def m_emb(rep="labse", b=1.0, clf="lr", C=10.0, cw="balanced"):
    def fp(t_tr, y_tr, t_va):
        Xtr, Xva = fitur(t_tr, rep, b), fitur(t_va, rep, b)
        m = (LogisticRegression(C=C, class_weight=cw, max_iter=5000) if clf == "lr" else LinearSVC(C=C, class_weight=cw))
        return m.fit(Xtr, y_tr).predict(Xva)
    return fp


def m_teks(est):
    from sklearn.base import clone
    return lambda t_tr, y_tr, t_va: clone(est).fit(list(t_tr), y_tr).predict(list(t_va))


def m_ensembel(C1=10.0, C2=0.1, cw=None, b=1.0):
    """Rata-rata probabilitas LaBSE+leksikon LR dan IndoBERT LR."""
    def fp(t_tr, y_tr, t_va):
        a = LogisticRegression(C=C1, class_weight=cw, max_iter=5000).fit(fitur(t_tr, "labse", b), y_tr)
        c = LogisticRegression(C=C2, class_weight=cw, max_iter=5000).fit(fitur(t_tr, "indobert", 0), y_tr)
        P = (a.predict_proba(fitur(t_va, "labse", b)) + c.predict_proba(fitur(t_va, "indobert", 0))) / 2
        return a.classes_[P.argmax(1)]
    return fp


def cv(fp, d, seeds=range(5)):
    y = d.y.values
    kelas = sorted(set(y))
    skor, per_fold, pk, cm = [], [], [], None
    for sd in seeds:
        yy, pp = [], []
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(d, y, d.video_id):
            p = fp(d.teks_bersih.iloc[tr], y[tr], d.teks_bersih.iloc[va])
            yy += list(y[va]); pp += list(p)
            per_fold.append(f1_score(y[va], p, average="macro"))
        skor.append(f1_score(yy, pp, average="macro"))
        pk.append(f1_score(yy, pp, average=None, labels=kelas))
        if cm is None:
            cm = {"kelas": kelas, "matriks": confusion_matrix(yy, pp, labels=kelas).tolist()}
    latih = f1_score(y, fp(d.teks_bersih, y, d.teks_bersih), average="macro")
    return {"cv_f1": float(np.mean(skor)), "sd_seed": float(np.std(skor)), "cv_f1_rata_lipatan": float(np.mean(per_fold)),
            "sd_lipatan": float(np.std(per_fold)), **{f"F1 {k}": float(v) for k, v in zip(kelas, np.mean(pk, axis=0))},
            "latih_f1": float(latih), "selisih_latih_cv": float(latih - np.mean(skor))}, cm


KAND_T1 = {
    "TF-IDF + Naive Bayes (α=1)": m_teks(make_pipeline(ml.tfidf(), MultinomialNB(alpha=1.0))),
    "TF-IDF + Logistic Regression (C=5)": m_teks(make_pipeline(ml.tfidf(), LogisticRegression(C=5, class_weight="balanced", max_iter=3000))),
    "TF-IDF + Linear SVM (C=0.1)": m_teks(make_pipeline(ml.tfidf(), LinearSVC(C=0.1, class_weight="balanced"))),
    "LaBSE+leksikon + LR (C=10, balanced)": m_emb("labse", 1.0, "lr", 10, "balanced"),
    "IndoBERT + Linear SVM (C=0.01, balanced)": m_emb("indobert", 0, "svm", 0.01, "balanced"),
    "IndoBERT + LR (C=0.1, balanced)": m_emb("indobert", 0, "lr", 0.1, "balanced"),
}


def kand_t2():
    k = {
        "TF-IDF + Naive Bayes (α=0.1)": m_teks(make_pipeline(ml.tfidf(), MultinomialNB(alpha=0.1))),
        "TF-IDF + Logistic Regression (C=10, balanced)": m_teks(make_pipeline(ml.tfidf(), LogisticRegression(C=10, class_weight="balanced", max_iter=3000))),
        "TF-IDF+leksikon(b=3) + Complement NB (α=0.3)": m_teks(make_pipeline(ml.tfidf_leksikon(3.0), ComplementNB(alpha=0.3))),
        "TF-IDF+leksikon(b=0.5) + LR (C=10, balanced)": m_teks(make_pipeline(ml.tfidf_leksikon(0.5), LogisticRegression(C=10, class_weight="balanced", max_iter=3000))),
        "IndoBERT + Linear SVM (C=0.01, balanced)": m_emb("indobert", 0, "svm", 0.01, "balanced"),
    }
    for cw in ("balanced", None):
        t = cw or "tanpa"
        for C in (3, 10, 30):
            k[f"LaBSE+leksikon + LR (C={C}, {t})"] = m_emb("labse", 1.0, "lr", C, cw)
        for C in (0.03, 0.1, 0.3):
            k[f"IndoBERT + LR (C={C}, {t})"] = m_emb("indobert", 0, "lr", C, cw)
        k[f"IndoBERT+leksikon + LR (C=0.1, {t})"] = m_emb("indobert", 1.0, "lr", 0.1, cw)
        k[f"LaBSE+IndoBERT+leksikon + LR (C=0.3, {t})"] = m_emb("labse+indobert", 1.0, "lr", 0.3, cw)
        k[f"Ensembel LaBSE-LR + IndoBERT-LR ({t})"] = m_ensembel(cw=cw)
    return k


def main():
    t0 = time.time()
    d1, d2 = muat()
    print(f"Tahap 1 latih: {len(d1)} {d1.y.value_counts().to_dict()} | Tahap 2 latih: {len(d2)} {d2.y.value_counts().to_dict()}")
    semua = list(dict.fromkeys(list(d1.teks_bersih)))
    embed(semua, "labse"); embed(semua, "indobert")
    print(f"embedding siap ({time.time() - t0:.0f} s)", flush=True)
    baris, cms = [], {}
    for tahap, d, kand in (("Tahap 1", d1, KAND_T1), ("Tahap 2", d2, kand_t2())):
        for nama, fp in kand.items():
            s = time.time()
            r, cm = cv(fp, d)
            cms[f"{tahap} | {nama}"] = cm
            baris.append({"Tahap": tahap, "Kandidat": nama, "Seed": "0–4", **{k: round(v, 4) for k, v in r.items()},
                          "detik": round(time.time() - s, 1)})
            print(f"{tahap} {nama:50s} CV {r['cv_f1']:.4f}±{r['sd_seed']:.4f} lipatan {r['cv_f1_rata_lipatan']:.3f}±{r['sd_lipatan']:.3f} "
                  f"latih {r['latih_f1']:.3f} selisih {r['selisih_latih_cv']:.3f}", flush=True)
        tb = sorted([b for b in baris if b["Tahap"] == tahap and b["Seed"] == "0–4"], key=lambda b: -b["cv_f1"])[:3]
        for b in tb:
            r, _ = cv(kand[b["Kandidat"]], d, seeds=range(10, 20))
            baris.append({"Tahap": tahap, "Kandidat": b["Kandidat"], "Seed": "10–19 (konfirmasi)", **{k: round(v, 4) for k, v in r.items()}})
            print(f"  konfirmasi {b['Kandidat']:46s} CV {r['cv_f1']:.4f}±{r['sd_seed']:.4f}", flush=True)
    pd.DataFrame(baris).to_csv(ROOT / "results/eksperimen_final_cv.csv", index=False)
    json.dump(cms, open(ROOT / "results/eksperimen_final_cm.json", "w"), indent=1)
    print(f"Tersimpan. Total {time.time() - t0:.0f} s")


if __name__ == "__main__" and "--putaran2" not in sys.argv:
    main()


def lipatan_acak(d, seed, k=5):
    rng = np.random.RandomState(seed)
    vid = d.video_id.value_counts()
    vid = vid.loc[rng.permutation(vid.index)]
    isi, peta = np.zeros(k), {}
    for v, n in vid.items():
        j = int(isi.argmin()); peta[v] = j; isi[j] += n
    f = d.video_id.map(peta).values
    return [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]


def cv_acak(fp, d, ulang=range(10)):
    y = d.y.values; kelas = sorted(set(y)); skor, pk = [], []
    for sd in ulang:
        yy, pp = [], []
        for tr, va in lipatan_acak(d, sd):
            p = fp(d.teks_bersih.iloc[tr], y[tr], d.teks_bersih.iloc[va]); yy += list(y[va]); pp += list(p)
        skor.append(f1_score(yy, pp, average="macro")); pk.append(f1_score(yy, pp, average=None, labels=kelas))
    return {"cv_f1": float(np.mean(skor)), "sd_ulang": float(np.std(skor)), "min": float(np.min(skor)), "max": float(np.max(skor)),
            **{f"F1 {k}": float(v) for k, v in zip(kelas, np.mean(pk, axis=0))}}


def m_ensembel3(cw="balanced", b=1.0):
    """LaBSE+leksikon LR + IndoBERT LR + TF-IDF LR (rata-rata probabilitas)."""
    def fp(t_tr, y_tr, t_va):
        a = LogisticRegression(C=10, class_weight=cw, max_iter=5000).fit(fitur(t_tr, "labse", b), y_tr)
        c = LogisticRegression(C=0.1, class_weight=cw, max_iter=5000).fit(fitur(t_tr, "indobert", 0), y_tr)
        t = make_pipeline(ml.tfidf(), LogisticRegression(C=10, class_weight=cw, max_iter=3000)).fit(list(t_tr), y_tr)
        P = (a.predict_proba(fitur(t_va, "labse", b)) + c.predict_proba(fitur(t_va, "indobert", 0)) + t.predict_proba(list(t_va))) / 3
        return a.classes_[P.argmax(1)]
    return fp


def putaran2():
    d1, d2 = muat()
    k = kand_t2()
    pilih = ["Ensembel LaBSE-LR + IndoBERT-LR (balanced)", "Ensembel LaBSE-LR + IndoBERT-LR (tanpa)",
             "LaBSE+leksikon + LR (C=10, tanpa)", "LaBSE+leksikon + LR (C=10, balanced)",
             "TF-IDF + Logistic Regression (C=10, balanced)", "TF-IDF+leksikon(b=0.5) + LR (C=10, balanced)",
             "IndoBERT+leksikon + LR (C=0.1, balanced)", "IndoBERT + LR (C=0.1, balanced)"]
    kand = {n: k[n] for n in pilih}
    kand["Ensembel 3 (LaBSE-LR + IndoBERT-LR + TF-IDF-LR, balanced)"] = m_ensembel3()
    baris = []
    for nama, fp in kand.items():
        r = cv_acak(fp, d2)
        baris.append({"Tahap": "Tahap 2", "Kandidat": nama, "Pembagian": "video diacak, 10 ulangan", **{a: round(b, 4) for a, b in r.items()}})
        print(f"{nama:58s} CV {r['cv_f1']:.4f}±{r['sd_ulang']:.4f} [{r['min']:.3f}–{r['max']:.3f}]", flush=True)
    for nama, fp in (("TF-IDF + Linear SVM (C=0.1)", KAND_T1["TF-IDF + Linear SVM (C=0.1)"]),
                     ("IndoBERT + Linear SVM (C=0.01, balanced)", KAND_T1["IndoBERT + Linear SVM (C=0.01, balanced)"])):
        r = cv_acak(fp, d1)
        baris.append({"Tahap": "Tahap 1", "Kandidat": nama, "Pembagian": "video diacak, 10 ulangan", **{a: round(b, 4) for a, b in r.items()}})
        print(f"T1 {nama:55s} CV {r['cv_f1']:.4f}±{r['sd_ulang']:.4f}", flush=True)
    pd.DataFrame(baris).to_csv(ROOT / "results/eksperimen_final_cv_ulang.csv", index=False)


if __name__ == "__main__" and "--putaran2" in sys.argv:
    putaran2()
