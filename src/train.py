"""Pelatihan generik untuk dataset teks apa pun (persiapan jika panitia memberi dataset sendiri).

Contoh:
  python src/train.py --data data/latih.csv --text teks --label label
  python src/train.py --data latih.csv --text teks --label label --test uji.csv
  python src/train.py --data latih.csv --text teks --label label --predict tanpa_label.csv --bert

Tanpa --test, model dinilai dengan stratified 5-fold cross-validation (macro-F1).
Dengan --predict, model terbaik dilatih ulang pada seluruh --data lalu menulis prediksi.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eduremap_ml as ml


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--test")
    ap.add_argument("--predict")
    ap.add_argument("--bert", action="store_true", help="ikut menguji IndoBERT (unduh model ±500 MB)")
    ap.add_argument("--out", default="results/train_generik")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.data).dropna(subset=[a.text, a.label])
    X, y = d[a.text].astype(str).map(ml.bersih), d[a.label].astype(str)
    print(f"Data latih: {len(d)} baris, kelas: {y.value_counts().to_dict()}")

    if a.test:
        t = pd.read_csv(a.test).dropna(subset=[a.text, a.label])
        Xt, yt = t[a.text].astype(str).map(ml.bersih), t[a.label].astype(str)
        mayor = DummyClassifier(strategy="most_frequent").fit(X, y).predict(Xt)
        hasil, model, _ = ml.evaluasi_semua(X, y, Xt, yt, ("Majority class (ulang)", mayor), pakai_bert=a.bert)
        hasil.pop("Majority class (ulang)", None)
    else:
        n_min = int(y.value_counts().min())
        cv = StratifiedKFold(n_splits=max(2, min(5, n_min)), shuffle=True, random_state=ml.SEED)
        hasil, model = {}, {}
        p = cross_val_predict(DummyClassifier(strategy="most_frequent"), X, y, cv=cv)
        hasil["Majority class"] = {"jenis": "Baseline aturan", **ml.nilai(y, p)}
        E = ml.IndoBERTEmbedder().transform(X) if a.bert else None
        from sklearn.model_selection import GridSearchCV
        for nama, (est, grid) in ml.kandidat_model(a.bert).items():
            bert = nama.startswith("IndoBERT")
            Xin = E if bert else X
            gs = GridSearchCV(est, grid, scoring="f1_macro", cv=cv).fit(Xin, y)
            p = cross_val_predict(gs.best_estimator_, Xin, y, cv=cv)
            jenis = "Baseline model" if nama == "TF-IDF + Naive Bayes" else "Kandidat"
            hasil[nama] = {"jenis": jenis, **ml.nilai(y, p), "ik95": ml.ik_bootstrap(y, p),
                           "parameter": {k: (v if isinstance(v, (int, float, str)) else str(v))
                                         for k, v in gs.best_params_.items()}}
            model[nama] = gs.best_estimator_
            print(f"{nama:32s} macro-F1 (CV) = {hasil[nama]['macro_f1']:.3f}")

    tabel = ml.tabel_hasil(hasil)
    print("\n" + tabel.to_string(index=False))
    tabel.to_csv(out / "hasil.csv", index=False)
    (out / "hasil.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False))
    terbaik = ml.model_terbaik(hasil)
    print(f"\nModel terbaik: {terbaik}")

    if a.predict:
        est, _ = ml.kandidat_model(a.bert)[terbaik]
        params = hasil[terbaik].get("parameter", {})
        if terbaik.startswith("IndoBERT"):
            emb = ml.IndoBERTEmbedder()
            clf = est.set_params(**params) if params else est
            clf.fit(emb.transform(X), y)
            akhir = ml.EmbeddedClassifier(emb, clf)
        else:
            akhir = est.set_params(**params) if params else est
            akhir.fit(X, y)
        u = pd.read_csv(a.predict)
        u["prediksi"] = akhir.predict(u[a.text].astype(str).map(ml.bersih))
        u.to_csv(out / "prediksi.csv", index=False)
        joblib.dump(akhir, out / "model_terbaik.joblib")
        print(f"Prediksi ditulis ke {out / 'prediksi.csv'}")
    return hasil


if __name__ == "__main__":
    main()
