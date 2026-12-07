"""Fungsi bersama untuk pemodelan EduRemap.

Dipakai oleh notebooks/03_model_anggota_C.ipynb, src/train.py, dan app/app.py.
Model yang disimpan dengan joblib merujuk ke kelas di modul ini, jadi folder src/
harus bisa diimpor (sys.path) di mana pun model dimuat.
"""
import re

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

SEED = 42
NAMA_INDOBERT = "indobenchmark/indobert-base-p1"
KATEGORI_T2 = ["Konsep", "Prosedur", "Prasyarat", "Minta contoh"]


def bersih(t):
    """Huruf kecil, hapus URL dan mention, rapikan spasi. Tanda tanya dan angka dipertahankan."""
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\S+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tfidf():
    """TF-IDF n-gram kata (1-2) + karakter (3-5). min_df=2 membuang kata yang hanya muncul sekali."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
    )


class IndoBERTEmbedder(BaseEstimator, TransformerMixin):
    """Embedding rata-rata token IndoBERT (tanpa fine-tuning), kompatibel dengan Pipeline sklearn.

    Bobot model tidak ikut disimpan saat joblib.dump; model diunduh ulang dari Hugging Face
    saat pertama kali dipakai.
    """

    def __init__(self, nama=None, batch_size=32, max_length=128):
        self.nama = nama
        self.batch_size = batch_size
        self.max_length = max_length

    def _muat(self):
        if getattr(self, "_bert", None) is None:
            from transformers import AutoModel, AutoTokenizer
            import os
            nama = str(self.nama or NAMA_INDOBERT)
            lokal = os.path.isdir(nama)
            if not lokal and (nama.startswith((".", "/", "\\")) or ":" in nama or nama.count("/") > 1):
                raise FileNotFoundError(f"Folder model IndoBERT tidak ditemukan: {os.path.abspath(nama)}")
            self._tok = AutoTokenizer.from_pretrained(nama, local_files_only=lokal)
            self._bert = AutoModel.from_pretrained(nama, local_files_only=lokal).eval()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        import torch
        self._muat()
        teks = [str(t) for t in X]
        out = []
        for i in range(0, len(teks), self.batch_size):
            b = self._tok(teks[i:i + self.batch_size], padding=True, truncation=True,
                          max_length=self.max_length, return_tensors="pt")
            with torch.no_grad():
                h = self._bert(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
        return np.vstack(out)

    def __getstate__(self):
        s = self.__dict__.copy()
        s.pop("_bert", None)
        s.pop("_tok", None)
        return s


_CACHE_BERT = {}


class IndoBERTTerCache(IndoBERTEmbedder):
    """IndoBERTEmbedder dengan cache per teks (model beku), agar validasi silang tidak menghitung ulang embedding."""

    def transform(self, X):
        nama = str(self.nama or NAMA_INDOBERT)
        teks = [str(t) for t in X]
        baru = [t for t in dict.fromkeys(teks) if (nama, t) not in _CACHE_BERT]
        if baru:
            E = super().transform(baru)
            for t, e in zip(baru, E):
                _CACHE_BERT[(nama, t)] = e
        return np.vstack([_CACHE_BERT[(nama, t)] for t in teks])


class EnsembelRataProba(BaseEstimator):
    """Ensembel lunak: rata-rata probabilitas beberapa pipeline teks (semua harus punya predict_proba).

    Dipakai untuk Tahap 2 (eksperimen src/eksperimen_final.py): LaBSE+leksikon LR, IndoBERT LR, dan TF-IDF LR.
    """

    def __init__(self, estimators=None):
        self.estimators = estimators

    def fit(self, X, y):
        from sklearn.base import clone
        X = list(X)
        self.estimators_ = [clone(e).fit(X, y) for e in self.estimators]
        self.classes_ = self.estimators_[0].classes_
        assert all(list(e.classes_) == list(self.classes_) for e in self.estimators_)
        return self

    def predict_proba(self, X):
        X = list(X)
        return np.mean([e.predict_proba(X) for e in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def ensembel_tahap2():
    """Tiga anggota dengan hyperparameter dari eksperimen CV berkelompok (data latih saja)."""
    return EnsembelRataProba([
        make_pipeline(embedding_leksikon(1.0), LogisticRegression(C=10, class_weight="balanced", max_iter=5000)),
        make_pipeline(IndoBERTTerCache(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
        make_pipeline(tfidf(), LogisticRegression(C=10, class_weight="balanced", max_iter=3000)),
    ])


def kandidat_model(pakai_bert=False, embedder=None, tahap=None, pakai_embedding=False):
    """Lima pasangan representasi x pengklasifikasi beserta grid hyperparameter-nya.

    Majority class tidak ditaruh di sini karena tidak perlu tuning (lihat evaluasi_semua).
    Jika pakai_bert, embedder yang sama dipakai bersama agar IndoBERT hanya dimuat sekali.
    """
    k = {
        "TF-IDF + Naive Bayes": (make_pipeline(tfidf(), MultinomialNB()),
                                 {"multinomialnb__alpha": [0.1, 0.5, 1.0]}),
        "TF-IDF + Linear SVM": (make_pipeline(tfidf(), LinearSVC(class_weight="balanced")),
                                {"linearsvc__C": [0.1, 0.5, 1, 2, 5]}),
        "TF-IDF + Logistic Regression": (make_pipeline(tfidf(), LogisticRegression(
            class_weight="balanced", max_iter=3000)), {"logisticregression__C": [0.5, 1, 2, 5, 10]}),
    }
    k["TF-IDF+Leksikon + Complement NB"] = (
        make_pipeline(tfidf_leksikon(), ComplementNB()),
        {"featureunion__fiturleksikon__bobot": [1.0, 2.0, 3.0], "complementnb__alpha": [0.1, 0.3, 1.0]})
    k["TF-IDF+Leksikon + Logistic Regression"] = (
        make_pipeline(tfidf_leksikon(), LogisticRegression(class_weight="balanced", max_iter=3000)),
        {"featureunion__fiturleksikon__bobot": [0.5, 1.0, 2.0], "logisticregression__C": [1, 10]})
    if pakai_embedding:
        k["LaBSE+Leksikon + Logistic Regression"] = (
            make_pipeline(embedding_leksikon(), LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"logisticregression__C": [3, 10], **({"logisticregression__class_weight": ["balanced", None]} if tahap == 2 else {})})
    if pakai_embedding and pakai_bert and tahap == 2:
        k["Ensembel LaBSE + IndoBERT + TF-IDF (LR)"] = (ensembel_tahap2(), {})
    if pakai_bert:
        k["IndoBERT + Linear SVM"] = (LinearSVC(class_weight="balanced"), {"C": [0.01, 0.1, 1]})
        k["IndoBERT + Logistic Regression"] = (LogisticRegression(class_weight="balanced", max_iter=3000),
                                               {"C": [0.1, 1, 10]})
    return k


class EmbeddedClassifier(BaseEstimator):
    """Gabungan embedder + pengklasifikasi untuk disimpan dan dipakai seperti pipeline biasa."""

    def __init__(self, embedder, clf):
        self.embedder = embedder
        self.clf = clf

    def predict(self, X):
        return self.clf.predict(self.embedder.transform(list(X)))


def nilai(y, p):
    """Precision, recall, F1 makro, accuracy, F1 berbobot, dan skor per kelas (dibulatkan 3 angka).

    Kelas yang dihitung adalah gabungan kelas di label acuan dan prediksi (perilaku bawaan scikit-learn),
    sama untuk semua kandidat.
    """
    from sklearn.metrics import accuracy_score
    y, p = np.asarray(list(y), dtype=object), np.asarray(list(p), dtype=object)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    wf1 = f1_score(y, p, average="weighted", zero_division=0)
    kelas = sorted(set(y) | set(p))
    pk, rk, fk, nk = precision_recall_fscore_support(y, p, labels=kelas, zero_division=0)
    return {"precision": round(float(pr), 3), "recall": round(float(rc), 3), "macro_f1": round(float(f1), 3),
            "accuracy": round(float(accuracy_score(y, p)), 3), "weighted_f1": round(float(wf1), 3),
            "per_kelas": {k: {"precision": round(float(a), 3), "recall": round(float(b), 3), "f1": round(float(c), 3),
                              "n": int(d)} for k, a, b, c, d in zip(kelas, pk, rk, fk, nk)}}


def ik_bootstrap(y, p, n=1000, seed=SEED):
    """Interval kepercayaan 95% macro-F1 dengan bootstrap."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        s.append(f1_score(y[i], p[i], average="macro", zero_division=0))
    a, b = np.percentile(s, [2.5, 97.5])
    return [round(float(a), 3), round(float(b), 3)]


def nilai_biner(y, p, pos="Substantif"):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, pos_label=pos, average="binary", zero_division=0)
    return {"precision": round(float(pr), 3), "recall": round(float(rc), 3), "f1": round(float(f1), 3)}


def sebaran(label, kategori=KATEGORI_T2):
    s = pd.Series(list(label), dtype="object").value_counts(normalize=True)
    return np.array([s.get(k, 0.0) for k in kategori], dtype=float)


def jsd(label_a, label_b, kategori=KATEGORI_T2):
    """Jensen-Shannon divergence (basis 2, rentang 0-1) antara dua sebaran kategori."""
    a, b = sebaran(label_a, kategori), sebaran(label_b, kategori)
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    return round(float(jensenshannon(a, b, base=2) ** 2), 4)


KUNCI_T1 = r"kenapa|knp|gimana|gmn|bagaimana|bingung|ga ngerti|gak ngerti|nggak ngerti|ga paham|gak paham|caranya|\?"

KAMUS_T2 = {
    "Prosedur": r"sekawan|faktor|substitusi|disederhana|dicoret|pangkat tertinggi|dibagi x",
    "Konsep": r"0/0|tak tentu|tak hingga|arti limit|maksud limit|mendekati|tidak ada limit",
    "Prasyarat": r"kuadrat|akar|pecahan|dikali|dibagi|pemfaktoran",
    "Minta contoh": r"contoh|cara lain|soal lain|lebih gampang|lebih mudah",
}


def baseline_kata_kunci(teks):
    return np.where(pd.Series(list(teks)).str.contains(KUNCI_T1, regex=True), "Substantif", "Noise")


def baseline_kamus(teks, cadangan):
    def tebak(t):
        for kat, pola in KAMUS_T2.items():
            if re.search(pola, str(t)):
                return kat
        return cadangan
    return np.array([tebak(t) for t in teks], dtype=object)


def lipatan(y, groups=None, cv=5, seed=SEED):
    """Lipatan validasi silang. Bila groups (video_id) diberikan: StratifiedGroupKFold, sehingga komentar dari
    video yang sama tidak pernah berada di lipatan latih dan validasi sekaligus (mencegah kebocoran antarvideo)."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(list(y))
    n_min = int(pd.Series(y).value_counts().min())
    k = max(2, min(cv, n_min))
    if groups is None:
        return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    g = np.asarray(list(groups))
    k = max(2, min(k, len(set(g))))
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))


def evaluasi_semua(X_tr, y_tr, X_te, y_te, baseline_aturan, pakai_bert=False, cv=5, verbose=True, groups_tr=None,
                   tahap=None, pakai_embedding=False):
    """Melatih dan menguji seluruh kandidat pada satu tahap.

    baseline_aturan: (nama, array prediksi untuk X_te).
    Mengembalikan (hasil, model_terlatih, prediksi) dengan hasil berupa dict per model.
    """
    X_tr, X_te = pd.Series(list(X_tr)), pd.Series(list(X_te))
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    hasil, model, pred = {}, {}, {}

    m = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    pred["Majority class"] = m.predict(X_te)
    model["Majority class"] = m
    hasil["Majority class"] = {"jenis": "Baseline aturan", **nilai(y_te, pred["Majority class"])}

    nama_aturan, p_aturan = baseline_aturan
    pred[nama_aturan] = np.asarray(p_aturan)
    hasil[nama_aturan] = {"jenis": "Baseline aturan", **nilai(y_te, p_aturan)}

    folds = lipatan(y_tr, groups_tr, cv)

    embedder, E_tr, E_te = None, None, None
    if pakai_bert:
        embedder = IndoBERTEmbedder()
        E_tr, E_te = embedder.transform(X_tr), embedder.transform(X_te)

    for nama, (est, grid) in kandidat_model(pakai_bert, tahap=tahap, pakai_embedding=pakai_embedding).items():
        bert = nama.startswith("IndoBERT")
        gs = GridSearchCV(est, grid, scoring="f1_macro", cv=folds)
        gs.fit(E_tr if bert else X_tr, y_tr)
        p = gs.predict(E_te if bert else X_te)
        model[nama] = EmbeddedClassifier(embedder, gs.best_estimator_) if bert else gs.best_estimator_
        pred[nama] = p
        jenis = "Baseline model" if nama == "TF-IDF + Naive Bayes" else "Kandidat"
        p_latih = gs.predict(E_tr if bert else X_tr)
        hasil[nama] = {"jenis": jenis, **nilai(y_te, p), "ik95": ik_bootstrap(y_te, p),
                       "latih_f1": nilai(y_tr, p_latih)["macro_f1"], "cv_f1": round(float(gs.best_score_), 3),
                       "cv_f1_mentah": float(gs.best_score_),
                       "parameter": {k: (v if isinstance(v, (int, float, str)) else str(v))
                                     for k, v in gs.best_params_.items()}}
        if verbose:
            print(f"{nama:32s} latih {hasil[nama]['latih_f1']:.3f} | CV {hasil[nama]['cv_f1']:.3f} | "
                  f"uji {hasil[nama]['macro_f1']:.3f}  {gs.best_params_}")
    return hasil, model, pred


def model_terbaik(hasil):
    """Nama model terbaik di antara kandidat (bukan baseline aturan).

    Dipilih berdasarkan macro-F1 validasi silang pada data LATIH (cv_f1_mentah, tanpa pembulatan), bukan skor data uji,
    agar data uji tetap murni untuk pelaporan.
    """
    kand = {k: v for k, v in hasil.items() if v["jenis"] in ("Baseline model", "Kandidat")}
    return max(kand, key=lambda k: (kand[k].get("cv_f1_mentah", kand[k].get("cv_f1", -1)),
                                    -(kand[k].get("latih_f1", 0) - kand[k].get("cv_f1_mentah", kand[k].get("cv_f1", 0)))))


def tabel_hasil(hasil):
    rows = []
    for nama, v in hasil.items():
        ik = v.get("ik95")
        rows.append({"Jenis": v["jenis"], "Model": nama, "Precision": v["precision"],
                     "Recall": v["recall"], "Macro-F1": v["macro_f1"],
                     "Accuracy": v.get("accuracy", "–"), "Weighted-F1": v.get("weighted_f1", "–"),
                     "IK 95%": f"{ik[0]:.3f}–{ik[1]:.3f}" if ik else "–",
                     "F1 CV (latih)": f"{v['cv_f1']:.3f}" if "cv_f1" in v else "–"})
    return pd.DataFrame(rows)


def tabel_overfitting(hasil):
    """Skor latih vs. validasi silang vs. uji per kandidat. Selisih latih−CV besar = model menghafal."""
    rows = []
    for nama, v in hasil.items():
        if "cv_f1" not in v:
            continue
        rows.append({"Model": nama, "F1 latih": v["latih_f1"], "F1 CV": v["cv_f1"], "F1 uji": v["macro_f1"],
                     "Selisih latih−CV": round(v["latih_f1"] - v["cv_f1"], 3),
                     "Selisih CV−uji": round(v["cv_f1"] - v["macro_f1"], 3)})
    return pd.DataFrame(rows)


LEKSIKON_T2 = {
    "konsep": r"0\s*/\s*0|tak tentu|tak\s*hingga|tak\s*terhingga|terdefinisi|mendekati|\barti\b|maksud|makna|ada limit|kiri|kanan|∞|kontinu",
    "prosedur": r"substitusi|subtitusi|subsitusi|faktor|sekawan|rasional|pangkat tertinggi|dibagi|h[oô]spital|turunan|diturunkan|langkah|rumus",
    "prasyarat": r"akar|√|pecahan|penyebut|pembilang|kuadrat|\d\s*[\+\-x×\*/]\s*\d|\bmin\b|minus|tanda|negatif|dikali|ditambah|dikurang",
    "minta_contoh": r"contoh|cara lain|soal|latihan|pembahasan|\bbahas|\bpart\b|lanjutan|bagian \d|jelasin|jelaskan|tolong",
    "tanya": r"\?|kenapa|knp|gimana|gmn|bagaimana|kok\b|mengapa",
}


class FiturLeksikon(BaseEstimator, TransformerMixin):
    """Jumlah kemunculan pola leksikon per kategori (log1p × bobot), untuk digabung dengan TF-IDF."""

    def __init__(self, bobot=1.0):
        self.bobot = bobot

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from scipy.sparse import csr_matrix
        pola = [re.compile(p) for p in LEKSIKON_T2.values()]
        m = np.array([[np.log1p(len(p.findall(str(t).lower()))) for p in pola] for t in X], dtype=float)
        return csr_matrix(m * self.bobot)


def tfidf_leksikon(bobot=1.0):
    """TF-IDF kata + karakter ditambah fitur leksikon pedoman anotasi."""
    return make_union(tfidf(), FiturLeksikon(bobot))


def selisih_keyakinan(model, X):
    """Selisih probabilitas kelas teratas dan kedua; None bila model tidak punya predict_proba."""
    if not hasattr(model, "predict_proba"):
        return None
    P = np.sort(model.predict_proba(list(X)), axis=1)
    return P[:, -1] - P[:, -2]


def pilih_ambang(model, X_tr, y_tr, groups_tr=None, cakupan_min=0.8, cv=5):
    """Ambang selisih keyakinan dipilih dengan validasi silang berkelompok di data LATIH.

    Komentar dengan selisih di bawah ambang ditandai "Belum jelas" (tidak dipaksa masuk kategori).
    Ambang = nilai yang memaksimalkan macro-F1 pada komentar yang tetap diklasifikasi, dengan syarat
    minimal `cakupan_min` komentar tetap diklasifikasi. Mengembalikan dict atau None.
    """
    from sklearn.base import clone
    if not hasattr(model, "predict_proba"):
        return None
    X_tr, y_tr = pd.Series(list(X_tr)), np.asarray(list(y_tr))
    pred, marg = np.empty(len(y_tr), dtype=object), np.zeros(len(y_tr))
    for tr, va in lipatan(y_tr, groups_tr, cv):
        m = clone(model).fit(X_tr.iloc[tr], y_tr[tr])
        pred[va] = m.predict(X_tr.iloc[va])
        marg[va] = selisih_keyakinan(m, X_tr.iloc[va])
    terbaik = {"ambang": 0.0, "cakupan": 1.0, "macro_f1_tercakup": round(float(f1_score(y_tr, pred, average="macro")), 3)}
    for t in np.round(np.arange(0.02, 0.61, 0.02), 2):
        ok = marg >= t
        if ok.mean() < cakupan_min or len(set(y_tr[ok])) < 2:
            continue
        f = f1_score(y_tr[ok], pred[ok], average="macro")
        if f > terbaik["macro_f1_tercakup"] + 1e-9:
            terbaik = {"ambang": float(t), "cakupan": round(float(ok.mean()), 3), "macro_f1_tercakup": round(float(f), 3)}
    terbaik["macro_f1_cv_penuh"] = round(float(f1_score(y_tr, pred, average="macro")), 3)
    return terbaik


def nilai_selektif(model, X, y, ambang):
    """Metrik pada data uji bila komentar berkeyakinan rendah ditandai "Belum jelas" (dilaporkan TERPISAH dari metrik utama)."""
    marg = selisih_keyakinan(model, X)
    if marg is None or ambang is None:
        return None
    y, p = np.asarray(list(y), dtype=object), np.asarray(model.predict(list(X)), dtype=object)
    ok = marg >= ambang
    return {"ambang": ambang, "cakupan": round(float(ok.mean()), 3), "n_tercakup": int(ok.sum()), "n_total": int(len(y)),
            "macro_f1_tercakup": round(float(f1_score(y[ok], p[ok], average="macro")), 3) if ok.any() else None,
            "accuracy_tercakup": round(float((y[ok] == p[ok]).mean()), 3) if ok.any() else None}


def tabel_per_kelas(hasil_per_tahap):
    """Accuracy, F1 berbobot, dan precision/recall/F1 per kelas untuk setiap model (data uji)."""
    rows = []
    for tahap, hasil in hasil_per_tahap.items():
        for nama, v in hasil.items():
            base = {"Tahap": tahap, "Model": nama, "Jenis": v["jenis"], "Macro-F1": v["macro_f1"],
                    "Accuracy": v.get("accuracy"), "Weighted-F1": v.get("weighted_f1")}
            for k, s in v.get("per_kelas", {}).items():
                rows.append({**base, "Kelas": k, "n uji": s["n"], "Precision": s["precision"], "Recall": s["recall"], "F1": s["f1"]})
    return pd.DataFrame(rows)


NAMA_EMBEDDING = "sentence-transformers/LaBSE"
_CACHE_EMB = {}


class EmbeddingKalimat(BaseEstimator, TransformerMixin):
    """Embedding kalimat (sentence-transformers), dinormalkan. Hasil disimpan di cache per teks agar validasi silang
    tidak menghitung ulang. Bobot model tidak ikut disimpan saat joblib.dump."""

    def __init__(self, nama=None, awalan="", batch_size=32):
        self.nama = nama
        self.awalan = awalan
        self.batch_size = batch_size

    def fit(self, X, y=None):
        return self

    def _model(self):
        import os
        nama = str(self.nama or NAMA_EMBEDDING)
        kunci = ("model", nama)
        if kunci not in _CACHE_EMB:
            from sentence_transformers import SentenceTransformer
            _CACHE_EMB[kunci] = SentenceTransformer(nama, device="cpu", local_files_only=os.path.isdir(nama))
        return _CACHE_EMB[kunci], nama

    def transform(self, X):
        model, nama = self._model()
        teks = [str(t) for t in X]
        baru = [t for t in dict.fromkeys(teks) if (nama, t) not in _CACHE_EMB]
        if baru:
            E = model.encode([self.awalan + t for t in baru], batch_size=self.batch_size,
                             normalize_embeddings=True, show_progress_bar=False)
            for t, e in zip(baru, E):
                _CACHE_EMB[(nama, t)] = e
        return np.vstack([_CACHE_EMB[(nama, t)] for t in teks])


def embedding_leksikon(bobot=1.0):
    """Embedding kalimat digabung dengan fitur leksikon pedoman anotasi."""
    from sklearn.preprocessing import FunctionTransformer
    return make_union(EmbeddingKalimat(), make_pipeline(FiturLeksikon(bobot), FunctionTransformer(_ke_padat, accept_sparse=True)))


def _ke_padat(m):
    return m.toarray() if hasattr(m, "toarray") else m
