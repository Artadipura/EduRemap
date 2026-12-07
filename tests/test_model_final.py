"""Acceptance test model final: pemuatan, urutan kelas, input kosong, alur Tahap 1 → Tahap 2, reproduksi metrik uji."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eduremap_ml as ml

KELAS_T2 = ["Konsep", "Minta contoh", "Prasyarat", "Prosedur"]


@pytest.fixture(scope="module")
def model():
    return joblib.load(ROOT / "app/model_t1.joblib"), joblib.load(ROOT / "app/model_t2.joblib")


def test_urutan_kelas(model):
    m1, m2 = model
    assert list(m2.classes_) == KELAS_T2
    assert set(m1.predict(["terima kasih pak", "kok bisa jadi 1/2?"])) <= {"Substantif", "Noise"}


def test_prediksi_dan_probabilitas(model):
    _, m2 = model
    teks = ["kenapa harus dikali sekawan?", "pi per 4 itu 45 derajat dari mana", "0/0 itu artinya apa", "minta contoh soal lagi"]
    p = m2.predict(teks)
    assert set(p) <= set(KELAS_T2) and len(p) == len(teks)
    P = m2.predict_proba(teks)
    assert P.shape == (4, 4) and np.allclose(P.sum(1), 1)
    assert ml.selisih_keyakinan(m2, teks).shape == (4,)


def test_input_kosong_tidak_error(model):
    m1, m2 = model
    assert len(m1.predict(["", "   "])) == 2
    assert len(m2.predict(["", "?"])) == 2


def test_alur_tahap1_ke_tahap2(model):
    m1, m2 = model
    teks = pd.Series(["makasih bang", "kok x kuadratnya nggak diturunin?", "absen hadir"])
    s1 = np.asarray(m1.predict(teks), dtype=object)
    lolos = teks[s1 == "Substantif"]
    if len(lolos):
        assert set(m2.predict(lolos)) <= set(KELAS_T2)


def test_reproduksi_metrik_uji(model):
    m1, m2 = model
    mt = json.loads((ROOT / "app/metrics.json").read_text())
    lab = pd.read_csv(ROOT / "data/label/label_final.csv", dtype=str).fillna("")
    te2 = lab[(lab.split == "uji") & (lab.label_final == "Substantif") & (lab.label_jenis != "")]
    f2 = f1_score(te2.label_jenis, m2.predict(list(te2.teks_bersih)), average="macro")
    assert abs(f2 - mt["tahap2"][mt["terbaik"]["tahap2"]]["macro_f1"]) < 0.001
    te1 = lab[(lab.split == "uji") & lab.label_final.isin(["Substantif", "Noise"])]
    f1 = f1_score(te1.label_final, m1.predict(list(te1.teks_bersih)), average="macro")
    assert abs(f1 - mt["tahap1"][mt["terbaik"]["tahap1"]]["macro_f1"]) < 0.001


def test_tidak_ada_kebocoran_split():
    lab = pd.read_csv(ROOT / "data/label/label_final.csv", dtype=str).fillna("")
    pv = json.loads((ROOT / "data/pembagian_video.json").read_text())
    assert not set(pv["uji"]) & set(pv["latih"])
    assert (lab.split == np.where(lab.video_id.isin(pv["uji"]), "uji", "latih")).all()
    lat, uji = lab[lab.split == "latih"], lab[lab.split == "uji"]
    assert not set(lat.teks_bersih) & set(uji.teks_bersih)
    assert lab.comment_id.is_unique
