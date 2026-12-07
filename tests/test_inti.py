"""Uji modul inti EduRemap."""
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asesmen import pilih_soal
from diagnosis import diagnosa, muat_bank, status_soal, validasi
from dokumen import kunci_panduan, lembar_soal, rencana_tindak_lanjut, ringkasan_persiapan
from template_excel import baca_template, buat_template

BANK, BY_ID = muat_bank(ROOT / "app" / "bank_soal.json")
x = sp.symbols("x")
LIMIT = {
    "K1": ((x**2 - 4) / (x - 2), 2, "4"),
    "K2": ((x**2 - 1) / (x - 1), 1, "2"),
    "K3": ((2 * x + 1) / (x - 3), sp.oo, "2"),
    "P1": ((sp.sqrt(x + 4) - 2) / x, 0, "1/4"),
    "P2": ((x**2 - 9) / (x**2 - 5 * x + 6), 3, "6"),
    "P3": (sp.sqrt(x**2 + 3 * x) - x, sp.oo, "3/2"),
    "Q1": ((x**2 + 3 * x + 2) / (x + 1), -1, "1"),
    "Q2": ((x**3 - 8) / (x - 2), 2, "12"),
    "TK1": (sp.sin(x) / x, 0, "1"),
    "TP1": (sp.sin(3 * x) / (2 * x), 0, "3/2"),
    "TP2": ((1 - sp.cos(2 * x)) / x**2, 0, "2"),
    "P4": ((3 * x**2 - x + 2) / (2 * x**2 + 5), sp.oo, "3/2"),
}


@pytest.mark.parametrize("sid", list(LIMIT))
def test_kunci_soal_benar_secara_matematis(sid):
    expr, titik, teks = LIMIT[sid]
    s = BY_ID[sid]
    assert s["pilihan"][s["kunci"]] == teks
    assert sp.simplify(sp.limit(expr, x, titik) - sp.sympify(teks)) == 0
    assert set(s["tag_alasan"]) == set("ABCD") - {s["kunci_alasan"]}


def test_kunci_soal_trigonometri_khusus():
    tk2, tq1, tq2 = BY_ID["TK2"], BY_ID["TQ1"], BY_ID["TQ2"]
    assert tk2["pilihan"][tk2["kunci"]] == "tidak ada"
    assert sp.limit(sp.cos(x) / x, x, 0, "+") != sp.limit(sp.cos(x) / x, x, 0, "-")
    assert tq1["pilihan"][tq1["kunci"]] == "1/2" and sp.cos(sp.pi / 3) == sp.Rational(1, 2)
    assert tq2["pilihan"][tq2["kunci"]] == "2 sin² x" and sp.simplify(1 - sp.cos(2 * x) - 2 * sp.sin(x) ** 2) == 0
    for s in (tk2, tq1, tq2):
        assert set(s["tag_alasan"]) == set("ABCD") - {s["kunci_alasan"]}
    k4, q3, q4 = BY_ID["K4"], BY_ID["Q3"], BY_ID["Q4"]
    assert k4["pilihan"][k4["kunci"]] == "∞" and sp.limit((x**2 + 1) / x, x, sp.oo) == sp.oo
    assert q3["pilihan"][q3["kunci"]] == "3 + 2/x" and sp.simplify((3 * x**2 + 2 * x) / x**2 - (3 + 2 / x)) == 0
    r = sp.sqrt(x**2 + 3 * x)
    assert q4["pilihan"][q4["kunci"]] == "3x" and sp.expand((r - x) * (r + x)) == 3 * x


def test_kunci_tersebar_seimbang():
    for kol in ("kunci", "kunci_alasan"):
        for grup in [[s for s in BANK["soal"] if s["sub_materi"] == m] for m in ("Aljabar", "Tak hingga", "Trigonometri")] + [BANK["soal"]]:
            c = Counter(s[kol] for s in grup)
            assert max(c.values()) - min(c.values()) <= (1 if len(grup) > 6 else 2), (kol, c)


def test_soal_per_materi():
    from asesmen import soal_untuk_materi
    for materi, ids in {"Trigonometri": {"TK1", "TK2", "TP1", "TP2", "TQ1", "TQ2"},
                        "Aljabar": {"K1", "K2", "P1", "P2", "Q1", "Q2"},
                        "Tak hingga": {"K3", "K4", "P3", "P4", "Q3", "Q4"}}.items():
        kumpulan = soal_untuk_materi(BANK["soal"], materi)
        assert {s["id"] for s in kumpulan} == ids, materi
        pilih = pilih_soal(kumpulan, ["Prasyarat", "Prosedur", "Konsep"], 6)
        assert Counter(s["kategori"] for s in pilih) == Counter({"Konsep": 2, "Prosedur": 2, "Prasyarat": 2})
        assert all(s["sub_materi"] == materi for s in pilih)
    assert len(soal_untuk_materi(BANK["soal"], "Semua")) == len(BANK["soal"]) == 18
    for s in BANK["soal"]:
        assert s["indikator"] and s["pembahasan"] and s["kategori"] in ("Konsep", "Prosedur", "Prasyarat")


def test_banyak_soal_kosong_tidak_disimpulkan_siap():
    ids = ["K1", "K2", "K3", "P1", "P2", "P3", "Q1", "Q2"]
    s = [BY_ID[i] for i in ids]
    benar = [(q["kunci"], "Ya", q["kunci_alasan"], "Ya") for q in s]
    kosong = (None, None, None, None)
    df = _df([("SatuBenar", [benar[0]] + [kosong] * 7),
              ("EnamBenar", benar[:6] + [kosong] * 2),
              ("LimaBenar", benar[:5] + [kosong] * 3)], ids)
    h = diagnosa(df, ids, BY_ID).set_index("Nama")
    assert h.loc["SatuBenar", "Kelompok"] == "Data belum cukup"
    assert h.loc["LimaBenar", "Kelompok"] == "Data belum cukup"
    assert h.loc["EnamBenar", "Kelompok"] == "Siap (pengayaan)"
    assert h.loc["SatuBenar", "Soal dijawab"] == "1/8"


def test_enam_aturan_status():
    s = BY_ID["K1"]
    assert status_soal("B", "Ya", "C", "Ya", s) == ("Paham", None)
    assert status_soal("B", "Ya", "C", "Tidak", s) == ("Paham, belum yakin", None)
    assert status_soal("B", "Ya", "A", "Ya", s) == ("Benar kebetulan", "Prasyarat")
    assert status_soal("A", "Ya", "B", "Ya", s) == ("Miskonsepsi", "Konsep")
    assert status_soal("A", "Tidak", "B", "Ya", s) == ("Belum tahu", None)
    assert status_soal("D", "Ya", "C", "Ya", s) == ("Salah prosedur/ceroboh", "Ketelitian")
    assert status_soal(None, None, None, None, s) == ("Kosong", None)
    assert status_soal(" b ", "ya", "c", "YA", s) == ("Paham", None)


def _df(baris, ids):
    rows = []
    for nama, jw in baris:
        r = {"nama": nama}
        for i, (j, yj, a, ya) in enumerate(jw, 1):
            r.update({f"no{i}_jawab": j, f"no{i}_yakin": yj, f"no{i}_alasan": a, f"no{i}_yakin_alasan": ya})
        rows.append(r)
    return pd.DataFrame(rows)


def test_pengelompokan():
    ids = ["K1", "K2", "P1"]
    k1, k2, p1 = (BY_ID[i] for i in ids)
    benar = [(s["kunci"], "Ya", s["kunci_alasan"], "Ya") for s in (k1, k2, p1)]
    tag = lambda s, t: next(h for h, v in s["tag_alasan"].items() if v == t)
    salah = lambda s: next(h for h in "ABCD" if h != s["kunci"])
    df = _df([
        ("Siap", benar),
        ("Konsep2x", [(salah(k1), "Ya", tag(k1, "Konsep"), "Ya"), (k2["kunci"], "Ya", tag(k2, "Konsep"), "Ya"), benar[2]]),
        ("Sekali", [(salah(k1), "Ya", tag(k1, "Konsep"), "Ya"), benar[1], benar[2]]),
        ("BelumTahu", [(salah(k1), "Tidak", tag(k1, "Konsep"), "Tidak"), (salah(k2), "Tidak", tag(k2, "Konsep"), "Ya"), benar[2]]),
    ], ids)
    h = diagnosa(df, ids, BY_ID).set_index("Nama")
    assert h.loc["Siap", "Kelompok"] == "Siap (pengayaan)"
    assert h.loc["Konsep2x", "Kelompok"] == "Hambatan Konsep"
    assert h.loc["Konsep2x", "Benar kebetulan"] == 1
    assert h.loc["Sekali", "Kelompok"] == "Perlu observasi"
    assert h.loc["BelumTahu", "Kelompok"] == "Belum tahu (ajar ulang dasar)"


def test_validasi_menolak_isian_salah():
    ids = ["K1"]
    df = _df([("Ana", [("E", "Ya", "B", "mungkin")])], ids)
    p = validasi(df, 1)
    assert len(p) == 2 and "A–D" in p[0] and "Ya atau Tidak" in p[1]
    assert "Kolom tidak ditemukan" in validasi(pd.DataFrame({"nama": ["x"]}), 1)[0]


def test_template_bolak_balik():
    ids = ["P2", "K3"]
    isi = [("Budi", [("B", "Ya", "D", "Ya"), ("A", "Tidak", "B", "Tidak")])]
    df, ids2 = baca_template(BytesIO(buat_template(ids, isi=isi)))
    assert ids2 == ids and len(df) == 1 and df.iloc[0]["no1_jawab"] == "B"
    with pytest.raises(ValueError):
        bad = BytesIO()
        pd.DataFrame({"a": [1]}).to_excel(bad, index=False)
        baca_template(BytesIO(bad.getvalue()))


def test_pilih_soal_minimal_dua_per_kategori():
    for n in (6, 8):
        s = pilih_soal(BANK["soal"], ["Prosedur", "Konsep", "Prasyarat"], n)
        c = Counter(q["kategori"] for q in s)
        assert len(s) == n and min(c.values()) >= 2
        assert s[0]["kategori"] == "Prosedur"


def test_dokumen_word_valid():
    from docx import Document
    soal = BANK["soal"][:3]
    peta = pd.Series({"Prosedur": 10, "Konsep": 6})
    df = _df([("Ana", [(s["kunci"], "Ya", s["kunci_alasan"], "Ya") for s in soal])], [s["id"] for s in soal])
    h = diagnosa(df, [s["id"] for s in soal], BY_ID)
    from diagnosis import ringkasan
    for b in (ringkasan_persiapan(peta, {"Prosedur": ["a"]}, ["Kenapa?"], BANK["meta"]), lembar_soal(soal),
              kunci_panduan(soal, BANK["meta"]), rencana_tindak_lanjut(h, BANK["meta"], ringkasan(h))):
        assert len(Document(BytesIO(b)).paragraphs) > 3


def test_peta_submateri_subtopik_mandiri():
    import pandas as pd
    import peta
    assert peta.sub_materi("Konsep Mudah Limit trigonometri Part1") == "Trigonometri"
    assert peta.sub_materi("PAHAM LIMIT TAK HINGGA DALAM 5 MENIT !") == "Tak hingga"
    assert peta.sub_materi("Limit Fungsi Aljabar Bagian 1") == "Aljabar"
    assert peta.subtopik("kenapa harus dikali sekawan dulu?", "Prosedur") == "Perkalian sekawan"
    assert peta.subtopik("cos pi/3 kok 1/2", "Prasyarat") == "Nilai & identitas trigonometri"
    assert peta.subtopik("0/0 itu tak tentu atau tak hingga?", "Konsep") == "Bentuk 0/0 dan tak terdefinisi"
    assert not peta.mandiri("nomor 1 kok 16?")
    assert not peta.mandiri("menit 17:44 itu gimana kak caranya limit")
    assert peta.mandiri("kenapa kalau hasilnya 0/0 tidak langsung pakai l'hospital saja pak?")
    pred = pd.DataFrame({"video_id": ["a", "a", "b"], "teks_bersih": ["kenapa harus dikali sekawan dulu kak di limit ini?", "makasih", "cos pi/3 kok 1/2 ya bang di soal limit ini"],
                         "tahap1": ["Substantif", "Noise", "Substantif"], "tahap2": ["Prosedur", "", "Prasyarat"]})
    daftar = pd.DataFrame({"video_id": ["a", "b"], "judul": ["Limit aljabar", "Limit trigonometri"]})
    p = peta.perkaya(pred, daftar)
    assert list(p.sub_materi) == ["Aljabar", "Aljabar", "Trigonometri"]
    assert peta.contoh_mandiri(p, "Prosedur") == ["kenapa harus dikali sekawan dulu kak di limit ini?"]
    meta = {"pemantik_subtopik": {"Prosedur": {"Perkalian sekawan": ["Q1"]}, "Prasyarat": {"_umum": ["Q2"]}}}
    assert peta.pemantik_terpilih(p, ["Prosedur", "Prasyarat"], meta) == ["Q1", "Q2"]


def test_model_terbaik_pakai_cv():
    import eduremap_ml as ml
    h = {"A": {"jenis": "Kandidat", "macro_f1": 0.9, "cv_f1": 0.6}, "B": {"jenis": "Kandidat", "macro_f1": 0.8, "cv_f1": 0.7}}
    assert ml.model_terbaik(h) == "B"
