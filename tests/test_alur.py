"""Uji alur guru ujung ke ujung: pilihan materi → soal → template → jawaban siswa → diagnosis → rencana tindak lanjut."""
import sys
from io import BytesIO
from pathlib import Path

import pytest
from docx import Document
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnosis import diagnosa, muat_bank, ringkasan, validasi
from dokumen import kunci_panduan, rencana_tindak_lanjut
from template_excel import baca_template, buat_template

APP = str(ROOT / "app" / "app.py")
BANK, BY_ID = muat_bank(ROOT / "app" / "bank_soal.json")


@pytest.mark.parametrize("materi", ["Aljabar", "Tak hingga", "Trigonometri"])
def test_materi_menentukan_soal_di_aplikasi(materi):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="materi").set_value(materi).run()
    at.sidebar.radio[0].set_value("2. Buat Asesmen").run()
    assert not at.exception, at.exception
    ids = at.session_state["id_soal"]
    assert len(ids) == 6, ids
    assert {BY_ID[i]["sub_materi"] for i in ids} == {materi}
    assert sorted(BY_ID[i]["kategori"] for i in ids) == sorted(["Konsep", "Konsep", "Prosedur", "Prosedur", "Prasyarat", "Prasyarat"])
    assert all(any(e.value.startswith("Indikator:") for e in at.caption) for _ in [0])


def _jawab_benar(s):
    return (s["kunci"], "Ya", s["kunci_alasan"], "Ya")


def _jawab_tag(s, tag):
    h = next(h for h, t in s["tag_alasan"].items() if t == tag)
    salah = next(x for x in "ABCD" if x != s["kunci"])
    return (salah, "Ya", h, "Ya")


def test_alur_trigonometri_sampai_rencana():
    ids = ["TQ1", "TQ2", "TP1", "TP2", "TK1", "TK2"]
    s = [BY_ID[i] for i in ids]
    kosong = (None, None, None, None)
    isi = [
        ("Ani", [_jawab_benar(q) for q in s]),
        ("Budi", [_jawab_tag(s[0], "Prasyarat"), _jawab_tag(s[1], "Prasyarat")] + [_jawab_benar(q) for q in s[2:]]),
        ("Citra", [_jawab_benar(s[0])] + [kosong] * 5),
        ("Dodi", [_jawab_tag(s[0], "Prasyarat")] + [_jawab_benar(q) for q in s[1:]]),
    ]
    berkas = buat_template(ids, isi=isi)
    df, ids_baca = baca_template(BytesIO(berkas))
    assert ids_baca == ids and len(df) == 4
    assert validasi(df, len(ids)) == []
    h = diagnosa(df, ids, BY_ID, prioritas=("Prasyarat", "Prosedur", "Konsep")).set_index("Nama")
    assert h.loc["Ani", "Kelompok"] == "Siap (pengayaan)"
    assert h.loc["Budi", "Kelompok"] == "Hambatan Prasyarat"
    assert "2 soal" in h.loc["Budi", "Dasar kesimpulan"]
    assert h.loc["Citra", "Kelompok"] == "Data belum cukup"
    assert h.loc["Dodi", "Kelompok"] == "Perlu observasi"
    r = ringkasan(h.reset_index())
    doc = Document(BytesIO(rencana_tindak_lanjut(h.reset_index(), BANK["meta"], r)))
    teks = "\n".join(p.text for p in doc.paragraphs)
    for k in ("Hambatan Prasyarat", "Data belum cukup", "Siap (pengayaan)", "Perlu observasi"):
        assert k in teks
    kp = Document(BytesIO(kunci_panduan(s, BANK["meta"])))
    sel = " ".join(c.text for t in kp.tables for row in t.rows for c in row.cells)
    assert all(BY_ID[i]["indikator"][:30] in sel for i in ids)


def test_persiapan_punya_bukti_dan_unduhan():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    labels = [e.label for e in at.expander]
    assert any("Seberapa kuat buktinya" in x for x in labels)
    assert any("Unduh semua komentar pendukung" in b.label for b in at.get("download_button"))
