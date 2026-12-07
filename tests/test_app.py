"""Uji aplikasi: setiap menu dirender tanpa error, alur simulasi sampai tindak lanjut berjalan."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def buka(menu):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(menu).run()
    assert not at.exception, at.exception
    return at


def test_persiapan():
    at = buka("1. Persiapan Mengajar")
    assert any("Prioritas hambatan" in s.value for s in at.subheader)
    assert len(at.expander) >= 3


def test_asesmen_6_dan_8():
    at = buka("2. Buat Asesmen")
    assert len(at.expander) == 8
    [r for r in at.radio if r.label == "Jumlah soal"][0].set_value(6).run()
    assert not at.exception
    assert len(at.expander) == 6
    at.toggle[0].set_value(True).run()
    assert not at.exception and len(at.success) == 6


def test_hasil_lalu_tindak_lanjut():
    at = buka("3. Hasil Kelas")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["hasil"].shape[0] == 30
    at.sidebar.radio[0].set_value("4. Tindak Lanjut").run()
    assert not at.exception, at.exception
    assert any("Kelompok siswa" in s.value for s in at.subheader)


def test_tindak_lanjut_tanpa_data():
    at = buka("4. Tindak Lanjut")
    assert any("Belum ada hasil kelas" in i.value for i in at.info)


def test_bukti_model_dan_uji_langsung():
    at = buka("5. Bukti Model")
    at.text_input[0].input("kenapa harus dikali sekawan dulu kak?").run()
    assert not at.exception, at.exception
    teks = " ".join(m.value for m in at.markdown)
    assert "Tahap 1:" in teks
