"""Pembuatan dokumen Word keluaran aplikasi (python-docx)."""
from datetime import date
from io import BytesIO

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt


def _dok(judul, subjudul=None):
    d = Document()
    for s in d.sections:
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.top_margin = Cm(3)
        s.right_margin = s.bottom_margin = Cm(2)
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "Times New Roman")
    st.paragraph_format.line_spacing = 1.15
    for nama in ("Heading 1", "Heading 2", "Title"):
        h = d.styles[nama]
        h.font.name = "Times New Roman"
        h.font.color.rgb = None
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(judul)
    r.bold, r.font.size = True, Pt(14)
    if subjudul:
        q = d.add_paragraph(subjudul)
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return d


def _tabel(d, kepala, baris):
    t = d.add_table(rows=1, cols=len(kepala))
    t.style = "Table Grid"
    for i, k in enumerate(kepala):
        c = t.rows[0].cells[i]
        c.text = ""
        c.paragraphs[0].add_run(str(k)).bold = True
    for b in baris:
        cells = t.add_row().cells
        for i, v in enumerate(b):
            cells[i].text = str(v)
    return t


def _bytes(d):
    buf = BytesIO()
    d.save(buf)
    return buf.getvalue()


def ringkasan_persiapan(peta, contoh, pemantik, meta, materi="Limit Fungsi", subtopik=None, sub_materi="Semua"):
    """peta: Series kategori->jumlah; contoh: dict kategori->list komentar; pemantik: list kalimat;
    subtopik: dict kategori->Series sub-topik->jumlah (opsional); sub_materi: filter yang dipilih guru."""
    judul_materi = materi if sub_materi in (None, "", "Semua") else f"{materi} – {sub_materi}"
    d = _dok("Ringkasan Persiapan Mengajar", f"Materi: {judul_materi} · Dibuat {date.today():%d-%m-%Y} dengan EduRemap")
    d.add_heading("1. Prioritas hambatan dari komentar siswa", level=2)
    tot = int(peta.sum()) or 1
    _tabel(d, ["Prioritas", "Kategori", "Jumlah komentar", "Persentase"],
           [(i + 1, k, int(v), f"{v / tot * 100:.1f}%") for i, (k, v) in enumerate(peta.items())])
    if subtopik:
        d.add_heading("2. Bagian materi yang paling sering dikeluhkan", level=2)
        baris = []
        for k in peta.index:
            st = subtopik.get(k)
            if st is None or not len(st):
                continue
            n = int(st.sum()) or 1
            for nama, v in st.head(3).items():
                if nama != "Lainnya":
                    baris.append((k, nama, int(v), f"{v / n * 100:.0f}%"))
        _tabel(d, ["Kategori", "Sub-topik", "Komentar", "% dalam kategori"], baris)
    d.add_heading(("3" if subtopik else "2") + ". Contoh ungkapan siswa", level=2)
    for k in peta.index:
        if not contoh.get(k):
            continue
        d.add_paragraph(k, style="List Bullet").runs[0].bold = True
        for t in contoh.get(k, [])[:3]:
            d.add_paragraph(f"“{t}”")
    d.add_heading(("4" if subtopik else "3") + ". Pertanyaan pemantik untuk apersepsi", level=2)
    for t in pemantik:
        d.add_paragraph(t, style="List Number")
    d.add_heading(("5" if subtopik else "4") + ". Saran persiapan", level=2)
    for k in peta.index:
        if k in meta["saran_persiapan"]:
            p = d.add_paragraph(style="List Bullet")
            p.add_run(f"{k}: ").bold = True
            p.add_run(meta["saran_persiapan"][k])
            st = (subtopik or {}).get(k)
            if st is not None and len(st):
                utama = next((x for x in st.index if x != "Lainnya"), None)
                if utama and utama in meta.get("saran_subtopik", {}):
                    p.add_run(f" Fokus utama ({utama}): {meta['saran_subtopik'][utama]}")
    d.add_paragraph("Catatan: hambatan di atas berasal dari komentar publik video pembelajaran dan jenis hambatannya "
                    "diprediksi model (prediksi awal, belum tentu benar untuk setiap komentar), sehingga berupa dugaan. "
                    "Contoh ungkapan dipilih otomatis dan perlu diperiksa sebelum dikutip. Dugaan ini dikonfirmasi pada siswa "
                    "dengan asesmen diagnostik four-tier dari menu Buat Asesmen.")
    return _bytes(d)


def lembar_soal(soal_terpilih):
    d = _dok("Asesmen Diagnostik Limit Fungsi")
    d.add_paragraph("Nama: ........................................    Kelas: ..........    Tanggal: ..............")
    d.add_paragraph("Petunjuk: Untuk setiap soal, (1) pilih jawaban, (2) tandai apakah kamu yakin, (3) pilih alasan "
                    "yang paling sesuai dengan caramu menjawab, dan (4) tandai apakah kamu yakin dengan alasan tersebut. "
                    "Jawablah dengan jujur; asesmen ini tidak memengaruhi nilai rapor.")
    for i, s in enumerate(soal_terpilih, 1):
        p = d.add_paragraph()
        p.add_run(f"{i}. {s['teks']}").bold = True
        d.add_paragraph("    " + "     ".join(f"{h}. {t}" for h, t in s["pilihan"].items()))
        d.add_paragraph("    Apakah kamu yakin dengan jawabanmu?   ☐ Ya   ☐ Tidak")
        d.add_paragraph("    Alasan:")
        for h, t in s["alasan"].items():
            d.add_paragraph(f"        {h}. {t}")
        d.add_paragraph("    Apakah kamu yakin dengan alasanmu?   ☐ Ya   ☐ Tidak")
    return _bytes(d)


def kunci_panduan(soal_terpilih, meta):
    d = _dok("Kunci dan Panduan Interpretasi (Khusus Guru)")
    d.add_heading("1. Indikator, kunci jawaban, dan tag alasan", level=2)
    _tabel(d, ["No", "Kategori", "Indikator yang diperiksa", "Kunci", "Kunci alasan", "Alasan salah → hambatan"],
           [(i, s["kategori"], s.get("indikator", "–"), s["kunci"], s["kunci_alasan"],
             "; ".join(f"{h} → {t}" for h, t in s["tag_alasan"].items()))
            for i, s in enumerate(soal_terpilih, 1)])
    d.add_heading("2. Aturan diagnosis per soal", level=2)
    _tabel(d, ["Jawaban", "Alasan", "Yakin keduanya?", "Status"], [
        ("Benar", "Benar", "Ya", "Paham"), ("Benar", "Benar", "Ada yang tidak", "Paham, belum yakin"),
        ("Benar", "Salah", "Apa pun", "Benar kebetulan"), ("Salah", "Salah", "Ya", "Miskonsepsi"),
        ("Salah", "Salah", "Ada yang tidak", "Belum tahu"), ("Salah", "Benar", "Apa pun", "Salah prosedur/ceroboh")])
    d.add_paragraph("Aturan pengelompokan siswa: (1) bila soal yang dijawab kurang dari 75% → “Data belum cukup”, tidak "
                    "disimpulkan; (2) semua soal yang dijawab berstatus Paham → “Siap (pengayaan)”; (3) “Belum tahu” pada ≥ "
                    "separuh soal → ajar ulang dasar; (4) hambatan ditetapkan jika tag yang sama muncul minimal dua kali; jika "
                    "hanya sekali, siswa berstatus “Perlu observasi”. Satu jawaban salah tidak pernah dijadikan kesimpulan "
                    "penyebab kesulitan. Hasil ini membantu, bukan menggantikan, pertimbangan guru. Jawaban siswa disalin ke "
                    "template Excel lalu diunggah ke aplikasi.")
    d.add_heading("3. Pembahasan", level=2)
    for i, s in enumerate(soal_terpilih, 1):
        p = d.add_paragraph()
        p.add_run(f"{i}. ").bold = True
        p.add_run(s["pembahasan"])
    return _bytes(d)


def rencana_tindak_lanjut(hasil, meta, ringkas):
    d = _dok("Rencana Tindak Lanjut Pembelajaran Berdiferensiasi",
             f"Dibuat {date.today():%d-%m-%Y} dengan EduRemap · {ringkas['jumlah_siswa']} siswa")
    d.add_heading("1. Ringkasan kelas", level=2)
    for t in [
        f"Siswa yang dianggap paham bila memakai pilihan ganda biasa: {ringkas['paham_pg_biasa']} siswa.",
        f"Siswa yang benar-benar paham menurut four-tier: {ringkas['paham_four_tier']} siswa.",
        f"Siswa yang setidaknya sekali menjawab benar tetapi alasannya salah (benar kebetulan): "
        f"{ringkas['siswa_dengan_benar_kebetulan']} siswa.",
    ]:
        d.add_paragraph(t, style="List Bullet")
    d.add_heading("2. Kelompok dan tindakan", level=2)
    urutan = ["Hambatan Konsep", "Hambatan Prosedur", "Hambatan Prasyarat", "Hambatan Ketelitian",
              "Belum tahu (ajar ulang dasar)", "Perlu observasi", "Data belum cukup", "Siap (pengayaan)"]
    kelompok = sorted(hasil["Kelompok"].unique(), key=lambda k: urutan.index(k) if k in urutan else 99)
    for k in kelompok:
        g = hasil[hasil["Kelompok"] == k]
        p = d.add_paragraph()
        p.add_run(f"{k} ({len(g)} siswa)").bold = True
        d.add_paragraph("Anggota: " + ", ".join(g["Nama"]))
        d.add_paragraph("Tindakan: " + meta["tindakan_kelompok"].get(k, "-"))
    d.add_heading("3. Rincian per siswa", level=2)
    _tabel(d, ["Nama", "Skor PG", "Kelompok", "Hambatan lain"],
           hasil[["Nama", "Skor PG biasa", "Kelompok", "Hambatan lain"]].values.tolist())
    return _bytes(d)
