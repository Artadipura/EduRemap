"""Lembar kerja pelabelan (Excel berdropdown), batch prompt LLM, dan pengurai keluaran LLM."""
import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

RELEVANSI = ["Substantif", "Noise", "Ambigu"]
JENIS = ["Konsep", "Prosedur", "Prasyarat", "Minta contoh"]

PROMPT = """Kamu adalah anotator data pendidikan matematika. Beri label setiap komentar video pembelajaran limit fungsi berikut.
Tahap 1 (label_relevansi):
- Substantif: pertanyaan, kebingungan, permintaan penjelasan, atau umpan balik spesifik tentang materi.
- Noise: pujian umum, sapaan, absen/tugas, spam, atau pertanyaan di luar materi (misalnya kapan upload).
- Ambigu: konteks tidak jelas.
Tahap 2 (label_jenis, hanya untuk Substantif; kosongkan untuk Noise/Ambigu):
- Konsep: makna limit, keberadaan limit, bentuk 0/0 atau tak hingga.
- Prosedur: substitusi, pemfaktoran, perkalian sekawan, pembagian pangkat tertinggi.
- Prasyarat: operasi aljabar atau aritmetika dasar (memfaktorkan, akar, pecahan).
- Minta contoh: meminta contoh, cara lain, atau penjabaran langkah.
Keluarkan HANYA CSV dengan header persis: comment_id,label_relevansi,label_jenis
Satu baris per komentar, urutan sama, tanpa penjelasan tambahan.

Komentar (format: comment_id | teks):
"""

SINONIM = {
    "substantif": "Substantif", "substantive": "Substantif", "relevan": "Substantif",
    "noise": "Noise", "noninstruksional": "Noise", "tidak relevan": "Noise",
    "ambigu": "Ambigu", "ambiguous": "Ambigu",
    "konsep": "Konsep", "prosedur": "Prosedur", "prasyarat": "Prasyarat",
    "minta contoh": "Minta contoh", "minta_contoh": "Minta contoh", "contoh": "Minta contoh",
}


def _norm(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    v = str(v).strip().strip('"').strip("'").strip()
    return SINONIM.get(v.lower(), v)


def tulis_lembar(df, path, kolom_label, judul="Lembar label"):
    """Menulis DataFrame ke Excel; kolom_label diberi dropdown sesuai jenisnya.

    kolom_label: dict nama_kolom -> "relevansi" | "jenis".
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Label"
    cols = list(df.columns)
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E78")
        c.alignment = Alignment(horizontal="center")
    for row in df.itertuples(index=False):
        ws.append([("" if (isinstance(v, float) and pd.isna(v)) else v) for v in row])
    n = len(df) + 1
    for kol, jenis in kolom_label.items():
        if kol not in cols:
            continue
        huruf = ws.cell(row=1, column=cols.index(kol) + 1).column_letter
        pilihan = RELEVANSI if jenis == "relevansi" else JENIS
        dv = DataValidation(type="list", formula1='"' + ",".join(pilihan) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Input salah", error="Pilih dari daftar")
        ws.add_data_validation(dv)
        dv.add(f"{huruf}2:{huruf}{max(n, 2)}")
        ws.column_dimensions[huruf].width = 16
        for r in range(2, n + 1):
            ws[f"{huruf}{r}"].fill = PatternFill("solid", fgColor="FFF2CC")
    if "teks_bersih" in cols:
        h = ws.cell(row=1, column=cols.index("teks_bersih") + 1).column_letter
        ws.column_dimensions[h].width = 80
    ws.freeze_panes = "A2"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def baca_lembar(path):
    return pd.read_excel(path, sheet_name="Label", dtype=str).fillna("")


def buat_batch(df, folder, awalan, ukuran=100):
    """Menulis file teks berisi prompt + komentar, siap ditempel ke LLM. Mengembalikan daftar path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(0, len(df), ukuran):
        bagian = df.iloc[i:i + ukuran]
        baris = [f"{r.comment_id} | {str(r.teks_bersih).replace(chr(10), ' ')}" for r in bagian.itertuples()]
        p = folder / f"{awalan}_{i // ukuran + 1:02d}.txt"
        p.write_text(PROMPT + "\n".join(baris) + "\n", encoding="utf-8")
        paths.append(p)
    return paths


def urai_keluaran_llm(teks, id_valid=None):
    """Mengurai CSV keluaran LLM yang mungkin berantakan (blok kode, pemisah ; atau |, huruf kecil).

    Mengembalikan (DataFrame comment_id,llm_relevansi,llm_jenis, daftar peringatan).
    """
    peringatan, rows = [], []
    teks = teks.replace("\ufeff", "")
    for baris in teks.splitlines():
        b = baris.strip().strip("`").strip()
        if not b or b.lower().startswith(("comment_id", "csv")):
            continue
        bag = [x.strip() for x in re.split(r"[,;|\t]", b)]
        if len(bag) < 2:
            peringatan.append(f"Baris dilewati: {baris[:60]}")
            continue
        cid, rel = bag[0].strip('"'), _norm(bag[1])
        jen = _norm(bag[2]) if len(bag) > 2 else ""
        if rel not in RELEVANSI:
            peringatan.append(f"{cid}: label relevansi tidak dikenal “{bag[1]}”")
            continue
        if rel != "Substantif":
            jen = ""
        elif jen not in JENIS:
            peringatan.append(f"{cid}: label jenis tidak dikenal “{jen}”, dikosongkan")
            jen = ""
        rows.append({"comment_id": cid, "llm_relevansi": rel, "llm_jenis": jen})
    df = pd.DataFrame(rows, columns=["comment_id", "llm_relevansi", "llm_jenis"]).drop_duplicates("comment_id")
    if id_valid is not None:
        asing = set(df.comment_id) - set(id_valid)
        if asing:
            peringatan.append(f"{len(asing)} comment_id tidak dikenal dibuang")
            df = df[df.comment_id.isin(id_valid)]
    return df, peringatan
