"""Template Excel jawaban four-tier.

Sheet "Jawaban": satu baris per siswa, empat kolom per soal (semua berdropdown).
Sheet "_map" (tersembunyi): nomor soal di lembar -> ID soal di bank, agar urutan soal apa pun
tetap terbaca benar saat diunggah.
"""
from io import BytesIO

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

BAGIAN = ["Jawaban", "Yakin Jawaban", "Alasan", "Yakin Alasan"]
KUNCI_KOLOM = ["jawab", "yakin", "alasan", "yakin_alasan"]
SHEET = "Jawaban"


def nama_kolom(no):
    return [f"no{no}_{k}" for k in KUNCI_KOLOM]


def buat_template(id_soal, isi=None, n_baris=40):
    """Mengembalikan bytes file .xlsx.

    id_soal: daftar ID soal sesuai urutan di lembar soal.
    isi: daftar (nama, [(jawab, yakin, alasan, yakin_alasan), ...]) untuk data contoh/simulasi.
    """
    isi = isi or []
    n = len(id_soal)
    wb = Workbook()
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    tengah = Alignment(horizontal="center", vertical="center", wrap_text=True)
    kepala = PatternFill("solid", fgColor="1F4E78")
    warna = ["DDEBF7", "E2EFDA"]

    ws0 = wb.active
    ws0.title = "Petunjuk"
    petunjuk = [
        ("EduRemap – Template Jawaban Asesmen Diagnostik Four-Tier", True),
        ("", False),
        ("Satu baris = satu siswa. Setiap soal punya 4 kolom: Jawaban (A–D), Yakin Jawaban (Ya/Tidak),", False),
        ("Alasan (A–D), dan Yakin Alasan (Ya/Tidak). Semua sel berisi pilihan dropdown.", False),
        ("Jika siswa tidak menjawab, biarkan sel kosong. Kunci jawaban tidak perlu diisi.", False),
        ("Isi di sheet 'Jawaban', simpan, lalu unggah di menu 'Hasil Kelas' aplikasi EduRemap.", False),
        ("Jangan mengubah urutan kolom dan jangan menghapus sheet lain.", False),
    ]
    for i, (t, b) in enumerate(petunjuk, 1):
        ws0.cell(row=i, column=1, value=t).font = Font(bold=b, size=13 if i == 1 else 11)
    ws0.column_dimensions["A"].width = 100

    ws = wb.create_sheet(SHEET)
    ws.cell(row=1, column=1, value="No")
    ws.cell(row=1, column=2, value="Nama Siswa")
    ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
    ws.merge_cells(start_row=1, start_column=2, end_row=2, end_column=2)
    ws.cell(row=3, column=1, value="no")
    ws.cell(row=3, column=2, value="nama")
    for s in range(n):
        c0 = 3 + s * 4
        ws.cell(row=1, column=c0, value=f"Soal {s + 1}")
        ws.merge_cells(start_row=1, start_column=c0, end_row=1, end_column=c0 + 3)
        for k, (bag, kol) in enumerate(zip(BAGIAN, nama_kolom(s + 1))):
            ws.cell(row=2, column=c0 + k, value=bag)
            ws.cell(row=3, column=c0 + k, value=kol)
    akhir = 2 + n * 4
    for r in (1, 2):
        for c in range(1, akhir + 1):
            cell = ws.cell(row=r, column=c)
            cell.fill, cell.font, cell.alignment, cell.border = kepala, Font(bold=True, color="FFFFFF"), tengah, border
    for c in range(1, akhir + 1):
        cell = ws.cell(row=3, column=c)
        cell.font, cell.alignment = Font(size=8, italic=True, color="808080"), tengah
    ws.row_dimensions[2].height = 32

    dv_abcd = DataValidation(type="list", formula1='"A,B,C,D"', allow_blank=True, showErrorMessage=True,
                             errorTitle="Input salah", error="Isi dengan A, B, C, atau D")
    dv_yn = DataValidation(type="list", formula1='"Ya,Tidak"', allow_blank=True, showErrorMessage=True,
                           errorTitle="Input salah", error="Isi dengan Ya atau Tidak")
    ws.add_data_validation(dv_abcd)
    ws.add_data_validation(dv_yn)
    baris = max(n_baris, len(isi))
    for i in range(baris):
        r = 4 + i
        ws.cell(row=r, column=1, value=i + 1).alignment = tengah
        ws.cell(row=r, column=1).border = border
        ws.cell(row=r, column=2, value=isi[i][0] if i < len(isi) else None).border = border
        for s in range(n):
            fill = PatternFill("solid", fgColor=warna[s % 2])
            for k in range(4):
                c = 3 + s * 4 + k
                v = isi[i][1][s][k] if i < len(isi) else None
                cell = ws.cell(row=r, column=c, value=v)
                cell.fill, cell.alignment, cell.border = fill, tengah, border
                (dv_abcd if k in (0, 2) else dv_yn).add(f"{get_column_letter(c)}{r}")
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 20
    for c in range(3, akhir + 1):
        ws.column_dimensions[get_column_letter(c)].width = 10
    ws.freeze_panes = "C4"

    wm = wb.create_sheet("_map")
    wm.append(["no", "id_soal"])
    for i, sid in enumerate(id_soal, 1):
        wm.append([i, sid])
    wm.sheet_state = "hidden"
    wb.active = 1

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def baca_template(sumber):
    """Membaca file yang diunggah. Mengembalikan (DataFrame jawaban, daftar id_soal)."""
    import pandas as pd
    data = sumber.getvalue() if hasattr(sumber, "getvalue") else (sumber if isinstance(sumber, bytes) else open(sumber, "rb").read())
    wb = load_workbook(BytesIO(data), read_only=True)
    if SHEET not in wb.sheetnames or "_map" not in wb.sheetnames:
        raise ValueError("File bukan template EduRemap (sheet 'Jawaban' atau '_map' tidak ditemukan). "
                         "Unduh template dari menu 'Buat Asesmen'.")
    wb.close()
    peta = pd.read_excel(BytesIO(data), sheet_name="_map")
    id_soal = [str(x) for x in peta.sort_values("no")["id_soal"]]
    df = pd.read_excel(BytesIO(data), sheet_name=SHEET, header=2, dtype=str)
    df = df[df["nama"].notna() & (df["nama"].astype(str).str.strip() != "")].copy()
    return df, id_soal
