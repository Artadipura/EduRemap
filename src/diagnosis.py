"""Diagnosis four-tier berbasis aturan (tanpa machine learning).

Aturan per soal (sama dengan tabel di docs/PANDUAN_GURU.md):
  jawaban benar + alasan benar + yakin keduanya  -> Paham
  jawaban benar + alasan benar + ada yang tidak  -> Paham, belum yakin
  jawaban benar + alasan salah                   -> Benar kebetulan  (tag = tag alasan)
  jawaban salah + alasan salah + yakin keduanya  -> Miskonsepsi      (tag = tag alasan)
  jawaban salah + alasan salah + ada yang tidak  -> Belum tahu
  jawaban salah + alasan benar                   -> Salah prosedur/ceroboh (tag = Ketelitian)

Aturan pengelompokan siswa:
  soal yang dijawab < 75% dari jumlah soal                    -> Data belum cukup (tidak disimpulkan)
  semua soal yang dijawab berstatus Paham/Paham, belum yakin -> Siap (pengayaan)
  Belum tahu pada >= separuh soal yang dijawab                -> Belum tahu (ajar ulang dasar)
  tag tertentu muncul >= 2 kali                                -> Hambatan <tag> (seri: prioritas lebih tinggi)
  tag muncul hanya sekali                                      -> Perlu observasi
"""
import json
import math
from collections import Counter

import pandas as pd

from template_excel import nama_kolom

MIN_MUNCUL = 2
AMBANG_PAHAM = 0.75
MIN_DIJAWAB = 0.75


def muat_bank(path):
    with open(path, encoding="utf-8") as f:
        bank = json.load(f)
    return bank, {s["id"]: s for s in bank["soal"]}


def _abcd(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    v = str(v).strip().upper()
    return v if v else None


def _yn(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    v = str(v).strip().lower()
    return {"ya": "Ya", "y": "Ya", "tidak": "Tidak", "t": "Tidak"}.get(v, v if v else None)


def validasi(df, n_soal):
    """Daftar pesan kesalahan; kosong berarti file valid."""
    pesan = []
    wajib = ["nama"] + [k for i in range(1, n_soal + 1) for k in nama_kolom(i)]
    hilang = [k for k in wajib if k not in df.columns]
    if hilang:
        return [f"Kolom tidak ditemukan: {', '.join(hilang[:6])}{' …' if len(hilang) > 6 else ''}. "
                "Gunakan template dari menu 'Buat Asesmen' tanpa mengubah urutan kolom."]
    for idx, r in df.iterrows():
        baris_excel = idx + 4
        for i in range(1, n_soal + 1):
            j, yj, a, ya = nama_kolom(i)
            for kol, fn, sah in ((j, _abcd, "ABCD"), (a, _abcd, "ABCD"), (yj, _yn, None), (ya, _yn, None)):
                v = fn(r[kol])
                if v is None:
                    continue
                if sah and v not in sah:
                    pesan.append(f"Baris {baris_excel} ({r['nama']}), kolom {kol}: “{r[kol]}” harus A–D.")
                if not sah and v not in ("Ya", "Tidak"):
                    pesan.append(f"Baris {baris_excel} ({r['nama']}), kolom {kol}: “{r[kol]}” harus Ya atau Tidak.")
    return pesan


def status_soal(j, yj, a, ya, soal):
    """(status, tag) untuk satu soal."""
    j, a, yj, ya = _abcd(j), _abcd(a), _yn(yj), _yn(ya)
    if j is None or a is None:
        return "Kosong", None
    jb, ab = j == soal["kunci"], a == soal["kunci_alasan"]
    yakin = (yj == "Ya") and (ya == "Ya")
    tag = soal["tag_alasan"].get(a)
    if jb and ab:
        return ("Paham" if yakin else "Paham, belum yakin"), None
    if jb:
        return "Benar kebetulan", tag
    if ab:
        return "Salah prosedur/ceroboh", "Ketelitian"
    return ("Miskonsepsi", tag) if yakin else ("Belum tahu", None)


def diagnosa(df, id_soal, soal_by_id, prioritas=("Konsep", "Prosedur", "Prasyarat")):
    """Diagnosis seluruh siswa. Mengembalikan DataFrame satu baris per siswa."""
    urut = list(prioritas) + ["Ketelitian"]
    rows = []
    for _, r in df.iterrows():
        statuses, tags, rinci, benar_pg = [], [], [], 0
        for i, sid in enumerate(id_soal, 1):
            soal = soal_by_id[sid]
            j, yj, a, ya = (r.get(k) for k in nama_kolom(i))
            st, tag = status_soal(j, yj, a, ya, soal)
            statuses.append(st)
            if tag:
                tags.append(tag)
            if _abcd(j) == soal["kunci"]:
                benar_pg += 1
            rinci.append(f"S{i}: {st}" + (f" ({tag})" if tag else ""))
        dijawab = [s for s in statuses if s != "Kosong"]
        n_jwb = len(dijawab)
        n_paham = sum(s.startswith("Paham") for s in dijawab)
        cnt = Counter(tags)
        n_soal = len(id_soal)
        if n_jwb < math.ceil(MIN_DIJAWAB * n_soal):
            kelompok = "Data belum cukup"
            dasar = f"Hanya {n_jwb} dari {n_soal} soal dijawab (minimal {math.ceil(MIN_DIJAWAB * n_soal)})."
        elif n_paham == n_jwb:
            kelompok = "Siap (pengayaan)"
            dasar = f"{n_paham} dari {n_jwb} soal yang dijawab berstatus Paham."
        elif dijawab.count("Belum tahu") >= n_jwb / 2:
            kelompok = "Belum tahu (ajar ulang dasar)"
            dasar = f"Belum tahu pada {dijawab.count('Belum tahu')} dari {n_jwb} soal yang dijawab."
        elif cnt and max(cnt.values()) >= MIN_MUNCUL:
            maks = max(cnt.values())
            calon = [t for t in cnt if cnt[t] == maks]
            calon.sort(key=lambda t: urut.index(t) if t in urut else len(urut))
            kelompok = f"Hambatan {calon[0]}"
            dasar = f"Alasan bertanda {calon[0]} dipilih pada {maks} soal (minimal {MIN_MUNCUL})."
        else:
            kelompok = "Perlu observasi"
            dasar = ("Setiap jenis hambatan baru muncul sekali; belum cukup untuk disimpulkan." if cnt
                     else "Tidak ada pola hambatan yang jelas.")
        lain = [f"{t} ({c}×)" for t, c in cnt.most_common() if f"Hambatan {t}" != kelompok]
        rows.append({
            "Nama": str(r["nama"]).strip(),
            "Skor PG biasa": f"{benar_pg}/{len(id_soal)}",
            "Paham (PG biasa)": benar_pg >= AMBANG_PAHAM * len(id_soal),
            "Paham (four-tier)": n_paham >= AMBANG_PAHAM * len(id_soal),
            "Benar kebetulan": statuses.count("Benar kebetulan"),
            "Soal dijawab": f"{n_jwb}/{len(id_soal)}",
            "Kelompok": kelompok,
            "Dasar kesimpulan": dasar,
            "Hambatan lain": ", ".join(lain) if lain else "–",
            "Rincian per soal": " | ".join(rinci),
            "_tags": tags,
            "_status": statuses,
        })
    return pd.DataFrame(rows)


def ringkasan(hasil):
    """Angka ringkas kelas untuk ditampilkan dan untuk Tabel 11 makalah (data simulasi)."""
    semua_status = [s for lst in hasil["_status"] for s in lst]
    semua_tag = [t for lst in hasil["_tags"] for t in lst]
    return {
        "jumlah_siswa": int(len(hasil)),
        "paham_pg_biasa": int(hasil["Paham (PG biasa)"].sum()),
        "paham_four_tier": int(hasil["Paham (four-tier)"].sum()),
        "respons_benar_kebetulan": int(semua_status.count("Benar kebetulan")),
        "siswa_dengan_benar_kebetulan": int((hasil["Benar kebetulan"] > 0).sum()),
        "respons_belum_tahu": int(semua_status.count("Belum tahu")),
        "respons_miskonsepsi": int(semua_status.count("Miskonsepsi")),
        "sebaran_tag": dict(Counter(semua_tag)),
        "kelompok": hasil["Kelompok"].value_counts().to_dict(),
    }
