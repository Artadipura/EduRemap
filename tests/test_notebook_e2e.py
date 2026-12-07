"""Uji ujung-ke-ujung tiga notebook dengan API YouTube tiruan dan keluaran LLM tiruan.

Dijalankan dari folder proyek:  python tests/test_notebook_e2e.py           (lengkap, mengunduh IndoBERT & model sentimen)
                                python tests/test_notebook_e2e.py --cepat   (tanpa IndoBERT & sentimen)
Seluruh proses berjalan di salinan sementara folder proyek; folder asli tidak diubah.
"""
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient
from openpyxl import load_workbook

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "tests"))
import sintetis

def vid(k):
    return f"vid{k}xxxxxx"


VIDEO = {vid("U1"): "limit", vid("U2"): "limit", **{vid(f"L{i}"): "limit" for i in range(1, 9)},
         vid("T1"): "turunan", vid("T2"): "turunan", vid("T3"): "turunan", vid("X1"): "limit"}

EKOR = ["tadi", "barusan", "pas di sekolah", "jam 9", "buat pr", "sama temen", "lagi belajar", "malam ini",
        "di kelas", "minggu ini", "untuk ujian", "sebelum tidur", "habis les", "abis sekolah", "pagi tadi"]

PATCH = r'''
import json, requests
_DATA = json.loads((ROOT / "_api.json").read_text())
class _R:
    def __init__(self, j): self._j = j
    def json(self): return self._j
def _judul(v):
    return ("Turunan Video " if "T" in v[3:5] else "Limit Fungsi Video ") + v
def _palsu(url, params=None, timeout=None):
    if url.endswith("/search"):
        return _R({"items": [{"id": {"videoId": v}, "snippet": {"title": _judul(v), "channelTitle": "Kanal " + v[3]}}
                             for v in list(_DATA)[:params["maxResults"]]]})
    if url.endswith("/videos"):
        items = []
        for v in params["id"].split(","):
            if v in _DATA:
                items.append({"id": v, "snippet": {"title": _judul(v), "channelTitle": "Kanal " + v[3]},
                              "statistics": {"commentCount": str(len(_DATA[v]))},
                              "contentDetails": {"duration": "PT10M30S"}})
            elif v == "vidX1xxxxxx":
                items.append({"id": v, "snippet": {"title": "Komentar nonaktif", "channelTitle": "K"}, "statistics": {}})
        return _R({"items": items})
    v = params["videoId"]
    if v not in _DATA:
        return _R({"error": {"message": "commentsDisabled"}})
    mulai = int(params.get("pageToken", 0)); rows = _DATA[v][mulai:mulai + 100]
    j = {"items": []}
    for i, r in enumerate(rows):
        it = {"id": r["id"], "snippet": {"topLevelComment": {"snippet": {"textDisplay": r["teks"],
              "publishedAt": "2024-01-01T00:00:00Z"}}}}
        if "replies" in params["part"] and i % 10 == 0:
            it["replies"] = {"comments": [{"id": r["id"] + "r1", "snippet": {"textDisplay": "makasih kak balasannya",
                             "publishedAt": "2024-01-02T00:00:00Z"}}]}
        j["items"].append(it)
    if mulai + 100 < len(_DATA[v]): j["nextPageToken"] = str(mulai + 100)
    return _R(j)
requests.get = _palsu
'''


def semesta(root):
    """Komentar sintetis per video beserta label kebenarannya."""
    data, truth = {}, {}
    for j, v in enumerate(VIDEO):
        if v == vid("X1"):
            continue
        d = sintetis.buat(160, seed=100 + j)
        rr = random.Random(j)
        data[v] = []
        for i, r in d.iterrows():
            cid = f"{v}c{i:04d}"
            ekor = " ".join(rr.sample(EKOR, rr.randint(0, 2)))
            data[v].append({"id": cid, "teks": f"{r.teks} {ekor}".strip()})
            truth[cid] = (r.label_final, r.label_jenis)
            truth[cid + "r1"] = ("Noise", "")
    (root / "_api.json").write_text(json.dumps(data))
    return truth


def jalankan(nb_path, cwd, ganti=None, sisip=None):
    nb = nbformat.read(nb_path, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            for a, b in (ganti or {}).items():
                c.source = c.source.replace(a, b)
    if sisip:
        nb.cells.insert(2, nbformat.v4.new_code_cell(sisip))
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(cwd)}}).execute()
    nbformat.write(nb, nb_path.with_suffix(".dijalankan.ipynb"))


def isi_label(path, kolom, truth, rnd, p_salah=0.1):
    """Mensimulasikan anotator mengisi lembar Excel (dengan sebagian kecil kesalahan)."""
    wb = load_workbook(path)
    ws = wb["Label"]
    head = [c.value for c in ws[1]]
    ic = head.index("comment_id")
    for row in ws.iter_rows(min_row=2):
        rel, jen = truth[row[ic].value]
        if rnd.random() < p_salah:
            rel = "Noise" if rel == "Substantif" else "Substantif"
            jen = "Konsep" if rel == "Substantif" else ""
        for k, v in kolom.items():
            row[head.index(k)].value = rel if v == "rel" else jen
    wb.save(path)


def llm_tiruan(lbl, truth, rnd, p_salah=0.15):
    """Keluaran LLM dengan format berantakan: blok kode, huruf kecil, sebagian label salah."""
    (lbl / "llm_output").mkdir(exist_ok=True)
    for b in sorted((lbl / "batch_llm").glob("*.txt")):
        baris = ["```csv", "comment_id,label_relevansi,label_jenis"]
        for line in b.read_text(encoding="utf-8").splitlines():
            cid = line.split(" | ")[0].strip() if " | " in line else ""
            if cid not in truth:
                continue
            rel, jen = truth[cid]
            if rnd.random() < p_salah:
                rel = "Noise" if rel == "Substantif" else "Substantif"
                jen = "Prosedur" if rel == "Substantif" else ""
            baris.append(f"{cid},{rel.lower()},{jen.lower()}")
        baris.append("```")
        (lbl / "llm_output" / (b.stem + ".csv")).write_text("\n".join(baris), encoding="utf-8")


def main(cepat=False, model_lokal=None):
    root = Path(tempfile.mkdtemp(prefix="eduremap_e2e_")) / "kit"
    shutil.copytree(KIT, root, ignore=shutil.ignore_patterns("*.dijalankan.ipynb", "__pycache__", ".pytest_cache"))
    sys.path.insert(0, str(root / "src"))
    from label_excel import baca_lembar, buat_batch, tulis_lembar

    truth = semesta(root)
    pd.DataFrame({"video_id": list(VIDEO), "judul": "", "kanal": "", "topik": list(VIDEO.values()),
                  "alasan_dipilih": "uji"}).to_csv(root / "data/daftar_video.csv", index=False)
    nbd, lbl, rnd = root / "notebooks", root / "data/label", random.Random(1)
    print("Folder uji:", root)

    jalankan(nbd / "01_data_anggota_A.ipynb", nbd, sisip=PATCH, ganti={
        'API_KEY = "ISI_API_KEY_DI_SINI"': 'API_KEY = "PALSU"',
        "UJI_VIDEO     = []": f"UJI_VIDEO     = {[vid('U1'), vid('U2')]}",
        "LATIH_VIDEO   = []": f"LATIH_VIDEO   = {[vid(f'L{i}') for i in range(1, 9)]}",
        "TURUNAN_VIDEO = []": f"TURUNAN_VIDEO = {[vid(f'T{i}') for i in range(1, 4)]}",
    })
    for f in ("untuk_label_uji.csv", "untuk_label_latih.csv", "subset_kappa_A.xlsx", "lintas_topik.xlsx"):
        assert (lbl / f).exists(), f
    assert json.loads((root / "data/pembagian_video.json").read_text())["uji"] == [vid("U1"), vid("U2")]
    assert set(pd.read_csv(root / "data/log_pengambilan.csv").video_id) >= {vid("U1"), vid("L8"), vid("T3")}
    k0 = pd.read_csv(root / "data/kualitas_pencarian.csv")
    assert len(k0) > 0 and not k0.judul.str.startswith("Turunan").any(), "Langkah 0: video non-limit ikut masuk"
    korpus = pd.read_csv(root / "data/clean/komentar_bersih.csv")
    assert (korpus.parent_id.fillna("") != "").any(), "balasan komentar tidak ikut terambil"
    assert not set(korpus[korpus.split == "latih"].teks_bersih) & set(korpus[korpus.split == "uji"].teks_bersih)
    print("01 OK:", len(korpus), "komentar bersih")

    isi_label(lbl / "subset_kappa_A.xlsx", {"A_relevansi": "rel", "A_jenis": "jen"}, truth, rnd)
    isi_label(lbl / "lintas_topik.xlsx", {"relevansi": "rel"}, truth, rnd)
    for nama in ("uji", "latih"):
        buat_batch(pd.read_csv(lbl / f"untuk_label_{nama}.csv", dtype=str), lbl / "batch_llm", f"batch_{nama}")
    llm_tiruan(lbl, truth, rnd)
    jalankan(nbd / "02_label_anggota_B.ipynb", nbd)
    fin = pd.read_csv(lbl / "label_final.csv", dtype=str).fillna("")
    kj = json.loads((root / "results/kappa.json").read_text())
    n_harap = len(pd.read_csv(lbl / "untuk_label_uji.csv")) + len(pd.read_csv(lbl / "untuk_label_latih.csv"))
    assert len(fin) == n_harap and (root / "data/test_set.csv").exists(), (len(fin), n_harap)
    assert kj["B_mengubah"] == 0 and 0.4 < kj["A_vs_label_awal"] <= 1 and "llm_vs_final" in kj
    assert (lbl / "periksa_B.xlsx").exists() and len(baca_lembar(lbl / "periksa_B.xlsx")) > 0
    assert (lbl / "lintas_topik_label.csv").exists()
    print("02 OK:", fin.label_final.value_counts().to_dict(), kj)

    k = baca_lembar(lbl / "label_kerja_B.xlsx")
    k.loc[0, "B_relevansi"] = "Ambigu"
    basi = k.index[k.split == "uji"][0]
    k.loc[basi, "split"] = "latih"
    tulis_lembar(k, lbl / "label_kerja_B.xlsx", {"B_relevansi": "relevansi", "B_jenis": "jenis"})
    pk = baca_lembar(lbl / "periksa_B.xlsx")
    i0 = pk.index[pk.comment_id != k.loc[0, "comment_id"]][0]
    cid_cek = pk.loc[i0, "comment_id"]
    pk.loc[i0, ["B_relevansi", "B_jenis", "sudah_dicek"]] = ["Noise", "", "ya"]
    tulis_lembar(pk, lbl / "periksa_B.xlsx", {"B_relevansi": "relevansi", "B_jenis": "jenis"})
    jalankan(nbd / "02_label_anggota_B.ipynb", nbd)
    k2 = baca_lembar(lbl / "label_kerja_B.xlsx")
    assert k2.loc[0, "B_relevansi"] == "Ambigu"
    assert k2.set_index("comment_id").loc[cid_cek, "B_relevansi"] == "Noise"
    assert k.loc[basi, "comment_id"] in set(pd.read_csv(root / "data/test_set.csv").comment_id), "split basi tidak diperbaiki"
    kj = json.loads((root / "results/kappa.json").read_text())
    assert kj["B_mengubah"] > 0 and "anotator_A_vs_B" in kj
    print("02 dijalankan ulang OK: suntingan B aman, periksa_B diterapkan, split basi diperbaiki", kj)

    ganti = {"PAKAI_INDOBERT = True": "PAKAI_INDOBERT = False",
             "PAKAI_SENTIMEN = True": "PAKAI_SENTIMEN = False"} if cepat else {}
    if model_lokal:
        shutil.copytree(Path(model_lokal), root / "model")
        import os
        os.environ["HF_HOME"] = str(root / "_hf_kosong")
    jalankan(nbd / "03_model_anggota_C.ipynb", nbd, ganti=ganti)
    m = json.loads((root / "app/metrics.json").read_text())
    assert m["contoh"] is False and m["terbaik"]["tahap1"] in m["tahap1"]
    if not cepat:
        assert "IndoBERT + Logistic Regression" in m["tahap1"] and "IndoBERT + Linear SVM" in m["tahap2"]
        assert any("Sentimen" in key for key in m["pembanding"])
    for f in ("app/model_t1.joblib", "app/model_t2.joblib", "app/predictions.csv", "results/tabel_makalah.xlsx",
              "results/gambar/cm_tahap1.png", "app/gambar/cm_tahap2.png"):
        assert (root / f).exists(), f
    assert set(m["kurva_belajar"]) == {"tahap1", "tahap2"} and (root / "app/gambar/kurva_belajar.png").exists()
    print("03 OK. Terbaik:", m["terbaik"], "| lintas topik:", m["lintas_topik"], "| JSD:", m["jsd"])
    print(pd.Series({key: v["macro_f1"] for key, v in m["tahap1"].items()}, name="Tahap 1 macro-F1"))

    from streamlit.testing.v1 import AppTest
    for menu in ["1. Persiapan Mengajar", "2. Buat Asesmen", "3. Hasil Kelas", "5. Bukti Model"]:
        at = AppTest.from_file(str(root / "app/app.py"), default_timeout=600)
        at.run()
        at.sidebar.radio[0].set_value(menu).run()
        assert not at.exception, (menu, at.exception)
        assert all("DATA CONTOH" not in w.value for w in at.warning)
    at.text_input[0].input("bagian sekawan aku masih ga ngerti kak").run()
    assert not at.exception, at.exception
    print("Aplikasi OK:", [x.value for x in at.markdown if "Tahap" in x.value])
    print("SEMUA UJI E2E LULUS")


if __name__ == "__main__":
    ml_arg = sys.argv[sys.argv.index("--model-lokal") + 1] if "--model-lokal" in sys.argv else None
    main(cepat="--cepat" in sys.argv, model_lokal=ml_arg)
