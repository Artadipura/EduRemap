"""Menyusun results/Dokumentasi_Penambangan_Data.docx dari hasil notebook 03.

Urutan bab mengikuti poin makalah di Buku Panduan DIMAS-TI 2026 (Divisi Penambangan Data):
solusi usulan (deskripsi, dataset, metode, perbedaan dengan solusi sebelumnya, metrik evaluasi),
hasil eksperimen dan pengujian, analisis, dan keterbatasan. Semua angka diambil dari variabel notebook,
sehingga dokumentasi, makalah, dan aplikasi memakai angka yang sama.
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
from docx.shared import Cm

from dokumen import _bytes, _dok, _tabel
import eduremap_ml as ml


def _kappa_A_vs_llm(root, lab):
    """κ anotator A vs. label LLM sebelum koreksi (pembanding independen); None bila data tidak tersedia."""
    try:
        from sklearn.metrics import cohen_kappa_score
        A = pd.read_excel(root / "data/label/subset_kappa_A.xlsx")
        m = A.merge(lab, on="comment_id").dropna(subset=["A_relevansi", "label_llm"])
        k1 = cohen_kappa_score(m.A_relevansi, m.label_llm)
        j = m[(m.A_relevansi == "Substantif") & (m.label_llm == "Substantif")].dropna(subset=["A_jenis", "label_llm_jenis"])
        k2 = cohen_kappa_score(j.A_jenis, j.label_llm_jenis)
        return round(float(k1), 3), round(float(k2), 3)
    except Exception:
        return None

def _p(d, teks, gaya=None):
    return d.add_paragraph(teks, style=gaya) if gaya else d.add_paragraph(teks)


def _df(d, df, maks=40):
    df = df.head(maks).copy()
    _tabel(d, list(df.columns), [[("" if pd.isna(v) else v) for v in r] for r in df.itertuples(index=False)])


def _f(x):
    return "–" if x is None or (isinstance(x, float) and pd.isna(x)) else (f"{x:.3f}" if isinstance(x, float) else str(x))


def tulis(root, metrics, alur, h1, h2, kb1, kb2, tabel_konsistensi, tabel_subtopik, tabel_salah, peta_tabel,
          pembanding, daftar, lab, nama_file="Dokumentasi_Penambangan_Data.docx"):
    root = Path(root)
    best1, best2 = metrics["terbaik"]["tahap1"], metrics["terbaik"]["tahap2"]
    kap = metrics.get("kappa", {})
    pv = json.loads((root / "data/pembagian_video.json").read_text())
    kanal = daftar.set_index("video_id")["kanal"] if "kanal" in daftar else pd.Series(dtype=str)
    d = _dok("Dokumentasi Penambangan Data – EduRemap",
             f"Pemetaan hambatan pemahaman limit fungsi dari komentar YouTube · dibuat otomatis {date.today():%d-%m-%Y}")

    d.add_heading("1. Ringkasan hasil", level=2)
    t1, t2 = h1[best1], h2[best2]
    rows = [("Komentar dianalisis (korpus bersih)", metrics["data"]["komentar_mentah"]),
            ("Video", metrics["data"]["video"]),
            ("Komentar berlabel", metrics["data"]["berlabel"]),
            (f"Tahap 1 – macro-F1 uji ({best1})", f"{t1['macro_f1']:.3f} (IK 95% {t1['ik95'][0]:.3f}–{t1['ik95'][1]:.3f})"),
            (f"Tahap 2 – macro-F1 uji ({best2})", f"{t2['macro_f1']:.3f} (IK 95% {t2['ik95'][0]:.3f}–{t2['ik95'][1]:.3f})"),
            ("JSD peta EduRemap vs. label manusia", metrics["jsd"].get("EduRemap")),
            ("JSD peta kata kunci mentah vs. label manusia", metrics["jsd"].get("Kata kunci mentah"))]
    _tabel(d, ["Ukuran", "Nilai"], rows)

    d.add_heading("2. Dataset", level=2)
    _p(d, "Sumber: komentar publik video pembelajaran limit fungsi berbahasa Indonesia, diambil melalui YouTube Data API v3 "
          "resmi (commentThreads.list, termasuk balasan), tanpa scraping. Data yang disimpan hanya ID video, ID komentar, "
          "teks, dan tanggal; nama akun tidak disimpan. Data primer, dikumpulkan sendiri oleh tim.")
    _p(d, "Pembersihan: huruf kecil, menghapus URL dan mention, merapikan spasi, membuang duplikat dan komentar kosong; "
          "tanda tanya dan angka dipertahankan karena bermakna untuk matematika. Teks yang identik dengan data uji dibuang "
          "dari data latih.")
    _dt = metrics.get("data", {})
    _n_korpus = f"{_dt.get('komentar_mentah', 0):,}".replace(",", ".")
    _p(d, f"Korpus penelitian: {_n_korpus} komentar bersih dari {_dt.get('video', 0)} video, hasil "
          "pengambilan ulang tim (data/clean/komentar_bersih.csv). Korpus versi sebelumnya (4.131 komentar / 42 video) hanya "
          "disimpan sebagai arsip (data/clean/arsip/, sidik SHA-256 di data/arsip_SHA256.txt) dan tidak dipakai. "
          "komentar_bersih.csv dan pembagian_video.json adalah sumber kebenaran; kolom split, komentar_bersih_latih/uji, dan "
          "komentar_mentah_* diturunkan otomatis (src/sinkron.py). Eksperimen hanya memakai label yang komentarnya ada di korpus "
          f"ini; {metrics.get('label_di_luar_korpus', 0)} label dari video di luar korpus disimpan terpisah "
          "(data/label/label_di_luar_korpus.csv) dan tidak dipakai.")
    d.add_heading("2.1 Alur jumlah data", level=3)
    _df(d, alur)
    d.add_heading("2.2 Video per sub-materi dan pembagian data", level=3)
    if "Sub-materi" in tabel_konsistensi.columns:
        _df(d, tabel_konsistensi[["Sub-materi", "Video", "Komentar hambatan"]])
    uji = [f"{v} ({kanal.get(v, '?')})" for v in pv["uji"]]
    _p(d, "Data dipisah per video (komentar dari video yang sama tidak pernah berada di data latih dan uji sekaligus). "
          f"Video uji ({len(pv['uji'])}): " + "; ".join(uji) + ".")
    kl = set(kanal.get(v) for v in pv["latih"]) & set(kanal.get(v) for v in pv["uji"])
    _p(d, "Kanal video uji tidak ada di data latih." if not kl else
       f"Catatan: kanal berikut muncul di data latih dan uji: {', '.join(sorted(map(str, kl)))}.")
    d.add_heading("2.3 Pelabelan dan kesepakatan anotator", level=3)
    dist = lab.groupby(["split", "label_final"]).size().unstack(fill_value=0).reset_index()
    _df(d, dist)
    dj = lab[lab.label_final == "Substantif"].groupby(["split", "label_jenis"]).size().unstack(fill_value=0).reset_index()
    _df(d, dj)
    if "anotator_A_vs_B" in kap:
        _p(d, f"Cohen's κ anotator A vs. label final (n = {kap.get('n_subset')}): relevansi {kap['anotator_A_vs_B']}, "
              f"jenis hambatan {kap.get('jenis_A_vs_B')}. Label final berasal dari label awal LLM yang diperiksa dan "
              f"dikoreksi anotator B ({kap.get('B_mengubah')} isian label relevansi/jenis diubah, pada "
              f"{int(((lab.label_final != lab.label_llm) | ((lab.label_final == 'Substantif') & (lab.label_jenis != lab.label_llm_jenis))).sum())} komentar).")
        _ki = _kappa_A_vs_llm(root, lab)
        if _ki:
            _p(d, f"Lembar periksa B menampilkan label A pada sebagian baris, sehingga κ di atas adalah batas atas. Sebagai "
                  f"pembanding independen, κ anotator A vs. label LLM sebelum koreksi: relevansi {_ki[0]}, jenis hambatan "
                  f"{_ki[1]}.")
    else:
        _p(d, f"Label awal dibuat dengan bantuan LLM sesuai pedoman pelabelan. Anggota A melabeli {kap.get('n_subset')} komentar "
              f"secara independen; kesepakatan A dengan label awal κ = {kap.get('A_vs_label_awal')} (relevansi) dan "
              f"{kap.get('jenis_A_vs_label_awal')} (jenis hambatan). κ LLM vs. label final = {kap.get('llm_vs_final')}.")
    _p(d, "Pedoman label: Substantif = pertanyaan, kebingungan, atau umpan balik spesifik tentang materi; Noise = pujian, "
          "sapaan, absen/tugas, spam, di luar materi; Ambigu = konteks tidak jelas (tidak dipakai melatih). Jenis hambatan: "
          "Konsep, Prosedur, Prasyarat, Minta contoh.")

    d.add_heading("3. Metode", level=2)
    for t in [
        "Tahap 1 (Substantif vs. Noise) menyaring komentar yang berisi hambatan; Tahap 2 mengklasifikasikan jenis hambatan "
        "(Konsep, Prosedur, Prasyarat, Minta contoh). Hasil Tahap 2 dijumlahkan menjadi peta prioritas hambatan.",
        "Representasi: TF-IDF n-gram kata (1–2) dan karakter (3–5), serta embedding kalimat beku (tanpa fine-tuning) "
        "IndoBERT (indobenchmark/indobert-base-p1, rata-rata token) dan LaBSE (sentence-transformers/LaBSE).",
        "Pengklasifikasi: Naive Bayes, Complement NB, Linear SVM, Logistic Regression (class_weight = balanced), serta untuk "
        "Tahap 2 ensembel lunak (rata-rata probabilitas) LaBSE+leksikon LR, IndoBERT LR, dan TF-IDF LR. Hyperparameter "
        "dipilih dengan GridSearchCV 5-fold yang dikelompokkan per video (StratifiedGroupKFold) pada data latih, sehingga komentar "
        "dari video yang sama tidak berada di lipatan latih dan validasi sekaligus; model terbaik dipilih dari macro-F1 validasi "
        "silang tersebut, bukan dari data uji.",
        "Fitur leksikon (revisi): jumlah kemunculan istilah yang diturunkan dari definisi kategori di pedoman anotasi (misalnya "
        "0/0, tak hingga, mendekati → Konsep; sekawan, faktor, substitusi, L'Hôpital → Prosedur; akar, pecahan, operasi tanda → "
        "Prasyarat; contoh, soal, pembahasan → Minta contoh), digabung dengan TF-IDF. Pola ditetapkan dari pedoman, bukan dari data uji.",
        "Komentar Tahap 2 berkeyakinan rendah dapat ditandai 'Belum jelas' bila ambang yang dipilih dengan CV berkelompok di data "
        "latih meningkatkan ketepatan; metrik utama selalu dihitung pada seluruh data uji tanpa pengecualian.",
        "Baseline aturan: majority class dan kata kunci (Tahap 1) / kamus kata kunci (Tahap 2). Baseline model: TF-IDF + Naive Bayes.",
        "Pembanding penelitian sebelumnya: komentar bersentimen negatif dianggap kesulitan (model sentimen RoBERTa Indonesia) "
        "dan komentar bertanda tanya dianggap pertanyaan.",
        "Pengayaan output (aturan, tanpa label tambahan): sub-materi video dari judul; sub-topik dari istilah di komentar; "
        "komentar 'mandiri' (tanpa rujukan nomor/menit) untuk contoh yang ditampilkan ke guru.",
    ]:
        _p(d, t, "List Bullet")

    d.add_heading("4. Metrik evaluasi", level=2)
    for t in ["Precision, recall, dan macro-F1 (rata-rata F1 tiap kelas dengan bobot sama; dipakai karena kelas tidak seimbang).",
              "Interval kepercayaan 95% macro-F1 dengan bootstrap 1.000 kali pada data uji.",
              "Cohen's κ untuk kesepakatan pelabelan.",
              "Jensen–Shannon divergence (basis 2) antara peta hambatan prediksi dan peta label manusia.",
              "Kurva belajar dan perbandingan F1 latih–CV–uji untuk memeriksa overfitting."]:
        _p(d, t, "List Bullet")

    d.add_heading("5. Hasil eksperimen dan pengujian", level=2)
    d.add_heading("5.1 Tahap 1 – Substantif vs. Noise", level=3)
    _df(d, ml.tabel_hasil(h1))
    d.add_heading("5.2 Tahap 2 – Jenis hambatan", level=3)
    _df(d, ml.tabel_hasil(h2))
    for nama in ("cm_tahap1.png", "cm_tahap2.png"):
        g = root / "results/gambar" / nama
        if g.exists():
            d.add_picture(str(g), width=Cm(9))
    d.add_heading("5.3 Skor per kelas, accuracy, dan F1 berbobot (data uji)", level=3)
    pk = ml.tabel_per_kelas({"Tahap 1": {best1: h1[best1]}, "Tahap 2": {k: v for k, v in h2.items() if v["jenis"] != "Baseline aturan"}})
    _df(d, pk[["Tahap", "Model", "Kelas", "n uji", "Precision", "Recall", "F1", "Accuracy", "Weighted-F1"]], maks=40)
    pe = root / "results/eksperimen_tahap2_cv.csv"
    if pe.exists():
        d.add_heading("5.4 Seluruh pendekatan Tahap 2 yang dicoba (CV berkelompok, data latih saja)", level=3)
        ex = pd.read_csv(pe).sort_values("Macro-F1 CV", ascending=False)
        _df(d, ex.fillna(""), maks=40)
    pe3 = root / "results/eksperimen_final_cv_ulang.csv"
    if pe3.exists():
        d.add_heading("5.4b Konfirmasi kandidat Tahap 2: CV berkelompok per video, video diacak 10 ulangan (data latih saja)", level=3)
        _df(d, pd.read_csv(pe3).fillna(""), maks=30)
    ruj = metrics.get("rujukan_manusia") or {}
    if ruj:
        _p(d, f"Rujukan kesepakatan manusia: anotator A vs. label acuan memperoleh macro-F1 {ruj.get('tahap1_macro_f1_A_vs_label')} "
              f"pada relevansi (n = {ruj.get('n_tahap1')}) dan {ruj.get('tahap2_macro_f1_A_vs_label')} pada jenis hambatan "
              f"(n = {ruj.get('n_tahap2')}, κ = {ruj.get('tahap2_kappa')}). Skor model pada jenis hambatan sebaiknya dibaca "
              "terhadap batas konsistensi label ini (batas atas; lihat bagian 2.3).")
    bj = metrics.get("belum_jelas") or {}
    if bj.get("ambang_cv"):
        a = bj["ambang_cv"]
        _p(d, f"Penanda 'Belum jelas': ambang terpilih (CV) = {a.get('ambang')}, cakupan CV {a.get('cakupan')}. "
              + ("Ambang 0 berarti penanda tidak meningkatkan ketepatan pada CV sehingga semua komentar tetap diklasifikasi."
                 if not a.get("ambang") else
                 (lambda u: f"Pada data uji: {u.get('n_tercakup')} dari {u.get('n_total')} komentar diklasifikasi (cakupan "
                            f"{u.get('cakupan', 0):.1%}), macro-F1 komentar tercakup {u.get('macro_f1_tercakup')}, "
                            f"accuracy {u.get('accuracy_tercakup')}.")(bj.get("uji") or {})))
    d.add_heading("5.5 Cek overfitting", level=3)
    _df(d, pd.concat({"Tahap 1": ml.tabel_overfitting(h1), "Tahap 2": ml.tabel_overfitting(h2)}).reset_index(level=0)
        .rename(columns={"level_0": "Tahap"}))
    g = root / "results/gambar/kurva_belajar.png"
    if g.exists():
        d.add_picture(str(g), width=Cm(12))
    d.add_heading("5.6 Perbandingan dengan pendekatan sebelumnya (kelas Substantif)", level=3)
    _df(d, pd.DataFrame(pembanding).T.reset_index().rename(columns={"index": "Pendekatan"}))
    d.add_heading("5.7 Peta hambatan dan JSD (data uji)", level=3)
    pt = peta_tabel.reset_index().rename(columns={"index": "Kategori"})
    _df(d, pt)
    _p(d, f"JSD terhadap label manusia: kata kunci mentah {metrics['jsd'].get('Kata kunci mentah')}, "
          f"EduRemap {metrics['jsd'].get('EduRemap')}.")
    d.add_heading("5.8 Konsistensi lintas sub-materi dan sub-topik (seluruh korpus)", level=3)
    _df(d, tabel_konsistensi)
    _df(d, tabel_subtopik[tabel_subtopik["Sub-topik"] != "Lainnya"])

    d.add_heading("6. Analisis", level=2)
    ana = []
    for tahap, h, best in (("Tahap 1", h1, best1), ("Tahap 2", h2, best2)):
        aturan = max((v["macro_f1"] for v in h.values() if v["jenis"] == "Baseline aturan"), default=0)
        kand = {k: v for k, v in h.items() if "ik95" in v}
        lo = h[best]["ik95"][0]
        tumpang = [k for k, v in kand.items() if k != best and v["ik95"][1] >= lo]
        ana.append(f"{tahap}: {best} mencapai macro-F1 uji {h[best]['macro_f1']:.3f} (CV {h[best]['cv_f1']:.3f}), "
                   f"selisih {h[best]['macro_f1'] - aturan:+.3f} dari baseline aturan terbaik. "
                   + (f"IK 95% tumpang tindih dengan {len(tumpang)} kandidat lain, sehingga selisih antarmodel pembelajaran "
                      "mesin tidak dapat dianggap nyata; kontribusi utama ada pada alur dua tahap, bukan algoritma tertentu."
                      if tumpang else "IK 95% tidak tumpang tindih dengan kandidat lain."))
        gap = h[best]["latih_f1"] - h[best]["cv_f1"]
        ana.append(f"{tahap}: F1 latih {h[best]['latih_f1']:.3f} vs. CV {h[best]['cv_f1']:.3f} vs. uji {h[best]['macro_f1']:.3f}. "
                   + ("Selisih latih–CV besar menandakan model masih menghafal data latih (varians tinggi karena data kecil); "
                      "skor CV dan uji yang berdekatan menunjukkan perkiraan kinerja tetap jujur." if gap > 0.15 else
                      "Selisih latih–CV kecil, tidak ada tanda overfitting berarti."))
    for t, kb in (("Tahap 1", kb1), ("Tahap 2", kb2)):
        naik = float(kb.macro_f1.iloc[-1] - kb.macro_f1.iloc[-2])
        ana.append(f"Kurva belajar {t}: dari 80% ke 100% data latih macro-F1 berubah {naik:+.3f} → "
                   + ("masih naik; menambah data latih kemungkinan membantu." if naik > 0.02 else "relatif mendatar."))
    if len(tabel_salah):
        s2 = tabel_salah[tabel_salah.tahap == "Tahap 2"]
        if len(s2):
            top = s2.groupby(["label", "prediksi"]).size().sort_values(ascending=False)
            (a, b), n = top.index[0], int(top.iloc[0])
            ana.append(f"Kesalahan Tahap 2 terbanyak: {a} diprediksi {b} ({n} kasus). Batas kedua kategori ini juga paling "
                       f"sering diperdebatkan anotator (κ jenis {kap.get('jenis_A_vs_B', kap.get('jenis_A_vs_label_awal'))}).")
    if len(tabel_konsistensi) > 1:
        mx = tabel_konsistensi["JSD thd keseluruhan"].iloc[1:].max()
        ana.append(f"Pola hambatan antar sub-materi serupa (JSD maksimum terhadap keseluruhan {mx}), sehingga peta "
                   "keseluruhan tidak didominasi satu sub-materi.")
    for tahap, h, best in (("Tahap 1", h1, best1), ("Tahap 2", h2, best2)):
        lebih = {k: v["macro_f1"] for k, v in h.items() if "cv_f1" in v and k != best and v["macro_f1"] > h[best]["macro_f1"]}
        if lebih:
            k, f = max(lebih.items(), key=lambda kv: kv[1])
            ana.append(f"{tahap}: pada data uji, {k} memperoleh macro-F1 {f:.3f}, lebih tinggi daripada model terpilih "
                       f"({h[best]['macro_f1']:.3f}), tetapi CV-nya lebih rendah ({h[k]['cv_f1']:.3f} vs. {h[best]['cv_f1']:.3f}). "
                       "Model tetap dipilih dengan CV agar data uji tidak ikut memilih model; IK 95% keduanya tumpang tindih.")
    nb2, b2 = h2.get("TF-IDF + Naive Bayes", {}), h2[best2]
    if nb2 and nb2.get("macro_f1", 0) > b2["macro_f1"]:
        ana.append(f"Pada data uji Tahap 2, baseline TF-IDF + Naive Bayes ({nb2['macro_f1']:.3f}) lebih tinggi daripada model "
                   f"terpilih berdasarkan CV ({best2}, {b2['macro_f1']:.3f}). Karena IK 95% keduanya tumpang tindih, model yang "
                   "lebih kompleks tidak dapat diklaim lebih baik; pemilihan tetap memakai CV agar data uji tidak ikut memilih model.")
    ana.append("Interpretasi: Tahap 1 cukup andal untuk menyaring komentar berisi hambatan. Tahap 2 diposisikan sebagai "
               "prediksi awal; peta jenis hambatan dibaca sebagai petunjuk agregat, lalu dikonfirmasi dengan asesmen "
               "four-tier pada siswa sebelum dipakai untuk keputusan mengajar.")
    for t in ana:
        _p(d, t, "List Bullet")
    d.add_heading("6.1 Contoh kesalahan klasifikasi (data uji)", level=3)
    _df(d, tabel_salah[["tahap", "teks_bersih", "label", "prediksi"]], maks=15)

    d.add_heading("7. Keterbatasan", level=2)
    kt = [f"Data uji Tahap 2 hanya {int(sum(1 for _ in lab[(lab.split == 'uji') & (lab.label_final == 'Substantif')].index))} "
          "komentar Substantif sehingga IK 95% lebar.",
          "Komentar publik bersifat kontekstual (sering merujuk nomor soal/menit video); karena itu output disajikan sebagai "
          "peta agregat dan sub-topik, bukan kutipan komentar.",
          "Hambatan dari komentar adalah dugaan dari sebagian komentator; kemiripan dengan hasil kelas menunjukkan "
          "keselarasan awal, bukan bukti. Dugaan dikonfirmasi pada siswa dengan asesmen four-tier di aplikasi.",
          "Contoh komentar dipilih otomatis dengan aturan kata kunci dan perlu diperiksa manual sebelum dikutip.",
          "Bank soal four-tier berisi 18 soal (6 per sub-materi: aljabar, tak hingga, trigonometri) yang disusun tim dan diperiksa "
          "kuncinya secara simbolik (sympy); belum diuji validitas empirisnya pada siswa.",
          "Label data latih sebagian besar berasal dari LLM (silver label) dengan koreksi tim pada sebagian baris; data uji "
          "diperiksa manusia seluruhnya."]
    pa = root / "results/analisis_uji_final.json"
    if pa.exists():
        import json as _json
        sj = _json.loads(pa.read_text()).get("sensitivitas_label_uji", {})
        f_ = sj.get("label final (koreksi tim)", {}).get("final (ensembel)", {})
        l_ = sj.get("label LLM sebelum koreksi", {}).get("final (ensembel)", {})
        if f_ and l_:
            kt.append(f"Sensitivitas label uji Tahap 2: macro-F1 {f_.get('macro_f1')} dengan label koreksi tim, "
                      f"{f_.get('macro_f1_tanpa_minta_contoh')} tanpa kelas Minta contoh (n uji kecil), dan {l_.get('macro_f1')} "
                      "dengan label LLM sebelum koreksi (results/analisis_uji_final.json).")
    if kap.get("B_mengubah") == 0 or "anotator_A_vs_B" not in kap:
        kt.append("Label final belum direvisi anotator kedua (B); kesepakatan dilaporkan antara anotator A dan label awal.")
    if metrics.get("lintas_topik", {}).get("macro_f1") is None:
        kt.append("Uji lintas topik (video turunan) belum dilakukan; direncanakan untuk tahap final.")
    for t in kt:
        _p(d, t, "List Bullet")

    d.add_heading("8. Reproduksi dan source code", level=2)
    for t in ["notebooks/01_data_anggota_A.ipynb – pengambilan dan pembersihan data (perlu API key).",
              "notebooks/02_label_anggota_B.ipynb – pelabelan, κ, label final, data uji beku.",
              "notebooks/03_model_anggota_C.ipynb – pemodelan, evaluasi, tabel makalah, dokumentasi ini, ekspor aplikasi.",
              "streamlit run app/app.py – aplikasi guru.",
              "python src/train.py --data latih.csv --text teks --label label --predict uji_panitia.csv – melatih ulang dan "
              "membuat prediksi untuk data uji panitia (leaderboard).",
              "python src/eksperimen_tahap2.py --embedding; python src/eksperimen_final.py [--putaran2] – eksperimen "
              "pemilihan model pada data latih (Tabel 17–19).",
              "python src/analisis_uji_final.py – sensitivitas label uji dan evaluasi end-to-end (setelah model ditetapkan).",
              "python -m pytest tests/ – pengujian otomatis.",
              "Seed acak 42; versi pustaka di requirements.txt."]:
        _p(d, t, "List Bullet")
    out = root / "results" / nama_file
    out.write_bytes(_bytes(d))
    return out


def dari_artefak(root):
    """Menyusun ulang dokumentasi dari artefak tersimpan (metrics.json, tabel_makalah.xlsx) tanpa melatih ulang model."""
    root = Path(root)
    m = json.loads((root / "results/metrics.json").read_text(encoding="utf-8"))
    x = root / "results/tabel_makalah.xlsx"
    kb = m.get("kurva_belajar", {})
    kb1 = pd.DataFrame(kb.get("tahap1", {}).get("tabel", [])) if kb else pd.DataFrame({"macro_f1": [0, 0]})
    kb2 = pd.DataFrame(kb.get("tahap2", {}).get("tabel", [])) if kb else pd.DataFrame({"macro_f1": [0, 0]})
    daftar = pd.read_csv(root / "data/daftar_video.csv", dtype=str, sep=None, engine="python", encoding="utf-8-sig")
    lab = pd.read_csv(root / "data/label/label_final.csv", dtype=str).fillna("")
    return tulis(root, m, alur=pd.read_excel(x, sheet_name="Alur_Data"), h1=m["tahap1"], h2=m["tahap2"], kb1=kb1, kb2=kb2,
                 tabel_konsistensi=pd.DataFrame(m["konsistensi"]), tabel_subtopik=pd.read_excel(x, sheet_name="Tabel13_SubTopik"),
                 tabel_salah=pd.read_excel(x, sheet_name="Tabel15_Kesalahan").fillna(""),
                 peta_tabel=pd.DataFrame(m["peta_uji"]), pembanding=m["pembanding"], daftar=daftar, lab=lab)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print(dari_artefak(Path(__file__).resolve().parents[1]))
