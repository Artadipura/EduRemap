"""Aplikasi Streamlit EduRemap untuk guru: peta hambatan, asesmen four-tier, diagnosis kelas, dan tindak lanjut."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))

from asesmen import (KATEGORI_DIAGNOSIS, kekuatan_bukti, peta_hambatan, perbandingan_kelas, pilih_soal,
                     prioritas_diagnosis, soal_untuk_materi)
from diagnosis import diagnosa, muat_bank, ringkasan, validasi
from dokumen import kunci_panduan, lembar_soal, rencana_tindak_lanjut, ringkasan_persiapan
from peta import contoh_mandiri, pemantik_terpilih, perkaya, saring, sebaran_subtopik
from template_excel import baca_template, buat_template

st.set_page_config(page_title="EduRemap", page_icon="📐", layout="wide")
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
BIRU, ORANYE, ABU = "#2E6DB4", "#D98C2B", "#555555"


@st.cache_data
def muat_data():
    bank, by_id = muat_bank(APP / "bank_soal.json")
    # predictions.csv berisi komentar asli dan tidak dipublikasikan, jadi repo publik memakai contoh_data.csv.
    sumber = APP / "predictions.csv"
    if not sumber.exists():
        sumber = APP / "contoh_data.csv"
    pred = pd.read_csv(sumber, dtype={"tahap2": "object"})
    pd_daftar = ROOT / "data" / "daftar_video.csv"
    daftar = pd.read_csv(pd_daftar, dtype=str, sep=None, engine="python", encoding="utf-8-sig") if pd_daftar.exists() else None
    pred = perkaya(pred.fillna({"tahap2": ""}), daftar)
    if daftar is not None and "judul" in daftar:
        pred = pred.merge(daftar[["video_id", "judul", "kanal"]].drop_duplicates("video_id"), on="video_id", how="left")
    metrik = json.loads((APP / "metrics.json").read_text(encoding="utf-8"))
    return bank, by_id, pred, metrik


@st.cache_resource
def muat_model():
    import joblib
    import eduremap_ml as ml
    for folder, attr in ((ROOT / "model" / "labse", "NAMA_EMBEDDING"), (ROOT / "model" / "indobert-base-p1", "NAMA_INDOBERT")):
        if folder.is_dir():
            setattr(ml, attr, str(folder))
    return joblib.load(APP / "model_t1.joblib"), joblib.load(APP / "model_t2.joblib")


bank, by_id, pred_semua, metrik = muat_data()
meta = bank["meta"]

st.sidebar.title("📐 EduRemap")
st.sidebar.caption("Pemetaan hambatan pemahaman limit fungsi dari komentar video pembelajaran")
menu = st.sidebar.radio("Menu", ["1. Persiapan Mengajar", "2. Buat Asesmen", "3. Hasil Kelas",
                                 "4. Tindak Lanjut", "5. Bukti Model"])
st.sidebar.divider()
hit = pred_semua.groupby("sub_materi").agg(video=("video_id", "nunique"), komentar=("video_id", "size"))
opsi = ["Semua"] + [x for x in ["Aljabar", "Trigonometri", "Tak hingga", "Campuran"] if x in hit.index]
materi = st.sidebar.selectbox("Materi yang akan diajarkan", opsi, key="materi",
                              format_func=lambda x: "Semua sub-materi limit" if x == "Semua"
                              else f"Limit {x.lower()} ({hit.loc[x, 'video']} video)")
st.sidebar.markdown("**Materi:** Limit Fungsi (kelas XI)")
pred = saring(pred_semua, materi)
peta = peta_hambatan(pred)
prioritas = prioritas_diagnosis(pred)
urut_st = {k: [x for x in sebaran_subtopik(pred, k).index if x != "Lainnya"] for k in KATEGORI_DIAGNOSIS}
if not (APP / "predictions.csv").exists():
    st.info("Komentar di aplikasi ini berasal dari `app/contoh_data.csv` (komentar rekaan). Korpus komentar asli "
            "tidak dipublikasikan. Metrik di menu Bukti Model tetap hasil penelitian.")
if metrik.get("contoh"):
    st.warning("⚠️ **DATA CONTOH.** Model, komentar, dan angka di aplikasi ini berasal dari data sintetis untuk "
               "uji coba. Jalankan notebook 03 untuk menggantinya dengan hasil penelitian asli.")


def grafik_batang(seri, judul_x, warna=BIRU, tinggi=44):
    import altair as alt
    df = seri.rename_axis("Kategori").reset_index(name="Jumlah")
    df["Label"] = df["Jumlah"].astype(int).astype(str) + " (" + (df["Jumlah"] / max(df["Jumlah"].sum(), 1) * 100).round(0).astype(int).astype(str) + "%)"
    dasar = alt.Chart(df).encode(y=alt.Y("Kategori:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)))
    return (dasar.mark_bar(color=warna, cornerRadiusEnd=4).encode(x=alt.X("Jumlah:Q", title=judul_x),
                                                                   tooltip=["Kategori", "Jumlah"])
            + dasar.mark_text(align="left", dx=4).encode(x="Jumlah:Q", text="Label:N")).properties(height=tinggi * len(df) + 20)


if menu.startswith("1"):
    import altair as alt
    st.title("Persiapan Mengajar")
    st.write("Hambatan yang paling sering diungkapkan siswa di komentar video pembelajaran "
             + ("limit fungsi." if materi == "Semua" else f"**limit {materi.lower()}**."))
    n_all, n_sub = len(pred), int((pred["tahap1"] == "Substantif").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Video", int(pred["video_id"].nunique()))
    c2.metric("Komentar dianalisis", f"{n_all:,}".replace(",", "."))
    c3.metric("Komentar berisi hambatan", f"{n_sub:,}".replace(",", "."), f"{n_sub / max(n_all, 1) * 100:.0f}% dari total")
    c4.metric("Hambatan teratas", peta.index[0] if len(peta) else "–")
    if n_sub < 30:
        st.warning(f"Komentar hambatan untuk sub-materi ini baru {n_sub}. Peta di bawah masih kasar; "
                   "bandingkan dengan pilihan **Semua sub-materi limit**.")

    f2 = metrik.get("tahap2", {}).get(metrik.get("terbaik", {}).get("tahap2", ""), {}).get("macro_f1")
    st.caption("Penyaringan komentar (Tahap 1) cukup andal; jenis hambatan (Tahap 2) adalah **prediksi awal**"
               + (f" (macro-F1 uji {f2:.2f})" if isinstance(f2, (int, float)) else "")
               + ". Peta ini menunjukkan pola umum, bukan label pasti per komentar.")
    st.subheader("1 · Prioritas hambatan")
    st.altair_chart(grafik_batang(peta, "Jumlah komentar"), width="stretch")
    if "tahap2_jelas" in pred.columns:
        n_bj = int(((pred["tahap1"] == "Substantif") & ~pred["tahap2_jelas"].astype(str).str.lower().isin(["true", "1"])).sum())
        if n_bj:
            st.caption(f"{n_bj} komentar hambatan berkeyakinan rendah ditandai **Belum jelas** dan tidak dihitung ke kategori mana pun.")
    pk = metrik.get("tahap2", {}).get(metrik.get("terbaik", {}).get("tahap2", ""), {}).get("per_kelas", {})
    sub = pred[pred["tahap1"] == "Substantif"]
    bukti = []
    for k in peta.index:
        g = sub[sub["tahap2"] == k]
        f1k = pk.get(k, {}).get("f1")
        bukti.append({"Kategori": k, "Komentar": int(peta[k]), "Video": int(g["video_id"].nunique()),
                      "F1 model (data uji)": f1k if f1k is not None else "–",
                      "Kekuatan bukti": kekuatan_bukti(int(peta[k]), int(g["video_id"].nunique()), f1k)})
    with st.expander("Seberapa kuat buktinya? (jumlah komentar, sebaran video, dan keandalan model per kategori)"):
        st.dataframe(pd.DataFrame(bukti), hide_index=True, width="stretch")
        st.caption("Kuat: ≥ 50 komentar dari ≥ 5 video dan F1 kelas ≥ 0,6 · Sedang: ≥ 15 komentar dari ≥ 3 video · "
                   "Terbatas: selain itu atau F1 kelas < 0,4. Bukti dari komentar tetap dugaan awal, bukan diagnosis siswa.")
        kol = [c for c in ["tahap2", "subtopik", "teks_bersih", "judul", "kanal", "video_id", "comment_id"] if c in sub.columns]
        unduh = sub[sub["tahap2"].isin(peta.index)][kol].rename(columns={"tahap2": "kategori", "teks_bersih": "komentar"})
        if "comment_id" in unduh:
            unduh["tautan"] = "https://www.youtube.com/watch?v=" + unduh["video_id"] + "&lc=" + unduh["comment_id"]
        st.download_button("⬇️ Unduh semua komentar pendukung (CSV, dengan tautan ke komentar asli)",
                           unduh.to_csv(index=False).encode("utf-8-sig"), "Bukti_Komentar_EduRemap.csv", "text/csv")

    st.subheader("2 · Bagian materi yang paling sering dikeluhkan")
    st.caption("Sub-topik dihitung dari istilah yang disebut siswa di komentar (misalnya “sekawan”, “faktor”, “cos”), "
               "sehingga tetap bermakna walaupun komentarnya merujuk nomor soal di video.")
    contoh, subtop = {}, {}
    kolom = st.columns(2)
    for i, k in enumerate(peta.index):
        st_k = sebaran_subtopik(pred, k)
        subtop[k] = st_k
        utama = next((x for x in st_k.index if x != "Lainnya"), None)
        contoh[k] = contoh_mandiri(pred, k, 3, utama)
        with kolom[i % 2].container(border=True):
            st.markdown(f"**{k}** · {int(peta[k])} komentar")
            st.caption(meta["deskripsi"].get(k, ""))
            tampil = st_k.drop("Lainnya", errors="ignore").head(5)
            if len(tampil):
                st.altair_chart(grafik_batang(tampil, "Komentar", ORANYE, 34), width="stretch")
                lain = int(st_k.get("Lainnya", 0))
                if lain:
                    st.caption(f"{lain} komentar ({lain / max(int(st_k.sum()), 1) * 100:.0f}%) tidak menyebut istilah "
                               "spesifik (misalnya hanya “nomor 3 kok begitu?”) sehingga tidak dimasukkan ke grafik sub-topik.")
            saran = meta["saran_persiapan"].get(k, "")
            if utama and utama in meta.get("saran_subtopik", {}):
                saran += f" **Fokus utama – {utama}:** {meta['saran_subtopik'][utama]}"
            st.markdown(f"**Saran persiapan:** {saran}")
            if contoh[k]:
                with st.expander("Contoh ungkapan siswa (dipilih otomatis, periksa sebelum dikutip)"):
                    for t in contoh[k]:
                        st.markdown(f"> {t}")

    st.subheader("3 · Pertanyaan pemantik untuk apersepsi")
    st.caption("Dipilih dari kumpulan pemantik per sub-topik, mengikuti sub-topik yang paling sering muncul.")
    pm = pemantik_terpilih(pred, prioritas, meta)
    for i, t in enumerate(pm, 1):
        st.markdown(f"{i}. {t}")
    st.download_button("⬇️ Unduh Ringkasan Persiapan (Word)",
                       ringkasan_persiapan(peta, contoh, pm, meta, subtopik=subtop, sub_materi=materi),
                       "Ringkasan_Persiapan_EduRemap.docx", DOCX)

    pu = metrik.get("peta_uji")
    if pu and not metrik.get("contoh"):
        st.subheader("Mengapa komentar perlu disaring dulu?")
        st.caption("Peta hambatan pada data uji berlabel: label manusia vs. EduRemap vs. kata kunci tanpa penyaringan.")
        dfu = pd.DataFrame(pu).rename_axis("Kategori").reset_index().melt("Kategori", var_name="Sumber", value_name="Persen")
        dfu["Sumber"] = dfu["Sumber"].str.replace(" (%)", "", regex=False)
        urut = ["Label manusia", "EduRemap", "Kata kunci mentah"]
        st.altair_chart(alt.Chart(dfu).mark_bar().encode(
            y=alt.Y("Sumber:N", sort=urut, title=None, axis=None), x=alt.X("Persen:Q", title="% komentar hambatan"),
            color=alt.Color("Sumber:N", sort=urut, scale=alt.Scale(range=[ABU, BIRU, ORANYE]),
                            legend=alt.Legend(orient="top", title=None)),
            row=alt.Row("Kategori:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            tooltip=["Kategori", "Sumber", "Persen"]).properties(height=60, width=620))
        j = metrik.get("jsd", {})
        st.caption(f"Tanpa penyaringan (kata kunci mentah) JSD = {j.get('Kata kunci mentah', '–')}; dengan alur dua tahap "
                   f"EduRemap JSD = {j.get('EduRemap', '–')}. JSD 0 = identik dengan label manusia, 1 = berbeda total.")
    st.info("Hambatan di atas masih berupa dugaan dari komentar publik dan perlu dikonfirmasi pada siswa melalui menu "
            "**2. Buat Asesmen**.")

elif menu.startswith("2"):
    st.title("Buat Asesmen Diagnostik Four-Tier")
    st.write("Setiap soal menanyakan **jawaban, keyakinan, alasan, dan keyakinan alasan**, sehingga siswa yang "
             "menjawab benar secara kebetulan dapat terdeteksi.")
    kumpulan = soal_untuk_materi(bank["soal"], materi)
    st.caption("Kumpulan soal: " + (f"limit {materi.lower()}" if materi in ("Aljabar", "Tak hingga", "Trigonometri")
                                     else "seluruh sub-materi (aljabar, tak hingga, trigonometri)")
               + f" ({len(kumpulan)} soal, 2 per kategori untuk setiap sub-materi). Ganti pilihan materi di panel kiri.")
    if not kumpulan:
        st.warning("Belum ada soal untuk materi ini di bank soal. Pilih materi lain.")
        st.stop()
    opsi_n = [n for n in (6, 8) if n <= len(kumpulan)]
    n = st.radio("Jumlah soal", opsi_n, index=len(opsi_n) - 1, horizontal=True,
                 help="6 soal ≈ 15 menit, 8 soal ≈ 20 menit. Setiap kategori mendapat minimal dua soal.")
    st.markdown("**Urutan prioritas dari komentar:** " + " → ".join(prioritas))
    soal = pilih_soal(kumpulan, prioritas, n, urut_st, meta.get("subtopik_soal"))
    st.session_state["id_soal"] = [s["id"] for s in soal]
    tampil_kunci = st.toggle("Tampilkan kunci (khusus guru)")
    for i, s in enumerate(soal, 1):
        st_soal = meta.get("subtopik_soal", {}).get(s["id"], "")
        with st.expander(f"Soal {i} · {s['kategori']}" + (f" · {st_soal}" if st_soal else "")):
            if s.get("indikator"):
                st.caption(f"Indikator: {s['indikator']}")
            st.markdown(f"**{s['teks']}**")
            st.write("   ".join(f"{h}. {t}" for h, t in s["pilihan"].items()))
            st.markdown("*Alasan:*")
            for h, t in s["alasan"].items():
                tag = ""
                if tampil_kunci:
                    tag = " ✅" if h == s["kunci_alasan"] else f" → *{s['tag_alasan'].get(h, '')}*"
                st.markdown(f"- {h}. {t}{tag}")
            if tampil_kunci:
                st.success(f"Kunci jawaban: {s['kunci']} · Kunci alasan: {s['kunci_alasan']}")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Lembar Soal Siswa (Word)", lembar_soal(soal), "Lembar_Soal_Limit.docx", DOCX)
    c2.download_button("⬇️ Kunci & Panduan Guru (Word)", kunci_panduan(soal, meta), "Kunci_Panduan_Guru.docx", DOCX)
    c3.download_button("⬇️ Template Excel Jawaban", buat_template(st.session_state["id_soal"]),
                       f"Template_Jawaban_{n}soal.xlsx", XLSX)
    st.caption("Setelah siswa mengerjakan, salin jawaban mereka ke template Excel (semua sel berdropdown), "
               "lalu unggah di menu 3.")

elif menu.startswith("3"):
    st.title("Hasil Kelas")
    with st.expander("Cara jawaban siswa ditafsirkan"):
        st.markdown(
            "| Jawaban | Alasan | Yakin keduanya? | Status per soal |\n|---|---|---|---|\n"
            "| Benar | Benar | Ya | Paham |\n| Benar | Benar | Ada yang tidak | Paham, belum yakin |\n"
            "| Benar | Salah | – | Benar kebetulan (hambatan = tag alasan) |\n| Salah | Salah | Ya | Miskonsepsi (hambatan = tag alasan) |\n"
            "| Salah | Salah | Ada yang tidak | Belum tahu |\n| Salah | Benar | – | Salah prosedur/ceroboh (Ketelitian) |")
        st.caption("Pengelompokan siswa: menjawab < 75% soal → Data belum cukup · semua yang dijawab Paham → Siap (pengayaan) · "
                   "Belum tahu ≥ separuh → ajar ulang dasar · tag sama ≥ 2 kali → Hambatan <tag> · tag hanya sekali → "
                   "Perlu observasi. Satu jawaban salah tidak dijadikan kesimpulan penyebab kesulitan.")
    f = st.file_uploader("Unggah template Excel yang sudah diisi", type=["xlsx"])
    sim = ROOT / "data" / "simulasi_30_siswa.xlsx"
    pakai_sim = sim.exists() and st.button("Pakai data simulasi 30 siswa (untuk demo)")
    sumber = f if f is not None else (sim if pakai_sim else None)
    if sumber is not None:
        try:
            df, ids = baca_template(sumber)
        except Exception as e:
            st.error(str(e))
            st.stop()
        tak_dikenal = [i for i in ids if i not in by_id]
        if tak_dikenal:
            st.error(f"ID soal tidak ada di bank soal: {', '.join(tak_dikenal)}. Unduh ulang template dari menu 2.")
            st.stop()
        if df.empty:
            st.error("Belum ada nama siswa yang diisi di sheet Jawaban.")
            st.stop()
        pesan = validasi(df, len(ids))
        if pesan:
            st.error("Perbaiki isian berikut lalu unggah ulang:")
            for p in pesan[:20]:
                st.write("•", p)
            st.stop()
        st.session_state["hasil"] = diagnosa(df, ids, by_id, prioritas)
        st.session_state["sumber"] = "simulasi" if f is None else "unggahan"
    if "hasil" in st.session_state:
        h = st.session_state["hasil"]
        r = ringkasan(h)
        if st.session_state.get("sumber") == "simulasi":
            st.caption("Menampilkan data simulasi.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jumlah siswa", r["jumlah_siswa"])
        c2.metric("Paham menurut PG biasa", r["paham_pg_biasa"])
        c3.metric("Paham menurut four-tier", r["paham_four_tier"])
        c4.metric("Siswa 'benar kebetulan'", r["siswa_dengan_benar_kebetulan"])
        if r["siswa_dengan_benar_kebetulan"]:
            st.warning(f"**{r['siswa_dengan_benar_kebetulan']} siswa** setidaknya sekali menjawab benar tetapi "
                       "alasannya salah. Dengan pilihan ganda biasa, jawaban mereka dianggap paham.")
        st.dataframe(h.drop(columns=["_tags", "_status"]), hide_index=True, width="stretch")
        st.download_button("⬇️ Unduh tabel hasil (CSV)", h.drop(columns=["_tags", "_status"]).to_csv(index=False),
                           "Hasil_Diagnosis.csv", "text/csv")
        st.info("Lanjut ke menu **4. Tindak Lanjut** untuk pengelompokan dan rencana pembelajaran.")
    elif f is None:
        st.caption("Belum ada data. Unggah file atau pakai data simulasi.")

elif menu.startswith("4"):
    st.title("Tindak Lanjut Pembelajaran Berdiferensiasi")
    if "hasil" not in st.session_state:
        st.info("Belum ada hasil kelas. Unggah jawaban siswa di menu **3. Hasil Kelas** terlebih dahulu.")
        st.stop()
    h = st.session_state["hasil"]
    r = ringkasan(h)
    st.subheader("Dugaan dari komentar vs. temuan di kelas")
    import altair as alt
    dfk = perbandingan_kelas(pred, h).rename_axis("Kategori").reset_index().melt(
        "Kategori", var_name="Sumber", value_name="Persen")
    st.altair_chart(alt.Chart(dfk).mark_bar().encode(
        y=alt.Y("Sumber:N", title=None, axis=None), x=alt.X("Persen:Q", title="%"),
        color=alt.Color("Sumber:N", scale=alt.Scale(range=["#2E6DB4", "#D98C2B"]), legend=alt.Legend(orient="top", title=None)),
        row=alt.Row("Kategori:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        tooltip=["Kategori", "Sumber", "Persen"]).properties(height=50), width="stretch")
    st.caption("Persentase kategori hambatan. Pola yang mirip menunjukkan keselarasan awal antara dugaan dari komentar "
               "dan kondisi kelas. Kemiripan ini mendukung dugaan, bukan membuktikannya. Bila polanya berbeda, kelas punya "
               "kebutuhan sendiri dan hasil asesmen kelas yang dipakai.")
    st.subheader("Kelompok siswa")
    urutan = ["Hambatan Konsep", "Hambatan Prosedur", "Hambatan Prasyarat", "Hambatan Ketelitian",
              "Belum tahu (ajar ulang dasar)", "Perlu observasi", "Data belum cukup", "Siap (pengayaan)"]
    kel = sorted(h["Kelompok"].unique(), key=lambda k: urutan.index(k) if k in urutan else 99)
    kolom = st.columns(2)
    for i, k in enumerate(kel):
        g = h[h["Kelompok"] == k]
        with kolom[i % 2].container(border=True):
            st.markdown(f"**{k}** · {len(g)} siswa")
            st.write(", ".join(g["Nama"]))
            st.caption(meta["tindakan_kelompok"].get(k, ""))
            if "Dasar kesimpulan" in g:
                with st.expander("Dasar kesimpulan per siswa"):
                    st.dataframe(g[["Nama", "Soal dijawab", "Dasar kesimpulan"]], hide_index=True, width="stretch")
    st.download_button("⬇️ Unduh Rencana Tindak Lanjut (Word)", rencana_tindak_lanjut(h, meta, r),
                       "Rencana_Tindak_Lanjut.docx", DOCX)

else:
    import eduremap_ml as ml
    st.title("Bukti Model")
    d = metrik.get("data", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Komentar", d.get("komentar_mentah", "–"))
    c2.metric("Video", d.get("video", "–"))
    c3.metric("Komentar berlabel", d.get("berlabel", "–"))
    k = metrik.get("kappa", {})
    if "anotator_A_vs_B" in k:
        c4.metric("Cohen's κ (A vs B)", k["anotator_A_vs_B"])
    else:
        c4.metric("Cohen's κ (A vs label awal)", k.get("A_vs_label_awal", "–"))

    st.subheader("Uji langsung")
    teks = st.text_input("Ketik komentar", placeholder="contoh: kenapa harus dikali sekawan dulu kak?")
    if teks:
        try:
            m1, m2 = muat_model()
            x = [ml.bersih(teks)]
            t1 = m1.predict(x)[0]
            st.markdown(f"**Tahap 1:** {t1}")
            if t1 == "Substantif":
                st.markdown(f"**Tahap 2:** {m2.predict(x)[0]}")
        except Exception as e:
            st.error(f"Model gagal dimuat: {e}")

    for tahap, judul in (("tahap1", "Tahap 1 – Substantif vs. Noise"), ("tahap2", "Tahap 2 – Jenis Hambatan")):
        if tahap in metrik:
            st.subheader(judul)
            st.dataframe(ml.tabel_hasil(metrik[tahap]), hide_index=True, width="stretch")
            st.caption(f"Model terbaik: **{metrik.get('terbaik', {}).get(tahap, '–')}** (dipilih berdasarkan macro-F1 "
                       "validasi silang berkelompok per video pada data latih; data uji hanya untuk pelaporan)."
                       + (" Hasil Tahap 2 adalah prediksi awal: IK 95% lebar dan selisih antarmodel tidak nyata."
                          if tahap == "tahap2" else ""))
            of = ml.tabel_overfitting(metrik[tahap])
            if len(of):
                with st.expander("Cek overfitting: skor latih vs. validasi silang vs. uji"):
                    st.dataframe(of, hide_index=True, width="stretch")
                    st.caption("F1 latih mendekati 1 wajar untuk TF-IDF berdimensi tinggi. Yang diperiksa adalah selisih F1 CV "
                               "dan F1 uji: selisih kecil berarti model tidak hanya cocok dengan data latih.")
            gb = APP / "gambar" / f"cm_{tahap}.png"
            if gb.exists():
                st.image(str(gb), caption=f"Confusion matrix {judul}", width=420)
    ruj = metrik.get("rujukan_manusia") or {}
    if ruj:
        st.info(f"Rujukan: kesepakatan anotator manusia A dengan label acuan = macro-F1 {ruj.get('tahap1_macro_f1_A_vs_label')} "
                f"(relevansi) dan {ruj.get('tahap2_macro_f1_A_vs_label')} (jenis hambatan, κ = {ruj.get('tahap2_kappa')}). "
                "Skor model pada jenis hambatan sebaiknya dibaca terhadap batas konsistensi label ini.")
    with st.expander("Skor per kelas, accuracy, dan F1 berbobot (data uji)"):
        st.dataframe(ml.tabel_per_kelas({"Tahap 1": metrik.get("tahap1", {}), "Tahap 2": metrik.get("tahap2", {})}),
                     hide_index=True, width="stretch")
    pe = ROOT / "results" / "eksperimen_tahap2_cv.csv"
    if pe.exists():
        with st.expander("Semua pendekatan Tahap 2 yang dicoba (validasi silang berkelompok per video, data latih saja)"):
            st.dataframe(pd.read_csv(pe).sort_values("Macro-F1 CV", ascending=False), hide_index=True, width="stretch")
    kb = APP / "gambar" / "kurva_belajar.png"
    if kb.exists():
        st.subheader("Kurva belajar")
        st.image(str(kb), width=520, caption="Macro-F1 data uji vs. jumlah data latih. Garis mendatar = tambah data latih tidak banyak membantu.")
    if "pembanding" in metrik:
        st.subheader("Perbandingan dengan pendekatan sebelumnya (kelas Substantif)")
        st.dataframe(pd.DataFrame(metrik["pembanding"]).T, width="stretch")
    if "jsd" in metrik:
        st.subheader("Kesesuaian peta hambatan (JSD, makin kecil makin baik)")
        st.dataframe(pd.Series(metrik["jsd"], name="JSD").to_frame(), width="stretch")
    if metrik.get("konsistensi"):
        st.subheader("Konsistensi peta lintas sub-materi")
        st.dataframe(pd.DataFrame(metrik["konsistensi"]), hide_index=True, width="stretch")
        st.caption("Sebaran kategori (%) per sub-materi limit. JSD kecil = pola hambatan serupa dengan keseluruhan.")
    lt = metrik.get("lintas_topik", {}).get("macro_f1")
    if lt is not None:
        st.metric("Macro-F1 Tahap 1 pada video turunan (lintas topik)", lt)
