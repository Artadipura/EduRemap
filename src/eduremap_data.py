"""Pengambilan komentar melalui YouTube Data API v3 (jalur resmi, bukan scraping)."""
import re
import time

import pandas as pd
import requests

BASE = "https://www.googleapis.com/youtube/v3"


KOLOM_INFO = ["video_id", "judul", "kanal", "jumlah_komentar", "durasi_detik"]


def durasi_detik(iso):
    """Mengubah durasi ISO 8601 (misalnya PT12M5S) menjadi detik; 0 jika tidak diketahui."""
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", str(iso or ""))
    if not m:
        return 0
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


def ekstrak_id(teks):
    """Menerima ID video atau link YouTube (watch?v=, youtu.be/, shorts/, live/, dengan &list=) dan mengembalikan ID-nya."""
    t = str(teks).strip()
    m = re.search(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([A-Za-z0-9_-]{11})", t)
    if m:
        return m.group(1)
    return t if re.fullmatch(r"[A-Za-z0-9_-]{11}", t) else ""


def baca_daftar(path):
    """Membaca daftar_video.csv dengan aman: pemisah koma atau titik koma (Excel Indonesia), BOM, link penuh."""
    df = pd.read_csv(path, dtype=str, sep=None, engine="python", encoding="utf-8-sig").fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    if "video_id" not in df.columns:
        raise ValueError(f"Kolom 'video_id' tidak ditemukan. Kolom yang terbaca: {list(df.columns)}")
    df["video_id"] = df["video_id"].map(ekstrak_id)
    if "topik" not in df.columns:
        df["topik"] = "limit"
    df["topik"] = df["topik"].str.strip().str.lower().replace("", "limit")
    df = df[df["video_id"] != ""].drop_duplicates("video_id").reset_index(drop=True)
    return df


def cek_video(ids, api_key):
    """Mengambil judul, kanal, dan jumlah komentar. Video dengan komentar nonaktif bernilai 0."""
    rows = []
    ids = [i.strip() for i in ids if str(i).strip()]
    if not ids:
        raise ValueError("Daftar video kosong. Isi data/daftar_video.csv, simpan, lalu jalankan ulang sel sebelumnya.")
    if not api_key or api_key.startswith("ISI_"):
        raise ValueError("API_KEY belum diisi dengan API key asli dari Google Cloud.")
    for i in range(0, len(ids), 50):
        r = requests.get(f"{BASE}/videos", params={
            "part": "snippet,statistics,contentDetails", "id": ",".join(ids[i:i + 50]), "key": api_key}, timeout=30).json()
        if "error" in r:
            raise RuntimeError(r["error"].get("message", str(r["error"])))
        for it in r.get("items", []):
            rows.append({
                "video_id": it["id"],
                "judul": it["snippet"]["title"],
                "kanal": it["snippet"]["channelTitle"],
                "jumlah_komentar": int(it.get("statistics", {}).get("commentCount", 0)),
                "durasi_detik": durasi_detik(it.get("contentDetails", {}).get("duration")),
            })
    ditemukan = {r["video_id"] for r in rows}
    for vid in ids:
        if vid not in ditemukan:
            rows.append({"video_id": vid, "judul": "(tidak ditemukan)", "kanal": "", "jumlah_komentar": 0, "durasi_detik": 0})
    return pd.DataFrame(rows, columns=KOLOM_INFO)


def ambil_komentar(video_id, api_key, maks=1000, jeda=0.2, dengan_balasan=False):
    """Mengambil komentar tingkat atas sebuah video, maksimal `maks` komentar utama.

    dengan_balasan=True ikut mengambil balasan yang disertakan API (maksimal 5 per utas) tanpa biaya kuota tambahan.
    """
    hasil, token, n_utama = [], None, 0
    while True:
        p = {"part": "snippet,replies" if dengan_balasan else "snippet", "videoId": video_id, "maxResults": 100,
             "textFormat": "plainText", "key": api_key}
        if token:
            p["pageToken"] = token
        r = requests.get(f"{BASE}/commentThreads", params=p, timeout=30).json()
        if "error" in r:
            print(f"[{video_id}] dilewati: {r['error'].get('message', r['error'])}")
            break
        for it in r.get("items", []):
            if n_utama >= maks:
                break
            s = it["snippet"]["topLevelComment"]["snippet"]
            hasil.append({"video_id": video_id, "comment_id": it["id"], "parent_id": "",
                          "teks": s.get("textDisplay", ""), "tanggal": s.get("publishedAt", "")})
            n_utama += 1
            if dengan_balasan:
                for rp in it.get("replies", {}).get("comments", []):
                    rs = rp["snippet"]
                    hasil.append({"video_id": video_id, "comment_id": rp["id"], "parent_id": it["id"],
                                  "teks": rs.get("textDisplay", ""), "tanggal": rs.get("publishedAt", "")})
        token = r.get("nextPageToken")
        if not token or n_utama >= maks:
            break
        time.sleep(jeda)
    return hasil


def ambil_banyak(video_ids, api_key, maks_per_video=1000, dengan_balasan=False):
    """Mengambil komentar dari beberapa video sekaligus beserta log pengambilannya."""
    semua, log = [], []
    for vid in video_ids:
        k = ambil_komentar(vid, api_key, maks=maks_per_video, dengan_balasan=dengan_balasan)
        semua += k
        log.append({"video_id": vid, "jumlah": len(k), "diambil": pd.Timestamp.now().isoformat(timespec="seconds")})
        print(f"{vid}: {len(k)} komentar")
    kolom = ["video_id", "comment_id", "parent_id", "teks", "tanggal"]
    return pd.DataFrame(semua, columns=kolom), pd.DataFrame(log)


def pilot_komentar(ids, api_key, n=100):
    """Cek cepat kualitas komentar: ambil <= n komentar teratas per video (1 unit kuota per video),
    lalu hitung berapa yang memuat ciri pertanyaan/kebingungan (kata kunci baseline Tahap 1).

    Hasilnya hanya perkiraan untuk memilih video, bukan label penelitian.
    """
    from eduremap_ml import KUNCI_T1, bersih
    rows = []
    for vid in ids:
        k = ambil_komentar(vid, api_key, maks=n, jeda=0)
        teks = pd.Series([bersih(x["teks"]) for x in k], dtype="object")
        n_tanya = int(teks.str.contains(KUNCI_T1, regex=True).sum()) if len(teks) else 0
        contoh = teks[teks.str.contains(KUNCI_T1, regex=True)].head(3).tolist() if len(teks) else []
        rows.append({"video_id": vid, "sampel": len(k), "berciri_pertanyaan": n_tanya,
                     "persen_pertanyaan": round(100 * n_tanya / len(k), 1) if k else 0.0,
                     "contoh": " | ".join(contoh)})
    return pd.DataFrame(rows, columns=["video_id", "sampel", "berciri_pertanyaan", "persen_pertanyaan", "contoh"])


def cari_video(kata_kunci, api_key, per_kunci=50, wilayah="ID", bahasa="id"):
    """Mencari video lewat search.list (1 panggilan per kata kunci, jatah 100 pencarian/hari)."""
    rows = []
    for q in kata_kunci:
        r = requests.get(f"{BASE}/search", params={
            "part": "snippet", "q": q, "type": "video", "maxResults": min(per_kunci, 50),
            "regionCode": wilayah, "relevanceLanguage": bahasa, "order": "relevance", "key": api_key}, timeout=30).json()
        if "error" in r:
            raise RuntimeError(f"Pencarian '{q}' gagal: {r['error'].get('message', r['error'])}")
        for it in r.get("items", []):
            vid = it.get("id", {}).get("videoId")
            if vid:
                rows.append({"video_id": vid, "judul_cari": it["snippet"].get("title", ""),
                             "kanal_cari": it["snippet"].get("channelTitle", ""), "kata_kunci": q})
        print(f"'{q}': {len(r.get('items', []))} video")
    df = pd.DataFrame(rows, columns=["video_id", "judul_cari", "kanal_cari", "kata_kunci"])
    return df.drop_duplicates("video_id").reset_index(drop=True)


def pilih_terbaik(kualitas, n=25, maks_per_kanal=3, min_komentar=50, min_persen=5.0):
    """Memilih video dengan perkiraan komentar substantif terbanyak, maksimal maks_per_kanal per kanal."""
    k = kualitas[(kualitas["jumlah_komentar"] >= min_komentar) & (kualitas["persen_pertanyaan"] >= min_persen)]
    k = k.sort_values("perkiraan_substantif", ascending=False)
    terpilih, per_kanal = [], {}
    for _, r in k.iterrows():
        if per_kanal.get(r["kanal"], 0) >= maks_per_kanal:
            continue
        terpilih.append(r)
        per_kanal[r["kanal"]] = per_kanal.get(r["kanal"], 0) + 1
        if len(terpilih) >= n:
            break
    return pd.DataFrame(terpilih).reset_index(drop=True) if terpilih else k.head(0)
