"""Menyelaraskan berkas turunan dengan sumber kebenaran.

Sumber kebenaran:
  data/clean/komentar_bersih.csv   korpus penelitian (4.071 komentar, 30 video, pengambilan ulang tim); korpus versi
                                   sebelumnya (4.131 / 42 video) hanya diarsipkan di data/clean/arsip/ dan tidak dipakai
  data/pembagian_video.json        video uji / latih / turunan
  data/label/label_kerja_B.xlsx    label (diolah notebook 02 menjadi label_final.csv)

Berkas turunan yang ditulis ulang dari sumber di atas:
  kolom split di komentar_bersih.csv, komentar_bersih_latih.csv, komentar_bersih_uji.csv,
  serta komentar_mentah_latih.csv / komentar_mentah_uji.csv (bila berkas mentah ada).
"""
import json
from pathlib import Path

import pandas as pd


def split_video(video_id, pv):
    if video_id in set(pv.get("uji", [])):
        return "uji"
    if video_id in set(pv.get("turunan", [])):
        return "turunan"
    return "latih"


def sinkron(root):
    root = Path(root)
    pv = json.loads((root / "data/pembagian_video.json").read_text())
    pk = root / "data/clean/komentar_bersih.csv"
    k = pd.read_csv(pk, dtype=str).drop_duplicates("comment_id")
    k["split"] = k["video_id"].map(lambda v: split_video(v, pv))
    k.to_csv(pk, index=False)
    for nama in ("latih", "uji"):
        k[k.split == nama].to_csv(root / f"data/clean/komentar_bersih_{nama}.csv", index=False)
    mentah = [root / f"data/raw/komentar_mentah_{n}.csv" for n in ("latih", "uji")]
    arsip = sorted((root / "data/raw/arsip").glob("putaran*_mentah_*.csv"))
    sumber = arsip if arsip else [p for p in mentah if p.exists()]
    if sumber:
        m = pd.concat([pd.read_csv(p, dtype=str) for p in sumber]).drop_duplicates("comment_id")
        m = m[m.video_id.isin(set(k.video_id))]
        m["split"] = m["video_id"].map(lambda v: split_video(v, pv))
        for nama, p in zip(("latih", "uji"), mentah):
            m[m.split == nama].to_csv(p, index=False)
    ringkas = k.groupby("split").agg(video=("video_id", "nunique"), komentar=("comment_id", "size"))
    ganda = k.groupby("video_id").split.nunique()
    assert (ganda == 1).all(), "ada video di lebih dari satu split"
    return ringkas
