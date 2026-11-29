"""Pengambilan data kurs USD/IDR harian dari kurs referensi Bank Sentral Eropa (ECB).

ECB menerbitkan kurs EUR terhadap ~30 mata uang setiap hari kerja (sekitar pukul
16.00 CET). Kurs USD/IDR dihitung sebagai kurs silang: (EUR/IDR) / (EUR/USD).

Sumber utama: berkas riwayat lengkap ECB (eurofxref-hist.zip).
Cadangan:     Frankfurter API (juga bersumber dari ECB).
"""
from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ECB_ZIP_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
FRANKFURTER_URL = "https://api.frankfurter.dev/v1/{mulai}..{akhir}"
HEADERS = {"User-Agent": "Forecasting-Kurs-Rupiah/1.0 (portofolio data science)"}
TIMEOUT = 60
CACHE_DEFAULT = Path(__file__).resolve().parents[2] / "data" / "usd_idr.csv"


def parse_ecb_csv(teks_atau_file) -> pd.Series:
    """Baca CSV riwayat ECB dan kembalikan seri USD/IDR berindeks tanggal (urut naik)."""
    df = pd.read_csv(teks_atau_file, na_values=["N/A", ""])
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna(subset=["USD", "IDR"]).sort_values("Date")
    seri = (df["IDR"] / df["USD"]).set_axis(df["Date"])
    return _rapikan(seri)


def parse_frankfurter(payload: dict) -> pd.Series:
    """Ubah respons time series Frankfurter (base=USD, symbols=IDR) menjadi seri."""
    rates = payload.get("rates", {})
    seri = pd.Series({pd.Timestamp(t): v["IDR"] for t, v in rates.items() if "IDR" in v})
    return _rapikan(seri.sort_index())


def _rapikan(seri: pd.Series) -> pd.Series:
    seri = seri[~seri.index.duplicated(keep="last")].astype(float)
    seri = seri[np.isfinite(seri) & (seri > 0)]
    seri.index.name = "tanggal"
    seri.name = "usd_idr"
    return seri


def unduh_ecb() -> pd.Series:
    resp = requests.get(ECB_ZIP_URL, headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        nama = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(nama) as f:
            return parse_ecb_csv(io.TextIOWrapper(f, encoding="utf-8"))


def unduh_frankfurter(mulai: str = "1999-01-04", akhir: str | None = None) -> pd.Series:
    """Unduh per tahun agar setiap respons tetap berisi data harian."""
    akhir_dt = pd.Timestamp(akhir or date.today())
    bagian = []
    for tahun in range(pd.Timestamp(mulai).year, akhir_dt.year + 1):
        a = max(pd.Timestamp(mulai), pd.Timestamp(f"{tahun}-01-01"))
        b = min(akhir_dt, pd.Timestamp(f"{tahun}-12-31"))
        url = FRANKFURTER_URL.format(mulai=a.date(), akhir=b.date())
        resp = requests.get(url, params={"base": "USD", "symbols": "IDR"},
                            headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code == 404:  # tahun tanpa data IDR
            continue
        resp.raise_for_status()
        bagian.append(parse_frankfurter(resp.json()))
    if not bagian:
        raise RuntimeError("Frankfurter tidak mengembalikan data USD/IDR")
    return _rapikan(pd.concat(bagian).sort_index())


def muat_kurs(cache: Path = CACHE_DEFAULT, segarkan: bool = False) -> pd.Series:
    """Muat USD/IDR dari cache; unduh (ECB, lalu Frankfurter) bila belum ada atau diminta."""
    cache = Path(cache)
    if cache.exists() and not segarkan:
        df = pd.read_csv(cache, parse_dates=["tanggal"], index_col="tanggal")
        return _rapikan(df["usd_idr"])

    try:
        seri = unduh_ecb()
        sumber = "ECB"
    except Exception as e_ecb:
        print(f"Unduh ECB gagal ({e_ecb}); mencoba Frankfurter...")
        seri = unduh_frankfurter()
        sumber = "Frankfurter"
    cache.parent.mkdir(parents=True, exist_ok=True)
    seri.to_frame().to_csv(cache)
    print(f"{len(seri)} observasi USD/IDR dari {sumber}: "
          f"{seri.index.min().date()} s.d. {seri.index.max().date()} -> {cache}")
    return seri
