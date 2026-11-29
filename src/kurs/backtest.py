"""Backtest rolling-origin dan metrik evaluasi ramalan."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def backtest(seri: pd.Series, model_titik, model_interval, horizons=(1, 5, 20),
             n_latih: int = 1260, n_uji: int = 750, refit: int = 20,
             progres: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluasi rolling-origin dengan jendela latih bergulir sepanjang `n_latih`.

    Titik asal ramalan adalah `n_uji` hari terakhir yang targetnya masih teramati
    untuk horizon terpanjang. Parameter model diestimasi ulang setiap `refit` titik asal.
    Mengembalikan (ramalan_titik, ramalan_interval) dalam format panjang.
    """
    y = np.log(seri.to_numpy(dtype=float))
    tanggal = seri.index
    H = max(horizons)
    akhir = len(y) - 1 - H                      # titik asal terakhir
    awal = akhir - n_uji + 1
    if awal - n_latih + 1 < 0:
        raise ValueError(
            f"Data terlalu pendek: butuh {n_latih + n_uji + H} observasi, ada {len(y)}")

    baris_titik, baris_interval = [], []
    for i, t in enumerate(range(awal, akhir + 1)):
        jendela = y[t - n_latih + 1: t + 1]
        latih_ulang = i % refit == 0
        for m in model_titik:
            for h, yhat in m.ramal(jendela, horizons, latih_ulang).items():
                baris_titik.append((tanggal[t], tanggal[t + h], m.nama, h, y[t], yhat, y[t + h]))
        for m in model_interval:
            for h, (lo, hi) in m.interval(jendela, horizons, latih_ulang).items():
                baris_interval.append((tanggal[t], tanggal[t + h], m.nama, h, y[t], lo, hi, y[t + h]))
        if progres and (i % 50 == 0 or t == akhir):
            print(f"  titik asal {i + 1}/{n_uji} ({tanggal[t].date()})", flush=True)

    titik = pd.DataFrame(baris_titik, columns=[
        "tanggal_asal", "tanggal_target", "model", "h", "y_asal", "y_ramal", "y_aktual"])
    interval = pd.DataFrame(baris_interval, columns=[
        "tanggal_asal", "tanggal_target", "model", "h", "y_asal", "y_bawah", "y_atas", "y_aktual"])
    return titik, interval


# ------------------------------------------------------------------ uji statistik
def uji_diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Uji Diebold-Mariano dengan koreksi Harvey-Leybourne-Newbold (1997).

    H0: akurasi sama (galat kuadrat). Statistik negatif berarti model 1 lebih akurat.
    Ragam jangka panjang dihitung dengan Newey-West (lag h-1) agar selalu positif.
    """
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = d.size
    dbar = d.mean()
    dc = d - dbar
    lrv = dc @ dc / n
    for k in range(1, h):
        bobot = 1 - k / h
        lrv += 2 * bobot * (dc[k:] @ dc[:-k]) / n
    if lrv <= 0:
        return float("nan"), float("nan")
    dm = dbar / np.sqrt(lrv / n)
    koreksi = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * koreksi
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def uji_pesaran_timmermann(arah_ramal: np.ndarray, arah_aktual: np.ndarray) -> tuple[float, float]:
    """Uji Pesaran-Timmermann (1992) untuk ketepatan arah. H0: arah ramalan independen
    dari arah aktual. p-value satu sisi (lebih baik daripada kebetulan)."""
    x = np.asarray(arah_ramal) > 0
    yv = np.asarray(arah_aktual) > 0
    n = x.size
    p_benar = np.mean(x == yv)
    py, px = yv.mean(), x.mean()
    p_bintang = py * px + (1 - py) * (1 - px)
    v_p = p_bintang * (1 - p_bintang) / n
    v_pb = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
            + 4 * py * px * (1 - py) * (1 - px) / n**2)
    if v_p - v_pb <= 0:
        return float("nan"), float("nan")
    stat = (p_benar - p_bintang) / np.sqrt(v_p - v_pb)
    return float(stat), float(stats.norm.sf(stat))


# ------------------------------------------------------------------ metrik
def metrik_titik(titik: pd.DataFrame, tolok_ukur: str = "Random walk") -> pd.DataFrame:
    """Metrik per model dan horizon. Galat dalam Rupiah dan dalam persen (log-poin x 100)."""
    df = titik.assign(
        galat_pct=100 * (titik["y_ramal"] - titik["y_aktual"]),
        galat_rp=np.exp(titik["y_ramal"]) - np.exp(titik["y_aktual"]),
    )
    hasil = []
    for h, grup_h in df.groupby("h"):
        acuan = grup_h[grup_h["model"] == tolok_ukur].set_index("tanggal_asal")
        rmse_acuan = np.sqrt(np.mean(acuan["galat_pct"] ** 2))
        for nama, g in grup_h.groupby("model", sort=False):
            g = g.set_index("tanggal_asal").loc[acuan.index]
            rmse = np.sqrt(np.mean(g["galat_pct"] ** 2))
            baris = {
                "h": h, "model": nama, "n": len(g),
                "MAE (Rp)": np.mean(np.abs(g["galat_rp"])),
                "RMSE (Rp)": np.sqrt(np.mean(g["galat_rp"] ** 2)),
                "MAPE (%)": np.mean(np.abs(g["galat_pct"])),
                "RMSE relatif": rmse / rmse_acuan,
            }
            if nama == tolok_ukur:
                baris.update({"DM": np.nan, "p DM": np.nan, "Arah benar (%)": np.nan, "p PT": np.nan})
            else:
                baris["DM"], baris["p DM"] = uji_diebold_mariano(
                    g["galat_pct"].to_numpy(), acuan["galat_pct"].to_numpy(), h)
                arah_ramal = (g["y_ramal"] - g["y_asal"]).to_numpy()
                arah_aktual = (g["y_aktual"] - g["y_asal"]).to_numpy()
                valid = (arah_ramal != 0) & (arah_aktual != 0)
                baris["Arah benar (%)"] = 100 * np.mean(
                    np.sign(arah_ramal[valid]) == np.sign(arah_aktual[valid]))
                baris["p PT"] = uji_pesaran_timmermann(arah_ramal[valid], arah_aktual[valid])[1]
            hasil.append(baris)
    return pd.DataFrame(hasil)


def metrik_interval(interval: pd.DataFrame, cakupan: float = 0.9) -> pd.DataFrame:
    """Cakupan aktual, lebar rata-rata (Rp), dan interval score (Gneiting & Raftery, 2007)."""
    alpha = 1 - cakupan
    hasil = []
    for (h, nama), g in interval.groupby(["h", "model"], sort=False):
        lo, hi, yv = g["y_bawah"], g["y_atas"], g["y_aktual"]
        skor = 100 * ((hi - lo) + (2 / alpha) * (lo - yv).clip(lower=0)
                      + (2 / alpha) * (yv - hi).clip(lower=0))
        hasil.append({
            "h": h, "model": nama, "n": len(g),
            "Cakupan (%)": 100 * np.mean((yv >= lo) & (yv <= hi)),
            "Lebar rata-rata (Rp)": np.mean(np.exp(hi) - np.exp(lo)),
            "Interval score": skor.mean(),
        })
    return pd.DataFrame(hasil).sort_values(["h", "model"], ignore_index=True)
