"""Jalankan seluruh pipeline: unduh data, backtest, metrik, dan laporan.

Contoh:
    python main.py                 # pakai data cache bila ada
    python main.py --segarkan      # unduh ulang data terbaru dari ECB
    python main.py --uji 250       # periode uji lebih pendek (lebih cepat)
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from kurs import backtest as bt  # noqa: E402
from kurs import data, models, report  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description="Backtest peramalan kurs USD/IDR harian")
    p.add_argument("--segarkan", action="store_true", help="unduh ulang data dari ECB")
    p.add_argument("--data", type=Path, default=data.CACHE_DEFAULT, help="path CSV cache")
    p.add_argument("--latih", type=int, default=1260, help="panjang jendela latih (hari kerja)")
    p.add_argument("--uji", type=int, default=750, help="jumlah titik asal ramalan")
    p.add_argument("--refit", type=int, default=20, help="estimasi ulang tiap n titik asal")
    p.add_argument("--horizon", type=int, nargs="+", default=[1, 5, 20])
    p.add_argument("--cakupan", type=float, default=0.9, help="cakupan interval ramalan")
    p.add_argument("--keluaran", type=Path, default=ROOT / "reports")
    a = p.parse_args(argv)

    seri = data.muat_kurs(a.data, segarkan=a.segarkan)
    print(f"Data: {len(seri)} observasi, {seri.index.min().date()} s.d. {seri.index.max().date()}")

    mulai = time.time()
    titik, interval = bt.backtest(
        seri, models.semua_model_titik(), models.semua_model_interval(a.cakupan),
        horizons=tuple(a.horizon), n_latih=a.latih, n_uji=a.uji, refit=a.refit)
    print(f"Backtest selesai dalam {time.time() - mulai:.0f} detik")

    metrik = bt.metrik_titik(titik)
    met_int = bt.metrik_interval(interval, a.cakupan)

    a.keluaran.mkdir(parents=True, exist_ok=True)
    titik.to_csv(a.keluaran / "ramalan_titik.csv", index=False)
    interval.to_csv(a.keluaran / "ramalan_interval.csv", index=False)
    metrik.to_csv(a.keluaran / "metrik_titik.csv", index=False)
    met_int.to_csv(a.keluaran / "metrik_interval.csv", index=False)
    konfigurasi = {"n_latih": a.latih, "refit": a.refit}
    laporan = report.tulis_laporan(seri, titik, interval, metrik, met_int, a.keluaran,
                                   konfigurasi, a.cakupan)
    print(f"Laporan: {laporan}")
    print(metrik.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
