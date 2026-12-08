"""Membuat grafik dan laporan Markdown dari hasil backtest."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WARNA = {
    "Random walk": "#253237",
    "RW + drift": "#9db4c0",
    "ARIMA": "#00798c",
    "ETS (Holt teredam)": "#edae49",
    "Gradient boosting": "#d1495b",
    "RW + kuantil empiris": "#00798c",
    "RW + GARCH(1,1)-t": "#d1495b",
}

plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})


BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def _rp(x, pos=None):
    return f"{x:,.0f}".replace(",", ".")


def tgl(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}"


def _sumbu_bulan(ax):
    def fmt(x, pos=None):
        d = mdates.num2date(x)
        return f"{BULAN[d.month - 1]} {d.year}"
    ax.xaxis.set_major_formatter(fmt)


def tabel_md(df: pd.DataFrame, format_angka: dict | None = None) -> str:
    """DataFrame -> tabel Markdown tanpa dependensi tambahan."""
    format_angka = format_angka or {}
    kolom = list(df.columns)
    baris = ["| " + " | ".join(kolom) + " |", "|" + "|".join("---" for _ in kolom) + "|"]
    for _, r in df.iterrows():
        sel = []
        for k in kolom:
            v = r[k]
            if isinstance(v, float) and np.isnan(v):
                sel.append("–")
            elif k in format_angka:
                sel.append(format_angka[k](v))
            else:
                sel.append(str(v))
        baris.append("| " + " | ".join(sel) + " |")
    return "\n".join(baris)


def grafik_seri(seri, titik, path):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(seri.index, seri.values, color="#253237", lw=0.8)
    ax.axvspan(titik["tanggal_asal"].min(), titik["tanggal_target"].max(),
               color="#d1495b", alpha=0.08, label="Periode uji")
    ax.set_ylabel("Rupiah per USD")
    ax.yaxis.set_major_formatter(_rp)
    ax.set_title("Kurs USD/IDR harian (kurs referensi ECB)", loc="left")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grafik_rmse_relatif(metrik, path):
    data = metrik[metrik["model"] != "Random walk"]
    model = list(dict.fromkeys(data["model"]))
    horizons = sorted(data["h"].unique())
    lebar = 0.8 / len(model)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, nama in enumerate(model):
        nilai = [data[(data["model"] == nama) & (data["h"] == h)]["RMSE relatif"].iloc[0]
                 for h in horizons]
        x = np.arange(len(horizons)) + (i - (len(model) - 1) / 2) * lebar
        ax.bar(x, nilai, width=lebar, color=WARNA.get(nama), label=nama)
    ax.axhline(1, color="#253237", lw=1, ls="--")
    ax.set_xticks(range(len(horizons)), [f"h = {h} hari" for h in horizons])
    ax.set_ylabel("RMSE / RMSE random walk")
    ax.set_title("Di bawah garis putus-putus = lebih akurat daripada random walk", loc="left")
    lo = min(0.9, data["RMSE relatif"].min() - 0.02)
    hi = max(1.1, data["RMSE relatif"].max() + 0.02)
    ax.set_ylim(lo, hi)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grafik_ramalan(titik, model_pembanding, h, path):
    data = titik[titik["h"] == h]
    aktual = data[data["model"] == "Random walk"].set_index("tanggal_target")["y_aktual"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(aktual.index, np.exp(aktual), color="#253237", lw=1.2, label="Aktual")
    gaya = {"Random walk": dict(color="#8d99ae", ls="--"),
            model_pembanding: dict(color=WARNA.get(model_pembanding, "#d1495b"), ls="-")}
    for nama, kw in gaya.items():
        g = data[data["model"] == nama].set_index("tanggal_target")
        ax.plot(g.index, np.exp(g["y_ramal"]), lw=1.1, alpha=0.9, label=f"Ramalan {nama}", **kw)
    ax.yaxis.set_major_formatter(_rp)
    _sumbu_bulan(ax)
    ax.set_ylabel("Rupiah per USD")
    ax.set_title(f"Ramalan {h} hari ke depan vs aktual (diplot pada tanggal target)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grafik_interval(interval, h, path, cakupan=0.9):
    data = interval[interval["h"] == h]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    pertama = True
    for nama, g in data.groupby("model", sort=False):
        g = g.set_index("tanggal_target")
        warna = WARNA.get(nama)
        ax.fill_between(g.index, np.exp(g["y_bawah"]), np.exp(g["y_atas"]),
                        color=warna, alpha=0.10)
        ax.plot(g.index, np.exp(g["y_bawah"]), color=warna, lw=0.9,
                label=f"{nama} ({cakupan:.0%})")
        ax.plot(g.index, np.exp(g["y_atas"]), color=warna, lw=0.9)
        if pertama:
            ax.plot(g.index, np.exp(g["y_aktual"]), color="#253237", lw=1.1, label="Aktual")
            pertama = False
    ax.yaxis.set_major_formatter(_rp)
    _sumbu_bulan(ax)
    ax.set_ylabel("Rupiah per USD")
    ax.set_title(f"Interval ramalan {h} hari ke depan", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ringkasan(metrik: pd.DataFrame, met_int: pd.DataFrame, cakupan: float) -> list[str]:
    """Kalimat temuan yang dihitung dari hasil, bukan ditulis tangan."""
    kalimat = []
    for h, g in metrik.groupby("h"):
        lain = g[g["model"] != "Random walk"]
        terbaik = lain.loc[lain["RMSE relatif"].idxmin()]
        selisih = 100 * (1 - terbaik["RMSE relatif"])
        signifikan = terbaik["RMSE relatif"] < 1 and terbaik["p DM"] < 0.05
        if terbaik["RMSE relatif"] < 1:
            teks = (f"**h = {h}:** {terbaik['model']} mencatat RMSE {selisih:.1f}% lebih kecil "
                    f"daripada random walk (uji DM p = {terbaik['p DM']:.3f}"
                    f"{', signifikan pada 5%' if signifikan else ', tidak signifikan pada 5%'}).")
        else:
            teks = (f"**h = {h}:** tidak ada model yang mengalahkan random walk; model terdekat "
                    f"{terbaik['model']} dengan RMSE {-selisih:.1f}% lebih besar.")
        kalimat.append(teks)
    for h, g in met_int.groupby("h"):
        b = g.loc[g["Interval score"].idxmin()]
        kalimat.append(f"**Interval h = {h}:** {b['model']} memperoleh interval score terendah "
                       f"(cakupan {b['Cakupan (%)']:.1f}%, target {cakupan:.0%}).")
    return kalimat


def tulis_laporan(seri, titik, interval, metrik, met_int, folder: Path, konfigurasi: dict,
                  cakupan: float = 0.9) -> Path:
    folder = Path(folder)
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    h_max = int(titik["h"].max())
    lain = metrik[(metrik["model"] != "Random walk") & (metrik["h"] == h_max)]
    pembanding = lain.loc[lain["RMSE relatif"].idxmin(), "model"]

    grafik_seri(seri, titik, folder / "figures" / "01_kurs_usd_idr.png")
    grafik_rmse_relatif(metrik, folder / "figures" / "02_rmse_relatif.png")
    grafik_ramalan(titik, pembanding, h_max, folder / "figures" / "03_ramalan.png")
    grafik_interval(interval, h_max, folder / "figures" / "04_interval.png", cakupan)

    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    f1 = lambda v: f"{v:.1f}"  # noqa: E731
    rp = lambda v: _rp(v)  # noqa: E731
    fmt = {"MAE (Rp)": rp, "RMSE (Rp)": rp, "MAPE (%)": f2, "RMSE relatif": f3,
           "DM": f2, "p DM": f3, "Arah benar (%)": f1, "p PT": f3,
           "Cakupan (%)": f1, "Lebar rata-rata (Rp)": rp, "Interval score": f2}

    bagian = [
        "# Hasil backtest peramalan kurs USD/IDR",
        "",
        f"Dibuat otomatis oleh `main.py` pada {tgl(pd.Timestamp.now())}.",
        "",
        f"- Data: {_rp(len(seri))} observasi harian, {tgl(seri.index.min())} s.d. "
        f"{tgl(seri.index.max())}",
        f"- Periode uji (tanggal asal): {tgl(titik['tanggal_asal'].min())} s.d. "
        f"{tgl(titik['tanggal_asal'].max())} ({titik['tanggal_asal'].nunique()} titik asal)",
        f"- Jendela latih bergulir {konfigurasi['n_latih']} hari kerja, parameter diestimasi "
        f"ulang setiap {konfigurasi['refit']} titik asal",
        "",
        "## Ringkasan",
        "",
        *[f"- {k}" for k in ringkasan(metrik, met_int, cakupan)],
        "",
        "![Kurs](figures/01_kurs_usd_idr.png)",
        "",
        "## Akurasi ramalan titik",
        "",
        "RMSE relatif < 1 berarti lebih akurat daripada random walk. DM: statistik "
        "Diebold-Mariano dengan koreksi HLN terhadap random walk (negatif = lebih akurat). "
        "PT: uji Pesaran-Timmermann untuk ketepatan arah (satu sisi).",
        "",
    ]
    for h, g in metrik.groupby("h"):
        bagian += [f"### Horizon {h} hari kerja", "",
                   tabel_md(g.drop(columns=["h"]).reset_index(drop=True), fmt), ""]
    bagian += [
        "![RMSE relatif](figures/02_rmse_relatif.png)",
        "",
        "![Ramalan](figures/03_ramalan.png)",
        "",
        f"## Interval ramalan {cakupan:.0%}",
        "",
        "Cakupan menunjukkan berapa persen kurs aktual yang masuk dalam rentang ramalan. "
        "Interval score meningkat jika rentang terlalu lebar atau kurs jatuh jauh di luarnya.",
        "",
        tabel_md(met_int, fmt),
        "",
        "![Interval](figures/04_interval.png)",
        "",
        "## Catatan",
        "",
        "- Untuk h > 1, ramalan dari titik asal yang berdekatan saling tumpang tindih, sehingga "
        "galatnya berkorelasi. Uji DM sudah memperhitungkannya (Newey-West, lag h-1); uji PT "
        "belum, jadi p-value PT untuk h > 1 cenderung terlalu kecil.",
        "- Kurs USD/IDR adalah kurs silang dari kurs referensi ECB, bukan JISDOR Bank Indonesia.",
    ]
    path = folder / "LAPORAN.md"
    path.write_text("\n".join(bagian), encoding="utf-8")
    return path
