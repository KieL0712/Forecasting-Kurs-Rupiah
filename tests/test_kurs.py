from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kurs import backtest as bt
from kurs import data, models, report

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def seri():
    return data.parse_ecb_csv(FIX / "ecb_sample.csv")


def random_walk(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.log(15000) + np.cumsum(rng.normal(0, 0.004, n))


# ------------------------------------------------------------------ data
def test_parse_ecb_kurs_silang(seri):
    mentah = pd.read_csv(FIX / "ecb_sample.csv", na_values=["N/A"])
    baris = mentah.iloc[0]
    assert seri.loc[pd.Timestamp(baris["Date"])] == pytest.approx(baris["IDR"] / baris["USD"])
    assert seri.index.is_monotonic_increasing
    assert seri.index.is_unique
    assert seri.between(5000, 30000).all()


def test_parse_ecb_abaikan_na(tmp_path):
    csv = tmp_path / "ecb.csv"
    csv.write_text("Date,USD,IDR,\n2024-01-03,1.09,N/A,\n2024-01-02,1.10,17000,\n")
    s = data.parse_ecb_csv(csv)
    assert len(s) == 1 and s.iloc[0] == pytest.approx(17000 / 1.10)


def test_parse_frankfurter():
    payload = {"base": "USD", "rates": {"2024-01-03": {"IDR": 15500.0},
                                        "2024-01-02": {"IDR": 15450.0}}}
    s = data.parse_frankfurter(payload)
    assert list(s.values) == [15450.0, 15500.0]


def test_muat_kurs_dari_cache(tmp_path, seri):
    cache = tmp_path / "usd_idr.csv"
    seri.to_frame().to_csv(cache)
    pd.testing.assert_series_equal(data.muat_kurs(cache), seri, check_freq=False)


# ------------------------------------------------------------------ model
def test_random_walk_dan_drift():
    y = np.array([1.0, 1.1, 1.3])
    assert models.RandomWalk().ramal(y, [1, 5]) == {1: 1.3, 5: 1.3}
    assert models.RandomWalkDrift().ramal(y, [2])[2] == pytest.approx(1.3 + 2 * 0.15)


@pytest.mark.parametrize("model", [models.ARIMAReturn(), models.HoltTeredam(),
                                   models.GradientBoosting()], ids=lambda m: m.nama)
def test_model_menghasilkan_ramalan_wajar(model):
    y = random_walk()
    for latih_ulang in (True, False):
        f = model.ramal(y, [1, 5, 20], latih_ulang)
        assert set(f) == {1, 5, 20}
        for v in f.values():
            assert np.isfinite(v) and abs(v - y[-1]) < 0.2


def test_fitur_tidak_memakai_data_masa_depan():
    y = random_walk(200)
    y_ubah = y.copy()
    y_ubah[150:] += 1.0  # ubah masa depan
    a = models.buat_fitur(y).iloc[:150]
    b = models.buat_fitur(y_ubah).iloc[:150]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("model", models.semua_model_interval(), ids=lambda m: m.nama)
def test_interval_melebar_dengan_horizon(model):
    y = random_walk()
    iv = model.interval(y, [1, 20])
    for lo, hi in iv.values():
        assert lo < y[-1] < hi
    assert (iv[20][1] - iv[20][0]) > (iv[1][1] - iv[1][0])


# ------------------------------------------------------------------ backtest
class Pengintai:
    """Model palsu yang mencatat jendela data yang diterimanya."""
    nama = "Pengintai"

    def __init__(self):
        self.jendela = []

    def ramal(self, y, horizons, latih_ulang=True):
        self.jendela.append(np.array(y))
        return {h: float(y[-1]) for h in horizons}


def test_backtest_tanpa_kebocoran(seri):
    spion = Pengintai()
    titik, _ = bt.backtest(seri, [spion], [], horizons=(1, 5), n_latih=100, n_uji=30,
                           refit=10, progres=False)
    y = np.log(seri.to_numpy())
    asal = titik.drop_duplicates("tanggal_asal")["tanggal_asal"]
    for jendela, tanggal in zip(spion.jendela, asal):
        t = seri.index.get_loc(tanggal)
        assert len(jendela) == 100
        np.testing.assert_allclose(jendela, y[t - 99: t + 1])
    # target h hari setelah asal
    g = titik[titik["h"] == 5].iloc[0]
    assert seri.index.get_loc(g["tanggal_target"]) - seri.index.get_loc(g["tanggal_asal"]) == 5


def test_backtest_data_terlalu_pendek(seri):
    with pytest.raises(ValueError):
        bt.backtest(seri.iloc[:100], [models.RandomWalk()], [], n_latih=90, n_uji=50)


def test_backtest_ujung_ke_ujung(seri, tmp_path):
    titik, interval = bt.backtest(
        seri, models.semua_model_titik(), models.semua_model_interval(),
        horizons=(1, 5), n_latih=150, n_uji=25, refit=10, progres=False)
    metrik = bt.metrik_titik(titik)
    met_int = bt.metrik_interval(interval)
    assert set(metrik["model"]) == {m.nama for m in models.semua_model_titik()}
    rw = metrik[metrik["model"] == "Random walk"]
    assert (rw["RMSE relatif"] == 1).all()
    assert met_int["Cakupan (%)"].between(0, 100).all()
    path = report.tulis_laporan(seri, titik, interval, metrik, met_int, tmp_path,
                                {"n_latih": 150, "refit": 10})
    teks = path.read_text(encoding="utf-8")
    assert "## Ringkasan" in teks
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4


# ------------------------------------------------------------------ uji statistik
def test_diebold_mariano_arah_dan_simetri():
    rng = np.random.default_rng(0)
    e2 = rng.normal(0, 1, 500)
    e1 = 0.5 * e2 + rng.normal(0, 0.1, 500)
    stat, p = bt.uji_diebold_mariano(e1, e2, h=1)
    assert stat < 0 and p < 0.01
    stat_balik, p_balik = bt.uji_diebold_mariano(e2, e1, h=1)
    assert stat_balik == pytest.approx(-stat) and p_balik == pytest.approx(p)


def test_diebold_mariano_galat_sama():
    e = np.random.default_rng(1).normal(size=100)
    stat, p = bt.uji_diebold_mariano(e, e, h=5)
    assert np.isnan(stat) and np.isnan(p)


def test_pesaran_timmermann():
    rng = np.random.default_rng(2)
    aktual = rng.normal(size=400)
    _, p_sempurna = bt.uji_pesaran_timmermann(aktual, aktual)
    _, p_acak = bt.uji_pesaran_timmermann(rng.normal(size=400), aktual)
    assert p_sempurna < 1e-6
    assert p_acak > 0.01


def test_metrik_interval_cakupan():
    df = pd.DataFrame({
        "h": 1, "model": "m",
        "y_bawah": [0.0, 0.0, 0.0, 0.0], "y_atas": [1.0, 1.0, 1.0, 1.0],
        "y_aktual": [0.5, 0.2, 1.5, -0.1],
    })
    m = bt.metrik_interval(df).iloc[0]
    assert m["Cakupan (%)"] == 50.0
