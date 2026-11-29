"""Model peramalan log-kurs USD/IDR.

Semua model bekerja pada y = log(kurs). Setiap model menerima jendela data
sampai titik asal ramalan (origin) saja, sehingga tidak ada kebocoran data masa depan.

Antarmuka:
    model.ramal(y, horizons, latih_ulang) -> {h: yhat}
`latih_ulang=True` mengestimasi ulang parameter; `False` memakai parameter
terakhir dan hanya memperbarui state dengan data terbaru (lebih cepat).

Model interval tambahan mengembalikan {h: (batas_bawah, batas_atas)}.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor


# ------------------------------------------------------------------ model titik
class RandomWalk:
    """Ramalan = nilai terakhir. Tolok ukur standar untuk kurs (Meese & Rogoff, 1983)."""
    nama = "Random walk"

    def ramal(self, y, horizons, latih_ulang=True):
        return {h: float(y[-1]) for h in horizons}


class RandomWalkDrift:
    """Random walk dengan drift = rata-rata perubahan harian pada jendela latih."""
    nama = "RW + drift"

    def ramal(self, y, horizons, latih_ulang=True):
        mu = float(np.mean(np.diff(y)))
        return {h: float(y[-1] + h * mu) for h in horizons}


class ARIMAReturn:
    """ARMA(p,q) dengan konstanta pada return harian, setara ARIMA(p,1,q) pada log-kurs.

    Orde dipilih dengan AIC (p, q <= 2) pada pelatihan pertama, lalu dipertahankan.
    """
    nama = "ARIMA"

    def __init__(self, maks_orde: int = 2):
        self.maks_orde = maks_orde
        self.orde = None
        self.hasil = None

    def _fit(self, r, orde):
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ARIMA(r, order=(orde[0], 0, orde[1]), trend="c").fit()

    def ramal(self, y, horizons, latih_ulang=True):
        r = np.diff(y) * 100  # persen agar optimasi stabil
        if self.orde is None:
            kandidat = itertools.product(range(self.maks_orde + 1), repeat=2)
            terbaik = min(((self._fit(r, o).aic, o) for o in kandidat), key=lambda t: t[0])
            self.orde = terbaik[1]
        if latih_ulang or self.hasil is None:
            self.hasil = self._fit(r, self.orde)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.hasil = self.hasil.apply(r)
        jalur = np.cumsum(self.hasil.forecast(max(horizons))) / 100
        return {h: float(y[-1] + jalur[h - 1]) for h in horizons}


class HoltTeredam:
    """Exponential smoothing dengan tren teredam (damped trend) pada log-kurs."""
    nama = "ETS (Holt teredam)"

    def __init__(self):
        self.params = None

    def ramal(self, y, horizons, latih_ulang=True):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        model = ETSModel(np.asarray(y) * 100, error="add", trend="add", damped_trend=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if latih_ulang or self.params is None:
                hasil = model.fit(disp=False)
                self.params = hasil.params
            else:
                hasil = model.smooth(self.params)
        f = np.asarray(hasil.forecast(max(horizons))) / 100
        return {h: float(f[h - 1]) for h in horizons}


# ------------------------------------------------------------------ gradient boosting
def buat_fitur(y: np.ndarray) -> pd.DataFrame:
    """Fitur pada waktu s hanya memakai y[0..s] (tanpa data masa depan)."""
    y = pd.Series(np.asarray(y, dtype=float))
    r = y.diff()
    fitur = {f"r_lag{k}": r.shift(k - 1) for k in range(1, 6)}
    for k in (5, 20, 60):
        fitur[f"momentum{k}"] = y - y.shift(k)
    for k in (20, 60):
        fitur[f"vol{k}"] = r.rolling(k).std()
    fitur["deviasi60"] = y - y.rolling(60).mean()
    return pd.DataFrame(fitur)


class GradientBoosting:
    """HistGradientBoosting dengan strategi langsung: satu model per horizon.

    Target untuk horizon h pada waktu s adalah y[s+h] - y[s]. Baris latih hanya
    yang targetnya sudah teramati pada titik asal (s + h <= t).
    """
    nama = "Gradient boosting"

    def __init__(self, random_state: int = 0):
        self.random_state = random_state
        self.model = {}

    def _baru(self):
        return HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0, random_state=self.random_state,
        )

    def ramal(self, y, horizons, latih_ulang=True):
        y = np.asarray(y, dtype=float)
        X = buat_fitur(y)
        t = len(y) - 1
        out = {}
        for h in horizons:
            if latih_ulang or h not in self.model:
                target = pd.Series(y).shift(-h) - pd.Series(y)
                latih = X.iloc[: t - h + 1].assign(_target=target.iloc[: t - h + 1]).dropna()
                m = self._baru()
                m.fit(latih.drop(columns="_target"), latih["_target"])
                self.model[h] = m
            perubahan = self.model[h].predict(X.iloc[[t]])[0]
            out[h] = float(y[t] + perubahan)
        return out


# ------------------------------------------------------------------ model interval
class IntervalEmpiris:
    """Random walk + kuantil empiris perubahan h-hari pada jendela latih."""
    nama = "RW + kuantil empiris"

    def __init__(self, cakupan: float = 0.9):
        self.alpha = 1 - cakupan

    def interval(self, y, horizons, latih_ulang=True):
        y = np.asarray(y, dtype=float)
        out = {}
        for h in horizons:
            perubahan = y[h:] - y[:-h]
            lo, hi = np.quantile(perubahan, [self.alpha / 2, 1 - self.alpha / 2])
            out[h] = (float(y[-1] + lo), float(y[-1] + hi))
        return out


class IntervalGARCH:
    """Random walk + volatilitas GARCH(1,1) dengan galat Student-t.

    Ragam return kumulatif h-hari = jumlah ragam bersyarat 1..h hari ke depan.
    Kuantil memakai distribusi t terstandar dengan derajat bebas hasil estimasi
    (pendekatan, karena jumlah variabel t bukan t).
    """
    nama = "RW + GARCH(1,1)-t"

    def __init__(self, cakupan: float = 0.9):
        self.alpha = 1 - cakupan
        self.params = None

    def interval(self, y, horizons, latih_ulang=True):
        from arch import arch_model
        r = np.diff(np.asarray(y, dtype=float)) * 100
        am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if latih_ulang or self.params is None:
                self.params = am.fit(disp="off").params
            hasil = am.fix(self.params)
            ragam = hasil.forecast(horizon=max(horizons), reindex=False).variance.to_numpy()[-1]
        nu = float(self.params["nu"])
        q = stats.t.ppf(1 - self.alpha / 2, nu) * np.sqrt((nu - 2) / nu)
        out = {}
        for h in horizons:
            sd = np.sqrt(ragam[:h].sum()) / 100
            out[h] = (float(y[-1] - q * sd), float(y[-1] + q * sd))
        return out


def semua_model_titik():
    return [RandomWalk(), RandomWalkDrift(), ARIMAReturn(), HoltTeredam(), GradientBoosting()]


def semua_model_interval(cakupan: float = 0.9):
    return [IntervalEmpiris(cakupan), IntervalGARCH(cakupan)]
