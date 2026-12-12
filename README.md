# Peramalan kurs rupiah terhadap dolar AS

## Apakah ARIMA mengungguli kurs terakhir?

Pada horizon 20 hari kerja, ARIMA menurunkan RMSE log kurs sebesar 2,32% dari 750 titik ramalan. Intervalnya melintasi nol. Untuk sampel ini, kurs terakhir tetap layak menjadi acuan.

![Ketidakpastian terhadap random walk](insights/figure.svg)

[Studi interaktif](https://kiel0712.github.io/kurs.html?lang=id) · [Tabel hasil](insights/results.csv) · [Kode Python](insights/report.py)

Saya melakukan 2.000 replikasi bootstrap blok melingkar atas pasangan galat agar ketergantungan ramalan yang tumpang tindih tetap terwakili. Grafik memakai blok 20 titik. CSV juga menguji 40 dan 60.

Perbandingan relatif memakai log kurs. Laporan juga memuat RMSE dalam rupiah. Interval ini menggambarkan periode pengujian historis dan bergantung pada panjang blok.

Jalankan `python insights/report.py` dari akar repositori untuk menghitung ulang tabel hasil. Paket tambahan yang dipakai adalah numpy dan pandas.

![tests](https://github.com/KieL0712/Forecasting-Kurs-Rupiah/actions/workflows/tests.yml/badge.svg)

Untuk setiap tanggal uji saya membuat tiga ramalan kurs dolar dalam rupiah, masing-masing untuk 1, 5, dan 20 hari kerja ke depan. Empat model mendapat data yang sama. Pembandingnya memakai kurs terakhir untuk ketiga ramalan, mengikuti model *random walk*.

Pada 750 tanggal uji, ARIMA menghasilkan RMSE sekitar Rp252 per dolar untuk ramalan 20 hari, dibanding Rp258 jika memakai kurs terakhir. Keunggulan 2,3% itu belum signifikan pada uji Diebold–Mariano (p = 0,215). Gradient boosting justru menghasilkan galat lebih besar pada ketiga jangka waktu.

**Hasil lengkap:** [reports/LAPORAN.md](reports/LAPORAN.md) 

![RMSE relatif terhadap random walk](reports/figures/02_rmse_relatif.png)

<!-- detail -->
### Apakah RMSE terendah berarti lebih sering unggul?

Model dengan drift mengungguli kurs terakhir 475 kali. ARIMA unggul 460 kali dan memiliki RMSE keseluruhan sedikit lebih rendah. Beberapa galat besar bisa mengubah urutan ini.

![Kemenangan pada 20 hari kerja](insights/detail.svg)

Satu kemenangan berarti galat absolut log kurs lebih kecil daripada random walk pada titik ramalan yang sama. Hasil seri tidak dihitung. Horizon bertumpang tindih sehingga 750 perbandingan ini tidak independen.

[Data grafik](insights/detail.csv) · [Skrip Python](insights/detail.py) · [Buka visualisasi](https://kiel0712.github.io/kurs.html?lang=id#detail-study)

Jalankan `python insights/detail.py` dari akar repositori untuk menghasilkan kembali tabel ini dari data yang disertakan.

<!-- /detail -->

## Model

| Model | Keterangan |
|---|---|
| Random walk | Ramalan = kurs terakhir (tolok ukur) |
| RW + drift | Random walk ditambah rata-rata perubahan harian pada jendela latih |
| ARIMA | ARMA(p, q) pada return harian, orde dipilih dengan AIC (p, q ≤ 2) |
| ETS (Holt teredam) | Exponential smoothing dengan tren teredam |
| Gradient boosting | HistGradientBoosting, satu model per horizon, fitur lag return, momentum, volatilitas, dan deviasi dari rata-rata 60 hari |

Interval ramalan 90%:

| Model | Keterangan |
|---|---|
| RW + kuantil empiris | Kuantil 5% dan 95% perubahan h-hari pada jendela latih |
| RW + GARCH(1,1)-t | Volatilitas bersyarat GARCH dengan galat Student-t |

## Desain evaluasi

- **Rolling origin**: 750 titik asal ramalan terakhir (sekitar 3 tahun), jendela latih bergulir 1.260 hari kerja (sekitar 5 tahun). Parameter diestimasi ulang setiap 20 titik asal; di antaranya, state model diperbarui dengan data terbaru memakai parameter tetap.
- **Tanpa kebocoran data**: setiap model hanya menerima data sampai titik asal. Untuk gradient boosting, baris latih dibatasi pada target yang sudah teramati (s + h ≤ t). Keduanya diuji di `tests/test_kurs.py`.
- **Metrik titik**: MAE dan RMSE dalam Rupiah, MAPE, dan RMSE relatif terhadap random walk.
- **Uji signifikansi**: Diebold-Mariano dengan koreksi Harvey-Leybourne-Newbold dan ragam Newey-West (lag h − 1) untuk ramalan yang tumpang tindih.
- **Ketepatan arah**: persentase arah naik/turun yang benar dan uji Pesaran-Timmermann.
- **Interval**: cakupan aktual dibanding target 90%, lebar rata-rata, dan interval score (Gneiting & Raftery, 2007).

## Data

Kurs referensi harian Bank Sentral Eropa (ECB), diunduh dari [eurofxref-hist.zip](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html), dengan [Frankfurter API](https://frankfurter.dev) sebagai cadangan. USD/IDR dihitung sebagai kurs silang (EUR/IDR) / (EUR/USD). Data disimpan di `data/usd_idr.csv`. Kurs ini berbeda sedikit dari JISDOR Bank Indonesia karena waktu dan metode penetapannya berbeda.

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python main.py --segarkan          # unduh data terbaru, backtest, tulis laporan (sekitar 1 menit)
pytest -q                          # unit test
```

Opsi lain: `python main.py --help` (panjang jendela latih, jumlah titik asal, frekuensi estimasi ulang, horizon, cakupan interval).

## Struktur

```
main.py                 Pipeline: data -> backtest -> metrik -> laporan
src/kurs/data.py        Unduh dan parsing data ECB / Frankfurter
src/kurs/models.py      Model titik dan interval
src/kurs/backtest.py    Rolling-origin, metrik, uji Diebold-Mariano dan Pesaran-Timmermann
src/kurs/report.py      Grafik dan laporan Markdown
tests/                  Unit test (pytest)
reports/                Keluaran: LAPORAN.md, CSV ramalan dan metrik, grafik
```

## Referensi

- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
- Meese, R. A., & Rogoff, K. (1983). Empirical exchange rate models of the seventies. *Journal of International Economics*, 14(1–2), 3–24.
- Pesaran, M. H., & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4), 461–465.
