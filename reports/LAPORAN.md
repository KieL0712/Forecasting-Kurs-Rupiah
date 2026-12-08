# Hasil backtest peramalan kurs USD/IDR

Dibuat otomatis oleh `main.py` pada 30 Nov 2026.

- Data: 5.547 observasi harian, 1 Apr 2005 s.d. 27 Nov 2026
- Periode uji (tanggal asal): 22 Nov 2023 s.d. 30 Okt 2026 (750 titik asal)
- Jendela latih bergulir 1260 hari kerja, parameter diestimasi ulang setiap 20 titik asal

## Ringkasan

- **h = 1:** ARIMA mencatat RMSE 0.3% lebih kecil daripada random walk (uji DM p = 0.476, tidak signifikan pada 5%).
- **h = 5:** RW + drift mencatat RMSE 0.5% lebih kecil daripada random walk (uji DM p = 0.276, tidak signifikan pada 5%).
- **h = 20:** ARIMA mencatat RMSE 2.3% lebih kecil daripada random walk (uji DM p = 0.215, tidak signifikan pada 5%).
- **Interval h = 1:** RW + GARCH(1,1)-t memperoleh interval score terendah (cakupan 90.7%, target 90%).
- **Interval h = 5:** RW + kuantil empiris memperoleh interval score terendah (cakupan 92.4%, target 90%).
- **Interval h = 20:** RW + kuantil empiris memperoleh interval score terendah (cakupan 93.2%, target 90%).

![Kurs](figures/01_kurs_usd_idr.png)

## Akurasi ramalan titik

RMSE relatif < 1 berarti lebih akurat daripada random walk. DM: statistik Diebold-Mariano dengan koreksi HLN terhadap random walk (negatif = lebih akurat). PT: uji Pesaran-Timmermann untuk ketepatan arah (satu sisi).

### Horizon 1 hari kerja

| model | n | MAE (Rp) | RMSE (Rp) | MAPE (%) | RMSE relatif | DM | p DM | Arah benar (%) | p PT |
|---|---|---|---|---|---|---|---|---|---|
| Random walk | 750 | 47 | 62 | 0.28 | 1.000 | – | – | – | – |
| RW + drift | 750 | 47 | 62 | 0.28 | 0.999 | -0.81 | 0.419 | 53.1 | 0.620 |
| ARIMA | 750 | 47 | 62 | 0.29 | 0.997 | -0.71 | 0.476 | 50.9 | 0.474 |
| ETS (Holt teredam) | 750 | 47 | 62 | 0.29 | 0.998 | -0.48 | 0.633 | 53.1 | 0.041 |
| Gradient boosting | 750 | 51 | 67 | 0.31 | 1.084 | 4.87 | 0.000 | 50.5 | 0.441 |

### Horizon 5 hari kerja

| model | n | MAE (Rp) | RMSE (Rp) | MAPE (%) | RMSE relatif | DM | p DM | Arah benar (%) | p PT |
|---|---|---|---|---|---|---|---|---|---|
| Random walk | 750 | 100 | 130 | 0.61 | 1.000 | – | – | – | – |
| RW + drift | 750 | 99 | 130 | 0.60 | 0.995 | -1.09 | 0.276 | 58.0 | 0.208 |
| ARIMA | 750 | 100 | 130 | 0.61 | 1.002 | 0.19 | 0.847 | 56.4 | 0.168 |
| ETS (Holt teredam) | 750 | 101 | 131 | 0.61 | 1.006 | 0.78 | 0.433 | 51.6 | 0.234 |
| Gradient boosting | 750 | 114 | 144 | 0.69 | 1.112 | 3.34 | 0.001 | 51.2 | 0.508 |

### Horizon 20 hari kerja

| model | n | MAE (Rp) | RMSE (Rp) | MAPE (%) | RMSE relatif | DM | p DM | Arah benar (%) | p PT |
|---|---|---|---|---|---|---|---|---|---|
| Random walk | 750 | 203 | 258 | 1.23 | 1.000 | – | – | – | – |
| RW + drift | 750 | 194 | 252 | 1.18 | 0.977 | -1.17 | 0.243 | 65.3 | 0.946 |
| ARIMA | 750 | 193 | 252 | 1.17 | 0.977 | -1.24 | 0.215 | 64.4 | 0.045 |
| ETS (Holt teredam) | 750 | 202 | 258 | 1.22 | 1.000 | 0.03 | 0.974 | 52.9 | 0.101 |
| Gradient boosting | 750 | 260 | 327 | 1.59 | 1.280 | 3.05 | 0.002 | 50.1 | 0.793 |

![RMSE relatif](figures/02_rmse_relatif.png)

![Ramalan](figures/03_ramalan.png)

## Interval ramalan 90%

Cakupan menunjukkan berapa persen kurs aktual yang masuk dalam rentang ramalan. Interval score meningkat jika rentang terlalu lebar atau kurs jatuh jauh di luarnya.

| h | model | n | Cakupan (%) | Lebar rata-rata (Rp) | Interval score |
|---|---|---|---|---|---|
| 1 | RW + GARCH(1,1)-t | 750 | 90.7 | 203 | 1.68 |
| 1 | RW + kuantil empiris | 750 | 92.3 | 220 | 1.69 |
| 5 | RW + GARCH(1,1)-t | 750 | 91.1 | 458 | 3.58 |
| 5 | RW + kuantil empiris | 750 | 92.4 | 455 | 3.44 |
| 20 | RW + GARCH(1,1)-t | 750 | 91.7 | 937 | 7.16 |
| 20 | RW + kuantil empiris | 750 | 93.2 | 994 | 6.90 |

![Interval](figures/04_interval.png)

## Catatan

- Untuk h > 1, ramalan dari titik asal yang berdekatan saling tumpang tindih, sehingga galatnya berkorelasi. Uji DM sudah memperhitungkannya (Newey-West, lag h-1); uji PT belum, jadi p-value PT untuk h > 1 cenderung terlalu kecil.
- Kurs USD/IDR adalah kurs silang dari kurs referensi ECB, bukan JISDOR Bank Indonesia.