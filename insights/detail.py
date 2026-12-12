from pathlib import Path
import csv

folder = Path(__file__).resolve().parent
with (folder / 'results.csv').open(encoding='utf-8-sig') as f:
    data = list(csv.DictReader(f))

rows = []
# A win means smaller absolute log-rate error at the same forecast origin.
# The same observed statistic is repeated across bootstrap lengths. Select it once.
columns = ['model','days','origins','wins','win_pct','rmse_delta_pct','low_pct','high_pct']
for r in data:
    if int(r['block'])!=20:
        continue
    n = int(r['origins'])
    wins = round(n*float(r['win_pct'])/100)
    assert abs(wins/n*100 - float(r['win_pct'])) < 0.0001
    rows.append([r['model'],r['days'],n,wins,r['win_pct'],r['rmse_delta_pct'],r['low_pct'],r['high_pct']])
assert len(rows)==12 and len({(r[0],r[1]) for r in rows})==12

assert rows and all(len(r) == len(columns) for r in rows)
with (folder / 'detail.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    writer.writerows(rows)
