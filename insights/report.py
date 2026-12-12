"""Paired relative log-rate RMSE using a circular moving-block bootstrap of forecast origins."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
df = pd.read_csv(out.parent/'reports/ramalan_titik.csv')
assert (df.tanggal_asal < df.tanggal_target).all()
df['loss'] = (df.y_ramal - df.y_aktual)**2
rng = np.random.default_rng(202612)
rows = []
for h, part in df.groupby('h'):
    assert part.groupby('tanggal_asal').y_aktual.nunique().eq(1).all()
    wide = part.pivot(index='tanggal_asal', columns='model', values='loss').sort_index()
    assert wide.notna().all().all()
    base = wide['Random walk'].to_numpy()
    n = len(wide)
    # Sample identical blocks for both models. Longer blocks test sensitivity to autocorrelation.
    for length in (20, 40, 60):
        starts = rng.integers(n, size=(2000, (n+length-1)//length))
        idx = ((starts[:,:,None] + np.arange(length)) % n).reshape(len(starts),-1)[:,:n]
        ref = base[idx].mean(axis=1)
        for name, col in wide.drop(columns='Random walk').items():
            loss = col.to_numpy()
            observed = 100*(np.sqrt(loss.mean()/base.mean())-1)
            boots = 100*(np.sqrt(loss[idx].mean(axis=1)/ref)-1)
            lo,hi = np.percentile(boots,[2.5,97.5])
            rows.append([h,name,n,length,observed,lo,hi,100*(loss<base).mean()])
result = pd.DataFrame(rows,columns=['days','model','origins','block','rmse_delta_pct','low_pct','high_pct','win_pct'])
ref = pd.read_csv(out.parent/'reports/metrik_titik.csv')
check = result.merge(ref,left_on=['days','model'],right_on=['h','model'],validate='many_to_one')
assert len(check)==len(result) and np.allclose(1+check.rmse_delta_pct/100,check['RMSE relatif'])
result.round(4).to_csv(out/'results.csv',index=False)

