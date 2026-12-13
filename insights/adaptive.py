"""Execute from Forecasting-Kurs-Rupiah: python insights/adaptive.py
Walk-forward ensemble on archived log forecasts. Requires numpy and pandas.
"""
import numpy as np
import pandas as pd
from pathlib import Path

out=Path(__file__).resolve().parent
df=pd.read_csv(out.parent/'reports/ramalan_titik.csv',parse_dates=['tanggal_asal','tanggal_target'])
benchmark='Random walk'
models=[benchmark,'RW + drift','ARIMA','ETS (Holt teredam)','Gradient boosting']
assert (df.tanggal_target>df.tanggal_asal).all()
rng=np.random.default_rng(20261213)
results=[]
for h,part in df.groupby('h'):
    by_date=part.groupby('tanggal_asal',sort=True)
    assert by_date[['y_asal','y_aktual','tanggal_target']].nunique().eq(1).all().all()
    actual=by_date.y_aktual.first().to_numpy()
    target=by_date.tanggal_target.first().to_numpy()
    fc=part.pivot(index='tanggal_asal',columns='model',values='y_ramal').sort_index()[models]
    assert len(fc)==750 and fc.notna().all().all()
    assert np.all(np.diff(target)>np.timedelta64(0,'D'))
    assert np.allclose(fc[benchmark],by_date.y_asal.first())
    a=fc.to_numpy()
    # Strict cutoff: the realized rate must pre-date the new forecast.
    stops=np.searchsorted(target,fc.index.to_numpy(),side='left')
    eligible=np.where(stops>=126)[0]
    assert (target[stops[eligible]-1]<fc.index.to_numpy()[eligible]).all()
    # Identical dates for every model and both lookbacks.
    compare=fc.iloc[eligible].copy()
    compare['Equal blend']=a[eligible].mean(axis=1)
    for length in (63,126):
        mix=[]
        for t in eligible:
            history=slice(stops[t]-length,stops[t])
            mse=np.mean((a[history]-actual[history,None])**2,axis=0)
            inv=1/np.maximum(mse,1e-12)
            mix.append(a[t]@(inv/inv.sum()))
        compare[f'Adaptive {length}']=mix
    truth=actual[eligible]
    n=len(truth)
    sq=(compare.to_numpy()-truth[:,None])**2
    diff_rp=np.exp(compare.to_numpy())-np.exp(truth[:,None])
    for block in (20,40,60):
        starts=rng.integers(n,size=(2000,(n+block-1)//block))
        idx=((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
        ref=sq[:,0][idx].mean(axis=1)
        for j,name in enumerate(compare.columns):
            loss=sq[:,j]
            delta=100*(np.sqrt(loss.mean()/sq[:,0].mean())-1)
            lo,hi=np.percentile(100*(np.sqrt(loss[idx].mean(axis=1)/ref)-1),[2.5,97.5])
            results.append(dict(days=h,model=name,n=n,block=block,
                first_origin=str(compare.index[0].date()),last_origin=str(compare.index[-1].date()),
                log_rmse_delta_pct=delta,lo=lo,hi=hi,
                rmse_idr=np.sqrt(np.mean(diff_rp[:,j]**2)),mae_idr=np.abs(diff_rp[:,j]).mean()))
res=pd.DataFrame(results).round(4)
res.to_csv(out/'adaptive.csv',index=False)
print(res[res.block==20].drop(columns=['block','first_origin','last_origin']).to_string(index=False))
