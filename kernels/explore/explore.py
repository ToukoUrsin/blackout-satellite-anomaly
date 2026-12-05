
import glob, os, time, pandas as pd, numpy as np
t0=time.time()
base=[p for p in glob.glob('/kaggle/input/**/ESA-Mission1/ESA-Mission1', recursive=True)]
print('base', base)
b=base[0]
print(os.listdir(b)[:20])
for c in [41,42,43,44,45,46]:
    p=f'{b}/channels/channel_{c}/channel_{c}'
    if not os.path.exists(p):
        print('missing', p, os.listdir(f'{b}/channels/channel_{c}')); continue
    t=time.time()
    df=pd.read_pickle(p)
    print(c, type(df), getattr(df,'shape',None), df.dtypes.to_dict() if hasattr(df,'dtypes') else None, 'load', round(time.time()-t,1),'s')
    print(df.head(3)); print(df.tail(2))
    idx=df.index
    d=pd.Series(idx).diff().dt.total_seconds()
    print('dt quantiles', d.quantile([0,.01,.1,.5,.9,.99,.999,1]).to_dict())
    print('gaps>10min', (d>600).sum(), 'gaps>1h', (d>3600).sum(), 'gaps>1d', (d>86400).sum())
    v=df.iloc[:,0]
    print('value desc', v.describe().to_dict(), 'nunique', v.nunique())
    yr=v.groupby(idx.year).agg(['mean','std','count'])
    print(yr)
    if c in (41,44):
        # correlation sample
        pass
print('total', time.time()-t0)
