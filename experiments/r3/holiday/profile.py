import pandas as pd, numpy as np
d=pd.read_parquet('data/processed/daily.parquet'); L=pd.read_parquet('data/processed/lines.parquet')
L['item_id']=L.item_id.astype(str); d['item_id']=d.item_id.astype(str)
bulk=L.qty.where(L.qty>=200,0).groupby(L.date).sum()
tot=d.groupby('date').qty.sum(); op=d.groupby('date').is_open.max()
S=pd.DataFrame({'tot':tot,'bulk':bulk,'open':op}).fillna(0); S['base']=S.tot-S.bulk
print(S.loc['2009-12-01':'2009-12-09'].T)
def prof(cut,win_end,label):
    cut=pd.Timestamp(cut); h=S[(S.index<=cut)&(S.open>0)]; w=S[(S.index>cut)&(S.index<=win_end)&(S.open>0)]
    for n in (28,len(h)):
        hh=h.tail(n)
        print(label,'ref n_open=',len(hh),'win open=',len(w),
          {c:round(w[c].mean()/hh[c].mean(),3) for c in ('base','bulk','tot')}, 'win mean',w[['base','bulk','tot']].mean().round(0).to_dict(),'ref mean',hh[['base','bulk','tot']].mean().round(0).to_dict())
    # weekly
    wk=((w.index-cut).days-1)//7
    print(w.groupby(wk)[['base','bulk','tot']].mean().round(0).assign(n=w.groupby(wk).size()))
prof('2009-12-09','2010-01-06','2009')
prof('2010-12-09','2011-01-06','2010')
print(S.loc['2010-11-01':'2010-12-09'].query('open>0').assign(wk=lambda x:x.index.to_period('W')).groupby('wk')[['base','bulk']].mean().round(0))
print(S.loc['2009-12-01':'2010-01-31'].query('open>0').assign(wk=lambda x:x.index.to_period('W')).groupby('wk')[['base','bulk']].mean().round(0))
print(S.loc['2010-12-01':'2011-01-31'].query('open>0').assign(wk=lambda x:x.index.to_period('W')).groupby('wk')[['base','bulk']].mean().round(0))
print(op['2010-12-15':'2011-01-10'].to_string())
