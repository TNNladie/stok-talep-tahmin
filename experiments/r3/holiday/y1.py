from experiments.r3.holiday.holdout import *
m2,sd2,bd2=C['2011-12-09']; c2=pd.Timestamp('2011-12-09')
for my in (1,2):
    out,fb,fu=apply(m2,sd2,bd2,c2,dict(HC,max_years=my),('base','bulk')); print('max_years',my,round(out.pred.sum()), round((out.base*out.fb).sum()), round(1.25*(out.bulk*out.fu).sum()))
