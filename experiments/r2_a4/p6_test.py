"""TEST: yalnızca seçilen iki varyant, bir kez."""
from model import *
daily = load_daily()
out = {}
for fn, n in ((predict_daily, "daily"), (predict_total, "total")):
    r = evaluate(daily, fn, "test", n)
    print(show(r), flush=True)
    p = r["_preds"].rename(columns={"qty": "qty"})
    p[["item_id", "date", "qty", "pred", "fold"]].to_parquet(Path(__file__).parent / f"test_preds_{n}.parquet")
