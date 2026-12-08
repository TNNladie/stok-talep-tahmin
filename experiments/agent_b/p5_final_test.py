"""Faz 5: seçilen TEK LightGBM konfigürasyonunun test katlarında bir kez ölçülmesi.
Ölçek katsayısı val'de seçilen sabit değerdir (test üzerinde tarama YAPILMAZ)."""
import json

import numpy as np
import yaml

from common import HERE, all_metrics, evaluate, fit_predict, get_feat, load_daily, make_weight

cfg = yaml.safe_load((HERE / "best_config.yaml").read_text(encoding="utf-8"))["lightgbm"]
params, s = cfg["params"], cfg["scale"]
W = make_weight(half_life=cfg["sample_weight"]["half_life_days"])
daily = load_daily()


def pf(df, cut, h):
    return fit_predict(get_feat(df, cut), cut, h, params, clip=cfg["target_clip_quantile"], weight=W)


out = {}
for split in ("val", "test"):
    r = evaluate(daily, pf, split, "final")
    p = r.pop("_preds")
    mets = [all_metrics(g["qty"], g["pred"] * s) for _, g in p.groupby("fold")]
    out[split] = {"MAE_raw": r["MAE"], "WAPE_raw": r["WAPE"], "fold_MAE_raw": r["fold_MAE"],
                  "MAE": round(float(np.mean([m["MAE"] for m in mets])), 3),
                  "WAPE": round(float(np.mean([m["WAPE"] for m in mets])), 3),
                  "fold_MAE": [round(m["MAE"], 3) for m in mets], "scale": s}
    p.to_parquet(HERE / "preds" / f"{split}__FINAL.parquet", index=False)
    print(split, out[split], flush=True)
(HERE / "final_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
