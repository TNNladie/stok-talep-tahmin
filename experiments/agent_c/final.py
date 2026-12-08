"""Ajan C — seçilen son yöntemi (best_ensemble.yaml) önbellekten val ve test'te değerlendirir.
Test tahminleri: python experiments/agent_c/members.py test lgbm_s42 lgbm_s1 lgbm_s2 lgbm_s3 lgbm_s4 med28_open
"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.agent_c.blend import SEEDS, add_context, fold_metrics, load  # noqa: E402

HERE = Path(__file__).resolve().parent
cfg = yaml.safe_load((HERE / "best_ensemble.yaml").read_text(encoding="utf-8"))
wb, wm = cfg["members"]["lgbm_bag5"]["weight"], cfg["members"]["med28_open"]["weight"]
s = cfg["global_scale"]
for split in ("val", "test"):
    df = add_context(load(split, SEEDS + ["med28_open"]), split)
    y, fold, op = df["qty"].to_numpy(float), df["fold"].to_numpy(), df["is_open"].to_numpy(float)
    bag = df[SEEDS].mean(axis=1).to_numpy()
    pred = np.clip(s * (wb * bag + wm * df["med28_open"].to_numpy()), 0, None) * op
    for name, p in [("referans lgbm_s42", df["lgbm_s42"].to_numpy()), ("lgbm_bag5", bag),
                    ("med28_open", df["med28_open"].to_numpy()), ("SECILEN", pred)]:
        mae, wape = fold_metrics(y, p, fold)
        print(f"[{split}] {name:<18} MAE={mae.mean():.3f} WAPE={wape.mean():.2f} kat_MAE={np.round(mae, 3).tolist()}")
    df.assign(pred=pred)[["item_id", "date", "fold", "qty", "pred"]].to_parquet(HERE / f"final_preds_{split}.parquet", index=False)
