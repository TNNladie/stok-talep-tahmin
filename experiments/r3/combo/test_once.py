"""R3 kilit noktası: dev'de seçilen L2 (λ=1.25) — test katlarında BİR kez. Referanslar karşılaştırma içindir."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.harness import load_daily
from experiments.r3 import harness_v2 as hv
from experiments.r3.combo import model as combo
d = load_daily()
out = {}
for name, fn in [("SECILEN_L2_lam1.25", combo.predict), ("ensemble_total (önceki stok çıktısı)", hv.ref_total),
                 ("ensemble (günlük)", hv.ref_ensemble), ("MA-28", hv.ref_ma28)]:
    r = hv.evaluate_v2(d, fn, "test", name)
    r.pop("_preds").to_parquet(Path(__file__).parent / f"test_preds_{name.split()[0]}.parquet") if name.startswith("SECILEN") else r.pop("_preds", None)
    out[name] = {k: v for k, v in r.items() if not k.startswith("_")}
    print(hv.show_v2(r) if hasattr(hv, "show_v2") else r, flush=True)
json.dump(out, open(Path(__file__).parent / "test_once.json", "w"), indent=1, default=str, ensure_ascii=False)
