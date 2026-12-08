"""Faz 3: seçilen kayıp/kırpma/ağırlık ile Optuna (TPE) hiperparametre araması — yalnızca val katları.

Kullanım: python experiments/agent_b/p3_optuna.py <etiket> <n_trials> '<json: sabit params>' '<json: run opts>'
Hedef: ölçeklenmiş val MAE (ölçek katsayısı aynı val katlarında seçilir).
"""
import json
import sys

import optuna

from common import HERE, base_params, load_daily, make_weight, run

tag, n_trials = sys.argv[1], int(sys.argv[2])
fixed = json.loads(sys.argv[3])
opts = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
if "half_life" in opts or "closed_w" in opts:
    opts["weight"] = make_weight(opts.pop("half_life", None), opts.pop("closed_w", 1.0))
if isinstance(opts.get("clip"), list):
    opts["clip"] = tuple(opts["clip"])

daily = load_daily()
bp = {k: v for k, v in base_params().items() if k != "tweedie_variance_power"}
start = {k: bp[k] for k in ("num_leaves", "min_child_samples", "learning_rate", "n_estimators",
                             "colsample_bytree", "subsample", "reg_lambda")}
start.update(reg_alpha=1e-3, min_split_gain=0.0, max_bin=255)


def objective(trial):
    p = dict(
        num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 150, log=True),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        n_estimators=trial.suggest_int("n_estimators", 300, 1500, step=100),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        min_split_gain=trial.suggest_float("min_split_gain", 0.0, 1.0),
        max_bin=trial.suggest_categorical("max_bin", [63, 127, 255]),
    )
    p.update(subsample_freq=1, verbose=-1, **fixed)
    r = run(f"optuna[{tag}] t{trial.number}", p, daily=daily, **opts)
    trial.set_user_attr("MAE_raw", r["MAE"])
    trial.set_user_attr("scale", r["best_scale"])
    trial.set_user_attr("WAPE_scaled", r["WAPE_scaled"])
    return r["MAE_scaled"]


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=5))
study.enqueue_trial(start)
optuna.logging.set_verbosity(optuna.logging.WARNING)
study.optimize(objective, n_trials=n_trials)
df = study.trials_dataframe()
df.to_csv(HERE / f"optuna_{tag}.csv", index=False)
print("EN İYİ:", study.best_value, study.best_params, study.best_trial.user_attrs)
