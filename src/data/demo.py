"""Testler için sentetik haftalık talep tablosu (weekly.parquet şemasıyla aynı)."""
import numpy as np
import pandas as pd


def make_demo_weekly(n_items: int = 8, n_weeks: int = 110, seed: int = 42) -> pd.DataFrame:
    """Ürün x hafta ızgarasında sentetik talep üretir.

    Yıllık mevsimsellik (4. çeyrek zirvesi), gürültü, kesikli ürünler ve ara sıra büyük sıçramalar içerir.
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2009-12-07", periods=n_weeks, freq="W-MON")
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    season = 1 + 0.6 * np.exp(-((woy - 46) ** 2) / (2 * 5**2))
    store_open_days = np.where(rng.random(n_weeks) < 0.05, 4, 6).astype(int)
    store_qty = np.zeros(n_weeks)
    item_frames = []
    for i in range(n_items):
        base = rng.uniform(5, 60)
        lam = base * season
        if i % 4 == 3:  # kesikli ürün
            lam = lam * (rng.random(n_weeks) < 0.3) * 3
        qty = rng.poisson(np.maximum(lam, 0)).astype(float)
        spike = rng.random(n_weeks) < 0.02
        qty = qty + spike * rng.uniform(10, 20) * base
        store_qty += qty
        n_orders = np.minimum(qty, rng.integers(1, 12, n_weeks)).astype(int)
        item_frames.append(
            pd.DataFrame(
                {
                    "week": weeks,
                    "item_id": f"I{i:03d}",
                    "qty": qty,
                    "n_orders": n_orders,
                    "n_customers": np.minimum(n_orders, rng.integers(1, 8, n_weeks)).astype(int),
                    "price": base / 10 + rng.normal(0, 0.05, n_weeks),
                }
            )
        )
    df = pd.concat(item_frames, ignore_index=True)
    store_total = store_qty * rng.uniform(20, 30) + rng.uniform(0, 100, n_weeks)
    df["store_qty"] = np.tile(store_total, n_items)
    df["store_open_days"] = np.tile(store_open_days, n_items)
    return df.sort_values(["item_id", "week"]).reset_index(drop=True)
