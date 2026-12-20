"""
Synthetic pharmacy supply-chain dataset generator
=================================================
Business question: Which medicines are stocking out where and when, and how can
supply planning ensure availability without increasing overstocking?

What it simulates (weekly, per store x SKU):
  * Seasonal, regional demand (monsoon infections, winter respiratory, spring allergy...)
  * Negative-binomial (over-dispersed) demand + random outbreak spikes
  * FIFO batch inventory with shelf life -> expiry wastage
  * Stochastic supplier lead times + regional disruption windows
  * A deliberately imperfect baseline policy (rolling-average forecast, low safety
    stock) so stockouts AND expiry both occur -> something to diagnose and improve

Outputs (CSV, in --out):
  stores.csv, sku_master.csv, external.csv, sales_weekly.csv, inventory_batches.csv

Usage:
  python generate_pharmacy_data.py --out data --seed 42 --weeks 104
"""
import argparse
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. Master data
# ----------------------------------------------------------------------------
REGIONS = {
    "West":  ["Mumbai", "Pune", "Ahmedabad"],
    "North": ["Delhi", "Lucknow", "Chandigarh"],
    "South": ["Bengaluru", "Chennai", "Hyderabad", "Kochi"],
    "East":  ["Kolkata", "Bhubaneswar", "Guwahati"],
}
STORES_PER_CITY = 2

# mean extra lead-time weeks (lead time = 1 + Poisson(lam))
REGION_LT_LAMBDA = {"West": 0.3, "South": 0.5, "North": 0.7, "East": 1.1}

# how strongly each region feels each seasonal index
REGION_WEIGHTS = {
    "monsoon": {"West": 1.0, "East": 1.0, "South": 0.9, "North": 0.7},
    "winter":  {"North": 1.3, "East": 0.8, "West": 0.6, "South": 0.4},
    "allergy": {"North": 1.2, "West": 1.1, "East": 0.8, "South": 0.7},
    "summer":  {"North": 1.1, "West": 1.0, "East": 0.9, "South": 1.0},
}

# category: (meds, base weekly demand/store, shelf life months, unit cost INR,
#            criticality, pack size, {season index: amplitude})
CATALOG = {
    "Antibiotics": (["Amoxicillin 500mg", "Azithromycin 500mg", "Cefixime 200mg",
                     "Ciprofloxacin 500mg", "Doxycycline 100mg", "Metronidazole 400mg"],
                    30, (18, 30), (6, 18), "High", 10, {"monsoon": 0.5}),
    "Analgesic/Antipyretic": (["Paracetamol 650mg", "Ibuprofen 400mg", "Diclofenac 50mg",
                               "Aceclofenac 100mg"],
                              70, (24, 36), (1, 4), "Medium", 15, {"monsoon": 0.3, "winter": 0.2}),
    "Antihistamine": (["Cetirizine 10mg", "Levocetirizine 5mg", "Fexofenadine 120mg",
                       "Montelukast 10mg"],
                      35, (24, 36), (2, 9), "Low", 10, {"allergy": 0.8, "winter": 0.2}),
    "Antidiabetic": (["Metformin 500mg", "Glimepiride 2mg", "Sitagliptin 100mg",
                      "Insulin Glargine 100IU"],
                     40, (12, 30), (3, 450), "High", 10, {}),
    "Cardiac": (["Amlodipine 5mg", "Atorvastatin 10mg", "Telmisartan 40mg",
                 "Metoprolol 50mg", "Clopidogrel 75mg"],
                38, (24, 36), (2, 12), "High", 10, {"winter": 0.1}),
    "Gastro": (["Pantoprazole 40mg", "ORS Sachet", "Domperidone 10mg",
                "Ondansetron 4mg", "Racecadotril 100mg"],
               45, (18, 36), (1, 14), "Medium", 10, {"monsoon": 0.4, "summer": 0.3}),
    "Respiratory": (["Salbutamol Inhaler", "Dextromethorphan Syrup", "Budesonide Inhaler",
                     "Ambroxol Syrup"],
                    22, (12, 24), (30, 280), "High", 5, {"winter": 0.7, "allergy": 0.3}),
    "Vitamins": (["Vitamin D3 60k", "Vitamin C 500mg", "B-Complex", "Iron-Folic Acid",
                  "Calcium 500mg"],
                 50, (24, 36), (1, 8), "Low", 15, {"winter": 0.2}),
    "Dermatology": (["Clotrimazole Cream", "Betamethasone Cream", "Mupirocin Ointment",
                     "Calamine Lotion"],
                    18, (18, 30), (20, 120), "Low", 5, {"monsoon": 0.5}),
}


def build_stores(rng):
    rows, sid = [], 1
    for region, cities in REGIONS.items():
        for city in cities:
            for k in range(STORES_PER_CITY):
                rows.append(dict(store_id=f"ST{sid:03d}", city=city, region=region,
                                 store_size_factor=round(float(rng.lognormal(0, 0.3)), 3)))
                sid += 1
    return pd.DataFrame(rows)


def build_skus(rng):
    rows, i = [], 1
    for cat, (meds, base, shelf, cost, crit, pack, seas) in CATALOG.items():
        for med in meds:
            unit_cost = round(float(rng.uniform(*cost)), 2)
            rows.append(dict(
                sku_id=f"SKU{i:03d}", medicine=med, category=cat,
                base_weekly_demand=round(base * float(rng.lognormal(0, 0.35)), 1),
                shelf_life_days=int(rng.integers(shelf[0], shelf[1] + 1) * 30),
                unit_cost=unit_cost, mrp=round(unit_cost * 1.35, 2),
                criticality=crit, pack_size=pack,
                moq=pack * int(rng.integers(8, 26)),   # minimum order quantity (units)
            ))
            i += 1
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. Seasonality
# ----------------------------------------------------------------------------
def bump(week_start, center_md, sigma_weeks):
    """Gaussian bump in [0,1] centred on (month, day), wrapping across years."""
    doy = week_start.timetuple().tm_yday
    c = date(2001, *center_md).timetuple().tm_yday
    d = min(abs(doy - c), 365 - abs(doy - c)) / 7.0
    return float(np.exp(-0.5 * (d / sigma_weeks) ** 2))


def season_label(d):
    m = d.month
    return ("Winter" if m in (12, 1, 2) else "Summer" if m in (3, 4, 5)
            else "Monsoon" if m in (6, 7, 8, 9) else "Post-monsoon")


def base_indices(d):
    return {"monsoon": bump(d, (7, 25), 6), "winter": bump(d, (1, 5), 6),
            "allergy": bump(d, (3, 20), 4), "summer": bump(d, (5, 25), 5)}


def build_external(weeks, start, regions):
    rows = []
    for t in range(weeks):
        d = start + timedelta(weeks=t)
        idx = base_indices(d)
        for r in regions:
            row = dict(week_start=d, region=r, season=season_label(d))
            for k, v in idx.items():
                row[f"{k}_index"] = round(v * REGION_WEIGHTS[k][r], 3)
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 3. Simulation
# ----------------------------------------------------------------------------
def simulate(stores, skus, ext, weeks, start, rng, z_by_crit):
    ext_idx = ext.set_index(["week_start", "region"])
    week_dates = [start + timedelta(weeks=t) for t in range(weeks)]

    # regional supply disruption windows: lead time +2 weeks
    disruptions = {r: set() for r in REGIONS}
    for r in REGIONS:
        for _ in range(3):
            s = int(rng.integers(4, weeks - 6))
            disruptions[r].update(range(s, s + int(rng.integers(2, 5))))

    # category-region outbreak spikes: demand x1.8 for 2-3 weeks
    outbreaks = {}
    for r in REGIONS:
        for cat in CATALOG:
            s = set()
            for _ in range(int(rng.integers(1, 3))):
                a = int(rng.integers(0, weeks - 3))
                s.update(range(a, a + int(rng.integers(2, 4))))
            outbreaks[(r, cat)] = s

    sales_rows, batch_rows = [], []
    batch_id = 1

    for _, st in stores.iterrows():
        region = st.region
        lt_lam = REGION_LT_LAMBDA[region]
        for _, sk in skus.iterrows():
            shelf_w = sk.shelf_life_days / 7
            amps = CATALOG[sk.category][6]
            pop = float(rng.lognormal(0, 0.6))     # store-specific SKU popularity
            mu0 = sk.base_weekly_demand * st.store_size_factor * pop
            z = z_by_crit[sk.criticality]
            exp_lt = 1 + lt_lam

            # state
            batches = []          # dicts: id, qty, expiry_w, rec_w, sold, expired
            pipeline = {}         # arrival week -> qty
            hist = []
            init = int(mu0 * 3)
            batches.append(dict(id=batch_id, qty=init, left=init, expiry_w=int(shelf_w * rng.uniform(0.5, 0.8)),
                                rec_w=0, sold=0, expired=0))
            batch_rows.append(batches[-1])
            batch_id += 1

            for t, d in enumerate(week_dates):
                recv = 0
                if t in pipeline:
                    q = pipeline.pop(t)
                    # remaining shelf life at delivery: stock ages in warehouse/distribution;
                    # ~25% of deliveries arrive near-expiry (short-dated stock)
                    if rng.random() < 0.25:
                        rem = int(rng.integers(3, 10))
                    else:
                        rem = max(6, int(shelf_w * rng.uniform(0.1, 0.4)))
                    b = dict(id=batch_id, qty=q, left=q, expiry_w=t + rem,
                             rec_w=t, sold=0, expired=0)
                    batches.append(b); batch_rows.append(b); batch_id += 1
                    recv = q
                stock_start = sum(b["left"] for b in batches)

                # demand
                m = 1.0
                for k, amp in amps.items():
                    m += amp * ext_idx.loc[(d, region), f"{k}_index"]
                if t in outbreaks[(region, sk.category)] and amps:
                    m *= 1.8
                lam = mu0 * m * (1 + 0.10 * t / weeks)
                k_ = 8.0
                demand = int(rng.negative_binomial(k_, k_ / (k_ + lam)))

                # expire (before selling)
                expired = 0
                for b in batches:
                    if b["expiry_w"] <= t and b["left"] > 0:
                        expired += b["left"]; b["expired"] += b["left"]; b["left"] = 0
                batches = [b for b in batches if b["left"] > 0]

                # FIFO sell (earliest expiry first)
                batches.sort(key=lambda b: b["expiry_w"])
                need, sold = demand, 0
                for b in batches:
                    take = min(need, b["left"])
                    b["left"] -= take; b["sold"] += take; need -= take; sold += take
                    if need == 0:
                        break
                batches = [b for b in batches if b["left"] > 0]
                unmet = demand - sold
                stock_end = sum(b["left"] for b in batches)
                so_days = 0 if unmet == 0 else min(7, int(np.ceil(7 * unmet / max(demand, 1))))

                # baseline reorder policy: rolling 8-wk mean of SALES (censored), weak safety stock
                hist.append(sold)
                recent = hist[-8:]
                est = float(np.mean(recent)) if t > 0 else mu0
                sd = float(np.std(recent)) if len(recent) > 2 else 0.3 * est
                on_order = sum(pipeline.values())
                position = stock_end + on_order
                rop = est * exp_lt + z * sd * np.sqrt(exp_lt)
                ordered = 0
                if position <= rop:
                    target = est * (exp_lt + 2) + z * sd * np.sqrt(exp_lt + 2)
                    q = int(np.ceil(max(target - position, 0) / sk.pack_size) * sk.pack_size)
                    q = max(q, sk.moq)          # supplier MOQ -> overstock risk for slow movers
                    if q > 0:
                        lt = 1 + int(rng.poisson(lt_lam)) + (2 if t in disruptions[region] else 0)
                        pipeline[t + lt] = pipeline.get(t + lt, 0) + q
                        ordered = q

                sales_rows.append((d, st.store_id, sk.sku_id, demand, sold, unmet,
                                   stock_start, stock_end, recv, expired, ordered,
                                   on_order + ordered, int(unmet > 0), so_days,
                                   t in disruptions[region]))

    sales = pd.DataFrame(sales_rows, columns=[
        "week_start", "store_id", "sku_id", "units_demanded", "units_sold", "units_unmet",
        "stock_start", "stock_end", "units_received", "units_expired", "units_ordered",
        "on_order_end", "stockout_flag", "stockout_days", "supply_disruption_flag"])
    sales["supply_disruption_flag"] = sales["supply_disruption_flag"].astype(int)

    bt = pd.DataFrame(batch_rows)
    return sales, bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weeks", type=int, default=104)
    ap.add_argument("--start", default="2024-01-01")  # a Monday
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    start = date.fromisoformat(a.start)
    os.makedirs(a.out, exist_ok=True)

    stores, skus = build_stores(rng), build_skus(rng)
    ext = build_external(a.weeks, start, list(REGIONS))

    # baseline: low z => realistic stockouts. Tune these in your "improved policy" scenario.
    z_by_crit = {"High": 1.3, "Medium": 1.0, "Low": 0.6}
    sales, batches = simulate(stores, skus, ext, a.weeks, start, rng, z_by_crit)

    # build batch table with real dates & store/sku keys (re-run mapping from sales order)
    # (batch ids were assigned in store -> sku order, so we rebuild keys deterministically)
    keys = [(s, k) for s in stores.store_id for k in skus.sku_id]
    # map batches to series by walking in creation order
    series_of_batch = []
    # each series' batches are contiguous in batch_rows; recover via received_week resets
    cur, prev_rw = 0, None
    for _, b in batches.iterrows():
        if b.rec_w == 0 and prev_rw is not None:   # new series starts with an opening batch at week 0
            cur += 1
        series_of_batch.append(keys[cur]); prev_rw = b.rec_w
    batches["store_id"] = [k[0] for k in series_of_batch]
    batches["sku_id"] = [k[1] for k in series_of_batch]
    batches["received_date"] = [start + timedelta(weeks=int(w)) for w in batches.rec_w]
    batches["expiry_date"] = [start + timedelta(weeks=int(w)) for w in batches.expiry_w]
    batches["batch_id"] = ["B" + str(x).zfill(6) for x in batches.id]
    batches["qty_received"] = batches.qty
    batches["qty_sold"] = batches.sold
    batches["qty_expired"] = batches.expired
    batches["qty_remaining"] = batches.left
    batches = batches[["batch_id", "store_id", "sku_id", "received_date", "expiry_date",
                       "qty_received", "qty_sold", "qty_expired", "qty_remaining"]]

    stores.to_csv(f"{a.out}/stores.csv", index=False)
    skus.to_csv(f"{a.out}/sku_master.csv", index=False)
    ext.to_csv(f"{a.out}/external.csv", index=False)
    sales.to_csv(f"{a.out}/sales_weekly.csv", index=False)
    batches.to_csv(f"{a.out}/inventory_batches.csv", index=False)

    # ---- sanity summary ----
    m = sales.merge(stores, on="store_id").merge(skus, on="sku_id")
    print(f"sales_weekly rows: {len(sales):,} | batches: {len(batches):,}")
    print(f"Overall stockout rate (store-SKU-weeks): {m.stockout_flag.mean():.1%}")
    print(f"Fill rate: {m.units_sold.sum() / m.units_demanded.sum():.1%}")
    print(f"Expiry wastage (expired / received): {m.units_expired.sum() / m.units_received.sum():.1%}\n")
    print("Stockout rate by region:\n", m.groupby("region").stockout_flag.mean().map("{:.1%}".format), "\n")
    g = m.groupby("category").agg(stockout=("stockout_flag", "mean"),
                                  expired=("units_expired", "sum"), recv=("units_received", "sum"))
    g["wastage"] = g.expired / g.recv
    print(g[["stockout", "wastage"]].map("{:.1%}".format))


if __name__ == "__main__":
    main()
