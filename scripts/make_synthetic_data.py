"""Create a small synthetic data set in the TVs-all-merged.json format.

ONLY for smoke-testing the code; results on this data say nothing about the real data set.
Shops use different unit spellings on purpose (", inches, -inch, Hz/Hertz, lbs./pounds,
Watts/W, cd/m2) and some numbers collide across attributes (60W power vs 60 kWh energy).
"""
import argparse
import json
import random
import string

SHOPS = ["Amazon.com", "Newegg.com", "Best-Buy.com", "TheNerds.net"]
BRANDS = ["Samsung", "LG", "Sony", "Sharp", "Vizio", "Panasonic", "Toshiba"]


def model_id(rng, brand):
    return (brand[:2].upper() + "".join(rng.choices(string.ascii_uppercase, k=2))
            + "".join(rng.choices(string.digits, k=4)) + rng.choice(["", "A", "AF", "U"]))


def make_product(rng, shop, mid, brand, size, hz, res, lb, watts, nits, kwh):
    kg = round(lb * 0.4536, 1)
    feats = {}
    if shop == "Amazon.com":
        title = f'{brand} {mid} {size}" Class {res} {hz}Hz LED TV'
        feats = {"Brand Name": brand, "Screen Size": f"{size} inches", "Refresh Rate": f"{hz} Hz",
                 "Item Weight": f"{lb} pounds", "Power Consumption": f"{watts} Watts"}
    elif shop == "Newegg.com":
        title = f'{brand} {size}" {res} {hz}Hz LED-LCD HDTV - {mid}'
        feats = {"Brand": brand, "Screen Size": f'{size}"', "Refresh Rate": f"{hz}Hz",
                 "Weight": f"{lb} lbs.", "Power": f"{watts}W", "Brightness": f"{nits} cd/m2"}
    elif shop == "Best-Buy.com":
        title = f'{brand} - {size}" Class / LED / {res} / {hz}Hz / HDTV'
        feats = {"Brand": brand, "Screen Size Class": f"{size} inches", "Refresh Rate": f"{hz} Hz",
                 "Product Weight": f"{lb} lbs. ({kg} kg)", "Brightness": f"{nits} Nit",
                 "Annual Energy Consumption": f"{kwh} kWh"}
    else:
        title = f"{brand} {mid} {size}-inch {res} TV"
        feats = {"Brand": brand, "Screen Size": f"{size}-inch", "Refresh Rate": f"{hz} Hertz",
                 "Weight": f"{lb} pounds", "Wattage": f"{watts} watts"}
    feats = {k: v for k, v in feats.items() if rng.random() > 0.1}  # missing attributes
    return {"shop": shop, "url": f"http://{shop.lower()}/{mid}", "modelID": mid,
            "title": title, "featuresMap": feats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_tvs.json")
    ap.add_argument("--models", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    data = {}
    for i in range(args.models):
        brand = rng.choice(BRANDS)
        mid = model_id(rng, brand)
        size = rng.choice([32, 40, 46, 50, 55, 60, 65])
        hz = rng.choice([60, 120, 240])
        res = rng.choice(["720p", "1080p", "4K"])
        lb, watts = round(rng.uniform(20, 90), 1), rng.choice([60, 90, 120, 150])
        nits, kwh = rng.choice([250, 300, 450, 500]), rng.choice([60, 90, 120])
        n_shops = 1 if i % 3 == 0 else rng.choice([2, 3, 4])  # a third are singletons
        shops = rng.sample(SHOPS, n_shops)
        data[mid] = [make_product(rng, s, mid, brand, size, hz, res, lb, watts, nits, kwh) for s in shops]

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"wrote {sum(len(v) for v in data.values())} products / {len(data)} models to {args.out}")


if __name__ == "__main__":
    main()
