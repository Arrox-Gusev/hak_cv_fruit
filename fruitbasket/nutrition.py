from math import isfinite

from .domain import ROOT, read_json

NUTRITION = read_json(ROOT / "config/nutrition.json")
FIELDS = ("kcal", "protein_g", "fat_g", "carbs_g")


def calculate(masses, counts):
    totals = dict.fromkeys(FIELDS, 0.0)
    portions = {}
    for key, grams in masses.items():
        if (not counts.get(key) or key not in NUTRITION["foods"] or type(grams) not in (float, int)
                or not isfinite(grams) or not 0 <= grams <= 100_000):
            raise ValueError(f"Некорректная масса для класса {key}.")
        food = NUTRITION["foods"][key]
        values = {name: grams * food[name] / 100 for name in FIELDS}
        portions[key] = {"grams": grams, "per_100g": food,
                         "source_url": f"https://fdc.nal.usda.gov/food-details/{food['fdc_id']}/nutrients",
                         **{name: round(value, 2) for name, value in values.items()}}
        for name, value in values.items():
            totals[name] += value
    return {"source": NUTRITION["source"], "portions": portions,
            "totals": {name: round(value, 2) for name, value in totals.items()}}
