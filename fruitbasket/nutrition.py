from .domain import CORE, FRUIT_CAPTIONS, ROOT, read_json

NUTRITION = read_json(ROOT / "config/nutrition.json")
FIELDS = ("kcal", "protein_g", "fat_g", "carbs_g")
BASIS_GRAMS = 100


def food_reference(key):
    food = NUTRITION["foods"][key]
    fdc_id = food["fdc_id"]
    return {
        "caption": CORE[key][1] if key in CORE else FRUIT_CAPTIONS.get(key, key),
        "description": food["description"],
        "note": food.get("note"),
        "per_100g": {"fdc_id": fdc_id, **{name: food[name] for name in FIELDS}},
        "source_url": f"https://fdc.nal.usda.gov/food-details/{fdc_id}/nutrients",
    }


def nutrition_reference(counts):
    return {"source": NUTRITION["source"], "basis_grams": BASIS_GRAMS,
            "foods": {key: food_reference(key) for key in NUTRITION["foods"] if counts.get(key, 0) > 0}}


def calculate(masses, counts):
    totals = dict.fromkeys(FIELDS, 0.0)
    portions = {}
    for key, grams in masses.items():
        if (not counts.get(key) or key not in NUTRITION["foods"] or type(grams) not in (float, int)
                or not 0 <= grams <= 100_000):
            raise ValueError(f"Некорректная масса для класса {key}.")
        reference = food_reference(key)
        values = {name: grams * reference["per_100g"][name] / BASIS_GRAMS for name in FIELDS}
        portions[key] = {**reference, "grams": grams, **{name: round(value, 2) for name, value in values.items()}}
        for name, value in values.items():
            totals[name] += value
    return {"source": NUTRITION["source"], "basis_grams": BASIS_GRAMS, "portions": portions,
            "totals": {name: round(value, 2) for name, value in totals.items()}}
