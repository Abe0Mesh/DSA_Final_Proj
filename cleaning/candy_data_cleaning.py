"""Clean the existing candy_raw.csv; no new download or external libraries.
Data: Open Food Facts contributors (ODbL).
Class labels come from category tags, not nutrition or ingredient predictors.
"""
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = {
    "Caramel": ["en:caramels", "en:soft-caramel-candy", "en:salted-butter-caramels"],
    "Chewing Gum": ["en:chewing-gums", "en:bubble-gums"],
    "Chocolate": ["en:chocolates", "en:chocolate-candies"],
    "Gummy": ["en:gummi-candies"]
}
EXCLUDED = ["en:spreads", "en:desserts", "en:biscuits", "en:cakes", "en:beverages",
            "en:ice-creams-and-sorbets", "en:food-supplements", "en:sauces", "en:popcorn",
            "en:marshmallows", "en:lollipops", "en:liquid-caramel", "en:caramel-spreads"]
NUMERIC = {
    "energy_kcal_100g": "energy-kcal", "fat_100g": "fat", "saturated_fat_100g": "saturated-fat",
    "carbohydrates_100g": "carbohydrates", "sugars_100g": "sugars", "fiber_100g": "fiber",
    "proteins_100g": "proteins", "salt_100g": "salt"
}
# Match whole tags or ingredient-name families, not arbitrary substrings.
INGREDIENTS = {
    "contains_cocoa": ["cocoa", "cacao", "kakao", "chocolate", "dark-chocolate",
                       "milk-chocolate", "white-chocolate", "unsweetened-chocolate"],
    "contains_milk": ["milk", "whole-milk", "skimmed-milk", "semi-skimmed-milk",
                      "dried-milk", "skim-milk", "powdered-milk", "whey", "sweet-whey",
                      "lactose", "casein", "caseinate", "sodium-caseinate", "calcium-caseinate",
                      "butter", "butterfat", "cream", "milkfat", "anhydrous-milk-fat",
                      "condensed-milk", "evaporated-milk", "lait", "milch", "leche"],
    "contains_gelatin": ["gelatin", "gelatine", "gelatins", "gelatines", "gelatina",
                         "gelatine-alimentaire", "beef-gelatin", "beef-gelatine", "bovine-gelatin",
                         "bovine-gelatine", "pork-gelatin", "pork-gelatine", "porcine-gelatin",
                         "porcine-gelatine", "fish-gelatin", "fish-gelatine", "e441"],
    "contains_pectin": ["pectin", "pectins", "pectine", "pectina", "pektin", "e440", "e440i", "e440ii"],
    "contains_citric_acid": ["citric-acid", "acide-citrique", "acido-citrico", "e330"],
    "contains_corn_syrup": ["corn-syrup", "maize-syrup", "high-fructose-corn-syrup",
                           "corn-glucose-syrup", "glucose-syrup-from-corn", "glucose-syrup-from-maize"],
    "contains_palm_oil": ["palm-oil", "palm-fat", "palm-kernel-oil", "palm-kernel-fat", "palm-olein",
                         "hydrogenated-palm-oil", "hydrogenated-palm-kernel-oil"],
    "contains_peanuts": ["peanut", "peanuts", "groundnut", "groundnuts", "arachide", "arachides"]
}
PREDICTORS = list(NUMERIC) + list(INGREDIENTS)
HEADER = ["barcode", "source_url", "source_snapshot", "candy_type"] + PREDICTORS


def candy_type(row):
    tags = row["category_tags"].split("|")
    if any(tag in tags for tag in EXCLUDED) or any("assorted" in tag for tag in tags):
        return None
    matches = []
    for label, categories in CLASSES.items():
        if any(tag in tags for tag in categories):
            matches.append(label)
    if len(matches) == 1:
        return matches[0]
    return None


def number(value):
    try:
        value = float(value)
        if 0 <= value < float("inf"):
            return value
    except (ValueError, TypeError):
        pass
    return None


def nutrition(row):
    values = {name: number(row[key]) for name, key in NUMERIC.items()}
    kj = number(row["energy-kj"])
    sodium = number(row["sodium"])
    if values["energy_kcal_100g"] is None and kj is not None:
        values["energy_kcal_100g"] = kj / 4.184
    if values["salt_100g"] is None and sodium is not None:
        values["salt_100g"] = sodium * 2.5
    for name, value in values.items():
        maximum = 900 if name == "energy_kcal_100g" else 100
        if value is not None and value > maximum:
            values[name] = None
    for smaller, larger, tolerance in [("sugars_100g", "carbohydrates_100g", 1),
                                        ("saturated_fat_100g", "fat_100g", 0.5)]:
        if values[smaller] is not None and values[larger] is not None:
            if values[smaller] > values[larger] + tolerance:
                values[smaller] = None
    macros = [values[key] for key in ["fat_100g", "carbohydrates_100g", "proteins_100g"]]
    if None not in macros and sum(macros) > 105:
        for key in ["fat_100g", "carbohydrates_100g", "proteins_100g"]:
            values[key] = None
    energy = values["energy_kcal_100g"]
    if energy is not None and kj is not None and abs(energy - kj / 4.184) > max(10, 0.05 * energy):
        values["energy_kcal_100g"] = None
    salt = values["salt_100g"]
    if salt is not None and sodium is not None and abs(salt - sodium * 2.5) > max(0.05, 0.1 * salt):
        values["salt_100g"] = None
    return values


def ingredient_match(tag, name, terms):
    # Reject explicit absence, traces and artificial flavour tags.
    words = tag.split("-")
    if any(word in words for word in ["free", "without", "non", "no", "traces", "trace", "flavor", "flavour", "flavoring", "flavouring", "aroma", "substitute", "alternative", "replacement", "artificial"]):
        return False
    if name == "contains_milk":
        plant = ["cocoa", "cacao", "peanut", "almond", "cashew", "coconut", "shea", "soy",
                 "soya", "oat", "rice", "hazelnut", "vegetable", "plant", "vegan"]
        if any(word in words for word in plant) or tag.startswith(("cream-of-tartar", "butter-beans")):
            return False
    if name == "contains_gelatin" and any(word in words for word in ["vegan", "vegetarian", "plant"]):
        return False
    for term in terms:
        if tag == term or tag.startswith(term + "-"):
            return True
    # Gelatin and pectin may be described by their origin or type.
    if name in ["contains_gelatin", "contains_pectin"]:
        return any(tag.endswith("-" + term) for term in terms)
    return False


def ingredients(row):
    tags = []
    for tag in row["ingredient_tags"].split("|"):
        # Strip the language prefix, e.g. en:beef-gelatine.
        tag = tag.strip().lower().split(":", 1)[-1].replace("_", "-").replace(" ", "-")
        if tag:
            tags.append(tag)
    total = number(row["ingredients_n"])
    complete = (bool(tags) and total is not None and total >= 3
                and number(row["unknown_ingredients_n"]) == 0
                and "en:ingredients-completed" in row["states_tags"].split("|"))
    values = {}
    for name, terms in INGREDIENTS.items():
        found = any(ingredient_match(tag, name, terms) for tag in tags)
        # No confirmed absence from an incomplete list.
        values[name] = 1 if found else (0 if complete else None)
    # Generic syrup/oil does not establish the original plant source.
    if values["contains_corn_syrup"] == 0 and any("glucose-syrup" in tag for tag in tags):
        values["contains_corn_syrup"] = None
    if values["contains_palm_oil"] == 0 and any(tag.startswith(("vegetable-oil", "vegetable-fat")) for tag in tags):
        values["contains_palm_oil"] = None
    return values


def completeness(product):
    return sum(product[name] is not None for name in PREDICTORS)


def clean_data(filename):
    products = []
    with open(filename, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            label = candy_type(row)
            code = row["barcode"]
            if label is None or row["obsolete"].lower() in ["true", "1"] or not row["product_name"].strip():
                continue
            if not code.isdigit() or len(code) not in [8, 12, 13, 14] or row["quantity_unit"] in ["ml", "cl", "l"]:
                continue
            nums = nutrition(row)
            if sum(value is not None for value in nums.values()) < 5:
                continue
            product = {"barcode": code, "source_url": "https://world.openfoodfacts.org/product/" + code,
                       "source_snapshot": row["source_snapshot"], "candy_type": label}
            product.update(nums)
            product.update(ingredients(row))
            product["brand"] = row["brands"].strip().lower()
            product["name"] = row["product_name"].strip().lower()
            products.append(product)
    return products


def remove_duplicates(products):
    # Prefer the most complete version of a repeated product.
    products.sort(key=lambda p: (-completeness(p), p["barcode"]))
    seen_codes = set()
    seen_products = set()
    unique = []
    for p in products:
        code = p["barcode"].lstrip("0")
        key = (p["brand"], p["name"], tuple(p[name] for name in NUMERIC))
        if code in seen_codes or (all(key[:2]) and key in seen_products):
            continue
        seen_codes.add(code)
        seen_products.add(key)
        unique.append(p)
    return unique


def sample_classes(products, n=250):
    rng = random.Random(42)
    selected = []
    for label in CLASSES:
        group = [p for p in products if p["candy_type"] == label]
        group.sort(key=lambda p: p["barcode"])
        print(label, "available:", len(group))
        if len(group) < n:
            raise ValueError(label + " has fewer than " + str(n) + " eligible records")
        # Same completeness rule for every class. Randomize ties, not values.
        rng.shuffle(group)
        group.sort(key=completeness, reverse=True)
        selected.extend(group[:n])
    return sorted(selected, key=lambda p: (p["candy_type"], p["barcode"]))


def check_quality(products):
    """Report quality using the actual selected rows, without imputing anything."""
    issues = []
    rows = []
    n = len(products)
    assert n == 1000
    assert len({p["barcode"] for p in products}) == n
    assert all(sum(p["candy_type"] == label for p in products) == 250 for label in CLASSES)
    total_missing = 0
    for name in PREDICTORS:
        values = [p[name] for p in products if p[name] is not None]
        missing = n - len(values)
        total_missing += missing
        percent = 100 * missing / n
        distinct = len(set(values))
        zeros = values.count(0) if name in INGREDIENTS else ""
        ones = values.count(1) if name in INGREDIENTS else ""
        rows.append([name, missing, round(percent, 2), distinct, zeros, ones])
        print(name, "missing:", round(percent, 2), "%", "distinct:", distinct,
              "zeros:", zeros, "ones:", ones)
        if distinct < 2:
            issues.append(name + " has no usable variation")
        if percent > 50:
            issues.append(name + " is more than 50% missing")
        if name in INGREDIENTS and distinct == 2 and min(zeros, ones) < 10:
            issues.append(name + " has fewer than 10 observations of one binary value; consider excluding it")
    overall = 100 * total_missing / (n * len(PREDICTORS))
    print("Overall missing:", round(overall, 2), "%")
    print("Complete records:", sum(completeness(p) == len(PREDICTORS) for p in products))
    if overall > 20:
        issues.append("Overall missingness exceeds the suggested 20% review threshold")
    # Class-level coverage matters even when overall missingness is low.
    for label in CLASSES:
        group = [p for p in products if p["candy_type"] == label]
        average = sum(completeness(p) for p in group) / len(group)
        print(label, "average observed predictors:", round(average, 2))
        if average < 12:
            issues.append(label + " averages fewer than 12 observed predictors")
    return rows, issues


def main():
    products = clean_data(ROOT / "candy_raw.csv")
    print("Qualifying records:", len(products))
    products = remove_duplicates(products)
    print("After duplicate removal:", len(products))
    selected = sample_classes(products)
    quality, issues = check_quality(selected)
    output = ROOT / "candy_classification_improved.csv"
    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    with open(ROOT / "candy_quality_report.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["predictor", "missing_count", "missing_percent", "distinct_values", "zeros", "ones"])
        writer.writerows(quality)
    print("Saved", len(selected), "products to", output)
    if issues:
        print("REVIEW REQUIRED before using this dataset:")
        for issue in issues:
            print("-", issue)
    else:
        print("Basic quality checks passed. Review category labels and duplicates before analysis.")


if __name__ == "__main__":
    main()
