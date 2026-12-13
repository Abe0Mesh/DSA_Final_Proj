"""Extract candy-related records from the current Open Food Facts database.
Run once. This is the data acquisition step, not the cleaning step.
Open Food Facts contributors, ODbL: https://world.openfoodfacts.org/data
"""
import csv
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
import pyarrow as pa
import pyarrow.parquet as pq

REPO = "openfoodfacts/product-database"
ROOT = Path(__file__).resolve().parent
CATEGORY_TAGS = {
    "en:gummi-candies", "en:chocolates", "en:chocolate-candies",
    "en:caramels", "en:soft-caramel-candy", "en:salted-butter-caramels",
    "en:chewing-gums", "en:bubble-gums"
}
NUTRIENTS = ["energy-kcal", "energy-kj", "fat", "saturated-fat",
             "carbohydrates", "sugars", "fiber", "proteins", "salt", "sodium"]
FIELDS = ["code", "product_name", "brands", "categories_tags", "ingredients_tags",
          "ingredients_n", "unknown_ingredients_n", "states_tags", "nutriments",
          "obsolete", "product_quantity_unit"]


def main():
    # Freeze the latest revision at the time this script is run.
    revision = HfApi().dataset_info(REPO).sha
    print("Source revision:", revision, flush=True)
    path = hf_hub_download(REPO, "food.parquet", repo_type="dataset", revision=revision)
    database = pq.ParquetFile(path)
    header = ["barcode", "source_snapshot", "product_name", "brands", "category_tags",
              "ingredient_tags", "ingredients_n", "unknown_ingredients_n", "states_tags",
              "obsolete", "quantity_unit"] + NUTRIENTS
    count = 0
    # Read in batches instead of loading millions of products into RAM.
    with open(ROOT / "candy_raw.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for batch in database.iter_batches(batch_size=4096, columns=FIELDS):
            tags = batch.column(FIELDS.index("categories_tags")).to_pylist()
            indices = [i for i, group in enumerate(tags) if CATEGORY_TAGS.intersection(group or [])]
            if not indices:
                continue
            for row in batch.take(pa.array(indices, type=pa.int32())).to_pylist():
                names = row["product_name"] or []
                name = next((x["text"] for x in names if x["lang"] == "main" and x["text"]), "")
                if not name and names:
                    name = names[0].get("text") or ""
                nutrients = {n["name"]: n.get("100g") for n in row["nutriments"] or []}
                writer.writerow([
                    row["code"], revision, name, row["brands"],
                    "|".join(row["categories_tags"] or []), "|".join(row["ingredients_tags"] or []),
                    row["ingredients_n"], row["unknown_ingredients_n"],
                    "|".join(row["states_tags"] or []), row["obsolete"], row["product_quantity_unit"]
                ] + [nutrients.get(key) for key in NUTRIENTS])
                count += 1
    print("Candidate records:", count)
    print("Saved", ROOT / "candy_raw.csv")


if __name__ == "__main__":
    main()
