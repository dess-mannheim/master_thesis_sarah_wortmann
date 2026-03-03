from pathlib import Path
import re
import csv

# ---------------------------
# Maps, templates, and more
# ---------------------------
list_product_datasets = [
    ("cleaners", ["cleaners_c3", "cleaners_c6", "cleaners_c9"]),
    ("laptops", ["laptops_c3", "laptops_c6", "laptops_c9"]),
    ("light_bulbs", ["light_bulbs_c3", "light_bulbs_c6", "light_bulbs_c9"]),
    ("shavers", ["shavers_c3", "shavers_c6", "shavers_c9"])
]

CATEGORY_MAP ={
    3: ["parent_asin", "title", "description"],
    6: ["parent_asin", "title", "description", "average_rating", "rating_number", "price"],
    9: ["parent_asin", "title", "description", "store", "average_rating", "rating_number", "price", "features", "details"],
}

PRODUCT_SPLIT_PATTERN = re.compile(r"(?=#!#\s*parent_asin:)")
CATEGORY_PATTERN = re.compile(r"#!#\s*([a-zA-Z0-9_]+)\s*:")

PRODUCT_DIR = Path.cwd() / "data_products" / "products"
OUTPUT_DIR = Path.cwd() / "data_products" / "products_readable"

# ---------------------------
# Helpers
# ---------------------------
def get_text_from_dataset (subdataset):
    product_dataset_path = PRODUCT_DIR / f"{subdataset}.txt"
    with product_dataset_path.open("r", encoding="utf-8") as f:
        dataset_text = f.read().replace("\ufeff", "").replace("\r", "")
    return dataset_text

def parse_product_block (block, categories):
    product = {category: "" for category in categories}
    matches = list(CATEGORY_PATTERN.finditer(block))
    for index_position, match in enumerate(matches):
        category = match.group(1)
        if category not in categories:
            continue
        start = match.end()
        end = matches[index_position + 1].start() if index_position + 1 < len(matches) else len(block)
        value = block[start:end].strip().strip(",")
        product[category] = value
    return product

def build_products (dataset_text, categories):
    product_blocks = PRODUCT_SPLIT_PATTERN.split(dataset_text)
    products = []
    for block in product_blocks:
        block = block.strip()
        if not block:
            continue
        product = parse_product_block (block, categories)
        products.append(product)
    return products
    
def write_csv(products, categories, csv_path):
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=categories)
        writer.writeheader()
        for product in products:
            writer.writerow(product)

def write_txt(products, categories, txt_path):
    with txt_path.open("w", encoding="utf-8") as f:
        for product in products:
            for header in categories:
                value = product.get(header, "")
                f.write(f"{header}: {value}\n")
            f.write("\n\n")

# ---------------------------
# Create readable datasets
# ---------------------------
for product_type_name, dataset_sublist in list_product_datasets:
    for subdataset in dataset_sublist:
        number_of_categories = int(subdataset.split("_c")[-1])
        categories = CATEGORY_MAP[number_of_categories]
        dataset_text = get_text_from_dataset (subdataset)
        products = build_products (dataset_text, categories)
        csv_path = OUTPUT_DIR / f"{subdataset}.csv"
        txt_path = OUTPUT_DIR / f"{subdataset}.txt"
        write_csv(products, categories, csv_path)
        write_txt(products, categories, txt_path)