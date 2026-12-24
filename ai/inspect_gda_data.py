from pathlib import Path
import geopandas as gpd

# Identify project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# GDA dataset
DATA_FILE = PROJECT_ROOT / "data" / "indiranagar_roads.parquet"

print("PROJECT ROOT:", PROJECT_ROOT)
print("DATA FILE:", DATA_FILE)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

# Load dataset
roads = gpd.read_parquet(DATA_FILE)

print("\n========== DATASET OVERVIEW ==========")

print("Total road segments:", len(roads))
print("Total columns:", len(roads.columns))

print("\n========== COLUMN INFORMATION ==========")

print(roads.dtypes)

print("\n========== MISSING VALUES ==========")

print(roads.isnull().sum())

print("\n========== ROAD CLASSIFICATION ==========")

print(roads["highway"].value_counts(dropna=False))

print("\n========== ROAD ATTRIBUTES ==========")

for column in [
    "length",
    "lanes",
    "maxspeed",
    "surface",
    "smoothness",
    "oneway",
    "highway"
]:
    if column in roads.columns:
        print(f"\n{column}:")
        print(roads[column].value_counts(dropna=False).head(10))

print("\n========== SAMPLE RECORDS ==========")

print(roads.head(5).drop(columns="geometry").to_string())

print("\nDataset inspection completed!")