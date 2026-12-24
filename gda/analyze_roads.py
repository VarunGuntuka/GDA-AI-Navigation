import geopandas as gpd

# Load the extracted road network
roads = gpd.read_parquet("indiranagar_roads.parquet")

print("ROAD NETWORK ANALYSIS")
print("-" * 35)

# 1. Total road features
print("Total road features:", len(roads))

# 2. Coordinate reference system
print("Coordinate system:", roads.crs)

# 3. Check available columns
print("\nAvailable columns:")
print(roads.columns.tolist())

# 4. Check missing road names
if "name" in roads.columns:
    unnamed = roads["name"].isna().sum()
    print("\nRoad features without names:", unnamed)

# 5. Check road geometry types
print("\nGeometry types:")
print(roads.geometry.geom_type.value_counts())

# 6. Check road lengths
if "length" in roads.columns:
    print("\nRoad length statistics:")
    print(roads["length"].describe())