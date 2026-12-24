import geopandas as gpd
from shapely.geometry import box

# Load the saved road network
input_file = "southern_roads.parquet"

print("Loading saved road network...")
roads = gpd.read_parquet(input_file)

print("Total road features:", len(roads))
print("Coordinate reference system:", roads.crs)

# Indiranagar study area (approximate bounding box)
min_lon, min_lat = 77.625, 12.965
max_lon, max_lat = 77.655, 12.990

study_area = gpd.GeoDataFrame(
    geometry=[box(min_lon, min_lat, max_lon, max_lat)],
    crs="EPSG:4326"
)

# Ensure both datasets use the same coordinate system
if roads.crs is None:
    raise ValueError("Road data has no coordinate reference system.")

study_area = study_area.to_crs(roads.crs)

# Select roads that intersect the study area
print("Filtering roads around Indiranagar...")
roads_local = gpd.clip(roads, study_area)

# Save the smaller dataset
output_file = "indiranagar_roads.parquet"
roads_local.to_parquet(output_file, index=False)

print("\nStudy-area extraction complete!")
print("Road features:", len(roads_local))
print("Saved as:", output_file)
