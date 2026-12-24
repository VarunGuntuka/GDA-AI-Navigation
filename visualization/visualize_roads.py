
import geopandas as gpd
import folium

# Load the extracted study-area roads
roads = gpd.read_parquet("indiranagar_roads.parquet")

# Convert road geometries to latitude/longitude
roads = roads.to_crs(epsg=4326)

# Find the centre of the study area
minx, miny, maxx, maxy = roads.total_bounds
center_lat = (miny + maxy) / 2
center_lon = (minx + maxx) / 2

# Create the interactive map
road_map = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=15,
    tiles="OpenStreetMap"
)

# Draw the road network
folium.GeoJson(
    roads,
    name="Extracted Road Network",
    style_function=lambda feature: {
        "color": "blue",
        "weight": 2
    }
).add_to(road_map)

folium.LayerControl().add_to(road_map)

# Save the map
road_map.save("indiranagar_roads_map.html")

print("Road map created successfully!")
print("Road features displayed:", len(roads))
print("Saved as: indiranagar_roads_map.html")
