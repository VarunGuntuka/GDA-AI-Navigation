
from pyrosm import OSM

pbf_file = "southern-zone-261025.osm.pbf"

print("Reading OpenStreetMap dataset...")
osm = OSM(pbf_file)

print("Extracting drivable roads...")
roads = osm.get_network(network_type="driving")

if roads is not None and not roads.empty:
    output_file = "southern_roads.parquet"

    print("Saving extracted roads...")
    roads.to_parquet(output_file, index=False)

    print("Road data saved successfully!")
    print("File:", output_file)
    print("Number of road segments:", len(roads))
else:
    print("No road segments were extracted.")
