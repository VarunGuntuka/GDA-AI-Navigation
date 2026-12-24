
import geopandas as gpd
from pyrosm import OSM

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
PBF_FILE = "southern-zone-261025.osm.pbf"
PARQUET_FILE = "indiranagar_roads.parquet"

# Bounding box: min longitude, min latitude, max longitude, max latitude
BBOX = [77.625, 12.965, 77.655, 12.990]


# --------------------------------------------------
# HELPER: EXTRACT GEOMETRY ENDPOINTS
# --------------------------------------------------
def get_endpoints(geometry):
    """
    Return the first and last coordinates of a LineString
    or MultiLineString geometry.
    """
    if geometry is None or geometry.is_empty:
        return None, None

    if geometry.geom_type == "LineString":
        coords = list(geometry.coords)
        return tuple(coords[0]), tuple(coords[-1])

    if geometry.geom_type == "MultiLineString":
        parts = list(geometry.geoms)

        if not parts:
            return None, None

        # Use the first coordinate of the first part
        # and the last coordinate of the last part.
        return (
            tuple(parts[0].coords[0]),
            tuple(parts[-1].coords[-1])
        )

    return None, None


# --------------------------------------------------
# STEP 1: LOAD ORIGINAL OPENSTREETMAP DATA
# --------------------------------------------------
print("Loading original OSM data...")

osm = OSM(
    PBF_FILE,
    bounding_box=BBOX,
    keep_metadata=True
)

original = osm.get_network(
    network_type="driving",
    extra_attributes=["oneway"],
    tags_to_keep=["oneway"]
)

print(f"Original OSM roads loaded: {len(original)}")


# --------------------------------------------------
# STEP 2: LOAD EXTRACTED STUDY-AREA DATA
# --------------------------------------------------
print("Loading extracted road data...")

extracted = gpd.read_parquet(PARQUET_FILE)

print(f"Extracted roads loaded: {len(extracted)}")


# --------------------------------------------------
# STEP 3: MATCH ROADS USING OSM IDs
# --------------------------------------------------
original["id"] = original["id"].astype(str)
extracted["id"] = extracted["id"].astype(str)

original = original[["id", "oneway", "geometry"]].copy()

extracted = extracted[["id", "geometry"]].copy()

merged = original.merge(
    extracted,
    on="id",
    how="inner",
    suffixes=("_original", "_extracted")
)

# Restrict the comparison to roads explicitly marked oneway=yes.
oneway_roads = merged[
    merged["oneway"].astype(str).str.lower() == "yes"
].copy()

print(f"\nMatched roads: {len(merged)}")
print(f"Matched one-way roads: {len(oneway_roads)}")


# --------------------------------------------------
# STEP 4: COMPARE GEOMETRY DIRECTIONS
# --------------------------------------------------
same_direction = 0
reversed_direction = 0
different_geometry = 0
invalid_geometry = 0

for _, row in oneway_roads.iterrows():

    original_start, original_end = get_endpoints(
        row["geometry_original"]
    )

    extracted_start, extracted_end = get_endpoints(
        row["geometry_extracted"]
    )

    # Skip empty or unsupported geometries.
    if (
        original_start is None
        or original_end is None
        or extracted_start is None
        or extracted_end is None
    ):
        invalid_geometry += 1
        continue

    if (
        original_start == extracted_start
        and original_end == extracted_end
    ):
        same_direction += 1

    elif (
        original_start == extracted_end
        and original_end == extracted_start
    ):
        reversed_direction += 1

    else:
        different_geometry += 1


# --------------------------------------------------
# STEP 5: PRINT RESULTS
# --------------------------------------------------
print("\n" + "=" * 50)
print("ONE-WAY GEOMETRY DIRECTION VALIDATION")
print("=" * 50)

print(f"Matched one-way roads:       {len(oneway_roads)}")
print(f"Same endpoint direction:     {same_direction}")
print(f"Reversed endpoint direction: {reversed_direction}")
print(f"Different geometry:          {different_geometry}")
print(f"Invalid geometry:            {invalid_geometry}")

print("=" * 50)

if (
    same_direction == len(oneway_roads)
    and reversed_direction == 0
    and different_geometry == 0
    and invalid_geometry == 0
):
    print("RESULT: All matched one-way road geometries")
    print("preserve the same endpoint direction.")
else:
    print("RESULT: Some roads require further investigation.")

print(
    "\nIMPORTANT: Matching geometry direction does not, by itself, "
    "prove that the directed graph respects OSM travel restrictions."
)

# --------------------------------------------------
# STEP 6: INVESTIGATE MISMATCHED ROAD GEOMETRIES
# --------------------------------------------------
print("\n" + "=" * 70)
print("INVESTIGATING MISMATCHED ONE-WAY ROADS")
print("=" * 70)

mismatched_ids = []

for _, row in oneway_roads.iterrows():
    original_start, original_end = get_endpoints(
        row["geometry_original"]
    )

    extracted_start, extracted_end = get_endpoints(
        row["geometry_extracted"]
    )

    if (
        original_start is None
        or original_end is None
        or extracted_start is None
        or extracted_end is None
    ):
        continue

    same = (
        original_start == extracted_start
        and original_end == extracted_end
    )

    reversed_ = (
        original_start == extracted_end
        and original_end == extracted_start
    )

    if not same and not reversed_:
        mismatched_ids.append(row["id"])

print("Mismatched OSM road IDs:", mismatched_ids)

print("\nFirst 10 mismatched roads:")
print(
    oneway_roads[
        oneway_roads["id"].isin(mismatched_ids)
    ][["id", "oneway", "geometry_original", "geometry_extracted"]]
    .head(10)
    .to_string(index=False)
)