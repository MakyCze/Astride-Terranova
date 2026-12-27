# Astride-Terranova — Maps, Masks, Packs & Data Exports Reference

This document describes every **non-AWX** export format produced by **Astride-Terranova** (`Import / Export` tab and `terranova-format` crate), including exact bit depths, coordinate projections, categorical ID tables, CSV/JSON/GeoJSON schemas, and one-click folder pack layouts.

For the binary weather/climate/geology/food exchange container (`.awx` / `.awxm`) and live weather runtime, see **[AWX_FORMAT.md](AWX_FORMAT.md)**.

---

## 1. Universal Coordinate & Projection Convention

All exported 2D raster maps use a **2:1 Equirectangular** projection (`width = 2 × height`, selectable from `1024×512`, `2048×1024`, `4096×2048`, up to `8192×4096`):
- **Horizontal (`x ∈ [0, W)`):** `u = (x + 0.5) / W` maps `lon_deg = (u - 0.5) * 360°` (`-180°` West at left edge → `0°` Prime Meridian at center → `+180°` East at right edge, wrapping seamlessly).
- **Vertical (`y ∈ [0, H)`):** `v = (y + 0.5) / H` maps `lat_deg = (0.5 - v) * 180°` (`+90°` North Pole at top edge → `0°` Equator at center → `-90°` South Pole at bottom edge).
- **3D Unit Sphere (`terranova-core` / Project Astride convention):**
  `x = cos(lat) · cos(lon)`, `y = sin(lat)`, `z = cos(lat) · sin(lon)`.

---

## 2. Terrain & Core Planetary Raster Exports

| Export | Format | Encoding / Notes |
|---|---|---|
| **Heightmap** | `16-bit PNG`, `8-bit PNG`, `16-bit TIFF`, or raw `.r16` (unsigned 16-bit LE) | Linearly normalized between `[min_bathymetry_m, max_elevation_m]` when *Include Bathymetry* is enabled, or `[sea_level_m, max_elevation_m]` when disabled (`0` = floor, `65535` = peak). |
| **Shaded Color Map** | `24-bit RGB PNG` | Hypsometric elevation tint + directional hillshade + bathymetry shading + dry below-sea-level basins. |
| **Two-Tone Landmask** | `8-bit Grayscale PNG` | `255` = dry land (`land_mask == true`), `0` = ocean / liquid body. |
| **Tangent-Space Normal Map** | `24-bit RGB PNG` | OpenGL-style tangent-space normals `(R = X, G = Y, B = Z)` scaled by user *Normal Exaggeration* factor. |
| **Shoreline Modifier Mask** | `24-bit RGB PNG` | Color-coded coastal modifier mask (*Normal Beach*, *Cliff*, *Fjord*, *Delta/Marsh*, *Coral Reef*). |

---

## 3. Climate, Biomes, Hydrology & Cryosphere Maps

| Export | Format | Content |
|---|---|---|
| **Biomes Map** | `24-bit RGB PNG` | 18 physical planetary biomes + any user-defined custom biomes (`BiomeMap`). |
| **Rivers & Lakes Map** | `24-bit RGB PNG` | Strahler-scaled drainage rivers, freshwater exorheic lakes, saline endorheic lakes, and salt-flat playas. |
| **Rainfall & Watershed Basins** | `24-bit RGB PNG` | Annual precipitation shading combined with major continental watershed divides. |
| **Cryosphere Map** | `24-bit RGB PNG` | Shallow-Ice-Approximation (SIA) land glaciers, polar ice sheets, and seasonal/perennial sea ice. |

---

## 4. Surface Geology, Mineral Deposits & Food / Habitability Maps

The **Import / Export** tab supports exporting Geology & Food layers in **two styles** (both as individual single-asset PNGs and inside one-click folder packs):

### A. Colored Visual PNGs (`24-bit RGB PNG`)
Ready for atlases, worldbuilding presentations, and direct texture overlays:
- **Geology:** `surface_geology.png` (14 GLiM-inspired rock classes), `resources_all.png` / `resources_bronze_age.png` / `resources_iron_age.png` (or active view), `potential_bronze.png`, `potential_iron.png`, `potential_fuel.png`.
- **Food & Habitability (water worlds):** `soil_fertility.png`, `farmland_suitability.png` (green = rain-fed, teal = river-irrigated oasis/floodplain), `staple_foods.png`, `primary_lifestyles.png`, `population_capacity.png`.

### B. Raw Data / Shader Masks (`8-bit Grayscale PNG`)
Single-channel 8-bit masks designed for **Unity / Unreal / Godot shaders, procedural biome scatter, and economy/strategy engines**.

#### Geology Masks (`export_geology_mask_png`)
| File Stem | Encoding |
|---|---|
| `geology_rock_class_id.png` | Exact integer ID `0..=13` (see Rock Class table below). Sample with **Point / Nearest** filtering. |
| `geology_rock_hardness.png` | `0..=255` mapped linearly from climate-adjusted hardness `0.0..=1.0`. |
| `geology_rock_solubility.png` | `0..=255` mapped linearly from chemical/karst solubility `0.0..=1.0`. |
| `geology_bronze_potential.png` | `0..=255` composite Bronze Age potential (`Cu × Sn × Fuel`). |
| `geology_iron_potential.png` | `0..=255` composite Iron Age potential (`Fe × Fuel`). |
| `geology_fuel_potential.png` | `0..=255` composite Fuel potential (`Timber / Peat / Coal`). |
| `resource_<slug>.png` *(all 15)* | `0..=255` individual deposit richness (`0.0..=1.0`) for each of the 15 `ResourceKind` commodities. |

#### Food & Habitability Masks (`export_food_mask_png`)
Ocean cells (`land_mask == false`) are written as `0`.

| File Stem | Encoding |
|---|---|
| `food_soil_kind_id.png` | Exact integer ID `0..=10` (see Soil Kind table below). Sample with **Point / Nearest** filtering. |
| `food_soil_fertility.png` | `0..=255` mapped linearly from soil fertility `0.0..=1.0`. |
| `food_farmland_suitability.png` | `0..=255` mapped linearly from farmland suitability `0.0..=1.0`. |
| `food_growing_months.png` | `0..=255` normalized against `12 × (year_length_earth_days / 365.25)` months. |
| `food_harvests_per_year.png` | `0..=255` mapped linearly from `0.0..=3.0` harvests per planet year. |
| `food_staple_kind_id.png` | Exact integer ID `0..=7` (`0` = Barren/None; see Staple Kind table below). Sample with **Nearest**. |
| `food_lifestyle_kind_id.png` | Exact integer ID `0..=3` (`0` = Uninhabited, `1` = Farming, `2` = Herding, `3` = Fishing & Foraging). |
| `food_population_density_log.png` | `0..=255` log-scaled density: `round(clamp(ln(1 + people_per_km2) / ln(251), 0, 1) * 255)`. Inverse: `people_per_km2 = exp((val / 255) * ln(251)) - 1`. |

#### Categorical ID Lookup Tables
*(Also emitted verbatim inside `data/pack_manifest.json` and `AwxManifest`.)*

- **`RockClass` (`0..=13`):** `0` Oceanic Crust & Marine Sediment, `1` Young Sediment (Alluvium / Loess / Till / Erg), `2` Sandstone, `3` Shale & Mudstone, `4` Limestone & Carbonate, `5` Evaporite & Salt Beds, `6` Basalt & Flood Volcanics, `7` Andesite, Rhyolite & Tuff (Arc), `8` Granite & Plutonic Batholith, `9` Slate & Schist (Metamorphic), `10` Gneiss & Migmatite (Deep Roots), `11` Ancient Craton Shield, `12` Craton Greenstone Belt, `13` Ophiolite & Suture Mélange.
- **`SoilKind` (`0..=10`):** `0` Ocean / Barren, `1` River Alluvium (Silt), `2` Loess Wind-Silt, `3` Volcanic Ash / Basalt Soil, `4` Black Earth (Chernozem), `5` Temperate Loam, `6` Leached Tropical Laterite, `7` Acid Boreal Podzol, `8` Thin Mountain / Rocky Soil, `9` Arid Sand / Salt Crust, `10` Glacial Ice / Permafrost.
- **`StapleKind` (`0..=7`):** `0` Uninhabited / Barren, `1` Paddy Rice, `2` Wheat & Barley, `3` Maize, Millet & Sorghum, `4` Roots & Tubers, `5` Pastoral Herding, `6` Coastal / River Fishing, `7` Wild Plants & Game.
- **`LifestyleKind` (`0..=3`):** `0` Uninhabited, `1` Sedentary Farming, `2` Pastoral Herding, `3` Fishing & Foraging.

---

## 5. One-Click Folder Pack Layouts

### A. Geology & Food Pack (`export_geology_food_pack`)
```text
<selected_folder>/
├── colored/                        # Present when "Colored Visual PNGs" is checked
│   ├── surface_geology.png
│   ├── resources_all.png
│   ├── resources_bronze_age.png
│   ├── resources_iron_age.png
│   ├── potential_bronze.png
│   ├── potential_iron.png
│   ├── potential_fuel.png
│   ├── soil_fertility.png          # Food maps present on water worlds
│   ├── farmland_suitability.png
│   ├── staple_foods.png
│   ├── primary_lifestyles.png
│   └── population_capacity.png
├── masks/                          # Present when "Raw 8-bit Masks" is checked
│   ├── geology_rock_class_id.png
│   ├── geology_rock_hardness.png
│   ├── geology_rock_solubility.png
│   ├── geology_bronze_potential.png
│   ├── geology_iron_potential.png
│   ├── geology_fuel_potential.png
│   ├── food_soil_kind_id.png       # Food masks present on water worlds
│   ├── food_soil_fertility.png
│   ├── food_farmland_suitability.png
│   ├── food_growing_months.png
│   ├── food_harvests_per_year.png
│   ├── food_staple_kind_id.png
│   ├── food_lifestyle_kind_id.png
│   ├── food_population_density_log.png
│   └── resources/                  # All 15 individual resource richness masks (0..255)
│       ├── resource_copper.png
│       ├── resource_tin.png
│       ├── resource_iron.png
│       └── ... (15 files total)
└── data/
    ├── mineral_districts.csv
    ├── mineral_districts.geojson
    └── pack_manifest.json          # Resolution, projection & categorical ID tables
```

### B. Full World Map Pack (`export_full_world_pack`)
Organizes every solved subsystem into three clean folders:
- `terrain/` — `heightmap_16bit.png`, `shaded_color.png`, `landmask.png`, `normal_map.png`, `shoreline_mask.png`.
- `climate_and_biomes/` — `biomes.png`, `rivers_and_lakes.png`, `rainfall_and_basins.png`, `cryosphere.png` (each included if solved).
- `geology_and_food/` — Full Geology & Food Pack layout above (if solved).

---

## 6. Tabular, GIS & Vector Exports

### Mineral Districts CSV (`mineral_districts.csv`)
Columns: `name,resource,lat_deg,lon_deg,richness,rock_host,origin_story`

### Mineral Districts GeoJSON (`mineral_districts.geojson`)
Standard RFC 7946 `FeatureCollection` of `Point` features (`coordinates: [lon_deg, lat_deg]`) with `properties: { name, resource, richness, rock_host, origin_story }`.

### Vector Maps (`planet_vectors.svg` & `planet_vectors.geojson`)
Optional toggles for Coastlines, Strahler-filtered Rivers (`min_river_strahler`), Watershed Basin Divides, and Tectonic Plate Boundaries (`LineString` / `<path>` layers ready for QGIS, Inkscape, or Adobe Illustrator).

### Planetary Almanac JSON (`planetary_almanac.json`)
Comprehensive planetary report containing physical & orbital constants, landmass/ocean area fractions, elevation extremes, tectonic plate summary, global climate/hydrology/cryosphere statistics, biome area breakdown, and monthly climate profiles for every placed Weather Station.

### Weather Stations CSV (`weather_stations.csv`)
One row per Weather Station with coordinates, elevation, biome, Köppen-Geiger code, annual/min/max temperatures, annual rainfall, mean wind speed/direction, and solstice daylight hours.

---

## 7. Animated GIF Exports (`GIF89a`)
- **Weather Animation GIF:** Loops annual or window weather across selectable layers (*Composite*, *Temperature*, *Precipitation*, *Clouds*, *Pressure & Winds*, *Sea Temp & Currents*, *Snow & Sea Ice*).
- **Sunset / Sundown GIF:** 2D Equirectangular or 3D Ray-Cast Globe showing diurnal rotation, ring-shadow sweeps, and seasonal twilight.
- **Tectonic Drift GIF:** Plays back recorded geological epochs (Ma) across continental drift history.

---

## 8. Internal Project & Climate Archive Formats
- **`.terranova` (`TNVA01`):** Gzip-compressed full studio project (planet, star system, terrain, tectonics, stations, forcings, optional embedded climate or link to `.tnwxs`).
- **`.tnpx`:** 2D Pixel Map Editor draft (preserves high-resolution pixel landmask, heightmap, and relief-biome masks for iterative editing).
- **`.tnwx` / `.tnwxs` (`TNWXS003`):** Standalone weather archive and direct-to-disk chunked weather stream for massive multi-thousand-frame `L7–L10` simulations.
