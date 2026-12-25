# Astride Weather Exchange Format & Developer Guide (`.awx` / `.awxm` v1)

**Astride Weather Exchange** is an open, compact, self-describing binary container format created by **Astride-Terranova** to export full planetary climate & live weather behavior for game engines (**Unity, Unreal Engine, Godot, Bevy**), **Project Astride (`astride_assistant`)**, worldbuilding tools, and external scripts.

Two companion extensions share the exact same container layout, channel order, and JSON manifest:
- **`.awx` (`AWX1`):** Universal 2:1 **Equirectangular** regular grid (`width × height`: `128×64`, `256×128`, `512×256`, or `1024×512`). Easiest to ingest into GPU shaders, Python, C#, C++, JavaScript, and standard 2D/3D engines.
- **`.awxm` (`AWXM`):** Native **Geodesic Icosahedral Voronoi Mesh** (`level L`, `10·4^L + 2` cells). Zero polar distortion and zero resampling loss; ideal for Rust / Project Astride native spherical runtimes.

---

## Table of Contents
1. [Binary Container Layout](#1-binary-container-layout-little-endian)
2. [Planar `f16` Channel Order & Coordinate Conventions](#2-channel-order--coordinate-conventions)
3. [Manifest JSON Schema (`AwxManifest`)](#3-manifest-metadata--replay-recipes-awxmanifest)
4. [Rust Integration (`terranova-format` Zero-UI Runtime)](#4-rust-runtime-usage-terranova_formatawxweatherruntime)
5. [Cross-Language Implementation Guide (Python, Unity/C#, Godot, Unreal/C++)](#5-cross-language-implementation-guide)
6. [Synthesizing Live Weather, Diurnal Waves & Merging Storms](#6-implementing-live-weather--merging-storms)
7. [Companion Data Exports (Almanac JSON, Stations CSV, Vectors)](#7-companion-exports)

---

## 1. Binary Container Layout (Little-Endian)

Every `.awx` and `.awxm` file consists of a fixed 8-byte header followed by three length-prefixed blocks:

| Offset / Field | Type | Description |
|---|---|---|
| `magic` | `[u8; 4]` | `b"AWX1"` (Equirectangular) or `b"AWXM"` (Geodesic Mesh) |
| `version` | `u16` LE | Format version (currently `1`) |
| `flags` | `u16` LE | Bit `0`: gzip-compressed payloads (`1`); Bit `1`: static maps present (`1`) |
| `manifest_len` | `u32` LE | Byte length of UTF-8 JSON manifest |
| `manifest_json` | `[u8; manifest_len]` | Self-describing UTF-8 JSON `AwxManifest` |
| `static_len` | `u32` LE | Byte length of static-channels block (gzip-compressed if `flags & 1 != 0`) |
| `static_payload` | `[u8; static_len]` | IEEE-754 `binary16` (`f16` LE) array: `5 × N` values (`10 × N` uncompressed bytes) |
| `frames_len` | `u32` LE | Byte length of keyframe cube (gzip-compressed if `flags & 1 != 0`) |
| `frames_payload` | `[u8; frames_len]` | IEEE-754 `binary16` (`f16` LE) array: `K × 17 × N` values (`34 × K × N` uncompressed bytes) |

### Sample Count `N` and Coordinate Mapping
- **`AWX1` (Equirectangular):** `N = width × height`, stored row-major (`x` varies fastest, index `i = y * width + x`):
  - `x = 0` corresponds to `lon = -180°` (West), `x = width - 1` wraps seamlessly to `+180°` (East):
    `u = ((lon_deg / 360.0) + 0.5) mod 1.0`, `fx = u * width - 0.5`
  - `y = 0` corresponds to `lat = +90°` (North Pole), `y = height - 1` to `-90°` (South Pole):
    `v = clamp(0.5 - lat_deg / 180.0, 0.0, 1.0)`, `fy = v * height - 0.5`
- **`AWXM` (Geodesic Mesh):** `N = 10 × 4^level + 2`, indexed in standard `terranova_core::GeodesicMesh::build(level)` vertex order.

### IEEE-754 `binary16` (`f16`) Decoding
Payloads store standard IEEE-754 half-precision floats (`1` sign bit, `5` exponent bits with bias `15`, `10` mantissa bits) in little-endian `u16`:
- `exp == 0`: zero (if `mant == 0`) or subnormal `(-1)^sign × 2^-14 × (mant / 1024)`
- `1 <= exp <= 30`: normal `(-1)^sign × 2^(exp - 15) × (1 + mant / 1024)`
- `exp == 31`: `±Inf` (if `mant == 0`) or `NaN`
*(Python `numpy.frombuffer(..., dtype='<f2')`, C# `BitConverter.UInt16BitsToHalf`, C++/GLSL/HLSL `unpackHalf2x16` / `f16tof32` decode this natively.)*

---

## 2. Channel Order & Coordinate Conventions

All vector fields use the local surface tangent frame:
- **`u` component:** positive **Eastward** (`m/s`) — i.e., a Westerly wind blowing from West to East has `u > 0`.
- **`v` component:** positive **Northward** (`m/s`) — i.e., a Southerly wind blowing from South to North has `v > 0`.
- **Compass heading (flow direction):** `atan2(u, v)` in degrees `0°..360°` (`0°` = blowing North, `90°` = East, `180°` = South, `270°` = West).

### Static Block (`5 × N` planar `f16` values)
For channel `c ∈ [0, 5)` and sample `i ∈ [0, N)`, linear index = `c * N + i`:

| Channel | Name | Units / Encoding |
|---:|---|---|
| `0` | `elevation_m` | meters relative to datum (`sea_level_m` in manifest) |
| `1` | `land_mask` | `1.0` = land, `0.0` = ocean / liquid surface |
| `2` | `biome_id` | integer `BiomeKind` (`0..17`) or user custom biome ID (`>= 100`) |
| `3` | `river_discharge_m3s` | m³/s (clamped to `65,000` for `f16` range) |
| `4` | `glacier_ice_m` | meters of land ice / glacier thickness |

### Keyframe Cube (`K × 17 × N` planar `f16` values)
For keyframe `k ∈ [0, K)`, channel `c ∈ [0, 17)`, sample `i ∈ [0, N)`, linear index = `(k * 17 + c) * N + i`:

| Channel | Name | Units / Range |
|---:|---|---|
| `0` | `air_temp_c` | °C (2 m surface air temperature) |
| `1` | `sea_temp_c` | °C (sea-surface temperature on ocean; skin temp on land) |
| `2` | `pressure_hpa` | hPa (mean sea-level pressure) |
| `3` | `wind_lower_u` | m/s (Eastward lower-troposphere / surface wind) |
| `4` | `wind_lower_v` | m/s (Northward lower-troposphere / surface wind) |
| `5` | `wind_upper_u` | m/s (Eastward upper jet stream, ~260 hPa) |
| `6` | `wind_upper_v` | m/s (Northward upper jet stream, ~260 hPa) |
| `7` | `ocean_u` | m/s (Eastward surface ocean current) |
| `8` | `ocean_v` | m/s (Northward surface ocean current) |
| `9` | `precip_mm_day` | mm/day (liquid + snow water equivalent) |
| `10` | `snow_frac` | `0.0..1.0` (fraction of precipitation falling as snow/ice) |
| `11` | `humidity` | `0.0..1.0` (surface relative humidity) |
| `12` | `cloud_low` | `0.0..1.0` (low stratus / marine stratocumulus) |
| `13` | `cloud_mid` | `0.0..1.0` (mid frontal / orographic clouds) |
| `14` | `cloud_high` | `0.0..1.0` (high cirrus / convective anvil clouds) |
| `15` | `sea_ice_m` | meters (floating sea-ice thickness) |
| `16` | `snow_depth_m` | meters SWE (land snowpack depth) |

**Total Cloud Cover Combination (Random-Overlap Formula):**
```text
total_cloud = 1.0 - (1.0 - cloud_low) * (1.0 - cloud_mid) * (1.0 - cloud_high)
```

---

## 3. Manifest Metadata & Replay Recipes (`AwxManifest`)

The UTF-8 JSON manifest is completely self-describing:

```json
{
  "format": "AWX1 (Equirectangular)",
  "version": 1,
  "generator": "Astride-Terranova 1.0.0",
  "planet_name": "Earth",
  "diameter_km": 12742.0,
  "gravity_ms2": 9.80665,
  "surface_pressure_bar": 1.01325,
  "day_length_hours": 24.0,
  "year_length_earth_days": 365.256,
  "axial_tilt_deg": 23.4393,
  "eccentricity": 0.0167,
  "retrograde": false,
  "tidally_locked": false,
  "liquid_name": "Water (H2O)",
  "freezing_point_c": 0.0,
  "sea_level_m": 0.0,
  "has_rings": false,
  "ring_inner_alt_km": 0.0,
  "ring_outer_alt_km": 0.0,
  "ring_inclination_deg": 0.0,
  "grid": { "kind": "Equirectangular", "width": 256, "height": 128 },
  "is_periodic_full_year": true,
  "sim_start_day": 0.0,
  "sim_end_day": 365.256,
  "keyframe_year_fracs": [0.0, 0.0208, "..."],
  "keyframe_sim_days": [0.0, 7.61, "..."],
  "keyframe_day_fracs": [0.5, 0.5, "..."],
  "static_channels": ["elevation_m", "land_mask", "biome_id", "river_discharge_m3s", "glacier_ice_m"],
  "keyframe_channels": ["air_temp_c", "sea_temp_c", "..."],
  "markov_params": {
    "synoptic_persistence_days": 3.2,
    "diurnal_land_swing_c": 9.5,
    "diurnal_ocean_swing_c": 1.4,
    "storm_pressure_drop_hpa": 14.0,
    "wind_gust_variability": 0.35,
    "precip_intermittency": 1.45,
    "storm_activity": 1.0
  },
  "forcing_recipes": { "...": "Updrafts, Jet Streams, Swirls, Static/Dynamic Thermal Sources" },
  "custom_biomes": [],
  "global_mean_temp_c": 15.1,
  "global_mean_sst_c": 14.2,
  "global_mean_precip_mm_yr": 1185.0
}
```

### Temporal Interpolation Rules
- If `is_periodic_full_year == true`: wrap `sim_day` modulo `year_length_earth_days`, convert to `yf = (sim_day / year_length_earth_days) mod 1.0`, bracket `yf` in `keyframe_year_fracs` (wrapping `K-1 → 0`), and linearly blend frames `i0` and `i1`.
- If `is_periodic_full_year == false` (partial-year, multi-year, or mixed-interval timelines): clamp `sim_day` to `[keyframe_sim_days[0], keyframe_sim_days[K-1]]` and binary-search `keyframe_sim_days` for the exact bracketing pair `(i0, i1, t)`.

---

## 4. Rust Runtime Usage (`terranova_format::AwxWeatherRuntime`)

`terranova-format` ships with a **100% UI-independent** runtime (`AwxWeatherRuntime` + `StormSimCache`, zero `egui` or `wgpu` dependencies). Add it directly to your Rust game, server, or tool (`Cargo.toml`):

```toml
[dependencies]
terranova-format = { path = "../Astride-Terranova/crates/terranova-format" }
```

### A. Quick Queries & 7-Day Forecasts
```rust
use std::path::Path;
use terranova_format::AwxWeatherRuntime;

fn query_weather() -> Result<(), String> {
    // Loads either .awx (equirectangular) or .awxm (native geodesic mesh) automatically!
    let rt = AwxWeatherRuntime::load(Path::new("earth.awx"))?;

    // 1. Continuous interpolated seasonal baseline at (lat_deg, lon_deg, sim_day)
    let base = rt.sample_climate(51.5, -0.1, 185.0);
    println!("Baseline: {:+.1}°C, {:.1} mm/day", base.air_temp_c, base.precip_mm_day);

    // 2. Deterministic Live Weather (diurnal wave + synoptic fronts + active merging cyclones!)
    let world_seed = 2026;
    let now = rt.sample_live_weather(51.5, -0.1, 185.0, 14.5, world_seed);
    println!(
        "{} {} {:+.1}°C (feels {:+.1}°C) | Wind {:.1} m/s (gust {:.1}) | {:.1} hPa",
        now.icon, now.condition, now.temp_c, now.feels_like_c,
        now.wind_speed_ms, now.wind_gust_ms, now.pressure_hpa
    );
    if let Some(alert) = &now.active_storm {
        println!("STORM ALERT: {alert}");
    }

    // 3. Multi-day local forecast (automatically evolves storms day-by-day!)
    for d in rt.sample_forecast(51.5, -0.1, 185.0, 7, world_seed) {
        println!(
            "Day +{}: {} {} {:+.0}/{:+.0}°C | {}% precip ({:.1} mm)",
            d.day_offset, d.icon, d.condition, d.high_temp_c, d.low_temp_c,
            d.precip_prob_pct, d.expected_precip_mm
        );
    }
    Ok(())
}
```

### B. 60 FPS Real-Time Game / Map Loop (Cached Merging Storms)
When querying weather every frame (for players, NPCs, ships, or a full-planet weather radar texture), keep a persistent `StormSimCache` and refresh `AwxStormSnapshot` **once per frame** (`< 0.01 ms` when playing forward):

```rust
use terranova_format::{AwxWeatherRuntime, StormSimCache};

let rt = AwxWeatherRuntime::load(Path::new("planet.awx"))?;
let mut storm_cache = StormSimCache::default();
let seed = 2026;

// Inside your game/render tick:
let sim_day: f64 = 185.25;
let utc_hour: f64 = 12.0; // planet-wide UTC clock

// 1. Advance/interpolate all Tropical Cyclones, Frontal Lows & Fujiwhara mergers once per frame!
let storm_snap = rt.storm_snapshot_cached(&mut storm_cache, sim_day, seed);
for st in &storm_snap.storms {
    println!(
        "{} {} ({}) at ({:+.1}°, {:+.1}°) {:.0} hPa, {:.0} m/s, merged ×{}",
        st.kind.short_icon(), st.name, st.category_label(),
        st.lat_deg, st.lon_deg, st.central_pressure_hpa, st.max_wind_ms, st.merge_count + 1
    );
}

// 2. Query zero-allocation fast sample (great for shaders/maps/thousands of particles):
let fast = rt.sample_live_fast_with_storms(Some(&storm_snap), 25.8, -80.2, sim_day, utc_hour, seed);

// 3. Or full human-readable weather + active storm warning for a player/town:
let local_hr = (utc_hour + (-80.2 / 360.0) * rt.manifest.day_length_hours)
    .rem_euclid(rt.manifest.day_length_hours);
let player_wx = rt.sample_live_weather_with_storms(
    Some(&storm_snap), 25.8, -80.2, sim_day, local_hr, seed
);
```

---

## 5. Cross-Language Implementation Guide

### Python Reference Reader (`.awx` `AWX1`)
Dependencies: standard library (`struct`, `json`, `gzip`) + `numpy`.

```python
import gzip, json, struct
import numpy as np

class AwxReader:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            magic = f.read(4)
            assert magic == b"AWX1", f"Expected AWX1 equirectangular .awx, got {magic!r}"
            version, flags = struct.unpack("<HH", f.read(4))
            assert version == 1
            compressed = bool(flags & 1)

            m_len, = struct.unpack("<I", f.read(4))
            self.manifest = json.loads(f.read(m_len).decode("utf-8"))

            s_len, = struct.unpack("<I", f.read(4))
            s_raw = gzip.decompress(f.read(s_len)) if compressed else f.read(s_len)

            f_len, = struct.unpack("<I", f.read(4))
            f_raw = gzip.decompress(f.read(f_len)) if compressed else f.read(f_len)

        self.w = self.manifest["grid"]["width"]
        self.h = self.manifest["grid"]["height"]
        self.k = len(self.manifest["keyframe_sim_days"])
        # Planar f16 -> float32 arrays: static[5, H, W], frames[K, 17, H, W]
        self.static = np.frombuffer(s_raw, dtype="<f2").astype(np.float32).reshape(5, self.h, self.w)
        self.frames = np.frombuffer(f_raw, dtype="<f2").astype(np.float32).reshape(self.k, 17, self.h, self.w)

    def sample_climate(self, lat_deg: float, lon_deg: float, sim_day: float) -> dict:
        # 1. Temporal bracket
        if self.manifest["is_periodic_full_year"] and self.k > 1:
            yr = max(self.manifest["year_length_earth_days"], 1.0)
            yf = (sim_day / yr) % 1.0
            yfs = self.manifest["keyframe_year_fracs"]
            i0 = max((j for j, t in enumerate(yfs) if t <= yf), default=self.k - 1)
            i1 = (i0 + 1) % self.k
            t0, t1 = yfs[i0], yfs[i1]
            yq = yf
            if t1 <= t0:
                t1 += 1.0
                if yq < t0: yq += 1.0
            ft = float(np.clip((yq - t0) / max(t1 - t0, 1e-9), 0.0, 1.0))
        else:
            days = self.manifest["keyframe_sim_days"]
            d = float(np.clip(sim_day, days[0], days[-1]))
            idx = int(np.searchsorted(days, d, side="right"))
            i0 = max(0, min(idx - 1, self.k - 1))
            i1 = min(i0 + 1, self.k - 1)
            ft = 0.0 if i0 == i1 else (d - days[i0]) / max(days[i1] - days[i0], 1e-9)

        # 2. Bilinear equirectangular lookup (wrap longitude, clamp latitude)
        u = ((lon_deg / 360.0) + 0.5) % 1.0
        v = float(np.clip(0.5 - lat_deg / 180.0, 0.0, 1.0))
        fx, fy = u * self.w - 0.5, v * self.h - 0.5
        x0 = int(np.floor(fx)) % self.w
        x1 = (x0 + 1) % self.w
        y0 = int(np.clip(np.floor(fy), 0, self.h - 1))
        y1 = min(y0 + 1, self.h - 1)
        tx, ty = fx - np.floor(fx), float(np.clip(fy - np.floor(fy), 0.0, 1.0))

        def bilerp(arr2d):
            top = arr2d[y0, x0] * (1 - tx) + arr2d[y0, x1] * tx
            bot = arr2d[y1, x0] * (1 - tx) + arr2d[y1, x1] * tx
            return float(top * (1 - ty) + bot * ty)

        out = {}
        for c, name in enumerate(self.manifest["static_channels"]):
            out[name] = bilerp(self.static[c])
        for c, name in enumerate(self.manifest["keyframe_channels"]):
            v0 = bilerp(self.frames[i0, c])
            v1 = bilerp(self.frames[i1, c])
            out[name] = v0 * (1.0 - ft) + v1 * ft
        return out
```

### Unity (C#) / Godot / Unreal (C++) GPU Texture Packing Recipe
For zero-CPU-cost world-space weather shaders in Unity, Godot, or Unreal:
1. Parse the `AWX1` header, decompress `static_payload` and `frames_payload` via `GZipStream` / `zlib` (already built into .NET, Godot, and Unreal), and read the planar `half` (`f16`) arrays.
2. Pack the active two bracketing keyframes `(k0, k1)` (or all `K` frames into a `Texture2DArray`) into four `RGBA16F` textures per keyframe:
   - **`TexWeatherA` (`RGBA16F`):** `(air_temp_c, sea_temp_c, pressure_hpa, humidity)`
   - **`TexWeatherB` (`RGBA16F`):** `(wind_lower_u, wind_lower_v, wind_upper_u, wind_upper_v)`
   - **`TexWeatherC` (`RGBA16F`):** `(precip_mm_day, snow_frac, sea_ice_m, snow_depth_m)`
   - **`TexWeatherD` (`RGBA16F`):** `(cloud_low, cloud_mid, cloud_high, ocean_speed)`
3. Set texture wrap mode to **`Repeat` on U (longitude)** and **`Clamp` on V (latitude)** — hardware bilinear filtering gives exact spherical-continuous climate sampling at every pixel!
4. Blend `lerp(tex_k0, tex_k1, ft)` in the shader using the temporal weight `ft` computed on CPU once per frame.

---

## 6. Implementing Live Weather & Merging Storms

An `.awx` file stores **baseline seasonal/sub-daily climate** plus the exact behavior recipe (`markov_params` + `forcing_recipes`). To reproduce Terranova's real-time local weather in another engine:

1. **Diurnal Heating Wave (East-to-West):**
   - Compute local solar hour from global UTC hour: `local_hour = (utc_hour + (lon_deg / 360.0) * day_length_hours) mod day_length_hours`.
   - Diurnal wave peaks ~2.5 h after solar noon and bottoms near 04:00:
     `diurn_wave = sin((local_hour / day_length_hours - 0.35) * 2π)`
   - Scale clear-sky swing by `(1 - 0.58 * total_cloud)` using `diurnal_land_swing_c` (land) or `diurnal_ocean_swing_c` (ocean).
2. **Synoptic Fronts & Rainfall Intermittency:**
   - Sample a 2-octave 3D noise field on the unit sphere `(cos(lat)cos(lon), sin(lat), cos(lat)sin(lon))` drifting over `sim_day / synoptic_persistence_days` to get a smooth regional high/low anomaly `fair_anom ∈ [-1, +1]`.
   - Shift pressure by `fair_anom * storm_pressure_drop_hpa`, boost clouds & wind gusts where `fair_anom < 0`, and gate `precip_mm_day` into realistic wet/dry showers using `precip_intermittency`.
3. **Dynamic Tropical & Frontal Cyclones with Fujiwhara Mergers:**
   - If using Rust, call `AwxWeatherRuntime::storm_snapshot_cached` directly (zero re-implementation needed!).
   - If porting to C#/C++: step a lightweight list of up to `24` point vortices every `3 hours` (`0.125 d`), steering along `0.65 * wind_lower + 0.35 * wind_upper` + poleward beta-drift; intensify tropical vortices over `sea_temp_c > freezing_point_c + 24.5°C` with low shear (`|wind_upper - wind_lower| < 20 m/s`), apply mutual cyclonic orbiting + inward pull when two storms are within `2.15 * (R_A + R_B)`, and merge them when `< 0.80 * (R_A + R_B)` (`dp_new = hypot(dp_a, dp_b) * 1.12`).

---

## 7. Companion Exports

Alongside `.awx` / `.awxm`, Astride-Terranova exports developer-friendly companion files from the **Import / Export** tab:
- **`planetary_almanac.json`:** Global physical constants, orbital parameters, landmass/ocean stats, climate/hydrology/cryosphere summaries, biome coverage percentages, and per-station monthly summaries.
- **`weather_stations.csv`:** Spreadsheet-ready coordinates, elevation, biome, Köppen code, mean/min/max temperatures, rainfall, winds, and annual daylight extremes for every placed Weather Station.
- **`planet_vectors.svg` & `planet_vectors.geojson`:** Crisp GIS/Illustrator-ready layers for Coastlines, Strahler-scaled Rivers, Watershed Divides, and Tectonic Plate Boundaries.
- **`.tnwxs` (`TNWXS003`):** Internal direct-to-disk chunked climate archive used by Terranova for massive multi-thousand-frame `L7–L10` simulations (linked by path in `.terranova` project files).
