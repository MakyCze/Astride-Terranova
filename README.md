# Astride-Terranova v1.3.0

**Astride-Terranova** is a standalone Rust planetary geology, spherical plate tectonics, surface lithology & mineral resources, orbital insolation, hydrology, cryosphere, biome, agricultural habitability, and GPU-accelerated 5-layer climate studio built for **Project Astride** and fictional worldbuilding.

Design custom planets (or multi-body star systems with co-orbital worlds and multi-band planetary rings), sculpt or import terrain up to 16K resolution, simulate autonomous Wilson-cycle plate tectonics, synthesize surface geology & mineral districts, run a hardware GPU-accelerated 5-layer primitive-equation atmosphere & shallow-water ocean solver, carve geology-coupled rivers and glaciers, classify physical biomes & soils/food habitability, watch live merging cyclones & hurricanes at 60 FPS, and export everything for game engines, maps, and stories.

---

## Key Features

### Planetary Physics & Star System Builder
- **Full Planetary Scaling (`500 km – 50,000 km` diameter):** Auto-derived or manually overridden surface gravity, escape velocity, atmospheric pressure, scale height, lapse rate, day length, year length, axial tilt, eccentricity, retrograde spin, and tidal locking.
- **Composition Presets & Reverse Gravity Solver:** 7 interior presets (*Rocky/Silicate, Iron-Rich, Light Silicate, Ocean/Ice, Ice Giant, Gas Giant, Custom*) with bidirectional calculation of bulk density, radius, and mass directly from target sea-level gravity.
- **Full-Screen Star System & Co-Orbital Creator:** Multi-star systems, co-orbital binary planets (barycenter pairs like Astride's *Decillon–Leiner*), Trojan L4/L5 worlds, habitable moons, orbital inclinations & ascending nodes on every body, interactive 2D top-down Orrery, simulable planet switcher, and `.tnsys` save/load.
- **Planet Weather Modes & Exotic Liquids:** Full liquid/weather simulation, **Dry Atmosphere** (wind-only desert worlds), and **Airless** (no atmosphere/liquids), plus Water default and experimental exotic liquid cycles (Methane, Ammonia, CO₂, or custom phase curves).
- **Official Real-Earth Benchmark Preset:** One-click NASA/ETOPO Earth heightmap, exact Earth/Sun/Moon orbital mechanics, 8 real-world verification stations, and pre-tuned GPU climate defaults.

### Terrain, Map Import, Coastlines & Dual 2D/3D Studio
- **Synchronized 2D Map & 3D Globe Viewports:** 2D Equirectangular & Equal-Area Mollweide views (default) plus toggleable `wgpu` ray-cast 3D Globe with axial tilt, live lighting, animated clouds, and 3D planetary rings (side-by-side or stacked with draggable splitter).
- **Multiresolution Geodesic Mesh (`L5–L10`) & 16K Pixel Map Editor:** Geodesic icosahedral Voronoi meshes from `10,242` (`L5`) up to `10.49M` (`L10`) cells with zoom-adaptive HD detail tiles, plus a full-screen non-mesh 2D Pixel Map Editor (`512×256` up to `16384×8192`) with sparse-patch undo/redo.
- **Heightmap & Two-Tone Import + Land–Ocean Smoothing:** Arbitrary aspect-ratio import with **Stretch**, **Crop 2:1**, **Ocean Pad**, and **Tile** solvers, color-palette grayscale conversion alerts, R/G/B balance, contrast/gamma/levels preview, below-sea-level dry-basin bounds, and uncapped **Land–Ocean Transition Smoothing** (`km`, strength, target, curve presets, power exponent) with live curve graph & live Creator map preview.
- **Hybrid Generator, Relief Synthesizer v2 & Drafts:** Default **Hybrid Tectonic + Organic** continent generator, 14 paintable land/ocean height-biome relief masks with oriented asymmetric fold ridges, 5 synthesis styles, 1-pass Eurographics 2024 analytical fluvial carving, fractal-feathered soft mask borders, live preview inside the 2D Pixel Editor, and full `.tnpx` Creator draft save/load.

### Spherical Plate Tectonics & Geological Time
- **Autonomous Wilson-Cycle Tectonics (Tier A + Tier B):** Pure backward semi-Lagrangian per-plate spherical gather (zero continent tearing), exact `3×3` spherical torque-balance plate solver (basal mantle drag, cold slab pull & resistance, mid-ocean ridge push, viscous collision lock), collision welding, dynamic supercontinent rifting, back-arc slab rollback, and ocean plate splitting / microplate capture.
- **Creator Tectonic Preview & Pre-Drawn Fitting:** Live fast `L5` **Tectonic Genesis Preview** inside Creator Step 6, pre-drawn map/mask fitting with a **Coastline-Lock slider (`0% – 100%`)**, live geological-time playback (`Ma`), and Tectonic Drift GIF export.

### Surface Geology, Mineral Resources & Food / Habitability (Milestone 7)
- **Surface Lithology & 15 Mineral Resources:** 14 GLiM rock classes, climate-aware bedrock hardness & karst solubility, **15 mineral resources across 5 Tech Ages** (Stone → Bronze → Iron → Industrial → Modern), downstream alluvial river placers, Bronze/Iron/Fuel regional potentials, named `ResourceDistrict`s, and optional **Lithology Relief Feedback** (resistant granite/craton ridges vs. eroded shale/karst lowlands).
- **Geology-Coupled Hydrology & Food/Habitability:** Bedrock permeability and karst drainage directly feed river runoff; **11 soil types**, **8 staple crops**, **4 subsistence lifestyles**, 4 live **Farming Tech** toggles, Ruthenberg fallow cycles, and custom planetary year-length scaling compute agricultural carrying capacity (automatically guarded for dry/airless worlds).
- **Ordered Physical Workflow (`0–10`) & Weather Stations:** Collapsible tabs ordered along the physical pipeline (`0. Planet & Rings` → `1. Terrain` → `2. Tectonics` → `3. Geology` → `4. Insolation & Sun` → `5. Climate & Weather` → `6. Hydrology & Cryo` → `7. Food` → `8. Live Weather` → `9. Weather Stations` → `10. Import / Export`), prerequisite guard modal with quick-jump buttons, one-click **`Simulate Full World`**, and dedicated **Weather Stations** tab with surrounding geology, nearest mineral district, and food/habitability telemetry.

### Orbital Insolation, Sunset/Sundown & Ring Shadows
- **Multi-Body Light & Occluder Engine:** Multiple stars (distance in km / miles / AU), companion moon/planet eclipses, and tilted planetary ring systems (**Equatorial-locked** or **Inertial-locked**) with auto-generated or paintable 1D multi-band optical-depth gap profiles.
- **Sunset/Sundown & Weather Station Charts:** Live terminator, civil/nautical/astronomical twilight, polar day/night, ring-shadow heatmaps, clickable Weather Station annual sunrise/sunset/ring-eclipse diagrams, and 3-mode Sunset GIF export.

### 5-Layer GPU-Accelerated GCM, Ocean Gyres & Forced Weather
- **Dedicated `wgpu` WGSL GPU Compute Engine:** Runs on discrete AMD/NVIDIA/Metal GPUs with automatic CPU Rayon fallback, 2D workgroup dispatch, and **High-VRAM (`L4–L9`)** + **Low-VRAM 2-Bin** streaming modes.
- **5-Layer Primitive-Equation Atmosphere:** Hybrid $\sigma$–$p$ dynamical core, adaptive-CFL Wicker–Skamarock RK3 advection, two-band radiative transfer, Betts–Miller deep moist convection with WISHE warm-ocean storm fuel, mountain Froude flow-splitting & Foehn rain shadows, and wind-advected 3-layer clouds.
- **Prognostic 1.5-Layer Shallow-Water Ocean Gyres & 55 m Mixed Layer:** Emergent Western Boundary Currents (Gulf Stream, Kuroshio, ACC), coastal/equatorial Ekman upwelling, realistic seasonal ocean inertia, and prognostic sea ice.
- **Flexible Time Sampling & Disk Streaming:** Seasonal (`48/yr`, `96/yr`), Daily (`365/yr`), Sub-Daily (`15 min`, `30 min`, `1h`, `3h`, `6h`, `12h`), Partial-Year windows, configurable settling buffers, checkpoint continuation (`Finish Year Simulation`), and direct-to-disk chunked `.tnwxs` streaming for massive runs.
- **Forced Weather & Fantasy Controls:** Paintable **Updrafts / Downdrafts**, **Forced Jet Streams** (freehand ribbon or waypoint corridors, open or looped), **Forced Swirl Vortices** (Rankine/Holland eye + spiral angle + core draft), **Additive** vs **Hard Override** modes, **Coupled** vs **Decoupled** air-sea coupling, and **Static / Dynamic Smooth-Random Temperature Sources**.

### Hydrology, Cryosphere, Biomes & Backward Climate Solving
- **Hydrology:** Priority-flood depression solver, freshwater **Exorheic** & saline **Endorheic** lakes, global rainfall basins/watersheds, Strahler stream orders (`1..10`), seasonal river discharge, and optional river-valley carving.
- **Cryosphere:** Surface mass balance (PDD + ring-shadow melt) + nonlinear Glen ($n=3$) Shallow Ice Approximation (SIA) continental ice sheets & alpine glaciers, ice shelves, glacial U-valley carving, and optional eustatic sea-level drawdown.
- **Biomes & Backward Solver:** 18 physical Whittaker/Köppen biomes (Natural & High-Contrast palettes + configurable biome smoothing) plus unlimited Custom Biomes, and a **Backward Biome-Constrained Climate Solver** (*Strict Physics*, *Guided Assimilation*, *Enforced Biomes*) with naturalness heatmaps & conflict diagnostics.

### Interactive Live Weather (`AWX`) Radar, Merging Cyclones & Sandbox
- **60 FPS `Live Weather (AWX Radar / Fronts)` Overlay:** Real-time east-to-west diurnal temperature wave, synoptic fronts, Doppler precipitation/thunderstorm radar, and gust streamlines (4 radar modes: *Composite Radar*, *Live Temp Diurnal*, *Precip / Storm Radar*, *Wind & Gusts*).
- **Dynamic Merging Storms & Cyclones (Fujiwhara Engine):** Deterministic Lagrangian lifecycle simulating **Tropical Cyclones** (calm clear eyes + logarithmic spiral rainbands), **Extratropical Frontal Cyclones** (comma-head shields + trailing cold-front squalls + dry slots), and **Convective Clusters** that orbit, pull together, and **physically fuse into larger superstorms** (`×2`, `×3`, ...).
- **Built-in `.awx` / `.awxm` Sandbox Tester:** Load any exported `.awx` or `.awxm` archive back into the app, inspect its manifest, drive the 60 FPS Live Radar & Active Storm Tracker, monitor the clickable **All-Stations Live Board**, and inspect **Point Info** with a **24-Hour Diurnal Temp & Rain Sparkline**, active storm warnings, and **7-Day Local Forecast**.

### Comprehensive Exports
- **Custom Weather & World Data Archives:** **`.awx`** (`AWX1` Equirectangular) & **`.awxm`** (`AWXM` Geodesic Mesh) with optional **Surface Geology (all 15 resources + districts)** and **Food / Habitability** channels + standalone zero-UI Rust `AwxWeatherRuntime` — see [`docs/AWX_FORMAT.md`](docs/AWX_FORMAT.md).
- **Raster Maps & 8-Bit Raw Data Masks:** Selectable-resolution Heightmaps (`8/16-bit PNG`, `16-bit TIFF`, raw `.r16`), Landmask, Normal Map, Shaded Relief, Shoreline Mask, Biomes, Rivers & Lakes, Rainfall Basins, Cryosphere, Geology & Food colored/raw 8-bit data masks, plus one-click **Geology & Food Pack** and **Full World Export Pack** folders — see [`docs/EXPORTS_FORMAT.md`](docs/EXPORTS_FORMAT.md).
- **Vector & Data Exports:** Layered **SVG** and **GeoJSON** (`FeatureCollection` of coastlines, Strahler rivers, watersheds, and tectonic plates), **Planetary Almanac JSON**, **Weather Stations CSV**, and animated **Sunset / Weather / Tectonic Drift GIFs**.

---

## Quick-Start & Usage Tutorial

### Option 1 — Run the Prebuilt Release (Windows)
Download `Astride-Terranova-v1.3.0-windows-x86_64.zip` from the [GitHub Releases](https://github.com/MakyCze/Astride-Terranova/releases) page, extract it, and launch `terranova-app.exe` (single self-contained executable; native DirectX 12 on Windows with `WGPU_BACKEND` override; no external runtime dependencies required).

### Option 2 — Build from Source
Requires a recent Rust toolchain (`rustc` / `cargo` supporting Rust 2024 edition).

```powershell
# Recommended: release build for fast GPU/CPU simulation & 60 FPS painting
cargo run --release -p terranova-app

# Run the full workspace verification suite
cargo test --workspace --release
```

---

### Step-by-Step Walkthrough

#### 1. Start a World (or Try the Official Earth Benchmark!)
- On the **Start Screen**, click **🌍 Load Official Earth Preset** to jump straight into a pre-calibrated Earth (NASA heightmap, Sun & Moon, 8 real-world stations, and GPU benchmark defaults) — or click **+ Create New Project** to build a fictional planet or full Star System from scratch.
- Inside **Create New Project**:
  1. *(Optional)* Open the **Full-Screen Stellar System Creator** to design stars, orbits, moons, or co-orbital planets and mark which planets are simulable.
  2. Configure **Planet Physics** (diameter, composition preset, reverse gravity solver, day/year lengths, axial tilt, weather mode, and planetary rings).
  3. Choose **Terrain Source**: generate procedurally, import a **Heightmap** or **Two-Tone Landmask** (with color-balance & aspect-fit preview), or open the **Full-Screen Map Editor** to paint continents, relief bands, and coastline masks up to `L10` (`16384×8192`).
  4. Select your target mesh resolution (`L6` is great for fast iteration; `L7–L10` for high-detail maps) and click **Create World**.

#### 2. Sculpt Terrain, Coastlines & Tectonics
- Use the top toolbar to switch between **2D Map**, **3D Globe**, or **Split 2D + 3D** (side-by-side or stacked).
- Open **Terrain & Coast** to paint elevation, land/sea, shoreline modifiers (*Beaches, Cliffs, Fjords, Deltas, Reefs*), or run coastline smoothing/fractalization.
- Open **Tectonics** to partition plates (from scratch or fitted onto your pre-drawn coastlines with the **Coastline-Lock** slider) and step or play forward through geological time (`Ma`).

#### 3. Run the Full Climate → Hydrology → Cryosphere → Biome Pipeline
- Open the **Climate & Weather** tab:
  - Check the GPU status badge (`⚡ GPU Compute Ready`) at the top (`Auto (GPU)` is enabled by default).
  - Pick your resolution (`L4 Base GCM → L6/L7 Orographic Downscale` runs in ~15 seconds on a discrete GPU; `Full Native GCM` simulates every cell directly), choose a **Storm Preset** (`Calm / Earth / Stormy / Superstorms`), and optionally place **Forced Updrafts/Downdrafts**, **Forced Jet Streams**, **Swirl Vortices**, or **Temperature Sources** directly on the map.
  - Click **🌍 Simulate Full World (Weather → Rivers → Glaciers → Biomes)** to run the complete coupled physics chain in one click!
- Switch overlays in the top bar (*Weather Composite, Clouds, Air Temp, Sea & Currents, Precip, Pressure/Wind, Upper Jets, Biomes, Rivers & Lakes, Cryosphere*) and use the bottom timeline bar to play or scrub through the year.
- Click the **Inspect (`🔍`)** tool anywhere on the map to open **Point Info** and view complete terrain, solar/ring-shadow, wind, ocean current, hydrology, glacier, biome, and live weather telemetry.

#### 4. Test Live Weather & Watch Merging Storms
- Switch the top overlay selector to **`Live Weather (AWX Radar / Fronts)`** and click **`▶ Live`** (top or bottom bar).
- Watch the real-time east-to-west diurnal temperature wave, sweeping comma-shaped frontal lows, tropical cyclones with calm eyes and spiral rainbands, and nearby storms orbiting and **fusing into golden-haloed `×2` / `×3` superstorms**!
- Open **Import / Export → Live Weather Sandbox & `.awx` / `.awxm` Tester** to adjust **Storm & Merger Activity**, click any active storm in the **Active Cyclones Tracker** or **Live Station Board** to jump **Point Info** straight to it, or click **`📂 Load & Test .awx / .awxm`** to test any previously exported weather archive.

#### 5. Export Your World & Weather Behavior
- In **Import / Export**:
  - Export **`.awx`** (universal 2:1 equirectangular grid for game engines/shaders/scripts) or **`.awxm`** (lossless native geodesic mesh for Rust/Astride).
  - Export selectable-resolution Heightmaps (`16-bit PNG / TIFF / .r16`), Normal Maps, Biomes, Rivers, Watersheds, Cryosphere PNGs, **SVG / GeoJSON** vectors, **Planetary Almanac JSON**, **Weather Stations CSV**, and animated **Sunset / Weather / Tectonic GIFs**.
  - Save your full studio state anytime with **Save Project (`.terranova`)**.

---

## Weather Format & Developer Documentation

For full binary specifications, channel tables, JSON manifest schemas, Rust `AwxWeatherRuntime` / `StormSimCache` examples, and cross-language implementation guides (Python, C#/Unity, Godot, Unreal/C++), see:

- **[`docs/AWX_FORMAT.md`](docs/AWX_FORMAT.md)** — Complete `.awx` / `.awxm` Weather, Geology & Food Exchange Format & Developer Implementation Guide
- **[`docs/EXPORTS_FORMAT.md`](docs/EXPORTS_FORMAT.md)** — All Raster, 8-Bit Data Mask, Folder Pack, Vector & Almanac Export Specifications
- **[`MILESTONES.md`](MILESTONES.md)** — Full feature roadmap
- **[`report.md`](report.md)** — Detailed engineering changelog & verification benchmarks

---

## Workspace Architecture

| Crate | Purpose |
|---|---|
| `crates/terranova-core` | Multiresolution geodesic Voronoi mesh (`L3–L10`), planetary & composition physics, star systems & co-orbital mechanics, multi-body insolation & ring shadows, liquid chemistry, `.terranova` project persistence |
| `crates/terranova-tectonics` | Painting brushes, landmass segmentation, coastline smoothing/fractalization, shoreline modifiers, relief-mask terrain synthesis, forward & coastline-locked spherical plate tectonics, geological erosion |
| `crates/terranova-climate` | 5-layer hybrid $\sigma$–$p$ primitive-equation atmospheric GCM, `wgpu` WGSL GPU compute engine, 1.5-layer shallow-water ocean gyres & 55 m mixed layer, forced air/jet/swirl/thermal sources, hydrology, SIA cryosphere, biomes & backward biome solver, `.tnwxs` disk streaming |
| `crates/terranova-format` | Arbitrary-aspect heightmap/two-tone import, raster PNG/TIFF/R16 exports, SVG/GeoJSON vectors, Planetary Almanac JSON & Stations CSV, GIF exports, **`.awx`/`.awxm` format**, standalone **`AwxWeatherRuntime`**, and the **Lagrangian Storm & Fujiwhara Merger Engine** |
| `crates/terranova-app` | Native `eframe`/`egui` + `wgpu` studio workbench with synchronized 2D/3D viewports, 16K Pixel Map Editor, Stellar System Creator, Live Weather AWX Radar, and Sandbox Tester |
