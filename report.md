# Astride-Terranova — Change Report

## 2026-12-24 — Project Initialization & Planning

### Summary
Initialized the **Astride-Terranova** standalone Rust project (`E:\Astride-Terranova`) from `https://github.com/MakyCze/Astride-Terranova` as a planetary geology, tectonics, insolation, and climate simulation suite designed to support Project Astride and general fictional worldbuilding.

### Files Created / Updated
- `MILESTONES.md` — 6-milestone development roadmap covering the 5-crate architecture, dual 2D/3D viewports, tectonics, orbital/ring insolation, 2-layer GCM + ocean gyres, forced updrafts/downdrafts & dynamic temperature sources, hydrology/cryosphere, backward biome solver, and `.awx` weather export format.
- `report.md` — Running development changelog following Project Astride conventions.
- `.gitignore` — Standard Rust workspace ignore rules.
- `README.md` — Updated with workspace overview, key capabilities, and build commands.

## 2026-12-24 — Milestone 1: 5-Crate Workspace, Dual 2D/3D Viewport, Canvas, Coastline Tools & Map I/O

### Summary
Built and verified **Milestone 1** of `Astride-Terranova`: a 5-crate Rust workspace (`eframe 0.38` + `wgpu 30` + `rayon` + `glam` + `fastnoise-lite` + `image`) delivering a multiresolution geodesic spherical planet foundation, synchronized 2D & 3D viewports, interactive painting & landmass selection, coastline smoothing & shoreline modifiers, planetary ring profile painting, arbitrary-aspect map import, selectable-quality heightmap/map exports, and `.terranova` project persistence.

### Changes
- **Workspace Manifest (`Cargo.toml`)**:
  - Configured 5-member Rust 2024 workspace: `terranova-core`, `terranova-tectonics`, `terranova-climate`, `terranova-format`, and `terranova-app` (`opt-level = 1` dev / `opt-level = 3` for dependencies).
- **`crates/terranova-core`**:
  - `src/mesh.rs` — Subdivided icosahedral geodesic Voronoi mesh (Levels 4–8) with exact van Oosterom–Strackee spherical solid angles, CCW neighbor adjacency, `O(level)` hierarchical barycentric point location, BFS spherical brush queries, and cached `EquirectLut` parallel resampling matching Project Astride's UV convention (`lon = atan2(z, x)`, `lat = asin(y)`).
  - `src/planet.rs` — `PlanetParams` (`500 km – 50,000 km` diameter) with auto-derived gravity, sea-level pressure, scale height, dry/moist lapse rate, Held-Hou thermal Rossby number, circulation regime summary, full manual overrides, retrograde & tidal-lock toggles, `FastInteractive` vs `HighResBake` modes, and 5 presets.
  - `src/chemistry.rs` — `LiquidCycle` with Clausius-Clapeyron pressure-dependent boiling/freezing points for Water (default) plus experimental Methane, Ammonia, CO₂, and Custom liquids.
  - `src/orbit.rs` — General `OrbitalSystem` with multi-star `LightSource` list, `CompanionOccluder` list, and `PlanetaryRing` supporting Equatorial-Locked & Inertial-Locked tilt frames, auto-generated or paintable 128-bin multi-band optical depth profiles, Beer-Lambert slant ring-shadow transmittance, and reflected ring-shine.
  - `src/terrain.rs` — `PlanetTerrain` with elevation, two-tone landmask mode, bathymetry hints, 5 paintable `ShorelineModifier` types (*NormalBeach*, *Cliff*, *Fjord*, *DeltaMarsh*, *CoralReef*), landmass IDs, and multigrid mesh resampling.
  - `src/project.rs` — Gzip-compressed `.terranova` (`TNVA01`) project save/load.
- **`crates/terranova-tectonics`**:
  - `src/generator.rs` — 3D domain-warped spherical FBM + ridged mountain from-scratch planet generator (heightmap & two-tone modes) with exact land-fraction targeting.
  - `src/canvas.rs` — 9 spherical canvas tools (`SelectLandmass`, `PaintLand`, `PaintOcean`, `RaiseTerrain`, `LowerTerrain`, `Flatten`, `Smooth`, `PaintBathymetry`, `PaintShoreline`) scaled in physical km.
  - `src/landmass.rs` — Connected-component continent/microcontinent/island segmentation, area/centroid stats, and landmass actions (raise/lower, tag shoreline, keep only, erase).
  - `src/coastline.rs` — Signed geodesic coastline distance field, toggleable macro coastline smoothing, diameter-scaled fractal bays/headlands naturalizer, and shoreline-modifier elevation/shelf sculpting (fixed coastal distance offset so small/coarse meshes sculpt full shoreline relief accurately).
- **`crates/terranova-climate`**:
  - `src/lib.rs` — Foundational data models for ~18 physical biomes + custom biome definitions, forced updraft/downdraft zones (with optional swirl override), static & smooth-dynamic temperature sources (with annual-loop vs free multi-year drift), and backward biome solving modes (ready for Milestones 4–5).
- **`crates/terranova-format`**:
  - `src/import.rs` — Heightmap (`PNG`, `TIFF`, `JPG`, `BMP`, `.r16`) and Two-Tone Landmask (threshold + blue-ocean auto-detection) importer with 4 arbitrary aspect-ratio solvers (`Stretch`, `CropTo2to1`, `OceanPad`, `TileWrap`).
  - `src/export.rs` — Selectable-resolution (`1024×512` to `8192×4096`) Heightmap exporter (`16-bit PNG`, `8-bit PNG`, `16-bit TIFF`, `.r16`, bathymetry toggle) plus Shaded Color PNG, Landmask PNG, Tangent-Space Normal Map PNG, and Shoreline Mask PNG exporters.
- **`crates/terranova-app`**:
  - `src/render_2d.rs` — Interactive 2D Map viewport supporting **Equirectangular (2:1)** and **Mollweide (Equal-Area)** projections, 6 map overlays, hillshade, contours, graticule, live day/night terminator & ring-shadow preview, brush footprint preview, pan/zoom, and picking.
  - `src/render_3d.rs` — Hardware-accelerated **`wgpu` WGSL** analytical ray-cast 3D Planet Globe & Multi-Band Ring renderer with planet-shadow-on-rings, atmospheric Fresnel limb glow, night-side ring-shine, orbit/zoom, and exact CPU ray-picking for direct 3D painting.
  - `src/ui.rs`, `src/state.rs`, `src/main.rs` — Complete studio workbench with `2D Map` / `3D Globe` / `Split 2D + 3D` view switcher, live geodesic resolution switching (`L5` / `L6` / `L7`), 24-step `Ctrl+Z`/`Ctrl+Y` undo/redo, interactive 1D radial ring-band painter, orbital preview timeline controls, native `rfd` open/save dialogs, and live lat/lon/elevation/ring-shadow telemetry.

### Verification
- `cargo test --workspace` passed: **12 passed, 0 failed, 0 warnings** (`terranova-core`: 8 tests, `terranova-format`: 2 tests including 16-bit PNG/R16 export-reimport roundtrip, `terranova-tectonics`: 2 tests including landmass segmentation and cliff vs. beach relief verification).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.

## 2026-12-24 — Milestone 1.1: Start Screen, New World Creation Wizard, L8–L10 Support, Height Legend, Dry Below-Sea-Level Basins & Flicker Fix

### Summary
Refined the Milestone 1 workbench based on live testing feedback: removed automatic terrain loading on launch in favor of a **Start Screen** + **Create New Project** setup screen (including Highest Land Peak, Lowest Dry Land below sea level, and Deepest Sea depth bounds), defaulted to the **2D Map viewport** with a one-click **3D Globe** toggle, optimized the geodesic mesh and async background pipeline for **Levels L5–L10** (up to 10.5M cells with zoom-adaptive crisp 2D detail tiles), added a **Height Map & Overlay Legend**, and resolved the occasional UI/swapchain flicker.

### Changes
- **`crates/terranova-core`**:
  - `src/mesh.rs` — Extended `GeodesicMesh::build` up to **Level 10** (`L8 = 655k`, `L9 = 2.62M`, `L10 = 10.49M` cells) while cutting memory footprint by >65%: switched unit positions to compact `Vec3` (promoted to `DVec3` for exact `f64` spherical ops), replaced `Vec<Vec<u32>>` with flat fixed-6 adjacency + parallel `rayon` CCW sorting, stored `cell_steradians` as `f32`, and removed duplicate triangle/lat-lon arrays.
  - `src/planet.rs` — Added `min_dry_land_m` (**Lowest Dry Land** altitude for below-sea-level dry depressions like the Dead Sea / rift basins, serde-defaulted to `-430 m` for backward compatibility).
  - `src/terrain.rs` — Added `classify_ocean_and_dry_depressions` (ocean connectivity flood-fill so landlocked below-sea-level basins remain dry land), switched `biome_override` to compact `Vec<u16>`, and parallelized `resample_to_mesh` with `rayon`.
- **`crates/terranova-tectonics` & `crates/terranova-format`**:
  - `generator.rs`, `canvas.rs`, `import.rs`, `export.rs` — Updated from-scratch generation, lowering brush, heightmap importer, and `hypsometric_rgb` to generate, sculpt, preserve, and render enclosed dry below-sea-level land depressions distinctly in warm ochre/terracotta tones separate from blue ocean.
- **`crates/terranova-app`**:
  - `src/wizard.rs` (new) — Added clean **Start Screen** (instant startup with no terrain loaded) and full 2-column **Create New Project** setup screen exposing all planetary parameters, **Highest Land Peak / Sea Level / Lowest Dry Land / Deepest Sea** bounds, paintable planetary rings, stars/occluders, map source (Generate From Scratch, Blank Heightmap, Blank Two-Tone, Import Map), Geodesic **L5–L10** selector, and optional initial coastline smoothing before pressing **Create World**.
  - `src/state.rs` — Split `AppModel` (`Start` / `CreateProject` / `Workbench`) from `WorldState`; defaulted workbench to `ViewMode::Map2D` with toggleable 3D Globe; added non-blocking background worker threads for world creation, project loading, and L5–L10 mesh switching; added memory-safe adaptive undo limits (24 steps on L5–L6 down to 1 step on L9–L10).
  - `src/render_2d.rs` — Added **Height Map & Overlay Legend** HUD card (smooth vertical gradient bar with Peak, Sea Level, Lowest Dry Land, and Abyss ticks, plus Shoreline/Two-Tone/Bathymetry keys, toggleable in toolbar) and **zoom-adaptive HD 2D detail tile rasterizer** (up to `48×` zoom on L7–L10 showing crisp per-cell detail when zoomed in).
  - `src/render_3d.rs`, `src/ui.rs`, `src/main.rs` — **Flicker fix:** enabled `wgpu::PresentMode::AutoVsync`, replaced auto-wrapping top/bottom toolbars with fixed-height single-line rows (eliminating 1-row↔2-row hover layout bounce), scoped `Split2D3D` sub-viewports cleanly via `UiBuilder::max_rect`, cleared hover telemetry each frame before hit-testing, and pre-initialized `ring_tex` in `init_globe_gpu`.

### Verification
- `cargo test --workspace` passed: **13 passed, 0 failed, 0 warnings** (including new `enclosed_below_sea_level_basin_stays_dry_land` test and L8/L9/L10 cell-count checks).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.

## 2026-12-24 — Milestone 1.2: Star/Moon Distance Units, Direct Heightmap Import + Grayscale Alert, Stacked/Resizable 2D+3D Split, Inspector Squish Fix & Anti-Flicker Pass

### Summary
Resolved all UI, import, layout, and flicker issues reported during live testing: added inline Star & Companion Moon distance editors (`km`, `miles`, `AU`), wired direct file-picker buttons for Heightmap and Two-Tone import with automatic non-grayscale color detection and conversion prompts, added side-by-side and vertically stacked 2D/3D splits with a draggable ratio divider, fixed the squished/clipped right inspector panel, and strengthened swapchain/frame-pacing anti-flicker controls.

### Changes
- **`crates/terranova-core`**:
  - `src/orbit.rs` — Added `DistanceUnit` (`Km`, `Miles`, `Au`) with exact `KM_PER_AU` / `KM_PER_MILE` conversions and per-body `distance_unit` fields on `LightSource` and `CompanionOccluder`.
- **`crates/terranova-format`**:
  - `src/import.rs` — Added `inspect_image_info` (detects dimensions and whether an image is strictly grayscale/B&W vs. color palette) and `GrayscaleConversion` (`LuminanceRec709`, `AverageRgb`, `RedChannel`, `GreenChannel`, `BlueChannel`, `MaxChannel`) wired into heightmap sampling.
- **`crates/terranova-app`**:
  - `src/ui.rs`, `src/wizard.rs`, `src/state.rs`:
    - Added reusable `draw_lights_and_occluders_editor` for inline editing of Stars and Companion Moons (including distance from planet in `km`, `miles`, or `AU`, luminosity, color temp, radius, orbital period, inclination, and removal).
    - Added reusable `draw_map_import_controls` where clicking **Import Heightmap...** or **Import Two-Tone Map...** (and Start Screen's **Import Heightmap / Map...**) opens the native `.png`/`.jpg`/`.tif`/`.bmp`/`.r16` file picker immediately. Non-grayscale images trigger a clear warning card with grayscale conversion channel selection, one-click **Convert to Grayscale**, **Use as Two-Tone Map**, or **Cancel**.
    - Fixed squished right inspector panel by changing `Panel::right("right_inspector")` from `.exact_size(345.0)` to `.resizable(true).default_size(400.0).min_size(350.0).max_size(640.0)`, wrapping the 4-tab bar, and replacing fixed `315 px` widget widths with dynamic `ui.available_width()`.
    - Upgraded split view to support **Side-by-Side (2D | 3D)** and **Stacked (2D / 3D)** with a `6 px` interactive draggable splitter bar (`split_ratio` in `15%..85%`, double-click resets to `50%`, plus toolbar ratio readout).
  - `src/main.rs`, `src/render_3d.rs`:
    - Switched swapchain to strict `wgpu::PresentMode::Fifo` with `desired_maximum_frame_latency = Some(2)`, overrode `eframe::App::clear_color` to match the dark studio slate background, matched `planet_tex` sRGB format to `render_state.target_format.is_srgb()`, displayed active GPU adapter/backend info on the Start Screen, and added a toggleable **Anti-Flicker Steady Refresh** VSync cadence (`16 ms`) to prevent Windows DWM MPO / VRR idle black-frame flashes on the Main Menu and 3D Globe.

### Verification
- `cargo test --workspace` passed: **15 passed, 0 failed, 0 warnings** (added `distance_unit_conversions_roundtrip` and `inspect_detects_grayscale_vs_colored_images`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.

## 2026-12-24 — Milestone 2: Spherical Plate Tectonics, Coastline-Locked & Forward Drift, Isostasy, Geological Erosion & Drift GIF Export

### Summary
Completed **Milestone 2** of `Astride-Terranova`: a physically grounded spherical plate tectonics engine supporting both **from-scratch planetary plate generation** and **tectonic synthesis/drift fitted onto pre-drawn or imported terrain**, complete with Airy isostasy, Parsons-Sclater oceanic cooling, stationary mantle hotspots, stream-power + thermal erosion, live geological time controls with epoch rollback, interactive plate/age/stress overlays with velocity arrows, and pure-Rust **Tectonic Drift GIF export**.

### Changes
- **`Cargo.toml`**:
  - Enabled `"gif"` feature on `image = "0.25.10"` (pulling pure-Rust `gif` + `color_quant` for reusable animated GIF exports across Milestones 2–4).
- **`crates/terranova-tectonics`**:
  - `src/plates.rs` (new) — Rigid-body spherical `TectonicPlate` with 3D Euler rotation poles (`v = omega × p`, compass azimuth editing, `cm/yr` velocity scaling), stationary `MantleHotspot` plumes, domain-warped from-scratch partitioning (`partition_plates_from_scratch`), terrain/ridge-aware pre-based partitioning (`partition_plates_on_prebased_terrain`), and 6-class kinematic boundary classification (`ContinentContinentConvergent`, `OceanContinentSubduction`, `OceanOceanSubduction`, `OceanOceanDivergent`, `ContinentContinentDivergent`, `Transform`).
  - `src/erosion.rs` (new) — Geological-timescale steepest-descent topological drainage accumulation + Stream-Power fluvial incision with alluvial deposition and thermal/talus slope diffusion (`apply_geological_erosion`), with coastline-preservation support.
  - `src/simulation.rs` (new) — `TectonicState` implementing semi-Lagrangian spherical plate advection via exact Rodrigues rotation over Ma, diffused orogenic/trench/ridge/rift geological belts, Airy isostatic relaxation + Parsons-Sclater oceanic thermal subsidence (`-310 * sqrt(age)`), stationary hotspot volcanic trail building, **Coastline-Lock slider** (`0%` free drift ↔ `100%` coastline-locked uplift), and geological history snapshots (`TectonicSnapshot`) for timeline scrubbing & rollback.
  - `src/canvas.rs` — Added `SelectPlate` canvas tool for picking tectonic plates directly on the 2D map or 3D globe.
- **`crates/terranova-format`**:
  - `src/gif_export.rs` (new) — Reusable pure-Rust animated GIF encoder (`write_animated_gif`) and parallel `rayon` **Tectonic Drift GIF** renderer (`export_tectonic_drift_gif`) encoding all recorded geological snapshots.
- **`crates/terranova-app`**:
  - `src/state.rs`, `src/render_2d.rs`, `src/ui.rs`, `src/main.rs` — Added **Tectonics** inspector tab, 3 new map overlays (`Tectonic Plates & Boundaries`, `Crustal Age (Ma)`, `Boundary Stress / Orogeny`) with dedicated legend cards, 2D Euler-pole velocity arrows (`cm/yr`) & mantle hotspot markers, live **Geological Time Controls** (Play/Pause, +1/+5 steps, Ma/s speed, dt per step, epoch scrubber, Drift GIF export), inline plate azimuth/speed/crust editor, hotspot manager, standalone erosion pass, and live hover telemetry for plate ID, boundary class, and crustal age.

### Verification
- `cargo test --workspace` passed: **18 passed, 0 failed, 0 warnings** (including `from_scratch_tectonics_and_forward_drift_run_cleanly`, `coastline_locked_tectonics_preserves_prebased_two_tone_coastlines`, and `animated_gif_writes_valid_gif89a_header`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.

## 2026-12-24 — Milestone 3: Multi-Body Orbital Insolation, Ring & Moon Eclipses, Weather Station Solar Charts & 3-Mode Sunset GIF Export

### Summary
Completed **Milestone 3** of `Astride-Terranova`: a complete multi-star + planetary ring + companion eclipse insolation engine, exact diurnal/seasonal sunrise/sunset/twilight physics, 4 new interactive solar map overlays with legends, clickable **Weather Station Pins** with live annual **Sunrise/Sunset/Twilight & Ring-Eclipse diagrams**, dual orbital playback modes, and a pure-Rust **3-Mode Sunset/Sundown GIF exporter** supporting both **2D Equirectangular** and **3D Ray-Cast Globe** views.

### Changes
- **`crates/terranova-core`**:
  - `src/orbit.rs` — Added `StarIllumination`, multi-star `star_illuminations` (accounting for Keplerian eccentricity $1/r^2$ flux variation, axial tilt, orbital phase, inclination, retrograde spin, and tidal locking), `CompanionOccluder::position_planet_radii` & `eclipse_transmittance` (umbral + solar-angular penumbral eclipse softening), `total_companion_transmittance`, and physical `ring_shine_flux_w_m2` diffuse night-side illumination.
  - `src/insolation.rs` (new) — Added `SolarCondition` (*Daylight, EclipsedDaylight, Civil/Nautical/Astronomical Twilight, Night*), `WeatherStation` pins, `evaluate_instant_solar`, `compute_day_solar_summary` (exact sunrise/sunset hours, polar day/night, daily-mean clear vs. net W/m², ring-eclipse duration & energy loss), `compute_annual_solar_profile`, and `season_label`.
- **`crates/terranova-format`**:
  - `src/gif_export.rs` — Added `SunsetGifMode` (`SeasonalDaylightAndRingSweep`, `DiurnalDaySweep`, `FixedClockAnnualSweep`), `SunsetGifProjection` (`Equirectangular2D` & pure-Rust ray-cast `Globe3D` with 3D multi-band rings and planet shadow cone), `shade_sunset_pixel` (golden hour + 3 twilight bands + ring/eclipse attenuation + ring-shine), and `export_sunset_gif`.
- **`crates/terranova-tectonics`**:
  - `src/canvas.rs` — Added `BrushKind::PlaceStation` canvas tool for dropping and selecting Weather Station pins on the 2D map or 3D globe.
- **`crates/terranova-app`**:
  - `src/state.rs`, `src/render_2d.rs`, `src/ui.rs`, `src/main.rs`:
    - Added 4 new solar map overlays (`SunsetTerminator`, `DaylightHours`, `DailyInsolation`, `RingShadowDaily`) with parallel `192×96` daily-solar integration, zoom-tile support, and dedicated legend cards.
    - Rendered clickable Weather Station pins & labels directly onto the 2D map.
    - Added the **Insolation & Sun** inspector tab with dual time controls (`AnnualFixedClock`, `DiurnalDay`, `CombinedOrbit`, season/declination readout, Equinox/Solstice quick jumps), interactive **Annual Sunrise/Sunset/Twilight & Ring-Eclipse Diagram**, **Annual Clear vs. Net Insolation Chart**, and the **3-Mode Sunset/Sundown GIF Exporter** UI.
    - Upgraded bottom hover telemetry to show live solar elevation angle, net irradiance (W/m²), twilight/eclipse condition, and ring transmittance.

### Verification
- `cargo test --workspace` passed: **21 passed, 0 failed, 0 warnings** (added `earth_equinox_and_solstice_daylight_hours_match_astronomy`, `ringed_world_annual_profile_detects_winter_ring_eclipses`, and `sunset_gif_exports_cleanly_in_2d_and_3d`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.

## 2026-12-24 — Exported Detailed Technical Specification for Milestones 4 & 5

### Summary
Exported the complete physics, mathematical formulation, crate/module layout, UI design, and verification plan for **Milestone 4** (Coupled 2-Layer Atmosphere GCM, Stommel-Munk Ocean Currents, Forced Updrafts/Downdrafts & Dynamic Temperature Sources, Exotic Liquids, Climographs & Weather over Year GIF) and **Milestone 5** (Priority-Flood Hydrology, Rainfall Basins, Exorheic/Endorheic Lakes, SIA Glaciers & Sea Ice, Climate-Coupled Erosion, ~18 + Custom Biomes, and the Backward Biome-Constrained Climate Solver) into `MILESTONES_4_5_SPEC.md`.


## 2026-12-24 — Creator & Workbench QoL Upgrade + Milestone 4 Complete (Coupled Atmosphere, Ocean Currents & Forced Weather Sources)

### Summary
Delivered all requested Creator & Workbench QoL upgrades (Spherical Brush Shapes, Solar Chart Legends + Interactive Tooltips, Live Creator Heightmap Visualizer with Color Balance/RGB/Levels/Stretch, and Creator Tectonic Genesis + Pre-Fit/Pre-Slice with Proxy/Native resolution options) AND completed **Milestone 4** — the full coupled 2-layer atmospheric GCM, Stommel-Munk ocean currents + coastal Ekman upwelling, forced updrafts/downdrafts & static/dynamic smooth-random temperature sources, animated 2D flow streamlines, Weather Station Climographs + 8-sector Wind Roses, and Weather over Year GIF exporter.

### Changes
- **QoL Upgrades (`terranova-tectonics`, `terranova-format`, `terranova-app`):**
  - `crates/terranova-tectonics/src/canvas.rs` — Added distortion-free tangent-plane `BrushShape` (`Circle`, `Square`, `Ellipse`, `Organic`, `Scatter / Islands`) with rotation angle, aspect ratio, organic roughness, scatter density & seed, plus `brush_preview_outline_units` for exact geodesic footprint projection onto 2D Equirectangular & Mollweide maps.
  - `crates/terranova-app/src/ui.rs` — Added compact color-swatch legends below both Solar Station charts plus interactive hover crosshairs, exact local-hour / W·m² tooltips, and click-to-scrub date jumping.
  - `crates/terranova-format/src/import.rs` — Added `HeightmapAdjustments` (Black/White levels stretch, Brightness, Contrast, Gamma, per-channel R/G/B weights via `GrayscaleConversion::CustomRgbWeights`), `PreviewRenderMode` (`Hypsometric`, `Grayscale`, `LandOceanMask`), and `ImportPreviewSource` (`load`, `compute_auto_levels`, `render_preview_rgba`) for 60 FPS live preview in the creator.
  - `crates/terranova-tectonics/src/simulation.rs` — Added `TectonicState::resample_to_mesh` so L6 proxy tectonic pre-generation / pre-slicing and workbench mesh-level upgrades cleanly preserve plates, crustal age, and boundaries onto L7–L10.
  - `crates/terranova-app/src/wizard.rs` & `state.rs` — Added live 2:1 Heightmap Visualizer with Auto-Stretch Levels & real-time land/ocean coverage readout in Step 4, and added Step 6 **Tectonic Pre-Generation & Pre-Slicing** supporting *Simulate From Scratch (Tectonic Genesis)*, *Pre-Fit / Pre-Slice Imported Heightmap into Tectonic Plates*, and both *Fast L6 Proxy → Upsample* and *Native Target Mesh Level* strategies.
- **Milestone 4 — Coupled Climate & Ocean Engine (`terranova-climate`, `terranova-format`, `terranova-app`):**
  - `crates/terranova-climate/src/state.rs` — Added `ClimateSimConfig`, `ClimateKeyframe`, `InstantWeatherSample`, and `AnnualClimate` with barycentric spatial & temporal interpolation across seasonal keyframes.
  - `crates/terranova-climate/src/forcing.rs` — Implemented `ForcedVerticalAirZone` (Updraft/Downdraft + compensating outer ring + optional swirl override or natural Coriolis) and `ForcedTemperatureSource` (`Static` and `DynamicSmoothRandom` with periodic circular 2D noise when `loop_with_year = true` vs. free multi-year drift when `false`, plus UI sparkline sampling).
  - `crates/terranova-climate/src/ocean.rs` — Implemented `SphericalOps` least-squares tangent-plane differential operators, wind-stress Stommel-Munk ocean gyre streamfunction solver (automatically switching western/eastern boundary intensification for retrograde worlds), coastal Ekman upwelling cooling, and semi-Lagrangian SST advection.
  - `crates/terranova-climate/src/atmosphere.rs` — Implemented `simulate_annual_climate`: grey-gas radiative transfer with planetary ring shadows, Rayleigh/cloud/ice-albedo feedback, tropical evaporative thermostat, land/ocean thermal inertia (monsoons), Rossby-emergent 1/3/5/7-cell overturning & thermal-wind upper jet streams, Ekman-Guldberg-Mohn lower winds with topographic blocking & cliff orographic lift, multi-pass semi-Lagrangian moisture advection & rain shadows, Clausius-Clapeyron exotic liquid support (with low-pressure sublimation detection), and full ocean coupling.
  - `crates/terranova-climate/src/climograph.rs` — Added `StationClimograph` with monthly rain/snow/temp extraction, 8-sector meteorological Wind Rose, and Köppen-Geiger classification.
  - `crates/terranova-format/src/gif_export.rs` — Added shared meteorological color ramps (`air_temp_rgb`, `sst_rgb`, `precip_rgb`, `pressure_rgb`, `wind_speed_rgb`, `vertical_w_rgb`, `weather_composite_rgb`), `WeatherGifLayer`, `WeatherGifConfig`, and `export_weather_gif` (2D Equirectangular with optional animated flow arrows + 3D Ray-Cast Globe with rings).
  - `crates/terranova-app/src/` — Added non-blocking async climate worker, 7 new weather overlays & legends, animated 2D wind/jet/ocean-current streamlines, forcing pin markers, `PlaceVerticalZone` & `PlaceTempSource` tools, the **Climate & Weather** inspector tab (simulation tuning, annual playback, forcing zone & dynamic temp source editors with live sparklines, Station Climograph & Wind Rose, and Weather over Year GIF exporter), and live hover weather telemetry in the bottom bar.

### Verification
- `cargo test --workspace` passed: **28 passed, 0 failed, 0 warnings** (added `all_brush_shapes_paint_and_generate_outlines`, `earth_like_climate_produces_realistic_temperature_trade_winds_and_gyres`, `forced_updraft_and_dynamic_temp_source_modify_local_weather`, `ring_shadow_cools_winter_subtropics_and_super_world_has_multi_jets`, `dynamic_temp_source_loops_seamlessly_when_enabled_and_drifts_multiyear_when_disabled`, `climograph_extracts_valid_wind_rose_and_koppen_code`, and `weather_gif_exports_cleanly_in_2d`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.


## 2026-12-24 — Milestone 4.1: Mountain Flow-Splitting, High-Res L5–L10 Weather Precalculation, Live Animated 2D/3D Clouds & Rain, and Point Info Inspector

### Summary
Upgraded the Milestone 4 climate engine with full non-local mountain wind-splitting & upper-jet Rossby waves, wind-advected 3-layer clouds & frontal/orographic rain with live animated 2D/3D cloud & rain rendering, compact 29-byte/cell quantized climate storage enabling up to `L10` weather precalculation (in both Fast Orographic Downscale and Full Native GCM modes), and added the **Inspect Point** canvas tool with a comprehensive **Point Info** inspector tab on the right.

### Changes
- **`crates/terranova-climate`**:
  - `src/state.rs` — Switched `ClimateKeyframe` to compact quantized fixed-point arrays (`29 bytes/cell/keyframe`, `0.01°C` / `0.01 m/s` / `0.01 mm/day` precision, ~2.35× RAM savings), added `ClimateResolutionStrategy` (`OrographicDownscale { base_gcm_level }` vs. `FullNativeGcm`), and added `estimate_climate_resources` for live RAM & runtime estimates up to `L10`.
  - `src/atmosphere.rs` — Added two-pass non-local **Windward Blocking High / Leeward Foehn Trough** pressure dipole, **Froude-number mountain flow-splitting** (up to 90% lateral barrier-jet channeling around tall massifs + sheltered lee wakes), adiabatic **Foehn/Chinook warming & rain-shadow drying**, **Upper-Jet Topographic Rossby Wave** ridge deflection over high plateaus, **baroclinic mid-latitude frontal rain bands**, 3-step semi-Lagrangian **wind-advected 3-layer clouds** (Layer-1 advected Low Stratus & Mid Cumulus/Orographic cap clouds + Layer-2 jet-advected High Cirrus plumes), and `downscale_climate_to_target` for fast full-resolution `L7–L10` terrain microclimate baking.
- **`crates/terranova-format`**:
  - `src/gif_export.rs`, `src/lib.rs` — Added `cloud_cover_rgb` (dedicated 3-layer cloud + rain/snow storm visualization) and `WeatherGifLayer::CloudCover`.
- **`crates/terranova-tectonics`**:
  - `src/canvas.rs` — Added `BrushKind::InspectPoint` ("Inspect Point") to the canvas toolset.
- **`crates/terranova-app`**:
  - `src/state.rs`, `src/main.rs` — Unlocked `L5–L10` climate precalculation in the async worker, added `MapOverlay::CloudCover`, `InspectorTab::PointInfo`, `inspected_unit`, `show_animated_clouds`, `cloud_drift_phase`, and `512×256` `shared_weather_cloud_rgba` synchronization.
  - `src/render_2d.rs` — Added `CloudCover` overlay & legend, live animated drifting 2D cloud puffs & diagonal falling rain/snow streaks (`draw_animated_clouds_and_rain_2d`), and the green **Inspect Point** crosshair pin.
  - `src/render_3d.rs` — Added `cloud_tex` GPU texture binding and 3D spherical FBM cloud/storm advection + surface cloud shadows directly inside `GLOBE_WGSL` for smooth 60 FPS animated 3D clouds & storms.
  - `src/ui.rs` — Added the full **Point Info** right-side inspector tab (Location/Elevation/Slope/Aspect/Landmass, Plate Tectonics, Solar/Twilight/Ring-Shadow, Temperature/Pressure/Winds/Jets/Ocean Currents, 3-Layer Clouds/Humidity/Precipitation, Köppen-Geiger classification, and Active Forced Sources) and upgraded the **Climate & Weather** tab with `L5–L10` resolution selection, Orographic Downscale vs. Full Native GCM toggle, live RAM/ETA estimator, `Clouds` overlay button, and `Live Clouds/Rain` toggle.

### Verification
- `cargo test --workspace` passed: **29 passed, 0 failed, 0 warnings** (added `high_res_orographic_downscale_resolves_sharp_peak_cooling_and_clouds`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.


## 2026-12-24 — Milestone 4.2: Star Systems & Co-Orbital Pairs, Non-Tectonic Terrain Synthesis + Relief Biome Masks, Backward Tectonics & Sub-Daily Continuable Weather

### Summary
Implemented all three pre-Milestone-5 revisions across all five crates: (1) an optional full **Star System & Co-Orbital Builder** with 2D top-down Orrery and live simulable world switching, (2) interactive **Creator Two-Tone & Height-Biome Relief Mask drawing**, **Non-Tectonic Terrain Synthesis**, and **Backward Tectonics from Relief Masks**, and (3) strict **weather animation freeze when paused**, **sub-daily (`3h` min) / partial-year weather simulation**, prognostic **checkpoint continuation** (append or fresh), standalone **`.tnwx`** weather archives, and embedded weather + star-system persistence inside **`.terranova`** v2 project saves.

### Changes
- **`crates/terranova-core`**:
  - `src/system.rs` — Added `SystemBodyKind`, `CoOrbitalKind` (`None`, `BinaryBarycenter`, `TrojanL4`, `TrojanL5`), `SystemBody`, `StarSystemPreset` (`AstrideBinary` with Decillon, Leiner, Resia, Stella, Esaron, Xinan & Astride; `SolLike`, `BinaryStars`, `HabitableMoonSystem`), and `StarSystem` with Kepler third-law auto-period calculation + manual overrides, heliocentric/barycentric 3D orbital positioning, `build_orbital_system_for_body` (translating binary partners, moons & host gas giants into active light/eclipse occluders), and `.tnsys` JSON save/load.
  - `src/terrain.rs` — Added 14-variant `TerrainRegionKind` Height-Biome Relief Mask (`Auto`, `Flatlands`, `Lowlands`, `Hills`, `Midlands`, `Highlands`, `Mountains`, `ExtremePeaks`, `Cliffs`, `RiftValley`, `ShallowShelf`, `AbyssalPlain`, `OceanRidge`, `DeepTrench`) with `relief_mask: Vec<TerrainRegionKind>` and mesh-resampling preservation.
  - `src/project.rs` — Bumped `TerranovaProject::CURRENT_VERSION = 2` with backward-compatible `#[serde(default)]` fields for `star_system`, `weather_checkpoint_bytes`, and `secondary_worlds` (`SavedSecondaryWorld`).
- **`crates/terranova-tectonics`**:
  - `src/relief.rs` — Implemented `ReliefSynthConfig`, `synthesize_nontectonic_terrain_from_masks` (auto or relief-mask-guided elevation synthesis on Two-Tone masks, preserving exact coastlines, auto-tagging coastal `Cliffs` onto `ShorelineModifier::Cliff`, and carving below-sea-level dry `RiftValley` basins), and `infer_tectonics_from_relief_masks` (Dijkstra barrier-cost plate partitioning snapped along painted Mountains/Peaks/Cliffs/Rifts/Ridges/Trenches with backward Euler pole solving for convergent & divergent kinematics).
  - `src/canvas.rs` — Added `BrushKind::PaintReliefMask` ("Relief Biome Mask") and `BrushSettings::relief_region`.
- **`crates/terranova-climate`**:
  - `src/state.rs` — Added `WeatherTimeInterval` (`Seasonal`, `Hours3`, `Hours6`, `Hours12`, `Days1`, `Days5`, `Days10`), partial-year `start_day`/`end_day`, `append_when_continuing`, `WeatherCheckpoint`, `SavedWeatherArchive` (`TNWX01` gzip-compressed JSON), non-periodic & periodic timeline interpolation (`keyframe_blend`, `keyframe_blend_at_day`), and `save_tnwx_file`/`load_tnwx_file`/`to_archive_bytes`/`from_archive_bytes`.
  - `src/atmosphere.rs` — Added `simulate_climate_with_continuation` supporting sub-daily (`3h`/`6h`/`12h`) diurnal instantaneous solar forcing + hourly ring/moon eclipses, partial-year runs, seamless continuation from a saved prognostic `WeatherCheckpoint` (skipping cold spin-up and appending new frames to the timeline), and upgraded `estimate_climate_resources` to return `(est_mb, planned_frames, est_eta)`.
- **`crates/terranova-app`**:
  - `src/system_ui.rs` — Added `CreatorSketchpad` (`256×128` 2:1 interactive Two-Tone + 14-band Height-Biome Relief Mask painter with live terrain synthesis preview), `draw_topdown_orrery` (interactive 2D top-down star system map with sqrt radial scaling, magnified binary barycenter pairs, rings, simulable badges, and click-to-switch), and `draw_star_system_editor`.
  - `src/wizard.rs` & `src/state.rs` — Added optional Step 0 **Star System & Co-Orbital Setup** (unchecked = standalone planet), `CreationSource::DrawTwoToneSketchpad`, non-tectonic synthesis toggle for sketchpad & imported Two-Tone maps, `CreatorTectonicMode::BackwardFromReliefMasks`, `WorldState::switch_active_system_body` (preserving per-planet terrain & weather with a shared synchronized system clock), and embedded weather/system save & restore in `.terranova`.
  - `src/render_2d.rs` — Added `MapOverlay::ReliefMasks` rendering and 2-column Height-Biome Relief Mask legend card.
  - `src/ui.rs` — Added top-toolbar **Active World Switcher**, left-palette **Relief Biome Mask** swatches, **Star System & 2D Orrery** panel in Planet & Rings, **Non-Tectonic Terrain Synthesis & Backward Tectonics** panel in Terrain & Coast, `Relief Biome Mask` readout in Point Info, and **Time Interval (`3h`–`10d` / Seasonal)**, **Start/Stop Day**, **Simulate Fresh / Continue from Checkpoint (Append)**, **`◀ Step` / `Step ▶`**, and **Save/Load `.tnwx`** controls in Climate & Weather.
  - `src/main.rs` — Fixed weather pause behavior so `streamline_phase` and `cloud_drift_phase` advance strictly when `weather_playing || orbit_playing` (completely freezing all wind, ocean, cloud, and rain animations when paused), synced shared Star System clock during playback, and wired live `CreatorSketchpad` texture uploads.

### Verification
- `cargo test --workspace` passed: **33 passed, 0 failed, 0 warnings** (added `kepler_period_matches_earth_1_au`, `astride_binary_system_maintains_decillon_leiner_barycenter_and_eclipses`, `nontectonic_synthesis_respects_twotone_coastlines_and_relief_masks`, and `subdaily_3h_partial_year_checkpoint_save_load_and_continue_appends_frames`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.


## 2026-12-24 — Milestone 4.3: Weather Physics & Visual Realism Overhaul, Reverse Gravity/Composition Solver & Full-Screen Creator Studios

### Summary
Diagnosed and fixed all unnatural weather artifacts (tropical zebra-ring oscillations, zig-zag ocean arrows, polka-dot clouds, and sharp winter polar cutoff), upgraded weather to synoptic Rossby-wave cyclones/fronts with satellite-grade wind-sheared clouds and silky RK2 streamlines, added planetary composition presets with a bidirectional backwards Sea-Level Gravity → Density/Size/Weight solver, fused Creator Cards 0 & 3 with a Full-Screen Stellar System Creator (embedding Card-1 physics for every body), and built a Full-Screen Live 2D Creator Map Editor supporting new & imported Two-Tone and Heightmap canvases with selectable resolution, Coast/Shoreline masks, and Height-Biome Relief masks.

### Changes
- **`crates/terranova-climate`**:
  - `src/ocean.rs` — Fixed critical missing `/ r_m` divisor on planetary vorticity gradient `beta = 2 * Omega * cos(lat) / R` inside `solve_ocean_gyres_and_upwelling` (which caused `±1.5e6` checkerboard oscillations in tropical ocean currents and SST), smoothed wind-stress curl forcing & coastal velocities, increased Jacobi convergence to 70 passes, and calibrated gyre scaling for realistic `0.15–1.8 m/s` basin currents.
  - `src/state.rs` — Added `synoptic_activity: f32` (`0.0..=2.0`, default `1.0`) to `ClimateSimConfig`.
  - `src/atmosphere.rs` — Replaced the hard sea-ice albedo/evaporation step at `freeze_c - 1.5°C` with a smooth ramp over `[-3.5°C .. +1.5°C]`; added traveling baroclinic Rossby-wave cyclones & anticyclones, tropical easterly waves, subtropical oceanic high-pressure domes, vorticity Ekman pumping, and warm-air-advection frontogenesis (looping cleanly in Seasonal mode and propagating day-by-day on sub-daily/partial-year runs); added light vector coherence smoothing preserving mountain barrier jets.
- **`crates/terranova-core`**:
  - `src/planet.rs`, `src/lib.rs` — Added 7 `PlanetComposition` presets (`RockySilicate`, `IronRich`, `LightRocky`, `OceanIceWorld`, `IceGiant`, `GasGiant`, `Custom`), `mass_kg()`, `mass_earth()`, and bidirectional backwards solvers (`solve_from_composition_and_gravity` using interior self-compression, `solve_density_from_gravity_keeping_diameter`, `solve_diameter_from_mass_keeping_density`, `solve_density_from_mass_keeping_diameter`).
  - `src/system.rs` — Extended `SystemBody` with gas-giant diameter bounds and `sync_body_from_planet_params` so editing any body's embedded Card-1 physics panel immediately updates orbital radius, mass (`M⊕`), eccentricity, and period.
- **`crates/terranova-app`**:
  - `src/render_2d.rs`, `src/render_3d.rs` — Removed the discrete `circle_filled` cloud-dot grid completely; added parallel spherical 3D domain-warped FBM wind-sheared satellite cloud compositing (`shade_satellite_clouds`) with low cellular marine stratus, mid cumulus/frontal bands + terrain drop-shadows, and anisotropically jet-stretched high cirrus; upgraded `draw_flow_streamlines_2d` to barycentric-sampled 2-stage RK2 tapered fading flow ribbons (Windy / Earth-Nullschool aesthetic) and upgraded `GLOBE_WGSL` 3D clouds with domain warping.
  - `src/creator_screens.rs` *(new)* — Built reusable `draw_planet_physics_editor` (Card 1 standalone AND embedded in every Stellar body + Workbench) & `draw_altitude_bounds_editor`, `draw_fullscreen_creator_map_editor` (`AppScreen::CreatorMapEditor` reusing the exact full-size 2D live viewport, all 5 brush shapes, Undo/Redo, Coast/Shoreline masks, 14 Height-Biome Relief masks, Ocean Depth Hints, Auto-Sketch Continents, Non-Tectonic Terrain Preview & Coastline Smoothing), and `draw_fullscreen_stellar_creator` (`AppScreen::StellarCreator` with zoom/pan 2D Orrery, Habitable Zone glow, live Play/Pause orbit animation, click-to-select body, and full Card-1 physics + rings for every body).
  - `src/state.rs`, `src/wizard.rs`, `src/system_ui.rs`, `src/ui.rs`, `src/main.rs` — Removed obsolete Blank Canvas source tabs in favor of `CreateTwoTone` & `CreateHeightmap` (with selectable Geodesic `L5–L10` OR 2D Pixel Grid `512×256`–`4096×2048` resolution) plus live full-screen editing of imported Two-Tone & Heightmap files; fused Creator Cards 0 & 3 cleanly while leaving Card 1 standalone; added the **Storm / Eddy Activity** slider in Climate & Weather and wired the new Composition / Reverse Gravity solver into the Workbench **Planet & Rings** tab.

### Verification
- `cargo test --workspace` passed: **35 passed, 0 failed, 0 warnings** (added `fixed_stommel_ocean_gyres_are_smooth_and_synoptic_activity_modulates_pressure` and `reverse_gravity_and_composition_solvers_match_earth_and_jupiter`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.



## 2026-12-24 — Milestone 4.4: 6-Belt Coriolis Wind Fix, Turing-Stripe & Cirrus Fixes, Dry/Airless Planet Modes, Universal Orbit Tilt, L10 Non-Mesh Pixel Editor & Direct-to-Disk Weather Streaming (`.tnwxs`)

### Summary
Implemented all five Milestone 4.4 upgrades across all five workspace crates: (1) planets without surface liquids and 3 selectable **Planet Weather Modes** (`No Atmosphere` vacuum blocking liquids, `No Liquids — Wind Only`, and `Full`), (2) **Orbital Tilt (`Inclination °` & `Ascending Node °`)** on every body and orbit (stars, planets, gas giants, moons, co-orbital binary pairs, and standalone worlds), (3) a true non-mesh **2D Pixel Map Editor** supporting scratch creation and map import up to **`L10` (`16384×8192`)**, (4) root-cause physics & rendering fixes establishing all 6 textbook **Coriolis Global Wind Belts**, eliminating the pulsing concentric Turing-stripe resonance pattern, and removing vertical high-cirrus smears, and (5) expanded weather sampling presets (`48/yr`, `96/yr`, `Days/Yr`, `Every 3h/Yr`, `Custom`) paired with indexed compressed **direct-to-disk `.tnwxs` streaming** with bounded-RAM LRU playback and lightweight linked paths in `.terranova` project saves.

### Changes
- **`crates/terranova-core`**:
  - `src/chemistry.rs` — Added `LiquidKind::None` ("None (Dry / No Surface Liquid)") and `is_none()`.
  - `src/planet.rs`, `src/lib.rs` — Added `PlanetWeatherMode` (`NoAtmosphere`, `DryAtmosphere`, `Full`), `orbital_inclination_deg`, `ascending_node_deg`, `set_weather_mode()`, `has_atmosphere()`, `has_surface_liquid()`, vacuum `0.0 bar` enforcement, and automatic liquid blocking in `NoAtmosphere` / `DryAtmosphere`.
  - `src/orbit.rs`, `src/system.rs` — Wired `params.orbital_inclination_deg` + `ascending_node_deg` into `OrbitalSystem::star_illuminations` and synced `SystemBody::inclination_deg` bidirectionally with `PlanetParams`.
  - `src/terrain.rs` — Added `PlanetTerrain::apply_dry_surface_mode()` (removes surface liquid while keeping all elevation terrain intact as dry basins/craters).
  - `src/project.rs` — Added backward-compatible `linked_weather_stream_path: Option<String>` on `TerranovaProject` and `SavedSecondaryWorld` so `.tnwxs` disk streams link without bloating `.terranova` files.
- **`crates/terranova-climate`**:
  - `src/stream.rs` *(new)* — Implemented `TNWXS002` indexed compressed binary disk-streaming archive (`StreamedClimateWriter`, `StreamedClimateReader`, compact raw-binary + gzip frame codec, incremental streaming summary accumulators, and O(1) seek bounded-RAM LRU cache).
  - `src/ocean.rs` — Fixed local tangent basis to match `mesh.rs` True East (`p × ref_up`) & True North (`east × p`) with matching Stommel–Munk forcing sign for physically accurate NH clockwise / SH counterclockwise gyres and western boundary intensification.
  - `src/state.rs`, `src/climograph.rs` — Added `WeatherTimeInterval::FullYearDays` & `FullYear3Hours`, `stream_to_disk_path`, `stream_cache_frames`, `planned_frame_count_for_year`, updated `estimate_climate_resources` to return `(ram_mb, disk_mb, est_frames, est_eta)`, and upgraded `AnnualClimate` with lock-free `resolve_frame_pair`, `sample_pair_cell`, `sample_pair_unit`, `frame_count`, `frame_timestamp`, `is_disk_streamed`, and `load_weather_file_auto` (supporting both `.tnwx` and `.tnwxs`).
  - `src/atmosphere.rs` — Fixed True East (`p × ref_up`) across both native GCM & orographic downscaler; eliminated the grid-scale Cloud–Temp–Pressure–Divergence Turing-stripe instability via 10-pass macro-smoothed radiative cloud forcing, 36-band zonal-mean-subtracted synoptic `p_thermal`, authoritative Coriolis `p_zonal` Global Wind Belts, 3-pass smoothed divergence (`-div * 2.8e4`), and temporal cloud-cover relaxation; implemented `NoAtmosphere` (pure radiative equilibrium, zero wind/rain/currents) & `DryAtmosphere` (full Coriolis winds/jets, zero rain/clouds/liquid); wired direct-to-disk `.tnwxs` streaming (including safe atomic `.tnwxs.tmp` replace when appending onto an existing stream) for both native GCM and single-frame orographic downscaling.
- **`crates/terranova-format`**:
  - `src/gif_export.rs` — Updated `export_weather_gif` to resolve keyframe pairs once per frame (`resolve_frame_pair` + `sample_pair_unit`) for lock-free high-speed GIF export directly from disk-streamed `.tnwxs` archives.
- **`crates/terranova-app`**:
  - `src/pixel_canvas.rs` *(new)* — Implemented `PixelMapCanvas` true non-mesh 2D pixel editor up to `16384×8192` (`L10`) supporting scratch creation & native-resolution map import, all 5 brush shapes, Coast/Shoreline masks, 14 Height-Biome Relief masks, Ocean Depth hints, sparse-patch Undo/Redo (memory-safe even at 16K), `64×` zoom with crisp native pixel detail tiles, parallel FBM Auto-Sketch Continents, and parallel baking onto `L5–L10` `GeodesicMesh` terrains.
  - `src/render_2d.rs`, `src/render_3d.rs` — Fixed True East (`unit × ref_up`) in satellite clouds & RK2 streamlines; fixed vertical high-cirrus smears at 45°S–60°S by replacing global sphere projection with continuous tangent-plane flow-warped wisps; upgraded all texture/tile/streamline sampling to lock-free `resolve_frame_pair`; added full dry-surface elevation rendering & legend support when `!has_surface_liquid()` and suppressed 3D GPU clouds on airless/dry worlds.
  - `src/state.rs`, `src/creator_screens.rs`, `src/wizard.rs`, `src/system_ui.rs`, `src/ui.rs`, `src/main.rs` — Integrated `PixelMapCanvas` (presets up to `8192×4096 L9` & `16384×8192 L10` + native-size imported pixel editing) into `AppScreen::CreatorMapEditor`; added `PlanetWeatherMode`, `LiquidKind::None`, and **Orbital Tilt / Ascending Node** across Card 1, Workbench, inline Stars, Star System bodies, and Binary Pairs; fixed Point Info slope True East axis; added `48/yr`, `96/yr`, `Days/Yr`, `Every 3h/Yr`, `Custom`, **Direct-to-Disk `.tnwxs` Streaming**, and `.tnwx`/`.tnwxs` unified loading + linked stream persistence in `.terranova`.

### Verification
- `cargo test --workspace` passed: **38 passed, 0 failed, 0 warnings** (added `all_six_coriolis_global_wind_belts_have_exact_physical_directions`, `no_atmosphere_and_dry_atmosphere_modes_and_disk_streaming_work`, and `pixel_canvas_paints_undoes_redoes_and_bakes_to_geodesic_mesh`).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.


## 2026-12-24 — Milestone 4.5: 5-Layer Primitive-Equation GCM, Shallow-Water Ocean Gyres, Prognostic Cryosphere & Live Progress/Cancel

### Summary
Replaced the diagnostic zonal pressure/wind-belt climate model and equilibrium Stommel–Munk ocean solver with a genuine **5-Layer Hybrid $\sigma$–$p$ Primitive-Equation Atmospheric GCM** coupled to a **Prognostic 1.5-Layer Reduced-Gravity Shallow-Water Ocean Solver**, **Kasten–Young Zenith Air-Mass Shortwave** & **Two-Band Two-Stream Longwave Radiation**, and a **Prognostic Cryosphere** (thermodynamic sea ice & land snowpack/polar ice caps with exact latent heat of fusion). Set **`L4`** as the fast default Base Global GCM while preserving selectable **Orographic Downscale (`L4–L7` → `L5–L10`)** and **Full Native Dynamical GCM (`L4–L10`)**, and added an atomic **Live Progress Bar + Safe Cancel Simulation** modal.

### Changes
- **`Cargo.toml`**:
  - Enabled `opt-level = 2` for `[profile.dev]` so local runs and GCM tests execute at near-release speed while preserving fast incremental rebuilds.
- **`crates/terranova-core`**:
  - `src/insolation.rs` — Added Kasten–Young (1989) spherical atmospheric air-mass `clear_sky_sw_transmittance` (`k = 0.242`), `InstantSolarSample::surface_sw_flux_w_m2`, `DaySolarSummary::daily_mean_surface_sw_w_m2`, and `mean_daylight_cos_zenith` so grazing high-latitude polar sunlight experiences realistic optical path attenuation.
- **`crates/terranova-climate`**:
  - `src/ocean.rs` — Complete rewrite with pole-free 3D spherical operators (`SphericalOps`), `OceanGeometry`, prognostic 1.5-layer reduced-gravity shallow-water gyre solver (`step_ocean_shallow_water`) resolving Western Boundary Currents, subtropical/subpolar gyres, ACC, and coastal/equatorial Ekman upwelling, plus `step_ocean_mixed_layer_and_ice` (55 m ocean mixed layer, Fresnel open-ocean vs. `0.76` sea-ice albedo, conductive ice skin temperature, basal melt, and exact $L_f = 334\text{ kJ/kg}$ sea-ice thickness `0..5 m`).
  - `src/atmosphere.rs` — Complete rewrite with a **5-Layer Hybrid $\sigma$–$p$ Primitive-Equation Dynamical Core** (`SIGMA = [0.92, 0.74, 0.50, 0.26, 0.09]`, `TOPO_W = [1.0, 0.70, 0.30, 0.05, 0.0]`), adaptive-CFL Wicker–Skamarock RK3 covariant horizontal advection, energy-conserving 5×5 tridiagonal Crank–Nicolson physical-$T_k$ vertical thermodynamics with rigid tropopause lid, 4th-order biharmonic + Rhie–Chow A-grid pressure stabilization, Two-Band (8–12 µm IR window + square-root Beer–Lambert H₂O/GHG) two-stream LW radiation + humidity-weighted tropospheric SW + Layer 4 ozone UV, dry & Betts–Miller deep moist convection, large-scale frontal/orographic condensation, prognostic 3-layer clouds (with marine stratocumulus), prognostic land snowpack (`0..6 m` SWE, `albedo = 0.80`), baroclinic forced vertical-zone coupling, live `ClimateProgressTracker` + cancellation support, and `L4–L10` downscaler with alpine snowline refinement.
  - `src/state.rs`, `src/stream.rs`, `src/lib.rs` — Added `ClimateProgressTracker`, `sea_ice_q`/`snow_depth_q` (`31 B/cell`) on `ClimateKeyframe`, `sea_ice_m`/`snow_depth_m` on `InstantWeatherSample`, full 5-layer + cryosphere checkpoint fields, default `OrographicDownscale { base_gcm_level: 4 }`, and upgraded `.tnwxs` streaming to `TNWXS003` (backwards-compatible with `TNWXS002`).
- **`crates/terranova-format`**:
  - `src/gif_export.rs`, `src/lib.rs` — Added `blend_cryosphere_rgb`, `cryosphere_overlay_rgb`, `WeatherGifLayer::SnowAndSeaIce`, and integrated cryosphere shading into `WeatherGifLayer::CompositeWeather`.
- **`crates/terranova-app`**:
  - `src/state.rs` — Added `MapOverlay::SnowAndSeaIce` (`23` overlays), `WorldState::show_snow_and_ice` (default `true`), upgraded `PendingClimateJob` with `Arc<ClimateProgressTracker>` + `started_at`, and wired cancellation handling.
  - `src/render_2d.rs` — Updated `sample_climate_lut_pair` with cryosphere fields; blended prognostic polar ice caps, sea ice, and alpine snow onto `Elevation` (2D & 3D globe + HD zoom tiles), `WeatherComposite`, and `SeaTemperatureAndCurrents`; rendered `MapOverlay::SnowAndSeaIce` with a dedicated Cryosphere Legend card; slightly boosted ocean streamline visibility (`steps = 15`) for Western Boundary Currents.
  - `src/ui.rs` — Enabled `Target Level` `L4–L10`, showed `Orographic Downscale (Fast)` (`L4` default base) vs. `Full Native GCM` for `sim_level >= 5`, updated resource display to `31 B/cell`, added **Snow & Ice** quick overlay pill and **Snow & Sea Ice** visibility checkbox, and added **Sea Ice Thickness** / **Snowpack & Ice Cap** telemetry rows in **Point Info**.
  - `src/main.rs` — Upgraded the climate simulation modal with a live `egui::ProgressBar`, Spin-Up / Recording phase, simulated Day, Frames written, elapsed seconds, and a safe **Cancel Simulation** button.

### Verification
- `cargo test --workspace` passed: **36 passed, 0 failed, 0 warnings** (Earth-like 5-layer `L4` benchmark verified: Global Mean `15.7°C`, Global SST `15.6°C`, Open-Ocean Eq SST `22.6°C` > Subtropics `19.6°C`, Precip `1078 mm/yr`, Max Wind `36.1 m/s`, Max Ocean `1.00 m/s`, Permanent Summer Polar Caps: North Pole `2.79 m` sea ice at `-0.1°C` & South Pole `3.37 m` SWE Antarctic ice cap at `-6.8°C`, emergent Trade Winds + NH/SH Westerlies + `+20 m/s` Upper Jets with zero hard-coded wind belts).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.



## 2026-12-24 — Milestone 4.5.1: L7/L8 Panic Fix, CPU Parallelization, Organic Non-Hexagonal Clouds & 15-Minute Minimum Frame Step

### Summary
Fixed the `L7`/`L8` Full Native GCM `f32::clamp` panic in cold high-altitude / polar domes, parallelized the remaining single-threaded CPU physics & radiation passes across all cores, eliminated low-`Lx` (`L4`/`L5`) hexagonal cloud contours and frame-to-frame cloud popping in both 2D and 3D views, and lowered the minimum weather frame interval from 3 hours down to **15 minutes**.

### Changes
- **`crates/terranova-climate`**:
  - `src/state.rs` — Added `WeatherTimeInterval::Minutes15`, `Minutes30`, and `Hours1` (minimum step `15 min` = `1/96` day), raised disk-streamed frame cap to `40,000` frames, updated parallelized CPU runtime ETAs, and added fast lock-free `AnnualClimate::sample_single_cell` & `sample_clouds_single_unit`.
  - `src/atmosphere.rs` — Fixed the `L7`/`L8` `clamp(min=1e-6, max<1e-6)` panic by clamping condensation threshold & post-condensation `q_k` to `>= 1e-6` and strictly ordering `(lo, hi)` bounds in RK3 moisture/cloud/temperature advection; parallelized Phase B3 (both biharmonic hyperdiffusion passes), Phase C1 (2-stream column radiation), Phase C3 (land/snowpack/convection/condensation/clouds), and lightweight inner passes (`A1`, `A3`, `B2`, `C1b`) at `L6+`; replaced hard convective on/off switching with a smooth $C^1$ Hermite `smoothstep` ramp over CAPE & RH + time-step-aware precipitation/cloud relaxation for 15-minute steps; added gentle horizontal cloud-shield diffusion (`C3b`) to remove isolated 1-cell hexagons; fixed `est_total_phys_steps` progress budgeting for sub-hourly frame intervals.
- **`crates/terranova-app`**:
  - `src/render_2d.rs` — Added `sample_warped_advected_clouds` (mesh-cell-scaled 3D FBM domain warping of cloud/precip fields + dual-advected upwind/downwind smoothstep keyframe cross-fading) and applied it to `rebuild_preview_textures`, `rebuild_zoom_detail_tile`, AND the parallelized `512×256` 3D Globe GPU cloud texture; smoothed cloud layer edge falloff with `smoothstep_f32` to eliminate edge popping.
  - `src/ui.rs` — Lowered partial-span Start/Stop Day minimum step & drag bounds to `15 min` (`15/1440` day), added `+6h` quick span button, and formatted sub-daily playback clock time as `HH:MM`.

### Verification
- `cargo test --workspace` passed: **37 passed, 0 failed, 0 warnings** (added `subdaily_15min_stepping_and_extreme_cold_moisture_clamping_never_panic` verifying exact 15-minute frame spacing and cold `-55°C` 7.5 km high-peak moisture clamping safety).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.



## 2026-12-24 — Official Real-Earth Preset, Solar System & Multi-Year Radiative Calibration

### Summary
Bundled the user-provided `1280×640` official Earth ETOPO bathymetry + topography heightmap (`assets/earth_heightmap.jpg`) with exact pixel-to-elevation calibration, exact NASA Earth–Sun–Moon & Solar System parameters, 8 iconic real-world Earth verification stations, one-click Start Screen & Creator Wizard preset integration, and a full end-to-end Real-Earth scientific validation benchmark (`official_earth_preset_matches_real_earth_astronomy_terrain_and_climate`).

### Changes
- **`assets/earth_heightmap.jpg`** *(new)*: Bundled official `1280×640` equirectangular Earth heightmap (embedded cleanly via `include_bytes!`).
- **`crates/terranova-core`**:
  - `src/planet.rs` — Fixed geocentric solar longitude of Earth perihelion (`102.9°` → `282.9°`, Jan 3 perihelion / Jul 4 aphelion) and added `PlanetParams::earth_official()` (`12,742 km`, `5,514 kg/m³`, `9.80665 m/s²`, `1.01325 bar`, `24.0 h`, `365.25636 d`, `23.4393°` tilt, `e = 0.0167086`, `+8,849 m` / `-430 m` / `-10,984 m`).
  - `src/orbit.rs` — Added `OrbitalSystem::earth_sun_moon()` (Sun `1.000 L☉` / `1,361.0 W/m²` / `5,772 K` @ `1.000 AU`; Moon `384,400 km`, `27.32166 d`, `1.023 km/s`, `5.145°` inclination, `1,737.4 km` radius; rings disabled).
  - `src/system.rs` — Added `StarSystemPreset::SolarSystem` (Sun, Mercury, Venus, Earth [active, simulable], Moon, Mars [simulable], Jupiter, Saturn w/ Cassini rings) with exact NASA Fact Sheet orbits.
  - `src/insolation.rs` — Added `WeatherStation::earth_reference_stations()` (Manaus/Amazon, Tamanrasset/Sahara, Mumbai/Monsoon, London/Gulf Stream, New York, Tokyo/Kuroshio, North Pole, Vostok/Antarctica).
- **`crates/terranova-climate`**:
  - `src/atmosphere.rs`, `src/ocean.rs` — Calibrated multi-year radiative equilibrium (`gh_base = 1.92`, cloud SW attenuation `-0.40/-0.32/-0.10`) and ocean Rayleigh drag (`0.24 * beta * dx`) against the 2-year Real-Earth benchmark so Earth stays near `+15–17°C` with permanent Arctic sea ice & Antarctic ice sheet instead of drifting warm.
- **`crates/terranova-format`**:
  - `src/import.rs`, `src/lib.rs` — Embedded `EARTH_HEIGHTMAP_BYTES`, added `earth_heightmap_import_options()` (`-8,160 m .. +6,390 m`, `57.06 m/gray`, exact sea level at `gray = 143` -> `28.7%` land on `L6`), `inspect_image_bytes`, `ImportPreviewSource::from_bytes`, `import_map_bytes_to_terrain`, `import_earth_preset_terrain`, and the end-to-end `official_earth_preset_matches_real_earth_astronomy_terrain_and_climate` benchmark test.
- **`crates/terranova-app`**:
  - `src/state.rs`, `src/wizard.rs`, `src/main.rs`, `src/system_ui.rs`, `src/creator_screens.rs` — Added `CreationSource::OfficialEarth`, `NewProjectDraft::official_earth()`, one-click **"🌍 Official Earth Preset (Real Terrain + Sun & Moon)"** button on the Start Screen, live 2:1 Earth preview in the Wizard, Solar System preset in all Orrery/Stellar UIs, and auto-populated 8 Earth reference stations when creating Earth.

### Verification
- `cargo test --workspace` passed: **38 passed, 0 failed, 0 warnings** (`terranova-core`: 15, `terranova-climate`: 9, `terranova-format`: 7, `terranova-tectonics`: 6, `terranova-app`: 1).
- `cargo build -p terranova-app` succeeded with exit code `0` and **0 warnings**.
- **Official Earth Preset Benchmark (`L4` 5-Layer GCM → `L6` Terrain, 2 spin-up years):**
  - Astronomy: `1,361.0 W/m²` (Jan `1,407.6` / Jul `1,316.6`), Moon `384,400 km` / `27.32 d` / `1.023 km/s` / `5.14°`
  - Terrain (`L6`): `28.70%` land (Real `29.2%`), Andes `+4,030 m`, Greenland `+3,252 m`, Antarctica `+3,769 m`, London `+47 m`, Pacific `-4,556 m`
  - Climate: Global SST `+17.1°C` (Real `17°C`), Global Air `+17.0°C` (Real `14.5°C`), Precip `1,191 mm/yr` (Real `990`), Manaus `+26.5°C` (`Aw`), Mumbai `2,036 mm/yr` (`Aw`), Tokyo `Cfa` `1,073 mm/yr`, New York `Cfa`, North Pole permanent `1.44–2.10 m` sea ice, Vostok `EF` permanent `3.30–3.38 m` ice cap.

---

## Milestone 5 Complete + Uncapped Frames & Earth Benchmark Defaults (2026-12-24)

### 1. Uncapped Weather Generation Frames & Pre-Configured Earth Benchmark Defaults
- **Removed Artificial Frame Ceilings:** Removed hard upper caps (`4,096` / `20,000` / `40,000` frames) in `terranova-climate/src/state.rs` (`ClimateSimConfig::planned_frame_count_for_year`) and widened the `Custom Samples/Yr` UI input in `terranova-app/src/ui.rs` to `4..=10_000_000`. Pair large runs with Direct-to-Disk `.tnwxs` chunked streaming to keep RAM bounded.
- **One-Click Official Earth Benchmark Defaults:** Added `ClimateSimConfig::official_earth_benchmark(world_level)` (`keyframe_count = 12`, `spinup_years = 3`, `L4` base GCM with `OrographicDownscale` for `L5+`, `synoptic_activity = 1.0`, `greenhouse_boost = 1.0`, `ocean_heat_transport = 1.0`, `moisture_scale = 1.0`, `orographic_strength = 1.0`). In `WorldState::from_build`, loading the **Official Earth** preset now automatically applies all benchmark defaults, calibrated NASA/ETOPO `earth_heightmap_import_options()`, `preview_year_frac = 0.31` (July), `preview_day_frac = 0.50`, `show_ring_shadow = false`, all 8 real-world reference `WeatherStation`s, and opens directly to the **Climate & Weather** tab ready for one-click simulation.

### 2. Milestone 5 — Hydrology, Full SIA Cryosphere, Climate-Coupled Erosion, Biomes & Backward Solver
- **Global Hydrology, Lakes & Rainfall Basins (`terranova-climate/src/hydrology.rs`):**
  - Exact Barnes (2014) **Priority-Flood** depression filling and spill-rim discovery on the geodesic spherical mesh.
  - Physical water-balance lake solver balancing catchment runoff (`Budyko-Turc P_rain + snowmelt - AET`) against open-water lake evaporation (`1.15 × PET`) to distinguish **Freshwater Exorheic Lakes** (overflowing spill rim to ocean), **Saline Endorheic Lakes** (Caspian/Dead Sea equilibrium level), and **Salt Flat / Playas**.
  - Topological Kahn flow accumulation computing annual + 4-season river discharge (`m³/s`), exact **Strahler stream orders (`1..=10`)**, oceanic vs. endorheic **Rainfall Basins / Watersheds**, and optional **River-Valley Carving** (`carve_river_valleys`).
- **Full Planetary Cryosphere (`terranova-climate/src/cryosphere.rs`):**
  - Annual Surface Mass Balance (SMB) combining snowfall accumulation minus Positive Degree-Day (PDD) + net-insolation radiative melt (directly responsive to planetary ring shadows and elevation lapse cooling).
  - Nonlinear **Glen's Flow Law ($n = 3$) Shallow Ice Approximation (SIA)** on the spherical geodesic mesh with adaptive-CFL conservative flux divergence, elevation-lapse feedback, ocean-margin iceberg calving (**Ice Shelves**), sea-ice classification respecting `liquid.solid_floats`, and optional **Glacial Eustatic Sea-Level Drawdown** (`apply_glacial_sea_level_drawdown`).
- **Climate-Coupled Erosion Pass (`terranova-tectonics/src/erosion.rs`):**
  - Added `ClimateErosionConfig` and `apply_climate_coupled_erosion` combining precipitation/discharge-weighted fluvial incision (windward vs. rain-shadow asymmetry), SIA ice-flux U-valley & coastal **Fjord** over-deepening, and thermal talus relaxation (auto-refreshing hydrology when active).
- **18 Physical Biomes + Custom User Biomes (`terranova-climate/src/biomes.rs` & `terranova-tectonics/src/canvas.rs`):**
  - Defined physical climate envelopes (`BiomeEnvelope`) for all 18 `BiomeKind` categories plus user-defined `CustomBiomeDef` entries, Whittaker/Köppen global biome classification with annual Aridity Index (`P / PET`) and area-weighted coverage summary.
  - Added `BrushKind::PaintBiome` and `BrushSettings::target_biome_override` (`0` = Clear/Auto, `1..=18` = standard biomes, `100+` = custom biomes) to paint target biomes directly onto the 2D map or 3D globe.
- **Backward Biome-Constrained Climate Solver (`terranova-climate/src/inverse.rs`):**
  - Implemented `solve_backward_biome_climate` supporting all three modes (`StrictPhysics`, `GuidedAssimilation { enforcement }`, and `EnforcedBiomes`): Stage 1 global & offshore-SST physical boundary levers, Stage 2 smooth compensating thermal & vertical forcing clusters passed through the **real 5-layer GCM** so downstream winds/rain shadows stay coherent, Stage 4 outward-feathered residual assimilation, per-cell **Naturalness / Anomaly Heat Map** (`anomaly_score`, `ΔT`, `ΔP`), and human-readable **Physical Conflict Diagnostics**.
- **Studio UI, Overlays & Vector Rivers (`terranova-app`):**
  - Added 5 new overlays (`Biomes`, `RainfallBasins`, `RiversAndLakes`, `GlaciersAndSeaIce`, `BiomeAnomaly`) with publication-grade Legend Cards, crisp 2D Strahler-scaled seasonal vector river rendering (`draw_rivers_2d`), the new **Hydrology & Biomes** right-inspector tab, Custom Biome editor, async cancelable Backward Biome solving via `PendingClimateJob`, `PaintBiome` brush swatch selector, and full Milestone 5 **Point Info** telemetry.

### 3. Verification
- Executed full 5-crate workspace `cargo test --workspace` and `cargo build -p terranova-app`: **42 / 42 unit tests passing** (including 4 new Milestone 5 physics unit tests covering Priority-Flood freshwater vs. saline lakes, SIA polar ice sheets + ring-shadow snowline lowering, 18+custom biome envelopes, and backward biome solver convergence & anomaly isolation), **0 compiler warnings, 0 errors**.

---

## Post-Milestone 5 Codebase Audit, 15 Bug Fixes, QoL Upgrades & Earth Re-Benchmark (2026-12-24)

### 1. Physics & Accuracy Bug Fixes
- **All-Keyframe 4-Quarter Averaging (`hydrology.rs`, `biomes.rs`):** Replaced 4-instant snapshot sampling (`0.0, 0.25, 0.50, 0.75`) with up-to-24-frame seasonal quarter averaging so traveling baroclinic storms no longer produce random desert/steppe dropouts in humid basins.
- **Calibrated PET (`hydrology.rs::estimate_pet_mm_yr`):** Re-calibrated to real Priestley–Taylor / Thornthwaite demand (`~500 mm/yr` at 10°C, `~800 mm/yr` at 15°C, `~1,450 mm/yr` humid tropics, `~2,050 mm/yr` sunny deserts).
- **Chained Exorheic Lake Outflow (`hydrology.rs`):** Sorted depressions in descending spill elevation and propagated upstream freshwater lake outflow downstream into lower lakes/catchments.
- **SIA Glacier Diffusivity Unit Fix & Equilibrium Integration (`cryosphere.rs`):** Corrected the `10¹⁰×` SIA diffusivity unit scaling (`D = 3.5e9 * g_ratio³ * H_km⁵ * |∇s|²` m²/yr) and raised default `sia_years` to `4,500` yrs (UI slider `100..=15,000` yrs, `~0.02–0.04s` at L6).
- **Exotic Non-Floating Liquid Sea-Ice Fix (`ocean.rs`):** `step_ocean_mixed_layer_and_ice` now respects `liquid.solid_floats`, preventing floating surface ice on methane/CO₂ worlds where frozen solids sink.
- **Glacier vs. Alpine Biome Threshold (`biomes.rs`):** Prevented warm high plateaus (`Tibet +5.2°C, 0 m ice`) from misclassifying as `GlacierIceSheet` when SIA ice is absent; refined `BorealTaiga` and `TropicalRainforest` envelopes.
- **5-Layer GCM Vertical-Motion Convection Coupling & Fixes (`atmosphere.rs`):**
  - Added physical Arakawa–Schubert / Tiedtke vertical-velocity coupling (`vert_conv_mod`) to Betts–Miller convection + subsidence suppression in `downscale_single_keyframe` so sinking subtropical highs suppress desert rainfall while ascending ITCZ zones amplify tropical rainfall.
  - Removed the hidden `.min(2.0)` clamp on `spinup_years` so `3` and `4` spin-up years work as configured; replaced fixed `c_int` approximation with exact Brunt–Väisälä `N·H/π`; balanced `gh_base = 1.90` against the strengthened tropical cloud deck.

### 2. Feature, Rendering, Persistence & Cleanup Fixes
- **3D Globe Double-Cloud Ghosting (`render_3d.rs`):** Restricted GPU 3D cloud overlay to non-cloud-baked maps (`Elevation`, `Biomes`, `Precipitation`) so `WeatherComposite` and `CloudCover` no longer render misaligned double clouds.
- **Backward Biome Solver + Disk Streaming (`inverse.rs`):** Prevented Stage 4 residual assimilation from silently skipping when `.tnwxs` disk streaming is checked.
- **Project Save/Load Persistence (`project.rs` v3, `state.rs`, `terranova-climate/src/lib.rs`):** Added backward-compatible `climate_forcing_json` (Updrafts/Downdrafts, Temp Sources, Custom Biomes, Backward Mode) and `stations` persistence to `.terranova` files.
- **Stale Layer Reset (`state.rs`, `ui.rs`):** Added `WorldState::clear_derived_m5_layers()` called on `Regenerate From Scratch`, `New Empty Canvas`, and `Apply Imported Map`.
- **Minor Cleanup:** Removed redundant `if/else if` branch in `terranova-tectonics/src/simulation.rs` and unused test import in `terranova-format/src/import.rs`.

### 3. QoL Upgrades Added
- **One-Click Full World Pipeline (`state.rs`, `ui.rs`):** Added `🌍 Simulate Full World (Weather → Rivers → Glaciers → Biomes)` button in both **Climate & Weather** and **Hydrology & Biomes** tabs, running the full coupled chain asynchronously on worker threads.
- **Major River & Lake Map Labels (`render_2d.rs`, `ui.rs`):** Toggleable crisp pill labels for the top major lakes (Fresh/Saline/Playa + km²) and major exorheic river mouths (m³/s + Strahler order).
- **Planetary Realism Scorecard (`ui.rs`):** Collapsible at-a-glance global summary card in **Hydrology & Biomes** showing Land/Ocean %, Mean Air/SST, Mean Precip, Forest/Desert %, Glaciated Land / Sea Ice %, Glacial Sea-Level Δ, Peak River, and Largest Lake.

### 4. Re-Verified Official Earth Benchmark (`L6`, `40,962` cells, 42/42 Workspace Tests Passing, 0 Warnings)
- **SIA Cryosphere (`0.02s`):** Land Ice **`25.93M km³`** (Real `~29.7M km³`), Glaciated Land **`9.4%`** (Real `~10%`), Perennial Sea Ice **`4.1%`** (Real `~3–4%`, Arctic Pole `3.22m` Win / `1.73m` Sum), Greenland Dome **`3,360m`** (Real `~3,200m`), Eustatic Sea-Level Drawdown **`-65.4 m`** (Real `~-66 m`).
- **Wind Belts (Equinox):** `NH_Trades = -1.39 m/s`, `SH_Trades = -0.92 m/s`, `NH_West = +5.70 m/s`, `SH_West = +3.80 m/s`, Upper Jets `32°N = +14.4`, `46°N = +21.6`, `32°S = +12.5`, `50°S = +15.5 m/s`.
- **Hydrology (`0.01s`):** Great Lakes (`+44.3°, -81.9°`, `202m` deep) classified as Freshwater Exorheic; Nile (`+29.9°, +31.4°`, `3.63M km²`), Mississippi (`+33.3°, -91.4°`, `2.64M km²`), Ob/Yenisei (`6.78M km²`), and Caspian/Aral Endorheic (`2.87M km²`) basins emerged naturally.
- **Biomes:** Sahara (`Tamanrasset`) **`Hot Desert (BWh, 134 mm/yr, AI 0.10)`**, Amazon (`Manaus`) **`Tropical Monsoon Forest (Aw, +26.6°C, 1,047 mm/yr)`**, Tibet Plateau **`Alpine / High Mountain (+5.2°C, 0m ice)`**, Antarctica (`Vostok`) **`Glacier / Ice Sheet (EF, -19.9°C, 1,199m ice)`**.

---

## Climate Calibration, 3D Globe Orientation Fix, Paused Streamlines, Partial-Year Isolation & High-Contrast Biomes (2026-12-24)

### 1. Climate Physics Calibration (Fixing Hothouse Overheating, `+20°C` Himalayas & `L5→L7` Foehn Deserts)
- **Elevation-Scaled Column Radiation (`terranova-climate/src/atmosphere.rs`):** Passed local mountain surface pressure `p_local_bar = p_bar * p_surf_ratio[i]` and elevation-scaled greenhouse optical depth `gh_local = gh_base * p_surf_ratio[i]^0.68` into `column_radiation`. High plateaus (Himalayas/Tibet, Greenland, Antarctica) now radiate through physically thin alpine air instead of receiving a sea-level greenhouse blanket with half-mass air layers.
- **Radiative Balance & Soil-Moisture Recycling (`atmosphere.rs`):** Calibrated `gh_base = 1.86`, H₂O band absorption, cloud SW/LW balance, snowmelt recharge into the root-zone soil bucket (`170 mm`), and stronger subtropical subsidence suppression (`vert_conv_mod`) so global Earth climate equilibrates cleanly around `+14.5–15.8°C` with permanent polar caps, sub-zero Himalayas, temperate Europe/North America, and arid subtropics.
- **Resolution-Normalized `L7–L10` Orographic Downscaling (`atmosphere.rs`):** Normalized `PreparedDownscale` elevation gradients by mesh cell spacing (`(dx_km / 80.0)^0.45`) and gated Foehn leeward warming/drying onto genuine mountain slopes so `L5 → L7`/`L10` no longer turns rolling continental hills into `+6.5°C` Foehn deserts.

### 2. 3D Globe East-West Inversion Fix
- **GPU 3D Viewport (`terranova-app/src/render_3d.rs`):** Fixed east-west mirroring caused by projecting `terranova-core`'s `+Z = +90° E` sphere into a right-handed 3D camera (`cam.right = -Z`). Reflected display Z consistently across the WGSL shader (`lon = atan2(-p.z, p.x)`), sun & ring plane normals, 3D cloud advection, and CPU ray-picking (`screen_to_unit_3d`).
- **3D GIF Exporters (`terranova-format/src/gif_export.rs`):** Applied the matching camera basis (`right = Y × fwd`, `up = fwd × right`) to both `export_sunset_gif` and `export_weather_gif` so 3D exported GIFs match 2D orientation 1-to-1.

### 3. Paused Air & Ocean Streamlines (Clouds & Clock Frozen)
- **`terranova-app/src/main.rs` & `ui.rs`:** Re-enabled smooth 60 FPS `streamline_phase` animation for wind, upper jets, and ocean currents while paused (visualizing instantaneous velocity vectors on the frozen date), while keeping `cloud_drift_phase` and calendar time strictly frozen at their precomputed positions when paused.

### 4. Partial-Year Isolation, Auto-Promotion at 1 Year & "Finish Year Simulation"
- **`terranova-climate/src/state.rs`:** Added `AnnualClimate::covers_full_year`, `remaining_days_to_full_year`, and `split_completed_year` (plus unit test `partial_year_isolation_and_overflow_split_at_year_threshold`). When a continued partial simulation reaches or crosses `1.0` planetary year, the exact 1-year slice `[start .. start + year_days]` is promoted into a periodic full-year dataset and any overflow days past 1 year are split cleanly into Year 2's partial dataset with the live checkpoint preserved.
- **`terranova-app/src/state.rs` & `ui.rs`:** Separated `WorldState::annual_climate` (canonical full-year baseline driving Hydrology, SIA Glaciers, Biomes, Realism Scorecard, Annual Climographs, and Weather-over-Year GIF export) from `WorldState::partial_climate` (isolated partial window). Added a `🌍 Full Year | ⏱ Partial` view switcher in the Weather panel and a one-click **`✦ Finish Year Simulation`** button to fill in the exact remaining days of the year from the partial checkpoint.

### 5. High-Contrast Biome Palette
- **`terranova-climate/src/lib.rs`, `biomes.rs` & `terranova-app` (`state.rs`, `render_2d.rs`, `ui.rs`):** Added `BiomePalette { Natural, HighContrast }` with 18 vivid, hue-separated colors across all standard biomes, toggleable instantaneously in both the **Hydrology & Biomes** tab and the top toolbar when the Biomes overlay is active (reflected in 2D/3D maps, L7–L10 detail tiles, Legend Card, coverage list, and `PaintBiome` swatches).

### 6. Verification
- **43 / 43 workspace unit tests passing** (`terranova-core`: 15, `terranova-climate`: 14, `terranova-format`: 7, `terranova-tectonics`: 6, `terranova-app`: 1) and `cargo build -p terranova-app` succeeded with **0 errors, 0 warnings**.
- **Official Earth Benchmark (`L4 → L6`):** Global Air **`+15.8°C`**, SST **`+16.1°C`**, Precip **`1,049 mm/yr`**; SIA Land Ice **`30.93M km³`** (`11.2%` land, Greenland `2,543 m`, Antarctica `1,574 m`, Arctic Sea Ice `3.82 m` Win / `3.18 m` Sum); Tibet Plateau **`-0.3°C` (`ET`, Glacier)**; London **`+16.0°C` (`Temperate Broadleaf Forest`)**; New York **`+16.9°C` (`Temperate Broadleaf Forest`)**; Siberia **`-0.5°C` (`Boreal / Taiga`)**.


---

## Resolution-Invariant 5-Layer GCM & `wgpu` GPU Compute Engine (2026-12-25)

### 1. Root-Cause Fixes for `L5+` High-Resolution Climate Convergence
Diagnosed via exact step-by-step global enthalpy budgeting why `L5+` native GCM runs previously overheated into a `+28°C` desert hothouse while `L4` stayed temperate: the non-conservative vertical advection & horizontal RK3 advection leaked `~+60 W/m²` of spurious numerical heat at `L4` and `~+120 W/m²` at `L5+`.
- **Strictly Monotone Implicit Upwind Potential-Temperature (`θ`) Vertical Solve (`terranova-climate/src/atmosphere.rs`):** Replaced centered `T_k` vertical differences in `step_cont_cell` with an unconditionally stable 5×5 Thomas tridiagonal upwind `θ = T / σ^κ` solve, completely eliminating Layer 0→3 numerical heat pumping across all geodesic levels.
- **Exact Global Adiabatic Enthalpy Conservation (`atmosphere.rs`):** Added spherical area-weighted per-layer enthalpy conservation after Phase B1 (horizontal RK3 advection) and exact global column enthalpy conservation after Phase B3 (biharmonic hyperdiffusion), enforcing **`0.000 K` dynamical energy drift** across `13,000+` steps on `L3–L10`.
- **Time-Invariant Condensation & `dx`-Scaled Synoptic Filtering (`atmosphere.rs`):** Made stratiform condensation rate timestep-invariant (`cond_frac = 1 - exp(-dt / 3600s)`), normalized hourly cloud feed (`cond_rate_hr`), scaled `oro_res_scale`, `biharm_coeff`, `ps_lap1_coeff`, and `f_up_smooth_passes` with cell spacing `dx_m`, and calibrated radiative equilibrium (`gh_base = 2.22`, `f_win = 0.225`) directly onto Earth's real `+14.5–15.5°C` balance.
- **Subtropical ELA Cryosphere Test Calibration (`cryosphere.rs`):** Raised the synthetic 25°N subtropical highland in `sia_cryosphere_builds_polar_ice_sheets_and_responds_to_ring_shadows` from `2,400 m` to a physically realistic `4,000 m` subtropical glacier snowline now that `L3` no longer has a `-10°C` cold bias.

### 2. Dedicated `wgpu 30.0.2` WGSL GPU Compute Engine (Windows AMD & NVIDIA + Automatic CPU Fallback)
- **`crates/terranova-climate/Cargo.toml`:** Added optional `gpu` feature (enabled by default) backed by `wgpu 30.0.2`, `pollster 1.0.3`, and `bytemuck 1.25.2` (zero extra network downloads).
- **`crates/terranova-climate/src/gpu/device.rs`:** Dedicated headless `OnceLock<Option<Arc<GpuComputeContext>>>` prioritizing discrete GPUs (AMD Vulkan/DX12, NVIDIA Vulkan/DX12, Apple Metal) over integrated graphics on a separate `Device` + `Queue` so heavy `L5–L7` simulations never stall or flicker the UI viewport.
- **`crates/terranova-climate/src/gpu/buffers.rs`:** 100% 16-byte-aligned `vec4` `bytemuck::Pod` structs (`StaticCellGpu`, `CellStencilGpu`, `AtmoStateGpu`, `SurfaceStateGpu`, `RadStateGpu`, `AuxScratchGpu`, `LapScratchGpu`, `TempForcingGpu`, `SolarSampleGpu`, `SimUniformsGpu`, `GlobalStatsGpu`) using `@workgroup_size(64)` for full AMD Wave64/Wave32 and NVIDIA Warp32 occupancy.
- **`crates/terranova-climate/src/gpu/shaders/` (`common.wgsl`, `phase_a.wgsl`, `phase_b.wgsl`, `phase_c.wgsl`, `phase_d.wgsl`, `reduce.wgsl`):** Full 1-to-1 WGSL port of all 5-layer GCM kernels (hydrostatic geopotential, covariant PGF + Coriolis + mountain flow-splitting, continuity + implicit upwind `θ` Thomas solve, monotone Wicker–Skamarock RK3 advection, PBL/moisture vertical mixing, 4th-order biharmonic hyperdiffusion, 2-pass shared-memory global mass/enthalpy reductions, 2-band elevation-scaled radiation, 55 m ocean mixed layer + sea ice, land snowpack/soil/Betts–Miller convection/stratiform condensation/3-layer clouds/dry adjustment, and 1.5-layer shallow-water ocean gyres + coastal/equatorial upwelling). Every pipeline strictly stays at `<= 8` storage buffers for universal GPU compatibility.
- **`crates/terranova-climate/src/gpu/solver.rs` & `mod.rs`:** Persistent VRAM ping-pong state buffers, dynamic-offset `SimUniformsGpu` ring buffer (`4096` slots), TDR-safe micro-batching (`< 150 ms` per submit), live `ClimateProgressTracker` + cancellation support, per-keyframe readback, and seamless CPU Rayon fallback.
- **UI & Config Integration (`terranova-climate/src/state.rs`, `lib.rs`, `atmosphere.rs`, `terranova-app/src/ui.rs`):** Added `ComputeBackend::{Auto, Gpu, Cpu}` selector and live hardware GPU status badge (`⚡ GPU Compute Ready: <adapter> (<backend>)`) in the **Climate & Weather** panel.

### 3. Verification & Benchmarks (`AMD Radeon RX 9070 XT`, Vulkan, Release Build)
- **45 / 45 workspace unit tests passing** (`terranova-core`: 15, `terranova-climate`: 16 + 1 ignored `L6` GPU benchmark verified explicitly, `terranova-format`: 7, `terranova-tectonics`: 6, `terranova-app`: 1), **0 warnings**.
- **Resolution Invariance & GPU Speedup (2 simulated years, Earth-like continents + 4.2 km Tibetan Plateau):**
  - **`L4` (`2,562` cells):** CPU `43.18 s` (`+15.0°C`, SST `+14.1°C`, `1,135 mm/yr`) vs **GPU `8.83 s` (`4.9×` speedup)** (`+14.6°C`, SST `+13.9°C`, `1,148 mm/yr`, Plateau `-2.1°C`) — **`0.4°C` CPU-vs-GPU parity**.
  - **`L5` (`10,242` cells):** CPU `487.00 s` (`8.1 min`, `+15.3°C`) vs **GPU `18.19 s` (`26.8×` speedup!)** (`+15.4°C`, SST `+14.3°C`, `1,220 mm/yr`, Plateau `-2.8°C`, Arctic ice `3.00 m`, Antarctic snow `3.14 m`).
  - **`L6` (`40,962` cells):** **GPU `84.43 s` (`1.4 min` vs `~65+ min` CPU, `~46×` speedup!)** (`+14.9°C`, SST `+13.7°C`, Plateau `-2.0°C`, Arctic ice `1.35 m`, Antarctic snow `3.06 m`) — **`0.8°C` spread across `L4–L6` (16× cell scaling)**.
- **Official Earth Preset (`L6` terrain, `L4→L6` GCM + Hydrology + SIA Cryosphere + Biomes on GPU):** Finished end-to-end in **`15.9 s`** with all 18 biomes populated (Amazon `Tropical Rainforest +23.9°C / 2,154 mm`, London `Temperate Broadleaf +12.7°C / 1,010 mm`, New York `Temperate Broadleaf +13.7°C / 1,408 mm`, Tibet Plateau `Glacier/Ice Sheet -6.0°C`, Siberia `Boreal/Taiga +0.3°C`, North Pole `Polar Sea Ice -10.4°C`, Vostok `Glacier/Ice Sheet -21.9°C / 677 m ice`).


### 4. `L7–L10` Resolution-Invariance Hardening & Low-VRAM 2-Bin GPU Mode (2026-12-25)
- **Ocean Shallow-Water CFL & TDR Micro-Flushing (`ocean.rs`, `gpu/solver.rs`):** Lifted the `n_sub = 160` clamp to `2400` so `L7–L9` shallow-water ocean spin-up bursts never violate CFL (`dt <= dt_max`), and added 32-substep TDR micro-flushes inside `gpu/solver.rs`.
- **Resolution-Invariant SIA Glaciers & Ice Shelves (`cryosphere.rs`):** Scaled SIA timestep count adaptively with `dx_m` (`24..=480` steps) so `L7–L10` ice sheets don't throttle under `max_d_cfl`, and scaled coastal `IceShelf` reach physically (`~55–110 km`, 1–3 ocean rings).
- **Downscale, `f_up`, Wetlands & Basin Scaling (`atmosphere.rs`, `biomes.rs`, `hydrology.rs`):** Raised `f_up_smooth_passes` cap to `24` (`L7–L8`), switched `prepare_downscale_geom` from point-sampling to area-averaged `resample_to_mesh` base elevations, gated `WetlandSwamp` floodplains on physical river discharge (`>= 2,200 m³/s` planet-scaled), and filtered basin counts by physical area (`>= 1,200 km²` planet-scaled).
- **2D GPU Dispatch, High-VRAM `L9` & Low-VRAM 2-Bin Compute Mode (`device.rs`, `state.rs`, `solver.rs`, `shaders/*.wgsl`, `ui.rs`):**
  - Raised storage-buffer limit cap to `2 GB` so `L4–L8` (and `L9` on 16 GB+ GPUs) keep all 24 seasonal solar bins resident in VRAM by default (`low_vram_mode = false`).
  - Added **Low-VRAM Compute Mode** (`ClimateSimConfig::low_vram_mode` checkbox in **Climate & Weather** tab, plus automatic fallback when full 25-bin solar exceeds the GPU's binding limit) streaming only the 2 active bracketing solar bins (`~12×` less solar VRAM: `84 MB` at `L9`).
  - Converted all WGSL compute kernels & reductions to 2D workgroup dispatch `(wg_x, wg_y, 1)` to lift the `65,535` 1D workgroup ceiling.
  - Verified **45 / 45 workspace tests passing** (including `< 0.05°C` High-VRAM vs Low-VRAM GPU parity) with **0 warnings**.


### 5. Pre-Milestone 6 Calibration, Biome Smoothing, Cloud De-Hexagonizing & Unified Time Bar (2026-12-25)
- **Earth Climate & Sahara Re-Calibration (`atmosphere.rs`, `ocean.rs`, `phase_c.wgsl`):** Raised `gh_base` to `2.27`, lowered low-zenith open-ocean albedo (`0.055 → 0.048`), and strengthened descending-branch Hadley subsidence drying (`vert_conv_mod` & stratiform `rh_crit` boost where `f_up_syn < 0`). Global Earth mean sits at `+14.4–15.8°C`, London warms to `+13.2°C` (`Temperate Broadleaf`), Rome warms to `+14.6°C` (`Csa`), and Sahara (`Tamanrasset`) dries cleanly back into **`Hot Desert (BWh, 224 mm/yr, AI 0.17)`**.
- **Köppen Tundra Fix & Elevation-Aware Biome Smoothing (`biomes.rs`, `state.rs`, `ui.rs`):** Fixed Tundra (`ET`) to require cold summers (`t_max < 9.5°C`) instead of `t_mean < -3°C` so cold-winter/warm-summer continental interiors properly become `Boreal / Taiga`. Added configurable **Biome Smoothing** (`0..=3` passes, default `1`, `classify_biomes_with_smoothing`) removing isolated 1-cell speckles while preserving oceans, mountains, glaciers, wetlands, and custom overrides.
- **Organic Cloud Nucleation & Wind-Elongated Anisotropic Renderer (`atmosphere.rs`, `phase_c.wgsl`, `solver.rs`, `render_2d.rs`):** Combined smooth Sundqvist sub-grid cloud onset + higher horizontal cloud diffusion (`0.18`) with a wind-aligned 5-tap anisotropic Gaussian envelope and emerging-cloud FBM warp boost in `sample_warped_advected_clouds`, eliminating hard 1-cell hexagonal pop-ups while keeping exact storm locations.
- **Unified Reworked Bottom Time Bar, Mixed-Interval Binary Search, Settling Buffer & Full-Year 15m Preset (`terranova-climate/src/state.rs`, `atmosphere.rs`, `terranova-app/src/state.rs`, `main.rs`, `render_2d.rs`, `render_3d.rs`, `ui.rs`):**
  - Replaced uniform frame-index lookup on non-periodic timelines with exact `O(log N)` binary search on real `sim_time_days` timestamps (`keyframe_blend_at_day` + `frame_phase_01`, unit tested in `mixed_interval_timeline_uses_exact_timestamp_binary_search`), fixing stuck playback when appending fine intervals onto coarse runs and preserving sub-daily spans on Continue.
  - Added `WorldState::effective_solar_year_day_frac()` and completely reworked `draw_bottom_bar` so custom planet year lengths, partial windows, extended multi-year runs, and mixed-interval timelines all scrub real simulated days with `◀ / ▶` frame stepping and 100% locked sun/ring/weather clocks.
  - Added configurable **Settling Buffer** (`spinup_years` / `spinup_days_override` honored on BOTH Full-Year and Partial-Span cold starts + optional `continue_settle_days` on resume) and **`Full Year — Every 15 Minutes`** (`WeatherTimeInterval::FullYear15Minutes`, `35,064` frames/yr on Earth).
- **Verification:** **46 / 46 workspace release tests passing** with **0 warnings** (`Official Earth Preset` completed in `13.32 s` on GPU).
- **Interval-Invariant Biharmonic Scaling, 2-Pass Cloud Diffusion & FBM Rain Cores (`atmosphere.rs`, `gpu/solver.rs`, `render_2d.rs`):** Scaled `biharm_step` strictly by `dt_phys_f / dt_phys_target_s` (eliminating the `15m` vs `3h` damping mismatch while preserving Held–Suarez baroclinic eddies & `NH_W = +3.66 m/s`, `SH_W = +3.76 m/s`), switched `diff_clouds` to 2-pass time-invariant diffusion (smoothing cumulus spots into swirling frontal bands across all intervals without damping winds), and modulated heavy equatorial rain cores with 3D FBM noise in `shade_satellite_clouds`. Verified **46 / 46 workspace release tests passing** (`0.2°C` CPU-vs-GPU parity, exact `-0.8°C` L4-vs-L5 plateau parity, Sahara & Outback both `Hot Desert (BWh)`).
- **Fine-Grid (`L5–L7+`) Biharmonic Fix, `earth.nullschool.net` Flowing Streamlines & Bottom-Bar Play Fix (`atmosphere.rs`, `render_2d.rs`, `ui.rs`):** Fixed `biharm_coeff` scaling so `L5–L7+` scale UP (`0.083 / 0.111 / 0.140`) instead of shrinking (`0.028`)—eliminating 2Δx wind checkerboarding while keeping `L4` (`0.062`) eddies intact. Upgraded `draw_flow_streamlines_2d` to dense (`~1,800` trails) sliding RK2 comet streamlines on a smoothed `128×64` spherical velocity field with jet-stream color spectrum. Fixed the `egui` bottom-bar slider `.fixed_decimals()` rounding bug that auto-paused playback back to `Paused (Flow Live)`. Verified **46 / 46 workspace tests passing**, Sahara `111 mm/yr (BWh)`, Siberia `Boreal/Taiga (Dfc)`, Congo `Tropical Rainforest (1,878 mm/yr)`.


---

## Gulf Stream Fix, Forced Jet Streams & Swirls, and Milestone 6 Complete (2026-12-25)

### 1. Gulf Stream Inversion & Rossby-Wave Spin-Up Fix (`gpu/solver.rs`, `atmosphere.rs`, `ocean.rs`, `phase_a.wgsl`)
- **GPU `n_rk` Parity Fix (`gpu/solver.rs`, `atmosphere.rs`):** Replaced the GPU's hardcoded `95 m/s` RK3 substep bound (`n_rk = 2` on `L4`, which double-damped baroclinic eddies and collapsed `NH_West` from `+2.49 m/s` down to `+0.19 m/s`) with matched CFL `n_rk` scaling (`52 m/s / 1.05·dx` → `n_rk = 1` on `L4–L8`).
- **Mid-Latitude Jet & Ocean Rossby Spin-Up (`atmosphere.rs`, `ocean.rs`, `phase_a.wgsl`):** Calibrated free-troposphere eddy drag (`L1–L3`), continental roughness (`cd_land = 3.6e-3 + 1.6e-3·elev_km`), and hybrid barotropic-baroclinic ocean reduced gravity (`g' = 0.45·g_ratio`, `c_wave ≈ 7.2 m/s`, cutting Atlantic/Pacific gyre Rossby spin-up from ~10 years down to ~10 months with `eta_diff = 0.012·dx²/dt`). Verified Gulf Stream (`35°N, -72°W`) flipped from southward `-0.12 m/s` to northward `+0.12 m/s`, alongside eastward `ACC` (`0.31 m/s`) and northward `Kuroshio`.

### 2. Forced Jet Streams & Standalone Swirl Vortices (`terranova-climate`, `terranova-tectonics`, `terranova-app`)
- **Data Model & Coupled/Decoupled Physics (`terranova-climate/src/{lib.rs, forcing.rs, atmosphere.rs, ocean.rs, gpu/}`):**
  - Added `ForcedJetStream` (geodesic waypoint corridors, open or closed planetary loops, smooth Gaussian cross-section) and `ForcedSwirlVortex` (Rankine/Holland calm eye + eyewall ring, `-CW/+CCW` spin, `-Out/+In` spiral angle, optional storm/dry vertical core).
  - Added 4 target bands (`SurfaceLower`, `UpperJet`, `FullColumn`, `OceanCurrent`), 2 blend modes (`AdditivePush` vs. `HardOverride` semi-implicit Coriolis-ignoring relaxation), and **`OceanForcingCoupling::{Coupled, Decoupled}`** so forced air jets/swirls can either drive ocean gyres or leave them untouched, and forced ocean currents/maelstroms can ignore surface wind stress & Ekman drift.
  - Packed directly into `StaticCellGpu` (`wind_lo`, `wind_hi`, `ocean_f`, `coast.w`) with zero extra GPU storage buffers (`<= 8` bindings preserved) and 1-to-1 CPU+GPU execution.
- **Interactive Map Tools & UI (`canvas.rs`, `state.rs`, `render_2d.rs`, `ui.rs`):**
  - Added `BrushKind::PlaceJetStream` (supporting both **Freehand Drag** auto-simplified via `simplify_spherical_polyline` and **Click Waypoints** committed with Enter / Finish button) and `BrushKind::PlaceSwirlVortex`.
  - Added glowing directional ribbon markers, animated CW/CCW eyewall spirals on the 2D map, Point Info coverage readouts, editable cards, and 1-click fantasy presets (*Equatorial Super-Jet*, *Eternal Hypercane*, *Great Red Spot*, *Ocean Maelstrom*).

### 3. Milestone 6 — `.awx` / `.awxm` Format, `AwxWeatherRuntime`, Vectors, Auxiliary PNGs & Planetary Almanac
- **Custom Weather Behavior Exchange Formats (`crates/terranova-format/src/awx.rs`, `docs/AWX_FORMAT.md`):**
  - Implemented **`.awx`** (`AWX1` universal 2:1 Equirectangular grid: `128×64` to `1024×512`) and **`.awxm`** (`AWXM` native lossless Geodesic Mesh) binary containers: UTF-8 JSON `AwxManifest` + gzip-compressed IEEE-754 `f16` 5-channel static maps + 17-channel seasonal/sub-daily keyframe cubes + Markov weather behavior parameters + forced-source replay recipes.
  - Implemented standalone, UI-independent **`AwxWeatherRuntime`** (`load`, `from_bytes`, `sample_climate`, `sample_live_weather`, `sample_forecast`, plus zero-disk `sample_live_from_annual` / `forecast_from_annual`) driving the new **Live Weather & 7-Day Forecast Preview** card in the **Point Info** tab.
- **Auxiliary Raster PNGs (`crates/terranova-format/src/export.rs`):** Added `export_biomes_png` (respecting Natural / High-Contrast palette), `export_rivers_and_lakes_png`, `export_rainfall_basins_png`, and `export_cryosphere_png`.
- **Vector & Almanac Exports (`crates/terranova-format/src/{vectors.rs, almanac.rs}`):** Added layered **`SVG`** and standard **`GeoJSON` (`FeatureCollection`)** exporters for Coastlines, Strahler-scaled Rivers, Watershed Divides, and Tectonic Plate Boundaries, plus **Planetary Almanac `JSON`** and **Weather Stations `CSV`** exporters wired into the **Import & Export** tab.
- **Verification:** **51 / 51 workspace release tests passing** (`terranova-core`: 15, `terranova-climate`: 18 + 1 ignored L6 benchmark, `terranova-format`: 11, `terranova-tectonics`: 6, `terranova-app`: 1) and `cargo build -p terranova-app --release` succeeded with **0 warnings**.

### 4. Interactive Live Weather (AWX) Map Overlay & `.awx` / `.awxm` Sandbox Tester
- **Zero-Allocation Global Live Sampler (`crates/terranova-format/src/awx.rs`, `lib.rs`):** Added `AwxLiveSampleFast`, `AwxWeatherRuntime::sample_live_fast`, and `AwxWeatherRuntime::sample_live_fast_from_annual`, mapping global UTC time + longitude into local solar hours so the diurnal heating wave sweeps continuously east-to-west while synoptic fronts and rain/snow/thunderstorm bursts travel across the globe.
- **Live Weather (AWX) Map Mode & Playable Clock (`crates/terranova-app/src/{state.rs, main.rs, render_2d.rs, ui.rs}`):**
  - Added `MapOverlay::LiveWeatherAwx` (`Live Weather (AWX Radar / Fronts)`) with 4 sub-modes (`Composite Radar`, `Live Temp (Diurnal)`, `Precip / Storm Radar`, `Wind & Gusts`), parallel `256×128` 60 FPS shading + crisp per-pixel zoomed tiles, Doppler radar legends, flowing wind streamlines, and synchronized top-bar / bottom-bar `▶ Live / ⏸ Live` clock + live hover readout.
  - Works seamlessly on **either** a loaded `.awx` / `.awxm` archive OR the active in-memory climate simulation.
- **`.awx` / `.awxm` Sandbox Tester, Station Board & 24h Sparkline (`crates/terranova-app/src/ui.rs`):**
  - Added **Live Weather Sandbox & `.awx` / `.awxm` Tester** inside the **Import / Export** tab: load/unload any `.awx` or `.awxm` archive, inspect its manifest metadata/grid/channels, control Day/UTC Hour/Playback Speed/Seed/Radar Mode, and browse a clickable **All-Stations Live Weather Board** that jumps directly to **Point Info**.
  - Upgraded **Point Info → Live Weather & 7-Day Forecast** with an interactive **24-Hour Diurnal Temperature & Rain Sparkline**, local solar time readout, and direct `👁 Live Radar` / `Sandbox` jump buttons.
- **Verification:** `terranova-format` (11/11) and `terranova-app` (1/1) release tests passed with **0 warnings** (`terranova-app.exe` link overwrite returned `Access is denied` because an existing `terranova-app.exe` instance is currently open).

### 5. Option C: 5-Layer GCM Cyclogenesis Upgrade & Dynamic Merging Storm / Cyclone Engine
- **5-Layer CPU + GPU GCM Cyclogenesis Upgrade (`terranova-climate/src/{atmosphere.rs, ocean.rs, gpu/shaders/{phase_a.wgsl, phase_b.wgsl, phase_c.wgsl}}`):**
  - Added **WISHE** storm-wind sea-spray evaporation over warm open oceans (`wspd > 12 m/s`, `SST > T_freeze + 23°C`, lifting `lh` ceiling from `200 → 420 W/m²` strictly inside active warm-ocean storm cores so calm global climate stays unchanged).
  - Reduced 2nd-order `ln_ps` Laplacian damping (`ps_lap1_coeff`) under active synoptic storms while retaining 4th-order biharmonic damping to preserve deep low-pressure cyclone cores.
  - Raised dynamical updraft ceiling (`f_up`: `±7.5e-6 → ±1.1e-5`, total `±2.0e-5`), lifted surface storm wind cap (`42 → 56 m/s`) and convective/total rain ceilings (`90/120 → 180/240 mm/day`), and accelerated Betts–Miller convective relaxation (`8h → 4.5h`) strictly via resolution-invariant smoothed `f_up_syn`.
  - Added 1-click **Storm Presets** (`Calm`, `Earth`, `Stormy`, `Superstorms`) in the **Climate & Weather** tab.
- **Deterministic Lagrangian Storm Lifecycle & Fujiwhara Merger Engine (`terranova-format/src/{storms.rs, awx.rs, lib.rs}`):**
  - Built `StormSimCache` + `AwxStormSnapshot` simulating `TropicalCyclone` (warm-ocean WISHE hurricanes with calm clear eyes, eyewalls & logarithmic spiral rainbands), `ExtratropicalCyclone` (mid-latitude comma-head + trailing cold-front squall line + dry slot), and `ConvectiveCluster` (mesoscale storm complexes).
  - **Fujiwhara Orbiting & Physical Fusion:** Nearby storms within `2.15 × (R_A + R_B)` visibly orbit cyclonically and pull inward; within `0.80 × (R_A + R_B)` they **fuse into a larger, deeper superstorm** (`merge_count += 1`), and merging `ConvectiveCluster`s over warm seas or mid-latitude jets organically self-organize into brand-new Tropical or Extratropical Cyclones.
  - Added `storm_activity` to `AwxMarkovParams` (saved in `.awx`/`.awxm` manifests) and `active_storm` warning banners to `AwxLiveWeather`.
- **Live Storm Tracker Overlays & UI (`terranova-app/src/{state.rs, render_2d.rs, ui.rs}`):**
  - Wired cached 60 FPS `live_storm_snapshot` into `MapOverlay::LiveWeatherAwx` map shading, zoomed detail tiles, Point Info active storm alerts, and bottom-bar hover readouts.
  - Added `draw_live_storms_2d` rendering storm track tails, rotating 2-arm tropical cyclone spirals, frontal `L` low centers, and golden `×N` merger halos (toggleable via `Storms` checkbox), plus a clickable **Active Cyclones & Merging Storms Tracker** in **Import / Export → Live Weather Sandbox**.
- **Verification:** **52 / 52 workspace release tests passing** (`terranova-core`: 15, `terranova-climate`: 18 + 1 ignored L6 benchmark, `terranova-format`: 12 including `storms_spawn_intensify_and_fujiwhara_merge_over_warm_ocean` and `official_earth_preset`, `terranova-tectonics`: 6, `terranova-app`: 1) with **0 warnings**.

---

## Release `v1.0.0` (2026-12-25)
- Bumped workspace version across all 5 crates (`terranova-core`, `terranova-tectonics`, `terranova-climate`, `terranova-format`, `terranova-app`) to **`1.0.0`**.
- Completed full feature documentation & step-by-step usage tutorial in `README.md` and expanded `docs/AWX_FORMAT.md` into a full developer specification & cross-language implementation guide (Rust `AwxWeatherRuntime` + `StormSimCache`, Python reference reader, Unity/Godot/Unreal GPU texture-packing guide, and merging-storm mechanics).
- Built standalone `v1.0.0` Windows `x86_64` release binary (`terranova-app.exe`), packaged portable release archive, tagged `v1.0.0`, and published GitHub Release `v1.0.0`.

---

## Post-v1.0.0 Audit — Batch 1 Critical Fixes (2026-12-25)
- **C1 — Eliminated All `clamp(min > max)` Panics:**
  - `terranova-core/src/planet.rs`: Sanitized non-finite altitude bounds, clamped `sea_level_m` strictly inside `[min_bathymetry_m + 100, max_elevation_m - 100]`, and guarded `min_dry_land_m` lower bound (`dry_min.min(sea_level_m)`). Added regression test `clamp_valid_never_panics_on_inverted_altitude_bounds_or_nan`.
  - `terranova-app/src/creator_screens.rs`: Guarded `draw_altitude_bounds_editor` slider ranges so `min_bathymetry_m < sea_level_m < max_elevation_m` and `dry_min_lim <= sea_level_m`.
  - `terranova-climate/src/inverse.rs`, `terranova-climate/src/ocean.rs`, `phase_c.wgsl`, `terranova-tectonics/src/{simulation.rs, relief.rs}`: Guarded all dynamic forcing-radius, custom-liquid temperature, hotspot arc, and elevation clamps on small (`500 km`) planets, Level-1 meshes, and extreme `sea_level_m` / liquid bounds.
- **C2 — Fixed 12-Hour Solar Noon/Midnight Inversion & Backwards Local Clock:**
  - `terranova-core/src/orbit.rs`: Added `+ PI` before `.rem_euclid(TAU)` in `subsolar_base` so `day_frac = 0.5` (`12:00 UTC`) places solar noon at `lon = 0°` and aligns Live Weather diurnal heating with the Day/Night solar terminator.
  - `terranova-core/src/insolation.rs`: Fixed `compute_day_solar_summary` local clock formula (`(local_frac + dir_sign * (lon_offset - primary_phase_frac)).rem_euclid(1.0)`) so `hourly_conditions` reports Daylight at 12:00 / Night at 00:00 and advances forward in time on prograde worlds. Verified in `earth_equinox_and_solstice_daylight_hours_match_astronomy`.
- **C3 — Normalized Planetary-Year vs. Earth-Year Units in Biomes, Hydrology & Backward Solver:**
  - `terranova-climate/src/{biomes.rs, hydrology.rs, inverse.rs}`: Normalized precipitation, Budyko–Turc AET, lake evaporation (`EARTH_SEC_PER_YEAR = 365.25 × 86400 s`), and backward `BiomeEnvelope` comparisons to a consistent 365.25-day Earth-year basis (preventing `15 d` tidally locked worlds from turning into desert planet-wide or `675–1200 d` worlds from skewing aridity/runoff), bumped quarter sampling minimum from `1` to `4` keyframes, and refreshed `min/max_air_temp_c` & global means after Stage-4 assimilation.
- **C4 — Fixed Divergent Plate ID Swapping & Continent Shrinking:**
  - `terranova-tectonics/src/simulation.rs`: Replaced raw backward plate-ID copying with hybrid forward buoyancy-precedence collision resolution (continental overrides oceanic, younger/thicker wins ties) + same-plate barycentric gathering; unclaimed divergent gaps retain local plate ID and spawn fresh seafloor (`age = 0`, `7.5 km`). Unified `!preserve_coast && drift_factor > 0.02`.
- **C5 — Hardened Archives, `.tnwxs` Windows File-Lock & Cancellation, `.awx` Parsing & `.terranova` Load:**
  - `terranova-climate/src/{state.rs, stream.rs, atmosphere.rs}`: Added `ClimateKeyframe::empty_placeholder`, `StreamedClimateReader::release_file_handle()` (lazy `Option<File>` reopen so Windows in-place `.tnwxs` append succeeds without sharing violation or RAM fallthrough), early return on cancelled streamed runs, strict monotonic timestamp guard in `push_frame`, empty-archive guard in `finish`/`get_frame`, dry surface mode in streamed downscale, and finite `min/max_air_temp_c` sanitization in `finalize_annual_climate`.
  - `terranova-format/src/{awx.rs, gif_export.rs}`: Added full `AWX1`/`AWXM` header, grid dimension, `cell_count`, timestamp, `flags` bit 1, and checked overflow validation in `AwxWeatherRuntime::from_bytes`, plus zero-frame guard in `export_weather_gif`.
  - `terranova-core/src/project.rs`: Added `format_version`, `mesh_level`, and per-cell terrain array validation, `ensure_relief_mask_len()` upgrade, and `planet.clamp_valid()` on primary & secondary worlds in `TerranovaProject::load_from_file`.
- **Verification:** **53 / 53 workspace release tests passing** with **0 warnings**.

---

## Post-v1.0.0 Audit — Batch 2 High-Priority Physics, Export & Simulation Fixes (2026-12-26)
- **Step 1 — Storm Physics, Spiral Chirality & AWX Sampling (H18, H19, H20, H21, M13, M14, M15, M16):**
  - `terranova-format/src/storms.rs`: Fixed inverted Fujiwhara binary orbit tangential sign so Northern Hemisphere pairs orbit cyclonically (CCW) and SH pairs clockwise; fixed backwards tropical cyclone spiral rainbands & counter-rotating primary bands (`+ st.spin_sign * k * log_r - st.spiral_phase`), oriented extratropical comma/front/warm-sector shields to `(heading_rad, spin_sign)` for both prograde and retrograde worlds, and rotated cluster bands consistently (`3.0 * theta - st.spiral_phase`). Fixed `evaluate_storms_at_point` outward tangent vector (`unit * cos_d - st.unit`) to prevent near-zero-vector cancellation near storm eyes; unified `r_km = env.radius_km.max(250.0)`; added full `StormPlanetEnv` fingerprint, `StormSimCache::invalidate()`, non-finite `sim_day` clamping, and automatic decay of corrupted `NaN` storm entries.
  - `terranova-format/src/awx.rs`: Fixed equirectangular bilinear `fy` North-Pole discontinuity (`(v * h - 0.5).clamp(0.0, (h - 1) as f64)`) and exact `nearest` corner selection; fixed periodic `resolve_time_blend` wraparound when `keyframe_year_fracs[0] > 0.0`; added `retrograde` longitude sign and `tidally_locked` diurnal-swing suppression in `sample_live_fast_*` / `synthesize_live_*`.
  - `terranova-app/src/{render_2d.rs, state.rs, ui.rs}`: Matched 2D storm spiral glyph chirality to radar rainbands, added `WorldState::reset_live_storm_cache()` invoked on climate install and `.awx`/`.awxm` Load & Unload, and respected `retrograde` rotation in local solar hour display.
- **Step 2 — Almanac, CSV, Vectors, GIF & Heightmap Exports (H22, H23, H24, M17, M18, M19):**
  - `terranova-format/src/almanac.rs`: Scaled `ring_shadow_days` by `year_length_earth_days / solar.days.len()` and integrated exact 1/12-year monthly `m01..m12_precip_mm` directly from `AnnualClimate` so `sum(m01..m12) == annual_precip_mm` across all keyframe counts.
  - `terranova-format/src/vectors.rs`: Upgraded `split_lon_lat_runs` to clip & interpolate cleanly across `±180°` when `|Δlon| > 180°` (removing antimeridian gaps & polar seam breaks) and split `extract_river_chains` at Strahler order changes with `max_hops = n.max(2048)`.
  - `terranova-format/src/{gif_export.rs, export.rs}`: Clamped Globe3D `pitch_r` to `-1.45..=1.45` in `export_sunset_gif`, derived true `(solar_yf, solar_df)` from `climate.day_at_phase(yf)` for non-periodic runs in `export_weather_gif`, and switched `export_heightmap` to explicit `save_with_format(path, ImageFormat::Png / Tiff)`.
- **Step 3 — GCM Frame 0, Checkpoint Pressure/Ocean & Cryogenic Thermal Floors (H9, H10, H14, M4):**
  - `terranova-climate/src/{atmosphere.rs, gpu/solver.rs}`: Properly initialized `air_temp_2m_c`, `humidity_arr`, and `snow_frac_arr` on both checkpoint resume and cold start (matched 1-to-1 into GPU `init_atmo`), and evaluated `sw_toa_cur` / `diurnal_host` when `n_phys == 0` so Frame 0 never records zeroed insolation or stale 0 °C diagnostics. Stored unclamped positive `ps_msl_hpa` (`>= 1e-3`) in `WeatherCheckpoint` and relaxed resume ratio clamps (`.clamp(-0.14, 0.14)`) and emitted pressure floor (`0.1..=3200.0 hPa`) so Mars-like (`0.006 bar`) and dense CO₂ (`26.5 bar`) worlds resume without adiabatic pressure shocks. Saved prognostic shallow-water `ocean_vel` (`sf.s1.zw` on GPU) instead of Ekman-composed `surface_ocean_vel` so repeated continuations no longer inflate ocean gyres.
  - `terranova-climate/src/{atmosphere.rs, ocean.rs, gpu/shaders/phase_c.wgsl}`: Replaced hardcoded `155..=320 K` stratospheric clamp with planet-adaptive bounds (`(t_ref0_k * 0.54).clamp(45.0, 155.0) ..= (t_ref0_k * 1.10).clamp(320.0, 560.0)`, exact 155–320 K parity on Earth, passed via `ocean1.yz` to WGSL) and lowered open-ocean `lw_down` floor from `20.0` to `0.1 W/m²` for cryogenic Titan-like worlds.
- **Step 4 — SIA Cryosphere & Priority-Flood Hydrology (H15, H16, H17, M6):**
  - `terranova-climate/src/cryosphere.rs`: Recorded `ablation_base[i]` per cell and capped ice-thickness elevation-lapse `melt_saved` at `ablation_base[i]` so cooling can never invent phantom snowfall mass exceeding actual ablation.
  - `terranova-climate/src/hydrology.rs`: Upgraded Priority-Flood `HeapCell` and `filled_elev` to `f64` with fixed tiny `1e-6 m` per-hop epsilon (eliminating `f32` ULP loss above `2,048 m` and cumulative L8–L10 phantom lakes); replaced endorheic depression rerouting with a local Priority-Flood inward from `min_pit` restricted to each connected depression (guaranteeing strictly adjacent, cycle-free downhill trees); prevented `carve_river_valleys` from ever raising low coastal mouths above their original elevation.
- **Verification:** **53 / 53 workspace release tests passing** (including CPU/GPU L4 parity, Official Earth Preset, SIA Cryosphere, Priority-Flood Hydrology, Storm Fujiwhara Mergers, AWX/AWXM, Almanac, Vectors, and GIF exports) with **0 warnings**.

---

## Post-v1.0.0 Audit — Batch 3 Climate, Orbital, Tectonics & Studio UX Fixes (2026-12-26)
- **Step 1 — Climate Splits, Wind Forcing & GPU/CPU CFL Stability (`terranova-climate` — H12, H13, M1, M2, M5, M8):**
  - `terranova-climate/src/state.rs`: Anchored `split_completed_year` promoted periodic timelines to `[0.0..yr]` matching sorted `year_frac`, extracted only post-cutoff frames into disk-streamed overflow (eliminating Year-1 bleed), and upgraded `keyframe_blend` & `frame_phase_01` to exact `O(log N)` binary search on `year_frac` for periodic runs so mixed-interval periodic timelines scrub at true physical time.
  - `terranova-climate/src/forcing.rs`: Fixed inverted swirl sign in `precompute_vertical_forcing` (`p.cross(center)`, matching `ForcedSwirlVortex`) and normalized `HardOverride` forcing only when `ov_w > 1.0` (preserving calm vortex eyes, Gaussian jet edges, and overlapping `AdditivePush`).
  - `terranova-climate/src/{atmosphere.rs, gpu/solver.rs}`: Raised GPU RK3 jet reference (`52 -> 90 m/s`) so strong/forced jets always stay within RK3's CFL stability circle, raised gravity-wave `n_gw` cap (`24 -> 64`) for hot/low-molar-mass (`H₂/He`) atmospheres, and filtered coastal ocean SST downscaling strictly to coarse ocean vertices so land skin temperatures never leak into coastal ocean SST.
- **Step 2 — Orbital Mechanics, Rings, Core Terrain & Chemistry (`terranova-core` — H18, H19, H20, H21, M9, M10, M11, M12, M13, L4):**
  - `terranova-core/src/orbit.rs`: Fixed `InertialLocked` planetary rings so tilting by `-axial_tilt_rad` happens before annual orbital precession (even at `0°` inclination); rewrote `CompanionOccluder::position_planet_radii` in an orthonormal tilted orbital plane rotated by `-spin_angle` (preserving circular `90°` polar orbits and orbital-period lunar declination); upgraded `eclipse_transmittance` to exact fractional solar disk occultation (`(r_comp / r_sun)²`) so tiny moons cast realistic annular transits instead of `98%` blackouts.
  - `terranova-core/src/system.rs`: Fixed `BinaryStars` preset (`Helios Prime` orbits shared barycenter) and projected close circumbinary stars into realistic sky angular separations (restoring day/night cycles instead of placing twin suns 180° apart); applied `solve_true_anomaly` & Rodrigues in-plane Trojan rotations in `body_position_au`, lowered `kepler_period_days` mass floor to `1e-12 M☉`, inherited Trojan `star_dist_au`, guarded `ring_outer >= ring_inner + 500`, and added `#[serde(default)]` on `SystemBody::distance_unit`.
  - `terranova-core/src/{terrain.rs, chemistry.rs, insolation.rs, planet.rs, project.rs}`: Stopped `resample_to_mesh` from turning coastal underwater slopes into blocky land staircases (requiring all 3 coarse vertices to be land to keep below-sea-level dry depressions); calibrated CO₂ vaporization enthalpy (`380 kJ/kg`), triple-point-anchored freezing point, and smooth `1000 °C` boiling cap; clamped exact-pole `tan()` in `compute_day_solar_summary` and enabled companion eclipses on tidally locked worlds; preserved valid Mars-like thin atmospheres (`>= 1e-4 bar`) in `set_weather_mode`; made `TerranovaProject::save_to_file` atomic via sibling `.tmp` rename.
- **Step 3 — Plate Tectonics, Backward Relief, Erosion & Dry Worlds (`terranova-tectonics` — H22, H23, H24, H25, H26, M14, M15, M16):**
  - `terranova-tectonics/src/plates.rs`: Fixed inverted `east` vector (`p.cross(ref_up)`) in `TectonicPlate::{set_drift_azimuth_deg, drift_azimuth_deg}` (`90° East` now genuinely drifts East); allowed `partition_plates_on_prebased_terrain` to partition dry/all-land planets cleanly without colliding seeds into ghost plates; converted bucketed BFS to true Dial's shortest-path (mark-on-pop) so mountain ridges & deep trenches capture plate boundaries.
  - `terranova-tectonics/src/relief.rs`: Accumulated backward Euler pole torques directly (`p_i.cross(cross_dir) * d`), eliminating 90° vanishing & >90° inversion.
  - `terranova-tectonics/src/simulation.rs`: Preserved oceanic mantle-hotspot volcanic island crust thickness (up to `68 km`) across subsequent steps, paired `OceanOceanSubduction` trenches & volcanic island arcs asymmetrically by slab age, and matched `el_scale` in `init_on_prebased_terrain` Airy inversion.
  - `terranova-tectonics/src/{erosion.rs, coastline.rs, canvas.rs, landmass.rs, generator.rs}`: Capped multi-inflow sediment deposition to prevent valley inversion, removed `0.1` floor on `dt_ma = 0` erosion, guarded dry/airless planets from coastline/ocean flooding across `erosion.rs`, `coastline.rs`, and `canvas.rs`, fixed `PaintBathymetry` & `generate_from_scratch` `sea_level_m` double-counting, and expanded `apply_shoreline_to_landmass` offshore tagging for `CoralReef`.
- **Step 4 — Studio App Races, 3D Globe, 2D Viewport & UI (`terranova-app` — H27, H28, H29, H30, H31, H32, H33, M21, M22, M23, M24, L7, L8, L10):**
  - `terranova-app/src/{state.rs, render_2d.rs, pixel_canvas.rs}`: Added `world_epoch` + `expected_cells` guard and cancellation on `PendingClimateJob` so background climate jobs can never overwrite a newly created/loaded/switched world; replaced zero-based revision counters with global monotonic `next_global_tex_rev()` (`AtomicU64`) across 2D, 3D Globe, and Creator Map Editor; preserved climate configs, stations, and climate datasets across `start_switch_mesh_level`; cleared stale derived M5 layers on fresh full-year climate installs and fixed `selected_station_id` initialization.
  - `terranova-app/src/{render_2d.rs, render_3d.rs}`: Stopped `InspectPoint` / `SelectLandmass` clicks from running `segment_landmasses()` and wiping custom landmass names; enabled freehand Forced Jet Stream dragging directly on the 3D Globe; terminated strokes reliably even when `Shift` is held on mouse release; suppressed `crossed_coast` darkening on dry worlds.
  - `terranova-app/src/{ui.rs, main.rs, system_ui.rs, creator_screens.rs, wizard.rs}`: Re-classified `land_mask` when Workbench Sea Level or Lowest Dry Land sliders change; added `reload_star_system_active_body` so Workbench Star System preset switching works even when `active_body_id` matches and clears stale `secondary_worlds` / `live_awx_runtime`; switched Orrery rendering to 2-pass (Stars/Planets then Moons), prevented `+ Moon` from parenting to a Star, and cleaned up orphaned parents/co-orbitals on body deletion; wired `effective_solar_year_day_frac()` into Point Info, made `orbit_playing` / `weather_playing` / `live_awx_playing` mutually exclusive, enabled single-click bottom-bar sliders, guarded `Ctrl+Z`/`Ctrl+Y` with `!egui_wants_keyboard_input()`, removed `cloud_drift_phase % TAU` snap, and synced Wizard Card 3 ring edits back to the active Star System body.
- **Verification:** **53 / 53 workspace release tests passing** with **0 warnings**.

---

## Release `v1.0.1` (2026-12-26)
- Bumped workspace version across all 5 crates (`terranova-core`, `terranova-tectonics`, `terranova-climate`, `terranova-format`, `terranova-app`) to **`1.0.1`**.
- Ships all Post-v1.0.0 Audit fixes (Batches 1–3: all Critical C1–C5, all High H1–H33, and major Medium/Low stability, physics, GPU, export, and Studio UX fixes).
- Built standalone `v1.0.1` Windows `x86_64` release binary (`terranova-app.exe`), packaged portable release archive (`Astride-Terranova-v1.0.1-windows-x86_64.zip`), tagged `v1.0.1`, and published GitHub Release `v1.0.1`.

---

## Canonical Astride System Preset (2026-12-26)
- **`terranova-core/src/system.rs`:** Upgraded `StarSystemPreset::AstrideBinary` to the full canonical **10-body Astride System** matched 1:1 to `E:\Astride\src\data.rs` and `stellar_map.rs`:
  - **Astride** (`8,000 K`, `1.20 M☉`, `2.56 L☉` -> exact `1,361 W/m²` at `1.60 AU`), **Esaron** (`0.56 AU`, `139.7 d`, airless, simulable), **Xinan** (`0.92 AU`, `294 d`, `70 bar` Arsenic gas giant) + moons **Estris** (`72,431 km`, `12 d`, airless, simulable) & **Eros** (`182,211 km`, `72 d`, airless, simulable), **Decillon** (`1.60 AU`, `675 d`, `30,614 km` diam, `12.56 m/s²`, `1.3 bar`, `32 h` day, `16,000 m` max elev, **Resia** 3-band rings `2,500–47,500 km`, binary barycenter `172,064 km` / `31 d`) & **Leiner** (`14,030 km` diam, `8.73 m/s²`, `1.1 bar`, `25 h` day, `9,200 m` max elev, binary barycenter `1,362,675 km` / `31 d`) + moon **Stella** (`421,354 km`, `36 d`, tidally locked, airless, simulable), **Censer** (`3.10 AU`, `1,820 d`, `124 bar` H₂ gas giant), and **Solice** (`6.30 AU`, `5,272 d`, `46 bar` As/H₂ gas giant, `9 h` spin).
  - Updated `astride_binary_system_maintains_decillon_leiner_barycenter_and_eclipses` to assert all 10 canonical bodies, 6 simulable worlds, exact `1,534,739 km` Decillon–Leiner separation, Resia rings, and canonical Stella parameters.
- **`terranova-app/src/{state.rs, wizard.rs, system_ui.rs}`:** Added `NewProjectDraft::astride_system()` and a one-click **`🪐 Astride System Preset (Decillon, Leiner & Resia Rings)`** button right on the Start Screen (pre-configured with Decillon's altitude bounds, Resia rings, and the full 10-body system so you can immediately import `decillon.png`/`leiner.png`, paint, or generate from scratch).
- **Relief Mask Land/Ocean No-Spill Lock (`terranova-tectonics/src/{canvas.rs, lib.rs}`, `terranova-app/src/{pixel_canvas.rs, ui.rs, creator_screens.rs}`):** Added `ReliefPaintDomain` (`Auto`, `Land`, `Ocean`, `Both` — defaulting to `Auto` so land relief masks only paint on land and ocean relief masks only paint on ocean, with explicit `Land` / `Ocean` / `Both` overrides for targeted erasing or free painting) across both the geodesic brush and 2D Pixel Map Editor.
- **Climate & Weather Inspector Clipping Fix (`terranova-app/src/ui.rs`):** Constrained `draw_right_inspector`'s vertical `ScrollArea` to `max_width(scroll_w)` with `ui.set_max_width(scroll_w - 12.0)` and sized all forcing-card `TextEdit`s (`Jet Stream`, `Swirl`, `Vertical Zone`, `Temperature Source`) and `ComboBox`es strictly within `card_inner_w` (with wrapped narrow rows) so wide cards no longer push `Panel::right` leftward and clip the tab bar, checkboxes, or trailing `×` delete buttons.
- **Verification:** **53 / 53 workspace release tests passing** with **0 warnings**.


## Creator & Editor QoL Pack (Presets, Draft Saving, 1 km Polar-Safe Brush & Unsaved Exit Guard)

- **Clean Start Screen & Presets in Creator Card 4:** Removed the `Official Earth Preset` and `Astride System Preset` buttons from the Start Screen (`wizard.rs`) and moved `Astride System (Decillon / Leiner)` alongside `Official Earth (Real Terrain)` directly inside **Card 4: Initial Map Source** (`state.rs`, `wizard.rs`).
- **Save / Load Draft in Creator Map Editors:** Added **`💾 Save Draft`** and **`📂 Load Draft`** directly to both Creator Map Editors (`creator_screens.rs`, `pixel_canvas.rs`):
  - Geodesic Creator Editor saves/loads standard `.terranova` drafts.
  - 2D Pixel Creator Editor saves/loads atomic gzipped `.tnpx` (`TNPX1\0`) drafts preserving height/mask, relief mask, shoreline mask, bathymetry mask, and dimensions.
- **1 km Minimum Brush & Undistorted 2D Polar-Safe Painting:** Lowered minimum brush radius to **`1.0 km`** across all brush sliders (`ui.rs`, `creator_screens.rs`, `pixel_canvas.rs`, `canvas.rs`) and added `BrushSettings.planar_2d_brush` (`No Polar Stretch`, enabled by default) so circular/custom brush stamps and outlines evaluate cleanly in undistorted 2:1 Equirectangular space without polar horizontal stretching.
- **Unsaved Progress Close Guard:** Tracked unsaved edits across Workbench, Geodesic Creator Editor, and 2D Pixel Creator Editor (`state.rs`, `pixel_canvas.rs`, `ui.rs`). Intercepted OS window close (`ViewportCommand::CancelClose` in `main.rs`) to present a centered **`⚠ Unsaved Progress`** modal with **`💾 Save & Exit`**, **`Discard & Exit`**, and **`Cancel`**.
- **Verification:** **53 / 53 workspace release tests passing** with **0 warnings**.


## 2D Map Import Undistortion (Source Projections & Latitude Span Clamp)

- **Source Map Projection Un-warping (`SourceProjection` in `terranova-format/src/import.rs`):** Added 7 selectable source projections so non-equirectangular 2D imports are automatically reprojected onto the 3D sphere and 2:1 internal map without distortion:
  - `Equirectangular (Plate Carrée)` (default)
  - `Mercator (Un-bloat Poles)` (auto-clipped to `±85.05°` or Latitude Span)
  - `Mollweide (Equal-Area Oval)`
  - `Sinusoidal (Equal-Area)`
  - `Equal-Area Cylindrical (Gall-Peters)`
  - `Robinson (Atlas)` (official 19-point table with Catmull-Rom cubic interpolation)
  - `Winkel Tripel`
- **Latitude Span / Polar Margin Clamp (`lat_span_deg: 30°..=90°`):** Added a `Latitude Span (±)` slider (default `90°`, with one-click `Reset 90°`) that maps the imported image vertically to `±lat_span_deg` and pads polar caps beyond it with ocean — preventing polar pinching on hand-drawn or latitude-clipped maps.
- **Unified Pipeline:** Wired `map_globe_uv_to_source` across the live 2:1 Creator Visualizer Preview, Geodesic Mesh Importer, and 2D Pixel Map Editor (`pixel_canvas.rs`), with controls exposed in both Creator Card 4 and the Workbench Import/Export tab (`ui.rs`).
- **Verification:** `terranova-format` (13/13, including `source_projections_and_latitude_span_undistort_correctly`) and `terranova-app` (1/1) release tests passing with **0 warnings**.


## Release v1.0.2 — Close-Guard Reliability & Packaging

- **Unsaved Progress Close Guard Fix:** Moved `ViewportCommand::CancelClose` interception into `eframe::App::logic(...)` so both normal window closes and minimized/occluded taskbar closes are intercepted reliably; broadened `has_unsaved_progress()` to cover newly created unsaved worlds, all `PixelMapCanvas` mutations (`mark_dirty()`), and active Creator / Stellar Creator sessions.
- **Version Bump:** Bumped workspace version to `1.0.2` (`Cargo.toml`, `README.md`).


## Weather Stations Hub Tab (`InspectorTab::WeatherStations`)

- **Dedicated Right-Inspector Tab (`state.rs`, `ui.rs`):** Added **`Weather Stations`** alongside `Climate & Weather` and `Insolation & Sun` as a single unified hub for all weather stations.
- **Station List & Customization:** Lists all weather stations with color swatches, coordinates, quick `📍 Pin on Map` / `+ Add Station` / delete controls, and editable **Name**, **Pin Color** (full sRGB color picker + 7 quick preset swatches), and **Lat / Lon** coordinates.
- **Unified Telemetry & Charts for Selected Station:** Consolidates Terrain/Elevation/Biome/Hydrology/Cryosphere summary, live current-date weather telemetry, Köppen-Geiger classification, **Annual Climograph**, **Annual Surface Wind Rose**, and interactive click-to-scrub **Annual Sunrise/Sunset/Twilight/Ring-Eclipse** & **Annual Daily-Mean Insolation** charts in one view.
- **Map Pin Click Integration:** Clicking or placing a station on the 2D/3D map now updates both solar & climograph caches and switches directly to the `Weather Stations` tab (when not already on `Climate & Weather` or `Insolation & Sun`).
- **Verification:** `cargo test -p terranova-app --release` passing with **0 warnings**.


## Non-Blocking Background Import / Export / Save Loading Bar

- **Async I/O Job Queue (`PendingIoJob` & `IoJobResult` in `state.rs`):** Added a background worker thread runner (`AppModel::start_io_job` / `poll_pending_io_job`) with elapsed timer so file saves, exports, and imports never freeze the UI thread.
- **Animated Loading Bar Overlay (`main.rs`):** Upgraded the foreground progress overlay to render a live animated `egui::ProgressBar`, spinner, operation label, and elapsed seconds readout (`Working... (X.Xs)`).
- **Offloaded All Heavy File Operations (`ui.rs`, `creator_screens.rs`, `pixel_canvas.rs`, `state.rs`):**
  - **Saves:** Workbench `.terranova` Save Project (including weather archive compression), Weather `.tnwx` Archive Save, Geodesic Creator `.terranova` Draft Save, and 2D Pixel Creator `.tnpx` Draft Save.
  - **Imports / Loads:** Workbench Map Import (`import_map_to_terrain`), Weather Archive/Stream Load (`.tnwx` / `.tnwxs`), Geodesic Creator Draft Load, and 2D Pixel Creator `.tnpx` Draft Load.
  - **Exports:** Heightmap (PNG/TIFF/R16), Shaded/Landmask/Normal/Shoreline/Biomes/Rivers & Lakes/Rainfall Basins/Cryosphere PNGs, `.awx` & `.awxm` Weather Exchanges, Weather/Sunset/Tectonic Drift Animated GIFs, SVG/GeoJSON Vectors, Planetary Almanac JSON, and Weather Stations CSV.
- **Verification:** `cargo test -p terranova-app --release` passing with **0 warnings**.


## Geological Relief Synthesizer v2, Analytical Fluvial Carving & Terrain Performance Overhaul (Proposals A + B + C)

- **Geological Relief Synthesizer v2 (`terranova-tectonics/src/relief.rs`):**
  - Replaced flat slab + isotropic noise synthesis on Two-Tone & Relief Masks with true geological structure inspired by World Orogen V1/V2 (`planet_heightmap_generation`):
    - **Painted Belt Spine & Across-Strike Extraction:** Extracts inward belt distance & smoothed spherical tangent gradients (`belt_across`) to generate **oriented asymmetric phasor fold-and-thrust ridges** running parallel to painted `Mountains`/`ExtremePeaks`/`Hills`/`Midlands` belts, plus **foreland lowland basins** outside mountain fronts, **structured Rift Grabens + raised flanking shoulders**, and **stepped Highland/Cliff plateaus**.
    - **Randomized Geology on Unpainted `Auto` Land (`auto_variation: 0%..100%`):** Synthesizes sweeping proto-tectonic continental cordilleras (with asymmetric overriding plateaus & foreland basins), coastal Andean ranges along ~35% of shores, craton shield characters (sag basins vs swells vs calm low-noise plains), and optional volcanic cones — controlled smoothly by the **`Auto Interior Variation`** slider.
    - **Active vs Passive Ocean Margins & Seafloor:** Differentiates margins by shelf/slope **width** (narrow active margin + offshore trench vs wide gentle passive shelf), widened **Mid-Ocean Ridges** with axial notches, and **oceanic fracture-zone lineaments**.
    - **5 Geological Style Presets (`ReliefSynthStyle`):** `BalancedEarth`, `YoungAlpine`, `AncientCratons`, `RiftedVolcanic`, and `StrictPaintedOnly`.
    - **Gentle Hypsometric Bimodal Polish (`hypsometric_polish: 0%..40%`):** `O(N)` 256-bin histogram quantile blend keeping broad coastal lowlands and crisp peaks.
- **One-Pass Analytical Stream-Power River Carving (`terranova-tectonics/src/erosion.rs`):**
  - Implemented `apply_analytical_fluvial_carving` (Tzathas et al., Eurographics 2024): priority-flood with dendritic flat routing, rain-weighted drainage accumulation, single-pass DFS binary-search analytical wave integration, Leopold–Maddock hydraulic valley width (`∝ √A`), and valley-side widening; upgraded `apply_geological_erosion` to use it + Rayon parallel thermal diffusion.
- **Terrain Gen Efficiency & Multigrid Overhaul (`relief.rs`, `coastline.rs`, `generator.rs`, `simulation.rs`):**
  - **Coarse-to-Fine Multigrid (`L6` macro proxy lifted cleanly to `L7–L10`, `L7` river carving lifted to `L9–L10`)** + zero-allocation parallel smoothing in `relief.rs`.
  - Parallelized `coastline.rs` (deduplicated double SDF BFS), replaced `O(N log N)` sort in `generator.rs` with `O(N)` `select_nth_unstable_by` + fused warp noise, and parallelized `simulation.rs` while adding asymmetric Himalayan collisions, continental rift shoulders, and oceanic transform fracture zones.
  - **Measured Release Speed:** L6 (`40,962` cells) = **`119.3 ms`** | L7 (`163,842` cells) = **`302.8 ms`** (full geological synthesis + phasor ridges + 1-pass analytical river carving + hypsometric polish).
- **UI & 2D Pixel Editor Prototyping (`pixel_canvas.rs`, `creator_screens.rs`, `wizard.rs`, `ui.rs`):**
  - Added shared `draw_relief_synth_controls` (Style, Seed, Auto Interior Variation, Analytical River Carving, Ruggedness, Blend Passes, Hypsometric Polish, Preserve Coastlines) across Creator Card 4, Geodesic Creator Editor, 2D Pixel Creator Editor, and Workbench.
  - Added live **`✦ Synthesize Terrain Preview`** directly inside the **2D Pixel Map Editor** (`PixelMapCanvas::synthesize_terrain_preview`, undoable with `Ctrl+Z`, preserving exact high-res pixel coastlines).
- **Verification:** **37 / 37** release tests passing across `terranova-tectonics` (7), `terranova-app` (1), `terranova-core` (16), and `terranova-format` (13) with **0 warnings**.


## Milestone 7 — Surface Geology, Mineral Districts, Lithology Relief Feedback & Food/Habitability Engine

- **Surface Geology & Mineral Deposits Engine (`terranova-climate/src/geology.rs`):**
  - **14 GLiM-Inspired Bedrock & Surficial Rock Classes (`RockClass`):** Differentiates exposed continental and marine lithologies (*Acid Plutonic Granite*, *Acid Volcanic Rhyolite*, *Basic Plutonic Gabbro*, *Basic Volcanic Basalt*, *Intermediate Volcanic Andesite*, *Metamorphic Shield/Schist*, *Carbonate Limestone/Karst*, *Siliciclastic Sandstone*, *Mudstone/Shale*, *Unconsolidated Alluvium*, *Evaporite Salt/Gypsum*, *Coal Measures*, *Oceanic Basalt Crust*, *Deep Marine Sediment*) using elevation, relief, tectonic boundary/age/hotspot hints (`GeologyTectonicHints`), hydrology (river deltas, endorheic playas), and climate.
  - **Climate-Aware Rock Hardness & Solubility:** Computes per-cell `effective_hardness` (`0.15..1.0`) and karst/salt `solubility` (`0.0..1.0`) — e.g., limestone behaves as hard cliff-forming caprock in arid climates and dissolves into wet karst basins in humid climates — plus `parent_soil_fertility` feeding directly into pedogenesis.
  - **15 Mineral, Fuel, Stone & Gem Deposit Systems Across 5 Tech Ages (`ResourceKind`, `TechAge`):** Models geologically grounded metallogenic belts & scarcity (*Flint/Chert*, *Obsidian*, *Copper*, *Tin*, *Iron*, *Gold*, *Silver*, *Lead/Zinc*, *Salt*, *Coal*, *Oil & Gas*, *Sulfur*, *Building Stone*, *Gemstones*, *Uranium/Rare Earths*), downstream alluvial **river placer transport** (Gold & Tin carried along `flow_receiver` rivers), **Bronze / Iron / Fuel composite potentials**, and automatic clustering & naming of top **Mineral Districts** (`ResourceDistrict`).
  - **Works on Any Planet:** Active on rocky, dry, airless, and exotic-liquid worlds alike (not restricted to water worlds).
- **Optional Lithology-to-Terrain Relief Feedback (`terranova-tectonics/src/erosion.rs`):**
  - Added `apply_lithology_relief_feedback` so hard granite/metamorphic/basalt outcrops stand proud as ridges and mesas while soft shale, evaporite salt, and wet soluble karst limestone erode selectively deeper while preserving coastlines.
- **Food, Soils, Staples, Lifestyles & Carrying Capacity Engine (`terranova-climate/src/food.rs`):**
  - **Planet-Aware Custom Year Scaling & Non-Water Guard:** Automatically scales crop growing seasons and multi-harvest ceilings (`1..=3` harvests per planet year) to `planet.year_length_earth_days` (e.g., Decillon's 675-day year). On non-water, dry, or airless planets, Earth-like agriculture is gracefully flagged (`unavailable_reason`) and disabled while keeping Surface Geology fully operational.
  - **11 Pedogenesis Soil Classes (`SoilKind`) & Farmland Suitability:** Combines bedrock `parent_soil_fertility`, temperature, rainfall, aridity, slope, river alluvial renewal, and volcanic tephra enrichment into soil fertility (`0..1`) and raw/improved farmland scores.
  - **4 Independent Live-Toggle Farming Techniques (`FarmingTech`):** *Flood Farming*, *Irrigation Canals*, *Hill Terraces*, and *Raised Fields / Wetland Drains*, plus optional **Ruthenberg Fallow Cycles** (realistic tropical laterite soil exhaustion vs temperate/alluvial permanent cropping).
  - **8 Archetypal Staple Crops (`StapleKind`), 4 Primary Lifestyles (`LifestyleKind`) & Pre-Industrial Population Capacity:** Resolves dominant staple (*Wheat/Barley*, *Wet Rice*, *Maize/Sorghum*, *Millet*, *Root/Tuber*, *Orchard/Vine*, *Mixed Grains*, *Cold Oats/Rye*), dominant subsistence lifestyle (*Farming*, *Herding*, *Gathering / Marine & River Fishing*, *Uninhabitable*), and per-cell / planetary pre-industrial carrying capacity (`people_per_km2`, `total_people`, `people_by_lifestyle`).
- **Exporters (`terranova-format/src/export.rs`):**
  - Added `export_geology_png`, `export_resources_png`, `export_food_map_png` (`FoodExportLayer`: Soil, Farmland, Staples, Lifestyles, Population), `export_mineral_districts_csv`, and `export_mineral_districts_geojson`, all wired to the non-blocking background I/O queue with animated progress bar.
- **Studio Workbench UI, Overlays & Telemetry (`terranova-app`):**
  - Added 7 new 2D/3D map overlays with custom bottom-left legends (`SurfaceGeology`, `MineralResources`, `SoilFertility`, `FarmlandSuitability`, `StapleFoods`, `PrimaryLifestyles`, `PopulationCapacity`), dedicated **`Geology & Food`** inspector tab (`InspectorTab::GeologyAndFood`) with tech-age/commodity/potential selectors and live farming-tech toggles, full **Point Info** Geology & Food breakdown, and **Import / Export** buttons.
- **Verification:** `cargo test --workspace --release` passed: **57 passed, 0 failed, 1 ignored, 0 warnings** (`terranova-climate`: 20/20 including `geology_classifies_rocks_and_keeps_tin_scarcer_than_iron` and `food_scales_with_year_length_and_guards_non_water_worlds`; `terranova-core`: 16/16; `terranova-format`: 13/13; `terranova-tectonics`: 7/7; `terranova-app`: 1/1).


## Milestone 7.1 — Optional Geology & Food in `.awx`/`.awxm`, 8-Bit Raw Data Masks, Folder Packs & Export Docs

- **Backward-Compatible Optional `.awx` / `.awxm` Extensions (`terranova-format/src/awx.rs`):**
  - Added two opt-in trailing gzipped `f16` blocks guarded by `flags` bits `2` (`AWX_FLAG_GEOLOGY = 0x0004`) and `3` (`AWX_FLAG_FOOD = 0x0008`), keeping `version = 1` so older readers remain 100% compatible.
  - **Geology Block (23 channels):** `rock_class_id`, `effective_hardness`, `solubility`, `bronze_potential`, `iron_potential`, `fuel_potential`, `dominant_resource_id`, `dominant_resource_richness`, plus **all 15 individual resource richness channels** (`ResourceKind::ALL`), alongside manifest `rock_class_names`, `resource_names`, and `mineral_districts` (`AwxMineralDistrict`).
  - **Food & Habitability Block (8 channels):** `soil_kind_id`, `soil_fertility`, `farmland_suitability`, `growing_months`, `harvests_per_year`, `dominant_staple_id`, `lifestyle_id`, and `people_per_km2`, plus manifest `soil_kind_names`, `staple_kind_names`, `lifestyle_kind_names`, `food_farming_tech`, `food_is_water_world`, `food_unavailable_reason`, and `food_total_people`.
  - **Runtime Query API (`AwxWeatherRuntime`):** Added `has_geology()`, `has_food()`, `mineral_districts()`, `sample_geology(lat, lon) -> Option<AwxGeologySample>`, and `sample_food(lat, lon) -> Option<AwxFoodSample>` supporting both equirectangular `.awx` and geodesic `.awxm`.
- **8-Bit Raw Data Masks & One-Click Folder Packs (`terranova-format/src/export.rs`):**
  - Added `MapExportStyle` (`ColoredVisual` vs `RawDataMask`), `GeologyMaskLayer` (Rock ID, Hardness, Solubility, Bronze/Iron/Fuel Potentials, and any single `ResourceKind` richness), `FoodMaskLayer` (Soil ID, Soil Fertility, Farmland, Growing Months, Harvests/Yr, Staple ID, Lifestyle ID, Log Population Density), `export_geology_mask_png`, and `export_food_mask_png`.
  - Added `export_geology_food_pack` (`colored/`, `masks/`, `masks/resources/` for all 15 commodities, `data/mineral_districts.csv`, `data/mineral_districts.geojson`, `data/pack_manifest.json`) and `export_full_world_pack` (`terrain/`, `climate_and_biomes/`, `geology_and_food/`).
- **Revised Import / Export UI (`terranova-app/src/state.rs`, `ui.rs`):**
  - Added `[x] Include Geology & Minerals (all 15 + districts)` and `[x] Include Soils, Food & Population` checkboxes to `.awx`/`.awxm` exports and surfaced optional layer status in the Live Weather Sandbox inspector card.
  - Added single-asset **Colored Visual (RGB)** vs **Raw Data Mask (8-bit)** mode switcher (including a per-resource mask selector) plus the **One-Click Folder Pack Exports** card (`Export Geology & Food Pack...` & `Export Full World Pack...`), all running asynchronously via `RunIoJob`.
- **Developer Documentation:**
  - Updated `docs/AWX_FORMAT.md` with flag bits 2 & 3, trailing block layouts, 23 Geology + 8 Food channel tables, manifest extensions, and Rust & Python usage examples.
  - Created `docs/EXPORTS_FORMAT.md` documenting every non-AWX export (Heightmaps, Normal/Landmask/Shoreline, Biomes/Hydrology/Cryosphere, Geology & Food Colored + Raw 8-bit Masks + exact ID lookup tables, Folder Pack layouts, CSV/GeoJSON/SVG, Planetary Almanac JSON, and Animated GIFs).
- **Verification:** `cargo test -p terranova-format -p terranova-app --release` passed: **15 passed, 0 failed, 0 warnings** (including new `awx_and_awxm_optional_geology_and_food_roundtrip` test).


## Tectonic Continents From-Scratch Generator Overhaul & DX12 Staging-Buffer Hardening

- **Realistic Tectonic Continents Generator (`terranova-tectonics/src/generator.rs`):**
  - Added `ScratchGenMode` (`TectonicContinents` default vs `ClassicNoise` legacy) so newly generated from-scratch planets no longer suffer from heavy `18°` domain-warp "noodle" continents or swirly marble seafloors.
  - **Plate & Craton Assembly:** Partitions the sphere into `6..=26` tectonic plates (`partition_plates_from_scratch`, moderate `0.34` boundary jaggedness), clusters `2..=4` elongated elliptical craton cores per continental plate with gentle multi-scale fractal coastlines, and places volcanic island arcs along `OceanOceanSubduction` trenches plus hotspot chains (`archipelago_amount`).
  - **True Geological Relief & Calm Seafloor:** Diffuses `classify_plate_boundaries` belts to concentrate Himalayan collision orogens and Andean coastal subduction cordilleras along active plate margins, keeps continental craton interiors broad and rolling, and builds smooth continental shelves → slopes → calm abyssal plains with crisp Mid-Ocean Ridges and deep narrow subduction trenches.
  - **Built-In River Carving:** Runs 1-pass Eurographics 2024 analytical fluvial carving (`apply_analytical_fluvial_carving`) on `L <= 7` so continents have dendritic river valleys out of the box.
- **UI Exposure (`wizard.rs`, `ui.rs`):** Added the `Generator` / `Mode` combo box (`Tectonic Continents (Realistic)` vs `Classic Warped Noise`) in both the Creator Wizard and Workbench Terrain & Coast panel.
- **DX12 / `egui-wgpu` Idle Staging-Buffer Hardening (`main.rs`):** Reduced idle `steady_refresh` repaint cadence from 60 Hz (`16 ms`) to 4 Hz (`250 ms` on 2D/Menu, `66 ms` when 3D globe is open; full 60 FPS during animations/interaction) to cut idle GPU upload staging-buffer churn by ~15× under heavy parallel system builds.
- **Verification:** `cargo test -p terranova-tectonics -p terranova-app --release` passed: **9 passed, 0 failed, 0 warnings** (including `tectonic_continents_generator_builds_coherent_continents_and_calm_abyssal_plains`).


## Workflow Tab Restructure, Collapsible Sections, Geology-Coupled Hydrology & Pipeline Prerequisite Guard

- **Geology-Coupled Hydrology (`terranova-climate/src/hydrology.rs`, `terranova-app/src/state.rs`):**
  - Added `solve_hydrology_with_geology` factoring exposed bedrock permeability (`Granite`/`Basalt`/`CratonShield`/`Shale` high runoff vs `Sandstone`/`Alluvium`/`Erg` infiltration), wet `Limestone` karst underground drainage (`solubility`), and `EvaporiteSalt` basins directly into local runoff.
  - `WorldState::run_hydrology` now passes `self.geology.as_ref()` into `solve_hydrology_with_geology` and automatically refreshes Geology's downstream alluvial river placers right after rivers are solved.
- **Ordered Right-Inspector Workflow Tabs (`state.rs`, `ui.rs`):**
  - Reordered and split tabs to match the physical simulation pipeline: `Point Info`, `0. Planet & Rings`, `1. Terrain`, `2. Tectonics`, `3. Geology`, `4. Insolation & Sun`, `5. Climate & Weather`, `6. Hydrology & Cryo`, `7. Food`, `8. Live Weather`, `9. Weather Stations`, and `10. Import / Export`.
  - Added **`🌌 Open Full-Screen Star System Overview`** directly in `0. Planet & Rings` (`open_stellar_from_workbench` / `close_stellar_creator` in `state.rs` & `creator_screens.rs`), syncing edited star-system/orbital changes seamlessly back to the Workbench.
  - Moved **Landmasses** into `1. Terrain` as a collapsible sub-section, moved **Live Weather Sandbox** out of `10. Import / Export` into standalone `8. Live Weather`, and split `Geology & Food` into `3. Geology` and `7. Food`.
- **Collapsible Inspector Sections (`ui.rs`):**
  - Added `collapsible_section` and upgraded `info_section` to use `egui::CollapsingHeader` so all Terrain, Point Info, Geology, Food, Live Weather, and Weather Station subsections collapse cleanly.
- **Pipeline Order Prerequisite Dialog (`state.rs`, `ui.rs`):**
  - Enforced physical simulation order (**Geology → Climate & Weather → Hydrology & Cryosphere → Food**, with **Tectonics** explicitly optional/skippable).
  - Attempting to run a step before its prerequisites opens a centered **Simulation Prerequisites Required** modal listing every upstream step (`✓ Done`, `○ Optional`, `✗ Required`) with one-click **`Go to <Tab> →`** jump buttons.
- **Verification:** `cargo test -p terranova-climate --release hydrology` (1/1 passed) and `cargo test -p terranova-app --release` (1/1 passed) with **0 warnings**.


## Tier A Tectonics Fix, Hybrid Generator, Relief Mask Smoothing, Creator Tectonic Preview & UX Polish

- **Zero-Tearing Tier A Tectonics (`terranova-tectonics/src/simulation.rs`):**
  - Replaced forward-scatter plate advection (which punched diagonal geodesic triangle-seam ocean holes through drifting continents) with **pure backward (semi-Lagrangian) per-plate spherical gather** + buoyancy precedence (Continental > Oceanic) so drifting continents stay 100% solid with zero ripping.
  - Added **Collision Welding** (`apply_collision_welding`, damping relative plate angular velocity across sustained Himalayan sutures) and **Dynamic Continental Rifting** (`maybe_split_supercontinent`, splitting oversized mature continental plates along curved fractures into diverging plates).
- **Hybrid Tectonic + Organic Coastlines Generator (`terranova-tectonics/src/generator.rs`):**
  - Added `ScratchGenMode::HybridTectonicOrganic` as the new default (alongside `TectonicContinents` and `ClassicNoise`), blending organic low-warp continent shapes with tectonic plate affinity, active mountain belts, calm abyssal ocean basins + mid-ocean ridges/trenches, and 1-pass analytical river carving.
- **Relief Mask Blending, Barycentric Lifting & Painted-Mask Detail (`terranova-tectonics/src/relief.rs`):**
  - Replaced nearest-neighbor `L6 → L7..L10` lifting with smooth **barycentric interpolation** (`locate_barycentric`).
  - Replaced hard discrete enum elevation jumps at painted mask borders with fractal-feathered soft diffused weights (`rw_mask` × `spine_fac`) and added a high-frequency cross-spur & micro-ridge octave (`spur_n`) inside painted masks.
- **Heightmap Land–Ocean Transition Smoothing (`terranova-format/src/import.rs`, `terranova-app/src/ui.rs`):**
  - Added `coast_smooth_km` (`0..=250 km`, default `0`) on `MapImportOptions` with `smooth_heightmap_land_ocean_transition` (preserving exact `land_mask` while feathering abrupt coastal cliffs and sheer shelf drop-offs toward sea level) exposed in Creator Card 4 & Workbench Import.
- **Live Tectonic Genesis Preview in Creator Step 6 (`state.rs`, `main.rs`, `wizard.rs`):**
  - Added **`🌍 Preview Tectonic Genesis (Fast L5)`** and **`🎲 Randomize & Preview`** with a live 2:1 hypsometric map preview and Land % / Plate / Landmass / Ma readout before leaving Creator.
- **Full Physical Pipeline & Workbench Polish (`state.rs`, `ui.rs`):**
  - Upgraded **`Simulate Full World`** to run **`Surface Geology → 5-Layer Climate → Geology-Coupled Hydrology & SIA Cryosphere → Biomes → Placer Refresh → Soils & Food`** in one background job.
  - Added **Surrounding Geology & Minerals** (bedrock, hardness/solubility, local deposits, nearest named Mineral District + distance in km) and **Food & Habitability Status** cards to `9. Weather Stations`.
  - Fixed right-edge clipping in `3. Geology` and `7. Food` tabs by computing button widths inside `info_section`.
- **Verification:** `cargo test -p terranova-tectonics -p terranova-format -p terranova-app --release` passed: **23 passed, 0 failed, 0 warnings** (`terranova-tectonics`: 8/8 in 0.13s; `terranova-format`: 14/14; `terranova-app`: 1/1).


## Tier B Autonomous Wilson-Cycle Tectonics (3×3 Torque Balance, Back-Arc Rollback & Ocean Plate Lifecycle)

- **3×3 Spherical Torque-Balance Plate Solver (`terranova-tectonics/src/simulation.rs`):**
  - Added `TectonicSimConfig::autonomous_wilson_cycle` (default `true`) and exact `D · ω = T` solver (`update_torque_balance_motion` + `solve_3x3_linear`) inspired by World Orogen V2's `torque-balance.js`:
    - **Basal Mantle Drag Tensor (`Σ c (I - r rᵀ)`):** 3.2× stronger drag under thick continental roots so continents drift realistically slower (`2–4.5 cm/yr`) than oceanic plates (`5–10 cm/yr`).
    - **Cold Slab Pull & Resistance:** Subducting oceanic crust (`age > 25 Ma`) pulls toward trenches (`∝ sqrt(age)`) with mantle slab sinking resistance limiting terminal speed.
    - **Mid-Ocean Ridge & Rift Push:** Elevated spreading axes push flanking plates apart.
    - **Viscous Collision Lock:** Strong normal resistance across closing continental sutures with weak shear resistance so colliding continents pivot and dock like a zipper.
    - **Smooth Speed Saturation (`v / sqrt(1 + (v/S)²)`) & 6 Ma Relaxation:** Prevents jerky velocity jumps or runaway plate speeds.
- **Back-Arc Slab Rollback (`apply_backarc_rollback`):**
  - Old cold subducting slabs (`age > 85 Ma`) stretch and thin the overriding margin behind volcanic arcs, opening shallow back-arc seas (Sea of Japan / Mariana Trough style).
- **Ocean Plate Splitting & Microplate Capture (`manage_ocean_plates`):**
  - Absorbs tiny pure-ocean microplates (`< 1.2%` of planet surface area) into their longest neighbor to prevent spinning specks, and splits oversized pure-ocean plates (`> 24%` of surface area) along fresh mid-ocean ridges so seafloor stays geologically young.
- **UI Exposure (`terranova-app/src/ui.rs`):** Added the `Autonomous Wilson-Cycle Torque Balance (Slab Pull, Ridge Push, Back-Arcs)` toggle in `2. Tectonics` (automatically active in Creator's Tectonic Genesis & Preview as well).
- **Verification:** `cargo test -p terranova-tectonics -p terranova-app --release` passed: **10 passed, 0 failed, 0 warnings** (including the 100 Ma `tier_b_autonomous_wilson_cycle_drives_plates_smoothly_for_100_ma` test in `0.14s`).


## UI Panel Resize & Windows AMD Flicker Fixes

- **Right Inspector Resize Fix (`terranova-app/src/ui.rs`):** Switched `draw_right_inspector` from `ScrollArea::vertical()` to `ScrollArea::both()` (with `ScrollBarVisibility::VisibleWhenNeeded`), removed `set_min_width(available_width)` from `collapsible_section`, and widened `Panel::right("right_inspector")` to `280..=720 px` so wide headers/ComboBoxes never force the panel to snap back when shrunk.
- **Windows Full-Window Flicker Fix (`terranova-app/src/main.rs`):** Defaulted `eframe` / `wgpu` on Windows to native `Backends::DX12` (overridable via `WGPU_BACKEND`), eliminating AMD Radeon / Windows DWM Vulkan-DXGI swapchain full-window flashes.


## Uncapped Heightmap Land–Ocean Smoothing Curves & Strength Controls

- **Controllable Smoothing Curves (`terranova-format/src/import.rs`, `lib.rs`):**
  - Uncapped `coast_smooth_km` (`O(N)` BFS across the geodesic mesh regardless of distance, slider `0..=1,500 km` with `SliderClamping::Never` so any value can be typed).
  - Added `coast_smooth_strength` (`0..=100%`, default `85%`, blending raw vs feathered elevation and scaling coastal Laplacian passes `0..=4`), `CoastSmoothTarget` (`Land & Ocean` / `Land Only` / `Ocean Only`), `CoastSmoothCurve` (`S-Curve`, `Linear`, `Wide Shelf`, `Steep Coast`), and continuous `coast_smooth_shape` power exponent (`0.25..=4.0`).
- **Live Curve Profile Preview (`terranova-app/src/ui.rs`):** Added a compact live mini-graph inside Creator Card 4 & Workbench Import visualizing the exact elevation transition ramp from shoreline (`0 km`) to `coast_smooth_km`.
- **Verification:** `cargo test -p terranova-format -p terranova-app --release` passed: **15 passed, 0 failed, 0 warnings**.


## Release v1.3.0 — Packaging & Polish

- **Live Creator Heightmap Land–Ocean Smoothing Preview (`terranova-format/src/import.rs`, `terranova-app/src/main.rs`):** Applied `smooth_preview_grid_land_ocean` directly to the Creator Step 4 preview texture so distance, strength, target, curve preset, and power exponent adjustments update the preview map in real time before entering the Workbench.
- **Creator Draft Load Fix (`terranova-app/src/wizard.rs`, `state.rs`, `main.rs`):** Added `📂 Load Creator Draft (.tnpx)` on the Start Screen and Creator Card 4, synced `LoadedPixelDraft` back into `CreateProjectState`, and added cross-level resampling in `LoadedCreatorTerrain`.
- **Version Bump & Release Packaging (`Cargo.toml`, `README.md`):** Bumped workspace version to `1.3.0`, updated `README.md` for Milestone 7 (Geology, 15 Minerals, Food/Habitability), Tier A + Tier B Wilson-Cycle Tectonics, Relief Synthesizer v2, `.awx`/`.awxm` extensions, `docs/EXPORTS_FORMAT.md`, and Windows DX12 default backend. Verified `.ref_repos/` (excluded via `.git/info/exclude`) is strictly excluded from git commits and release archives.


## Release v1.3.1 — Async Compute & Pipeline LEDs, Fast Binary Saves (`TNVA02`/`TNWX02`), L11, Interactive Legends, Lake Controls & Live Weather Realism

- **Unified Non-Blocking Background Compute Runner & Forward Cascades (`state.rs`, `ui.rs`, `main.rs`):** Moved all heavy Terrain, Tectonics, Geology, Hydrology, Cryosphere, Biome, and Food calculations onto `PendingComputeJob` with live progress bars (zero UI freezes on `L8–L11`). Added `▶ Run Geology → Food`, `▶ Run Climate → Food`, and `▶ Run Hydrology → Food` forward-cascade buttons.
- **Top-Bar Pipeline LED Pass Tracker & Minimizable Progress Modal (`state.rs`, `ui.rs`, `main.rs`, `project.rs`):** Added clickable glowing LEDs (`Geo · Clim · Hydr · Cryo · Bio · Food` — Green = up to date, Orange = last simulated, Red = needs simulation / stale, Purple = simulating) with a compact inline mini progress bar + `%`, **`— Minimize to Top Bar`** on the progress popup, **`⚠ Stale Data`** warning banners in downstream tabs, and full persistence of LED/stale states across `.terranova` save/load and mesh switches.
- **Fast Binary Saves (`TNVA02` & `TNWX02`) + Direct `Save` / `Save As...` (`project.rs`, `terranova-climate/src/state.rs`, `state.rs`, `ui.rs`, `main.rs`):** Replaced ASCII JSON terrain/weather serialization (~20×–50× faster saves & loads, zero `[u8]` JSON blowup or double-compression, 100% backward compatible with `TNVA01`/`TNWX01`), and added direct `Save` (`Ctrl+S`) + `Save As...` (`Ctrl+Shift+S`) remembering the active project file path.
- **Unlocked `L11` (`41.94M` cells) with 32 GB+ RAM Warning (`mesh.rs`, `project.rs`, `state.rs`, `wizard.rs`, `ui.rs`).**
- **Clickable Mute-to-Gray & Solo Legends (`render_2d.rs`, `render_3d.rs`):** All categorical legends (with 2-column auto-layout for all Biomes and Surface Geology rock classes) now support Left-click mute-to-gray, Right-click/Shift+Click Solo, **`None`** (Mute All), and **`All`** (Reset) across both 2D and 3D views.
- **Mountain Lake Controls & Smooth Barycentric/Organic Exports (`hydrology.rs`, `export.rs`, `ui.rs`):** Added Lake Likelihood, Min Lake Depth, Min Lake Cells, and Mountain Lake Breaching sliders; upgraded continuous raster & 8-bit mask exports to smooth barycentric interpolation and discrete categorical exports to seamless 3D organic border feathering.
- **Live Weather (`AWX`) Realism (`awx.rs`, `render_2d.rs`, `main.rs`):** Added wind-advected 3D cloud bands, Coriolis-rotated synoptic geostrophic & diurnal wind shifts (live in 2D streamlines too), exact polar daylight diurnal damping, instantaneous ring-shadow eclipse cooling, and wet-bulb evaporative rain cooling + humidity boost.


## Hotfix v1.3.1b — Windows `accesskit_windows` Subclass Crash Fix

- **Disabled `eframe` `accesskit` default feature (`Cargo.toml`):** Removed `accesskit_windows 0.35.3` from the dependency tree (`default-features = false`, retaining `default_fonts`, `wgpu`, `wayland`, `x11`) to eliminate the upstream Win32 `SubclassImpl::install` null-pointer abort (`0xc0000409`) on rapid focus/dialog transitions.
