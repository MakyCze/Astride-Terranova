# Astride-Terranova — Development Milestones

Master roadmap for **Astride-Terranova**, a standalone Rust planetary geology, tectonics, insolation, and climate simulator built to support **Project Astride** and general fictional worldbuilding.

---

## Milestone 1 — Foundation, Dual 2D/3D Viewport, Canvas & Import/Export
**Goal:** Working Rust multi-crate studio app with geodesic spherical foundation, synchronized 2D & 3D planet viewports, painting/editing tools, arbitrary-aspect map import, landmass selection, coastline tools, and core exports.

- [x] Clone repository & establish `MILESTONES.md` and `report.md`
- [x] Scaffold 5-crate Rust workspace:
  - `terranova-core` (geodesic mesh, planet parameters, orbital/light/occluder model, liquid chemistry, project save/load)
  - `terranova-tectonics` (canvas, landmass segmentation, coastline smoothing/fractalizer, shoreline modifiers, future plate dynamics)
  - `terranova-climate` (climate/weather/hydrology/cryosphere state & future solvers)
  - `terranova-format` (arbitrary-aspect image import, heightmap/PNG/R16 export, future `.awx`/GIF/SVG/GeoJSON)
  - `terranova-app` (`eframe`/`egui` + `wgpu` studio UI)
- [x] Multiresolution geodesic icosahedral Voronoi mesh (Levels 5–10: `10k` to `10.5M` cells, compact `Vec3` + flat-6 adjacency + async background build + zoom-adaptive crisp L7–L10 2D detail tile) + parallel `rayon` sphere ↔ equirectangular resampling
- [x] Clean Start Screen (no terrain open on launch) & full **Create New Project** setup wizard configuring planetary parameters, Highest Land Peak / Lowest Dry Land (below-sea-level basins) / Deepest Sea bounds, planetary rings, map source, and initial L5–L10 detail level before creating the world
- [x] Planet parameters (`500 km – 50,000 km` diameter, day/year lengths, axial tilt, eccentricity, auto-derived gravity/pressure/lapse rate with manual overrides, water + experimental exotic liquid presets)
- [x] First-class **2D Map View** (default on world open — Equirectangular 2:1 & Equal-Area Mollweide) with pan/zoom (up to 48× on L8–L10), painting brushes, contours, **Height Map Legend HUD** (Peak / Sea Level / Lowest Dry Land / Abyss), and live lat/lon/elevation telemetry
- [x] Toggleable **3D Planet Globe View** (`wgpu` GPU ray-cast globe with axial tilt, orbital lighting, live 3D planetary rings & shadow preview, interactive orbit/zoom, split-screen & full-view toggle)
- [x] Empty-canvas drawing tools (Land/Sea/Elevation brushes, smooth/erode/noise)
- [x] Arbitrary-aspect **Heightmap** & **Two-Tone Landmask** import with fit solvers (**Stretch**, **Crop 2:1**, **Ocean Pad**, **Tile**) + optional ocean depth zone painting
- [x] **Landmass Selection** (connected-component continent/island picker, classification, elevation shift, mask operations)
- [x] **Coastline Tools:** toggleable macro smoothing & scale-aware fractal coastline naturalizer
- [x] **Paintable Shoreline Modifiers:** Beaches/Gentle Shelf, Cliffs/Escarpments, Fjords, Deltas/Marshes, Coral/Barrier Reefs
- [x] **Exports:** Selectable-resolution Heightmap (`8/16-bit PNG`, `16-bit TIFF`, `.r16`), Landmask PNG, Normal Map PNG, plus `.terranova` project save/load

---

## Milestone 2 — Tectonic Plate Simulation & Geological Time
**Goal:** Physically grounded forward spherical plate tectonics AND tectonics fitted onto pre-based drawn/imported terrain with geological time controls.

- [x] Rigid-body spherical plates with 3D Euler rotation poles ($\mathbf{v} = \boldsymbol{\omega}_p \times \mathbf{x}$) and domain-warped geological boundaries
- [x] Boundary geology: continent–continent sutures (Himalayan belts/plateaus), ocean–continent subduction (trenches + volcanic arcs), ocean–ocean island arcs, mid-ocean ridges (Parsons-Sclater thermal subsidence), continental rifts, transform faults, and mantle hotspots
- [x] Airy isostatic balance + geological-timescale stream-power & thermal erosion
- [x] **Pre-based terrain tectonics:** automatic/editable plate partitioning on drawn/imported maps + ridge/trench inference from imported heightmaps + **Coastline-Lock slider** (`0%` free drift ↔ `100%` locked coastline uplift)
- [x] Geological Time Controls (Play/Pause/Step/Scrub over Ma, speed control, snapshot rollback) + Tectonic Drift GIF export

---

## Milestone 3 — Orbital Mechanics, Sunset/Sundown, Light/Occluder List & Ring Shadows
**Goal:** Full orbital insolation engine, arbitrary Light & Occluder lists, multi-band ring profile painter, interactive Sunset/Sundown simulation, Weather Station charts, and GIF export.

- [x] General **Light Sources** (1+ stars with luminosity, spectrum, orbital phase) & **Occluders** (planetary rings + optional companion planet/moon eclipses)
- [x] Planetary ring system: inner/outer altitude, inclination relative to equator, **Equatorial-locked vs. Inertial-locked** frame toggle, **auto-generated & paintable 1D multi-band optical depth profiles**, Beer-Lambert slant attenuation, and optional reflected ring-shine
- [x] Exact diurnal & seasonal insolation, sunrise/sunset hour angles, civil/nautical/astronomical twilight, polar day/night, axial tilt & eccentricity, retrograde spin & tidal locking
- [x] Interactive **Sunset/Sundown & Ring-Shadow** view with dual diurnal/annual time controls
- [x] Clickable **Weather Station Pins** with annual Sunrise/Sunset/Twilight & Ring-Eclipse diagrams
- [x] Pure-Rust **GIF Exporter** supporting all 3 Sunset/Sundown modes:
  - Seasonal daylight-duration / solar-noon + ring shadow sweep
  - Full 1-local-day diurnal terminator + ring shadow sweep
  - Fixed-clock-hour daily snapshots over the year

---

## Milestone 4 — Coupled 2-Layer Atmosphere, Ocean Currents & Forced Weather Sources
**Goal:** Physically driven global atmosphere & ocean dynamics supporting Fast Interactive iteration and High-Res Bake (`L5–L10`), mountain wind-splitting, advected clouds & rain, and forced updrafts/downdrafts & temperature sources.

- [x] 2-Layer Spherical Atmospheric GCM (Lower + Upper Troposphere, semi-Lagrangian advection, Coriolis/Rossby multi-cell emergence from `500 km` to `50,000 km`, thermal-wind jets, monsoons, Froude-number mountain flow-splitting, windward blocking highs / leeward Foehn troughs & warming, upper-jet topographic Rossby waves, and orographic rain shadows)
- [x] Stommel-Munk wind-driven Ocean Gyres (warm western boundary currents, cold eastern currents + coastal upwelling) & SST advection
- [x] Wind-advected 3-layer **Clouds & Rain/Snow** simulation (low marine/upwelling stratus, mid cumulus/orographic cap & frontal bands, upper-jet cirrus plumes), dedicated **Cloud Cover** overlay, and **live animated 2D/3D drifting clouds & rain/snow streaks**
- [x] High-resolution weather precalculation up to **`L10`** (compact 29-byte/cell quantized keyframes supporting both **Fast L5–L7 GCM → L7–L10 Orographic Downscale** and **Full Native L5–L10 GCM** with live RAM/time estimates)
- [x] **Inspect Point** canvas tool + right-side **Point Info** inspector tab showing all location, elevation/slope, tectonic, solar/ring-shadow, wind/jet, ocean-current, cloud/rain, Köppen-Geiger, and active forced-source stats
- [x] **Forced Vertical Air Zones:** Paintable Updrafts (lower → upper) and Downdrafts (upper → lower) with optional rotation/swirl bias (or natural Coriolis spin-up)
- [x] **Forced Temperature Sources:** Paintable air/sea/surface heat or cold sources in **Static** and **Smooth Dynamic Random** (`[T_min, T_max]`, correlation timescale, per-source *Loop with Year* vs. *Free Multi-Year Drift*)
- [x] Experimental **Exotic Liquid Cycles** mode (water default; optional methane/ammonia/CO₂/custom phase properties)
- [x] Animated 2D/3D wind & ocean current streamlines/particles, annual weather timeline controls, Weather Station climographs, and **Weather over Year GIF export**
- [x] **Milestone 4.2 Revisions:**
  - Optional **Full Star System & Co-Orbital Planet Builder** (Astride Decillon–Leiner binary barycenter, Trojan L4/L5, habitable moons, Kepler auto-periods + manual overrides, `.tnsys` save/load, interactive **2D Top-Down System Orrery**, simulable planet switcher with shared synchronized system clock, plus standalone single-planet option)
  - **Creator Two-Tone & Height-Biome Relief Mask Sketchpad** + **Non-Tectonic Terrain Synthesis** (14 paintable land & ocean relief bands: Flatlands, Lowlands, Hills, Midlands, Highlands, Mountains, Extreme Peaks, Cliffs, Rift Valley, Shallow Shelf, Abyssal Plain, Ocean Ridge, Deep Trench) + **Backward Tectonic Inference** from relief masks
  - **Strict Weather Pause Freeze** (wind/ocean streamlines and 2D/3D clouds/rain freeze completely unless time is running), **Sub-Daily (`3h` min) & Partial-Year (`Start Day → Stop Day`) Weather Simulation**, **Prognostic Checkpoint Continuation** (append or fresh), standalone **`.tnwx`** weather archives, and embedded weather/system state in **`.terranova`** project files (v2)
- [x] **Milestone 4.3 — Realism Overhaul & Full-Screen Creator Studios:**
  - **Weather Physics & Visual Realism Overhaul:** Fixed Stommel–Munk ocean gyre `β/R` solver bug (eliminating tropical zebra-ring oscillations & chaotic currents), smoothed sea-ice albedo/evaporation transition, added baroclinic **Rossby-wave cyclones, anticyclones, warm/cold fronts & subtropical high domes** with configurable **Storm / Eddy Activity** (`0.0..=2.0`), replaced dot-stamped clouds with **satellite-grade wind-sheared 3D FBM cloud & drop-shadow compositing**, and upgraded streamlines to **Windy/Nullschool-style silky RK2 tapered flow ribbons**
  - **Composition Presets & Bidirectional Reverse Gravity Solver:** 7 interior composition presets (*Rocky/Silicate, Iron-Rich, Light Silicate, Ocean/Ice, Ice Giant, Gas Giant, Custom*) with self-compressed backwards calculation of **Bulk Density, Diameter & Mass (`M⊕`/kg)** from **Sea-Level Gravity** (plus keep-diameter density solving and direct mass solving)
  - **Full-Screen Live Creator Map Editor & Full-Screen Stellar System Creator:** Replaced obsolete blank canvas tabs with a full-screen live 2D Map Editor for **new Two-Tone** (selectable Geodesic `L5–L10` OR 2D Pixel Grid `512×256`–`16384×8192`), **imported Two-Tone**, **new Heightmap**, and **imported Heightmap** with identical live 2D controls, brush shapes, **Coast / Shoreline Masks** & **Height-Biome Relief Masks**; fused Creator Cards 0 & 3 with a **Full-Screen Stellar System Creator** (zoom/pan Orrery, Habitable Zone, live orbit playback) embedding full Card-1 physics for **every body** while keeping Card 1 standalone when skipping Star System
- [x] **Milestone 4.4 — Global Wind Belts, Turing-Stripe Fix, Dry/Airless Modes, Orbit Tilt, L10 Pixel Editor & Disk-Streamed Weather (`.tnwxs`):**
  - **Dry / Airless Worlds & 3 Planet Weather Modes:** Added `LiquidKind::None` and `PlanetWeatherMode` (`NoAtmosphere` — blocks surface liquids automatically & disables winds/rain/currents while keeping terrain dry; `DryAtmosphere` — full Coriolis wind belts & thermal weather with zero liquids/rain/clouds; `Full` — complete ocean/cloud/rain/wind simulation)
  - **Orbital Tilt (`Inclination °` & `Ascending Node °`) on ALL Bodies & Orbits:** Added orbital inclination/ascending node controls to standalone worlds (Card 1 + Workbench), inline Star rows, Star System Stars, Terrestrial Planets, Gas Giants, Moons, and Co-Orbital Binary Barycenter pairs, wired directly into `OrbitalSystem::star_illuminations`
  - **True Non-Mesh 2D Pixel Map Editor up to `L10` (`16384×8192`):** Built `PixelMapCanvas` for creating & importing crisp non-mesh 2D pixel maps from `512×256` (`L5`) all the way to `16384×8192` (`L10`) with all 5 brush shapes, Coast/Shoreline masks, 14 Relief masks, Ocean Depth hints, sparse-patch Undo/Redo (memory-safe even at 16K!), 64× zoom HD native pixel tiles, and parallel baking onto `L5–L10` geodesic meshes
  - **Exact 6-Belt Coriolis Global Winds, Turing-Stripe & Cirrus Fixes:** Fixed the inverted `east` axis (`p × ref_up`) across atmosphere, ocean, 2D clouds/streamlines, and Point Info so all 6 Global Wind Belts (NE/SE Trade Winds, NH/SH Westerlies, NH/SH Polar Easterlies) emerge with textbook Coriolis directions; broke the grid-scale Cloud–Temp–Pressure–Divergence Turing instability that produced pulsing concentric fingerprint stripes; fixed high-cirrus meridian smears in 2D satellite cloud compositing
  - **Expanded Weather Sampling & Direct-to-Disk Chunked Streaming (`.tnwxs`):** Added `48/yr`, `96/yr`, `1 / Day (Days in Year)`, `Every 3 Hours (Full Year)`, and `Custom` (`4..=20000`) presets; built indexed compressed binary `.tnwxs` (`TNWXS002`) streaming writer + bounded-RAM LRU reader so multi-thousand-frame / `L8–L10` runs stay low-RAM, with lightweight linked file paths saved inside `.terranova` projects instead of inflating project files
- [x] **Milestone 4.5 — 5-Layer Primitive-Equation GCM, Shallow-Water Ocean Gyres, Prognostic Cryosphere & Async Progress/Cancel:**
  - **5-Layer Hybrid $\sigma$–$p$ Primitive-Equation Atmosphere:** Replaced hard-coded zonal pressure/wind belts with a real 5-layer dynamical core (`σ = [0.92, 0.74, 0.50, 0.26, 0.09]`, hybrid flat stratospheric top), adaptive-CFL Wicker–Skamarock RK3 covariant horizontal advection, exact 5×5 tridiagonal Crank–Nicolson physical-$T_k$ vertical thermodynamics, 4th-order biharmonic stabilization, Kasten–Young zenith air-mass SW transmittance, Two-Band (8–12 µm IR window + saturated H₂O/GHG) two-stream LW radiation, and dry + Betts–Miller deep moist convection so Trade Winds, Westerlies, Upper Jets, baroclinic cyclones/fronts, monsoons, and mountain wave blocking emerge organically
  - **Prognostic 1.5-Layer Reduced-Gravity Shallow-Water Ocean & 55 m Mixed Layer:** Replaced equilibrium Stommel–Munk solver with time-stepping nonlinear shallow-water gyres (`∂u/∂t + f×u = -g'∇η + τ/(ρH) - r·u`) producing realistic Western Boundary Currents (Gulf Stream / Kuroshio / ACC up to ~1.0 m/s), coastal & equatorial Ekman upwelling, and thermally realistic 55 m mixed-layer seasonal inertia (eliminating the artificial tropical cold stripe and extreme winter collapses)
  - **Early Cryosphere Preview (Prognostic Sea Ice & Land Snowpack):** Added full latent-heat-of-fusion ($L_f = 334\text{ kJ/kg}$) sea-ice growth/melt (`0..5 m`), prognostic land snowpack / polar ice caps (`0..6 m` SWE), ice-albedo feedback, live 2D/3D snow & sea-ice rendering (`show_snow_and_ice`), dedicated **Snow & Sea Ice** overlay + legend + GIF export layer, Point Info ice/snow thickness telemetry, and `.tnwxs` v3 (`TNWXS003`, `31 B/cell`) streaming
  - **Configurable Resolution (`L4` Default + Native `L4–L10` & Downscale) + Live Cancelable Progress Modal:** Set fast **`L4` Base Global GCM** as default with selectable **`L4–L7` → `L5–L10` Orographic Downscale** AND **Full Native Dynamical GCM (`L4–L10`)**, plus an atomic `ClimateProgressTracker` driving a live **Progress Bar, Spin-Up / Recording Phase, Day/Frame Counter, Elapsed Timer, and safe Cancel Simulation button**
  - **Milestone 4.5.1 Polish & Fixes:** Fixed the `L7`/`L8` Full Native GCM cold-dome moisture `clamp(1e-6, ...)` panic; parallelized remaining CPU physics loops (`B3` biharmonic hyperdiffusion, `C1` two-stream radiation, `C3` land/convection/clouds, `C3b` horizontal cloud diffusion + `L6+` lightweight inner passes); eliminated low-`Lx` hexagonal clouds & popping via smooth Betts–Miller convective ramping, horizontal cloud-shield diffusion, mesh-scale 3D FBM domain-warped cloud sampling, and dual-advected keyframe cross-fading (both 2D & 3D globe); lowered minimum weather frame step from `3h` down to **`15 minutes`** (`15 min`, `30 min`, `1 hour`, `3 hours`...) with `HH:MM` clock readouts & `+6h` quick span
  - **Official Real-Earth Benchmark Preset:** Bundled and linearly calibrated the official `1280×640` NASA/ETOPO Earth heightmap (`assets/earth_heightmap.jpg`, `28.7%` land on `L6` vs real `29.2%`), exact NASA Earth parameters (`12,742 km`, `9.80665 m/s²`, `1013.25 hPa`, `23.4393°` tilt, Jan 3 perihelion `282.9°`), exact Sun (`1.000 L☉`, `1,361 W/m²`, `5,772 K` @ `1.000 AU`) & Moon (`384,400 km`, `27.32166 d`, `1.023 km/s`, `5.145°` inclination, `1,737.4 km` radius), full `StarSystemPreset::SolarSystem`, 8 real-world Earth verification stations, one-click Start Screen & Wizard launch, and tuned multi-year radiative equilibrium (`gh_base = 1.92`, cloud SW albedo `-0.40/-0.32/-0.10`)

---

## Milestone 5 — Hydrology, Cryosphere, Climate-Coupled Erosion & Backward Biome Solver
**Goal:** Complete water & ice cycles, rainfall basins, rivers/lakes, glaciers/sea ice, and inverse climate solving from painted biomes.

- [x] Priority-flood depression graph + water-balance **Exorheic (freshwater spill-point)** & **Endorheic (saline closed-basin / playa)** lakes
- [x] Global **Rainfall Basins / Watersheds**, exact Strahler stream orders (`1..=10`), seasonal river discharge, crisp 2D seasonal river vector overlay, and optional river-valley carving
- [x] **Full Cryosphere:** Surface Mass Balance (PDD + ring-shadow insolation melt) + nonlinear **Glen ($n=3$) Shallow Ice Approximation (SIA)** continental ice sheets & alpine glaciers, iceberg calving / ice shelves, sea ice respecting `liquid.solid_floats`, and optional **glacial eustatic sea-level drawdown**
- [x] **Climate-Coupled Erosion Pass:** Precipitation/discharge-weighted fluvial incision + SIA glacier U-valley & fjord carving
- [x] **~18 Physical Biomes + Custom User Biome Tags/Envelopes** (Whittaker/Köppen classifier, aridity index, editable custom biomes, `PaintBiome` brush)
- [x] **Backward Biome-Constrained Climate Solver:** Mode selector (*Strict Physics* ↔ *Guided Assimilation* ↔ *Enforced Biomes*) + smooth GCM forcing synthesis + **Naturalness / Anomaly Heat-Map Overlay** + **Physical Conflict Diagnostics**
- [x] **Uncapped Weather Generation Frames** (removed artificial 4,096 / 20,000 / 40,000 frame ceilings) & **Pre-Configured Official Earth Benchmark Defaults** (auto-applied `ClimateSimConfig::official_earth_benchmark`, NASA heightmap calibration, July preview, 8 reference stations, Climate tab active for immediate one-click simulation)

---

## Milestone 6 — Custom Weather Behavior Format (`.awx` / `.awxm`), Full Exports & Polish
**Goal:** Open, documented, Astride-ready weather behavior binary format & runtime sampler, vector/auxiliary map exports, High-Res Bake optimization, and documentation.

- [x] Custom **`.awx` (Equirectangular `AWX1`)** & **`.awxm` (Geodesic Mesh `AWXM`)** binary weather behavior formats (JSON manifest + gzip-compressed IEEE-754 `f16` 17-channel seasonal keyframe cubes + 5-channel static maps + stochastic Markov weather behavior parameters + forced-source replay recipes) + `docs/AWX_FORMAT.md` specification
- [x] Standalone, UI-independent Rust **`AwxWeatherRuntime`** in `terranova-format` (`load`, `from_bytes`, `sample_climate`, `sample_live_weather`, `sample_forecast`) plus live **Live Weather & 7-Day Forecast Preview** card in Point Info
- [x] Companion **Planetary Almanac JSON** & **Weather Stations CSV** summaries, **Biomes / Rivers & Lakes / Rainfall Basins / Cryosphere PNGs**, and layered **SVG / GeoJSON** vector exports (coastlines, Strahler-scaled rivers, watershed divides, tectonic plate boundaries)
- [x] Dedicated `wgpu` WGSL GPU Compute Engine (`L4–L10` 2D dispatch + High-VRAM & Low-VRAM 2-bin compute mode), **Forced Jet Streams & Swirls** (Additive/Hard Override + Coupled/Decoupled air-sea + Click-Waypoints & Freehand Drag), comprehensive test suite, and documentation
- [ ] *(Deferred until requested)* Optional **`terranova-astride` connector** to `astride_assistant`
