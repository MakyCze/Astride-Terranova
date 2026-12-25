# Astride-Terranova — Milestones 4 & 5 Technical Specification

Detailed physics, mathematical models, crate/module architecture, data structures, UI controls, and verification plan for **Milestone 4 (Coupled Atmosphere, Ocean & Forced Weather Sources)** and **Milestone 5 (Hydrology, Cryosphere, Climate-Coupled Erosion & Backward Biome-Constrained Climate Solver)**.

---

## Milestone 4 — Coupled 2-Layer Atmosphere, Ocean Currents & Forced Weather Sources

### 1. Design Goals & Dual-Resolution Strategy
- **Emergent Planetary Physics (500 km – 50,000 km):** Rather than hardcoding Earth's 30°/60° latitude climate bands, circulation regimes (1-cell Venus/Titan, 3-cell Earth, 5+ multi-jet Super-Earth/Decillon, retrograde trade winds, and tidally locked substellar–antistellar overturning) emerge directly from solving coupled fluid & energy equations with the planet's `(R, Ω, g, P_s, ε, rings)`.
- **Two Speed Modes:**
  - **Fast Interactive Mode (`L5` — 10,242 cells):** Full annual seasonal cycle (`12–24` seasonal keyframes) converges in ~1–4 seconds on CPU via `rayon` so users can paint updrafts, move temperature sources, tweak rings, and see climate updates almost immediately.
  - **High-Res Bake Mode (`L6–L7` — 40,962–163,842 cells):** High-resolution climate bake resolving sharp orographic rain shadows, narrow western boundary ocean currents, regional monsoons, and crisp Weather over Year GIFs (and feeding directly into Milestone 5's rivers and glaciers).
- **UI-Independent Crate (`terranova-climate`):** All solvers and annual climate state live strictly inside `terranova-climate` (depending only on `terranova-core`) so the weather engine can later be embedded directly into `astride_assistant` and serialized via `.awx` in Milestone 6.

---

### 2. Physical Models & Equations

#### A. Radiative Transfer & Surface Energy Balance
Driven directly by Milestone 3's `terranova_core::insolation` engine:
- **Shortwave Absorbed Flux:**
  $$F_{\text{SW}}(\mathbf{x}, t) = \big(1 - \alpha_{\text{eff}}(\mathbf{x}, t)\big) \, Q_{\text{net}}(\mathbf{x}, t)$$
  where $Q_{\text{net}}$ includes all enabled stars, Keplerian eccentricity ($1/r^2$), Beer-Lambert multi-band **planetary ring shadows**, companion eclipses, and optional night-side **ring-shine**.
  - Dynamic effective albedo $\alpha_{\text{eff}}$ blends ocean ($\approx 0.07$), land/vegetation ($\approx 0.14\text{–}0.35$), snow/glaciers/sea-ice ($\approx 0.65\text{–}0.82$, enabling real **ice-albedo feedback**), and cloud cover fraction $c$.
- **Longwave Greenhouse Radiation (Grey-Gas 2-Band):**
  $$F_{\text{LW}} = \varepsilon_{\text{eff}}(P_s, q, g_{\text{GH}}) \, \sigma T_s^4$$
  where effective emissivity decreases with atmospheric surface pressure $P_s$, `greenhouse_factor`, and local water-vapor / condensable-vapor column $q$ (water-vapor greenhouse feedback).
- **Surface Thermal Inertia (Continental vs. Maritime Climates & Monsoons):**
  - Ocean mixed layer (~50 m depth): high heat capacity $C_{\text{ocean}} \approx 2.1 \times 10^8\text{ J/(m}^2\text{·K)}$ → dampens seasonal swings, creates maritime climates.
  - Land surface: low heat capacity $C_{\text{land}} \approx 1.2 \times 10^7\text{ J/(m}^2\text{·K)}$ → heats fast in summer (driving **summer monsoon low-pressure inflow**) and cools fast in winter (driving **continental winter highs**).
- **Sensible & Latent Heat Fluxes:**
  - $H_s = \rho_a c_p C_H |\mathbf{v}_1| (T_s - T_1)$
  - $L_v E = \rho_a L_v C_E |\mathbf{v}_1| \max(0, q_{\text{sat}}(T_s, P_s) - q_1)$ using Clausius-Clapeyron saturation vapor pressure from `PlanetParams::liquid_cycle`.

#### B. Two-Layer Spherical Atmospheric GCM (Lower + Upper Troposphere)
Modeling **2 vertical layers** (`Layer 1`: surface/lower troposphere, `Layer 2`: upper troposphere) on the geodesic Voronoi C-grid captures vertical overturning, jet streams, monsoons, and makes **forced updrafts/downdrafts** genuinely physical:
- **Horizontal Momentum (Tangent-Plane Finite Volume per Cell):**
  $$\frac{\partial \mathbf{v}_k}{\partial t} + (\mathbf{v}_k \cdot \nabla)\mathbf{v}_k = -\nabla \Phi_k - f(\phi)\,\hat{\mathbf{n}} \times \mathbf{v}_k - \mathbf{F}_{\text{drag},k} + \nu \nabla^2 \mathbf{v}_k + \mathbf{F}_{\text{swirl},k}$$
  - Coriolis parameter $f(\phi) = 2\Omega \sin\phi$ (automatically flips sign for `retrograde: true` and approaches zero for slow/tidally locked spin).
  - **Topographic Blocking & Deflection:** High mountain belts (and steep painted **Cliff** shorelines) apply form drag and redirect lower-layer flow around/over ridges.
  - **Semi-Lagrangian Advection:** Back-traces cell trajectories along $-\mathbf{v}_k \Delta t$ using Rodrigues spherical rotation + `GeodesicMesh::locate_barycentric`, ensuring unconditional CFL stability from `500 km` to `50,000 km` planets.
- **Vertical Mass Exchange ($w$):**
  $$w = w_{\text{thermal/conv}} + w_{\text{oro}} + w_{\text{forced}}$$
  - Buoyant thermal convection where surface heating exceeds upper-layer stability (ITCZ, summer monsoon interiors, substellar point on tidally locked worlds).
  - Orographic vertical lift $w_{\text{oro}} \propto \max(0, \mathbf{v}_1 \cdot \nabla z)$ (boosted along painted `ShorelineModifier::Cliff` / `Fjord` coasts).
  - Continuity couples the two layers ($\nabla \cdot \mathbf{v}_1 + w = 0$, $\nabla \cdot \mathbf{v}_2 - w = 0$), naturally forming upper-level divergence, poleward return jets, and compensating subtropical subsidence belts.
- **Moisture, Clouds & Precipitation:**
  - Specific humidity $q$ is advected by lower-layer winds $\mathbf{v}_1$, replenished by ocean/lake evaporation and vegetated land evapotranspiration recycling (Amazon-style inland moisture transport).
  - Condensation occurs when $q > q_{\text{sat}}(T_1, P_s)$ or during strong adiabatic uplift ($w > 0$, orographic lift, frontal convergence):
    - Releases latent heat into the air column.
    - Splits precipitation into **Rain** vs. **Snow/Ice** using pressure-adjusted `freezing_point_c(P_s)` and elevation lapse rate $\Gamma = g / c_p$.
    - Dry descending air on the leeward side of mountains produces sharp **orographic rain shadows**.
    - Computes 3-band cloud cover (`low_stratus`, `mid_cumulus`, `high_cirrus`) for albedo feedback and Milestone 6 `.awx` export.

#### C. Wind-Driven Ocean Currents (Stommel-Munk Gyres) & Sea-Surface Temperature (SST)
- Solves barotropic ocean circulation strictly over ocean cells (`!land_mask[i]`) with no-normal-flow coastal boundary conditions:
  - Driven by surface wind stress curl $\nabla \times \boldsymbol{\tau}$ where $\boldsymbol{\tau} = \rho_a C_D |\mathbf{v}_1| \mathbf{v}_1$.
  - Includes planetary vorticity gradient $\beta = \frac{2\Omega\cos\phi}{R}$ + lateral/bottom friction (Stommel-Munk dynamics), naturally generating **fast, narrow warm western boundary currents** (Gulf Stream / Kuroshio analogs) and **broad, cool eastern boundary currents** (Humboldt / Canary analogs).
  - Computes **coastal Ekman upwelling** where along-shore winds push surface water offshore → injects cold deep water that cools coastal SST and promotes coastal fog deserts.
  - Advects `sst_c` along ocean velocity $\mathbf{v}_{\text{ocean}}$ and couples heat & evaporation back into the lower atmosphere.

#### D. Forced Vertical Air Zones & Forced Temperature Sources
1. **Forced Vertical Air Zones (`ForcedVerticalAirZone`):**
   - **Updraft (`VerticalForcingDir::Updraft`):** Continuously pumps air from Layer 1 → Layer 2 ($w_{\text{forced}} > 0$). By continuity, pulls moist surface air inward (spinning cyclonically under Coriolis), triggers persistent storms/convective rainfall, and spreads dry air aloft causing compensating subsidence rings downwind.
   - **Downdraft (`VerticalForcingDir::Downdraft`):** Continuously forces dry upper air from Layer 2 → Layer 1 ($w_{\text{forced}} < 0$), creating persistent high-pressure clear/arid domes and strong outward katabatic winds.
   - **Optional Swirl Bias (`swirl_override_rad_s: Option<f32>`):** When `Some(ω_swirl)`, injects tangential vortex acceleration $\mathbf{F}_{\text{swirl}}$ (e.g., permanent magical cyclone / eye-of-the-storm); when `None`, natural planetary Coriolis governs rotation.
2. **Forced Temperature Sources (`ForcedTemperatureSource`):**
   - Applies to `Surface`, `Air`, or `Sea` layer across a painted/placed spherical footprint (`center_unit`, `radius_km`, smooth falloff).
   - **Static Mode:** Relaxes local layer temperature toward `target_temp_c`.
   - **Dynamic Smooth Random Mode (`DynamicSmoothRandom`):**
     - Smoothly varies temperature inside `[min_temp_c, max_temp_c]` at characteristic `timescale_days` using a deterministic seeded smooth stochastic curve (1D multi-octave cosine-interpolated gradient noise / bounded Ornstein-Uhlenbeck process).
     - **`loop_with_year = true`:** Samples on a closed circle in 2D noise space $(\cos(2\pi t_{\text{yr}}), \sin(2\pi t_{\text{yr}}))$ so 1-year weather simulations and **Weather over Year GIFs loop seamlessly**.
     - **`loop_with_year = false`:** Samples along linear multi-year time $t$ so Year 2+ exhibits genuine multi-year variability (El Niño-like or chaotic geothermal pulses).

#### E. Experimental Exotic Liquid Cycles
- Uses `PlanetParams::liquid_cycle.properties` (`Methane`, `Ammonia`, `CO2`, `Custom`) for Clausius-Clapeyron saturation vapor pressure, latent heat of vaporization/fusion, freezing/boiling bounds, and liquid density.
- Automatically flags warnings if surface pressure falls below `triple_pressure_bar` (sublimation-only regime).

---

### 3. Milestone 4 Module Architecture (`crates/terranova-climate`)
- `src/state.rs` — `ClimateKeyframe` (per-cell `air_temp_c`, `sst_c`, `pressure_hpa`, `wind_lower: [f32; 2]`, `wind_upper: [f32; 2]`, `vertical_w`, `ocean_vel: [f32; 2]`, `precip_mm_day`, `snow_frac`, `humidity`, `cloud_cover: [f32; 3]`), `AnnualClimate` (vector of $K$ seasonal keyframes across the year + annual means/extremes + diurnal amplitude).
- `src/atmosphere.rs` — 2-layer semi-Lagrangian GCM solver, radiation, topographic deflection, moisture & orographic precipitation, forced updraft/downdraft & dynamic temperature source evaluation.
- `src/ocean.rs` — Spherical ocean basin wind-stress gyre solver (Stommel-Munk), coastal upwelling, and SST advection.
- `src/climograph.rs` — Per-station monthly temperature/precipitation extraction, seasonal wind rose bins, and Köppen-Geiger climate classification code.
- `terranova-format/src/gif_export.rs` — Add `export_weather_gif(...)` supporting any weather overlay (Temperature, Precipitation, Pressure + Animated Wind Streamlines, Ocean Currents + SST, Clouds, Composite Weather) across 1 planetary year in 2D or 3D Globe.
- `terranova-app` — New **Climate & Weather** inspector tab, animated 2D wind & ocean-current streamline particles, Weather Station **Climograph + Wind Rose** panel, interactive tools to place/edit Forced Updrafts/Downdrafts and Static/Dynamic Temperature Sources, annual weather timeline scrubber, and Weather over Year GIF exporter.

---

## Milestone 5 — Hydrology, Cryosphere, Climate-Coupled Erosion & Backward Biome Solver

### 1. Hydrology: Rainfall Basins, Rivers & Exorheic/Endorheic Lakes
Operates on the geodesic mesh (best results at `L6–L8`) using annual and seasonal precipitation/evapotranspiration from Milestone 4:
- **Net Runoff Field:**
  $$R(\mathbf{x}, t) = \max\big(0, \; P_{\text{rain}}(\mathbf{x}, t) + M_{\text{snowmelt}}(\mathbf{x}, t) - ET(\mathbf{x}, t)\big)$$
  - Supports **seasonal river discharge** $Q(\mathbf{x}, t)$ so rivers swell during monsoon/snowmelt seasons and shrink to ephemeral wadis during arid seasons.
- **Exact Priority-Flood Depression Hierarchy & Water-Balance Lakes (Barnes et al. 2014 / Wei et al. 2018):**
  1. Run Priority-Flood from all ocean cells inward across land to discover every topological depression and its exact **spill point** (lowest rim cell connecting to a lower basin or ocean).
  2. Build the hierarchical **Depression Tree** (nested sub-basins merge as water rises).
  3. Solve the **Water Balance** per depression:
     - Compare total watershed inflow $Q_{\text{in}}$ against potential lake-surface evaporation $E_{\text{lake}} \cdot A_{\text{spill}}$.
     - If $Q_{\text{in}} \ge E_{\text{lake}} \cdot A_{\text{spill}}$: the depression fills to its spill point → **Freshwater Exorheic Lake** with an active outlet river continuing downstream to the ocean.
     - If $Q_{\text{in}} < E_{\text{lake}} \cdot A_{\text{spill}}$: solve for equilibrium lake surface level $h_{\text{eq}} < h_{\text{spill}}$ where $Q_{\text{in}} = E_{\text{lake}} \cdot A_{\text{lake}}(h_{\text{eq}})$ → **Saline Endorheic Lake / Salt Flat** (e.g., Caspian Sea, Aral Sea, Great Salt Lake, Dead Sea inside below-sea-level dry depressions!).
- **Outputs:**
  - `basin_id: Vec<u32>` — Global **Rainfall Basins / Watersheds** (color-coded drainage divides, distinguishing oceanic watersheds vs. endorheic basins).
  - `river_discharge_m3s: Vec<f32>` (annual mean + seasonal array), `flow_receiver: Vec<u32>`, and `strahler_order: Vec<u8>` (Order 1 creeks → Order 7+ continental mega-rivers).
  - **Optional River-Valley Carving:** Smoothly incises high-order river channels into `elevation_m` so exported heightmaps and 3D views exhibit realistic river valleys and canyons.

---

### 2. Cryosphere: Glaciers, Continental Ice Sheets & Sea Ice
Coupled bidirectionally to Milestone 4's temperature, precipitation, and albedo:
- **Surface Mass Balance (SMB):**
  - **Accumulation:** Solid precipitation when $T_{\text{air}}(\mathbf{x}, t) < T_{\text{freeze}}(P_s)$ (elevated mountain slopes cool via gravity-scaled lapse rate $\Gamma = g / c_p$).
  - **Ablation (Melt + Sublimation):** Positive Degree-Day + absorbed shortwave insolation model (directly reduced inside **planetary ring shadows**, allowing ring-winter ice sheets at surprisingly low latitudes!).
  - Equilibrium Line Altitude (ELA) emerges naturally per region (arid polar deserts stay ice-free; wet cold mountains build deep alpine glaciers).
- **Ice-Sheet & Alpine Glacier Flow — Shallow Ice Approximation (SIA):**
  - Ice surface elevation $s = z_{\text{bed}} + H_{\text{ice}}$.
  - Nonlinear Glen's flow law ($n = 3$) diffusive ice flux on the geodesic mesh:
    $$\mathbf{q}_{\text{ice}} = -D_{\text{ice}} \, H_{\text{ice}}^{n+2} \, |\nabla s|^{n-1} \nabla s, \qquad \frac{\partial H_{\text{ice}}}{\partial t} = \text{SMB} - \nabla \cdot \mathbf{q}_{\text{ice}}$$
  - Produces realistic domed **continental ice sheets** flowing radially toward coasts (calving icebergs at ocean margins), **alpine valley glaciers**, and **ice-albedo feedback** (capturing Snowball Planet runaway if global temperature drops too low).
  - Optional **Glacial Sea-Level Drawdown**: computes total locked land-ice volume $V_{\text{ice}}$ and lowers global sea level $\Delta z_{\text{sea}} = -(\rho_{\text{ice}}/\rho_{\text{water}}) \, V_{\text{ice}} / A_{\text{ocean}}$.
- **Sea Ice & Arctic Regions:**
  - Thermodynamic sea-ice thickness model over ocean cells where $T_{\text{sea}} < T_{\text{freeze,salt}}$ ($\approx -1.8^\circ\text{C}$ for water) when `liquid.solid_floats == true`.
  - Tracks seasonal freeze/thaw extent across the year, distinguishing **perennial pack ice**, **seasonal sea ice**, **ice shelves**, **continental ice sheets**, **alpine glaciers**, and **permafrost / tundra**.
  - *(Exotic Liquid Note)*: When `solid_floats == false` (e.g., Methane/CO₂), frozen solids sink rather than forming insulating floating sea-ice sheets.

---

### 3. Climate-Coupled Erosion Pass
- Feeds Milestone 4's **annual precipitation** and Milestone 5's **river discharge + glacier ice flux** back into `terranova-tectonics::erosion`:
  - **Precipitation-Weighted Fluvial Incision:** Wet windward mountain flanks erode deeply into dendritic valleys; dry leeward rain-shadow flanks remain broad, arid, and steep (Andes/Cascades asymmetry).
  - **Glacial Carving:** High-flux alpine glaciers carve wider U-shaped valleys and coastal **fjords** (reinforcing painted `ShorelineModifier::Fjord` regions).
  - Re-runs hydrology after carving so rivers sit cleanly inside their eroded valleys.

---

### 4. Biome Classification (~18 Physical Biomes + Custom User Biomes)
- Classifies every cell from `(Mean Annual Temp, Warmest/Coldest Month Temp, Annual Precip, Dry-Season Precip, Aridity Index, Elevation, Ice Thickness, River/Wetland Runoff)` into the ~18 `BiomeKind` categories already defined in `terranova-climate/src/lib.rs`, plus user-defined `CustomBiomeDef` entries (e.g., Astride's *Volcanic/Geothermal Fields*, *Mana Conduction Sites*, *Crystal Fields*).

---

### 5. Backward Biome-Constrained Climate Solver (Inverse Climate Modeling)
Allows the user to **paint pre-defined biome areas** (Desert, Rainforest, Temperate, Boreal, Tundra, Savanna, Glacier, Custom, etc.) on the 2D/3D globe and solve the weather system *backwards* to sustain them physically:

- **Target Envelope Mapping:** Each painted biome maps to target physical ranges:
  - `(T_mean_min..T_mean_max, Precip_min..Precip_max, Seasonality, Aridity)`.
- **Mode Selector (`BackwardBiomeMode`):**
  1. **`StrictPhysics`:**
     - Runs iterative boundary-lever optimization adjusting only physically plausible levers (regional offshore SST anomalies, ocean gyre heat-transport weights, planetary greenhouse/albedo offset, surface evapotranspiration efficiency) to minimize biome error without artificial local forcings.
     - Reports exact **Physical Conflict Diagnostics** (e.g., *"Painted Tropical Rainforest at 78°N conflicts with Polar Night insolation; closest physical match is Boreal/Tundra"*).
  2. **`GuidedAssimilation { enforcement: 0.0..1.0 }`:**
     - Combines Stage 1 boundary-lever optimization with Stage 2 minimal smooth variational nudging fields $(\Delta Q_{\text{inv}}(\mathbf{x}), w_{\text{inv}}(\mathbf{x}), \Delta q_{\text{inv}}(\mathbf{x}))$ scaled by `enforcement`.
  3. **`EnforcedBiomes` (`enforcement = 1.0`):**
     - Solves for the minimum-norm smooth physical forcing field required so painted biomes hit their climate targets **while letting the 2-layer GCM PDEs propagate all downstream consequences** (winds, moisture depletion, rain shadows, rivers, and neighboring climates) self-consistently across the rest of the planet.
- **Naturalness / Anomaly Heat Map Overlay:**
  - Displays $|\Delta Q_{\text{inv}}| + |w_{\text{inv}}|$ per cell: green = 100% naturally produced by planet geography/orbit; amber/red = required compensating forcing (helpful for worldbuilders deciding whether to move a mountain range, add a warm ocean current, or write a lore explanation like a geothermal/mana anomaly!).

---

### 6. Milestone 5 Module Architecture & Verification Plan
- **New Modules in `crates/terranova-climate`:**
  - `src/hydrology.rs` — Priority-Flood depression tree, water-balance exorheic/endorheic lake solver, rainfall basin segmentation, Strahler order, seasonal river discharge, and optional river-valley carving.
  - `src/cryosphere.rs` — Surface Mass Balance, Shallow Ice Approximation (SIA) glacier flow, seasonal/perennial sea ice, and ice-albedo feedback.
  - `src/biomes.rs` — Whittaker/Köppen-Geiger classifier (~18 physical + custom biomes) and target climate envelope lookup.
  - `src/inverse.rs` — Two-stage backward biome-constrained climate solver (`StrictPhysics` / `GuidedAssimilation` / `EnforcedBiomes`) + Naturalness Anomaly diagnostics.
- **New UI & Overlays in `terranova-app`:**
  - `PaintBiome` canvas brush (paint target biomes directly onto 2D/3D globe).
  - New map overlays + legend cards: **Biomes**, **Rainfall Basins (Watersheds)**, **Rivers & Lakes**, **Glaciers & Sea Ice**, and **Inverse-Climate Anomaly / Naturalness Map**.
  - Crisp 2D vector rendering of Strahler-scaled **Rivers** and **Lake polygons** on top of terrain/biomes.
- **Planned Unit Tests (Milestones 4 & 5):**
  - Earth-like planet produces 3 overturning cells, trade winds, westerlies, and clear orographic rain shadows behind a north–south mountain barrier.
  - Super-world (`30,614 km`, `32 h`) produces narrower Hadley belts & multi-jet banding vs. 1-cell regime on a small/slow world.
  - Forced updraft creates a local surface low-pressure convergence + precipitation peak; forced downdraft creates a local high-pressure dry dome.
  - Dynamic smooth-random temperature source stays strictly within `[min_temp_c, max_temp_c]` and loops seamlessly at `t = 0.0` and `t = 1.0` when `loop_with_year = true`.
  - Priority-Flood hydrology distinguishes a freshwater spill-point exorheic lake from a closed arid endorheic lake.
  - SIA cryosphere accumulates ice above the ELA, melts below it, and expands ice under winter ring shadows.
  - Backward biome solver converges painted Desert/Rainforest regions toward target precipitation/temperature envelopes and reports zero anomaly where biomes match natural climate.
