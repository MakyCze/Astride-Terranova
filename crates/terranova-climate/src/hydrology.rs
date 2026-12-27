//! Global Hydrology Engine (Milestone 5):
//! - Net seasonal & annual runoff (`P_rain + M_snowmelt - ET`)
//! - Exact Priority-Flood (Barnes et al. 2014) depression filling & spill-rim discovery
//! - Water-balance Exorheic (freshwater spill-point) vs. Endorheic (saline closed-basin / playa) lake solver
//! - Global Rainfall Basins / Watersheds, topological flow accumulation, seasonal river discharge,
//!   exact Strahler stream orders, and optional river-valley carving.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::geology::{GeologyState, RockClass};
use crate::state::AnnualClimate;

fn default_lake_likelihood() -> f32 {
    0.55
}
fn default_min_lake_depth_m() -> f32 {
    20.0
}
fn default_min_lake_cells() -> usize {
    1
}
fn default_mountain_lake_suppression() -> f32 {
    0.65
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HydrologyConfig {
    /// Multiplier on potential evapotranspiration (`0.2..=2.5`, default `1.0`).
    pub evap_scale: f32,
    /// Minimum annual mean river discharge (m³/s) to qualify as a Strahler Order 1 stream
    /// (auto-scaled smoothly for planet size inside the solver).
    pub river_threshold_m3s: f32,
    /// Maximum incision depth (m) when running optional River-Valley Carving.
    pub valley_carve_depth_m: f32,
    /// Whether to preserve current coastlines strictly during valley carving.
    pub preserve_coastline: bool,
    /// Overall lake formation likelihood (`0.0` = none/breach all, `0.55` = Earth-like, `1.0` = maximum lakes).
    #[serde(default = "default_lake_likelihood")]
    pub lake_likelihood: f32,
    /// Minimum depression depth (m) required to form a lake instead of breaching into a river (`0..=250 m`).
    #[serde(default = "default_min_lake_depth_m")]
    pub min_lake_depth_m: f32,
    /// Minimum contiguous hex cells required for a lake (`1..=12`; `2+` eliminates single-hex pits).
    #[serde(default = "default_min_lake_cells")]
    pub min_lake_cells: usize,
    /// Suppresses noisy small alpine/mountain lakes by breaching steep high-relief hollows (`0.0..=1.0`).
    #[serde(default = "default_mountain_lake_suppression")]
    pub mountain_lake_suppression: f32,
}

impl Default for HydrologyConfig {
    fn default() -> Self {
        Self {
            evap_scale: 1.0,
            river_threshold_m3s: 140.0,
            valley_carve_depth_m: 120.0,
            preserve_coastline: true,
            lake_likelihood: default_lake_likelihood(),
            min_lake_depth_m: default_min_lake_depth_m(),
            min_lake_cells: default_min_lake_cells(),
            mountain_lake_suppression: default_mountain_lake_suppression(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LakeKind {
    #[default]
    None,
    /// Fills to its topological spill rim and drains via an outlet river to the ocean.
    FreshwaterExorheic,
    /// Closed arid/semi-arid basin whose equilibrium water surface balances inflow against evaporation.
    SalineEndorheic,
    /// Hyper-arid closed depression (playa / salt pan) with negligible permanent standing water.
    SaltFlatPlaya,
}

impl LakeKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::FreshwaterExorheic => "Freshwater Lake (Exorheic)",
            Self::SalineEndorheic => "Saline Lake (Endorheic)",
            Self::SaltFlatPlaya => "Salt Flat / Playa",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LakeInfo {
    pub id: u32,
    pub kind: LakeKind,
    pub cell_count: usize,
    pub surface_area_km2: f64,
    pub water_level_m: f32,
    pub spill_elevation_m: f32,
    pub max_depth_m: f32,
    pub inflow_m3s: f32,
    pub evap_m3s: f32,
    pub outflow_m3s: f32,
    pub center_unit: DVec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasinInfo {
    pub id: u32,
    pub is_endorheic: bool,
    pub cell_count: usize,
    pub area_km2: f64,
    pub total_discharge_m3s: f32,
    pub outlet_cell: usize,
    pub color_rgb: [u8; 3],
}

/// Complete planetary hydrology, rainfall basin, lake, and seasonal river state on the world mesh.
#[derive(Debug, Clone)]
pub struct HydrologyState {
    pub mesh_level: u8,
    /// Annual net runoff (mm/yr) generated locally at each cell (`>= 0`).
    pub runoff_mm_yr: Vec<f32>,
    /// Annual mean potential evapotranspiration (mm/yr) per cell.
    pub pet_mm_yr: Vec<f32>,
    /// Annual mean river discharge (m³/s) passing through each cell.
    pub discharge_m3s: Vec<f32>,
    /// Seasonal river discharge (m³/s) at 4 orbital quarters (`yf = 0.0, 0.25, 0.50, 0.75`).
    pub seasonal_discharge_m3s: Vec<[f32; 4]>,
    /// Downstream steepest/spill receiver cell index (`u32::MAX` for ocean or endorheic sink).
    pub flow_receiver: Vec<u32>,
    /// Exact Strahler stream order (`0` = overland flow / ocean, `1..=10` = creeks to mega-rivers).
    pub strahler_order: Vec<u8>,
    /// Watershed / Rainfall Basin ID (`0` = ocean).
    pub basin_id: Vec<u32>,
    /// True if cell belongs to a closed (endorheic) drainage basin.
    pub basin_is_endorheic: Vec<bool>,
    /// Lake ID (`0` = not part of any lake).
    pub lake_id: Vec<u32>,
    /// Lake classification per cell.
    pub lake_kind: Vec<LakeKind>,
    /// Standing lake water depth above terrain elevation (m).
    pub lake_depth_m: Vec<f32>,
    pub lakes: Vec<LakeInfo>,
    pub basins: Vec<BasinInfo>,
    pub max_discharge_m3s: f32,
    pub max_strahler: u8,
    pub ocean_basin_count: usize,
    pub endorheic_basin_count: usize,
    pub freshwater_lake_count: usize,
    pub saline_lake_count: usize,
    pub playa_count: usize,
}

impl HydrologyState {
    /// Returns smoothly interpolated seasonal discharge (m³/s) at orbital `year_frac in [0, 1)`.
    #[inline]
    pub fn discharge_at_year_frac(&self, cell: usize, year_frac: f64) -> f32 {
        let q = self.seasonal_discharge_m3s[cell];
        let p = year_frac.rem_euclid(1.0) * 4.0;
        let i0 = (p.floor() as usize) % 4;
        let i1 = (i0 + 1) % 4;
        let t = (p - p.floor()) as f32;
        q[i0] * (1.0 - t) + q[i1] * t
    }
}

#[derive(Clone, Copy)]
struct HeapCell {
    elev: f64,
    idx: usize,
}

impl PartialEq for HeapCell {
    fn eq(&self, other: &Self) -> bool {
        self.elev.to_bits() == other.elev.to_bits() && self.idx == other.idx
    }
}
impl Eq for HeapCell {}
impl PartialOrd for HeapCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Estimates annual Potential Evapotranspiration (mm/yr) from mean air temperature (°C)
/// and net insolation (W/m²) via a calibrated Priestley–Taylor / Thornthwaite relation:
/// ~120 mm/yr at 0°C, ~500 mm/yr at 10°C (London), ~800 mm/yr at 15°C (temperate),
/// ~1,450 mm/yr at 26°C (humid tropics), ~2,050 mm/yr at 30°C sunny desert (Sahara).
#[inline]
pub fn estimate_pet_mm_yr(temp_c: f32, net_insol_w_m2: f32, evap_scale: f32) -> f32 {
    let t_eff = (temp_c + 2.0).max(0.0);
    let therm = 44.0 * t_eff + 0.36 * t_eff * t_eff;
    let rad_fac = (0.52 + 0.48 * (net_insol_w_m2 / 240.0).clamp(0.15, 2.2)).clamp(0.45, 1.75);
    (therm * rad_fac * evap_scale.clamp(0.15, 3.0)).clamp(15.0, 3200.0)
}

#[inline]
fn basin_palette_rgb(id: u32, is_endorheic: bool) -> [u8; 3] {
    let h = ((id.wrapping_mul(137) % 360) as f32) / 360.0;
    let s = if is_endorheic { 0.44 } else { 0.60 };
    let v = if is_endorheic { 0.62 } else { 0.78 - ((id % 3) as f32) * 0.06 };
    let h6 = h * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match i % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

/// Solves global Priority-Flood hydrology, water-balance Exorheic/Endorheic lakes,
/// Rainfall Basins, seasonal & annual river discharge, and Strahler stream orders.
pub fn solve_hydrology(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    cfg: &HydrologyConfig,
) -> HydrologyState {
    solve_hydrology_with_geology(mesh, params, terrain, climate, None, cfg)
}

/// Solves global Priority-Flood hydrology with optional Surface Geology bedrock permeability,
/// karst underground drainage, and evaporite salinity feedback.
pub fn solve_hydrology_with_geology(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    geology: Option<&GeologyState>,
    cfg: &HydrologyConfig,
) -> HydrologyState {
    let n = mesh.cell_count();
    let has_liquid = params.has_surface_liquid() && !climate.sublimation_warning;

    if !has_liquid {
        return HydrologyState {
            mesh_level: mesh.level,
            runoff_mm_yr: vec![0.0; n],
            pet_mm_yr: vec![0.0; n],
            discharge_m3s: vec![0.0; n],
            seasonal_discharge_m3s: vec![[0.0; 4]; n],
            flow_receiver: vec![u32::MAX; n],
            strahler_order: vec![0; n],
            basin_id: vec![0; n],
            basin_is_endorheic: vec![false; n],
            lake_id: vec![0; n],
            lake_kind: vec![LakeKind::None; n],
            lake_depth_m: vec![0.0; n],
            lakes: Vec::new(),
            basins: Vec::new(),
            max_discharge_m3s: 0.0,
            max_strahler: 0,
            ocean_basin_count: 0,
            endorheic_basin_count: 0,
            freshwater_lake_count: 0,
            saline_lake_count: 0,
            playa_count: 0,
        };
    }

    let r_m = params.radius_m();
    let r2_m2 = r_m * r_m;
    // Use 365.25-day Earth-year basis for mm/yr <-> m³/s so PET, Budyko-Turc AET, and lake evaporation
    // stay physically exact on any planet regardless of orbital period (15d TidallyLocked to 1200d Titan)!
    const EARTH_YEAR_DAYS: f32 = 365.25;
    const EARTH_SEC_PER_YEAR: f64 = 365.25 * 86_400.0;
    let freeze_c = params
        .liquid_cycle
        .properties
        .freezing_point_c(params.effective_pressure_bar()) as f32;

    // 1. Sample ALL keyframes (4..=24 evenly spaced across the year) binned into 4 seasonal
    //    quarters so traveling baroclinic storms and monsoons average accurately without dry gaps!
    let n_kf = climate.frame_count().clamp(4, 24);
    let sample_frames: Vec<(usize, _)> = (0..n_kf)
        .map(|k| {
            let yf = k as f64 / n_kf as f64;
            let q = ((yf * 4.0).floor() as usize).min(3);
            (q, climate.resolve_frame_pair(yf))
        })
        .collect();
    let mut q_counts = [0.0_f32; 4];
    for &(q, _) in &sample_frames {
        q_counts[q] += 1.0;
    }

    let cell_hydro: Vec<(f32, f32, [f32; 4])> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !terrain.land_mask[i] {
                return (0.0, 0.0, [0.0; 4]);
            }
            let area_m2 = (mesh.cell_steradians[i] as f64) * r2_m2;
            let p_unit = mesh.pos_dvec3(i);

            let mut s_rain = [0.0_f32; 4];
            let mut s_snow = [0.0_f32; 4];
            let mut s_temp = [0.0_f32; 4];
            let mut s_ins = 0.0_f32;
            for (q, (kf0, kf1, ft)) in &sample_frames {
                let smp = if climate.mesh_level == mesh.level {
                    AnnualClimate::sample_pair_cell(kf0, kf1, *ft, i)
                } else {
                    climate.sample_pair_unit(kf0, kf1, *ft, p_unit)
                };
                let pr_yr = smp.precip_mm_day * EARTH_YEAR_DAYS;
                s_rain[*q] += pr_yr * (1.0 - smp.snow_frac);
                s_snow[*q] += pr_yr * smp.snow_frac;
                s_temp[*q] += smp.air_temp_c;
                s_ins += smp.insolation_net_w_m2 / n_kf as f32;
            }
            for q in 0..4 {
                if q_counts[q] > 0.0 {
                    s_rain[q] /= q_counts[q];
                    s_snow[q] /= q_counts[q];
                    s_temp[q] /= q_counts[q];
                }
            }
            let mean_t = 0.25 * (s_temp[0] + s_temp[1] + s_temp[2] + s_temp[3]);
            let ann_p = 0.25 * (0..4).map(|q| s_rain[q] + s_snow[q]).sum::<f32>();
            let ann_snow = 0.25 * (s_snow[0] + s_snow[1] + s_snow[2] + s_snow[3]);
            let pet = estimate_pet_mm_yr(mean_t, s_ins, cfg.evap_scale);

            // Budyko-Turc actual evapotranspiration AET = P / (1 + (P / PET)^2.2)^(1/2.2)
            let aet = if ann_p > 1e-3 {
                ann_p / (1.0 + (ann_p / pet.max(1.0)).powf(2.2)).powf(1.0 / 2.2)
            } else {
                0.0
            };
            // Permanent deep-freeze glacier cells hold back part of snow as ice rather than instant liquid runoff
            let warm_max = s_temp[0].max(s_temp[1]).max(s_temp[2]).max(s_temp[3]);
            let melt_frac = ((warm_max - (freeze_c - 4.0)) / 8.0).clamp(0.15, 1.0);
            let geo_runoff_mult = if let Some(geo) = geology {
                if i < geo.rock_class.len() {
                    match geo.rock_class[i] {
                        RockClass::Granite
                        | RockClass::CratonShield
                        | RockClass::Gneiss
                        | RockClass::Greenstone
                        | RockClass::Ophiolite => 1.14,
                        RockClass::Basalt
                        | RockClass::AndesiteRhyolite
                        | RockClass::SlateSchist
                        | RockClass::Shale => 1.08,
                        RockClass::Limestone => {
                            // Humid karst sinks surface runoff into underground caverns
                            (1.0 - 0.34 * geo.solubility[i].clamp(0.0, 1.0)).clamp(0.62, 1.0)
                        }
                        RockClass::Sandstone => 0.86,
                        RockClass::YoungSediment => {
                            if geo.is_erg.get(i).copied().unwrap_or(false) {
                                0.68
                            } else {
                                0.92
                            }
                        }
                        RockClass::EvaporiteSalt => 0.78,
                        RockClass::OceanFloor => 1.0,
                    }
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let ann_runoff_mm = ((ann_p - aet).max(0.0)
                * (0.35 + 0.65 * melt_frac)
                * geo_runoff_mult)
                .max(0.0);

            // Distribute snowmelt into the warmest quarters (spring/summer freshet!)
            let mut melt_w = [0.0_f32; 4];
            let mut melt_sum = 0.0_f32;
            for q in 0..4 {
                let w = (s_temp[q] - (freeze_c - 2.0)).max(0.0);
                melt_w[q] = w;
                melt_sum += w;
            }
            let mut q_local = [0.0_f32; 4];
            let mut raw_q_sum = 0.0_f32;
            for q in 0..4 {
                let snow_rel = if melt_sum > 1e-3 {
                    ann_snow * 4.0 * (melt_w[q] / melt_sum) * melt_frac
                } else {
                    ann_snow * 0.25
                };
                let pet_q = estimate_pet_mm_yr(s_temp[q], s_ins, cfg.evap_scale);
                let avail = s_rain[q] + snow_rel;
                let rq = (avail - pet_q * 0.52).max(avail * 0.08);
                q_local[q] = rq;
                raw_q_sum += rq;
            }
            // Normalize seasonal runoff so mean(q_local) == ann_runoff_mm exactly!
            let mm_yr_to_m3s = (area_m2 * 0.001 / EARTH_SEC_PER_YEAR) as f32;
            if raw_q_sum > 1e-4 {
                let scale = (ann_runoff_mm * 4.0 / raw_q_sum) * mm_yr_to_m3s;
                for v in &mut q_local {
                    *v *= scale;
                }
            } else {
                let v = ann_runoff_mm * mm_yr_to_m3s;
                q_local = [v; 4];
            }
            (ann_runoff_mm, pet, q_local)
        })
        .collect();

    let mut runoff_mm_yr = Vec::with_capacity(n);
    let mut pet_mm_yr = Vec::with_capacity(n);
    let mut local_q_m3s = Vec::with_capacity(n);
    let mut local_q_seas = Vec::with_capacity(n);
    for (r, p, qs) in cell_hydro {
        runoff_mm_yr.push(r);
        pet_mm_yr.push(p);
        local_q_m3s.push(0.25 * (qs[0] + qs[1] + qs[2] + qs[3]));
        local_q_seas.push(qs);
    }

    // 2. Exact Priority-Flood (Barnes et al. 2014) from ocean cells inward!
    // Uses f64 elevation with a fixed tiny per-hop epsilon (1e-6 m) so high plateaus (>2048 m)
    // never lose f32 ULP precision and high-res L8–L10 meshes never accumulate phantom lakes.
    let mut visited = vec![false; n];
    let mut filled_elev: Vec<f64> = terrain.elevation_m.iter().map(|&e| e as f64).collect();
    let mut pf_receiver = vec![u32::MAX; n];
    let mut heap = BinaryHeap::with_capacity(n / 2 + 64);

    for i in 0..n {
        if !terrain.land_mask[i] {
            visited[i] = true;
            heap.push(HeapCell {
                elev: terrain.elevation_m[i] as f64,
                idx: i,
            });
        }
    }
    // Safety for 100% land planets (zero ocean cells): seed lowest boundary pit
    if heap.is_empty() && n > 0 {
        let mut min_i = 0usize;
        for i in 1..n {
            if terrain.elevation_m[i] < terrain.elevation_m[min_i] {
                min_i = i;
            }
        }
        visited[min_i] = true;
        heap.push(HeapCell {
            elev: terrain.elevation_m[min_i] as f64,
            idx: min_i,
        });
    }

    while let Some(HeapCell { elev: cur_e, idx: u }) = heap.pop() {
        for &nb in mesh.cell_neighbors(u) {
            let v = nb as usize;
            if visited[v] {
                continue;
            }
            visited[v] = true;
            if !terrain.land_mask[v] {
                continue;
            }
            let ev = terrain.elevation_m[v] as f64;
            if ev <= cur_e {
                // Cell `v` sits inside a topological depression spilling out through `u`!
                let fill_e = cur_e + 1e-6_f64;
                filled_elev[v] = fill_e;
                pf_receiver[v] = u as u32;
                heap.push(HeapCell {
                    elev: fill_e,
                    idx: v,
                });
            } else {
                filled_elev[v] = ev;
                pf_receiver[v] = u as u32;
                heap.push(HeapCell { elev: ev, idx: v });
            }
        }
    }

    // Refine receivers on non-depression slopes to true steepest descent on `filled_elev`
    let mut flow_receiver = vec![u32::MAX; n];
    for i in 0..n {
        if !terrain.land_mask[i] {
            continue;
        }
        let fi = filled_elev[i];
        let mut best = pf_receiver[i];
        let mut best_e = if best != u32::MAX {
            filled_elev[best as usize]
        } else {
            fi
        };
        for &nb in mesh.cell_neighbors(i) {
            let nbi = nb as usize;
            let fn_e = filled_elev[nbi];
            if fn_e < best_e {
                best_e = fn_e;
                best = nb;
            }
        }
        flow_receiver[i] = best;
    }

    // 3. Segment connected depressions (`filled_elev - raw_elev > 1.5 m`) and solve Water-Balance Lakes!
    let mut dep_id = vec![0u32; n];
    let mut dep_cells: Vec<Vec<usize>> = Vec::new();
    let mut dep_spill_elev: Vec<f32> = Vec::new();
    let mut queue = VecDeque::new();

    for i in 0..n {
        if !terrain.land_mask[i] || dep_id[i] != 0 {
            continue;
        }
        if filled_elev[i] - (terrain.elevation_m[i] as f64) <= 1.5 {
            continue;
        }
        let id = (dep_cells.len() + 1) as u32;
        let mut cells = Vec::new();
        let mut spill_e = filled_elev[i];
        dep_id[i] = id;
        queue.push_back(i);
        while let Some(u) = queue.pop_front() {
            cells.push(u);
            if filled_elev[u] < spill_e {
                spill_e = filled_elev[u];
            }
            for &nb in mesh.cell_neighbors(u) {
                let v = nb as usize;
                if terrain.land_mask[v]
                    && dep_id[v] == 0
                    && filled_elev[v] - (terrain.elevation_m[v] as f64) > 1.5
                {
                    dep_id[v] = id;
                    queue.push_back(v);
                }
            }
        }
        dep_cells.push(cells);
        dep_spill_elev.push(spill_e as f32);
    }

    // Topological sort of all land cells from highest `filled_elev` to lowest
    let mut land_order: Vec<usize> = (0..n).filter(|&i| terrain.land_mask[i]).collect();
    land_order.sort_unstable_by(|&a, &b| filled_elev[b].total_cmp(&filled_elev[a]));

    // Pass 1 Accumulation: compute total watershed inflow into each depression, and locate each
    // depression's downstream spill outlet cell so chained exorheic lakes cascade accurately!
    let mut q_pass1 = local_q_m3s.clone();
    let mut dep_inflow_m3s = vec![0.0_f32; dep_cells.len()];
    let mut dep_outlet_cell = vec![u32::MAX; dep_cells.len()];
    let mut dep_outlet_elev = vec![f64::INFINITY; dep_cells.len()];
    for &i in &land_order {
        let di = dep_id[i];
        let r = flow_receiver[i];
        if r == u32::MAX {
            continue;
        }
        let ri = r as usize;
        let dr = dep_id[ri];
        if di == 0 && dr != 0 {
            // River entering depression `dr` from outside catchment!
            dep_inflow_m3s[(dr - 1) as usize] += q_pass1[i];
        } else if di != 0 {
            // Direct local rainfall/runoff onto depression cell itself
            dep_inflow_m3s[(di - 1) as usize] += local_q_m3s[i];
            if dr != di && filled_elev[i] < dep_outlet_elev[(di - 1) as usize] {
                dep_outlet_elev[(di - 1) as usize] = filled_elev[i];
                dep_outlet_cell[(di - 1) as usize] = r;
            }
        }
        if terrain.land_mask[ri] && dr == 0 && di == 0 {
            q_pass1[ri] += q_pass1[i];
        }
    }

    // Solve depressions in descending spill-elevation order so upstream exorheic lake outflow
    // cascades cleanly into downstream lakes (e.g. Great Lakes chain)!
    let mut dep_order: Vec<usize> = (0..dep_cells.len()).collect();
    dep_order.sort_unstable_by(|&a, &b| dep_spill_elev[b].total_cmp(&dep_spill_elev[a]));

    // Solve Water Balance per Depression: Exorheic Freshwater vs. Endorheic Saline vs. Salt Playa!
    let mut lake_id = vec![0u32; n];
    let mut lake_kind = vec![LakeKind::None; n];
    let mut lake_depth_m = vec![0.0_f32; n];
    let mut lakes = Vec::new();
    let mut endorheic_dep = vec![false; dep_cells.len()];
    let mut dep_evap_loss_m3s = vec![0.0_f32; dep_cells.len()];

    for d_idx in dep_order {
        let cells = &dep_cells[d_idx];
        let spill_e = dep_spill_elev[d_idx];
        let q_in = dep_inflow_m3s[d_idx];

        // Sort depression cells from deepest pit upward to integrate exact lake area & evaporation curve!
        let mut sorted = cells.clone();
        sorted.sort_unstable_by(|&a, &b| terrain.elevation_m[a].total_cmp(&terrain.elevation_m[b]));

        let mut total_spill_evap_m3s = 0.0_f64;
        let mut total_spill_area_km2 = 0.0_f64;
        let mut cell_evaps: Vec<f64> = Vec::with_capacity(sorted.len());
        let mut cell_areas_km2: Vec<f64> = Vec::with_capacity(sorted.len());
        for &c in &sorted {
            let area_m2 = (mesh.cell_steradians[c] as f64) * r2_m2;
            // Open-water lake evaporation ≈ 1.10 * PET (mm per 365.25-day Earth year -> m³/s)
            let evap_m3s = (pet_mm_yr[c] as f64 * 1.10 * 0.001 * area_m2) / EARTH_SEC_PER_YEAR;
            cell_evaps.push(evap_m3s);
            cell_areas_km2.push(area_m2 * 1e-6);
            total_spill_evap_m3s += evap_m3s;
            total_spill_area_km2 += area_m2 * 1e-6;
        }

        let min_pit = sorted[0];
        let min_pit_e = terrain.elevation_m[min_pit];
        let max_pit_depth_m = (spill_e - min_pit_e).max(0.0);

        // Evaluate Lake Likelihood, Min Depth, Min Cells & Mountain Slope Breaching:
        // Steep noisy mountain hollows breach their rim into rivers instead of ponding into giant hex lakes!
        let likelihood = cfg.lake_likelihood.clamp(0.0, 1.0);
        if likelihood <= 0.001 || sorted.len() < cfg.min_lake_cells.max(1) {
            // Breach directly into downstream river flow
            if q_in > 1.0 {
                let mut cur = dep_outlet_cell[d_idx];
                let mut hops = 0usize;
                while cur != u32::MAX && hops < n {
                    hops += 1;
                    let ci = cur as usize;
                    if !terrain.land_mask[ci] {
                        break;
                    }
                    let d_next = dep_id[ci];
                    if d_next != 0 && d_next != (d_idx as u32 + 1) {
                        dep_inflow_m3s[(d_next - 1) as usize] += q_in;
                        break;
                    }
                    cur = flow_receiver[ci];
                }
            }
            continue;
        }

        // Measure local mountain steepness/elevation around the pit to suppress small noisy alpine pits
        let mut local_relief_m = 0.0_f32;
        for &nb in mesh.cell_neighbors(min_pit) {
            let dh = (terrain.elevation_m[nb as usize] - min_pit_e).abs();
            local_relief_m = local_relief_m.max(dh);
        }
        let sea_lvl = params.sea_level_m as f32;
        let mtn_elev_fac = ((min_pit_e - (sea_lvl + 700.0)) / 2400.0).clamp(0.0, 1.0);
        let steep_fac = ((local_relief_m - 220.0) / 1400.0).clamp(0.0, 1.0);
        let mtn_penalty = cfg.mountain_lake_suppression.clamp(0.0, 1.0)
            * (0.55 * mtn_elev_fac + 0.65 * steep_fac).clamp(0.0, 1.0);

        // Likelihood scales required depth (at 0.55 -> 1.0x; at 0.15 -> 3.0x; at 1.0 -> 0.35x)
        let like_depth_mult = (1.65 - 1.30 * likelihood).max(0.25);
        // Single-cell mountain hollows need much deeper basins to survive breaching; broad basins survive easily
        let size_relief_factor = 1.0 / (sorted.len() as f32).sqrt();
        let effective_min_depth_m = cfg.min_lake_depth_m.max(0.0) * like_depth_mult
            + mtn_penalty * 260.0 * size_relief_factor;

        if max_pit_depth_m < effective_min_depth_m {
            // Shallow or steep mountain hollow breaches cleanly into an outflow river!
            if q_in > 1.0 {
                let mut cur = dep_outlet_cell[d_idx];
                let mut hops = 0usize;
                while cur != u32::MAX && hops < n {
                    hops += 1;
                    let ci = cur as usize;
                    if !terrain.land_mask[ci] {
                        break;
                    }
                    let d_next = dep_id[ci];
                    if d_next != 0 && d_next != (d_idx as u32 + 1) {
                        dep_inflow_m3s[(d_next - 1) as usize] += q_in;
                        break;
                    }
                    cur = flow_receiver[ci];
                }
            }
            continue;
        }

        if q_in as f64 >= total_spill_evap_m3s && sorted.len() >= 1 {
            // FRESHWATER EXORHEIC LAKE! Fills to spill point and overflows downstream.
            let lid = (lakes.len() + 1) as u32;
            let mut center = DVec3::ZERO;
            let mut max_d = 0.0_f32;
            for &c in &sorted {
                let d = (spill_e - terrain.elevation_m[c]).max(0.5);
                lake_id[c] = lid;
                lake_kind[c] = LakeKind::FreshwaterExorheic;
                lake_depth_m[c] = d;
                max_d = max_d.max(d);
                center += mesh.pos_dvec3(c);
            }
            let outflow = (q_in - total_spill_evap_m3s as f32).max(0.0);
            dep_evap_loss_m3s[d_idx] = total_spill_evap_m3s as f32;
            // Propagate outflow downstream until ocean or next lower depression!
            if outflow > 1.0 {
                let mut cur = dep_outlet_cell[d_idx];
                let mut hops = 0usize;
                while cur != u32::MAX && hops < n {
                    hops += 1;
                    let ci = cur as usize;
                    if !terrain.land_mask[ci] {
                        break;
                    }
                    let d_next = dep_id[ci];
                    if d_next != 0 && d_next != (d_idx as u32 + 1) {
                        dep_inflow_m3s[(d_next - 1) as usize] += outflow;
                        break;
                    }
                    cur = flow_receiver[ci];
                }
            }
            lakes.push(LakeInfo {
                id: lid,
                kind: LakeKind::FreshwaterExorheic,
                cell_count: sorted.len(),
                surface_area_km2: total_spill_area_km2,
                water_level_m: spill_e,
                spill_elevation_m: spill_e,
                max_depth_m: max_d,
                inflow_m3s: q_in,
                evap_m3s: total_spill_evap_m3s as f32,
                outflow_m3s: outflow,
                center_unit: center.normalize_or_zero(),
            });
        } else {
            // CLOSED ENDORHEIC BASIN! Reroute depression cells inward to lowest pit (sink = u32::MAX)
            // using a local Priority-Flood restricted to this connected depression so every receiver
            // is strictly an adjacent neighbor along a cycle-free downhill spanning tree!
            endorheic_dep[d_idx] = true;
            let target_dep = d_idx as u32 + 1;
            for &c in &sorted {
                flow_receiver[c] = u32::MAX;
            }
            let mut local_heap = BinaryHeap::with_capacity(sorted.len());
            local_heap.push(HeapCell {
                elev: terrain.elevation_m[min_pit] as f64,
                idx: min_pit,
            });
            while let Some(HeapCell { elev: ce, idx: u }) = local_heap.pop() {
                for &nb in mesh.cell_neighbors(u) {
                    let v = nb as usize;
                    if v == min_pit || dep_id[v] != target_dep || flow_receiver[v] != u32::MAX {
                        continue;
                    }
                    flow_receiver[v] = u as u32;
                    let ev = (terrain.elevation_m[v] as f64).max(ce + 1e-6_f64);
                    local_heap.push(HeapCell { elev: ev, idx: v });
                }
            }

            // Solve exact equilibrium water surface where cumulative lake evaporation == q_in!
            let mut cum_evap = 0.0_f64;
            let mut eq_count = 0usize;
            for (k, &ev) in cell_evaps.iter().enumerate() {
                if cum_evap + ev * 0.5 <= q_in as f64 {
                    cum_evap += ev;
                    eq_count = k + 1;
                } else {
                    break;
                }
            }

            if eq_count > 0 && q_in as f64 >= total_spill_evap_m3s * 0.025 {
                // SALINE ENDORHEIC LAKE (e.g., Caspian Sea, Dead Sea, Great Salt Lake!)
                let lid = (lakes.len() + 1) as u32;
                let top_cell = sorted[eq_count - 1];
                let eq_lvl = (terrain.elevation_m[top_cell] + 2.0).min(spill_e - 0.5);
                let mut center = DVec3::ZERO;
                let mut max_d = 0.0_f32;
                let mut area_km2 = 0.0_f64;
                for k in 0..eq_count {
                    let c = sorted[k];
                    let d = (eq_lvl - terrain.elevation_m[c]).max(0.5);
                    lake_id[c] = lid;
                    lake_kind[c] = LakeKind::SalineEndorheic;
                    lake_depth_m[c] = d;
                    max_d = max_d.max(d);
                    area_km2 += cell_areas_km2[k];
                    center += mesh.pos_dvec3(c);
                }
                lakes.push(LakeInfo {
                    id: lid,
                    kind: LakeKind::SalineEndorheic,
                    cell_count: eq_count,
                    surface_area_km2: area_km2,
                    water_level_m: eq_lvl,
                    spill_elevation_m: spill_e,
                    max_depth_m: max_d,
                    inflow_m3s: q_in,
                    evap_m3s: q_in,
                    outflow_m3s: 0.0,
                    center_unit: center.normalize_or_zero(),
                });
            } else if sorted.len() >= 2 {
                // HYPER-ARID SALT FLAT / PLAYA (dry closed basin floor)
                let lid = (lakes.len() + 1) as u32;
                let playa_n = (sorted.len() / 4).max(1).min(sorted.len());
                let mut center = DVec3::ZERO;
                let mut area_km2 = 0.0_f64;
                for k in 0..playa_n {
                    let c = sorted[k];
                    lake_id[c] = lid;
                    lake_kind[c] = LakeKind::SaltFlatPlaya;
                    lake_depth_m[c] = 0.0;
                    area_km2 += cell_areas_km2[k];
                    center += mesh.pos_dvec3(c);
                }
                lakes.push(LakeInfo {
                    id: lid,
                    kind: LakeKind::SaltFlatPlaya,
                    cell_count: playa_n,
                    surface_area_km2: area_km2,
                    water_level_m: min_pit_e,
                    spill_elevation_m: spill_e,
                    max_depth_m: 0.0,
                    inflow_m3s: q_in,
                    evap_m3s: q_in,
                    outflow_m3s: 0.0,
                    center_unit: center.normalize_or_zero(),
                });
            }
        }
    }

    // 4. Final Topological Sort & Discharge Accumulation (accounting for lake evaporation & endorheic sinks!)
    // Use Kahn's in-degree topological order on `flow_receiver` so rerouted endorheic pits are 100% cycle-free!
    let mut in_deg = vec![0u32; n];
    for i in 0..n {
        if !terrain.land_mask[i] {
            continue;
        }
        let r = flow_receiver[i];
        if r != u32::MAX && terrain.land_mask[r as usize] {
            in_deg[r as usize] += 1;
        }
    }
    let mut kahn = VecDeque::new();
    for i in 0..n {
        if terrain.land_mask[i] && in_deg[i] == 0 {
            kahn.push_back(i);
        }
    }

    let mut topo_order = Vec::with_capacity(land_order.len());
    while let Some(u) = kahn.pop_front() {
        topo_order.push(u);
        let r = flow_receiver[u];
        if r != u32::MAX && terrain.land_mask[r as usize] {
            let ri = r as usize;
            in_deg[ri] = in_deg[ri].saturating_sub(1);
            if in_deg[ri] == 0 {
                kahn.push_back(ri);
            }
        }
    }

    let mut discharge_m3s = local_q_m3s;
    let mut seasonal_discharge_m3s = local_q_seas;

    // Account for lake surface evaporation on freshwater exorheic lake cells
    for i in 0..n {
        if lake_kind[i] == LakeKind::FreshwaterExorheic {
            let area_m2 = (mesh.cell_steradians[i] as f64) * r2_m2;
            let evap_c =
                ((pet_mm_yr[i] as f64 * 1.15 * 0.001 * area_m2) / EARTH_SEC_PER_YEAR) as f32;
            discharge_m3s[i] = (discharge_m3s[i] - evap_c * 0.5).max(0.0);
        }
    }

    for &u in &topo_order {
        let r = flow_receiver[u];
        if r != u32::MAX && terrain.land_mask[r as usize] {
            let ri = r as usize;
            discharge_m3s[ri] += discharge_m3s[u];
            for q in 0..4 {
                seasonal_discharge_m3s[ri][q] += seasonal_discharge_m3s[u][q];
            }
        }
    }

    // 5. Exact Strahler Stream Order (`1..=10`)!
    // Auto-scale threshold smoothly for planet diameter & mesh resolution
    let planet_area_ratio = ((params.diameter_km / 12_742.0).powi(2)).clamp(0.005, 20.0) as f32;
    let cell_scale = (40_962.0 / n.max(1) as f32).powf(0.45).clamp(0.20, 3.0);
    let q_thresh = (cfg.river_threshold_m3s.max(5.0) * planet_area_ratio.sqrt() * cell_scale).max(5.0);

    let mut max_in_order = vec![0u8; n];
    let mut count_max_order = vec![0u16; n];
    let mut strahler_order = vec![0u8; n];
    let mut max_discharge_m3s = 0.0_f32;
    let mut max_strahler = 0u8;

    for &u in &topo_order {
        let q = discharge_m3s[u];
        if q > max_discharge_m3s {
            max_discharge_m3s = q;
        }
        let ord = if max_in_order[u] > 0 {
            if count_max_order[u] >= 2 {
                (max_in_order[u] + 1).min(10)
            } else {
                max_in_order[u]
            }
        } else if q >= q_thresh {
            1
        } else {
            0
        };
        strahler_order[u] = ord;
        if ord > max_strahler {
            max_strahler = ord;
        }
        if ord > 0 {
            let r = flow_receiver[u];
            if r != u32::MAX && terrain.land_mask[r as usize] {
                let ri = r as usize;
                if ord > max_in_order[ri] {
                    max_in_order[ri] = ord;
                    count_max_order[ri] = 1;
                } else if ord == max_in_order[ri] {
                    count_max_order[ri] = count_max_order[ri].saturating_add(1);
                }
            }
        }
    }

    // 6. Global Rainfall Basins / Watersheds (back-propagate from every coastal mouth & endorheic sink!)
    let mut basin_id = vec![0u32; n];
    let mut basin_is_endorheic = vec![false; n];
    let mut basin_outlet: HashMap<u32, (usize, bool)> = HashMap::new();
    let mut next_bid = 1u32;

    for &u in topo_order.iter().rev() {
        let r = flow_receiver[u];
        if r == u32::MAX || !terrain.land_mask[r as usize] {
            let is_endo = r == u32::MAX
                || (dep_id[u] != 0 && endorheic_dep[(dep_id[u] - 1) as usize]);
            let bid = next_bid;
            next_bid += 1;
            basin_id[u] = bid;
            basin_is_endorheic[u] = is_endo;
            basin_outlet.insert(bid, (u, is_endo));
        } else {
            let ri = r as usize;
            basin_id[u] = basin_id[ri];
            basin_is_endorheic[u] = basin_is_endorheic[ri];
        }
    }

    // Aggregate top BasinInfo summaries
    let mut b_stats: HashMap<u32, (usize, f64, f32)> = HashMap::new();
    for i in 0..n {
        let bid = basin_id[i];
        if bid == 0 {
            continue;
        }
        let area_km2 = (mesh.cell_steradians[i] as f64) * r2_m2 * 1e-6;
        let e = b_stats.entry(bid).or_insert((0, 0.0, 0.0));
        e.0 += 1;
        e.1 += area_km2;
        if discharge_m3s[i] > e.2 {
            e.2 = discharge_m3s[i];
        }
    }

    let mut basins: Vec<BasinInfo> = b_stats
        .into_iter()
        .map(|(id, (cell_count, area_km2, total_discharge_m3s))| {
            let (outlet_cell, is_endorheic) = basin_outlet.get(&id).copied().unwrap_or((0, false));
            BasinInfo {
                id,
                is_endorheic,
                cell_count,
                area_km2,
                total_discharge_m3s,
                outlet_cell,
                color_rgb: basin_palette_rgb(id, is_endorheic),
            }
        })
        .collect();
    basins.sort_by(|a, b| b.area_km2.total_cmp(&a.area_km2));

    let min_basin_km2 = (1_200.0 * (params.diameter_km / 12_742.0).powi(2)).clamp(25.0, 25_000.0);
    let ocean_basin_count = basins
        .iter()
        .filter(|b| !b.is_endorheic && b.cell_count >= 3 && b.area_km2 >= min_basin_km2)
        .count();
    let endorheic_basin_count = basins
        .iter()
        .filter(|b| b.is_endorheic && b.cell_count >= 2 && b.area_km2 >= min_basin_km2 * 0.5)
        .count();
    let freshwater_lake_count = lakes
        .iter()
        .filter(|l| l.kind == LakeKind::FreshwaterExorheic)
        .count();
    let saline_lake_count = lakes
        .iter()
        .filter(|l| l.kind == LakeKind::SalineEndorheic)
        .count();
    let playa_count = lakes
        .iter()
        .filter(|l| l.kind == LakeKind::SaltFlatPlaya)
        .count();

    lakes.sort_by(|a, b| b.surface_area_km2.total_cmp(&a.surface_area_km2));

    let _ = dep_evap_loss_m3s;

    HydrologyState {
        mesh_level: mesh.level,
        runoff_mm_yr,
        pet_mm_yr,
        discharge_m3s,
        seasonal_discharge_m3s,
        flow_receiver,
        strahler_order,
        basin_id,
        basin_is_endorheic,
        lake_id,
        lake_kind,
        lake_depth_m,
        lakes,
        basins,
        max_discharge_m3s,
        max_strahler,
        ocean_basin_count,
        endorheic_basin_count,
        freshwater_lake_count,
        saline_lake_count,
        playa_count,
    }
}

/// Smoothly carves high-order river valleys into `terrain.elevation_m` so exported heightmaps
/// and 3D views exhibit realistic river valleys & canyons, then returns refreshed `HydrologyState`.
pub fn carve_river_valleys(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    climate: &AnnualClimate,
    hydro: &HydrologyState,
    cfg: &HydrologyConfig,
) -> HydrologyState {
    let n = mesh.cell_count();
    let sea_lvl = params.sea_level_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let max_el = params.max_elevation_m as f32;
    let max_cut = cfg.valley_carve_depth_m.clamp(5.0, 1200.0);
    let q_ref = (hydro.max_discharge_m3s * 0.08).max(cfg.river_threshold_m3s * 2.0);

    let mut carve = vec![0.0_f32; n];
    for i in 0..n {
        if !terrain.land_mask[i] || hydro.strahler_order[i] == 0 || hydro.lake_id[i] != 0 {
            continue;
        }
        let q = hydro.discharge_m3s[i];
        let strength = ((1.0 + q / q_ref).ln() / 3.2).clamp(0.0, 1.0);
        let order_w = (hydro.strahler_order[i] as f32 / hydro.max_strahler.max(2) as f32).clamp(0.2, 1.0);
        carve[i] = max_cut * strength * (0.45 + 0.55 * order_w);
    }

    // Gentle valley-wall widening (1 neighbor ring receives 35% of channel cut for realistic V-troughs!)
    let mut final_cut = carve.clone();
    for i in 0..n {
        if !terrain.land_mask[i] || carve[i] <= 0.5 {
            continue;
        }
        let bank_cut = carve[i] * 0.35;
        for &nb in mesh.cell_neighbors(i) {
            let nbi = nb as usize;
            if terrain.land_mask[nbi] && hydro.lake_id[nbi] == 0 && bank_cut > final_cut[nbi] {
                final_cut[nbi] = bank_cut;
            }
        }
    }

    for i in 0..n {
        if final_cut[i] <= 0.1 || !terrain.land_mask[i] {
            continue;
        }
        let mut next = (terrain.elevation_m[i] - final_cut[i]).clamp(min_bath, max_el);
        if cfg.preserve_coastline {
            let floor = if terrain.elevation_m[i] < sea_lvl {
                min_dry.min(terrain.elevation_m[i])
            } else {
                (sea_lvl + 4.0).min(terrain.elevation_m[i])
            };
            next = next.max(floor);
        }
        terrain.elevation_m[i] = next;
    }

    terrain.two_tone_mode = false;
    solve_hydrology(mesh, params, terrain, climate, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ClimateForcingConfig, ClimateResolutionStrategy, ClimateSimConfig, simulate_annual_climate,
    };
    use terranova_core::{OrbitalSystem, lat_lon_from_unit};

    #[test]
    fn priority_flood_distinguishes_freshwater_exorheic_and_saline_endorheic_lakes() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2500.0);

        // Build a continent with a north-south watershed divide at lon = 20° and TWO crater depressions:
        // 1) Humid western crater (lon ~ 0°, lat ~ 0°) -> fills & overflows as Freshwater Exorheic Lake!
        // 2) Arid eastern crater (lon ~ 42°, lat ~ 26°) -> evaporates to Saline Endorheic Lake / Playa!
        for i in 0..mesh.cell_count() {
            let (lat, lon) = lat_lon_from_unit(mesh.pos_dvec3(i));
            let lat_d = lat.to_degrees();
            let lon_d = lon.to_degrees();
            if lat_d.abs() < 42.0 && lon_d > -35.0 && lon_d < 70.0 {
                terrain.land_mask[i] = true;
                // Gentle watershed ridge along lon = 20° + seaward slope so western rain drains west,
                // not across a flat tabletop into the eastern arid crater!
                let divide = (320.0 * (1.0 - ((lon_d - 20.0).abs() / 16.0).min(1.0))) as f32;
                let coast_slope = ((42.0 - lat_d.abs()) * 4.0) as f32;
                let mut el = 820.0 + divide + coast_slope;
                let d_wet = ((lat_d - 0.0).powi(2) + (lon_d - 0.0).powi(2)).sqrt();
                let d_dry = ((lat_d - 26.0).powi(2) + (lon_d - 42.0).powi(2)).sqrt();
                if d_wet < 11.0 {
                    el -= ((11.0 - d_wet) * 55.0) as f32;
                }
                if d_dry < 12.0 {
                    el -= ((12.0 - d_dry) * 58.0) as f32;
                }
                terrain.elevation_m[i] = el;
            }
        }

        // Fast climate with moisture scaled cleanly
        let clim_cfg = ClimateSimConfig {
            keyframe_count: 6,
            sim_level: 4,
            strategy: ClimateResolutionStrategy::FullNativeGcm,
            spinup_years: 1,
            ..Default::default()
        };
        let mut clim = simulate_annual_climate(
            &mesh,
            &terrain,
            &params,
            &orbit,
            &ClimateForcingConfig::default(),
            &clim_cfg,
        );

        // Make crater 1 unambiguously humid (3000 mm/yr, cool 12°C) and crater 2 hyper-arid (80 mm/yr, hot 35°C)
        // to test exact Priority-Flood water-balance classification deterministically!
        let mut modded_kfs = Vec::new();
        for kf_arc in &clim.keyframes {
            let mut kf = (**kf_arc).clone();
            for i in 0..mesh.cell_count() {
                let (_lat, lon) = lat_lon_from_unit(mesh.pos_dvec3(i));
                let lon_d = lon.to_degrees();
                if lon_d < 20.0 {
                    kf.precip_q[i] = (9.5 * 100.0) as u16; // ~3,460 mm/yr humid
                    kf.air_temp_q[i] = (12.0 * 100.0) as i16;
                } else {
                    kf.precip_q[i] = (0.18 * 100.0) as u16; // ~65 mm/yr hyper-arid
                    kf.air_temp_q[i] = (35.0 * 100.0) as i16;
                }
            }
            modded_kfs.push(std::sync::Arc::new(kf));
        }
        clim.keyframes = modded_kfs;

        let hydro = solve_hydrology(&mesh, &params, &terrain, &clim, &HydrologyConfig::default());
        assert!(
            hydro.freshwater_lake_count >= 1,
            "Humid crater must form a Freshwater Exorheic Lake! lakes={:?}",
            hydro.lakes
        );
        assert!(
            hydro.saline_lake_count + hydro.playa_count >= 1,
            "Arid crater must form a Saline Endorheic Lake or Playa! lakes={:?}",
            hydro.lakes
        );
        assert!(hydro.max_strahler >= 1 && hydro.max_discharge_m3s > 100.0);
        assert!(hydro.ocean_basin_count >= 1 && hydro.endorheic_basin_count >= 1);
    }
}
