//! Geological-timescale terrain erosion on the geodesic spherical mesh:
//! - Analytical one-pass Stream-Power fluvial carving (Tzathas, Gailleton, Steer & Cordonnier,
//!   Eurographics 2024) with priority-flood flat routing & Leopold–Maddock hydraulic valley width
//! - Climate-coupled fluvial & SIA glacial U-valley/fjord carving
//! - Parallel thermal / talus slope diffusion smoothing over-steep cliffs into realistic flanks

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier};

/// Configuration for one-pass analytical stream-power fluvial carving (Eurographics 2024).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticalCarveConfig {
    /// Effective geological carving duration in Myr (`0.5..=25.0`, default `6.0`).
    pub time_myr: f32,
    /// Drainage-area exponent `m` in `a(s) = k * A^m` (`0.35..=0.60`, default `0.45`).
    pub area_exponent_m: f32,
    /// Wave speed constant `k` at 1 km² drainage in km/Myr (default `1.25`).
    pub erodibility_k: f32,
    /// Reference valley width in km at `10,000 km²` drainage (Leopold–Maddock scaling, default `18.0`).
    pub valley_width_km: f32,
    /// Valley-side widening transfer (`0.0..=0.8`, default `0.38`) carving V-flanks into adjacent cells.
    pub valley_sides: f32,
    /// Background tectonic uplift rate in m/Myr balancing steady-state channel slopes (default `45.0`).
    pub bg_uplift_m_per_myr: f32,
    /// Overall carving strength blend (`0.0..=1.5`, default `0.85`).
    pub strength: f32,
    /// Strictly keep land cells above sea level (and dry basins above `min_dry_land_m`).
    pub preserve_coastline: bool,
}

impl Default for AnalyticalCarveConfig {
    fn default() -> Self {
        Self {
            time_myr: 6.0,
            area_exponent_m: 0.45,
            erodibility_k: 1.25,
            valley_width_km: 18.0,
            valley_sides: 0.38,
            bg_uplift_m_per_myr: 45.0,
            strength: 0.85,
            preserve_coastline: true,
        }
    }
}

#[derive(Copy, Clone)]
struct FloodEntry {
    key: f64,
    cell: u32,
}

impl PartialEq for FloodEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}
impl Eq for FloodEntry {}
impl PartialOrd for FloodEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FloodEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.key.total_cmp(&self.key)
    }
}

/// Priority-flood key across filled hollows (Orogen V2 flat-routing): prefers lower ground under the
/// spill surface first, then shorter distance to the outlet, forming natural converging dendritic trees.
#[inline]
fn flat_flood_key(level_m: f64, ground_m: f64, flat_km: f64) -> f64 {
    level_m + 1e-4 * (ground_m - level_m).min(0.0) + 2e-7 * flat_km
}

/// Solves stream-power fluvial carving `∂z/∂t = u - k A^m |∇z|` **analytically in a single DFS pass**
/// over the priority-flooded river network (Tzathas et al., Eurographics 2024), scaled by
/// Leopold–Maddock hydraulic valley width (`∝ √A`).
///
/// Optional per-cell `rain_weight` (`None` = uniform 1.0) and `hold_factor` (`0..1`, e.g. active
/// mountain crests or plateaus resisting over-trenching) let callers modulate erosion spatially.
pub fn apply_analytical_fluvial_carving(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    cfg: &AnalyticalCarveConfig,
    rain_weight: Option<&[f32]>,
    hold_factor: Option<&[f32]>,
) {
    let n = mesh.cell_count();
    if cfg.strength <= 1e-4 || cfg.time_myr <= 1e-4 || n == 0 {
        return;
    }

    let sea_lvl = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let r_km = params.radius_km();
    let cell_area_km2 = (4.0 * std::f64::consts::PI * r_km * r_km) / (n as f64);
    let cell_km = cell_area_km2.sqrt();

    let mut land_count = 0usize;
    let mut ocean_count = 0usize;
    for &l in &terrain.land_mask {
        if l {
            land_count += 1;
        } else {
            ocean_count += 1;
        }
    }
    if land_count == 0 || ocean_count == 0 {
        return;
    }

    // 1. Priority-Flood from coastlines inward (lowest spill first, dendritic flat tie-breaking)
    let mut fill = vec![0.0_f64; n];
    let mut rank = vec![-1_i32; n];
    let mut parent = vec![-1_i32; n];
    let mut flat_km = vec![0.0_f64; n];
    let mut order = Vec::with_capacity(land_count);
    let mut heap = BinaryHeap::with_capacity((land_count / 4).max(256));

    for c in 0..n {
        if terrain.land_mask[c] {
            continue;
        }
        rank[c] = -2; // sea outlet
        for &nb_u in mesh.cell_neighbors(c) {
            let nb = nb_u as usize;
            if terrain.land_mask[nb] && parent[nb] == -1 {
                parent[nb] = c as i32;
                let lvl = (terrain.elevation_m[nb] as f64).max(sea_lvl as f64);
                fill[nb] = lvl;
                heap.push(FloodEntry {
                    key: lvl,
                    cell: nb_u,
                });
            }
        }
    }

    while let Some(top) = heap.pop() {
        let c = top.cell as usize;
        if rank[c] != -1 {
            continue;
        }
        rank[c] = order.len() as i32;
        order.push(c as u32);
        let pc = mesh.pos_dvec3(c);
        let fc = fill[c];
        let fkc = flat_km[c];
        for &nb_u in mesh.cell_neighbors(c) {
            let nb = nb_u as usize;
            if rank[nb] != -1 || !terrain.land_mask[nb] {
                continue;
            }
            let z_nb = terrain.elevation_m[nb] as f64;
            let level = fc.max(z_nb);
            let fk = if z_nb <= fc {
                let d_km = (mesh.pos_dvec3(nb) - pc).length() * r_km;
                fkc + d_km
            } else {
                0.0
            };
            if parent[nb] == -1
                || level < fill[nb]
                || (level == fill[nb] && fk < flat_km[nb])
            {
                parent[nb] = c as i32;
                fill[nb] = level;
                flat_km[nb] = fk;
                heap.push(FloodEntry {
                    key: flat_flood_key(level, z_nb, fk),
                    cell: nb_u,
                });
            }
        }
    }

    let count = order.len();
    if count == 0 {
        return;
    }

    // 2. Steepest-descent receiver to an already-ranked neighbor (or flood parent across flats)
    let mut recv = vec![-1_i32; n];
    let mut recv_km = vec![cell_km as f32; n];
    for (idx, &c_u) in order.iter().enumerate() {
        let c = c_u as usize;
        let pc = mesh.pos_dvec3(c);
        let fc = fill[c];
        let mut pick = -1_i32;
        let mut best_slope = 0.0_f64;
        let mut best_km = cell_km;
        for &nb_u in mesh.cell_neighbors(c) {
            let nb = nb_u as usize;
            let r_nb = rank[nb];
            let valid = r_nb == -2 || (r_nb >= 0 && (r_nb as usize) < idx);
            if !valid {
                continue;
            }
            let fn_val = if r_nb == -2 {
                sea_lvl as f64
            } else {
                fill[nb]
            };
            if fn_val >= fc {
                continue;
            }
            let d_km = ((mesh.pos_dvec3(nb) - pc).length() * r_km).max(1e-3);
            let s = (fc - fn_val) / d_km;
            if s > best_slope {
                best_slope = s;
                pick = nb as i32;
                best_km = d_km;
            }
        }
        if pick < 0 {
            pick = parent[c];
            if pick >= 0 {
                best_km = ((mesh.pos_dvec3(pick as usize) - pc).length() * r_km).max(1e-3);
            }
        }
        if pick >= 0 && rank[pick as usize] == -2 {
            recv[c] = -1 - pick; // sea outlet sentinel (< 0)
        } else {
            recv[c] = pick;
        }
        recv_km[c] = best_km as f32;
    }

    // 3. Rain-weighted drainage area accumulation (leaves -> sea)
    let mut area_km2 = vec![0.0_f64; n];
    for &c_u in order.iter().rev() {
        let c = c_u as usize;
        let rw = rain_weight
            .and_then(|r| r.get(c))
            .copied()
            .unwrap_or(1.0)
            .clamp(0.15, 3.0) as f64;
        area_km2[c] += cell_area_km2 * rw;
        let r = recv[c];
        if r >= 0 {
            area_km2[r as usize] += area_km2[c];
        }
    }

    // 4. Build CSR donor graph for single-pass analytical DFS along every river tree
    let mut donors_at = vec![0_u32; n + 1];
    for &c_u in &order {
        let r = recv[c_u as usize];
        if r >= 0 {
            donors_at[r as usize + 1] += 1;
        }
    }
    for c in 0..n {
        donors_at[c + 1] += donors_at[c];
    }
    let mut fill_at = donors_at[..n].to_vec();
    let mut donors = vec![0_u32; count];
    for &c_u in &order {
        let r = recv[c_u as usize];
        if r >= 0 {
            let ru = r as usize;
            donors[fill_at[ru] as usize] = c_u;
            fill_at[ru] += 1;
        }
    }

    // Analytical wave integration in meters / km / Myr
    let t_myr = cfg.time_myr.clamp(0.1, 40.0) as f64;
    let m_exp = cfg.area_exponent_m.clamp(0.25, 0.70) as f64;
    let k_base = (cfg.erodibility_k.clamp(0.1, 10.0) as f64) * (cfg.strength.clamp(0.0, 2.0) as f64);
    let u_bg = cfg.bg_uplift_m_per_myr.clamp(0.0, 400.0) as f64; // m / Myr
    let sea_f64 = sea_lvl as f64;

    let mut bed = terrain.elevation_m.clone();
    let mut path_t = vec![0.0_f64; count + 2];
    let mut path_s = vec![0.0_f64; count + 2];
    let mut path_z0 = vec![0.0_f64; count + 2];
    let mut walk_cell = Vec::with_capacity(256);
    let mut walk_depth = Vec::with_capacity(256);

    for &root_u in &order {
        let root = root_u as usize;
        if recv[root] >= 0 {
            continue; // only start at coastal river mouths
        }
        walk_cell.clear();
        walk_depth.clear();
        walk_cell.push(root_u);
        walk_depth.push(1usize);
        path_t[0] = 0.0;
        path_s[0] = sea_f64;
        path_z0[0] = sea_f64;

        while let Some(c_u) = walk_cell.pop() {
            let d = walk_depth.pop().unwrap_or(1);
            let c = c_u as usize;
            let zc = terrain.elevation_m[c] as f64;
            let dx = recv_km[c] as f64;
            let a_spd = (k_base * area_km2[c].max(1.0).powf(m_exp)).max(1e-4);
            let dt_seg = dx / a_spd;
            path_t[d] = path_t[d - 1] + dt_seg;
            path_s[d] = path_s[d - 1] + dt_seg * u_bg;
            path_z0[d] = (zc - u_bg * t_myr).max(sea_f64);

            let target = path_t[d] - t_myr;
            let h = if target <= 0.0 {
                path_s[d]
            } else {
                // Binary search on monotonically increasing `path_t[0..=d]`
                let mut lo = 0usize;
                let mut hi = d;
                while hi - lo > 1 {
                    let mid = (lo + hi) >> 1;
                    if path_t[mid] <= target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let denom = (path_t[hi] - path_t[lo]).max(1e-12);
                let fr = ((target - path_t[lo]) / denom).clamp(0.0, 1.0);
                let z0_interp = path_z0[lo] + fr * (path_z0[hi] - path_z0[lo]);
                let s_interp = path_s[lo] + fr * (path_s[hi] - path_s[lo]);
                z0_interp + (path_s[d] - s_interp)
            };
            if (h as f32) < bed[c] {
                bed[c] = h as f32;
            }

            let d0 = donors_at[c] as usize;
            let d1 = donors_at[c + 1] as usize;
            for &child in &donors[d0..d1] {
                walk_cell.push(child);
                walk_depth.push(d + 1);
            }
        }
    }

    // 5. Optional active-belt/plateau hold & downhill bed monotonicity
    if let Some(hold) = hold_factor {
        for &c_u in &order {
            let c = c_u as usize;
            let h = hold.get(c).copied().unwrap_or(0.0).clamp(0.0, 0.9);
            let zc = terrain.elevation_m[c];
            bed[c] = zc - (1.0 - h) * (zc - bed[c]).max(0.0);
        }
    }
    for &c_u in &order {
        let c = c_u as usize;
        let r = recv[c];
        if r >= 0 {
            let br = bed[r as usize];
            if bed[c] < br {
                bed[c] = br.min(terrain.elevation_m[c]);
            }
        }
    }

    // 6. Leopold–Maddock hydraulic valley width: great rivers drop their whole cell; streams cut fine gullies
    let valley_km = cfg.valley_width_km.clamp(2.0, 80.0) as f64;
    let per_cell = valley_km / cell_km.max(1e-3);
    let orig_z = terrain.elevation_m.clone();
    let mut carved_z = orig_z.clone();

    for &c_u in &order {
        let c = c_u as usize;
        let cut_avail = (orig_z[c] - bed[c]).max(0.0);
        if cut_avail <= 0.1 {
            continue;
        }
        let share = (per_cell * (area_km2[c] / 10_000.0).sqrt()).clamp(0.0, 1.0) as f32;
        carved_z[c] = orig_z[c] - share * cut_avail;
    }

    // 7. Valley-side widening into adjacent land cells for wide river valleys
    let side_w = cfg.valley_sides.clamp(0.0, 0.85);
    if side_w > 1e-3 {
        for &c_u in &order {
            let c = c_u as usize;
            let half_w = 0.5 * valley_km * (area_km2[c] / 10_000.0).sqrt();
            if half_w < 0.55 * cell_km {
                continue;
            }
            let cut_avail = (orig_z[c] - bed[c]).max(0.0);
            if cut_avail <= 5.0 {
                continue;
            }
            let pc = mesh.pos_dvec3(c);
            let reach = half_w.min(3.0 * cell_km);
            for &nb_u in mesh.cell_neighbors(c) {
                let q = nb_u as usize;
                if !terrain.land_mask[q] {
                    continue;
                }
                let d_km = (mesh.pos_dvec3(q) - pc).length() * r_km;
                if d_km >= reach {
                    continue;
                }
                let t = (1.0 - d_km / reach) as f32;
                let target = orig_z[q] - side_w * t * (orig_z[q] - bed[c]).max(0.0);
                if target < carved_z[q] {
                    carved_z[q] = target;
                }
            }
        }
    }

    // 8. Final coastline-preserving clamp
    carved_z
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, z_out)| {
            let mut v = (*z_out).clamp(min_bath, max_el);
            if cfg.preserve_coastline && terrain.land_mask[i] {
                let floor = if orig_z[i] < sea_lvl {
                    min_dry.min(orig_z[i])
                } else {
                    (sea_lvl + 5.0).min(orig_z[i])
                };
                v = v.max(floor);
            }
            *z_out = v;
        });

    terrain.elevation_m = carved_z;
    terrain.two_tone_mode = false;
    if !cfg.preserve_coastline && params.has_surface_liquid() {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl, min_dry);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClimateErosionConfig {
    /// Fluvial precipitation/discharge-weighted incision strength (`0.0..=2.0`, default `0.75`).
    pub fluvial_strength: f32,
    /// Glacial SIA U-valley & fjord carving strength (`0.0..=2.0`, default `0.65`).
    pub glacial_strength: f32,
    /// Thermal talus smoothing on rain-shadow slopes (`0.0..=1.0`, default `0.25`).
    pub thermal_strength: f32,
    /// Number of climate-coupled passes (`1..=12`, default `4`).
    pub iterations: u32,
    /// Preserve existing coastlines strictly.
    pub preserve_coastline: bool,
}

impl Default for ClimateErosionConfig {
    fn default() -> Self {
        Self {
            fluvial_strength: 0.75,
            glacial_strength: 0.65,
            thermal_strength: 0.25,
            iterations: 4,
            preserve_coastline: true,
        }
    }
}

/// Runs a **Climate-Coupled Fluvial & Glacial Erosion Pass** driven directly by simulated
/// annual precipitation, river discharge, and SIA glacier ice flux (Milestone 5):
/// - Wet windward slopes and high-discharge rivers carve deep dendritic valleys, while
///   arid rain-shadow leeward slopes stay broad and steep (Andes/Cascades asymmetry).
/// - High-flux alpine glaciers carve wider U-shaped troughs and over-deepen coastal `Fjord` zones.
pub fn apply_climate_coupled_erosion(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    annual_precip_mm: &[f32],
    discharge_m3s: &[f32],
    ice_flux_m2_yr: &[f32],
    cfg: &ClimateErosionConfig,
) {
    let n = mesh.cell_count();
    if cfg.iterations == 0
        || (cfg.fluvial_strength <= 1e-4
            && cfg.glacial_strength <= 1e-4
            && cfg.thermal_strength <= 1e-4)
    {
        return;
    }

    let sea_lvl = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let step_m = (mesh.mean_spacing_km(params.radius_km()) * 1000.0).max(500.0) as f32;

    let mut order: Vec<usize> = (0..n).collect();
    let mut receiver = vec![usize::MAX; n];
    let mut delta = vec![0.0_f32; n];
    let max_q = discharge_m3s
        .iter()
        .copied()
        .fold(100.0_f32, f32::max);
    let max_flux = ice_flux_m2_yr
        .iter()
        .copied()
        .fold(500.0_f32, f32::max);

    for _ in 0..cfg.iterations {
        // 1. Precipitation- & Discharge-Weighted Fluvial Incision
        if cfg.fluvial_strength > 1e-4 {
            order.sort_unstable_by(|&a, &b| terrain.elevation_m[b].total_cmp(&terrain.elevation_m[a]));
            delta.fill(0.0);

            for &i in &order {
                if !terrain.land_mask[i] {
                    receiver[i] = usize::MAX;
                    continue;
                }
                let ei = terrain.elevation_m[i];
                let mut best_nb = usize::MAX;
                let mut best_el = ei;
                for &nb in mesh.cell_neighbors(i) {
                    let nbi = nb as usize;
                    let en = terrain.elevation_m[nbi];
                    if en < best_el {
                        best_el = en;
                        best_nb = nbi;
                    }
                }
                receiver[i] = best_nb;
            }

            let k_fluv = cfg.fluvial_strength * 85.0;
            let mut dep_cap = vec![f32::INFINITY; n];
            for i in 0..n {
                let r = receiver[i];
                if r == usize::MAX || !terrain.land_mask[i] {
                    continue;
                }
                let drop = (terrain.elevation_m[i] - terrain.elevation_m[r]).max(0.0);
                if drop <= 1.0 {
                    continue;
                }
                let slope = (drop / step_m).clamp(0.0, 0.5);
                let pr = annual_precip_mm.get(i).copied().unwrap_or(600.0).max(0.0);
                let q = discharge_m3s.get(i).copied().unwrap_or(0.0).max(0.0);
                // Wet windward flanks & large rivers erode aggressively; arid rain shadows erode minimally!
                let wet_fac = (pr / 900.0).clamp(0.06, 3.2).powf(0.75);
                let q_fac = (0.35 + 2.4 * (q / max_q).sqrt()).clamp(0.35, 2.8);
                let s_norm = (slope * 55.0).powf(0.85);
                let cut = (k_fluv * wet_fac * q_fac * s_norm).min(drop * 0.62);
                delta[i] -= cut;
                if terrain.land_mask[r] && slope < 0.015 {
                    delta[r] += cut * 0.24;
                    dep_cap[r] = dep_cap[r].min((drop - cut).max(0.0) * 0.45);
                }
            }

            for i in 0..n {
                if delta[i] > 0.0 && dep_cap[i].is_finite() {
                    delta[i] = delta[i].min(dep_cap[i]);
                }
                if delta[i].abs() > 0.0 {
                    let mut next = (terrain.elevation_m[i] + delta[i]).clamp(min_bath, max_el);
                    if cfg.preserve_coastline && terrain.land_mask[i] {
                        let floor = if terrain.elevation_m[i] < sea_lvl {
                            min_dry.min(terrain.elevation_m[i])
                        } else {
                            (sea_lvl + 5.0).min(terrain.elevation_m[i])
                        };
                        next = next.max(floor);
                    }
                    terrain.elevation_m[i] = next;
                }
            }
        }

        // 2. Glacial U-Shaped Valley & Fjord Carving (driven by SIA glacier flux `|q_ice|`!)
        if cfg.glacial_strength > 1e-4 {
            delta.fill(0.0);
            let k_glac = cfg.glacial_strength * 55.0;
            for i in 0..n {
                if !terrain.land_mask[i] {
                    continue;
                }
                let fl = ice_flux_m2_yr.get(i).copied().unwrap_or(0.0);
                if fl <= 1.0 {
                    continue;
                }
                let fjord_boost = if terrain.shoreline_mod[i] == ShorelineModifier::Fjord {
                    1.85_f32
                } else {
                    1.0_f32
                };
                let cut = (k_glac * (fl / max_flux).powf(0.60) * fjord_boost).min(140.0);
                delta[i] -= cut;
                // Wide U-shaped trough: also gently carve adjacent glacier-flank neighbors
                let bank = cut * 0.28;
                for &nb in mesh.cell_neighbors(i) {
                    let nbi = nb as usize;
                    if terrain.land_mask[nbi] {
                        delta[nbi] -= bank;
                    }
                }
            }

            for i in 0..n {
                if delta[i].abs() > 0.0 {
                    let mut next = (terrain.elevation_m[i] + delta[i]).clamp(min_bath, max_el);
                    if cfg.preserve_coastline && terrain.land_mask[i] {
                        if terrain.shoreline_mod[i] == ShorelineModifier::Fjord {
                            // Fjord incision can deepen down to sea level without desyncing `land_mask`
                            next = next.max(sea_lvl.min(terrain.elevation_m[i]));
                        } else {
                            let floor = if terrain.elevation_m[i] < sea_lvl {
                                min_dry.min(terrain.elevation_m[i])
                            } else {
                                (sea_lvl + 4.0).min(terrain.elevation_m[i])
                            };
                            next = next.max(floor);
                        }
                    }
                    terrain.elevation_m[i] = next;
                }
            }
        }

        // 3. Gentle Thermal / Talus Slope Relaxation
        if cfg.thermal_strength > 1e-4 {
            let alpha = (cfg.thermal_strength * 0.16).clamp(0.0, 0.25);
            delta.fill(0.0);
            for i in 0..n {
                if !terrain.land_mask[i] {
                    continue;
                }
                let nbrs = mesh.cell_neighbors(i);
                if nbrs.is_empty() {
                    continue;
                }
                let avg = nbrs.iter().map(|&nb| terrain.elevation_m[nb as usize]).sum::<f32>()
                    / nbrs.len() as f32;
                delta[i] = (avg - terrain.elevation_m[i]) * alpha;
            }
            for i in 0..n {
                if delta[i].abs() > 0.0 {
                    let mut next = (terrain.elevation_m[i] + delta[i]).clamp(min_bath, max_el);
                    if cfg.preserve_coastline && terrain.land_mask[i] {
                        let floor = if terrain.elevation_m[i] < sea_lvl {
                            min_dry
                        } else {
                            sea_lvl + 4.0
                        };
                        next = next.max(floor);
                    }
                    terrain.elevation_m[i] = next;
                }
            }
        }
    }

    terrain.two_tone_mode = false;
    if !cfg.preserve_coastline && params.has_surface_liquid() {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl, min_dry);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErosionConfig {
    /// Fluvial stream-power incision strength (`0.0..2.0`, default `0.65`).
    pub fluvial_strength: f32,
    /// Thermal talus slope diffusion strength (`0.0..1.0`, default `0.35`).
    pub thermal_strength: f32,
    /// Number of erosion sub-iterations per call.
    pub iterations: u32,
}

impl Default for ErosionConfig {
    fn default() -> Self {
        Self {
            fluvial_strength: 0.65,
            thermal_strength: 0.35,
            iterations: 3,
        }
    }
}

/// Runs combined analytical stream-power fluvial carving and parallel thermal slope diffusion
/// across all land cells. Preserves `land_mask` when `preserve_coastline` is true.
pub fn apply_geological_erosion(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    cfg: &ErosionConfig,
    dt_ma: f32,
    preserve_coastline: bool,
) {
    let n = mesh.cell_count();
    if cfg.iterations == 0
        || dt_ma <= 1e-6
        || (cfg.fluvial_strength <= 1e-4 && cfg.thermal_strength <= 1e-4)
    {
        return;
    }

    let sea_lvl = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;

    // 1. Fast One-Pass Analytical Stream-Power Fluvial Carving (replaces slow iterative O(N log N) sorting!)
    if cfg.fluvial_strength > 1e-4 {
        let carve_cfg = AnalyticalCarveConfig {
            time_myr: (dt_ma * (0.85 + 0.35 * cfg.iterations as f32)).clamp(0.5, 25.0),
            strength: (cfg.fluvial_strength * 0.90).clamp(0.05, 1.8),
            preserve_coastline,
            ..Default::default()
        };
        apply_analytical_fluvial_carving(mesh, params, terrain, &carve_cfg, None, None);
    }

    // 2. Parallel Thermal / Talus Slope Diffusion (smooths extreme spikes & rounds ancient peaks)
    if cfg.thermal_strength > 1e-4 {
        let dt_scale = (dt_ma / cfg.iterations as f32).clamp(0.0, 5.0);
        let alpha = (cfg.thermal_strength * 0.22 * dt_scale).clamp(0.0, 0.35);
        let mut next_elev = vec![0.0_f32; n];
        for _ in 0..cfg.iterations.clamp(1, 6) {
            let cur = &terrain.elevation_m;
            next_elev
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| {
                    let ei = cur[i];
                    let nbrs = mesh.cell_neighbors(i);
                    if nbrs.is_empty() {
                        *dst = ei;
                        return;
                    }
                    let mut sum = 0.0_f32;
                    for &nb in nbrs {
                        sum += cur[nb as usize];
                    }
                    let avg = sum / nbrs.len() as f32;
                    let boost = if terrain.land_mask[i] && ei > sea_lvl + 800.0 {
                        1.0
                    } else {
                        0.35
                    };
                    let mut v = (ei + (avg - ei) * alpha * boost).clamp(min_bath, max_el);
                    if preserve_coastline {
                        if terrain.land_mask[i] {
                            let floor = if ei < sea_lvl {
                                min_dry.min(ei)
                            } else {
                                (sea_lvl + 5.0).min(ei)
                            };
                            v = v.max(floor);
                        } else {
                            v = v.min(sea_lvl - 5.0);
                        }
                    }
                    *dst = v;
                });
            std::mem::swap(&mut terrain.elevation_m, &mut next_elev);
        }
    }

    if !preserve_coastline && !terrain.two_tone_mode {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl, min_dry);
    }
}

/// Optional Lithology-to-Terrain differential weathering & erosion feedback (inspired by Orogen V2
/// `V2_LITHOLOGY_RELIEF_PLAN.md`):
/// - Hard rock (`granite`, `basalt`, `quartz sandstone`, `gneiss`) stands proud relative to its
///   regional (~80 km) mean hardness (`+80..+240 m` in uplands), while soft rock (`shale`, `salt`,
///   and wet soluble `limestone` karst) wears down into valleys & hollows.
/// - Runs a gentle lithology-modulated analytical river carving pass where soft rock carves faster
///   than hard crystalline ridges.
pub fn apply_lithology_relief_feedback(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    hardness: &[f32],
    solubility: &[f32],
    strength: f32,
    preserve_coastline: bool,
) {
    let n = mesh.cell_count();
    let s = strength.clamp(0.0, 1.5);
    if s <= 1e-4 || hardness.len() != n || n == 0 {
        return;
    }

    let sea_lvl = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;

    // 1. Compute regional mean hardness (3 smooth passes over land cells) so differential uplift is zero-mean!
    let mut reg_h = hardness.to_vec();
    let mut tmp = vec![0.0_f32; n];
    for _ in 0..3 {
        tmp.par_iter_mut().enumerate().for_each(|(i, dst)| {
            if !terrain.land_mask[i] {
                *dst = reg_h[i];
                return;
            }
            let mut sum = reg_h[i] * 1.5;
            let mut w = 1.5_f32;
            for &nb in mesh.cell_neighbors(i) {
                let nbi = nb as usize;
                if terrain.land_mask[nbi] {
                    sum += reg_h[nbi];
                    w += 1.0;
                }
            }
            *dst = sum / w;
        });
        std::mem::swap(&mut reg_h, &mut tmp);
    }

    // 2. Differential rock-mass relief: stronger in uplands above base level, zero on coastal floodplains
    terrain
        .elevation_m
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, el)| {
            if !terrain.land_mask[i] {
                return;
            }
            let above = (*el - sea_lvl).max(0.0);
            let upland_fac = (above / 600.0).clamp(0.0, 1.0);
            if upland_fac <= 0.02 {
                return;
            }
            let diff_h = (hardness[i] - reg_h[i]).clamp(-0.6, 0.6);
            let karst_dip = solubility.get(i).copied().unwrap_or(0.0)
                * (1.0 - hardness[i]).max(0.0)
                * 110.0;
            let delta = (diff_h * 340.0 - karst_dip) * upland_fac * s;
            let mut v = (*el + delta).clamp(min_bath, max_el);
            if preserve_coastline {
                let floor = if *el < sea_lvl {
                    min_dry.min(*el)
                } else {
                    (sea_lvl + 5.0).min(*el)
                };
                v = v.max(floor);
            }
            *el = v;
        });

    // 3. Lithology-weighted analytical fluvial pass (hard ridges hold; soft shale & wet karst incise)
    if params.has_surface_liquid() {
        let hold: Vec<f32> = hardness
            .par_iter()
            .map(|&h| (h * 0.72).clamp(0.05, 0.78))
            .collect();
        let carve_cfg = AnalyticalCarveConfig {
            time_myr: (2.8 * s).clamp(0.8, 6.0),
            strength: (0.65 * s).clamp(0.1, 1.2),
            preserve_coastline,
            ..Default::default()
        };
        apply_analytical_fluvial_carving(mesh, params, terrain, &carve_cfg, None, Some(&hold));
    }
}
