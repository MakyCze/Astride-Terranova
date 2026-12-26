//! Geological-timescale terrain erosion on the geodesic spherical mesh:
//! - Steepest-descent drainage accumulation + Stream-Power fluvial incision (`dz ~ -K * A^m * S^n`)
//! - Thermal / talus slope diffusion smoothing over-steep cliffs into realistic mountain flanks

use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier};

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

/// Runs combined stream-power fluvial incision and thermal slope diffusion across all land cells.
/// Preserves `land_mask` when `preserve_coastline` is true.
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
    let step_m = (mesh.mean_spacing_km(params.radius_km()) * 1000.0).max(500.0) as f32;

    let mut order: Vec<usize> = (0..n).collect();
    let mut receiver = vec![usize::MAX; n];
    let mut area = vec![1.0_f32; n];
    let mut delta = vec![0.0_f32; n];

    let dt_scale = (dt_ma / cfg.iterations as f32).clamp(0.0, 5.0);

    for _ in 0..cfg.iterations {
        // 1. Fluvial Stream-Power Incision
        if cfg.fluvial_strength > 1e-4 {
            // Sort indices from highest to lowest elevation for single-pass topological accumulation
            order.sort_unstable_by(|&a, &b| terrain.elevation_m[b].total_cmp(&terrain.elevation_m[a]));
            area.fill(1.0);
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
                if best_nb != usize::MAX {
                    area[best_nb] += area[i];
                }
            }

            let k_fluv = cfg.fluvial_strength * 65.0 * dt_scale;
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
                let a_norm = area[i].powf(0.42);
                let s_norm = (slope * 60.0).powf(0.85);
                // Clamp incision so a cell never cuts deeper than 65% of the drop to its downstream receiver
                let cut = (k_fluv * a_norm * s_norm).min(drop * 0.65);
                delta[i] -= cut;
                // Deposit a fraction of eroded sediment on gentle foothill receivers (alluvial fans)
                if terrain.land_mask[r] && slope < 0.015 {
                    delta[r] += cut * 0.22;
                }
            }

            for i in 0..n {
                if delta[i].abs() > 0.0 {
                    let mut next = (terrain.elevation_m[i] + delta[i]).clamp(min_bath, max_el);
                    if preserve_coastline && terrain.land_mask[i] {
                        let floor = if terrain.elevation_m[i] < sea_lvl {
                            min_dry
                        } else {
                            sea_lvl + 5.0
                        };
                        next = next.max(floor);
                    }
                    terrain.elevation_m[i] = next;
                }
            }
        }

        // 2. Thermal / Talus Slope Diffusion (smooths extreme spikes & rounds ancient peaks)
        if cfg.thermal_strength > 1e-4 {
            let alpha = (cfg.thermal_strength * 0.22 * dt_scale).clamp(0.0, 0.35);
            delta.fill(0.0);
            for i in 0..n {
                let ei = terrain.elevation_m[i];
                let nbrs = mesh.cell_neighbors(i);
                if nbrs.is_empty() {
                    continue;
                }
                let mut sum = 0.0_f32;
                for &nb in nbrs {
                    sum += terrain.elevation_m[nb as usize];
                }
                let avg = sum / nbrs.len() as f32;
                // Stronger diffusion on high steep terrain; gentler on plains & ocean abyss
                let boost = if terrain.land_mask[i] && ei > sea_lvl + 800.0 {
                    1.0
                } else {
                    0.35
                };
                delta[i] = (avg - ei) * alpha * boost;
            }
            for i in 0..n {
                let mut next = (terrain.elevation_m[i] + delta[i]).clamp(min_bath, max_el);
                if preserve_coastline {
                    if terrain.land_mask[i] {
                        let floor = if terrain.elevation_m[i] < sea_lvl {
                            min_dry
                        } else {
                            sea_lvl + 5.0
                        };
                        next = next.max(floor);
                    } else {
                        next = next.min(sea_lvl - 5.0);
                    }
                }
                terrain.elevation_m[i] = next;
            }
        }
    }

    if !preserve_coastline && !terrain.two_tone_mode {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl, min_dry);
    }
}
