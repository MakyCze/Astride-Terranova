//! Coastline smoothing, scale-aware fractal coastline naturalizer, and
//! paintable shoreline modifier relief sculpting (Beaches, Cliffs, Fjords, Deltas, Reefs).

use std::collections::VecDeque;

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier};

use crate::landmass::segment_landmasses;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoastlineOptions {
    /// Rounds oversized / blocky hand-drawn coastline strokes via signed-distance diffusion.
    pub macro_smooth_enabled: bool,
    /// Number of spherical Laplacian smoothing passes (`1..16`).
    pub macro_smooth_iterations: u32,
    /// Smoothing blend strength (`0.1..1.0`).
    pub macro_smooth_strength: f32,

    /// Breaks overly smooth strokes into scale-aware bays, coves, and headlands proportional to planet size.
    pub fractal_detail_enabled: bool,
    /// Perturbation amplitude as a fraction of local coastline scale (`0.0..1.0`).
    pub fractal_amplitude: f32,
    /// Noise seed for deterministic fractal bays & headlands.
    pub fractal_seed: i32,

    /// Applies painted shoreline modifiers (Beaches, Cliffs, Fjords, Deltas, Reefs) to terrain elevation.
    pub apply_shoreline_relief: bool,
    /// Width of the coastal transition zone in km (scaled gently with planet diameter).
    pub shoreline_zone_km: f32,
}

impl Default for CoastlineOptions {
    fn default() -> Self {
        Self {
            macro_smooth_enabled: true,
            macro_smooth_iterations: 4,
            macro_smooth_strength: 0.55,
            fractal_detail_enabled: true,
            fractal_amplitude: 0.45,
            fractal_seed: 707,
            apply_shoreline_relief: true,
            shoreline_zone_km: 180.0,
        }
    }
}

/// Computes an approximate signed geodesic distance field to the coastline in kilometers:
/// positive inland, negative offshore.
pub fn compute_signed_coast_distance_km(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    land_mask: &[bool],
) -> Vec<f32> {
    let n = mesh.cell_count();
    let step_km = mesh.mean_spacing_km(params.radius_km()) as f32;
    let mut dist_hops = vec![u32::MAX; n];
    let mut queue = VecDeque::with_capacity(n / 4);

    // Seed all boundary cells (land adjacent to ocean, and ocean adjacent to land)
    for i in 0..n {
        let is_land = land_mask[i];
        let is_edge = mesh
            .cell_neighbors(i)
            .iter()
            .any(|&nb| land_mask[nb as usize] != is_land);
        if is_edge {
            dist_hops[i] = 0;
            queue.push_back(i);
        }
    }

    while let Some(c) = queue.pop_front() {
        let next_d = dist_hops[c] + 1;
        for &nb in mesh.cell_neighbors(c) {
            let nbi = nb as usize;
            if dist_hops[nbi] == u32::MAX {
                dist_hops[nbi] = next_d;
                queue.push_back(nbi);
            }
        }
    }

    let max_interior_km = (params.radius_km() * std::f64::consts::PI) as f32;
    (0..n)
        .map(|i| {
            let mag = if dist_hops[i] == u32::MAX {
                max_interior_km
            } else {
                (dist_hops[i] as f32 + 0.5) * step_km
            };
            if land_mask[i] { mag } else { -mag }
        })
        .collect()
}

/// Runs the toggleable macro coastline smoother, scale-aware fractal coastline naturalizer,
/// and shoreline modifier relief sculpting pass.
pub fn apply_coastline_processing(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    opts: &CoastlineOptions,
) {
    let n = mesh.cell_count();
    let has_land = terrain.land_mask.iter().any(|&v| v);
    let has_ocean = terrain.land_mask.iter().any(|&v| !v);
    if !has_land || !has_ocean || !params.has_surface_liquid() {
        // No coastlines exist (e.g. dry/airless planet or all-ocean world) -> skip coastline sculpting
        return;
    }
    let step_km = mesh.mean_spacing_km(params.radius_km()) as f32;
    let mut sdf = compute_signed_coast_distance_km(mesh, params, &terrain.land_mask);

    // 1. Macro Coastline Smoothing (signed-distance spherical diffusion)
    if opts.macro_smooth_enabled && opts.macro_smooth_iterations > 0 {
        let alpha = opts.macro_smooth_strength.clamp(0.05, 0.95) * 0.5;
        let mut scratch = vec![0.0_f32; n];
        for _ in 0..opts.macro_smooth_iterations.clamp(1, 24) {
            for i in 0..n {
                let nbrs = mesh.cell_neighbors(i);
                let avg = nbrs.iter().map(|&nb| sdf[nb as usize]).sum::<f32>()
                    / nbrs.len().max(1) as f32;
                scratch[i] = sdf[i] * (1.0 - alpha) + avg * alpha;
            }
            std::mem::swap(&mut sdf, &mut scratch);
        }
    }

    // 2. Scale-Aware Fractal Coastline Naturalizer
    if opts.fractal_detail_enabled && opts.fractal_amplitude > 0.001 {
        // Frequency scales cleanly with planet diameter so larger worlds have proportionally finer bays/inlets
        let size_scale = (params.diameter_km / 12_742.0).clamp(0.25, 4.5);
        let base_freq = (9.5 * size_scale.sqrt()) as f32;

        let mut fbm = FastNoiseLite::with_seed(opts.fractal_seed);
        fbm.set_noise_type(Some(NoiseType::OpenSimplex2));
        fbm.set_fractal_type(Some(FractalType::FBm));
        fbm.set_fractal_octaves(Some(5));
        fbm.set_fractal_lacunarity(Some(2.15));
        fbm.set_fractal_gain(Some(0.55));
        fbm.set_frequency(Some(base_freq));

        let mut fjord_noise = FastNoiseLite::with_seed(opts.fractal_seed.wrapping_add(99));
        fjord_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
        fjord_noise.set_fractal_type(Some(FractalType::Ridged));
        fjord_noise.set_fractal_octaves(Some(4));
        fjord_noise.set_frequency(Some(base_freq * 2.2));

        let base_amp_km = step_km * (1.2 + 3.2 * opts.fractal_amplitude.clamp(0.0, 1.0));
        let band_km = base_amp_km * 2.5;

        for i in 0..n {
            if sdf[i].abs() > band_km {
                continue;
            }
            let p = mesh.pos_dvec3(i);
            let n1 = fbm.get_noise_3d(p.x, p.y, p.z);
            let modifier_boost = match terrain.shoreline_mod[i] {
                ShorelineModifier::NormalBeach => 0.72,
                ShorelineModifier::Cliff => 0.95,
                ShorelineModifier::Fjord => {
                    let cut = fjord_noise.get_noise_3d(p.x, p.y, p.z);
                    // Carve deep narrow fjord incisions
                    sdf[i] -= cut.max(0.0) * base_amp_km * 1.15;
                    1.35
                }
                ShorelineModifier::DeltaMarsh => 1.10,
                ShorelineModifier::CoralReef => 0.85,
            };
            let falloff = (1.0 - (sdf[i].abs() / band_km)).clamp(0.0, 1.0);
            sdf[i] += n1 * base_amp_km * modifier_boost * falloff;
        }
    }

    // Apply modified coastline back to `land_mask` and reconcile elevations across moved shore
    let sea_lvl = params.sea_level_m as f32;
    let changed_mask = opts.macro_smooth_enabled || opts.fractal_detail_enabled;
    if changed_mask {
        for i in 0..n {
            let new_land = sdf[i] >= 0.0;
            let was_land = terrain.land_mask[i];
            terrain.land_mask[i] = new_land;
            if terrain.two_tone_mode {
                terrain.elevation_m[i] = if new_land {
                    sea_lvl + 350.0
                } else {
                    sea_lvl - 2800.0
                };
            } else if new_land != was_land {
                if new_land {
                    // Newly added coastal land: gently above sea level
                    let d = sdf[i].max(0.0);
                    terrain.elevation_m[i] = sea_lvl + (d * 3.5).clamp(15.0, 650.0);
                } else {
                    // Newly submerged shelf
                    let d = (-sdf[i]).max(0.0);
                    terrain.elevation_m[i] = sea_lvl - (d * 4.0).clamp(15.0, 900.0);
                }
            }
        }
    }

    // 3. Apply Shoreline Modifier Relief (Beaches / Cliffs / Fjords / Deltas / Coral Reefs)
    if opts.apply_shoreline_relief && !terrain.two_tone_mode {
        apply_shoreline_modifiers_to_elevation(
            mesh,
            params,
            terrain,
            opts.shoreline_zone_km.max(step_km * 2.0),
        );
    }

    segment_landmasses(mesh, params, terrain);
}

/// Sculpts coastal elevations & offshore shelves according to each cell's `ShorelineModifier`.
pub fn apply_shoreline_modifiers_to_elevation(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    zone_km: f32,
) {
    let sdf = compute_signed_coast_distance_km(mesh, params, &terrain.land_mask);
    let step_km = mesh.mean_spacing_km(params.radius_km()) as f32;
    let sea_lvl = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let zone = zone_km.max(step_km * 2.2).max(40.0);

    for i in 0..mesh.cell_count() {
        let d = sdf[i];
        let d_from_shore = (d.abs() - 0.5 * step_km).max(0.0);
        if d_from_shore > zone * 1.4 {
            continue;
        }
        let u = (d_from_shore / zone).clamp(0.0, 1.0);
        // Smooth blend strongest right at the coastline, fading inland/offshore
        let blend = (1.0 - u) * (1.0 - u);
        let cur = terrain.elevation_m[i] - sea_lvl;

        let target_rel = match terrain.shoreline_mod[i] {
            ShorelineModifier::NormalBeach => {
                if d >= 0.0 {
                    // Gentle beach & coastal lowland rising gradually inland
                    (u * 260.0).min(cur.max(45.0))
                } else {
                    // Shallow sandy continental shelf sloping to -220 m
                    -(15.0 + u * 240.0)
                }
            }
            ShorelineModifier::Cliff => {
                if d >= 0.0 {
                    // Dramatic uplifted coastal escarpment right at the shore
                    let cliff_h = (380.0 + (1.0 - u) * 320.0).min(max_el * 0.45);
                    cur.max(cliff_h)
                } else {
                    // Steep rocky drop-off straight into deep coastal water
                    -(240.0 + u * 1650.0)
                }
            }
            ShorelineModifier::Fjord => {
                if d >= 0.0 {
                    // High glacially scoured coastal peaks overlooking inlets
                    let ridge_h = (520.0 + u * 750.0).min(max_el * 0.55);
                    cur.max(ridge_h)
                } else {
                    // Deep narrow U-shaped glacial trough
                    -(320.0 + (1.0 - u) * 380.0 + u * 700.0)
                }
            }
            ShorelineModifier::DeltaMarsh => {
                if d >= 0.0 {
                    // Broad, ultra-flat low alluvial plain / tidal marsh
                    8.0 + u * 45.0
                } else {
                    // Very shallow sedimentary shoals & mudflats
                    -(6.0 + u * 65.0)
                }
            }
            ShorelineModifier::CoralReef => {
                if d >= 0.0 {
                    // Low coastal atoll / tropical beach rim
                    12.0 + u * 110.0
                } else if u < 0.35 {
                    // Shallow turquoise lagoon
                    -22.0
                } else if u < 0.52 {
                    // Raised barrier reef crest just below water
                    -4.0
                } else {
                    // Steep reef wall plunging into deep ocean
                    -(180.0 + (u - 0.52) * 2800.0)
                }
            }
        };

        let blended = cur * (1.0 - blend * 0.72) + target_rel * (blend * 0.72);
        let final_el = if terrain.land_mask[i] {
            (sea_lvl + blended.max(2.0)).min(max_el)
        } else {
            (sea_lvl + blended.min(-2.0)).max(min_bath)
        };
        terrain.elevation_m[i] = final_el;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn cliff_modifier_creates_higher_coastal_relief_than_beach() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let base = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());

        let mut beach_t = base.clone();
        beach_t.shoreline_mod.fill(ShorelineModifier::NormalBeach);
        apply_shoreline_modifiers_to_elevation(&mesh, &params, &mut beach_t, 250.0);

        let mut cliff_t = base.clone();
        cliff_t.shoreline_mod.fill(ShorelineModifier::Cliff);
        apply_shoreline_modifiers_to_elevation(&mesh, &params, &mut cliff_t, 250.0);

        let coastal = base.coastal_land_cells(&mesh);
        let mut beach_sum = 0.0_f64;
        let mut cliff_sum = 0.0_f64;
        let mut count = 0usize;
        for (i, &is_c) in coastal.iter().enumerate() {
            if is_c {
                beach_sum += beach_t.elevation_m[i] as f64;
                cliff_sum += cliff_t.elevation_m[i] as f64;
                count += 1;
            }
        }
        assert!(count > 0);
        assert!(
            cliff_sum / count as f64 > beach_sum / count as f64 + 120.0,
            "cliffs should stand noticeably taller than gentle beaches"
        );
    }
}
