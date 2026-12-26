//! Procedural planetary map generator (from scratch) on the geodesic sphere.
//!
//! Samples 3D domain-warped FBM & ridged multifractal noise directly on unit-sphere
//! coordinates `(x, y, z)` for zero polar distortion and zero longitude seams.

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::landmass::segment_landmasses;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScratchGenConfig {
    pub seed: i32,
    /// Target fraction of planetary surface above sea level (`0.05..0.90`).
    pub land_fraction: f32,
    /// Macro continental frequency on the unit sphere (`1.0..6.0`).
    pub continent_freq: f32,
    /// Mountain ridge prominence (`0.0..1.0`).
    pub mountain_ruggedness: f32,
    /// Secondary island / archipelago scatter (`0.0..1.0`).
    pub archipelago_amount: f32,
    /// If true, produces a flat two-tone land/sea map (no terrain heightmap mode).
    pub two_tone_only: bool,
}

impl Default for ScratchGenConfig {
    fn default() -> Self {
        Self {
            seed: 1337,
            land_fraction: 0.31,
            continent_freq: 1.9,
            mountain_ruggedness: 0.55,
            archipelago_amount: 0.25,
            two_tone_only: false,
        }
    }
}

pub fn generate_from_scratch(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &ScratchGenConfig,
) -> PlanetTerrain {
    let mut warp_x = FastNoiseLite::with_seed(cfg.seed.wrapping_add(11));
    warp_x.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp_x.set_fractal_type(Some(FractalType::FBm));
    warp_x.set_fractal_octaves(Some(3));
    warp_x.set_frequency(Some(cfg.continent_freq * 0.75));

    let mut warp_y = FastNoiseLite::with_seed(cfg.seed.wrapping_add(23));
    warp_y.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp_y.set_fractal_type(Some(FractalType::FBm));
    warp_y.set_fractal_octaves(Some(3));
    warp_y.set_frequency(Some(cfg.continent_freq * 0.75));

    let mut warp_z = FastNoiseLite::with_seed(cfg.seed.wrapping_add(37));
    warp_z.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp_z.set_fractal_type(Some(FractalType::FBm));
    warp_z.set_fractal_octaves(Some(3));
    warp_z.set_frequency(Some(cfg.continent_freq * 0.75));

    let mut cont = FastNoiseLite::with_seed(cfg.seed);
    cont.set_noise_type(Some(NoiseType::OpenSimplex2));
    cont.set_fractal_type(Some(FractalType::FBm));
    cont.set_fractal_octaves(Some(6));
    cont.set_fractal_lacunarity(Some(2.05));
    cont.set_fractal_gain(Some(0.52));
    cont.set_frequency(Some(cfg.continent_freq));

    let mut ridge = FastNoiseLite::with_seed(cfg.seed.wrapping_add(101));
    ridge.set_noise_type(Some(NoiseType::OpenSimplex2));
    ridge.set_fractal_type(Some(FractalType::Ridged));
    ridge.set_fractal_octaves(Some(5));
    ridge.set_fractal_lacunarity(Some(2.1));
    ridge.set_fractal_gain(Some(0.50));
    ridge.set_frequency(Some(cfg.continent_freq * 2.8));

    let mut islands = FastNoiseLite::with_seed(cfg.seed.wrapping_add(307));
    islands.set_noise_type(Some(NoiseType::OpenSimplex2));
    islands.set_fractal_type(Some(FractalType::FBm));
    islands.set_fractal_octaves(Some(4));
    islands.set_frequency(Some(cfg.continent_freq * 5.2));

    let mut basin_noise = FastNoiseLite::with_seed(cfg.seed.wrapping_add(509));
    basin_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    basin_noise.set_fractal_type(Some(FractalType::FBm));
    basin_noise.set_fractal_octaves(Some(3));
    basin_noise.set_frequency(Some(cfg.continent_freq * 2.1));

    // Step 1: evaluate raw continental score per geodesic cell in parallel
    let raw_scores: Vec<(f64, f64, f64)> = mesh
        .positions
        .par_iter()
        .map(|&pf| {
            let p = pf.as_dvec3();
            let wx = warp_x.get_noise_3d(p.x, p.y, p.z) as f64 * 0.32;
            let wy = warp_y.get_noise_3d(p.x, p.y, p.z) as f64 * 0.32;
            let wz = warp_z.get_noise_3d(p.x, p.y, p.z) as f64 * 0.32;
            let q = (p + glam::DVec3::new(wx, wy, wz)).normalize();

            let c = cont.get_noise_3d(q.x, q.y, q.z) as f64;
            let isl = islands.get_noise_3d(p.x, p.y, p.z) as f64;
            let r = (ridge.get_noise_3d(q.x, q.y, q.z) as f64 * 0.5 + 0.5).clamp(0.0, 1.0);
            let b = basin_noise.get_noise_3d(q.x, q.y, q.z) as f64;

            let base = c + (cfg.archipelago_amount as f64) * 0.24 * isl;
            (base, r, b)
        })
        .collect();

    // Step 2: find percentile threshold matching desired `land_fraction`
    let mut sorted_bases: Vec<f64> = raw_scores.iter().map(|&(b, _, _)| b).collect();
    sorted_bases.sort_by(|a, b| a.total_cmp(b));
    let ocean_frac = (1.0 - cfg.land_fraction.clamp(0.02, 0.96)) as f64;
    let thresh_idx = ((sorted_bases.len() - 1) as f64 * ocean_frac).round() as usize;
    let sea_thresh = sorted_bases[thresh_idx.min(sorted_bases.len() - 1)];

    let max_above = (sorted_bases.last().copied().unwrap_or(1.0) - sea_thresh).max(0.05);
    let max_below = (sea_thresh - sorted_bases.first().copied().unwrap_or(-1.0)).max(0.05);

    let mut terrain = PlanetTerrain::new_ocean(mesh, -2800.0);
    terrain.two_tone_mode = cfg.two_tone_only;
    let sea_lvl = params.sea_level_m;
    let max_el = params.max_elevation_m;
    let min_dry = params.min_dry_land_m.min(sea_lvl);
    let min_bath = params.min_bathymetry_m;
    let rug = cfg.mountain_ruggedness.clamp(0.0, 1.0) as f64;
    let has_dry_basins = min_dry < sea_lvl - 5.0;

    for (i, &(base, r, b_n)) in raw_scores.iter().enumerate() {
        let rel = base - sea_thresh;
        let is_land = rel >= 0.0;
        terrain.land_mask[i] = is_land;

        if cfg.two_tone_only {
            terrain.elevation_m[i] = if is_land {
                (sea_lvl + 350.0) as f32
            } else {
                (sea_lvl - 2800.0) as f32
            };
        } else if is_land {
            let norm = (rel / max_above).clamp(0.0, 1.0);
            // Gentle lowlands near coasts, sharp alpine belts inland driven by ridged noise
            let plain = norm.powf(1.35) * 0.48;
            let mountain = norm.powf(0.85) * r.powf(1.8) * (0.20 + 0.62 * rug);
            let max_above_sea = (max_el - sea_lvl).max(100.0);
            let mut h = (plain + mountain).min(1.0) * max_above_sea;
            // Carve occasional enclosed dry below-sea-level interior basins when `min_dry_land_m < sea_level_m`
            if has_dry_basins && norm > 0.24 && norm < 0.62 && b_n < -0.34 {
                let dep = ((-0.34 - b_n) / 0.45).clamp(0.0, 1.0).powf(1.4);
                let target_dry = min_dry - sea_lvl; // negative meters
                h = h * (1.0 - dep) + target_dry * dep;
            }
            terrain.elevation_m[i] = (sea_lvl + h.clamp(min_dry - sea_lvl, max_above_sea)) as f32;
        } else {
            let norm = (-rel / max_below).clamp(0.0, 1.0);
            let shelf = if norm < 0.14 {
                (norm / 0.14) * 0.06
            } else {
                0.06 + ((norm - 0.14) / 0.86).powf(0.72) * 0.94
            };
            let abyssal_ridge = (r - 0.5) * 0.12 * (1.0 - shelf * 0.4);
            let depth = ((shelf - abyssal_ridge).clamp(0.005, 1.0)) * (min_bath - sea_lvl);
            terrain.elevation_m[i] = (sea_lvl + depth) as f32;
        }
    }

    if !cfg.two_tone_only && has_dry_basins {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl as f32, min_dry as f32);
    }

    segment_landmasses(mesh, params, &mut terrain);
    terrain
}
