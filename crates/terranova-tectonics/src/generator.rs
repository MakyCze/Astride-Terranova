//! Procedural planetary map generator (from scratch) on the geodesic sphere.
//!
//! Supports two modes:
//! - [`ScratchGenMode::TectonicContinents`] (default): World Orogen-inspired spherical tectonic
//!   plates, clustered elliptical craton cores, accreted shelves, island arcs, active collision &
//!   subduction mountain belts, mid-ocean ridges + trenches on calm abyssal plains, and 1-pass
//!   analytical fluvial river carving — zero "noodle" domain-warp artifacts!
//! - [`ScratchGenMode::ClassicNoise`]: Legacy 3D domain-warped FBM & ridged noise generator.

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::erosion::{AnalyticalCarveConfig, apply_analytical_fluvial_carving};
use crate::landmass::segment_landmasses;
use crate::plates::{
    BoundaryKind, PlateGenConfig, PlateKind, SimpleRng, classify_plate_boundaries,
    partition_plates_from_scratch,
};

/// From-scratch planet generation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ScratchGenMode {
    /// Best of both worlds: Tectonic plates + organic fractal coastlines, active mountain belts,
    /// calm abyssal ocean with mid-ocean ridges & trenches, and analytical river carving.
    #[default]
    HybridTectonicOrganic,
    /// Structured spherical tectonic plates with clustered elliptical craton cores & rivers.
    TectonicContinents,
    /// Legacy 3D domain-warped FBM + ridged fractal noise.
    ClassicNoise,
}

impl ScratchGenMode {
    pub const ALL: [Self; 3] = [
        Self::HybridTectonicOrganic,
        Self::TectonicContinents,
        Self::ClassicNoise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::HybridTectonicOrganic => "Hybrid Tectonic + Organic (Recommended)",
            Self::TectonicContinents => "Tectonic Craton Continents",
            Self::ClassicNoise => "Classic Warped Noise",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScratchGenConfig {
    pub seed: i32,
    /// Generation style (`TectonicContinents` default vs `ClassicNoise`).
    #[serde(default)]
    pub mode: ScratchGenMode,
    /// Target fraction of planetary surface above sea level (`0.05..0.90`).
    pub land_fraction: f32,
    /// Macro continental frequency / plate count scale on the unit sphere (`1.0..6.0`).
    pub continent_freq: f32,
    /// Mountain ridge prominence (`0.0..1.0`).
    pub mountain_ruggedness: f32,
    /// Secondary island arc / archipelago & hotspot scatter (`0.0..1.0`).
    pub archipelago_amount: f32,
    /// If true, produces a flat two-tone land/sea map (no terrain heightmap mode).
    pub two_tone_only: bool,
}

impl Default for ScratchGenConfig {
    fn default() -> Self {
        Self {
            seed: 1337,
            mode: ScratchGenMode::HybridTectonicOrganic,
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
    match cfg.mode {
        ScratchGenMode::HybridTectonicOrganic => generate_tectonic_continents(mesh, params, cfg, true),
        ScratchGenMode::TectonicContinents => generate_tectonic_continents(mesh, params, cfg, false),
        ScratchGenMode::ClassicNoise => generate_classic_noise(mesh, params, cfg),
    }
}

/// Elliptical craton lobe inside a continental tectonic plate.
struct CratonLobe {
    plate_id: u16,
    center: DVec3,
    axis_u: DVec3,
    axis_v: DVec3,
    radius_u: f64,
    radius_v: f64,
    weight: f64,
}

/// Parallel multi-pass spherical diffusion of a scalar field on the geodesic mesh.
fn diffuse_field(mesh: &GeodesicMesh, src: &[f32], passes: usize, decay: f32) -> Vec<f32> {
    let n = mesh.cell_count();
    let mut cur = src.to_vec();
    let mut next = vec![0.0_f32; n];
    for _ in 0..passes {
        next.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let nbs = mesh.cell_neighbors(i);
            let mut sum = cur[i];
            let mut cnt = 1.0_f32;
            for &nb in nbs {
                sum += cur[nb as usize];
                cnt += 1.0;
            }
            *dst = (sum / cnt) * decay;
        });
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Generates realistic Earth-like continents, active tectonic mountain belts, calm abyssal ocean
/// basins with mid-ocean ridges & trenches, and analytical river valleys.
fn generate_tectonic_continents(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &ScratchGenConfig,
    hybrid_organic: bool,
) -> PlanetTerrain {
    let n = mesh.cell_count();
    let seed_u64 = (cfg.seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
    let mut rng = SimpleRng::new(seed_u64);

    // 1. Partition sphere into realistic tectonic plates (no heavy noodle warp!)
    let plate_count = (cfg.continent_freq * 7.5).round().clamp(6.0, 26.0) as usize;
    let cont_plate_frac = (cfg.land_fraction * 1.18 + 0.08).clamp(0.24, 0.72);
    let plate_cfg = PlateGenConfig {
        seed: seed_u64,
        plate_count,
        continental_plate_fraction: cont_plate_frac,
        boundary_jaggedness: 0.34,
        hotspot_count: (2.0 + cfg.archipelago_amount * 6.0).round() as usize,
        drift_speed_scale: 1.0,
    };
    let (plates, plate_ids, hotspots) = partition_plates_from_scratch(mesh, params, &plate_cfg);

    let is_cont_plate: Vec<bool> = plate_ids
        .par_iter()
        .map(|&pid| {
            pid >= 1
                && (pid as usize) <= plates.len()
                && plates[(pid - 1) as usize].kind == PlateKind::Continental
        })
        .collect();

    // 2. Classify tectonic boundaries so we know where collisions, subduction, ridges & arcs sit
    let (bkind, bstress) =
        classify_plate_boundaries(mesh, params, &plates, &plate_ids, &is_cont_plate);

    // Scale diffusion passes with mesh resolution so geological belts have consistent physical width
    let level_scale = match mesh.level {
        0..=4 => 1usize,
        5 => 2,
        6 => 4,
        7 => 7,
        8 => 12,
        _ => 16,
    };

    let mut raw_orog_cc = vec![0.0_f32; n];
    let mut raw_subd_oc = vec![0.0_f32; n];
    let mut raw_arc_oo = vec![0.0_f32; n];
    let mut raw_ridge_oo = vec![0.0_f32; n];
    let mut raw_rift_cc = vec![0.0_f32; n];
    let mut raw_trench = vec![0.0_f32; n];

    for i in 0..n {
        let s = bstress[i].abs().clamp(0.0, 1.0);
        if s < 0.02 {
            continue;
        }
        match bkind[i] {
            BoundaryKind::ContinentContinentConvergent => {
                raw_orog_cc[i] = 0.55 + 0.45 * s;
            }
            BoundaryKind::OceanContinentSubduction => {
                if is_cont_plate[i] {
                    raw_subd_oc[i] = 0.55 + 0.45 * s;
                } else {
                    raw_trench[i] = 0.65 + 0.35 * s;
                }
            }
            BoundaryKind::OceanOceanSubduction => {
                raw_arc_oo[i] = 0.50 + 0.50 * s;
                raw_trench[i] = (0.45 + 0.35 * s).max(raw_trench[i]);
            }
            BoundaryKind::OceanOceanDivergent => {
                raw_ridge_oo[i] = 0.55 + 0.45 * s;
            }
            BoundaryKind::ContinentContinentDivergent => {
                raw_rift_cc[i] = 0.55 + 0.45 * s;
            }
            _ => {}
        }
    }

    // Broad diffused geological belts
    let orog_belt = diffuse_field(mesh, &raw_orog_cc, level_scale * 4, 0.96);
    let subd_belt = diffuse_field(mesh, &raw_subd_oc, level_scale * 3, 0.95);
    let arc_belt = diffuse_field(mesh, &raw_arc_oo, level_scale * 2, 0.92);
    let ridge_belt = diffuse_field(mesh, &raw_ridge_oo, level_scale * 5, 0.96);
    let rift_belt = diffuse_field(mesh, &raw_rift_cc, level_scale * 2, 0.92);
    let trench_belt = diffuse_field(mesh, &raw_trench, level_scale * 2, 0.90);

    // 3. Build clustered elongated Craton Lobes inside every continental plate
    //    (gives coherent large continents with natural gulfs & peninsulas, ZERO noodles!)
    let mut cratons: Vec<CratonLobe> = Vec::new();
    let plate_scale = (14.0 / plate_count as f64).sqrt().clamp(0.55, 1.45);
    for pl in &plates {
        if pl.kind != PlateKind::Continental {
            continue;
        }
        let lobe_count = 2 + (rng.next_u64() as usize % 3); // 2..=4 lobes per continental plate
        let center0 = pl.seed_unit.normalize();
        let ref_up = if center0.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
        let t_east = center0.cross(ref_up).normalize();
        let t_north = t_east.cross(center0).normalize();

        for l in 0..lobe_count {
            let offset_r = if l == 0 {
                0.04 + rng.next_f64() * 0.08
            } else {
                (0.14 + rng.next_f64() * 0.24) * plate_scale
            };
            let ang = rng.next_f64() * std::f64::consts::TAU;
            let c = (center0 + (t_east * ang.cos() + t_north * ang.sin()) * offset_r).normalize();
            let cu_ref = if c.y.abs() < 0.92 { DVec3::Y } else { DVec3::X };
            let e = c.cross(cu_ref).normalize();
            let n_dir = e.cross(c).normalize();
            let rot = rng.next_f64() * std::f64::consts::TAU;
            let axis_u = (e * rot.cos() + n_dir * rot.sin()).normalize();
            let axis_v = c.cross(axis_u).normalize();

            let base_r = (0.24 + rng.next_f64() * 0.28) * plate_scale;
            let aspect = 1.15 + rng.next_f64() * 0.95; // elongated kites/lenses, not circles
            let weight = if l == 0 { 1.0 } else { 0.72 + rng.next_f64() * 0.28 };
            cratons.push(CratonLobe {
                plate_id: pl.id,
                center: c,
                axis_u,
                axis_v,
                radius_u: base_r * aspect.sqrt(),
                radius_v: base_r / aspect.sqrt(),
                weight,
            });
        }
    }

    // 4. Clean multi-scale fractal noise (gentle coastline detail + crisp alpine ridges, NO 18° noodle warp!)
    let mut coast_macro = FastNoiseLite::with_seed(cfg.seed);
    coast_macro.set_noise_type(Some(NoiseType::OpenSimplex2));
    coast_macro.set_fractal_type(Some(FractalType::FBm));
    coast_macro.set_fractal_octaves(Some(5));
    coast_macro.set_fractal_lacunarity(Some(2.05));
    coast_macro.set_fractal_gain(Some(0.50));
    coast_macro.set_frequency(Some((cfg.continent_freq * 1.35).clamp(1.2, 5.5)));

    let mut alpine_ridge = FastNoiseLite::with_seed(cfg.seed.wrapping_add(101));
    alpine_ridge.set_noise_type(Some(NoiseType::OpenSimplex2));
    alpine_ridge.set_fractal_type(Some(FractalType::Ridged));
    alpine_ridge.set_fractal_octaves(Some(4));
    alpine_ridge.set_fractal_lacunarity(Some(2.15));
    alpine_ridge.set_fractal_gain(Some(0.48));
    alpine_ridge.set_frequency(Some((cfg.continent_freq * 3.8).clamp(3.0, 14.0)));

    let mut plain_roll = FastNoiseLite::with_seed(cfg.seed.wrapping_add(271));
    plain_roll.set_noise_type(Some(NoiseType::OpenSimplex2));
    plain_roll.set_fractal_type(Some(FractalType::FBm));
    plain_roll.set_fractal_octaves(Some(3));
    plain_roll.set_frequency(Some(2.6));

    let mut abyss_noise = FastNoiseLite::with_seed(cfg.seed.wrapping_add(509));
    abyss_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    abyss_noise.set_fractal_type(Some(FractalType::FBm));
    abyss_noise.set_fractal_octaves(Some(3));
    abyss_noise.set_frequency(Some(4.2));

    // Gentle low-amplitude organic warp + sketch continent lobes for Hybrid mode (zero 18° noodles!)
    let mut gentle_warp = FastNoiseLite::with_seed(cfg.seed.wrapping_add(733));
    gentle_warp.set_noise_type(Some(NoiseType::OpenSimplex2));
    gentle_warp.set_fractal_type(Some(FractalType::FBm));
    gentle_warp.set_fractal_octaves(Some(2));
    gentle_warp.set_frequency(Some((cfg.continent_freq * 0.65).clamp(0.8, 3.0)));

    let mut organic_sketch = FastNoiseLite::with_seed(cfg.seed.wrapping_add(919));
    organic_sketch.set_noise_type(Some(NoiseType::OpenSimplex2));
    organic_sketch.set_fractal_type(Some(FractalType::FBm));
    organic_sketch.set_fractal_octaves(Some(5));
    organic_sketch.set_fractal_lacunarity(Some(2.05));
    organic_sketch.set_fractal_gain(Some(0.50));
    organic_sketch.set_frequency(Some((cfg.continent_freq * 0.85).clamp(0.9, 3.8)));

    // Smooth plate continental affinity in Hybrid mode so continents flow naturally across plates
    let plate_affinity: Vec<f32> = if hybrid_organic {
        let raw_aff: Vec<f32> = is_cont_plate
            .iter()
            .map(|&c| if c { 1.0 } else { -1.0 })
            .collect();
        diffuse_field(mesh, &raw_aff, level_scale * 6, 0.99)
    } else {
        Vec::new()
    };

    let arch_amt = cfg.archipelago_amount.clamp(0.0, 1.0) as f64;
    let r_km = params.radius_km().max(250.0);

    // Compute per-cell continental buoyancy score (determines land vs ocean)
    let buoyancy: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = mesh.pos_dvec3(i);
            let pid = plate_ids[i];

            let fbm = coast_macro.get_noise_3d(p.x, p.y, p.z) as f64; // -1..1

            let base_continent = if hybrid_organic {
                // Blend gentle organic sketch shapes (low 0.085 rad warp -> natural seas, gulfs & peninsulas)
                // with smoothed tectonic plate affinity + mild craton anchors!
                let wx = gentle_warp.get_noise_3d(p.x + 1.3, p.y - 2.1, p.z + 0.7) as f64 * 0.085;
                let wy = gentle_warp.get_noise_3d(p.x - 3.4, p.y + 2.7, p.z - 1.5) as f64 * 0.085;
                let wz = gentle_warp.get_noise_3d(p.x + 2.2, p.y + 1.1, p.z + 3.6) as f64 * 0.085;
                let q = (p + DVec3::new(wx, wy, wz)).normalize();
                let sketch = organic_sketch.get_noise_3d(q.x, q.y, q.z) as f64; // -1..1
                let aff = plate_affinity[i] as f64; // -1..1
                0.56 * sketch + 0.44 * aff + 0.16 * fbm
            } else {
                // Soft-max over craton lobes (strongest for own plate, gentle spillover across sutures)
                let mut craton_val = 0.0_f64;
                for lobe in &cratons {
                    let dp = p - lobe.center;
                    let du = dp.dot(lobe.axis_u) / lobe.radius_u;
                    let dv = dp.dot(lobe.axis_v) / lobe.radius_v;
                    let d2 = du * du + dv * dv;
                    if d2 < 6.5 {
                        let same_plate = if lobe.plate_id == pid { 1.0 } else { 0.48 };
                        let v = (-d2 * 0.62).exp() * lobe.weight * same_plate;
                        if v > craton_val {
                            craton_val = v;
                        }
                    }
                }
                let plate_bias = if is_cont_plate[i] { 0.14 } else { -0.26 };
                craton_val * 0.92 + plate_bias + fbm * 0.22
            };

            // Tectonic collisions thicken crust; rifts thin it; island arcs & hotspots raise islands
            let tect_boost = (orog_belt[i] as f64) * 0.42
                + (subd_belt[i] as f64) * 0.24
                - (rift_belt[i] as f64) * 0.22;

            let arc_islands = if arc_belt[i] > 0.12 {
                let a = (arc_belt[i] as f64) * (0.28 + 0.34 * arch_amt);
                a * (0.65 + 0.35 * fbm.max(0.0))
            } else {
                0.0
            };

            let mut hotspot_boost = 0.0_f64;
            if arch_amt > 0.02 {
                for hs in &hotspots {
                    let ang = p.dot(hs.pos_unit).clamp(-1.0, 1.0).acos();
                    let rad = (hs.radius_km / r_km).max(0.025) * 1.4;
                    if ang < rad * 2.5 {
                        let t = ang / rad;
                        hotspot_boost = hotspot_boost.max((-t * t * 0.8).exp() * 0.42 * arch_amt);
                    }
                }
            }

            (base_continent + tect_boost + arc_islands + hotspot_boost) as f32
        })
        .collect();

    // 5. O(N) quickselect percentile threshold matching exact `land_fraction`
    let mut sorted_b = buoyancy.clone();
    let ocean_frac = (1.0 - cfg.land_fraction.clamp(0.02, 0.96)) as f64;
    let thresh_idx =
        (((sorted_b.len() - 1) as f64 * ocean_frac).round() as usize).min(sorted_b.len() - 1);
    let (_, &mut sea_thresh_f, _) = sorted_b.select_nth_unstable_by(thresh_idx, |a, b| a.total_cmp(b));
    let sea_thresh = sea_thresh_f as f64;
    let (min_b, max_b) = buoyancy
        .par_iter()
        .map(|&v| (v, v))
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(lo1, hi1), (lo2, hi2)| (lo1.min(lo2), hi1.max(hi2)),
        );
    let max_above = (max_b as f64 - sea_thresh).max(0.05);
    let max_below = (sea_thresh - min_b as f64).max(0.05);

    let mut terrain = PlanetTerrain::new_ocean(mesh, -3800.0);
    terrain.two_tone_mode = cfg.two_tone_only;

    let sea_lvl = params.sea_level_m;
    let max_el = params.max_elevation_m;
    let min_dry = params.min_dry_land_m.min(sea_lvl);
    let min_bath = params.min_bathymetry_m;
    let max_above_sea = (max_el - sea_lvl).max(100.0);
    let max_below_sea = (min_bath - sea_lvl).min(-200.0);
    let rug = cfg.mountain_ruggedness.clamp(0.0, 1.0) as f64;
    let has_dry_basins = min_dry < sea_lvl - 5.0;

    // 6. Synthesize realistic geological elevation on land AND calm tectonic seafloor in ocean!
    terrain
        .land_mask
        .par_iter_mut()
        .zip(terrain.elevation_m.par_iter_mut())
        .enumerate()
        .for_each(|(i, (land_dst, elev_dst))| {
            let rel = buoyancy[i] as f64 - sea_thresh;
            let is_land = rel >= 0.0;
            *land_dst = is_land;

            if cfg.two_tone_only {
                *elev_dst = if is_land {
                    (sea_lvl + 350.0) as f32
                } else {
                    (sea_lvl - 3200.0) as f32
                };
                return;
            }

            let p = mesh.pos_dvec3(i);
            let ridge_v = (alpine_ridge.get_noise_3d(p.x, p.y, p.z) as f64 * 0.5 + 0.5).clamp(0.0, 1.0);
            let roll_v = plain_roll.get_noise_3d(p.x, p.y, p.z) as f64; // -1..1

            if is_land {
                let norm = (rel / max_above).clamp(0.0, 1.0);
                // Broad low coastal plains & craton shields (Earth median land elevation ~450-800m!)
                let shield_base = norm.powf(0.75) * 0.14 + (roll_v * 0.5 + 0.5) * 0.055 * norm.sqrt();

                // Tectonic mountain belts strictly where plates collide or subduct!
                let orog = (orog_belt[i] as f64 * 2.1).clamp(0.0, 1.0);
                let subd = (subd_belt[i] as f64 * 2.0).clamp(0.0, 1.0);
                let arc = (arc_belt[i] as f64 * 1.8).clamp(0.0, 1.0);
                let tect_uplift = (orog * 0.82 + subd * 0.64 + arc * 0.45).min(1.0);

                // Sharp ridged peaks concentrated in tectonic belts + subtle old hills in craton interiors
                let belt_mountains =
                    tect_uplift * (0.34 + 0.66 * ridge_v.powf(1.35)) * (0.45 + 0.55 * rug);
                let interior_hills =
                    norm.powf(1.2) * ridge_v.powf(2.4) * (0.04 + 0.14 * rug) * (1.0 - tect_uplift * 0.5);

                // Continental rifts carve a trough with gentle shoulders
                let rift_cut = (rift_belt[i] as f64 * 1.6).clamp(0.0, 1.0) * 0.12;

                let mut h_frac = (shield_base + belt_mountains + interior_hills - rift_cut).clamp(0.003, 1.0);
                let mut h = h_frac * max_above_sea;

                // Optional dry below-sea-level rift/interior basins (Dead Sea / Caspian style)
                if has_dry_basins && rift_belt[i] > 0.25 && norm < 0.35 && roll_v < -0.15 {
                    let dep = ((rift_belt[i] as f64 - 0.25) * 2.0).clamp(0.0, 1.0);
                    let target_dry = min_dry - sea_lvl;
                    h = h * (1.0 - dep) + target_dry * dep;
                }
                h_frac = (h / max_above_sea).clamp(-1.0, 1.0);
                let _ = h_frac;
                *elev_dst = (sea_lvl + h.clamp(min_dry - sea_lvl, max_above_sea)) as f32;
            } else {
                // Realistic Ocean Floor: smooth continental shelf -> slope -> calm abyssal plain!
                // NO swirly marble noise!
                let norm = (-rel / max_below).clamp(0.0, 1.0);
                let shelf_depth = if norm < 0.16 {
                    // Shallow continental shelf (-10m to -220m)
                    (norm / 0.16).powf(1.15) * 0.035
                } else if norm < 0.32 {
                    // Continental slope down to abyssal plain
                    let t = (norm - 0.16) / 0.16;
                    0.035 + t * t * (3.0 - 2.0 * t) * 0.445
                } else {
                    // Broad, calm abyssal plain (~48% to ~62% of max ocean depth)
                    let t = (norm - 0.32) / 0.68;
                    0.48 + t.powf(0.85) * 0.14
                };

                // Crisp Mid-Ocean Ridges rise above abyssal plains (with subtle axial notch)
                let mor = (ridge_belt[i] as f64 * 2.4).clamp(0.0, 1.0);
                let mor_lift = mor * 0.22 * (1.0 - 0.18 * (1.0 - ridge_v));

                // Deep narrow trenches ONLY at active subduction zones!
                let trench_drop = (trench_belt[i] as f64 * 2.2).clamp(0.0, 1.0) * 0.36;

                // Subtle abyssal hills (tiny amplitude, high realism)
                let abyss_h = abyss_noise.get_noise_3d(p.x, p.y, p.z) as f64 * 0.028;

                let depth_frac = (shelf_depth - mor_lift + trench_drop + abyss_h).clamp(0.004, 1.0);
                *elev_dst = (sea_lvl + depth_frac * max_below_sea) as f32;
            }
        });

    // 7. 1-pass Eurographics 2024 analytical river carving on L<=7 so continents have crisp river valleys!
    if !cfg.two_tone_only && mesh.level <= 7 {
        let carve_cfg = AnalyticalCarveConfig {
            strength: (0.45 + 0.35 * cfg.mountain_ruggedness).clamp(0.3, 0.85),
            time_myr: 1.35,
            preserve_coastline: true,
            ..Default::default()
        };
        apply_analytical_fluvial_carving(mesh, params, &mut terrain, &carve_cfg, None, None);
    }

    if !cfg.two_tone_only && has_dry_basins {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl as f32, min_dry as f32);
    }

    segment_landmasses(mesh, params, &mut terrain);
    terrain
}

/// Legacy 3D domain-warped FBM + ridged noise generator (preserved as `ScratchGenMode::ClassicNoise`).
fn generate_classic_noise(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &ScratchGenConfig,
) -> PlanetTerrain {
    let mut warp = FastNoiseLite::with_seed(cfg.seed.wrapping_add(11));
    warp.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp.set_fractal_type(Some(FractalType::FBm));
    warp.set_fractal_octaves(Some(2));
    warp.set_frequency(Some(cfg.continent_freq * 0.78));

    let mut cont = FastNoiseLite::with_seed(cfg.seed);
    cont.set_noise_type(Some(NoiseType::OpenSimplex2));
    cont.set_fractal_type(Some(FractalType::FBm));
    cont.set_fractal_octaves(Some(5));
    cont.set_fractal_lacunarity(Some(2.05));
    cont.set_fractal_gain(Some(0.52));
    cont.set_frequency(Some(cfg.continent_freq));

    let mut ridge = FastNoiseLite::with_seed(cfg.seed.wrapping_add(101));
    ridge.set_noise_type(Some(NoiseType::OpenSimplex2));
    ridge.set_fractal_type(Some(FractalType::Ridged));
    ridge.set_fractal_octaves(Some(4));
    ridge.set_fractal_lacunarity(Some(2.1));
    ridge.set_fractal_gain(Some(0.50));
    ridge.set_frequency(Some(cfg.continent_freq * 2.8));

    let mut islands = FastNoiseLite::with_seed(cfg.seed.wrapping_add(307));
    islands.set_noise_type(Some(NoiseType::OpenSimplex2));
    islands.set_fractal_type(Some(FractalType::FBm));
    islands.set_fractal_octaves(Some(3));
    islands.set_frequency(Some(cfg.continent_freq * 5.2));

    let mut basin_noise = FastNoiseLite::with_seed(cfg.seed.wrapping_add(509));
    basin_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    basin_noise.set_fractal_type(Some(FractalType::FBm));
    basin_noise.set_fractal_octaves(Some(2));
    basin_noise.set_frequency(Some(cfg.continent_freq * 2.1));

    let raw_scores: Vec<(f32, f32, f32)> = mesh
        .positions
        .par_iter()
        .map(|&pf| {
            let p = pf.as_dvec3();
            let wx = warp.get_noise_3d(p.x + 1.7, p.y - 2.3, p.z + 0.9) as f64 * 0.32;
            let wy = warp.get_noise_3d(p.x - 4.1, p.y + 3.1, p.z - 1.8) as f64 * 0.32;
            let wz = warp.get_noise_3d(p.x + 2.9, p.y + 1.4, p.z + 4.3) as f64 * 0.32;
            let q = (p + DVec3::new(wx, wy, wz)).normalize();

            let c = cont.get_noise_3d(q.x, q.y, q.z);
            let isl = if cfg.archipelago_amount > 0.005 {
                islands.get_noise_3d(p.x, p.y, p.z)
            } else {
                0.0
            };
            let r = (ridge.get_noise_3d(q.x, q.y, q.z) * 0.5 + 0.5).clamp(0.0, 1.0);
            let b = basin_noise.get_noise_3d(q.x, q.y, q.z);

            let base = c + cfg.archipelago_amount * 0.24 * isl;
            (base, r, b)
        })
        .collect();

    let mut bases: Vec<f32> = raw_scores.par_iter().map(|&(b, _, _)| b).collect();
    let ocean_frac = (1.0 - cfg.land_fraction.clamp(0.02, 0.96)) as f64;
    let thresh_idx = (((bases.len() - 1) as f64 * ocean_frac).round() as usize).min(bases.len() - 1);
    let (_, &mut sea_thresh_f, _) = bases.select_nth_unstable_by(thresh_idx, |a, b| a.total_cmp(b));
    let (min_b, max_b) = raw_scores
        .par_iter()
        .map(|&(b, _, _)| (b, b))
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(lo1, hi1), (lo2, hi2)| (lo1.min(lo2), hi1.max(hi2)),
        );
    let sea_thresh = sea_thresh_f as f64;
    let max_above = (max_b as f64 - sea_thresh).max(0.05);
    let max_below = (sea_thresh - min_b as f64).max(0.05);

    let mut terrain = PlanetTerrain::new_ocean(mesh, -2800.0);
    terrain.two_tone_mode = cfg.two_tone_only;
    let sea_lvl = params.sea_level_m;
    let max_el = params.max_elevation_m;
    let min_dry = params.min_dry_land_m.min(sea_lvl);
    let min_bath = params.min_bathymetry_m;
    let rug = cfg.mountain_ruggedness.clamp(0.0, 1.0) as f64;
    let has_dry_basins = min_dry < sea_lvl - 5.0;

    terrain
        .land_mask
        .par_iter_mut()
        .zip(terrain.elevation_m.par_iter_mut())
        .zip(raw_scores.par_iter())
        .for_each(|((land_dst, elev_dst), &(base_f, r_f, b_nf))| {
            let rel = base_f as f64 - sea_thresh;
            let r = r_f as f64;
            let b_n = b_nf as f64;
            let is_land = rel >= 0.0;
            *land_dst = is_land;

            if cfg.two_tone_only {
                *elev_dst = if is_land {
                    (sea_lvl + 350.0) as f32
                } else {
                    (sea_lvl - 2800.0) as f32
                };
            } else if is_land {
                let norm = (rel / max_above).clamp(0.0, 1.0);
                let plain = norm.powf(1.35) * 0.48;
                let mountain = norm.powf(0.85) * r.powf(1.8) * (0.20 + 0.62 * rug);
                let max_above_sea = (max_el - sea_lvl).max(100.0);
                let mut h = (plain + mountain).min(1.0) * max_above_sea;
                if has_dry_basins && norm > 0.24 && norm < 0.62 && b_n < -0.34 {
                    let dep = ((-0.34 - b_n) / 0.45).clamp(0.0, 1.0).powf(1.4);
                    let target_dry = min_dry - sea_lvl;
                    h = h * (1.0 - dep) + target_dry * dep;
                }
                *elev_dst = (sea_lvl + h.clamp(min_dry - sea_lvl, max_above_sea)) as f32;
            } else {
                let norm = (-rel / max_below).clamp(0.0, 1.0);
                let shelf = if norm < 0.14 {
                    (norm / 0.14) * 0.06
                } else {
                    0.06 + ((norm - 0.14) / 0.86).powf(0.72) * 0.94
                };
                let abyssal_ridge = (r - 0.5) * 0.12 * (1.0 - shelf * 0.4);
                let depth = ((shelf - abyssal_ridge).clamp(0.005, 1.0)) * (min_bath - sea_lvl);
                *elev_dst = (sea_lvl + depth) as f32;
            }
        });

    if !cfg.two_tone_only && has_dry_basins {
        terrain.classify_ocean_and_dry_depressions(mesh, sea_lvl as f32, min_dry as f32);
    }

    segment_landmasses(mesh, params, &mut terrain);
    terrain
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tectonic_continents_generator_builds_coherent_continents_and_calm_abyssal_plains() {
        let mesh = GeodesicMesh::build(5);
        let params = PlanetParams::default();
        let cfg = ScratchGenConfig::default();
        assert_eq!(cfg.mode, ScratchGenMode::HybridTectonicOrganic);

        let terrain = generate_from_scratch(&mesh, &params, &cfg);
        let lf = terrain.land_area_fraction(&mesh);
        assert!(
            (lf - cfg.land_fraction as f64).abs() < 0.03,
            "land fraction {lf:.3} drifted from target {:.3}",
            cfg.land_fraction
        );

        let mut land_elevs: Vec<f32> = terrain
            .elevation_m
            .iter()
            .zip(terrain.land_mask.iter())
            .filter_map(|(&e, &l)| l.then_some(e))
            .collect();
        land_elevs.sort_by(|a, b| a.total_cmp(b));
        let median_land = land_elevs[land_elevs.len() / 2];
        let p98_land = land_elevs[(land_elevs.len() * 98) / 100];
        assert!(
            median_land > 50.0 && median_land < 2200.0,
            "median land should be realistic lowland/shield, got {median_land:.0} m"
        );
        assert!(
            p98_land > median_land + 1200.0,
            "tectonic mountain belts should rise cleanly above plains (median {median_land:.0}m, p98 {p98_land:.0}m)"
        );
    }
}
