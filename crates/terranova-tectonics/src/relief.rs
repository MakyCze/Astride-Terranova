//! Non-tectonic terrain synthesis on Two-Tone masks (auto OR guided by paintable
//! Height-Biome Relief Masks) AND Backward Tectonic Plate generation inferred from
//! painted relief masks (convergent sutures on Mountains/Cliffs/Trenches, divergent
//! boundaries on Rift Valleys/Ocean Ridges, stable interiors on Flatlands/Highlands).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{
    GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier, TerrainRegionKind,
};

use crate::coastline::compute_signed_coast_distance_km;
use crate::landmass::segment_landmasses;
use crate::plates::{
    BoundaryKind, MantleHotspot, PlateGenConfig, PlateKind, TectonicPlate,
    classify_plate_boundaries, recount_plate_cells,
};
use crate::simulation::{TectonicSimConfig, TectonicState};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReliefSynthConfig {
    pub seed: u64,
    /// Smoothing passes feathering transitions between adjacent painted relief biomes (`1..=12`).
    pub blend_passes: usize,
    /// Procedural ridge & terrain detail multiplier (`0.1..=1.5`).
    pub detail_ruggedness: f32,
    /// Keeps the original Two-Tone coastlines intact (`true` recommended).
    pub preserve_coastlines: bool,
}

impl Default for ReliefSynthConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            blend_passes: 4,
            detail_ruggedness: 0.72,
            preserve_coastlines: true,
        }
    }
}

/// Returns `(base_elev_m, span_elev_m, ridge_weight, plateau_flatness)` for a relief region.
#[inline]
fn region_elevation_profile(
    kind: TerrainRegionKind,
    is_land: bool,
    sea: f32,
    max_el: f32,
    min_dry: f32,
    min_bath: f32,
    coast_dist_km: f32,
) -> (f32, f32, f32, f32) {
    let land_h = (max_el - sea).max(500.0);
    let ocean_d = (sea - min_bath).max(500.0);
    let inland_ramp = (coast_dist_km.max(0.0) / 420.0).clamp(0.0, 1.0);
    let offshore_ramp = ((-coast_dist_km).max(0.0) / 520.0).clamp(0.0, 1.0);

    if is_land {
        match kind {
            TerrainRegionKind::Auto => {
                // Automatic non-tectonic continental elevation from coastline distance
                let base = sea + 45.0 + land_h * (0.04 + 0.16 * inland_ramp);
                let span = land_h * (0.08 + 0.42 * inland_ramp);
                (base, span, 0.35 * inland_ramp, 0.0)
            }
            TerrainRegionKind::Flatlands => (sea + 25.0 + land_h * 0.015, land_h * 0.035, 0.0, 0.55),
            TerrainRegionKind::Lowlands => (sea + 15.0 + land_h * 0.01, land_h * 0.075, 0.05, 0.25),
            TerrainRegionKind::Hills => (sea + land_h * 0.07, land_h * 0.16, 0.22, 0.0),
            TerrainRegionKind::Midlands => (sea + land_h * 0.15, land_h * 0.22, 0.42, 0.0),
            TerrainRegionKind::Highlands => (sea + land_h * 0.32, land_h * 0.18, 0.18, 0.65),
            TerrainRegionKind::Mountains => (sea + land_h * 0.36, land_h * 0.52, 0.88, 0.0),
            TerrainRegionKind::ExtremePeaks => (sea + land_h * 0.58, land_h * 0.44, 0.98, 0.0),
            TerrainRegionKind::Cliffs => (sea + land_h * 0.24, land_h * 0.22, 0.45, 0.72),
            TerrainRegionKind::RiftValley => {
                let target_lo = if min_dry < sea - 10.0 && coast_dist_km > 90.0 {
                    min_dry * 0.85
                } else {
                    sea + 15.0
                };
                (target_lo, (sea + 180.0 - target_lo).max(60.0), 0.15, 0.35)
            }
            // If an ocean mask was painted on land, fall back gracefully to Auto land
            _ => {
                let base = sea + 45.0 + land_h * (0.04 + 0.14 * inland_ramp);
                (base, land_h * 0.16, 0.25, 0.0)
            }
        }
    } else {
        match kind {
            TerrainRegionKind::Auto => {
                let base = sea - ocean_d * (0.05 + 0.48 * offshore_ramp);
                let span = ocean_d * (0.04 + 0.16 * offshore_ramp);
                (base, span, 0.20, 0.0)
            }
            TerrainRegionKind::ShallowShelf => (sea - ocean_d * 0.035, ocean_d * 0.04, 0.05, 0.4),
            TerrainRegionKind::AbyssalPlain => (sea - ocean_d * 0.62, ocean_d * 0.14, 0.10, 0.5),
            TerrainRegionKind::OceanRidge => (sea - ocean_d * 0.34, ocean_d * 0.22, 0.85, 0.0),
            TerrainRegionKind::DeepTrench => (sea - ocean_d * 0.88, ocean_d * 0.14, 0.35, 0.0),
            _ => {
                let base = sea - ocean_d * (0.05 + 0.45 * offshore_ramp);
                (base, ocean_d * 0.14, 0.15, 0.0)
            }
        }
    }
}

/// Synthesizes full realistic non-tectonic 3D elevation directly onto a Two-Tone landmask
/// (or existing terrain), automatically or guided by painted `TerrainRegionKind` relief masks.
pub fn synthesize_nontectonic_terrain_from_masks(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    cfg: &ReliefSynthConfig,
) {
    terrain.ensure_relief_mask_len();
    let n = mesh.cell_count();
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;

    let signed_dist = compute_signed_coast_distance_km(mesh, params, &terrain.land_mask);

    // 1. Compute target profile parameters per cell
    let mut base_v = vec![0.0_f32; n];
    let mut span_v = vec![0.0_f32; n];
    let mut ridge_v = vec![0.0_f32; n];
    let mut plat_v = vec![0.0_f32; n];

    for i in 0..n {
        let is_land = terrain.land_mask[i];
        let kind = terrain.relief_mask[i];
        let (b, s, r, p) =
            region_elevation_profile(kind, is_land, sea, max_el, min_dry, min_bath, signed_dist[i]);
        base_v[i] = b;
        span_v[i] = s;
        ridge_v[i] = r;
        plat_v[i] = p;
        // Automatically tag coastal Cliff relief masks with ShorelineModifier::Cliff
        if is_land && kind == TerrainRegionKind::Cliffs && signed_dist[i] < 220.0 {
            terrain.shoreline_mod[i] = ShorelineModifier::Cliff;
        }
    }

    // 2. Smooth transitions between painted relief regions (separately on land vs. ocean so coastlines stay crisp!)
    let passes = cfg.blend_passes.clamp(0, 12);
    let mut b_tmp = vec![0.0_f32; n];
    let mut s_tmp = vec![0.0_f32; n];
    let mut r_tmp = vec![0.0_f32; n];
    let mut p_tmp = vec![0.0_f32; n];
    for _ in 0..passes {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let is_l = terrain.land_mask[i];
                // Keep Cliffs sharp near their edges!
                let self_w = if terrain.relief_mask[i] == TerrainRegionKind::Cliffs {
                    3.2_f32
                } else {
                    1.2_f32
                };
                let mut sb = base_v[i] * self_w;
                let mut ss = span_v[i] * self_w;
                let mut sr = ridge_v[i] * self_w;
                let mut sp = plat_v[i] * self_w;
                let mut w_tot = self_w;
                for &nb in mesh.cell_neighbors(i) {
                    let nbi = nb as usize;
                    if terrain.land_mask[nbi] == is_l {
                        sb += base_v[nbi];
                        ss += span_v[nbi];
                        sr += ridge_v[nbi];
                        sp += plat_v[nbi];
                        w_tot += 1.0;
                    }
                }
                (sb / w_tot, ss / w_tot, sr / w_tot, sp / w_tot)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .enumerate()
            .for_each(|(i, (b, s, r, p))| {
                b_tmp[i] = b;
                s_tmp[i] = s;
                r_tmp[i] = r;
                p_tmp[i] = p;
            });
        std::mem::swap(&mut base_v, &mut b_tmp);
        std::mem::swap(&mut span_v, &mut s_tmp);
        std::mem::swap(&mut ridge_v, &mut r_tmp);
        std::mem::swap(&mut plat_v, &mut p_tmp);
    }

    // 3. Evaluate 3D spherical FBM + Ridged multifractal detail scaled by relief profiles
    let seed_i = (cfg.seed & 0x7fff_ffff) as i32;
    let mut fbm = FastNoiseLite::with_seed(seed_i);
    fbm.set_noise_type(Some(NoiseType::OpenSimplex2));
    fbm.set_fractal_type(Some(FractalType::FBm));
    fbm.set_fractal_octaves(Some(5));
    fbm.set_frequency(Some(3.4));

    let mut ridged = FastNoiseLite::with_seed(seed_i.wrapping_add(7919));
    ridged.set_noise_type(Some(NoiseType::OpenSimplex2));
    ridged.set_fractal_type(Some(FractalType::Ridged));
    ridged.set_fractal_octaves(Some(5));
    ridged.set_frequency(Some(4.6));

    let mut fine = FastNoiseLite::with_seed(seed_i.wrapping_add(19937));
    fine.set_noise_type(Some(NoiseType::OpenSimplex2));
    fine.set_fractal_type(Some(FractalType::FBm));
    fine.set_fractal_octaves(Some(4));
    fine.set_frequency(Some(11.5));

    let rug = cfg.detail_ruggedness.clamp(0.1, 1.5);

    let new_elev: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = mesh.pos_dvec3(i);
            let is_land = terrain.land_mask[i];
            let n_fbm = (fbm.get_noise_3d(p.x, p.y, p.z) * 0.5 + 0.5).clamp(0.0, 1.0);
            let n_rid = (ridged.get_noise_3d(p.x, p.y, p.z) * 0.5 + 0.5)
                .clamp(0.0, 1.0)
                .powf(1.45);
            let n_fine = fine.get_noise_3d(p.x, p.y, p.z) * 0.14 * rug;

            let rw = ridge_v[i].clamp(0.0, 1.0);
            let mut h_fac = n_fbm * (1.0 - rw) + n_rid * rw + n_fine;
            // Plateau/Highland/Cliff terracing flattens tops while keeping steep flanks!
            let pf = plat_v[i].clamp(0.0, 0.9);
            if pf > 0.05 {
                let terraced = (h_fac * 2.2).tanh();
                h_fac = h_fac * (1.0 - pf) + terraced * pf;
            }
            h_fac = (h_fac * (0.55 + 0.45 * rug)).clamp(0.0, 1.15);

            let mut el = base_v[i] + span_v[i] * h_fac;
            if is_land {
                // Smooth coastal taper unless Cliffs or RiftValley are explicitly painted
                let kind = terrain.relief_mask[i];
                if kind != TerrainRegionKind::Cliffs && kind != TerrainRegionKind::RiftValley {
                    let coast_fade = (signed_dist[i].max(0.0) / 140.0).clamp(0.08, 1.0);
                    el = sea + (el - sea) * coast_fade;
                }
                if cfg.preserve_coastlines {
                    if kind == TerrainRegionKind::RiftValley && signed_dist[i] > 80.0 {
                        el = el.clamp(min_dry, max_el);
                    } else {
                        el = el.clamp(sea + 8.0, max_el);
                    }
                } else {
                    el = el.clamp(min_bath, max_el);
                }
            } else if cfg.preserve_coastlines {
                el = el.clamp(min_bath, sea - 12.0);
            } else {
                el = el.clamp(min_bath, max_el);
            }
            el
        })
        .collect();

    terrain.elevation_m = new_elev;
    terrain.two_tone_mode = false;
    if !cfg.preserve_coastlines {
        terrain.classify_ocean_and_dry_depressions(mesh, sea, min_dry);
    }
    segment_landmasses(mesh, params, terrain);
}

#[derive(Copy, Clone)]
struct QueueNode {
    cost: f64,
    cell: usize,
    plate_idx: usize,
}
impl PartialEq for QueueNode {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for QueueNode {}
impl PartialOrd for QueueNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueueNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
    }
}

/// Backward Tectonic Plate Generation from Painted Height-Biome Relief Masks:
/// - Snaps plate boundaries along painted Mountains, Extreme Peaks, Cliffs, Rift Valleys,
///   Mid-Ocean Ridges, and Deep Trenches.
/// - Solves plate Euler rotation poles BACKWARDS so adjacent plates converge across painted
///   mountain/trench belts and diverge across painted rift valleys & mid-ocean ridges!
pub fn infer_tectonics_from_relief_masks(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    gen_cfg: PlateGenConfig,
) -> TectonicState {
    terrain.ensure_relief_mask_len();
    let n = mesh.cell_count();
    let plate_count = gen_cfg.plate_count.clamp(4, 32) as usize;

    // 1. Barrier cost field: Mountains/Peaks/Cliffs/Rifts/Ridges/Trenches act as high-cost
    //    plate-boundary attractors so Dijkstra growth stops cleanly right on those sutures!
    let mut barrier_cost = vec![1.0_f64; n];
    let mut is_boundary_feature = vec![false; n];
    for i in 0..n {
        let m = terrain.relief_mask[i];
        let (c, feat) = match m {
            TerrainRegionKind::ExtremePeaks => (9.5, true),
            TerrainRegionKind::Mountains => (7.5, true),
            TerrainRegionKind::DeepTrench => (8.0, true),
            TerrainRegionKind::OceanRidge => (6.8, true),
            TerrainRegionKind::RiftValley => (6.5, true),
            TerrainRegionKind::Cliffs => (5.2, true),
            _ => (1.0, false),
        };
        barrier_cost[i] = c;
        is_boundary_feature[i] = feat;
    }

    // 2. Select well-spaced plate seeds preferentially inside non-boundary stable interiors
    //    (Flatlands, Lowlands, Highlands, AbyssalPlain) so seeds land on OPPOSITE sides of mountain belts!
    let mut rng = gen_cfg.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_f = || -> f64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut seed_cells: Vec<usize> = Vec::with_capacity(plate_count);
    let mut seed_units: Vec<DVec3> = Vec::with_capacity(plate_count);
    for _ in 0..plate_count {
        let mut best_cell = (next_f() * n as f64) as usize % n;
        let mut best_score = f64::NEG_INFINITY;
        for _ in 0..36 {
            let cand = (next_f() * n as f64) as usize % n;
            let p = mesh.pos_dvec3(cand);
            let min_d = if seed_units.is_empty() {
                1.5
            } else {
                seed_units
                    .iter()
                    .map(|&s| p.dot(s).clamp(-1.0, 1.0).acos())
                    .fold(f64::INFINITY, f64::min)
            };
            let penalty = if is_boundary_feature[cand] { 0.35 } else { 1.0 };
            let score = min_d * penalty;
            if score > best_score {
                best_score = score;
                best_cell = cand;
            }
        }
        seed_cells.push(best_cell);
        seed_units.push(mesh.pos_dvec3(best_cell));
    }

    // 3. Multi-source Dijkstra growth weighted by `barrier_cost`
    let mut dist = vec![f64::INFINITY; n];
    let mut plate_id = vec![0u16; n];
    let mut heap = BinaryHeap::with_capacity(n / 4);

    for (pi, &sc) in seed_cells.iter().enumerate() {
        dist[sc] = 0.0;
        plate_id[sc] = (pi + 1) as u16;
        heap.push(QueueNode {
            cost: 0.0,
            cell: sc,
            plate_idx: pi,
        });
    }

    let mut warp = FastNoiseLite::with_seed((gen_cfg.seed & 0x7fff_ffff) as i32);
    warp.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp.set_frequency(Some(3.5));

    while let Some(top) = heap.pop() {
        if top.cost > dist[top.cell] + 1e-9 {
            continue;
        }
        let p0 = mesh.pos_dvec3(top.cell);
        for &nb in mesh.cell_neighbors(top.cell) {
            let nbi = nb as usize;
            let p1 = mesh.pos_dvec3(nbi);
            let edge_arc = (p1 - p0).length().max(1e-5);
            let jag = 1.0
                + (gen_cfg.boundary_jaggedness as f64)
                    * 0.35
                    * (warp.get_noise_3d(p1.x, p1.y, p1.z) as f64);
            let step_cost = edge_arc * barrier_cost[nbi] * jag.max(0.4);
            let nc = top.cost + step_cost;
            if nc < dist[nbi] {
                dist[nbi] = nc;
                plate_id[nbi] = (top.plate_idx + 1) as u16;
                heap.push(QueueNode {
                    cost: nc,
                    cell: nbi,
                    plate_idx: top.plate_idx,
                });
            }
        }
    }

    for pid in &mut plate_id {
        if *pid == 0 {
            *pid = 1;
        }
    }

    // 4. Compute plate centroids & continental vs. oceanic classification
    let mut centroid_sum = vec![DVec3::ZERO; plate_count];
    let mut land_cnt = vec![0usize; plate_count];
    let mut tot_cnt = vec![0usize; plate_count];
    for i in 0..n {
        let pi = (plate_id[i] as usize).saturating_sub(1).min(plate_count - 1);
        centroid_sum[pi] += mesh.pos_dvec3(i);
        tot_cnt[pi] += 1;
        if terrain.land_mask[i] {
            land_cnt[pi] += 1;
        }
    }
    let centroids: Vec<DVec3> = centroid_sum
        .iter()
        .enumerate()
        .map(|(pi, &s)| {
            if s.length_squared() > 1e-6 {
                s.normalize()
            } else {
                seed_units[pi]
            }
        })
        .collect();

    // 5. Backward Kinematics Inference: accumulate convergent pushes across painted Mountain/Cliff/Trench
    //    boundaries and divergent pulls across painted RiftValley/OceanRidge boundaries!
    let mut vel_accum = vec![DVec3::ZERO; plate_count];
    let mut vel_weight = vec![0.0_f64; plate_count];

    for i in 0..n {
        let pi = (plate_id[i] as usize).saturating_sub(1).min(plate_count - 1);
        let p_i = mesh.pos_dvec3(i);
        for &nb in mesh.cell_neighbors(i) {
            let nbi = nb as usize;
            let pj = (plate_id[nbi] as usize).saturating_sub(1).min(plate_count - 1);
            if pi == pj {
                continue;
            }
            let r_i = terrain.relief_mask[i];
            let r_j = terrain.relief_mask[nbi];
            let desire = |r: TerrainRegionKind| -> f64 {
                match r {
                    TerrainRegionKind::ExtremePeaks => 2.5,
                    TerrainRegionKind::Mountains | TerrainRegionKind::DeepTrench => 2.0,
                    TerrainRegionKind::Cliffs => 1.4,
                    TerrainRegionKind::RiftValley | TerrainRegionKind::OceanRidge => -2.0,
                    _ => 0.0,
                }
            };
            let d = desire(r_i) + desire(r_j);
            if d.abs() > 0.1 {
                // Vector pointing from plate i toward plate j across the boundary
                let p_j = mesh.pos_dvec3(nbi);
                let cross_dir = (p_j - p_i).normalize_or_zero();
                // Convergent (d > 0): plate i moves toward plate j; Divergent (d < 0): moves away!
                vel_accum[pi] += cross_dir * d;
                vel_weight[pi] += d.abs();
            }
        }
    }

    let r_km = params.radius_km().max(250.0);
    let palette: [[u8; 3]; 12] = [
        [214, 108, 92],
        [92, 168, 214],
        [114, 194, 126],
        [224, 178, 86],
        [168, 122, 212],
        [88, 196, 184],
        [224, 132, 168],
        [146, 182, 92],
        [102, 132, 218],
        [218, 146, 88],
        [124, 172, 152],
        [186, 114, 142],
    ];

    let mut plates = Vec::with_capacity(plate_count);
    for pi in 0..plate_count {
        let c = centroids[pi];
        let kind = if tot_cnt[pi] > 0 && (land_cnt[pi] as f64 / tot_cnt[pi] as f64) > 0.28 {
            PlateKind::Continental
        } else {
            PlateKind::Oceanic
        };

        // Project desired tangent velocity onto tangent plane at centroid `c`
        let raw_v = if vel_weight[pi] > 0.5 {
            let v = vel_accum[pi] / vel_weight[pi];
            v - c * c.dot(v)
        } else {
            // Fallback smooth deterministic drift direction for unconstrained plates
            let rand_v = DVec3::new(next_f() - 0.5, next_f() - 0.5, next_f() - 0.5);
            rand_v - c * c.dot(rand_v)
        };
        let tang_dir = if raw_v.length_squared() > 1e-8 {
            raw_v.normalize()
        } else {
            c.any_orthonormal_vector()
        };

        // Convert tangent drift direction at centroid `c` into Euler rotation axis `axis = c × tang_dir`
        // since `v = omega * (axis × c) = omega * ((c × tang_dir) × c) = omega * tang_dir`!
        let euler_pole = c.cross(tang_dir).normalize_or_zero();
        let speed_cm_yr = (2.5 + 4.5 * (vel_weight[pi] / 40.0).min(1.0))
            * gen_cfg.drift_speed_scale as f64;
        // 1 cm/yr = 10 km/Ma -> angular speed rad/Ma = (speed_cm_yr * 10) / r_km
        let omega_rad_per_ma = ((speed_cm_yr * 10.0) / r_km).clamp(0.002, 0.09);

        plates.push(TectonicPlate {
            id: (pi + 1) as u16,
            name: format!("Plate {}", pi + 1),
            kind,
            seed_unit: c,
            euler_pole,
            angular_speed_deg_per_ma: omega_rad_per_ma.to_degrees(),
            color_rgb: palette[pi % palette.len()],
            cell_count: tot_cnt[pi],
        });
    }

    // 6. Initialize crustal thickness & ages consistent with painted relief masks
    let mut is_continental = vec![false; n];
    let mut crust_thickness_km = vec![7.0_f32; n];
    let mut crust_age_ma = vec![80.0_f32; n];
    for i in 0..n {
        is_continental[i] = terrain.land_mask[i];
        crust_thickness_km[i] = match terrain.relief_mask[i] {
            TerrainRegionKind::ExtremePeaks => 64.0,
            TerrainRegionKind::Mountains => 52.0,
            TerrainRegionKind::Highlands | TerrainRegionKind::Cliffs => 42.0,
            TerrainRegionKind::Midlands | TerrainRegionKind::Hills => 36.0,
            TerrainRegionKind::RiftValley => 22.0,
            TerrainRegionKind::OceanRidge => 5.5,
            TerrainRegionKind::DeepTrench => 9.0,
            _ if terrain.land_mask[i] => 33.0,
            _ => 7.0,
        };
        crust_age_ma[i] = match terrain.relief_mask[i] {
            TerrainRegionKind::OceanRidge => 2.0,
            TerrainRegionKind::DeepTrench => 175.0,
            _ if terrain.land_mask[i] => 950.0,
            _ => 75.0,
        };
    }

    terrain.plate_id = plate_id;
    recount_plate_cells(&mut plates, &terrain.plate_id);
    let (boundary_kind, boundary_stress) =
        classify_plate_boundaries(mesh, params, &plates, &terrain.plate_id, &is_continental);

    // Seed hotspots
    let mut hotspots = Vec::new();
    for h in 0..gen_cfg.hotspot_count.min(10) {
        let cell = (next_f() * n as f64) as usize % n;
        hotspots.push(MantleHotspot {
            name: format!("Hotspot {}", h + 1),
            enabled: true,
            pos_unit: mesh.pos_dvec3(cell),
            radius_km: (params.diameter_km * 0.032).clamp(120.0, 750.0),
            uplift_m_per_ma: 850.0,
        });
    }

    let sim_cfg = TectonicSimConfig {
        coastline_lock: 1.0,
        ..Default::default()
    };

    let mut state = TectonicState {
        mesh_level: mesh.level,
        time_ma: 0.0,
        gen_cfg,
        sim_cfg,
        plates,
        hotspots,
        is_continental,
        crust_thickness_km,
        crust_age_ma,
        boundary_kind,
        boundary_stress,
        snapshots: Vec::new(),
        active_snapshot_idx: 0,
    };
    state.record_snapshot(terrain);

    // Sanity ensure we don't drop unused import warning
    let _ = BoundaryKind::Interior;
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nontectonic_synthesis_respects_twotone_coastlines_and_relief_masks() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);
        terrain.two_tone_mode = true;
        let center = DVec3::X;
        let mut mtn_cells = Vec::new();
        let mut flat_cells = Vec::new();
        for i in 0..mesh.cell_count() {
            let p = mesh.pos_dvec3(i);
            let d = p.dot(center).clamp(-1.0, 1.0).acos();
            if d < 0.65 {
                terrain.land_mask[i] = true;
                if p.z > 0.15 {
                    terrain.relief_mask[i] = TerrainRegionKind::Mountains;
                    mtn_cells.push(i);
                } else if p.z < -0.15 {
                    terrain.relief_mask[i] = TerrainRegionKind::Flatlands;
                    flat_cells.push(i);
                }
            }
        }
        let orig_mask = terrain.land_mask.clone();
        synthesize_nontectonic_terrain_from_masks(
            &mesh,
            &params,
            &mut terrain,
            &ReliefSynthConfig::default(),
        );
        assert!(!terrain.two_tone_mode);
        assert_eq!(terrain.land_mask, orig_mask);

        let mean_mtn: f32 =
            mtn_cells.iter().map(|&i| terrain.elevation_m[i]).sum::<f32>() / mtn_cells.len() as f32;
        let mean_flat: f32 = flat_cells
            .iter()
            .map(|&i| terrain.elevation_m[i])
            .sum::<f32>()
            / flat_cells.len() as f32;
        assert!(
            mean_mtn > mean_flat + 1500.0,
            "painted Mountains ({mean_mtn:.0} m) should be far higher than Flatlands ({mean_flat:.0} m)"
        );

        let tec = infer_tectonics_from_relief_masks(
            &mesh,
            &params,
            &mut terrain,
            PlateGenConfig::default(),
        );
        assert_eq!(tec.plates.len(), 12);
        assert!(tec.boundary_kind.iter().any(|&b| b != BoundaryKind::Interior));
    }
}
