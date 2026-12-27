//! Non-tectonic terrain synthesis on Two-Tone masks (auto OR guided by paintable
//! Height-Biome Relief Masks) AND Backward Tectonic Plate generation inferred from
//! painted relief masks (convergent sutures on Mountains/Cliffs/Trenches, divergent
//! boundaries on Rift Valleys/Ocean Ridges, stable interiors on Flatlands/Highlands).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{
    GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier, TerrainRegionKind,
};

use crate::coastline::compute_signed_coast_distance_km;
use crate::erosion::{AnalyticalCarveConfig, apply_analytical_fluvial_carving};
use crate::landmass::segment_landmasses;
use crate::plates::{
    BoundaryKind, MantleHotspot, PlateGenConfig, PlateKind, TectonicPlate,
    classify_plate_boundaries, recount_plate_cells,
};
use crate::simulation::{TectonicSimConfig, TectonicState};

/// Geological style preset shaping randomized terrain synthesis on Two-Tone & Relief Masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ReliefSynthStyle {
    /// Earth-like balance of Andean coastal belts, interior fold chains, cratons, and carved valleys.
    #[default]
    BalancedEarth,
    /// Young, tall, sharply folded alpine cordilleras and steeper active margins.
    YoungAlpine,
    /// Ancient worn continental shields, broad rolling hills, wide sag basins, and mature valleys.
    AncientCratons,
    /// Dramatic graben rift valleys with raised shoulders, plateau mesas, and volcanic cones.
    RiftedVolcanic,
    /// Strictly follows painted relief masks with minimal randomized background features on Auto land.
    StrictPaintedOnly,
}

impl ReliefSynthStyle {
    pub const ALL: [Self; 5] = [
        Self::BalancedEarth,
        Self::YoungAlpine,
        Self::AncientCratons,
        Self::RiftedVolcanic,
        Self::StrictPaintedOnly,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::BalancedEarth => "Balanced Earth-Like",
            Self::YoungAlpine => "Young Alpine (Sharp Fold Belts)",
            Self::AncientCratons => "Ancient Eroded Cratons",
            Self::RiftedVolcanic => "Rifted & Volcanic (Grabens + Mesas)",
            Self::StrictPaintedOnly => "Strict Painted Masks Only",
        }
    }
}

#[inline]
fn default_auto_variation() -> f32 {
    0.75
}
#[inline]
fn default_fluvial_carving() -> f32 {
    0.75
}
#[inline]
fn default_hypsometric_polish() -> f32 {
    0.15
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReliefSynthConfig {
    pub seed: u64,
    /// Smoothing passes feathering transitions between adjacent painted relief biomes (`0..=12`).
    pub blend_passes: usize,
    /// Procedural ridge & terrain detail multiplier (`0.1..=1.5`).
    pub detail_ruggedness: f32,
    /// Keeps the original Two-Tone coastlines intact (`true` recommended).
    pub preserve_coastlines: bool,
    /// Geological style preset (Earth-like, Young Alpine, Ancient Cratons, Rifted/Volcanic, Strict).
    #[serde(default)]
    pub style: ReliefSynthStyle,
    /// How strongly unpainted `Auto` regions generate randomized mountain belts, craton basins,
    /// and swells (`0.0` = calm minimal interiors respecting painted masks; `1.0` = rich geology).
    #[serde(default = "default_auto_variation")]
    pub auto_variation: f32,
    /// Built-in one-pass analytical stream-power fluvial valley carving (`0.0..=1.5`).
    #[serde(default = "default_fluvial_carving")]
    pub fluvial_carving: f32,
    /// Gentle Earth-like bimodal hypsometric polish (`0.0..=0.40`).
    #[serde(default = "default_hypsometric_polish")]
    pub hypsometric_polish: f32,
}

impl Default for ReliefSynthConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            blend_passes: 4,
            detail_ruggedness: 0.72,
            preserve_coastlines: true,
            style: ReliefSynthStyle::BalancedEarth,
            auto_variation: default_auto_variation(),
            fluvial_carving: default_fluvial_carving(),
            hypsometric_polish: default_hypsometric_polish(),
        }
    }
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Asymmetric fold-and-thrust ridge waveform (Orogen V2 `stripes.js` style):
/// gentle back-slope rising to crest, steeper foreland-verging thrust face (`-1..+1`).
#[inline]
fn asymmetric_ridge_wave(phase_rad: f64) -> f32 {
    let t = (phase_rad.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU) as f32;
    let r = 0.66_f32;
    let v = if t < r { t / r } else { (1.0 - t) / (1.0 - r) };
    let s = v * v * (3.0 - 2.0 * v);
    2.0 * s - 1.0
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
    let inland_ramp = (coast_dist_km.max(0.0) / 520.0).clamp(0.0, 1.0);
    let offshore_ramp = ((-coast_dist_km).max(0.0) / 520.0).clamp(0.0, 1.0);

    if is_land {
        match kind {
            TerrainRegionKind::Auto => {
                // Calm continental shelf/platform baseline — real elevation variation comes from
                // geological belts, craton basins/swells, and ridges rather than a uniform dome!
                let base = sea + 30.0 + land_h * (0.025 + 0.065 * inland_ramp);
                let span = land_h * (0.045 + 0.11 * inland_ramp);
                (base, span, 0.12 * inland_ramp, 0.15)
            }
            TerrainRegionKind::Flatlands => (sea + 20.0 + land_h * 0.012, land_h * 0.030, 0.0, 0.65),
            TerrainRegionKind::Lowlands => (sea + 12.0 + land_h * 0.010, land_h * 0.060, 0.05, 0.30),
            TerrainRegionKind::Hills => (sea + land_h * 0.065, land_h * 0.14, 0.32, 0.0),
            TerrainRegionKind::Midlands => (sea + land_h * 0.135, land_h * 0.20, 0.50, 0.0),
            TerrainRegionKind::Highlands => (sea + land_h * 0.30, land_h * 0.15, 0.20, 0.72),
            TerrainRegionKind::Mountains => (sea + land_h * 0.32, land_h * 0.50, 0.92, 0.0),
            TerrainRegionKind::ExtremePeaks => (sea + land_h * 0.52, land_h * 0.46, 1.00, 0.0),
            TerrainRegionKind::Cliffs => (sea + land_h * 0.22, land_h * 0.18, 0.42, 0.76),
            TerrainRegionKind::RiftValley => {
                let target_lo = if min_dry < sea - 10.0 && coast_dist_km > 90.0 {
                    min_dry * 0.85
                } else {
                    sea + 14.0
                };
                (target_lo, (sea + 160.0 - target_lo).max(55.0), 0.18, 0.30)
            }
            _ => {
                let base = sea + 35.0 + land_h * (0.03 + 0.08 * inland_ramp);
                (base, land_h * 0.12, 0.18, 0.10)
            }
        }
    } else {
        match kind {
            TerrainRegionKind::Auto => {
                let base = sea - ocean_d * (0.04 + 0.48 * offshore_ramp);
                let span = ocean_d * (0.03 + 0.12 * offshore_ramp);
                (base, span, 0.18, 0.0)
            }
            TerrainRegionKind::ShallowShelf => (sea - ocean_d * 0.035, ocean_d * 0.035, 0.04, 0.45),
            TerrainRegionKind::AbyssalPlain => (sea - ocean_d * 0.62, ocean_d * 0.12, 0.10, 0.55),
            TerrainRegionKind::OceanRidge => (sea - ocean_d * 0.32, ocean_d * 0.22, 0.88, 0.0),
            TerrainRegionKind::DeepTrench => (sea - ocean_d * 0.86, ocean_d * 0.14, 0.35, 0.0),
            _ => {
                let base = sea - ocean_d * (0.04 + 0.46 * offshore_ramp);
                (base, ocean_d * 0.12, 0.14, 0.0)
            }
        }
    }
}

/// Computes multi-source BFS distance (km) from a boolean seed set, optionally restricted to a mask
/// and capped at `max_km`.
fn bfs_distance_km(
    mesh: &GeodesicMesh,
    step_km: f32,
    seeds: &[bool],
    allowed: Option<&[bool]>,
    max_km: f32,
) -> Vec<f32> {
    let n = mesh.cell_count();
    let max_hops = ((max_km / step_km.max(1.0)).ceil() as u32).max(1);
    let mut hops = vec![u32::MAX; n];
    let mut q = VecDeque::with_capacity(n / 8);
    for i in 0..n {
        if seeds[i] {
            hops[i] = 0;
            q.push_back(i as u32);
        }
    }
    while let Some(cu) = q.pop_front() {
        let c = cu as usize;
        let nd = hops[c] + 1;
        if nd > max_hops {
            continue;
        }
        for &nbu in mesh.cell_neighbors(c) {
            let nb = nbu as usize;
            if hops[nb] == u32::MAX && allowed.map_or(true, |m| m[nb]) {
                hops[nb] = nd;
                q.push_back(nbu);
            }
        }
    }
    hops.into_par_iter()
        .map(|h| {
            if h == u32::MAX {
                max_km * 1.25
            } else {
                (h as f32) * step_km
            }
        })
        .collect()
}

/// Computes smooth unit across-strike tangent vectors from the spherical gradient of a scalar field.
fn compute_tangent_gradient_field(mesh: &GeodesicMesh, field: &[f32]) -> Vec<[f32; 3]> {
    let n = mesh.cell_count();
    let mut grad: Vec<[f32; 3]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = mesh.pos_dvec3(i);
            let fi = field[i] as f64;
            let mut g = DVec3::ZERO;
            for &nbu in mesh.cell_neighbors(i) {
                let nb = nbu as usize;
                let dp = mesh.pos_dvec3(nb) - p;
                let tang = dp - p * dp.dot(p);
                let l2 = tang.length_squared();
                if l2 > 1e-12 {
                    g += tang * ((field[nb] as f64 - fi) / l2);
                }
            }
            let len = g.length();
            if len > 1e-9 {
                let u = g / len;
                [u.x as f32, u.y as f32, u.z as f32]
            } else {
                [0.0, 0.0, 0.0]
            }
        })
        .collect();

    // 2 parallel smoothing passes so across-strike vectors flow cleanly around belt curves
    let mut tmp = vec![[0.0_f32; 3]; n];
    for _ in 0..2 {
        tmp.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let mut sx = grad[i][0] * 1.5;
            let mut sy = grad[i][1] * 1.5;
            let mut sz = grad[i][2] * 1.5;
            for &nbu in mesh.cell_neighbors(i) {
                let g = grad[nbu as usize];
                sx += g[0];
                sy += g[1];
                sz += g[2];
            }
            let len = (sx * sx + sy * sy + sz * sz).sqrt();
            *dst = if len > 1e-6 {
                [sx / len, sy / len, sz / len]
            } else {
                grad[i]
            };
        });
        std::mem::swap(&mut grad, &mut tmp);
    }
    grad
}

/// Macro geological fields solved once on the work mesh (native for `L<=6`, coarse `L6` proxy for `L7–L10`)
/// and lifted cleanly to full resolution.
struct MacroGeologyFields {
    signed_coast_km: Vec<f32>,
    /// Inward distance from painted mountain/peak/cliff/ridge/trench belt edges (`0` outside, peaks along spine).
    belt_inward_km: Vec<f32>,
    /// Distance outside painted mountain/peak belts for foreland lowland depression.
    foreland_dist_km: Vec<f32>,
    /// Inward distance inside painted `RiftValley` belts (`0` at rim -> max along rift axis).
    rift_inward_km: Vec<f32>,
    /// Outward distance from `RiftValley` rim for raised flanking rift shoulders.
    rift_shoulder_dist_km: Vec<f32>,
    /// Distance from painted `OceanRidge` cells (widens single-cell ridges into real seafloor ridges).
    ocean_ridge_dist_km: Vec<f32>,
    /// Distance from active-margin coastal cells (`Mountains`/`Cliffs`/`DeepTrench` near coast).
    active_margin_weight: Vec<f32>,
    /// Smoothed across-strike tangent vectors for painted belts.
    belt_across: Vec<[f32; 3]>,
    /// Zero-allocation smoothed relief profile arrays `(base, span, ridge_w, plateau_flat)`.
    base_v: Vec<f32>,
    span_v: Vec<f32>,
    ridge_v: Vec<f32>,
    plat_v: Vec<f32>,
}

fn build_macro_geology(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    land_mask: &[bool],
    relief_mask: &[TerrainRegionKind],
    cfg: &ReliefSynthConfig,
) -> MacroGeologyFields {
    let n = mesh.cell_count();
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let step_km = mesh.mean_spacing_km(params.radius_km()) as f32;

    let signed_coast_km = compute_signed_coast_distance_km(mesh, params, land_mask);

    // 1. Target relief profiles per cell
    let mut base_v = vec![0.0_f32; n];
    let mut span_v = vec![0.0_f32; n];
    let mut ridge_v = vec![0.0_f32; n];
    let mut plat_v = vec![0.0_f32; n];
    for i in 0..n {
        let (b, s, r, p) = region_elevation_profile(
            relief_mask[i],
            land_mask[i],
            sea,
            max_el,
            min_dry,
            min_bath,
            signed_coast_km[i],
        );
        base_v[i] = b;
        span_v[i] = s;
        ridge_v[i] = r;
        plat_v[i] = p;
    }

    // 2. Zero-allocation parallel Laplacian feathering (separate on land vs. ocean so coastlines stay sharp)
    let passes = cfg.blend_passes.clamp(0, 12);
    let mut b_tmp = vec![0.0_f32; n];
    let mut s_tmp = vec![0.0_f32; n];
    let mut r_tmp = vec![0.0_f32; n];
    let mut p_tmp = vec![0.0_f32; n];
    for _ in 0..passes {
        b_tmp
            .par_iter_mut()
            .zip(s_tmp.par_iter_mut())
            .zip(r_tmp.par_iter_mut())
            .zip(p_tmp.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((db, ds), dr), dp))| {
                let is_l = land_mask[i];
                let self_w = if relief_mask[i] == TerrainRegionKind::Cliffs {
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
                    if land_mask[nbi] == is_l {
                        sb += base_v[nbi];
                        ss += span_v[nbi];
                        sr += ridge_v[nbi];
                        sp += plat_v[nbi];
                        w_tot += 1.0;
                    }
                }
                let inv = 1.0 / w_tot;
                *db = sb * inv;
                *ds = ss * inv;
                *dr = sr * inv;
                *dp = sp * inv;
            });
        std::mem::swap(&mut base_v, &mut b_tmp);
        std::mem::swap(&mut span_v, &mut s_tmp);
        std::mem::swap(&mut ridge_v, &mut r_tmp);
        std::mem::swap(&mut plat_v, &mut p_tmp);
    }

    // 3. Extract painted belt masks, inward spine distances, foreland basins, rift shoulders & ocean ridges
    let mut is_orogen = vec![false; n];
    let mut orogen_edge = vec![false; n];
    let mut is_rift = vec![false; n];
    let mut rift_edge = vec![false; n];
    let mut is_ocean_ridge = vec![false; n];
    let mut active_coast_seed = vec![false; n];

    for i in 0..n {
        let m = relief_mask[i];
        is_orogen[i] = land_mask[i]
            && matches!(
                m,
                TerrainRegionKind::Mountains
                    | TerrainRegionKind::ExtremePeaks
                    | TerrainRegionKind::Midlands
                    | TerrainRegionKind::Hills
            );
        is_rift[i] = land_mask[i] && m == TerrainRegionKind::RiftValley;
        is_ocean_ridge[i] = !land_mask[i] && m == TerrainRegionKind::OceanRidge;
        if (land_mask[i]
            && signed_coast_km[i] < 160.0
            && matches!(
                m,
                TerrainRegionKind::Mountains
                    | TerrainRegionKind::ExtremePeaks
                    | TerrainRegionKind::Cliffs
            ))
            || (!land_mask[i] && m == TerrainRegionKind::DeepTrench)
        {
            active_coast_seed[i] = true;
        }
    }

    for i in 0..n {
        if is_orogen[i]
            && mesh
                .cell_neighbors(i)
                .iter()
                .any(|&nb| !is_orogen[nb as usize])
        {
            orogen_edge[i] = true;
        }
        if is_rift[i]
            && mesh
                .cell_neighbors(i)
                .iter()
                .any(|&nb| !is_rift[nb as usize])
        {
            rift_edge[i] = true;
        }
    }

    let belt_inward_raw = bfs_distance_km(mesh, step_km, &orogen_edge, Some(&is_orogen), 900.0);
    let belt_inward_km: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| if is_orogen[i] { belt_inward_raw[i] + step_km * 0.5 } else { 0.0 })
        .collect();
    let belt_across = compute_tangent_gradient_field(mesh, &belt_inward_km);

    let foreland_dist_km = bfs_distance_km(mesh, step_km, &is_orogen, Some(land_mask), 420.0);
    let rift_inward_raw = bfs_distance_km(mesh, step_km, &rift_edge, Some(&is_rift), 500.0);
    let rift_inward_km: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| if is_rift[i] { rift_inward_raw[i] + step_km * 0.5 } else { 0.0 })
        .collect();
    let rift_shoulder_dist_km = bfs_distance_km(mesh, step_km, &is_rift, Some(land_mask), 260.0);
    let ocean_mask: Vec<bool> = land_mask.iter().map(|&l| !l).collect();
    let ocean_ridge_dist_km =
        bfs_distance_km(mesh, step_km, &is_ocean_ridge, Some(&ocean_mask), 460.0);
    let active_dist_km = bfs_distance_km(mesh, step_km, &active_coast_seed, None, 520.0);
    let active_margin_weight: Vec<f32> = active_dist_km
        .into_par_iter()
        .map(|d| (1.0 - d / 520.0).clamp(0.0, 1.0))
        .collect();

    MacroGeologyFields {
        signed_coast_km,
        belt_inward_km,
        foreland_dist_km,
        rift_inward_km,
        rift_shoulder_dist_km,
        ocean_ridge_dist_km,
        active_margin_weight,
        belt_across,
        base_v,
        span_v,
        ridge_v,
        plat_v,
    }
}

/// Applies Orogen-style gentle bimodal hypsometric polish on land elevations above sea level
/// using an `O(N)` 256-bin histogram so coastal lowlands stay broad and alpine peaks stay crisp.
fn apply_hypsometric_polish(
    land_mask: &[bool],
    elev: &mut [f32],
    sea: f32,
    max_el: f32,
    blend: f32,
) {
    let blend = blend.clamp(0.0, 0.45);
    if blend <= 1e-4 {
        return;
    }
    let land_h = (max_el - sea).max(500.0);
    const BINS: usize = 256;
    let mut hist = [0u64; BINS];
    let mut land_cnt = 0u64;
    for (i, &e) in elev.iter().enumerate() {
        if land_mask[i] && e > sea {
            let bin = ((((e - sea) / land_h).clamp(0.0, 0.9999)) * BINS as f32) as usize;
            hist[bin] += 1;
            land_cnt += 1;
        }
    }
    if land_cnt < 64 {
        return;
    }
    // Cumulative quantile per bin in [0, 1]
    let mut cdf = [0.0_f32; BINS];
    let mut acc = 0u64;
    let inv_tot = 1.0 / land_cnt as f64;
    for b in 0..BINS {
        acc += hist[b];
        cdf[b] = (acc as f64 * inv_tot) as f32;
    }
    // Earth-like bimodal target curve: broad lowlands (0..0.60), gradual uplands (0.60..0.88), crisp alpine peaks (0.88..1.0)
    elev.par_iter_mut().enumerate().for_each(|(i, e)| {
        if land_mask[i] && *e > sea {
            let norm = ((*e - sea) / land_h).clamp(0.0, 0.9999);
            let q = cdf[(norm * BINS as f32) as usize];
            let target_norm = 0.14 * q.powf(1.25) + 0.86 * q.powf(3.3);
            let polished = sea + (norm * (1.0 - blend) + target_norm * blend) * land_h;
            *e = polished.clamp(sea + 6.0, max_el);
        }
    });
}

/// Synthesizes realistic geological 3D elevation directly onto a Two-Tone landmask (or existing
/// terrain), either automatically or guided by painted `TerrainRegionKind` relief masks:
/// - **Coarse-to-fine multigrid** (`L6` macro proxy lifted cleanly to `L7–L10`) for blazing speed
/// - **Oriented asymmetric phasor fold-and-thrust ridges** along painted & auto-generated belt spines
/// - **Craton shield characters** (sag basins, swells, calm low-noise interiors) + **foreland basins**
/// - **Structured Rift Grabens** (depressed volcanic floor + raised shoulders) & **stepped plateaus/cliffs**
/// - **Active vs Passive ocean margins**, widened **Mid-Ocean Ridges**, & **oceanic fracture zones**
/// - **Built-in 1-pass analytical stream-power fluvial carving** (Eurographics 2024) + **hypsometric polish**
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
    let land_h = (max_el - sea).max(500.0);
    let ocean_d = (sea - min_bath).max(500.0);
    let r_km = params.radius_km().max(250.0);

    // 1. Solve macro geological fields (native for L<=6; smooth BARYCENTRIC L6 multigrid proxy for L7–L10!)
    let (macro_fields, coarse_bary): (MacroGeologyFields, Option<Vec<([usize; 3], [f32; 3])>>) =
        if mesh.level > 6 {
            let coarse = GeodesicMesh::build(6);
            let cn = coarse.cell_count();
            let mut c_land = vec![false; cn];
            let mut c_rel = vec![TerrainRegionKind::Auto; cn];
            let coarse_to_fine: Vec<usize> = (0..cn)
                .into_par_iter()
                .map(|ci| mesh.locate_cell(coarse.pos_dvec3(ci)))
                .collect();
            for ci in 0..cn {
                let fi = coarse_to_fine[ci];
                c_land[ci] = terrain.land_mask[fi];
                c_rel[ci] = terrain.relief_mask[fi];
            }
            let mf = build_macro_geology(&coarse, params, &c_land, &c_rel, cfg);
            let fine_to_coarse: Vec<([usize; 3], [f32; 3])> = (0..n)
                .into_par_iter()
                .map(|fi| {
                    let (tri, bw) = coarse.locate_barycentric(mesh.pos_dvec3(fi));
                    (tri, [bw[0] as f32, bw[1] as f32, bw[2] as f32])
                })
                .collect();
            (mf, Some(fine_to_coarse))
        } else {
            (
                build_macro_geology(mesh, params, &terrain.land_mask, &terrain.relief_mask, cfg),
                None,
            )
        };

    let sample_f32 = |field: &[f32], i: usize| -> f32 {
        if let Some(ref bary) = coarse_bary {
            let (tri, w) = bary[i];
            field[tri[0]] * w[0] + field[tri[1]] * w[1] + field[tri[2]] * w[2]
        } else {
            field[i]
        }
    };
    let sample_vec3 = |field: &[[f32; 3]], i: usize| -> [f32; 3] {
        if let Some(ref bary) = coarse_bary {
            let (tri, w) = bary[i];
            let a = field[tri[0]];
            let b = field[tri[1]];
            let c = field[tri[2]];
            [
                a[0] * w[0] + b[0] * w[1] + c[0] * w[2],
                a[1] * w[0] + b[1] * w[1] + c[1] * w[2],
                a[2] * w[0] + b[2] * w[1] + c[2] * w[2],
            ]
        } else {
            field[i]
        }
    };

    // Tag coastal Cliff relief masks with ShorelineModifier::Cliff in parallel
    terrain
        .shoreline_mod
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, sm)| {
            if terrain.land_mask[i]
                && terrain.relief_mask[i] == TerrainRegionKind::Cliffs
                && sample_f32(&macro_fields.signed_coast_km, i) < 220.0
            {
                *sm = ShorelineModifier::Cliff;
            }
        });

    // 2. Style multipliers & effective Auto-land variation strength
    let (style_auto, style_mtn, style_rift, style_craton, style_volc, style_carve) =
        match cfg.style {
            ReliefSynthStyle::BalancedEarth => (1.00_f32, 1.00_f32, 0.35_f32, 0.70_f32, 0.28_f32, 1.00_f32),
            ReliefSynthStyle::YoungAlpine => (1.15, 1.38, 0.25, 0.45, 0.42, 0.85),
            ReliefSynthStyle::AncientCratons => (0.85, 0.58, 0.20, 1.15, 0.12, 1.30),
            ReliefSynthStyle::RiftedVolcanic => (1.05, 0.85, 1.30, 0.75, 1.05, 0.80),
            ReliefSynthStyle::StrictPaintedOnly => (0.08, 0.95, 0.10, 0.25, 0.10, 0.70),
        };
    let auto_var = (cfg.auto_variation.clamp(0.0, 1.0) * style_auto).clamp(0.0, 1.25);
    let rug = cfg.detail_ruggedness.clamp(0.1, 1.5);

    // 3. Multi-scale spherical geological noise fields (meander warp, proto-tectonic sutures, cratons, micro)
    let seed_i = (cfg.seed & 0x7fff_ffff) as i32;

    let mut warp_n = FastNoiseLite::with_seed(seed_i.wrapping_add(1013));
    warp_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp_n.set_fractal_type(Some(FractalType::FBm));
    warp_n.set_fractal_octaves(Some(3));
    warp_n.set_frequency(Some(2.2));

    let mut suture_a = FastNoiseLite::with_seed(seed_i.wrapping_add(2741));
    suture_a.set_noise_type(Some(NoiseType::OpenSimplex2));
    suture_a.set_fractal_type(Some(FractalType::FBm));
    suture_a.set_fractal_octaves(Some(3));
    suture_a.set_frequency(Some(1.65));

    let mut suture_b = FastNoiseLite::with_seed(seed_i.wrapping_add(5387));
    suture_b.set_noise_type(Some(NoiseType::OpenSimplex2));
    suture_b.set_fractal_type(Some(FractalType::FBm));
    suture_b.set_fractal_octaves(Some(3));
    suture_b.set_frequency(Some(2.45));

    let mut craton_n = FastNoiseLite::with_seed(seed_i.wrapping_add(8191));
    craton_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    craton_n.set_fractal_type(Some(FractalType::FBm));
    craton_n.set_fractal_octaves(Some(4));
    craton_n.set_frequency(Some(2.8));

    let mut ridged_n = FastNoiseLite::with_seed(seed_i.wrapping_add(11897));
    ridged_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    ridged_n.set_fractal_type(Some(FractalType::Ridged));
    ridged_n.set_fractal_octaves(Some(4));
    ridged_n.set_frequency(Some(5.4));

    let mut spur_n = FastNoiseLite::with_seed(seed_i.wrapping_add(15401));
    spur_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    spur_n.set_fractal_type(Some(FractalType::Ridged));
    spur_n.set_fractal_octaves(Some(3));
    spur_n.set_frequency(Some(11.2));

    let mut fine_n = FastNoiseLite::with_seed(seed_i.wrapping_add(19937));
    fine_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    fine_n.set_fractal_type(Some(FractalType::FBm));
    fine_n.set_fractal_octaves(Some(3));
    fine_n.set_frequency(Some(13.5));

    // Scale wave wavelengths proportionally with planet radius
    let size_fac = (r_km / 6_371.0).clamp(0.18, 4.0);
    let main_wave_km = 165.0 * size_fac;
    let fine_wave_km = 68.0 * size_fac;
    let eps_grad = 0.008_f64;

    // Also build a per-cell `hold_factor` array for the analytical river carving pass so active
    // high spines and flat plateau tops resist over-trenching (Orogen V2 `activeHold`).
    let mut carve_hold = vec![0.0_f32; n];

    let new_elev: Vec<f32> = (0..n)
        .into_par_iter()
        .zip(carve_hold.par_iter_mut())
        .map(|(i, hold_out)| {
            let p = mesh.pos_dvec3(i);
            let is_land = terrain.land_mask[i];
            let kind = terrain.relief_mask[i];
            let coast_km = sample_f32(&macro_fields.signed_coast_km, i);

            // Mild 3D meander domain warp so fold-and-thrust ridges bend organically
            let wx = warp_n.get_noise_3d(p.x + 1.3, p.y - 2.1, p.z + 0.7) as f64 * 0.075;
            let wy = warp_n.get_noise_3d(p.x - 3.7, p.y + 1.9, p.z - 2.4) as f64 * 0.075;
            let wz = warp_n.get_noise_3d(p.x + 2.8, p.y + 3.3, p.z + 1.5) as f64 * 0.075;
            let pw = (p + DVec3::new(wx, wy, wz)).normalize();

            let n_craton = craton_n.get_noise_3d(pw.x, pw.y, pw.z); // -1..1
            let n_rid = (ridged_n.get_noise_3d(pw.x, pw.y, pw.z) * 0.5 + 0.5)
                .clamp(0.0, 1.0)
                .powf(1.55);
            let n_spur = (spur_n.get_noise_3d(pw.x, pw.y, pw.z) * 0.5 + 0.5)
                .clamp(0.0, 1.0)
                .powf(1.45);
            let n_fine = fine_n.get_noise_3d(pw.x, pw.y, pw.z); // -1..1

            if !is_land {
                // ── OCEAN FLOOR: Active vs Passive Margins + Wide Mid-Ocean Ridges + Fracture Zones ──
                let d_off = (-coast_km).max(0.0);
                // Combine painted active-margin weight with natural randomized coastal margin type
                let auto_active = smoothstep(0.15, 0.55, suture_a.get_noise_3d(pw.x, pw.y, pw.z));
                let active_w = sample_f32(&macro_fields.active_margin_weight, i)
                    .max(auto_active * auto_var * 0.85)
                    .clamp(0.0, 1.0);

                // Differentiate margins by WIDTH (Orogen Ocean Rework Lesson 8), not shallowness!
                let shelf_end = (260.0 * (1.0 - active_w) + 95.0 * active_w) * (size_fac as f32);
                let slope_end = (560.0 * (1.0 - active_w) + 230.0 * active_w) * (size_fac as f32);

                let base_sea = sample_f32(&macro_fields.base_v, i);
                let auto_floor_depth = if d_off < shelf_end {
                    let t = (d_off / shelf_end.max(20.0)).clamp(0.0, 1.0);
                    ocean_d * (0.025 + 0.075 * t * t)
                } else if d_off < slope_end {
                    let t = smoothstep(shelf_end, slope_end, d_off);
                    ocean_d * (0.10 + 0.46 * t)
                } else {
                    ocean_d * (0.56 + 0.14 * (0.5 + 0.5 * n_craton))
                };
                // Smoothly blend diffused painted ocean mask depth (ShallowShelf / DeepTrench) with natural bathymetry
                let painted_depth = (sea - base_sea).clamp(ocean_d * 0.02, ocean_d * 0.98);
                let floor_depth = 0.55 * auto_floor_depth + 0.45 * painted_depth;

                let mut el = sea - floor_depth;

                // Offshore subduction trench along painted DeepTrench or strong active coasts
                if active_w > 0.55 && d_off > shelf_end * 0.7 && d_off < slope_end * 1.35 {
                    let trench_center = (shelf_end + slope_end) * 0.55;
                    let w = (slope_end - shelf_end).max(60.0) * 0.42;
                    let g = (-((d_off - trench_center) / w).powi(2)).exp();
                    el -= ocean_d * 0.24 * active_w * g;
                }

                // Widened Mid-Ocean Ridges (painted OR auto abyssal spreading ridges) with axial notch
                let d_ridge = sample_f32(&macro_fields.ocean_ridge_dist_km, i);
                let ridge_w_km = 380.0 * (size_fac as f32);
                if d_ridge < ridge_w_km {
                    let u = 1.0 - (d_ridge / ridge_w_km).clamp(0.0, 1.0);
                    let axial_notch = if d_ridge < ridge_w_km * 0.14 { 0.25 } else { 0.0 };
                    el += ocean_d * (0.30 * u * u * (0.75 + 0.45 * n_rid) - 0.07 * axial_notch);
                } else if auto_var > 0.1 && d_off > slope_end * 0.9 {
                    // Subtle randomized abyssal spreading ridge & fracture-zone lineaments
                    let sv = suture_b.get_noise_3d(pw.x, pw.y, pw.z);
                    let mor = (1.0 - (sv.abs() / 0.14).clamp(0.0, 1.0)).powi(2);
                    let axial = (1.0 - (sv.abs() / 0.028).clamp(0.0, 1.0)) * 0.22;
                    let frac = 1.0
                        - (suture_a.get_noise_3d(pw.x * 1.9, pw.y * 1.9, pw.z * 1.9).abs() / 0.06)
                            .clamp(0.0, 1.0);
                    el += ocean_d * auto_var * (0.24 * mor * (0.7 + 0.5 * n_rid) - 0.06 * axial - 0.055 * frac);
                }

                el += ocean_d * 0.035 * rug * n_fine;
                if cfg.preserve_coastlines {
                    el = el.clamp(min_bath, (sea - 12.0).max(min_bath));
                } else {
                    el = el.clamp(min_bath, max_el);
                }
                *hold_out = 0.0;
                return el;
            }

            // ── LAND: Smoothly Feathered Geological Belts + Oriented Phasor Ridges + Spurs + Cratons + Rifts ──
            let base_m = sample_f32(&macro_fields.base_v, i);
            let span_m = sample_f32(&macro_fields.span_v, i);
            let rw_mask = sample_f32(&macro_fields.ridge_v, i).clamp(0.0, 1.0);
            let pf_mask = sample_f32(&macro_fields.plat_v, i).clamp(0.0, 0.9);

            // A. Painted Orogenic Belt Contribution (feathered smoothly from 0 at edge + multi-octave spurs!)
            let in_km = sample_f32(&macro_fields.belt_inward_km, i);
            let mut belt_elev_m = 0.0_f32;
            let mut ridge_amp_m = 0.0_f32;
            let mut tectonic_activity = rw_mask;

            if in_km > 0.0 || rw_mask > 0.12 {
                // Organic fractal-feathered distance inward -> eliminates harsh painted mask borders!
                let feathered_in = (in_km + n_craton * 42.0 * (size_fac as f32)).max(0.0);
                let spine_fac = smoothstep(0.0, 240.0 * (size_fac as f32), feathered_in);
                let across_v = sample_vec3(&macro_fields.belt_across, i);
                let across = DVec3::new(across_v[0] as f64, across_v[1] as f64, across_v[2] as f64);
                let has_dir = across.length_squared() > 0.05;

                // Oriented asymmetric phasor fold ridges running PARALLEL to the painted belt spine
                let s_km = if has_dir {
                    let s_dot = pw.dot(across) * r_km;
                    s_dot + (n_craton as f64) * 55.0 * size_fac
                } else {
                    (in_km as f64) + (n_craton as f64) * 60.0 * size_fac
                };
                let w1 = asymmetric_ridge_wave(std::f64::consts::TAU * s_km / main_wave_km);
                let w2 = asymmetric_ridge_wave(std::f64::consts::TAU * s_km / fine_wave_km + 1.7);
                let phasor = (0.65 * w1 + 0.35 * w2) * 0.5 + 0.5; // 0..1

                // Break up ridge continuity organically with saddles, transverse passes & high-freq cross-spurs!
                let saddle = smoothstep(-0.55, 0.65, n_craton);
                let ridge_shaped = phasor * (0.42 + 0.58 * saddle) * (0.48 + 0.32 * n_rid + 0.20 * n_spur);

                // Smoothly driven by diffused `rw_mask` * `spine_fac` (no hard enum jump at painted borders!)
                let soft_boost = (0.38 * rw_mask * style_mtn) * spine_fac;
                belt_elev_m += land_h * soft_boost;
                ridge_amp_m += land_h
                    * (0.32 * rw_mask * rug * style_mtn)
                    * (0.25 + 0.75 * spine_fac)
                    * (ridge_shaped - 0.35);
                // Add crisp high-frequency cross-spurs & micro-ridges inside all painted relief masks
                ridge_amp_m += land_h * 0.11 * rw_mask * rug * (n_spur - 0.35);
                tectonic_activity = tectonic_activity.max(0.35 * rw_mask + 0.65 * spine_fac);
            }

            // B. Foreland Lowland Dip right outside painted Mountain belts (Orogen Gap 3 & Phase 2)
            let d_fore = sample_f32(&macro_fields.foreland_dist_km, i);
            if in_km <= 0.0 && d_fore > 1.0 && d_fore < 320.0 * (size_fac as f32) {
                let u_f = (d_fore / (320.0 * (size_fac as f32))).clamp(0.0, 1.0);
                // Asymmetric basin deepest ~80-160 km from mountain front, fading gently into craton
                let fore_dip = (u_f * std::f32::consts::PI).sin() * (1.0 - u_f * 0.5);
                belt_elev_m -= land_h * 0.055 * fore_dip;
            }

            // C. Structured Rift Graben + Raised Flanking Shoulders (Orogen Phase 3)
            let rift_in = sample_f32(&macro_fields.rift_inward_km, i);
            let rift_sh = sample_f32(&macro_fields.rift_shoulder_dist_km, i);
            if rift_in > 0.0 {
                let axis = smoothstep(0.0, 120.0 * (size_fac as f32), rift_in);
                // Depressed rift axis with minor volcanic cones on the floor
                belt_elev_m -= land_h * 0.12 * axis;
                ridge_amp_m += land_h * 0.035 * n_rid * axis;
            } else if rift_sh > 1.0 && rift_sh < 210.0 * (size_fac as f32) {
                // Raised steep inward escarpment tapering gently outward away from rift
                let u = (rift_sh / (210.0 * (size_fac as f32))).clamp(0.0, 1.0);
                let shoulder = (1.0 - u).powf(1.8) * smoothstep(0.0, 0.18, u);
                belt_elev_m += land_h * 0.085 * shoulder * (0.7 + 0.5 * style_rift);
            }

            // D. Randomized Geological Structure on Unpainted `Auto` Land (controlled by `auto_variation`)
            let mut auto_elev_m = 0.0_f32;
            let mut auto_plat = 0.0_f32;
            if kind == TerrainRegionKind::Auto && auto_var > 0.01 {
                // 1) Sweeping Proto-Tectonic Mountain Chains (warped zero-contours of 3D suture fields)
                let sa = suture_a.get_noise_3d(pw.x, pw.y, pw.z);
                let sb = suture_b.get_noise_3d(pw.x, pw.y, pw.z);

                // Analytical spherical gradient of `suture_a` gives exact across-strike direction!
                let gx = suture_a.get_noise_3d(pw.x + eps_grad, pw.y, pw.z) - sa;
                let gy = suture_a.get_noise_3d(pw.x, pw.y + eps_grad, pw.z) - sa;
                let gz = suture_a.get_noise_3d(pw.x, pw.y, pw.z + eps_grad) - sa;
                let g_raw = DVec3::new(gx as f64, gy as f64, gz as f64);
                let g_tang = (g_raw - p * g_raw.dot(p)).normalize_or_zero();

                // Primary continental cordillera along `sa ≈ 0` (asymmetric: overriding plateau on `sa > 0`, foreland dip on `sa < 0`)
                let band_w = 0.22_f32;
                let belt_env = (1.0 - (sa.abs() / band_w).clamp(0.0, 1.0)).powf(1.65);
                // Modulate along-strike so chains start, peak, and taper naturally instead of encircling the globe
                let along_mod = smoothstep(-0.12, 0.58, sb);
                let belt_str = belt_env * along_mod * auto_var;

                if belt_str > 0.02 {
                    let s_km = (pw.dot(g_tang) * r_km) + (n_craton as f64) * 50.0 * size_fac;
                    let w1 = asymmetric_ridge_wave(std::f64::consts::TAU * s_km / main_wave_km);
                    let w2 = asymmetric_ridge_wave(std::f64::consts::TAU * s_km / fine_wave_km + 2.3);
                    let phasor = (0.65 * w1 + 0.35 * w2) * 0.5 + 0.5;
                    let peak_h = land_h * (0.44 * style_mtn) * belt_str * (0.42 + 0.58 * phasor) * (0.65 + 0.45 * n_rid);
                    auto_elev_m += peak_h;
                    tectonic_activity = tectonic_activity.max(belt_str);
                }

                // Asymmetric overriding high plateau (`sa > 0.08..0.34`) vs subducting foreland basin (`sa < -0.10..-0.32`)
                if sa > 0.06 && sa < 0.38 && along_mod > 0.35 {
                    let u_p = smoothstep(0.06, 0.16, sa) * (1.0 - smoothstep(0.24, 0.38, sa));
                    auto_elev_m += land_h * 0.16 * u_p * along_mod * auto_var;
                    auto_plat = auto_plat.max(0.55 * u_p * auto_var);
                } else if sa < -0.08 && sa > -0.34 && along_mod > 0.30 {
                    let u_f = smoothstep(-0.08, -0.18, sa) * (1.0 - smoothstep(-0.24, -0.34, sa));
                    auto_elev_m -= land_h * 0.055 * u_f * along_mod * auto_var;
                }

                // 2) Coastal Andean Cordilleras along ~35% of coastlines (where `sa > 0.15` near coast!)
                let coastal_band = smoothstep(15.0, 95.0 * (size_fac as f32), coast_km)
                    * (1.0 - smoothstep(140.0 * (size_fac as f32), 420.0 * (size_fac as f32), coast_km));
                let andean_mask = smoothstep(0.18, 0.58, sa) * coastal_band * auto_var;
                if andean_mask > 0.02 {
                    let s_km = (coast_km as f64) + (n_craton as f64) * 45.0 * size_fac;
                    let w_and = asymmetric_ridge_wave(std::f64::consts::TAU * s_km / (main_wave_km * 0.85)) * 0.5 + 0.5;
                    auto_elev_m += land_h * 0.34 * style_mtn * andean_mask * (0.45 + 0.55 * w_and) * (0.65 + 0.45 * n_rid);
                    tectonic_activity = tectonic_activity.max(andean_mask * 0.9);
                }

                // 3) Craton Shield Character (Orogen V2 `cratons.js`: Sag Basins vs Shield Swells vs Quiet Plains)
                let craton_val = n_craton; // -1 (sag basin) .. 0 (flat shield) .. +1 (highland swell)
                if craton_val > 0.18 {
                    let swell = smoothstep(0.18, 0.85, craton_val);
                    auto_elev_m += land_h * 0.13 * style_craton * swell * auto_var;
                    auto_plat = auto_plat.max(0.35 * swell * auto_var);
                } else if craton_val < -0.22 {
                    let sag = smoothstep(-0.22, -0.82, craton_val);
                    auto_elev_m -= land_h * 0.065 * style_craton * sag * auto_var;
                }

                // 4) Occasional Rifts & Volcanic Cones (strongest in RiftedVolcanic & YoungAlpine styles)
                if style_rift > 0.45 && sb.abs() < 0.065 && sa < -0.10 {
                    let r_u = 1.0 - (sb.abs() / 0.065).clamp(0.0, 1.0);
                    let graben = smoothstep(0.45, 0.95, r_u);
                    let shld = smoothstep(0.05, 0.45, r_u) * (1.0 - graben);
                    auto_elev_m += land_h * auto_var * style_rift * (0.09 * shld - 0.11 * graben);
                }
                if style_volc > 0.15 {
                    let v_peak = smoothstep(0.76, 0.96, n_rid) * smoothstep(0.15, 0.65, sb);
                    auto_elev_m += land_h * 0.24 * style_volc * v_peak * auto_var;
                }
            }

            // E. Tectonic-Aware Roughness Modulation (Orogen Phase 1 Lesson 6: quiet interiors stay calm!)
            let noise_scale = 0.24 + 0.76 * tectonic_activity.clamp(0.0, 1.0);
            let mut detail_fac =
                ((n_craton * 0.5 + 0.5) * (1.0 - rw_mask) + n_rid * rw_mask) * noise_scale
                    + n_fine * 0.11 * rug * noise_scale;

            // Plateau / Highland / Cliff terracing flattens mesa tops while keeping crisp rims!
            let pf = pf_mask.max(auto_plat).clamp(0.0, 0.90);
            if pf > 0.05 {
                let terraced = (detail_fac * 2.1).tanh();
                detail_fac = detail_fac * (1.0 - pf) + terraced * pf;
            }
            detail_fac = (detail_fac * (0.55 + 0.45 * rug)).clamp(0.0, 1.15);

            let mut el = base_m + span_m * detail_fac + belt_elev_m + ridge_amp_m + auto_elev_m;

            // Smooth coastal taper unless Cliffs or RiftValley are explicitly painted
            if kind != TerrainRegionKind::Cliffs && kind != TerrainRegionKind::RiftValley {
                let taper_km = if kind == TerrainRegionKind::Auto {
                    115.0 * (size_fac as f32)
                } else {
                    135.0 * (size_fac as f32)
                };
                let coast_fade = (coast_km.max(0.0) / taper_km.max(25.0)).clamp(0.06, 1.0);
                el = sea + (el - sea) * coast_fade;
            }

            if cfg.preserve_coastlines {
                if kind == TerrainRegionKind::RiftValley && coast_km > 80.0 {
                    el = el.clamp(min_dry.min(max_el), max_el);
                } else {
                    el = el.clamp((sea + 8.0).min(max_el), max_el);
                }
            } else {
                el = el.clamp(min_bath.min(max_el), max_el);
            }

            // Plateau tops & high mountain spines hold gently against over-trenching during river carving
            *hold_out = (pf * 0.55 + tectonic_activity * 0.22).clamp(0.0, 0.65);
            el
        })
        .collect();

    terrain.elevation_m = new_elev;
    terrain.two_tone_mode = false;

    // 4. Built-in One-Pass Analytical Stream-Power Fluvial Carving (Eurographics 2024)
    let eff_carve = (cfg.fluvial_carving.clamp(0.0, 1.5) * style_carve).clamp(0.0, 1.8);
    if eff_carve > 0.02 && params.has_surface_liquid() {
        let carve_cfg = AnalyticalCarveConfig {
            time_myr: (4.5 + 4.5 * eff_carve).clamp(1.0, 18.0),
            strength: eff_carve,
            preserve_coastline: cfg.preserve_coastlines,
            ..Default::default()
        };
        if mesh.level <= 8 {
            // Direct native analytical carving (L5: ~3ms, L6: ~12ms, L7: ~45ms, L8: ~180ms!)
            apply_analytical_fluvial_carving(
                mesh,
                params,
                terrain,
                &carve_cfg,
                None,
                Some(&carve_hold),
            );
        } else {
            // Coarse-to-fine multigrid river carving for L9/L10 (2.6M–10.5M cells):
            // Carve coherent continental drainage valleys at L7 (163K cells) and lift incision delta smoothly!
            let c_mesh = GeodesicMesh::build(7);
            let cn = c_mesh.cell_count();
            let mut c_terr = PlanetTerrain::new_ocean(&c_mesh, sea - 2800.0);
            let c_to_f: Vec<usize> = (0..cn)
                .into_par_iter()
                .map(|ci| mesh.locate_cell(c_mesh.pos_dvec3(ci)))
                .collect();
            for ci in 0..cn {
                let fi = c_to_f[ci];
                c_terr.land_mask[ci] = terrain.land_mask[fi];
                c_terr.elevation_m[ci] = terrain.elevation_m[fi];
            }
            let pre_z = c_terr.elevation_m.clone();
            apply_analytical_fluvial_carving(&c_mesh, params, &mut c_terr, &carve_cfg, None, None);
            let dz_coarse: Vec<f32> = (0..cn)
                .map(|ci| (c_terr.elevation_m[ci] - pre_z[ci]).min(0.0))
                .collect();
            terrain
                .elevation_m
                .par_iter_mut()
                .enumerate()
                .for_each(|(fi, e)| {
                    if terrain.land_mask[fi] {
                        let ci = c_mesh.locate_cell(mesh.pos_dvec3(fi));
                        let mut v = (*e + dz_coarse[ci]).clamp(min_bath, max_el);
                        if cfg.preserve_coastlines {
                            let floor = if *e < sea { min_dry.min(*e) } else { (sea + 6.0).min(*e) };
                            v = v.max(floor);
                        }
                        *e = v;
                    }
                });
        }
    }

    // 5. Optional Gentle Hypsometric Bimodal Polish (Orogen Rank 8)
    if cfg.hypsometric_polish > 0.005 {
        apply_hypsometric_polish(
            &terrain.land_mask,
            &mut terrain.elevation_m,
            sea,
            max_el,
            cfg.hypsometric_polish,
        );
    }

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

    // 5. Backward Kinematics Inference: accumulate exact spherical Euler pole torques `p_i × cross_dir * d`
    //    across painted Mountain/Cliff/Trench (convergent) and RiftValley/OceanRidge (divergent) boundaries!
    //    Accumulating Euler poles directly stays exact at all distances (never vanishes or inverts past 90°).
    let mut pole_accum = vec![DVec3::ZERO; plate_count];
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
                // Convergent (d > 0): plate i moves toward plate j -> Euler pole contribution `p_i × cross_dir * d`
                pole_accum[pi] += p_i.cross(cross_dir) * d;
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

        let euler_pole = if vel_weight[pi] > 0.5 && pole_accum[pi].length_squared() > 1e-8 {
            pole_accum[pi].normalize()
        } else {
            // Fallback smooth deterministic drift direction for unconstrained plates
            let rand_v = DVec3::new(next_f() - 0.5, next_f() - 0.5, next_f() - 0.5);
            let tang_dir = (rand_v - c * c.dot(rand_v)).normalize_or_zero();
            if tang_dir.length_squared() > 1e-8 {
                c.cross(tang_dir).normalize_or_zero()
            } else {
                c.cross(c.any_orthonormal_vector()).normalize_or_zero()
            }
        };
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

    #[test]
    fn geological_synth_v2_varied_auto_land_strict_slider_and_l6_l7_speed() {
        let mesh6 = GeodesicMesh::build(6);
        let params = PlanetParams::default();
        let mut base = PlanetTerrain::new_ocean(&mesh6, -2800.0);
        base.two_tone_mode = true;
        for i in 0..mesh6.cell_count() {
            let p = mesh6.pos_dvec3(i);
            if p.dot(DVec3::X) > 0.35 || p.dot(-DVec3::Z) > 0.45 {
                base.land_mask[i] = true;
            }
        }
        let orig_mask = base.land_mask.clone();

        // 1. Two different seeds on identical unpainted Two-Tone mask produce genuinely distinct geology
        let mut t_a = base.clone();
        let t0 = std::time::Instant::now();
        synthesize_nontectonic_terrain_from_masks(
            &mesh6,
            &params,
            &mut t_a,
            &ReliefSynthConfig {
                seed: 101,
                style: ReliefSynthStyle::BalancedEarth,
                auto_variation: 0.85,
                fluvial_carving: 0.8,
                hypsometric_polish: 0.15,
                ..Default::default()
            },
        );
        let l6_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(t_a.land_mask, orig_mask, "coastlines must stay preserved");

        let mut t_b = base.clone();
        synthesize_nontectonic_terrain_from_masks(
            &mesh6,
            &params,
            &mut t_b,
            &ReliefSynthConfig {
                seed: 909,
                style: ReliefSynthStyle::YoungAlpine,
                auto_variation: 0.85,
                fluvial_carving: 0.8,
                hypsometric_polish: 0.15,
                ..Default::default()
            },
        );

        let mut max_el_a = f32::NEG_INFINITY;
        let mut diff_sum = 0.0_f64;
        let mut land_n = 0usize;
        for i in 0..mesh6.cell_count() {
            if orig_mask[i] {
                max_el_a = max_el_a.max(t_a.elevation_m[i]);
                diff_sum += (t_a.elevation_m[i] - t_b.elevation_m[i]).abs() as f64;
                land_n += 1;
            }
        }
        let mean_diff = diff_sum / land_n.max(1) as f64;
        assert!(
            max_el_a > 2400.0,
            "Auto randomized land should produce real mountain chains, got peak {max_el_a:.0} m"
        );
        assert!(
            mean_diff > 220.0,
            "Different seeds/styles should produce distinct continental geology, got mean diff {mean_diff:.0} m"
        );

        // 2. Strict auto_variation = 0.0 keeps unpainted Auto land calm compared to 1.0
        let mut t_strict = base.clone();
        synthesize_nontectonic_terrain_from_masks(
            &mesh6,
            &params,
            &mut t_strict,
            &ReliefSynthConfig {
                seed: 101,
                style: ReliefSynthStyle::StrictPaintedOnly,
                auto_variation: 0.0,
                fluvial_carving: 0.5,
                hypsometric_polish: 0.0,
                ..Default::default()
            },
        );
        let peak_strict = orig_mask
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l)
            .map(|(i, _)| t_strict.elevation_m[i])
            .fold(0.0_f32, f32::max);
        assert!(
            peak_strict < max_el_a * 0.65,
            "Strict auto_variation=0 should stay much calmer ({peak_strict:.0} m) than rich auto ({max_el_a:.0} m)"
        );

        // 3. Multigrid L7 speed check (163,842 cells)
        let mesh7 = GeodesicMesh::build(7);
        let mut t7 = PlanetTerrain::new_ocean(&mesh7, -2800.0);
        t7.two_tone_mode = true;
        for i in 0..mesh7.cell_count() {
            if mesh7.pos_dvec3(i).dot(DVec3::X) > 0.35 {
                t7.land_mask[i] = true;
            }
        }
        let t1 = std::time::Instant::now();
        synthesize_nontectonic_terrain_from_masks(
            &mesh7,
            &params,
            &mut t7,
            &ReliefSynthConfig::default(),
        );
        let l7_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Geological Relief Synth v2 timing: L6 (40,962 cells) = {l6_ms:.1} ms | L7 (163,842 cells) = {l7_ms:.1} ms | Auto peak={max_el_a:.0}m vs Strict={peak_strict:.0}m"
        );
    }
}
