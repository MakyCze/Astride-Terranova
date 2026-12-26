//! Rigid-body spherical tectonic plates, 3D Euler rotation poles, mantle hotspots,
//! domain-warped plate partitioning (from-scratch AND fitted onto pre-based terrain),
//! and boundary kinematic classification.

use std::f64::consts::TAU;

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

/// Lithosphere crust class for a tectonic plate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlateKind {
    /// Thick, buoyant granitic lithosphere (~35 km thick, ~2700 kg/m³).
    Continental,
    /// Thin, dense basaltic lithosphere (~7 km thick, ~2980 kg/m³).
    Oceanic,
}

impl PlateKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Continental => "Continental",
            Self::Oceanic => "Oceanic",
        }
    }
}

/// Kinematic & geological classification of a plate boundary cell.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BoundaryKind {
    #[default]
    Interior = 0,
    ContinentContinentConvergent = 1,
    OceanContinentSubduction = 2,
    OceanOceanSubduction = 3,
    OceanOceanDivergent = 4,
    ContinentContinentDivergent = 5,
    Transform = 6,
}

impl BoundaryKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Interior => "Plate Interior",
            Self::ContinentContinentConvergent => "Continental Collision (Orogeny)",
            Self::OceanContinentSubduction => "Ocean–Continent Subduction",
            Self::OceanOceanSubduction => "Ocean–Ocean Island Arc",
            Self::OceanOceanDivergent => "Mid-Ocean Ridge (Spreading)",
            Self::ContinentContinentDivergent => "Continental Rift Valley",
            Self::Transform => "Transform Fault",
        }
    }

    pub fn overlay_rgb(self) -> [u8; 3] {
        match self {
            Self::Interior => [40, 48, 64],
            Self::ContinentContinentConvergent => [245, 72, 62],
            Self::OceanContinentSubduction => [245, 132, 52],
            Self::OceanOceanSubduction => [230, 92, 165],
            Self::OceanOceanDivergent => [58, 212, 238],
            Self::ContinentContinentDivergent => [110, 232, 152],
            Self::Transform => [242, 214, 78],
        }
    }
}

/// Rigid spherical tectonic plate rotating around a 3D Euler pole.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicPlate {
    /// 1-based plate identifier (`1..=N`).
    pub id: u16,
    pub name: String,
    pub kind: PlateKind,
    /// Unit vector of the plate's seed/centroid on the sphere.
    pub seed_unit: DVec3,
    /// Unit vector of the 3D Euler rotation pole on the sphere.
    pub euler_pole: DVec3,
    /// Angular speed in degrees per million years (Ma). Typical Earth plates: `0.15..1.1 °/Ma`.
    pub angular_speed_deg_per_ma: f64,
    /// Visual categorical RGB color for plate map overlay.
    pub color_rgb: [u8; 3],
    /// Number of cells currently belonging to this plate.
    pub cell_count: usize,
}

impl TectonicPlate {
    /// Angular velocity vector `omega` in radians per million years (rad/Ma).
    #[inline]
    pub fn omega_rad_per_ma(&self) -> DVec3 {
        self.euler_pole.normalize_or_zero() * self.angular_speed_deg_per_ma.to_radians()
    }

    /// Surface tangential velocity vector at unit-sphere point `u`, in km per Ma.
    #[inline]
    pub fn velocity_km_per_ma(&self, u: DVec3, radius_km: f64) -> DVec3 {
        self.omega_rad_per_ma().cross(u) * radius_km
    }

    /// Surface tangential velocity in cm/year (`100 km/Ma = 10 cm/yr`, i.e., `km/Ma * 0.1 = cm/yr`).
    #[inline]
    pub fn speed_cm_per_yr(&self, u: DVec3, radius_km: f64) -> f64 {
        self.velocity_km_per_ma(u, radius_km).length() * 0.1
    }

    /// Reorients the Euler pole so the plate moves along local compass azimuth `azimuth_deg`
    /// (`0° = North`, `90° = East`) at its `seed_unit` center.
    pub fn set_drift_azimuth_deg(&mut self, azimuth_deg: f64) {
        let p = self.seed_unit.normalize();
        let ref_up = if p.y.abs() < 0.95 { DVec3::Y } else { DVec3::X };
        let east = p.cross(ref_up).normalize();
        let north = east.cross(p).normalize();
        let az = azimuth_deg.to_radians();
        let vel_dir = (north * az.cos() + east * az.sin()).normalize();
        // Since v = omega x p, choosing pole = p x v gives omega x p = (p x v) x p = v!
        self.euler_pole = p.cross(vel_dir).normalize();
    }

    /// Computes the current drift compass azimuth (degrees, `0° = North`, `90° = East`) at `seed_unit`.
    pub fn drift_azimuth_deg(&self) -> f64 {
        let p = self.seed_unit.normalize();
        let ref_up = if p.y.abs() < 0.95 { DVec3::Y } else { DVec3::X };
        let east = p.cross(ref_up).normalize();
        let north = east.cross(p).normalize();
        let v = self.omega_rad_per_ma().cross(p);
        if v.length_squared() < 1e-18 {
            return 0.0;
        }
        v.dot(east).atan2(v.dot(north)).to_degrees().rem_euclid(360.0)
    }
}

/// Stationary mantle plume / volcanic hotspot that builds island chains as plates drift over it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MantleHotspot {
    pub name: String,
    pub enabled: bool,
    pub pos_unit: DVec3,
    /// Footprint radius of volcanic edifice in km.
    pub radius_km: f64,
    /// Uplift rate in meters per Ma (e.g. `400..1500 m/Ma`).
    pub uplift_m_per_ma: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlateGenConfig {
    pub seed: u64,
    /// Number of major + minor tectonic plates (`4..=32`).
    pub plate_count: usize,
    /// Fraction of plates initialized as continental when generating from scratch (`0.15..0.75`).
    pub continental_plate_fraction: f32,
    /// Domain-warp jaggedness applied to plate boundaries (`0.0..1.0`).
    pub boundary_jaggedness: f32,
    /// Number of stationary mantle hotspots (`0..=10`).
    pub hotspot_count: usize,
    /// Average plate angular velocity scale (`0.2..2.5`, 1.0 ≈ Earth-like ~4–6 cm/yr).
    pub drift_speed_scale: f32,
}

impl Default for PlateGenConfig {
    fn default() -> Self {
        Self {
            seed: 4040,
            plate_count: 12,
            continental_plate_fraction: 0.42,
            boundary_jaggedness: 0.45,
            hotspot_count: 4,
            drift_speed_scale: 1.0,
        }
    }
}

/// Deterministic xorshift64* PRNG for reproducible plate seeds & Euler poles.
#[derive(Debug, Clone)]
pub(crate) struct SimpleRng(pub u64);

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    pub fn next_unit_vec(&mut self) -> DVec3 {
        let z = self.next_f64() * 2.0 - 1.0;
        let phi = self.next_f64() * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        DVec3::new(r * phi.cos(), z, r * phi.sin()).normalize()
    }
}

/// Generates well-separated plate seeds on the unit sphere (Fibonacci spiral + jitter) and
/// assigns domain-warped geological plate IDs across every geodesic cell.
pub fn partition_plates_from_scratch(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &PlateGenConfig,
) -> (Vec<TectonicPlate>, Vec<u16>, Vec<MantleHotspot>) {
    let count = cfg.plate_count.clamp(4, 32);
    let mut rng = SimpleRng::new(cfg.seed);

    // Golden-angle Fibonacci points + random tangential jitter for realistic uneven plate sizes
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut seeds = Vec::with_capacity(count);
    for i in 0..count {
        let y = 1.0 - ((i as f64 + 0.5) / count as f64) * 2.0;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * (i as f64) + rng.next_f64() * 0.45;
        let base = DVec3::new(r * theta.cos(), y, r * theta.sin());
        let jitter = rng.next_unit_vec() * 0.24;
        seeds.push((base + jitter).normalize());
    }

    let n_cont = ((count as f32 * cfg.continental_plate_fraction).round() as usize).clamp(1, count - 1);
    // Shuffle which seeds are continental
    let mut order: Vec<usize> = (0..count).collect();
    for i in (1..count).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        order.swap(i, j);
    }
    let mut is_cont = vec![false; count];
    for &idx in order.iter().take(n_cont) {
        is_cont[idx] = true;
    }

    // Build plates with realistic speed scaled inversely with planet radius so cm/yr stays Earth-like
    let earth_r_scale = (6_371.0 / params.radius_km().max(250.0)).clamp(0.25, 4.0);
    let mut plates = Vec::with_capacity(count);
    for i in 0..count {
        let id = (i + 1) as u16;
        let kind = if is_cont[i] {
            PlateKind::Continental
        } else {
            PlateKind::Oceanic
        };
        let base_deg_ma = (0.22 + rng.next_f64() * 0.68) * cfg.drift_speed_scale as f64 * earth_r_scale;
        let mut plate = TectonicPlate {
            id,
            name: format!("{} Plate {}", kind.label(), id),
            kind,
            seed_unit: seeds[i],
            euler_pole: DVec3::Y,
            angular_speed_deg_per_ma: base_deg_ma,
            color_rgb: plate_categorical_color(id, kind),
            cell_count: 0,
        };
        plate.set_drift_azimuth_deg(rng.next_f64() * 360.0);
        plates.push(plate);
    }

    let plate_ids = assign_domain_warped_plates(mesh, &plates, cfg.seed, cfg.boundary_jaggedness);
    recount_plate_cells(&mut plates, &plate_ids);

    let hotspots = generate_hotspots(cfg.hotspot_count, params, &mut rng);
    (plates, plate_ids, hotspots)
}

/// Fits tectonic plates directly ONTO existing drawn or imported terrain (both Two-Tone masks
/// and Heightmaps!):
/// - Assigns major continents to continental plates (splitting huge continents if `plate_count` allows)
/// - Places oceanic plates across ocean basins so Mid-Ocean Ridges form naturally between continents
/// - When heightmap relief exists, nudges plate boundaries along existing mountain ridges & trenches!
pub fn partition_plates_on_prebased_terrain(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    cfg: &PlateGenConfig,
) -> (Vec<TectonicPlate>, Vec<u16>, Vec<MantleHotspot>) {
    let target_count = cfg.plate_count.clamp(4, 32);
    let mut rng = SimpleRng::new(cfg.seed);
    let n = mesh.cell_count();

    let mut plate_seeds: Vec<(DVec3, PlateKind, String)> = Vec::with_capacity(target_count);

    // 1. Seed continental plates from the largest detected landmasses
    let max_cont_plates = ((target_count as f32 * 0.55).round() as usize).clamp(1, target_count - 1);
    for lm in terrain.landmasses.iter().take(max_cont_plates) {
        if lm.cell_count < (n / 300).max(6) {
            continue;
        }
        plate_seeds.push((
            lm.centroid_unit.normalize(),
            PlateKind::Continental,
            format!("{} Plate", lm.name),
        ));
    }

    // If only 1 supercontinent (or blank ocean), seed extra continental points on land cells
    if plate_seeds.is_empty() {
        let land_cells: Vec<usize> = (0..n).filter(|&i| terrain.land_mask[i]).collect();
        if !land_cells.is_empty() {
            let pick = land_cells[(rng.next_u64() as usize) % land_cells.len()];
            plate_seeds.push((
                mesh.pos_dvec3(pick),
                PlateKind::Continental,
                "Continental Plate 1".to_owned(),
            ));
        }
    }

    // 2. Seed remaining plates via farthest-point sampling across ocean cells (or all cells on dry/all-land worlds!)
    let ocean_cells: Vec<usize> = (0..n).filter(|&i| !terrain.land_mask[i]).collect();
    let all_cells: Vec<usize> = (0..n).collect();
    let has_ocean = !ocean_cells.is_empty();
    let sample_pool = if has_ocean { &ocean_cells } else { &all_cells };
    while plate_seeds.len() < target_count && !sample_pool.is_empty() {
        let mut best_u = rng.next_unit_vec();
        let mut best_min_dist = -1.0_f64;
        // Sample 64 random candidates and pick the farthest from all existing seeds
        for _ in 0..64 {
            let ci = sample_pool[(rng.next_u64() as usize) % sample_pool.len()];
            let u = mesh.pos_dvec3(ci);
            let min_d = plate_seeds
                .iter()
                .map(|(s, _, _)| u.dot(*s).clamp(-1.0, 1.0).acos())
                .fold(f64::INFINITY, f64::min);
            if min_d > best_min_dist {
                best_min_dist = min_d;
                best_u = u;
            }
        }
        let idx = plate_seeds.len() + 1;
        if has_ocean {
            plate_seeds.push((best_u, PlateKind::Oceanic, format!("Oceanic Plate {idx}")));
        } else {
            plate_seeds.push((
                best_u,
                PlateKind::Continental,
                format!("Continental Plate {idx}"),
            ));
        }
    }

    // 3. Build plate structs with realistic Euler velocities
    let earth_r_scale = (6_371.0 / params.radius_km().max(250.0)).clamp(0.25, 4.0);
    let mut plates: Vec<TectonicPlate> = plate_seeds
        .into_iter()
        .enumerate()
        .map(|(i, (seed_u, kind, name))| {
            let id = (i + 1) as u16;
            let spd = (0.24 + rng.next_f64() * 0.62) * cfg.drift_speed_scale as f64 * earth_r_scale;
            let mut pl = TectonicPlate {
                id,
                name,
                kind,
                seed_unit: seed_u,
                euler_pole: DVec3::Y,
                angular_speed_deg_per_ma: spd,
                color_rgb: plate_categorical_color(id, kind),
                cell_count: 0,
            };
            pl.set_drift_azimuth_deg(rng.next_f64() * 360.0);
            pl
        })
        .collect();

    // 4. Grow plates outward via terrain-aware Dial's bucketed Dijkstra (mark on pop so mountain
    //    ridges and deep trenches genuinely slow propagation and capture plate boundaries!)
    let mut plate_ids = vec![0u16; n];
    let mut seeded = vec![false; n];
    let mut buckets: Vec<Vec<(usize, u16)>> = vec![Vec::new(); 16];

    // Seed each plate at its nearest unclaimed cell (preventing empty ghost plates on seed collisions!)
    for pl in &plates {
        let mut c = mesh.locate_cell(pl.seed_unit);
        if seeded[c] {
            if let Some(alt) = mesh
                .cell_neighbors(c)
                .iter()
                .map(|&nb| nb as usize)
                .find(|&nbi| !seeded[nbi])
            {
                c = alt;
            }
        }
        if !seeded[c] {
            seeded[c] = true;
            buckets[0].push((c, pl.id));
        }
    }

    // Use slight noise + elevation barrier delay so boundaries hug mountain chains & trenches naturally
    let mut warp = FastNoiseLite::with_seed((cfg.seed & 0x7fff_ffff) as i32);
    warp.set_noise_type(Some(NoiseType::OpenSimplex2));
    warp.set_fractal_type(Some(FractalType::FBm));
    warp.set_fractal_octaves(Some(3));
    warp.set_frequency(Some(4.5));

    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m.max(1000.0) as f32;
    let use_ridge_barrier = !terrain.two_tone_mode;

    let mut remaining = n;
    let mut cur_bucket = 0usize;
    let mut guard = 0usize;
    while remaining > 0 && guard < n * 24 {
        guard += 1;
        if buckets[cur_bucket].is_empty() {
            cur_bucket = (cur_bucket + 1) % 16;
            if buckets.iter().all(|b| b.is_empty()) {
                break;
            }
            continue;
        }
        let batch = std::mem::take(&mut buckets[cur_bucket]);
        for (c, pid) in batch {
            if plate_ids[c] != 0 {
                continue;
            }
            plate_ids[c] = pid;
            remaining = remaining.saturating_sub(1);
            let pl_is_cont = plates[(pid - 1) as usize].kind == PlateKind::Continental;
            for &nb in mesh.cell_neighbors(c) {
                let nbi = nb as usize;
                if plate_ids[nbi] != 0 {
                    continue;
                }
                let p = mesh.pos_dvec3(nbi);
                let n_val = (warp.get_noise_3d(p.x, p.y, p.z) * 0.5 + 0.5) as f32;
                let mut step_cost = 1.0 + n_val * (2.5 * cfg.boundary_jaggedness);

                // Continental plates expand slightly faster inside continents, slower across deep ocean
                if pl_is_cont != terrain.land_mask[nbi] {
                    step_cost += 2.2;
                }
                // High mountain ridges & deep trenches slow propagation -> boundaries snap to them!
                if use_ridge_barrier {
                    let e = terrain.elevation_m[nbi];
                    if e > sea + max_el * 0.35 {
                        step_cost += 4.0 * ((e - sea) / max_el).clamp(0.0, 1.0);
                    } else if e < sea - 5500.0 {
                        step_cost += 3.0;
                    }
                }

                let dst = (cur_bucket + (step_cost.round() as usize).clamp(1, 14)) % 16;
                buckets[dst].push((nbi, pid));
            }
        }
        cur_bucket = (cur_bucket + 1) % 16;
    }

    // Fallback for any untouched cell
    for i in 0..n {
        if plate_ids[i] == 0 {
            let p = mesh.pos_dvec3(i);
            let best = plates
                .iter()
                .max_by(|a, b| p.dot(a.seed_unit).total_cmp(&p.dot(b.seed_unit)))
                .map(|pl| pl.id)
                .unwrap_or(1);
            plate_ids[i] = best;
        }
    }

    recount_plate_cells(&mut plates, &plate_ids);
    let hotspots = generate_hotspots(cfg.hotspot_count, params, &mut rng);
    (plates, plate_ids, hotspots)
}

fn assign_domain_warped_plates(
    mesh: &GeodesicMesh,
    plates: &[TectonicPlate],
    seed: u64,
    jaggedness: f32,
) -> Vec<u16> {
    let mut wx = FastNoiseLite::with_seed((seed & 0x7fff_ffff) as i32);
    wx.set_noise_type(Some(NoiseType::OpenSimplex2));
    wx.set_fractal_type(Some(FractalType::FBm));
    wx.set_fractal_octaves(Some(4));
    wx.set_frequency(Some(3.4));

    let mut wy = FastNoiseLite::with_seed(((seed.wrapping_add(17)) & 0x7fff_ffff) as i32);
    wy.set_noise_type(Some(NoiseType::OpenSimplex2));
    wy.set_fractal_type(Some(FractalType::FBm));
    wy.set_fractal_octaves(Some(4));
    wy.set_frequency(Some(3.4));

    let mut wz = FastNoiseLite::with_seed(((seed.wrapping_add(41)) & 0x7fff_ffff) as i32);
    wz.set_noise_type(Some(NoiseType::OpenSimplex2));
    wz.set_fractal_type(Some(FractalType::FBm));
    wz.set_fractal_octaves(Some(4));
    wz.set_frequency(Some(3.4));

    let amp = (jaggedness.clamp(0.0, 1.0) as f64) * 0.28;

    mesh.positions
        .par_iter()
        .map(|&pf| {
            let p = pf.as_dvec3();
            let q = if amp > 1e-4 {
                (p + DVec3::new(
                    wx.get_noise_3d(p.x, p.y, p.z) as f64 * amp,
                    wy.get_noise_3d(p.x, p.y, p.z) as f64 * amp,
                    wz.get_noise_3d(p.x, p.y, p.z) as f64 * amp,
                ))
                .normalize()
            } else {
                p
            };

            let mut best_id = 1u16;
            let mut best_dot = f64::NEG_INFINITY;
            for pl in plates {
                let d = q.dot(pl.seed_unit);
                if d > best_dot {
                    best_dot = d;
                    best_id = pl.id;
                }
            }
            best_id
        })
        .collect()
}

pub fn recount_plate_cells(plates: &mut [TectonicPlate], plate_ids: &[u16]) {
    for pl in plates.iter_mut() {
        pl.cell_count = 0;
    }
    for &pid in plate_ids {
        if pid >= 1 && (pid as usize) <= plates.len() {
            plates[(pid - 1) as usize].cell_count += 1;
        }
    }
}

/// Classifies every geodesic cell's tectonic boundary type and signed convergence stress
/// (`+` = compressive orogeny/subduction, `-` = divergent rifting/spreading, `0` = interior).
pub fn classify_plate_boundaries(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    plates: &[TectonicPlate],
    plate_ids: &[u16],
    is_continental: &[bool],
) -> (Vec<BoundaryKind>, Vec<f32>) {
    let n = mesh.cell_count();
    let r_km = params.radius_km();

    let results: Vec<(BoundaryKind, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let pid_a = plate_ids[i];
            if pid_a == 0 || (pid_a as usize) > plates.len() {
                return (BoundaryKind::Interior, 0.0);
            }
            let pl_a = &plates[(pid_a - 1) as usize];
            let p_a = mesh.pos_dvec3(i);
            let v_a = pl_a.velocity_km_per_ma(p_a, r_km);

            let mut max_abs_rel = 0.0_f64;
            let mut chosen_kind = BoundaryKind::Interior;
            let mut signed_conv = 0.0_f64;

            for &nb in mesh.cell_neighbors(i) {
                let j = nb as usize;
                let pid_b = plate_ids[j];
                if pid_b == pid_a || pid_b == 0 || (pid_b as usize) > plates.len() {
                    continue;
                }
                let pl_b = &plates[(pid_b - 1) as usize];
                let p_b = mesh.pos_dvec3(j);
                let v_b = pl_b.velocity_km_per_ma(p_b, r_km);

                // Tangent unit normal pointing from cell A toward neighbor B
                let raw_n = p_b - p_a;
                let tang_n = (raw_n - p_a * raw_n.dot(p_a)).normalize_or_zero();
                if tang_n.length_squared() < 1e-12 {
                    continue;
                }

                let dv = v_a - v_b;
                let vn = dv.dot(tang_n); // > 0 => converging, < 0 => diverging
                let vt = (dv - tang_n * vn).length();
                let mag = dv.length();

                if mag > max_abs_rel {
                    max_abs_rel = mag;
                    signed_conv = vn;
                    let ca = is_continental[i];
                    let cb = is_continental[j];
                    chosen_kind = if vn.abs() < vt * 0.45 && vt > 8.0 {
                        BoundaryKind::Transform
                    } else if vn >= 0.0 {
                        match (ca, cb) {
                            (true, true) => BoundaryKind::ContinentContinentConvergent,
                            (true, false) | (false, true) => BoundaryKind::OceanContinentSubduction,
                            (false, false) => BoundaryKind::OceanOceanSubduction,
                        }
                    } else if ca && cb {
                        BoundaryKind::ContinentContinentDivergent
                    } else {
                        BoundaryKind::OceanOceanDivergent
                    };
                }
            }

            // Normalize stress to roughly [-1, +1] where ~60 km/Ma (6 cm/yr) ≈ 1.0
            let stress = (signed_conv / 60.0).clamp(-2.5, 2.5) as f32;
            (chosen_kind, stress)
        })
        .collect();

    let mut kinds = Vec::with_capacity(n);
    let mut stress = Vec::with_capacity(n);
    for (k, s) in results {
        kinds.push(k);
        stress.push(s);
    }
    (kinds, stress)
}

fn generate_hotspots(count: usize, params: &PlanetParams, rng: &mut SimpleRng) -> Vec<MantleHotspot> {
    let count = count.min(12);
    let base_r = (params.diameter_km * 0.022).clamp(60.0, 750.0);
    (0..count)
        .map(|i| MantleHotspot {
            name: format!("Mantle Plume {}", i + 1),
            enabled: true,
            pos_unit: rng.next_unit_vec(),
            radius_km: base_r * (0.75 + rng.next_f64() * 0.65),
            uplift_m_per_ma: (550.0 + rng.next_f64() * 650.0) as f32,
        })
        .collect()
}

fn plate_categorical_color(id: u16, kind: PlateKind) -> [u8; 3] {
    let hue = ((id as f32 * 0.618_034) % 1.0).abs();
    let (sat, val) = match kind {
        PlateKind::Continental => (0.48, 0.78),
        PlateKind::Oceanic => (0.58, 0.44),
    };
    let h6 = hue * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = val * (1.0 - sat);
    let q = val * (1.0 - f * sat);
    let t = val * (1.0 - (1.0 - f) * sat);
    let (r, g, b) = match i % 6 {
        0 => (val, t, p),
        1 => (q, val, p),
        2 => (p, val, t),
        3 => (p, q, val),
        4 => (t, p, val),
        _ => (val, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}
