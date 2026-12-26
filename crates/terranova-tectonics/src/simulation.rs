//! Spherical Plate Tectonics Time-Stepping Simulator:
//! - Airy isostatic balance + Parsons-Sclater oceanic thermal subsidence
//! - Convergent Himalayan sutures, Andean subduction arcs & trenches, island arcs,
//!   mid-ocean spreading ridges, continental rifts, transform faults, and mantle hotspots
//! - Supports BOTH Coastline-Locked Tectonic Relief Synthesis (on pre-based drawn/imported maps)
//!   and Full Forward Spherical Drift over Geological Time (Ma) with timeline snapshot rollback!

use std::collections::VecDeque;

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::erosion::{ErosionConfig, apply_geological_erosion};
use crate::landmass::segment_landmasses;
use crate::plates::{
    BoundaryKind, MantleHotspot, PlateGenConfig, PlateKind, TectonicPlate,
    classify_plate_boundaries, partition_plates_from_scratch, partition_plates_on_prebased_terrain,
    recount_plate_cells,
};

const RHO_MANTLE: f32 = 3300.0;
const RHO_CONTINENTAL: f32 = 2700.0;
const RHO_OCEANIC: f32 = 2980.0;
const MAX_TIMELINE_SNAPSHOTS: usize = 36;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TectonicSimConfig {
    /// `1.0` = strictly preserve pre-drawn/imported coastlines while synthesizing plate-driven
    /// mountains/trenches/ridges; `0.0` = full free spherical continental drift over Ma!
    pub coastline_lock: f32,
    /// Uplift / orogeny intensity multiplier (`0.2..2.5`).
    pub uplift_scale: f32,
    /// Rate at which crust relaxes toward Airy isostatic elevation (`0.1..1.0`).
    pub isostasy_rate: f32,
    /// Geological erosion parameters applied during each tectonic step.
    pub erosion: ErosionConfig,
    /// Hotspot volcanism intensity multiplier (`0.0..2.5`).
    pub hotspot_scale: f32,
    /// Geological time increment per step in Millions of Years (Ma).
    pub dt_ma: f32,
}

impl Default for TectonicSimConfig {
    fn default() -> Self {
        Self {
            coastline_lock: 0.0,
            uplift_scale: 1.0,
            isostasy_rate: 0.55,
            erosion: ErosionConfig::default(),
            hotspot_scale: 1.0,
            dt_ma: 2.0,
        }
    }
}

/// Compact geological epoch snapshot enabling instant timeline scrubbing & rollback.
#[derive(Debug, Clone)]
pub struct TectonicSnapshot {
    pub time_ma: f64,
    pub elevation_m: Vec<f32>,
    pub land_mask: Vec<bool>,
    pub plate_id: Vec<u16>,
    pub is_continental: Vec<bool>,
    pub crust_thickness_km: Vec<f32>,
    pub crust_age_ma: Vec<f32>,
    pub plate_seeds: Vec<DVec3>,
}

/// Complete live tectonic simulation state synchronized with a `GeodesicMesh` and `PlanetTerrain`.
#[derive(Debug, Clone)]
pub struct TectonicState {
    pub mesh_level: u8,
    /// Current elapsed geological time in Millions of Years (Ma).
    pub time_ma: f64,
    pub gen_cfg: PlateGenConfig,
    pub sim_cfg: TectonicSimConfig,
    pub plates: Vec<TectonicPlate>,
    pub hotspots: Vec<MantleHotspot>,

    /// Per-cell crustal composition (`true` = buoyant continental, `false` = dense oceanic).
    pub is_continental: Vec<bool>,
    /// Per-cell crustal thickness in km (continental ~30–75 km, oceanic ~6–12 km).
    pub crust_thickness_km: Vec<f32>,
    /// Per-cell crustal age in Ma (young near ridges -> old near subduction trenches).
    pub crust_age_ma: Vec<f32>,
    /// Per-cell classified plate boundary kind.
    pub boundary_kind: Vec<BoundaryKind>,
    /// Per-cell normalized convergence (+) / divergence (-) boundary stress.
    pub boundary_stress: Vec<f32>,

    /// Geological history snapshots for timeline scrubbing & rollback.
    pub snapshots: Vec<TectonicSnapshot>,
    /// Index of the currently active snapshot in `snapshots`.
    pub active_snapshot_idx: usize,
}

impl TectonicState {
    /// Initializes a brand-new tectonic system from scratch, generating plates, hotspots,
    /// crustal thickness, spreading ages, and Airy-isostatic elevation directly into `terrain`.
    pub fn init_from_scratch(
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &mut PlanetTerrain,
        gen_cfg: PlateGenConfig,
    ) -> Self {
        let (plates, plate_ids, hotspots) = partition_plates_from_scratch(mesh, params, &gen_cfg);
        let n = mesh.cell_count();
        terrain.two_tone_mode = false;
        terrain.plate_id = plate_ids;

        let mut is_continental = vec![false; n];
        let mut crust_thickness_km = vec![7.0_f32; n];
        let mut crust_age_ma = vec![80.0_f32; n];

        let mut craton_noise = FastNoiseLite::with_seed((gen_cfg.seed & 0x7fff_ffff) as i32);
        craton_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
        craton_noise.set_fractal_type(Some(FractalType::FBm));
        craton_noise.set_fractal_octaves(Some(5));
        craton_noise.set_frequency(Some(2.6));

        for i in 0..n {
            let pid = terrain.plate_id[i];
            let pl = &plates[(pid.saturating_sub(1) as usize).min(plates.len() - 1)];
            let p = mesh.pos_dvec3(i);
            let n_val = craton_noise.get_noise_3d(p.x, p.y, p.z);
            let cont = pl.kind == PlateKind::Continental;
            is_continental[i] = cont;
            if cont {
                // Keep continental cratons mostly inside the plate with organic coastal margins
                let d_seed = p.dot(pl.seed_unit).clamp(-1.0, 1.0).acos();
                let shelf_taper = (1.0 - (d_seed / 1.15).powf(2.4)).clamp(0.0, 1.0) as f32;
                let h_km = 24.0 + 13.5 * shelf_taper + 5.5 * n_val;
                crust_thickness_km[i] = h_km.clamp(14.0, 48.0);
                crust_age_ma[i] = (900.0 + 700.0 * (n_val * 0.5 + 0.5)).clamp(250.0, 2800.0);
            } else {
                crust_thickness_km[i] = (6.8 + 0.8 * n_val).clamp(5.0, 9.5);
                crust_age_ma[i] = 65.0;
            }
        }

        let (boundary_kind, boundary_stress) =
            classify_plate_boundaries(mesh, params, &plates, &terrain.plate_id, &is_continental);

        // Compute realistic oceanic crust ages radiating outward from divergent mid-ocean ridges
        seed_oceanic_ages_from_ridges(mesh, params, &boundary_kind, &is_continental, &mut crust_age_ma);

        let sim_cfg = TectonicSimConfig {
            coastline_lock: 0.0,
            ..Default::default()
        };

        let mut state = Self {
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

        // Synthesize initial Airy-isostatic elevation + immediate boundary mountain belts/trenches
        state.apply_initial_isostatic_relief(mesh, params, terrain, false);
        state.record_snapshot(terrain);
        state
    }

    /// Fits tectonic plates directly ONTO the user's pre-drawn or imported terrain (heightmap or two-tone),
    /// defaulting to `coastline_lock = 1.0` so initial uplift respects their coastlines unless unlocked!
    pub fn init_on_prebased_terrain(
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &mut PlanetTerrain,
        gen_cfg: PlateGenConfig,
    ) -> Self {
        let (plates, plate_ids, hotspots) =
            partition_plates_on_prebased_terrain(mesh, params, terrain, &gen_cfg);
        let n = mesh.cell_count();
        terrain.plate_id = plate_ids;

        let sea = params.sea_level_m as f32;
        let is_continental = terrain.land_mask.clone();
        let mut crust_thickness_km = vec![7.0_f32; n];
        let mut crust_age_ma = vec![80.0_f32; n];

        let mut craton_noise = FastNoiseLite::with_seed((gen_cfg.seed & 0x7fff_ffff) as i32);
        craton_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
        craton_noise.set_fractal_type(Some(FractalType::FBm));
        craton_noise.set_fractal_octaves(Some(4));
        craton_noise.set_frequency(Some(3.0));

        for i in 0..n {
            let p = mesh.pos_dvec3(i);
            let nv = craton_noise.get_noise_3d(p.x, p.y, p.z);
            if is_continental[i] {
                if terrain.two_tone_mode {
                    crust_thickness_km[i] = (32.5 + 3.0 * nv).clamp(27.0, 42.0);
                } else {
                    // Invert Airy isostasy using the same `el_scale` as `relax_airy_isostasy` so pre-imported mountains keep deep roots!
                    let el_scale = (params.max_elevation_m as f32 / 9_000.0).clamp(0.35, 3.0);
                    let rel_km = ((terrain.elevation_m[i] - sea) / (1000.0 * el_scale)).clamp(-2.0, 18.0);
                    let buoy = 1.0 - (RHO_CONTINENTAL / RHO_MANTLE); // ~0.1818
                    crust_thickness_km[i] = (31.0 + rel_km / buoy).clamp(24.0, 78.0);
                }
                crust_age_ma[i] = (800.0 + 600.0 * (nv * 0.5 + 0.5)).clamp(200.0, 2500.0);
            } else {
                crust_thickness_km[i] = (7.0 + 0.7 * nv).clamp(5.0, 10.0);
                crust_age_ma[i] = 75.0;
            }
        }

        let (boundary_kind, boundary_stress) =
            classify_plate_boundaries(mesh, params, &plates, &terrain.plate_id, &is_continental);
        seed_oceanic_ages_from_ridges(mesh, params, &boundary_kind, &is_continental, &mut crust_age_ma);

        let sim_cfg = TectonicSimConfig {
            coastline_lock: 1.0, // Respect pre-based coastlines by default; user can lower to drift freely!
            ..Default::default()
        };

        let mut state = Self {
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

        // If coming from a flat two-tone mask, immediately synthesize base tectonic relief respecting coastlines!
        if terrain.two_tone_mode {
            terrain.two_tone_mode = false;
            state.apply_initial_isostatic_relief(mesh, params, terrain, true);
        }

        state.record_snapshot(terrain);
        state
    }

    /// Reclassifies boundaries & recounts plate cells (call after user edits plate azimuth/speed/kind).
    pub fn refresh_kinematics(
        &mut self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &PlanetTerrain,
    ) {
        recount_plate_cells(&mut self.plates, &terrain.plate_id);
        let (bk, bs) = classify_plate_boundaries(
            mesh,
            params,
            &self.plates,
            &terrain.plate_id,
            &self.is_continental,
        );
        self.boundary_kind = bk;
        self.boundary_stress = bs;
    }

    /// Advances the tectonic simulation forward by `dt_ma` million years!
    pub fn step_ma(
        &mut self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &mut PlanetTerrain,
        dt_ma: f32,
    ) {
        let dt_ma = dt_ma.clamp(0.1, 25.0);
        let n = mesh.cell_count();
        terrain.two_tone_mode = false;

        let lock = self.sim_cfg.coastline_lock.clamp(0.0, 1.0);
        let drift_factor = 1.0 - lock;
        let preserve_coast = lock >= 0.85;

        // 1. Hybrid Forward-Precedence + Same-Plate Semi-Lagrangian Spherical Plate Advection
        //    - Forward push resolves convergent collisions (buoyant continents override oceanic plates!)
        //    - Unclaimed divergent gaps keep their local plate ID and spawn fresh seafloor (age = 0, 7.5 km),
        //      preventing opposing plates from swapping IDs across mid-ocean ridges!
        if !preserve_coast && drift_factor > 0.02 {
            let adv_dt = (dt_ma * drift_factor) as f64;
            let plates_ref = &self.plates;
            let old_pid = &terrain.plate_id;
            let old_cont = &self.is_continental;
            let old_thick = &self.crust_thickness_km;
            let old_age = &self.crust_age_ma;
            let old_el = &terrain.elevation_m;
            let sea = params.sea_level_m as f32;

            // Step 1a: Forward-project every cell along its plate's Euler rotation (parallel)
            let forward_targets: Vec<usize> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let pid = old_pid[i];
                    if pid == 0 || (pid as usize) > plates_ref.len() {
                        return i;
                    }
                    let pl = &plates_ref[(pid - 1) as usize];
                    let angle_rad = pl.angular_speed_deg_per_ma.to_radians() * adv_dt;
                    let dst_p = rodrigues_rotate(
                        mesh.pos_dvec3(i),
                        pl.euler_pole.normalize_or_zero(),
                        angle_rad,
                    );
                    mesh.locate_cell(dst_p)
                })
                .collect();

            // Step 1b: Resolve collisions at each destination cell via buoyancy precedence
            //          (Continental overrides Oceanic; thicker / younger buoyant crust wins ties)
            let mut winner_src = vec![u32::MAX; n];
            let mut winner_score = vec![f32::NEG_INFINITY; n];
            for (src, &dst) in forward_targets.iter().enumerate() {
                let pid = old_pid[src];
                if pid == 0 || (pid as usize) > plates_ref.len() {
                    continue;
                }
                let score = if old_cont[src] {
                    1_000_000.0 + old_thick[src] * 100.0
                } else {
                    10_000.0 - old_age[src] * 10.0 + old_thick[src] * 50.0
                };
                if score > winner_score[dst] {
                    winner_score[dst] = score;
                    winner_src[dst] = src as u32;
                }
            }

            // Step 1c: Smooth same-plate barycentric gather for claimed cells, seafloor spreading for gaps
            let advected: Vec<(u16, bool, f32, f32, f32)> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let w_src = winner_src[i];
                    if w_src == u32::MAX {
                        // Divergent gap opening between separating plates -> keep local plate ID &
                        // spawn fresh young mid-ocean ridge crust (NEVER swap across the ridge!)
                        let pid = old_pid[i];
                        return (pid, false, 7.5_f32, 0.0_f32, (sea - 2_450.0).max(params.min_bathymetry_m as f32));
                    }
                    let src_idx = w_src as usize;
                    let win_pid = old_pid[src_idx];
                    let pl = &plates_ref[(win_pid - 1) as usize];
                    let angle_rad = -pl.angular_speed_deg_per_ma.to_radians() * adv_dt;
                    let p = mesh.pos_dvec3(i);
                    let src_p = rodrigues_rotate(p, pl.euler_pole.normalize_or_zero(), angle_rad);
                    let ([i0, i1, i2], [w0, w1, w2]) = mesh.locate_barycentric(src_p);

                    // Blend only vertices belonging to `win_pid` so boundaries stay razor-sharp
                    let mut w_sum = 0.0_f64;
                    let mut thick_acc = 0.0_f64;
                    let mut age_acc = 0.0_f64;
                    let mut el_acc = 0.0_f64;
                    let mut cont_acc = 0.0_f64;
                    for (vi, wi) in [(i0, w0), (i1, w1), (i2, w2)] {
                        if old_pid[vi] == win_pid {
                            w_sum += wi;
                            thick_acc += old_thick[vi] as f64 * wi;
                            age_acc += old_age[vi] as f64 * wi;
                            el_acc += old_el[vi] as f64 * wi;
                            if old_cont[vi] {
                                cont_acc += wi;
                            }
                        }
                    }

                    let (thick, age, el, new_cont) = if w_sum > 0.25 {
                        let inv = 1.0 / w_sum;
                        (
                            (thick_acc * inv) as f32,
                            (age_acc * inv) as f32 + dt_ma,
                            (el_acc * inv) as f32,
                            old_cont[src_idx] || (cont_acc * inv) > 0.5,
                        )
                    } else {
                        (
                            old_thick[src_idx],
                            old_age[src_idx] + dt_ma,
                            old_el[src_idx],
                            old_cont[src_idx],
                        )
                    };

                    (win_pid, new_cont, thick, age.min(3500.0), el)
                })
                .collect();

            for (i, (pid, cont, thick, age, el)) in advected.into_iter().enumerate() {
                terrain.plate_id[i] = pid;
                self.is_continental[i] = cont;
                self.crust_thickness_km[i] = thick;
                self.crust_age_ma[i] = age;
                terrain.elevation_m[i] = el;
            }

            // Advance plate seed centers along their Euler poles
            for pl in &mut self.plates {
                let ang = pl.angular_speed_deg_per_ma.to_radians() * adv_dt;
                pl.seed_unit = rodrigues_rotate(pl.seed_unit, pl.euler_pole.normalize_or_zero(), ang)
                    .normalize();
            }
            recount_plate_cells(&mut self.plates, &terrain.plate_id);
        } else {
            // Even when coastline-locked, oceanic crust ages slightly
            for i in 0..n {
                self.crust_age_ma[i] = (self.crust_age_ma[i] + dt_ma * 0.5).min(3500.0);
            }
        }

        // 2. Reclassify plate boundaries & compute diffused orogenic / trench / ridge belts
        let (bk, bs) = classify_plate_boundaries(
            mesh,
            params,
            &self.plates,
            &terrain.plate_id,
            &self.is_continental,
        );
        self.boundary_kind = bk;
        self.boundary_stress = bs;

        let (belt_thick_delta_km, belt_elev_bias_m) = self.compute_boundary_geology_forcing(
            mesh,
            params,
            dt_ma,
        );

        // Apply crustal thickening/thinning + fresh ridge crust creation
        for i in 0..n {
            let bk_i = self.boundary_kind[i];
            if bk_i == BoundaryKind::OceanOceanDivergent {
                // Fresh mid-ocean basaltic crust resets crustal age near the spreading axis!
                self.crust_age_ma[i] = (self.crust_age_ma[i] * 0.15).min(2.0);
            }
            let min_t = if self.is_continental[i] { 20.0 } else { 5.0 };
            // Preserve volcanic island / seamount crust built by mantle hotspots (up to 68 km)
            // instead of truncating oceanic crust back to 18 km on the next step!
            let max_t = if self.is_continental[i] {
                76.0
            } else {
                self.crust_thickness_km[i].max(20.0).min(68.0)
            };
            self.crust_thickness_km[i] =
                (self.crust_thickness_km[i] + belt_thick_delta_km[i]).clamp(min_t, max_t);

            // Continental rifting eventually thins crust enough to open a new ocean basin (if not locked!)
            if !preserve_coast
                && self.is_continental[i]
                && bk_i == BoundaryKind::ContinentContinentDivergent
                && self.crust_thickness_km[i] < 21.5
            {
                self.is_continental[i] = false;
                self.crust_thickness_km[i] = 8.0;
                self.crust_age_ma[i] = 1.0;
            }
        }

        // 3. Apply Stationary Mantle Hotspots (leaves volcanic island chains as plates drift!)
        if self.sim_cfg.hotspot_scale > 0.01 {
            let r_km = params.radius_km().max(250.0);
            for hs in &self.hotspots {
                if !hs.enabled {
                    continue;
                }
                let arc_lo = (mesh.mean_arc_rad * 0.9).min(0.35);
                let arc_r = (hs.radius_km / r_km).clamp(arc_lo, 0.35);
                let cells = mesh.cells_within_arc(hs.pos_unit, arc_r);
                for (ci, arc) in cells {
                    let u = (1.0 - (arc / arc_r) as f32).clamp(0.0, 1.0);
                    let w = u * u * (3.0 - 2.0 * u);
                    let uplift_m = hs.uplift_m_per_ma * dt_ma * self.sim_cfg.hotspot_scale * w;
                    // Thicken volcanic edifice crust
                    self.crust_thickness_km[ci] =
                        (self.crust_thickness_km[ci] + (uplift_m / 1000.0) * 1.8).min(68.0);
                    terrain.elevation_m[ci] = (terrain.elevation_m[ci] + uplift_m)
                        .min(params.max_elevation_m as f32);
                }
            }
        }

        // 4. Airy Isostatic Equilibrium + Geologic Mountain Micro-Fabric
        self.relax_airy_isostasy(mesh, params, terrain, &belt_elev_bias_m, preserve_coast);

        // 5. Geological Erosion (Stream-Power Fluvial + Thermal Slope Diffusion)
        apply_geological_erosion(
            mesh,
            params,
            terrain,
            &self.sim_cfg.erosion,
            dt_ma,
            preserve_coast,
        );

        // 6. Sync land_mask & landmasses
        let sea = params.sea_level_m as f32;
        let min_dry = params.min_dry_land_m as f32;
        if !preserve_coast {
            terrain.classify_ocean_and_dry_depressions(mesh, sea, min_dry);
        }
        segment_landmasses(mesh, params, terrain);

        self.time_ma += dt_ma as f64;
        self.record_snapshot(terrain);
    }

    fn apply_initial_isostatic_relief(
        &mut self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &mut PlanetTerrain,
        preserve_coast: bool,
    ) {
        let (belt_thick_km, belt_elev_m) = self.compute_boundary_geology_forcing(mesh, params, 4.5);
        for i in 0..mesh.cell_count() {
            let min_t = if self.is_continental[i] { 22.0 } else { 5.0 };
            let max_t = if self.is_continental[i] { 74.0 } else { 16.0 };
            self.crust_thickness_km[i] =
                (self.crust_thickness_km[i] + belt_thick_km[i]).clamp(min_t, max_t);
        }

        let old_rate = self.sim_cfg.isostasy_rate;
        self.sim_cfg.isostasy_rate = 1.0;
        self.relax_airy_isostasy(mesh, params, terrain, &belt_elev_m, preserve_coast);
        self.sim_cfg.isostasy_rate = old_rate;

        apply_geological_erosion(
            mesh,
            params,
            terrain,
            &ErosionConfig {
                fluvial_strength: 0.45,
                thermal_strength: 0.25,
                iterations: 2,
            },
            1.5,
            preserve_coast,
        );

        let sea = params.sea_level_m as f32;
        let min_dry = params.min_dry_land_m as f32;
        if !preserve_coast {
            terrain.classify_ocean_and_dry_depressions(mesh, sea, min_dry);
        }
        segment_landmasses(mesh, params, terrain);
    }

    /// Computes diffused crustal thickening (`km`) and dynamic topography bias (`m`) around all
    /// active plate boundaries: Himalayan belts, Andean coastal arcs & trenches, island arcs,
    /// mid-ocean ridges, continental rifts, and transform scarps.
    fn compute_boundary_geology_forcing(
        &self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        dt_ma: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = mesh.cell_count();
        let mut thick_delta = vec![0.0_f32; n];
        let mut elev_bias = vec![0.0_f32; n];

        let scale = self.sim_cfg.uplift_scale * (dt_ma * 0.35).clamp(0.15, 3.0);

        for i in 0..n {
            let s = self.boundary_stress[i].abs().clamp(0.2, 2.2);
            match self.boundary_kind[i] {
                BoundaryKind::Interior => {}
                BoundaryKind::ContinentContinentConvergent => {
                    // Himalayan orogeny: massive crustal thickening + high plateau
                    thick_delta[i] = 5.2 * s * scale;
                    elev_bias[i] = 1_650.0 * s * self.sim_cfg.uplift_scale;
                }
                BoundaryKind::OceanContinentSubduction => {
                    if self.is_continental[i] {
                        // Andean volcanic mountain belt on overriding continental margin
                        thick_delta[i] = 3.8 * s * scale;
                        elev_bias[i] = 1_300.0 * s * self.sim_cfg.uplift_scale;
                    } else {
                        // Deep offshore subduction trench on subducting oceanic side
                        thick_delta[i] = -0.5 * s * scale;
                        elev_bias[i] = -3_200.0 * s * self.sim_cfg.uplift_scale;
                    }
                }
                BoundaryKind::OceanOceanSubduction => {
                    // Older, denser oceanic slab subducts into deep trench; younger overriding slab builds volcanic island arc!
                    let my_age = self.crust_age_ma[i];
                    let my_pid = self.plates
                        .iter()
                        .find(|_| false)
                        .map(|_| 0u16)
                        .unwrap_or(0);
                    let _ = my_pid;
                    let mut opp_age_sum = 0.0_f32;
                    let mut opp_cnt = 0.0_f32;
                    for &nb in mesh.cell_neighbors(i) {
                        let nbi = nb as usize;
                        if (self.crust_age_ma[nbi] - my_age).abs() > 0.5 {
                            opp_age_sum += self.crust_age_ma[nbi];
                            opp_cnt += 1.0;
                        }
                    }
                    let is_overriding = if opp_cnt > 0.5 {
                        my_age < opp_age_sum / opp_cnt
                    } else {
                        (i & 1) == 0
                    };
                    if is_overriding {
                        thick_delta[i] = 1.8 * s * scale;
                        elev_bias[i] = 1_450.0 * s * self.sim_cfg.uplift_scale;
                    } else {
                        thick_delta[i] = 0.4 * s * scale;
                        elev_bias[i] = -2_600.0 * s * self.sim_cfg.uplift_scale;
                    }
                }
                BoundaryKind::OceanOceanDivergent => {
                    // Mid-ocean spreading ridge: thermally buoyant elevated axial ridge
                    elev_bias[i] = 1_450.0 * self.sim_cfg.uplift_scale;
                }
                BoundaryKind::ContinentContinentDivergent => {
                    // East African Rift: thinned graben valley floor
                    thick_delta[i] = -2.2 * s * scale;
                    elev_bias[i] = -950.0 * s * self.sim_cfg.uplift_scale;
                }
                BoundaryKind::Transform => {
                    // Linear shear fault ridge
                    thick_delta[i] = 0.6 * s * scale;
                    elev_bias[i] = 380.0 * self.sim_cfg.uplift_scale;
                }
            }
        }

        // Diffuse mountain belts & trenches outward over realistic geological belt widths (~250-500 km)
        let step_km = mesh.mean_spacing_km(params.radius_km()).max(20.0);
        let diffuse_passes = ((340.0 / step_km).round() as usize).clamp(2, 8);
        let mut tmp_t = vec![0.0_f32; n];
        let mut tmp_e = vec![0.0_f32; n];

        for _ in 0..diffuse_passes {
            for i in 0..n {
                let nbrs = mesh.cell_neighbors(i);
                let inv = 1.0 / nbrs.len().max(1) as f32;
                let avg_t: f32 = nbrs.iter().map(|&nb| thick_delta[nb as usize]).sum::<f32>() * inv;
                let avg_e: f32 = nbrs.iter().map(|&nb| elev_bias[nb as usize]).sum::<f32>() * inv;
                tmp_t[i] = thick_delta[i] * 0.55 + avg_t * 0.45;
                tmp_e[i] = elev_bias[i] * 0.55 + avg_e * 0.45;
            }
            std::mem::swap(&mut thick_delta, &mut tmp_t);
            std::mem::swap(&mut elev_bias, &mut tmp_e);
        }

        (thick_delta, elev_bias)
    }

    /// Relaxes elevation toward Airy isostatic equilibrium + Parsons-Sclater oceanic cooling,
    /// modulated by 3D ridged geologic structure so mountain ranges look natural and jagged.
    fn relax_airy_isostasy(
        &self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &mut PlanetTerrain,
        dynamic_bias_m: &[f32],
        preserve_coast: bool,
    ) {
        let sea = params.sea_level_m as f32;
        let max_el = params.max_elevation_m as f32;
        let min_dry = params.min_dry_land_m as f32;
        let min_bath = params.min_bathymetry_m as f32;
        let relax = self.sim_cfg.isostasy_rate.clamp(0.05, 1.0);
        let el_scale = (max_el / 9_000.0).clamp(0.35, 3.0);

        let mut ridge = FastNoiseLite::with_seed((self.gen_cfg.seed.wrapping_add(777) & 0x7fff_ffff) as i32);
        ridge.set_noise_type(Some(NoiseType::OpenSimplex2));
        ridge.set_fractal_type(Some(FractalType::Ridged));
        ridge.set_fractal_octaves(Some(5));
        ridge.set_frequency(Some(7.5));

        let buoy_cont = 1.0 - (RHO_CONTINENTAL / RHO_MANTLE); // ~0.1818
        let buoy_ocean = 1.0 - (RHO_OCEANIC / RHO_MANTLE); // ~0.0970
        let ref_freeboard_km = 5.45_f32; // calibrates 30 km continental crust right near sea level!

        let new_elevs: Vec<f32> = (0..mesh.cell_count())
            .into_par_iter()
            .map(|i| {
                let p = mesh.pos_dvec3(i);
                let r_fac = (ridge.get_noise_3d(p.x, p.y, p.z) * 0.5 + 0.5).clamp(0.0, 1.0);
                let h_km = self.crust_thickness_km[i];

                let iso_m = if self.is_continental[i] {
                    // Airy isostasy for buoyant continental lithosphere
                    let base_m = (h_km * buoy_cont - ref_freeboard_km) * 1000.0 * el_scale;
                    let ridge_mod = 0.72 + 0.56 * r_fac.powf(1.4);
                    let high = if base_m > 0.0 {
                        base_m * ridge_mod
                    } else {
                        base_m
                    };
                    sea + high + dynamic_bias_m[i] * (0.65 + 0.70 * r_fac) * el_scale
                } else {
                    // Oceanic lithosphere: Airy buoyancy + Parsons-Sclater thermal cooling (-340 * sqrt(age))
                    let age = self.crust_age_ma[i].clamp(0.0, 220.0);
                    let thermal_sub_m = -2_450.0 - 310.0 * age.sqrt();
                    let thick_boost_m = ((h_km - 7.0) * buoy_ocean * 1000.0).max(-1200.0);
                    let abyss_tex = (r_fac - 0.5) * 380.0;
                    let oc_hi = (max_el * 0.45).max(min_bath - sea);
                    sea + (thermal_sub_m + thick_boost_m + dynamic_bias_m[i] + abyss_tex)
                        .clamp((min_bath - sea).min(oc_hi), oc_hi)
                };

                let mut blended = terrain.elevation_m[i] * (1.0 - relax) + iso_m * relax;
                if preserve_coast {
                    if terrain.land_mask[i] {
                        let floor = if terrain.elevation_m[i] < sea && min_dry < sea - 5.0 {
                            min_dry
                        } else {
                            sea + 12.0
                        };
                        blended = blended.max(floor);
                    } else {
                        blended = blended.min(sea - 15.0);
                    }
                }
                blended.clamp(min_bath, max_el)
            })
            .collect();

        terrain.elevation_m = new_elevs;
    }

    /// Records a geological history snapshot for timeline scrubbing & rollback.
    pub fn record_snapshot(&mut self, terrain: &PlanetTerrain) {
        // Truncate any "future" snapshots if user scrubbed back and stepped forward along a new branch
        if self.active_snapshot_idx + 1 < self.snapshots.len() {
            self.snapshots.truncate(self.active_snapshot_idx + 1);
        }
        // Memory-safe cap on high-res meshes
        let max_snaps = match self.mesh_level {
            0..=6 => MAX_TIMELINE_SNAPSHOTS,
            7 => 16,
            8 => 6,
            _ => 2,
        };
        while self.snapshots.len() >= max_snaps {
            self.snapshots.remove(0);
        }
        self.snapshots.push(TectonicSnapshot {
            time_ma: self.time_ma,
            elevation_m: terrain.elevation_m.clone(),
            land_mask: terrain.land_mask.clone(),
            plate_id: terrain.plate_id.clone(),
            is_continental: self.is_continental.clone(),
            crust_thickness_km: self.crust_thickness_km.clone(),
            crust_age_ma: self.crust_age_ma.clone(),
            plate_seeds: self.plates.iter().map(|p| p.seed_unit).collect(),
        });
        self.active_snapshot_idx = self.snapshots.len().saturating_sub(1);
    }

    /// Restores the planet and tectonic state to snapshot `idx` in geological history.
    pub fn restore_snapshot(
        &mut self,
        idx: usize,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        terrain: &mut PlanetTerrain,
    ) -> bool {
        let Some(snap) = self.snapshots.get(idx).cloned() else {
            return false;
        };
        if snap.elevation_m.len() != mesh.cell_count() {
            return false;
        }
        self.time_ma = snap.time_ma;
        terrain.elevation_m = snap.elevation_m;
        terrain.land_mask = snap.land_mask;
        terrain.plate_id = snap.plate_id;
        self.is_continental = snap.is_continental;
        self.crust_thickness_km = snap.crust_thickness_km;
        self.crust_age_ma = snap.crust_age_ma;
        for (pl, seed) in self.plates.iter_mut().zip(snap.plate_seeds.into_iter()) {
            pl.seed_unit = seed;
        }
        self.active_snapshot_idx = idx;
        self.refresh_kinematics(mesh, params, terrain);
        segment_landmasses(mesh, params, terrain);
        true
    }

    /// Resamples this tectonic state (plates, crustal type/thickness/age, hotspots & boundaries)
    /// onto a new geodesic mesh level (used for L6 proxy -> L7–L10 upsampling and mesh upgrades).
    pub fn resample_to_mesh(
        &self,
        old_mesh: &GeodesicMesh,
        new_mesh: &GeodesicMesh,
        params: &PlanetParams,
        new_terrain: &mut PlanetTerrain,
    ) -> Self {
        let n_new = new_mesh.cell_count();
        let mapped: Vec<(u16, bool, f32, f32)> = (0..n_new)
            .into_par_iter()
            .map(|i| {
                let p = new_mesh.pos_dvec3(i);
                let src = old_mesh.locate_cell(p);
                let pid = self
                    .snapshots
                    .get(self.active_snapshot_idx)
                    .and_then(|s| s.plate_id.get(src).copied())
                    .unwrap_or(1);
                (
                    pid,
                    self.is_continental[src],
                    self.crust_thickness_km[src],
                    self.crust_age_ma[src],
                )
            })
            .collect();

        let mut plate_id = Vec::with_capacity(n_new);
        let mut is_continental = Vec::with_capacity(n_new);
        let mut crust_thickness_km = Vec::with_capacity(n_new);
        let mut crust_age_ma = Vec::with_capacity(n_new);
        for (pid, cont, thick, age) in mapped {
            plate_id.push(pid);
            is_continental.push(cont);
            crust_thickness_km.push(thick);
            crust_age_ma.push(age);
        }

        new_terrain.plate_id = plate_id;
        let mut plates = self.plates.clone();
        recount_plate_cells(&mut plates, &new_terrain.plate_id);
        let (boundary_kind, boundary_stress) = classify_plate_boundaries(
            new_mesh,
            params,
            &plates,
            &new_terrain.plate_id,
            &is_continental,
        );

        let mut resampled = Self {
            mesh_level: new_mesh.level,
            time_ma: self.time_ma,
            gen_cfg: self.gen_cfg.clone(),
            sim_cfg: self.sim_cfg.clone(),
            plates,
            hotspots: self.hotspots.clone(),
            is_continental,
            crust_thickness_km,
            crust_age_ma,
            boundary_kind,
            boundary_stress,
            snapshots: Vec::new(),
            active_snapshot_idx: 0,
        };
        resampled.record_snapshot(new_terrain);
        resampled
    }
}

/// Seeds realistic oceanic crustal age (`0..200 Ma`) via multi-source BFS outward from divergent ridges.
fn seed_oceanic_ages_from_ridges(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    boundary_kind: &[BoundaryKind],
    is_continental: &[bool],
    crust_age_ma: &mut [f32],
) {
    let n = mesh.cell_count();
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::with_capacity(n / 8);

    for i in 0..n {
        if matches!(
            boundary_kind[i],
            BoundaryKind::OceanOceanDivergent | BoundaryKind::ContinentContinentDivergent
        ) {
            dist[i] = 0;
            q.push_back(i);
        }
    }

    if q.is_empty() {
        return;
    }

    while let Some(c) = q.pop_front() {
        let nd = dist[c] + 1;
        for &nb in mesh.cell_neighbors(c) {
            let nbi = nb as usize;
            if dist[nbi] == u32::MAX {
                dist[nbi] = nd;
                q.push_back(nbi);
            }
        }
    }

    // Typical half-spreading rate ~35 km/Ma => age ≈ dist_km / 35
    let step_km = mesh.mean_spacing_km(params.radius_km()) as f32;
    for i in 0..n {
        if !is_continental[i] && dist[i] != u32::MAX {
            let d_km = dist[i] as f32 * step_km;
            crust_age_ma[i] = (d_km / 35.0).clamp(0.5, 210.0);
        }
    }
}

/// Exact Rodrigues rotation of vector `v` around unit axis `axis` by `angle_rad`.
#[inline]
pub fn rodrigues_rotate(v: DVec3, axis: DVec3, angle_rad: f64) -> DVec3 {
    if angle_rad.abs() < 1e-12 || axis.length_squared() < 1e-12 {
        return v;
    }
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn from_scratch_tectonics_and_forward_drift_run_cleanly() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);
        let mut state = TectonicState::init_from_scratch(
            &mesh,
            &params,
            &mut terrain,
            PlateGenConfig::default(),
        );

        assert_eq!(state.plates.len(), 12);
        assert!(terrain.plate_id.iter().all(|&p| p >= 1 && p <= 12));
        assert!(state.boundary_kind.iter().any(|&b| b != BoundaryKind::Interior));

        let el_before = terrain.elevation_m.clone();
        state.step_ma(&mesh, &params, &mut terrain, 4.0);
        assert!((state.time_ma - 4.0).abs() < 1e-6);
        assert_eq!(state.snapshots.len(), 2);
        assert!(terrain.elevation_m.iter().all(|v| v.is_finite()));

        // Verify drift actually evolved elevations
        let diff_sum: f64 = el_before
            .iter()
            .zip(terrain.elevation_m.iter())
            .map(|(&a, &b)| (a - b).abs() as f64)
            .sum();
        assert!(diff_sum > 10_000.0, "expected tectonic evolution, diff_sum={diff_sum}");

        // Verify rollback restores t = 0.0 Ma exactly
        assert!(state.restore_snapshot(0, &mesh, &params, &mut terrain));
        assert!((state.time_ma - 0.0).abs() < 1e-6);
    }

    #[test]
    fn coastline_locked_tectonics_preserves_prebased_two_tone_coastlines() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let mut terrain = generate_from_scratch(
            &mesh,
            &params,
            &ScratchGenConfig {
                two_tone_only: true,
                ..Default::default()
            },
        );
        let orig_mask = terrain.land_mask.clone();

        let mut state = TectonicState::init_on_prebased_terrain(
            &mesh,
            &params,
            &mut terrain,
            PlateGenConfig::default(),
        );
        assert!((state.sim_cfg.coastline_lock - 1.0).abs() < 1e-6);

        state.step_ma(&mesh, &params, &mut terrain, 5.0);

        // Coastlines must match the original two-tone land mask 100%!
        assert_eq!(terrain.land_mask, orig_mask);

        // And realistic mountain relief should now exist above the flat +350 m two-tone value!
        let peak = terrain
            .elevation_m
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(peak > 1500.0, "expected mountain uplift on locked continents, peak={peak}");
    }
}
