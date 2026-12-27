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

fn default_true() -> bool {
    true
}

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
    /// Tier B Autonomous Torque-Balance Wilson Cycle (slab pull, ridge push, basal drag,
    /// collision lock, back-arc slab rollback, ocean plate splitting & microplate capture).
    #[serde(default = "default_true")]
    pub autonomous_wilson_cycle: bool,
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
            autonomous_wilson_cycle: true,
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

        let init_vals: Vec<(bool, f32, f32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let pid = terrain.plate_id[i];
                let pl = &plates[(pid.saturating_sub(1) as usize).min(plates.len() - 1)];
                let p = mesh.pos_dvec3(i);
                let n_val = craton_noise.get_noise_3d(p.x, p.y, p.z);
                let cont = pl.kind == PlateKind::Continental;
                if cont {
                    let d_seed = p.dot(pl.seed_unit).clamp(-1.0, 1.0).acos();
                    let shelf_taper = (1.0 - (d_seed / 1.15).powf(2.4)).clamp(0.0, 1.0) as f32;
                    let h_km = (24.0 + 13.5 * shelf_taper + 5.5 * n_val).clamp(14.0, 48.0);
                    let age = (900.0 + 700.0 * (n_val * 0.5 + 0.5)).clamp(250.0, 2800.0);
                    (true, h_km, age)
                } else {
                    (false, (6.8 + 0.8 * n_val).clamp(5.0, 9.5), 65.0)
                }
            })
            .collect();
        for (i, (c, h, a)) in init_vals.into_iter().enumerate() {
            is_continental[i] = c;
            crust_thickness_km[i] = h;
            crust_age_ma[i] = a;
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

        // 1. Pure Backward (Semi-Lagrangian) Per-Plate Spherical Advection
        //    - Eliminates forward-scatter aliasing holes & diagonal triangle-seam tearing completely!
        //    - Every interior cell of a drifting plate maps backward onto its own plate with 100% coverage.
        //    - Convergent overlaps resolve via buoyancy precedence (Continental overrides Oceanic).
        //    - Only genuine divergent gaps (covered by zero plates) spawn fresh mid-ocean ridge crust.
        if !preserve_coast && drift_factor > 0.02 {
            let adv_dt = (dt_ma * drift_factor) as f64;
            let plates_ref = &self.plates;
            let old_pid = &terrain.plate_id;
            let old_cont = &self.is_continental;
            let old_thick = &self.crust_thickness_km;
            let old_age = &self.crust_age_ma;
            let old_el = &terrain.elevation_m;
            let sea = params.sea_level_m as f32;

            // Precompute each plate's inverse Euler rotation (pole, -angle_rad)
            let inv_rotations: Vec<(u16, DVec3, f64)> = plates_ref
                .iter()
                .map(|pl| {
                    (
                        pl.id,
                        pl.euler_pole.normalize_or_zero(),
                        -pl.angular_speed_deg_per_ma.to_radians() * adv_dt,
                    )
                })
                .collect();

            let advected: Vec<(u16, bool, f32, f32, f32)> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let p = mesh.pos_dvec3(i);
                    let mut best_score = f32::NEG_INFINITY;
                    let mut best_sample: Option<(u16, bool, f32, f32, f32)> = None;

                    for &(pid, pole, neg_ang) in &inv_rotations {
                        let src_p = rodrigues_rotate(p, pole, neg_ang);
                        let ([i0, i1, i2], [w0, w1, w2]) = mesh.locate_barycentric(src_p);

                        let mut w_sum = 0.0_f64;
                        let mut thick_acc = 0.0_f64;
                        let mut age_acc = 0.0_f64;
                        let mut el_acc = 0.0_f64;
                        let mut cont_acc = 0.0_f64;

                        for (vi, wi) in [(i0, w0), (i1, w1), (i2, w2)] {
                            if old_pid[vi] == pid {
                                w_sum += wi;
                                thick_acc += old_thick[vi] as f64 * wi;
                                age_acc += old_age[vi] as f64 * wi;
                                el_acc += old_el[vi] as f64 * wi;
                                if old_cont[vi] {
                                    cont_acc += wi;
                                }
                            }
                        }

                        // Plate covers destination cell `i` if its rotated pre-image falls on `pid`
                        let nearest_vi = if w0 >= w1 && w0 >= w2 {
                            i0
                        } else if w1 >= w2 {
                            i1
                        } else {
                            i2
                        };
                        if w_sum < 0.42 && old_pid[nearest_vi] != pid {
                            continue;
                        }

                        let (thick, age, el, is_cont) = if w_sum > 0.15 {
                            let inv = 1.0 / w_sum;
                            (
                                (thick_acc * inv) as f32,
                                (age_acc * inv) as f32 + dt_ma,
                                (el_acc * inv) as f32,
                                (cont_acc * inv) > 0.45,
                            )
                        } else {
                            (
                                old_thick[nearest_vi],
                                old_age[nearest_vi] + dt_ma,
                                old_el[nearest_vi],
                                old_cont[nearest_vi],
                            )
                        };

                        let score = if is_cont {
                            1_000_000.0 + thick * 100.0
                        } else {
                            10_000.0 - age * 10.0 + thick * 50.0
                        };
                        if score > best_score {
                            best_score = score;
                            best_sample = Some((pid, is_cont, thick, age.min(3500.0), el));
                        }
                    }

                    if let Some(s) = best_sample {
                        s
                    } else {
                        // Genuine divergent gap opening between separating plates -> spawn young MOR seafloor
                        let pid = old_pid[i];
                        (
                            pid,
                            false,
                            7.5_f32,
                            0.0_f32,
                            (sea - 2_450.0).max(params.min_bathymetry_m as f32),
                        )
                    }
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

        // 2b. Tier A & Tier B Wilson-Cycle Mechanics:
        //     Torque-balance plate driving (slab pull, ridge push, basal drag, collision lock),
        //     back-arc slab rollback, dynamic continental rifting, ocean plate splitting & microplate capture!
        if !preserve_coast && drift_factor > 0.15 {
            if self.sim_cfg.autonomous_wilson_cycle {
                self.update_torque_balance_motion(mesh, params, &terrain.plate_id, dt_ma);
                self.apply_backarc_rollback(mesh, &terrain.plate_id, dt_ma);
                self.manage_ocean_plates(mesh, params, &mut terrain.plate_id, dt_ma);
            } else {
                self.apply_collision_welding(mesh, &terrain.plate_id, dt_ma);
            }
            self.maybe_split_supercontinent(mesh, params, &mut terrain.plate_id, dt_ma);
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

    /// Tier B Autonomous 3×3 Spherical Torque-Balance Plate Solver (`D · ω = T`):
    /// - Basal mantle drag (`Σ c (I - r rᵀ)` — 3.2× stronger under deep continental roots)
    /// - Cold slab pull at subduction trenches (`F ∝ sqrt(age) · n`) + slab sinking resistance
    /// - Elevated mid-ocean ridge & rift push (`F ∝ -n`)
    /// - Viscous collision lock across continental sutures (pivots & closes like a zipper!)
    /// - Smooth speed saturation (`v / sqrt(1 + (v/S)²)`) & temporal relaxation over `6 Ma`
    fn update_torque_balance_motion(
        &mut self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        plate_ids: &[u16],
        dt_ma: f32,
    ) {
        let p_cnt = self.plates.len();
        if p_cnt < 2 {
            return;
        }
        let n = mesh.cell_count();
        let r_km = params.radius_km().max(250.0);
        let cell_area_unit = (4.0 * std::f64::consts::PI * r_km * r_km) / (n as f64 * 10_000.0);
        let edge_unit = mesh.mean_spacing_km(r_km).max(1.0) / 100.0;

        let prev_omega: Vec<DVec3> = self.plates.iter().map(|p| p.omega_rad_per_ma()).collect();
        let mut drag_d = vec![[[0.0_f64; 3]; 3]; p_cnt];
        let mut torque_t = vec![DVec3::ZERO; p_cnt];
        let mut cont_cells = vec![0usize; p_cnt];
        let mut total_cells = vec![0usize; p_cnt];

        // 1. Accumulate basal drag tensor `D += c * (I - r r^T)` and boundary torques
        for i in 0..n {
            let pid = plate_ids[i] as usize;
            if pid == 0 || pid > p_cnt {
                continue;
            }
            let pi = pid - 1;
            let r = mesh.pos_dvec3(i);
            let is_c = self.is_continental[i];
            total_cells[pi] += 1;
            if is_c {
                cont_cells[pi] += 1;
            }

            // Basal mantle drag: continental roots drag ~3.2x harder than thin oceanic lithosphere
            let c_drag = (if is_c { 3.2 } else { 1.0 }) * cell_area_unit * 0.018;
            let rv = [r.x, r.y, r.z];
            for a in 0..3 {
                for b in 0..3 {
                    let eye = if a == b { 1.0 } else { 0.0 };
                    drag_d[pi][a][b] += c_drag * (eye - rv[a] * rv[b]);
                }
            }

            let bk = self.boundary_kind[i];
            if bk == BoundaryKind::Interior {
                continue;
            }

            // Find partner neighbor across the boundary
            for &nb in mesh.cell_neighbors(i) {
                let nbi = nb as usize;
                let nb_pid = plate_ids[nbi] as usize;
                if nb_pid == 0 || nb_pid > p_cnt || nb_pid == pid {
                    continue;
                }
                let pj = nb_pid - 1;
                let p_nb = mesh.pos_dvec3(nbi);
                let raw_n = p_nb - r;
                let tang_n = (raw_n - r * raw_n.dot(r)).normalize_or_zero();
                if tang_n.length_squared() < 1e-12 {
                    continue;
                }
                let a_vec = r.cross(tang_n); // r × n  (so n · (ω × r) = ω · a_vec)
                let av = [a_vec.x, a_vec.y, a_vec.z];

                match bk {
                    BoundaryKind::OceanContinentSubduction | BoundaryKind::OceanOceanSubduction => {
                        // Cold dense oceanic lithosphere pulls toward the trench (slab pull)
                        if !is_c {
                            let age = self.crust_age_ma[i].clamp(5.0, 220.0) as f64;
                            let pull_mag = 0.065 * (age / 80.0).sqrt() * edge_unit;
                            torque_t[pi] += a_vec * pull_mag;

                            // Mantle slab resistance limits terminal subduction speed
                            let c_slab = 1.45 * edge_unit;
                            let opp_n_speed = prev_omega[pj].dot(a_vec);
                            for a in 0..3 {
                                for b in 0..3 {
                                    drag_d[pi][a][b] += c_slab * av[a] * av[b];
                                }
                            }
                            torque_t[pi] += a_vec * (c_slab * opp_n_speed);
                        }
                    }
                    BoundaryKind::OceanOceanDivergent | BoundaryKind::ContinentContinentDivergent => {
                        // Hot buoyant ridge flanks push away from the spreading axis (-tang_n)
                        let push_mag = if bk == BoundaryKind::OceanOceanDivergent {
                            0.022
                        } else {
                            0.018
                        } * edge_unit;
                        torque_t[pi] -= a_vec * push_mag;
                    }
                    BoundaryKind::ContinentContinentConvergent => {
                        // Viscous collision lock across continental sutures (strong normal, weak shear)
                        let c_coll = 4.2 * edge_unit;
                        let rel_closing = (prev_omega[pi] - prev_omega[pj]).dot(a_vec) > 0.0;
                        let k_n = if rel_closing { 1.0 } else { 0.15 };
                        let opp_n = prev_omega[pj].dot(a_vec);
                        for a in 0..3 {
                            for b in 0..3 {
                                drag_d[pi][a][b] += c_coll * k_n * av[a] * av[b];
                            }
                        }
                        torque_t[pi] += a_vec * (c_coll * k_n * opp_n);
                    }
                    _ => {}
                }
                break;
            }
        }

        // 2. Solve `D · ω = T` per plate, apply smooth speed saturation & temporal relaxation (`relax_myr = 6`)
        let blend = 1.0 - (-(dt_ma as f64) / 6.0).exp();
        let earth_r_scale = (6_371.0 / r_km).clamp(0.25, 4.0);
        for pi in 0..p_cnt {
            if total_cells[pi] < 4 {
                continue;
            }
            // Add tiny isotropic regularization so small/symmetric plates never produce a singular matrix
            let mut d = drag_d[pi];
            let reg = (d[0][0] + d[1][1] + d[2][2]).max(1e-6) * 0.015;
            d[0][0] += reg;
            d[1][1] += reg;
            d[2][2] += reg;

            // If torque is nearly zero (e.g. isolated plate with no trenches/ridges), retain gentle mantle drift
            let t_vec = if torque_t[pi].length() < 1e-7 {
                prev_omega[pi] * (d[0][0] + d[1][1] + d[2][2]) * 0.25
            } else {
                torque_t[pi]
            };

            let mut target = solve_3x3_linear(d, [t_vec.x, t_vec.y, t_vec.z]);
            let is_cont_dom = (cont_cells[pi] as f64) > 0.22 * (total_cells[pi] as f64);

            // Smooth square-root speed saturation: continents ~2.5-4.5 cm/yr, oceans ~5-10 cm/yr
            let soft_cm_yr = if is_cont_dom { 4.2 } else { 9.5 };
            let max_cm_yr = if is_cont_dom { 6.0 } else { 12.0 };
            let cm_to_rad_ma = (10.0 / r_km) * earth_r_scale.sqrt();
            let s_rad = soft_cm_yr * cm_to_rad_ma;
            let max_rad = max_cm_yr * cm_to_rad_ma;

            let speed = target.length();
            if speed > 1e-9 && s_rad > 1e-9 {
                let sat = 1.0 / (1.0 + (speed / s_rad).powi(2)).sqrt();
                target *= sat;
                let s2 = target.length();
                if s2 > max_rad {
                    target *= max_rad / s2;
                }
            }

            let new_w = prev_omega[pi] + (target - prev_omega[pi]) * blend;
            let len = new_w.length();
            if len > 1e-6 {
                self.plates[pi].euler_pole = new_w / len;
                self.plates[pi].angular_speed_deg_per_ma = len.to_degrees().clamp(0.05, 1.35);
            }
        }
    }

    /// Tier B Back-Arc Slab Rollback: when an old cold oceanic slab (`age > 85 Ma`) subducts steeply,
    /// the overriding margin behind the volcanic arc stretches & thins into a shallow back-arc sea
    /// (Sea of Japan / Mariana Trough style).
    fn apply_backarc_rollback(&mut self, mesh: &GeodesicMesh, plate_ids: &[u16], dt_ma: f32) {
        let n = mesh.cell_count();
        let mut rollback_seeds = Vec::new();
        for i in 0..n {
            let bk = self.boundary_kind[i];
            if bk != BoundaryKind::OceanContinentSubduction && bk != BoundaryKind::OceanOceanSubduction {
                continue;
            }
            if !self.is_continental[i] && bk == BoundaryKind::OceanContinentSubduction {
                continue;
            }
            let my_pid = plate_ids[i];
            let has_old_slab = mesh.cell_neighbors(i).iter().any(|&nb| {
                let nbi = nb as usize;
                plate_ids[nbi] != my_pid
                    && !self.is_continental[nbi]
                    && self.crust_age_ma[nbi] > 85.0
            });
            if has_old_slab {
                rollback_seeds.push((i, my_pid));
            }
        }
        if rollback_seeds.is_empty() {
            return;
        }
        // Thin crust 2–3 hops behind the trench on the overriding plate (opening a back-arc basin!)
        let thin_km = (0.38 * dt_ma).clamp(0.1, 1.8);
        for (seed, my_pid) in rollback_seeds {
            for &nb1 in mesh.cell_neighbors(seed) {
                let c1 = nb1 as usize;
                if plate_ids[c1] != my_pid {
                    continue;
                }
                for &nb2 in mesh.cell_neighbors(c1) {
                    let c2 = nb2 as usize;
                    if plate_ids[c2] == my_pid && self.boundary_kind[c2] == BoundaryKind::Interior {
                        self.crust_thickness_km[c2] = (self.crust_thickness_km[c2] - thin_km).max(16.0);
                        if self.is_continental[c2] && self.crust_thickness_km[c2] < 18.5 {
                            // Back-arc sea opens behind the arc strip!
                            self.is_continental[c2] = false;
                            self.crust_thickness_km[c2] = 9.0;
                            self.crust_age_ma[c2] = 2.0;
                        }
                    }
                }
            }
        }
    }

    /// Tier B Ocean Plate Lifecycle:
    /// 1. Captures tiny oceanic microplates (< 1.2% planet area, no land) into their longest neighbor.
    /// 2. Splits oversized oceanic plates (> 24% planet area, no land) along a fresh mid-ocean ridge
    ///    so seafloor stays geologically young (< 200 Ma).
    fn manage_ocean_plates(
        &mut self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        plate_ids: &mut [u16],
        dt_ma: f32,
    ) {
        let n = mesh.cell_count();
        let p_cnt = self.plates.len();
        if p_cnt < 3 {
            return;
        }
        let mut tot = vec![0usize; p_cnt];
        let mut land = vec![0usize; p_cnt];
        for i in 0..n {
            let pid = plate_ids[i] as usize;
            if pid >= 1 && pid <= p_cnt {
                tot[pid - 1] += 1;
                if self.is_continental[i] {
                    land[pid - 1] += 1;
                }
            }
        }

        // 1. Capture tiny pure-ocean microplates into their longest neighbor
        let micro_limit = (n as f64 * 0.012) as usize;
        for pi in 0..p_cnt {
            if tot[pi] == 0 || tot[pi] >= micro_limit || land[pi] > 0 {
                continue;
            }
            let pid = (pi + 1) as u16;
            let mut nb_counts = vec![0usize; p_cnt];
            for i in 0..n {
                if plate_ids[i] != pid {
                    continue;
                }
                for &nb in mesh.cell_neighbors(i) {
                    let op = plate_ids[nb as usize] as usize;
                    if op >= 1 && op <= p_cnt && op != pi + 1 && tot[op - 1] >= micro_limit {
                        nb_counts[op - 1] += 1;
                    }
                }
            }
            if let Some((host_idx, &cnt)) = nb_counts.iter().enumerate().max_by_key(|&(_, c)| c) {
                if cnt > 0 {
                    let host_id = (host_idx + 1) as u16;
                    for p in plate_ids.iter_mut() {
                        if *p == pid {
                            *p = host_id;
                        }
                    }
                    tot[host_idx] += tot[pi];
                    tot[pi] = 0;
                }
            }
        }

        // 2. Split oversized pure-ocean plates (> 24% of surface) on a ~30 Ma cadence
        if self.plates.len() >= 24 || self.time_ma < 20.0 {
            return;
        }
        let prev_b = ((self.time_ma - dt_ma as f64).max(0.0) / 30.0).floor() as i64;
        let cur_b = (self.time_ma / 30.0).floor() as i64;
        if cur_b <= prev_b {
            return;
        }
        let split_limit = (n as f64 * 0.24) as usize;
        let Some((big_idx, _)) = tot
            .iter()
            .enumerate()
            .filter(|&(pi, &c)| c >= split_limit && land[pi] == 0)
            .max_by_key(|&(_, &c)| c)
        else {
            return;
        };

        let big_id = (big_idx + 1) as u16;
        let center = self.plates[big_idx].seed_unit.normalize();
        let ref_up = if center.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
        let cut_n = center.cross(ref_up).normalize();
        let new_id = (self.plates.len() + 1) as u16;
        let mut s_a = DVec3::ZERO;
        let mut s_b = DVec3::ZERO;
        let mut cnt_b = 0usize;
        for i in 0..n {
            if plate_ids[i] != big_id {
                continue;
            }
            let p = mesh.pos_dvec3(i);
            if p.dot(cut_n) > 0.0 {
                plate_ids[i] = new_id;
                s_b += p;
                cnt_b += 1;
            } else {
                s_a += p;
            }
        }
        if cnt_b < split_limit / 4 || cnt_b > tot[big_idx] * 3 / 4 {
            for p in plate_ids.iter_mut() {
                if *p == new_id {
                    *p = big_id;
                }
            }
            return;
        }
        let seed_a = s_a.normalize_or_zero();
        let seed_b = s_b.normalize_or_zero();
        let sep = (seed_b - seed_a).normalize_or_zero();
        let earth_r_scale = (6_371.0 / params.radius_km().max(250.0)).clamp(0.25, 4.0);
        let spd = (0.55 * earth_r_scale).clamp(0.25, 1.1);
        let mut new_pl = self.plates[big_idx].clone();
        new_pl.id = new_id;
        new_pl.kind = PlateKind::Oceanic;
        new_pl.name = format!("Ocean Plate {new_id}");
        new_pl.seed_unit = seed_b;
        new_pl.euler_pole = seed_b.cross(sep).normalize_or_zero();
        new_pl.angular_speed_deg_per_ma = spd;
        new_pl.color_rgb = [
            ((new_id as u32 * 59 + 40) % 120 + 40) as u8,
            ((new_id as u32 * 107 + 80) % 140 + 70) as u8,
            ((new_id as u32 * 173 + 120) % 100 + 135) as u8,
        ];
        self.plates[big_idx].seed_unit = seed_a;
        self.plates[big_idx].euler_pole = seed_a.cross(-sep).normalize_or_zero();
        self.plates[big_idx].angular_speed_deg_per_ma = spd;
        self.plates.push(new_pl);
        recount_plate_cells(&mut self.plates, plate_ids);
    }

    /// Tier A Collision Welding: when two continental plates sustain a broad head-on collision,
    /// smoothly damp their relative angular velocity so they dock along a Himalayan suture
    /// instead of passing endlessly through each other.
    fn apply_collision_welding(&mut self, mesh: &GeodesicMesh, plate_ids: &[u16], dt_ma: f32) {
        let p_cnt = self.plates.len();
        if p_cnt < 2 {
            return;
        }
        let mut pair_hits = vec![0u32; p_cnt * p_cnt];
        for (i, &bk) in self.boundary_kind.iter().enumerate() {
            if bk != BoundaryKind::ContinentContinentConvergent {
                continue;
            }
            let pa = plate_ids[i] as usize;
            if pa == 0 || pa > p_cnt {
                continue;
            }
            for &nb in mesh.cell_neighbors(i) {
                let pb = plate_ids[nb as usize] as usize;
                if pb != 0 && pb <= p_cnt && pb != pa && self.is_continental[nb as usize] {
                    let lo = pa.min(pb) - 1;
                    let hi = pa.max(pb) - 1;
                    pair_hits[lo * p_cnt + hi] += 1;
                    break;
                }
            }
        }
        let min_weld_cells = (mesh.cell_count() / 650).max(8) as u32;
        let damp_rate = (0.045 * dt_ma).clamp(0.01, 0.35) as f64;
        for a in 0..p_cnt {
            for b in (a + 1)..p_cnt {
                let hits = pair_hits[a * p_cnt + b];
                if hits < min_weld_cells {
                    continue;
                }
                let strength = ((hits as f64 / (min_weld_cells as f64 * 3.0)).min(1.0)) * damp_rate;
                let wa = self.plates[a].omega_rad_per_ma();
                let wb = self.plates[b].omega_rad_per_ma();
                let w_mid = (wa + wb) * 0.5;
                let new_wa = wa + (w_mid - wa) * strength;
                let new_wb = wb + (w_mid - wb) * strength;
                let apply_omega = |pl: &mut TectonicPlate, w: DVec3| {
                    let len = w.length();
                    if len > 1e-6 {
                        pl.euler_pole = w / len;
                        pl.angular_speed_deg_per_ma = len.to_degrees().clamp(0.08, 1.4);
                    }
                };
                apply_omega(&mut self.plates[a], new_wa);
                apply_omega(&mut self.plates[b], new_wb);
            }
        }
    }

    /// Tier A Dynamic Continental Rifting: if a large continental plate (> 16% of planet area)
    /// sits over a mantle hotspot or reaches maturity (> 30 Ma), split it along a curved great-circle
    /// fracture into two diverging plates so new oceans open realistically!
    fn maybe_split_supercontinent(
        &mut self,
        mesh: &GeodesicMesh,
        params: &PlanetParams,
        plate_ids: &mut [u16],
        dt_ma: f32,
    ) {
        if self.plates.len() >= 24 || self.time_ma < 28.0 {
            return;
        }
        // Only evaluate rifting every ~25 Ma cadence
        let prev_bucket = ((self.time_ma - dt_ma as f64).max(0.0) / 25.0).floor() as i64;
        let cur_bucket = (self.time_ma / 25.0).floor() as i64;
        if cur_bucket <= prev_bucket {
            return;
        }

        let n = mesh.cell_count();
        let min_super_cells = (n as f64 * 0.16) as usize;
        let Some((cand_idx, _)) = self
            .plates
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == PlateKind::Continental && p.cell_count >= min_super_cells)
            .max_by_key(|(_, p)| p.cell_count)
        else {
            return;
        };

        let cand_id = self.plates[cand_idx].id;
        let center = self.plates[cand_idx].seed_unit.normalize();
        let ref_up = if center.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
        let east = center.cross(ref_up).normalize();
        let north = east.cross(center).normalize();
        let ang = ((self.gen_cfg.seed.wrapping_add(cur_bucket as u64 * 7919) % 360) as f64).to_radians();
        // Rift cutting plane normal passing near the continent's core (curved gently by low-freq noise)
        let cut_normal = (east * ang.cos() + north * ang.sin()).normalize();

        let mut warp = FastNoiseLite::with_seed((self.gen_cfg.seed as i32).wrapping_add(cur_bucket as i32 * 31));
        warp.set_noise_type(Some(NoiseType::OpenSimplex2));
        warp.set_frequency(Some(2.6));

        let new_id = (self.plates.len() + 1) as u16;
        let mut side_a_sum = DVec3::ZERO;
        let mut side_b_sum = DVec3::ZERO;
        let mut side_b_cnt = 0usize;

        for i in 0..n {
            if plate_ids[i] != cand_id {
                continue;
            }
            let p = mesh.pos_dvec3(i);
            let bend = warp.get_noise_3d(p.x, p.y, p.z) as f64 * 0.09;
            if p.dot(cut_normal) + bend > 0.0 {
                plate_ids[i] = new_id;
                side_b_sum += p;
                side_b_cnt += 1;
            } else {
                side_a_sum += p;
            }
        }

        if side_b_cnt < min_super_cells / 4 || side_b_cnt > self.plates[cand_idx].cell_count * 3 / 4 {
            // Abort degenerate sliver split and restore IDs
            for pid in plate_ids.iter_mut() {
                if *pid == new_id {
                    *pid = cand_id;
                }
            }
            return;
        }

        let seed_a = side_a_sum.normalize_or_zero();
        let seed_b = side_b_sum.normalize_or_zero();
        let earth_r_scale = (6_371.0 / params.radius_km().max(250.0)).clamp(0.25, 4.0);
        let spread_deg_ma = (0.38 * earth_r_scale).clamp(0.18, 0.95);

        // Give the two halves opposing drift components perpendicular to the rift plane!
        let sep_dir_b = (seed_b - seed_a).normalize_or_zero();
        let pole_b = seed_b.cross(sep_dir_b).normalize_or_zero();
        let pole_a = seed_a.cross(-sep_dir_b).normalize_or_zero();

        if pole_a.length_squared() > 0.5 {
            self.plates[cand_idx].seed_unit = seed_a;
            self.plates[cand_idx].euler_pole = pole_a;
            self.plates[cand_idx].angular_speed_deg_per_ma = spread_deg_ma;
        }

        let mut new_plate = self.plates[cand_idx].clone();
        new_plate.id = new_id;
        new_plate.name = format!("Rift Plate {new_id}");
        new_plate.seed_unit = seed_b;
        new_plate.euler_pole = if pole_b.length_squared() > 0.5 {
            pole_b
        } else {
            -self.plates[cand_idx].euler_pole
        };
        new_plate.angular_speed_deg_per_ma = spread_deg_ma;
        new_plate.color_rgb = [
            ((new_id as u32 * 83 + 70) % 190 + 55) as u8,
            ((new_id as u32 * 149 + 90) % 190 + 55) as u8,
            ((new_id as u32 * 211 + 60) % 190 + 55) as u8,
        ];
        self.plates.push(new_plate);
        recount_plate_cells(&mut self.plates, plate_ids);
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
        // Parallel boundary geological forcing with Orogen-style asymmetric collisions,
        // structured rift grabens + shoulders, widened mid-ocean ridges & oceanic fracture zones!
        let mut thick_delta = vec![0.0_f32; n];
        let mut elev_bias = vec![0.0_f32; n];
        let mut is_rift_axis = vec![false; n];
        let mut is_convergent_belt = vec![false; n];

        let scale = self.sim_cfg.uplift_scale * (dt_ma * 0.35).clamp(0.15, 3.0);

        thick_delta
            .par_iter_mut()
            .zip(elev_bias.par_iter_mut())
            .zip(is_rift_axis.par_iter_mut())
            .zip(is_convergent_belt.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((td, eb), rift_f), conv_f))| {
                let s = self.boundary_stress[i].abs().clamp(0.2, 2.2);
                match self.boundary_kind[i] {
                    BoundaryKind::Interior => {}
                    BoundaryKind::ContinentContinentConvergent => {
                        // Asymmetric Himalayan orogeny: older/thicker plate overrides (high plateau);
                        // thinner plate underthrusts with steeper front
                        let my_h = self.crust_thickness_km[i];
                        let mut opp_h = my_h;
                        let mut cnt = 0.0_f32;
                        for &nb in mesh.cell_neighbors(i) {
                            let nbi = nb as usize;
                            if self.is_continental[nbi] && (self.crust_thickness_km[nbi] - my_h).abs() > 0.2 {
                                opp_h += self.crust_thickness_km[nbi];
                                cnt += 1.0;
                            }
                        }
                        let overriding = if cnt > 0.5 { my_h >= opp_h / (cnt + 1.0) } else { true };
                        let asym = if overriding { 1.18 } else { 0.82 };
                        *td = 5.2 * s * scale * asym;
                        *eb = 1_650.0 * s * self.sim_cfg.uplift_scale * asym;
                        *conv_f = true;
                    }
                    BoundaryKind::OceanContinentSubduction => {
                        if self.is_continental[i] {
                            *td = 3.8 * s * scale;
                            *eb = 1_350.0 * s * self.sim_cfg.uplift_scale;
                            *conv_f = true;
                        } else {
                            *td = -0.5 * s * scale;
                            *eb = -3_200.0 * s * self.sim_cfg.uplift_scale;
                        }
                    }
                    BoundaryKind::OceanOceanSubduction => {
                        let my_age = self.crust_age_ma[i];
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
                            *td = 1.8 * s * scale;
                            *eb = 1_450.0 * s * self.sim_cfg.uplift_scale;
                        } else {
                            *td = 0.4 * s * scale;
                            *eb = -2_600.0 * s * self.sim_cfg.uplift_scale;
                        }
                    }
                    BoundaryKind::OceanOceanDivergent => {
                        // Mid-ocean spreading ridge (widened cleanly across diffuse_passes below)
                        *eb = 1_650.0 * self.sim_cfg.uplift_scale;
                    }
                    BoundaryKind::ContinentContinentDivergent => {
                        // Structured Rift Graben axis (raised shoulders applied right outside!)
                        *td = -2.4 * s * scale;
                        *eb = -1_150.0 * s * self.sim_cfg.uplift_scale;
                        *rift_f = true;
                    }
                    BoundaryKind::Transform => {
                        if self.is_continental[i] {
                            *td = 0.6 * s * scale;
                            *eb = 380.0 * self.sim_cfg.uplift_scale;
                        } else {
                            // Orogen Ocean Rework Step 3: Oceanic Transform Fracture Zone linear depression!
                            *eb = -320.0 * self.sim_cfg.uplift_scale;
                        }
                    }
                }
            });

        // Add subtle rift shoulders right alongside continental rift axes & foreland dips behind ranges
        let mut shoulder_eb = vec![0.0_f32; n];
        shoulder_eb.par_iter_mut().enumerate().for_each(|(i, dst)| {
            if !self.is_continental[i] || is_rift_axis[i] || is_convergent_belt[i] {
                return;
            }
            let near_rift = mesh
                .cell_neighbors(i)
                .iter()
                .any(|&nb| is_rift_axis[nb as usize]);
            if near_rift {
                *dst = 360.0 * self.sim_cfg.uplift_scale;
            }
        });
        elev_bias
            .par_iter_mut()
            .zip(shoulder_eb.par_iter())
            .for_each(|(e, &sh)| *e += sh);

        // Parallel diffusion of mountain belts, rift shoulders, trenches & ridges over realistic widths (~250-500 km)
        let step_km = mesh.mean_spacing_km(params.radius_km()).max(20.0);
        let diffuse_passes = ((340.0 / step_km).round() as usize).clamp(2, 8);
        let mut tmp_t = vec![0.0_f32; n];
        let mut tmp_e = vec![0.0_f32; n];

        for _ in 0..diffuse_passes {
            tmp_t
                .par_iter_mut()
                .zip(tmp_e.par_iter_mut())
                .enumerate()
                .for_each(|(i, (dt_out, de_out))| {
                    let nbrs = mesh.cell_neighbors(i);
                    let inv = 1.0 / nbrs.len().max(1) as f32;
                    let avg_t: f32 =
                        nbrs.iter().map(|&nb| thick_delta[nb as usize]).sum::<f32>() * inv;
                    let avg_e: f32 =
                        nbrs.iter().map(|&nb| elev_bias[nb as usize]).sum::<f32>() * inv;
                    *dt_out = thick_delta[i] * 0.55 + avg_t * 0.45;
                    *de_out = elev_bias[i] * 0.55 + avg_e * 0.45;
                });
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

/// Solves a 3×3 linear system `A * x = b` via Cramer's rule with safe near-singular fallback.
#[inline]
fn solve_3x3_linear(a: [[f64; 3]; 3], b: [f64; 3]) -> DVec3 {
    let det3 = |m: [[f64; 3]; 3]| -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det3(a);
    if d.abs() < 1e-18 {
        return DVec3::ZERO;
    }
    let dx = det3([
        [b[0], a[0][1], a[0][2]],
        [b[1], a[1][1], a[1][2]],
        [b[2], a[2][1], a[2][2]],
    ]);
    let dy = det3([
        [a[0][0], b[0], a[0][2]],
        [a[1][0], b[1], a[1][2]],
        [a[2][0], b[2], a[2][2]],
    ]);
    let dz = det3([
        [a[0][0], a[0][1], b[0]],
        [a[1][0], a[1][1], b[1]],
        [a[2][0], a[2][1], b[2]],
    ]);
    DVec3::new(dx / d, dy / d, dz / d)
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

    #[test]
    fn tier_b_autonomous_wilson_cycle_drives_plates_smoothly_for_100_ma() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -3200.0);
        let mut state = TectonicState::init_from_scratch(
            &mesh,
            &params,
            &mut terrain,
            PlateGenConfig {
                seed: 777,
                plate_count: 10,
                ..Default::default()
            },
        );
        assert!(state.sim_cfg.autonomous_wilson_cycle);
        for _ in 0..20 {
            state.step_ma(&mesh, &params, &mut terrain, 5.0);
        }
        assert!((state.time_ma - 100.0).abs() < 1e-4);
        // Every plate must have finite, bounded angular velocity & zero NaNs in elevation
        for pl in &state.plates {
            assert!(pl.angular_speed_deg_per_ma.is_finite());
            assert!(pl.angular_speed_deg_per_ma <= 1.5);
        }
        assert!(terrain.elevation_m.iter().all(|e| e.is_finite()));
        let lf = terrain.land_area_fraction(&mesh);
        assert!(lf > 0.08 && lf < 0.85, "expected realistic continents after 100 Ma, got {lf:.3}");
    }
}
