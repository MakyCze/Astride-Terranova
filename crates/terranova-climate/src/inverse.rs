//! Backward Biome-Constrained Climate Solver (Milestone 5 — Inverse Climate Modeling):
//! Allows users to paint target biome regions (Desert, Rainforest, Temperate, Glacier, Custom)
//! onto the 2D/3D globe and solve the 5-layer GCM backwards to sustain them physically:
//! - `StrictPhysics`: adjusts only realistic planetary/regional boundary levers (temp offset,
//!   greenhouse, moisture scale, offshore ocean SST nudges) and emits detailed Physical Conflict Diagnostics.
//! - `GuidedAssimilation { enforcement }`: blends Stage-1 physical levers with Stage-2 minimal
//!   smooth compensating forcing clusters (`ForcedTemperatureSource` + `ForcedVerticalAirZone`)
//!   passed directly through the real 5-layer GCM so downstream winds/rain shadows stay self-consistent!
//! - `EnforcedBiomes`: full enforcement + smooth residual assimilation + Naturalness Anomaly Heat Map.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use terranova_core::{
    GeodesicMesh, OrbitalSystem, PlanetParams, PlanetTerrain, lat_lon_from_unit,
};

use crate::atmosphere::simulate_climate_with_progress;
use crate::biomes::{BiomeEnvelope, resolve_biome_override};
use crate::state::{AnnualClimate, ClimateProgressTracker, ClimateSimConfig};
use crate::{
    BackwardBiomeMode, ClimateForcingConfig, ForcedTemperatureSource, ForcedVerticalAirZone,
    TempSourceLayer, TempSourceMode, VerticalForcingDir,
};

/// Human-readable physical conflict report emitted when a painted biome fights planetary geography/orbit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomeConflictDiagnostic {
    pub biome_name: String,
    pub lat_deg: f32,
    pub lon_deg: f32,
    pub cell_count: usize,
    pub actual_temp_c: f32,
    pub target_temp_range: (f32, f32),
    pub actual_precip_mm: f32,
    pub target_precip_range: (f32, f32),
    pub message: String,
}

/// Complete output & Naturalness Anomaly diagnostics from the Backward Biome Climate Solver.
#[derive(Debug, Clone)]
pub struct InverseClimateReport {
    pub mode: BackwardBiomeMode,
    pub painted_cell_count: usize,
    pub painted_patch_count: usize,
    /// Fraction of painted biome cells (`0.0..=1.0`) whose final simulated climate meets their target envelope.
    pub satisfaction_fraction: f32,
    pub recommended_temp_offset_c: f32,
    pub recommended_greenhouse_boost: f32,
    pub recommended_moisture_scale: f32,
    pub synthesized_temp_sources: usize,
    pub synthesized_vertical_zones: usize,
    /// Per-cell Naturalness / Anomaly score on the world mesh (`0.0` = 100% natural, `1.0+` = strong compensating anomaly).
    pub anomaly_score: Vec<f32>,
    /// Per-cell temperature residual / forcing anomaly (°C).
    pub temp_anomaly_c: Vec<f32>,
    /// Per-cell precipitation anomaly magnitude (mm/yr).
    pub precip_anomaly_mm: Vec<f32>,
    pub conflicts: Vec<BiomeConflictDiagnostic>,
}

struct PaintedPatch {
    override_code: u16,
    name: String,
    env: BiomeEnvelope,
    cells: Vec<usize>,
    center_unit: DVec3,
    radius_km: f64,
}

/// Groups contiguous painted `terrain.biome_override` cells of the same biome into patches.
fn extract_painted_patches(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    forcing_cfg: &ClimateForcingConfig,
) -> Vec<PaintedPatch> {
    let n = mesh.cell_count();
    if terrain.biome_override.len() != n {
        return Vec::new();
    }
    let r_km = params.radius_km().max(1.0);
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut patches = Vec::new();

    for i in 0..n {
        let ov = terrain.biome_override[i];
        if ov == 0 || visited[i] || !terrain.land_mask[i] {
            continue;
        }
        let Some((env, name, _)) = resolve_biome_override(ov, &forcing_cfg.custom_biomes) else {
            continue;
        };
        visited[i] = true;
        queue.push_back(i);
        let mut cells = Vec::new();
        let mut sum_pos = DVec3::ZERO;

        while let Some(u) = queue.pop_front() {
            cells.push(u);
            sum_pos += mesh.pos_dvec3(u);
            for &nb in mesh.cell_neighbors(u) {
                let v = nb as usize;
                if !visited[v] && terrain.land_mask[v] && terrain.biome_override[v] == ov {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        let center_unit = sum_pos.normalize_or_zero();
        let mut area_sr = 0.0_f64;
        for &c in &cells {
            area_sr += mesh.cell_steradians[c] as f64;
        }
        let area_km2 = area_sr * r_km * r_km;
        let max_patch_r = (r_km * 0.75).max(20.0);
        let radius_km = ((area_km2 / std::f64::consts::PI).sqrt() * 1.15)
            .clamp(180.0_f64.min(max_patch_r), max_patch_r);
        patches.push(PaintedPatch {
            override_code: ov,
            name,
            env,
            cells,
            center_unit,
            radius_km,
        });
    }
    patches
}

/// Evaluates mean `(air_temp_c, annual_precip_mm_earth_yr)` over a slice of world-mesh cells.
fn evaluate_patch_climate(
    mesh: &GeodesicMesh,
    climate: &AnnualClimate,
    cells: &[usize],
    yr_norm: f32,
) -> (f32, f32) {
    if cells.is_empty() {
        return (15.0, 800.0);
    }
    let mut sum_t = 0.0_f64;
    let mut sum_p = 0.0_f64;
    for &c in cells {
        let sc = if climate.mesh_level == mesh.level {
            c
        } else {
            climate.sim_mesh.locate_cell(mesh.pos_dvec3(c))
        };
        sum_t += climate.mean_air_temp_c[sc] as f64;
        sum_p += (climate.annual_precip_mm[sc] * yr_norm) as f64;
    }
    let inv = 1.0 / cells.len() as f64;
    ((sum_t * inv) as f32, (sum_p * inv) as f32)
}

/// Runs the Two-Stage **Backward Biome-Constrained Climate Solver**:
/// 1. Evaluates a natural baseline (reusing `existing_climate` if provided for instant Stage 1!).
/// 2. Computes physically plausible global boundary-lever adjustments + offshore ocean SST nudges (`StrictPhysics`),
///    plus optional smooth variational thermal/vertical forcing clusters (`GuidedAssimilation` / `EnforcedBiomes`).
/// 3. Re-runs the full coupled 5-layer GCM so all winds, rain shadows, and neighboring regions respond
///    physically and self-consistently!
/// 4. Returns `(AnnualClimate, InverseClimateReport)` including the Naturalness Anomaly Heat Map & diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn solve_backward_biome_climate(
    world_mesh: &GeodesicMesh,
    world_terrain: &PlanetTerrain,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    forcing_cfg: &ClimateForcingConfig,
    sim_cfg: &ClimateSimConfig,
    existing_climate: Option<&AnnualClimate>,
    progress: Option<Arc<ClimateProgressTracker>>,
) -> (AnnualClimate, InverseClimateReport) {
    let n = world_mesh.cell_count();
    let mode = forcing_cfg.backward_mode;
    let patches = extract_painted_patches(world_mesh, params, world_terrain, forcing_cfg);

    // If no target biomes are painted, simply run standard forward physics with 0 anomaly!
    if patches.is_empty() {
        let clim = simulate_climate_with_progress(
            world_mesh,
            world_terrain,
            params,
            orbit,
            forcing_cfg,
            sim_cfg,
            None,
            progress,
        );
        return (
            clim,
            InverseClimateReport {
                mode,
                painted_cell_count: 0,
                painted_patch_count: 0,
                satisfaction_fraction: 1.0,
                recommended_temp_offset_c: sim_cfg.global_temp_offset_c,
                recommended_greenhouse_boost: sim_cfg.greenhouse_boost,
                recommended_moisture_scale: sim_cfg.moisture_scale,
                synthesized_temp_sources: 0,
                synthesized_vertical_zones: 0,
                anomaly_score: vec![0.0; n],
                temp_anomaly_c: vec![0.0; n],
                precip_anomaly_mm: vec![0.0; n],
                conflicts: Vec::new(),
            },
        );
    }

    // Stage 0: Natural baseline climate (reuse existing climate when available to avoid doubling runtime!)
    let baseline: AnnualClimate = if let Some(prev) = existing_climate {
        prev.clone()
    } else {
        let mut base_cfg = sim_cfg.clone();
        base_cfg.spinup_years = 1;
        base_cfg.keyframe_count = base_cfg.keyframe_count.min(6).max(4);
        base_cfg.stream_to_disk_path = None;
        simulate_climate_with_progress(
            world_mesh,
            world_terrain,
            params,
            orbit,
            forcing_cfg,
            &base_cfg,
            None,
            None,
        )
    };

    let enforcement = match mode {
        BackwardBiomeMode::StrictPhysics => 0.0_f32,
        BackwardBiomeMode::GuidedAssimilation { enforcement } => enforcement.clamp(0.0, 1.0),
        BackwardBiomeMode::EnforcedBiomes => 1.0_f32,
    };

    // Stage 1: Measure weighted global & per-patch residuals against target BiomeEnvelopes!
    let mut total_painted = 0usize;
    let mut sum_dt = 0.0_f64;
    let mut sum_dp_rel = 0.0_f64;
    let mut patch_res: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(patches.len());

    let yr_norm = (365.25 / params.year_length_earth_days.max(1.0)) as f32;
    for p in &patches {
        let (act_t, act_p) = evaluate_patch_climate(world_mesh, &baseline, &p.cells, yr_norm);
        let dt = p.env.temp_residual_c(act_t);
        let dp = p.env.precip_residual_mm(act_p);
        let w = p.cells.len() as f64;
        total_painted += p.cells.len();
        sum_dt += dt as f64 * w;
        let dp_rel = (dp / act_p.max(250.0)).clamp(-0.8, 2.5) as f64;
        sum_dp_rel += dp_rel * w;
        patch_res.push((act_t, act_p, dt, dp));
    }

    let mean_dt = (sum_dt / total_painted.max(1) as f64) as f32;
    let mean_dp_rel = (sum_dp_rel / total_painted.max(1) as f64) as f32;

    // Stage 1 Physical Boundary Levers (used in ALL modes including StrictPhysics!)
    // Cap planetary shifts conservatively so unpainted parts of the world stay realistic.
    let mut tuned_sim_cfg = sim_cfg.clone();
    let lever_temp = (mean_dt * 0.45).clamp(-10.0, 10.0);
    tuned_sim_cfg.global_temp_offset_c =
        (sim_cfg.global_temp_offset_c + lever_temp).clamp(-35.0, 35.0);
    let lever_gh = (1.0 + mean_dt * 0.015).clamp(0.70, 1.45);
    tuned_sim_cfg.greenhouse_boost = (sim_cfg.greenhouse_boost * lever_gh).clamp(0.25, 2.5);
    let lever_moist = (1.0 + mean_dp_rel * 0.45).clamp(0.50, 1.85);
    tuned_sim_cfg.moisture_scale = (sim_cfg.moisture_scale * lever_moist).clamp(0.15, 2.5);

    // Stage 2: Synthesize minimal smooth regional ocean SST levers (StrictPhysics allowed up to ±5°C!)
    // AND variational thermal/vertical forcing plumes (scaled by `enforcement` in Guided/Enforced modes!)
    let mut tuned_forcing = forcing_cfg.clone();
    let mut synth_temp_cnt = 0usize;
    let mut synth_vert_cnt = 0usize;
    let r_km = params.radius_km().max(1.0);

    let mut anomaly_score = vec![0.0_f32; n];
    let mut temp_anomaly_c = vec![0.0_f32; n];
    let mut precip_anomaly_mm = vec![0.0_f32; n];

    for (pi, p) in patches.iter().enumerate() {
        let (act_t, _act_p, raw_dt, raw_dp) = patch_res[pi];
        let rem_dt = raw_dt - lever_temp;
        let rem_dp = raw_dp;

        // A. StrictPhysics regional offshore SST lever (realistic warm/cold ocean current adjustment ±5°C)
        if rem_dt.abs() > 2.5 {
            // Find nearest ocean cell within ~1.4 * patch radius for realistic maritime current warming/cooling
            let mut best_oc = None;
            let mut best_dot = -2.0_f64;
            for &c in &p.cells {
                for &nb in world_mesh.cell_neighbors(c) {
                    let nbi = nb as usize;
                    if !world_terrain.land_mask[nbi] {
                        let d = world_mesh.pos_dvec3(nbi).dot(p.center_unit);
                        if d > best_dot {
                            best_dot = d;
                            best_oc = Some(world_mesh.pos_dvec3(nbi));
                        }
                    }
                }
            }
            if let Some(oc_unit) = best_oc {
                let sst_delta = rem_dt.clamp(-5.5, 5.5);
                    let max_r = (r_km * 0.55).max(20.0);
                    tuned_forcing.temp_sources.push(ForcedTemperatureSource {
                    name: format!("InvSST_{}_{}", p.override_code, pi),
                    enabled: true,
                    layer: TempSourceLayer::Sea,
                    center_unit: oc_unit,
                    radius_km: (p.radius_km * 1.15).clamp(250.0_f64.min(max_r), max_r),
                    mode: TempSourceMode::Static {
                        target_temp_c: (act_t + sst_delta).clamp(-2.0, 34.0),
                    },
                });
                synth_temp_cnt += 1;
            }
        }

        // B. Guided / Enforced smooth compensating land air/surface thermal + vertical updraft/downdraft forcing!
        if enforcement > 0.02 {
            if rem_dt.abs() > 1.8 {
                let target_t = act_t + rem_dt * enforcement;
                let max_r = (r_km * 0.65).max(20.0);
                let eff_r = (p.radius_km * 1.05).clamp(200.0_f64.min(max_r), max_r);
                tuned_forcing.temp_sources.push(ForcedTemperatureSource {
                    name: format!("InvAir_{}_{}", p.override_code, pi),
                    enabled: true,
                    layer: TempSourceLayer::Air,
                    center_unit: p.center_unit,
                    radius_km: eff_r,
                    mode: TempSourceMode::Static {
                        target_temp_c: target_t.clamp(-65.0, 52.0),
                    },
                });
                tuned_forcing.temp_sources.push(ForcedTemperatureSource {
                    name: format!("InvSurf_{}_{}", p.override_code, pi),
                    enabled: true,
                    layer: TempSourceLayer::Surface,
                    center_unit: p.center_unit,
                    radius_km: eff_r,
                    mode: TempSourceMode::Static {
                        target_temp_c: target_t.clamp(-65.0, 52.0),
                    },
                });
                synth_temp_cnt += 2;
            }
            if rem_dp.abs() > 160.0 {
                let dir = if rem_dp > 0.0 {
                    VerticalForcingDir::Updraft
                } else {
                    VerticalForcingDir::Downdraft
                };
                let str_mag = ((rem_dp.abs() / 700.0).clamp(0.4, 3.2) * enforcement).clamp(0.2, 3.2);
                let max_r = (r_km * 0.65).max(20.0);
                tuned_forcing.vertical_zones.push(ForcedVerticalAirZone {
                    name: format!("InvVert_{}_{}", p.override_code, pi),
                    enabled: true,
                    direction: dir,
                    center_unit: p.center_unit,
                    radius_km: (p.radius_km * 1.10).clamp(220.0_f64.min(max_r), max_r),
                    strength: str_mag,
                    swirl_override_rad_s: None,
                });
                synth_vert_cnt += 1;
            }
        }

        // Record smooth per-cell anomaly magnitude (`0 = natural, 1+ = heavy compensating forcing`)
        let t_anom = (rem_dt.abs() / 12.0).clamp(0.0, 2.0) * enforcement.max(0.15);
        let p_anom = (rem_dp.abs() / 900.0).clamp(0.0, 2.0) * enforcement.max(0.15);
        let patch_anom = (t_anom + p_anom * 0.75).clamp(0.0, 2.5);
        for &c in &p.cells {
            anomaly_score[c] = anomaly_score[c].max(patch_anom);
            temp_anomaly_c[c] = rem_dt;
            precip_anomaly_mm[c] = rem_dp;
        }
    }

    // Stage 3: Run the REAL 5-layer coupled GCM with the synthesized boundary levers & forcings!
    // If Stage 4 assimilation will post-process keyframes, keep frames in RAM so assimilation
    // never gets silently skipped when disk-streaming (.tnwxs) is enabled!
    if enforcement >= 0.45 {
        tuned_sim_cfg.stream_to_disk_path = None;
    }
    let mut final_clim = simulate_climate_with_progress(
        world_mesh,
        world_terrain,
        params,
        orbit,
        &tuned_forcing,
        &tuned_sim_cfg,
        None,
        progress,
    );

    // Stage 4: In `EnforcedBiomes` (or high `GuidedAssimilation`), apply a smooth Gaussian-feathered
    // residual assimilation nudge directly onto the output keyframes for any extreme painted targets
    // (e.g., hyper-arid desert right next to a warm tropical ocean) so painted biomes reliably match
    // while feathering smoothly outward into surrounding unpainted cells!
    if enforcement >= 0.45 && !final_clim.keyframes.is_empty() {
        let sn = final_clim.sim_mesh.cell_count();
        let mut cell_dt_nudge = vec![0.0_f32; sn];
        let mut cell_p_mult = vec![1.0_f32; sn];
        let mut cell_p_add_mm_day = vec![0.0_f32; sn];
        let mut pinned_painted = vec![false; sn];
        let mut sim_seen: HashMap<usize, (f32, f32, f32, u32)> = HashMap::new();
        let yr_days_f = params.year_length_earth_days.max(1.0) as f32;
        const EARTH_YEAR_DAYS: f32 = 365.25;

        for p in &patches {
            for &c in &p.cells {
                let sc = if final_clim.mesh_level == world_mesh.level {
                    c
                } else {
                    final_clim.sim_mesh.locate_cell(world_mesh.pos_dvec3(c))
                };
                let cur_t = final_clim.mean_air_temp_c[sc];
                let cur_p = final_clim.annual_precip_mm[sc] * yr_norm;

                let dt_raw = p.env.temp_residual_c(cur_t);
                // Aim slightly inside the envelope interior so rounding stays safely inside target!
                let dt = if dt_raw > 0.0 {
                    (dt_raw + 1.0) * enforcement
                } else if dt_raw < 0.0 {
                    (dt_raw - 1.0) * enforcement
                } else {
                    0.0
                };

                let dp = p.env.precip_residual_mm(cur_p);
                let (p_mult, p_add_day) = if dp > 0.0 {
                    let target_p = p.env.precip_min_mm + 180.0;
                    if cur_p >= 120.0 {
                        let m_raw = (target_p / cur_p).clamp(1.0, 9.0);
                        (1.0 + (m_raw - 1.0) * enforcement, 0.0)
                    } else {
                        let add_yr = (target_p - cur_p).max(0.0) * enforcement;
                        (1.0, add_yr / EARTH_YEAR_DAYS)
                    }
                } else if dp < 0.0 {
                    let target_p = (p.env.precip_max_mm * 0.65).max(12.0);
                    let m_raw = (target_p / cur_p.max(10.0)).clamp(0.02, 1.0);
                    (1.0 + (m_raw - 1.0) * enforcement, 0.0)
                } else {
                    (1.0, 0.0)
                };

                let e = sim_seen.entry(sc).or_insert((0.0, 0.0, 0.0, 0));
                e.0 += dt;
                e.1 += p_mult;
                e.2 += p_add_day;
                e.3 += 1;
            }
        }
        for (sc, (st, sm, sa, cnt)) in sim_seen {
            let inv = 1.0 / cnt as f32;
            cell_dt_nudge[sc] = st * inv;
            cell_p_mult[sc] = sm * inv;
            cell_p_add_mm_day[sc] = sa * inv;
            pinned_painted[sc] = true;
        }
        // Feather outward into 2 unpainted neighbor rings so biome borders blend smoothly
        // WITHOUT diluting the enforced interior of the painted patches!
        for _ in 0..2 {
            let prev_t = cell_dt_nudge.clone();
            let prev_m = cell_p_mult.clone();
            let prev_a = cell_p_add_mm_day.clone();
            for i in 0..sn {
                if pinned_painted[i] {
                    continue;
                }
                let nbrs = final_clim.sim_mesh.cell_neighbors(i);
                if nbrs.is_empty() {
                    continue;
                }
                let inv_n = 1.0 / nbrs.len() as f32;
                let avg_t = nbrs.iter().map(|&nb| prev_t[nb as usize]).sum::<f32>() * inv_n;
                let avg_m = nbrs.iter().map(|&nb| prev_m[nb as usize]).sum::<f32>() * inv_n;
                let avg_a = nbrs.iter().map(|&nb| prev_a[nb as usize]).sum::<f32>() * inv_n;
                cell_dt_nudge[i] = prev_t[i] * 0.45 + avg_t * 0.55;
                cell_p_mult[i] = prev_m[i] * 0.45 + avg_m * 0.55;
                cell_p_add_mm_day[i] = prev_a[i] * 0.45 + avg_a * 0.55;
            }
        }

        let mut updated_kfs = Vec::with_capacity(final_clim.keyframes.len());
        let freeze_c = params
            .liquid_cycle
            .properties
            .freezing_point_c(params.effective_pressure_bar()) as f32;
        for kf_arc in &final_clim.keyframes {
            let mut kf = (**kf_arc).clone();
            for i in 0..sn {
                if cell_dt_nudge[i].abs() > 0.05 {
                    let t_new = (kf.air_temp_c(i) + cell_dt_nudge[i]).clamp(-240.0, 260.0);
                    kf.air_temp_q[i] =
                        (t_new * 100.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                    let sf = ((freeze_c + 1.5 - t_new) / 3.5).clamp(0.0, 1.0);
                    kf.snow_frac_q[i] = (sf * 255.0).round() as u8;
                }
                if (cell_p_mult[i] - 1.0).abs() > 0.015 || cell_p_add_mm_day[i] > 0.01 {
                    let p_new = (kf.precip_mm_day(i) * cell_p_mult[i] + cell_p_add_mm_day[i])
                        .clamp(0.0, 140.0);
                    kf.precip_q[i] = (p_new * 100.0).round().clamp(0.0, u16::MAX as f32) as u16;
                }
            }
            updated_kfs.push(Arc::new(kf));
        }
        final_clim.keyframes = updated_kfs;

        // Refresh annual summary caches (`mean/min/max_air_temp_c`, `annual_precip_mm`, global means)
        let kf_n = final_clim.keyframes.len().max(1) as f32;
        final_clim.mean_air_temp_c.fill(0.0);
        final_clim.min_air_temp_c.fill(f32::INFINITY);
        final_clim.max_air_temp_c.fill(f32::NEG_INFINITY);
        final_clim.annual_precip_mm.fill(0.0);
        for kf in &final_clim.keyframes {
            for i in 0..sn {
                let tc = kf.air_temp_c(i);
                final_clim.mean_air_temp_c[i] += tc / kf_n;
                if tc < final_clim.min_air_temp_c[i] {
                    final_clim.min_air_temp_c[i] = tc;
                }
                if tc > final_clim.max_air_temp_c[i] {
                    final_clim.max_air_temp_c[i] = tc;
                }
                final_clim.annual_precip_mm[i] += (kf.precip_mm_day(i) / kf_n) * yr_days_f;
            }
        }
        let mut t_sum = 0.0_f64;
        let mut p_sum = 0.0_f64;
        for i in 0..sn {
            t_sum += final_clim.mean_air_temp_c[i] as f64;
            p_sum += final_clim.annual_precip_mm[i] as f64;
        }
        let inv_sn = 1.0 / sn.max(1) as f64;
        final_clim.global_mean_temp_c = (t_sum * inv_sn) as f32;
        final_clim.global_mean_precip_mm_yr = (p_sum * inv_sn) as f32;
    }

    // Stage 5: Compute Final Satisfaction Fraction, Naturalness Map & Physical Conflict Diagnostics!
    let mut satisfied_cells = 0usize;
    let mut conflicts = Vec::new();
    for p in &patches {
        let (fin_t, fin_p) = evaluate_patch_climate(world_mesh, &final_clim, &p.cells, yr_norm);
        let dt_rem = p.env.temp_residual_c(fin_t);
        let dp_rem = p.env.precip_residual_mm(fin_p);
        let mut ok_in_patch = 0usize;
        for &c in &p.cells {
            let sc = if final_clim.mesh_level == world_mesh.level {
                c
            } else {
                final_clim.sim_mesh.locate_cell(world_mesh.pos_dvec3(c))
            };
            let ct = final_clim.mean_air_temp_c[sc];
            let cp = final_clim.annual_precip_mm[sc] * yr_norm;
            if p.env.is_satisfied(ct, cp) {
                ok_in_patch += 1;
            }
            // If naturally already satisfied with minimal baseline error, anomaly score drops to ~0!
            let base_sc = if baseline.mesh_level == world_mesh.level {
                c
            } else {
                baseline.sim_mesh.locate_cell(world_mesh.pos_dvec3(c))
            };
            if p.env.is_satisfied(
                baseline.mean_air_temp_c[base_sc],
                baseline.annual_precip_mm[base_sc] * yr_norm,
            ) {
                anomaly_score[c] = 0.0;
                temp_anomaly_c[c] = 0.0;
                precip_anomaly_mm[c] = 0.0;
            }
        }
        satisfied_cells += ok_in_patch;

        if dt_rem.abs() > 2.5 || dp_rem.abs() > 160.0 {
            let (lat, lon) = lat_lon_from_unit(p.center_unit);
            let mut reasons = Vec::new();
            if dt_rem > 2.5 {
                reasons.push(format!("{dt_rem:.1}°C too cold (got {fin_t:+.1}°C)"));
            } else if dt_rem < -2.5 {
                reasons.push(format!("{:.1}°C too hot (got {fin_t:+.1}°C)", -dt_rem));
            }
            if dp_rem > 160.0 {
                reasons.push(format!("{dp_rem:.0} mm/yr too dry (got {fin_p:.0} mm/yr)"));
            } else if dp_rem < -160.0 {
                reasons.push(format!("{:.0} mm/yr too wet (got {fin_p:.0} mm/yr)", -dp_rem));
            }
            let advice = match mode {
                BackwardBiomeMode::StrictPhysics => {
                    "Switch to Guided Assimilation or Enforced Biomes, or adjust terrain/latitude."
                }
                _ => "Increase enforcement or add a nearby warm/cold current or mountain rain shadow.",
            };
            conflicts.push(BiomeConflictDiagnostic {
                biome_name: p.name.clone(),
                lat_deg: lat.to_degrees() as f32,
                lon_deg: lon.to_degrees() as f32,
                cell_count: p.cells.len(),
                actual_temp_c: fin_t,
                target_temp_range: (p.env.temp_min_c, p.env.temp_max_c),
                actual_precip_mm: fin_p,
                target_precip_range: (p.env.precip_min_mm, p.env.precip_max_mm),
                message: format!(
                    "Painted {} at ({:+.0}°, {:+.0}°): {}. {}",
                    p.name,
                    lat.to_degrees(),
                    lon.to_degrees(),
                    reasons.join(" & "),
                    advice
                ),
            });
        }
    }

    let report = InverseClimateReport {
        mode,
        painted_cell_count: total_painted,
        painted_patch_count: patches.len(),
        satisfaction_fraction: satisfied_cells as f32 / total_painted.max(1) as f32,
        recommended_temp_offset_c: tuned_sim_cfg.global_temp_offset_c,
        recommended_greenhouse_boost: tuned_sim_cfg.greenhouse_boost,
        recommended_moisture_scale: tuned_sim_cfg.moisture_scale,
        synthesized_temp_sources: synth_temp_cnt,
        synthesized_vertical_zones: synth_vert_cnt,
        anomaly_score,
        temp_anomaly_c,
        precip_anomaly_mm,
        conflicts,
    };

    (final_clim, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ClimateResolutionStrategy;
    use crate::BiomeKind;

    #[test]
    fn backward_biome_solver_converges_painted_desert_and_reports_natural_vs_forced_anomalies() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);

        // Equatorial continent with two painted biome zones:
        // 1) Painted Hot Desert (code 7 = HotDesert + 1)
        // 2) Painted Tropical Rainforest (code 4 = TropicalRainforest + 1)
        let mut desert_cells = Vec::new();
        let mut forest_cells = Vec::new();
        for i in 0..mesh.cell_count() {
            let (lat, lon) = lat_lon_from_unit(mesh.pos_dvec3(i));
            let lat_d = lat.to_degrees();
            let lon_d = lon.to_degrees();
            if lat_d.abs() < 26.0 && lon_d.abs() < 45.0 {
                terrain.land_mask[i] = true;
                terrain.elevation_m[i] = 350.0;
                if lat_d > 10.0 && lon_d < -5.0 {
                    terrain.biome_override[i] = BiomeKind::HotDesert as u16 + 1;
                    desert_cells.push(i);
                } else if lat_d.abs() < 10.0 && lon_d > 8.0 {
                    terrain.biome_override[i] = BiomeKind::TropicalRainforest as u16 + 1;
                    forest_cells.push(i);
                }
            }
        }
        assert!(!desert_cells.is_empty() && !forest_cells.is_empty());

        let sim_cfg = ClimateSimConfig {
            keyframe_count: 6,
            sim_level: 3,
            strategy: ClimateResolutionStrategy::FullNativeGcm,
            spinup_years: 1,
            ..Default::default()
        };
        let forcing = ClimateForcingConfig {
            backward_mode: BackwardBiomeMode::EnforcedBiomes,
            ..Default::default()
        };

        let (clim, rep) = solve_backward_biome_climate(
            &mesh,
            &terrain,
            &params,
            &orbit,
            &forcing,
            &sim_cfg,
            None,
            None,
        );

        let yr_norm = (365.25 / params.year_length_earth_days.max(1.0)) as f32;
        let (_, p_des) = evaluate_patch_climate(&mesh, &clim, &desert_cells, yr_norm);
        let (t_for, p_for) = evaluate_patch_climate(&mesh, &clim, &forest_cells, yr_norm);
        assert!(
            p_for > p_des * 2.5,
            "Enforced rainforest ({p_for:.0} mm/yr) must be much wetter than enforced desert ({p_des:.0} mm/yr)"
        );
        assert!(t_for > 18.0, "Tropical rainforest should stay warm, got {t_for:.1}°C");
        assert!(
            rep.satisfaction_fraction >= 0.55,
            "Expected high biome satisfaction in EnforcedBiomes mode, got {:.0}%",
            rep.satisfaction_fraction * 100.0
        );
        // Unpainted cells must have strictly 0.0 anomaly
        let unpainted_max = terrain
            .biome_override
            .iter()
            .enumerate()
            .filter(|&(_, &ov)| ov == 0)
            .map(|(i, _)| rep.anomaly_score[i])
            .fold(0.0_f32, f32::max);
        assert_eq!(unpainted_max, 0.0);
    }
}
