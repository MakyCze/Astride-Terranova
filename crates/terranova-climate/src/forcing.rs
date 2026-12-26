//! Evaluation of Forced Vertical Air Zones (Updrafts & Downdrafts + optional swirl override)
//! and Static / Dynamic Smooth-Random Forced Temperature Sources (looped or multi-year).

use std::f64::consts::TAU;

use glam::DVec3;
use terranova_core::{GeodesicMesh, PlanetParams};

use crate::{
    ClimateForcingConfig, ForcedTemperatureSource, OceanForcingCoupling, TempSourceLayer,
    TempSourceMode, VerticalForcingDir, WindForcingLayer, WindForcingMode,
};

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    x
}

#[inline]
fn hash_f64_1d(i: i64, seed: u64) -> f64 {
    let h = hash_u64((i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ seed);
    (h >> 11) as f64 / ((1u64 << 53) as f64)
}

#[inline]
fn hash_f64_2d(ix: i64, iy: i64, seed: u64) -> f64 {
    let k = (ix as u64)
        .wrapping_mul(0x9e3779b97f4a7c15)
        .wrapping_add((iy as u64).wrapping_mul(0xbf58476d1ce4e5b9))
        ^ seed;
    (hash_u64(k) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[inline]
fn smoothstep(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

fn value_noise_1d(x: f64, seed: u64) -> f64 {
    let i0 = x.floor() as i64;
    let f = smoothstep(x - x.floor());
    let a = hash_f64_1d(i0, seed);
    let b = hash_f64_1d(i0 + 1, seed);
    a + (b - a) * f
}

fn value_noise_2d(x: f64, y: f64, seed: u64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = smoothstep(x - x.floor());
    let fy = smoothstep(y - y.floor());
    let a = hash_f64_2d(ix, iy, seed);
    let b = hash_f64_2d(ix + 1, iy, seed);
    let c = hash_f64_2d(ix, iy + 1, seed);
    let d = hash_f64_2d(ix + 1, iy + 1, seed);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    top + (bot - top) * fy
}

/// Evaluates a `ForcedTemperatureSource` target temperature (°C) at `(year_frac, multi_year_offset)`.
///
/// - `Static`: returns `target_temp_c`.
/// - `DynamicSmoothRandom`: smoothly varies inside `[min_temp_c, max_temp_c]` at characteristic
///   `timescale_days`. When `loop_with_year` is true, samples on a closed circle in 2D noise space
///   so `year_frac = 0.0` and `year_frac = 1.0` match identically for seamless annual GIFs!
pub fn evaluate_temp_source_c(
    src: &ForcedTemperatureSource,
    year_frac: f64,
    year_len_days: f64,
    multi_year_offset: f64,
) -> f32 {
    match src.mode {
        TempSourceMode::Static { target_temp_c } => target_temp_c,
        TempSourceMode::DynamicSmoothRandom {
            min_temp_c,
            max_temp_c,
            timescale_days,
            seed,
            loop_with_year,
        } => {
            let lo = min_temp_c.min(max_temp_c);
            let hi = min_temp_c.max(max_temp_c);
            let ts = (timescale_days as f64).max(1.0);
            let cycles = (year_len_days.max(1.0) / ts).clamp(0.5, 48.0);

            let n = if loop_with_year {
                let ang = year_frac.rem_euclid(1.0) * TAU;
                let r = (cycles / TAU).max(0.35);
                // 3 smooth octaves on nested circles -> seamless periodic C1 curve!
                let n0 = value_noise_2d(r * ang.cos() + 17.3, r * ang.sin() - 9.1, seed);
                let n1 = value_noise_2d(
                    2.0 * r * ang.cos() - 31.7,
                    2.0 * r * ang.sin() + 13.4,
                    seed.wrapping_add(101),
                );
                let n2 = value_noise_2d(
                    4.0 * r * ang.cos() + 5.2,
                    4.0 * r * ang.sin() + 42.9,
                    seed.wrapping_add(211),
                );
                (0.60 * n0 + 0.28 * n1 + 0.12 * n2).clamp(0.0, 1.0)
            } else {
                let t = (multi_year_offset + year_frac) * cycles;
                let n0 = value_noise_1d(t + 11.7, seed);
                let n1 = value_noise_1d(t * 2.13 - 23.1, seed.wrapping_add(101));
                let n2 = value_noise_1d(t * 4.27 + 7.9, seed.wrapping_add(211));
                (0.60 * n0 + 0.28 * n1 + 0.12 * n2).clamp(0.0, 1.0)
            };

            // Slight S-curve contrast expansion so smooth random excursions explore full [lo, hi]
            let stretched = ((n - 0.5) * 1.45 + 0.5).clamp(0.0, 1.0);
            let s = smoothstep(stretched) as f32;
            lo + (hi - lo) * s
        }
    }
}

/// Samples a sparkline curve `(year_frac, temp_c)` across 1 planetary year for UI previewing.
pub fn sample_temp_source_curve(
    src: &ForcedTemperatureSource,
    year_len_days: f64,
    multi_year_offset: f64,
    samples: usize,
) -> Vec<(f32, f32)> {
    let n = samples.max(4);
    (0..n)
        .map(|i| {
            let yf = i as f64 / (n - 1) as f64;
            let t = evaluate_temp_source_c(src, yf, year_len_days, multi_year_offset);
            (yf as f32, t)
        })
        .collect()
}

/// Precomputed per-cell forced vertical velocity, forced pressure anomaly, and forced swirl torque
/// from all enabled `ForcedVerticalAirZone`s.
pub struct VerticalForcingField {
    /// Net forced vertical velocity (`+` updraft, `-` downdraft).
    pub w_forced: Vec<f32>,
    /// Forced surface pressure perturbation in hPa (`-` low under updraft, `+` high under downdraft).
    pub pressure_delta_hpa: Vec<f32>,
    /// Optional forced tangential swirl acceleration `[east, north]` in m/s² (zero when natural Coriolis).
    pub swirl_accel: Vec<[f32; 2]>,
}

pub fn precompute_vertical_forcing(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &ClimateForcingConfig,
    east_basis: &[DVec3],
    north_basis: &[DVec3],
) -> VerticalForcingField {
    let n = mesh.cell_count();
    let mut w_forced = vec![0.0_f32; n];
    let mut pressure_delta_hpa = vec![0.0_f32; n];
    let mut swirl_accel = vec![[0.0_f32; 2]; n];

    let r_km = params.radius_km().max(1.0);

    for zone in &cfg.vertical_zones {
        if !zone.enabled || zone.strength.abs() < 1e-4 {
            continue;
        }
        let center = zone.center_unit.normalize();
        let rad_rad = (zone.radius_km / r_km).clamp(mesh.mean_arc_rad * 1.1, 1.4);
        let sign = match zone.direction {
            VerticalForcingDir::Updraft => 1.0_f32,
            VerticalForcingDir::Downdraft => -1.0_f32,
        };
        let strength = zone.strength.clamp(0.05, 5.0);

        // Include compensating outer subsidence/uplift ring out to 2.1 * radius
        let affected = mesh.cells_within_arc(center, (rad_rad * 2.1).min(1.8));
        for (idx, arc) in affected {
            let r_norm = (arc / rad_rad) as f32;
            if r_norm <= 1.0 {
                // Smooth core bell (1 at center -> 0 at edge)
                let bell = 0.5 * (1.0 + (r_norm * std::f32::consts::PI).cos());
                w_forced[idx] += sign * strength * bell;
                // Updraft creates strong surface low (-18 hPa * strength); Downdraft creates surface high (+18 hPa)
                pressure_delta_hpa[idx] += -sign * 18.0 * strength * bell;

                // Optional explicit swirl/vortex override (if None, natural Coriolis deflects inward/outward flow!)
                if let Some(omega_swirl) = zone.swirl_override_rad_s {
                    if omega_swirl.abs() > 1e-9 && arc > 1e-6 {
                        let p = mesh.pos_dvec3(idx);
                        // CCW tangential vector around `center` looking down from space: p × center
                        let tang = p.cross(center);
                        let tlen = tang.length();
                        if tlen > 1e-9 {
                            let tang_dir = tang / tlen;
                            // Ring profile peaking near r_norm = 0.55 (eye-wall vortex structure!)
                            let ring_w = (r_norm * std::f32::consts::PI).sin().max(0.0);
                            // Convert rad/s + radius to realistic tangential forcing acceleration
                            let mag = (omega_swirl * 1.0e4).clamp(-0.012, 0.012) * ring_w * strength;
                            swirl_accel[idx][0] += (tang_dir.dot(east_basis[idx]) as f32) * mag;
                            swirl_accel[idx][1] += (tang_dir.dot(north_basis[idx]) as f32) * mag;
                        }
                    }
                }
            } else if r_norm <= 2.1 {
                // Weak compensating outer ring (mass conservation: air pushed up must descend downwind!)
                let u = (r_norm - 1.0) / 1.1;
                let ring = (u * std::f32::consts::PI).sin().max(0.0);
                w_forced[idx] += -sign * 0.22 * strength * ring;
                pressure_delta_hpa[idx] += sign * 3.5 * strength * ring;
            }
        }
    }

    VerticalForcingField {
        w_forced,
        pressure_delta_hpa,
        swirl_accel,
    }
}

/// Precomputed per-cell forced jet-stream & swirl-vortex momentum fields for both CPU and GPU.
///
/// Layout per band (`lower`, `upper`, `ocean`):
/// - When `relax_s_inv == 0.0`: `vel_or_acc` is an **Additive Push** acceleration `[east, north]` (m/s²).
/// - When `relax_s_inv > 0.0`: `vel_or_acc` is a **Hard Override** target velocity `[east, north]` (m/s)
///   enforced via semi-implicit relaxation at rate `relax_s_inv` (1/s) while suppressing Coriolis.
pub struct WindForcingField {
    pub lower_vel_or_acc: Vec<[f32; 2]>,
    pub lower_relax_s_inv: Vec<f32>,
    pub upper_vel_or_acc: Vec<[f32; 2]>,
    pub upper_relax_s_inv: Vec<f32>,
    pub ocean_vel_or_acc: Vec<[f32; 2]>,
    pub ocean_relax_s_inv: Vec<f32>,
    /// Multiplier (`0.0..1.0`) applied to atmospheric wind stress in `step_ocean_shallow_water`.
    /// Equals `1.0` in Coupled mode and drops toward `0.0` under Decoupled forced air or ocean zones.
    pub ocean_wind_scale: Vec<f32>,
    /// Multiplier (`0.0..1.0`) applied to surface Ekman wind drift in `compose_surface_ocean_vel`.
    pub ocean_ekman_scale: Vec<f32>,
    /// Extra core vertical velocity from `ForcedSwirlVortex::vertical_core`.
    pub extra_w_forced: Vec<f32>,
    /// Extra core surface pressure perturbation (hPa) from `ForcedSwirlVortex::vertical_core`.
    pub extra_pressure_delta_hpa: Vec<f32>,
    pub has_any: bool,
}

/// Simplifies a raw freehand spherical drag trace into smooth, evenly spaced waypoints on $S^2$.
pub fn simplify_spherical_polyline(raw: &[DVec3], min_arc_rad: f64, max_pts: usize) -> Vec<DVec3> {
    if raw.len() <= 2 {
        return raw.iter().map(|v| v.normalize()).collect();
    }
    let min_arc = min_arc_rad.max(0.005);
    let mut kept: Vec<DVec3> = Vec::with_capacity(raw.len().min(max_pts));
    kept.push(raw[0].normalize());
    for &p in &raw[1..raw.len() - 1] {
        let pn = p.normalize();
        let prev = *kept.last().unwrap();
        let arc = prev.dot(pn).clamp(-1.0, 1.0).acos();
        if arc >= min_arc {
            kept.push(pn);
        }
    }
    let last = raw[raw.len() - 1].normalize();
    if kept.last().unwrap().dot(last).clamp(-1.0, 1.0).acos() > min_arc * 0.35 || kept.len() < 2 {
        kept.push(last);
    }
    // Downsample evenly if still above max_pts
    let cap = max_pts.max(2);
    if kept.len() > cap {
        let mut out = Vec::with_capacity(cap);
        for i in 0..cap {
            let idx = (i * (kept.len() - 1)) / (cap - 1);
            out.push(kept[idx]);
        }
        return out;
    }
    kept
}

/// Precomputes all enabled `ForcedJetStream` corridors and `ForcedSwirlVortex` structures onto
/// every cell of the geodesic mesh for identical CPU and GPU execution.
pub fn precompute_wind_forcing(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &ClimateForcingConfig,
    east_basis: &[DVec3],
    north_basis: &[DVec3],
) -> WindForcingField {
    let n = mesh.cell_count();
    let mut lo_add = vec![[0.0_f32; 2]; n];
    let mut lo_ov_v = vec![[0.0_f32; 2]; n];
    let mut lo_ov_w = vec![0.0_f32; n];

    let mut hi_add = vec![[0.0_f32; 2]; n];
    let mut hi_ov_v = vec![[0.0_f32; 2]; n];
    let mut hi_ov_w = vec![0.0_f32; n];

    let mut oc_add = vec![[0.0_f32; 2]; n];
    let mut oc_ov_v = vec![[0.0_f32; 2]; n];
    let mut oc_ov_w = vec![0.0_f32; n];

    let mut ocean_wind_scale = vec![1.0_f32; n];
    let mut ocean_ekman_scale = vec![1.0_f32; n];
    let mut extra_w_forced = vec![0.0_f32; n];
    let mut extra_pressure_delta_hpa = vec![0.0_f32; n];

    let r_km = params.radius_km().max(1.0);
    let mut has_any = false;

    let mut apply_sample = |idx: usize,
                            dir_en: [f32; 2],
                            speed_ms: f32,
                            w: f32,
                            layer: WindForcingLayer,
                            mode: WindForcingMode,
                            coupling: OceanForcingCoupling| {
        if w <= 1e-4 {
            return;
        }
        let apply_air_lo = matches!(layer, WindForcingLayer::SurfaceLower | WindForcingLayer::FullColumn);
        let apply_air_hi = matches!(layer, WindForcingLayer::UpperJet | WindForcingLayer::FullColumn);
        let apply_oc = matches!(layer, WindForcingLayer::OceanCurrent);

        if apply_air_lo {
            match mode {
                WindForcingMode::AdditivePush => {
                    let a = (speed_ms / 3200.0) * w;
                    lo_add[idx][0] += dir_en[0] * a;
                    lo_add[idx][1] += dir_en[1] * a;
                }
                WindForcingMode::HardOverride => {
                    lo_ov_v[idx][0] += dir_en[0] * speed_ms * w;
                    lo_ov_v[idx][1] += dir_en[1] * speed_ms * w;
                    lo_ov_w[idx] += w;
                }
            }
            if coupling == OceanForcingCoupling::Decoupled {
                ocean_wind_scale[idx] = ocean_wind_scale[idx].min((1.0 - w).clamp(0.0, 1.0));
                ocean_ekman_scale[idx] = ocean_ekman_scale[idx].min((1.0 - w).clamp(0.0, 1.0));
            }
        }
        if apply_air_hi {
            match mode {
                WindForcingMode::AdditivePush => {
                    let a = (speed_ms / 4200.0) * w;
                    hi_add[idx][0] += dir_en[0] * a;
                    hi_add[idx][1] += dir_en[1] * a;
                }
                WindForcingMode::HardOverride => {
                    hi_ov_v[idx][0] += dir_en[0] * speed_ms * w;
                    hi_ov_v[idx][1] += dir_en[1] * speed_ms * w;
                    hi_ov_w[idx] += w;
                }
            }
        }
        if apply_oc {
            let oc_spd = speed_ms.clamp(-2.2, 2.2);
            match mode {
                WindForcingMode::AdditivePush => {
                    let a = (oc_spd / 22_000.0) * w;
                    oc_add[idx][0] += dir_en[0] * a;
                    oc_add[idx][1] += dir_en[1] * a;
                }
                WindForcingMode::HardOverride => {
                    oc_ov_v[idx][0] += dir_en[0] * oc_spd * w;
                    oc_ov_v[idx][1] += dir_en[1] * oc_spd * w;
                    oc_ov_w[idx] += w;
                }
            }
            if coupling == OceanForcingCoupling::Decoupled {
                ocean_wind_scale[idx] = ocean_wind_scale[idx].min((1.0 - w).clamp(0.0, 1.0));
                ocean_ekman_scale[idx] = ocean_ekman_scale[idx].min((1.0 - w).clamp(0.0, 1.0));
            }
        }
    };

    // 1. Forced Jet Streams (geodesic spline corridors)
    for jet in &cfg.jet_streams {
        if !jet.enabled || jet.waypoints.len() < 2 || jet.speed_ms.abs() < 0.01 {
            continue;
        }
        has_any = true;
        let half_w_rad = (jet.width_km / r_km).clamp(mesh.mean_arc_rad * 0.9, 1.2);
        let cutoff_rad = (half_w_rad * 2.8).min(1.6);
        let seg_count = if jet.closed_loop && jet.waypoints.len() >= 3 {
            jet.waypoints.len()
        } else {
            jet.waypoints.len() - 1
        };
        let pts: Vec<DVec3> = jet.waypoints.iter().map(|v| v.normalize()).collect();

        for i in 0..n {
            let p = mesh.pos_dvec3(i);
            let mut best_arc = f64::INFINITY;
            let mut best_tang = DVec3::ZERO;

            for s in 0..seg_count {
                let a = pts[s];
                let b = pts[(s + 1) % pts.len()];
                let ab = b - a;
                let ab_sq = ab.length_squared();
                if ab_sq < 1e-12 {
                    continue;
                }
                let t = ((p - a).dot(ab) / ab_sq).clamp(0.0, 1.0);
                let q = (a + ab * t).normalize();
                let arc = p.dot(q).clamp(-1.0, 1.0).acos();
                if arc < best_arc {
                    let plane_n = a.cross(b);
                    if plane_n.length_squared() > 1e-12 {
                        let tang = plane_n.cross(p);
                        if tang.length_squared() > 1e-12 {
                            best_arc = arc;
                            best_tang = tang.normalize();
                        }
                    }
                }
            }

            if best_arc <= cutoff_rad {
                let r_norm = (best_arc / half_w_rad) as f32;
                let w = (-0.5 * r_norm * r_norm).exp();
                let dir_en = [
                    best_tang.dot(east_basis[i]) as f32,
                    best_tang.dot(north_basis[i]) as f32,
                ];
                apply_sample(
                    i,
                    dir_en,
                    jet.speed_ms,
                    w,
                    jet.layer,
                    jet.mode,
                    jet.ocean_coupling,
                );
            }
        }
    }

    // 2. Standalone Forced Swirls / Vortices (Rankine/Holland eye + eyewall ring!)
    for sw in &cfg.swirl_vortices {
        if !sw.enabled || (sw.peak_speed_ms.abs() < 0.01 && sw.vertical_core.abs() < 0.01) {
            continue;
        }
        has_any = true;
        let center = sw.center_unit.normalize();
        let rad_rad = (sw.radius_km / r_km).clamp(mesh.mean_arc_rad * 1.1, 1.45);
        let r_eye = (rad_rad * (sw.eyewall_ratio.clamp(0.12, 0.75) as f64)).max(mesh.mean_arc_rad * 0.45);
        let outer_rad = (rad_rad * 1.45).min(1.8);
        let sign = if sw.peak_speed_ms >= 0.0 { 1.0_f64 } else { -1.0_f64 };
        let spd_abs = sw.peak_speed_ms.abs();
        let spiral_rad = (sw.spiral_angle_deg.clamp(-55.0, 55.0) as f64).to_radians();
        let cs = spiral_rad.cos();
        let ss = spiral_rad.sin();

        for (idx, arc) in mesh.cells_within_arc(center, outer_rad) {
            let p = mesh.pos_dvec3(idx);
            let env = if arc < r_eye {
                (arc / r_eye).powf(1.35) as f32
            } else {
                let u = ((arc - r_eye) / (outer_rad - r_eye).max(1e-6)).clamp(0.0, 1.0);
                (0.5 * (1.0 + (u * std::f64::consts::PI).cos())) as f32
            };

            if env > 1e-4 && arc > 1e-6 && spd_abs > 0.01 {
                // In Astride's sphere convention (`east = p × Y`), `p × center` points true CCW on 2D map!
                let tang_ccw = p.cross(center);
                let tlen = tang_ccw.length();
                if tlen > 1e-9 {
                    let t_dir = (tang_ccw / tlen) * sign;
                    let rad_in = center - p * center.dot(p);
                    let rlen = rad_in.length();
                    let dir_3d = if rlen > 1e-9 {
                        (t_dir * cs + (rad_in / rlen) * ss).normalize()
                    } else {
                        t_dir
                    };
                    let dir_en = [
                        dir_3d.dot(east_basis[idx]) as f32,
                        dir_3d.dot(north_basis[idx]) as f32,
                    ];
                    apply_sample(
                        idx,
                        dir_en,
                        spd_abs,
                        env,
                        sw.layer,
                        sw.mode,
                        sw.ocean_coupling,
                    );
                }
            }

            // Optional core vertical updraft/downdraft for storm-building eternal hurricanes!
            if sw.vertical_core.abs() > 0.01 && arc <= rad_rad {
                let r_norm = (arc / rad_rad) as f32;
                let bell = 0.5 * (1.0 + (r_norm * std::f32::consts::PI).cos());
                extra_w_forced[idx] += sw.vertical_core * bell;
                extra_pressure_delta_hpa[idx] += -sw.vertical_core * 16.0 * bell;
            }
        }
    }

    let mut lower_vel_or_acc = vec![[0.0_f32; 2]; n];
    let mut lower_relax_s_inv = vec![0.0_f32; n];
    let mut upper_vel_or_acc = vec![[0.0_f32; 2]; n];
    let mut upper_relax_s_inv = vec![0.0_f32; n];
    let mut ocean_vel_or_acc = vec![[0.0_f32; 2]; n];
    let mut ocean_relax_s_inv = vec![0.0_f32; n];

    for i in 0..n {
        if lo_ov_w[i] > 1e-4 {
            // Preserve spatial taper `w` (calm vortex eye & Gaussian jet edges) by normalizing
            // only when multiple override zones overlap (`lo_ov_w > 1.0`), and include any
            // overlapping AdditivePush contribution scaled by relaxation timescale!
            let inv = 1.0 / lo_ov_w[i].max(1.0);
            lower_vel_or_acc[i] = [
                (lo_ov_v[i][0] * inv + lo_add[i][0] * 1200.0).clamp(-85.0, 85.0),
                (lo_ov_v[i][1] * inv + lo_add[i][1] * 1200.0).clamp(-85.0, 85.0),
            ];
            lower_relax_s_inv[i] = (lo_ov_w[i].min(1.0)) / 1200.0;
        } else {
            lower_vel_or_acc[i] = [
                lo_add[i][0].clamp(-0.032, 0.032),
                lo_add[i][1].clamp(-0.032, 0.032),
            ];
        }

        if hi_ov_w[i] > 1e-4 {
            let inv = 1.0 / hi_ov_w[i].max(1.0);
            upper_vel_or_acc[i] = [
                (hi_ov_v[i][0] * inv + hi_add[i][0] * 1500.0).clamp(-92.0, 92.0),
                (hi_ov_v[i][1] * inv + hi_add[i][1] * 1500.0).clamp(-92.0, 92.0),
            ];
            upper_relax_s_inv[i] = (hi_ov_w[i].min(1.0)) / 1500.0;
        } else {
            upper_vel_or_acc[i] = [
                hi_add[i][0].clamp(-0.032, 0.032),
                hi_add[i][1].clamp(-0.032, 0.032),
            ];
        }

        if oc_ov_w[i] > 1e-4 {
            let inv = 1.0 / oc_ov_w[i].max(1.0);
            ocean_vel_or_acc[i] = [
                (oc_ov_v[i][0] * inv + oc_add[i][0] * 18_000.0).clamp(-2.2, 2.2),
                (oc_ov_v[i][1] * inv + oc_add[i][1] * 18_000.0).clamp(-2.2, 2.2),
            ];
            ocean_relax_s_inv[i] = (oc_ov_w[i].min(1.0)) / 18_000.0;
        } else {
            ocean_vel_or_acc[i] = [
                oc_add[i][0].clamp(-2.5e-4, 2.5e-4),
                oc_add[i][1].clamp(-2.5e-4, 2.5e-4),
            ];
        }
    }

    WindForcingField {
        lower_vel_or_acc,
        lower_relax_s_inv,
        upper_vel_or_acc,
        upper_relax_s_inv,
        ocean_vel_or_acc,
        ocean_relax_s_inv,
        ocean_wind_scale,
        ocean_ekman_scale,
        extra_w_forced,
        extra_pressure_delta_hpa,
        has_any,
    }
}

/// Evaluates per-cell forced temperature relaxation `(weight, target_temp_c)` for a given layer
/// (`Surface`, `Air`, or `Sea`) at seasonal phase `year_frac`.
pub fn evaluate_layer_temp_forcing(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    cfg: &ClimateForcingConfig,
    layer: TempSourceLayer,
    year_frac: f64,
    multi_year_offset: f64,
) -> (Vec<f32>, Vec<f32>) {
    let n = mesh.cell_count();
    let mut weight_sum = vec![0.0_f32; n];
    let mut temp_weighted = vec![0.0_f32; n];

    let r_km = params.radius_km().max(1.0);
    let yr_days = params.year_length_earth_days;

    for src in &cfg.temp_sources {
        if !src.enabled || src.layer != layer {
            continue;
        }
        let target_c = evaluate_temp_source_c(src, year_frac, yr_days, multi_year_offset);
        let center = src.center_unit.normalize();
        let rad_rad = (src.radius_km / r_km).clamp(mesh.mean_arc_rad * 1.0, 1.5);
        for (idx, arc) in mesh.cells_within_arc(center, rad_rad) {
            let r_norm = (arc / rad_rad).clamp(0.0, 1.0) as f32;
            let w = 0.5 * (1.0 + (r_norm * std::f32::consts::PI).cos());
            if w > 1e-4 {
                weight_sum[idx] += w;
                temp_weighted[idx] += w * target_c;
            }
        }
    }

    let mut target_out = vec![0.0_f32; n];
    for i in 0..n {
        if weight_sum[i] > 1e-4 {
            target_out[i] = temp_weighted[i] / weight_sum[i];
            weight_sum[i] = weight_sum[i].clamp(0.0, 0.92);
        }
    }

    (weight_sum, target_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ForcedTemperatureSource;

    #[test]
    fn dynamic_temp_source_loops_seamlessly_when_enabled_and_drifts_multiyear_when_disabled() {
        let looped = ForcedTemperatureSource {
            name: "Loop".to_owned(),
            enabled: true,
            layer: TempSourceLayer::Sea,
            center_unit: DVec3::X,
            radius_km: 1000.0,
            mode: TempSourceMode::DynamicSmoothRandom {
                min_temp_c: 10.0,
                max_temp_c: 40.0,
                timescale_days: 60.0,
                seed: 123,
                loop_with_year: true,
            },
        };
        let t0 = evaluate_temp_source_c(&looped, 0.0, 365.0, 0.0);
        let t1 = evaluate_temp_source_c(&looped, 1.0, 365.0, 0.0);
        assert!((t0 - t1).abs() < 1e-4, "expected seamless annual loop: t0={t0}, t1={t1}");
        for k in 0..24 {
            let v = evaluate_temp_source_c(&looped, k as f64 / 24.0, 365.0, 0.0);
            assert!((10.0..=40.0).contains(&v), "out of bounds: {v}");
        }

        let free = ForcedTemperatureSource {
            mode: TempSourceMode::DynamicSmoothRandom {
                min_temp_c: 10.0,
                max_temp_c: 40.0,
                timescale_days: 60.0,
                seed: 123,
                loop_with_year: false,
            },
            ..looped
        };
        let yr0 = evaluate_temp_source_c(&free, 0.25, 365.0, 0.0);
        let yr1 = evaluate_temp_source_c(&free, 0.25, 365.0, 1.0);
        assert!(
            (yr0 - yr1).abs() > 0.01,
            "expected multi-year variability when loop_with_year=false"
        );
    }

    #[test]
    fn forced_jet_stream_and_swirl_support_coupled_and_decoupled_modes() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let ops = crate::ocean::SphericalOps::build(&mesh, &params);
        let cfg = ClimateForcingConfig {
            jet_streams: vec![crate::ForcedJetStream {
                name: "Test Jet".to_owned(),
                enabled: true,
                waypoints: vec![
                    terranova_core::unit_from_lat_lon(0.0, -0.5),
                    terranova_core::unit_from_lat_lon(0.0, 0.5),
                ],
                closed_loop: false,
                width_km: 1200.0,
                speed_ms: 50.0,
                layer: WindForcingLayer::SurfaceLower,
                mode: WindForcingMode::HardOverride,
                ocean_coupling: OceanForcingCoupling::Decoupled,
            }],
            swirl_vortices: vec![crate::ForcedSwirlVortex {
                name: "Ocean Maelstrom".to_owned(),
                enabled: true,
                center_unit: terranova_core::unit_from_lat_lon(0.5, 1.8),
                radius_km: 1500.0,
                eyewall_ratio: 0.35,
                peak_speed_ms: 1.5,
                spiral_angle_deg: 15.0,
                vertical_core: 0.0,
                layer: WindForcingLayer::OceanCurrent,
                mode: WindForcingMode::HardOverride,
                ocean_coupling: OceanForcingCoupling::Decoupled,
            }],
            ..Default::default()
        };
        let wf = precompute_wind_forcing(&mesh, &params, &cfg, &ops.east, &ops.north);
        assert!(wf.has_any);
        let c_jet = mesh.locate_cell(terranova_core::unit_from_lat_lon(0.0, 0.0));
        assert!(wf.lower_relax_s_inv[c_jet] > 1e-4, "expected HardOverride relaxation in jet core");
        assert!(wf.lower_vel_or_acc[c_jet][0] > 35.0, "expected eastward jet velocity");
        assert!(wf.ocean_wind_scale[c_jet] < 0.25, "expected Decoupled jet to mask ocean wind stress");

        let c_eye = mesh.locate_cell(terranova_core::unit_from_lat_lon(0.5, 1.8));
        let c_wall = mesh.locate_cell(terranova_core::unit_from_lat_lon(0.58, 1.8));
        assert!(wf.ocean_relax_s_inv[c_wall] > 1e-6, "expected ocean vortex eyewall override");
        assert!(wf.ocean_ekman_scale[c_wall] < 0.5, "expected decoupled ocean Ekman suppression");
        assert!(
            wf.ocean_vel_or_acc[c_wall][0].hypot(wf.ocean_vel_or_acc[c_wall][1])
                >= wf.ocean_vel_or_acc[c_eye][0].hypot(wf.ocean_vel_or_acc[c_eye][1]) * 0.5
        );

        let raw: Vec<DVec3> = (0..40)
            .map(|k| terranova_core::unit_from_lat_lon(0.0, -1.0 + (k as f64) * 0.05))
            .collect();
        let simp = simplify_spherical_polyline(&raw, 0.15, 16);
        assert!(simp.len() >= 2 && simp.len() <= 16);
    }
}
