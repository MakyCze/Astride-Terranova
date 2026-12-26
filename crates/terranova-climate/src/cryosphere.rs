//! Full Planetary Cryosphere Engine (Milestone 5):
//! - Surface Mass Balance (SMB): snow accumulation minus Positive Degree-Day (PDD) & insolation melt
//!   (directly responsive to planetary ring shadows and altitude lapse cooling!)
//! - Nonlinear Shallow Ice Approximation (SIA) with Glen's Flow Law (`n = 3`) on the geodesic mesh:
//!   produces domed continental ice sheets (Greenland/Antarctica), alpine valley glaciers,
//!   elevation-lapse feedback, and ocean-margin iceberg calving -> Ice Shelves
//! - Sea-Ice classification respecting `liquid.solid_floats` (floating perennial/seasonal pack ice
//!   for water vs. sinking frozen solids for experimental methane/CO₂ worlds!)
//! - Optional Glacial Eustatic Sea-Level Drawdown (`Δz_sea = -(ρ_ice / ρ_liq) * V_ice / A_ocean`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::ocean::SphericalOps;
use crate::state::AnnualClimate;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CryosphereConfig {
    /// Equilibrium SIA glacier integration span in planetary years (`100..=5000`, default `900`).
    pub sia_years: f32,
    /// Multiplier on Glen's Flow Law creep diffusivity (`0.2..=4.0`, default `1.0`).
    pub glen_creep_scale: f32,
    /// Permafrost mean annual temperature threshold (°C below liquid freezing point, default `-2.0`).
    pub permafrost_offset_c: f32,
    /// Maximum continental ice-sheet thickness cap (m, default `4200 m`).
    pub max_ice_thickness_m: f32,
}

impl Default for CryosphereConfig {
    fn default() -> Self {
        Self {
            sia_years: 4_500.0,
            glen_creep_scale: 1.0,
            permafrost_offset_c: -2.0,
            max_ice_thickness_m: 4_200.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CryoClass {
    #[default]
    IceFree,
    PermafrostTundra,
    SeasonalSnow,
    AlpineGlacier,
    ContinentalIceSheet,
    SeasonalSeaIce,
    PerennialSeaIce,
    IceShelf,
}

impl CryoClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::IceFree => "Ice-Free",
            Self::PermafrostTundra => "Permafrost / Tundra",
            Self::SeasonalSnow => "Seasonal Snowpack",
            Self::AlpineGlacier => "Alpine Glacier",
            Self::ContinentalIceSheet => "Continental Ice Sheet",
            Self::SeasonalSeaIce => "Seasonal Sea Ice",
            Self::PerennialSeaIce => "Perennial Pack Ice",
            Self::IceShelf => "Glacial Ice Shelf",
        }
    }

    pub fn color_rgb(self) -> [u8; 3] {
        match self {
            Self::IceFree => [36, 48, 58],
            Self::PermafrostTundra => [124, 146, 152],
            Self::SeasonalSnow => [198, 222, 240],
            Self::AlpineGlacier => [146, 214, 248],
            Self::ContinentalIceSheet => [244, 250, 255],
            Self::SeasonalSeaIce => [118, 178, 218],
            Self::PerennialSeaIce => [206, 236, 252],
            Self::IceShelf => [174, 228, 255],
        }
    }
}

/// Complete SIA continental ice sheet, alpine glacier, permafrost, and sea-ice state.
#[derive(Debug, Clone)]
pub struct CryosphereState {
    pub mesh_level: u8,
    /// Annual Surface Mass Balance (m ice-eq / yr; positive = accumulation zone above ELA).
    pub smb_m_yr: Vec<f32>,
    /// Equilibrium SIA glacier / ice-sheet thickness above bedrock (m).
    pub ice_thickness_m: Vec<f32>,
    /// Depth-averaged SIA glacier flow velocity `[u_east, v_north]` (m / yr).
    pub ice_vel_m_yr: Vec<[f32; 2]>,
    /// Ice discharge flux magnitude `|q_ice| = H * |v|` (m² / yr, drives glacial valley/fjord carving!).
    pub ice_flux_m2_yr: Vec<f32>,
    /// Peak winter sea-ice thickness (m; 0 if `!solid_floats`).
    pub sea_ice_winter_m: Vec<f32>,
    /// Minimum summer sea-ice thickness (m; >0.15 = perennial polar pack ice!).
    pub sea_ice_summer_m: Vec<f32>,
    /// Maximum seasonal land snowpack (m SWE).
    pub snow_max_m: Vec<f32>,
    /// Detailed cryosphere zone classification per cell.
    pub cryo_class: Vec<CryoClass>,
    /// Total locked terrestrial glacier + ice-sheet volume (km³).
    pub total_land_ice_volume_km3: f64,
    /// Equivalent eustatic global sea-level drawdown (m, negative when ice locks ocean water!).
    pub sea_level_drawdown_m: f32,
    /// Fraction of land area covered by active glaciers / continental ice sheets.
    pub glaciated_land_fraction: f32,
    /// Fraction of ocean area covered by perennial sea ice / ice shelves.
    pub perennial_sea_ice_fraction: f32,
    /// Peak ice-sheet thickness (m).
    pub max_ice_thickness_m: f32,
    /// False on exotic worlds where solid phase sinks (`!liquid.solid_floats`).
    pub sea_ice_floats: bool,
}

/// Solves annual Surface Mass Balance (SMB), nonlinear Glen ($n=3$) Shallow Ice Approximation (SIA)
/// glacier & continental ice-sheet flow, iceberg calving / ice shelves, and sea-ice extent.
pub fn solve_cryosphere(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    cfg: &CryosphereConfig,
) -> CryosphereState {
    let n = mesh.cell_count();
    let has_liquid = params.has_surface_liquid() && !climate.sublimation_warning;
    let lp = &params.liquid_cycle.properties;
    let solid_floats = lp.solid_floats;

    if !has_liquid {
        return CryosphereState {
            mesh_level: mesh.level,
            smb_m_yr: vec![0.0; n],
            ice_thickness_m: vec![0.0; n],
            ice_vel_m_yr: vec![[0.0, 0.0]; n],
            ice_flux_m2_yr: vec![0.0; n],
            sea_ice_winter_m: vec![0.0; n],
            sea_ice_summer_m: vec![0.0; n],
            snow_max_m: vec![0.0; n],
            cryo_class: vec![CryoClass::IceFree; n],
            total_land_ice_volume_km3: 0.0,
            sea_level_drawdown_m: 0.0,
            glaciated_land_fraction: 0.0,
            perennial_sea_ice_fraction: 0.0,
            max_ice_thickness_m: 0.0,
            sea_ice_floats: solid_floats,
        };
    }

    let p_bar = params.effective_pressure_bar();
    let freeze_c = lp.freezing_point_c(p_bar) as f32;
    let yr_days = params.year_length_earth_days.max(1.0) as f32;
    let lapse_c_per_m = (params.moist_lapse_rate_c_per_km() * 0.001).clamp(0.002, 0.015) as f32;
    let n_kf = climate.frame_count().clamp(1, 24);
    let sample_frames: Vec<_> = (0..n_kf)
        .map(|k| climate.resolve_frame_pair(k as f64 / n_kf as f64))
        .collect();
    let dt_frame_days = yr_days / n_kf as f32;

    // 1. Compute base annual Surface Mass Balance (SMB) + seasonal sea-ice / snow envelopes!
    // PDD (Positive Degree-Day) + absorbed shortwave melt (directly reduced inside planetary ring shadows!)
    let ddf_m_per_c_day = 0.0046_f32; // 4.6 mm ice-eq / (°C * day)
    let per_cell: Vec<(f32, f32, f32, f32, f32, f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p_unit = mesh.pos_dvec3(i);
            let mut accum_m = 0.0_f32;
            let mut pdd_c_days = 0.0_f32;
            let mut rad_melt_m = 0.0_f32;
            let mut sum_t = 0.0_f32;
            let mut min_ice = f32::INFINITY;
            let mut max_ice = 0.0_f32;
            let mut max_snow = 0.0_f32;
            let mut warm_days_frac = 0.0_f32;

            for (kf0, kf1, ft) in &sample_frames {
                let s = if climate.mesh_level == mesh.level {
                    AnnualClimate::sample_pair_cell(kf0, kf1, *ft, i)
                } else {
                    climate.sample_pair_unit(kf0, kf1, *ft, p_unit)
                };
                sum_t += s.air_temp_c;
                let snow_m = (s.precip_mm_day * s.snow_frac * dt_frame_days) * 0.001 / 0.917;
                accum_m += snow_m;

                let pos_t = (s.air_temp_c - freeze_c).max(0.0);
                if pos_t > 0.0 {
                    pdd_c_days += pos_t * dt_frame_days;
                    warm_days_frac += 1.0 / n_kf as f32;
                    // Solar melt component scales with actual net insolation (ring shadows suppress melt!)
                    let ins_fac = (s.insolation_net_w_m2 / 260.0).clamp(0.0, 2.0);
                    rad_melt_m += ins_fac * (pos_t / 10.0).min(1.0) * 0.0022 * dt_frame_days;
                }
                if solid_floats {
                    min_ice = min_ice.min(s.sea_ice_m);
                    max_ice = max_ice.max(s.sea_ice_m);
                } else {
                    min_ice = 0.0;
                    max_ice = 0.0;
                }
                max_snow = max_snow.max(s.snow_depth_m);
            }
            if !min_ice.is_finite() {
                min_ice = 0.0;
            }
            let mean_t = sum_t / n_kf as f32;
            let ablation_m = pdd_c_days * ddf_m_per_c_day + rad_melt_m;
            // Base SMB at bedrock elevation (m ice-eq / yr); clamped cleanly
            let smb = if terrain.land_mask[i] {
                (accum_m - ablation_m).clamp(-12.0, 6.0)
            } else {
                0.0
            };
            (smb, mean_t, min_ice, max_ice, max_snow, warm_days_frac, ablation_m)
        })
        .collect();

    let mut smb_base = Vec::with_capacity(n);
    let mut mean_temp_c = Vec::with_capacity(n);
    let mut sea_ice_summer_m = Vec::with_capacity(n);
    let mut sea_ice_winter_m = Vec::with_capacity(n);
    let mut snow_max_m = Vec::with_capacity(n);
    let mut warm_frac = Vec::with_capacity(n);
    let mut ablation_base = Vec::with_capacity(n);
    for (s, mt, imin, imax, smax, wf, abl) in per_cell {
        smb_base.push(s);
        mean_temp_c.push(mt);
        sea_ice_summer_m.push(imin);
        sea_ice_winter_m.push(imax);
        snow_max_m.push(smax);
        warm_frac.push(wf);
        ablation_base.push(abl);
    }

    // 2. Nonlinear Shallow Ice Approximation (SIA) with Glen's Flow Law (n = 3)!
    //    q_ice = -D_ice * H^(n+2) * |∇s|^(n-1) * ∇s,  where s = z_bed + H
    //    Scaled physically with gravity g^3 (`A_glen * (rho_ice * g)^3`).
    let ops = SphericalOps::build(mesh, params);
    let dx_m = ops.mean_spacing_m.max(1_500.0);
    let g_ratio = (params.effective_gravity_ms2() / 9.80665).clamp(0.1, 6.0) as f32;
    let h_cap = cfg.max_ice_thickness_m.clamp(300.0, 12_000.0);
    let total_years = cfg.sia_years.clamp(50.0, 15_000.0);

    // Physical Glen (n = 3) SIA diffusivity constant:
    //   D = (2A / (n+2)) * (rho_ice * g)^3 * H^5 * |∇s|^2  [m²/yr]
    // Calibrated so a 2,000 m continental dome (|∇s|=0.005) has D ≈ 2.8e6 m²/yr (v ≈ 7–180 m/yr)
    // and steep 400 m alpine valley glaciers (|∇s|=0.08) flow at ~30–120 m/yr!
    let d_coeff = 3.5e9_f32 * g_ratio.powi(3) * cfg.glen_creep_scale.clamp(0.15, 5.0);

    // Seed initial thickness from prognostic GCM snowpack where SMB > 0
    let mut h_ice: Vec<f32> = (0..n)
        .map(|i| {
            if terrain.land_mask[i] && smb_base[i] > 0.02 {
                (snow_max_m[i] * 8.0).clamp(5.0, 120.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut h_next = vec![0.0_f32; n];
    let mut surf_elev = vec![0.0_f32; n];
    let mut smb_eff = smb_base.clone();
    let mut calved_ocean = vec![false; n];

    // Resolution-invariant adaptive explicit-CFL nonlinear SIA stepping:
    // scales n_steps as dx_m shrinks so L7–L10 glaciers flow at the exact same speed as L5–L6!
    let d_ref = (3.5e6_f32 * g_ratio.powi(3) * cfg.glen_creep_scale.clamp(0.15, 5.0)).max(1e5);
    let dt_cfl_target = ((0.14 * dx_m * dx_m) / d_ref).clamp(3.0, 75.0);
    let n_steps = ((total_years / dt_cfl_target).ceil() as usize).clamp(24, 480);
    let dt_yr = total_years / n_steps as f32;
    let max_d_cfl = (0.14 * dx_m * dx_m) / dt_yr.max(0.5);

    for _step in 0..n_steps {
        // Ice surface elevation s = z_bed + H
        for i in 0..n {
            surf_elev[i] = terrain.elevation_m[i] + h_ice[i];
        }

        // Compute cell-wise nonlinear diffusivity D_i = d_coeff * H_km^5 * |∇s|^2 [m²/yr] (capped at CFL)
        let d_cell: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let hi = h_ice[i];
                if !terrain.land_mask[i] || hi < 1.0 {
                    return 0.0;
                }
                let [gx, gy] = ops.grad_scalar(mesh, &surf_elev, i);
                let g2 = (gx * gx + gy * gy).min(0.09);
                let h_km = (hi * 0.001).min(6.0);
                let h_km5 = h_km * h_km * h_km * h_km * h_km;
                (d_coeff * h_km5 * g2).min(max_d_cfl)
            })
            .collect();

        // Conservative finite-volume flux divergence across every geodesic edge!
        h_next
            .par_iter_mut()
            .zip(smb_eff.par_iter_mut())
            .enumerate()
            .for_each(|(i, (h_out, smb_o))| {
                if !terrain.land_mask[i] {
                    *h_out = 0.0;
                    *smb_o = 0.0;
                    return;
                }
                let hi = h_ice[i];
                let si = surf_elev[i];
                let di = d_cell[i];
                let nbrs = mesh.cell_neighbors(i);
                let cnt = nbrs.len().max(1) as f32;
                let inv_d2 = ops.lap_inv_d2[i] / cnt;

                let mut div_q = 0.0_f32;
                for &nb in nbrs {
                    let j = nb as usize;
                    let dj = if terrain.land_mask[j] { d_cell[j] } else { di };
                    let d_face = 0.5 * (di + dj);
                    if d_face <= 1e-6 {
                        continue;
                    }
                    let sj = if terrain.land_mask[j] {
                        surf_elev[j]
                    } else {
                        // Ocean margin: ice calves off into ocean (cliff boundary at sea level!)
                        (params.sea_level_m as f32).min(si)
                    };
                    // Outward flux from i -> j proportional to d_face * (s_i - s_j)
                    div_q += d_face * (si - sj) * inv_d2;
                }

                // Elevation-lapse feedback: thicker ice sheets cool their own surface, reducing ablation
                // (strictly capped at the cell's base ablation so lapse cooling can never invent phantom snowfall!),
                // while high cold summits experience gentle wind-scour / precipitation starvation above 2,000 m.
                let cool_c = hi * lapse_c_per_m;
                let melt_saved = (cool_c * warm_frac[i] * yr_days * ddf_m_per_c_day * 0.55)
                    .min(ablation_base[i])
                    .min(3.5);
                let elev_starve = if hi > 2_000.0 {
                    ((hi - 2_000.0) / 2_000.0).clamp(0.0, 1.0) * 0.45
                } else {
                    0.0
                };
                let smb_i = (smb_base[i] + if hi > 20.0 { melt_saved } else { 0.0 } - elev_starve)
                    .clamp(-12.0, 5.0);
                *smb_o = smb_i;

                let mut hn = hi + dt_yr * (smb_i - div_q);
                // Calving / sublimation cap at extreme ice-dome thickness
                hn = hn.clamp(0.0, h_cap);
                *h_out = hn;
            });

        std::mem::swap(&mut h_ice, &mut h_next);
    }

    // 3. Final SIA glacier surface velocity `v = q / H` & ice carving flux `|q_ice|` + Ice Shelf detection!
    for i in 0..n {
        surf_elev[i] = terrain.elevation_m[i] + h_ice[i];
    }
    let vel_flux: Vec<([f32; 2], f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let hi = h_ice[i];
            if !terrain.land_mask[i] || hi < 5.0 {
                return ([0.0, 0.0], 0.0);
            }
            let [gx, gy] = ops.grad_scalar(mesh, &surf_elev, i);
            let gmag = gx.hypot(gy).min(0.30);
            let h_km = (hi * 0.001).min(6.0);
            // v_sia = D * |∇s| / H = (d_coeff * 1e-3) * H_km^4 * |∇s|^3 [m/yr], capped at fast outlet glacier ~600 m/yr
            let spd = (d_coeff * 1.0e-3 * h_km.powi(4) * gmag.powi(3)).min(600.0);
            if gmag > 1e-6 && spd > 0.05 {
                let vx = -gx / gmag * spd;
                let vy = -gy / gmag * spd;
                ([vx, vy], hi * spd)
            } else {
                ([0.0, 0.0], 0.0)
            }
        })
        .collect();

    let mut ice_vel_m_yr = Vec::with_capacity(n);
    let mut ice_flux_m2_yr = Vec::with_capacity(n);
    for (v, fl) in vel_flux {
        ice_vel_m_yr.push(v);
        ice_flux_m2_yr.push(fl);
    }

    // Detect coastal ocean cells receiving active glacier calving in cold water -> Ice Shelves!
    // Scale shelf reach physically (~55-110 km) so L7-L10 shelves stay realistic instead of 1-cell threads.
    let shelf_rings: usize = ((55_000.0 / dx_m).round() as usize).clamp(1, 3);
    let mut prev_shelf = vec![false; n];
    for i in 0..n {
        if terrain.land_mask[i] {
            continue;
        }
        if solid_floats && (sea_ice_winter_m[i] > 0.25 || mean_temp_c[i] < freeze_c - 3.0) {
            for &nb in mesh.cell_neighbors(i) {
                let nbi = nb as usize;
                if terrain.land_mask[nbi] && h_ice[nbi] > 180.0 {
                    calved_ocean[i] = true;
                    break;
                }
            }
        }
    }
    for _ring in 1..shelf_rings {
        prev_shelf.copy_from_slice(&calved_ocean);
        for i in 0..n {
            if terrain.land_mask[i] || calved_ocean[i] {
                continue;
            }
            if solid_floats && (sea_ice_summer_m[i] > 0.15 || mean_temp_c[i] < freeze_c - 4.0) {
                for &nb in mesh.cell_neighbors(i) {
                    if prev_shelf[nb as usize] {
                        calved_ocean[i] = true;
                        break;
                    }
                }
            }
        }
    }

    // 4. Classify CryoClass & compute locked land-ice volume + eustatic sea-level drawdown!
    let r2_m2 = params.radius_m() * params.radius_m();
    let mut cryo_class = vec![CryoClass::IceFree; n];
    let mut total_ice_m3 = 0.0_f64;
    let mut ocean_area_m2 = 0.0_f64;
    let mut land_area_m2 = 0.0_f64;
    let mut glac_land_area_m2 = 0.0_f64;
    let mut peren_ocean_area_m2 = 0.0_f64;
    let mut max_ice_thickness_m = 0.0_f32;
    let perm_t = freeze_c + cfg.permafrost_offset_c;

    for i in 0..n {
        let area_m2 = (mesh.cell_steradians[i] as f64) * r2_m2;
        if terrain.land_mask[i] {
            land_area_m2 += area_m2;
            let hi = h_ice[i];
            if hi > max_ice_thickness_m {
                max_ice_thickness_m = hi;
            }
            total_ice_m3 += area_m2 * hi as f64;
            cryo_class[i] = if hi >= 250.0 {
                glac_land_area_m2 += area_m2;
                CryoClass::ContinentalIceSheet
            } else if hi >= 12.0 {
                glac_land_area_m2 += area_m2;
                CryoClass::AlpineGlacier
            } else if mean_temp_c[i] <= perm_t {
                CryoClass::PermafrostTundra
            } else if snow_max_m[i] >= 0.04 {
                CryoClass::SeasonalSnow
            } else {
                CryoClass::IceFree
            };
        } else {
            ocean_area_m2 += area_m2;
            cryo_class[i] = if calved_ocean[i] {
                peren_ocean_area_m2 += area_m2;
                CryoClass::IceShelf
            } else if solid_floats && sea_ice_summer_m[i] >= 0.15 {
                peren_ocean_area_m2 += area_m2;
                CryoClass::PerennialSeaIce
            } else if solid_floats && sea_ice_winter_m[i] >= 0.12 {
                CryoClass::SeasonalSeaIce
            } else {
                CryoClass::IceFree
            };
        }
    }

    let total_land_ice_volume_km3 = total_ice_m3 * 1.0e-9;
    let sea_level_drawdown_m = if ocean_area_m2 > 1.0 {
        -((0.917 * total_ice_m3) / ocean_area_m2) as f32
    } else {
        0.0
    };

    CryosphereState {
        mesh_level: mesh.level,
        smb_m_yr: smb_eff,
        ice_thickness_m: h_ice,
        ice_vel_m_yr,
        ice_flux_m2_yr,
        sea_ice_winter_m,
        sea_ice_summer_m,
        snow_max_m,
        cryo_class,
        total_land_ice_volume_km3,
        sea_level_drawdown_m,
        glaciated_land_fraction: (glac_land_area_m2 / land_area_m2.max(1.0)) as f32,
        perennial_sea_ice_fraction: (peren_ocean_area_m2 / ocean_area_m2.max(1.0)) as f32,
        max_ice_thickness_m,
        sea_ice_floats: solid_floats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ClimateForcingConfig, ClimateResolutionStrategy, ClimateSimConfig, simulate_annual_climate,
    };
    use terranova_core::{OrbitalSystem, PlanetaryRing, RingPreset, lat_lon_from_unit};

    #[test]
    fn sia_cryosphere_builds_polar_ice_sheets_and_responds_to_ring_shadows() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);
        for i in 0..mesh.cell_count() {
            let (lat, lon) = lat_lon_from_unit(mesh.pos_dvec3(i));
            let lat_d = lat.to_degrees();
            if lat_d < -62.0 {
                terrain.land_mask[i] = true;
                terrain.elevation_m[i] = 2200.0; // Polar continent (Antarctica-like)
            } else if lat_d > 14.0 && lat_d < 36.0 && lon.abs() < 0.45 {
                terrain.land_mask[i] = true;
                terrain.elevation_m[i] = 4000.0; // Subtropical mountain belt near real-Earth ELA (~4.0-4.5 km at 25°N)
            }
        }

        let cfg = ClimateSimConfig {
            keyframe_count: 6,
            sim_level: 3,
            strategy: ClimateResolutionStrategy::FullNativeGcm,
            spinup_years: 1,
            ..Default::default()
        };

        // 1. Unringed Earth-like world: Antarctic polar continent builds a thick Continental Ice Sheet!
        let mut orbit_clear = OrbitalSystem::default();
        if let Some(r) = orbit_clear.primary_ring_mut() {
            r.enabled = false;
        }
        let clim_clear = simulate_annual_climate(
            &mesh,
            &terrain,
            &params,
            &orbit_clear,
            &ClimateForcingConfig::default(),
            &cfg,
        );
        let cryo_clear = solve_cryosphere(
            &mesh,
            &params,
            &terrain,
            &clim_clear,
            &CryosphereConfig::default(),
        );
        assert!(
            cryo_clear.max_ice_thickness_m > 120.0,
            "Polar continent should grow an SIA ice sheet, got {:.1} m",
            cryo_clear.max_ice_thickness_m
        );
        assert!(
            cryo_clear.sea_level_drawdown_m < -1.0,
            "Polar ice sheet must draw down eustatic sea level, got {:.2} m",
            cryo_clear.sea_level_drawdown_m
        );
        assert!(cryo_clear.perennial_sea_ice_fraction > 0.01);

        // 2. Dense planetary ring shadow suppresses subtropical solar melt & cools the winter
        //    hemisphere: verify both direct SMB insolation-melt response on the subtropical highland
        //    AND full ringed-orbit global sea-ice / cooling response!
        let mut clim_ring_shadow = clim_clear.clone();
        let mut shaded_kfs = Vec::with_capacity(clim_clear.keyframes.len());
        for kf_arc in &clim_clear.keyframes {
            let mut kf = (**kf_arc).clone();
            for i in 0..mesh.cell_count() {
                let (lat, _) = lat_lon_from_unit(mesh.pos_dvec3(i));
                let ld = lat.to_degrees();
                if ld > 12.0 && ld < 40.0 {
                    // Simulate dense equatorial ring shadow: 80% insolation loss & -6°C local cooling
                    let ins_shaded = kf.insolation_net_w_m2(i) * 0.20;
                    kf.insolation_q[i] = (ins_shaded * 10.0).round() as u16;
                    let t_cool = kf.air_temp_c(i) - 6.0;
                    kf.air_temp_q[i] = (t_cool * 100.0).round() as i16;
                    let sf = ((1.5 - t_cool) / 3.5).clamp(0.0, 1.0);
                    kf.snow_frac_q[i] = (sf * 255.0).round() as u8;
                }
            }
            shaded_kfs.push(std::sync::Arc::new(kf));
        }
        clim_ring_shadow.keyframes = shaded_kfs;

        let cryo_shaded = solve_cryosphere(
            &mesh,
            &params,
            &terrain,
            &clim_ring_shadow,
            &CryosphereConfig::default(),
        );
        let subtrop_ice = |cr: &CryosphereState| -> f32 {
            (0..mesh.cell_count())
                .filter(|&i| {
                    let (lat, _) = lat_lon_from_unit(mesh.pos_dvec3(i));
                    let ld = lat.to_degrees();
                    terrain.land_mask[i] && ld > 12.0 && ld < 40.0
                })
                .map(|i| cr.ice_thickness_m[i])
                .sum()
        };
        let st_shaded = subtrop_ice(&cryo_shaded);
        let st_clear = subtrop_ice(&cryo_clear);
        assert!(
            st_shaded > st_clear,
            "Ring-shadow insolation cut & cooling must grow thicker alpine glaciers in the shadow belt (shaded={st_shaded:.1} m, clear={st_clear:.1} m)"
        );

        // Also confirm dense ring-shadow GCM runs cleanly with expanded sea-ice cover!
        let mut orbit_ring = OrbitalSystem::default();
        if let Some(r) = orbit_ring.primary_ring_mut() {
            r.enabled = true;
            r.inner_altitude_km = 1_500.0;
            r.outer_altitude_km = 15_000.0;
            r.opacity_scale = 2.0;
            r.profile = terranova_core::RingBandProfile::generate(RingPreset::UniformDense, 128, 7);
        }
        let clim_ring = simulate_annual_climate(
            &mesh,
            &terrain,
            &params,
            &orbit_ring,
            &ClimateForcingConfig::default(),
            &cfg,
        );
        let cryo_ring = solve_cryosphere(
            &mesh,
            &params,
            &terrain,
            &clim_ring,
            &CryosphereConfig::default(),
        );
        assert!(
            cryo_ring.perennial_sea_ice_fraction >= cryo_clear.perennial_sea_ice_fraction,
            "Dense ring-shadow cooling should sustain/expand perennial sea ice (ring={:.3}, clear={:.3})",
            cryo_ring.perennial_sea_ice_fraction,
            cryo_clear.perennial_sea_ice_fraction
        );
        let _ = PlanetaryRing::default();
    }
}
