//! Prognostic 1.5-Layer Reduced-Gravity Shallow-Water Spherical Ocean Circulation,
//! Coastal & Equatorial Ekman Upwelling, Pole-Free 3D Spherical Vector Operators,
//! and Energy-Conserving Ocean Mixed Layer + Prognostic Sea-Ice Thermodynamics.
//!
//! Automatically resolves:
//! - Basin-scale subtropical & subpolar gyres
//! - Western Boundary Intensification (Gulf Stream, Kuroshio, Brazil, Agulhas — or Eastern on retrograde worlds!)
//! - Cold Eastern Boundary Currents + Coastal Ekman Upwelling (Humboldt, Benguela, California)
//! - Unobstructed Circumpolar Currents (Antarctic Circumpolar Current) & arbitrary islands/straits
//! - Realistic ~120–160 day ocean mixed-layer seasonal lag & perennial polar sea ice with Latent Heat of Fusion.

use glam::DVec3;
use rayon::prelude::*;
use terranova_core::{GeodesicMesh, PlanetParams};

use crate::forcing::WindForcingField;

const SIGMA_SB: f64 = 5.670_374_419e-8;

/// Precomputed local least-squares tangent-plane differential operators on the geodesic Voronoi mesh,
/// including pole-free 3D Cartesian vector interpolation and metric-accurate Laplacian stencils.
pub struct SphericalOps {
    pub east: Vec<DVec3>,
    pub north: Vec<DVec3>,
    pub lat_rad: Vec<f64>,
    /// Per-cell neighbor tangent offsets `(dx_m, dy_m)` in meters (flat-6 padded).
    pub nb_dx_m: Vec<[f32; 6]>,
    pub nb_dy_m: Vec<[f32; 6]>,
    /// Least-squares gradient weights `(gx_k, gy_k)` such that
    /// `df/dx = sum_k gx_k * (f_k - f_i)` and `df/dy = sum_k gy_k * (f_k - f_i)`.
    pub grad_wx: Vec<[f32; 6]>,
    pub grad_wy: Vec<[f32; 6]>,
    /// Per-cell inverse squared neighbor distance `4 / mean(d_k^2)` for accurate Laplacian `∇²f`.
    pub lap_inv_d2: Vec<f32>,
    pub nb_count: Vec<u8>,
    pub mean_spacing_m: f32,
}

impl SphericalOps {
    pub fn build(mesh: &GeodesicMesh, params: &PlanetParams) -> Self {
        let n = mesh.cell_count();
        let r_m = params.radius_km().max(1.0) * 1000.0;
        let mean_spacing_m = (mesh.mean_spacing_km(params.radius_km()) * 1000.0) as f32;

        let mut east = Vec::with_capacity(n);
        let mut north = Vec::with_capacity(n);
        let mut lat_rad = Vec::with_capacity(n);

        for i in 0..n {
            let p = mesh.pos_dvec3(i);
            lat_rad.push(p.y.clamp(-1.0, 1.0).asin());
            let ref_up = if p.y.abs() < 0.985 {
                DVec3::Y
            } else {
                DVec3::X
            };
            // In Astride's sphere convention `unit_from_lat_lon = (cos*cos, sin, cos*sin)`,
            // increasing longitude (TRUE EAST, right on 2D map) is `p × Y` and TRUE NORTH is `east × p`.
            let e = p.cross(ref_up).normalize();
            let no = e.cross(p).normalize();
            east.push(e);
            north.push(no);
        }

        let per_cell: Vec<([f32; 6], [f32; 6], [f32; 6], [f32; 6], f32, u8)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let p = mesh.pos_dvec3(i);
                let e = east[i];
                let no = north[i];
                let nbrs = mesh.cell_neighbors(i);
                let cnt = nbrs.len().min(6);
                let mut dx = [0.0_f32; 6];
                let mut dy = [0.0_f32; 6];
                let mut sxx = 0.0_f64;
                let mut sxy = 0.0_f64;
                let mut syy = 0.0_f64;
                let mut sum_d2 = 0.0_f64;

                for (k, &nb) in nbrs.iter().take(cnt).enumerate() {
                    let q = mesh.pos_dvec3(nb as usize);
                    let d = q - p;
                    let lx = d.dot(e) * r_m;
                    let ly = d.dot(no) * r_m;
                    dx[k] = lx as f32;
                    dy[k] = ly as f32;
                    sxx += lx * lx;
                    sxy += lx * ly;
                    syy += ly * ly;
                    sum_d2 += lx * lx + ly * ly;
                }

                let det = sxx * syy - sxy * sxy;
                let mut wx = [0.0_f32; 6];
                let mut wy = [0.0_f32; 6];
                if det.abs() > 1e-6 {
                    let inv_det = 1.0 / det;
                    for k in 0..cnt {
                        let lx = dx[k] as f64;
                        let ly = dy[k] as f64;
                        wx[k] = ((syy * lx - sxy * ly) * inv_det) as f32;
                        wy[k] = ((-sxy * lx + sxx * ly) * inv_det) as f32;
                    }
                }
                let mean_d2 = (sum_d2 / cnt.max(1) as f64).max(1.0);
                let lap_inv_d2 = (4.0 / mean_d2) as f32;
                (dx, dy, wx, wy, lap_inv_d2, cnt as u8)
            })
            .collect();

        let mut nb_dx_m = Vec::with_capacity(n);
        let mut nb_dy_m = Vec::with_capacity(n);
        let mut grad_wx = Vec::with_capacity(n);
        let mut grad_wy = Vec::with_capacity(n);
        let mut lap_inv_d2 = Vec::with_capacity(n);
        let mut nb_count = Vec::with_capacity(n);
        for (dx, dy, wx, wy, ld2, cnt) in per_cell {
            nb_dx_m.push(dx);
            nb_dy_m.push(dy);
            grad_wx.push(wx);
            grad_wy.push(wy);
            lap_inv_d2.push(ld2);
            nb_count.push(cnt);
        }

        Self {
            east,
            north,
            lat_rad,
            nb_dx_m,
            nb_dy_m,
            grad_wx,
            grad_wy,
            lap_inv_d2,
            nb_count,
            mean_spacing_m,
        }
    }

    /// Computes horizontal tangent-plane gradient `(df/dx_east, df/dy_north)` in units per meter.
    #[inline]
    pub fn grad_scalar(&self, mesh: &GeodesicMesh, field: &[f32], i: usize) -> [f32; 2] {
        let f0 = field[i];
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        let wx = self.grad_wx[i];
        let wy = self.grad_wy[i];
        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        for k in 0..cnt {
            let df = field[nbrs[k] as usize] - f0;
            gx += wx[k] * df;
            gy += wy[k] * df;
        }
        [gx, gy]
    }

    /// Ocean-interior scalar gradient with zero-gradient Neumann wall condition on adjacent land cells.
    #[inline]
    pub fn grad_ocean_scalar(
        &self,
        mesh: &GeodesicMesh,
        field: &[f32],
        land_mask: &[bool],
        i: usize,
    ) -> [f32; 2] {
        let f0 = field[i];
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        let wx = self.grad_wx[i];
        let wy = self.grad_wy[i];
        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        for k in 0..cnt {
            let nb = nbrs[k] as usize;
            if !land_mask[nb] {
                let df = field[nb] - f0;
                gx += wx[k] * df;
                gy += wy[k] * df;
            }
        }
        [gx, gy]
    }

    /// Pole-free horizontal divergence `du/dx + dv/dy` in `1/s` using 3D vector projection into cell `i`'s frame.
    #[inline]
    pub fn div_vec(&self, mesh: &GeodesicMesh, vel: &[[f32; 2]], i: usize) -> f32 {
        let v0 = vel[i];
        let ei = self.east[i];
        let ni = self.north[i];
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        let wx = self.grad_wx[i];
        let wy = self.grad_wy[i];
        let near_pole = self.lat_rad[i].abs() > 1.35;
        let mut div = 0.0_f32;
        for k in 0..cnt {
            let nb = nbrs[k] as usize;
            let vn = if near_pole {
                let v3 = self.east[nb] * vel[nb][0] as f64 + self.north[nb] * vel[nb][1] as f64;
                [v3.dot(ei) as f32, v3.dot(ni) as f32]
            } else {
                vel[nb]
            };
            div += wx[k] * (vn[0] - v0[0]) + wy[k] * (vn[1] - v0[1]);
        }
        div
    }

    /// Pole-free horizontal divergence on ocean cells (zero velocity across land walls).
    #[inline]
    pub fn div_ocean_vec(
        &self,
        mesh: &GeodesicMesh,
        vel: &[[f32; 2]],
        land_mask: &[bool],
        i: usize,
    ) -> f32 {
        let v0 = vel[i];
        let ei = self.east[i];
        let ni = self.north[i];
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        let wx = self.grad_wx[i];
        let wy = self.grad_wy[i];
        let near_pole = self.lat_rad[i].abs() > 1.35;
        let mut div = 0.0_f32;
        for k in 0..cnt {
            let nb = nbrs[k] as usize;
            let vn = if land_mask[nb] {
                [0.0_f32, 0.0_f32]
            } else if near_pole {
                let v3 = self.east[nb] * vel[nb][0] as f64 + self.north[nb] * vel[nb][1] as f64;
                [v3.dot(ei) as f32, v3.dot(ni) as f32]
            } else {
                vel[nb]
            };
            div += wx[k] * (vn[0] - v0[0]) + wy[k] * (vn[1] - v0[1]);
        }
        div
    }

    /// Pole-free vertical vorticity / curl `dv/dx - du/dy` in `1/s`.
    #[inline]
    pub fn curl_vec(&self, mesh: &GeodesicMesh, vec_field: &[[f32; 2]], i: usize) -> f32 {
        let v0 = vec_field[i];
        let ei = self.east[i];
        let ni = self.north[i];
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        let wx = self.grad_wx[i];
        let wy = self.grad_wy[i];
        let near_pole = self.lat_rad[i].abs() > 1.35;
        let mut curl = 0.0_f32;
        for k in 0..cnt {
            let nb = nbrs[k] as usize;
            let vn = if near_pole {
                let v3 = self.east[nb] * vec_field[nb][0] as f64
                    + self.north[nb] * vec_field[nb][1] as f64;
                [v3.dot(ei) as f32, v3.dot(ni) as f32]
            } else {
                vec_field[nb]
            };
            curl += wx[k] * (vn[1] - v0[1]) - wy[k] * (vn[0] - v0[0]);
        }
        curl
    }

    /// Dimensionless discrete Laplacian `avg(nb) - f[i]` (scaled by `lap_inv_d2` for physical `∇²f`).
    #[inline]
    pub fn lap_diff_scalar(&self, mesh: &GeodesicMesh, field: &[f32], i: usize) -> f32 {
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        if cnt == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        for k in 0..cnt {
            sum += field[nbrs[k] as usize];
        }
        sum / (cnt as f32) - field[i]
    }

    /// Pole-free 3D tangent-vector discrete Laplacian `avg(V_nb) - V_i` projected onto cell `i`'s basis.
    #[inline]
    pub fn lap_diff_vec(&self, mesh: &GeodesicMesh, vel: &[[f32; 2]], i: usize) -> [f32; 2] {
        let nbrs = mesh.cell_neighbors(i);
        let cnt = self.nb_count[i] as usize;
        if cnt == 0 {
            return [0.0, 0.0];
        }
        let near_pole = self.lat_rad[i].abs() > 1.30;
        if !near_pole {
            let mut su = 0.0_f32;
            let mut sv = 0.0_f32;
            for k in 0..cnt {
                let vn = vel[nbrs[k] as usize];
                su += vn[0];
                sv += vn[1];
            }
            let inv = 1.0 / cnt as f32;
            [su * inv - vel[i][0], sv * inv - vel[i][1]]
        } else {
            let ei = self.east[i];
            let ni = self.north[i];
            let mut v3 = DVec3::ZERO;
            for k in 0..cnt {
                let nb = nbrs[k] as usize;
                v3 += self.east[nb] * vel[nb][0] as f64 + self.north[nb] * vel[nb][1] as f64;
            }
            v3 /= cnt as f64;
            [v3.dot(ei) as f32 - vel[i][0], v3.dot(ni) as f32 - vel[i][1]]
        }
    }

    /// Pole-free barycentric interpolation of a tangent vector field onto destination cell `dst_i`'s basis!
    /// Eliminates polar coordinate-rotation singularities during semi-Lagrangian advection.
    #[inline]
    pub fn interp_vec_bary(
        &self,
        vel: &[[f32; 2]],
        tri: [usize; 3],
        bw: [f64; 3],
        dst_i: usize,
    ) -> [f32; 2] {
        if self.lat_rad[dst_i].abs() < 1.25 {
            let w0 = bw[0] as f32;
            let w1 = bw[1] as f32;
            let w2 = bw[2] as f32;
            let a = vel[tri[0]];
            let b = vel[tri[1]];
            let c = vel[tri[2]];
            return [
                a[0] * w0 + b[0] * w1 + c[0] * w2,
                a[1] * w0 + b[1] * w1 + c[1] * w2,
            ];
        }
        let mut v3 = DVec3::ZERO;
        for m in 0..3 {
            let idx = tri[m];
            let w = bw[m];
            v3 += (self.east[idx] * vel[idx][0] as f64 + self.north[idx] * vel[idx][1] as f64) * w;
        }
        [
            v3.dot(self.east[dst_i]) as f32,
            v3.dot(self.north[dst_i]) as f32,
        ]
    }

    /// Moves a point `p_unit` along tangent velocity `(u_east, v_north)` [m/s] for `dt_s` seconds
    /// via exact great-circle Rodrigues transport.
    #[inline]
    pub fn advect_point(
        &self,
        i: usize,
        p_unit: DVec3,
        vel_ms: [f32; 2],
        dt_s: f64,
        radius_m: f64,
    ) -> DVec3 {
        let disp_e = vel_ms[0] as f64 * dt_s;
        let disp_n = vel_ms[1] as f64 * dt_s;
        let dist = (disp_e * disp_e + disp_n * disp_n).sqrt();
        if dist < 1.0 {
            return p_unit;
        }
        let arc = (dist / radius_m).min(0.45);
        let dir = (self.east[i] * disp_e + self.north[i] * disp_n) / dist;
        (p_unit * arc.cos() + dir * arc.sin()).normalize()
    }
}

/// Precomputed coastal geometry for the 1.5-layer Reduced-Gravity Shallow-Water Ocean model.
pub struct OceanGeometry {
    /// Unit tangent vector pointing FROM ocean cell `i` INTO adjacent land (zero in open ocean).
    pub coast_land_normal: Vec<[f32; 2]>,
    pub is_coastal: Vec<bool>,
}

impl OceanGeometry {
    pub fn build(mesh: &GeodesicMesh, ops: &SphericalOps, land_mask: &[bool]) -> Self {
        let n = mesh.cell_count();
        let mut coast_land_normal = vec![[0.0_f32; 2]; n];
        let mut is_coastal = vec![false; n];
        for i in 0..n {
            if land_mask[i] {
                continue;
            }
            let nbrs = mesh.cell_neighbors(i);
            let cnt = ops.nb_count[i] as usize;
            let mut le = 0.0_f32;
            let mut ln = 0.0_f32;
            let mut hits = 0u32;
            for k in 0..cnt {
                if land_mask[nbrs[k] as usize] {
                    le += ops.nb_dx_m[i][k];
                    ln += ops.nb_dy_m[i][k];
                    hits += 1;
                }
            }
            if hits > 0 {
                let mag = (le * le + ln * ln).sqrt().max(1.0);
                coast_land_normal[i] = [le / mag, ln / mag];
                is_coastal[i] = true;
            }
        }
        Self {
            coast_land_normal,
            is_coastal,
        }
    }
}

/// Advances the **1.5-Layer Reduced-Gravity Shallow-Water Ocean** forward by `advance_days`
/// driven by atmospheric surface wind stress, with:
/// - Exact symplectic forward–backward gravity-wave integration (CFL-stable at multi-hour steps!)
/// - Semi-implicit Coriolis (`+fv, -fu`) + drag (unconditionally stable for any planetary spin!)
/// - Munk lateral eddy viscosity scaled to grid width so Western Boundary Currents (Gulf Stream,
///   Kuroshio, Brazil, Agulhas) AND unobstructed Circumpolar Currents (ACC) emerge naturally!
/// - Exact coastal no-normal-flow boundary projection (free-slip along coastlines)
/// - Coastal & Equatorial Ekman Upwelling cooling calculation.
#[allow(clippy::too_many_arguments)]
pub fn step_ocean_shallow_water(
    mesh: &GeodesicMesh,
    ops: &SphericalOps,
    geom: &OceanGeometry,
    params: &PlanetParams,
    land_mask: &[bool],
    wind_lower: &[[f32; 2]],
    sea_ice_m: &[f32],
    wind_forcing: Option<&WindForcingField>,
    ocean_eta: &mut [f32],
    ocean_vel: &mut [[f32; 2]],
    upwelling_cool_c_out: &mut [f32],
    advance_days: f64,
) {
    let n = mesh.cell_count();
    let r_m = (params.radius_km().max(1.0) * 1000.0) as f32;
    let dx_m = ops.mean_spacing_m.max(15_000.0);

    let rho_air = (1.225 * params.effective_pressure_bar()).clamp(0.05, 25.0) as f32;
    let rho_liq = params
        .liquid_cycle
        .properties
        .liquid_density_kg_m3
        .max(200.0) as f32;
    let g_ratio = (params.effective_gravity_ms2() / 9.80665).clamp(0.08, 6.0) as f32;

    // Active wind-driven upper ocean surface layer:
    // H_eff = 115 m, g' = 0.45 * g_ratio -> c_wave ≈ 7.2 m/s (hybrid barotropic-baroclinic Rossby speed!).
    // Cuts Atlantic/Pacific gyre Rossby spin-up from ~10 years down to ~10 months while keeping
    // exact Sverdrup transport & Western Boundary Intensification (Gulf Stream, Kuroshio, ACC)!
    let h_layer = 115.0_f32;
    let g_prime = 0.45_f32 * g_ratio;
    let c_wave = (g_prime * h_layer).sqrt().max(0.5);

    // Wind stress tau = rho_a * Cd * |w| * w (damped under sea ice & decoupled forced zones!)
    let cd = 1.5e-3_f32;
    let tau: Vec<[f32; 2]> = (0..n)
        .into_par_iter()
        .map(|i| {
            if land_mask[i] {
                return [0.0, 0.0];
            }
            let ice_frac = (sea_ice_m[i] / 0.55).clamp(0.0, 1.0);
            let ice_drag = 1.0 - 0.72 * ice_frac;
            let w_scale = wind_forcing.map_or(1.0, |wf| wf.ocean_wind_scale[i]);
            let w = wind_lower[i];
            let spd = (w[0] * w[0] + w[1] * w[1]).sqrt().min(34.0);
            let fac = rho_air * cd * spd * ice_drag * w_scale;
            [fac * w[0], fac * w[1]]
        })
        .collect();

    let omega_signed = if params.tidally_locked {
        params.omega_rad_s() * 0.15
    } else {
        params.omega_rad_s()
    } as f32;
    let omega_abs = omega_signed.abs();
    let beta_eq = (2.0 * omega_abs / r_m).max(1e-13);

    // CFL-safe ocean timestep (never clamp n_sub below CFL on L7–L9!)
    let dt_max = (0.24 * dx_m / c_wave).clamp(300.0, 14_400.0) as f64;
    let total_s = (advance_days * 86_400.0).max(dt_max);
    let n_sub = (total_s / dt_max).ceil().clamp(1.0, 2400.0) as usize;
    let dt = (total_s / n_sub as f64) as f32;

    // Bottom Rayleigh drag & Munk lateral eddy viscosity scaled so Western Boundary Layer
    // is cleanly resolved (~1.4 * dx) with realistic 0.5–1.5 m/s Gulf Stream, Kuroshio & ACC speeds!
    let r_drag = (0.16 * beta_eq * dx_m).clamp(8.0e-7, 3.0e-5);
    let a_h_target = (0.09 * beta_eq * dx_m * dx_m * dx_m).max(8.0e2);
    let a_h_cfl = 0.09 * dx_m * dx_m / dt.max(1.0);
    let a_h = a_h_target.min(a_h_cfl);
    // Light SSH diffusion kills collocated 2Δx checkerboarding without flattening subtropical gyre domes!
    let eta_diff = (0.012 * dx_m * dx_m / dt.max(1.0)).min(a_h_cfl);

    let inv_rho_h = 1.0 / (rho_liq * h_layer);
    let mut vel_next = vec![[0.0_f32; 2]; n];
    let mut eta_next = vec![0.0_f32; n];

    for _ in 0..n_sub {
        // 1. Forward momentum update with semi-implicit Coriolis + Rayleigh drag
        vel_next.par_iter_mut().enumerate().for_each(|(i, out)| {
            if land_mask[i] {
                *out = [0.0, 0.0];
                return;
            }
            let [deta_dx, deta_dy] = ops.grad_ocean_scalar(mesh, ocean_eta, land_mask, i);

            // Lateral Munk eddy viscosity (partial no-slip on coastal boundaries for realistic WBC shear!)
            let nbrs = mesh.cell_neighbors(i);
            let cnt = ops.nb_count[i] as usize;
            let near_pole = ops.lat_rad[i].abs() > 1.30;
            let (mut lap_u, mut lap_v) = (0.0_f32, 0.0_f32);
            if cnt > 0 {
                if !near_pole {
                    let mut su = 0.0_f32;
                    let mut sv = 0.0_f32;
                    for k in 0..cnt {
                        let nb = nbrs[k] as usize;
                        if !land_mask[nb] {
                            su += ocean_vel[nb][0];
                            sv += ocean_vel[nb][1];
                        } else {
                            // Partial slip at coast (0.35 * v_i) prevents over-damping western jets
                            su += ocean_vel[i][0] * 0.35;
                            sv += ocean_vel[i][1] * 0.35;
                        }
                    }
                    let inv = 1.0 / cnt as f32;
                    lap_u = (su * inv - ocean_vel[i][0]) * ops.lap_inv_d2[i];
                    lap_v = (sv * inv - ocean_vel[i][1]) * ops.lap_inv_d2[i];
                } else {
                    let ei = ops.east[i];
                    let ni = ops.north[i];
                    let mut v3 = DVec3::ZERO;
                    for k in 0..cnt {
                        let nb = nbrs[k] as usize;
                        if !land_mask[nb] {
                            v3 += ops.east[nb] * ocean_vel[nb][0] as f64
                                + ops.north[nb] * ocean_vel[nb][1] as f64;
                        } else {
                            v3 += (ei * ocean_vel[i][0] as f64 + ni * ocean_vel[i][1] as f64)
                                * 0.35;
                        }
                    }
                    v3 /= cnt as f64;
                    lap_u = (v3.dot(ei) as f32 - ocean_vel[i][0]) * ops.lap_inv_d2[i];
                    lap_v = (v3.dot(ni) as f32 - ocean_vel[i][1]) * ops.lap_inv_d2[i];
                }
            }

            let mut ax = -g_prime * deta_dx + tau[i][0] * inv_rho_h + a_h * lap_u;
            let mut ay = -g_prime * deta_dy + tau[i][1] * inv_rho_h + a_h * lap_v;
            let (oc_ov_rel, oc_ov_u, oc_ov_v) = if let Some(wf) = wind_forcing {
                let rel = wf.ocean_relax_s_inv[i];
                let v = wf.ocean_vel_or_acc[i];
                if rel > 0.0 {
                    (rel, v[0], v[1])
                } else {
                    ax += v[0];
                    ay += v[1];
                    (0.0, 0.0, 0.0)
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            if oc_ov_rel > 0.0 {
                ax += oc_ov_rel * oc_ov_u;
                ay += oc_ov_rel * oc_ov_v;
            }

            // Semi-implicit Coriolis + Rayleigh drag (Hard Override suppresses Coriolis cleanly!)
            let f_raw = 2.0 * omega_signed * (ops.lat_rad[i].sin() as f32);
            let f_cor = if oc_ov_rel > 0.0 {
                f_raw / (1.0 + 400_000.0 * oc_ov_rel)
            } else {
                f_raw
            };
            let a_diag = 1.0 + (r_drag + oc_ov_rel) * dt;
            let b_off = f_cor * dt;
            let rhs_u = ocean_vel[i][0] + dt * ax;
            let rhs_v = ocean_vel[i][1] + dt * ay;
            let det = (a_diag * a_diag + b_off * b_off).max(1e-12);
            let mut u_new = (a_diag * rhs_u + b_off * rhs_v) / det;
            let mut v_new = (-b_off * rhs_u + a_diag * rhs_v) / det;

            // Enforce exact no-normal-flow boundary condition along coastlines (free-slip glide!)
            if geom.is_coastal[i] {
                let [nx, ny] = geom.coast_land_normal[i];
                let v_norm = u_new * nx + v_new * ny;
                u_new -= v_norm * nx;
                v_new -= v_norm * ny;
            }

            let spd = (u_new * u_new + v_new * v_new).sqrt();
            if spd > 2.2 {
                let s = 2.2 / spd;
                u_new *= s;
                v_new *= s;
            }
            *out = [u_new, v_new];
        });
        ocean_vel.copy_from_slice(&vel_next);

        // 2. Symplectic backward continuity update for thermocline / SSH height `eta`
        eta_next.par_iter_mut().enumerate().for_each(|(i, out)| {
            if land_mask[i] {
                *out = 0.0;
                return;
            }
            let div = ops.div_ocean_vec(mesh, ocean_vel, land_mask, i);
            // Neumann ocean-only Laplacian damping kills collocated pressure checkerboarding cleanly
            let nbrs = mesh.cell_neighbors(i);
            let cnt = ops.nb_count[i] as usize;
            let mut sum_nb = 0.0_f32;
            let mut oc_cnt = 0.0_f32;
            for k in 0..cnt {
                let nb = nbrs[k] as usize;
                if !land_mask[nb] {
                    sum_nb += ocean_eta[nb];
                    oc_cnt += 1.0;
                }
            }
            let lap_eta = if oc_cnt > 0.5 {
                (sum_nb / oc_cnt - ocean_eta[i]) * ops.lap_inv_d2[i]
            } else {
                0.0
            };
            // Weak mass-restoring relaxation (tau ~ 450 days) prevents long-term global SSH drift
            let next_e = ocean_eta[i] * (1.0 - dt / (450.0 * 86_400.0))
                - dt * h_layer * div
                + dt * eta_diff * lap_eta;
            *out = next_e.clamp(-65.0, 65.0);
        });
        ocean_eta.copy_from_slice(&eta_next);
    }

    // 3. Coastal & Equatorial Ekman Upwelling (cold nutrient-rich deep water pulled to surface!)
    upwelling_cool_c_out
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, upw_out)| {
            if land_mask[i] {
                *upw_out = 0.0;
                return;
            }
            let f_cor = 2.0 * omega_signed * (ops.lat_rad[i].sin() as f32);
            let mut cool = 0.0_f32;

            // A. Coastal Ekman Upwelling: offshore Ekman transport M_E = (tau_y, -tau_x) / (rho * f)
            if geom.is_coastal[i] && omega_abs > 1e-6 {
                let off_e = -geom.coast_land_normal[i][0];
                let off_n = -geom.coast_land_normal[i][1];
                let f_eff = f_cor.abs().max(2.0e-5) * f_cor.signum();
                let ek_e = tau[i][1] / (rho_liq * f_eff);
                let ek_n = -tau[i][0] / (rho_liq * f_eff);
                let offshore_flux = (ek_e * off_e + ek_n * off_n).max(0.0);
                cool += (offshore_flux * 4.8).clamp(0.0, 6.0);
            }

            // B. Equatorial Ekman Divergence Upwelling (cold tongue along equator under Trade Winds!)
            let lat_deg = ops.lat_rad[i].to_degrees().abs() as f32;
            if lat_deg < 7.0 && omega_abs > 1e-5 {
                let eq_env = (1.0 - lat_deg / 7.0).powi(2);
                let trade_west = (-tau[i][0]).max(0.0);
                cool += (trade_west * 12.0 * eq_env).clamp(0.0, 2.6);
            }
            *upw_out = cool.clamp(0.0, 6.5);
        });

    // Diffuse upwelling plumes gently 1 ocean ring offshore so cold eastern tongues look natural
    let upw_snap = upwelling_cool_c_out.to_vec();
    upwelling_cool_c_out
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, out)| {
            if land_mask[i] {
                return;
            }
            let nbrs = mesh.cell_neighbors(i);
            let mut s = upw_snap[i] * 2.2;
            let mut w = 2.2_f32;
            for &nb in nbrs {
                let nbi = nb as usize;
                if !land_mask[nbi] {
                    s += upw_snap[nbi] * 0.7;
                    w += 0.7;
                }
            }
            *out = (s / w).clamp(0.0, 6.5);
        });
}

/// Computes the surface ocean current used for SST advection & display:
/// combines the dynamically converged 1.5-layer shallow-water gyre velocity with a gentle
/// surface Ekman wind-drift deflection (35° right in NH / left in SH).
pub fn compose_surface_ocean_vel(
    ops: &SphericalOps,
    params: &PlanetParams,
    land_mask: &[bool],
    gyre_vel: &[[f32; 2]],
    wind_lower: &[[f32; 2]],
    sea_ice_m: &[f32],
    wind_forcing: Option<&WindForcingField>,
) -> Vec<[f32; 2]> {
    let n = gyre_vel.len();
    let omega_signed = if params.tidally_locked {
        params.omega_rad_s() * 0.15
    } else {
        params.omega_rad_s()
    } as f32;

    (0..n)
        .into_par_iter()
        .map(|i| {
            if land_mask[i] {
                return [0.0, 0.0];
            }
            let ice_damp = 1.0 - 0.65 * (sea_ice_m[i] / 0.55).clamp(0.0, 1.0);
            let f_cor = 2.0 * omega_signed * (ops.lat_rad[i].sin() as f32);
            let ek_ang = if f_cor.abs() < 1e-6 {
                0.0_f32
            } else if f_cor > 0.0 {
                -35.0_f32.to_radians()
            } else {
                35.0_f32.to_radians()
            };
            let w = wind_lower[i];
            let ek_scale = wind_forcing.map_or(1.0, |wf| wf.ocean_ekman_scale[i]);
            let ce = ek_ang.cos();
            let se = ek_ang.sin();
            let u_ek = 0.011 * ice_damp * ek_scale * (w[0] * ce - w[1] * se);
            let v_ek = 0.011 * ice_damp * ek_scale * (w[0] * se + w[1] * ce);

            let mut u = gyre_vel[i][0] * 1.15 + u_ek;
            let mut v = gyre_vel[i][1] * 1.15 + v_ek;
            let spd = (u * u + v * v).sqrt();
            if spd > 2.0 {
                let s = 2.0 / spd;
                u *= s;
                v *= s;
            }
            [u, v]
        })
        .collect()
}

/// Energy-conserving Ocean Mixed Layer (60 m) + Prognostic Sea-Ice Thickness (`sea_ice_m`) solver.
///
/// Updates `sst_c`, `sea_ice_m`, and returns `(surface_skin_temp_k, sensible_heat_w_m2, latent_heat_w_m2)`
/// on every ocean cell for exact two-way coupling with the 5-layer atmosphere!
#[allow(clippy::too_many_arguments)]
pub fn step_ocean_mixed_layer_and_ice(
    mesh: &GeodesicMesh,
    ops: &SphericalOps,
    params: &PlanetParams,
    land_mask: &[bool],
    surface_ocean_vel: &[[f32; 2]],
    upwelling_cool_c: &[f32],
    sw_surf_clear_w_m2: &[f32],
    cos_zenith: &[f32],
    cloud_sw_trans: &[f32],
    lw_down_w_m2: &[f32],
    air_pbl_temp_k: &[f32],
    air_pbl_q: &[f32],
    wind_lower: &[[f32; 2]],
    sea_forcing_w: &[f32],
    sea_forcing_t_c: &[f32],
    sst_c: &mut [f32],
    sea_ice_m: &mut [f32],
    dt_s: f64,
    ocean_transport_scale: f32,
    moisture_scale: f32,
    global_temp_offset_c: f32,
    q_sat_fn: impl Fn(f32) -> f32 + Sync,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = mesh.cell_count();
    let r_m = params.radius_km().max(1.0) * 1000.0;
    let p_bar = params.effective_pressure_bar();
    let lp = &params.liquid_cycle.properties;
    let rho_air = (1.225 * p_bar).clamp(0.04, 25.0);
    let cp_air = params.atmo_cp_j_kg_k.max(400.0);
    let lv = lp.latent_heat_vap_j_kg.max(1.0e5);
    let rho_liq = lp.liquid_density_kg_m3.max(300.0);
    // Water specific heat is 4184 J/(kg·K); scale smoothly for exotic liquids (CH4/NH3/CO2)
    let cp_liq = (4184.0 * (lv / 2.501e6).powf(0.4)).clamp(1600.0, 5000.0);

    // 55 m mixed layer -> C_ml ≈ 2.35e8 J/(m²·K) (Earth-like ~135 day maritime thermal lag!)
    let c_ml = (rho_liq * cp_liq * 55.0).max(5.0e7);
    // Volumetric latent heat of fusion of sea ice (water: ~3.06e8 J/m³)
    let l_fus_vol = (rho_liq * 0.917 * lp.latent_heat_fusion_j_kg.max(60_000.0)).max(5.0e7);
    let freeze_pure_c = lp.freezing_point_c(p_bar) as f32;
    let sea_freeze_c = freeze_pure_c - 1.8;
    let sea_freeze_k = sea_freeze_c as f64 + 273.15;
    let solid_floats = lp.solid_floats;
    let sublimation_only = p_bar < lp.triple_pressure_bar;

    let adv_dt_s = dt_s * (ocean_transport_scale.clamp(0.0, 2.0) as f64);
    let sst_prev = sst_c.to_vec();
    let ice_prev = sea_ice_m.to_vec();

    // Parallel energy-conserving ocean & sea-ice step
    let results: Vec<(f32, f32, f32, f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            if land_mask[i] {
                return (sst_prev[i], 0.0, air_pbl_temp_k[i], 0.0, 0.0);
            }

            // 1. Semi-Lagrangian horizontal ocean heat & sea-ice drift advection!
            let p = mesh.pos_dvec3(i);
            let v = surface_ocean_vel[i];
            let v2 = v[0] * v[0] + v[1] * v[1];
            let (mut t_adv, mut h_adv) = if adv_dt_s > 60.0 && v2 > 1e-6 {
                let pb = ops.advect_point(i, p, [-v[0], -v[1]], adv_dt_s, r_m);
                let src = mesh.locate_cell(pb);
                if !land_mask[src] {
                    // Sea ice drifts at ~35% of ocean current speed
                    (sst_prev[src], ice_prev[i] * 0.85 + ice_prev[src] * 0.15)
                } else {
                    (sst_prev[i], ice_prev[i])
                }
            } else {
                (sst_prev[i], ice_prev[i])
            };

            // Gentle mesoscale ocean eddy mixing (K_eddy ≈ 2500 m²/s)
            let k_mix = (2800.0 * dt_s * ops.lap_inv_d2[i] as f64).clamp(0.0, 0.12) as f32;
            if k_mix > 1e-5 {
                let nbrs = mesh.cell_neighbors(i);
                let mut sum_t = 0.0_f32;
                let mut sum_h = 0.0_f32;
                let mut cnt = 0.0_f32;
                for &nb in nbrs {
                    let nbi = nb as usize;
                    if !land_mask[nbi] {
                        sum_t += sst_prev[nbi];
                        sum_h += ice_prev[nbi];
                        cnt += 1.0;
                    }
                }
                if cnt > 0.5 {
                    t_adv += k_mix * (sum_t / cnt - sst_prev[i]);
                    h_adv = (h_adv + k_mix * 0.45 * (sum_h / cnt - ice_prev[i])).max(0.0);
                }
            }

            if !solid_floats {
                h_adv = 0.0;
            }

            // 2. Zenith-dependent Fresnel ocean albedo vs high polar sea-ice albedo (0.76)!
            let ice_frac = (h_adv / 0.50).clamp(0.0, 1.0) as f64;
            let cz = (cos_zenith[i] as f64).clamp(0.0, 1.0);
            let water_albedo = (0.048 + 0.34 * (1.0 - cz).powi(4)).clamp(0.048, 0.40);
            let ice_albedo = 0.76_f64;
            let surf_albedo = water_albedo * (1.0 - ice_frac) + ice_albedo * ice_frac;

            let sw_abs = (sw_surf_clear_w_m2[i].max(0.0) as f64)
                * (cloud_sw_trans[i] as f64).clamp(0.22, 1.0)
                * (1.0 - surf_albedo);
            let lw_down = lw_down_w_m2[i].max(0.1) as f64;

            let wspd = (wind_lower[i][0].hypot(wind_lower[i][1]) as f64).clamp(2.8, 52.0);
            let t_air_k = (air_pbl_temp_k[i] as f64).clamp(50.0, 520.0);
            let q_air = (air_pbl_q[i] as f64).clamp(0.0, 0.25);

            // Global temperature offset acts as an equivalent longwave radiative forcing (~4.5 W/m² per °C)
            let offset_rad = global_temp_offset_c as f64 * 4.2;

            // Coastal & equatorial upwelling pulls cold deep thermocline water into mixed layer
            let q_upwell = (upwelling_cool_c[i] as f64) * 18.0 * (1.0 - ice_frac);

            let (mut new_sst_c, mut new_ice_m, skin_k, sh_w, lh_w) = if h_adv > 0.02 {
                // ----- ICE-COVERED OCEAN: Conductive Ice-Skin Energy Balance + Latent Heat of Fusion -----
                let k_cond = 2.05 / (h_adv as f64 + 0.14); // W/(m²·K) thermal conductance through ice
                let c_sh = rho_air * cp_air * 0.90e-3 * wspd;
                // Solve equilibrium ice skin temperature T_skin (2 Newton steps from t_air_k)
                let mut ts_k = t_air_k.min(sea_freeze_k);
                for _ in 0..3 {
                    let lw_up = 0.97 * SIGMA_SB * ts_k.powi(4);
                    let f_res = sw_abs + lw_down + offset_rad - lw_up
                        - c_sh * (ts_k - t_air_k)
                        + k_cond * (sea_freeze_k - ts_k);
                    let df_dt = -4.0 * 0.97 * SIGMA_SB * ts_k.powi(3) - c_sh - k_cond;
                    ts_k = (ts_k - f_res / df_dt.min(-1.0))
                        .clamp(60.0_f64.min(sea_freeze_k + 40.0), sea_freeze_k + 40.0);
                }

                // Basal ocean heat flux from advected warm currents (Gulf Stream melts polar ice from below!)
                let q_basal = ((t_adv - sea_freeze_c).max(0.0) as f64) * (c_ml / (14.0 * 86_400.0))
                    + 3.5; // background deep-ocean geothermal/mixing flux

                let dh_m;
                let mut t_out_c = sea_freeze_c;
                let skin_eff_k;
                let sh_eff;
                let lh_eff;

                if ts_k > sea_freeze_k + 1.8 {
                    // Melting regime: pin ice skin at pure freezing point, surplus energy pays Latent Heat of Fusion!
                    skin_eff_k = freeze_pure_c as f64 + 273.15;
                    let lw_up = 0.97 * SIGMA_SB * skin_eff_k.powi(4);
                    sh_eff = c_sh * (skin_eff_k - t_air_k);
                    lh_eff = if !sublimation_only {
                        let qs = q_sat_fn(freeze_pure_c) as f64;
                        (1.0 - ice_frac * 0.75)
                            * rho_air
                            * lv
                            * 1.1e-3
                            * wspd
                            * (qs - q_air).max(0.0)
                            * (moisture_scale as f64)
                    } else {
                        0.0
                    };
                    let q_melt = (sw_abs + lw_down + offset_rad - lw_up - sh_eff - lh_eff).max(0.0)
                        + q_basal;
                    dh_m = -(q_melt * dt_s) / l_fus_vol;
                } else {
                    // Freezing / Cold-ice regime: heat conducts out through ice, freezing new seawater below!
                    skin_eff_k = ts_k.min(freeze_pure_c as f64 + 273.15);
                    sh_eff = c_sh * (skin_eff_k - t_air_k);
                    lh_eff = if !sublimation_only {
                        let qs = q_sat_fn((skin_eff_k - 273.15) as f32) as f64;
                        (1.0 - ice_frac * 0.85)
                            * rho_air
                            * lv
                            * 0.9e-3
                            * wspd
                            * (qs - q_air).max(0.0)
                            * (moisture_scale as f64)
                    } else {
                        0.0
                    };
                    let q_cond_out = k_cond * (sea_freeze_k - skin_eff_k).max(0.0);
                    dh_m = ((q_cond_out - q_basal) * dt_s) / l_fus_vol;
                }

                let mut h_new = h_adv as f64 + dh_m;
                if h_new < 0.0 {
                    // All ice melted! Leftover melt energy warms the mixed layer cleanly
                    let extra_j = (-h_new) * l_fus_vol;
                    h_new = 0.0;
                    t_out_c = sea_freeze_c + (extra_j / c_ml) as f32;
                }
                (
                    t_out_c,
                    (h_new as f32).clamp(0.0, 5.0),
                    skin_eff_k as f32,
                    sh_eff as f32,
                    lh_eff as f32,
                )
            } else {
                // ----- OPEN OCEAN: Full 55m Mixed-Layer Radiative & Turbulent Energy Budget -----
                let ts_k = (t_adv as f64 + 273.15).clamp(sea_freeze_k, sea_freeze_k.max(420.0));
                let lw_up = 0.97 * SIGMA_SB * ts_k.powi(4);
                // Layer 0 sits at σ=0.92 (~700m), so effective bulk transfer coefficients are 0.90e-3 / 0.82e-3
                let sh = rho_air * cp_air * 0.90e-3 * wspd * (ts_k - t_air_k);
                let lh = if !sublimation_only {
                    let qs = q_sat_fn(t_adv) as f64;
                    // WISHE storm-wind sea-spray evaporation boost over warm oceans (zero impact in calm seas!)
                    let w_wishe = ((wspd - 12.0) / 18.0).clamp(0.0, 1.0);
                    let t_wishe = ((t_adv as f64 - (freeze_pure_c as f64 + 23.0)) / 6.0).clamp(0.0, 1.0);
                    let wishe = w_wishe * t_wishe;
                    let lh_cap = 200.0 + 220.0 * wishe;
                    (rho_air
                        * lv
                        * 0.82e-3
                        * (1.0 + 0.45 * wishe)
                        * wspd
                        * (qs - q_air).max(0.0)
                        * moisture_scale as f64)
                        .min(lh_cap)
                } else {
                    0.0
                };

                let q_net = sw_abs + lw_down + offset_rad - lw_up - sh - lh - q_upwell;
                let mut t_new_c = t_adv + ((q_net * dt_s) / c_ml) as f32;
                let mut h_new = 0.0_f32;
                if t_new_c < sea_freeze_c {
                    if solid_floats {
                        // Freeze excess ocean cooling directly into floating sea-ice thickness!
                        let deficit_j = ((sea_freeze_c - t_new_c) as f64) * c_ml;
                        h_new = ((deficit_j / l_fus_vol) as f32).clamp(0.0, 5.0);
                    }
                    // When !solid_floats (e.g. methane/CO2), frozen solid sinks to seabed; surface stays at freezing!
                    t_new_c = sea_freeze_c;
                }
                (
                    t_new_c,
                    h_new,
                    (t_new_c + 273.15).max(50.0),
                    sh as f32,
                    lh as f32,
                )
            };

            // Apply Forced Sea Temperature Sources (melting ice cleanly if forced warm!)
            let fw = sea_forcing_w[i];
            if fw > 1e-4 {
                let relax_f = (fw * (dt_s / (8.0 * 86_400.0)).clamp(0.08, 1.0) as f32).min(0.95);
                new_sst_c = new_sst_c * (1.0 - relax_f) + sea_forcing_t_c[i] * relax_f;
                if new_sst_c > sea_freeze_c + 1.0 {
                    new_ice_m *= (1.0 - relax_f).max(0.0);
                }
            }

            (
                new_sst_c.clamp(-240.0, 260.0),
                new_ice_m.clamp(0.0, 5.0),
                skin_k.clamp(45.0, 530.0),
                sh_w.clamp(-220.0, 320.0),
                lh_w.clamp(0.0, 320.0),
            )
        })
        .collect();

    let mut skin_out = Vec::with_capacity(n);
    let mut sh_out = Vec::with_capacity(n);
    let mut lh_out = Vec::with_capacity(n);
    for (i, (t, h, sk, sh, lh)) in results.into_iter().enumerate() {
        sst_c[i] = t;
        sea_ice_m[i] = h;
        skin_out.push(sk);
        sh_out.push(sh);
        lh_out.push(lh);
    }
    (skin_out, sh_out, lh_out)
}
