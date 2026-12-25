//! Strictly 16-byte-aligned (`vec4<f32>` / `vec4<u32>`) `bytemuck::Pod` structs mirroring the
//! WGSL compute shader storage buffers identically across AMD (Vulkan/DX12), NVIDIA, and Metal.

use bytemuck::{Pod, Zeroable};

/// Workgroup size `64` gives 100% SIMD occupancy on AMD (1×Wave64 / 2×Wave32) AND NVIDIA (2×Warp32).
pub const WG_SIZE: u32 = 64;

/// Static per-cell geometry, topography, reference hydrostatic profile & forced-zone weights (144 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct StaticCellGpu {
    /// `[f_cor, elev_m, p_surf_ratio, pbl_drag]`
    pub geom0: [f32; 4],
    /// `[topo_gx, topo_gy, land_mask (0/1), area_w (sum=1)]`
    pub geom1: [f32; 4],
    /// `[t_ref_k[0], t_ref_k[1], t_ref_k[2], t_ref_k[3]]`
    pub t_ref03: [f32; 4],
    /// `[t_ref_k[4], t_ref_surf, ln_ps_forced, w_forced]`
    pub t_ref4_f: [f32; 4],
    /// `[swirl_x, swirl_y, lap_inv_d2, lat_rad]`
    pub dyn_geo: [f32; 4],
    /// `[coast_nx, coast_ny, is_coastal (0/1), ocean_wind_scale (0..1)]`
    pub coast: [f32; 4],
    /// Lower-layer forced jet/swirl: `[u_or_ax, v_or_ay, relax_s_inv (0=additive, >0=override), 0]`
    pub wind_lo: [f32; 4],
    /// Upper-layer forced jet/swirl: `[u_or_ax, v_or_ay, relax_s_inv (0=additive, >0=override), 0]`
    pub wind_hi: [f32; 4],
    /// Direct ocean forced current/whirlpool: `[u_or_ax, v_or_ay, relax_s_inv, decoupled_ekman_scale]`
    pub ocean_f: [f32; 4],
}

/// Static flat-6 parallel-transport stencil for pole-free geodesic PDE operators (176 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CellStencilGpu {
    /// Neighbors `0..4`
    pub nb0: [u32; 4],
    /// `[nb[4], nb[5], cnt, 0]`
    pub nb1: [u32; 4],
    /// Gradient weights packed as `[(wx0, wy0, wx1, wy1), (wx2, wy2, wx3, wy3), (wx4, wy4, wx5, wy5)]`
    pub wxy: [[f32; 4]; 3],
    /// 2×2 tangent-basis rotation matrices `[ee, ne, en, nn]` for neighbors `0..6`
    pub rot: [[f32; 4]; 6],
}

/// Complete 5-layer prognostic atmospheric state per cell (112 B/cell, ping-ponged `A <-> B` in VRAM).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AtmoStateGpu {
    /// `[u[0], u[1], u[2], u[3]]`
    pub u03: [f32; 4],
    /// `[v[0], v[1], v[2], v[3]]`
    pub v03: [f32; 4],
    /// `[u[4], v[4], ln_ps_msl, f_up_mid]`
    pub uv4_ps_fup: [f32; 4],
    /// `[t[0], t[1], t[2], t[3]]`
    pub t03: [f32; 4],
    /// `[t[4], q[0], q[1], q[2]]`
    pub t4_q02: [f32; 4],
    /// `[cloud[0], cloud[1], cloud[2], precip_mm_day]`
    pub cld_pr: [f32; 4],
    /// `[snow_frac, humidity, air_temp_2m_c, vertical_w]`
    pub diag: [f32; 4],
}

/// Surface, soil, snowpack, sea-ice & 1.5-layer ocean state per cell (64 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SurfaceStateGpu {
    /// `[sst_c, sea_ice_m, snow_depth_m, t_surf_land_k]`
    pub s0: [f32; 4],
    /// `[soil_wetness, ocean_eta, oc_u, oc_v]`
    pub s1: [f32; 4],
    /// `[surf_oc_u, surf_oc_v, upwelling_cool, _pad]`
    pub s2: [f32; 4],
    /// `[oc_skin_k, oc_sh_w, oc_lh_w, _pad]`
    pub s3: [f32; 4],
}

/// Cached 5-layer radiation heating & surface fluxes per cell (32 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct RadStateGpu {
    /// `[rad_q[0], rad_q[1], rad_q[2], rad_q[3]]`
    pub q03: [f32; 4],
    /// `[rad_q[4], lw_down_surf, cloud_sw_tr, _pad]`
    pub q4_flux: [f32; 4],
}

/// Auxiliary scratch fields for geopotential, divergence, `lap1_ps`, `f_up_syn` & wind accum (64 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AuxScratchGpu {
    /// `[phi_p[0], phi_p[1], phi_p[2], phi_p[3]]`
    pub phi03: [f32; 4],
    /// `[phi_p[4], div[0], div[1], div[2]]`
    pub phi4_div02: [f32; 4],
    /// `[div[3], div[4], lap1_ps, f_up_syn]`
    pub div34_lp_fup: [f32; 4],
    /// `[wind_acc_u, wind_acc_v, f_up_tmp, _pad]`
    pub wacc: [f32; 4],
}

/// Biharmonic Laplacian scratch buffer for Phase B3 (64 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct LapScratchGpu {
    /// `[lap1_u[0..4]]`
    pub lu03: [f32; 4],
    /// `[lap1_v[0..4]]`
    pub lv03: [f32; 4],
    /// `[lap1_tp[0..4]]`
    pub ltp03: [f32; 4],
    /// `[lap1_u[4], lap1_v[4], lap1_tp[4], lap1_ps]`
    pub l4_ps: [f32; 4],
}

/// Per-cell active forced temperature sources (32 B/cell).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TempForcingGpu {
    /// `[surf_fw, surf_ft, air_fw, air_ft]`
    pub sa: [f32; 4],
    /// `[sea_fw, sea_ft, 0, 0]`
    pub sea: [f32; 4],
}

/// Precomputed solar bin entry per cell (16 B/cell per bin, 24 bins total).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SolarSampleGpu {
    /// `[sw_toa_net, sw_surf_clear, cos_zenith, 0.0]`
    pub v: [f32; 4],
}

/// Per-step dynamic uniform constants passed to all compute kernels (256 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SimUniformsGpu {
    /// `[n_cells, solar_b0, solar_b1, flags]`
    /// flags bits: bit0=has_liquid, bit1=has_v_forcing, bit2=sublimation_warning,
    ///             bit3=solid_floats, bit4=has_temp_sources, bit5=use_diurnal_direct
    pub counts_flags: [u32; 4],
    /// `[dt_phys_s, dt_gw, dt_rk, ocean_ml_dt_s]`
    pub dts: [f32; 4],
    /// `[r_d, cp_air, g_eff, kappa]`
    pub thermo0: [f32; 4],
    /// `[p_bar, gh_base, lv, l_fus_water]`
    pub thermo1: [f32; 4],
    /// `[freeze_c, sea_freeze_c, oro_s, oro_res_scale]`
    pub phys0: [f32; 4],
    /// `[alpha_baro, div_nu_eff, biharm_coeff, ps_lap1_coeff]`
    pub dyn0: [f32; 4],
    /// `[syn_act, moisture_scale, offset_rad, ocean_transport_scale]`
    pub cfg0: [f32; 4],
    /// `[solar_ft, pbl_mix, q_mix, c_diff]`
    pub mix0: [f32; 4],
    /// `[cond_frac, cond_to_hr, pr_rel, rel_lm]`
    pub moist0: [f32; 4],
    /// `[rel_hi, rho_liq, cp_liq, c_ml]`
    pub ocean0: [f32; 4],
    /// `[l_fus_vol, oc_dt_s, oc_r_drag, oc_a_h]`
    pub ocean1: [f32; 4],
    /// `[oc_eta_diff, oc_g_prime, oc_inv_rho_h, oc_h_layer]`
    pub ocean2: [f32; 4],
    /// `[omega_signed, dx_m, inv_wind_accum_days, d_days]`
    pub misc0: [f32; 4],
    /// `[liq_t_ref_k, liq_p_ref_bar, liq_lv_over_rv, liq_eps]` (exact Clausius-Clapeyron `q_sat`!)
    pub qsat_params: [f32; 4],
    /// `[sigma_pow_kappa[0..4]]`
    pub spk03: [f32; 4],
    /// `[sigma_pow_kappa[4], inv_spk[0], inv_spk[1], inv_spk[2]]`
    pub spk4_ispk02: [f32; 4],
    /// `[inv_spk[3], inv_spk[4], dln_s_mid[0], dln_s_mid[1]]`
    pub ispk34_dln01: [f32; 4],
    /// `[dln_s_mid[2], dln_s_mid[3], dln_s_mid[4], sigma_pow_alpha_ratio_1_0]`
    pub dln24_spa: [f32; 4],
    /// `[reduce_wg_count, stage_param_u32, _u2, _u3]`
    pub reduce_meta: [u32; 4],
}

/// Global reduction accumulator stored in VRAM (`2 × vec4<f32>` = 32 bytes):
/// `r0 = [mean_lnps, mean_t_col, mean_t0, mean_t1]`, `r1 = [mean_t2, mean_t3, mean_t4, _]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GlobalStatsGpu {
    pub r0: [f32; 4],
    pub r1: [f32; 4],
}
