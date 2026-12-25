// Shared 16-byte-aligned storage structs, physical constants & helpers for all 5-layer GCM kernels.
// Designed for 100% SIMD occupancy (@workgroup_size(64)) on AMD (Vulkan/DX12) & NVIDIA GPUs.

const NL: u32 = 5u;
const SIGMA_SB: f32 = 5.6703744e-8;
const SIGMA = array<f32, 5>(0.92, 0.74, 0.50, 0.26, 0.09);
const DSIGMA = array<f32, 5>(0.16, 0.20, 0.24, 0.22, 0.18);
const TOPO_W = array<f32, 5>(1.00, 0.70, 0.30, 0.05, 0.00);

struct SimUniforms {
    counts_flags: vec4<u32>,
    dts: vec4<f32>,
    thermo0: vec4<f32>,
    thermo1: vec4<f32>,
    phys0: vec4<f32>,
    dyn0: vec4<f32>,
    cfg0: vec4<f32>,
    mix0: vec4<f32>,
    moist0: vec4<f32>,
    ocean0: vec4<f32>,
    ocean1: vec4<f32>,
    ocean2: vec4<f32>,
    misc0: vec4<f32>,
    qsat_params: vec4<f32>,
    spk03: vec4<f32>,
    spk4_ispk02: vec4<f32>,
    ispk34_dln01: vec4<f32>,
    dln24_spa: vec4<f32>,
    reduce_meta: vec4<u32>,
};

struct StaticCell {
    geom0: vec4<f32>,   // [f_cor, elev_m, p_surf_ratio, pbl_drag]
    geom1: vec4<f32>,   // [topo_gx, topo_gy, land_mask, area_w]
    t_ref03: vec4<f32>, // [t_ref_k[0..4]]
    t_ref4_f: vec4<f32>,// [t_ref_k[4], t_ref_surf, ln_ps_forced, w_forced]
    dyn_geo: vec4<f32>, // [swirl_x, swirl_y, lap_inv_d2, lat_rad]
    coast: vec4<f32>,   // [coast_nx, coast_ny, is_coastal, ocean_wind_scale]
    wind_lo: vec4<f32>, // [u_or_ax, v_or_ay, relax_s_inv, 0]
    wind_hi: vec4<f32>, // [u_or_ax, v_or_ay, relax_s_inv, 0]
    ocean_f: vec4<f32>, // [u_or_ax, v_or_ay, relax_s_inv, ekman_scale]
};

struct CellStencil {
    nb0: vec4<u32>,
    nb1: vec4<u32>,
    wxy: array<vec4<f32>, 3>,
    rot: array<vec4<f32>, 6>,
};

struct AtmoState {
    u03: vec4<f32>,
    v03: vec4<f32>,
    uv4_ps_fup: vec4<f32>,
    t03: vec4<f32>,
    t4_q02: vec4<f32>,
    cld_pr: vec4<f32>,
    diag: vec4<f32>,
};

struct SurfaceState {
    s0: vec4<f32>, // [sst_c, sea_ice_m, snow_depth_m, t_surf_land_k]
    s1: vec4<f32>, // [soil_wetness, ocean_eta, oc_u, oc_v]
    s2: vec4<f32>, // [surf_oc_u, surf_oc_v, upwelling_cool, 0]
    s3: vec4<f32>, // [oc_skin_k, oc_sh_w, oc_lh_w, 0]
};

struct RadState {
    q03: vec4<f32>,
    q4_flux: vec4<f32>,
};

struct AuxScratch {
    phi03: vec4<f32>,
    phi4_div02: vec4<f32>,
    div34_lp_fup: vec4<f32>,
    wacc: vec4<f32>,
};

struct LapScratch {
    lu03: vec4<f32>,
    lv03: vec4<f32>,
    ltp03: vec4<f32>,
    l4_ps: vec4<f32>,
};

struct TempForcing {
    sa: vec4<f32>,  // [surf_fw, surf_ft, air_fw, air_ft]
    sea: vec4<f32>, // [sea_fw, sea_ft, 0, 0]
};

struct GlobalStats {
    r0: vec4<f32>, // [mean_lnps, mean_t_col, mean_t0, mean_t1]
    r1: vec4<f32>, // [mean_t2, mean_t3, mean_t4, 0]
};

fn get_nb(st: CellStencil, m: u32) -> u32 {
    switch m {
        case 0u: { return st.nb0.x; }
        case 1u: { return st.nb0.y; }
        case 2u: { return st.nb0.z; }
        case 3u: { return st.nb0.w; }
        case 4u: { return st.nb1.x; }
        default: { return st.nb1.y; }
    }
}

fn get_wxy(st: CellStencil, m: u32) -> vec2<f32> {
    switch m {
        case 0u: { return st.wxy[0].xy; }
        case 1u: { return st.wxy[0].zw; }
        case 2u: { return st.wxy[1].xy; }
        case 3u: { return st.wxy[1].zw; }
        case 4u: { return st.wxy[2].xy; }
        default: { return st.wxy[2].zw; }
    }
}

fn get_u_arr(s: AtmoState) -> array<f32, 5> {
    return array<f32, 5>(s.u03.x, s.u03.y, s.u03.z, s.u03.w, s.uv4_ps_fup.x);
}

fn get_v_arr(s: AtmoState) -> array<f32, 5> {
    return array<f32, 5>(s.v03.x, s.v03.y, s.v03.z, s.v03.w, s.uv4_ps_fup.y);
}

fn get_t_arr(s: AtmoState) -> array<f32, 5> {
    return array<f32, 5>(s.t03.x, s.t03.y, s.t03.z, s.t03.w, s.t4_q02.x);
}

fn get_tref_arr(sc: StaticCell) -> array<f32, 5> {
    return array<f32, 5>(sc.t_ref03.x, sc.t_ref03.y, sc.t_ref03.z, sc.t_ref03.w, sc.t_ref4_f.x);
}

fn get_spk_arr(u: SimUniforms) -> array<f32, 5> {
    return array<f32, 5>(u.spk03.x, u.spk03.y, u.spk03.z, u.spk03.w, u.spk4_ispk02.x);
}

fn get_ispk_arr(u: SimUniforms) -> array<f32, 5> {
    return array<f32, 5>(u.spk4_ispk02.y, u.spk4_ispk02.z, u.spk4_ispk02.w, u.ispk34_dln01.x, u.ispk34_dln01.y);
}

fn get_dln_arr(u: SimUniforms) -> array<f32, 5> {
    return array<f32, 5>(u.ispk34_dln01.z, u.ispk34_dln01.w, u.dln24_spa.x, u.dln24_spa.y, u.dln24_spa.z);
}

fn smoothstep_unit(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn q_sat(temp_c: f32, pressure_bar: f32, u: SimUniforms) -> f32 {
    let t_k = max(temp_c + 273.15, 15.0);
    let t_boil_k = u.qsat_params.x;
    let p_ref_bar = u.qsat_params.y;
    let h_over_r = u.qsat_params.z;
    let eps = u.qsat_params.w;
    let exponent = clamp(h_over_r * (1.0 / t_boil_k - 1.0 / t_k), -35.0, 4.0);
    let e_sat = p_ref_bar * exp(exponent);
    let p_b = max(pressure_bar, 0.005);
    let denom = max(p_b - 0.38 * e_sat, p_b * 0.2);
    return clamp((eps * e_sat) / denom, 1e-6, 0.25);
}

fn has_flag(u: SimUniforms, bit: u32) -> bool {
    return (u.counts_flags.w & (1u << bit)) != 0u;
}

/// Flattens 2D compute workgroup dispatch `(wg_x, wg_y, 1)` into a linear cell index.
/// Identical to `gid.x` when `wg_y == 1` (L3–L9), and seamlessly handles L10 (>65,535 workgroups)!
fn cell_index(gid: vec3<u32>, u: SimUniforms) -> u32 {
    return gid.y * (u.reduce_meta.z * 64u) + gid.x;
}
