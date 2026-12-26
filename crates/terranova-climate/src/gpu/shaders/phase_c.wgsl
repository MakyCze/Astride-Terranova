// Phase C: Exact 2-Band 5-Layer Elevation-Scaled Radiation, 55m Ocean Mixed Layer & Sea Ice,
// Synoptic f_up Smoothing, Land/Snowpack/Soil Energy Budget, Betts-Miller Deep Moist Convection,
// Time-Invariant Stratiform Condensation, Prognostic 3-Layer Clouds, Dry Adjustment & Wind Accum.
//
// Each entry point accesses <= 8 storage buffers so it runs universally on AMD, NVIDIA, Intel & Metal.

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> statics: array<StaticCell>;
@group(0) @binding(2) var<storage, read> stencils: array<CellStencil>;
@group(0) @binding(3) var<storage, read> solar_bins: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> forcing: array<TempForcing>;

// Group 1 holds the per-pass dynamic state/scratch bindings (<= 4 storage buffers per entry point!)
@group(1) @binding(0) var<storage, read> state_in: array<AtmoState>;
@group(1) @binding(1) var<storage, read_write> state_out: array<AtmoState>;
@group(1) @binding(2) var<storage, read> surf_in: array<SurfaceState>;
@group(1) @binding(3) var<storage, read_write> surf_out: array<SurfaceState>;
@group(1) @binding(4) var<storage, read_write> rad: array<RadState>;
@group(1) @binding(5) var<storage, read_write> aux: array<AuxScratch>;

fn sample_solar(i: u32) -> vec3<f32> {
    let n = u.counts_flags.x;
    if has_flag(u, 5u) {
        let diurnal_slot = select(24u, 2u, has_flag(u, 6u));
        return solar_bins[diurnal_slot * n + i].xyz;
    }
    let b0 = u.counts_flags.y;
    let b1 = u.counts_flags.z;
    let ft = u.mix0.x;
    return mix(solar_bins[b0 * n + i].xyz, solar_bins[b1 * n + i].xyz, ft);
}

// =========================================================================
// C1. Exact Two-Band (8-12 um Window + Saturated GHG/H2O) 5-Layer Radiation
// =========================================================================
@compute @workgroup_size(64)
fn step_radiation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let s = state_in[i];
    let sf = surf_in[i];
    let sol = sample_solar(i);

    let is_land = sc.geom1.z > 0.5;
    let has_liq = has_flag(u, 0u);
    let freeze_k = u.phys0.x + 273.15;

    var t_skin: f32 = sf.s0.w;
    if !is_land && has_liq {
        if sf.s0.y > 0.02 {
            t_skin = min(sf.s0.w, freeze_k);
        } else {
            t_skin = max(sf.s0.x + 273.15, 50.0);
        }
    }

    let p_ratio = clamp(sc.geom0.z, 0.08, 1.0);
    let p_bar = u.thermo1.x;
    let p_local_bar = max(p_bar * p_ratio, 0.004);
    let gh_local = clamp(u.thermo1.y * pow(p_ratio, 0.68), 0.04, 12.0);

    let f_win = clamp(0.225 / (1.0 + 0.14 * max(gh_local - 1.8, 0.0)), 0.04, 0.30);
    let f_band = 1.0 - f_win;
    let p_wv = clamp(pow(p_local_bar, 0.40), 0.08, 3.5);

    var c0: f32 = 0.0;
    var c1: f32 = 0.0;
    var c2: f32 = 0.0;
    var wv = array<f32, 3>(0.0, 0.0, 0.0);
    if has_liq {
        c0 = clamp(s.cld_pr.x, 0.0, 1.0);
        c1 = clamp(s.cld_pr.y, 0.0, 1.0);
        c2 = clamp(s.cld_pr.z, 0.0, 1.0);
        wv[0] = sqrt(clamp(s.t4_q02.y, 0.0, 0.06)) * p_wv;
        wv[1] = sqrt(clamp(s.t4_q02.z, 0.0, 0.04)) * p_wv;
        wv[2] = sqrt(clamp(s.t4_q02.w, 0.0, 0.02)) * p_wv;
    }

    let gh_weights = array<f32, 5>(1.30, 1.15, 0.95, 0.80, 0.58);
    let t_arr = get_t_arr(s);
    var dtau_win = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dtau_band = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var bb = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);

    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let ds = DSIGMA[k];
        dtau_win[k] = 0.048 * ds * p_wv;
        dtau_band[k] = gh_local * ds * gh_weights[k];
        let tk = clamp(t_arr[k], 45.0, 560.0);
        let tk2 = tk * tk;
        bb[k] = SIGMA_SB * tk2 * tk2;
    }
    if has_liq {
        dtau_win[0] = dtau_win[0] + 0.24 * wv[0] * DSIGMA[0] + 0.60 * c0;
        dtau_win[1] = dtau_win[1] + 0.20 * wv[1] * DSIGMA[1] + 0.52 * c1;
        dtau_win[2] = dtau_win[2] + 0.15 * wv[2] * DSIGMA[2] + 0.28 * c2;

        dtau_band[0] = dtau_band[0] + 3.9 * wv[0] * DSIGMA[0] + 0.80 * c0;
        dtau_band[1] = dtau_band[1] + 4.1 * wv[1] * DSIGMA[1] + 0.70 * c1;
        dtau_band[2] = dtau_band[2] + 4.4 * wv[2] * DSIGMA[2] + 0.36 * c2;
        dtau_band[3] = dtau_band[3] + 0.18 * c2;
    }

    let ts = clamp(t_skin, 45.0, 560.0);
    let ts2 = ts * ts;
    let bb_surf = SIGMA_SB * ts2 * ts2;

    var q_net = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var lw_down: f32 = 0.0;

    // Channel 0: Window
    {
        var tr = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
        var em = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            tr[k] = exp(-1.66 * clamp(dtau_win[k], 0.002, 4.5));
            em[k] = 1.0 - tr[k];
        }
        var d_f = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (var ki: i32 = 4; ki >= 0; ki = ki - 1) {
            let k = u32(ki);
            d_f[k] = d_f[k + 1u] * tr[k] + em[k] * bb[k];
        }
        var u_f = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        u_f[0] = 0.97 * bb_surf + 0.03 * d_f[0];
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            u_f[k + 1u] = u_f[k] * tr[k] + em[k] * bb[k];
            q_net[k] = q_net[k] + f_win * ((u_f[k] - u_f[k + 1u]) + (d_f[k + 1u] - d_f[k]));
        }
        lw_down = lw_down + f_win * d_f[0];
    }
    // Channel 1: GHG + H2O Band
    {
        var tr = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
        var em = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            tr[k] = exp(-1.66 * clamp(dtau_band[k], 0.002, 4.5));
            em[k] = 1.0 - tr[k];
        }
        var d_f = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (var ki: i32 = 4; ki >= 0; ki = ki - 1) {
            let k = u32(ki);
            d_f[k] = d_f[k + 1u] * tr[k] + em[k] * bb[k];
        }
        var u_f = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        u_f[0] = 0.97 * bb_surf + 0.03 * d_f[0];
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            u_f[k + 1u] = u_f[k] * tr[k] + em[k] * bb[k];
            q_net[k] = q_net[k] + f_band * ((u_f[k] - u_f[k + 1u]) + (d_f[k + 1u] - d_f[k]));
        }
        lw_down = lw_down + f_band * d_f[0];
    }

    let csw = select(1.0, clamp(exp(-0.39 * c0 - 0.31 * c1 - 0.10 * c2), 0.28, 1.0), has_liq);
    let sw_toa = max(sol.x, 0.0);
    let sw_surf = max(sol.y, 0.0);
    let sw_cloud_abs = sw_surf * (1.0 - csw) * 0.12;
    let p_sw = clamp(pow(p_local_bar, 0.45), 0.08, 3.0);

    q_net[0] = q_net[0] + sw_toa * min(0.018 + 0.16 * wv[0], 0.12) * p_sw + sw_cloud_abs * 0.35;
    q_net[1] = q_net[1] + sw_toa * min(0.016 + 0.18 * wv[1], 0.12) * p_sw + sw_cloud_abs * 0.40;
    q_net[2] = q_net[2] + sw_toa * min(0.010 + 0.18 * wv[2], 0.09) * p_sw + sw_cloud_abs * 0.25;
    q_net[3] = q_net[3] + sw_toa * 0.010 * p_sw;
    q_net[4] = q_net[4] + sw_toa * 0.026 * min(p_sw, 1.5);

    var r_out: RadState;
    r_out.q03 = vec4<f32>(q_net[0], q_net[1], q_net[2], q_net[3]);
    r_out.q4_flux = vec4<f32>(q_net[4], lw_down, csw, 0.0);
    rad[i] = r_out;
}

// =========================================================================
// C2. 55m Ocean Mixed Layer & Prognostic Sea Ice (surf_in -> surf_out)
// =========================================================================
@compute @workgroup_size(64)
fn step_ocean_ml(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let s0 = state_in[i];
    let sf0 = surf_in[i];
    let is_land = sc.geom1.z > 0.5;
    let air_pbl_k = clamp(s0.t03.x * u.spk4_ispk02.y, 45.0, 560.0);

    if is_land {
        var out_sf = sf0;
        out_sf.s0.y = 0.0;
        out_sf.s3 = vec4<f32>(air_pbl_k, 0.0, 0.0, 0.0);
        surf_out[i] = out_sf;
        return;
    }

    let st = stencils[i];
    let cnt = st.nb1.z;
    let dt_s = u.dts.w;
    let adv_dt_s = dt_s * clamp(u.cfg0.w, 0.0, 2.0);
    let t0 = sf0.s0.x;
    let h0 = sf0.s0.y;
    let oc_u = sf0.s2.x;
    let oc_v = sf0.s2.y;

    var dt_x: f32 = 0.0;
    var dt_y: f32 = 0.0;
    var dh_x: f32 = 0.0;
    var dh_y: f32 = 0.0;
    var t_min = t0;
    var t_max = t0;
    var h_min = h0;
    var h_max = h0;
    var sum_t: f32 = 0.0;
    var sum_h: f32 = 0.0;
    var oc_cnt: f32 = 0.0;

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        if statics[nbi].geom1.z <= 0.5 {
            let w = get_wxy(st, m);
            let sfn = surf_in[nbi];
            let tn = sfn.s0.x;
            let hn = sfn.s0.y;
            dt_x = dt_x + w.x * (tn - t0);
            dt_y = dt_y + w.y * (tn - t0);
            dh_x = dh_x + w.x * (hn - h0);
            dh_y = dh_y + w.y * (hn - h0);
            t_min = min(t_min, tn);
            t_max = max(t_max, tn);
            h_min = min(h_min, hn);
            h_max = max(h_max, hn);
            sum_t = sum_t + tn;
            sum_h = sum_h + hn;
            oc_cnt = oc_cnt + 1.0;
        }
    }

    // Strictly monotone TVD ocean heat & sea-ice drift advection
    var t_adv = clamp(t0 - adv_dt_s * (oc_u * dt_x + oc_v * dt_y), t_min, t_max);
    var h_adv = clamp(h0 - 0.35 * adv_dt_s * (oc_u * dh_x + oc_v * dh_y), h_min, h_max);

    let k_mix = clamp(2800.0 * dt_s * sc.dyn_geo.z, 0.0, 0.12);
    if k_mix > 1e-5 && oc_cnt > 0.5 {
        t_adv = t_adv + k_mix * (sum_t / oc_cnt - t0);
        h_adv = max(h_adv + k_mix * 0.45 * (sum_h / oc_cnt - h0), 0.0);
    }

    let solid_floats = has_flag(u, 3u);
    if !solid_floats {
        h_adv = 0.0;
    }

    let sol = sample_solar(i);
    let r_i = rad[i];
    let p_bar = u.thermo1.x;
    let rho_air = clamp(1.225 * p_bar, 0.04, 25.0);
    let cp_air = u.thermo0.y;
    let lv = u.thermo1.z;
    let c_ml = u.ocean0.w;
    let l_fus_vol = u.ocean1.x;
    let freeze_pure_c = u.phys0.x;
    let sea_freeze_c = u.phys0.y;
    let sea_freeze_k = sea_freeze_c + 273.15;
    let subl_only = has_flag(u, 2u);
    let m_scale = u.cfg0.y;
    let offset_rad = u.cfg0.z;

    let ice_frac = clamp(h_adv / 0.50, 0.0, 1.0);
    let cz = clamp(sol.z, 0.0, 1.0);
    let omcz = 1.0 - cz;
    let omcz2 = omcz * omcz;
    let water_albedo = clamp(0.048 + 0.34 * omcz2 * omcz2, 0.048, 0.40);
    let surf_albedo = water_albedo * (1.0 - ice_frac) + 0.76 * ice_frac;

    let sw_abs = max(sol.y, 0.0) * clamp(r_i.q4_flux.z, 0.22, 1.0) * (1.0 - surf_albedo);
    let lw_down = max(r_i.q4_flux.y, 0.1);

    let w0u = s0.u03.x * 0.85;
    let w0v = s0.v03.x * 0.85;
    let wspd = clamp(sqrt(w0u * w0u + w0v * w0v), 2.8, 52.0);
    let t_air_k = clamp(air_pbl_k, 50.0, 520.0);
    let q_air = clamp(s0.t4_q02.y, 0.0, 0.25);
    let q_upwell = sf0.s2.z * 18.0 * (1.0 - ice_frac);

    var new_sst_c: f32 = t_adv;
    var new_ice_m: f32 = h_adv;
    var skin_k: f32 = max(t_adv + 273.15, 50.0);
    var sh_w: f32 = 0.0;
    var lh_w: f32 = 0.0;

    if h_adv > 0.02 {
        let k_cond = 2.05 / (h_adv + 0.14);
        let c_sh = rho_air * cp_air * 0.90e-3 * wspd;
        var ts_k = min(t_air_k, sea_freeze_k);
        for (var it: u32 = 0u; it < 3u; it = it + 1u) {
            let ts2 = ts_k * ts_k;
            let lw_up = 0.97 * SIGMA_SB * ts2 * ts2;
            let f_res = sw_abs + lw_down + offset_rad - lw_up - c_sh * (ts_k - t_air_k) + k_cond * (sea_freeze_k - ts_k);
            let df_dt = -4.0 * 0.97 * SIGMA_SB * ts2 * ts_k - c_sh - k_cond;
            ts_k = clamp(ts_k - f_res / min(df_dt, -1.0), min(60.0, sea_freeze_k + 40.0), sea_freeze_k + 40.0);
        }
        let q_basal = max(t_adv - sea_freeze_c, 0.0) * (c_ml / (14.0 * 86400.0)) + 3.5;
        var dh_m: f32 = 0.0;
        var t_out_c = sea_freeze_c;

        if ts_k > sea_freeze_k + 1.8 {
            skin_k = freeze_pure_c + 273.15;
            let sk2 = skin_k * skin_k;
            let lw_up = 0.97 * SIGMA_SB * sk2 * sk2;
            sh_w = c_sh * (skin_k - t_air_k);
            if !subl_only {
                let qs = q_sat(freeze_pure_c, p_bar, u);
                lh_w = (1.0 - ice_frac * 0.75) * rho_air * lv * 1.1e-3 * wspd * max(qs - q_air, 0.0) * m_scale;
            }
            let q_melt = max(sw_abs + lw_down + offset_rad - lw_up - sh_w - lh_w, 0.0) + q_basal;
            dh_m = -(q_melt * dt_s) / l_fus_vol;
        } else {
            skin_k = min(ts_k, freeze_pure_c + 273.15);
            sh_w = c_sh * (skin_k - t_air_k);
            if !subl_only {
                let qs = q_sat(skin_k - 273.15, p_bar, u);
                lh_w = (1.0 - ice_frac * 0.85) * rho_air * lv * 0.9e-3 * wspd * max(qs - q_air, 0.0) * m_scale;
            }
            let q_cond_out = k_cond * max(sea_freeze_k - skin_k, 0.0);
            dh_m = ((q_cond_out - q_basal) * dt_s) / l_fus_vol;
        }
        var h_new = h_adv + dh_m;
        if h_new < 0.0 {
            let extra_j = (-h_new) * l_fus_vol;
            h_new = 0.0;
            t_out_c = sea_freeze_c + extra_j / c_ml;
        }
        new_sst_c = t_out_c;
        new_ice_m = clamp(h_new, 0.0, 5.0);
    } else {
        let ts_k = clamp(t_adv + 273.15, sea_freeze_k, max(sea_freeze_k, 420.0));
        let ts2 = ts_k * ts_k;
        let lw_up = 0.97 * SIGMA_SB * ts2 * ts2;
        sh_w = rho_air * cp_air * 0.90e-3 * wspd * (ts_k - t_air_k);
        if !subl_only {
            let qs = q_sat(t_adv, p_bar, u);
            let w_wishe = clamp((wspd - 12.0) / 18.0, 0.0, 1.0);
            let t_wishe = clamp((t_adv - (freeze_pure_c + 23.0)) / 6.0, 0.0, 1.0);
            let wishe = w_wishe * t_wishe;
            let lh_cap = 200.0 + 220.0 * wishe;
            lh_w = min(rho_air * lv * 0.82e-3 * (1.0 + 0.45 * wishe) * wspd * max(qs - q_air, 0.0) * m_scale, lh_cap);
        }
        let q_net = sw_abs + lw_down + offset_rad - lw_up - sh_w - lh_w - q_upwell;
        var t_new_c = t_adv + (q_net * dt_s) / c_ml;
        var h_new: f32 = 0.0;
        if t_new_c < sea_freeze_c {
            if solid_floats {
                let deficit_j = (sea_freeze_c - t_new_c) * c_ml;
                h_new = clamp(deficit_j / l_fus_vol, 0.0, 5.0);
            }
            t_new_c = sea_freeze_c;
        }
        new_sst_c = t_new_c;
        new_ice_m = h_new;
        skin_k = max(t_new_c + 273.15, 50.0);
    }

    if has_flag(u, 4u) {
        let f_sea = forcing[i].sea;
        if f_sea.x > 1e-4 {
            let rel_f = min(f_sea.x * clamp(dt_s / (8.0 * 86400.0), 0.08, 1.0), 0.95);
            new_sst_c = new_sst_c * (1.0 - rel_f) + f_sea.y * rel_f;
            if new_sst_c > sea_freeze_c + 1.0 {
                new_ice_m = new_ice_m * max(1.0 - rel_f, 0.0);
            }
        }
    }

    var out_sf = sf0;
    out_sf.s0.x = clamp(new_sst_c, -240.0, 260.0);
    out_sf.s0.y = clamp(new_ice_m, 0.0, 5.0);
    out_sf.s3 = vec4<f32>(
        clamp(skin_k, 45.0, 530.0),
        clamp(sh_w, -220.0, 320.0),
        clamp(lh_w, 0.0, 320.0),
        0.0
    );
    surf_out[i] = out_sf;
}

// =========================================================================
// C3a. Synoptic f_up_mid Smoothing (filters 2*dx A-grid noise on L5+)
// =========================================================================
@compute @workgroup_size(64)
fn smooth_fup_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    aux[i].div34_lp_fup.w = state_in[i].uv4_ps_fup.w;
}

@compute @workgroup_size(64)
fn smooth_fup_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let cnt = st.nb1.z;
    let f0 = aux[i].div34_lp_fup.w;
    if cnt == 0u {
        aux[i].wacc.z = f0;
        return;
    }
    var s: f32 = 0.0;
    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        s = s + aux[get_nb(st, m)].div34_lp_fup.w;
    }
    aux[i].wacc.z = f0 * 0.40 + (s / f32(cnt)) * 0.60;
}

@compute @workgroup_size(64)
fn smooth_fup_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    aux[i].div34_lp_fup.w = aux[i].wacc.z;
}

// =========================================================================
// C3b. Land Surface, Snowpack, Diabatic Heating, Betts-Miller Convection,
//      Stratiform Condensation, 3-Layer Clouds & Dry Convective Adjustment
//      (100% per-cell independent -> updates state_out & surf_out in place!)
// =========================================================================
@compute @workgroup_size(64)
fn step_land_moist(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let sol = sample_solar(i);
    let r_i = rad[i];
    let a_i = aux[i];
    var s = state_out[i];
    var sf = surf_out[i];

    let is_land = sc.geom1.z > 0.5;
    let has_liq = has_flag(u, 0u);
    let has_vf = has_flag(u, 1u);
    let subl_warn = has_flag(u, 2u);
    let has_tf = has_flag(u, 4u);

    let dt_p = u.dts.x;
    let r_d = u.thermo0.x;
    let cp_air = u.thermo0.y;
    let g_eff = u.thermo0.z;
    let inv_cp = 1.0 / cp_air;
    let p_bar = u.thermo1.x;
    let lv = u.thermo1.z;
    let l_fus_water = u.thermo1.w;
    let freeze_c = u.phys0.x;
    let freeze_k = freeze_c + 273.15;
    let m_scale = u.cfg0.y;
    let offset_rad = u.cfg0.z;

    let spk = get_spk_arr(u);
    let ispk = get_ispk_arr(u);
    let air_pbl_k = clamp(s.t03.x * ispk[0], 45.0, 560.0);
    let p_local_pa = max(p_bar * 100000.0 * sc.geom0.z, 400.0);
    let p_local_bar = p_local_pa * 1.0e-5;
    let rho_loc = clamp(p_local_pa / (r_d * air_pbl_k), 0.02, 40.0);
    let w0u = s.u03.x * 0.85;
    let w0v = s.v03.x * 0.85;
    let wspd = clamp(sqrt(w0u * w0u + w0v * w0v), 2.2, 36.0);

    var snow_m = sf.s0.z;
    var soil_w = sf.s1.x;
    var snowmelt_m: f32 = 0.0;
    var t_skin_k: f32 = sf.s3.x;
    var sh_w: f32 = sf.s3.y;
    var lh_w: f32 = sf.s3.z;

    if !is_land && has_liq {
        sf.s0.w = t_skin_k;
    } else {
        let c_land: f32 = 1.35e6;
        let snow_frac_s = clamp(snow_m / 0.14, 0.0, 1.0);
        let bare_alb = select(0.26, clamp(0.30 - 0.15 * soil_w, 0.14, 0.32), has_liq);
        let land_alb = bare_alb * (1.0 - snow_frac_s) + 0.80 * snow_frac_s;
        let sw_abs = max(sol.y, 0.0) * r_i.q4_flux.z * (1.0 - land_alb);
        let lw_dn = r_i.q4_flux.y;
        let ts_prev = sf.s0.w;
        let c_sh = rho_loc * cp_air * 1.35e-3 * wspd;

        var evap_eff: f32 = 0.0;
        if has_liq && !subl_warn {
            let wet = clamp(soil_w, 0.04, 1.0);
            let snow_sub = select(1.0, 0.15, snow_frac_s > 0.2);
            evap_eff = clamp(wet * 0.72 * snow_sub * m_scale, 0.0, 1.0);
        }
        var lh: f32 = 0.0;
        if evap_eff > 1e-4 {
            let qs = q_sat(ts_prev - 273.15, p_local_bar, u);
            lh = min(evap_eff * rho_loc * lv * 1.3e-3 * wspd * max(qs - s.t4_q02.y, 0.0), 220.0);
        }
        let ts2 = ts_prev * ts_prev;
        let lw_up_prev = 0.96 * SIGMA_SB * ts2 * ts2;
        let dlw_dt = 4.0 * 0.96 * SIGMA_SB * ts2 * ts_prev;
        let q_net = sw_abs + lw_dn + offset_rad - lw_up_prev - c_sh * (ts_prev - air_pbl_k) - lh;
        let denom = c_land / dt_p + dlw_dt + c_sh;
        var ts_new = clamp(ts_prev + q_net / denom, 45.0, 520.0);

        if has_liq && snow_m > 1e-4 && ts_new > freeze_k {
            let cap = c_land + (dlw_dt + c_sh) * dt_p;
            let excess_j = (ts_new - freeze_k) * cap;
            let dh_melt = excess_j / l_fus_water;
            if dh_melt >= snow_m {
                snowmelt_m = snow_m;
                let rem_j = (dh_melt - snow_m) * l_fus_water;
                snow_m = 0.0;
                ts_new = clamp(freeze_k + rem_j / cap, 45.0, 520.0);
            } else {
                snowmelt_m = dh_melt;
                snow_m = snow_m - dh_melt;
                ts_new = freeze_k;
            }
        }
        if has_tf {
            let f_sa = forcing[i].sa;
            if f_sa.x > 1e-4 {
                let rel = clamp(f_sa.x * min(dt_p / (1.5 * 86400.0), 0.85), 0.0, 0.95);
                let tgt_k = f_sa.y + 273.15;
                ts_new = ts_new * (1.0 - rel) + tgt_k * rel;
                if ts_new > freeze_k + 1.0 {
                    snow_m = snow_m * max(1.0 - rel, 0.0);
                }
            }
        }
        sh_w = clamp(c_sh * (ts_new - air_pbl_k), -240.0, 340.0);
        lh_w = lh;
        t_skin_k = ts_new;
        sf.s0.w = ts_new;
        sf.s0.x = ts_new - 273.15;
    }

    // Apply radiation + surface sensible heat + forced vertical zone heating
    var tk = get_t_arr(s);
    let rq = array<f32, 5>(r_i.q03.x, r_i.q03.y, r_i.q03.z, r_i.q03.w, r_i.q4_flux.x);
    let wf_z = sc.t_ref4_f.w;
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let layer_mass = max(DSIGMA[k] * p_local_pa / g_eff, 15.0);
        var q_w = rq[k];
        if k == 0u { q_w = q_w + sh_w; }
        if has_vf && (k == 1u || k == 2u) { q_w = q_w + wf_z * 42.0; }
        var t_new = tk[k] + (q_w * inv_cp / layer_mass) * dt_p;
        if k == 4u { t_new = clamp(t_new, u.ocean1.y, u.ocean1.z); }
        tk[k] = clamp(t_new, 45.0, 560.0);
    }

    if has_tf {
        let f_sa = forcing[i].sa;
        if f_sa.z > 1e-4 {
            let rel = clamp(f_sa.z * min(dt_p / (1.5 * 86400.0), 0.85), 0.0, 0.92);
            let tgt0 = (f_sa.w + 273.15) * spk[0];
            tk[0] = tk[0] * (1.0 - rel) + tgt0 * rel;
            tk[1] = tk[1] * (1.0 - rel * 0.5) + (tgt0 * u.dln24_spa.w) * (rel * 0.5);
        }
    }

    var qk = array<f32, 3>(s.t4_q02.y, s.t4_q02.z, s.t4_q02.w);
    var cc = array<f32, 3>(s.cld_pr.x, s.cld_pr.y, s.cld_pr.z);
    var pr_out = s.cld_pr.w;
    var t2m_out: f32 = 0.0;
    var sf_out: f32 = 0.0;
    var hum_out: f32 = 0.0;
    let f_up_syn = a_i.div34_lp_fup.w;

    if has_liq {
        let m0 = max(DSIGMA[0] * p_local_pa / g_eff, 15.0);
        let evap_dq = ((lh_w / lv) / m0) * dt_p;
        qk[0] = clamp(qk[0] + evap_dq, 1e-6, 0.25);

        // 1. Smooth-ramped Betts-Miller deep moist convection
        let qs0 = q_sat(tk[0] - 273.15, p_local_bar * SIGMA[0], u);
        let qs1 = q_sat(tk[1] - 273.15, p_local_bar * SIGMA[1], u);
        let qs2 = q_sat(tk[2] - 273.15, p_local_bar * SIGMA[2], u);
        let rh0 = clamp(qk[0] / max(qs0, 1e-6), 0.0, 1.5);

        let gz1 = r_d * 0.5 * (tk[0] + tk[1]) * log(SIGMA[0] / SIGMA[1]);
        let gz2 = gz1 + r_d * 0.5 * (tk[1] + tk[2]) * log(SIGMA[1] / SIGMA[2]);
        let h0 = cp_air * tk[0] + lv * qk[0];
        let hs1 = cp_air * tk[1] + gz1 + lv * qs1;
        let hs2 = cp_air * tk[2] + gz2 + lv * qs2;
        let cape_proxy = max(h0 - hs1, h0 - hs2);

        let cape_gate = smoothstep_unit(350.0, 2400.0, cape_proxy);
        let rh_gate = smoothstep_unit(0.56, 0.74, rh0);
        var vert_conv_mod: f32 = 1.0;
        if f_up_syn < 0.0 {
            vert_conv_mod = clamp(1.0 - (-f_up_syn * 5.6e5), 0.02, 1.0);
        } else {
            vert_conv_mod = clamp(1.0 + f_up_syn * 2.25e5, 1.0, 2.65);
        }
        let conv_gate = cape_gate * rh_gate * vert_conv_mod;

        var precip_step: f32 = 0.0;
        var conv_precip: f32 = 0.0;
        if conv_gate > 1e-3 && !subl_warn {
            let core_boost = clamp((f_up_syn - 2.0e-6) / 6.0e-6, 0.0, 1.0) * clamp(u.cfg0.x, 0.0, 1.4);
            let tau_h = 8.0 - 3.5 * min(core_boost, 1.0);
            let tau_conv = min(dt_p / (tau_h * 3600.0), 0.48);
            let intensity = (0.18 + 0.82 * clamp(cape_proxy / 6500.0, 0.0, 1.0)) * conv_gate * tau_conv;
            let dq_conv = min(max(qk[0] - 0.56 * qs0, 0.0) * intensity, qk[0] * 0.34);
            if dq_conv > 1e-7 {
                qk[0] = max(qk[0] - dq_conv, 1e-6);
                let dq_det = dq_conv * 0.30;
                let dq_rain = dq_conv * 0.70;
                qk[1] = clamp(qk[1] + dq_det * 0.65 * (DSIGMA[0] / DSIGMA[1]), 1e-6, max(qs1 * 1.15, 1e-6));
                qk[2] = clamp(qk[2] + dq_det * 0.35 * (DSIGMA[0] / DSIGMA[2]), 1e-6, max(qs2 * 1.15, 1e-6));

                let total_lh_j = dq_rain * m0 * lv;
                let hw = array<f32, 3>(0.35, 0.45, 0.20);
                for (var idx: u32 = 0u; idx < 3u; idx = idx + 1u) {
                    let lk = idx + 1u;
                    let ml = DSIGMA[lk] * p_local_pa / g_eff;
                    tk[lk] = clamp(tk[lk] + (total_lh_j * hw[idx]) / (ml * cp_air), 45.0, 560.0);
                }
                conv_precip = min(dq_rain * m0 * (86400.0 / dt_p), 180.0);
                precip_step = precip_step + conv_precip;
            }
        }

        // 2. Time-invariant stratiform condensation across Layers 0, 1, 2 (subsidence raises rh_crit!)
        let subs_rh_boost = clamp((-f_up_syn) * 2.2e4, 0.0, 0.09);
        let rh_crit = array<f32, 3>(
            min(0.91 + subs_rh_boost, 0.985),
            min(0.84 + subs_rh_boost, 0.95),
            min(0.78 + subs_rh_boost * 0.8, 0.92),
        );
        let cond_frac = u.moist0.x;
        let cond_to_hr = u.moist0.y;
        var cond_rate_hr = array<f32, 3>(0.0, 0.0, 0.0);
        for (var k: u32 = 0u; k < 3u; k = k + 1u) {
            let qs = q_sat(tk[k] - 273.15, p_local_bar * SIGMA[k], u);
            let thresh = max(qs * rh_crit[k], 1e-6);
            if qk[k] > thresh {
                let dq = (qk[k] - thresh) * cond_frac;
                qk[k] = max(qk[k] - dq, 1e-6);
                tk[k] = clamp(tk[k] + (lv * inv_cp) * dq, 45.0, 560.0);
                cond_rate_hr[k] = dq * cond_to_hr;
                if !subl_warn {
                    let mk = DSIGMA[k] * p_local_pa / g_eff;
                    precip_step = precip_step + dq * mk * (86400.0 / dt_p);
                }
            }
        }
        precip_step = min(precip_step, 240.0);
        let pr_rel = u.moist0.z;
        pr_out = pr_out * (1.0 - pr_rel) + precip_step * pr_rel;

        t2m_out = clamp(0.35 * t_skin_k + 0.65 * (tk[0] * ispk[0]) - 273.15, -240.0, 260.0);
        sf_out = clamp((freeze_c + 1.5 - t2m_out) / 3.5, 0.0, 1.0);

        if is_land {
            let rain_m = (precip_step * 0.001) * (dt_p / 86400.0);
            if sf_out > 0.05 && rain_m > 0.0 {
                snow_m = min(snow_m + rain_m * sf_out, 6.0);
            }
            let wet_in = min(rain_m * (1.0 - sf_out * 0.65) * 4.0 + snowmelt_m * 3.0, 0.24);
            let dry_out = (lh_w / (lv * 170.0)) * dt_p;
            soil_w = clamp(soil_w + wet_in - dry_out * 0.68, 0.04, 1.0);
        }

        // 3. Prognostic 3-layer cloud deck
        let qs0_n = q_sat(tk[0] - 273.15, p_local_bar * SIGMA[0], u);
        let qs1_n = q_sat(tk[1] - 273.15, p_local_bar * SIGMA[1], u);
        let qs2_n = q_sat(tk[2] - 273.15, p_local_bar * SIGMA[2], u);
        let rh0_n = clamp(qk[0] / max(qs0_n, 1e-6), 0.0, 1.0);
        let rh1_n = clamp(qk[1] / max(qs1_n, 1e-6), 0.0, 1.0);
        let rh2_n = clamp(qk[2] / max(qs2_n, 1e-6), 0.0, 1.0);
        hum_out = rh0_n;

        let subs_clear = clamp(1.0 - max(-f_up_syn * 2.4e5, 0.0), 0.12, 1.0);
        let th0 = tk[0] * ispk[0];
        let th1 = tk[1] * ispk[1];
        var marine_sc: f32 = 0.0;
        if !is_land && sf.s0.y < 0.25 {
            let inv_s = clamp((th1 - th0 - 13.0) / 14.0, 0.0, 1.0);
            marine_sc = clamp(inv_s * clamp((rh0_n - 0.65) / 0.30, 0.0, 1.0) * 0.48 + sf.s2.z * 0.065, 0.0, 0.52);
        }

        let r0p = pow(clamp((rh0_n - 0.70) / 0.27, 0.0, 1.0), 1.85);
        let r1p = pow(clamp((rh1_n - 0.62) / 0.32, 0.0, 1.0), 1.75);
        let r2p = pow(clamp((rh2_n - 0.54) / 0.36, 0.0, 1.0), 1.70);
        let c0_src = clamp((r0p * 0.68 + min(cond_rate_hr[0] * 110.0, 0.55)) * subs_clear + marine_sc, 0.0, 0.92);
        let c1_src = clamp((r1p * 0.72 + min(cond_rate_hr[1] * 170.0, 0.70) + clamp(f_up_syn * 1.5e5, 0.0, 0.65) * rh1_n) * subs_clear, 0.0, 0.95);
        let c2_src = clamp((r2p * 0.62 + clamp(conv_precip / 16.0, 0.0, 0.90) + min(cond_rate_hr[2] * 240.0, 0.68)) * (0.40 + 0.60 * subs_clear), 0.0, 0.96);

        let rel_lm = u.moist0.w;
        let rel_hi = u.ocean0.x;
        cc[0] = cc[0] * (1.0 - rel_lm) + c0_src * rel_lm;
        cc[1] = cc[1] * (1.0 - rel_lm) + c1_src * rel_lm;
        cc[2] = cc[2] * (1.0 - rel_hi) + c2_src * rel_hi;
    } else {
        t2m_out = clamp(0.35 * t_skin_k + 0.65 * (tk[0] * ispk[0]) - 273.15, -240.0, 260.0);
        pr_out = 0.0;
        sf_out = 0.0;
        hum_out = 0.0;
        cc = array<f32, 3>(0.0, 0.0, 0.0);
    }

    // 4. Dry Convective Adjustment (static stability theta_0 <= ... <= theta_4)
    for (var pass_i: u32 = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let th_lo = tk[k] * ispk[k];
            let th_hi = tk[k + 1u] * ispk[k + 1u];
            if th_lo > th_hi {
                let th_mix = (th_lo * DSIGMA[k] + th_hi * DSIGMA[k + 1u]) / (DSIGMA[k] + DSIGMA[k + 1u]);
                tk[k] = clamp(th_mix * spk[k], 45.0, 560.0);
                tk[k + 1u] = clamp(th_mix * spk[k + 1u], 45.0, 560.0);
            }
        }
    }

    let h_scale = r_d * tk[1] / g_eff;
    let vw_out = clamp(f_up_syn * h_scale * 22.0, -4.5, 4.5);

    s.t03 = vec4<f32>(tk[0], tk[1], tk[2], tk[3]);
    s.t4_q02 = vec4<f32>(tk[4], qk[0], qk[1], qk[2]);
    s.cld_pr = vec4<f32>(cc[0], cc[1], cc[2], pr_out);
    s.diag = vec4<f32>(sf_out, hum_out, t2m_out, vw_out);
    state_out[i] = s;

    sf.s0.z = snow_m;
    sf.s1.x = soil_w;
    surf_out[i] = sf;
}

// =========================================================================
// C3c. Horizontal Cloud-Shield Diffusion (state_in -> state_out)
// =========================================================================
@compute @workgroup_size(64)
fn diff_clouds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let s0 = state_in[i];
    let st = stencils[i];
    let cnt = st.nb1.z;
    var out_s = s0;
    if cnt > 0u {
        let inv_c = 1.0 / f32(cnt);
        var sc = vec3<f32>(0.0);
        for (var m: u32 = 0u; m < cnt; m = m + 1u) {
            sc = sc + state_in[get_nb(st, m)].cld_pr.xyz;
        }
        let c_diff = u.mix0.w;
        let c0 = s0.cld_pr.xyz;
        let c_new = clamp(c0 + c_diff * (sc * inv_c - c0), vec3<f32>(0.0), vec3<f32>(0.96));
        out_s.cld_pr = vec4<f32>(c_new.x, c_new.y, c_new.z, s0.cld_pr.w);
    }
    state_out[i] = out_s;
}

// =========================================================================
// C4. Accumulate Surface Wind Stress Vector for Phase D Ocean Gyres
// =========================================================================
@compute @workgroup_size(64)
fn accum_wind(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let s = state_in[i];
    let d_days = u.misc0.w;
    var a = aux[i];
    a.wacc.x = a.wacc.x + (s.u03.x * 0.85) * d_days;
    a.wacc.y = a.wacc.y + (s.v03.x * 0.85) * d_days;
    aux[i] = a;
}
