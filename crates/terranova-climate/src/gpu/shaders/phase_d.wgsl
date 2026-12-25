// Phase D: Coupled 1.5-Layer Reduced-Gravity Shallow-Water Spherical Ocean Gyres,
// Coastal & Equatorial Ekman Upwelling, and Surface Ekman Wind-Drift Velocity Composition.
// Uses only 5 storage buffers -> 100% compatible with every AMD, NVIDIA, Intel & Metal GPU.

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> statics: array<StaticCell>;
@group(0) @binding(2) var<storage, read> stencils: array<CellStencil>;
@group(0) @binding(3) var<storage, read_write> aux: array<AuxScratch>;
@group(0) @binding(4) var<storage, read> surf_in: array<SurfaceState>;
@group(0) @binding(5) var<storage, read_write> surf_out: array<SurfaceState>;

fn compute_wind_tau(i: u32, ice_m: f32, wind_scale: f32) -> vec2<f32> {
    let rho_air = clamp(1.225 * u.thermo1.x, 0.05, 25.0);
    let inv_d = u.misc0.z;
    let w = aux[i].wacc.xy * inv_d;
    let ice_frac = clamp(ice_m / 0.55, 0.0, 1.0);
    let ice_drag = 1.0 - 0.72 * ice_frac;
    let spd = min(sqrt(w.x * w.x + w.y * w.y), 34.0);
    let fac = rho_air * 1.5e-3 * spd * ice_drag * wind_scale;
    return w * fac;
}

// D1. Forward Shallow-Water Momentum Update (semi-implicit Coriolis + Munk viscosity + coastal slip)
@compute @workgroup_size(64)
fn ocean_sw_mom(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let sf0 = surf_in[i];
    var out_sf = sf0;
    if sc.geom1.z > 0.5 {
        out_sf.s1.z = 0.0;
        out_sf.s1.w = 0.0;
        surf_out[i] = out_sf;
        return;
    }

    let st = stencils[i];
    let cnt = st.nb1.z;
    let eta0 = sf0.s1.y;
    let u0 = sf0.s1.z;
    let v0 = sf0.s1.w;

    var deta_x: f32 = 0.0;
    var deta_y: f32 = 0.0;
    var su: f32 = 0.0;
    var sv: f32 = 0.0;

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let w = get_wxy(st, m);
        let r = st.rot[m];
        if statics[nbi].geom1.z <= 0.5 {
            let sfn = surf_in[nbi];
            let de = sfn.s1.y - eta0;
            deta_x = deta_x + w.x * de;
            deta_y = deta_y + w.y * de;
            let un = sfn.s1.z;
            let vn = sfn.s1.w;
            su = su + (r.x * un + r.y * vn);
            sv = sv + (r.z * un + r.w * vn);
        } else {
            su = su + u0 * 0.35;
            sv = sv + v0 * 0.35;
        }
    }

    var lap_u: f32 = 0.0;
    var lap_v: f32 = 0.0;
    if cnt > 0u {
        let inv_c = 1.0 / f32(cnt);
        lap_u = (su * inv_c - u0) * sc.dyn_geo.z;
        lap_v = (sv * inv_c - v0) * sc.dyn_geo.z;
    }

    let tau = compute_wind_tau(i, sf0.s0.y, sc.coast.w);
    let dt = u.ocean1.y;
    let r_drag = u.ocean1.z;
    let a_h = u.ocean1.w;
    let g_prime = u.ocean2.y;
    let inv_rho_h = u.ocean2.z;

    var ax = -g_prime * deta_x + tau.x * inv_rho_h + a_h * lap_u;
    var ay = -g_prime * deta_y + tau.y * inv_rho_h + a_h * lap_v;
    let oc_ov_rel = sc.ocean_f.z;
    if oc_ov_rel > 0.0 {
        ax = ax + oc_ov_rel * sc.ocean_f.x;
        ay = ay + oc_ov_rel * sc.ocean_f.y;
    } else {
        ax = ax + sc.ocean_f.x;
        ay = ay + sc.ocean_f.y;
    }

    let f_raw = sc.geom0.x;
    let f_cor = select(f_raw, f_raw / (1.0 + 400000.0 * oc_ov_rel), oc_ov_rel > 0.0);
    let a_diag = 1.0 + (r_drag + oc_ov_rel) * dt;
    let b_off = f_cor * dt;
    let rhs_u = u0 + dt * ax;
    let rhs_v = v0 + dt * ay;
    let det = max(a_diag * a_diag + b_off * b_off, 1e-12);
    var u_new = (a_diag * rhs_u + b_off * rhs_v) / det;
    var v_new = (-b_off * rhs_u + a_diag * rhs_v) / det;

    if sc.coast.z > 0.5 {
        let nx = sc.coast.x;
        let ny = sc.coast.y;
        let vn = u_new * nx + v_new * ny;
        u_new = u_new - vn * nx;
        v_new = v_new - vn * ny;
    }

    let spd = sqrt(u_new * u_new + v_new * v_new);
    if spd > 2.2 {
        let s = 2.2 / spd;
        u_new = u_new * s;
        v_new = v_new * s;
    }
    out_sf.s1.z = u_new;
    out_sf.s1.w = v_new;
    surf_out[i] = out_sf;
}

// D2. Symplectic Backward Continuity Update for Thermocline / SSH Height `eta`
@compute @workgroup_size(64)
fn ocean_sw_eta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let sf0 = surf_in[i];
    var out_sf = sf0;
    if sc.geom1.z > 0.5 {
        out_sf.s1.y = 0.0;
        surf_out[i] = out_sf;
        return;
    }

    let st = stencils[i];
    let cnt = st.nb1.z;
    let u0 = sf0.s1.z;
    let v0 = sf0.s1.w;
    let eta0 = sf0.s1.y;

    var div: f32 = 0.0;
    var sum_eta: f32 = 0.0;
    var oc_cnt: f32 = 0.0;

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let w = get_wxy(st, m);
        let r = st.rot[m];
        if statics[nbi].geom1.z <= 0.5 {
            let sfn = surf_in[nbi];
            let up = r.x * sfn.s1.z + r.y * sfn.s1.w;
            let vp = r.z * sfn.s1.z + r.w * sfn.s1.w;
            div = div + w.x * (up - u0) + w.y * (vp - v0);
            sum_eta = sum_eta + sfn.s1.y;
            oc_cnt = oc_cnt + 1.0;
        } else {
            div = div + w.x * (0.0 - u0) + w.y * (0.0 - v0);
        }
    }

    let lap_eta = select(0.0, (sum_eta / oc_cnt - eta0) * sc.dyn_geo.z, oc_cnt > 0.5);
    let dt = u.ocean1.y;
    let eta_diff = u.ocean2.x;
    let h_layer = u.ocean2.w;
    let next_e = eta0 * (1.0 - dt / (450.0 * 86400.0)) - dt * h_layer * div + dt * eta_diff * lap_eta;
    out_sf.s1.y = clamp(next_e, -65.0, 65.0);
    surf_out[i] = out_sf;
}

// D3. Coastal & Equatorial Ekman Upwelling (raw -> surf_out.s2.z)
@compute @workgroup_size(64)
fn ocean_upwell_raw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let sf0 = surf_in[i];
    var out_sf = sf0;
    if sc.geom1.z > 0.5 {
        out_sf.s2.z = 0.0;
        surf_out[i] = out_sf;
        return;
    }

    let tau = compute_wind_tau(i, sf0.s0.y, sc.coast.w);
    let omega_abs = abs(u.misc0.x);
    let rho_liq = u.ocean0.y;
    let f_cor = sc.geom0.x;
    var cool: f32 = 0.0;

    if sc.coast.z > 0.5 && omega_abs > 1e-6 {
        let off_e = -sc.coast.x;
        let off_n = -sc.coast.y;
        let f_sign = select(-1.0, 1.0, f_cor >= 0.0);
        let f_eff = max(abs(f_cor), 2.0e-5) * f_sign;
        let ek_e = tau.y / (rho_liq * f_eff);
        let ek_n = -tau.x / (rho_liq * f_eff);
        let offshore_flux = max(ek_e * off_e + ek_n * off_n, 0.0);
        cool = cool + clamp(offshore_flux * 4.8, 0.0, 6.0);
    }

    let lat_deg = abs(sc.dyn_geo.w) * 57.29578;
    if lat_deg < 7.0 && omega_abs > 1e-5 {
        let eq_env = (1.0 - lat_deg / 7.0) * (1.0 - lat_deg / 7.0);
        let trade_west = max(-tau.x, 0.0);
        cool = cool + clamp(trade_west * 12.0 * eq_env, 0.0, 2.6);
    }

    out_sf.s2.z = clamp(cool, 0.0, 6.5);
    surf_out[i] = out_sf;
}

// D4. 1-Ring Offshore Upwelling Plume Diffusion + Surface Ekman Drift Compose + Zero Wind Accum
@compute @workgroup_size(64)
fn ocean_upwell_diff_and_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }

    let sc = statics[i];
    let sf0 = surf_in[i];
    var out_sf = sf0;

    if sc.geom1.z > 0.5 {
        out_sf.s2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        surf_out[i] = out_sf;
        aux[i].wacc.x = 0.0;
        aux[i].wacc.y = 0.0;
        return;
    }

    // 1-ring offshore upwelling diffusion
    let st = stencils[i];
    let cnt = st.nb1.z;
    var s_upw = sf0.s2.z * 2.2;
    var w_upw: f32 = 2.2;
    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        if statics[nbi].geom1.z <= 0.5 {
            s_upw = s_upw + surf_in[nbi].s2.z * 0.7;
            w_upw = w_upw + 0.7;
        }
    }
    let upw_final = clamp(s_upw / w_upw, 0.0, 6.5);

    // Surface Ekman wind-drift composition (35 deg right in NH / left in SH)
    let inv_d = u.misc0.z;
    let w = aux[i].wacc.xy * inv_d;
    let ice_damp = 1.0 - 0.65 * clamp(sf0.s0.y / 0.55, 0.0, 1.0);
    let f_cor = sc.geom0.x;
    var ek_ang: f32 = 0.0;
    if abs(f_cor) >= 1e-6 {
        ek_ang = select(0.61086524, -0.61086524, f_cor > 0.0); // +/- 35 deg in radians
    }
    let ce = cos(ek_ang);
    let se = sin(ek_ang);
    let ek_scale = sc.ocean_f.w;
    let u_ek = 0.011 * ice_damp * ek_scale * (w.x * ce - w.y * se);
    let v_ek = 0.011 * ice_damp * ek_scale * (w.x * se + w.y * ce);

    var u_s = sf0.s1.z * 1.15 + u_ek;
    var v_s = sf0.s1.w * 1.15 + v_ek;
    let spd = sqrt(u_s * u_s + v_s * v_s);
    if spd > 2.0 {
        let sc_v = 2.0 / spd;
        u_s = u_s * sc_v;
        v_s = v_s * sc_v;
    }

    out_sf.s2 = vec4<f32>(u_s, v_s, upw_final, 0.0);
    surf_out[i] = out_sf;

    // Reset wind accumulator cleanly for next ~2.5-day ocean window
    aux[i].wacc.x = 0.0;
    aux[i].wacc.y = 0.0;
}
