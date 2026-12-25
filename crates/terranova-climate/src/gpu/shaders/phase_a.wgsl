// Phase A: Split-Explicit Symplectic Gravity-Wave, Coriolis, Mountain Flow-Splitting,
// Continuity & Strictly Monotone Implicit Upwind Potential-Temperature (θ) Vertical Solve.

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> statics: array<StaticCell>;
@group(0) @binding(2) var<storage, read> stencils: array<CellStencil>;
@group(0) @binding(3) var<storage, read> state_in: array<AtmoState>;
@group(0) @binding(4) var<storage, read_write> state_out: array<AtmoState>;
@group(0) @binding(5) var<storage, read_write> aux: array<AuxScratch>;
@group(0) @binding(6) var<storage, read> gstats: array<GlobalStats>;

@compute @workgroup_size(64)
fn eval_phi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let s = state_in[i];
    let sc = statics[i];
    let t = get_t_arr(s);
    let tref = get_tref_arr(sc);
    let dln = get_dln_arr(u);
    let r_d = u.thermo0.x;

    let tp0 = t[0] - tref[0];
    var ph = r_d * tp0 * dln[0];
    var phi = array<f32, 5>(ph, 0.0, 0.0, 0.0, 0.0);
    var prev_tp = tp0;
    for (var k: u32 = 1u; k < 5u; k = k + 1u) {
        let tpk = t[k] - tref[k];
        ph = ph + r_d * (prev_tp + tpk) * dln[k];
        phi[k] = ph;
        prev_tp = tpk;
    }
    var a = aux[i];
    a.phi03 = vec4<f32>(phi[0], phi[1], phi[2], phi[3]);
    a.phi4_div02.x = phi[4];
    aux[i] = a;
}

@compute @workgroup_size(64)
fn step_mom(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let sc = statics[i];
    let s0 = state_in[i];
    let a0 = aux[i];

    let cnt = st.nb1.z;
    let lnps0 = s0.uv4_ps_fup.z;
    let lnf0 = sc.t_ref4_f.z;
    let ph0 = array<f32, 5>(a0.phi03.x, a0.phi03.y, a0.phi03.z, a0.phi03.w, a0.phi4_div02.x);
    let d0 = array<f32, 5>(a0.phi4_div02.y, a0.phi4_div02.z, a0.phi4_div02.w, a0.div34_lp_fup.x, a0.div34_lp_fup.y);
    let has_vf = has_flag(u, 1u);

    var dlnps_x: f32 = 0.0;
    var dlnps_y: f32 = 0.0;
    var dlnf_x: f32 = 0.0;
    var dlnf_y: f32 = 0.0;
    var dph_x = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dph_y = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var ddiv_x = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var ddiv_y = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let w = get_wxy(st, m);
        let dlp = state_in[nbi].uv4_ps_fup.z - lnps0;
        dlnps_x = dlnps_x + w.x * dlp;
        dlnps_y = dlnps_y + w.y * dlp;
        if has_vf {
            let dlf = statics[nbi].t_ref4_f.z - lnf0;
            dlnf_x = dlnf_x + w.x * dlf;
            dlnf_y = dlnf_y + w.y * dlf;
        }
        let an = aux[nbi];
        let phn = array<f32, 5>(an.phi03.x, an.phi03.y, an.phi03.z, an.phi03.w, an.phi4_div02.x);
        let dn = array<f32, 5>(an.phi4_div02.y, an.phi4_div02.z, an.phi4_div02.w, an.div34_lp_fup.x, an.div34_lp_fup.y);
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            let dph = phn[k] - ph0[k];
            dph_x[k] = dph_x[k] + w.x * dph;
            dph_y[k] = dph_y[k] + w.y * dph;
            let dd = dn[k] - d0[k];
            ddiv_x[k] = ddiv_x[k] + w.x * dd;
            ddiv_y[k] = ddiv_y[k] + w.y * dd;
        }
    }

    let dt_gw = u.dts.y;
    let r_d = u.thermo0.x;
    let g_f = u.thermo0.z;
    let oro_s = u.phys0.z;
    let div_nu = u.dyn0.y;
    let f_c = sc.geom0.x;
    let elev_m = sc.geom0.y;
    let pbl_df = sc.geom0.w;
    let gz_x = sc.geom1.x;
    let gz_y = sc.geom1.y;
    let is_land = sc.geom1.z > 0.5;
    let inv_ts = 1.0 / max(sc.t_ref4_f.y, 1.0);
    let swirl = sc.dyn_geo.xy;
    let slope_sq = gz_x * gz_x + gz_y * gz_y;

    let t_arr = get_t_arr(s0);
    let tref = get_tref_arr(sc);
    let u_in = get_u_arr(s0);
    let v_in = get_v_arr(s0);
    var u_o = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var v_o = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);

    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let tk = t_arr[k];
        let tpk = tk - tref[k];
        let oro_pgf = g_f * (tpk * inv_ts) * TOPO_W[k] * min(oro_s, 1.5);
        var vf_w: f32 = 0.0;
        if k == 0u { vf_w = 0.85; }
        else if k == 1u { vf_w = 0.45; }
        else if k == 3u { vf_w = -0.40; }

        var ax = -dph_x[k] - r_d * tk * (dlnps_x + vf_w * dlnf_x) + oro_pgf * gz_x + div_nu * ddiv_x[k];
        var ay = -dph_y[k] - r_d * tk * (dlnps_y + vf_w * dlnf_y) + oro_pgf * gz_y + div_nu * ddiv_y[k];
        var ov_rel: f32 = 0.0;
        var ov_u: f32 = 0.0;
        var ov_v: f32 = 0.0;
        if k <= 1u {
            ax = ax + swirl.x;
            ay = ay + swirl.y;
            if sc.wind_lo.z > 0.0 {
                ov_rel = sc.wind_lo.z;
                ov_u = sc.wind_lo.x;
                ov_v = sc.wind_lo.y;
            } else {
                ax = ax + sc.wind_lo.x;
                ay = ay + sc.wind_lo.y;
            }
        } else if k == 2u || k == 3u {
            if sc.wind_hi.z > 0.0 {
                ov_rel = sc.wind_hi.z;
                ov_u = sc.wind_hi.x;
                ov_v = sc.wind_hi.y;
            } else {
                ax = ax + sc.wind_hi.x;
                ay = ay + sc.wind_hi.y;
            }
        }
        let amag = sqrt(ax * ax + ay * ay);
        if amag > 0.045 {
            let sc_a = 0.045 / amag;
            ax = ax * sc_a;
            ay = ay * sc_a;
        }
        if ov_rel > 0.0 {
            ax = ax + ov_rel * ov_u;
            ay = ay + ov_rel * ov_v;
        }

        let uk = u_in[k];
        let vk = v_in[k];
        let spd = sqrt(uk * uk + vk * vk);
        var r_drag: f32 = 6.8e-6;
        if k == 0u { r_drag = pbl_df * max(spd, 3.5) + 5.8e-6; }
        else if k == 1u { r_drag = 8.5e-7; }
        else if k == 2u { r_drag = 5.5e-7; }
        else if k == 3u { r_drag = 7.5e-7; }
        r_drag = r_drag + ov_rel;

        let f_eff = select(f_c, f_c / (1.0 + 40000.0 * ov_rel), ov_rel > 0.0);
        let a_d = 1.0 + r_drag * dt_gw;
        let b_o = f_eff * dt_gw;
        let ru = uk + dt_gw * ax;
        let rv = vk + dt_gw * ay;
        let inv_det = 1.0 / max(a_d * a_d + b_o * b_o, 1e-12);
        var un = (a_d * ru + b_o * rv) * inv_det;
        var vn = (-b_o * ru + a_d * rv) * inv_det;

        if k <= 1u && is_land && slope_sq > 1e-9 && oro_s > 1e-3 && elev_m > 350.0 {
            let slope = sqrt(slope_sq);
            let up_x = gz_x / slope;
            let up_y = gz_y / slope;
            let v_up = un * up_x + vn * up_y;
            if v_up > 0.0 {
                let lw = select(0.42, 1.0, k == 0u);
                let fr = max(spd, 1.0) / max(0.011 * elev_m * oro_s, 1.0);
                if fr < 1.35 {
                    let block = clamp((1.0 - fr / 1.35) * lw * min(slope * 180.0, 1.0) * min(dt_gw / 7200.0, 0.45), 0.0, 0.40);
                    let tan_x = -up_y;
                    let tan_y = up_x;
                    let v_tan = un * tan_x + vn * tan_y;
                    var t_sign: f32 = select(-1.0, 1.0, f_c >= 0.0);
                    if abs(v_tan) > 0.05 { t_sign = select(-1.0, 1.0, v_tan >= 0.0); }
                    un = un - up_x * v_up * block + tan_x * t_sign * v_up * block * 0.55;
                    vn = vn - up_y * v_up * block + tan_y * t_sign * v_up * block * 0.55;
                }
            }
        }

        var max_spd: f32 = 98.0;
        if k == 0u { max_spd = 56.0; }
        else if k <= 2u { max_spd = 75.0; }
        let nspd = sqrt(un * un + vn * vn);
        if nspd > max_spd {
            let sc_v = max_spd / nspd;
            un = un * sc_v;
            vn = vn * sc_v;
        }
        u_o[k] = un;
        v_o[k] = vn;
    }

    var out_s = s0;
    out_s.u03 = vec4<f32>(u_o[0], u_o[1], u_o[2], u_o[3]);
    out_s.v03 = vec4<f32>(v_o[0], v_o[1], v_o[2], v_o[3]);
    out_s.uv4_ps_fup.x = u_o[4];
    out_s.uv4_ps_fup.y = v_o[4];
    state_out[i] = out_s;
}

@compute @workgroup_size(64)
fn eval_lap1_ps(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let cnt = st.nb1.z;
    var s: f32 = 0.0;
    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        s = s + state_in[get_nb(st, m)].uv4_ps_fup.z;
    }
    let lp = select(0.0, s / f32(cnt) - state_in[i].uv4_ps_fup.z, cnt > 0u);
    aux[i].div34_lp_fup.z = lp;
}

@compute @workgroup_size(64)
fn step_cont(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let sc = statics[i];
    let s0 = state_in[i];
    let cnt = st.nb1.z;
    let u0 = get_u_arr(s0);
    let v0 = get_v_arr(s0);

    var div = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var sum_l1_ps: f32 = 0.0;
    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let w = get_wxy(st, m);
        let r = st.rot[m];
        let sn = state_in[nbi];
        let unb = get_u_arr(sn);
        let vnb = get_v_arr(sn);
        sum_l1_ps = sum_l1_ps + aux[nbi].div34_lp_fup.z;
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            let up = r.x * unb[k] + r.y * vnb[k];
            let vp = r.z * unb[k] + r.w * vnb[k];
            div[k] = div[k] + w.x * (up - u0[k]) + w.y * (vp - v0[k]);
        }
    }

    var m_div: f32 = 0.0;
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        m_div = m_div + DSIGMA[k] * div[k];
    }

    let lap1_i = aux[i].div34_lp_fup.z;
    let l2_ps = select(0.0, sum_l1_ps / f32(cnt) - lap1_i, cnt > 0u);
    let dt_gw = u.dts.y;
    let alpha_baro = u.dyn0.x;
    let ps_lap1_coeff = u.dyn0.w;
    let lnps_old = s0.uv4_ps_fup.z;
    let lnps_new = clamp(lnps_old - dt_gw * alpha_baro * m_div - 0.024 * l2_ps + ps_lap1_coeff * lap1_i, -0.14, 0.14);
    let d_lnps_actual = lnps_new - lnps_old;

    var f_up = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        acc = acc + DSIGMA[k] * (div[k] - m_div);
        f_up[k + 1u] = clamp(-acc, -1.1e-5, 1.1e-5);
    }
    let oro_s = u.phys0.z;
    let oro_res = u.phys0.w;
    var oro_f: f32 = 0.0;
    if sc.geom1.z > 0.5 && oro_s > 1e-3 {
        oro_f = clamp((u0[0] * sc.geom1.x + v0[0] * sc.geom1.y) * 1.8e-5 * oro_s * oro_res, -6.0e-6, 9.0e-6);
    }
    let vf_f = sc.t_ref4_f.w * 5.0e-6;
    f_up[1] = clamp(f_up[1] + oro_f + vf_f * 0.8, -2.0e-5, 2.0e-5);
    f_up[2] = clamp(f_up[2] + oro_f * 0.60 + vf_f, -2.0e-5, 2.0e-5);
    f_up[3] = clamp(f_up[3] + oro_f * 0.20 + vf_f * 0.6, -1.5e-5, 1.5e-5);
    let fup_mid = 0.5 * (f_up[1] + f_up[2]);

    // Strictly monotone 5x5 Implicit Upwind Potential-Temperature (θ) vertical solve
    let tk_in = get_t_arr(s0);
    let spk = get_spk_arr(u);
    let ispk = get_ispk_arr(u);
    var th_in = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        th_in[k] = tk_in[k] * ispk[k];
    }
    var a_tri = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var b_tri = array<f32, 5>(1.0, 1.0, 1.0, 1.0, 1.0);
    var c_tri = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var d_tri = th_in;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let inv_ds = dt_gw / DSIGMA[k];
        if k > 0u && f_up[k] > 0.0 {
            let fl = f_up[k] * inv_ds;
            a_tri[k] = a_tri[k] - fl;
            b_tri[k] = b_tri[k] + fl;
        }
        if k + 1u < 4u && f_up[k + 1u] < 0.0 {
            let fh = (-f_up[k + 1u]) * inv_ds;
            c_tri[k] = c_tri[k] - fh;
            b_tri[k] = b_tri[k] + fh;
        }
    }
    for (var k: u32 = 1u; k < 5u; k = k + 1u) {
        let w = a_tri[k] / b_tri[k - 1u];
        b_tri[k] = b_tri[k] - w * c_tri[k - 1u];
        d_tri[k] = d_tri[k] - w * d_tri[k - 1u];
    }
    var th_sol = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    th_sol[4] = d_tri[4] / b_tri[4];
    for (var ki: i32 = 3; ki >= 0; ki = ki - 1) {
        let k = u32(ki);
        th_sol[k] = (d_tri[k] - c_tri[k] * th_sol[k + 1u]) / b_tri[k];
    }
    let kappa = u.thermo0.w;
    var t_o = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        t_o[k] = clamp(th_sol[k] * spk[k] + kappa * tk_in[k] * d_lnps_actual, 45.0, 560.0);
    }

    var out_s = s0;
    out_s.uv4_ps_fup.z = lnps_new;
    out_s.uv4_ps_fup.w = fup_mid;
    out_s.t03 = vec4<f32>(t_o[0], t_o[1], t_o[2], t_o[3]);
    out_s.t4_q02.x = t_o[4];
    state_out[i] = out_s;

    var a_o = aux[i];
    a_o.phi4_div02 = vec4<f32>(a_o.phi4_div02.x, div[0], div[1], div[2]);
    a_o.div34_lp_fup.x = div[3];
    a_o.div34_lp_fup.y = div[4];
    aux[i] = a_o;
}

@compute @workgroup_size(64)
fn apply_mass_fix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let mean_lnps = gstats[0].r0.x;
    state_out[i].uv4_ps_fup.z = clamp(state_out[i].uv4_ps_fup.z - mean_lnps, -0.14, 0.14);
}
