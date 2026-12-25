// Phase B: Monotone-Bounded Wicker-Skamarock RK3 Covariant Horizontal Advection,
// Per-Layer Enthalpy Conservation, Vertical PBL/Moisture Mixing, and 4th-Order Biharmonic Diffusion.

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> statics: array<StaticCell>;
@group(0) @binding(2) var<storage, read> stencils: array<CellStencil>;
@group(0) @binding(3) var<storage, read> state_in: array<AtmoState>;
@group(0) @binding(4) var<storage, read_write> state_out: array<AtmoState>;
@group(0) @binding(5) var<storage, read> state_base: array<AtmoState>;
@group(0) @binding(6) var<storage, read_write> lap: array<LapScratch>;
@group(0) @binding(7) var<storage, read> gstats: array<GlobalStats>;

@compute @workgroup_size(64)
fn rk3_stage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let sc = statics[i];
    let s0 = state_in[i];
    let sb = state_base[i];
    let cnt = st.nb1.z;
    let has_liq = has_flag(u, 0u);
    let dt_rk = u.dts.z;

    let u0 = get_u_arr(s0);
    let v0 = get_v_arr(s0);
    let ub = get_u_arr(sb);
    let vb = get_v_arr(sb);
    let t0 = get_t_arr(s0);
    let tb = get_t_arr(sb);
    let tref0 = get_tref_arr(sc);

    var tp0 = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var tpb = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var tp_min = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var tp_max = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        tp0[k] = t0[k] - tref0[k];
        tpb[k] = tb[k] - tref0[k];
        tp_min[k] = tpb[k];
        tp_max[k] = tpb[k];
    }

    let q0 = array<f32, 3>(s0.t4_q02.y, s0.t4_q02.z, s0.t4_q02.w);
    let qb = array<f32, 3>(sb.t4_q02.y, sb.t4_q02.z, sb.t4_q02.w);
    let c0 = array<f32, 3>(s0.cld_pr.x, s0.cld_pr.y, s0.cld_pr.z);
    let cb = array<f32, 3>(sb.cld_pr.x, sb.cld_pr.y, sb.cld_pr.z);
    var q_min = qb;
    var q_max = qb;
    var c_min = cb;
    var c_max = cb;

    var du_x = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var du_y = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dv_x = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dv_y = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dtp_x = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dtp_y = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var dq_x = array<f32, 3>(0.0, 0.0, 0.0);
    var dq_y = array<f32, 3>(0.0, 0.0, 0.0);
    var dc_x = array<f32, 3>(0.0, 0.0, 0.0);
    var dc_y = array<f32, 3>(0.0, 0.0, 0.0);

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let w = get_wxy(st, m);
        let r = st.rot[m];
        let sn = state_in[nbi];
        let sbn = state_base[nbi];
        let trefn = get_tref_arr(statics[nbi]);
        let unb = get_u_arr(sn);
        let vnb = get_v_arr(sn);
        let tnb = get_t_arr(sn);
        let tbnb = get_t_arr(sbn);

        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            let up = r.x * unb[k] + r.y * vnb[k];
            let vp = r.z * unb[k] + r.w * vnb[k];
            du_x[k] = du_x[k] + w.x * (up - u0[k]);
            du_y[k] = du_y[k] + w.y * (up - u0[k]);
            dv_x[k] = dv_x[k] + w.x * (vp - v0[k]);
            dv_y[k] = dv_y[k] + w.y * (vp - v0[k]);

            let tpn = tnb[k] - trefn[k];
            let dtp = tpn - tp0[k];
            dtp_x[k] = dtp_x[k] + w.x * dtp;
            dtp_y[k] = dtp_y[k] + w.y * dtp;
            let tpbn = tbnb[k] - trefn[k];
            tp_min[k] = min(tp_min[k], tpbn);
            tp_max[k] = max(tp_max[k], tpbn);
        }
        if has_liq {
            let qnb = array<f32, 3>(sn.t4_q02.y, sn.t4_q02.z, sn.t4_q02.w);
            let qbnb = array<f32, 3>(sbn.t4_q02.y, sbn.t4_q02.z, sbn.t4_q02.w);
            let cnb = array<f32, 3>(sn.cld_pr.x, sn.cld_pr.y, sn.cld_pr.z);
            let cbnb = array<f32, 3>(sbn.cld_pr.x, sbn.cld_pr.y, sbn.cld_pr.z);
            for (var k: u32 = 0u; k < 3u; k = k + 1u) {
                let dq = qnb[k] - q0[k];
                dq_x[k] = dq_x[k] + w.x * dq;
                dq_y[k] = dq_y[k] + w.y * dq;
                q_min[k] = min(q_min[k], qbnb[k]);
                q_max[k] = max(q_max[k], qbnb[k]);
                let dc = cnb[k] - c0[k];
                dc_x[k] = dc_x[k] + w.x * dc;
                dc_y[k] = dc_y[k] + w.y * dc;
                c_min[k] = min(c_min[k], cbnb[k]);
                c_max[k] = max(c_max[k], cbnb[k]);
            }
        }
    }

    var u_o = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var v_o = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var t_o = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let uk = u0[k];
        let vk = v0[k];
        var max_spd: f32 = 98.0;
        if k == 0u { max_spd = 56.0; }
        else if k <= 2u { max_spd = 75.0; }
        var un = ub[k] - dt_rk * (uk * du_x[k] + vk * du_y[k]);
        var vn = vb[k] - dt_rk * (uk * dv_x[k] + vk * dv_y[k]);
        let spd = sqrt(un * un + vn * vn);
        if spd > max_spd {
            let sc_v = max_spd / spd;
            un = un * sc_v;
            vn = vn * sc_v;
        }
        u_o[k] = un;
        v_o[k] = vn;
        let tp_lo = tp_min[k];
        let tp_hi = max(tp_max[k], tp_lo);
        let tpn = clamp(tpb[k] - dt_rk * (uk * dtp_x[k] + vk * dtp_y[k]), tp_lo, tp_hi);
        t_o[k] = clamp(tref0[k] + tpn, 45.0, 560.0);
    }

    var q_o = array<f32, 3>(0.0, 0.0, 0.0);
    var c_o = array<f32, 3>(0.0, 0.0, 0.0);
    if has_liq {
        for (var k: u32 = 0u; k < 3u; k = k + 1u) {
            let uk = u0[k];
            let vk = v0[k];
            let q_lo = clamp(q_min[k], 1e-6, 0.25);
            let q_hi = clamp(q_max[k], q_lo, 0.25);
            q_o[k] = clamp(qb[k] - dt_rk * (uk * dq_x[k] + vk * dq_y[k]), q_lo, q_hi);
            let ck = select(k, 3u, k == 2u);
            let uck = u0[ck];
            let vck = v0[ck];
            let c_lo = clamp(c_min[k], 0.0, 0.98);
            let c_hi = clamp(c_max[k], c_lo, 0.98);
            c_o[k] = clamp(cb[k] - dt_rk * (uck * dc_x[k] + vck * dc_y[k]), c_lo, c_hi);
        }
    }

    var out_s = s0;
    out_s.u03 = vec4<f32>(u_o[0], u_o[1], u_o[2], u_o[3]);
    out_s.v03 = vec4<f32>(v_o[0], v_o[1], v_o[2], v_o[3]);
    out_s.uv4_ps_fup.x = u_o[4];
    out_s.uv4_ps_fup.y = v_o[4];
    out_s.t03 = vec4<f32>(t_o[0], t_o[1], t_o[2], t_o[3]);
    out_s.t4_q02 = vec4<f32>(t_o[4], q_o[0], q_o[1], q_o[2]);
    out_s.cld_pr = vec4<f32>(c_o[0], c_o[1], c_o[2], s0.cld_pr.w);
    state_out[i] = out_s;
}

@compute @workgroup_size(64)
fn apply_layer_t_fix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    // gstats[1] = before B1, gstats[0] = after B1
    let e0 = gstats[0].r0.z - gstats[1].r0.z;
    let e1 = gstats[0].r0.w - gstats[1].r0.w;
    let e2 = gstats[0].r1.x - gstats[1].r1.x;
    let e3 = gstats[0].r1.y - gstats[1].r1.y;
    let e4 = gstats[0].r1.z - gstats[1].r1.z;
    var s = state_out[i];
    s.t03 = clamp(s.t03 - vec4<f32>(e0, e1, e2, e3), vec4<f32>(45.0), vec4<f32>(560.0));
    s.t4_q02.x = clamp(s.t4_q02.x - e4, 45.0, 560.0);
    state_out[i] = s;
}

@compute @workgroup_size(64)
fn step_b2_vmix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    var s = state_out[i];
    let pbl_mix = u.mix0.y;
    let q_mix = u.mix0.z;
    let dt_p = u.dts.x;
    let ds01 = DSIGMA[0] / DSIGMA[1];

    let du01 = (s.u03.y - s.u03.x) * pbl_mix;
    let dv01 = (s.v03.y - s.v03.x) * pbl_mix;
    s.u03.x = s.u03.x + du01;
    s.u03.y = s.u03.y - du01 * ds01;
    s.v03.x = s.v03.x + dv01;
    s.v03.y = s.v03.y - dv01 * ds01;

    if has_flag(u, 0u) {
        let f_up = s.uv4_ps_fup.w;
        var q0 = s.t4_q02.y;
        var q1 = s.t4_q02.z;
        var q2 = s.t4_q02.w;
        if f_up > 0.0 {
            let flx01 = min(f_up * dt_p / DSIGMA[1], 0.45);
            let flx12 = min(f_up * 0.75 * dt_p / DSIGMA[2], 0.45);
            q1 = max(q1 + flx01 * (q0 - q1), 1e-6);
            q2 = max(q2 + flx12 * (q1 - q2), 1e-6);
        } else if f_up < 0.0 {
            let fdn = -f_up;
            let flx21 = min(fdn * 0.75 * dt_p / DSIGMA[1], 0.45);
            let flx10 = min(fdn * dt_p / DSIGMA[0], 0.45);
            q1 = max(q1 + flx21 * (q2 - q1), 1e-6);
            q0 = max(q0 + flx10 * (q1 - q0), 1e-6);
        }
        let dq01 = (q0 - q1) * q_mix;
        q0 = max(q0 - dq01, 1e-6);
        q1 = max(q1 + dq01 * ds01, 1e-6);
        s.t4_q02.y = q0;
        s.t4_q02.z = q1;
        s.t4_q02.w = q2;
    }
    state_out[i] = s;
}

@compute @workgroup_size(64)
fn step_b3_p1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let s0 = state_in[i];
    let tref0 = get_tref_arr(statics[i]);
    let cnt = st.nb1.z;
    let inv_c = 1.0 / f32(max(cnt, 1u));

    var su = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var sv = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var stp = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var sps: f32 = 0.0;

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let r = st.rot[m];
        let sn = state_in[nbi];
        let trefn = get_tref_arr(statics[nbi]);
        let unb = get_u_arr(sn);
        let vnb = get_v_arr(sn);
        let tnb = get_t_arr(sn);
        sps = sps + sn.uv4_ps_fup.z;
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            su[k] = su[k] + r.x * unb[k] + r.y * vnb[k];
            sv[k] = sv[k] + r.z * unb[k] + r.w * vnb[k];
            stp[k] = stp[k] + (tnb[k] - trefn[k]);
        }
    }

    let u0 = get_u_arr(s0);
    let v0 = get_v_arr(s0);
    let t0 = get_t_arr(s0);
    var out_l: LapScratch;
    out_l.lu03 = vec4<f32>(su[0] * inv_c - u0[0], su[1] * inv_c - u0[1], su[2] * inv_c - u0[2], su[3] * inv_c - u0[3]);
    out_l.lv03 = vec4<f32>(sv[0] * inv_c - v0[0], sv[1] * inv_c - v0[1], sv[2] * inv_c - v0[2], sv[3] * inv_c - v0[3]);
    out_l.ltp03 = vec4<f32>(
        stp[0] * inv_c - (t0[0] - tref0[0]),
        stp[1] * inv_c - (t0[1] - tref0[1]),
        stp[2] * inv_c - (t0[2] - tref0[2]),
        stp[3] * inv_c - (t0[3] - tref0[3])
    );
    out_l.l4_ps = vec4<f32>(
        su[4] * inv_c - u0[4],
        sv[4] * inv_c - v0[4],
        stp[4] * inv_c - (t0[4] - tref0[4]),
        sps * inv_c - s0.uv4_ps_fup.z
    );
    lap[i] = out_l;
}

@compute @workgroup_size(64)
fn step_b3_p2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    let st = stencils[i];
    let s0 = state_in[i];
    let l0 = lap[i];
    let cnt = st.nb1.z;
    let inv_c = 1.0 / f32(max(cnt, 1u));
    let biharm = u.dyn0.z;
    let syn_act = u.cfg0.x;

    var su = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var sv = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var stp = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    var sps: f32 = 0.0;

    for (var m: u32 = 0u; m < cnt; m = m + 1u) {
        let nbi = get_nb(st, m);
        let r = st.rot[m];
        let ln = lap[nbi];
        let lu = array<f32, 5>(ln.lu03.x, ln.lu03.y, ln.lu03.z, ln.lu03.w, ln.l4_ps.x);
        let lv = array<f32, 5>(ln.lv03.x, ln.lv03.y, ln.lv03.z, ln.lv03.w, ln.l4_ps.y);
        let ltp = array<f32, 5>(ln.ltp03.x, ln.ltp03.y, ln.ltp03.z, ln.ltp03.w, ln.l4_ps.z);
        sps = sps + ln.l4_ps.w;
        for (var k: u32 = 0u; k < 5u; k = k + 1u) {
            su[k] = su[k] + r.x * lu[k] + r.y * lv[k];
            sv[k] = sv[k] + r.z * lu[k] + r.w * lv[k];
            stp[k] = stp[k] + ltp[k];
        }
    }

    let lu0 = array<f32, 5>(l0.lu03.x, l0.lu03.y, l0.lu03.z, l0.lu03.w, l0.l4_ps.x);
    let lv0 = array<f32, 5>(l0.lv03.x, l0.lv03.y, l0.lv03.z, l0.lv03.w, l0.l4_ps.y);
    let ltp0 = array<f32, 5>(l0.ltp03.x, l0.ltp03.y, l0.ltp03.z, l0.ltp03.w, l0.l4_ps.z);
    let u0 = get_u_arr(s0);
    let v0 = get_v_arr(s0);
    let t0 = get_t_arr(s0);

    var u_o = u0;
    var v_o = v0;
    var t_o = t0;
    let calm_extra = select(0.0, 0.015, syn_act < 0.08);
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let l2_u = su[k] * inv_c - lu0[k];
        let l2_v = sv[k] * inv_c - lv0[k];
        let l2_tp = stp[k] * inv_c - ltp0[k];
        let spd = sqrt(u0[k] * u0[k] + v0[k] * v0[k]);
        let smag = select(0.0, min((spd - 50.0) / 140.0, 0.055), spd > 50.0) + calm_extra;
        u_o[k] = u0[k] + smag * lu0[k] - biharm * l2_u;
        v_o[k] = v0[k] + smag * lv0[k] - biharm * l2_v;
        t_o[k] = clamp(t0[k] - biharm * l2_tp, 45.0, 560.0);
    }

    var out_s = s0;
    let l2_ps = sps * inv_c - l0.l4_ps.w;
    out_s.u03 = vec4<f32>(u_o[0], u_o[1], u_o[2], u_o[3]);
    out_s.v03 = vec4<f32>(v_o[0], v_o[1], v_o[2], v_o[3]);
    out_s.uv4_ps_fup.x = u_o[4];
    out_s.uv4_ps_fup.y = v_o[4];
    out_s.uv4_ps_fup.z = clamp(s0.uv4_ps_fup.z - biharm * 0.65 * l2_ps, -0.14, 0.14);
    out_s.t03 = vec4<f32>(t_o[0], t_o[1], t_o[2], t_o[3]);
    out_s.t4_q02.x = t_o[4];
    state_out[i] = out_s;
}

@compute @workgroup_size(64)
fn apply_col_t_fix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = cell_index(gid, u);
    if i >= u.counts_flags.x { return; }
    // gstats[2] = before Phase A, gstats[0] = after Phase B3
    let err = gstats[0].r0.y - gstats[2].r0.y;
    var s = state_out[i];
    s.t03 = clamp(s.t03 - vec4<f32>(err), vec4<f32>(45.0), vec4<f32>(560.0));
    s.t4_q02.x = clamp(s.t4_q02.x - err, 45.0, 560.0);
    state_out[i] = s;
}
