// Exact GPU Parallel Reduction for Global Atmospheric Mass & Layer/Column Enthalpy Conservation.
// Computes area-weighted [mean_lnps, mean_t_col, mean_t0, mean_t1] and [mean_t2, mean_t3, mean_t4, 0]
// entirely in VRAM with zero CPU-GPU stalls!

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> statics: array<StaticCell>;
@group(0) @binding(2) var<storage, read> state_in: array<AtmoState>;
@group(0) @binding(3) var<storage, read_write> partials: array<GlobalStats>;
@group(0) @binding(4) var<storage, read_write> gstats: array<GlobalStats>;

var<workgroup> sh0: array<vec4<f32>, 64>;
var<workgroup> sh1: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn reduce_pass1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let i = cell_index(gid, u);
    let n = u.counts_flags.x;
    var v0 = vec4<f32>(0.0);
    var v1 = vec4<f32>(0.0);
    if i < n {
        let s = state_in[i];
        let aw = statics[i].geom1.w;
        let t0 = s.t03.x;
        let t1 = s.t03.y;
        let t2 = s.t03.z;
        let t3 = s.t03.w;
        let t4 = s.t4_q02.x;
        let tcol = DSIGMA[0] * t0 + DSIGMA[1] * t1 + DSIGMA[2] * t2 + DSIGMA[3] * t3 + DSIGMA[4] * t4;
        // Mean ln_ps uses unweighted 1/N (matching CPU exactly); enthalpy uses exact spherical area_w!
        v0 = vec4<f32>(s.uv4_ps_fup.z / f32(n), aw * tcol, aw * t0, aw * t1);
        v1 = vec4<f32>(aw * t2, aw * t3, aw * t4, 0.0);
    }
    sh0[lid.x] = v0;
    sh1[lid.x] = v1;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if lid.x < stride {
            sh0[lid.x] = sh0[lid.x] + sh0[lid.x + stride];
            sh1[lid.x] = sh1[lid.x] + sh1[lid.x + stride];
        }
        workgroupBarrier();
    }

    if lid.x == 0u {
        var gs: GlobalStats;
        gs.r0 = sh0[0];
        gs.r1 = sh1[0];
        let wid_flat = wid.y * u.reduce_meta.z + wid.x;
        partials[wid_flat] = gs;
    }
}

@compute @workgroup_size(64)
fn reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {
    let wg_cnt = u.reduce_meta.x;
    let dst_slot = u.reduce_meta.y; // 0 = current, 1 = before B1, 2 = before Phase A
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var idx = lid.x;
    while idx < wg_cnt {
        acc0 = acc0 + partials[idx].r0;
        acc1 = acc1 + partials[idx].r1;
        idx = idx + 64u;
    }
    sh0[lid.x] = acc0;
    sh1[lid.x] = acc1;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if lid.x < stride {
            sh0[lid.x] = sh0[lid.x] + sh0[lid.x + stride];
            sh1[lid.x] = sh1[lid.x] + sh1[lid.x + stride];
        }
        workgroupBarrier();
    }

    if lid.x == 0u {
        var gs: GlobalStats;
        gs.r0 = sh0[0];
        gs.r1 = sh1[0];
        gstats[dst_slot] = gs;
    }
}
