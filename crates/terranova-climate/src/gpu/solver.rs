//! High-performance `wgpu` WGSL Compute Solver for the 5-Layer Primitive-Equation GCM +
//! 1.5-Layer Shallow-Water Ocean + Sea-Ice Cryosphere.
//!
//! Architecture:
//! - Persistent VRAM ping-pong buffers (`state_a/b`, `surf_a/b`, `aux`, `rad`, `lap`, `gstats`).
//! - Dynamic-offset uniform ring buffer so 8–24 full physics steps submit in ONE `CommandEncoder`
//!   with zero CPU-GPU sync stalls while staying well under Windows' 2s DX12/Vulkan TDR timeout.
//! - Zero `BindGroup` allocations inside the simulation loop; every pipeline uses <= 8 storage buffers.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytemuck::{cast_slice, bytes_of};
use rayon::prelude::*;
use terranova_core::{
    GeodesicMesh, OrbitalSystem, PlanetParams, PlanetTerrain, evaluate_instant_solar,
};

use crate::forcing::evaluate_layer_temp_forcing;
use crate::state::{ClimateKeyframe, ClimateProgressTracker, ClimateSimConfig, WeatherCheckpoint};
use crate::{ClimateForcingConfig, TempSourceLayer};

use super::buffers::{
    AtmoStateGpu, AuxScratchGpu, CellStencilGpu, GlobalStatsGpu, LapScratchGpu, RadStateGpu,
    SimUniformsGpu, SolarSampleGpu, StaticCellGpu, SurfaceStateGpu, TempForcingGpu, WG_SIZE,
};
use super::device::GpuComputeContext;

const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
const PHASE_A_WGSL: &str = include_str!("shaders/phase_a.wgsl");
const PHASE_B_WGSL: &str = include_str!("shaders/phase_b.wgsl");
const PHASE_C_WGSL: &str = include_str!("shaders/phase_c.wgsl");
const PHASE_D_WGSL: &str = include_str!("shaders/phase_d.wgsl");
const REDUCE_WGSL: &str = include_str!("shaders/reduce.wgsl");

const SOLAR_BINS: usize = 24;
const RING_MAX_SLOTS: usize = 4096;

/// Complete host-prepared initial conditions & physical parameters for a GPU GCM run.
pub struct GpuRunInput<'a> {
    pub ctx: Arc<GpuComputeContext>,
    pub sim_mesh: &'a GeodesicMesh,
    pub sim_terrain: &'a PlanetTerrain,
    pub params: &'a PlanetParams,
    pub orbit: &'a OrbitalSystem,
    pub forcing_cfg: &'a ClimateForcingConfig,
    pub sim_cfg: &'a ClimateSimConfig,
    pub run_lvl: u8,
    pub record_times: &'a [(f64, bool)],
    pub first_record_day: f64,
    pub spinup_days: f64,
    pub static_cells: &'a [StaticCellGpu],
    pub stencils: &'a [CellStencilGpu],
    /// Length `(SOLAR_BINS + 1) * n`: bins `0..24` are static seasonal bins, bin `24` is scratch for direct diurnal mode.
    pub solar_bins_flat: &'a [SolarSampleGpu],
    pub init_atmo: &'a [AtmoStateGpu],
    pub init_surf: &'a [SurfaceStateGpu],
    pub v_forcing_p_delta: &'a [f32],
    pub elev_m: &'a [f32],
    pub gamma_ref: f32,
    pub p_hpa_base: f32,
    pub ocean_first_jump_done: bool,
    pub has_temp_sources: bool,
    pub base_uniforms: SimUniformsGpu,
    pub dt_phys_target_s: f64,
    pub dt_gw_max_s: f64,
    pub f_up_smooth_passes: usize,
    pub div_damp_nu: f32,
    pub dx_m: f32,
    pub progress: Option<&'a ClimateProgressTracker>,
}

fn align_up(value: usize, align: usize) -> usize {
    ((value + align - 1) / align) * align
}

fn bgl_uniform_dyn(binding: u32, min_bytes: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(min_bytes as u64),
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_storage_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra_usage,
        mapped_at_creation: false,
    })
}

fn make_storage_buf_init(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u8],
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buf = make_storage_buf(device, label, data.len() as u64, extra_usage);
    if !data.is_empty() {
        queue.write_buffer(&buf, 0, data);
    }
    buf
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Helper for building a dynamic-offset uniform ring batch.
struct UniformRing {
    stride: usize,
    data: Vec<u8>,
    count: usize,
}

impl UniformRing {
    fn new(stride: usize) -> Self {
        Self {
            stride,
            data: Vec::with_capacity(stride * 256),
            count: 0,
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.count = 0;
    }

    fn push(&mut self, u: &SimUniformsGpu) -> u32 {
        let offset = (self.count * self.stride) as u32;
        let start = self.data.len();
        self.data.resize(start + self.stride, 0u8);
        let src = bytes_of(u);
        self.data[start..start + src.len()].copy_from_slice(src);
        self.count += 1;
        offset
    }
}

/// Synchronously reads back a GPU storage buffer into a host `Vec<T>` via a persistent staging buffer.
fn readback_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src_buf: &wgpu::Buffer,
    staging_buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, String> {
    let byte_len = (count * std::mem::size_of::<T>()) as u64;
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("terranova_readback_enc"),
    });
    enc.copy_buffer_to_buffer(src_buf, 0, staging_buf, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let slice = staging_buf.slice(0..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("GPU readback channel failed: {e}"))?
        .map_err(|e| format!("GPU buffer map failed: {e:?}"))?;

    let out = {
        let view = slice
            .get_mapped_range()
            .map_err(|e| format!("GPU get_mapped_range failed: {e:?}"))?;
        cast_slice::<u8, T>(&view).to_vec()
    };
    staging_buf.unmap();
    Ok(out)
}

/// Runs the full coupled 5-Layer Primitive-Equation GCM + 1.5-Layer Shallow-Water Ocean on GPU.
pub fn run_gpu_gcm_streaming<F: FnMut(ClimateKeyframe)>(
    inp: GpuRunInput<'_>,
    mut on_frame: F,
) -> Result<(WeatherCheckpoint, bool), String> {
    let ctx = &inp.ctx;
    let device = &ctx.device;
    let queue = &ctx.queue;
    let n = inp.sim_mesh.cell_count();
    let wg_cells = (n as u32 + WG_SIZE - 1) / WG_SIZE;
    // 2D workgroup dispatch: stays 1D (wg_cells, 1) for L3-L9 and transparently wraps >65,535 workgroups for L10!
    let (wg_x, wg_y) = if wg_cells <= 65_535 {
        (wg_cells.max(1), 1u32)
    } else {
        let wx = 4096u32;
        (wx, (wg_cells + wx - 1) / wx)
    };
    let wg_total = wg_x * wg_y;
    let has_liquid = inp.params.has_surface_liquid();

    // High-VRAM mode keeps all 24 seasonal solar bins resident in VRAM (L4–L8, and L9 on GPUs with >=1.1 GB binding).
    // Low-VRAM Compute Mode (or automatic fallback when full 25-bin solar exceeds binding limit) streams only the 2 active bins!
    let stencil_bytes = (n * std::mem::size_of::<CellStencilGpu>()) as u64;
    let full_solar_bytes = (inp.solar_bins_flat.len() * std::mem::size_of::<SolarSampleGpu>()) as u64;
    let max_bind = ctx.max_storage_buffer_binding_size;
    let use_2bin_solar = inp.sim_cfg.low_vram_mode || full_solar_bytes > max_bind;
    let solar_bytes = if use_2bin_solar {
        (3 * n * std::mem::size_of::<SolarSampleGpu>()) as u64
    } else {
        full_solar_bytes
    };
    if stencil_bytes > max_bind || solar_bytes > max_bind {
        return Err(format!(
            "Mesh L{} buffers ({} MB) exceed GPU storage binding limit ({} MB)",
            inp.run_lvl,
            stencil_bytes.max(solar_bytes) / (1024 * 1024),
            max_bind / (1024 * 1024)
        ));
    }

    // -----------------------------------------------------------------------
    // 1. Compile WGSL Compute Modules
    // -----------------------------------------------------------------------
    let make_mod = |label: &str, body: &str| {
        let src = format!("{COMMON_WGSL}\n{body}");
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        })
    };
    let mod_a = make_mod("gcm_phase_a", PHASE_A_WGSL);
    let mod_b = make_mod("gcm_phase_b", PHASE_B_WGSL);
    let mod_c = make_mod("gcm_phase_c", PHASE_C_WGSL);
    let mod_d = make_mod("gcm_phase_d", PHASE_D_WGSL);
    let mod_r = make_mod("gcm_reduce", REDUCE_WGSL);

    // -----------------------------------------------------------------------
    // 2. Allocate Persistent VRAM Buffers & Dynamic Uniform Ring
    // -----------------------------------------------------------------------
    let uniform_size = std::mem::size_of::<SimUniformsGpu>();
    let u_align = device
        .limits()
        .min_uniform_buffer_offset_alignment
        .max(256) as usize;
    let u_stride = align_up(uniform_size, u_align);
    let uniform_ring_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gcm_uniform_ring"),
        size: (u_stride * RING_MAX_SLOTS) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let static_buf = make_storage_buf_init(
        device,
        queue,
        "gcm_statics",
        cast_slice(inp.static_cells),
        wgpu::BufferUsages::empty(),
    );
    let stencil_buf = make_storage_buf_init(
        device,
        queue,
        "gcm_stencils",
        cast_slice(inp.stencils),
        wgpu::BufferUsages::empty(),
    );
    let solar_buf = if use_2bin_solar {
        make_storage_buf(
            device,
            "gcm_solar_bins_2bin",
            solar_bytes,
            wgpu::BufferUsages::empty(),
        )
    } else {
        make_storage_buf_init(
            device,
            queue,
            "gcm_solar_bins",
            cast_slice(inp.solar_bins_flat),
            wgpu::BufferUsages::empty(),
        )
    };
    let zero_forcing = vec![TempForcingGpu::default(); n];
    let forcing_buf = make_storage_buf_init(
        device,
        queue,
        "gcm_forcing",
        cast_slice(&zero_forcing),
        wgpu::BufferUsages::empty(),
    );

    let state_bytes = (n * std::mem::size_of::<AtmoStateGpu>()) as u64;
    let surf_bytes = (n * std::mem::size_of::<SurfaceStateGpu>()) as u64;

    let state_bufs = [
        make_storage_buf_init(
            device,
            queue,
            "gcm_state_a",
            cast_slice(inp.init_atmo),
            wgpu::BufferUsages::COPY_SRC,
        ),
        make_storage_buf_init(
            device,
            queue,
            "gcm_state_b",
            cast_slice(inp.init_atmo),
            wgpu::BufferUsages::COPY_SRC,
        ),
    ];
    let state_base_buf = make_storage_buf(
        device,
        "gcm_state_base",
        state_bytes,
        wgpu::BufferUsages::empty(),
    );
    let surf_bufs = [
        make_storage_buf_init(
            device,
            queue,
            "gcm_surf_a",
            cast_slice(inp.init_surf),
            wgpu::BufferUsages::COPY_SRC,
        ),
        make_storage_buf_init(
            device,
            queue,
            "gcm_surf_b",
            cast_slice(inp.init_surf),
            wgpu::BufferUsages::COPY_SRC,
        ),
    ];

    let rad_buf = make_storage_buf(
        device,
        "gcm_rad",
        (n * std::mem::size_of::<RadStateGpu>()) as u64,
        wgpu::BufferUsages::empty(),
    );
    let aux_buf = make_storage_buf(
        device,
        "gcm_aux",
        (n * std::mem::size_of::<AuxScratchGpu>()) as u64,
        wgpu::BufferUsages::empty(),
    );
    let lap_buf = make_storage_buf(
        device,
        "gcm_lap",
        (n * std::mem::size_of::<LapScratchGpu>()) as u64,
        wgpu::BufferUsages::empty(),
    );
    let partials_buf = make_storage_buf(
        device,
        "gcm_partials",
        (wg_total as usize * std::mem::size_of::<GlobalStatsGpu>()) as u64,
        wgpu::BufferUsages::empty(),
    );
    let gstats_buf = make_storage_buf(
        device,
        "gcm_gstats",
        (4 * std::mem::size_of::<GlobalStatsGpu>()) as u64,
        wgpu::BufferUsages::empty(),
    );

    let staging_atmo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gcm_staging_atmo"),
        size: state_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let staging_surf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gcm_staging_surf"),
        size: surf_bytes.max(16),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // -----------------------------------------------------------------------
    // 3. Explicit BindGroupLayouts (every pipeline <= 8 storage buffers!)
    // -----------------------------------------------------------------------
    let bgl_a = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_phase_a"),
        entries: &[
            bgl_uniform_dyn(0, uniform_size),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
            bgl_storage(6, true),
        ],
    });
    let bgl_b = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_phase_b"),
        entries: &[
            bgl_uniform_dyn(0, uniform_size),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, true),
            bgl_storage(6, false),
            bgl_storage(7, true),
        ],
    });
    let bgl_r = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_reduce"),
        entries: &[
            bgl_uniform_dyn(0, uniform_size),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ],
    });
    // Phase C split into 3 tiny layouts (each <= 8 storage buffers total!):
    let bgl_c0_ocean = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_c0_ocean"),
        entries: &[
            bgl_uniform_dyn(0, uniform_size),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
        ],
    });
    let bgl_c1_ocean = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_c1_ocean"),
        entries: &[
            bgl_storage(0, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ],
    });
    let bgl_c0_land = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_c0_land"),
        entries: &[
            bgl_uniform_dyn(0, uniform_size),
            bgl_storage(1, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
        ],
    });
    let bgl_c1_land = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_c1_land"),
        entries: &[
            bgl_storage(1, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ],
    });
    let bgl_c0_util = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_c0_util"),
        entries: &[bgl_uniform_dyn(0, uniform_size), bgl_storage(2, true)],
    });
    let bgl_c1_util = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_c1_util"),
        entries: &[
            bgl_storage(0, true),
            bgl_storage(1, false),
            bgl_storage(5, false),
        ],
    });
    let bgl_d = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl_phase_d"),
        entries: &[
            bgl_uniform_dyn(0, uniform_size),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ],
    });

    // Pipeline layouts
    let pl_a = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_a"),
        bind_group_layouts: &[Some(&bgl_a)],
        immediate_size: 0,
    });
    let pl_b = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_b"),
        bind_group_layouts: &[Some(&bgl_b)],
        immediate_size: 0,
    });
    let pl_r = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_r"),
        bind_group_layouts: &[Some(&bgl_r)],
        immediate_size: 0,
    });
    let pl_c_ocean = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_c_ocean"),
        bind_group_layouts: &[Some(&bgl_c0_ocean), Some(&bgl_c1_ocean)],
        immediate_size: 0,
    });
    let pl_c_land = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_c_land"),
        bind_group_layouts: &[Some(&bgl_c0_land), Some(&bgl_c1_land)],
        immediate_size: 0,
    });
    let pl_c_util = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_c_util"),
        bind_group_layouts: &[Some(&bgl_c0_util), Some(&bgl_c1_util)],
        immediate_size: 0,
    });
    let pl_d = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_d"),
        bind_group_layouts: &[Some(&bgl_d)],
        immediate_size: 0,
    });

    // Compute pipelines
    let p_eval_phi = make_pipeline(device, &pl_a, &mod_a, "eval_phi");
    let p_step_mom = make_pipeline(device, &pl_a, &mod_a, "step_mom");
    let p_eval_lap1_ps = make_pipeline(device, &pl_a, &mod_a, "eval_lap1_ps");
    let p_step_cont = make_pipeline(device, &pl_a, &mod_a, "step_cont");
    let p_mass_fix = make_pipeline(device, &pl_a, &mod_a, "apply_mass_fix");

    let p_rk3 = make_pipeline(device, &pl_b, &mod_b, "rk3_stage");
    let p_layer_t_fix = make_pipeline(device, &pl_b, &mod_b, "apply_layer_t_fix");
    let p_b2_vmix = make_pipeline(device, &pl_b, &mod_b, "step_b2_vmix");
    let p_b3_p1 = make_pipeline(device, &pl_b, &mod_b, "step_b3_p1");
    let p_b3_p2 = make_pipeline(device, &pl_b, &mod_b, "step_b3_p2");
    let p_col_t_fix = make_pipeline(device, &pl_b, &mod_b, "apply_col_t_fix");

    let p_red1 = make_pipeline(device, &pl_r, &mod_r, "reduce_pass1");
    let p_red2 = make_pipeline(device, &pl_r, &mod_r, "reduce_pass2");

    let p_rad = make_pipeline(device, &pl_c_ocean, &mod_c, "step_radiation");
    let p_oc_ml = make_pipeline(device, &pl_c_ocean, &mod_c, "step_ocean_ml");
    let p_land = make_pipeline(device, &pl_c_land, &mod_c, "step_land_moist");
    let p_fup_init = make_pipeline(device, &pl_c_util, &mod_c, "smooth_fup_init");
    let p_fup_step = make_pipeline(device, &pl_c_util, &mod_c, "smooth_fup_step");
    let p_fup_copy = make_pipeline(device, &pl_c_util, &mod_c, "smooth_fup_copy");
    let p_diff_cld = make_pipeline(device, &pl_c_util, &mod_c, "diff_clouds");
    let p_acc_wind = make_pipeline(device, &pl_c_util, &mod_c, "accum_wind");

    let p_oc_mom = make_pipeline(device, &pl_d, &mod_d, "ocean_sw_mom");
    let p_oc_eta = make_pipeline(device, &pl_d, &mod_d, "ocean_sw_eta");
    let p_oc_upw_raw = make_pipeline(device, &pl_d, &mod_d, "ocean_upwell_raw");
    let p_oc_upw_comp = make_pipeline(device, &pl_d, &mod_d, "ocean_upwell_diff_and_compose");

    // -----------------------------------------------------------------------
    // 4. Pre-Build All Ping-Pong BindGroups Once (Zero Per-Step Allocations!)
    // -----------------------------------------------------------------------
    let u_binding = || {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &uniform_ring_buf,
            offset: 0,
            size: NonZeroU64::new(uniform_size as u64),
        })
    };

    let bg_a: [wgpu::BindGroup; 2] = std::array::from_fn(|cur| {
        let other = 1 - cur;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_a"),
            layout: &bgl_a,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: static_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: stencil_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: state_bufs[cur].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: state_bufs[other].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: aux_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: gstats_buf.as_entire_binding() },
            ],
        })
    });

    let bg_b: [wgpu::BindGroup; 2] = std::array::from_fn(|cur| {
        let other = 1 - cur;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_b"),
            layout: &bgl_b,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: static_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: stencil_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: state_bufs[cur].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: state_bufs[other].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: state_base_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: lap_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: gstats_buf.as_entire_binding() },
            ],
        })
    });

    let bg_r: [wgpu::BindGroup; 2] = std::array::from_fn(|cur| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_r"),
            layout: &bgl_r,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: static_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: state_bufs[cur].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: gstats_buf.as_entire_binding() },
            ],
        })
    });

    let bg_c0_ocean = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_c0_ocean"),
        layout: &bgl_c0_ocean,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: static_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: stencil_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: solar_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: forcing_buf.as_entire_binding() },
        ],
    });
    let bg_c1_ocean: [[wgpu::BindGroup; 2]; 2] = std::array::from_fn(|scur| {
        std::array::from_fn(|fcur| {
            let fother = 1 - fcur;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_c1_ocean"),
                layout: &bgl_c1_ocean,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: state_bufs[scur].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: surf_bufs[fcur].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: surf_bufs[fother].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: rad_buf.as_entire_binding() },
                ],
            })
        })
    });

    let bg_c0_land = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_c0_land"),
        layout: &bgl_c0_land,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: static_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: solar_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: forcing_buf.as_entire_binding() },
        ],
    });
    let bg_c1_land: [[wgpu::BindGroup; 2]; 2] = std::array::from_fn(|scur| {
        std::array::from_fn(|fcur| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_c1_land"),
                layout: &bgl_c1_land,
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: state_bufs[scur].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: surf_bufs[fcur].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: rad_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: aux_buf.as_entire_binding() },
                ],
            })
        })
    });

    let bg_c0_util = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_c0_util"),
        layout: &bgl_c0_util,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: stencil_buf.as_entire_binding() },
        ],
    });
    let bg_c1_util: [wgpu::BindGroup; 2] = std::array::from_fn(|scur| {
        let sother = 1 - scur;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_c1_util"),
            layout: &bgl_c1_util,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: state_bufs[scur].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: state_bufs[sother].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: aux_buf.as_entire_binding() },
            ],
        })
    });

    let bg_d: [wgpu::BindGroup; 2] = std::array::from_fn(|fcur| {
        let fother = 1 - fcur;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_d"),
            layout: &bgl_d,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: static_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: stencil_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: aux_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: surf_bufs[fcur].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: surf_bufs[fother].as_entire_binding() },
            ],
        })
    });

    // -----------------------------------------------------------------------
    // 5. Time-Stepping State & TDR-Safe Micro-Batch Recorder
    // -----------------------------------------------------------------------
    let yr_days = inp.params.year_length_earth_days.max(1.0);
    let day_len_earth_days = (inp.params.day_length_hours / 24.0).max(1.0 / 24.0);
    let r_m = (inp.params.radius_km().max(1.0) * 1000.0) as f32;
    let omega_abs = inp.base_uniforms.misc0[0].abs();
    let beta_eq = (2.0 * omega_abs / r_m).max(1e-13);
    let oc_c_wave = (inp.base_uniforms.ocean2[1] * inp.base_uniforms.ocean2[3])
        .sqrt()
        .max(0.5);
    let oc_dt_max = (0.24 * inp.dx_m / oc_c_wave).clamp(300.0, 14_400.0) as f64;
    let oc_r_drag = (0.16 * beta_eq * inp.dx_m).clamp(8.0e-7, 3.0e-5);
    let oc_a_h_target = (0.09 * beta_eq * inp.dx_m * inp.dx_m * inp.dx_m).max(8.0e2);

    let max_batch_steps: usize = if n >= 600_000 {
        1
    } else if n >= 150_000 {
        3
    } else if n >= 35_000 {
        8
    } else if n >= 8_000 {
        16
    } else {
        28
    };

    let mut state_cur: usize = 0;
    let mut surf_cur: usize = 0;
    let mut sim_clock_day = inp.first_record_day - inp.spinup_days;
    let mut ocean_ml_accum_s = 0.0_f64;
    let mut rad_accum_s = 0.0_f64;
    let mut wind_accum_days = 0.0_f64;
    let mut ocean_first_jump_done = inp.ocean_first_jump_done;
    let mut last_forcing_day = f64::NEG_INFINITY;
    let mut phys_steps_done: u32 = 0;
    let mut frames_emitted: u32 = 0;
    let mut cancelled = false;

    let mut ring = UniformRing::new(u_stride);
    let mut pending_enc: Option<wgpu::CommandEncoder> = None;
    let mut batch_steps: usize = 0;

    let flush_batch = |pending_enc: &mut Option<wgpu::CommandEncoder>,
                       ring: &mut UniformRing,
                       batch_steps: &mut usize,
                       phys_steps_done: u32,
                       sim_clock_day: f64| {
        if let Some(enc) = pending_enc.take() {
            if !ring.data.is_empty() {
                queue.write_buffer(&uniform_ring_buf, 0, &ring.data);
            }
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            ring.clear();
            *batch_steps = 0;
            if let Some(pg) = inp.progress {
                pg.steps_done.store(phys_steps_done, Ordering::Relaxed);
                pg.current_day_x10
                    .store((sim_clock_day.max(0.0) * 10.0) as u32, Ordering::Relaxed);
            }
        }
    };

    let dispatch_1bg = |enc: &mut wgpu::CommandEncoder,
                        pipe: &wgpu::ComputePipeline,
                        bg0: &wgpu::BindGroup,
                        dyn_off: u32,
                        wx: u32,
                        wy: u32| {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg0, &[dyn_off]);
        pass.dispatch_workgroups(wx, wy, 1);
    };

    let dispatch_2bg = |enc: &mut wgpu::CommandEncoder,
                        pipe: &wgpu::ComputePipeline,
                        bg0: &wgpu::BindGroup,
                        dyn_off: u32,
                        bg1: &wgpu::BindGroup,
                        wx: u32,
                        wy: u32| {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg0, &[dyn_off]);
        pass.set_bind_group(1, bg1, &[]);
        pass.dispatch_workgroups(wx, wy, 1);
    };

    let mut next_record_idx = 0usize;
    let mut forcing_host = vec![TempForcingGpu::default(); n];
    let mut diurnal_host = vec![SolarSampleGpu::default(); n];
    let mut sw_toa_cur = vec![0.0_f32; n];
    let mut loaded_solar_pair: (usize, usize) = (usize::MAX, usize::MAX);
    let solar_bin_bytes = (n * std::mem::size_of::<SolarSampleGpu>()) as u64;

    while next_record_idx < inp.record_times.len() {
        if inp.progress.is_some_and(|p| p.is_cancelled()) {
            cancelled = true;
            break;
        }

        let (target_day, use_diurnal_instant) = inp.record_times[next_record_idx];
        let is_spinup_leg = sim_clock_day < inp.first_record_day - 1e-6;
        let leg_end_day = if is_spinup_leg {
            inp.first_record_day
        } else {
            target_day
        };
        if !is_spinup_leg {
            if let Some(pg) = inp.progress {
                pg.recording_phase.store(true, Ordering::Relaxed);
            }
        }

        let delta_days = (leg_end_day - sim_clock_day).max(0.0);
        let n_phys = if delta_days > 1e-6 {
            ((delta_days * 86_400.0) / inp.dt_phys_target_s)
                .ceil()
                .max(1.0) as usize
        } else {
            0
        };
        let dt_phys_s = if n_phys > 0 {
            (delta_days * 86_400.0) / n_phys as f64
        } else {
            0.0
        };
        let dt_phys_f = dt_phys_s as f32;
        let n_gw = if n_phys > 0 {
            (dt_phys_s / inp.dt_gw_max_s).ceil().clamp(1.0, 64.0) as usize
        } else {
            0
        };
        let dt_gw = if n_gw > 0 {
            (dt_phys_s / n_gw as f64) as f32
        } else {
            0.0
        };
        // CFL-safe adaptive RK3 substep count sized for peak ~90 m/s subtropical & forced jets (<= 1.05 CFL < 1.73 RK3 limit!)
        let n_rk = if n_phys > 0 {
            ((dt_phys_f * 90.0) / (1.05 * inp.dx_m))
                .ceil()
                .clamp(1.0, 4.0) as usize
        } else {
            1
        };
        let dt_rk_step = dt_phys_f / (n_rk as f32);

        let div_cfl = (inp.div_damp_nu * dt_gw / (inp.dx_m * inp.dx_m)).min(0.18);
        let div_nu_eff = div_cfl * inp.dx_m * inp.dx_m / dt_gw.max(1.0);
        let biharm_step = (inp.base_uniforms.dyn0[2]
            * (dt_phys_f / inp.dt_phys_target_s as f32).clamp(0.10, 1.15))
        .clamp(0.008, 0.15);
        let pbl_mix = (dt_phys_f / (1.35 * 86_400.0)).min(0.28);
        let q_mix = (dt_phys_f / (1.5 * 86_400.0)).min(0.25);
        let c_diff = (0.16 * (dt_phys_f / 3600.0)).clamp(0.025, 0.22);
        let cond_frac = (1.0 - (-dt_phys_s / 3600.0).exp()).clamp(0.06, 0.78) as f32;
        let cond_to_hr = (3600.0 / dt_phys_f.max(60.0)).clamp(0.25, 24.0);
        let pr_rel = (dt_phys_f / 7200.0).clamp(0.05, 0.65);
        let rel_lm = (dt_phys_f / (10.0 * 3600.0)).clamp(0.005, 0.60);
        let rel_hi = (dt_phys_f / (18.0 * 3600.0)).clamp(0.004, 0.45);
        let d_days_f = (dt_phys_s / 86_400.0) as f32;

        for _pstep in 0..n_phys {
            if batch_steps == 0 && inp.progress.is_some_and(|p| p.is_cancelled()) {
                cancelled = true;
                break;
            }
            sim_clock_day += dt_phys_s / 86_400.0;
            let yf = (sim_clock_day / yr_days).rem_euclid(1.0);
            let df = (sim_clock_day / day_len_earth_days).rem_euclid(1.0);

            let direct_diurnal =
                use_diurnal_instant && !is_spinup_leg && !inp.params.tidally_locked;
            let need_forcing_upload =
                inp.has_temp_sources && (sim_clock_day - last_forcing_day).abs() >= 0.99;

            let pos = yf * SOLAR_BINS as f64;
            let b0 = (pos.floor() as usize) % SOLAR_BINS;
            let b1 = (b0 + 1) % SOLAR_BINS;
            let ft = (pos - pos.floor()) as f32;
            let need_2bin_upload = use_2bin_solar && !direct_diurnal && loaded_solar_pair != (b0, b1);

            // Flush any queued GPU batch before uploading host-side dynamic buffers (`forcing`, `diurnal`, or 2-bin solar)
            if direct_diurnal || need_forcing_upload || need_2bin_upload || ring.count + 24 >= RING_MAX_SLOTS {
                flush_batch(
                    &mut pending_enc,
                    &mut ring,
                    &mut batch_steps,
                    phys_steps_done,
                    sim_clock_day,
                );
            }

            if need_2bin_upload {
                let s0 = &inp.solar_bins_flat[b0 * n..(b0 + 1) * n];
                let s1 = &inp.solar_bins_flat[b1 * n..(b1 + 1) * n];
                queue.write_buffer(&solar_buf, 0, cast_slice(s0));
                queue.write_buffer(&solar_buf, solar_bin_bytes, cast_slice(s1));
                loaded_solar_pair = (b0, b1);
            }

            if direct_diurnal {
                diurnal_host.par_iter_mut().enumerate().for_each(|(i, out)| {
                    let u = inp.sim_mesh.pos_dvec3(i);
                    let inst = evaluate_instant_solar(u, inp.params, inp.orbit, yf, df);
                    let cz = inst.primary_elevation_deg.to_radians().sin().max(0.0) as f32;
                    out.v = [
                        inst.net_flux_w_m2 as f32,
                        inst.surface_sw_flux_w_m2 as f32,
                        cz,
                        0.0,
                    ];
                });
                let diurnal_slot = if use_2bin_solar { 2u64 } else { SOLAR_BINS as u64 };
                queue.write_buffer(&solar_buf, diurnal_slot * solar_bin_bytes, cast_slice(&diurnal_host));
            }

            if need_forcing_upload {
                last_forcing_day = sim_clock_day;
                let yr_off = inp.sim_cfg.multi_year_offset + (sim_clock_day / yr_days).floor();
                let (sfw, sft) = evaluate_layer_temp_forcing(
                    inp.sim_mesh,
                    inp.params,
                    inp.forcing_cfg,
                    TempSourceLayer::Surface,
                    yf,
                    yr_off,
                );
                let (afw, aft) = evaluate_layer_temp_forcing(
                    inp.sim_mesh,
                    inp.params,
                    inp.forcing_cfg,
                    TempSourceLayer::Air,
                    yf,
                    yr_off,
                );
                let (sefw, seft) = evaluate_layer_temp_forcing(
                    inp.sim_mesh,
                    inp.params,
                    inp.forcing_cfg,
                    TempSourceLayer::Sea,
                    yf,
                    yr_off,
                );
                for i in 0..n {
                    forcing_host[i] = TempForcingGpu {
                        sa: [sfw[i], sft[i], afw[i], aft[i]],
                        sea: [sefw[i], seft[i], 0.0, 0.0],
                    };
                }
                queue.write_buffer(&forcing_buf, 0, cast_slice(&forcing_host));
            }

            // Build per-step SimUniformsGpu
            let mut u_step = inp.base_uniforms;
            u_step.counts_flags[1] = if use_2bin_solar { 0 } else { b0 as u32 };
            u_step.counts_flags[2] = if use_2bin_solar { 1 } else { b1 as u32 };
            if direct_diurnal {
                u_step.counts_flags[3] |= 1u32 << 5;
            } else {
                u_step.counts_flags[3] &= !(1u32 << 5);
            }
            if use_2bin_solar {
                u_step.counts_flags[3] |= 1u32 << 6;
            } else {
                u_step.counts_flags[3] &= !(1u32 << 6);
            }
            u_step.dts[0] = dt_phys_f;
            u_step.dts[1] = dt_gw;
            u_step.dyn0[1] = div_nu_eff;
            u_step.dyn0[2] = biharm_step;
            u_step.mix0 = [ft, pbl_mix, q_mix, c_diff];
            u_step.moist0 = [cond_frac, cond_to_hr, pr_rel, rel_lm];
            u_step.ocean0[0] = rel_hi;
            u_step.misc0[3] = d_days_f;
            u_step.reduce_meta[0] = wg_total;
            u_step.reduce_meta[2] = wg_x;

            // Determine C1 radiation, C2 ocean ML, and Phase D triggers
            rad_accum_s += dt_phys_s;
            let update_rad =
                rad_accum_s >= 21_000.0 || phys_steps_done == 0 || direct_diurnal;
            if update_rad {
                rad_accum_s = 0.0;
            }

            let mut update_ocean_ml = false;
            if has_liquid {
                ocean_ml_accum_s += dt_phys_s;
                if ocean_ml_accum_s >= 28_000.0 || phys_steps_done == 0 {
                    update_ocean_ml = true;
                    u_step.dts[3] = ocean_ml_accum_s as f32;
                    ocean_ml_accum_s = 0.0;
                }
            }

            let mut run_ocean_sw = false;
            let mut oc_n_sub: usize = 0;
            if has_liquid {
                wind_accum_days += dt_phys_s / 86_400.0;
                let ocean_interval = if is_spinup_leg { 4.0 } else { 2.5 };
                if wind_accum_days >= ocean_interval {
                    run_ocean_sw = true;
                    u_step.misc0[2] = 1.0 / (wind_accum_days as f32);
                    let adv_d = if !ocean_first_jump_done
                        && (sim_clock_day - (inp.first_record_day - inp.spinup_days)) > 25.0
                    {
                        ocean_first_jump_done = true;
                        35.0
                    } else {
                        wind_accum_days
                    };
                    let total_s = (adv_d * 86_400.0).max(oc_dt_max);
                    oc_n_sub = (total_s / oc_dt_max).ceil().clamp(1.0, 2400.0) as usize;
                    let oc_dt = (total_s / oc_n_sub as f64) as f32;
                    let a_h_cfl = 0.09 * inp.dx_m * inp.dx_m / oc_dt.max(1.0);
                    let a_h = oc_a_h_target.min(a_h_cfl);
                    let eta_diff = (0.012 * inp.dx_m * inp.dx_m / oc_dt.max(1.0)).min(a_h_cfl);
                    u_step.ocean1[1] = oc_dt;
                    u_step.ocean1[2] = oc_r_drag;
                    u_step.ocean1[3] = a_h;
                    u_step.ocean2[0] = eta_diff;
                    wind_accum_days = 0.0;
                }
            }

            // Ensure command encoder exists for this batch
            let enc = pending_enc.get_or_insert_with(|| {
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("terranova_gcm_batch"),
                })
            });

            // Pre-push the uniform variants needed for this step into the ring!
            // Slot 0: dst_slot = 2 (before Phase A reduction)
            let mut u_r2 = u_step;
            u_r2.reduce_meta[1] = 2;
            let off_r2 = ring.push(&u_r2);

            // Slot 1: dst_slot = 0 (general step + current reduction)
            let mut u_r0 = u_step;
            u_r0.reduce_meta[1] = 0;
            let off_r0 = ring.push(&u_r0);

            // Slot 2: dst_slot = 1 (before B1 reduction)
            let mut u_r1 = u_step;
            u_r1.reduce_meta[1] = 1;
            let off_r1 = ring.push(&u_r1);

            // Slots 3..5: RK3 stages (1/3, 1/2, 1.0)
            let rk3_fracs = [1.0_f32 / 3.0, 0.5_f32, 1.0_f32];
            let mut off_rk = [0u32; 3];
            for (s_i, &frac) in rk3_fracs.iter().enumerate() {
                let mut urk = u_step;
                urk.dts[2] = dt_rk_step * frac;
                off_rk[s_i] = ring.push(&urk);
            }

            // ---- Save mean_t_col BEFORE Phase A into gstats[2] ----
            dispatch_1bg(enc, &p_red1, &bg_r[state_cur], off_r2, wg_x, wg_y);
            dispatch_1bg(enc, &p_red2, &bg_r[state_cur], off_r2, 1, 1);

            // ---- PHASE A: n_gw Gravity-Wave + Coriolis + Upwind-θ Substeps ----
            for _gw in 0..n_gw {
                dispatch_1bg(enc, &p_eval_phi, &bg_a[state_cur], off_r0, wg_x, wg_y);
                dispatch_1bg(enc, &p_step_mom, &bg_a[state_cur], off_r0, wg_x, wg_y);
                state_cur = 1 - state_cur;
                dispatch_1bg(enc, &p_eval_lap1_ps, &bg_a[state_cur], off_r0, wg_x, wg_y);
                dispatch_1bg(enc, &p_step_cont, &bg_a[state_cur], off_r0, wg_x, wg_y);
                state_cur = 1 - state_cur;
            }

            // Exact global mass conservation (writes state_out = state_cur via bg_a[1 - state_cur])
            dispatch_1bg(enc, &p_red1, &bg_r[state_cur], off_r0, wg_x, wg_y);
            dispatch_1bg(enc, &p_red2, &bg_r[state_cur], off_r0, 1, 1);
            dispatch_1bg(enc, &p_mass_fix, &bg_a[1 - state_cur], off_r0, wg_x, wg_y);

            // ---- Save per-layer mean_t[0..5] BEFORE Phase B1 into gstats[1] ----
            dispatch_1bg(enc, &p_red1, &bg_r[state_cur], off_r1, wg_x, wg_y);
            dispatch_1bg(enc, &p_red2, &bg_r[state_cur], off_r1, 1, 1);

            // ---- PHASE B1: Monotone RK3 Covariant Horizontal Advection ----
            for _rk_sub in 0..n_rk {
                enc.copy_buffer_to_buffer(&state_bufs[state_cur], 0, &state_base_buf, 0, state_bytes);
                for &ork in &off_rk {
                    dispatch_1bg(enc, &p_rk3, &bg_b[state_cur], ork, wg_x, wg_y);
                    state_cur = 1 - state_cur;
                }
            }

            // Per-layer horizontal RK3 enthalpy conservation fixer
            dispatch_1bg(enc, &p_red1, &bg_r[state_cur], off_r0, wg_x, wg_y);
            dispatch_1bg(enc, &p_red2, &bg_r[state_cur], off_r0, 1, 1);
            dispatch_1bg(enc, &p_layer_t_fix, &bg_b[1 - state_cur], off_r0, wg_x, wg_y);

            // ---- PHASE B2: Vertical PBL & Moisture Mixing ----
            dispatch_1bg(enc, &p_b2_vmix, &bg_b[1 - state_cur], off_r0, wg_x, wg_y);

            // ---- PHASE B3: 4th-Order Biharmonic Hyperdiffusion ----
            dispatch_1bg(enc, &p_b3_p1, &bg_b[state_cur], off_r0, wg_x, wg_y);
            dispatch_1bg(enc, &p_b3_p2, &bg_b[state_cur], off_r0, wg_x, wg_y);
            state_cur = 1 - state_cur;

            // Exact Global Adiabatic Enthalpy Conservation Fixer (gstats[0] vs gstats[2])
            dispatch_1bg(enc, &p_red1, &bg_r[state_cur], off_r0, wg_x, wg_y);
            dispatch_1bg(enc, &p_red2, &bg_r[state_cur], off_r0, 1, 1);
            dispatch_1bg(enc, &p_col_t_fix, &bg_b[1 - state_cur], off_r0, wg_x, wg_y);

            // ---- PHASE C1: 2-Band 5-Layer Radiation ----
            if update_rad {
                dispatch_2bg(
                    enc,
                    &p_rad,
                    &bg_c0_ocean,
                    off_r0,
                    &bg_c1_ocean[state_cur][surf_cur],
                    wg_x,
                    wg_y,
                );
            }

            // ---- PHASE C2: 55m Ocean Mixed Layer & Sea Ice ----
            if update_ocean_ml {
                dispatch_2bg(
                    enc,
                    &p_oc_ml,
                    &bg_c0_ocean,
                    off_r0,
                    &bg_c1_ocean[state_cur][surf_cur],
                    wg_x,
                    wg_y,
                );
                surf_cur = 1 - surf_cur;
            }

            // ---- PHASE C3a: Synoptic f_up_mid Smoothing ----
            dispatch_2bg(enc, &p_fup_init, &bg_c0_util, off_r0, &bg_c1_util[state_cur], wg_x, wg_y);
            for _sp in 0..inp.f_up_smooth_passes {
                dispatch_2bg(enc, &p_fup_step, &bg_c0_util, off_r0, &bg_c1_util[state_cur], wg_x, wg_y);
                dispatch_2bg(enc, &p_fup_copy, &bg_c0_util, off_r0, &bg_c1_util[state_cur], wg_x, wg_y);
            }

            // ---- PHASE C3b: Land, Snowpack, Convection, Condensation, Clouds & Dry Adj ----
            dispatch_2bg(
                enc,
                &p_land,
                &bg_c0_land,
                off_r0,
                &bg_c1_land[state_cur][surf_cur],
                wg_x,
                wg_y,
            );

            // ---- PHASE C3c: 2-Pass Time-Invariant Horizontal Cloud-Shield Diffusion ----
            if has_liquid {
                for _cpass in 0..2 {
                    dispatch_2bg(enc, &p_diff_cld, &bg_c0_util, off_r0, &bg_c1_util[state_cur], wg_x, wg_y);
                    state_cur = 1 - state_cur;
                }
            }

            // ---- PHASE D: 1.5-Layer Shallow-Water Ocean Gyres & Upwelling ----
            if has_liquid {
                dispatch_2bg(enc, &p_acc_wind, &bg_c0_util, off_r0, &bg_c1_util[state_cur], wg_x, wg_y);
                if run_ocean_sw {
                    // Micro-flush long L7–L9 ocean bursts every 32 substeps to stay well below Windows' 2s TDR!
                    let mut oc_off = off_r0;
                    for os in 0..oc_n_sub {
                        if os > 0 && os % 32 == 0 {
                            flush_batch(
                                &mut pending_enc,
                                &mut ring,
                                &mut batch_steps,
                                phys_steps_done,
                                sim_clock_day,
                            );
                            oc_off = ring.push(&u_r0);
                        }
                        let oc_enc = pending_enc.get_or_insert_with(|| {
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("terranova_gcm_ocean_chunk"),
                            })
                        });
                        dispatch_1bg(oc_enc, &p_oc_mom, &bg_d[surf_cur], oc_off, wg_x, wg_y);
                        surf_cur = 1 - surf_cur;
                        dispatch_1bg(oc_enc, &p_oc_eta, &bg_d[surf_cur], oc_off, wg_x, wg_y);
                        surf_cur = 1 - surf_cur;
                    }
                    let oc_enc = pending_enc.get_or_insert_with(|| {
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("terranova_gcm_ocean_tail"),
                        })
                    });
                    dispatch_1bg(oc_enc, &p_oc_upw_raw, &bg_d[surf_cur], oc_off, wg_x, wg_y);
                    surf_cur = 1 - surf_cur;
                    dispatch_1bg(oc_enc, &p_oc_upw_comp, &bg_d[surf_cur], oc_off, wg_x, wg_y);
                    surf_cur = 1 - surf_cur;
                }
            }

            phys_steps_done = phys_steps_done.saturating_add(1);
            batch_steps += 1;

            // TDR-safe flush (keeps every GPU submission well under 150ms on AMD & NVIDIA!)
            if batch_steps >= max_batch_steps || (run_ocean_sw && oc_n_sub >= 40) {
                flush_batch(
                    &mut pending_enc,
                    &mut ring,
                    &mut batch_steps,
                    phys_steps_done,
                    sim_clock_day,
                );
            }
        }

        if cancelled {
            break;
        }

        // Spin-up leg finished -> advance directly to Frame 0 recording
        if is_spinup_leg {
            sim_clock_day = inp.first_record_day;
            continue;
        }

        // Flush GPU work before reading back the current recorded keyframe
        flush_batch(
            &mut pending_enc,
            &mut ring,
            &mut batch_steps,
            phys_steps_done,
            sim_clock_day,
        );

        let atmo_host: Vec<AtmoStateGpu> =
            readback_buffer(device, queue, &state_bufs[state_cur], &staging_atmo, n)?;
        let surf_host: Vec<SurfaceStateGpu> =
            readback_buffer(device, queue, &surf_bufs[surf_cur], &staging_surf, n)?;

        // Reconstruct `sw_toa_cur` for this keyframe timestamp
        let yf = (target_day / yr_days).rem_euclid(1.0);
        let df = (target_day / day_len_earth_days).rem_euclid(1.0);
        if use_diurnal_instant && !inp.params.tidally_locked {
            if n_phys == 0 {
                diurnal_host.par_iter_mut().enumerate().for_each(|(i, out)| {
                    let u = inp.sim_mesh.pos_dvec3(i);
                    let inst = evaluate_instant_solar(u, inp.params, inp.orbit, yf, df);
                    let cz = inst.primary_elevation_deg.to_radians().sin().max(0.0) as f32;
                    out.v = [
                        inst.net_flux_w_m2 as f32,
                        inst.surface_sw_flux_w_m2 as f32,
                        cz,
                        0.0,
                    ];
                });
            }
            for i in 0..n {
                sw_toa_cur[i] = diurnal_host[i].v[0];
            }
        } else {
            let pos = yf * SOLAR_BINS as f64;
            let b0 = (pos.floor() as usize) % SOLAR_BINS;
            let b1 = (b0 + 1) % SOLAR_BINS;
            let ft = (pos - pos.floor()) as f32;
            let omt = 1.0 - ft;
            for i in 0..n {
                sw_toa_cur[i] = inp.solar_bins_flat[b0 * n + i].v[0] * omt
                    + inp.solar_bins_flat[b1 * n + i].v[0] * ft;
            }
        }

        let mut air_temp_2m_c = Vec::with_capacity(n);
        let mut sst_c = Vec::with_capacity(n);
        let mut pressure_hpa = Vec::with_capacity(n);
        let mut wind_lower_out = Vec::with_capacity(n);
        let mut wind_upper_out = Vec::with_capacity(n);
        let mut vertical_w_out = Vec::with_capacity(n);
        let mut surface_ocean_vel = Vec::with_capacity(n);
        let mut precip_mm_day = Vec::with_capacity(n);
        let mut snow_frac_arr = Vec::with_capacity(n);
        let mut humidity_arr = Vec::with_capacity(n);
        let mut cloud_cover = Vec::with_capacity(n);
        let mut sea_ice_m = Vec::with_capacity(n);
        let mut snow_depth_m = Vec::with_capacity(n);

        for i in 0..n {
            let a = &atmo_host[i];
            let sf = &surf_host[i];
            air_temp_2m_c.push(a.diag[2]);
            sst_c.push(sf.s0[0]);
            pressure_hpa.push(
                (inp.p_hpa_base * a.uv4_ps_fup[2].exp() + inp.v_forcing_p_delta[i])
                    .clamp(0.1, 3200.0),
            );
            wind_lower_out.push([a.u03[0] * 0.85, a.v03[0] * 0.85]);
            wind_upper_out.push([a.u03[3], a.v03[3]]);
            vertical_w_out.push(a.diag[3]);
            surface_ocean_vel.push([sf.s2[0], sf.s2[1]]);
            precip_mm_day.push(a.cld_pr[3]);
            snow_frac_arr.push(a.diag[0]);
            humidity_arr.push(a.diag[1]);
            cloud_cover.push([a.cld_pr[0], a.cld_pr[1], a.cld_pr[2]]);
            sea_ice_m.push(sf.s0[1]);
            snow_depth_m.push(sf.s0[2]);
        }

        on_frame(ClimateKeyframe::from_f32_fields(
            yf,
            target_day,
            df,
            &air_temp_2m_c,
            &sst_c,
            &pressure_hpa,
            &wind_lower_out,
            &wind_upper_out,
            &vertical_w_out,
            &surface_ocean_vel,
            &precip_mm_day,
            &snow_frac_arr,
            &humidity_arr,
            &cloud_cover,
            &sw_toa_cur,
            &sea_ice_m,
            &snow_depth_m,
        ));

        frames_emitted += 1;
        if let Some(pg) = inp.progress {
            pg.frames_written.store(frames_emitted, Ordering::Relaxed);
            pg.steps_done.store(phys_steps_done, Ordering::Relaxed);
            pg.current_day_x10
                .store((target_day.max(0.0) * 10.0) as u32, Ordering::Relaxed);
        }
        next_record_idx += 1;
    }

    // Final flush & full checkpoint readback from VRAM
    flush_batch(
        &mut pending_enc,
        &mut ring,
        &mut batch_steps,
        phys_steps_done,
        sim_clock_day,
    );

    if let Some(pg) = inp.progress {
        if !cancelled {
            let tot = pg.steps_total.load(Ordering::Relaxed);
            pg.steps_done.store(tot, Ordering::Relaxed);
        }
    }

    let atmo_final: Vec<AtmoStateGpu> =
        readback_buffer(device, queue, &state_bufs[state_cur], &staging_atmo, n)?;
    let surf_final: Vec<SurfaceStateGpu> =
        readback_buffer(device, queue, &surf_bufs[surf_cur], &staging_surf, n)?;

    let mut t_sl_cp = Vec::with_capacity(n);
    let mut sst = Vec::with_capacity(n);
    let mut air_temp = Vec::with_capacity(n);
    let mut humidity = Vec::with_capacity(n);
    let mut cloud_cover = Vec::with_capacity(n);
    let mut wind_lower = Vec::with_capacity(n);
    let mut wind_upper = Vec::with_capacity(n);
    let mut ocean_vel = Vec::with_capacity(n);
    let mut upwelling_cool = Vec::with_capacity(n);
    let mut precip_prev = Vec::with_capacity(n);
    let mut sea_ice_m = Vec::with_capacity(n);
    let mut snow_depth_m = Vec::with_capacity(n);
    let mut sigma_u = Vec::with_capacity(n);
    let mut sigma_v = Vec::with_capacity(n);
    let mut sigma_t_k = Vec::with_capacity(n);
    let mut ps_msl_hpa = Vec::with_capacity(n);
    let mut sigma_q = Vec::with_capacity(n);
    let mut ocean_eta = Vec::with_capacity(n);

    for i in 0..n {
        let a = &atmo_final[i];
        let sf = &surf_final[i];
        air_temp.push(a.diag[2]);
        t_sl_cp.push(a.diag[2] + inp.gamma_ref * inp.elev_m[i]);
        sst.push(sf.s0[0]);
        humidity.push(a.diag[1]);
        cloud_cover.push([a.cld_pr[0], a.cld_pr[1], a.cld_pr[2]]);
        wind_lower.push([a.u03[0] * 0.85, a.v03[0] * 0.85]);
        wind_upper.push([a.u03[3], a.v03[3]]);
        ocean_vel.push([sf.s1[2], sf.s1[3]]);
        upwelling_cool.push(sf.s2[2]);
        precip_prev.push(a.cld_pr[3]);
        sea_ice_m.push(sf.s0[1]);
        snow_depth_m.push(sf.s0[2]);
        sigma_u.push([a.u03[0], a.u03[1], a.u03[2], a.u03[3], a.uv4_ps_fup[0]]);
        sigma_v.push([a.v03[0], a.v03[1], a.v03[2], a.v03[3], a.uv4_ps_fup[1]]);
        sigma_t_k.push([a.t03[0], a.t03[1], a.t03[2], a.t03[3], a.t4_q02[0]]);
        ps_msl_hpa.push((inp.p_hpa_base * a.uv4_ps_fup[2].exp()).max(1e-3));
        sigma_q.push([a.t4_q02[1], a.t4_q02[2], a.t4_q02[3]]);
        ocean_eta.push(sf.s1[1]);
    }

    let checkpoint = WeatherCheckpoint {
        gcm_level: inp.run_lvl,
        sim_time_days: sim_clock_day,
        t_sea_level: t_sl_cp,
        sst,
        air_temp,
        humidity,
        cloud_cover,
        wind_lower,
        wind_upper,
        ocean_vel,
        upwelling_cool,
        ocean_psi: ocean_eta.clone(),
        precip_prev,
        sea_ice_m,
        snow_depth_m,
        sigma_u,
        sigma_v,
        sigma_t_k,
        ps_msl_hpa,
        sigma_q,
        ocean_eta,
    };

    Ok((checkpoint, cancelled))
}
