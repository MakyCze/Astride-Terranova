//! Dedicated high-performance `wgpu` compute device initialization for Windows (AMD & NVIDIA),
//! Linux, and macOS. Runs on its own `Device` + `Queue` independent of `eframe`'s render context
//! so heavy `L5–L8` simulations never stall or flicker the UI viewport.

use std::sync::{Arc, OnceLock};

/// Shared headless GPU compute context (initialized once per process and reused across runs).
pub struct GpuComputeContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pub is_discrete: bool,
    pub max_storage_buffer_binding_size: u64,
}

static GPU_CTX: OnceLock<Option<Arc<GpuComputeContext>>> = OnceLock::new();

/// Returns the cached dedicated GPU compute context if a compatible hardware compute GPU exists.
pub fn global_gpu_context() -> Option<Arc<GpuComputeContext>> {
    GPU_CTX.get_or_init(init_gpu_context).clone()
}

/// Human-readable one-line summary of the detected compute GPU (e.g. `"AMD Radeon RX 9070 XT (Vulkan)"`).
pub fn gpu_device_summary() -> Option<String> {
    global_gpu_context().map(|ctx| format!("{} ({})", ctx.adapter_name, ctx.backend_name))
}

fn init_gpu_context() -> Option<Arc<GpuComputeContext>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

    // Enumerate hardware adapters across Vulkan & DX12 (Windows AMD/NVIDIA) + Metal (macOS)
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL;
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));

    // Score adapters to strictly prioritize Discrete GPUs (e.g. AMD RX 9070 XT / NVIDIA RTX)
    // over integrated graphics, and skip slow CPU/software rasterizers!
    let mut best: Option<(i32, wgpu::Adapter)> = None;
    for adapter in adapters {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        let mut score: i32 = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 1000,
            wgpu::DeviceType::IntegratedGpu => 250,
            wgpu::DeviceType::VirtualGpu => 100,
            _ => 50,
        };
        // Vulkan gives ultra-low dispatch latency and rock-solid WGSL compute on AMD RDNA & NVIDIA
        score += match info.backend {
            wgpu::Backend::Vulkan => 60,
            wgpu::Backend::Dx12 => 45,
            wgpu::Backend::Metal => 55,
            _ => 0,
        };
        if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
            best = Some((score, adapter));
        }
    }

    let adapter = match best {
        Some((_, a)) => a,
        None => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?,
    };

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return None;
    }

    // Request adapter's full storage-buffer limits up to 2 GB so L7–L9 (up to 2.62M cells) fit cleanly in High-VRAM mode
    let adapter_limits = adapter.limits();
    let mut req_limits = wgpu::Limits::downlevel_defaults();
    req_limits.max_storage_buffers_per_shader_stage =
        adapter_limits.max_storage_buffers_per_shader_stage.clamp(8, 16);
    req_limits.max_storage_buffer_binding_size =
        adapter_limits.max_storage_buffer_binding_size.min(2 * 1024 * 1024 * 1024);
    req_limits.max_buffer_size = adapter_limits.max_buffer_size.min(2 * 1024 * 1024 * 1024);
    req_limits.max_compute_workgroups_per_dimension =
        adapter_limits.max_compute_workgroups_per_dimension.min(65535);
    req_limits.max_compute_invocations_per_workgroup =
        adapter_limits.max_compute_invocations_per_workgroup.clamp(64, 256);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("terranova_climate_compute_device"),
        required_features: wgpu::Features::empty(),
        required_limits: req_limits,
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .ok()?;

    let backend_name = match info.backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Dx12 => "DX12",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Gl => "OpenGL",
        _ => "GPU",
    }
    .to_owned();

    Some(Arc::new(GpuComputeContext {
        max_storage_buffer_binding_size: device.limits().max_storage_buffer_binding_size,
        device,
        queue,
        adapter_name: info.name,
        backend_name,
        is_discrete: info.device_type == wgpu::DeviceType::DiscreteGpu,
    }))
}
