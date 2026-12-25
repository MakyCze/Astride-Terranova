//! Hardware-accelerated `wgpu` WGSL Compute Backend for the 5-Layer Spherical GCM & Ocean Engine.
//!
//! Automatically detects discrete AMD (Vulkan/DX12), NVIDIA, or Apple Metal GPUs, executes
//! the full primitive-equation atmosphere + shallow-water ocean + cryosphere in VRAM, and
//! falls back cleanly to multi-core CPU Rayon if no compatible compute GPU is present.

pub mod buffers;
pub mod device;
pub mod solver;

pub use device::{GpuComputeContext, global_gpu_context, gpu_device_summary};
pub use solver::{GpuRunInput, run_gpu_gcm_streaming};
