//! Hardware-accelerated `wgpu` 3D Planet Globe & Multi-Band Ring renderer.
//!
//! Renders an analytical ray-sphere planet + ray-plane multi-band rings with real-time
//! axial tilt, orbital sun terminator, Beer-Lambert ring shadows cast onto the surface,
//! planet shadow cone cast onto the rings, Fresnel atmosphere limb glow, and exact CPU
//! inverse ray picking for direct hovering & painting on the 3D globe.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui::{self, Color32, Pos2, Rect, Vec2};
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor, wgpu};
use glam::{DVec3, Vec3};

use crate::render_2d::draw_map_legend;
use crate::state::{CLOUD_TEX_H, CLOUD_TEX_W, MapOverlay, PREVIEW_TEX_H, PREVIEW_TEX_W, ViewMode, WorldState};

const RING_PROFILE_BINS: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobeUniforms {
    cam_pos_tan_fov: [f32; 4], // xyz = camera pos in planet-unit coords, w = tan(fov/2)
    cam_right_aspect: [f32; 4], // xyz = camera right, w = viewport aspect
    cam_up_pad: [f32; 4],      // xyz = camera up, w = show_graticule (0/1)
    cam_fwd_flags: [f32; 4],   // xyz = camera forward, w = lighting_mode (bit0=day_night, bit1=ring_shadow)
    sun_dir_shine: [f32; 4],   // xyz = sun unit dir, w = ring_shine_albedo (0 if disabled)
    ring_normal_enabled: [f32; 4], // xyz = ring plane normal, w = ring_enabled (0/1)
    ring_radii_opacity: [f32; 4],  // x = r_in, y = r_out, z = opacity_scale, w = 0
    ring_color_pad: [f32; 4],      // xyz = ring rgb, w = 0
}

pub struct GlobeGpuResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    planet_tex: wgpu::Texture,
    ring_tex: wgpu::Texture,
    cloud_tex: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    uploaded_tex_rev: u64,
    uploaded_cloud_rev: u64,
}

const GLOBE_WGSL: &str = r#"
struct GlobeUniforms {
    cam_pos_tan_fov: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_pad: vec4<f32>,
    cam_fwd_flags: vec4<f32>,
    sun_dir_shine: vec4<f32>,
    ring_normal_enabled: vec4<f32>,
    ring_radii_opacity: vec4<f32>,
    ring_color_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: GlobeUniforms;
@group(0) @binding(1) var planet_tex: texture_2d<f32>;
@group(0) @binding(2) var planet_samp: sampler;
@group(0) @binding(3) var ring_tex: texture_2d<f32>;
@group(0) @binding(4) var ring_samp: sampler;
@group(0) @binding(5) var cloud_tex: texture_2d<f32>;
@group(0) @binding(6) var cloud_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn sample_ring_tau(r_hit: f32) -> f32 {
    let r_in = u.ring_radii_opacity.x;
    let r_out = u.ring_radii_opacity.y;
    if r_hit < r_in || r_hit > r_out || r_out <= r_in {
        return 0.0;
    }
    let t = clamp((r_hit - r_in) / (r_out - r_in), 0.0, 1.0);
    let raw = textureSampleLevel(ring_tex, ring_samp, vec2<f32>(t, 0.5), 0.0).r;
    return raw * 4.0 * u.ring_radii_opacity.z;
}

fn eval_ring_hit(ro: vec3<f32>, rd: vec3<f32>, t_max: f32) -> vec4<f32> {
    if u.ring_normal_enabled.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let n = normalize(u.ring_normal_enabled.xyz);
    let denom = dot(rd, n);
    if abs(denom) < 1e-5 {
        return vec4<f32>(0.0);
    }
    let t = -dot(ro, n) / denom;
    if t <= 0.0 || t >= t_max {
        return vec4<f32>(0.0);
    }
    let hit = ro + rd * t;
    let r = length(hit);
    let tau = sample_ring_tau(r);
    if tau <= 0.002 {
        return vec4<f32>(0.0);
    }
    let alpha = clamp(1.0 - exp(-tau / max(abs(denom), 0.12)), 0.0, 0.96);

    // Check if the planet casts its shadow cone onto this ring point
    let sun = normalize(u.sun_dir_shine.xyz);
    var lit = 1.0;
    let b = dot(hit, sun);
    if b < 0.0 {
        let perp2 = dot(hit, hit) - b * b;
        if perp2 < 1.0 {
            let edge = smoothstep(0.96, 1.02, sqrt(max(perp2, 0.0)));
            lit = 0.08 + 0.92 * edge;
        }
    }
    let sun_tilt = 0.35 + 0.65 * abs(dot(n, sun));
    let col = u.ring_color_pad.xyz * lit * sun_tilt;
    return vec4<f32>(col, alpha);
}

fn starfield(rd: vec3<f32>) -> vec3<f32> {
    let p = floor(rd * 220.0);
    let h = fract(sin(dot(p, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
    if h > 0.9965 {
        let b = pow((h - 0.9965) / 0.0035, 2.0) * 0.75;
        return vec3<f32>(b * 0.85, b * 0.92, b);
    }
    return vec3<f32>(0.0);
}

fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn cloud_fbm(p: vec3<f32>) -> f32 {
    return 0.56 * vnoise3(p) + 0.29 * vnoise3(p * 2.15 + vec3<f32>(7.3, -4.1, 2.9)) + 0.15 * vnoise3(p * 4.5 - vec3<f32>(3.1, 9.7, -5.4));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ndc_x = in.uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - in.uv.y * 2.0;

    let ro = u.cam_pos_tan_fov.xyz;
    let tan_f = u.cam_pos_tan_fov.w;
    let aspect = u.cam_right_aspect.w;
    let rd = normalize(
        u.cam_fwd_flags.xyz
        + u.cam_right_aspect.xyz * (ndc_x * aspect * tan_f)
        + u.cam_up_pad.xyz * (ndc_y * tan_f)
    );

    // Subtle deep-space gradient + sparse stars
    var color = vec3<f32>(0.025, 0.036, 0.058) + starfield(rd);

    // Ray-sphere intersection with unit planet sphere
    let b = dot(ro, rd);
    let c = dot(ro, ro) - 1.0;
    let disc = b * b - c;

    var planet_t = 1e9;
    var hit_planet = false;
    if disc >= 0.0 {
        let t = -b - sqrt(disc);
        if t > 0.0 {
            planet_t = t;
            hit_planet = true;
        }
    }

    // Back ring half (behind planet) or full ring if ray misses planet
    let ring_back = eval_ring_hit(ro, rd, 1e8);
    if !hit_planet {
        // Subtle atmospheric outer halo around planet limb
        let closest_r = sqrt(max(dot(ro, ro) - b * b, 0.0));
        if closest_r > 0.99 && closest_r < 1.12 && b < 0.0 {
            let halo = pow(clamp(1.0 - (closest_r - 1.0) / 0.12, 0.0, 1.0), 3.0);
            color += vec3<f32>(0.24, 0.48, 0.85) * halo * 0.42;
        }
        color = mix(color, ring_back.rgb, ring_back.a);
        return vec4<f32>(color, 1.0);
    }

    // Shade planet surface (negate p.z so +90° E sits on screen-right in the right-handed 3D camera!)
    let p = normalize(ro + rd * planet_t);
    let lon = atan2(-p.z, p.x);
    let lat = asin(clamp(p.y, -1.0, 1.0));
    let u_tex = fract(lon / TAU + 0.5);
    let v_tex = clamp(0.5 - lat / PI, 0.0, 1.0);

    var surf = textureSampleLevel(planet_tex, planet_samp, vec2<f32>(u_tex, v_tex), 0.0).rgb;

    // Optional crisp spherical graticule
    if u.cam_up_pad.w > 0.5 {
        let lat_deg = lat * 180.0 / PI;
        let lon_deg = lon * 180.0 / PI;
        let g_lat = abs(fract(lat_deg / 30.0 + 0.5) - 0.5) * 30.0;
        let g_lon = abs(fract(lon_deg / 30.0 + 0.5) - 0.5) * 30.0 * max(cos(lat), 0.12);
        if g_lat < 0.32 || g_lon < 0.32 {
            let is_major = abs(lat_deg) < 0.5 || abs(lon_deg) < 0.5;
            let strength = select(0.16, 0.30, is_major);
            surf = mix(surf, vec3<f32>(0.82, 0.90, 1.0), strength);
        }
    }

    // Subtle 3D limb lighting + Fresnel atmosphere rim (texture already carries optional 2D terminator/ring preview,
    // so keep 3D shading additive & physically clean without double-blacking the night side)
    let view_n = max(dot(p, -rd), 0.0);
    let sun = normalize(u.sun_dir_shine.xyz);
    let ndotl = dot(p, sun);

    // Live 60 FPS domain-warped 3D satellite clouds, cloud drop shadows & storm cores!
    if u.ring_radii_opacity.w > 0.5 {
        let cw = textureSampleLevel(cloud_tex, cloud_samp, vec2<f32>(u_tex, v_tex), 0.0);
        let c_cov = cw.r;
        let rain_i = cw.g;
        let snow_f = cw.b;
        let wind_u = (cw.a * 2.0 - 1.0); // -1..+1 zonal wind drift bias
        let phase = u.ring_color_pad.w;
        // Advect & domain-warp 3D spherical cloud detail smoothly along local zonal wind!
        let ang = phase * (0.28 + 0.58 * wind_u);
        let ca = cos(ang);
        let sa = sin(ang);
        let p_rot = vec3<f32>(p.x * ca - p.z * sa, p.y, p.x * sa + p.z * ca);
        let warp = vec3<f32>(
            cloud_fbm(p_rot * 4.2 + vec3<f32>(3.1, -1.7, 2.4)) - 0.5,
            cloud_fbm(p_rot * 4.2 + vec3<f32>(-2.8, 5.2, -1.3)) - 0.5,
            cloud_fbm(p_rot * 4.2 + vec3<f32>(1.5, -4.1, 6.0)) - 0.5
        ) * 0.45;
        let detail = cloud_fbm((p_rot + warp) * 7.8);
        let alpha = clamp((c_cov * 1.28 - 0.24 + (detail - 0.48) * 0.78) * smoothstep(0.05, 0.24, c_cov), 0.0, 0.90);
        // Subtle cloud shadow offset slightly away from sun
        let sh_uv = vec2<f32>(fract(u_tex - 0.004 * sun.x), clamp(v_tex + 0.004 * sun.y, 0.0, 1.0));
        let c_sh = textureSampleLevel(cloud_tex, cloud_samp, sh_uv, 0.0).r;
        surf *= (1.0 - c_sh * 0.20);

        let sun_lit = 0.42 + 0.62 * clamp(ndotl * 0.8 + 0.35, 0.0, 1.0);
        var c_col = mix(vec3<f32>(0.85, 0.89, 0.94), vec3<f32>(0.98, 0.99, 1.0), clamp(detail * 1.35, 0.0, 1.0)) * sun_lit;
        if rain_i > 0.14 {
            let storm_col = mix(vec3<f32>(0.38, 0.54, 0.76), vec3<f32>(0.80, 0.93, 1.0), snow_f) * sun_lit;
            c_col = mix(c_col, storm_col, clamp(rain_i * 0.85, 0.0, 0.72));
        }
        surf = mix(surf, c_col, alpha);
    }

    let limb_shading = 0.72 + 0.28 * pow(view_n, 0.35);
    surf *= limb_shading;

    // Subtle specular glint on lit hemisphere + atmospheric Fresnel rim
    let fresnel = pow(1.0 - view_n, 3.2);
    let rim_sun = smoothstep(-0.25, 0.45, ndotl);
    let rim_col = vec3<f32>(0.32, 0.62, 0.98) * fresnel * (0.18 + 0.55 * rim_sun);
    surf += rim_col;

    // Subtle reflected ring-shine on the night hemisphere if enabled
    if u.ring_normal_enabled.w > 0.5 && u.sun_dir_shine.w > 0.01 && ndotl < 0.05 {
        let night_fac = clamp(-ndotl * 2.5, 0.0, 1.0);
        surf += u.ring_color_pad.xyz * (0.045 * u.sun_dir_shine.w * night_fac);
    }

    color = surf;

    // Composite front ring half (in front of planet)
    let ring_front = eval_ring_hit(ro, rd, planet_t);
    color = mix(color, ring_front.rgb, ring_front.a);

    return vec4<f32>(color, 1.0);
}
"#;

pub fn init_globe_gpu(render_state: &egui_wgpu::RenderState) {
    let device = &render_state.device;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("terranova_globe_shader"),
        source: wgpu::ShaderSource::Wgsl(GLOBE_WGSL.into()),
    });

    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terranova_globe_uniforms"),
        size: std::mem::size_of::<GlobeUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let planet_tex_format = if render_state.target_format.is_srgb() {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let planet_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terranova_planet_preview_tex"),
        size: wgpu::Extent3d {
            width: PREVIEW_TEX_W as u32,
            height: PREVIEW_TEX_H as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: planet_tex_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let ring_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terranova_ring_profile_tex"),
        size: wgpu::Extent3d {
            width: RING_PROFILE_BINS as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    // Pre-initialize ring texture to zeroed bytes so first-frame shader reads are deterministic
    let zero_ring = vec![0u8; RING_PROFILE_BINS * 4];
    render_state.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &ring_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &zero_ring,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some((RING_PROFILE_BINS * 4) as u32),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: RING_PROFILE_BINS as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
    );

    let cloud_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terranova_weather_cloud_tex"),
        size: wgpu::Extent3d {
            width: CLOUD_TEX_W as u32,
            height: CLOUD_TEX_H as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let zero_cloud = vec![0u8; CLOUD_TEX_W * CLOUD_TEX_H * 4];
    render_state.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &cloud_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &zero_cloud,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some((CLOUD_TEX_W * 4) as u32),
            rows_per_image: Some(CLOUD_TEX_H as u32),
        },
        wgpu::Extent3d {
            width: CLOUD_TEX_W as u32,
            height: CLOUD_TEX_H as u32,
            depth_or_array_layers: 1,
        },
    );

    let planet_view = planet_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let ring_view = ring_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let cloud_view = cloud_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let planet_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("terranova_planet_samp"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let ring_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("terranova_ring_samp"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let cloud_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("terranova_cloud_samp"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("terranova_globe_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terranova_globe_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&planet_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&planet_samp),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&ring_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&ring_samp),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&cloud_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&cloud_samp),
            },
        ],
    });

    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("terranova_globe_pipe_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("terranova_globe_pipeline"),
        layout: Some(&pipe_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: render_state.target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    render_state
        .renderer
        .write()
        .callback_resources
        .insert(GlobeGpuResources {
            pipeline,
            uniform_buf,
            planet_tex,
            ring_tex,
            cloud_tex,
            bind_group,
            uploaded_tex_rev: u64::MAX,
            uploaded_cloud_rev: u64::MAX,
        });
}

struct GlobeCameraBasis {
    pos: Vec3,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    tan_half_fov: f32,
}

fn globe_camera_basis(yaw: f32, pitch: f32, distance: f32) -> GlobeCameraBasis {
    let cp = pitch.cos();
    let pos = Vec3::new(cp * yaw.cos(), pitch.sin(), cp * yaw.sin()) * distance;
    let fwd = (-pos).normalize();
    let world_up = Vec3::Y;
    let right = fwd.cross(world_up).normalize();
    let up = right.cross(fwd).normalize();
    let tan_half_fov = (40.0_f32.to_radians() * 0.5).tan();
    GlobeCameraBasis {
        pos,
        right,
        up,
        fwd,
        tan_half_fov,
    }
}

/// Exact CPU ray-sphere intersection matching `GLOBE_WGSL` for hovering and painting on the 3D globe.
pub fn screen_to_unit_3d(
    pos: Pos2,
    rect: Rect,
    yaw: f32,
    pitch: f32,
    distance: f32,
) -> Option<DVec3> {
    if !rect.contains(pos) {
        return None;
    }
    let u = (pos.x - rect.left()) / rect.width().max(1.0);
    let v = (pos.y - rect.top()) / rect.height().max(1.0);
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;
    let aspect = rect.width() / rect.height().max(1.0);

    let cam = globe_camera_basis(yaw, pitch, distance);
    let rd = (cam.fwd
        + cam.right * (ndc_x * aspect * cam.tan_half_fov)
        + cam.up * (ndc_y * cam.tan_half_fov))
        .normalize();

    let b = cam.pos.dot(rd);
    let c = cam.pos.dot(cam.pos) - 1.0;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t <= 0.0 {
        return None;
    }
    let hit = (cam.pos + rd * t).normalize();
    // Reflect Z back into `terranova-core` spherical coordinates (`lon = atan2(z, x)`)
    Some(DVec3::new(hit.x as f64, hit.y as f64, -hit.z as f64))
}

struct GlobePaintCallback {
    uniforms: GlobeUniforms,
    tex_rev: u64,
    cloud_rev: u64,
    planet_rgba: Option<Arc<Vec<u8>>>,
    cloud_rgba: Option<Arc<Vec<u8>>>,
    ring_rgba: Option<Vec<u8>>,
}

impl CallbackTrait for GlobePaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<GlobeGpuResources>() else {
            return Vec::new();
        };

        queue.write_buffer(&res.uniform_buf, 0, bytemuck::bytes_of(&self.uniforms));

        if res.uploaded_tex_rev != self.tex_rev {
            if let Some(ref rgba) = self.planet_rgba {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &res.planet_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((PREVIEW_TEX_W * 4) as u32),
                        rows_per_image: Some(PREVIEW_TEX_H as u32),
                    },
                    wgpu::Extent3d {
                        width: PREVIEW_TEX_W as u32,
                        height: PREVIEW_TEX_H as u32,
                        depth_or_array_layers: 1,
                    },
                );
                res.uploaded_tex_rev = self.tex_rev;
            }
        }

        if res.uploaded_cloud_rev != self.cloud_rev {
            if let Some(ref crgba) = self.cloud_rgba {
                if crgba.len() == CLOUD_TEX_W * CLOUD_TEX_H * 4 {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &res.cloud_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        crgba,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some((CLOUD_TEX_W * 4) as u32),
                            rows_per_image: Some(CLOUD_TEX_H as u32),
                        },
                        wgpu::Extent3d {
                            width: CLOUD_TEX_W as u32,
                            height: CLOUD_TEX_H as u32,
                            depth_or_array_layers: 1,
                        },
                    );
                    res.uploaded_cloud_rev = self.cloud_rev;
                }
            }
        }

        if let Some(ref ring_bytes) = self.ring_rgba {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &res.ring_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                ring_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((RING_PROFILE_BINS * 4) as u32),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: RING_PROFILE_BINS as u32,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<GlobeGpuResources>() else {
            return;
        };
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

/// Renders the interactive 3D Planet Globe viewport, supporting orbit, zoom, and direct 3D painting.
pub fn show_3d_viewport(
    ui: &mut egui::Ui,
    state: &mut WorldState,
    viewport_rect: Rect,
    on_stroke: &mut dyn FnMut(&mut WorldState, DVec3, bool),
) {
    let response = ui.allocate_rect(viewport_rect, egui::Sense::click_and_drag());
    let shift_held = ui.input(|i| i.modifiers.shift);

    // Zoom with mouse wheel
    if response.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let factor = (1.0 - scroll_y * 0.0018).clamp(0.75, 1.35);
            state.globe_distance = (state.globe_distance * factor).clamp(1.38, 12.0);
        }
    }

    // Orbit with Right-drag, Middle-drag, Shift+Left-drag, OR Left-drag when not using a paint/freehand-jet tool
    let is_freehand_jet = state.brush.kind == terranova_tectonics::BrushKind::PlaceJetStream
        && state.jet_draw_mode == crate::state::JetDrawMode::FreehandRibbon;
    let is_drag_tool = state.brush.kind.modifies_terrain() || is_freehand_jet;
    let orbit_drag = response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle)
        || (shift_held && response.dragged_by(egui::PointerButton::Primary))
        || (!is_drag_tool && response.dragged_by(egui::PointerButton::Primary));
    if orbit_drag {
        let d = response.drag_delta();
        state.globe_yaw += d.x * 0.008;
        state.globe_pitch = (state.globe_pitch + d.y * 0.008).clamp(-1.50, 1.50);
    }

    // Hover & direct 3D painting / freehand jet sketching
    if let Some(pos) = response.hover_pos() {
        if let Some(unit) = screen_to_unit_3d(
            pos,
            viewport_rect,
            state.globe_yaw,
            state.globe_pitch,
            state.globe_distance,
        ) {
            state.hover_unit = Some(unit);
            state.hover_cell = Some(state.mesh.locate_cell(unit));
        }
    }

    if !shift_held {
        let paint_drag = is_drag_tool
            && (response.dragged_by(egui::PointerButton::Primary)
                || response.clicked_by(egui::PointerButton::Primary));
        let select_click = !is_drag_tool && response.clicked_by(egui::PointerButton::Primary);
        if paint_drag || select_click {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some(unit) = screen_to_unit_3d(
                    pos,
                    viewport_rect,
                    state.globe_yaw,
                    state.globe_pitch,
                    state.globe_distance,
                ) {
                    let is_start = !state.stroke_in_progress;
                    state.stroke_in_progress = paint_drag;
                    on_stroke(state, unit, is_start);
                }
            }
        }
    }
    if state.stroke_in_progress && !ui.input(|i| i.pointer.primary_down()) {
        state.stroke_in_progress = false;
        state.resegment_and_mark_dirty();
    }

    // Assemble uniforms & optional ring texture update
    let cam = globe_camera_basis(state.globe_yaw, state.globe_pitch, state.globe_distance);
    let aspect = viewport_rect.width() / viewport_rect.height().max(1.0);
    let (sol_yf, sol_df) = state.effective_solar_year_day_frac();
    let sun_dir = state
        .orbit
        .primary_sun_dir(&state.planet, sol_yf, sol_df);

    let tilt_rad = state.planet.axial_tilt_deg.to_radians();
    let (ring_enabled, ring_norm, r_in, r_out, r_op, r_col, r_albedo, ring_bytes) =
        if let Some(ring) = state.orbit.primary_ring() {
            let n = ring.plane_normal_planet_frame(tilt_rad, sol_yf);
            let r_km = state.planet.radius_km().max(1.0);
            let rin = (1.0 + ring.inner_altitude_km / r_km) as f32;
            let rout = (1.0 + ring.outer_altitude_km / r_km) as f32;
            let bytes = if state.ring_dirty {
                let mut v = Vec::with_capacity(RING_PROFILE_BINS * 4);
                for i in 0..RING_PROFILE_BINS {
                    let t = (i as f64 + 0.5) / RING_PROFILE_BINS as f64;
                    let tau = ring.profile.sample_tau(t);
                    let enc = ((tau / 4.0).clamp(0.0, 1.0) * 255.0).round() as u8;
                    v.extend_from_slice(&[enc, enc, enc, 255]);
                }
                state.ring_dirty = false;
                Some(v)
            } else {
                None
            };
            (
                if ring.enabled { 1.0_f32 } else { 0.0_f32 },
                [n.x as f32, n.y as f32, n.z as f32],
                rin,
                rout,
                ring.opacity_scale,
                ring.color_rgb,
                if state.orbit.enable_ring_shine {
                    ring.albedo
                } else {
                    0.0
                },
                bytes,
            )
        } else {
            (0.0, [0.0, 1.0, 0.0], 1.2, 2.0, 1.0, [0.85, 0.80, 0.72], 0.0, None)
        };

    // Only overlay GPU 3D clouds on overlays that don't already bake satellite clouds into
    // `shared_equirect_rgba` (prevents double-cloud ghosting on WeatherComposite / CloudCover!).
    let enable_3d_clouds = state.climate.is_some()
        && state.planet.has_atmosphere()
        && state.planet.has_surface_liquid()
        && state.show_animated_clouds
        && matches!(
            state.overlay,
            MapOverlay::Elevation | MapOverlay::Biomes | MapOverlay::Precipitation
        );

    let uniforms = GlobeUniforms {
        cam_pos_tan_fov: [cam.pos.x, cam.pos.y, cam.pos.z, cam.tan_half_fov],
        cam_right_aspect: [cam.right.x, cam.right.y, cam.right.z, aspect],
        cam_up_pad: [
            cam.up.x,
            cam.up.y,
            cam.up.z,
            if state.show_graticule { 1.0 } else { 0.0 },
        ],
        cam_fwd_flags: [cam.fwd.x, cam.fwd.y, cam.fwd.z, 0.0],
        sun_dir_shine: [sun_dir.x as f32, sun_dir.y as f32, -sun_dir.z as f32, r_albedo],
        ring_normal_enabled: [ring_norm[0], ring_norm[1], -ring_norm[2], ring_enabled],
        ring_radii_opacity: [r_in, r_out, r_op, if enable_3d_clouds { 1.0 } else { 0.0 }],
        ring_color_pad: [r_col[0], r_col[1], r_col[2], state.cloud_drift_phase],
    };

    let cb = egui_wgpu::Callback::new_paint_callback(
        viewport_rect,
        GlobePaintCallback {
            uniforms,
            tex_rev: state.texture_revision,
            cloud_rev: state.weather_cloud_rev,
            planet_rgba: Some(Arc::clone(&state.shared_equirect_rgba)),
            cloud_rgba: Some(Arc::clone(&state.shared_weather_cloud_rgba)),
            ring_rgba: ring_bytes,
        },
    );
    ui.painter().add(cb);

    let painter = ui.painter_at(viewport_rect);
    let hint = if state.brush.kind.modifies_terrain() {
        "3D Globe (wgpu)  •  LMB: Paint on Globe  •  RMB/Shift: Orbit  •  Scroll: Zoom"
    } else {
        "3D Globe (wgpu)  •  Drag: Orbit  •  Click: Select Landmass  •  Scroll: Zoom"
    };
    painter.text(
        viewport_rect.left_top() + Vec2::new(10.0, 8.0),
        egui::Align2::LEFT_TOP,
        hint,
        egui::FontId::monospace(11.5),
        Color32::from_rgba_unmultiplied(210, 225, 245, 210),
    );

    if state.show_legend && state.view_mode == ViewMode::Globe3D {
        draw_map_legend(ui, &painter, viewport_rect, state);
    }
}
