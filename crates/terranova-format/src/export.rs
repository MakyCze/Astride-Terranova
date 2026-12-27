//! Selectable-quality planetary map exporters:
//! - Heightmaps: 16-bit PNG, 8-bit PNG, 16-bit TIFF, raw `.r16` (Astride-compatible)
//! - Auxiliary PNGs: Two-tone Landmask, Tangent-Space Normal Map, Shaded Color Map, Shoreline Mask

use std::fs::File;
use std::io::Write;
use std::path::Path;

use image::{ImageBuffer, Luma, Rgb};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_climate::{
    BiomeMap, BiomePalette, CryoClass, CryosphereState, CustomBiomeDef, HydrologyState, LakeKind,
    biome_color_and_name_with_palette,
};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, unit_from_uv};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportResolution {
    Res1024,
    Res2048,
    Res4096,
    Res8192,
}

impl ExportResolution {
    pub const ALL: [Self; 4] = [Self::Res1024, Self::Res2048, Self::Res4096, Self::Res8192];

    pub fn dims(self) -> (u32, u32) {
        match self {
            Self::Res1024 => (1024, 512),
            Self::Res2048 => (2048, 1024),
            Self::Res4096 => (4096, 2048),
            Self::Res8192 => (8192, 4096),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Res1024 => "1024 × 512 (Preview)",
            Self::Res2048 => "2048 × 1024 (Standard)",
            Self::Res4096 => "4096 × 2048 (4K High)",
            Self::Res8192 => "8192 × 4096 (8K Ultra)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeightmapFormat {
    Png16,
    Png8,
    Tiff16,
    RawR16,
}

impl HeightmapFormat {
    pub const ALL: [Self; 4] = [Self::Png16, Self::Png8, Self::Tiff16, Self::RawR16];

    pub fn label(self) -> &'static str {
        match self {
            Self::Png16 => "16-bit Grayscale PNG",
            Self::Png8 => "8-bit Grayscale PNG",
            Self::Tiff16 => "16-bit Grayscale TIFF",
            Self::RawR16 => "Raw 16-bit LE (.r16)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Png16 | Self::Png8 => "png",
            Self::Tiff16 => "tiff",
            Self::RawR16 => "r16",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeightmapExportOptions {
    pub resolution: ExportResolution,
    pub format: HeightmapFormat,
    /// When true, encodes full `[min_bathymetry_m, max_elevation_m]`; when false, clamps ocean to 0.
    pub include_bathymetry: bool,
}

impl Default for HeightmapExportOptions {
    fn default() -> Self {
        Self {
            resolution: ExportResolution::Res2048,
            format: HeightmapFormat::Png16,
            include_bathymetry: true,
        }
    }
}

/// Organic domain-warped geodesic cell lookup: applies a seamless, deterministic 3D
/// trigonometric micro-perturbation (~0.30× cell angular spacing) before nearest-cell lookup
/// so exported categorical maps (Biomes, Geology, Soils, Basins, Cryosphere) have natural
/// organic boundaries instead of geometric hexagonal Voronoi edges.
#[inline]
fn locate_cell_organic(mesh: &GeodesicMesh, dir: glam::DVec3) -> usize {
    let ang_step = 1.107 / (1u64 << mesh.level.min(14)) as f64;
    let freq = (2.3 / ang_step).min(900.0);
    let amp = ang_step * 0.30;
    let px = dir.x * freq;
    let py = dir.y * freq;
    let pz = dir.z * freq;
    let dx = (py * 1.31 + pz * 0.77).sin() * 0.65 + (pz * 2.13 - px * 1.49).cos() * 0.35;
    let dy = (pz * 1.27 + px * 0.83).sin() * 0.65 + (px * 2.07 - py * 1.53).cos() * 0.35;
    let dz = (px * 1.37 + py * 0.71).sin() * 0.65 + (py * 2.19 - pz * 1.43).cos() * 0.35;
    let warped = (dir + glam::DVec3::new(dx * amp, dy * amp, dz * amp)).normalize();
    mesh.locate_cell(warped)
}

/// Smooth triangular barycentric RGB sampler across the dual geodesic mesh (zero hex edges).
#[inline]
fn sample_barycentric_rgb(
    mesh: &GeodesicMesh,
    dir: glam::DVec3,
    color_fn: impl Fn(usize) -> [u8; 3],
) -> [u8; 3] {
    let ([i0, i1, i2], [w0, w1, w2]) = mesh.locate_barycentric(dir);
    let c0 = color_fn(i0);
    let c1 = color_fn(i1);
    let c2 = color_fn(i2);
    let r = (c0[0] as f64 * w0 + c1[0] as f64 * w1 + c2[0] as f64 * w2).clamp(0.0, 255.0);
    let g = (c0[1] as f64 * w0 + c1[1] as f64 * w1 + c2[1] as f64 * w2).clamp(0.0, 255.0);
    let b = (c0[2] as f64 * w0 + c1[2] as f64 * w1 + c2[2] as f64 * w2).clamp(0.0, 255.0);
    [r.round() as u8, g.round() as u8, b.round() as u8]
}

/// Exports the planetary elevation field as a 2:1 equirectangular heightmap.
pub fn export_heightmap(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    opts: &HeightmapExportOptions,
) -> Result<(), String> {
    let (w, h) = opts.resolution.dims();
    let elev = mesh.rasterize_scalar_f32(&terrain.elevation_m, w as usize, h as usize);

    let min_m = if opts.include_bathymetry {
        params.min_bathymetry_m as f32
    } else {
        params.sea_level_m as f32
    };
    let max_m = params.max_elevation_m as f32;
    let span = (max_m - min_m).max(1.0);

    match opts.format {
        HeightmapFormat::Png16 | HeightmapFormat::Tiff16 => {
            let raw: Vec<u16> = elev
                .par_iter()
                .map(|&e| (((e - min_m) / span).clamp(0.0, 1.0) * 65535.0).round() as u16)
                .collect();
            let img: ImageBuffer<Luma<u16>, Vec<u16>> = ImageBuffer::from_raw(w, h, raw)
                .ok_or_else(|| "Failed to build 16-bit heightmap buffer".to_owned())?;
            let fmt = if opts.format == HeightmapFormat::Tiff16 {
                image::ImageFormat::Tiff
            } else {
                image::ImageFormat::Png
            };
            img.save_with_format(path, fmt)
                .map_err(|e| format!("Failed to save heightmap '{}': {e}", path.display()))
        }
        HeightmapFormat::Png8 => {
            let raw: Vec<u8> = elev
                .par_iter()
                .map(|&e| (((e - min_m) / span).clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            let img: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
                .ok_or_else(|| "Failed to build 8-bit heightmap buffer".to_owned())?;
            img.save_with_format(path, image::ImageFormat::Png)
                .map_err(|e| format!("Failed to save 8-bit heightmap '{}': {e}", path.display()))
        }
        HeightmapFormat::RawR16 => {
            let mut bytes = Vec::with_capacity((w as usize) * (h as usize) * 2);
            for &e in &elev {
                let v = (((e - min_m) / span).clamp(0.0, 1.0) * 65535.0).round() as u16;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut file = File::create(path)
                .map_err(|e| format!("Failed to create '{}': {e}", path.display()))?;
            file.write_all(&bytes)
                .map_err(|e| format!("Failed to write raw .r16 '{}': {e}", path.display()))
        }
    }
}

/// Exports a clean binary two-tone Landmask PNG (`255` = land, `0` = ocean).
pub fn export_landmask_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let mask_f32: Vec<f32> = terrain
        .land_mask
        .iter()
        .map(|&b| if b { 1.0 } else { 0.0 })
        .collect();
    let sampled = mesh.rasterize_scalar_f32(&mask_f32, wi, hi);
    let raw: Vec<u8> = sampled
        .into_par_iter()
        .map(|v| if v >= 0.5 { 255 } else { 0 })
        .collect();
    let img: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build landmask buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save landmask '{}': {e}", path.display()))
}

/// Exports a tangent-space RGB Normal Map PNG derived from the spherical elevation field.
pub fn export_normal_map_png(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    resolution: ExportResolution,
    vertical_exaggeration: f32,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let elev = mesh.rasterize_scalar_f32(&terrain.elevation_m, wi, hi);

    let dx_equator_m = (params.circumference_km() * 1000.0) / (wi as f64);
    let dy_m = (std::f64::consts::PI * params.radius_m()) / (hi as f64);
    let exag = vertical_exaggeration.max(0.1) as f64;

    let raw: Vec<u8> = (0..hi)
        .into_par_iter()
        .flat_map(|y| {
            let lat = (0.5 - (y as f64 + 0.5) / hi as f64) * std::f64::consts::PI;
            let dx_m = (dx_equator_m * lat.cos().abs()).max(dy_m * 0.2);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(hi - 1);
            let mut row = Vec::with_capacity(wi * 3);
            for x in 0..wi {
                let xm = (x + wi - 1) % wi;
                let xp = (x + 1) % wi;
                let dz_dx = ((elev[y * wi + xp] - elev[y * wi + xm]) as f64 * exag) / (2.0 * dx_m);
                let dz_dy = ((elev[yp * wi + x] - elev[ym * wi + x]) as f64 * exag) / (2.0 * dy_m);
                let n = glam::DVec3::new(-dz_dx, dz_dy, 1.0).normalize();
                row.push(((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
                row.push(((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
                row.push(((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8);
            }
            row
        })
        .collect();

    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build normal map buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save normal map '{}': {e}", path.display()))
}

/// Exports a color-coded Shoreline Modifier Mask PNG.
pub fn export_shoreline_mask_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let raw: Vec<u8> = (0..(wi * hi))
        .into_par_iter()
        .flat_map_iter(|idx| {
            let x = idx % wi;
            let y = idx / wi;
            let u = (x as f64 + 0.5) / wi as f64;
            let v = (y as f64 + 0.5) / hi as f64;
            let cell = mesh.locate_cell(unit_from_uv(u, v));
            terrain.shoreline_mod[cell].overlay_rgb()
        })
        .collect();

    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build shoreline mask buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save shoreline mask '{}': {e}", path.display()))
}

/// Exports a hypsometric shaded-relief color map PNG.
pub fn export_shaded_color_png(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let elev = mesh.rasterize_scalar_f32(&terrain.elevation_m, wi, hi);

    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let liquid_rgb = params.liquid_cycle.properties.liquid_color;
    let sun = glam::Vec3::new(-0.55, 0.65, 0.52).normalize();
    let relief_scale = (max_el * 0.04).max(250.0);

    let raw: Vec<u8> = (0..hi)
        .into_par_iter()
        .flat_map(|y| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(hi - 1);
            let v_tex = (y as f64 + 0.5) / hi as f64;
            let mut row = Vec::with_capacity(wi * 3);
            for x in 0..wi {
                let xm = (x + wi - 1) % wi;
                let xp = (x + 1) % wi;
                let e = elev[y * wi + x];
                let u_tex = (x as f64 + 0.5) / wi as f64;
                let cell = locate_cell_organic(mesh, unit_from_uv(u_tex, v_tex));
                let is_land = terrain.land_mask[cell];
                let base = hypsometric_rgb(
                    e,
                    is_land,
                    sea,
                    min_dry,
                    min_bath,
                    max_el,
                    liquid_rgb,
                    terrain.two_tone_mode,
                );
                let shade = if is_land && !terrain.two_tone_mode {
                    let gx = (elev[y * wi + xp] - elev[y * wi + xm]) / relief_scale;
                    let gy = (elev[yp * wi + x] - elev[ym * wi + x]) / relief_scale;
                    let n = glam::Vec3::new(-gx, gy, 1.0).normalize();
                    (0.45 + 0.65 * n.dot(sun).max(0.0)).clamp(0.35, 1.15)
                } else {
                    1.0
                };
                row.push(((base[0] as f32 * shade).clamp(0.0, 255.0)) as u8);
                row.push(((base[1] as f32 * shade).clamp(0.0, 255.0)) as u8);
                row.push(((base[2] as f32 * shade).clamp(0.0, 255.0)) as u8);
            }
            row
        })
        .collect();

    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build shaded color buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save shaded map '{}': {e}", path.display()))
}

/// Exports the classified planetary **Biome Map PNG** (respecting the active Natural or High-Contrast palette).
pub fn export_biomes_png(
    path: &Path,
    mesh: &GeodesicMesh,
    biome_map: &BiomeMap,
    custom_biomes: &[CustomBiomeDef],
    palette: BiomePalette,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let raw: Vec<u8> = (0..(wi * hi))
        .into_par_iter()
        .flat_map_iter(|idx| {
            let x = idx % wi;
            let y = idx / wi;
            let u = (x as f64 + 0.5) / wi as f64;
            let v = (y as f64 + 0.5) / hi as f64;
            let cell = locate_cell_organic(mesh, unit_from_uv(u, v));
            let bid = biome_map.biome_id.get(cell).copied().unwrap_or(0);
            biome_color_and_name_with_palette(bid, custom_biomes, palette).0
        })
        .collect();
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build biome map buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save biome map '{}': {e}", path.display()))
}

/// Exports the **Rivers & Lakes Hydrology PNG** (freshwater/saline/playa lakes + Strahler-scaled river network).
pub fn export_rivers_and_lakes_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    hydrology: &HydrologyState,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let q_ref = (hydrology.max_discharge_m3s * 0.08).max(400.0);
    let mut raw: Vec<u8> = (0..(wi * hi))
        .into_par_iter()
        .flat_map_iter(|idx| {
            let x = idx % wi;
            let y = idx / wi;
            let u = (x as f64 + 0.5) / wi as f64;
            let v = (y as f64 + 0.5) / hi as f64;
            let dir = unit_from_uv(u, v);
            let cell = locate_cell_organic(mesh, dir);
            if !terrain.land_mask[cell] {
                return [14u8, 30, 56];
            }
            let lk = hydrology.lake_kind.get(cell).copied().unwrap_or(LakeKind::None);
            match lk {
                LakeKind::FreshwaterExorheic => [44, 152, 232],
                LakeKind::SalineEndorheic => [58, 198, 186],
                LakeKind::SaltFlatPlaya => [226, 218, 188],
                LakeKind::None => {
                    let ord = hydrology.strahler_order.get(cell).copied().unwrap_or(0);
                    let q = hydrology.discharge_m3s.get(cell).copied().unwrap_or(0.0);
                    if ord >= 1 && q > 5.0 {
                        let t = ((1.0 + q / q_ref).ln() / 2.4).clamp(0.15, 1.0);
                        let endo = hydrology.basin_is_endorheic.get(cell).copied().unwrap_or(false);
                        if endo {
                            [
                                (48.0 + 30.0 * t) as u8,
                                (140.0 + 78.0 * t) as u8,
                                (152.0 + 68.0 * t) as u8,
                            ]
                        } else {
                            [
                                (36.0 + 44.0 * t) as u8,
                                (118.0 + 96.0 * t) as u8,
                                (195.0 + 58.0 * t) as u8,
                            ]
                        }
                    } else {
                        [52, 66, 56]
                    }
                }
            }
        })
        .collect();

    // Rasterize crisp Strahler river polylines on top so narrow rivers stay continuous at 2K–8K!
    let n = mesh.cell_count().min(hydrology.flow_receiver.len());
    let draw_line = |buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rad: i32, col: [u8; 3]| {
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let steps = dx.max(dy).max(1);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let cx = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
            let cy = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
            for oy in -rad..=rad {
                let py = cy + oy;
                if py < 0 || py >= hi as i32 {
                    continue;
                }
                for ox in -rad..=rad {
                    if ox * ox + oy * oy > rad * rad + 1 {
                        continue;
                    }
                    let px = (cx + ox).rem_euclid(wi as i32);
                    let off = (py as usize * wi + px as usize) * 3;
                    buf[off] = col[0];
                    buf[off + 1] = col[1];
                    buf[off + 2] = col[2];
                }
            }
        }
    };

    for i in 0..n {
        let ord = hydrology.strahler_order[i];
        if ord == 0 {
            continue;
        }
        let r = hydrology.flow_receiver[i];
        if r == u32::MAX || (r as usize) >= n {
            continue;
        }
        let (u0, v0) = terranova_core::uv_from_unit(mesh.pos_dvec3(i));
        let (u1, v1) = terranova_core::uv_from_unit(mesh.pos_dvec3(r as usize));
        if (u1 - u0).abs() > 0.35 {
            continue;
        }
        let x0 = (u0 * wi as f64) as i32;
        let y0 = (v0 * hi as f64) as i32;
        let x1 = (u1 * wi as f64) as i32;
        let y1 = (v1 * hi as f64) as i32;
        let rad = ((ord.saturating_sub(1) as i32) * (wi as i32 / 1024).max(1) / 2).clamp(0, 4);
        let col = if hydrology.basin_is_endorheic[i] {
            [82, 224, 218]
        } else {
            [92, 192, 255]
        };
        draw_line(&mut raw, x0, y0, x1, y1, rad, col);
    }

    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build rivers/lakes buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save rivers/lakes map '{}': {e}", path.display()))
}

/// Exports the color-coded **Rainfall Basins / Watersheds PNG**.
pub fn export_rainfall_basins_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    hydrology: &HydrologyState,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let raw: Vec<u8> = (0..(wi * hi))
        .into_par_iter()
        .flat_map_iter(|idx| {
            let x = idx % wi;
            let y = idx / wi;
            let u = (x as f64 + 0.5) / wi as f64;
            let v = (y as f64 + 0.5) / hi as f64;
            let cell = locate_cell_organic(mesh, unit_from_uv(u, v));
            if !terrain.land_mask[cell] {
                return [16u8, 28, 48];
            }
            let bid = hydrology.basin_id.get(cell).copied().unwrap_or(0);
            if bid == 0 {
                return [62, 70, 78];
            }
            let endo = hydrology.basin_is_endorheic.get(cell).copied().unwrap_or(false);
            let h_u = (bid.wrapping_mul(2654435761)) ^ (bid >> 7);
            let r = 75 + ((h_u & 0xff) as u8 / 2);
            let g = 80 + (((h_u >> 8) & 0xff) as u8 / 2);
            let b = 75 + (((h_u >> 16) & 0xff) as u8 / 2);
            if endo {
                [(r as f32 * 0.72 + 56.0).min(255.0) as u8, (g as f32 * 0.85 + 32.0).min(255.0) as u8, (b as f32 * 0.65).min(255.0) as u8]
            } else {
                [r, g, b]
            }
        })
        .collect();
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build rainfall basins buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save rainfall basins map '{}': {e}", path.display()))
}

/// Exports the **Cryosphere & Glaciers PNG** (continental ice sheets, alpine glaciers, ice shelves, sea ice).
pub fn export_cryosphere_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    cryosphere: &CryosphereState,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let raw: Vec<u8> = (0..(wi * hi))
        .into_par_iter()
        .flat_map_iter(|idx| {
            let x = idx % wi;
            let y = idx / wi;
            let u = (x as f64 + 0.5) / wi as f64;
            let v = (y as f64 + 0.5) / hi as f64;
            let cell = locate_cell_organic(mesh, unit_from_uv(u, v));
            let cc = cryosphere
                .cryo_class
                .get(cell)
                .copied()
                .unwrap_or(CryoClass::IceFree);
            match cc {
                CryoClass::ContinentalIceSheet => [238, 246, 255],
                CryoClass::AlpineGlacier => [174, 224, 255],
                CryoClass::IceShelf => [124, 206, 248],
                CryoClass::PerennialSeaIce => [196, 226, 242],
                CryoClass::SeasonalSeaIce => [110, 158, 202],
                CryoClass::SeasonalSnow => [156, 178, 196],
                CryoClass::PermafrostTundra => [128, 148, 142],
                CryoClass::IceFree => {
                    if terrain.land_mask[cell] {
                        [64, 78, 66]
                    } else {
                        [18, 36, 66]
                    }
                }
            }
        })
        .collect();
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, h, raw)
        .ok_or_else(|| "Failed to build cryosphere buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save cryosphere map '{}': {e}", path.display()))
}

/// Shared physical hypsometric + bathymetric color palette supporting dry below-sea-level basins.
#[inline]
pub fn hypsometric_rgb(
    elev_m: f32,
    is_land: bool,
    sea_level_m: f32,
    min_dry_land_m: f32,
    min_bath_m: f32,
    max_el_m: f32,
    liquid_tint: [f32; 3],
    two_tone: bool,
) -> [u8; 3] {
    let rel = elev_m - sea_level_m;
    if two_tone {
        return if is_land {
            [110, 152, 92]
        } else {
            [
                (liquid_tint[0] * 140.0) as u8,
                (liquid_tint[1] * 175.0) as u8,
                (liquid_tint[2] * 215.0) as u8,
            ]
        };
    }

    if !is_land {
        let depth_norm = ((-rel).max(0.0) / (sea_level_m - min_bath_m).max(500.0)).clamp(0.0, 1.0);
        // Continental shelf bright teal-blue -> deep abyssal navy tinted by liquid cycle
        let shallow = [
            (liquid_tint[0] * 280.0 + 42.0).min(230.0),
            (liquid_tint[1] * 290.0 + 68.0).min(235.0),
            (liquid_tint[2] * 270.0 + 60.0).min(245.0),
        ];
        let deep = [
            (liquid_tint[0] * 55.0).max(6.0),
            (liquid_tint[1] * 75.0).max(14.0),
            (liquid_tint[2] * 115.0).max(32.0),
        ];
        let t = depth_norm.powf(0.55);
        return [
            lerp_u8(shallow[0], deep[0], t),
            lerp_u8(shallow[1], deep[1], t),
            lerp_u8(shallow[2], deep[2], t),
        ];
    }

    // Dry below-sea-level continental depressions (Dead Sea / Qattara / Rift basins)
    if rel < 0.0 {
        let dry_span = (sea_level_m - min_dry_land_m).max(50.0);
        let t = ((-rel) / dry_span).clamp(0.0, 1.0);
        return [
            lerp_u8(136.0, 108.0, t),
            lerp_u8(132.0, 74.0, t),
            lerp_u8(86.0, 52.0, t),
        ];
    }

    let h = (rel / (max_el_m - sea_level_m).max(500.0)).clamp(0.0, 1.0);
    // Hypsometric stops: coastal green -> lush plain -> warm highland -> rocky alpine -> snow peak
    const STOPS: &[(f32, [f32; 3])] = &[
        (0.00, [62.0, 128.0, 74.0]),
        (0.08, [96.0, 150.0, 82.0]),
        (0.22, [156.0, 174.0, 96.0]),
        (0.42, [186.0, 158.0, 108.0]),
        (0.64, [148.0, 118.0, 96.0]),
        (0.82, [156.0, 152.0, 152.0]),
        (1.00, [242.0, 246.0, 250.0]),
    ];

    for win in STOPS.windows(2) {
        let (t0, c0) = win[0];
        let (t1, c1) = win[1];
        if h <= t1 {
            let f = ((h - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            return [
                lerp_u8(c0[0], c1[0], f),
                lerp_u8(c0[1], c1[1], f),
                lerp_u8(c0[2], c1[2], f),
            ];
        }
    }
    [242, 246, 250]
}

#[inline]
fn lerp_u8(a: f32, b: f32, t: f32) -> u8 {
    (a + (b - a) * t).clamp(0.0, 255.0) as u8
}

/// Which Food / Habitability layer to export as a high-resolution equirectangular PNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoodExportLayer {
    SoilFertility,
    Farmland,
    Staples,
    Lifestyles,
    Population,
}

/// Exports the Surface Geology (14 bedrock & surficial rock classes) as an equirectangular RGB PNG.
pub fn export_geology_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    geology: &terranova_climate::GeologyState,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let mut rgb = vec![0u8; wi * hi * 3];
    rgb.par_chunks_mut(wi * 3).enumerate().for_each(|(y, row)| {
        let v = (y as f64 + 0.5) / hi as f64;
        for x in 0..wi {
            let u = (x as f64 + 0.5) / wi as f64;
            let dir = terranova_core::unit_from_uv(u, v);
            let cell = locate_cell_organic(mesh, dir);
            let col = if terrain.land_mask[cell] {
                geology.rock_class[cell].map_rgb()
            } else {
                [26, 46, 76]
            };
            let off = x * 3;
            row[off] = col[0];
            row[off + 1] = col[1];
            row[off + 2] = col[2];
        }
    });
    let img = image::RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| "Failed to construct geology PNG buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save '{}': {e}", path.display()))
}

/// Exports Mineral / Fuel / Tech-Age Resource Deposits as an equirectangular RGB PNG.
pub fn export_resources_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    geology: &terranova_climate::GeologyState,
    mode: terranova_climate::ResourceViewMode,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let mut rgb = vec![0u8; wi * hi * 3];
    rgb.par_chunks_mut(wi * 3).enumerate().for_each(|(y, row)| {
        let v = (y as f64 + 0.5) / hi as f64;
        for x in 0..wi {
            let u = (x as f64 + 0.5) / wi as f64;
            let dir = terranova_core::unit_from_uv(u, v);
            let col = sample_barycentric_rgb(mesh, dir, |c| {
                geology.resource_overlay_rgb(c, terrain.land_mask[c], mode)
            });
            let off = x * 3;
            row[off] = col[0];
            row[off + 1] = col[1];
            row[off + 2] = col[2];
        }
    });
    let img = image::RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| "Failed to construct resources PNG buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save '{}': {e}", path.display()))
}

/// Exports Soils, Farmland, Staples, Lifestyles, or Population Capacity as an equirectangular RGB PNG.
pub fn export_food_map_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    food: &terranova_climate::FoodState,
    layer: FoodExportLayer,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let mut rgb = vec![0u8; wi * hi * 3];
    rgb.par_chunks_mut(wi * 3).enumerate().for_each(|(y, row)| {
        let v = (y as f64 + 0.5) / hi as f64;
        for x in 0..wi {
            let u = (x as f64 + 0.5) / wi as f64;
            let dir = terranova_core::unit_from_uv(u, v);
            let col = match layer {
                FoodExportLayer::SoilFertility => {
                    sample_barycentric_rgb(mesh, dir, |c| food.soil_overlay_rgb(c, terrain.land_mask[c]))
                }
                FoodExportLayer::Farmland => {
                    sample_barycentric_rgb(mesh, dir, |c| food.farmland_overlay_rgb(c, terrain.land_mask[c]))
                }
                FoodExportLayer::Population => {
                    sample_barycentric_rgb(mesh, dir, |c| food.population_overlay_rgb(c, terrain.land_mask[c]))
                }
                FoodExportLayer::Staples => {
                    let cell = locate_cell_organic(mesh, dir);
                    if terrain.land_mask[cell] { food.best_staple[cell].map_rgb() } else { [20, 36, 58] }
                }
                FoodExportLayer::Lifestyles => {
                    let cell = locate_cell_organic(mesh, dir);
                    if terrain.land_mask[cell] { food.primary_lifestyle[cell].map_rgb() } else { [20, 36, 58] }
                }
            };
            let off = x * 3;
            row[off] = col[0];
            row[off + 1] = col[1];
            row[off + 2] = col[2];
        }
    });
    let img = image::RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| "Failed to construct food PNG buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save '{}': {e}", path.display()))
}

/// Exports named Mineral Districts (coordinates, commodity, richness, rock host & origin story) as CSV.
pub fn export_mineral_districts_csv(
    path: &Path,
    geology: &terranova_climate::GeologyState,
) -> Result<(), String> {
    let mut out = String::from("name,resource,lat_deg,lon_deg,richness,rock_host,origin_story\n");
    for d in &geology.districts {
        out.push_str(&format!(
            "\"{}\",\"{}\",{:.3},{:.3},{:.3},\"{}\",\"{}\"\n",
            d.name.replace('"', "'"),
            d.resource.label(),
            d.lat_deg,
            d.lon_deg,
            d.peak_richness,
            d.rock_host.label(),
            d.origin_story.replace('"', "'"),
        ));
    }
    std::fs::write(path, out).map_err(|e| format!("Failed to write '{}': {e}", path.display()))
}

/// Exports named Mineral Districts as a GeoJSON FeatureCollection for GIS / worldbuilding tools.
pub fn export_mineral_districts_geojson(
    path: &Path,
    geology: &terranova_climate::GeologyState,
) -> Result<(), String> {
    let features: Vec<serde_json::Value> = geology
        .districts
        .iter()
        .map(|d| {
            serde_json::json!({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [d.lon_deg, d.lat_deg]
                },
                "properties": {
                    "name": d.name,
                    "resource": d.resource.label(),
                    "richness": d.peak_richness,
                    "rock_host": d.rock_host.label(),
                    "origin_story": d.origin_story
                }
            })
        })
        .collect();
    let doc = serde_json::json!({
        "type": "FeatureCollection",
        "features": features
    });
    let text = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("Failed to serialize GeoJSON: {e}"))?;
    std::fs::write(path, text).map_err(|e| format!("Failed to write '{}': {e}", path.display()))
}

/// Export presentation style for single-asset & pack exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MapExportStyle {
    #[default]
    ColoredVisual,
    RawDataMask,
}

impl MapExportStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::ColoredVisual => "Colored Visual PNG (RGB)",
            Self::RawDataMask => "Raw Data / Mask PNG (8-bit Grayscale)",
        }
    }
}

/// Raw 8-bit grayscale/indexed data-mask layers for Surface Geology & Mineral Deposits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeologyMaskLayer {
    /// Exact categorical `RockClass as u8` (`0..=13`) for shader/engine ID lookup.
    RockClassId,
    /// Climate-adjusted mechanical rock hardness (`0..255` = `0.0..1.0`).
    RockHardness,
    /// Chemical/karst solubility (`0..255` = `0.0..1.0`).
    RockSolubility,
    /// Composite Bronze Age potential (`0..255` = `0.0..1.0`).
    BronzePotential,
    /// Composite Iron Age potential (`0..255` = `0.0..1.0`).
    IronPotential,
    /// Composite Fuel potential (`0..255` = `0.0..1.0`).
    FuelPotential,
    /// Individual deposit richness (`0..255` = `0.0..1.0`) for any of the 15 resources.
    SingleResource(terranova_climate::ResourceKind),
}

impl GeologyMaskLayer {
    pub fn file_stem(self) -> String {
        match self {
            Self::RockClassId => "geology_rock_class_id".to_owned(),
            Self::RockHardness => "geology_rock_hardness".to_owned(),
            Self::RockSolubility => "geology_rock_solubility".to_owned(),
            Self::BronzePotential => "geology_bronze_potential".to_owned(),
            Self::IronPotential => "geology_iron_potential".to_owned(),
            Self::FuelPotential => "geology_fuel_potential".to_owned(),
            Self::SingleResource(rk) => {
                let slug: String = rk
                    .label()
                    .to_lowercase()
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                format!("resource_{slug}")
            }
        }
    }
}

/// Raw 8-bit grayscale/indexed data-mask layers for Soils, Food & Population Capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoodMaskLayer {
    /// Exact categorical `SoilKind as u8` (`0..=10`).
    SoilKindId,
    /// Continuous soil fertility (`0..255` = `0.0..1.0`).
    SoilFertility,
    /// Continuous farmland suitability (`0..255` = `0.0..1.0`).
    FarmlandSuitability,
    /// Growing-season length (`0..255` normalized against `12 * year_length_scale` months).
    GrowingMonths,
    /// Annual harvests (`0..255` = `0.0..=3.0` harvests/yr).
    HarvestsPerYear,
    /// Exact categorical `StapleKind as u8` (`0..=7`).
    StapleKindId,
    /// Exact categorical `LifestyleKind as u8` (`0..=3`).
    LifestyleKindId,
    /// Log-normalized pre-industrial population density (`ln(1 + people_per_km2) / ln(1 + 250)`).
    PopulationDensityLog,
}

impl FoodMaskLayer {
    pub const ALL: [Self; 8] = [
        Self::SoilKindId,
        Self::SoilFertility,
        Self::FarmlandSuitability,
        Self::GrowingMonths,
        Self::HarvestsPerYear,
        Self::StapleKindId,
        Self::LifestyleKindId,
        Self::PopulationDensityLog,
    ];

    pub fn file_stem(self) -> &'static str {
        match self {
            Self::SoilKindId => "food_soil_kind_id",
            Self::SoilFertility => "food_soil_fertility",
            Self::FarmlandSuitability => "food_farmland_suitability",
            Self::GrowingMonths => "food_growing_months",
            Self::HarvestsPerYear => "food_harvests_per_year",
            Self::StapleKindId => "food_staple_kind_id",
            Self::LifestyleKindId => "food_lifestyle_kind_id",
            Self::PopulationDensityLog => "food_population_density_log",
        }
    }
}

/// Exports a single 8-bit grayscale/indexed data mask PNG for Surface Geology or any Mineral Resource.
pub fn export_geology_mask_png(
    path: &Path,
    mesh: &GeodesicMesh,
    geology: &terranova_climate::GeologyState,
    layer: GeologyMaskLayer,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let mut gray = vec![0u8; wi * hi];
    gray.par_chunks_mut(wi).enumerate().for_each(|(y, row)| {
        let v = (y as f64 + 0.5) / hi as f64;
        for (x, px) in row.iter_mut().enumerate() {
            let u = (x as f64 + 0.5) / wi as f64;
            let dir = terranova_core::unit_from_uv(u, v);
            *px = match layer {
                GeologyMaskLayer::RockClassId => {
                    let cell = locate_cell_organic(mesh, dir);
                    geology.rock_class[cell] as u8
                }
                GeologyMaskLayer::RockHardness => {
                    (mesh.sample_f32(&geology.hardness, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                }
                GeologyMaskLayer::RockSolubility => {
                    (mesh.sample_f32(&geology.solubility, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                }
                GeologyMaskLayer::BronzePotential => {
                    (mesh.sample_f32(&geology.bronze_potential, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                }
                GeologyMaskLayer::IronPotential => {
                    (mesh.sample_f32(&geology.iron_potential, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                }
                GeologyMaskLayer::FuelPotential => {
                    (mesh.sample_f32(&geology.fuel_potential, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                }
                GeologyMaskLayer::SingleResource(rk) => {
                    (mesh.sample_f32(&geology.resource_richness[rk.idx()], dir).clamp(0.0, 1.0) * 255.0).round()
                        as u8
                }
            };
        }
    });
    let img = image::GrayImage::from_raw(w, h, gray)
        .ok_or_else(|| "Failed to construct geology mask PNG buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save '{}': {e}", path.display()))
}

/// Exports a single 8-bit grayscale/indexed data mask PNG for Soils, Food, Staples, Lifestyles, or Population.
pub fn export_food_mask_png(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    food: &terranova_climate::FoodState,
    layer: FoodMaskLayer,
    resolution: ExportResolution,
) -> Result<(), String> {
    let (w, h) = resolution.dims();
    let wi = w as usize;
    let hi = h as usize;
    let max_months = (12.0 * food.year_length_scale).max(1.0);
    let pop_denom = (1.0_f32 + 250.0).ln();
    let mut gray = vec![0u8; wi * hi];
    gray.par_chunks_mut(wi).enumerate().for_each(|(y, row)| {
        let v = (y as f64 + 0.5) / hi as f64;
        for (x, px) in row.iter_mut().enumerate() {
            let u = (x as f64 + 0.5) / wi as f64;
            let dir = terranova_core::unit_from_uv(u, v);
            let cell = locate_cell_organic(mesh, dir);
            let is_l = terrain.land_mask[cell];
            *px = if !is_l {
                0
            } else {
                match layer {
                    FoodMaskLayer::SoilKindId => food.soil_kind[cell] as u8,
                    FoodMaskLayer::SoilFertility => {
                        (mesh.sample_f32(&food.soil_fertility, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                    }
                    FoodMaskLayer::FarmlandSuitability => {
                        (mesh.sample_f32(&food.farmland_score, dir).clamp(0.0, 1.0) * 255.0).round() as u8
                    }
                    FoodMaskLayer::GrowingMonths => {
                        ((mesh.sample_f32(&food.growing_months_watered, dir) / max_months).clamp(0.0, 1.0) * 255.0)
                            .round() as u8
                    }
                    FoodMaskLayer::HarvestsPerYear => {
                        ((mesh.sample_f32(&food.harvests_per_year, dir) / 3.0).clamp(0.0, 1.0) * 255.0).round() as u8
                    }
                    FoodMaskLayer::StapleKindId => food.best_staple[cell] as u8,
                    FoodMaskLayer::LifestyleKindId => food.primary_lifestyle[cell] as u8,
                    FoodMaskLayer::PopulationDensityLog => {
                        let d = mesh.sample_f32(&food.people_per_km2, dir).max(0.0);
                        (((1.0 + d).ln() / pop_denom).clamp(0.0, 1.0) * 255.0).round() as u8
                    }
                }
            };
        }
    });
    let img = image::GrayImage::from_raw(w, h, gray)
        .ok_or_else(|| "Failed to construct food mask PNG buffer".to_owned())?;
    img.save(path)
        .map_err(|e| format!("Failed to save '{}': {e}", path.display()))
}

/// Exports a complete organized folder pack of Geology, Minerals (all 15 resources) & Food/Habitability maps,
/// raw 8-bit data masks, and Mineral Districts CSV/GeoJSON + `pack_manifest.json`.
#[allow(clippy::too_many_arguments)]
pub fn export_geology_food_pack(
    dir: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    geology: Option<&terranova_climate::GeologyState>,
    food: Option<&terranova_climate::FoodState>,
    resolution: ExportResolution,
    include_colored: bool,
    include_masks: bool,
) -> Result<usize, String> {
    if geology.is_none() && food.is_none() {
        return Err("Solve Surface Geology or Soils & Food before exporting a pack".to_owned());
    }
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create folder '{}': {e}", dir.display()))?;
    let colored_dir = dir.join("colored");
    let masks_dir = dir.join("masks");
    let res_masks_dir = masks_dir.join("resources");
    let data_dir = dir.join("data");
    if include_colored {
        std::fs::create_dir_all(&colored_dir).map_err(|e| e.to_string())?;
    }
    if include_masks {
        std::fs::create_dir_all(&masks_dir).map_err(|e| e.to_string())?;
        if geology.is_some() {
            std::fs::create_dir_all(&res_masks_dir).map_err(|e| e.to_string())?;
        }
    }
    std::fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;

    let mut written = 0usize;

    if let Some(geo) = geology {
        if include_colored {
            export_geology_png(&colored_dir.join("surface_geology.png"), mesh, terrain, geo, resolution)?;
            written += 1;
            for (fname, mode) in [
                ("resources_all.png", terranova_climate::ResourceViewMode::ByTechAge(terranova_climate::TechAge::AllResources)),
                ("resources_bronze_age.png", terranova_climate::ResourceViewMode::ByTechAge(terranova_climate::TechAge::Bronze)),
                ("resources_iron_age.png", terranova_climate::ResourceViewMode::ByTechAge(terranova_climate::TechAge::Iron)),
                ("potential_bronze.png", terranova_climate::ResourceViewMode::BronzePotential),
                ("potential_iron.png", terranova_climate::ResourceViewMode::IronPotential),
                ("potential_fuel.png", terranova_climate::ResourceViewMode::FuelPotential),
            ] {
                export_resources_png(&colored_dir.join(fname), mesh, terrain, geo, mode, resolution)?;
                written += 1;
            }
        }
        if include_masks {
            for layer in [
                GeologyMaskLayer::RockClassId,
                GeologyMaskLayer::RockHardness,
                GeologyMaskLayer::RockSolubility,
                GeologyMaskLayer::BronzePotential,
                GeologyMaskLayer::IronPotential,
                GeologyMaskLayer::FuelPotential,
            ] {
                let p = masks_dir.join(format!("{}.png", layer.file_stem()));
                export_geology_mask_png(&p, mesh, geo, layer, resolution)?;
                written += 1;
            }
            for rk in terranova_climate::ResourceKind::ALL {
                let layer = GeologyMaskLayer::SingleResource(rk);
                let p = res_masks_dir.join(format!("{}.png", layer.file_stem()));
                export_geology_mask_png(&p, mesh, geo, layer, resolution)?;
                written += 1;
            }
        }
        export_mineral_districts_csv(&data_dir.join("mineral_districts.csv"), geo)?;
        export_mineral_districts_geojson(&data_dir.join("mineral_districts.geojson"), geo)?;
        written += 2;
    }

    if let Some(fd) = food
        && fd.is_water_world
    {
        if include_colored {
            for (fname, layer) in [
                ("soil_fertility.png", FoodExportLayer::SoilFertility),
                ("farmland_suitability.png", FoodExportLayer::Farmland),
                ("staple_foods.png", FoodExportLayer::Staples),
                ("primary_lifestyles.png", FoodExportLayer::Lifestyles),
                ("population_capacity.png", FoodExportLayer::Population),
            ] {
                export_food_map_png(&colored_dir.join(fname), mesh, terrain, fd, layer, resolution)?;
                written += 1;
            }
        }
        if include_masks {
            for layer in FoodMaskLayer::ALL {
                let p = masks_dir.join(format!("{}.png", layer.file_stem()));
                export_food_mask_png(&p, mesh, terrain, fd, layer, resolution)?;
                written += 1;
            }
        }
    }

    let (w, h) = resolution.dims();
    let manifest = serde_json::json!({
        "generator": format!("Astride-Terranova {}", env!("CARGO_PKG_VERSION")),
        "resolution": [w, h],
        "projection": "Equirectangular 2:1 (u=0 -> -180 lon, v=0 -> +90 lat)",
        "include_colored": include_colored,
        "include_masks": include_masks,
        "has_geology": geology.is_some(),
        "has_food": food.is_some_and(|f| f.is_water_world),
        "rock_class_ids": terranova_climate::RockClass::ALL.iter().enumerate().map(|(i, r)| (i, r.label())).collect::<Vec<_>>(),
        "soil_kind_ids": terranova_climate::SoilKind::ALL.iter().enumerate().map(|(i, s)| (i, s.label())).collect::<Vec<_>>(),
        "staple_kind_ids": terranova_climate::StapleKind::ALL.iter().enumerate().map(|(i, s)| (i, s.label())).collect::<Vec<_>>(),
        "lifestyle_kind_ids": terranova_climate::LifestyleKind::ALL.iter().enumerate().map(|(i, l)| (i, l.label())).collect::<Vec<_>>(),
        "files_written": written + 1
    });
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(data_dir.join("pack_manifest.json"), text).map_err(|e| e.to_string())?;
    Ok(written + 1)
}

/// Exports a full planetary map pack (Terrain + Biomes/Hydrology/Cryosphere + Geology & Food + CSV/GeoJSON) into `dir`.
#[allow(clippy::too_many_arguments)]
pub fn export_full_world_pack(
    dir: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    hydrology: Option<&terranova_climate::HydrologyState>,
    cryosphere: Option<&terranova_climate::CryosphereState>,
    biome_map: Option<&terranova_climate::BiomeMap>,
    custom_biomes: &[terranova_climate::CustomBiomeDef],
    biome_palette: BiomePalette,
    geology: Option<&terranova_climate::GeologyState>,
    food: Option<&terranova_climate::FoodState>,
    resolution: ExportResolution,
    include_colored: bool,
    include_masks: bool,
) -> Result<usize, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create folder '{}': {e}", dir.display()))?;
    let terrain_dir = dir.join("terrain");
    std::fs::create_dir_all(&terrain_dir).map_err(|e| e.to_string())?;
    let mut written = 0usize;

    let hm_opts = HeightmapExportOptions {
        resolution,
        format: HeightmapFormat::Png16,
        include_bathymetry: true,
    };
    export_heightmap(&terrain_dir.join("heightmap_16bit.png"), mesh, params, terrain, &hm_opts)?;
    export_shaded_color_png(&terrain_dir.join("shaded_color.png"), mesh, params, terrain, resolution)?;
    export_landmask_png(&terrain_dir.join("landmask.png"), mesh, terrain, resolution)?;
    export_normal_map_png(&terrain_dir.join("normal_map.png"), mesh, params, terrain, resolution, 2.0)?;
    export_shoreline_mask_png(&terrain_dir.join("shoreline_mask.png"), mesh, terrain, resolution)?;
    written += 5;

    if biome_map.is_some() || hydrology.is_some() || cryosphere.is_some() {
        let clim_dir = dir.join("climate_and_biomes");
        std::fs::create_dir_all(&clim_dir).map_err(|e| e.to_string())?;
        if let Some(bm) = biome_map {
            export_biomes_png(
                &clim_dir.join("biomes.png"),
                mesh,
                bm,
                custom_biomes,
                biome_palette,
                resolution,
            )?;
            written += 1;
        }
        if let Some(hy) = hydrology {
            export_rivers_and_lakes_png(&clim_dir.join("rivers_and_lakes.png"), mesh, terrain, hy, resolution)?;
            export_rainfall_basins_png(&clim_dir.join("rainfall_and_basins.png"), mesh, terrain, hy, resolution)?;
            written += 2;
        }
        if let Some(cr) = cryosphere {
            export_cryosphere_png(&clim_dir.join("cryosphere.png"), mesh, terrain, cr, resolution)?;
            written += 1;
        }
    }

    if geology.is_some() || food.is_some() {
        let gf_dir = dir.join("geology_and_food");
        written += export_geology_food_pack(
            &gf_dir,
            mesh,
            terrain,
            geology,
            food,
            resolution,
            include_colored,
            include_masks,
        )?;
    }

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::{AspectFitMode, MapImportKind, MapImportOptions, import_map_to_terrain};
    use terranova_tectonics::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn export_and_reimport_16bit_png_and_r16_roundtrip() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());

        let tmp = std::env::temp_dir();
        let png_path = tmp.join("terranova_test_hm.png");
        let r16_path = tmp.join("terranova_test_hm.r16");
        let mask_path = tmp.join("terranova_test_mask.png");

        let opts_png = HeightmapExportOptions {
            resolution: ExportResolution::Res1024,
            format: HeightmapFormat::Png16,
            include_bathymetry: true,
        };
        export_heightmap(&png_path, &mesh, &params, &terrain, &opts_png).unwrap();

        let opts_r16 = HeightmapExportOptions {
            resolution: ExportResolution::Res1024,
            format: HeightmapFormat::RawR16,
            include_bathymetry: true,
        };
        export_heightmap(&r16_path, &mesh, &params, &terrain, &opts_r16).unwrap();
        export_landmask_png(&mask_path, &mesh, &terrain, ExportResolution::Res1024).unwrap();

        // Re-import the 16-bit heightmap and verify elevation stays consistent
        let imp_opts = MapImportOptions {
            kind: MapImportKind::Heightmap {
                min_elevation_m: params.min_bathymetry_m as f32,
                max_elevation_m: params.max_elevation_m as f32,
                invert: false,
                grayscale_mode: crate::import::GrayscaleConversion::LuminanceRec709,
            },
            aspect_fit: AspectFitMode::Stretch,
            ..Default::default()
        };
        let (reimp, rep) = import_map_to_terrain(&r16_path, &mesh, &params, &imp_opts).unwrap();
        assert_eq!((rep.src_width, rep.src_height), (1024, 512));
        let orig_land = terrain.land_area_fraction(&mesh);
        assert!(
            (reimp.land_area_fraction(&mesh) - orig_land).abs() < 0.03,
            "land fraction drifted too far across r16 export/import"
        );

        // Re-import landmask in Two-Tone mode
        let tt_opts = MapImportOptions {
            kind: MapImportKind::TwoToneLandmask {
                threshold: 0.5,
                invert_land: false,
                detect_ocean_blue: false,
            },
            aspect_fit: AspectFitMode::Stretch,
            ..Default::default()
        };
        let (tt_terrain, tt_rep) =
            import_map_to_terrain(&mask_path, &mesh, &params, &tt_opts).unwrap();
        assert!(tt_terrain.two_tone_mode);
        assert!(tt_rep.landmass_count > 0);

        let _ = std::fs::remove_file(png_path);
        let _ = std::fs::remove_file(r16_path);
        let _ = std::fs::remove_file(mask_path);
    }
}
