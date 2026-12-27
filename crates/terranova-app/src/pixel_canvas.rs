//! True Non-Mesh 2D Equirectangular Pixel Map Editor supporting up to `L10`-equivalent
//! resolution (`16384 × 8192`, 134M pixels) for both scratch Two-Tone/Heightmap creation
//! AND full-resolution editing of imported maps — with Coast/Shoreline masks, 14 Height-Biome
//! Relief masks, Ocean Depth hints, all 5 brush shapes, sparse-patch Undo/Redo, zoom-adaptive
//! crisp detail tiles, and parallel baking onto `L5–L10` geodesic meshes.

use std::f64::consts::PI;
use std::path::Path;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, TextureHandle, Vec2};
use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use image::DynamicImage;
use rayon::prelude::*;
use terranova_core::{
    GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier, TerrainRegionKind,
    lat_lon_from_unit, unit_from_uv, uv_from_unit,
};
use terranova_format::{
    AspectFitMode, GrayscaleConversion, MapImportKind, MapImportOptions, hypsometric_rgb,
    map_globe_uv_to_source,
};
use terranova_tectonics::{
    BrushKind, BrushSettings, BrushShape, ReliefSynthConfig, brush_preview_outline_units,
    segment_landmasses, synthesize_nontectonic_terrain_from_masks,
};

use crate::render_2d::{compute_map_rect, visible_uv_window};
use crate::state::{MapOverlay, PREVIEW_TEX_H, PREVIEW_TEX_W};

pub const PIXEL_DETAIL_W: usize = 960;
pub const PIXEL_DETAIL_H: usize = 540;
pub const MAX_PIXEL_WIDTH: u32 = 16_384;
pub const MAX_PIXEL_HEIGHT: u32 = 8_192;

#[inline]
fn shoreline_to_u8(s: ShorelineModifier) -> u8 {
    ShorelineModifier::ALL
        .iter()
        .position(|&x| x == s)
        .unwrap_or(0) as u8
}

#[inline]
fn u8_to_shoreline(v: u8) -> ShorelineModifier {
    ShorelineModifier::ALL
        .get(v as usize)
        .copied()
        .unwrap_or(ShorelineModifier::NormalBeach)
}

#[inline]
fn region_to_u8(r: TerrainRegionKind) -> u8 {
    TerrainRegionKind::ALL
        .iter()
        .position(|&x| x == r)
        .unwrap_or(0) as u8
}

#[inline]
fn u8_to_region(v: u8) -> TerrainRegionKind {
    TerrainRegionKind::ALL
        .get(v as usize)
        .copied()
        .unwrap_or(TerrainRegionKind::Auto)
}

#[inline]
fn encode_elev(e_m: f32, min_bath: f32, max_el: f32) -> u16 {
    let span = (max_el - min_bath).max(1.0);
    (((e_m - min_bath) / span).clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[inline]
fn decode_elev(v: u16, min_bath: f32, max_el: f32) -> f32 {
    let span = (max_el - min_bath).max(1.0);
    min_bath + (v as f32 / 65535.0) * span
}

/// Memory-efficient undo record: stores either small changed rectangular tiles (for instant
/// O(brush_area) Undo/Redo even at `16384×8192`!) or a full buffer snapshot for global ops.
#[derive(Clone)]
struct PixelRectPatch {
    x0: u32,
    y0: u32,
    pw: u32,
    ph: u32,
    land: Vec<u8>,
    elev: Vec<u16>,
    relief: Vec<u8>,
    shore: Vec<u8>,
    bath: Vec<i8>,
}

#[derive(Clone)]
enum PixelUndoEntry {
    Patches {
        patches: Vec<PixelRectPatch>,
        prev_two_tone: bool,
    },
    Full {
        land: Vec<u8>,
        elev: Vec<u16>,
        relief: Vec<u8>,
        shore: Vec<u8>,
        bath: Vec<i8>,
        two_tone: bool,
    },
}

/// High-resolution Non-Mesh 2D Pixel Map Canvas (supports `512×256` L5 up to `16384×8192` L10).
pub struct PixelMapCanvas {
    pub width: u32,
    pub height: u32,
    pub two_tone_mode: bool,

    pub land_mask: Vec<u8>,
    pub elev_u16: Vec<u16>,
    pub relief_mask: Vec<u8>,
    pub shoreline_mod: Vec<u8>,
    pub bath_hint: Vec<i8>,

    // Interactive editor state (mirrors WorldState 2D editor controls)
    pub brush: BrushSettings,
    pub overlay: MapOverlay,
    pub pan: [f32; 2],
    pub zoom: f32,
    pub show_legend: bool,
    pub show_hillshade: bool,
    pub show_contours: bool,
    pub show_graticule: bool,
    pub hover_uv: Option<(f64, f64)>,
    pub hover_unit: Option<DVec3>,
    pub stroke_in_progress: bool,

    // Cached overview (1024x512) & zoom-adaptive crisp detail tile (960x540)
    pub overview_rgba: Vec<u8>,
    pub overview_dirty: bool,
    pub overview_rev: u64,
    pub detail_rgba: Vec<u8>,
    pub detail_uv: [f64; 4],
    pub detail_rev: u64,
    pub detail_active: bool,

    // Cached quick telemetry
    pub land_fraction_cached: f32,
    pub relief_painted_pixels: usize,
    pub coast_painted_pixels: usize,

    // Sparse-patch & full Undo/Redo stacks
    undo_stack: Vec<PixelUndoEntry>,
    redo_stack: Vec<PixelUndoEntry>,
    /// Active drag stroke accumulator (coalesces a whole drag into one clean Undo step!)
    active_stroke_patches: Vec<PixelRectPatch>,
    active_stroke_prev_tt: bool,
    /// Tracks whether the user has painted/modified this pixel canvas since last Save Draft.
    pub has_unsaved_changes: bool,
}

impl PixelMapCanvas {
    /// Creates a blank 2:1 non-mesh pixel canvas up to `16384 × 8192` (L10).
    pub fn new_blank(width: u32, height: u32, two_tone_mode: bool, planet: &PlanetParams) -> Self {
        let w = width.clamp(256, MAX_PIXEL_WIDTH);
        let h = height.clamp(128, MAX_PIXEL_HEIGHT);
        let n = (w as usize) * (h as usize);

        let sea = planet.sea_level_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let dry_planet = !planet.has_surface_liquid();

        let init_el = if dry_planet {
            encode_elev(sea + 120.0, min_bath, max_el)
        } else {
            encode_elev(sea - 2800.0, min_bath, max_el)
        };
        let init_land = if dry_planet { 1u8 } else { 0u8 };

        let mut brush = BrushSettings {
            radius_km: (planet.diameter_km * 0.045).clamp(20.0, 4_000.0),
            ..Default::default()
        };
        brush.kind = if two_tone_mode {
            BrushKind::PaintLand
        } else {
            BrushKind::RaiseTerrain
        };

        Self {
            width: w,
            height: h,
            two_tone_mode,
            land_mask: vec![init_land; n],
            elev_u16: vec![init_el; n],
            relief_mask: vec![0u8; n],
            shoreline_mod: vec![0u8; n],
            bath_hint: vec![0i8; n],
            brush,
            overlay: if two_tone_mode {
                MapOverlay::ReliefMasks
            } else {
                MapOverlay::Elevation
            },
            pan: [0.0, 0.0],
            zoom: 1.0,
            show_legend: true,
            show_hillshade: true,
            show_contours: false,
            show_graticule: true,
            hover_uv: None,
            hover_unit: None,
            stroke_in_progress: false,
            overview_rgba: vec![0u8; PREVIEW_TEX_W * PREVIEW_TEX_H * 4],
            overview_dirty: true,
            overview_rev: 0,
            detail_rgba: Vec::new(),
            detail_uv: [0.0, 0.0, 1.0, 1.0],
            detail_rev: u64::MAX,
            detail_active: false,
            land_fraction_cached: if dry_planet { 1.0 } else { 0.0 },
            relief_painted_pixels: 0,
            coast_painted_pixels: 0,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            active_stroke_patches: Vec::new(),
            active_stroke_prev_tt: two_tone_mode,
            has_unsaved_changes: false,
        }
    }

    /// Captures the raw pixel/mask layers and returns a `Send` background writer for `.tnpx` drafts.
    pub fn build_async_draft_save_task(
        &self,
        path: std::path::PathBuf,
    ) -> Box<dyn FnOnce() -> Result<(), String> + Send> {
        let width = self.width;
        let height = self.height;
        let two_tone_mode = self.two_tone_mode;
        let land_mask = self.land_mask.clone();
        let elev_u16 = self.elev_u16.clone();
        let relief_mask = self.relief_mask.clone();
        let shoreline_mod = self.shoreline_mod.clone();
        let bath_hint = self.bath_hint.clone();
        Box::new(move || {
            Self::write_draft_file_raw(
                &path,
                width,
                height,
                two_tone_mode,
                &land_mask,
                &elev_u16,
                &relief_mask,
                &shoreline_mod,
                &bath_hint,
            )
        })
    }

    fn write_draft_file_raw(
        path: &Path,
        width: u32,
        height: u32,
        two_tone_mode: bool,
        land_mask: &[u8],
        elev_u16: &[u16],
        relief_mask: &[u8],
        shoreline_mod: &[u8],
        bath_hint: &[i8],
    ) -> Result<(), String> {
        use std::io::Write;
        let tmp = path.with_extension("tnpx.tmp");
        {
            let mut f = std::fs::File::create(&tmp)
                .map_err(|e| format!("Failed to create '{}': {e}", tmp.display()))?;
            f.write_all(b"TNPX1\0")
                .map_err(|e| format!("Failed to write header: {e}"))?;
            f.write_all(&width.to_le_bytes())
                .map_err(|e| format!("Failed to write width: {e}"))?;
            f.write_all(&height.to_le_bytes())
                .map_err(|e| format!("Failed to write height: {e}"))?;
            f.write_all(&[u8::from(two_tone_mode)])
                .map_err(|e| format!("Failed to write mode: {e}"))?;

            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            enc.write_all(land_mask)
                .map_err(|e| format!("Failed to compress land mask: {e}"))?;
            let elev_bytes: &[u8] = bytemuck::cast_slice(elev_u16);
            enc.write_all(elev_bytes)
                .map_err(|e| format!("Failed to compress elevation: {e}"))?;
            enc.write_all(relief_mask)
                .map_err(|e| format!("Failed to compress relief mask: {e}"))?;
            enc.write_all(shoreline_mod)
                .map_err(|e| format!("Failed to compress shoreline mod: {e}"))?;
            let bath_u8: &[u8] = bytemuck::cast_slice(bath_hint);
            enc.write_all(bath_u8)
                .map_err(|e| format!("Failed to compress bathymetry: {e}"))?;
            let mut inner = enc
                .finish()
                .map_err(|e| format!("Failed to finish .tnpx draft: {e}"))?;
            inner
                .flush()
                .map_err(|e| format!("Failed to flush .tnpx draft: {e}"))?;
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("Failed to finalize '{}': {e}", path.display())
        })
    }

    /// Saves the full 2D Pixel Map Editor canvas (landmask, 16-bit elevation, relief masks,
    /// coast/shoreline modifiers, and bathymetry hints) atomically to a compact gzipped `.tnpx` draft!
    pub fn save_draft_file(&mut self, path: &Path) -> Result<(), String> {
        Self::write_draft_file_raw(
            path,
            self.width,
            self.height,
            self.two_tone_mode,
            &self.land_mask,
            &self.elev_u16,
            &self.relief_mask,
            &self.shoreline_mod,
            &self.bath_hint,
        )?;
        self.has_unsaved_changes = false;
        Ok(())
    }

    /// Loads a previously saved `.tnpx` 2D Pixel Map Editor draft with full mask & elevation fidelity.
    pub fn load_draft_file(path: &Path, planet: &PlanetParams) -> Result<Self, String> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
        let mut hdr = [0u8; 15];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("Failed to read .tnpx header: {e}"))?;
        if &hdr[0..6] != b"TNPX1\0" {
            return Err("File is not a valid Terranova Pixel Draft (.tnpx)".to_owned());
        }
        let width = u32::from_le_bytes([hdr[6], hdr[7], hdr[8], hdr[9]]);
        let height = u32::from_le_bytes([hdr[10], hdr[11], hdr[12], hdr[13]]);
        let two_tone_mode = hdr[14] != 0;
        if width < 256 || width > MAX_PIXEL_WIDTH || height < 128 || height > MAX_PIXEL_HEIGHT {
            return Err(format!("Unsupported .tnpx dimensions {width}×{height}"));
        }
        let n = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "Pixel dimensions overflow".to_owned())?;
        let mut dec = flate2::read::GzDecoder::new(f);
        let mut land_mask = vec![0u8; n];
        let mut elev_bytes = vec![0u8; n * 2];
        let mut relief_mask = vec![0u8; n];
        let mut shoreline_mod = vec![0u8; n];
        let mut bath_u8 = vec![0u8; n];
        dec.read_exact(&mut land_mask)
            .map_err(|e| format!("Truncated land mask in .tnpx: {e}"))?;
        dec.read_exact(&mut elev_bytes)
            .map_err(|e| format!("Truncated elevation in .tnpx: {e}"))?;
        dec.read_exact(&mut relief_mask)
            .map_err(|e| format!("Truncated relief mask in .tnpx: {e}"))?;
        dec.read_exact(&mut shoreline_mod)
            .map_err(|e| format!("Truncated shoreline mask in .tnpx: {e}"))?;
        dec.read_exact(&mut bath_u8)
            .map_err(|e| format!("Truncated bathymetry in .tnpx: {e}"))?;

        let elev_u16: Vec<u16> = elev_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let bath_hint: Vec<i8> = bath_u8.into_iter().map(|b| b as i8).collect();

        let mut canvas = Self::new_blank(width, height, two_tone_mode, planet);
        canvas.land_mask = land_mask;
        canvas.elev_u16 = elev_u16;
        canvas.relief_mask = relief_mask;
        canvas.shoreline_mod = shoreline_mod;
        canvas.bath_hint = bath_hint;
        canvas.refresh_stats();
        canvas.mark_dirty();
        canvas.has_unsaved_changes = false;
        Ok(canvas)
    }

    /// Loads an existing map file (`.png`, `.jpg`, `.tif`, `.bmp`, or raw `.r16`) directly into a
    /// full-resolution non-mesh `PixelMapCanvas` up to `16384 × 8192` (`L10`), preserving crisp
    /// pixel detail without geodesic mesh quantization!
    pub fn from_imported_file(
        path: &Path,
        opts: &MapImportOptions,
        planet: &PlanetParams,
        target_dims: Option<(u32, u32)>,
    ) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        enum SrcImg {
            Gray16 { w: u32, h: u32, data: Vec<u16> },
            Rgb8 { w: u32, h: u32, data: Vec<u8> },
        }

        let src = if ext == "r16" || ext == "raw" {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
            if bytes.len() < 8 || bytes.len() % 2 != 0 {
                return Err("Raw .r16/.raw file must have an even byte length".to_owned());
            }
            let px = bytes.len() / 2;
            let h = ((px as f64) * 0.5).sqrt().round() as usize;
            let w = h * 2;
            if w * h != px || w == 0 {
                return Err(format!("Raw .r16 pixel count ({px}) is not a 2:1 grid"));
            }
            let mut data = Vec::with_capacity(px);
            for chunk in bytes.chunks_exact(2) {
                data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            SrcImg::Gray16 {
                w: w as u32,
                h: h as u32,
                data,
            }
        } else {
            let dyn_img = image::open(path)
                .map_err(|e| format!("Failed to decode image '{}': {e}", path.display()))?;
            match dyn_img {
                DynamicImage::ImageLuma16(g) => SrcImg::Gray16 {
                    w: g.width(),
                    h: g.height(),
                    data: g.into_raw(),
                },
                DynamicImage::ImageLuma8(g) => {
                    let (w, h) = (g.width(), g.height());
                    let data = g.into_raw().into_iter().map(|b| (b as u16) * 257).collect();
                    SrcImg::Gray16 { w, h, data }
                }
                other => {
                    let rgb = other.into_rgb8();
                    SrcImg::Rgb8 {
                        w: rgb.width(),
                        h: rgb.height(),
                        data: rgb.into_raw(),
                    }
                }
            }
        };

        let (src_w, src_h) = match &src {
            SrcImg::Gray16 { w, h, .. } | SrcImg::Rgb8 { w, h, .. } => (*w, *h),
        };

        // Choose output 2:1 pixel resolution: preserve native sharpness all the way up to 16384x8192 (L10)!
        let (out_w, out_h) = if let Some((tw, th)) = target_dims {
            (
                tw.clamp(256, MAX_PIXEL_WIDTH),
                th.clamp(128, MAX_PIXEL_HEIGHT),
            )
        } else {
            let ideal_w = src_w.max(src_h.saturating_mul(2)).clamp(512, MAX_PIXEL_WIDTH);
            // Round nicely to even dimensions
            let w_even = (ideal_w & !1).max(512);
            let h_even = (w_even / 2).clamp(256, MAX_PIXEL_HEIGHT);
            (w_even, h_even)
        };

        let sea = planet.sea_level_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let has_liq = planet.has_surface_liquid();
        let adj = opts.adjustments;
        let wrap_x = opts.source_projection.wraps_horizontally()
            && matches!(opts.aspect_fit, AspectFitMode::Stretch | AspectFitMode::TileWrap);

        let sample_luma = |su: f64, sv: f64, conv: GrayscaleConversion| -> f64 {
            let wf = src_w as f64;
            let hf = src_h as f64;
            let fx = su * (wf - 1.0).max(0.0);
            let fy = sv * (hf - 1.0).max(0.0);
            let x0 = (fx.floor() as isize).clamp(0, src_w as isize - 1) as usize;
            let y0 = (fy.floor() as isize).clamp(0, src_h as isize - 1) as usize;
            let x1 = if wrap_x {
                (x0 + 1) % (src_w as usize)
            } else {
                (x0 + 1).min(src_w as usize - 1)
            };
            let y1 = (y0 + 1).min(src_h as usize - 1);
            let tx = fx - fx.floor();
            let ty = fy - fy.floor();

            let at = |x: usize, y: usize| -> f64 {
                let idx = y * (src_w as usize) + x;
                match &src {
                    SrcImg::Gray16 { data, .. } => data[idx] as f64 / 65535.0,
                    SrcImg::Rgb8 { data, .. } => {
                        let b = idx * 3;
                        conv.convert_rgb(
                            data[b] as f64 / 255.0,
                            data[b + 1] as f64 / 255.0,
                            data[b + 2] as f64 / 255.0,
                            adj.rgb_weights,
                        )
                    }
                }
            };
            let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
            let bot = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
            top * (1.0 - ty) + bot * ty
        };

        let sample_rgb = |su: f64, sv: f64| -> [f64; 3] {
            let x = ((su * (src_w as f64 - 1.0)).round() as usize).min(src_w as usize - 1);
            let y = ((sv * (src_h as f64 - 1.0)).round() as usize).min(src_h as usize - 1);
            let idx = y * (src_w as usize) + x;
            match &src {
                SrcImg::Gray16 { data, .. } => {
                    let g = data[idx] as f64 / 65535.0;
                    [g, g, g]
                }
                SrcImg::Rgb8 { data, .. } => {
                    let b = idx * 3;
                    [
                        data[b] as f64 / 255.0,
                        data[b + 1] as f64 / 255.0,
                        data[b + 2] as f64 / 255.0,
                    ]
                }
            }
        };

        let n = (out_w as usize) * (out_h as usize);
        let two_tone_mode = matches!(opts.kind, MapImportKind::TwoToneLandmask { .. });
        let mut land_mask = vec![0u8; n];
        let mut elev_u16 = vec![0u16; n];
        let wi = out_w as usize;
        let hi = out_h as usize;

        // Parallel row-by-row decoding directly into native 2D pixel buffers
        land_mask
            .par_chunks_mut(wi)
            .zip(elev_u16.par_chunks_mut(wi))
            .enumerate()
            .for_each(|(y, (land_row, elev_row))| {
                let v = (y as f64 + 0.5) / hi as f64;
                for x in 0..wi {
                    let u = (x as f64 + 0.5) / wi as f64;
                    let mapped = map_globe_uv_to_source(
                        u,
                        v,
                        src_w,
                        src_h,
                        opts.aspect_fit,
                        opts.source_projection,
                        opts.lat_span_deg,
                    );
                    let (is_land, el_m) = match opts.kind {
                        MapImportKind::Heightmap {
                            min_elevation_m,
                            max_elevation_m,
                            invert,
                            grayscale_mode,
                        } => {
                            let val = if let Some((su, sv)) = mapped {
                                let raw = sample_luma(su, sv, grayscale_mode);
                                let mut t = adj.apply_tone(raw);
                                if invert {
                                    t = 1.0 - t;
                                }
                                min_elevation_m as f64
                                    + t * (max_elevation_m - min_elevation_m) as f64
                            } else {
                                (sea - 2800.0) as f64
                            };
                            let el = (val as f32).clamp(min_bath, max_el);
                            (el >= sea || !has_liq, el)
                        }
                        MapImportKind::TwoToneLandmask {
                            threshold,
                            invert_land,
                            detect_ocean_blue,
                        } => {
                            let mut land = if let Some((su, sv)) = mapped {
                                if detect_ocean_blue {
                                    let [r, g, b] = sample_rgb(su, sv);
                                    let is_blue = b > r + 0.08 && b > g + 0.02;
                                    let luma = adj.apply_tone(0.2126 * r + 0.7152 * g + 0.0722 * b);
                                    !is_blue && luma >= threshold as f64
                                } else {
                                    let raw =
                                        sample_luma(su, sv, GrayscaleConversion::LuminanceRec709);
                                    adj.apply_tone(raw) >= threshold as f64
                                }
                            } else {
                                false
                            };
                            if invert_land {
                                land = !land;
                            }
                            let el = if land { sea + 320.0 } else { sea - 2800.0 };
                            (land || !has_liq, el)
                        }
                    };
                    land_row[x] = if is_land { 1 } else { 0 };
                    elev_row[x] = encode_elev(el_m, min_bath, max_el);
                }
            });

        let mut canvas = Self::new_blank(out_w, out_h, two_tone_mode, planet);
        canvas.land_mask = land_mask;
        canvas.elev_u16 = elev_u16;
        canvas.refresh_stats();
        canvas.mark_dirty();
        Ok(canvas)
    }

    pub fn estimated_ram_mb(&self) -> f64 {
        let px = (self.width as f64) * (self.height as f64);
        // 6 bytes per pixel (land 1B + elev 2B + relief 1B + shore 1B + bath 1B)
        (px * 6.0) / (1024.0 * 1024.0)
    }

    pub fn equivalent_geodesic_level(&self) -> u8 {
        match self.width {
            0..=512 => 5,
            513..=1024 => 6,
            1025..=2048 => 7,
            2049..=4096 => 8,
            4097..=8192 => 9,
            _ => 10,
        }
    }

    pub fn mark_dirty(&mut self) {
        self.overview_dirty = true;
        self.detail_rev = u64::MAX;
        self.has_unsaved_changes = true;
    }

    pub fn refresh_stats(&mut self) {
        // Fast strided sampling for instant telemetry even on 134M-pixel L10 canvases!
        let n = self.land_mask.len().max(1);
        let stride = (n / 131_072).max(1);
        let mut sampled = 0usize;
        let mut land = 0usize;
        let mut rel = 0usize;
        let mut cst = 0usize;
        let mut i = 0usize;
        while i < n {
            if self.land_mask[i] != 0 {
                land += 1;
            }
            if self.relief_mask[i] != 0 {
                rel += 1;
            }
            if self.shoreline_mod[i] != 0 {
                cst += 1;
            }
            sampled += 1;
            i += stride;
        }
        self.land_fraction_cached = land as f32 / sampled.max(1) as f32;
        self.relief_painted_pixels = rel * stride;
        self.coast_painted_pixels = cst * stride;
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    fn capture_rect_patch(&self, x0: u32, y0: u32, pw: u32, ph: u32) -> PixelRectPatch {
        let cap = (pw as usize) * (ph as usize);
        let mut land = Vec::with_capacity(cap);
        let mut elev = Vec::with_capacity(cap);
        let mut relief = Vec::with_capacity(cap);
        let mut shore = Vec::with_capacity(cap);
        let mut bath = Vec::with_capacity(cap);
        let w = self.width as usize;
        for dy in 0..ph {
            let row = (y0 + dy) as usize * w + x0 as usize;
            let end = row + pw as usize;
            land.extend_from_slice(&self.land_mask[row..end]);
            elev.extend_from_slice(&self.elev_u16[row..end]);
            relief.extend_from_slice(&self.relief_mask[row..end]);
            shore.extend_from_slice(&self.shoreline_mod[row..end]);
            bath.extend_from_slice(&self.bath_hint[row..end]);
        }
        PixelRectPatch {
            x0,
            y0,
            pw,
            ph,
            land,
            elev,
            relief,
            shore,
            bath,
        }
    }

    fn swap_rect_patch(&mut self, patch: &mut PixelRectPatch) {
        let w = self.width as usize;
        let pw = patch.pw as usize;
        for dy in 0..patch.ph as usize {
            let dst = (patch.y0 as usize + dy) * w + patch.x0 as usize;
            let src = dy * pw;
            for dx in 0..pw {
                std::mem::swap(&mut self.land_mask[dst + dx], &mut patch.land[src + dx]);
                std::mem::swap(&mut self.elev_u16[dst + dx], &mut patch.elev[src + dx]);
                std::mem::swap(&mut self.relief_mask[dst + dx], &mut patch.relief[src + dx]);
                std::mem::swap(&mut self.shoreline_mod[dst + dx], &mut patch.shore[src + dx]);
                std::mem::swap(&mut self.bath_hint[dst + dx], &mut patch.bath[src + dx]);
            }
        }
    }

    fn push_full_undo(&mut self) {
        let cap = match self.width {
            0..=2048 => 10,
            2049..=4096 => 3,
            _ => 1, // Memory-safe at 8K/16K!
        };
        // Keep patch entries while capping full snapshots
        let full_cnt = self
            .undo_stack
            .iter()
            .filter(|e| matches!(e, PixelUndoEntry::Full { .. }))
            .count();
        if full_cnt >= cap {
            if let Some(pos) = self
                .undo_stack
                .iter()
                .position(|e| matches!(e, PixelUndoEntry::Full { .. }))
            {
                self.undo_stack.remove(pos);
            }
        }
        self.undo_stack.push(PixelUndoEntry::Full {
            land: self.land_mask.clone(),
            elev: self.elev_u16.clone(),
            relief: self.relief_mask.clone(),
            shore: self.shoreline_mod.clone(),
            bath: self.bath_hint.clone(),
            two_tone: self.two_tone_mode,
        });
        self.redo_stack.clear();
    }

    pub fn finish_stroke(&mut self) {
        if !self.active_stroke_patches.is_empty() {
            let patches = std::mem::take(&mut self.active_stroke_patches);
            let prev_tt = self.active_stroke_prev_tt;
            while self.undo_stack.len() >= 28 {
                self.undo_stack.remove(0);
            }
            self.undo_stack.push(PixelUndoEntry::Patches {
                patches,
                prev_two_tone: prev_tt,
            });
            self.redo_stack.clear();
            self.refresh_stats();
        }
        self.stroke_in_progress = false;
    }

    pub fn undo(&mut self) -> bool {
        self.finish_stroke();
        let Some(mut entry) = self.undo_stack.pop() else {
            return false;
        };
        match &mut entry {
            PixelUndoEntry::Patches {
                patches,
                prev_two_tone,
            } => {
                // Revert patches in reverse chronological order (so overlapping dabs unwind exactly!)
                for p in patches.iter_mut().rev() {
                    self.swap_rect_patch(p);
                }
                std::mem::swap(&mut self.two_tone_mode, prev_two_tone);
            }
            PixelUndoEntry::Full {
                land,
                elev,
                relief,
                shore,
                bath,
                two_tone,
            } => {
                std::mem::swap(&mut self.land_mask, land);
                std::mem::swap(&mut self.elev_u16, elev);
                std::mem::swap(&mut self.relief_mask, relief);
                std::mem::swap(&mut self.shoreline_mod, shore);
                std::mem::swap(&mut self.bath_hint, bath);
                std::mem::swap(&mut self.two_tone_mode, two_tone);
            }
        }
        self.redo_stack.push(entry);
        self.refresh_stats();
        self.mark_dirty();
        true
    }

    pub fn redo(&mut self) -> bool {
        self.finish_stroke();
        let Some(mut entry) = self.redo_stack.pop() else {
            return false;
        };
        match &mut entry {
            PixelUndoEntry::Patches {
                patches,
                prev_two_tone,
            } => {
                // Re-apply patches in forward chronological order!
                for p in patches.iter_mut() {
                    self.swap_rect_patch(p);
                }
                std::mem::swap(&mut self.two_tone_mode, prev_two_tone);
            }
            PixelUndoEntry::Full {
                land,
                elev,
                relief,
                shore,
                bath,
                two_tone,
            } => {
                std::mem::swap(&mut self.land_mask, land);
                std::mem::swap(&mut self.elev_u16, elev);
                std::mem::swap(&mut self.relief_mask, relief);
                std::mem::swap(&mut self.shoreline_mod, shore);
                std::mem::swap(&mut self.bath_hint, bath);
                std::mem::swap(&mut self.two_tone_mode, two_tone);
            }
        }
        self.undo_stack.push(entry);
        self.refresh_stats();
        self.mark_dirty();
        true
    }

    /// Clears the entire canvas to blank ocean (or dry datum on liquid-less planets).
    pub fn clear_ocean(&mut self, two_tone_mode: bool, planet: &PlanetParams) {
        self.push_full_undo();
        self.two_tone_mode = two_tone_mode;
        let sea = planet.sea_level_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let dry = !planet.has_surface_liquid();
        let init_el = if dry {
            encode_elev(sea + 120.0, min_bath, max_el)
        } else {
            encode_elev(sea - 2800.0, min_bath, max_el)
        };
        self.land_mask.fill(if dry { 1 } else { 0 });
        self.elev_u16.fill(init_el);
        self.relief_mask.fill(0);
        self.shoreline_mod.fill(0);
        self.bath_hint.fill(0);
        self.refresh_stats();
        self.mark_dirty();
    }

    pub fn clear_relief_masks(&mut self) {
        self.push_full_undo();
        self.relief_mask.fill(0);
        self.refresh_stats();
        self.mark_dirty();
    }

    pub fn clear_coast_masks(&mut self) {
        self.push_full_undo();
        self.shoreline_mod.fill(0);
        self.refresh_stats();
        self.mark_dirty();
    }

    /// Generates procedural spherical continents directly into the native pixel buffer (fast parallel FBM).
    pub fn auto_sketch_continents(
        &mut self,
        seed: i32,
        land_fraction: f32,
        continent_freq: f32,
        ruggedness: f32,
        two_tone_only: bool,
        planet: &PlanetParams,
    ) {
        self.push_full_undo();
        self.two_tone_mode = two_tone_only;

        let mut base_noise = FastNoiseLite::with_seed(seed);
        base_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
        base_noise.set_fractal_type(Some(FractalType::FBm));
        base_noise.set_fractal_octaves(Some(5));
        base_noise.set_frequency(Some(continent_freq.clamp(0.5, 6.0) * 0.45));

        let mut ridge_noise = FastNoiseLite::with_seed(seed.wrapping_add(7919));
        ridge_noise.set_noise_type(Some(NoiseType::OpenSimplex2));
        ridge_noise.set_fractal_type(Some(FractalType::Ridged));
        ridge_noise.set_fractal_octaves(Some(4));
        ridge_noise.set_frequency(Some(continent_freq.clamp(0.5, 6.0) * 1.1));

        // Estimate threshold for requested land_fraction using 16k samples
        let mut samples = Vec::with_capacity(8192);
        for sy in 0..64 {
            let v = (sy as f64 + 0.5) / 64.0;
            for sx in 0..128 {
                let u = (sx as f64 + 0.5) / 128.0;
                let p = unit_from_uv(u, v);
                samples.push(base_noise.get_noise_3d(p.x, p.y, p.z));
            }
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let cut_idx = ((1.0 - land_fraction.clamp(0.05, 0.92)) * (samples.len() - 1) as f32)
            .round() as usize;
        let thresh = samples[cut_idx.min(samples.len() - 1)];

        let wi = self.width as usize;
        let hi = self.height as usize;
        let sea = planet.sea_level_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let dry = !planet.has_surface_liquid();

        self.land_mask
            .par_chunks_mut(wi)
            .zip(self.elev_u16.par_chunks_mut(wi))
            .enumerate()
            .for_each(|(y, (land_row, elev_row))| {
                let v = (y as f64 + 0.5) / hi as f64;
                for x in 0..wi {
                    let u = (x as f64 + 0.5) / wi as f64;
                    let p = unit_from_uv(u, v);
                    let n = base_noise.get_noise_3d(p.x, p.y, p.z);
                    let is_land = n >= thresh;
                    let el_m = if two_tone_only {
                        if is_land { sea + 320.0 } else { sea - 2800.0 }
                    } else if is_land {
                        let rel = ((n - thresh) / (1.0 - thresh).max(0.15)).clamp(0.0, 1.0);
                        let r = ridge_noise
                            .get_noise_3d(p.x, p.y, p.z)
                            .clamp(0.0, 1.0);
                        let h = rel.powf(1.3) * (0.45 + 0.55 * ruggedness * r);
                        sea + 40.0 + h * (max_el - sea - 40.0)
                    } else {
                        let rel = ((thresh - n) / (thresh + 1.0).max(0.15)).clamp(0.0, 1.0);
                        sea - 80.0 - rel.powf(0.85) * (sea - min_bath - 80.0)
                    };
                    land_row[x] = if is_land || dry { 1 } else { 0 };
                    elev_row[x] = encode_elev(el_m.clamp(min_bath, max_el), min_bath, max_el);
                }
            });

        self.refresh_stats();
        self.mark_dirty();
    }

    /// Applies one brush dab centered at spherical `center_unit` directly to the native pixel buffers!
    /// Supports ALL 5 `BrushShape`s, longitude wraparound, and memory-efficient sparse-patch Undo!
    pub fn apply_brush_at_unit(
        &mut self,
        center_unit: DVec3,
        planet: &PlanetParams,
        is_start: bool,
    ) -> bool {
        if !self.brush.kind.modifies_terrain() {
            return false;
        }
        if is_start {
            self.active_stroke_patches.clear();
            self.active_stroke_prev_tt = self.two_tone_mode;
        }

        let center = center_unit.normalize();
        let r_km = planet.radius_km().max(1.0);
        let rad_rad =
            (self.brush.radius_km / r_km).clamp(PI / self.height.max(128) as f64 * 0.55, 1.45);
        let (lat_c, lon_c) = lat_lon_from_unit(center);
        let (u_c, v_c) = uv_from_unit(center);
        let planar = self.brush.planar_2d_brush;

        // Compute pixel bounding box covering the brush footprint (undistorted 2D or 3D spherical)
        let w = self.width as i32;
        let h = self.height as i32;
        let dv_px = ((rad_rad / PI) * h as f64).ceil() as i32 + 2;
        let cy = (v_c * h as f64).round() as i32;
        let y0 = (cy - dv_px).clamp(0, h - 1);
        let y1 = (cy + dv_px).clamp(0, h - 1);

        let du_px = if planar {
            // Undistorted 2:1 Equirectangular brush: identical X & Y pixel radius at all latitudes!
            (((rad_rad * 1.42) / (2.0 * PI)) * w as f64).ceil() as i32 + 2
        } else if lat_c.abs() + rad_rad >= PI * 0.48 {
            w / 2 // Near pole in 3D spherical mode: cover full longitude band cleanly
        } else {
            let max_abs_lat = (lat_c.abs() + rad_rad).min(PI * 0.495);
            let cos_min = max_abs_lat.cos().max(0.08);
            (((rad_rad / cos_min) / (2.0 * PI)) * w as f64).ceil() as i32 + 2
        };
        let cx = (u_c * w as f64).round() as i32;

        // Build 1 or 2 non-overlapping horizontal spans [xs0..=xs1] to handle antimeridian wrap cleanly
        let mut x_spans: Vec<(u32, u32)> = Vec::with_capacity(2);
        if du_px * 2 + 1 >= w {
            x_spans.push((0, (w - 1) as u32));
        } else {
            let raw0 = cx - du_px;
            let raw1 = cx + du_px;
            if raw0 >= 0 && raw1 < w {
                x_spans.push((raw0 as u32, raw1 as u32));
            } else if raw0 < 0 {
                x_spans.push(((raw0 + w) as u32, (w - 1) as u32));
                x_spans.push((0, raw1 as u32));
            } else {
                x_spans.push((raw0 as u32, (w - 1) as u32));
                x_spans.push((0, (raw1 - w) as u32));
            }
        }

        // Capture sparse undo patch before mutating pixels (skip if huge full-polar stroke already buffered too much)
        let ph = (y1 - y0 + 1) as u32;
        for &(xa0, xa1) in &x_spans {
            let pw = xa1 - xa0 + 1;
            if (pw as usize) * (ph as usize) <= 4_000_000 {
                self.active_stroke_patches
                    .push(self.capture_rect_patch(xa0, y0 as u32, pw, ph));
            }
        }

        // Spherical tangent basis at brush center (for Square/Ellipse/Organic/Scatter shapes!)
        let ref_up = if center.y.abs() < 0.985 {
            DVec3::Y
        } else {
            DVec3::X
        };
        let east = center.cross(ref_up).normalize();
        let north = east.cross(center).normalize();
        let angle = (self.brush.angle_deg as f64).to_radians();
        let (sin_a, cos_a) = (angle.sin(), angle.cos());
        let aspect = (self.brush.aspect_ratio as f64).clamp(0.15, 1.0);
        let hardness = self.brush.hardness.clamp(0.0, 0.98);
        let strength = self.brush.strength.clamp(0.01, 1.0);

        // Precompute scatter sub-disk centers if BrushShape::Scatter
        let scatter_disks: Vec<(f64, f64, f64)> = if self.brush.shape == BrushShape::Scatter {
            let count = self.brush.scatter_count.clamp(3, 16) as usize;
            let mut s = (self.brush.shape_seed as u64)
                ^ ((lon_c.to_bits().wrapping_mul(31)) ^ lat_c.to_bits());
            let mut next_f = || -> f64 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64)
            };
            (0..count)
                .map(|_| {
                    let ang = next_f() * std::f64::consts::TAU;
                    let dist = next_f().sqrt() * 0.72;
                    let sub_r = 0.22 + next_f() * 0.24;
                    (dist * ang.cos(), dist * ang.sin(), sub_r)
                })
                .collect()
        } else {
            Vec::new()
        };

        let sea = planet.sea_level_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let has_liq = planet.has_surface_liquid();
        let elev_step = ((max_el - sea).max(1000.0) * 0.08 * strength).max(25.0);
        let brush_kind = self.brush.kind;
        let brush_shape = self.brush.shape;
        let org_rough = self.brush.organic_roughness as f64;
        let shape_seed = self.brush.shape_seed as f64;
        let target_elev = self.brush.target_elevation_m;
        let shore_val = shoreline_to_u8(self.brush.shoreline_mod);
        let relief_reg = self.brush.relief_region;
        let relief_domain = self.brush.relief_paint_domain;
        let region_val = region_to_u8(relief_reg);
        let bath_target = (self.brush.bathymetry_value.clamp(-1.0, 1.0) * 100.0).round() as i8;

        // Snapshot elevations for Smooth brush reads
        let smooth_snap: Option<Vec<u16>> = if brush_kind == BrushKind::Smooth {
            Some(self.elev_u16.clone())
        } else {
            None
        };

        if matches!(
            brush_kind,
            BrushKind::RaiseTerrain
                | BrushKind::LowerTerrain
                | BrushKind::Flatten
                | BrushKind::Smooth
        ) {
            self.two_tone_mode = false;
        }

        let wi = self.width as usize;
        let hi = self.height as usize;
        let mut modified = false;

        for y in y0..=y1 {
            let v = (y as f64 + 0.5) / hi as f64;
            for &(xa0, xa1) in &x_spans {
                for x in xa0..=xa1 {
                    let u = (x as f64 + 0.5) / wi as f64;
                    let (lx, ly, arc) = if planar {
                        let mut du = (u - u_c) * std::f64::consts::TAU;
                        if du > PI {
                            du -= std::f64::consts::TAU;
                        } else if du < -PI {
                            du += std::f64::consts::TAU;
                        }
                        let dv = (v_c - v) * PI;
                        let r_2d = du.hypot(dv);
                        if r_2d > rad_rad * 1.42 {
                            continue;
                        }
                        (du / rad_rad, dv / rad_rad, r_2d)
                    } else {
                        let pt = unit_from_uv(u, v);
                        let dot = center.dot(pt).clamp(-1.0, 1.0);
                        let arc_3d = dot.acos();
                        if arc_3d > rad_rad * 1.35 {
                            continue;
                        }
                        let d = pt - center * dot;
                        (d.dot(east) / rad_rad, d.dot(north) / rad_rad, arc_3d)
                    };
                    let rx = lx * cos_a + ly * sin_a;
                    let ry = -lx * sin_a + ly * cos_a;

                    let norm_dist: f64 = match brush_shape {
                        BrushShape::Circle => arc / rad_rad,
                        BrushShape::Square => rx.abs().max(ry.abs()),
                        BrushShape::Ellipse => (rx * rx + (ry / aspect).powi(2)).sqrt(),
                        BrushShape::Organic => {
                            let theta = ly.atan2(lx);
                            let mod_r = 1.0
                                + org_rough
                                    * (0.45 * (theta * 3.0 + shape_seed * 0.7).sin()
                                        + 0.35 * (theta * 5.0 - shape_seed * 1.3).cos()
                                        + 0.20 * (theta * 7.0 + shape_seed * 2.1).sin());
                            (arc / rad_rad) / mod_r.clamp(0.45, 1.45)
                        }
                        BrushShape::Scatter => {
                            let mut best = 10.0_f64;
                            for &(sx, sy, sr) in &scatter_disks {
                                let dd = ((lx - sx).hypot(ly - sy)) / sr;
                                if dd < best {
                                    best = dd;
                                }
                            }
                            best
                        }
                    };

                    if norm_dist > 1.0 {
                        continue;
                    }

                    let falloff = if norm_dist <= hardness as f64 {
                        1.0_f32
                    } else {
                        let t = ((norm_dist as f32 - hardness) / (1.0 - hardness).max(1e-4))
                            .clamp(0.0, 1.0);
                        0.5 * (1.0 + (t * std::f32::consts::PI).cos())
                    };
                    if falloff <= 1e-3 {
                        continue;
                    }

                    let idx = (y as usize) * wi + (x as usize);
                    modified = true;

                    match brush_kind {
                        BrushKind::PaintLand => {
                            if falloff >= 0.35 || !self.two_tone_mode {
                                self.land_mask[idx] = 1;
                                let cur = decode_elev(self.elev_u16[idx], min_bath, max_el);
                                if cur < sea + 80.0 {
                                    let target = if self.two_tone_mode {
                                        sea + 320.0
                                    } else {
                                        cur + (sea + 220.0 - cur) * (falloff * strength).min(1.0)
                                    };
                                    self.elev_u16[idx] = encode_elev(target, min_bath, max_el);
                                }
                            }
                        }
                        BrushKind::PaintOcean => {
                            if falloff >= 0.35 || !self.two_tone_mode {
                                self.land_mask[idx] = if has_liq { 0 } else { 1 };
                                let cur = decode_elev(self.elev_u16[idx], min_bath, max_el);
                                if cur >= sea - 100.0 {
                                    let target = if self.two_tone_mode {
                                        sea - 2800.0
                                    } else {
                                        cur + (sea - 1600.0 - cur) * (falloff * strength).min(1.0)
                                    };
                                    self.elev_u16[idx] = encode_elev(target, min_bath, max_el);
                                }
                            }
                        }
                        BrushKind::RaiseTerrain => {
                            let cur = decode_elev(self.elev_u16[idx], min_bath, max_el);
                            let next = (cur + elev_step * falloff).clamp(min_bath, max_el);
                            self.elev_u16[idx] = encode_elev(next, min_bath, max_el);
                            self.land_mask[idx] = if next >= sea || !has_liq { 1 } else { 0 };
                        }
                        BrushKind::LowerTerrain => {
                            let cur = decode_elev(self.elev_u16[idx], min_bath, max_el);
                            let next = (cur - elev_step * falloff).clamp(min_bath, max_el);
                            self.elev_u16[idx] = encode_elev(next, min_bath, max_el);
                            self.land_mask[idx] = if next >= sea || !has_liq { 1 } else { 0 };
                        }
                        BrushKind::Flatten => {
                            let cur = decode_elev(self.elev_u16[idx], min_bath, max_el);
                            let t = (falloff * strength * 0.55).clamp(0.0, 1.0);
                            let next = (cur + (target_elev - cur) * t).clamp(min_bath, max_el);
                            self.elev_u16[idx] = encode_elev(next, min_bath, max_el);
                            self.land_mask[idx] = if next >= sea || !has_liq { 1 } else { 0 };
                        }
                        BrushKind::Smooth => {
                            if let Some(ref snap) = smooth_snap {
                                let xm = (x as usize + wi - 1) % wi;
                                let xp = (x as usize + 1) % wi;
                                let ym = (y as usize).saturating_sub(1);
                                let yp = (y as usize + 1).min(hi - 1);
                                let avg = (snap[ym * wi + x as usize] as f32
                                    + snap[yp * wi + x as usize] as f32
                                    + snap[y as usize * wi + xm] as f32
                                    + snap[y as usize * wi + xp] as f32)
                                    * 0.25;
                                let cur = snap[idx] as f32;
                                let t = (falloff * strength * 0.65).clamp(0.0, 1.0);
                                let next_u16 = (cur + (avg - cur) * t).round().clamp(0.0, 65535.0) as u16;
                                self.elev_u16[idx] = next_u16;
                                let next_m = decode_elev(next_u16, min_bath, max_el);
                                self.land_mask[idx] = if next_m >= sea || !has_liq { 1 } else { 0 };
                            }
                        }
                        BrushKind::PaintShoreline => {
                            if falloff >= 0.30 {
                                self.shoreline_mod[idx] = shore_val;
                            }
                        }
                        BrushKind::PaintReliefMask => {
                            let is_land = self.land_mask[idx] != 0;
                            if falloff >= 0.30 && relief_domain.allows_cell(is_land, relief_reg) {
                                self.relief_mask[idx] = region_val;
                            }
                        }
                        BrushKind::PaintBathymetry => {
                            let cur = self.bath_hint[idx] as f32;
                            let t = (falloff * strength * 0.7).clamp(0.0, 1.0);
                            self.bath_hint[idx] =
                                (cur + (bath_target as f32 - cur) * t).round().clamp(-100.0, 100.0) as i8;
                        }
                        _ => {}
                    }
                }
            }
        }

        if modified {
            self.has_unsaved_changes = true;
            self.mark_dirty();
        }
        modified
    }

    #[inline]
    fn shade_pixel_at(
        &self,
        px: usize,
        py: usize,
        planet: &PlanetParams,
        relief_scale: f32,
        contour_step: f32,
    ) -> [u8; 3] {
        let wi = self.width as usize;
        let hi = self.height as usize;
        let idx = py * wi + px;
        let sea = planet.sea_level_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let has_liq = planet.has_surface_liquid();
        let min_dry = if has_liq {
            planet.min_dry_land_m as f32
        } else {
            min_bath
        };
        let liquid_rgb = planet.liquid_cycle.properties.liquid_color;

        let e = decode_elev(self.elev_u16[idx], min_bath, max_el);
        let is_land = self.land_mask[idx] != 0 || !has_liq;

        let mut rgb = match self.overlay {
            MapOverlay::HeightmapGray => {
                let g = (self.elev_u16[idx] >> 8) as u8;
                [g, g, g]
            }
            MapOverlay::TwoToneMask => {
                if is_land {
                    [228, 232, 224]
                } else {
                    [22, 34, 52]
                }
            }
            MapOverlay::ShorelineModifiers => {
                let base = hypsometric_rgb(
                    e,
                    is_land,
                    sea,
                    min_dry,
                    min_bath,
                    max_el,
                    liquid_rgb,
                    self.two_tone_mode,
                );
                let m = u8_to_shoreline(self.shoreline_mod[idx]).overlay_rgb();
                [
                    (base[0] as f32 * 0.42 + m[0] as f32 * 0.58) as u8,
                    (base[1] as f32 * 0.42 + m[1] as f32 * 0.58) as u8,
                    (base[2] as f32 * 0.42 + m[2] as f32 * 0.58) as u8,
                ]
            }
            MapOverlay::ReliefMasks => {
                let reg = u8_to_region(self.relief_mask[idx]);
                if reg == TerrainRegionKind::Auto {
                    if is_land {
                        [104, 138, 94]
                    } else {
                        [20, 44, 78]
                    }
                } else {
                    let base = hypsometric_rgb(
                        e,
                        is_land,
                        sea,
                        min_dry,
                        min_bath,
                        max_el,
                        liquid_rgb,
                        self.two_tone_mode,
                    );
                    let mr = reg.overlay_rgb();
                    [
                        (base[0] as f32 * 0.28 + mr[0] as f32 * 0.72) as u8,
                        (base[1] as f32 * 0.28 + mr[1] as f32 * 0.72) as u8,
                        (base[2] as f32 * 0.28 + mr[2] as f32 * 0.72) as u8,
                    ]
                }
            }
            MapOverlay::BathymetryHints => {
                if is_land {
                    [90, 112, 84]
                } else {
                    let hv = (self.bath_hint[idx] as f32 / 100.0).clamp(-1.0, 1.0);
                    if hv >= 0.0 {
                        [
                            (28.0 + 95.0 * hv) as u8,
                            (92.0 + 130.0 * hv) as u8,
                            (145.0 + 85.0 * hv) as u8,
                        ]
                    } else {
                        let t = -hv;
                        [
                            (28.0 + 55.0 * t) as u8,
                            (92.0 * (1.0 - 0.85 * t)) as u8,
                            (145.0 * (1.0 - 0.35 * t)) as u8,
                        ]
                    }
                }
            }
            _ => hypsometric_rgb(
                e,
                is_land,
                sea,
                min_dry,
                min_bath,
                max_el,
                liquid_rgb,
                self.two_tone_mode,
            ),
        };

        let xm = (px + wi - 1) % wi;
        let xp = (px + 1) % wi;
        let ym = py.saturating_sub(1);
        let yp = (py + 1).min(hi - 1);

        if self.show_hillshade
            && !self.two_tone_mode
            && is_land
            && self.overlay != MapOverlay::TwoToneMask
        {
            let e_l = decode_elev(self.elev_u16[py * wi + xm], min_bath, max_el);
            let e_r = decode_elev(self.elev_u16[py * wi + xp], min_bath, max_el);
            let e_u = decode_elev(self.elev_u16[ym * wi + px], min_bath, max_el);
            let e_d = decode_elev(self.elev_u16[yp * wi + px], min_bath, max_el);
            let gx = (e_r - e_l) / relief_scale;
            let gy = (e_d - e_u) / relief_scale;
            let n = glam::Vec3::new(-gx, gy, 1.0).normalize();
            let sun = glam::Vec3::new(-0.55, 0.65, 0.52).normalize();
            let shade = (0.48 + 0.62 * n.dot(sun).max(0.0)).clamp(0.38, 1.16);
            rgb = [
                (rgb[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                (rgb[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                (rgb[2] as f32 * shade).clamp(0.0, 255.0) as u8,
            ];
        }

        if has_liq {
            let l_left = self.land_mask[py * wi + xm] != 0;
            let l_up = self.land_mask[ym * wi + px] != 0;
            if is_land != l_left || is_land != l_up {
                rgb = [
                    (rgb[0] as f32 * 0.55) as u8,
                    (rgb[1] as f32 * 0.55) as u8,
                    (rgb[2] as f32 * 0.55) as u8,
                ];
            } else if self.show_contours && !self.two_tone_mode && is_land {
                let e_l = decode_elev(self.elev_u16[py * wi + xm], min_bath, max_el);
                let e_u = decode_elev(self.elev_u16[ym * wi + px], min_bath, max_el);
                if ((e - sea) / contour_step).floor() != ((e_l - sea) / contour_step).floor()
                    || ((e - sea) / contour_step).floor() != ((e_u - sea) / contour_step).floor()
                {
                    rgb = [
                        (rgb[0] as f32 * 0.78) as u8,
                        (rgb[1] as f32 * 0.78) as u8,
                        (rgb[2] as f32 * 0.78) as u8,
                    ];
                }
            }
        }
        rgb
    }

    /// Rebuilds the `1024×512` fast overview RGBA texture (always < 2 ms even for L10 16K!).
    pub fn rebuild_overview(&mut self, planet: &PlanetParams) {
        let ow = PREVIEW_TEX_W;
        let oh = PREVIEW_TEX_H;
        let wi = self.width as usize;
        let hi = self.height as usize;
        let max_el = planet.max_elevation_m as f32;
        let relief_scale = ((max_el * 0.045) / ((wi as f32) / 1024.0).sqrt().max(1.0)).max(90.0);
        let contour_step = (max_el / 12.0).max(250.0);

        let rgba: Vec<u8> = (0..oh)
            .into_par_iter()
            .flat_map(|y| {
                let py = ((y * hi) / oh).min(hi - 1);
                let mut row = Vec::with_capacity(ow * 4);
                for x in 0..ow {
                    let px = ((x * wi) / ow).min(wi - 1);
                    let rgb = self.shade_pixel_at(px, py, planet, relief_scale, contour_step);
                    row.push(rgb[0]);
                    row.push(rgb[1]);
                    row.push(rgb[2]);
                    row.push(255);
                }
                row
            })
            .collect();

        self.overview_rgba = rgba;
        self.overview_dirty = false;
        self.overview_rev = crate::state::next_global_tex_rev();
        self.detail_rev = u64::MAX;
    }

    /// Rebuilds the crisp `960×540` HD zoom tile directly from the native `512..16384` pixel buffer!
    pub fn rebuild_detail_tile(&mut self, uv_bounds: [f64; 4], planet: &PlanetParams) -> (usize, usize) {
        let dw = PIXEL_DETAIL_W;
        let dh = PIXEL_DETAIL_H;
        let [u0, v0, u1, v1] = uv_bounds;
        let du = (u1 - u0).max(1e-5);
        let dv = (v1 - v0).max(1e-5);
        let wi = self.width as usize;
        let hi = self.height as usize;
        let max_el = planet.max_elevation_m as f32;
        let relief_scale = ((max_el * 0.045) / ((wi as f32) / 1024.0).sqrt().max(1.0)).max(80.0);
        let contour_step = (max_el / 14.0).max(200.0);

        let rgba: Vec<u8> = (0..dh)
            .into_par_iter()
            .flat_map(|y| {
                let v = v0 + ((y as f64 + 0.5) / dh as f64) * dv;
                let py = ((v * hi as f64).floor() as isize).clamp(0, hi as isize - 1) as usize;
                let mut row = Vec::with_capacity(dw * 4);
                for x in 0..dw {
                    let u = u0 + ((x as f64 + 0.5) / dw as f64) * du;
                    let px = ((u * wi as f64).floor() as isize).rem_euclid(wi as isize) as usize;
                    let rgb = self.shade_pixel_at(px, py, planet, relief_scale, contour_step);
                    row.push(rgb[0]);
                    row.push(rgb[1]);
                    row.push(rgb[2]);
                    row.push(255);
                }
                row
            })
            .collect();

        self.detail_rgba = rgba;
        self.detail_uv = uv_bounds;
        self.detail_rev = self.overview_rev;
        self.detail_active = true;
        (dw, dh)
    }

    /// Samples current elevation in meters at normalized `(u, v)`.
    pub fn sample_elev_m_at_uv(&self, u: f64, v: f64, planet: &PlanetParams) -> f32 {
        let px = ((u * self.width as f64).floor() as isize).rem_euclid(self.width as isize) as usize;
        let py = ((v * self.height as f64).floor() as isize).clamp(0, self.height as isize - 1) as usize;
        decode_elev(
            self.elev_u16[py * self.width as usize + px],
            planet.min_bathymetry_m as f32,
            planet.max_elevation_m as f32,
        )
    }

    /// Synthesizes full geological 3D terrain (oriented fold-and-thrust ridges, cratons,
    /// active/passive margins, rifts, and analytical river carving) directly onto this 2D Pixel
    /// Map Canvas for live prototyping before baking to the final world mesh!
    pub fn synthesize_terrain_preview(
        &mut self,
        planet: &PlanetParams,
        cfg: &ReliefSynthConfig,
    ) {
        self.finish_stroke();
        self.push_full_undo();

        let proxy_lvl = if self.width > 2048 { 7 } else { 6 };
        let mesh = GeodesicMesh::build(proxy_lvl);
        let mut terrain = self.bake_to_geodesic_terrain(&mesh, planet);
        synthesize_nontectonic_terrain_from_masks(&mesh, planet, &mut terrain, cfg);

        let wi = self.width as usize;
        let hi = self.height as usize;
        let sea = planet.sea_level_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let min_dry = planet.min_dry_land_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let has_liq = planet.has_surface_liquid();

        // Subtle high-freq micro-relief so 64x zoom on high-res pixel maps stays organic
        let mut micro = FastNoiseLite::with_seed((cfg.seed & 0x7fff_ffff) as i32 ^ 0x5A3C);
        micro.set_noise_type(Some(NoiseType::OpenSimplex2));
        micro.set_fractal_type(Some(FractalType::FBm));
        micro.set_fractal_octaves(Some(3));
        micro.set_frequency(Some(24.0));
        let micro_amp = 95.0 * cfg.detail_ruggedness.clamp(0.1, 1.5);

        self.elev_u16
            .par_chunks_mut(wi)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f64 + 0.5) / hi as f64;
                for x in 0..wi {
                    let idx = y * wi + x;
                    let u = (x as f64 + 0.5) / wi as f64;
                    let unit = unit_from_uv(u, v);
                    let (verts, w) = mesh.locate_barycentric(unit);
                    let mut el = terrain.elevation_m[verts[0]] * (w[0] as f32)
                        + terrain.elevation_m[verts[1]] * (w[1] as f32)
                        + terrain.elevation_m[verts[2]] * (w[2] as f32);

                    let is_land = !has_liq || self.land_mask[idx] != 0;
                    let kind = u8_to_region(self.relief_mask[idx]);
                    if is_land {
                        let m_scale = match kind {
                            TerrainRegionKind::Flatlands | TerrainRegionKind::Lowlands => 0.15,
                            TerrainRegionKind::Mountains | TerrainRegionKind::ExtremePeaks => 1.35,
                            _ => 0.55,
                        };
                        el += micro.get_noise_3d(unit.x, unit.y, unit.z) * micro_amp * m_scale;
                        if cfg.preserve_coastlines {
                            if kind == TerrainRegionKind::RiftValley && min_dry < sea - 10.0 {
                                el = el.clamp(min_dry, max_el);
                            } else {
                                el = el.clamp((sea + 8.0).min(max_el), max_el);
                            }
                        } else {
                            el = el.clamp(min_bath, max_el);
                        }
                    } else if cfg.preserve_coastlines {
                        el = el.clamp(min_bath, (sea - 10.0).max(min_bath));
                    } else {
                        el = el.clamp(min_bath, max_el);
                    }
                    row[x] = encode_elev(el, min_bath, max_el);
                }
            });

        self.two_tone_mode = false;
        self.overlay = MapOverlay::Elevation;
        self.mark_dirty();
    }

    /// Bakes this native 2D Pixel Map (including all Coast/Shoreline masks, Relief masks &
    /// ocean depth hints) onto any target `L5–L10` `GeodesicMesh` in parallel!
    pub fn bake_to_geodesic_terrain(
        &self,
        mesh: &GeodesicMesh,
        planet: &PlanetParams,
    ) -> PlanetTerrain {
        let n = mesh.cell_count();
        let wi = self.width as usize;
        let hi = self.height as usize;
        let min_bath = planet.min_bathymetry_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let has_liq = planet.has_surface_liquid();

        let sampled: Vec<(f32, bool, ShorelineModifier, TerrainRegionKind, f32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (u, v) = uv_from_unit(mesh.pos_dvec3(i));
                let fx = u * (wi as f64) - 0.5;
                let fy = v * (hi as f64) - 0.5;
                let x0 = (fx.floor() as isize).rem_euclid(wi as isize) as usize;
                let x1 = (x0 + 1) % wi;
                let y0 = (fy.floor() as isize).clamp(0, hi as isize - 1) as usize;
                let y1 = (y0 + 1).min(hi - 1);
                let tx = (fx - fx.floor()).clamp(0.0, 1.0) as f32;
                let ty = (fy - fy.floor()).clamp(0.0, 1.0) as f32;

                let e00 = decode_elev(self.elev_u16[y0 * wi + x0], min_bath, max_el);
                let e10 = decode_elev(self.elev_u16[y0 * wi + x1], min_bath, max_el);
                let e01 = decode_elev(self.elev_u16[y1 * wi + x0], min_bath, max_el);
                let e11 = decode_elev(self.elev_u16[y1 * wi + x1], min_bath, max_el);
                let elev = (e00 * (1.0 - tx) + e10 * tx) * (1.0 - ty)
                    + (e01 * (1.0 - tx) + e11 * tx) * ty;

                let nx = ((u * wi as f64).floor() as isize).rem_euclid(wi as isize) as usize;
                let ny = ((v * hi as f64).floor() as isize).clamp(0, hi as isize - 1) as usize;
                let nidx = ny * wi + nx;

                let is_land = !has_liq || self.land_mask[nidx] != 0;
                let shore = u8_to_shoreline(self.shoreline_mod[nidx]);
                let relief = u8_to_region(self.relief_mask[nidx]);
                let bath = (self.bath_hint[nidx] as f32) / 100.0;
                (elev, is_land, shore, relief, bath)
            })
            .collect();

        let mut terrain = PlanetTerrain::new_ocean(mesh, planet.sea_level_m as f32 - 2800.0);
        terrain.two_tone_mode = self.two_tone_mode;
        terrain.ensure_relief_mask_len();
        for (i, (elev, is_land, shore, relief, bath)) in sampled.into_iter().enumerate() {
            terrain.elevation_m[i] = elev;
            terrain.land_mask[i] = is_land;
            terrain.shoreline_mod[i] = shore;
            terrain.relief_mask[i] = relief;
            terrain.bathymetry_hint[i] = bath;
        }
        segment_landmasses(mesh, planet, &mut terrain);
        terrain
    }

    /// Interactive full-screen 2D Pixel Map viewport with pan, zoom up to `64×`, HD zoom tile,
    /// spherical brush outline, graticule, and live painting!
    pub fn show_viewport(
        &mut self,
        ui: &mut egui::Ui,
        planet: &PlanetParams,
        tex_overview: &TextureHandle,
        tex_detail: Option<&TextureHandle>,
        viewport_rect: Rect,
    ) {
        let response = ui.allocate_rect(viewport_rect, egui::Sense::click_and_drag());
        let painter = ui.painter_at(viewport_rect);
        painter.rect_filled(viewport_rect, 0.0, Color32::from_rgb(10, 14, 22));

        let max_zoom = if self.width >= 8192 { 64.0 } else { 32.0 };
        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                let factor = (1.0 + scroll_y * 0.0022).clamp(0.75, 1.35);
                let old_zoom = self.zoom;
                let new_zoom = (old_zoom * factor).clamp(0.65, max_zoom);
                if let Some(cursor) = response.hover_pos() {
                    let rel = cursor
                        - (viewport_rect.center() + Vec2::new(self.pan[0], self.pan[1]));
                    let ratio = new_zoom / old_zoom;
                    self.pan[0] += rel.x * (1.0 - ratio);
                    self.pan[1] += rel.y * (1.0 - ratio);
                }
                self.zoom = new_zoom;
            }
        }

        let shift_held = ui.input(|i| i.modifiers.shift);
        let pan_drag = response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
            || (shift_held && response.dragged_by(egui::PointerButton::Primary));
        if pan_drag {
            let d = response.drag_delta();
            self.pan[0] += d.x;
            self.pan[1] += d.y;
        }

        let map_rect = compute_map_rect(viewport_rect, self.pan, self.zoom);

        painter.image(
            tex_overview.id(),
            map_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        if self.detail_active {
            if let Some(dt_tex) = tex_detail {
                let [u0, v0, u1, v1] = self.detail_uv;
                let tile_rect = Rect::from_min_max(
                    Pos2::new(
                        map_rect.left() + (u0 as f32) * map_rect.width(),
                        map_rect.top() + (v0 as f32) * map_rect.height(),
                    ),
                    Pos2::new(
                        map_rect.left() + (u1 as f32) * map_rect.width(),
                        map_rect.top() + (v1 as f32) * map_rect.height(),
                    ),
                );
                painter.image(
                    dt_tex.id(),
                    tile_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }

        painter.rect_stroke(
            map_rect,
            0.0,
            Stroke::new(1.0, Color32::from_rgb(52, 72, 102)),
            egui::StrokeKind::Outside,
        );

        if self.show_graticule {
            let line_col = Color32::from_rgba_unmultiplied(185, 210, 240, 42);
            let eq_col = Color32::from_rgba_unmultiplied(220, 235, 255, 78);
            for deg in (-60..=60).step_by(30) {
                let v = (0.5 - (deg as f32) / 180.0).clamp(0.0, 1.0);
                let y = map_rect.top() + v * map_rect.height();
                painter.line_segment(
                    [Pos2::new(map_rect.left(), y), Pos2::new(map_rect.right(), y)],
                    Stroke::new(1.0, if deg == 0 { eq_col } else { line_col }),
                );
            }
            for deg in (-150..=150).step_by(30) {
                let u = ((deg as f32) / 360.0 + 0.5).clamp(0.0, 1.0);
                let x = map_rect.left() + u * map_rect.width();
                painter.line_segment(
                    [Pos2::new(x, map_rect.top()), Pos2::new(x, map_rect.bottom())],
                    Stroke::new(1.0, if deg == 0 { eq_col } else { line_col }),
                );
            }
        }

        // Hover picking & spherical brush footprint preview
        self.hover_uv = None;
        self.hover_unit = None;
        if let Some(pos) = response.hover_pos() {
            if map_rect.contains(pos) {
                let u = ((pos.x - map_rect.left()) / map_rect.width().max(1.0)) as f64;
                let v = ((pos.y - map_rect.top()) / map_rect.height().max(1.0)) as f64;
                let unit = unit_from_uv(u, v);
                self.hover_uv = Some((u, v));
                self.hover_unit = Some(unit);

                if self.brush.kind.modifies_terrain() {
                    let rad_rad = (self.brush.radius_km / planet.radius_km().max(1.0))
                        .clamp(PI / self.height.max(128) as f64 * 0.55, 1.45);
                    let loops = brush_preview_outline_units(unit, rad_rad, &self.brush);
                    let jump_thresh = map_rect.width() * 0.35;
                    for (li, loop_units) in loops.iter().enumerate() {
                        let stroke = if loops.len() > 1 && li == 0 {
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 232, 130, 110))
                        } else {
                            Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 232, 130, 225))
                        };
                        let mut seg: Vec<Pos2> = Vec::with_capacity(loop_units.len());
                        for &u_pt in loop_units {
                            let (ut, vt) = uv_from_unit(u_pt);
                            let sp = Pos2::new(
                                map_rect.left() + (ut as f32) * map_rect.width(),
                                map_rect.top() + (vt as f32) * map_rect.height(),
                            );
                            if let Some(&prev) = seg.last() {
                                if (sp.x - prev.x).abs() > jump_thresh {
                                    if seg.len() >= 2 {
                                        painter.add(egui::Shape::line(
                                            std::mem::take(&mut seg),
                                            stroke,
                                        ));
                                    } else {
                                        seg.clear();
                                    }
                                }
                            }
                            seg.push(sp);
                        }
                        if seg.len() >= 2 {
                            painter.add(egui::Shape::line(seg, stroke));
                        }
                    }
                }
            }
        }

        // Primary paint drag
        if !shift_held {
            let primary_down = response.dragged_by(egui::PointerButton::Primary)
                || response.clicked_by(egui::PointerButton::Primary);
            if primary_down {
                if let Some(pos) = response.interact_pointer_pos() {
                    if map_rect.contains(pos) {
                        let u = ((pos.x - map_rect.left()) / map_rect.width().max(1.0)) as f64;
                        let v = ((pos.y - map_rect.top()) / map_rect.height().max(1.0)) as f64;
                        let unit = unit_from_uv(u, v);
                        let is_start = !self.stroke_in_progress;
                        self.stroke_in_progress = true;
                        self.apply_brush_at_unit(unit, planet, is_start);
                    }
                }
            } else if self.stroke_in_progress && !ui.input(|i| i.pointer.primary_down()) {
                self.finish_stroke();
            }
        }

        let hd_tag = if self.detail_active { " • HD Native Pixels" } else { "" };
        let tag = format!(
            "2D Pixel Canvas {}×{} (~L{}){hd_tag}  •  Zoom {:.1}x  •  RMB/Shift: Pan  •  Scroll: Zoom",
            self.width,
            self.height,
            self.equivalent_geodesic_level(),
            self.zoom
        );
        painter.text(
            viewport_rect.left_top() + Vec2::new(10.0, 8.0),
            egui::Align2::LEFT_TOP,
            tag,
            egui::FontId::monospace(11.5),
            Color32::from_rgba_unmultiplied(210, 225, 245, 215),
        );

        if self.show_legend {
            self.draw_compact_legend(&painter, viewport_rect, planet);
        }
    }

    fn draw_compact_legend(
        &self,
        painter: &egui::Painter,
        viewport_rect: Rect,
        planet: &PlanetParams,
    ) {
        let (title, rows): (&str, Vec<([u8; 3], String)>) = match self.overlay {
            MapOverlay::ShorelineModifiers => (
                "SHORELINE MASKS",
                ShorelineModifier::ALL
                    .iter()
                    .map(|s| (s.overlay_rgb(), s.label().to_owned()))
                    .collect(),
            ),
            MapOverlay::ReliefMasks => (
                "RELIEF BIOME MASKS",
                TerrainRegionKind::ALL
                    .iter()
                    .take(10)
                    .map(|r| {
                        (
                            r.overlay_rgb(),
                            r.label().split('/').next().unwrap_or(r.label()).trim().to_owned(),
                        )
                    })
                    .collect(),
            ),
            MapOverlay::TwoToneMask => (
                "TWO-TONE MASK",
                vec![([228, 232, 224], "Land".to_owned()), ([22, 34, 52], "Ocean".to_owned())],
            ),
            _ => (
                if planet.has_surface_liquid() {
                    "PIXEL ELEVATION"
                } else {
                    "DRY PIXEL ELEVATION"
                },
                vec![
                    ([240, 244, 248], format!("+{:.0} m Peak", planet.max_elevation_m)),
                    ([186, 158, 108], "Highlands".to_owned()),
                    ([96, 150, 82], format!("{:.0} m Datum", planet.sea_level_m)),
                    (
                        if planet.has_surface_liquid() {
                            [38, 108, 168]
                        } else {
                            [114, 82, 58]
                        },
                        format!("{:.0} m Low", planet.min_bathymetry_m),
                    ),
                ],
            ),
        };
        let card_h = 34.0 + rows.len() as f32 * 18.0;
        let card_rect = Rect::from_min_size(
            Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
            Vec2::new(184.0, card_h),
        );
        painter.rect_filled(
            card_rect,
            CornerRadius::same(7),
            Color32::from_rgba_unmultiplied(12, 17, 28, 226),
        );
        painter.rect_stroke(
            card_rect,
            CornerRadius::same(7),
            Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
            egui::Align2::LEFT_TOP,
            title,
            egui::FontId::proportional(11.0),
            Color32::from_rgb(175, 210, 248),
        );
        for (i, (c, lbl)) in rows.iter().enumerate() {
            let y = card_rect.top() + 28.0 + i as f32 * 18.0;
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(11.0)),
                CornerRadius::same(2),
                Color32::from_rgb(c[0], c[1], c[2]),
            );
            painter.text(
                Pos2::new(card_rect.left() + 26.0, y + 5.5),
                egui::Align2::LEFT_CENTER,
                lbl,
                egui::FontId::proportional(10.5),
                Color32::from_rgb(218, 230, 245),
            );
        }
    }

    /// Helper used by `main.rs` to check if the HD zoom detail tile needs rebuilding.
    pub fn maybe_sync_detail_tile(
        &mut self,
        planet: &PlanetParams,
        last_vp_rect: Option<Rect>,
    ) -> Option<(usize, usize)> {
        let want_detail = self.width > PREVIEW_TEX_W as u32 && self.zoom >= 1.35;
        if !want_detail {
            self.detail_active = false;
            return None;
        }
        let vp_rect = last_vp_rect?;
        let map_rect = compute_map_rect(vp_rect, self.pan, self.zoom);
        let uv_win = visible_uv_window(vp_rect, map_rect)?;
        let uv_moved = (uv_win[0] - self.detail_uv[0]).abs() > 0.0015
            || (uv_win[1] - self.detail_uv[1]).abs() > 0.0015
            || (uv_win[2] - self.detail_uv[2]).abs() > 0.0015
            || (uv_win[3] - self.detail_uv[3]).abs() > 0.0015;
        if !self.detail_active || self.detail_rev != self.overview_rev || uv_moved {
            return Some(self.rebuild_detail_tile(uv_win, planet));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_canvas_paints_undoes_redoes_and_bakes_to_geodesic_mesh() {
        let planet = PlanetParams::default();
        let mut canvas = PixelMapCanvas::new_blank(512, 256, true, &planet);
        assert_eq!(canvas.equivalent_geodesic_level(), 5);
        assert_eq!(canvas.land_fraction_cached, 0.0);

        canvas.brush.kind = BrushKind::PaintLand;
        canvas.brush.radius_km = 1_500.0;
        let center = unit_from_uv(0.5, 0.5);
        assert!(canvas.apply_brush_at_unit(center, &planet, true));
        canvas.finish_stroke();
        assert!(
            canvas.land_fraction_cached > 0.005,
            "got land_fraction={}",
            canvas.land_fraction_cached
        );

        // Paint a relief mask & shoreline mask
        canvas.brush.kind = BrushKind::PaintReliefMask;
        canvas.brush.relief_region = TerrainRegionKind::Mountains;
        assert!(canvas.apply_brush_at_unit(center, &planet, true));
        canvas.finish_stroke();
        assert!(canvas.relief_painted_pixels > 0);

        // Undo relief mask, then redo it
        assert!(canvas.undo());
        assert_eq!(canvas.relief_painted_pixels, 0);
        assert!(canvas.redo());
        assert!(canvas.relief_painted_pixels > 0);

        // Bake onto a geodesic mesh and verify land & relief mask transferred
        let mesh = GeodesicMesh::build(4);
        let terrain = canvas.bake_to_geodesic_terrain(&mesh, &planet);
        assert!(terrain.land_area_fraction(&mesh) > 0.004);
        assert!(
            terrain
                .relief_mask
                .iter()
                .any(|&r| r == TerrainRegionKind::Mountains)
        );
    }
}

