//! Heightmap & Two-Tone map importer with arbitrary aspect-ratio solving
//! (Stretch, Crop to 2:1, Ocean Pad, Tile/Wrap).

use std::path::Path;

use image::DynamicImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, uv_from_unit};
use terranova_tectonics::segment_landmasses;

use crate::export::hypsometric_rgb;

/// Embedded official Earth bathymetry + topography equirectangular heightmap (`1280×640`, 2:1).
/// Calibrated linear elevation scale: `min_elevation_m = -8,160 m`, `max_elevation_m = +6,390 m`
/// (`57.06 m/gray`, exact sea level at `gray = 143` -> ~29.5% Earth land area, Greenland `+3.2 km`,
/// East Antarctica `+3.8 km`, Andes `+4.0 km`, Tibetan Plateau `+5.3 km`, Pacific `-4.6 km`).
pub const EARTH_HEIGHTMAP_BYTES: &[u8] = include_bytes!("../../../assets/earth_heightmap.jpg");

/// Exact calibrated `MapImportOptions` for the bundled `EARTH_HEIGHTMAP_BYTES` official Earth map.
pub fn earth_heightmap_import_options() -> MapImportOptions {
    MapImportOptions {
        kind: MapImportKind::Heightmap {
            min_elevation_m: -8_160.0,
            max_elevation_m: 6_390.0,
            invert: false,
            grayscale_mode: GrayscaleConversion::LuminanceRec709,
        },
        aspect_fit: AspectFitMode::Stretch,
        adjustments: HeightmapAdjustments::default(),
        source_projection: SourceProjection::Equirectangular,
        lat_span_deg: 90.0,
        coast_smooth_km: 0.0,
        coast_smooth_strength: 0.85,
        coast_smooth_curve: CoastSmoothCurve::Smoothstep,
        coast_smooth_shape: 1.0,
        coast_smooth_target: CoastSmoothTarget::Both,
    }
}

/// Cartographic projection of the source 2D map being imported.
/// Terranova automatically un-warps (reprojects) the source image onto the 3D sphere
/// and 2:1 Equirectangular internal representation so continents keep their true shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SourceProjection {
    /// Standard 2:1 Equirectangular (Plate Carrée) — no reprojection.
    #[default]
    Equirectangular,
    /// Web / Standard Mercator (clipped to ±85.05° or Latitude Span) — removes polar bloat.
    Mercator,
    /// Mollweide equal-area oval projection — unwarps oval world maps.
    Mollweide,
    /// Sinusoidal (Sanson-Flamsteed) equal-area projection.
    Sinusoidal,
    /// Equal-Area Cylindrical (Gall-Peters / Lambert) — fixes vertical equatorial stretch.
    EqualAreaCylindrical,
    /// Robinson pseudo-cylindrical atlas projection.
    Robinson,
    /// Winkel Tripel compromise projection (National Geographic style).
    WinkelTripel,
}

impl SourceProjection {
    pub const ALL: [Self; 7] = [
        Self::Equirectangular,
        Self::Mercator,
        Self::Mollweide,
        Self::Sinusoidal,
        Self::EqualAreaCylindrical,
        Self::Robinson,
        Self::WinkelTripel,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Equirectangular => "Equirectangular (Plate Carrée)",
            Self::Mercator => "Mercator (Un-bloat Poles)",
            Self::Mollweide => "Mollweide (Equal-Area Oval)",
            Self::Sinusoidal => "Sinusoidal (Equal-Area)",
            Self::EqualAreaCylindrical => "Equal-Area Cylindrical (Gall-Peters)",
            Self::Robinson => "Robinson (Atlas)",
            Self::WinkelTripel => "Winkel Tripel",
        }
    }

    /// True if `su = 0` and `su = 1` wrap seamlessly around `±180°` across all latitudes.
    #[inline]
    pub fn wraps_horizontally(self) -> bool {
        matches!(
            self,
            Self::Equirectangular | Self::Mercator | Self::EqualAreaCylindrical
        )
    }

    /// Natural width/height aspect ratio of the projection for a given symmetric latitude span.
    #[inline]
    pub fn natural_aspect(self, lat_span_deg: f32) -> f64 {
        let max_lat = (lat_span_deg as f64).clamp(30.0, 90.0).to_radians();
        match self {
            Self::Equirectangular => std::f64::consts::PI / max_lat,
            Self::Mercator => {
                let phi = max_lat.min(85.051_128_78_f64.to_radians());
                let y_max = (std::f64::consts::FRAC_PI_4 + 0.5 * phi).tan().ln();
                (std::f64::consts::PI / y_max.max(1e-6)).clamp(0.5, 6.0)
            }
            Self::Mollweide => {
                let theta = mollweide_theta(max_lat);
                (2.0 / theta.sin().max(1e-6)).clamp(1.0, 6.0)
            }
            Self::Sinusoidal => (std::f64::consts::PI / max_lat).clamp(1.0, 6.0),
            Self::EqualAreaCylindrical => (std::f64::consts::FRAC_PI_2 / max_lat.sin().max(1e-6)).clamp(1.0, 6.0),
            Self::Robinson => (1.971_0 / robinson_pdfe(max_lat.to_degrees()).max(1e-6)).clamp(1.0, 6.0),
            Self::WinkelTripel => {
                let x_max = 1.0 + std::f64::consts::FRAC_PI_2;
                let (_, y_max) = winkel_tripel_xy(max_lat, std::f64::consts::PI);
                (x_max / y_max.max(1e-6)).clamp(1.0, 6.0)
            }
        }
    }
}

#[inline]
fn default_lat_span_deg() -> f32 {
    90.0
}

#[inline]
fn mollweide_theta(lat: f64) -> f64 {
    let target = std::f64::consts::PI * lat.sin();
    let mut theta = lat;
    for _ in 0..8 {
        let f = 2.0 * theta + (2.0 * theta).sin() - target;
        let df = 2.0 + 2.0 * (2.0 * theta).cos();
        if df.abs() < 1e-12 {
            break;
        }
        let step = f / df;
        theta -= step;
        if step.abs() < 1e-12 {
            break;
        }
    }
    theta.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2)
}

/// Official Arthur H. Robinson (1974) table at 5° intervals from 0° to 90°.
const ROBINSON_PLEN: [f64; 19] = [
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962, 0.8679,
    0.8350, 0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
];
const ROBINSON_PDFE: [f64; 19] = [
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571, 0.6176,
    0.6769, 0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
];

#[inline]
fn interp_robinson(table: &[f64; 19], abs_lat_deg: f64) -> f64 {
    let f = (abs_lat_deg.clamp(0.0, 90.0)) / 5.0;
    let i = (f.floor() as usize).min(17);
    let t = f - i as f64;
    // Smooth Catmull-Rom cubic interpolation for C1-continuous parallels
    let p0 = table[i.saturating_sub(1)];
    let p1 = table[i];
    let p2 = table[i + 1];
    let p3 = table[(i + 2).min(18)];
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[inline]
fn robinson_plen(abs_lat_deg: f64) -> f64 {
    interp_robinson(&ROBINSON_PLEN, abs_lat_deg)
}

#[inline]
fn robinson_pdfe(abs_lat_deg: f64) -> f64 {
    interp_robinson(&ROBINSON_PDFE, abs_lat_deg)
}

#[inline]
fn winkel_tripel_xy(lat: f64, lon: f64) -> (f64, f64) {
    let cos_phi = lat.cos();
    let half_lon = 0.5 * lon;
    let alpha = (cos_phi * half_lon.cos()).clamp(-1.0, 1.0).acos();
    let inv_sinc = if alpha < 1e-9 {
        1.0
    } else {
        alpha / alpha.sin()
    };
    let x = 0.5 * (lon * std::f64::consts::FRAC_2_PI + 2.0 * cos_phi * half_lon.sin() * inv_sinc);
    let y = 0.5 * (lat + lat.sin() * inv_sinc);
    (x, y)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AspectFitMode {
    /// Stretch image directly to fill the 2:1 equirectangular globe.
    Stretch,
    /// Center-crop the largest 2:1 region without aspect distortion.
    CropTo2to1,
    /// Preserve aspect ratio centered on the globe, padding empty margins with ocean.
    OceanPad,
    /// Tile/repeat the source image seamlessly to cover the 2:1 globe.
    TileWrap,
}

impl AspectFitMode {
    pub const ALL: [Self; 4] = [
        Self::Stretch,
        Self::CropTo2to1,
        Self::OceanPad,
        Self::TileWrap,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Stretch => "Stretch to 2:1",
            Self::CropTo2to1 => "Center Crop to 2:1",
            Self::OceanPad => "Fit + Ocean Pad",
            Self::TileWrap => "Tile / Wrap",
        }
    }
}

/// Method used to convert a color (RGB) image into grayscale height values when confirmed by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GrayscaleConversion {
    #[default]
    LuminanceRec709,
    AverageRgb,
    RedChannel,
    GreenChannel,
    BlueChannel,
    MaxChannel,
    CustomRgbWeights,
}

impl GrayscaleConversion {
    pub const ALL: [Self; 7] = [
        Self::LuminanceRec709,
        Self::AverageRgb,
        Self::RedChannel,
        Self::GreenChannel,
        Self::BlueChannel,
        Self::MaxChannel,
        Self::CustomRgbWeights,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LuminanceRec709 => "Perceptual Luminance (Rec.709)",
            Self::AverageRgb => "Average (R+G+B)/3",
            Self::RedChannel => "Red Channel Only",
            Self::GreenChannel => "Green Channel Only",
            Self::BlueChannel => "Blue Channel Only",
            Self::MaxChannel => "Max(R, G, B)",
            Self::CustomRgbWeights => "Custom RGB Balance",
        }
    }

    #[inline]
    pub fn convert_rgb(self, r: f64, g: f64, b: f64, custom_weights: [f32; 3]) -> f64 {
        match self {
            Self::LuminanceRec709 => 0.2126 * r + 0.7152 * g + 0.0722 * b,
            Self::AverageRgb => (r + g + b) / 3.0,
            Self::RedChannel => r,
            Self::GreenChannel => g,
            Self::BlueChannel => b,
            Self::MaxChannel => r.max(g).max(b),
            Self::CustomRgbWeights => {
                let wr = custom_weights[0].max(0.0) as f64;
                let wg = custom_weights[1].max(0.0) as f64;
                let wb = custom_weights[2].max(0.0) as f64;
                let sum = (wr + wg + wb).max(1e-6);
                (wr * r + wg * g + wb * b) / sum
            }
        }
    }
}

/// Real-time heightmap color balancing, levels stretching, and tone-curve adjustments
/// applied identically in the creator visualizer preview and final planet import.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeightmapAdjustments {
    /// Input black level mapped to 0.0 (`0.0..=0.98`).
    pub black_level: f32,
    /// Input white level mapped to 1.0 (`0.02..=1.0`).
    pub white_level: f32,
    /// Additive brightness offset (`-0.5..=0.5`).
    pub brightness: f32,
    /// Mid-point contrast multiplier (`0.2..=3.0`).
    pub contrast: f32,
    /// Power-law gamma exponent (`0.25..=4.0`; `<1` lifts lowlands, `>1` sharpens peaks).
    pub gamma: f32,
    /// Per-channel RGB balance weights used when converting color maps with Custom RGB Balance.
    pub rgb_weights: [f32; 3],
}

impl Default for HeightmapAdjustments {
    fn default() -> Self {
        Self {
            black_level: 0.0,
            white_level: 1.0,
            brightness: 0.0,
            contrast: 1.0,
            gamma: 1.0,
            rgb_weights: [0.2126, 0.7152, 0.0722],
        }
    }
}

impl HeightmapAdjustments {
    /// Applies black/white levels stretch, brightness, contrast, and gamma to a raw `0..1` sample.
    #[inline]
    pub fn apply_tone(self, raw: f64) -> f64 {
        let lo = (self.black_level as f64).clamp(0.0, 0.98);
        let hi = (self.white_level as f64).clamp(lo + 0.01, 1.0);
        let mut v = ((raw - lo) / (hi - lo)).clamp(0.0, 1.0);
        v = ((v - 0.5) * (self.contrast as f64).clamp(0.1, 4.0) + 0.5 + self.brightness as f64)
            .clamp(0.0, 1.0);
        let g = (self.gamma as f64).clamp(0.2, 5.0);
        if (g - 1.0).abs() > 1e-4 {
            v = v.powf(g);
        }
        v.clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewRenderMode {
    Hypsometric,
    Grayscale,
    LandOceanMask,
}

impl PreviewRenderMode {
    pub const ALL: [Self; 3] = [Self::Hypsometric, Self::Grayscale, Self::LandOceanMask];

    pub fn label(self) -> &'static str {
        match self {
            Self::Hypsometric => "Hypsometric Ramp",
            Self::Grayscale => "Grayscale Height",
            Self::LandOceanMask => "Land / Ocean Mask",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MapImportKind {
    Heightmap {
        min_elevation_m: f32,
        max_elevation_m: f32,
        invert: bool,
        #[serde(default)]
        grayscale_mode: GrayscaleConversion,
    },
    TwoToneLandmask {
        /// Normalized luminance threshold (`0.0..1.0`) separating land from ocean.
        threshold: f32,
        /// Swap land and ocean classification.
        invert_land: bool,
        /// Classify strong blue/cyan pixels as ocean automatically (helpful for colored two-tone maps).
        detect_ocean_blue: bool,
    },
}

/// Elevation transition curve profile used by heightmap land-ocean smoothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CoastSmoothCurve {
    /// Classic S-curve: gentle shoreline + smooth blend into interior/abyss.
    #[default]
    Smoothstep,
    /// Constant-slope linear ramp from shoreline to `coast_smooth_km`.
    Linear,
    /// Concave shelf: stays low/shallow near the shore, then rises/drops steeper further out.
    WideShelf,
    /// Convex cliff/fjord: rises/drops quickly off the shoreline, then levels out.
    SteepCoast,
}

impl CoastSmoothCurve {
    pub const ALL: [Self; 4] = [
        Self::Smoothstep,
        Self::Linear,
        Self::WideShelf,
        Self::SteepCoast,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Smoothstep => "S-Curve",
            Self::Linear => "Linear",
            Self::WideShelf => "Wide Shelf",
            Self::SteepCoast => "Steep Coast",
        }
    }

    /// Evaluates the normalized transition ramp `f(u) ∈ [0, 1]` at normalized distance `u ∈ [0, 1]`
    /// from the coastline, biased by continuous `shape` exponent (`0.25..=4.0`, `1.0` = neutral).
    #[inline]
    pub fn eval(self, u: f32, shape: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        let base = match self {
            Self::Smoothstep => u * u * (3.0 - 2.0 * u),
            Self::Linear => u,
            Self::WideShelf => u * u,
            Self::SteepCoast => 1.0 - (1.0 - u) * (1.0 - u),
        };
        let exp = shape.clamp(0.25, 4.0);
        base.powf(exp).clamp(0.0, 1.0)
    }
}

/// Which side(s) of the shoreline receive heightmap land-ocean transition smoothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CoastSmoothTarget {
    #[default]
    Both,
    LandOnly,
    OceanOnly,
}

impl CoastSmoothTarget {
    pub const ALL: [Self; 3] = [Self::Both, Self::LandOnly, Self::OceanOnly];

    pub fn label(self) -> &'static str {
        match self {
            Self::Both => "Land & Ocean",
            Self::LandOnly => "Land Only",
            Self::OceanOnly => "Ocean Only",
        }
    }
}

fn default_coast_smooth_strength() -> f32 {
    0.85
}

fn default_coast_smooth_shape() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapImportOptions {
    pub kind: MapImportKind,
    pub aspect_fit: AspectFitMode,
    #[serde(default)]
    pub adjustments: HeightmapAdjustments,
    #[serde(default)]
    pub source_projection: SourceProjection,
    /// Symmetric latitude span covered by the imported image (`30°..=90°`, default `90°`).
    /// Latitudes poleward of `±lat_span_deg` are padded with ocean so hand-drawn flat maps
    /// are not pinched into the poles.
    #[serde(default = "default_lat_span_deg")]
    pub lat_span_deg: f32,
    /// Uncapped coastline land-ocean elevation transition smoothing distance in km (`0` = off).
    /// Smoothly feathers abrupt coastal cliffs and sheer shelf drop-offs toward sea level without moving coastlines.
    #[serde(default)]
    pub coast_smooth_km: f32,
    /// Overall intensity of coastline transition smoothing (`0.0..=1.0`, default `0.85`).
    #[serde(default = "default_coast_smooth_strength")]
    pub coast_smooth_strength: f32,
    /// Shape profile of the transition curve from shoreline (`0 km`) to `coast_smooth_km`.
    #[serde(default)]
    pub coast_smooth_curve: CoastSmoothCurve,
    /// Continuous power-law curve bias (`0.25..=4.0`; `<1` = steeper near coast, `>1` = wider flat shelf).
    #[serde(default = "default_coast_smooth_shape")]
    pub coast_smooth_shape: f32,
    /// Whether to smooth both sides of the shoreline, land only, or ocean only.
    #[serde(default)]
    pub coast_smooth_target: CoastSmoothTarget,
}

impl Default for MapImportOptions {
    fn default() -> Self {
        Self {
            kind: MapImportKind::Heightmap {
                min_elevation_m: -8_000.0,
                max_elevation_m: 8_000.0,
                invert: false,
                grayscale_mode: GrayscaleConversion::LuminanceRec709,
            },
            aspect_fit: AspectFitMode::Stretch,
            adjustments: HeightmapAdjustments::default(),
            source_projection: SourceProjection::Equirectangular,
            lat_span_deg: 90.0,
            coast_smooth_km: 0.0,
            coast_smooth_strength: 0.85,
            coast_smooth_curve: CoastSmoothCurve::Smoothstep,
            coast_smooth_shape: 1.0,
            coast_smooth_target: CoastSmoothTarget::Both,
        }
    }
}

/// Summary produced when inspecting a candidate import image before loading it onto the planet.
#[derive(Debug, Clone, Copy)]
pub struct ImageInspectInfo {
    pub width: u32,
    pub height: u32,
    /// True if every sampled pixel is black/white/gray (within tolerance).
    pub is_grayscale: bool,
    /// Fraction of sampled pixels that contain noticeable color saturation (`0.0..1.0`).
    pub colored_fraction: f32,
}

#[derive(Debug, Clone)]
pub struct ImportReport {
    pub src_width: u32,
    pub src_height: u32,
    pub land_fraction: f64,
    pub landmass_count: usize,
    pub two_tone_mode: bool,
}

/// Inspects `(width, height)` of an image or 2:1 `.r16`/`.raw` file without full decoding.
pub fn inspect_image_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "r16" || ext == "raw" {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("Cannot read '{}': {e}", path.display()))?;
        let bytes = meta.len() as usize;
        if bytes < 8 || bytes % 2 != 0 {
            return Err("Raw .r16/.raw file must have an even byte length".to_owned());
        }
        let px = bytes / 2;
        let h = ((px as f64) * 0.5).sqrt().round() as usize;
        let w = h * 2;
        if w * h != px || w == 0 {
            return Err(format!("Raw .r16 pixel count ({px}) is not a 2:1 grid"));
        }
        return Ok((w as u32, h as u32));
    }
    image::image_dimensions(path)
        .map_err(|e| format!("Failed to read image dimensions '{}': {e}", path.display()))
}

/// Inspects dimensions AND checks whether the image is strictly black/white/grayscale or colored.
pub fn inspect_image_info(path: &Path) -> Result<ImageInspectInfo, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "r16" || ext == "raw" {
        let (width, height) = inspect_image_dimensions(path)?;
        return Ok(ImageInspectInfo {
            width,
            height,
            is_grayscale: true,
            colored_fraction: 0.0,
        });
    }

    let dyn_img = image::open(path)
        .map_err(|e| format!("Failed to inspect image '{}': {e}", path.display()))?;
    let width = dyn_img.width();
    let height = dyn_img.height();

    match dyn_img {
        DynamicImage::ImageLuma8(_)
        | DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_) => Ok(ImageInspectInfo {
            width,
            height,
            is_grayscale: true,
            colored_fraction: 0.0,
        }),
        other => {
            let rgb = other.into_rgb8();
            let raw = rgb.as_raw();
            let total_px = (width as usize) * (height as usize);
            let stride = (total_px / 65_536).max(1);
            let mut sampled = 0usize;
            let mut colored = 0usize;
            let mut i = 0usize;
            while i < total_px {
                let off = i * 3;
                let r = raw[off] as i16;
                let g = raw[off + 1] as i16;
                let b = raw[off + 2] as i16;
                let spread = (r - g).abs().max((g - b).abs()).max((r - b).abs());
                if spread > 8 {
                    colored += 1;
                }
                sampled += 1;
                i += stride;
            }
            let frac = if sampled > 0 {
                colored as f32 / sampled as f32
            } else {
                0.0
            };
            Ok(ImageInspectInfo {
                width,
                height,
                is_grayscale: frac <= 0.004,
                colored_fraction: frac,
            })
        }
    }
}

/// Maps equirectangular globe UV `(u, v) in [0, 1]^2` into source image UV `(su, sv)`
/// according to `projection`, `lat_span_deg` (polar margin clamp), and `aspect_fit`.
/// Returns `None` when outside the latitude span (polar cap ocean margin) or inside an `OceanPad` margin.
#[inline]
pub fn map_globe_uv_to_source(
    u: f64,
    v: f64,
    src_w: u32,
    src_h: u32,
    fit: AspectFitMode,
    projection: SourceProjection,
    lat_span_deg: f32,
) -> Option<(f64, f64)> {
    let lat = (0.5 - v.clamp(0.0, 1.0)) * std::f64::consts::PI;
    let lon = (u.clamp(0.0, 1.0) - 0.5) * std::f64::consts::TAU;
    let max_lat = (lat_span_deg as f64).clamp(30.0, 90.0).to_radians();

    if lat.abs() > max_lat + 1e-9 {
        return None;
    }

    let (pu, pv) = match projection {
        SourceProjection::Equirectangular => {
            let pu = u.clamp(0.0, 1.0);
            let pv = (0.5 - lat / (2.0 * max_lat)).clamp(0.0, 1.0);
            (pu, pv)
        }
        SourceProjection::Mercator => {
            let phi_max = max_lat.min(85.051_128_78_f64.to_radians());
            if lat.abs() > phi_max + 1e-9 {
                return None;
            }
            let y = (std::f64::consts::FRAC_PI_4 + 0.5 * lat).tan().ln();
            let y_max = (std::f64::consts::FRAC_PI_4 + 0.5 * phi_max).tan().ln().max(1e-6);
            (u.clamp(0.0, 1.0), (0.5 - 0.5 * (y / y_max)).clamp(0.0, 1.0))
        }
        SourceProjection::Mollweide => {
            let theta = mollweide_theta(lat);
            let theta_max = mollweide_theta(max_lat);
            let x = (lon / std::f64::consts::PI) * theta.cos();
            let y = theta.sin() / theta_max.sin().max(1e-6);
            ((0.5 + 0.5 * x).clamp(0.0, 1.0), (0.5 - 0.5 * y).clamp(0.0, 1.0))
        }
        SourceProjection::Sinusoidal => {
            let x = (lon / std::f64::consts::PI) * lat.cos();
            let y = lat / max_lat.max(1e-6);
            ((0.5 + 0.5 * x).clamp(0.0, 1.0), (0.5 - 0.5 * y).clamp(0.0, 1.0))
        }
        SourceProjection::EqualAreaCylindrical => {
            let y = lat.sin() / max_lat.sin().max(1e-6);
            (u.clamp(0.0, 1.0), (0.5 - 0.5 * y).clamp(0.0, 1.0))
        }
        SourceProjection::Robinson => {
            let abs_deg = lat.abs().to_degrees();
            let max_deg = max_lat.to_degrees();
            let x = (lon / std::f64::consts::PI) * robinson_plen(abs_deg);
            let y = lat.signum() * robinson_pdfe(abs_deg) / robinson_pdfe(max_deg).max(1e-6);
            ((0.5 + 0.5 * x).clamp(0.0, 1.0), (0.5 - 0.5 * y).clamp(0.0, 1.0))
        }
        SourceProjection::WinkelTripel => {
            let x_max = 1.0 + std::f64::consts::FRAC_PI_2;
            let (_, y_max) = winkel_tripel_xy(max_lat, std::f64::consts::PI);
            let (wx, wy) = winkel_tripel_xy(lat, lon);
            (
                (0.5 + 0.5 * (wx / x_max)).clamp(0.0, 1.0),
                (0.5 - 0.5 * (wy / y_max.max(1e-6))).clamp(0.0, 1.0),
            )
        }
    };

    let target_aspect = projection.natural_aspect(lat_span_deg);
    map_uv_with_aspect_target(pu, pv, src_w, src_h, fit, target_aspect)
}

#[cfg(test)]
#[inline]
fn map_uv_with_aspect(
    u: f64,
    v: f64,
    src_w: u32,
    src_h: u32,
    fit: AspectFitMode,
) -> Option<(f64, f64)> {
    map_uv_with_aspect_target(u, v, src_w, src_h, fit, 2.0)
}

#[inline]
fn map_uv_with_aspect_target(
    u: f64,
    v: f64,
    src_w: u32,
    src_h: u32,
    fit: AspectFitMode,
    target_aspect: f64,
) -> Option<(f64, f64)> {
    let src_aspect = (src_w as f64) / (src_h.max(1) as f64);

    match fit {
        AspectFitMode::Stretch => Some((u.clamp(0.0, 1.0), v.clamp(0.0, 1.0))),
        AspectFitMode::CropTo2to1 => {
            if src_aspect > target_aspect {
                // Wider than 2:1 -> crop left/right
                let keep_u = target_aspect / src_aspect;
                let su = (1.0 - keep_u) * 0.5 + u * keep_u;
                Some((su.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
            } else {
                // Taller than 2:1 -> crop top/bottom
                let keep_v = src_aspect / target_aspect;
                let sv = (1.0 - keep_v) * 0.5 + v * keep_v;
                Some((u.clamp(0.0, 1.0), sv.clamp(0.0, 1.0)))
            }
        }
        AspectFitMode::OceanPad => {
            if src_aspect > target_aspect {
                // Wider than 2:1 -> pad top/bottom with ocean
                let used_v = target_aspect / src_aspect;
                let pad = (1.0 - used_v) * 0.5;
                if v < pad || v > 1.0 - pad {
                    None
                } else {
                    Some((u.clamp(0.0, 1.0), ((v - pad) / used_v).clamp(0.0, 1.0)))
                }
            } else {
                // Taller than 2:1 -> pad left/right with ocean
                let used_u = src_aspect / target_aspect;
                let pad = (1.0 - used_u) * 0.5;
                if u < pad || u > 1.0 - pad {
                    None
                } else {
                    Some((((u - pad) / used_u).clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
                }
            }
        }
        AspectFitMode::TileWrap => {
            let su = (u * (target_aspect / src_aspect).max(1.0)).rem_euclid(1.0);
            let sv = (v * (src_aspect / target_aspect).max(1.0)).rem_euclid(1.0);
            Some((su, sv))
        }
    }
}

enum LoadedImage {
    Gray16 { w: u32, h: u32, data: Vec<u16> },
    Rgb8 { w: u32, h: u32, data: Vec<u8> },
}

impl LoadedImage {
    fn dims(&self) -> (u32, u32) {
        match self {
            Self::Gray16 { w, h, .. } | Self::Rgb8 { w, h, .. } => (*w, *h),
        }
    }

    /// Bilinearly samples normalized luminance in `[0.0, 1.0]` using `conv` for RGB images.
    fn sample_luma(
        &self,
        su: f64,
        sv: f64,
        wrap_x: bool,
        conv: GrayscaleConversion,
        custom_weights: [f32; 3],
    ) -> f64 {
        let (w, h) = self.dims();
        let wf = w as f64;
        let hf = h as f64;
        let fx = su * (wf - 1.0).max(0.0);
        let fy = sv * (hf - 1.0).max(0.0);
        let x0 = (fx.floor() as isize).clamp(0, w as isize - 1) as usize;
        let y0 = (fy.floor() as isize).clamp(0, h as isize - 1) as usize;
        let x1 = if wrap_x {
            (x0 + 1) % (w as usize)
        } else {
            (x0 + 1).min(w as usize - 1)
        };
        let y1 = (y0 + 1).min(h as usize - 1);
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let at = |x: usize, y: usize| -> f64 {
            let idx = y * (w as usize) + x;
            match self {
                Self::Gray16 { data, .. } => data[idx] as f64 / 65535.0,
                Self::Rgb8 { data, .. } => {
                    let b = idx * 3;
                    conv.convert_rgb(
                        data[b] as f64 / 255.0,
                        data[b + 1] as f64 / 255.0,
                        data[b + 2] as f64 / 255.0,
                        custom_weights,
                    )
                }
            }
        };

        let c00 = at(x0, y0);
        let c10 = at(x1, y0);
        let c01 = at(x0, y1);
        let c11 = at(x1, y1);
        let top = c00 * (1.0 - tx) + c10 * tx;
        let bot = c01 * (1.0 - tx) + c11 * tx;
        top * (1.0 - ty) + bot * ty
    }

    /// Samples nearest RGB `[r, g, b]` in `0..1` for color-aware two-tone blue-ocean detection.
    fn sample_rgb_nearest(&self, su: f64, sv: f64) -> [f64; 3] {
        let (w, h) = self.dims();
        let x = ((su * (w as f64 - 1.0)).round() as usize).min(w as usize - 1);
        let y = ((sv * (h as f64 - 1.0)).round() as usize).min(h as usize - 1);
        let idx = y * (w as usize) + x;
        match self {
            Self::Gray16 { data, .. } => {
                let g = data[idx] as f64 / 65535.0;
                [g, g, g]
            }
            Self::Rgb8 { data, .. } => {
                let b = idx * 3;
                [
                    data[b] as f64 / 255.0,
                    data[b + 1] as f64 / 255.0,
                    data[b + 2] as f64 / 255.0,
                ]
            }
        }
    }
}

/// Inspects an in-memory encoded image (`PNG`/`JPEG`/etc.) for dimensions and grayscale detection.
pub fn inspect_image_bytes(bytes: &[u8]) -> Result<ImageInspectInfo, String> {
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("Failed to decode embedded image: {e}"))?;
    let width = dyn_img.width();
    let height = dyn_img.height();
    let rgb = dyn_img.into_rgb8();
    let total = (width as usize * height as usize).max(1);
    let step = (total / 40_000).max(1);
    let mut checked = 0usize;
    let mut colored = 0usize;
    let raw = rgb.as_raw();
    let mut idx = 0usize;
    while idx < total {
        let b = idx * 3;
        let r = raw[b] as i16;
        let g = raw[b + 1] as i16;
        let bl = raw[b + 2] as i16;
        let spread = (r.max(g).max(bl) - r.min(g).min(bl)) as u16;
        if spread > 12 {
            colored += 1;
        }
        checked += 1;
        idx += step;
    }
    let frac = if checked > 0 {
        colored as f32 / checked as f32
    } else {
        0.0
    };
    Ok(ImageInspectInfo {
        width,
        height,
        is_grayscale: frac <= 0.004,
        colored_fraction: frac,
    })
}

fn load_source_image_bytes(bytes: &[u8], prefer_rgb: bool) -> Result<LoadedImage, String> {
    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| format!("Failed to decode image bytes: {e}"))?;
    if prefer_rgb {
        let rgb = dyn_img.into_rgb8();
        let (w, h) = rgb.dimensions();
        return Ok(LoadedImage::Rgb8 {
            w,
            h,
            data: rgb.into_raw(),
        });
    }
    let buf = dyn_img.into_luma8();
    let (w, h) = buf.dimensions();
    let data = buf.into_raw().into_iter().map(|v| (v as u16) * 257).collect();
    Ok(LoadedImage::Gray16 { w, h, data })
}

fn load_source_image(path: &Path, prefer_rgb: bool) -> Result<LoadedImage, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "r16" || ext == "raw" {
        let (w, h) = inspect_image_dimensions(path)?;
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        let data: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return Ok(LoadedImage::Gray16 { w, h, data });
    }

    let dyn_img = image::open(path)
        .map_err(|e| format!("Failed to open image '{}': {e}", path.display()))?;

    if prefer_rgb {
        let rgb = dyn_img.into_rgb8();
        let (w, h) = rgb.dimensions();
        return Ok(LoadedImage::Rgb8 {
            w,
            h,
            data: rgb.into_raw(),
        });
    }

    match dyn_img {
        DynamicImage::ImageLuma16(buf) => {
            let (w, h) = buf.dimensions();
            Ok(LoadedImage::Gray16 {
                w,
                h,
                data: buf.into_raw(),
            })
        }
        DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => {
            let buf = dyn_img.into_luma16();
            let (w, h) = buf.dimensions();
            Ok(LoadedImage::Gray16 {
                w,
                h,
                data: buf.into_raw(),
            })
        }
        other => {
            let buf = other.into_luma8();
            let (w, h) = buf.dimensions();
            let data = buf.into_raw().into_iter().map(|v| (v as u16) * 257).collect();
            Ok(LoadedImage::Gray16 { w, h, data })
        }
    }
}

/// Lightweight cached downsampled copy of an import image for 60 FPS live preview in the creator.
pub struct ImportPreviewSource {
    pub orig_width: u32,
    pub orig_height: u32,
    inner: LoadedImage,
}

impl ImportPreviewSource {
    /// Decodes and downsamples an in-memory encoded image (e.g. `EARTH_HEIGHTMAP_BYTES`) for 60 FPS preview.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode preview image bytes: {e}"))?;
        let orig_width = dyn_img.width();
        let orig_height = dyn_img.height();
        let resized = if orig_width > 512 || orig_height > 512 {
            dyn_img.resize(512, 512, image::imageops::FilterType::Triangle)
        } else {
            dyn_img
        };
        let rgb = resized.into_rgb8();
        let (w, h) = rgb.dimensions();
        Ok(Self {
            orig_width,
            orig_height,
            inner: LoadedImage::Rgb8 {
                w,
                h,
                data: rgb.into_raw(),
            },
        })
    }

    /// Loads and optionally downsamples an import map (max 512px wide) for instant interactive preview.
    pub fn load(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        if ext == "r16" || ext == "raw" {
            let loaded = load_source_image(path, false)?;
            let (orig_width, orig_height) = loaded.dims();
            let LoadedImage::Gray16 { w, h, data } = loaded else {
                unreachable!()
            };
            let max_dim = 512u32;
            if w <= max_dim && h <= max_dim {
                return Ok(Self {
                    orig_width,
                    orig_height,
                    inner: LoadedImage::Gray16 { w, h, data },
                });
            }
            let scale = (max_dim as f64 / w.max(h) as f64).min(1.0);
            let nw = ((w as f64 * scale).round() as u32).max(2);
            let nh = ((h as f64 * scale).round() as u32).max(2);
            let mut down = Vec::with_capacity((nw * nh) as usize);
            for y in 0..nh {
                let sy = ((y as f64 / (nh - 1) as f64) * (h - 1) as f64).round() as usize;
                for x in 0..nw {
                    let sx = ((x as f64 / (nw - 1) as f64) * (w - 1) as f64).round() as usize;
                    down.push(data[sy * (w as usize) + sx]);
                }
            }
            return Ok(Self {
                orig_width,
                orig_height,
                inner: LoadedImage::Gray16 {
                    w: nw,
                    h: nh,
                    data: down,
                },
            });
        }

        let dyn_img = image::open(path)
            .map_err(|e| format!("Failed to open preview image '{}': {e}", path.display()))?;
        let orig_width = dyn_img.width();
        let orig_height = dyn_img.height();
        let resized = if orig_width > 512 || orig_height > 512 {
            dyn_img.resize(512, 512, image::imageops::FilterType::Triangle)
        } else {
            dyn_img
        };
        let rgb = resized.into_rgb8();
        let (w, h) = rgb.dimensions();
        Ok(Self {
            orig_width,
            orig_height,
            inner: LoadedImage::Rgb8 {
                w,
                h,
                data: rgb.into_raw(),
            },
        })
    }

    /// Computes actual `(min_luma, max_luma)` bounds for the "Auto-Stretch Levels" button.
    pub fn compute_auto_levels(&self, opts: &MapImportOptions) -> (f32, f32) {
        let conv = match opts.kind {
            MapImportKind::Heightmap { grayscale_mode, .. } => grayscale_mode,
            MapImportKind::TwoToneLandmask { .. } => GrayscaleConversion::LuminanceRec709,
        };
        let cw = opts.adjustments.rgb_weights;
        let (w, h) = self.inner.dims();
        let mut lo = 1.0_f64;
        let mut hi = 0.0_f64;
        for y in 0..h {
            let sv = y as f64 / (h.saturating_sub(1).max(1)) as f64;
            for x in 0..w {
                let su = x as f64 / (w.saturating_sub(1).max(1)) as f64;
                let v = self.inner.sample_luma(su, sv, false, conv, cw);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
        if hi - lo < 0.01 {
            (0.0, 1.0)
        } else {
            (lo.clamp(0.0, 0.98) as f32, hi.clamp(lo + 0.01, 1.0) as f32)
        }
    }

    /// Renders a live 2:1 equirectangular RGBA8 preview (`out_w × out_h`) showing exact aspect-ratio
    /// fit, levels stretch, color balancing, sea level cutoff, and returns `(rgba, land_fraction)`.
    pub fn render_preview_rgba(
        &self,
        params: &PlanetParams,
        opts: &MapImportOptions,
        mode: PreviewRenderMode,
        out_w: usize,
        out_h: usize,
    ) -> (Vec<u8>, f32) {
        let sea = params.sea_level_m as f32;
        let max_el = params.max_elevation_m as f32;
        let min_dry = params.min_dry_land_m as f32;
        let min_bath = params.min_bathymetry_m as f32;
        let liquid_rgb = params.liquid_cycle.properties.liquid_color;
        let wrap_x = opts.source_projection.wraps_horizontally()
            && matches!(opts.aspect_fit, AspectFitMode::Stretch | AspectFitMode::TileWrap);
        let adj = opts.adjustments;

        let mut rgba = vec![0u8; out_w * out_h * 4];
        let total_px = (out_w * out_h).max(1);
        let mut elev_buf = vec![0.0_f32; total_px];
        let mut land_buf = vec![false; total_px];
        let mut norm_buf = vec![0.0_f32; total_px];
        let mut mapped_buf = vec![false; total_px];
        let mut land_px = 0usize;

        for y in 0..out_h {
            let v = (y as f64 + 0.5) / out_h as f64;
            for x in 0..out_w {
                let u = (x as f64 + 0.5) / out_w as f64;
                let mapped = map_globe_uv_to_source(
                    u,
                    v,
                    self.orig_width,
                    self.orig_height,
                    opts.aspect_fit,
                    opts.source_projection,
                    opts.lat_span_deg,
                );

                let (elev, is_land, norm_v) = match opts.kind {
                    MapImportKind::Heightmap {
                        min_elevation_m,
                        max_elevation_m,
                        invert,
                        grayscale_mode,
                    } => {
                        let span = (max_elevation_m - min_elevation_m) as f64;
                        if let Some((su, sv)) = mapped {
                            let raw = self.inner.sample_luma(
                                su,
                                sv,
                                wrap_x,
                                grayscale_mode,
                                adj.rgb_weights,
                            );
                            let mut toned = adj.apply_tone(raw);
                            if invert {
                                toned = 1.0 - toned;
                            }
                            let el = (min_elevation_m as f64 + toned * span) as f32;
                            (el, el >= sea, toned as f32)
                        } else {
                            (min_elevation_m, false, 0.0)
                        }
                    }
                    MapImportKind::TwoToneLandmask {
                        threshold,
                        invert_land,
                        detect_ocean_blue,
                    } => {
                        if let Some((su, sv)) = mapped {
                            let mut is_l = if detect_ocean_blue {
                                let [r, g, b] = self.inner.sample_rgb_nearest(su, sv);
                                let blue_dom = b - r.max(g);
                                let cyan_dom = (g + b) * 0.5 - r;
                                if blue_dom > 0.12 || cyan_dom > 0.22 {
                                    false
                                } else {
                                    let raw = 0.299 * r + 0.587 * g + 0.114 * b;
                                    adj.apply_tone(raw) >= threshold as f64
                                }
                            } else {
                                let raw = self.inner.sample_luma(
                                    su,
                                    sv,
                                    wrap_x,
                                    GrayscaleConversion::LuminanceRec709,
                                    adj.rgb_weights,
                                );
                                adj.apply_tone(raw) >= threshold as f64
                            };
                            if invert_land {
                                is_l = !is_l;
                            }
                            if is_l {
                                (sea + 400.0, true, 0.78)
                            } else {
                                (sea - 2800.0, false, 0.18)
                            }
                        } else {
                            (sea - 2800.0, false, 0.0)
                        }
                    }
                };

                let idx = y * out_w + x;
                elev_buf[idx] = elev;
                land_buf[idx] = is_land;
                norm_buf[idx] = norm_v;
                mapped_buf[idx] = mapped.is_some();
                if is_land {
                    land_px += 1;
                }
            }
        }

        // Apply live Land-Ocean Transition Smoothing directly in Creator Heightmap Preview!
        if let MapImportKind::Heightmap {
            min_elevation_m,
            max_elevation_m,
            ..
        } = opts.kind
            && opts.coast_smooth_km > 0.5
            && opts.coast_smooth_strength > 1e-3
        {
            smooth_preview_grid_land_ocean(
                out_w,
                out_h,
                params,
                opts,
                &land_buf,
                &mut elev_buf,
            );
            let span = (max_elevation_m - min_elevation_m).max(1.0);
            for i in 0..total_px {
                norm_buf[i] = ((elev_buf[i] - min_elevation_m) / span).clamp(0.0, 1.0);
            }
        }

        for i in 0..total_px {
            let elev = elev_buf[i];
            let is_land = land_buf[i];
            let norm_v = norm_buf[i];
            let is_mapped = mapped_buf[i];

            let rgb = match mode {
                PreviewRenderMode::Hypsometric => hypsometric_rgb(
                    elev,
                    is_land,
                    sea,
                    min_dry,
                    min_bath,
                    max_el,
                    liquid_rgb,
                    matches!(opts.kind, MapImportKind::TwoToneLandmask { .. }),
                ),
                PreviewRenderMode::Grayscale => {
                    let g = (norm_v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    [g, g, g]
                }
                PreviewRenderMode::LandOceanMask => {
                    if !is_mapped {
                        [14, 24, 42] // Padded ocean margin
                    } else if is_land {
                        [132, 198, 124]
                    } else {
                        [28, 66, 118]
                    }
                }
            };

            let off = i * 4;
            rgba[off] = rgb[0];
            rgba[off + 1] = rgb[1];
            rgba[off + 2] = rgb[2];
            rgba[off + 3] = 255;
        }

        (rgba, land_px as f32 / total_px as f32)
    }
}

/// Fast `O(W*H)` 2D equirectangular coastline distance + curve transition smoothing for live Creator previews.
fn smooth_preview_grid_land_ocean(
    w: usize,
    h: usize,
    params: &PlanetParams,
    opts: &MapImportOptions,
    land_mask: &[bool],
    elev: &mut [f32],
) {
    use std::collections::VecDeque;

    let total = w * h;
    let r_km = params.radius_km().max(250.0) as f32;
    let px_km = (std::f32::consts::PI * r_km) / (h.max(1) as f32);
    let max_km = opts.coast_smooth_km.max(1.0);
    let max_hops = ((max_km / px_km.max(0.5)).ceil() as u64).clamp(1, total as u64) as u32;
    let strength = opts.coast_smooth_strength.clamp(0.0, 1.0);
    let curve = opts.coast_smooth_curve;
    let shape = opts.coast_smooth_shape.clamp(0.25, 4.0);
    let do_land = matches!(
        opts.coast_smooth_target,
        CoastSmoothTarget::Both | CoastSmoothTarget::LandOnly
    );
    let do_ocean = matches!(
        opts.coast_smooth_target,
        CoastSmoothTarget::Both | CoastSmoothTarget::OceanOnly
    );

    let mut hops = vec![u32::MAX; total];
    let mut queue = VecDeque::with_capacity(total / 16);

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let is_l = land_mask[i];
            let xl = if x == 0 { w - 1 } else { x - 1 };
            let xr = if x + 1 == w { 0 } else { x + 1 };
            let coast = land_mask[row + xl] != is_l
                || land_mask[row + xr] != is_l
                || (y > 0 && land_mask[i - w] != is_l)
                || (y + 1 < h && land_mask[i + w] != is_l);
            if coast {
                hops[i] = 0;
                queue.push_back(i as u32);
            }
        }
    }

    while let Some(cu) = queue.pop_front() {
        let c = cu as usize;
        let nd = hops[c] + 1;
        if nd > max_hops {
            continue;
        }
        let y = c / w;
        let x = c % w;
        let xl = if x == 0 { w - 1 } else { x - 1 };
        let xr = if x + 1 == w { 0 } else { x + 1 };
        let nbs = [
            y * w + xl,
            y * w + xr,
            if y > 0 { c - w } else { c },
            if y + 1 < h { c + w } else { c },
        ];
        for nb in nbs {
            if hops[nb] == u32::MAX {
                hops[nb] = nd;
                queue.push_back(nb as u32);
            }
        }
    }

    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_bath = params.min_bathymetry_m as f32;

    for i in 0..total {
        if hops[i] == u32::MAX {
            continue;
        }
        let d_km = (hops[i] as f32 + 0.5) * px_km;
        if d_km >= max_km {
            continue;
        }
        let u = (d_km / max_km).clamp(0.0, 1.0);
        let ramp = curve.eval(u, shape);
        let rel = elev[i] - sea;
        if land_mask[i] && do_land {
            if rel > 0.0 {
                let feathered = sea + rel * (0.04 + 0.96 * ramp);
                elev[i] = (elev[i] * (1.0 - strength) + feathered * strength).clamp(sea + 2.0, max_el);
            }
        } else if !land_mask[i] && do_ocean && rel < 0.0 {
            let feathered = sea + rel * (0.02 + 0.98 * ramp);
            elev[i] = (elev[i] * (1.0 - strength) + feathered * strength).clamp(min_bath, sea - 4.0);
        }
    }

    let blur_passes = (strength * 2.5).round() as usize;
    if blur_passes > 0 {
        let mut buf = elev.to_vec();
        for _ in 0..blur_passes {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let i = row + x;
                    let is_l = land_mask[i];
                    if hops[i] == u32::MAX || !((is_l && do_land) || (!is_l && do_ocean)) {
                        buf[i] = elev[i];
                        continue;
                    }
                    let xl = if x == 0 { w - 1 } else { x - 1 };
                    let xr = if x + 1 == w { 0 } else { x + 1 };
                    let mut sum = elev[i] * 2.0;
                    let mut wt = 2.0_f32;
                    for nb in [
                        row + xl,
                        row + xr,
                        if y > 0 { i - w } else { i },
                        if y + 1 < h { i + w } else { i },
                    ] {
                        if land_mask[nb] == is_l {
                            sum += elev[nb];
                            wt += 1.0;
                        }
                    }
                    buf[i] = sum / wt;
                }
            }
            elev.copy_from_slice(&buf);
        }
    }
}

/// Imports a Heightmap or Two-Tone Landmask onto the geodesic mesh and segments landmasses.
pub fn import_map_to_terrain(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    opts: &MapImportOptions,
) -> Result<(PlanetTerrain, ImportReport), String> {
    let prefer_rgb = match opts.kind {
        MapImportKind::TwoToneLandmask {
            detect_ocean_blue: true,
            ..
        } => true,
        MapImportKind::Heightmap { grayscale_mode, .. } => {
            grayscale_mode != GrayscaleConversion::LuminanceRec709
        }
        _ => false,
    };
    let src = load_source_image(path, prefer_rgb)?;
    import_loaded_to_terrain(src, mesh, params, opts)
}

/// Imports an in-memory encoded image (`PNG`/`JPEG`) onto the geodesic mesh and segments landmasses.
pub fn import_map_bytes_to_terrain(
    bytes: &[u8],
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    opts: &MapImportOptions,
) -> Result<(PlanetTerrain, ImportReport), String> {
    let prefer_rgb = match opts.kind {
        MapImportKind::TwoToneLandmask {
            detect_ocean_blue: true,
            ..
        } => true,
        MapImportKind::Heightmap { grayscale_mode, .. } => {
            grayscale_mode != GrayscaleConversion::LuminanceRec709
        }
        _ => false,
    };
    let src = load_source_image_bytes(bytes, prefer_rgb)?;
    import_loaded_to_terrain(src, mesh, params, opts)
}

/// Builds the official real-Earth terrain from the bundled `EARTH_HEIGHTMAP_BYTES` asset.
pub fn import_earth_preset_terrain(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    opts: Option<&MapImportOptions>,
) -> Result<(PlanetTerrain, ImportReport), String> {
    let def_opts = earth_heightmap_import_options();
    import_map_bytes_to_terrain(EARTH_HEIGHTMAP_BYTES, mesh, params, opts.unwrap_or(&def_opts))
}

fn import_loaded_to_terrain(
    src: LoadedImage,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    opts: &MapImportOptions,
) -> Result<(PlanetTerrain, ImportReport), String> {
    let (src_w, src_h) = src.dims();
    if src_w < 2 || src_h < 2 {
        return Err("Source map must be at least 2x2 pixels".to_owned());
    }

    let sea_lvl = params.sea_level_m as f32;
    let wrap_x = opts.source_projection.wraps_horizontally()
        && matches!(opts.aspect_fit, AspectFitMode::Stretch | AspectFitMode::TileWrap);
    let adj = opts.adjustments;

    let mut terrain = PlanetTerrain::new_ocean(mesh, sea_lvl - 2800.0);

    match opts.kind {
        MapImportKind::Heightmap {
            min_elevation_m,
            max_elevation_m,
            invert,
            grayscale_mode,
        } => {
            terrain.two_tone_mode = false;
            let span = (max_elevation_m - min_elevation_m) as f64;
            let elevations: Vec<f32> = mesh
                .positions
                .par_iter()
                .map(|&pf| {
                    let (u, v) = uv_from_unit(pf.as_dvec3());
                    if let Some((su, sv)) = map_globe_uv_to_source(
                        u,
                        v,
                        src_w,
                        src_h,
                        opts.aspect_fit,
                        opts.source_projection,
                        opts.lat_span_deg,
                    ) {
                        let raw =
                            src.sample_luma(su, sv, wrap_x, grayscale_mode, adj.rgb_weights);
                        let mut sample = adj.apply_tone(raw);
                        if invert {
                            sample = 1.0 - sample;
                        }
                        (min_elevation_m as f64 + sample * span) as f32
                    } else {
                        min_elevation_m
                    }
                })
                .collect();
            terrain.elevation_m = elevations;
            terrain.classify_ocean_and_dry_depressions(
                mesh,
                sea_lvl,
                params.min_dry_land_m as f32,
            );
        }
        MapImportKind::TwoToneLandmask {
            threshold,
            invert_land,
            detect_ocean_blue,
        } => {
            terrain.two_tone_mode = true;
            let mask: Vec<bool> = mesh
                .positions
                .par_iter()
                .map(|&pf| {
                    let (u, v) = uv_from_unit(pf.as_dvec3());
                    let Some((su, sv)) = map_globe_uv_to_source(
                        u,
                        v,
                        src_w,
                        src_h,
                        opts.aspect_fit,
                        opts.source_projection,
                        opts.lat_span_deg,
                    ) else {
                        return false;
                    };
                    let mut is_land = if detect_ocean_blue {
                        let [r, g, b] = src.sample_rgb_nearest(su, sv);
                        let blue_dom = b - r.max(g);
                        let cyan_dom = (g + b) * 0.5 - r;
                        if blue_dom > 0.12 || cyan_dom > 0.22 {
                            false
                        } else {
                            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                            adj.apply_tone(luma) >= threshold as f64
                        }
                    } else {
                        let raw = src.sample_luma(
                            su,
                            sv,
                            wrap_x,
                            GrayscaleConversion::LuminanceRec709,
                            adj.rgb_weights,
                        );
                        adj.apply_tone(raw) >= threshold as f64
                    };
                    if invert_land {
                        is_land = !is_land;
                    }
                    is_land
                })
                .collect();
            terrain.land_mask = mask;
            terrain.apply_two_tone_flat_elevation(sea_lvl);
        }
    }

    if !terrain.two_tone_mode && opts.coast_smooth_km > 0.5 && opts.coast_smooth_strength > 1e-3 {
        smooth_heightmap_land_ocean_transition(mesh, params, &mut terrain, opts);
    }

    segment_landmasses(mesh, params, &mut terrain);
    let report = ImportReport {
        src_width: src_w,
        src_height: src_h,
        land_fraction: terrain.land_area_fraction(mesh),
        landmass_count: terrain.landmasses.len(),
        two_tone_mode: terrain.two_tone_mode,
    };
    Ok((terrain, report))
}

/// Smoothly feathers abrupt land-ocean elevation jumps within `opts.coast_smooth_km` of the coastline
/// toward `sea_level_m` using a user-controllable curve, exponent bias, strength, and side target
/// — without flipping a single land or ocean cell. Strictly `O(N)` BFS regardless of distance!
fn smooth_heightmap_land_ocean_transition(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    opts: &MapImportOptions,
) {
    use std::collections::VecDeque;

    let n = mesh.cell_count();
    let r_km = params.radius_km().max(250.0);
    let step_km = mesh.mean_spacing_km(r_km).max(1.0) as f32;
    let max_km = opts.coast_smooth_km.max(1.0);
    // Uncapped BFS (each cell visited at most once -> O(N) even across entire hemispheres!)
    let max_hops = ((max_km / step_km).ceil() as u64).clamp(1, n as u64) as u32;
    let strength = opts.coast_smooth_strength.clamp(0.0, 1.0);
    let curve = opts.coast_smooth_curve;
    let shape = opts.coast_smooth_shape.clamp(0.25, 4.0);
    let target = opts.coast_smooth_target;

    let mut hops = vec![u32::MAX; n];
    let mut queue = VecDeque::with_capacity(n / 16);
    for i in 0..n {
        let is_l = terrain.land_mask[i];
        if mesh
            .cell_neighbors(i)
            .iter()
            .any(|&nb| terrain.land_mask[nb as usize] != is_l)
        {
            hops[i] = 0;
            queue.push_back(i as u32);
        }
    }
    while let Some(cu) = queue.pop_front() {
        let c = cu as usize;
        let nd = hops[c] + 1;
        if nd > max_hops {
            continue;
        }
        for &nbu in mesh.cell_neighbors(c) {
            let nb = nbu as usize;
            if hops[nb] == u32::MAX {
                hops[nb] = nd;
                queue.push_back(nbu);
            }
        }
    }

    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let land_mask = &terrain.land_mask;
    let do_land = matches!(target, CoastSmoothTarget::Both | CoastSmoothTarget::LandOnly);
    let do_ocean = matches!(target, CoastSmoothTarget::Both | CoastSmoothTarget::OceanOnly);

    // 1. Feather elevation smoothly toward sea level via chosen curve + strength
    terrain
        .elevation_m
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, e)| {
            if hops[i] == u32::MAX {
                return;
            }
            let d_km = (hops[i] as f32 + 0.5) * step_km;
            if d_km >= max_km {
                return;
            }
            let u = (d_km / max_km).clamp(0.0, 1.0);
            let ramp = curve.eval(u, shape);
            let rel = *e - sea;
            if land_mask[i] && do_land {
                if rel > 0.0 {
                    let feathered = sea + rel * (0.04 + 0.96 * ramp);
                    *e = (*e * (1.0 - strength) + feathered * strength).clamp(sea + 2.0, max_el);
                }
            } else if !land_mask[i] && do_ocean && rel < 0.0 {
                let feathered = sea + rel * (0.02 + 0.98 * ramp);
                *e = (*e * (1.0 - strength) + feathered * strength).clamp(min_bath, sea - 4.0);
            }
        });

    // 2. Strength-scaled same-side Laplacian passes inside the coastal band to remove staircasing
    let blur_passes = (strength * 3.5).round() as usize;
    if blur_passes > 0 {
        let mut buf = terrain.elevation_m.clone();
        for _ in 0..blur_passes {
            buf.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let is_l = land_mask[i];
                let active = hops[i] != u32::MAX && ((is_l && do_land) || (!is_l && do_ocean));
                if !active {
                    *dst = terrain.elevation_m[i];
                    return;
                }
                let mut sum = terrain.elevation_m[i] * 2.0;
                let mut w = 2.0_f32;
                for &nbu in mesh.cell_neighbors(i) {
                    let nb = nbu as usize;
                    if land_mask[nb] == is_l {
                        sum += terrain.elevation_m[nb];
                        w += 1.0;
                    }
                }
                *dst = sum / w;
            });
            std::mem::swap(&mut terrain.elevation_m, &mut buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_pad_leaves_ocean_margins_for_square_image() {
        // Square 100x100 on 2:1 globe -> left 25% and right 25% are ocean margins
        assert!(map_uv_with_aspect(0.1, 0.5, 100, 100, AspectFitMode::OceanPad).is_none());
        assert!(map_uv_with_aspect(0.9, 0.5, 100, 100, AspectFitMode::OceanPad).is_none());
        let mid = map_uv_with_aspect(0.5, 0.5, 100, 100, AspectFitMode::OceanPad).unwrap();
        assert!((mid.0 - 0.5).abs() < 1e-9 && (mid.1 - 0.5).abs() < 1e-9);
    }

    #[test]
    fn source_projections_and_latitude_span_undistort_correctly() {
        // 1. Latitude span ±70° pads polar caps with None and maps ±70° to image top/bottom
        assert!(map_globe_uv_to_source(
            0.5,
            0.05, // 81°N
            200,
            100,
            AspectFitMode::Stretch,
            SourceProjection::Equirectangular,
            70.0
        )
        .is_none());
        let eq = map_globe_uv_to_source(
            0.5,
            0.5, // 0°N
            200,
            100,
            AspectFitMode::Stretch,
            SourceProjection::Equirectangular,
            70.0,
        )
        .unwrap();
        assert!((eq.0 - 0.5).abs() < 1e-9 && (eq.1 - 0.5).abs() < 1e-9);

        // 2. Mercator clips poles > 85.05° and pulls 45°N closer to equator than 75% height
        assert!(map_globe_uv_to_source(
            0.5,
            0.01, // 88.2°N
            200,
            200,
            AspectFitMode::Stretch,
            SourceProjection::Mercator,
            90.0
        )
        .is_none());
        let merc_45n = map_globe_uv_to_source(
            0.5,
            0.25, // 45°N
            200,
            200,
            AspectFitMode::Stretch,
            SourceProjection::Mercator,
            90.0,
        )
        .unwrap();
        // In Web Mercator, 45°N is at y/y_max = ln(tan(3π/8))/π ≈ 0.2806 -> sv ≈ 0.3597 (closer to 0.5 than 0.25)
        assert!(merc_45n.1 > 0.34 && merc_45n.1 < 0.38, "got sv={}", merc_45n.1);

        // 3. Mollweide, Sinusoidal, Robinson, Winkel Tripel narrow horizontally at high latitudes
        for proj in [
            SourceProjection::Mollweide,
            SourceProjection::Sinusoidal,
            SourceProjection::Robinson,
            SourceProjection::WinkelTripel,
        ] {
            let (su_hi, sv_hi) = map_globe_uv_to_source(
                1.0, // +180°E
                0.15, // 63°N
                200,
                100,
                AspectFitMode::Stretch,
                proj,
                90.0,
            )
            .unwrap();
            assert!(
                su_hi < 0.92 && su_hi > 0.5,
                "{proj:?} should pull +180°E inward at 63°N, got su={su_hi}"
            );
            assert!(
                sv_hi > 0.0 && sv_hi < 0.45,
                "{proj:?} should map 63°N to northern hemisphere, got sv={sv_hi}"
            );
        }

        // 4. Equal-Area Cylindrical compresses high latitudes vertically (60°N -> sin(60°)=0.866 -> sv=0.067)
        let (_, sv_ea) = map_globe_uv_to_source(
            0.5,
            1.0 / 6.0, // 60°N
            200,
            100,
            AspectFitMode::Stretch,
            SourceProjection::EqualAreaCylindrical,
            90.0,
        )
        .unwrap();
        assert!((sv_ea - (0.5 - 0.5 * (60.0_f64.to_radians().sin()))).abs() < 1e-6);
    }

    #[test]
    fn inspect_detects_grayscale_vs_colored_images() {
        let tmp = std::env::temp_dir();
        let gray_p = tmp.join("terranova_test_gray.png");
        let col_p = tmp.join("terranova_test_color.png");

        let gray = image::RgbImage::from_fn(16, 8, |x, _| {
            let v = (x * 16) as u8;
            image::Rgb([v, v, v])
        });
        gray.save(&gray_p).unwrap();

        let col = image::RgbImage::from_fn(16, 8, |x, _| {
            if x < 8 {
                image::Rgb([20, 90, 210])
            } else {
                image::Rgb([60, 175, 70])
            }
        });
        col.save(&col_p).unwrap();

        let gi = inspect_image_info(&gray_p).unwrap();
        assert!(gi.is_grayscale, "expected grayscale image");
        let ci = inspect_image_info(&col_p).unwrap();
        assert!(!ci.is_grayscale, "expected colored image detection");
        assert!(ci.colored_fraction > 0.9);

        let _ = std::fs::remove_file(gray_p);
        let _ = std::fs::remove_file(col_p);
    }

    #[test]
    fn official_earth_preset_matches_real_earth_astronomy_terrain_and_climate() {
        use terranova_climate::{
            ClimateForcingConfig, ClimateSimConfig, StationClimograph, simulate_annual_climate,
        };
        use terranova_core::{
            OrbitalSystem, StarSystem, StarSystemPreset, WeatherStation, unit_from_lat_lon,
        };

        let params = PlanetParams::earth_official();
        let sys = StarSystem::from_preset(StarSystemPreset::SolarSystem);
        let orbit = sys.build_orbital_system_for_body(sys.active_body_id);
        let orbit_direct = OrbitalSystem::earth_sun_moon();

        // 1. Verify exact NASA Earth-Sun-Moon astronomical parameters
        assert!((params.effective_gravity_ms2() - 9.80665).abs() < 1e-4);
        assert!((params.effective_pressure_bar() - 1.01325).abs() < 1e-5);
        assert!((params.mass_earth() - 1.0).abs() < 0.005);
        assert!((orbit.lights[0].solar_constant_w_m2() - 1361.0).abs() < 0.5);
        assert!((orbit_direct.lights[0].solar_constant_w_m2() - 1361.0).abs() < 0.5);

        // Verify Jan 3 Perihelion (+3.4% flux at yf ≈ 0.786) vs Jul 4 Aphelion (-3.3% flux at yf ≈ 0.286)
        let flux_jan = orbit.star_illuminations(&params, 0.786, 0.5)[0].flux_w_m2;
        let flux_jul = orbit.star_illuminations(&params, 0.286, 0.5)[0].flux_w_m2;
        assert!(
            flux_jan > 1400.0 && flux_jul < 1325.0,
            "Expected Jan perihelion ({flux_jan:.1}) > Jul aphelion ({flux_jul:.1})"
        );

        // Verify Moon exact distance, sidereal period & ~1.022 km/s orbital speed
        let moon = orbit
            .occluders
            .iter()
            .find_map(|o| match o {
                terranova_core::Occluder::Companion(c) => Some(c),
                _ => None,
            })
            .expect("Earth preset must include Moon");
        assert!(moon.enabled);
        assert!((moon.orbital_distance_km - 384_400.0).abs() < 5.0);
        assert!((moon.orbital_period_days - 27.32166).abs() < 0.01);
        let moon_speed_km_s =
            (std::f64::consts::TAU * moon.orbital_distance_km) / (moon.orbital_period_days * 86_400.0);
        assert!((moon_speed_km_s - 1.022).abs() < 0.01);

        // 2. Verify real Earth heightmap calibration at Geodesic L6 (40,962 cells)
        let mesh = GeodesicMesh::build(6);
        let (terrain, rep) = import_earth_preset_terrain(&mesh, &params, None)
            .expect("import bundled official Earth heightmap");
        assert!(
            (0.26..=0.33).contains(&rep.land_fraction),
            "Expected Earth land fraction near 29.2%, got {:.2}%",
            rep.land_fraction * 100.0
        );

        let elev_at = |lat_deg: f64, lon_deg: f64| -> f32 {
            let c = mesh.locate_cell(unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians()));
            terrain.elevation_m[c]
        };

        eprintln!("=== OFFICIAL EARTH PRESET BENCHMARK (L6 Terrain, L4->L6 5-Layer GCM) ===");
        eprintln!(
            "Astronomy: D={:.0}km g={:.4}m/s² P={:.2}hPa Mass={:.4}M⊕ | Sun={:.1}W/m² (Jan={:.1} Jul={:.1}) | Moon={:.0}km P={:.2}d v={:.3}km/s inc={:.2}°",
            params.diameter_km,
            params.effective_gravity_ms2(),
            params.effective_pressure_bar() * 1000.0,
            params.mass_earth(),
            orbit.lights[0].solar_constant_w_m2(),
            flux_jan,
            flux_jul,
            moon.orbital_distance_km,
            moon.orbital_period_days,
            moon_speed_km_s,
            moon.inclination_deg,
        );
        eprintln!(
            "Terrain (L6): Land={:.2}% (Real: 29.2%) | Tibet={:+.0}m Andes={:+.0}m Greenland={:+.0}m Antarctica={:+.0}m London={:+.0}m Pacific={:+.0}m",
            rep.land_fraction * 100.0,
            elev_at(28.0, 87.0),
            elev_at(-16.0, -70.0),
            elev_at(72.0, -40.0),
            elev_at(-80.0, 60.0),
            elev_at(51.5, 0.0),
            elev_at(0.0, -140.0),
        );

        // 3. Simulate Real Earth Annual Climate using exact Official Earth Benchmark defaults!
        let cfg = ClimateSimConfig::official_earth_benchmark(6);
        let t0 = std::time::Instant::now();
        let clim = simulate_annual_climate(
            &mesh,
            &terrain,
            &params,
            &orbit,
            &ClimateForcingConfig::default(),
            &cfg,
        );
        let elapsed = t0.elapsed().as_secs_f32();
        eprintln!(
            "Global Climate ({:.1}s): MeanAir={:+.1}°C (Real ~14.5°C) | MeanSST={:+.1}°C (Real ~17°C) | Precip={:.0}mm/yr (Real ~990) | PeakWind={:.1}m/s | PeakOcean={:.2}m/s",
            elapsed,
            clim.global_mean_temp_c,
            clim.global_mean_sst_c,
            clim.global_mean_precip_mm_yr,
            clim.max_wind_ms,
            clim.max_ocean_ms,
        );

        // 4. Milestone 5: Hydrology (Rivers, Lakes, Rainfall Basins)
        let t_h = std::time::Instant::now();
        let hydro = terranova_climate::solve_hydrology(
            &mesh,
            &params,
            &terrain,
            &clim,
            &terranova_climate::HydrologyConfig::default(),
        );
        eprintln!(
            "\n--- HYDROLOGY ({:.2}s) ---",
            t_h.elapsed().as_secs_f32()
        );
        eprintln!(
            "Basins: {} exorheic (ocean), {} endorheic (closed) | Lakes: {} fresh, {} saline, {} playa | Max River={:.0} m³/s (Strahler {})",
            hydro.ocean_basin_count,
            hydro.endorheic_basin_count,
            hydro.freshwater_lake_count,
            hydro.saline_lake_count,
            hydro.playa_count,
            hydro.max_discharge_m3s,
            hydro.max_strahler,
        );
        eprintln!("Top 8 Lakes:");
        for lk in hydro.lakes.iter().take(8) {
            let (lat, lon) = terranova_core::lat_lon_from_unit(lk.center_unit);
            eprintln!(
                "  Lake #{:<3} ({:+5.1}°, {:+6.1}°) | {:<27} | Area {:9.0} km² | Depth {:5.0}m | In {:7.0} / Evap {:7.0} / Out {:7.0} m³/s",
                lk.id,
                lat.to_degrees(),
                lon.to_degrees(),
                lk.kind.label(),
                lk.surface_area_km2,
                lk.max_depth_m,
                lk.inflow_m3s,
                lk.evap_m3s,
                lk.outflow_m3s,
            );
        }
        eprintln!("Top 8 Watersheds / River Basins:");
        for b in hydro.basins.iter().take(8) {
            let (lat, lon) = terranova_core::lat_lon_from_unit(mesh.pos_dvec3(b.outlet_cell));
            eprintln!(
                "  Basin #{:<4} outlet ({:+5.1}°, {:+6.1}°) | {:<9} | Area {:10.0} km² | Q={:9.0} m³/s",
                b.id,
                lat.to_degrees(),
                lon.to_degrees(),
                if b.is_endorheic { "Endorheic" } else { "Oceanic" },
                b.area_km2,
                b.total_discharge_m3s,
            );
        }

        // 5. Milestone 5: Full SIA Cryosphere (Glaciers, Ice Sheets & Sea Ice)
        let t_c = std::time::Instant::now();
        let cryo = terranova_climate::solve_cryosphere(
            &mesh,
            &params,
            &terrain,
            &clim,
            &terranova_climate::CryosphereConfig::default(),
        );
        eprintln!(
            "\n--- SIA CRYOSPHERE ({:.2}s) ---",
            t_c.elapsed().as_secs_f32()
        );
        eprintln!(
            "Land Ice Vol={:.2}M km³ (Real ~29.7M km³) | Peak Thick={:.0}m (Real ~4000m) | Glaciated Land={:.1}% (Real ~10%) | Perennial Sea Ice={:.1}% (Real ~3-4%) | Eustatic Sea Δ={:+.1}m (Real ~-66m)",
            cryo.total_land_ice_volume_km3 / 1e6,
            cryo.max_ice_thickness_m,
            cryo.glaciated_land_fraction * 100.0,
            cryo.perennial_sea_ice_fraction * 100.0,
            cryo.sea_level_drawdown_m,
        );
        for (name, lat, lon) in [
            ("East Antarctica", -80.0_f64, 60.0_f64),
            ("Greenland Dome", 72.0, -40.0),
            ("Himalayas / Tibet", 30.0, 86.0),
            ("European Alps", 46.5, 8.0),
            ("Central Andes", -16.0, -70.0),
            ("Arctic Ocean Pole", 85.0, 0.0),
        ] {
            let c = mesh.locate_cell(unit_from_lat_lon(lat.to_radians(), lon.to_radians()));
            eprintln!(
                "  Cryo {:<18}: {:<22} | IceH={:6.0}m | SMB={:+5.2}m/y | SeaIce Win/Sum={:.2}/{:.2}m",
                name,
                cryo.cryo_class[c].label(),
                cryo.ice_thickness_m[c],
                cryo.smb_m_yr[c],
                cryo.sea_ice_winter_m[c],
                cryo.sea_ice_summer_m[c],
            );
        }

        // 6. Milestone 5: Planetary Biomes (~18 Physical Biomes)
        let bmap = terranova_climate::classify_biomes(
            &mesh,
            &params,
            &terrain,
            &clim,
            Some(&hydro),
            Some(&cryo),
            &[],
        );
        eprintln!("\n--- PLANETARY BIOMES (Area-Weighted Coverage) ---");
        for (_, name, _, pct) in &bmap.coverage_summary {
            eprintln!("  {:<28}: {:5.2}%", name, pct);
        }

        // 7. Station-by-station full Climate + Biome + Hydrology + Cryosphere readout
        eprintln!("\n--- REAL EARTH VERIFICATION LOCATIONS ---");
        let mut check_pts: Vec<(String, glam::DVec3)> = WeatherStation::earth_reference_stations()
            .into_iter()
            .map(|s| (s.name, s.pos_unit))
            .collect();
        for (nm, lat, lon) in [
            ("Congo Basin (0N, 22E)", 0.0_f64, 22.0_f64),
            ("Central Siberia (62N, 105E)", 62.0, 105.0),
            ("Tibet Plateau (32N, 88E)", 32.0, 88.0),
            ("Atacama (-23S, -69W)", -23.0, -69.0),
            ("Australian Outback (-25S, 134E)", -25.0, 134.0),
            ("Mediterranean / Rome (42N, 12E)", 42.0, 12.0),
            ("US Midwest / Kansas (39N, -98W)", 39.0, -98.0),
            ("Mumbai Monsoon (19N, 73E)", 19.0, 73.0),
        ] {
            check_pts.push((nm.to_owned(), unit_from_lat_lon(lat.to_radians(), lon.to_radians())));
        }
        for (name, pos_u) in check_pts {
            let c = mesh.locate_cell(pos_u);
            let cg = StationClimograph::extract(pos_u, &params, &clim);
            let s_jan = clim.sample_unit(pos_u, 0.81);
            let s_jul = clim.sample_unit(pos_u, 0.31);
            let (_, bname) = terranova_climate::biome_color_and_name(bmap.biome_id[c], &[]);
            eprintln!(
                "  {:<31} | {:<24} | Kop {:<3} | T {:+5.1}°C ({:+5.1}/{:+5.1}) | P {:4.0}mm | AI {:4.2} | Q {:6.0}m³/s (O{}) | Ice {:4.0}m",
                name,
                bname,
                cg.koppen_code,
                cg.mean_temp_c,
                s_jan.air_temp_c,
                s_jul.air_temp_c,
                cg.annual_precip_mm,
                bmap.aridity_index[c],
                hydro.discharge_m3s[c],
                hydro.strahler_order[c],
                cryo.ice_thickness_m[c],
            );
        }

        // Real Earth ocean current & wind belt spot checks
        let sample_oc = |name: &str, lat: f64, lon: f64| {
            let pt = unit_from_lat_lon(lat.to_radians(), lon.to_radians());
            let s = clim.sample_unit(pt, 0.31);
            eprintln!(
                "  Ocean {:<22}: u={:+.2} v={:+.2} m/s (spd {:.2}) | SST={:+.1}°C",
                name,
                s.ocean_vel[0],
                s.ocean_vel[1],
                s.ocean_speed(),
                s.sea_temp_c,
            );
        };
        sample_oc("Gulf Stream (35N,-72W)", 35.0, -72.0);
        sample_oc("Kuroshio (32N,138E)", 32.0, 138.0);
        sample_oc("ACC (-56S,20E)", -56.0, 20.0);
        sample_oc("Humboldt (-15S,-78W)", -15.0, -78.0);
        sample_oc("Eq Pacific (0N,-140W)", 0.0, -140.0);

        let zonal_wind = |lat_deg: f64| -> (f32, f32) {
            let (mut u1, mut u2) = (0.0_f32, 0.0_f32);
            for k in 0..24 {
                let lon = (k as f64 / 24.0) * std::f64::consts::TAU;
                let s = clim.sample_unit(unit_from_lat_lon(lat_deg.to_radians(), lon), 0.0);
                u1 += s.wind_lower[0];
                u2 += s.wind_upper[0];
            }
            (u1 / 24.0, u2 / 24.0)
        };
        let (tr_n, _) = zonal_wind(15.0);
        let (tr_s, _) = zonal_wind(-15.0);
        let (w_n, j_n) = zonal_wind(46.0);
        let (w_s, j_s) = zonal_wind(-50.0);
        let (_, sj_n) = zonal_wind(32.0);
        let (_, sj_s) = zonal_wind(-32.0);
        eprintln!(
            "  Wind Belts (Eqx): NH_Trades={:+.2} SH_Trades={:+.2} | NH_West={:+.2} SH_West={:+.2} | UpperJets 32N={:+.1} 46N={:+.1} 32S={:+.1} 50S={:+.1} m/s",
            tr_n, tr_s, w_n, w_s, sj_n, j_n, sj_s, j_s
        );

        assert!(
            clim.global_mean_temp_c > 9.0 && clim.global_mean_temp_c < 21.0,
            "Expected Earth global mean air temp ~14.5°C, got {:.1}°C",
            clim.global_mean_temp_c
        );
        assert!(
            clim.global_mean_precip_mm_yr > 600.0 && clim.global_mean_precip_mm_yr < 1700.0,
            "Expected Earth precip ~990 mm/yr, got {:.0}",
            clim.global_mean_precip_mm_yr
        );
    }
}
