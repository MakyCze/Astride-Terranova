//! Custom Astride Weather Exchange Formats (`.awx` Equirectangular & `.awxm` Geodesic Mesh)
//! and standalone UI-independent `AwxWeatherRuntime` with Live Weather & N-Day Forecast synthesis.
//!
//! ## Binary Container Layout (`AWX1` / `AWXM`)
//! 1. `magic: [u8; 4]` — `b"AWX1"` (Equirectangular) or `b"AWXM"` (Geodesic Icosahedral Mesh)
//! 2. `version: u16` (LE) — `1`
//! 3. `flags: u16` (LE) — bit 0: gzip-compressed payloads, bit 1: static maps present,
//!    bit 2: optional Geology & Minerals block present, bit 3: optional Food & Habitability block present
//! 4. `manifest_len: u32` (LE) + UTF-8 JSON `AwxManifest`
//! 5. `static_len: u32` (LE) + gzip-compressed IEEE-754 `f16` static block (`5 * N` little-endian `u16`)
//! 6. `frames_len: u32` (LE) + gzip-compressed IEEE-754 `f16` keyframe cube (`K * 17 * N` little-endian `u16`)
//! 7. *(Optional, if `flags & 0x0004 != 0`)* `geo_len: u32` (LE) + gzip-compressed `f16` Geology block (`23 * N` little-endian `u16`)
//! 8. *(Optional, if `flags & 0x0008 != 0`)* `food_len: u32` (LE) + gzip-compressed `f16` Food & Habitability block (`8 * N` little-endian `u16`)

use std::f64::consts::PI;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_climate::{
    AnnualClimate, BiomeMap, ClimateForcingConfig, ClimateKeyframe, CryosphereState,
    CustomBiomeDef, FarmingTech, FoodState, GeologyState, HydrologyState, LifestyleKind,
    ResourceKind, RockClass, SoilKind, StapleKind, TechAge, evaluate_temp_source_c,
};
use terranova_core::{
    GeodesicMesh, OrbitalSystem, PlanetParams, PlanetTerrain, unit_from_lat_lon, unit_from_uv,
};

use crate::storms::{
    AwxStormSnapshot, StormEnvSample, StormPlanetEnv, StormSimCache, evaluate_storms_at_point,
    tangent_basis,
};

pub const AWX_MAGIC_EQUIRECT: [u8; 4] = *b"AWX1";
pub const AWX_MAGIC_MESH: [u8; 4] = *b"AWXM";
pub const AWX_FORMAT_VERSION: u16 = 1;

pub const AWX_FLAG_GZIP: u16 = 1 << 0;
pub const AWX_FLAG_STATIC: u16 = 1 << 1;
pub const AWX_FLAG_GEOLOGY: u16 = 1 << 2;
pub const AWX_FLAG_FOOD: u16 = 1 << 3;

const STATIC_CHANNEL_COUNT: usize = 5;
const FRAME_CHANNEL_COUNT: usize = 17;
const GEOLOGY_CORE_CHANNELS: usize = 8;
const GEOLOGY_CHANNEL_COUNT: usize = GEOLOGY_CORE_CHANNELS + ResourceKind::COUNT; // 8 + 15 = 23
const FOOD_CHANNEL_COUNT: usize = 8;

/// Spatial grid representation stored inside an `.awx` / `.awxm` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum AwxGridSpec {
    /// Universal 2:1 Equirectangular grid (`.awx`) — ideal for game engines, web apps & scripts.
    Equirectangular { width: u32, height: u32 },
    /// Native Geodesic Icosahedral Voronoi mesh (`.awxm`) — zero polar distortion or resampling loss.
    GeodesicMesh { level: u8, cell_count: u32 },
}

impl AwxGridSpec {
    #[inline]
    pub fn sample_count(self) -> usize {
        match self {
            Self::Equirectangular { width, height } => (width as usize) * (height as usize),
            Self::GeodesicMesh { cell_count, .. } => cell_count as usize,
        }
    }
}

/// Equirectangular resolution presets for `.awx` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AwxEquirectResolution {
    Res128,
    #[default]
    Res256,
    Res512,
    Res1024,
}

impl AwxEquirectResolution {
    pub const ALL: [Self; 4] = [Self::Res128, Self::Res256, Self::Res512, Self::Res1024];

    pub fn dims(self) -> (u32, u32) {
        match self {
            Self::Res128 => (128, 64),
            Self::Res256 => (256, 128),
            Self::Res512 => (512, 256),
            Self::Res1024 => (1024, 512),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Res128 => "128 × 64 (Compact / Embedded)",
            Self::Res256 => "256 × 128 (Standard Game Engine)",
            Self::Res512 => "512 × 256 (High Detail)",
            Self::Res1024 => "1024 × 512 (Ultra Detail)",
        }
    }
}

fn default_storm_activity() -> f32 {
    1.0
}

/// Stochastic synoptic & diurnal weather behavior parameters embedded in the `.awx` manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AwxMarkovParams {
    /// Typical synoptic front / storm regime persistence in planetary days (Earth ≈ 3.2 days).
    pub synoptic_persistence_days: f32,
    /// Diurnal clear-sky land temperature swing amplitude scale (°C, Earth ≈ 9.5°C).
    pub diurnal_land_swing_c: f32,
    /// Diurnal ocean surface air temperature swing amplitude (°C, Earth ≈ 1.4°C).
    pub diurnal_ocean_swing_c: f32,
    /// Typical storm sea-level pressure anomaly (hPa, Earth ≈ 14 hPa).
    pub storm_pressure_drop_hpa: f32,
    /// Gust / front wind variability multiplier (`0.15..0.85`).
    pub wind_gust_variability: f32,
    /// Rainfall intermittency factor (converts smooth daily mean into realistic dry/wet spells).
    pub precip_intermittency: f32,
    /// Dynamic Lagrangian cyclone & merging storm system activity (`0.0` = off, `1.0` = Earth-like, `2.0` = superstorms).
    #[serde(default = "default_storm_activity")]
    pub storm_activity: f32,
}

impl Default for AwxMarkovParams {
    fn default() -> Self {
        Self {
            synoptic_persistence_days: 3.2,
            diurnal_land_swing_c: 9.5,
            diurnal_ocean_swing_c: 1.4,
            storm_pressure_drop_hpa: 14.0,
            wind_gust_variability: 0.35,
            precip_intermittency: 1.45,
            storm_activity: 1.0,
        }
    }
}

/// Self-describing UTF-8 JSON header embedded at the start of every `.awx` and `.awxm` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AwxManifest {
    pub format: String,
    pub version: u16,
    pub generator: String,
    pub planet_name: String,
    pub diameter_km: f64,
    pub gravity_ms2: f64,
    pub surface_pressure_bar: f64,
    pub day_length_hours: f64,
    pub year_length_earth_days: f64,
    pub axial_tilt_deg: f64,
    pub eccentricity: f64,
    pub retrograde: bool,
    pub tidally_locked: bool,
    pub liquid_name: String,
    pub freezing_point_c: f32,
    pub sea_level_m: f32,
    pub has_rings: bool,
    pub ring_inner_alt_km: f64,
    pub ring_outer_alt_km: f64,
    pub ring_inclination_deg: f64,
    pub grid: AwxGridSpec,
    pub is_periodic_full_year: bool,
    pub sim_start_day: f64,
    pub sim_end_day: f64,
    pub keyframe_year_fracs: Vec<f64>,
    pub keyframe_sim_days: Vec<f64>,
    pub keyframe_day_fracs: Vec<f64>,
    pub static_channels: Vec<String>,
    pub keyframe_channels: Vec<String>,
    pub markov_params: AwxMarkovParams,
    pub forcing_recipes: ClimateForcingConfig,
    pub custom_biomes: Vec<CustomBiomeDef>,
    pub global_mean_temp_c: f32,
    pub global_mean_sst_c: f32,
    pub global_mean_precip_mm_yr: f32,
    /// Optional Geology & Minerals extension metadata (present when `flags & AWX_FLAG_GEOLOGY != 0`).
    #[serde(default)]
    pub has_geology: bool,
    #[serde(default)]
    pub geology_channels: Vec<String>,
    #[serde(default)]
    pub rock_class_names: Vec<String>,
    #[serde(default)]
    pub resource_names: Vec<String>,
    #[serde(default)]
    pub mineral_districts: Vec<AwxMineralDistrict>,
    /// Optional Soils, Food & Habitability extension metadata (present when `flags & AWX_FLAG_FOOD != 0`).
    #[serde(default)]
    pub has_food: bool,
    #[serde(default)]
    pub food_channels: Vec<String>,
    #[serde(default)]
    pub soil_kind_names: Vec<String>,
    #[serde(default)]
    pub staple_kind_names: Vec<String>,
    #[serde(default)]
    pub lifestyle_kind_names: Vec<String>,
    #[serde(default)]
    pub food_farming_tech: Option<FarmingTech>,
    #[serde(default)]
    pub food_is_water_world: bool,
    #[serde(default)]
    pub food_unavailable_reason: Option<String>,
    #[serde(default)]
    pub food_total_people: f64,
}

/// Compact named mineral district entry stored inside the `.awx` / `.awxm` JSON manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AwxMineralDistrict {
    pub name: String,
    pub resource_id: u8,
    pub resource_name: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub peak_richness: f32,
    pub rock_host: String,
    pub origin_story: String,
}

/// Continuous + categorical surface geology & mineral sample returned by `AwxWeatherRuntime::sample_geology`.
#[derive(Debug, Clone, Copy)]
pub struct AwxGeologySample {
    pub rock_class_id: u8,
    pub rock_class: RockClass,
    pub effective_hardness: f32,
    pub solubility: f32,
    pub bronze_potential: f32,
    pub iron_potential: f32,
    pub fuel_potential: f32,
    pub dominant_resource: Option<ResourceKind>,
    pub dominant_resource_richness: f32,
    /// Individual deposit richness (`0.0..=1.0`) for all 15 commodities in `ResourceKind::ALL` order.
    pub resource_richness: [f32; ResourceKind::COUNT],
}

impl AwxGeologySample {
    #[inline]
    pub fn resource(&self, kind: ResourceKind) -> f32 {
        self.resource_richness[kind as usize]
    }
}

/// Continuous + categorical soil, farmland, staple & population sample returned by `AwxWeatherRuntime::sample_food`.
#[derive(Debug, Clone, Copy)]
pub struct AwxFoodSample {
    pub soil_kind_id: u8,
    pub soil_kind: SoilKind,
    pub soil_fertility: f32,
    pub farmland_suitability: f32,
    pub growing_months: f32,
    pub harvests_per_year: f32,
    pub dominant_staple_id: u8,
    pub dominant_staple: StapleKind,
    pub lifestyle_id: u8,
    pub lifestyle: LifestyleKind,
    pub people_per_km2: f32,
}

fn default_true() -> bool {
    true
}

/// Export options for `.awx` / `.awxm` archives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AwxExportOptions {
    /// Equirectangular grid resolution (used by `.awx`; ignored by `.awxm` which uses native mesh level).
    pub equirect_res: AwxEquirectResolution,
    /// Optional frame stride (1 = every frame, 2 = every 2nd frame) for compact exports of huge sub-daily runs.
    pub frame_stride: usize,
    /// Maximum frames cap when exporting massive 15-minute runs (`0` = export all frames).
    pub max_frames: usize,
    /// Stochastic weather behavior synthesis parameters stored in the manifest.
    pub markov_params: AwxMarkovParams,
    /// Include optional Surface Geology & all 15 Mineral Resource layers + named districts (when available).
    #[serde(default = "default_true")]
    pub include_geology: bool,
    /// Include optional Soils, Farmland, Staples, Lifestyles & Population Capacity layers (when available).
    #[serde(default = "default_true")]
    pub include_food: bool,
}

impl Default for AwxExportOptions {
    fn default() -> Self {
        Self {
            equirect_res: AwxEquirectResolution::Res256,
            frame_stride: 1,
            max_frames: 0,
            markov_params: AwxMarkovParams::default(),
            include_geology: true,
            include_food: true,
        }
    }
}

/// Continuous interpolated baseline climate sample returned by `AwxWeatherRuntime::sample_climate`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AwxClimateSample {
    pub elevation_m: f32,
    pub is_land: bool,
    pub biome_id: u16,
    pub river_discharge_m3s: f32,
    pub glacier_ice_m: f32,
    pub air_temp_c: f32,
    pub sea_temp_c: f32,
    pub pressure_hpa: f32,
    pub wind_lower: [f32; 2],
    pub wind_upper: [f32; 2],
    pub ocean_vel: [f32; 2],
    pub precip_mm_day: f32,
    pub snow_frac: f32,
    pub humidity: f32,
    pub cloud_low: f32,
    pub cloud_mid: f32,
    pub cloud_high: f32,
    pub sea_ice_m: f32,
    pub snow_depth_m: f32,
}

impl AwxClimateSample {
    #[inline]
    pub fn total_cloud(&self) -> f32 {
        (1.0 - (1.0 - self.cloud_low.clamp(0.0, 1.0))
            * (1.0 - self.cloud_mid.clamp(0.0, 1.0))
            * (1.0 - self.cloud_high.clamp(0.0, 1.0)))
        .clamp(0.0, 1.0)
    }

    #[inline]
    pub fn wind_speed_ms(&self) -> f32 {
        self.wind_lower[0].hypot(self.wind_lower[1])
    }

    #[inline]
    pub fn wind_dir_deg(&self) -> f32 {
        (self.wind_lower[0].atan2(self.wind_lower[1]).to_degrees()).rem_euclid(360.0)
    }
}

/// Instantaneous Markov-synthesized weather condition at `(lat, lon, sim_day, local_hour)`.
#[derive(Debug, Clone)]
pub struct AwxLiveWeather {
    pub sim_day: f64,
    pub local_hour: f64,
    pub temp_c: f32,
    pub feels_like_c: f32,
    pub sea_temp_c: f32,
    pub pressure_hpa: f32,
    pub wind_speed_ms: f32,
    pub wind_gust_ms: f32,
    pub wind_dir_deg: f32,
    pub humidity_pct: f32,
    pub cloud_cover_pct: f32,
    pub precip_mm_hr: f32,
    pub snow_frac: f32,
    pub visibility_km: f32,
    pub condition: String,
    pub icon: &'static str,
    /// Active tracked hurricane, frontal cyclone, or merged superstorm affecting this location (if any).
    pub active_storm: Option<String>,
    pub baseline: AwxClimateSample,
}

/// Zero-allocation, `Copy` live weather sample for 60 FPS global 2D/3D Live Weather map rendering.
#[derive(Debug, Clone, Copy, Default)]
pub struct AwxLiveSampleFast {
    pub temp_c: f32,
    pub pressure_hpa: f32,
    pub wind_u: f32,
    pub wind_v: f32,
    pub wind_speed_ms: f32,
    pub wind_gust_ms: f32,
    pub cloud: f32,
    pub precip_mm_hr: f32,
    pub snow_frac: f32,
    pub humidity: f32,
    pub is_land: bool,
    pub sea_ice_m: f32,
    pub snow_depth_m: f32,
}

/// One day in a multi-day forecast generated by `AwxWeatherRuntime::sample_forecast`.
#[derive(Debug, Clone)]
pub struct AwxDailyForecast {
    pub day_offset: u32,
    pub sim_day: f64,
    pub high_temp_c: f32,
    pub low_temp_c: f32,
    pub precip_prob_pct: u8,
    pub expected_precip_mm: f32,
    pub snow_frac: f32,
    pub wind_max_ms: f32,
    pub wind_dir_deg: f32,
    pub pressure_hpa: f32,
    pub cloud_pct: u8,
    pub condition: String,
    pub icon: &'static str,
}

// ===========================================================================
// Exact Zero-Dependency IEEE-754 Binary16 (f16) Conversion
// ===========================================================================

/// Converts `f32` to IEEE-754 `binary16` (`u16`) with round-to-nearest-even & safe clamping.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    if !val.is_finite() {
        return if val.is_nan() {
            0x7e00
        } else if val.is_sign_negative() {
            0xfbff // clamp -inf to -65504
        } else {
            0x7bff // clamp +inf to +65504
        };
    }
    let clamped = val.clamp(-65_504.0, 65_504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let half = sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16);
    half.saturating_add(round_bit as u16)
}

/// Converts IEEE-754 `binary16` (`u16`) back to `f32`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half-float
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let new_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | new_exp | (mant << 13))
}

fn encode_f16_vec(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

fn decode_f16_vec(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() % 2 != 0 {
        return Err("Corrupt AWX f16 payload (odd byte count)".to_owned());
    }
    let count = bytes.len() / 2;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f16_bits_to_f32(bits));
    }
    Ok(out)
}

fn gzip_compress(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
    enc.write_all(raw)
        .map_err(|e| format!("AWX gzip compress write error: {e}"))?;
    enc.finish()
        .map_err(|e| format!("AWX gzip compress finish error: {e}"))
}

fn gzip_decompress(comp: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = GzDecoder::new(comp);
    let mut out = Vec::new();
    dec.read_to_end(&mut out)
        .map_err(|e| format!("AWX gzip decompress error: {e}"))?;
    Ok(out)
}

fn select_frame_indices(total: usize, opts: &AwxExportOptions) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let stride = opts.frame_stride.max(1);
    let mut idxs: Vec<usize> = (0..total).step_by(stride).collect();
    if opts.max_frames > 0 && idxs.len() > opts.max_frames {
        let cap = opts.max_frames.max(2);
        let orig = idxs;
        idxs = (0..cap)
            .map(|k| orig[(k * (orig.len() - 1)) / (cap - 1)])
            .collect();
    }
    idxs
}

#[allow(clippy::too_many_arguments)]
fn build_manifest(
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    climate: &AnnualClimate,
    forcing_cfg: &ClimateForcingConfig,
    geology: Option<&GeologyState>,
    food: Option<&FoodState>,
    grid: AwxGridSpec,
    frame_indices: &[usize],
    opts: &AwxExportOptions,
) -> AwxManifest {
    let (has_rings, r_in, r_out, r_inc) = orbit
        .primary_ring()
        .map(|r| (r.enabled, r.inner_altitude_km, r.outer_altitude_km, r.inclination_deg))
        .unwrap_or((false, 0.0, 0.0, 0.0));

    let mut kf_yf = Vec::with_capacity(frame_indices.len());
    let mut kf_days = Vec::with_capacity(frame_indices.len());
    let mut kf_df = Vec::with_capacity(frame_indices.len());
    for &fi in frame_indices {
        let (yf, sd, df) = climate.frame_timestamp(fi);
        kf_yf.push(yf);
        kf_days.push(sd);
        kf_df.push(df);
    }

    let format = match grid {
        AwxGridSpec::Equirectangular { .. } => "AWX1 (Equirectangular)".to_owned(),
        AwxGridSpec::GeodesicMesh { .. } => "AWXM (Geodesic Mesh)".to_owned(),
    };

    let has_geology = geology.is_some();
    let mut geology_channels = Vec::new();
    let mut rock_class_names = Vec::new();
    let mut resource_names = Vec::new();
    let mut mineral_districts = Vec::new();
    if let Some(geo) = geology {
        geology_channels = vec![
            "rock_class_id".to_owned(),
            "effective_hardness".to_owned(),
            "solubility".to_owned(),
            "bronze_potential".to_owned(),
            "iron_potential".to_owned(),
            "fuel_potential".to_owned(),
            "dominant_resource_id".to_owned(),
            "dominant_resource_richness".to_owned(),
        ];
        for rk in ResourceKind::ALL {
            let slug: String = rk
                .label()
                .to_lowercase()
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            geology_channels.push(format!("resource_{slug}"));
        }
        rock_class_names = RockClass::ALL.iter().map(|r| r.label().to_owned()).collect();
        resource_names = ResourceKind::ALL.iter().map(|r| r.label().to_owned()).collect();
        mineral_districts = geo
            .districts
            .iter()
            .map(|d| AwxMineralDistrict {
                name: d.name.clone(),
                resource_id: d.resource as u8,
                resource_name: d.resource.label().to_owned(),
                lat_deg: d.lat_deg,
                lon_deg: d.lon_deg,
                peak_richness: d.peak_richness,
                rock_host: d.rock_host.label().to_owned(),
                origin_story: d.origin_story.clone(),
            })
            .collect();
    }

    let has_food = food.is_some();
    let mut food_channels = Vec::new();
    let mut soil_kind_names = Vec::new();
    let mut staple_kind_names = Vec::new();
    let mut lifestyle_kind_names = Vec::new();
    let mut food_farming_tech = None;
    let mut food_is_water_world = false;
    let mut food_unavailable_reason = None;
    let mut food_total_people = 0.0;
    if let Some(fd) = food {
        food_channels = vec![
            "soil_kind_id".to_owned(),
            "soil_fertility".to_owned(),
            "farmland_suitability".to_owned(),
            "growing_months".to_owned(),
            "harvests_per_year".to_owned(),
            "dominant_staple_id".to_owned(),
            "lifestyle_id".to_owned(),
            "people_per_km2".to_owned(),
        ];
        soil_kind_names = SoilKind::ALL.iter().map(|s| s.label().to_owned()).collect();
        staple_kind_names = StapleKind::ALL.iter().map(|s| s.label().to_owned()).collect();
        lifestyle_kind_names = LifestyleKind::ALL.iter().map(|l| l.label().to_owned()).collect();
        food_farming_tech = Some(fd.config.tech);
        food_is_water_world = fd.is_water_world;
        food_unavailable_reason = fd.unavailable_reason.clone();
        food_total_people = fd.total_people;
    }

    AwxManifest {
        format,
        version: AWX_FORMAT_VERSION,
        generator: format!("Astride-Terranova {}", env!("CARGO_PKG_VERSION")),
        planet_name: params.name.clone(),
        diameter_km: params.diameter_km,
        gravity_ms2: params.effective_gravity_ms2(),
        surface_pressure_bar: params.effective_pressure_bar(),
        day_length_hours: params.day_length_hours,
        year_length_earth_days: params.year_length_earth_days,
        axial_tilt_deg: params.axial_tilt_deg,
        eccentricity: params.orbital_eccentricity,
        retrograde: params.retrograde,
        tidally_locked: params.tidally_locked,
        liquid_name: params.liquid_cycle.properties.name.clone(),
        freezing_point_c: params
            .liquid_cycle
            .properties
            .freezing_point_c(params.effective_pressure_bar()) as f32,
        sea_level_m: params.sea_level_m as f32,
        has_rings,
        ring_inner_alt_km: r_in,
        ring_outer_alt_km: r_out,
        ring_inclination_deg: r_inc,
        grid,
        is_periodic_full_year: climate.is_periodic_full_year,
        sim_start_day: climate.sim_start_day,
        sim_end_day: climate.sim_end_day,
        keyframe_year_fracs: kf_yf,
        keyframe_sim_days: kf_days,
        keyframe_day_fracs: kf_df,
        static_channels: vec![
            "elevation_m".to_owned(),
            "land_mask".to_owned(),
            "biome_id".to_owned(),
            "river_discharge_m3s".to_owned(),
            "glacier_ice_m".to_owned(),
        ],
        keyframe_channels: vec![
            "air_temp_c".to_owned(),
            "sea_temp_c".to_owned(),
            "pressure_hpa".to_owned(),
            "wind_lower_u".to_owned(),
            "wind_lower_v".to_owned(),
            "wind_upper_u".to_owned(),
            "wind_upper_v".to_owned(),
            "ocean_u".to_owned(),
            "ocean_v".to_owned(),
            "precip_mm_day".to_owned(),
            "snow_frac".to_owned(),
            "humidity".to_owned(),
            "cloud_low".to_owned(),
            "cloud_mid".to_owned(),
            "cloud_high".to_owned(),
            "sea_ice_m".to_owned(),
            "snow_depth_m".to_owned(),
        ],
        markov_params: opts.markov_params.clone(),
        forcing_recipes: forcing_cfg.clone(),
        custom_biomes: forcing_cfg.custom_biomes.clone(),
        global_mean_temp_c: climate.global_mean_temp_c,
        global_mean_sst_c: climate.global_mean_sst_c,
        global_mean_precip_mm_yr: climate.global_mean_precip_mm_yr,
        has_geology,
        geology_channels,
        rock_class_names,
        resource_names,
        mineral_districts,
        has_food,
        food_channels,
        soil_kind_names,
        staple_kind_names,
        lifestyle_kind_names,
        food_farming_tech,
        food_is_water_world,
        food_unavailable_reason,
        food_total_people,
    }
}

fn pack_geology_grid(geo: &GeologyState, cell_map: &[usize]) -> Vec<f32> {
    let n = cell_map.len();
    let mut out = vec![0.0_f32; GEOLOGY_CHANNEL_COUNT * n];
    for (p, &wc) in cell_map.iter().enumerate() {
        if wc >= geo.rock_class.len() {
            continue;
        }
        out[p] = geo.rock_class[wc] as u8 as f32;
        out[n + p] = geo.hardness[wc];
        out[2 * n + p] = geo.solubility[wc];
        out[3 * n + p] = geo.bronze_potential[wc];
        out[4 * n + p] = geo.iron_potential[wc];
        out[5 * n + p] = geo.fuel_potential[wc];
        let (dom_id, dom_val) = geo
            .dominant_resource_for_age(wc, TechAge::AllResources)
            .map(|(rk, v)| (rk as u8 as f32, v))
            .unwrap_or((255.0, 0.0));
        out[6 * n + p] = dom_id;
        out[7 * n + p] = dom_val;
        for (ri, rk) in ResourceKind::ALL.iter().enumerate() {
            out[(GEOLOGY_CORE_CHANNELS + ri) * n + p] = geo.resource_richness[rk.idx()][wc];
        }
    }
    out
}

fn pack_food_grid(fd: &FoodState, cell_map: &[usize]) -> Vec<f32> {
    let n = cell_map.len();
    let mut out = vec![0.0_f32; FOOD_CHANNEL_COUNT * n];
    for (p, &wc) in cell_map.iter().enumerate() {
        if wc >= fd.soil_kind.len() {
            continue;
        }
        out[p] = fd.soil_kind[wc] as u8 as f32;
        out[n + p] = fd.soil_fertility[wc];
        out[2 * n + p] = fd.farmland_score[wc];
        out[3 * n + p] = fd.growing_months_watered[wc];
        out[4 * n + p] = fd.harvests_per_year[wc];
        out[5 * n + p] = fd.best_staple[wc] as u8 as f32;
        out[6 * n + p] = fd.primary_lifestyle[wc] as u8 as f32;
        out[7 * n + p] = fd.people_per_km2[wc].min(65_000.0);
    }
    out
}

fn write_awx_container(
    path: &Path,
    magic: [u8; 4],
    manifest: &AwxManifest,
    static_f32: &[f32],
    frames_f32: &[f32],
    geology_f32: Option<&[f32]>,
    food_f32: Option<&[f32]>,
) -> Result<(), String> {
    let manifest_bytes = serde_json::to_vec(manifest)
        .map_err(|e| format!("Failed to serialize AWX manifest: {e}"))?;
    let static_comp = gzip_compress(&encode_f16_vec(static_f32))?;
    let frames_comp = gzip_compress(&encode_f16_vec(frames_f32))?;
    let geo_comp = match geology_f32 {
        Some(g) => Some(gzip_compress(&encode_f16_vec(g))?),
        None => None,
    };
    let food_comp = match food_f32 {
        Some(f) => Some(gzip_compress(&encode_f16_vec(f))?),
        None => None,
    };

    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create '{}': {e}", path.display()))?;
    let mut flags: u16 = AWX_FLAG_GZIP | AWX_FLAG_STATIC;
    if geo_comp.is_some() {
        flags |= AWX_FLAG_GEOLOGY;
    }
    if food_comp.is_some() {
        flags |= AWX_FLAG_FOOD;
    }
    file.write_all(&magic)
        .and_then(|_| file.write_all(&AWX_FORMAT_VERSION.to_le_bytes()))
        .and_then(|_| file.write_all(&flags.to_le_bytes()))
        .and_then(|_| file.write_all(&(manifest_bytes.len() as u32).to_le_bytes()))
        .and_then(|_| file.write_all(&manifest_bytes))
        .and_then(|_| file.write_all(&(static_comp.len() as u32).to_le_bytes()))
        .and_then(|_| file.write_all(&static_comp))
        .and_then(|_| file.write_all(&(frames_comp.len() as u32).to_le_bytes()))
        .and_then(|_| file.write_all(&frames_comp))
        .and_then(|_| {
            if let Some(ref gc) = geo_comp {
                file.write_all(&(gc.len() as u32).to_le_bytes())?;
                file.write_all(gc)?;
            }
            if let Some(ref fc) = food_comp {
                file.write_all(&(fc.len() as u32).to_le_bytes())?;
                file.write_all(fc)?;
            }
            Ok(())
        })
        .map_err(|e| format!("Failed to write AWX file '{}': {e}", path.display()))?;
    Ok(())
}

/// Exports the simulated planetary weather & climate behavior as a universal equirectangular **`.awx`** (`AWX1`) file,
/// with optional Surface Geology (all 15 resources + districts) and Soils/Food/Population blocks.
#[allow(clippy::too_many_arguments)]
pub fn export_awx_equirect(
    path: &Path,
    world_mesh: &GeodesicMesh,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    forcing_cfg: &ClimateForcingConfig,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    biome_map: Option<&BiomeMap>,
    geology: Option<&GeologyState>,
    food: Option<&FoodState>,
    opts: &AwxExportOptions,
) -> Result<(), String> {
    let total = climate.frame_count();
    if total == 0 {
        return Err("No weather keyframes available to export".to_owned());
    }
    let (w, h) = opts.equirect_res.dims();
    let wi = w as usize;
    let hi = h as usize;
    let npix = wi * hi;
    let frame_indices = select_frame_indices(total, opts);

    // Precompute pixel unit vectors & nearest world/sim cells once in parallel
    let pix_units: Vec<(glam::DVec3, usize, usize)> = (0..npix)
        .into_par_iter()
        .map(|idx| {
            let x = idx % wi;
            let y = idx / wi;
            let u = (x as f64 + 0.5) / wi as f64;
            let v = (y as f64 + 0.5) / hi as f64;
            let dir = unit_from_uv(u, v);
            let wc = world_mesh.locate_cell(dir);
            let sc = climate.sim_mesh.locate_cell(dir);
            (dir, wc, sc)
        })
        .collect();

    // Static channels (5 * npix)
    let mut static_f32 = vec![0.0_f32; STATIC_CHANNEL_COUNT * npix];
    for (p, &(_, wc, _)) in pix_units.iter().enumerate() {
        static_f32[p] = terrain.elevation_m[wc];
        static_f32[npix + p] = if terrain.land_mask[wc] { 1.0 } else { 0.0 };
        static_f32[2 * npix + p] = biome_map
            .and_then(|b| b.biome_id.get(wc).copied())
            .unwrap_or(0) as f32;
        // Scale discharge into compact f16 range (store km^3/yr proxy or capped m3/s <= 65000)
        static_f32[3 * npix + p] = hydrology
            .and_then(|hy| hy.discharge_m3s.get(wc).copied())
            .unwrap_or(0.0)
            .min(65_000.0);
        static_f32[4 * npix + p] = cryosphere
            .and_then(|cr| cr.ice_thickness_m.get(wc).copied())
            .unwrap_or(0.0);
    }

    // Seasonal / sub-daily keyframe cube (K * 17 * npix)
    let k_cnt = frame_indices.len();
    let mut frames_f32 = vec![0.0_f32; k_cnt * FRAME_CHANNEL_COUNT * npix];
    for (ki, &fi) in frame_indices.iter().enumerate() {
        let kf = climate.get_frame_arc(fi);
        let base_off = ki * FRAME_CHANNEL_COUNT * npix;
        let row_vals: Vec<[f32; FRAME_CHANNEL_COUNT]> = pix_units
            .par_iter()
            .map(|&(dir, _, sc)| {
                let s = climate.sample_pair_unit(&kf, &kf, 0.0, dir);
                let _ = sc;
                [
                    s.air_temp_c,
                    s.sea_temp_c,
                    s.pressure_hpa,
                    s.wind_lower[0],
                    s.wind_lower[1],
                    s.wind_upper[0],
                    s.wind_upper[1],
                    s.ocean_vel[0],
                    s.ocean_vel[1],
                    s.precip_mm_day,
                    s.snow_frac,
                    s.humidity,
                    s.cloud_cover[0],
                    s.cloud_cover[1],
                    s.cloud_cover[2],
                    s.sea_ice_m,
                    s.snow_depth_m,
                ]
            })
            .collect();
        for (p, vals) in row_vals.iter().enumerate() {
            for ch in 0..FRAME_CHANNEL_COUNT {
                frames_f32[base_off + ch * npix + p] = vals[ch];
            }
        }
    }

    let geo_opt = if opts.include_geology { geology } else { None };
    let food_opt = if opts.include_food { food } else { None };
    let world_map: Vec<usize> = pix_units.iter().map(|&(_, wc, _)| wc).collect();
    let geo_f32 = geo_opt.map(|g| pack_geology_grid(g, &world_map));
    let food_f32 = food_opt.map(|f| pack_food_grid(f, &world_map));

    let grid = AwxGridSpec::Equirectangular { width: w, height: h };
    let manifest = build_manifest(
        params,
        orbit,
        climate,
        forcing_cfg,
        geo_opt,
        food_opt,
        grid,
        &frame_indices,
        opts,
    );
    write_awx_container(
        path,
        AWX_MAGIC_EQUIRECT,
        &manifest,
        &static_f32,
        &frames_f32,
        geo_f32.as_deref(),
        food_f32.as_deref(),
    )
}

/// Exports the simulated planetary weather & climate behavior on the native geodesic mesh as **`.awxm`** (`AWXM`),
/// with optional Surface Geology (all 15 resources + districts) and Soils/Food/Population blocks.
#[allow(clippy::too_many_arguments)]
pub fn export_awxm_geodesic(
    path: &Path,
    world_mesh: &GeodesicMesh,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    forcing_cfg: &ClimateForcingConfig,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    biome_map: Option<&BiomeMap>,
    geology: Option<&GeologyState>,
    food: Option<&FoodState>,
    opts: &AwxExportOptions,
) -> Result<(), String> {
    let total = climate.frame_count();
    if total == 0 {
        return Err("No weather keyframes available to export".to_owned());
    }
    let sim_mesh = &climate.sim_mesh;
    let n = sim_mesh.cell_count();
    let frame_indices = select_frame_indices(total, opts);

    // Map each sim_mesh cell to nearest world_mesh cell for static terrain/hydrology/biome attributes
    let world_map: Vec<usize> = if world_mesh.level == sim_mesh.level {
        (0..n).collect()
    } else {
        (0..n)
            .into_par_iter()
            .map(|i| world_mesh.locate_cell(sim_mesh.pos_dvec3(i)))
            .collect()
    };

    let mut static_f32 = vec![0.0_f32; STATIC_CHANNEL_COUNT * n];
    for (i, &wc) in world_map.iter().enumerate() {
        static_f32[i] = terrain.elevation_m[wc];
        static_f32[n + i] = if climate.sim_land_mask[i] { 1.0 } else { 0.0 };
        static_f32[2 * n + i] = biome_map
            .and_then(|b| b.biome_id.get(wc).copied())
            .unwrap_or(0) as f32;
        static_f32[3 * n + i] = hydrology
            .and_then(|hy| hy.discharge_m3s.get(wc).copied())
            .unwrap_or(0.0)
            .min(65_000.0);
        static_f32[4 * n + i] = cryosphere
            .and_then(|cr| cr.ice_thickness_m.get(wc).copied())
            .unwrap_or(0.0);
    }

    let k_cnt = frame_indices.len();
    let mut frames_f32 = vec![0.0_f32; k_cnt * FRAME_CHANNEL_COUNT * n];
    for (ki, &fi) in frame_indices.iter().enumerate() {
        let kf = climate.get_frame_arc(fi);
        let base_off = ki * FRAME_CHANNEL_COUNT * n;
        for i in 0..n {
            let vals = unpack_keyframe_cell(&kf, i);
            for ch in 0..FRAME_CHANNEL_COUNT {
                frames_f32[base_off + ch * n + i] = vals[ch];
            }
        }
    }

    let geo_opt = if opts.include_geology { geology } else { None };
    let food_opt = if opts.include_food { food } else { None };
    let geo_f32 = geo_opt.map(|g| pack_geology_grid(g, &world_map));
    let food_f32 = food_opt.map(|f| pack_food_grid(f, &world_map));

    let grid = AwxGridSpec::GeodesicMesh {
        level: sim_mesh.level,
        cell_count: n as u32,
    };
    let manifest = build_manifest(
        params,
        orbit,
        climate,
        forcing_cfg,
        geo_opt,
        food_opt,
        grid,
        &frame_indices,
        opts,
    );
    write_awx_container(
        path,
        AWX_MAGIC_MESH,
        &manifest,
        &static_f32,
        &frames_f32,
        geo_f32.as_deref(),
        food_f32.as_deref(),
    )
}

#[inline]
fn unpack_keyframe_cell(kf: &ClimateKeyframe, i: usize) -> [f32; FRAME_CHANNEL_COUNT] {
    let cc = kf.cloud_cover(i);
    [
        kf.air_temp_c(i),
        kf.sea_temp_c(i),
        kf.pressure_hpa(i),
        kf.wind_lower(i)[0],
        kf.wind_lower(i)[1],
        kf.wind_upper(i)[0],
        kf.wind_upper(i)[1],
        kf.ocean_vel(i)[0],
        kf.ocean_vel(i)[1],
        kf.precip_mm_day(i),
        kf.snow_frac(i),
        kf.humidity(i),
        cc[0],
        cc[1],
        cc[2],
        kf.sea_ice_m(i),
        kf.snow_depth_m(i),
    ]
}

// ===========================================================================
// Standalone UI-Independent `AwxWeatherRuntime`
// ===========================================================================

/// Standalone, zero-UI runtime weather engine capable of loading `.awx` OR `.awxm` files
/// (or wrapping a live in-memory `AnnualClimate`), sampling continuous baseline climate anywhere
/// on the planet, synthesizing Markov Live Weather, and generating N-day Forecasts!
pub struct AwxWeatherRuntime {
    pub manifest: AwxManifest,
    /// Flat static data (`5 * N` f32 values).
    static_data: Vec<f32>,
    /// Flat keyframe cube (`K * 17 * N` f32 values).
    frame_data: Vec<f32>,
    /// Optional flat Geology & Minerals data (`23 * N` f32 values, when `flags & AWX_FLAG_GEOLOGY != 0`).
    geology_data: Option<Vec<f32>>,
    /// Optional flat Soils/Food/Population data (`8 * N` f32 values, when `flags & AWX_FLAG_FOOD != 0`).
    food_data: Option<Vec<f32>>,
    /// Reconstructed geodesic mesh for `.awxm` barycentric lookup (`None` for equirectangular `.awx`).
    mesh: Option<GeodesicMesh>,
}

impl AwxWeatherRuntime {
    /// Loads an `.awx` (equirectangular) or `.awxm` (geodesic mesh) file from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?
            .read_to_end(&mut bytes)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Parses an `.awx` (`AWX1`) or `.awxm` (`AWXM`) archive directly from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("File too small to be a valid .awx/.awxm archive".to_owned());
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != AWX_MAGIC_EQUIRECT && magic != AWX_MAGIC_MESH {
            return Err("Unrecognized magic header (expected AWX1 or AWXM)".to_owned());
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != AWX_FORMAT_VERSION {
            return Err(format!("Unsupported AWX format version {version}"));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let compressed = (flags & 1) != 0;

        let mut cur = 8usize;
        let read_u32 = |c: &mut usize| -> Result<usize, String> {
            if *c + 4 > bytes.len() {
                return Err("Truncated AWX length prefix".to_owned());
            }
            let v = u32::from_le_bytes(bytes[*c..*c + 4].try_into().unwrap()) as usize;
            *c += 4;
            Ok(v)
        };

        let m_len = read_u32(&mut cur)?;
        if cur + m_len > bytes.len() {
            return Err("Truncated AWX manifest".to_owned());
        }
        let manifest: AwxManifest = serde_json::from_slice(&bytes[cur..cur + m_len])
            .map_err(|e| format!("Invalid AWX JSON manifest: {e}"))?;
        cur += m_len;

        let s_len = read_u32(&mut cur)?;
        if cur + s_len > bytes.len() {
            return Err("Truncated AWX static block".to_owned());
        }
        let static_raw = if compressed {
            gzip_decompress(&bytes[cur..cur + s_len])?
        } else {
            bytes[cur..cur + s_len].to_vec()
        };
        cur += s_len;

        let f_len = read_u32(&mut cur)?;
        if cur + f_len > bytes.len() {
            return Err("Truncated AWX keyframe block".to_owned());
        }
        let frames_raw = if compressed {
            gzip_decompress(&bytes[cur..cur + f_len])?
        } else {
            bytes[cur..cur + f_len].to_vec()
        };
        cur += f_len;

        let has_geology = (flags & AWX_FLAG_GEOLOGY) != 0;
        let geology_raw = if has_geology {
            let g_len = read_u32(&mut cur)?;
            if cur + g_len > bytes.len() {
                return Err("Truncated AWX geology block".to_owned());
            }
            let raw = if compressed {
                gzip_decompress(&bytes[cur..cur + g_len])?
            } else {
                bytes[cur..cur + g_len].to_vec()
            };
            cur += g_len;
            Some(raw)
        } else {
            None
        };

        let has_food = (flags & AWX_FLAG_FOOD) != 0;
        let food_raw = if has_food {
            let fd_len = read_u32(&mut cur)?;
            if cur + fd_len > bytes.len() {
                return Err("Truncated AWX food block".to_owned());
            }
            let raw = if compressed {
                gzip_decompress(&bytes[cur..cur + fd_len])?
            } else {
                bytes[cur..cur + fd_len].to_vec()
            };
            let _ = cur + fd_len;
            Some(raw)
        } else {
            None
        };

        // Validate magic header matches manifest grid spec and bounds before allocating/decoding
        let (n, mesh) = match (magic, manifest.grid) {
            (AWX_MAGIC_EQUIRECT, AwxGridSpec::Equirectangular { width, height }) => {
                if width == 0 || height == 0 || width > 16_384 || height > 8_192 {
                    return Err(format!(
                        "Invalid AWX1 equirectangular dimensions {width}×{height}"
                    ));
                }
                let n = (width as usize)
                    .checked_mul(height as usize)
                    .ok_or_else(|| "AWX1 grid sample count overflow".to_owned())?;
                (n, None)
            }
            (AWX_MAGIC_MESH, AwxGridSpec::GeodesicMesh { level, cell_count }) => {
                if !(1..=10).contains(&level) {
                    return Err(format!("Unsupported AWXM geodesic level {level} (expected 1..=10)"));
                }
                let expected = GeodesicMesh::expected_cell_count(level);
                if cell_count as usize != expected {
                    return Err(format!(
                        "AWXM cell_count mismatch for L{level}: header has {cell_count}, expected {expected}"
                    ));
                }
                (expected, Some(GeodesicMesh::build(level)))
            }
            _ => {
                return Err("AWX magic header does not match manifest grid kind".to_owned());
            }
        };

        let k = manifest.keyframe_sim_days.len();
        if k == 0 {
            return Err("AWX archive contains zero keyframes".to_owned());
        }
        if manifest.keyframe_year_fracs.len() != k {
            return Err(format!(
                "AWX manifest keyframe_year_fracs length ({}) != keyframe_sim_days length ({k})",
                manifest.keyframe_year_fracs.len()
            ));
        }
        if manifest
            .keyframe_sim_days
            .iter()
            .any(|d| !d.is_finite())
            || manifest
                .keyframe_sim_days
                .windows(2)
                .any(|w| w[1] < w[0])
        {
            return Err("AWX manifest keyframe_sim_days must be finite and non-decreasing".to_owned());
        }

        let static_data = decode_f16_vec(&static_raw)?;
        let frame_data = decode_f16_vec(&frames_raw)?;
        let has_static = (flags & 2) != 0;
        let expected_static = if has_static {
            STATIC_CHANNEL_COUNT
                .checked_mul(n)
                .ok_or_else(|| "AWX static payload size overflow".to_owned())?
        } else {
            0
        };
        let expected_frames = k
            .checked_mul(FRAME_CHANNEL_COUNT)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| "AWX keyframe cube size overflow".to_owned())?;
        let static_data = if has_static {
            if static_data.len() != expected_static {
                return Err("AWX static block size mismatch".to_owned());
            }
            static_data
        } else {
            vec![0.0_f32; STATIC_CHANNEL_COUNT * n]
        };
        if frame_data.len() != expected_frames {
            return Err("AWX keyframe cube size mismatch".to_owned());
        }

        let geology_data = match geology_raw {
            Some(raw) => {
                let decoded = decode_f16_vec(&raw)?;
                let expected_geo = GEOLOGY_CHANNEL_COUNT
                    .checked_mul(n)
                    .ok_or_else(|| "AWX geology payload size overflow".to_owned())?;
                if decoded.len() != expected_geo {
                    return Err("AWX geology block size mismatch".to_owned());
                }
                Some(decoded)
            }
            None => None,
        };

        let food_data = match food_raw {
            Some(raw) => {
                let decoded = decode_f16_vec(&raw)?;
                let expected_food = FOOD_CHANNEL_COUNT
                    .checked_mul(n)
                    .ok_or_else(|| "AWX food payload size overflow".to_owned())?;
                if decoded.len() != expected_food {
                    return Err("AWX food block size mismatch".to_owned());
                }
                Some(decoded)
            }
            None => None,
        };

        Ok(Self {
            manifest,
            static_data,
            frame_data,
            geology_data,
            food_data,
            mesh,
        })
    }

    /// Returns `true` if this `.awx` / `.awxm` archive embeds optional Surface Geology & Mineral Deposits data.
    #[inline]
    pub fn has_geology(&self) -> bool {
        self.geology_data.is_some()
    }

    /// Returns `true` if this `.awx` / `.awxm` archive embeds optional Soils, Food & Habitability data.
    #[inline]
    pub fn has_food(&self) -> bool {
        self.food_data.is_some()
    }

    /// Returns the list of named mineral districts stored in the manifest (empty if geology was not included).
    #[inline]
    pub fn mineral_districts(&self) -> &[AwxMineralDistrict] {
        &self.manifest.mineral_districts
    }

    /// Samples optional Surface Geology & all 15 Mineral Resource richness values at `(lat_deg, lon_deg)`.
    pub fn sample_geology(&self, lat_deg: f64, lon_deg: f64) -> Option<AwxGeologySample> {
        let gdata = self.geology_data.as_ref()?;
        let n = self.manifest.grid.sample_count();
        let (indices, wts, count, nearest) = self.spatial_weights(lat_deg, lon_deg)?;
        let lerp_ch = |ch: usize| -> f32 {
            let base = ch * n;
            let mut acc = 0.0_f32;
            for k in 0..count {
                acc += gdata[base + indices[k]] * wts[k];
            }
            acc
        };
        let rock_id = gdata[nearest].round().clamp(0.0, (RockClass::ALL.len() - 1) as f32) as u8;
        let rock_class = RockClass::ALL[rock_id as usize];
        let dom_raw = gdata[6 * n + nearest].round();
        let dominant_resource = if dom_raw >= 0.0 && (dom_raw as usize) < ResourceKind::COUNT {
            Some(ResourceKind::ALL[dom_raw as usize])
        } else {
            None
        };
        let mut resource_richness = [0.0_f32; ResourceKind::COUNT];
        for (ri, slot) in resource_richness.iter_mut().enumerate() {
            *slot = lerp_ch(GEOLOGY_CORE_CHANNELS + ri).clamp(0.0, 1.0);
        }
        Some(AwxGeologySample {
            rock_class_id: rock_id,
            rock_class,
            effective_hardness: lerp_ch(1).clamp(0.0, 1.0),
            solubility: lerp_ch(2).clamp(0.0, 1.0),
            bronze_potential: lerp_ch(3).clamp(0.0, 1.0),
            iron_potential: lerp_ch(4).clamp(0.0, 1.0),
            fuel_potential: lerp_ch(5).clamp(0.0, 1.0),
            dominant_resource,
            dominant_resource_richness: lerp_ch(7).clamp(0.0, 1.0),
            resource_richness,
        })
    }

    /// Samples optional Soils, Farmland, Staples, Lifestyles & Population Capacity at `(lat_deg, lon_deg)`.
    pub fn sample_food(&self, lat_deg: f64, lon_deg: f64) -> Option<AwxFoodSample> {
        let fdata = self.food_data.as_ref()?;
        let n = self.manifest.grid.sample_count();
        let (indices, wts, count, nearest) = self.spatial_weights(lat_deg, lon_deg)?;
        let lerp_ch = |ch: usize| -> f32 {
            let base = ch * n;
            let mut acc = 0.0_f32;
            for k in 0..count {
                acc += fdata[base + indices[k]] * wts[k];
            }
            acc
        };
        let soil_id = fdata[nearest].round().clamp(0.0, (SoilKind::ALL.len() - 1) as f32) as u8;
        let soil_kind = SoilKind::ALL[soil_id as usize];
        let staple_id = fdata[5 * n + nearest]
            .round()
            .clamp(0.0, (StapleKind::ALL.len() - 1) as f32) as u8;
        let dominant_staple = StapleKind::ALL[staple_id as usize];
        let life_id = fdata[6 * n + nearest]
            .round()
            .clamp(0.0, (LifestyleKind::ALL.len() - 1) as f32) as u8;
        let lifestyle = LifestyleKind::ALL[life_id as usize];
        Some(AwxFoodSample {
            soil_kind_id: soil_id,
            soil_kind,
            soil_fertility: lerp_ch(1).clamp(0.0, 1.0),
            farmland_suitability: lerp_ch(2).clamp(0.0, 1.0),
            growing_months: lerp_ch(3).max(0.0),
            harvests_per_year: lerp_ch(4).max(0.0),
            dominant_staple_id: staple_id,
            dominant_staple,
            lifestyle_id: life_id,
            lifestyle,
            people_per_km2: lerp_ch(7).max(0.0),
        })
    }

    fn spatial_weights(&self, lat_deg: f64, lon_deg: f64) -> Option<([usize; 4], [f32; 4], usize, usize)> {
        match self.manifest.grid {
            AwxGridSpec::Equirectangular { width, height } => {
                let w = width as usize;
                let h = height as usize;
                let u = ((lon_deg / 360.0) + 0.5).rem_euclid(1.0);
                let v = (0.5 - lat_deg / 180.0).clamp(0.0, 1.0);
                let fx = u * w as f64 - 0.5;
                let fy = (v * h as f64 - 0.5).clamp(0.0, (h - 1) as f64);
                let x0 = (fx.floor() as isize).rem_euclid(w as isize) as usize;
                let x1 = (x0 + 1) % w;
                let y0 = (fy.floor() as usize).min(h - 1);
                let y1 = (y0 + 1).min(h - 1);
                let tx = (fx - fx.floor()) as f32;
                let ty = (fy - y0 as f64).clamp(0.0, 1.0) as f32;
                let idx = [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1];
                let wts = [
                    (1.0 - tx) * (1.0 - ty),
                    tx * (1.0 - ty),
                    (1.0 - tx) * ty,
                    tx * ty,
                ];
                let nx = if tx >= 0.5 { x1 } else { x0 };
                let ny = if ty >= 0.5 { y1 } else { y0 };
                Some((idx, wts, 4, ny * w + nx))
            }
            AwxGridSpec::GeodesicMesh { .. } => {
                let mesh = self.mesh.as_ref()?;
                let dir = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());
                let (tri, bw) = mesh.locate_barycentric(dir);
                let nearest = if bw[0] >= bw[1] && bw[0] >= bw[2] {
                    tri[0]
                } else if bw[1] >= bw[2] {
                    tri[1]
                } else {
                    tri[2]
                };
                Some((
                    [tri[0], tri[1], tri[2], 0],
                    [bw[0] as f32, bw[1] as f32, bw[2] as f32, 0.0],
                    3,
                    nearest,
                ))
            }
        }
    }

    /// Builds or updates a cached 60 FPS snapshot of all active merging cyclones & storms on the planet
    /// directly from this `.awx` / `.awxm` archive.
    pub fn storm_snapshot_cached(
        &self,
        cache: &mut StormSimCache,
        sim_day: f64,
        world_seed: u64,
    ) -> AwxStormSnapshot {
        let env = StormPlanetEnv {
            radius_km: self.manifest.diameter_km * 0.5,
            day_length_hours: self.manifest.day_length_hours.max(1.0),
            year_length_earth_days: self.manifest.year_length_earth_days.max(1.0),
            freeze_c: self.manifest.freezing_point_c,
            retrograde: self.manifest.retrograde,
            tidally_locked: self.manifest.tidally_locked,
            storm_activity: self.manifest.markov_params.storm_activity,
            pressure_bar: self.manifest.surface_pressure_bar as f32,
        };
        cache.snapshot_at(env, world_seed, sim_day, |lat, lon, day| {
            let s = self.sample_climate(lat, lon, day);
            StormEnvSample {
                is_land: s.is_land,
                air_temp_c: s.air_temp_c,
                sea_temp_c: s.sea_temp_c,
                pressure_hpa: s.pressure_hpa,
                wind_lower: s.wind_lower,
                wind_upper: s.wind_upper,
                precip_mm_day: s.precip_mm_day,
                humidity: s.humidity,
            }
        })
    }

    /// Stateless one-shot active-storm snapshot for this `.awx` / `.awxm` archive.
    pub fn storm_snapshot(&self, sim_day: f64, world_seed: u64) -> AwxStormSnapshot {
        let mut cache = StormSimCache::default();
        self.storm_snapshot_cached(&mut cache, sim_day, world_seed)
    }

    /// Builds or updates a cached 60 FPS snapshot of all active merging cyclones & storms from an
    /// in-memory `AnnualClimate` simulation.
    pub fn storm_snapshot_from_annual(
        cache: &mut StormSimCache,
        params: &PlanetParams,
        climate: &AnnualClimate,
        markov: &AwxMarkovParams,
        sim_day: f64,
        world_seed: u64,
    ) -> AwxStormSnapshot {
        let yr_days = params.year_length_earth_days.max(1.0);
        let p_bar = params.effective_pressure_bar();
        let freeze_c = params.liquid_cycle.properties.freezing_point_c(p_bar) as f32;
        let has_liq = params.has_surface_liquid();
        let env = StormPlanetEnv {
            radius_km: params.radius_km(),
            day_length_hours: params.day_length_hours.max(1.0),
            year_length_earth_days: yr_days,
            freeze_c,
            retrograde: params.retrograde,
            tidally_locked: params.tidally_locked,
            storm_activity: if has_liq {
                markov.storm_activity
            } else {
                markov.storm_activity * 0.45
            },
            pressure_bar: p_bar as f32,
        };
        cache.snapshot_at(env, world_seed, sim_day, |lat, lon, day| {
            let phase = if climate.is_periodic_full_year {
                (day / yr_days).rem_euclid(1.0)
            } else {
                let span = (climate.sim_end_day - climate.sim_start_day).max(1e-4);
                ((day - climate.sim_start_day) / span).clamp(0.0, 1.0)
            };
            let u = unit_from_lat_lon(lat.to_radians(), lon.to_radians());
            let s = climate.sample_unit(u, phase);
            let cell = climate.sim_mesh.locate_cell(u);
            let is_land = climate.sim_land_mask.get(cell).copied().unwrap_or(false) || !has_liq;
            StormEnvSample {
                is_land,
                air_temp_c: s.air_temp_c,
                sea_temp_c: s.sea_temp_c,
                pressure_hpa: s.pressure_hpa,
                wind_lower: s.wind_lower,
                wind_upper: s.wind_upper,
                precip_mm_day: s.precip_mm_day,
                humidity: s.humidity,
            }
        })
    }

    /// Lightweight zero-disk helper for live forecasting directly from an in-memory `AnnualClimate`!
    #[allow(clippy::too_many_arguments)]
    pub fn sample_live_from_annual(
        params: &PlanetParams,
        climate: &AnnualClimate,
        forcing_cfg: &ClimateForcingConfig,
        markov: &AwxMarkovParams,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        local_hour: f64,
        world_seed: u64,
    ) -> AwxLiveWeather {
        Self::sample_live_from_annual_with_storms(
            params,
            climate,
            forcing_cfg,
            markov,
            None,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            world_seed,
        )
    }

    /// Live weather helper from in-memory `AnnualClimate` with active merging cyclones/storms applied.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_live_from_annual_with_storms(
        params: &PlanetParams,
        climate: &AnnualClimate,
        forcing_cfg: &ClimateForcingConfig,
        markov: &AwxMarkovParams,
        storms: Option<&AwxStormSnapshot>,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        local_hour: f64,
        world_seed: u64,
    ) -> AwxLiveWeather {
        let yr_days = params.year_length_earth_days.max(1.0);
        let phase = if climate.is_periodic_full_year {
            (sim_day / yr_days).rem_euclid(1.0)
        } else {
            let span = (climate.sim_end_day - climate.sim_start_day).max(1e-4);
            ((sim_day - climate.sim_start_day) / span).clamp(0.0, 1.0)
        };
        let u = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());
        let s = climate.sample_unit(u, phase);
        let cell = climate.sim_mesh.locate_cell(u);
        let is_land = climate.sim_land_mask.get(cell).copied().unwrap_or(false);
        let base = AwxClimateSample {
            elevation_m: 0.0,
            is_land,
            biome_id: 0,
            river_discharge_m3s: 0.0,
            glacier_ice_m: 0.0,
            air_temp_c: s.air_temp_c,
            sea_temp_c: s.sea_temp_c,
            pressure_hpa: s.pressure_hpa,
            wind_lower: s.wind_lower,
            wind_upper: s.wind_upper,
            ocean_vel: s.ocean_vel,
            precip_mm_day: s.precip_mm_day,
            snow_frac: s.snow_frac,
            humidity: s.humidity,
            cloud_low: s.cloud_cover[0],
            cloud_mid: s.cloud_cover[1],
            cloud_high: s.cloud_cover[2],
            sea_ice_m: s.sea_ice_m,
            snow_depth_m: s.snow_depth_m,
        };
        let freeze_c = params
            .liquid_cycle
            .properties
            .freezing_point_c(params.effective_pressure_bar()) as f32;
        synthesize_live_weather_from_sample(
            base,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            params.day_length_hours.max(1.0),
            yr_days,
            params.axial_tilt_deg,
            freeze_c,
            params.radius_km(),
            params.tidally_locked,
            None,
            forcing_cfg,
            markov,
            storms,
            world_seed,
        )
    }

    /// Live Weather synthesis from an in-memory `AnnualClimate` with full `OrbitalSystem`
    /// (enables exact instantaneous ring-shadow cooling dips + polar daylight damping!).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_live_from_annual_with_orbit(
        params: &PlanetParams,
        orbit: Option<&OrbitalSystem>,
        climate: &AnnualClimate,
        forcing_cfg: &ClimateForcingConfig,
        markov: &AwxMarkovParams,
        storms: Option<&AwxStormSnapshot>,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        local_hour: f64,
        world_seed: u64,
    ) -> AwxLiveWeather {
        let yr_days = params.year_length_earth_days.max(1.0);
        let phase = if climate.is_periodic_full_year {
            (sim_day / yr_days).rem_euclid(1.0)
        } else {
            let span = (climate.sim_end_day - climate.sim_start_day).max(1e-6);
            ((sim_day - climate.sim_start_day) / span).clamp(0.0, 1.0)
        };
        let unit = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());
        let s = climate.sample_unit(unit, phase);
        let cell = climate.sim_mesh.locate_cell(unit);
        let is_land = climate.sim_land_mask.get(cell).copied().unwrap_or(false);
        let base = AwxClimateSample {
            elevation_m: 0.0,
            is_land,
            biome_id: 0,
            river_discharge_m3s: 0.0,
            glacier_ice_m: 0.0,
            air_temp_c: s.air_temp_c,
            sea_temp_c: s.sea_temp_c,
            pressure_hpa: s.pressure_hpa,
            wind_lower: s.wind_lower,
            wind_upper: s.wind_upper,
            ocean_vel: s.ocean_vel,
            precip_mm_day: s.precip_mm_day,
            snow_frac: s.snow_frac,
            humidity: s.humidity,
            cloud_low: s.cloud_cover[0],
            cloud_mid: s.cloud_cover[1],
            cloud_high: s.cloud_cover[2],
            sea_ice_m: s.sea_ice_m,
            snow_depth_m: s.snow_depth_m,
        };
        let freeze_c = params
            .liquid_cycle
            .properties
            .freezing_point_c(params.effective_pressure_bar()) as f32;
        let ring = orbit.and_then(|o| live_ring_from_orbit(o, params.radius_km()));
        synthesize_live_weather_from_sample(
            base,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            params.day_length_hours.max(1.0),
            yr_days,
            params.axial_tilt_deg,
            freeze_c,
            params.radius_km(),
            params.tidally_locked,
            ring,
            forcing_cfg,
            markov,
            storms,
            world_seed,
        )
    }

    /// Generates an N-day forecast directly from an in-memory `AnnualClimate` (with cached storm lifecycles!).
    #[allow(clippy::too_many_arguments)]
    pub fn forecast_from_annual(
        params: &PlanetParams,
        climate: &AnnualClimate,
        forcing_cfg: &ClimateForcingConfig,
        markov: &AwxMarkovParams,
        lat_deg: f64,
        lon_deg: f64,
        start_sim_day: f64,
        days: u32,
        world_seed: u64,
    ) -> Vec<AwxDailyForecast> {
        let day_h = params.day_length_hours.max(1.0);
        let day_step_earth = (day_h / 24.0).max(1.0 / 24.0);
        let mut storm_cache = StormSimCache::default();
        let use_storms = markov.storm_activity > 0.02;
        (0..days)
            .map(|d| {
                let sd = start_sim_day + (d as f64) * day_step_earth;
                build_daily_forecast_from_fn(d, sd, day_h, |hr| {
                    let t_day = sd + (hr / day_h) * day_step_earth;
                    let snap = if use_storms {
                        Some(Self::storm_snapshot_from_annual(
                            &mut storm_cache,
                            params,
                            climate,
                            markov,
                            t_day,
                            world_seed,
                        ))
                    } else {
                        None
                    };
                    Self::sample_live_from_annual_with_storms(
                        params,
                        climate,
                        forcing_cfg,
                        markov,
                        snap.as_ref(),
                        lat_deg,
                        lon_deg,
                        t_day,
                        hr,
                        world_seed,
                    )
                })
            })
            .collect()
    }

    /// Samples the continuous interpolated baseline climate at `(lat_deg, lon_deg, sim_day)`.
    pub fn sample_climate(&self, lat_deg: f64, lon_deg: f64, sim_day: f64) -> AwxClimateSample {
        let k_cnt = self.manifest.keyframe_sim_days.len();
        if k_cnt == 0 {
            return AwxClimateSample::default();
        }
        let (f0, f1, ft) = self.resolve_time_blend(sim_day);

        match self.manifest.grid {
            AwxGridSpec::Equirectangular { width, height } => {
                let w = width as usize;
                let h = height as usize;
                let u = ((lon_deg / 360.0) + 0.5).rem_euclid(1.0);
                let v = (0.5 - lat_deg / 180.0).clamp(0.0, 1.0);
                let fx = u * w as f64 - 0.5;
                let fy = (v * h as f64 - 0.5).clamp(0.0, (h - 1) as f64);
                let x0 = (fx.floor() as isize).rem_euclid(w as isize) as usize;
                let x1 = (x0 + 1) % w;
                let y0 = (fy.floor() as usize).min(h - 1);
                let y1 = (y0 + 1).min(h - 1);
                let tx = (fx - fx.floor()) as f32;
                let ty = (fy - y0 as f64).clamp(0.0, 1.0) as f32;

                let idx = [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1];
                let wts = [
                    (1.0 - tx) * (1.0 - ty),
                    tx * (1.0 - ty),
                    (1.0 - tx) * ty,
                    tx * ty,
                ];
                let nx = if tx >= 0.5 { x1 } else { x0 };
                let ny = if ty >= 0.5 { y1 } else { y0 };
                let nearest = ny * w + nx;
                self.blend_sample(&idx, &wts, nearest, f0, f1, ft)
            }
            AwxGridSpec::GeodesicMesh { .. } => {
                let Some(ref mesh) = self.mesh else {
                    return AwxClimateSample::default();
                };
                let dir = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());
                let (tri, bw) = mesh.locate_barycentric(dir);
                let nearest = if bw[0] >= bw[1] && bw[0] >= bw[2] {
                    tri[0]
                } else if bw[1] >= bw[2] {
                    tri[1]
                } else {
                    tri[2]
                };
                let wts = [bw[0] as f32, bw[1] as f32, bw[2] as f32];
                self.blend_sample(&tri, &wts, nearest, f0, f1, ft)
            }
        }
    }

    /// Synthesizes realistic instantaneous Live Weather at `(lat_deg, lon_deg, sim_day, local_hour)`.
    pub fn sample_live_weather(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        local_hour: f64,
        world_seed: u64,
    ) -> AwxLiveWeather {
        let snap = if self.manifest.markov_params.storm_activity > 0.02 {
            Some(self.storm_snapshot(sim_day, world_seed))
        } else {
            None
        };
        self.sample_live_weather_with_storms(
            snap.as_ref(),
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            world_seed,
        )
    }

    /// Fast Live Weather synthesis reusing a precomputed `AwxStormSnapshot` (60 FPS UI & batch queries!).
    pub fn sample_live_weather_with_storms(
        &self,
        storms: Option<&AwxStormSnapshot>,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        local_hour: f64,
        world_seed: u64,
    ) -> AwxLiveWeather {
        let base = self.sample_climate(lat_deg, lon_deg, sim_day);
        let r_km = (self.manifest.diameter_km * 0.5).max(1.0);
        let ring = live_ring_from_manifest(&self.manifest, r_km);
        synthesize_live_weather_from_sample(
            base,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            self.manifest.day_length_hours.max(1.0),
            self.manifest.year_length_earth_days.max(1.0),
            self.manifest.axial_tilt_deg,
            self.manifest.freezing_point_c,
            r_km,
            self.manifest.tidally_locked,
            ring,
            &self.manifest.forcing_recipes,
            &self.manifest.markov_params,
            storms,
            world_seed,
        )
    }

    /// Zero-allocation fast live-weather sample for real-time 60 FPS global map rendering (from loaded `.awx`/`.awxm`).
    pub fn sample_live_fast(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        utc_hour: f64,
        world_seed: u64,
    ) -> AwxLiveSampleFast {
        self.sample_live_fast_with_storms(None, lat_deg, lon_deg, sim_day, utc_hour, world_seed)
    }

    /// Zero-allocation fast live-weather sample with a shared precomputed `AwxStormSnapshot`.
    pub fn sample_live_fast_with_storms(
        &self,
        storms: Option<&AwxStormSnapshot>,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        utc_hour: f64,
        world_seed: u64,
    ) -> AwxLiveSampleFast {
        let base = self.sample_climate(lat_deg, lon_deg, sim_day);
        let day_h = self.manifest.day_length_hours.max(1.0);
        let spin_dir = if self.manifest.retrograde { -1.0 } else { 1.0 };
        let local_hour = (utc_hour + spin_dir * (lon_deg / 360.0) * day_h).rem_euclid(day_h);
        let r_km = (self.manifest.diameter_km * 0.5).max(1.0);
        let ring = live_ring_from_manifest(&self.manifest, r_km);
        synthesize_live_fast(
            base,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            day_h,
            self.manifest.year_length_earth_days.max(1.0),
            self.manifest.axial_tilt_deg,
            self.manifest.freezing_point_c,
            r_km,
            self.manifest.tidally_locked,
            ring,
            &self.manifest.markov_params,
            storms,
            world_seed,
        )
    }

    /// Zero-allocation fast live-weather sample from an in-memory `AnnualClimate` (for 60 FPS Live Weather overlay).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_live_fast_from_annual(
        params: &PlanetParams,
        climate: &AnnualClimate,
        markov: &AwxMarkovParams,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        utc_hour: f64,
        world_seed: u64,
    ) -> AwxLiveSampleFast {
        Self::sample_live_fast_from_annual_with_storms(
            params, climate, markov, None, lat_deg, lon_deg, sim_day, utc_hour, world_seed,
        )
    }

    /// Zero-allocation fast live-weather sample from an in-memory `AnnualClimate` with shared `AwxStormSnapshot`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_live_fast_from_annual_with_storms(
        params: &PlanetParams,
        climate: &AnnualClimate,
        markov: &AwxMarkovParams,
        storms: Option<&AwxStormSnapshot>,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        utc_hour: f64,
        world_seed: u64,
    ) -> AwxLiveSampleFast {
        let yr_days = params.year_length_earth_days.max(1.0);
        let phase = if climate.is_periodic_full_year {
            (sim_day / yr_days).rem_euclid(1.0)
        } else {
            let span = (climate.sim_end_day - climate.sim_start_day).max(1e-4);
            ((sim_day - climate.sim_start_day) / span).clamp(0.0, 1.0)
        };
        let u = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());
        let s = climate.sample_unit(u, phase);
        let cell = climate.sim_mesh.locate_cell(u);
        let is_land = climate.sim_land_mask.get(cell).copied().unwrap_or(false);
        let base = AwxClimateSample {
            elevation_m: 0.0,
            is_land,
            biome_id: 0,
            river_discharge_m3s: 0.0,
            glacier_ice_m: 0.0,
            air_temp_c: s.air_temp_c,
            sea_temp_c: s.sea_temp_c,
            pressure_hpa: s.pressure_hpa,
            wind_lower: s.wind_lower,
            wind_upper: s.wind_upper,
            ocean_vel: s.ocean_vel,
            precip_mm_day: s.precip_mm_day,
            snow_frac: s.snow_frac,
            humidity: s.humidity,
            cloud_low: s.cloud_cover[0],
            cloud_mid: s.cloud_cover[1],
            cloud_high: s.cloud_cover[2],
            sea_ice_m: s.sea_ice_m,
            snow_depth_m: s.snow_depth_m,
        };
        let day_h = params.day_length_hours.max(1.0);
        let spin_dir = if params.retrograde { -1.0 } else { 1.0 };
        let local_hour = (utc_hour + spin_dir * (lon_deg / 360.0) * day_h).rem_euclid(day_h);
        let freeze_c = params
            .liquid_cycle
            .properties
            .freezing_point_c(params.effective_pressure_bar()) as f32;
        synthesize_live_fast(
            base,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            day_h,
            yr_days,
            params.axial_tilt_deg,
            freeze_c,
            params.radius_km(),
            params.tidally_locked,
            None,
            markov,
            storms,
            world_seed,
        )
    }

    /// Zero-allocation fast live-weather sample from an in-memory `AnnualClimate` + `OrbitalSystem`
    /// (includes live ring-shadow eclipse cooling + polar daylight damping at 60 FPS!).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_live_fast_from_annual_with_orbit(
        params: &PlanetParams,
        orbit: Option<&OrbitalSystem>,
        climate: &AnnualClimate,
        markov: &AwxMarkovParams,
        storms: Option<&AwxStormSnapshot>,
        lat_deg: f64,
        lon_deg: f64,
        sim_day: f64,
        utc_hour: f64,
        world_seed: u64,
    ) -> AwxLiveSampleFast {
        let yr_days = params.year_length_earth_days.max(1.0);
        let phase = if climate.is_periodic_full_year {
            (sim_day / yr_days).rem_euclid(1.0)
        } else {
            let span = (climate.sim_end_day - climate.sim_start_day).max(1e-6);
            ((sim_day - climate.sim_start_day) / span).clamp(0.0, 1.0)
        };
        let unit = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());
        let s = climate.sample_unit(unit, phase);
        let cell = climate.sim_mesh.locate_cell(unit);
        let is_land = climate.sim_land_mask.get(cell).copied().unwrap_or(false);
        let base = AwxClimateSample {
            elevation_m: 0.0,
            is_land,
            biome_id: 0,
            river_discharge_m3s: 0.0,
            glacier_ice_m: 0.0,
            air_temp_c: s.air_temp_c,
            sea_temp_c: s.sea_temp_c,
            pressure_hpa: s.pressure_hpa,
            wind_lower: s.wind_lower,
            wind_upper: s.wind_upper,
            ocean_vel: s.ocean_vel,
            precip_mm_day: s.precip_mm_day,
            snow_frac: s.snow_frac,
            humidity: s.humidity,
            cloud_low: s.cloud_cover[0],
            cloud_mid: s.cloud_cover[1],
            cloud_high: s.cloud_cover[2],
            sea_ice_m: s.sea_ice_m,
            snow_depth_m: s.snow_depth_m,
        };
        let day_h = params.day_length_hours.max(1.0);
        let spin_dir = if params.retrograde { -1.0 } else { 1.0 };
        let local_hour = (utc_hour + spin_dir * (lon_deg / 360.0) * day_h).rem_euclid(day_h);
        let freeze_c = params
            .liquid_cycle
            .properties
            .freezing_point_c(params.effective_pressure_bar()) as f32;
        let ring = orbit.and_then(|o| live_ring_from_orbit(o, params.radius_km()));
        synthesize_live_fast(
            base,
            lat_deg,
            lon_deg,
            sim_day,
            local_hour,
            day_h,
            yr_days,
            params.axial_tilt_deg,
            freeze_c,
            params.radius_km(),
            params.tidally_locked,
            ring,
            markov,
            storms,
            world_seed,
        )
    }

    /// Generates an N-day (e.g. 7-Day) weather forecast starting at `start_sim_day` (using cached storm evolution!).
    pub fn sample_forecast(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        start_sim_day: f64,
        days: u32,
        world_seed: u64,
    ) -> Vec<AwxDailyForecast> {
        let day_h = self.manifest.day_length_hours.max(1.0);
        let day_step_earth = (day_h / 24.0).max(1.0 / 24.0);
        let mut storm_cache = StormSimCache::default();
        let use_storms = self.manifest.markov_params.storm_activity > 0.02;
        (0..days)
            .map(|d| {
                let sd = start_sim_day + (d as f64) * day_step_earth;
                build_daily_forecast_from_fn(d, sd, day_h, |hr| {
                    let t_day = sd + (hr / day_h) * day_step_earth;
                    let snap = if use_storms {
                        Some(self.storm_snapshot_cached(&mut storm_cache, t_day, world_seed))
                    } else {
                        None
                    };
                    self.sample_live_weather_with_storms(
                        snap.as_ref(),
                        lat_deg,
                        lon_deg,
                        t_day,
                        hr,
                        world_seed,
                    )
                })
            })
            .collect()
    }

    fn resolve_time_blend(&self, sim_day: f64) -> (usize, usize, f32) {
        let days = &self.manifest.keyframe_sim_days;
        let k = days.len();
        if k <= 1 {
            return (0, 0, 0.0);
        }
        if self.manifest.is_periodic_full_year {
            let yr = self.manifest.year_length_earth_days.max(1.0);
            let yf = (sim_day / yr).rem_euclid(1.0);
            let yfs = &self.manifest.keyframe_year_fracs;
            // Initialize to last frame so queries before `yfs[0]` wrap cleanly `(k-1) -> 0`!
            let mut i0 = k - 1;
            for j in 0..k {
                if yfs[j] <= yf {
                    i0 = j;
                }
            }
            let i1 = (i0 + 1) % k;
            let t0 = yfs[i0];
            let mut t1 = yfs[i1];
            let mut yq = yf;
            if t1 <= t0 {
                t1 += 1.0;
                if yq < t0 {
                    yq += 1.0;
                }
            }
            let ft = ((yq - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0) as f32;
            return (i0, i1, ft);
        }
        let d = sim_day.clamp(days[0], days[k - 1]);
        let idx = days.partition_point(|&t| t <= d);
        if idx == 0 {
            return (0, 0, 0.0);
        }
        if idx >= k {
            return (k - 1, k - 1, 0.0);
        }
        let i0 = idx - 1;
        let i1 = idx;
        let ft = ((d - days[i0]) / (days[i1] - days[i0]).max(1e-9)).clamp(0.0, 1.0) as f32;
        (i0, i1, ft)
    }

    fn blend_sample(
        &self,
        indices: &[usize],
        weights: &[f32],
        nearest: usize,
        f0: usize,
        f1: usize,
        ft: f32,
    ) -> AwxClimateSample {
        let n = self.manifest.grid.sample_count();
        let sample_static = |ch: usize| -> f32 {
            let mut acc = 0.0_f32;
            let off = ch * n;
            for (&i, &w) in indices.iter().zip(weights.iter()) {
                acc += self.static_data[off + i] * w;
            }
            acc
        };
        let omt = 1.0 - ft;
        let base0 = f0 * FRAME_CHANNEL_COUNT * n;
        let base1 = f1 * FRAME_CHANNEL_COUNT * n;
        let sample_ch = |ch: usize| -> f32 {
            let mut v0 = 0.0_f32;
            let mut v1 = 0.0_f32;
            let off0 = base0 + ch * n;
            let off1 = base1 + ch * n;
            for (&i, &w) in indices.iter().zip(weights.iter()) {
                v0 += self.frame_data[off0 + i] * w;
                v1 += self.frame_data[off1 + i] * w;
            }
            v0 * omt + v1 * ft
        };

        AwxClimateSample {
            elevation_m: sample_static(0),
            is_land: self.static_data[n + nearest] >= 0.5,
            biome_id: self.static_data[2 * n + nearest].round().clamp(0.0, 65535.0) as u16,
            river_discharge_m3s: sample_static(3),
            glacier_ice_m: sample_static(4),
            air_temp_c: sample_ch(0),
            sea_temp_c: sample_ch(1),
            pressure_hpa: sample_ch(2),
            wind_lower: [sample_ch(3), sample_ch(4)],
            wind_upper: [sample_ch(5), sample_ch(6)],
            ocean_vel: [sample_ch(7), sample_ch(8)],
            precip_mm_day: sample_ch(9).max(0.0),
            snow_frac: sample_ch(10).clamp(0.0, 1.0),
            humidity: sample_ch(11).clamp(0.0, 1.0),
            cloud_low: sample_ch(12).clamp(0.0, 1.0),
            cloud_mid: sample_ch(13).clamp(0.0, 1.0),
            cloud_high: sample_ch(14).clamp(0.0, 1.0),
            sea_ice_m: sample_ch(15).max(0.0),
            snow_depth_m: sample_ch(16).max(0.0),
        }
    }
}

// ===========================================================================
// Deterministic Spatio-Temporal Markov Live Weather & Forecast Synthesizer
// ===========================================================================

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    x
}

#[inline]
fn smooth_f64(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

fn value_noise_3d(x: f64, y: f64, z: f64, seed: u64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let iz = z.floor() as i64;
    let fx = smooth_f64(x - x.floor());
    let fy = smooth_f64(y - y.floor());
    let fz = smooth_f64(z - z.floor());
    let h = |dx: i64, dy: i64, dz: i64| -> f64 {
        let k = ((ix + dx) as u64)
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(((iy + dy) as u64).wrapping_mul(0xbf58476d1ce4e5b9))
            .wrapping_add(((iz + dz) as u64).wrapping_mul(0x94d049bb133111eb))
            ^ seed;
        (hash_u64(k) >> 11) as f64 / ((1u64 << 53) as f64)
    };
    let c000 = h(0, 0, 0);
    let c100 = h(1, 0, 0);
    let c010 = h(0, 1, 0);
    let c110 = h(1, 1, 0);
    let c001 = h(0, 0, 1);
    let c101 = h(1, 0, 1);
    let c011 = h(0, 1, 1);
    let c111 = h(1, 1, 1);
    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

#[derive(Debug, Clone, Copy)]
struct LiveRingGeom {
    r_inner: f64,
    r_outer: f64,
    incl_deg: f64,
}

#[inline]
fn live_ring_from_manifest(m: &AwxManifest, radius_km: f64) -> Option<LiveRingGeom> {
    if !m.has_rings || m.ring_outer_alt_km <= m.ring_inner_alt_km {
        return None;
    }
    let r_km = radius_km.max(100.0);
    Some(LiveRingGeom {
        r_inner: (r_km + m.ring_inner_alt_km) / r_km,
        r_outer: (r_km + m.ring_outer_alt_km) / r_km,
        incl_deg: m.ring_inclination_deg,
    })
}

#[inline]
fn live_ring_from_orbit(orbit: &OrbitalSystem, radius_km: f64) -> Option<LiveRingGeom> {
    let ring = orbit.primary_ring()?;
    if !ring.enabled || ring.outer_altitude_km <= ring.inner_altitude_km {
        return None;
    }
    let r_km = radius_km.max(100.0);
    Some(LiveRingGeom {
        r_inner: (r_km + ring.inner_altitude_km) / r_km,
        r_outer: (r_km + ring.outer_altitude_km) / r_km,
        incl_deg: ring.inclination_deg,
    })
}

/// Computes:
/// - `polar_damping` in `[0.08, 1.0]`: smoothly shrinks diurnal day/night temperature swing near
///   24-hour polar day or 24-hour polar night (`1.0` at 12h/12h equinox).
/// - `ring_shade` in `[0.0, 0.72]`: instantaneous ring-shadow attenuation when the point is in
///   daylight and the sun ray intersects the planetary ring annulus.
#[inline]
fn compute_live_solar_damping_and_ring_shade(
    lat_deg: f64,
    sim_day: f64,
    hr_frac: f64,
    year_len_days: f64,
    axial_tilt_deg: f64,
    ring: Option<LiveRingGeom>,
) -> (f32, f32) {
    let yr_frac = (sim_day / year_len_days.max(1.0)).rem_euclid(1.0);
    let lat = lat_deg.to_radians();
    let decl = axial_tilt_deg.to_radians() * (2.0 * PI * yr_frac).sin();
    let cos_h0 = (-lat.tan() * decl.tan()).clamp(-1.0, 1.0);
    let day_frac = cos_h0.acos() / PI; // 0 = polar night, 0.5 = equinox, 1 = polar day
    let polar_damping = ((4.0 * day_frac * (1.0 - day_frac)).max(0.0).sqrt() as f32).max(0.08);

    let Some(rg) = ring else {
        return (polar_damping, 0.0);
    };
    let h_ang = (hr_frac - 0.5) * 2.0 * PI;
    let p = glam::DVec3::new(lat.cos() * h_ang.cos(), lat.sin(), lat.cos() * h_ang.sin());
    let sun = glam::DVec3::new(decl.cos(), decl.sin(), 0.0);
    let sin_elev = p.dot(sun);
    if sin_elev <= 0.01 {
        return (polar_damping, 0.0);
    }
    let inc = rg.incl_deg.to_radians();
    let n_ring = glam::DVec3::new(0.0, inc.cos(), inc.sin());
    let denom = sun.dot(n_ring);
    if denom.abs() < 1e-5 {
        return (polar_damping, 0.0);
    }
    let t = -p.dot(n_ring) / denom;
    if t <= 0.0 {
        return (polar_damping, 0.0);
    }
    let hit = p + sun * t;
    let r = hit.length();
    if r <= rg.r_inner || r >= rg.r_outer {
        return (polar_damping, 0.0);
    }
    let span = (rg.r_outer - rg.r_inner).max(1e-4);
    let edge_in = ((r - rg.r_inner) / (span * 0.08).max(0.02)).clamp(0.0, 1.0);
    let edge_out = ((rg.r_outer - r) / (span * 0.08).max(0.02)).clamp(0.0, 1.0);
    let shade = (0.72 * edge_in * edge_out * (sin_elev.min(0.65) / 0.65).sqrt()) as f32;
    (polar_damping, shade.clamp(0.0, 0.72))
}

/// Computes wet-bulb evaporative cooling `(d_temp_c, d_humidity)` when falling rain/snow
/// evaporates into sub-cloud air (stronger in dry air, gentler in humid air or over ocean).
#[inline]
fn evaporative_rain_cooling(precip_mm_hr: f32, base_humidity: f32, is_land: bool) -> (f32, f32) {
    if precip_mm_hr <= 0.05 {
        return (0.0, 0.0);
    }
    let rain_fac = ((1.0 + precip_mm_hr).ln() / 2.2).clamp(0.0, 1.35);
    let dryness = (1.0 - base_humidity.clamp(0.05, 0.98)).clamp(0.12, 0.95);
    let surface_mult = if is_land { 1.0 } else { 0.35 };
    let d_temp = -(0.65 + 3.1 * dryness) * rain_fac * surface_mult;
    let d_hum = (0.18 * rain_fac * (0.4 + 0.6 * dryness)).clamp(0.0, 0.25);
    (d_temp, d_hum)
}

#[allow(clippy::too_many_arguments)]
fn synthesize_live_fast(
    base: AwxClimateSample,
    lat_deg: f64,
    lon_deg: f64,
    sim_day: f64,
    local_hour: f64,
    day_len_hours: f64,
    year_len_days: f64,
    axial_tilt_deg: f64,
    freeze_c: f32,
    radius_km: f64,
    tidally_locked: bool,
    ring: Option<LiveRingGeom>,
    markov: &AwxMarkovParams,
    storms: Option<&AwxStormSnapshot>,
    world_seed: u64,
) -> AwxLiveSampleFast {
    let lat_rad = lat_deg.to_radians();
    let lon_rad = lon_deg.to_radians();
    let unit = unit_from_lat_lon(lat_rad, lon_rad);
    let east = glam::DVec3::new(-lon_rad.sin(), 0.0, lon_rad.cos());
    let north = glam::DVec3::new(
        -lat_rad.sin() * lon_rad.cos(),
        lat_rad.cos(),
        -lat_rad.sin() * lon_rad.sin(),
    );

    let tau = (markov.synoptic_persistence_days as f64).max(0.5);
    let t_syn = sim_day / tau;
    let sample_front = |p: glam::DVec3| -> f64 {
        0.65 * value_noise_3d(
            p.x * 4.5 + t_syn * 0.45,
            p.y * 4.5 - t_syn * 0.15,
            p.z * 4.5 + t_syn * 0.65,
            world_seed ^ 0x51a7_3301,
        ) + 0.35
            * value_noise_3d(
                p.x * 9.0 + t_syn * 1.15,
                p.y * 9.0 + t_syn * 0.30,
                p.z * 9.0 - t_syn * 0.90,
                world_seed ^ 0x9b2f_1044,
            )
    };
    let n_front = sample_front(unit);
    let eps = 0.035;
    let dp_de = (sample_front((unit + east * eps).normalize())
        - sample_front((unit - east * eps).normalize()))
        / (2.0 * eps);
    let dp_dn = (sample_front((unit + north * eps).normalize())
        - sample_front((unit - north * eps).normalize()))
        / (2.0 * eps);

    // Wind-advected 3D cloud bands (streams continuously along prevailing winds every hour!)
    let adv_rad_u = ((base.wind_lower[0] as f64) * 86.4 / radius_km.max(500.0)).clamp(-0.65, 0.65);
    let adv_rad_v = ((base.wind_lower[1] as f64) * 86.4 / radius_km.max(500.0)).clamp(-0.65, 0.65);
    let adv_shift_x = -(east.x * adv_rad_u + north.x * adv_rad_v) * sim_day;
    let adv_shift_y = -(east.y * adv_rad_u + north.y * adv_rad_v) * sim_day;
    let adv_shift_z = -(east.z * adv_rad_u + north.z * adv_rad_v) * sim_day;
    let n_cloud_adv = 0.62
        * value_noise_3d(
            unit.x * 7.5 + adv_shift_x * 7.5,
            unit.y * 7.5 + adv_shift_y * 7.5,
            unit.z * 7.5 + adv_shift_z * 7.5,
            world_seed ^ 0x62c4_a119,
        )
        + 0.38
            * value_noise_3d(
                unit.x * 15.0 + adv_shift_x * 13.5 + t_syn * 0.40,
                unit.y * 15.0 + adv_shift_y * 13.5 - t_syn * 0.25,
                unit.z * 15.0 + adv_shift_z * 13.5 + t_syn * 0.35,
                world_seed ^ 0x28e1_7b53,
            );
    let n_gust = value_noise_3d(
        unit.x * 12.0 + adv_shift_x * 10.0 + sim_day * 1.4,
        unit.y * 12.0 + adv_shift_y * 10.0,
        unit.z * 12.0 + adv_shift_z * 10.0 + local_hour * 0.25,
        world_seed ^ 0x33d9_77c2,
    );

    let fair_anom = ((n_front - 0.5) * 2.4).clamp(-1.0, 1.0) as f32;
    let base_cloud = base.total_cloud();
    let adv_cloud_mod = ((n_cloud_adv - 0.5) * 0.85) as f32 * (0.35 + 0.65 * base_cloud.sqrt());
    let mut cloud = (base_cloud - fair_anom * 0.30 + adv_cloud_mod).clamp(0.0, 1.0);
    let hr_frac = (local_hour / day_len_hours.max(1.0)).rem_euclid(1.0);
    let diurn_wave = ((hr_frac - 0.35) * 2.0 * PI).sin() as f32;
    let (polar_damping, ring_shade) = if tidally_locked {
        (0.0, 0.0)
    } else {
        compute_live_solar_damping_and_ring_shade(
            lat_deg,
            sim_day,
            hr_frac,
            year_len_days,
            axial_tilt_deg,
            ring,
        )
    };
    let clear_amp = (1.0 - 0.58 * cloud) * (1.0 - 0.55 * ring_shade);
    let arid_amp = if base.is_land {
        (1.25 - 0.55 * base.humidity).clamp(0.65, 1.35)
    } else {
        1.0
    };
    let diurn_swing = if tidally_locked {
        0.0
    } else if base.is_land {
        markov.diurnal_land_swing_c * clear_amp * arid_amp * polar_damping
    } else {
        markov.diurnal_ocean_swing_c * clear_amp * polar_damping
    };
    let ring_cool_c = -ring_shade * if base.is_land { 6.2 } else { 1.1 } * (1.0 - 0.45 * cloud);
    let front_temp_shift = fair_anom * if base.is_land { 3.5 } else { 1.3 };
    let mut temp_c = base.air_temp_c + diurn_swing * 0.5 * diurn_wave + front_temp_shift + ring_cool_c;
    let mut pressure_hpa = (base.pressure_hpa + fair_anom * markov.storm_pressure_drop_hpa * 0.85)
        .clamp(80.0, 3200.0);

    let storm_factor = (-fair_anom).max(0.0);
    let wind_mult = (1.0
        + storm_factor * markov.wind_gust_variability * 1.25
        + ((n_gust as f32 - 0.5) * 0.34)
        + if base.is_land { diurn_wave * 0.14 * polar_damping } else { 0.0 })
    .max(0.25);
    let hemi_sign = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let syn_wind_scale = (markov.storm_pressure_drop_hpa * 0.18 * (0.45 + markov.wind_gust_variability))
        .clamp(1.2, 8.5);
    let du_syn = ((-dp_dn as f32 * hemi_sign * 0.85) - (dp_de as f32 * 0.32)) * syn_wind_scale;
    let dv_syn = ((dp_de as f32 * hemi_sign * 0.85) - (dp_dn as f32 * 0.32)) * syn_wind_scale;
    let gust_angle = (n_gust as f32 - 0.5) * 0.42 + if base.is_land { diurn_wave * 0.12 } else { 0.0 };
    let (sa, ca) = gust_angle.sin_cos();
    let bu = base.wind_lower[0] * wind_mult;
    let bv = base.wind_lower[1] * wind_mult;
    let mut wind_u = bu * ca - bv * sa + du_syn;
    let mut wind_v = bu * sa + bv * ca + dv_syn;
    let mut extra_gust = 0.0_f32;

    let wet_gate = ((base.precip_mm_day / 1.4).clamp(0.0, 1.0) * 0.55
        + storm_factor * 0.65
        + (cloud - 0.55).max(0.0) * 0.5)
        .clamp(0.0, 1.5);
    let mut precip_mm_hr = if base.precip_mm_day > 0.05 && wet_gate > 0.42 {
        let burst = ((wet_gate - 0.42) * markov.precip_intermittency * 2.1).clamp(0.0, 4.5);
        (base.precip_mm_day / 24.0) * burst
    } else {
        0.0
    };

    // Superimpose active merging Cyclones, Frontal Superstorms & Storm Clusters!
    let mut humidity_boost = 0.0_f32;
    if let Some(snap) = storms {
        if !snap.storms.is_empty() {
            let (east, north) = tangent_basis(unit);
            let eff = evaluate_storms_at_point(snap, unit, east, north);
            pressure_hpa = (pressure_hpa + eff.d_pressure_hpa).clamp(80.0, 3200.0);
            if eff.in_eye {
                wind_u *= 0.25;
                wind_v *= 0.25;
                cloud = (cloud * 0.22).min(0.18);
                precip_mm_hr *= 0.08;
            } else {
                wind_u += eff.d_wind_u;
                wind_v += eff.d_wind_v;
                cloud = cloud.max(eff.d_cloud).clamp(0.0, 1.0);
                precip_mm_hr += eff.d_precip_mm_hr;
            }
            temp_c += eff.d_temp_c;
            extra_gust += eff.d_gust_ms;
            if eff.d_cloud > 0.25 {
                humidity_boost = eff.d_cloud * 0.24;
            }
        }
    }

    let (rain_cool_c, rain_hum_boost) =
        evaporative_rain_cooling(precip_mm_hr, base.humidity, base.is_land);
    temp_c += rain_cool_c;

    let wind_speed_ms = wind_u.hypot(wind_v).max(0.2);
    let wind_gust_ms = (wind_speed_ms * (1.16 + 0.36 * storm_factor + 0.22 * n_gust as f32) + extra_gust * 0.45)
        .max(wind_speed_ms);
    let snow_frac = if precip_mm_hr > 0.0 {
        ((freeze_c + 1.5 - temp_c) / 3.5).clamp(0.0, 1.0)
    } else {
        base.snow_frac
    };
    let humidity = (base.humidity + storm_factor * 0.16 + humidity_boost + rain_hum_boost - diurn_wave * 0.08).clamp(0.05, 1.0);

    AwxLiveSampleFast {
        temp_c,
        pressure_hpa,
        wind_u,
        wind_v,
        wind_speed_ms,
        wind_gust_ms,
        cloud,
        precip_mm_hr,
        snow_frac,
        humidity,
        is_land: base.is_land,
        sea_ice_m: base.sea_ice_m,
        snow_depth_m: base.snow_depth_m,
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_live_weather_from_sample(
    base: AwxClimateSample,
    lat_deg: f64,
    lon_deg: f64,
    sim_day: f64,
    local_hour: f64,
    day_len_hours: f64,
    year_len_days: f64,
    axial_tilt_deg: f64,
    freeze_c: f32,
    radius_km: f64,
    tidally_locked: bool,
    ring: Option<LiveRingGeom>,
    forcing_cfg: &ClimateForcingConfig,
    markov: &AwxMarkovParams,
    storms: Option<&AwxStormSnapshot>,
    world_seed: u64,
) -> AwxLiveWeather {
    let lat_rad = lat_deg.to_radians();
    let lon_rad = lon_deg.to_radians();
    let unit = unit_from_lat_lon(lat_rad, lon_rad);
    // Local spherical East & North tangent unit vectors for true wind-vector cloud advection & geostrophic wind!
    let east = glam::DVec3::new(-lon_rad.sin(), 0.0, lon_rad.cos());
    let north = glam::DVec3::new(
        -lat_rad.sin() * lon_rad.cos(),
        lat_rad.cos(),
        -lat_rad.sin() * lon_rad.sin(),
    );

    let tau = (markov.synoptic_persistence_days as f64).max(0.5);
    let t_syn = sim_day / tau;
    // Helper to evaluate the moving 3D synoptic pressure/front wave at any point on the unit sphere
    let sample_front = |p: glam::DVec3| -> f64 {
        0.65 * value_noise_3d(
            p.x * 4.5 + t_syn * 0.45,
            p.y * 4.5 - t_syn * 0.15,
            p.z * 4.5 + t_syn * 0.65,
            world_seed ^ 0x51a7_3301,
        ) + 0.35
            * value_noise_3d(
                p.x * 9.0 + t_syn * 1.15,
                p.y * 9.0 + t_syn * 0.30,
                p.z * 9.0 - t_syn * 0.90,
                world_seed ^ 0x9b2f_1044,
            )
    };
    let n_front = sample_front(unit);
    // Spatial gradient of the moving synoptic pressure field (drives real shifting geostrophic winds!)
    let eps = 0.035;
    let dp_de = (sample_front((unit + east * eps).normalize())
        - sample_front((unit - east * eps).normalize()))
        / (2.0 * eps);
    let dp_dn = (sample_front((unit + north * eps).normalize())
        - sample_front((unit - north * eps).normalize()))
        / (2.0 * eps);

    // Wind-advected 3D cloud deck: moves continuously along the local prevailing wind vector every hour!
    // Speed conversion: m/s -> radians/day along the sphere (clamped so noise stays crisp & coherent)
    let km_per_day_u = (base.wind_lower[0] as f64) * 86.4;
    let km_per_day_v = (base.wind_lower[1] as f64) * 86.4;
    let adv_rad_u = (km_per_day_u / radius_km.max(500.0)).clamp(-0.65, 0.65);
    let adv_rad_v = (km_per_day_v / radius_km.max(500.0)).clamp(-0.65, 0.65);
    // Smooth dual-phase wind advection in 3D noise space (zero stretching, continuous flow along wind!)
    let adv_shift_x = -(east.x * adv_rad_u + north.x * adv_rad_v) * sim_day;
    let adv_shift_y = -(east.y * adv_rad_u + north.y * adv_rad_v) * sim_day;
    let adv_shift_z = -(east.z * adv_rad_u + north.z * adv_rad_v) * sim_day;
    let n_cloud_adv = 0.62
        * value_noise_3d(
            unit.x * 7.5 + adv_shift_x * 7.5,
            unit.y * 7.5 + adv_shift_y * 7.5,
            unit.z * 7.5 + adv_shift_z * 7.5,
            world_seed ^ 0x62c4_a119,
        )
        + 0.38
            * value_noise_3d(
                unit.x * 15.0 + adv_shift_x * 13.5 + t_syn * 0.40,
                unit.y * 15.0 + adv_shift_y * 13.5 - t_syn * 0.25,
                unit.z * 15.0 + adv_shift_z * 13.5 + t_syn * 0.35,
                world_seed ^ 0x28e1_7b53,
            );

    let n_gust = value_noise_3d(
        unit.x * 12.0 + adv_shift_x * 10.0 + sim_day * 1.4,
        unit.y * 12.0 + adv_shift_y * 10.0,
        unit.z * 12.0 + adv_shift_z * 10.0 + local_hour * 0.25,
        world_seed ^ 0x33d9_77c2,
    );

    // Synoptic regime anomaly in [-1, +1]: negative = stormy low, positive = fair high
    let fair_anom = ((n_front - 0.5) * 2.4).clamp(-1.0, 1.0) as f32;
    let base_cloud = base.total_cloud();
    // Combine baseline climatological cloudiness with moving synoptic fronts AND wind-advected cloud bands!
    let adv_cloud_mod = ((n_cloud_adv - 0.5) * 0.85) as f32 * (0.35 + 0.65 * base_cloud.sqrt());
    let mut cloud = (base_cloud - fair_anom * 0.30 + adv_cloud_mod).clamp(0.0, 1.0);

    // Diurnal temperature cycle: peaks ~2.5h after local solar noon, damped at polar day/night & ring eclipses!
    let hr_frac = (local_hour / day_len_hours.max(1.0)).rem_euclid(1.0);
    let diurn_wave = ((hr_frac - 0.35) * 2.0 * PI).sin() as f32; // min ~04:00, max ~14:30
    let (polar_damping, ring_shade) = if tidally_locked {
        (0.0, 0.0)
    } else {
        compute_live_solar_damping_and_ring_shade(
            lat_deg,
            sim_day,
            hr_frac,
            year_len_days,
            axial_tilt_deg,
            ring,
        )
    };
    let clear_amp = (1.0 - 0.58 * cloud) * (1.0 - 0.55 * ring_shade);
    let arid_amp = if base.is_land {
        (1.25 - 0.55 * base.humidity).clamp(0.65, 1.35)
    } else {
        1.0
    };
    let diurn_swing = if tidally_locked {
        0.0
    } else if base.is_land {
        markov.diurnal_land_swing_c * clear_amp * arid_amp * polar_damping
    } else {
        markov.diurnal_ocean_swing_c * clear_amp * polar_damping
    };
    let ring_cool_c = -ring_shade * if base.is_land { 6.2 } else { 1.1 } * (1.0 - 0.45 * cloud);

    // Replay any active dynamic forced temperature source covering this location
    let mut forced_t_blend = base.air_temp_c;
    let yr_frac = (sim_day / year_len_days.max(1.0)).rem_euclid(1.0);
    let yr_off = (sim_day / year_len_days.max(1.0)).floor();
    for src in &forcing_cfg.temp_sources {
        if !src.enabled {
            continue;
        }
        let d_km = src.center_unit.normalize().dot(unit).clamp(-1.0, 1.0).acos() * radius_km.max(1.0);
        if d_km < src.radius_km {
            let w = (0.5 * (1.0 + ((d_km / src.radius_km) * PI).cos())) as f32 * 0.45;
            let tgt = evaluate_temp_source_c(src, yr_frac, year_len_days, yr_off);
            forced_t_blend = forced_t_blend * (1.0 - w) + tgt * w;
        }
    }

    let front_temp_shift = fair_anom * if base.is_land { 3.5 } else { 1.3 };
    let mut temp_c = forced_t_blend + diurn_swing * 0.5 * diurn_wave + front_temp_shift + ring_cool_c;
    let mut pressure_hpa = (base.pressure_hpa + fair_anom * markov.storm_pressure_drop_hpa * 0.85)
        .clamp(80.0, 3200.0);

    // Wind + synoptic geostrophic pressure-gradient rotation + diurnal boundary-layer shifts & gusts!
    let storm_factor = (-fair_anom).max(0.0);
    let wind_mult = (1.0
        + storm_factor * markov.wind_gust_variability * 1.25
        + ((n_gust as f32 - 0.5) * 0.34)
        + if base.is_land { diurn_wave * 0.14 } else { 0.0 })
    .max(0.25);
    // Geostrophic + frictionally backed synoptic perturbation around moving highs & lows
    let hemi_sign = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let syn_wind_scale = (markov.storm_pressure_drop_hpa * 0.18 * (0.45 + markov.wind_gust_variability))
        .clamp(1.2, 8.5);
    let du_syn = ((-dp_dn as f32 * hemi_sign * 0.85) - (dp_de as f32 * 0.32)) * syn_wind_scale;
    let dv_syn = ((dp_de as f32 * hemi_sign * 0.85) - (dp_dn as f32 * 0.32)) * syn_wind_scale;
    // Subtle cross-flow diurnal breeze & turbulent veer
    let gust_angle =
        (n_gust as f32 - 0.5) * 0.42 + if base.is_land { diurn_wave * 0.12 } else { 0.0 };
    let (sa, ca) = gust_angle.sin_cos();
    let bu = base.wind_lower[0] * wind_mult;
    let bv = base.wind_lower[1] * wind_mult;
    let mut wind_u = bu * ca - bv * sa + du_syn;
    let mut wind_v = bu * sa + bv * ca + dv_syn;
    let mut extra_gust = 0.0_f32;

    // Precipitation intermittency: rainy fronts concentrate daily baseline rain into realistic showers/storms!
    let wet_gate = ((base.precip_mm_day / 1.4).clamp(0.0, 1.0) * 0.55 + storm_factor * 0.65 + (cloud - 0.55).max(0.0) * 0.5)
        .clamp(0.0, 1.5);
    let mut precip_mm_hr = if base.precip_mm_day > 0.05 && wet_gate > 0.42 {
        let burst = ((wet_gate - 0.42) * markov.precip_intermittency * 2.1).clamp(0.0, 4.5);
        (base.precip_mm_day / 24.0) * burst
    } else {
        0.0
    };

    // Superimpose active merging Cyclones, Frontal Superstorms & Storm Clusters!
    let mut active_storm: Option<String> = None;
    let mut in_eye = false;
    let mut hum_boost = 0.0_f32;
    if let Some(snap) = storms {
        if !snap.storms.is_empty() {
            let (east, north) = tangent_basis(unit);
            let eff = evaluate_storms_at_point(snap, unit, east, north);
            pressure_hpa = (pressure_hpa + eff.d_pressure_hpa).clamp(80.0, 3200.0);
            in_eye = eff.in_eye;
            if eff.in_eye {
                wind_u *= 0.25;
                wind_v *= 0.25;
                cloud = (cloud * 0.22).min(0.18);
                precip_mm_hr *= 0.08;
            } else {
                wind_u += eff.d_wind_u;
                wind_v += eff.d_wind_v;
                cloud = cloud.max(eff.d_cloud).clamp(0.0, 1.0);
                precip_mm_hr += eff.d_precip_mm_hr;
            }
            temp_c += eff.d_temp_c;
            extra_gust += eff.d_gust_ms;
            if eff.d_cloud > 0.25 {
                hum_boost = eff.d_cloud * 0.24;
            }
            if let Some(sidx) = eff.dominant_storm {
                let st = &snap.storms[sidx];
                let merge_tag = if st.merge_count > 0 {
                    format!(" · Merged ×{}", st.merge_count + 1)
                } else {
                    String::new()
                };
                active_storm = Some(if in_eye {
                    format!(
                        "{} Eye of {} ({:.0} hPa{})",
                        st.kind.short_icon(),
                        st.name,
                        st.central_pressure_hpa,
                        merge_tag
                    )
                } else {
                    format!(
                        "{} {} — {} ({:.0} hPa{})",
                        st.kind.short_icon(),
                        st.name,
                        st.category_label(),
                        st.central_pressure_hpa,
                        merge_tag
                    )
                });
            }
        }
    }

    let (rain_cool_c, rain_hum_boost) =
        evaporative_rain_cooling(precip_mm_hr, base.humidity, base.is_land);
    temp_c += rain_cool_c;

    let wind_speed_ms = wind_u.hypot(wind_v).max(0.2);
    let wind_gust_ms = (wind_speed_ms * (1.16 + 0.36 * storm_factor + 0.22 * n_gust as f32) + extra_gust * 0.45)
        .max(wind_speed_ms);
    let wind_dir_deg = wind_u.atan2(wind_v).to_degrees().rem_euclid(360.0);

    let snow_frac = if precip_mm_hr > 0.0 {
        ((freeze_c + 1.5 - temp_c) / 3.5).clamp(0.0, 1.0)
    } else {
        base.snow_frac
    };
    let humidity_pct = ((base.humidity + storm_factor * 0.16 + hum_boost + rain_hum_boost - diurn_wave * 0.08).clamp(0.05, 1.0)) * 100.0;

    // Apparent temperature (wind chill below 10°C / heat index above 26°C)
    let feels_like_c = if temp_c < 10.0 && wind_speed_ms > 1.5 {
        let v_kmh = wind_speed_ms * 3.6;
        13.12 + 0.6215 * temp_c - 11.37 * v_kmh.powf(0.16) + 0.3965 * temp_c * v_kmh.powf(0.16)
    } else if temp_c > 26.0 && humidity_pct > 45.0 {
        temp_c + (humidity_pct - 45.0) * 0.095 * ((temp_c - 24.0) / 10.0).min(2.0)
    } else {
        temp_c
    };

    let visibility_km = if precip_mm_hr > 4.0 {
        (2.5 - (precip_mm_hr * 0.15)).clamp(0.25, 2.5)
    } else if precip_mm_hr > 0.3 {
        (8.0 - precip_mm_hr * 1.2).clamp(2.5, 8.0)
    } else if humidity_pct > 92.0 && wind_speed_ms < 4.0 {
        3.5
    } else {
        (24.0 - cloud * 10.0).clamp(10.0, 24.0)
    };

    let (condition, icon) = if in_eye {
        ("Eye of Cyclone", "🌀")
    } else if wind_speed_ms >= 33.0 && precip_mm_hr >= 1.5 {
        if snow_frac > 0.55 {
            ("Extreme Blizzard", "❄")
        } else {
            ("Hurricane / Superstorm", "🌀")
        }
    } else {
        classify_weather_condition(
            precip_mm_hr,
            snow_frac,
            cloud,
            wind_speed_ms,
            temp_c,
            humidity_pct,
        )
    };

    AwxLiveWeather {
        sim_day,
        local_hour,
        temp_c,
        feels_like_c,
        sea_temp_c: base.sea_temp_c,
        pressure_hpa,
        wind_speed_ms,
        wind_gust_ms,
        wind_dir_deg,
        humidity_pct,
        cloud_cover_pct: cloud * 100.0,
        precip_mm_hr,
        snow_frac,
        visibility_km,
        condition: condition.to_owned(),
        icon,
        active_storm,
        baseline: base,
    }
}

fn classify_weather_condition(
    precip_mm_hr: f32,
    snow_frac: f32,
    cloud: f32,
    wind_ms: f32,
    temp_c: f32,
    humidity_pct: f32,
) -> (&'static str, &'static str) {
    if precip_mm_hr >= 3.5 {
        if snow_frac > 0.55 {
            if wind_ms >= 13.0 {
                ("Blizzard", "❄")
            } else {
                ("Heavy Snow", "❄")
            }
        } else if temp_c > 12.0 && wind_ms >= 10.0 {
            ("Thunderstorm", "⛈")
        } else {
            ("Heavy Rain", "🌧")
        }
    } else if precip_mm_hr >= 0.45 {
        if snow_frac > 0.55 {
            ("Snow Showers", "🌨")
        } else if snow_frac > 0.25 {
            ("Sleet / Wintry Mix", "🌨")
        } else {
            ("Rain", "🌧")
        }
    } else if precip_mm_hr >= 0.06 {
        if snow_frac > 0.55 {
            ("Light Flurries", "🌨")
        } else {
            ("Light Drizzle", "🌦")
        }
    } else if wind_ms >= 18.0 {
        ("Gale Winds", "💨")
    } else if humidity_pct > 93.0 && wind_ms < 3.5 {
        ("Mist / Fog", "🌫")
    } else if cloud >= 0.78 {
        ("Overcast", "☁")
    } else if cloud >= 0.42 {
        ("Partly Cloudy", "⛅")
    } else if cloud >= 0.18 {
        ("Mostly Clear", "🌤")
    } else {
        ("Clear Skies", "☀")
    }
}

fn build_daily_forecast_from_fn(
    day_offset: u32,
    sim_day: f64,
    day_len_hours: f64,
    mut sample_at_hour: impl FnMut(f64) -> AwxLiveWeather,
) -> AwxDailyForecast {
    let mut hi = f32::NEG_INFINITY;
    let mut lo = f32::INFINITY;
    let mut max_w = 0.0_f32;
    let mut sum_p = 0.0_f32;
    let mut sum_c = 0.0_f32;
    let mut sum_pres = 0.0_f32;
    let mut sum_sf = 0.0_f32;
    let mut wet_slots = 0u32;
    let mut peak_hr_precip = 0.0_f32;
    let mut dir_x = 0.0_f32;
    let mut dir_y = 0.0_f32;

    const SLOTS: usize = 8;
    let dt_hr = (day_len_hours / SLOTS as f64) as f32;
    for s in 0..SLOTS {
        let hr = (s as f64 + 0.5) * (day_len_hours / SLOTS as f64);
        let w = sample_at_hour(hr);
        hi = hi.max(w.temp_c);
        lo = lo.min(w.temp_c);
        max_w = max_w.max(w.wind_speed_ms);
        sum_p += w.precip_mm_hr * dt_hr;
        peak_hr_precip = peak_hr_precip.max(w.precip_mm_hr);
        if w.precip_mm_hr >= 0.08 {
            wet_slots += 1;
        }
        sum_c += w.cloud_cover_pct;
        sum_pres += w.pressure_hpa;
        sum_sf += w.snow_frac;
        let rad = w.wind_dir_deg.to_radians();
        dir_x += rad.sin();
        dir_y += rad.cos();
    }

    let mean_c = (sum_c / SLOTS as f32).clamp(0.0, 100.0);
    let mean_sf = (sum_sf / SLOTS as f32).clamp(0.0, 1.0);
    let precip_prob = (((wet_slots as f32 / SLOTS as f32) * 85.0 + (sum_p * 3.5).min(20.0)).round()
        as u8)
        .min(100);
    let (cond, icon) = classify_weather_condition(
        peak_hr_precip,
        mean_sf,
        mean_c * 0.01,
        max_w,
        0.5 * (hi + lo),
        65.0,
    );

    AwxDailyForecast {
        day_offset,
        sim_day,
        high_temp_c: hi,
        low_temp_c: lo,
        precip_prob_pct: precip_prob,
        expected_precip_mm: sum_p,
        snow_frac: mean_sf,
        wind_max_ms: max_w,
        wind_dir_deg: dir_x.atan2(dir_y).to_degrees().rem_euclid(360.0),
        pressure_hpa: sum_pres / SLOTS as f32,
        cloud_pct: mean_c.round() as u8,
        condition: cond.to_owned(),
        icon,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use terranova_climate::{ClimateSimConfig, simulate_annual_climate};
    use terranova_tectonics::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn f16_roundtrip_accuracy() {
        for v in [-240.0_f32, -15.25, -0.05, 0.0, 0.125, 14.75, 1013.25, 8848.0] {
            let h = f32_to_f16_bits(v);
            let r = f16_bits_to_f32(h);
            let tol = (v.abs() * 0.002).max(1e-3);
            assert!((r - v).abs() <= tol, "f16 mismatch for {v}: got {r}");
        }
    }

    #[test]
    fn awx_and_awxm_roundtrip_live_weather_and_forecast() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());
        let sim_cfg = ClimateSimConfig {
            keyframe_count: 6,
            sim_level: 3,
            spinup_years: 0,
            ..Default::default()
        };
        let forcing = ClimateForcingConfig::default();
        let clim = simulate_annual_climate(&mesh, &terrain, &params, &orbit, &forcing, &sim_cfg);

        let tmp = std::env::temp_dir();
        let awx_path = tmp.join("terranova_test.awx");
        let awxm_path = tmp.join("terranova_test.awxm");
        let opts = AwxExportOptions {
            equirect_res: AwxEquirectResolution::Res128,
            ..Default::default()
        };

        export_awx_equirect(
            &awx_path, &mesh, &params, &orbit, &terrain, &clim, &forcing, None, None, None, None,
            None, &opts,
        )
        .expect("export .awx");
        export_awxm_geodesic(
            &awxm_path, &mesh, &params, &orbit, &terrain, &clim, &forcing, None, None, None, None,
            None, &opts,
        )
        .expect("export .awxm");

        let rt_eq = AwxWeatherRuntime::load(&awx_path).expect("load .awx");
        let rt_mesh = AwxWeatherRuntime::load(&awxm_path).expect("load .awxm");
        assert!(!rt_eq.has_geology() && !rt_eq.has_food());
        assert!(!rt_mesh.has_geology() && !rt_mesh.has_food());
        assert!(rt_eq.sample_geology(35.0, -40.0).is_none());
        assert!(rt_mesh.sample_food(35.0, -40.0).is_none());
        assert_eq!(rt_eq.manifest.keyframe_sim_days.len(), 6);
        assert_eq!(rt_mesh.manifest.keyframe_sim_days.len(), 6);

        let s_eq = rt_eq.sample_climate(35.0, -40.0, 90.0);
        let s_mesh = rt_mesh.sample_climate(35.0, -40.0, 90.0);
        assert!(s_eq.pressure_hpa > 500.0 && s_mesh.pressure_hpa > 500.0);
        assert!((s_eq.air_temp_c - s_mesh.air_temp_c).abs() < 6.0);

        let live = rt_mesh.sample_live_weather(35.0, -40.0, 90.0, 14.0, 42);
        assert!(!live.condition.is_empty());
        assert!(live.wind_gust_ms >= live.wind_speed_ms);

        // Verify zero-allocation global map sampler (`sample_live_fast`) returns valid fields
        // and sweeps local diurnal heating across longitudes!
        let fast_eq = rt_eq.sample_live_fast(25.0, 30.0, 90.0, 12.0, 42);
        let fast_mesh = rt_mesh.sample_live_fast(25.0, 30.0, 90.0, 12.0, 42);
        let fast_ann = AwxWeatherRuntime::sample_live_fast_from_annual(
            &params,
            &clim,
            &opts.markov_params,
            25.0,
            30.0,
            90.0,
            12.0,
            42,
        );
        assert!(fast_eq.pressure_hpa > 500.0 && fast_mesh.pressure_hpa > 500.0);
        assert!(fast_eq.wind_gust_ms >= fast_eq.wind_speed_ms);
        assert!(fast_ann.wind_gust_ms >= fast_ann.wind_speed_ms);
        assert!((0.0..=1.0).contains(&fast_mesh.cloud));

        let fc = rt_mesh.sample_forecast(35.0, -40.0, 90.0, 7, 42);
        assert_eq!(fc.len(), 7);
        for d in &fc {
            assert!(d.high_temp_c >= d.low_temp_c);
            assert!(d.precip_prob_pct <= 100);
        }

        let _ = std::fs::remove_file(awx_path);
        let _ = std::fs::remove_file(awxm_path);
    }

    #[test]
    fn awx_and_awxm_optional_geology_and_food_roundtrip() {
        use terranova_climate::{FoodConfig, GeologyConfig, solve_food, solve_geology};

        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());
        let sim_cfg = ClimateSimConfig {
            keyframe_count: 4,
            sim_level: 3,
            spinup_years: 0,
            ..Default::default()
        };
        let forcing = ClimateForcingConfig::default();
        let clim = simulate_annual_climate(&mesh, &terrain, &params, &orbit, &forcing, &sim_cfg);
        let geo = solve_geology(
            &mesh,
            &params,
            &terrain,
            Some(&clim),
            None,
            None,
            None,
            &GeologyConfig::default(),
        );
        let food = solve_food(
            &mesh,
            &params,
            &terrain,
            Some(&clim),
            None,
            None,
            Some(&geo),
            &FoodConfig::default(),
        );

        let tmp = std::env::temp_dir();
        let awx_path = tmp.join("terranova_geo_food_test.awx");
        let awxm_path = tmp.join("terranova_geo_food_test.awxm");
        let opts = AwxExportOptions {
            equirect_res: AwxEquirectResolution::Res128,
            include_geology: true,
            include_food: true,
            ..Default::default()
        };

        export_awx_equirect(
            &awx_path,
            &mesh,
            &params,
            &orbit,
            &terrain,
            &clim,
            &forcing,
            None,
            None,
            None,
            Some(&geo),
            Some(&food),
            &opts,
        )
        .expect("export .awx with geo+food");
        export_awxm_geodesic(
            &awxm_path,
            &mesh,
            &params,
            &orbit,
            &terrain,
            &clim,
            &forcing,
            None,
            None,
            None,
            Some(&geo),
            Some(&food),
            &opts,
        )
        .expect("export .awxm with geo+food");

        for rt in [
            AwxWeatherRuntime::load(&awx_path).expect("load .awx"),
            AwxWeatherRuntime::load(&awxm_path).expect("load .awxm"),
        ] {
            assert!(rt.has_geology() && rt.has_food());
            assert_eq!(rt.manifest.geology_channels.len(), 23);
            assert_eq!(rt.manifest.food_channels.len(), 8);
            assert_eq!(rt.manifest.resource_names.len(), ResourceKind::COUNT);
            assert!(rt.manifest.food_is_water_world);
            assert!(rt.manifest.food_total_people > 0.0);

            let gs = rt.sample_geology(20.0, 15.0).expect("geology sample");
            assert!((0.0..=1.0).contains(&gs.effective_hardness));
            assert!((0.0..=1.0).contains(&gs.bronze_potential));
            for rk in ResourceKind::ALL {
                assert!((0.0..=1.0).contains(&gs.resource(rk)));
            }
            let fs = rt.sample_food(20.0, 15.0).expect("food sample");
            assert!((0.0..=1.0).contains(&fs.soil_fertility));
            assert!((0.0..=1.0).contains(&fs.farmland_suitability));
            assert!(fs.people_per_km2 >= 0.0);
        }

        let _ = std::fs::remove_file(awx_path);
        let _ = std::fs::remove_file(awxm_path);
    }
}
