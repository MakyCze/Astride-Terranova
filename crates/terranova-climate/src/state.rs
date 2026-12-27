//! Annual, Partial-Year & Sub-Daily (`3h`+) climate state, compact quantized keyframes
//! (enabling L5–L10 precalculation), standalone `.tnwx` / embedded weather checkpoints,
//! and continuous spatial + temporal weather sampling.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Lock-free progress & cancellation handle shared between the background climate worker and UI.
#[derive(Debug, Default)]
pub struct ClimateProgressTracker {
    pub steps_done: AtomicU32,
    pub steps_total: AtomicU32,
    pub frames_written: AtomicU32,
    pub frames_total: AtomicU32,
    /// Current simulated day multiplied by 10 (for 0.1-day display precision).
    pub current_day_x10: AtomicU32,
    /// True once spin-up finishes and recording frames begins.
    pub recording_phase: AtomicBool,
    /// Set by UI "Cancel" button to abort long high-res simulations cleanly.
    pub cancel_requested: AtomicBool,
}

impl ClimateProgressTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn request_cancel(&self) {
        self.cancel_requested.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_requested.load(Ordering::Relaxed)
    }

    pub fn fraction(&self) -> f32 {
        let tot = self.steps_total.load(Ordering::Relaxed).max(1);
        let done = self.steps_done.load(Ordering::Relaxed).min(tot);
        done as f32 / tot as f32
    }
}

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::stream::{
    StreamFrameEntry, StreamedClimateReader, decode_keyframe_compressed,
    encode_keyframe_compressed,
};
use rayon::prelude::*;

const TNWX_MAGIC: &[u8; 6] = b"TNWX01";
const TNWX_MAGIC_V2: &[u8; 6] = b"TNWX02";

/// Time-stepping interval for climate & weather simulation (minimum 15-minute sub-daily diurnal!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WeatherTimeInterval {
    /// Evenly spaced full-year samples (`6 / 12 / 24 / 48 / 96 / Custom` per planetary year).
    #[default]
    Seasonal,
    /// Exactly 1 sample per Earth day across the full planetary year (`round(year_length_earth_days)`).
    FullYearDays,
    /// Sample every 3 hours across the entire planetary year (`round(year_length_earth_days * 8)` — disk streaming recommended!).
    FullYear3Hours,
    /// Sample every 15 minutes across the entire planetary year (`round(year_length_earth_days * 96)` — `.tnwxs` disk streaming strongly recommended!).
    FullYear15Minutes,
    /// 15-minute high-frequency diurnal steps across a selectable `Start Day → Stop Day` span.
    Minutes15,
    /// 30-minute high-frequency diurnal steps across a selectable `Start Day → Stop Day` span.
    Minutes30,
    /// 1-hour diurnal steps across a selectable `Start Day → Stop Day` span.
    Hours1,
    /// 3-hour diurnal sub-daily steps across a selectable `Start Day → Stop Day` span.
    Hours3,
    /// 6-hour diurnal steps across a selectable `Start Day → Stop Day` span.
    Hours6,
    /// 12-hour day/night steps across a selectable `Start Day → Stop Day` span.
    Hours12,
    /// 1 Earth-day daily steps across a selectable `Start Day → Stop Day` span.
    Days1,
    /// 5-day synoptic steps across a selectable `Start Day → Stop Day` span.
    Days5,
    /// 10-day decadal steps across a selectable `Start Day → Stop Day` span.
    Days10,
}

impl WeatherTimeInterval {
    pub const ALL: [Self; 13] = [
        Self::Seasonal,
        Self::FullYearDays,
        Self::FullYear3Hours,
        Self::FullYear15Minutes,
        Self::Minutes15,
        Self::Minutes30,
        Self::Hours1,
        Self::Hours3,
        Self::Hours6,
        Self::Hours12,
        Self::Days1,
        Self::Days5,
        Self::Days10,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Seasonal => "Full Year (6/12/24/48/96/Custom)",
            Self::FullYearDays => "Full Year — 1 / Day (Days in Year)",
            Self::FullYear3Hours => "Full Year — Every 3 Hours",
            Self::FullYear15Minutes => "Full Year — Every 15 Minutes",
            Self::Minutes15 => "Partial Span — Every 15 Minutes",
            Self::Minutes30 => "Partial Span — Every 30 Minutes",
            Self::Hours1 => "Partial Span — Every 1 Hour",
            Self::Hours3 => "Partial Span — Every 3 Hours",
            Self::Hours6 => "Partial Span — Every 6 Hours",
            Self::Hours12 => "Partial Span — Every 12 Hours",
            Self::Days1 => "Partial Span — Every 1 Day",
            Self::Days5 => "Partial Span — Every 5 Days",
            Self::Days10 => "Partial Span — Every 10 Days",
        }
    }

    /// True if this mode simulates a periodic full planetary year.
    pub fn is_full_year(self) -> bool {
        matches!(
            self,
            Self::Seasonal | Self::FullYearDays | Self::FullYear3Hours | Self::FullYear15Minutes
        )
    }

    /// Step duration in Earth days for partial-span modes (`None` for full-year modes).
    pub fn step_days(self) -> Option<f64> {
        match self {
            Self::Seasonal
            | Self::FullYearDays
            | Self::FullYear3Hours
            | Self::FullYear15Minutes => None,
            Self::Minutes15 => Some(15.0 / 1440.0),
            Self::Minutes30 => Some(30.0 / 1440.0),
            Self::Hours1 => Some(1.0 / 24.0),
            Self::Hours3 => Some(3.0 / 24.0),
            Self::Hours6 => Some(6.0 / 24.0),
            Self::Hours12 => Some(12.0 / 24.0),
            Self::Days1 => Some(1.0),
            Self::Days5 => Some(5.0),
            Self::Days10 => Some(10.0),
        }
    }

    pub fn is_subdaily(self) -> bool {
        matches!(
            self,
            Self::FullYear3Hours
                | Self::FullYear15Minutes
                | Self::Minutes15
                | Self::Minutes30
                | Self::Hours1
                | Self::Hours3
                | Self::Hours6
                | Self::Hours12
        )
    }
}

/// Controls how high-resolution (`L7–L10`) weather precalculation is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClimateResolutionStrategy {
    /// Runs global atmosphere + ocean GCM at `base_gcm_level` (L5–L7) and then refines
    /// temperature lapse, mountain wind-splitting, Foehn drying, clouds & rain directly on `sim_level` (L5–L10).
    OrographicDownscale { base_gcm_level: u8 },
    /// Runs the full coupled fluid GCM natively on every cell of `sim_level` (L5–L10).
    FullNativeGcm,
}

impl Default for ClimateResolutionStrategy {
    fn default() -> Self {
        Self::OrographicDownscale { base_gcm_level: 4 }
    }
}

/// Selects which compute hardware executes the 5-layer atmospheric & ocean GCM solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ComputeBackend {
    /// Automatically uses the fastest discrete GPU (Vulkan/DX12/Metal) if available, else multi-core CPU.
    #[default]
    Auto,
    /// Forces hardware GPU compute (`wgpu` WGSL compute shaders); falls back to CPU only if unavailable.
    Gpu,
    /// Forces multi-core CPU Rayon execution (useful for reference parity checks or headless CI).
    Cpu,
}

impl ComputeBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (GPU)",
            Self::Gpu => "GPU",
            Self::Cpu => "CPU",
        }
    }
}

/// Configuration for the Milestone 4 coupled 2-layer atmosphere & ocean solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClimateSimConfig {
    /// Compute hardware preference (`Auto`, `Gpu`, or `Cpu`).
    #[serde(default)]
    pub compute_backend: ComputeBackend,
    /// Low-VRAM GPU compute mode: streams only the 2 active seasonal solar bins in VRAM (`~12×` less solar VRAM,
    /// ideal for `L9` or 8 GB GPUs). When `false`, `L4–L8` (and `L9` on 16 GB+ GPUs) keep all 24 bins resident in VRAM.
    #[serde(default)]
    pub low_vram_mode: bool,
    /// Number of evenly spaced seasonal keyframes when `interval == WeatherTimeInterval::Seasonal`.
    pub keyframe_count: usize,
    /// Target geodesic level of the resulting climate dataset (`5..=10`).
    pub sim_level: u8,
    /// Strategy for `L7–L10`: Fast Orographic Downscale from L6/L7 GCM vs. Full Native GCM.
    #[serde(default)]
    pub strategy: ClimateResolutionStrategy,
    /// Time-stepping mode (Seasonal full-year OR Partial-Year / Day-by-Day / 3h Sub-Daily).
    #[serde(default)]
    pub interval: WeatherTimeInterval,
    /// Start simulation day (Earth days, `>= 0.0`) when using partial-year / day-by-day / 3h mode.
    #[serde(default)]
    pub start_day: f64,
    /// Stop simulation day (Earth days, `> start_day`) when using partial-year / day-by-day / 3h mode.
    #[serde(default = "default_end_day")]
    pub end_day: f64,
    /// When continuing from a previous weather state, append new frames to the timeline (true)
    /// or start a fresh timeline initialized from the saved checkpoint (false).
    #[serde(default = "default_true")]
    pub append_when_continuing: bool,
    /// Number of full orbital spin-up years before recording (honored on both full-year and partial cold starts).
    pub spinup_years: u8,
    /// Optional explicit cold-start settling buffer in Earth days (`Some(d)` overrides `spinup_years`,
    /// allowing fractional-year or extra settling buffers like 90d / 180d / 500d!).
    #[serde(default)]
    pub spinup_days_override: Option<f64>,
    /// Optional settling buffer in Earth days when continuing from a saved checkpoint (`0` = immediate;
    /// set e.g. `15..60` days after changing climate sliders or adding forced weather zones!).
    #[serde(default)]
    pub continue_settle_days: f64,
    /// Global temperature offset tuning lever in °C (`-35..=+35`).
    pub global_temp_offset_c: f32,
    /// Multiplier on atmospheric greenhouse optical depth (`0.2..=2.5`).
    pub greenhouse_boost: f32,
    /// Strength of wind-driven ocean heat transport (`0.0..=2.0`).
    pub ocean_heat_transport: f32,
    /// Global atmospheric moisture & evaporation multiplier (`0.1..=2.5`).
    pub moisture_scale: f32,
    /// Orographic uplift, mountain flow-splitting & rain-shadow strength (`0.0..=2.5`).
    pub orographic_strength: f32,
    /// Synoptic storm & Rossby-wave activity (`0.0` = smooth climate mean, `1.0` = Earth-like cyclones/fronts, `2.0` = hyper-stormy).
    #[serde(default = "default_synoptic_activity")]
    pub synoptic_activity: f32,
    /// Multi-year clock offset (in planetary years) for non-looping dynamic temperature sources.
    pub multi_year_offset: f64,
    /// Optional target `.tnwxs` disk path: when set, keyframes stream straight to disk (constant low RAM!)
    /// and playback pulls chunks dynamically via bounded LRU cache!
    #[serde(default)]
    pub stream_to_disk_path: Option<String>,
    /// Maximum decoded frames held in RAM LRU cache when playing back a `.tnwxs` disk stream (`4..=256`).
    #[serde(default = "default_stream_cache_frames")]
    pub stream_cache_frames: usize,
}

fn default_end_day() -> f64 {
    30.0
}
fn default_true() -> bool {
    true
}
fn default_synoptic_activity() -> f32 {
    1.0
}
fn default_stream_cache_frames() -> usize {
    24
}

impl Default for ClimateSimConfig {
    fn default() -> Self {
        Self {
            compute_backend: ComputeBackend::Auto,
            low_vram_mode: false,
            keyframe_count: 12,
            sim_level: 6,
            strategy: ClimateResolutionStrategy::OrographicDownscale { base_gcm_level: 4 },
            interval: WeatherTimeInterval::Seasonal,
            start_day: 0.0,
            end_day: 30.0,
            append_when_continuing: true,
            spinup_years: 2,
            spinup_days_override: None,
            continue_settle_days: 0.0,
            global_temp_offset_c: 0.0,
            greenhouse_boost: 1.0,
            ocean_heat_transport: 1.0,
            moisture_scale: 1.0,
            orographic_strength: 1.0,
            synoptic_activity: 1.0,
            multi_year_offset: 0.0,
            stream_to_disk_path: None,
            stream_cache_frames: 24,
        }
    }
}

impl ClimateSimConfig {
    /// Returns the planned number of output frames for this configuration given the planet's year length.
    /// Uncapped (only minimum bounds enforced) so users can run any temporal resolution or multi-year span.
    pub fn planned_frame_count_for_year(&self, year_length_earth_days: f64) -> usize {
        let yr = year_length_earth_days.max(1.0);
        match self.interval {
            WeatherTimeInterval::Seasonal => self.keyframe_count.max(4),
            WeatherTimeInterval::FullYearDays => (yr.round() as usize).max(4),
            WeatherTimeInterval::FullYear3Hours => ((yr * 8.0).round() as usize).max(8),
            WeatherTimeInterval::FullYear15Minutes => ((yr * 96.0).round() as usize).max(96),
            other => {
                let step_d = other.step_days().unwrap_or(1.0);
                let span = (self.end_day - self.start_day).max(step_d);
                ((span / step_d).ceil() as usize + 1).max(2)
            }
        }
    }

    /// Convenience wrapper assuming Earth-like 365-day year when year length is not passed.
    pub fn planned_frame_count(&self) -> usize {
        self.planned_frame_count_for_year(365.25)
    }

    /// Exact benchmark configuration used to validate the Official Earth Preset
    /// (`L4` 5-layer GCM -> `L6` Orographic Downscale, 12 monthly frames, 2 spin-up years).
    pub fn official_earth_benchmark(world_level: u8) -> Self {
        let sim_level = world_level.clamp(4, 10);
        Self {
            compute_backend: ComputeBackend::Auto,
            low_vram_mode: false,
            keyframe_count: 12,
            sim_level,
            strategy: if sim_level >= 5 {
                ClimateResolutionStrategy::OrographicDownscale { base_gcm_level: 4 }
            } else {
                ClimateResolutionStrategy::FullNativeGcm
            },
            interval: WeatherTimeInterval::Seasonal,
            start_day: 0.0,
            end_day: 30.0,
            append_when_continuing: true,
            spinup_years: 2,
            spinup_days_override: None,
            continue_settle_days: 0.0,
            global_temp_offset_c: 0.0,
            greenhouse_boost: 1.0,
            ocean_heat_transport: 1.0,
            moisture_scale: 1.0,
            orographic_strength: 1.0,
            synoptic_activity: 1.0,
            multi_year_offset: 0.0,
            stream_to_disk_path: None,
            stream_cache_frames: 24,
        }
    }
}

/// Estimates Peak RAM (MB), Disk Archive size (MB, if streamed), planned frame count, and approximate runtime.
pub fn estimate_climate_resources(
    cfg: &ClimateSimConfig,
    world_level: u8,
    year_length_earth_days: f64,
) -> (f32, f32, usize, &'static str) {
    let lvl = cfg.sim_level.clamp(4, 10).min(world_level);
    let cells = GeodesicMesh::expected_cell_count(lvl) as f64;
    let frames = cfg.planned_frame_count_for_year(year_length_earth_days);
    let kf = frames as f64;
    let total_frame_mb = ((cells * 31.0 * kf) / (1024.0 * 1024.0)) as f32;
    let summary_mb = ((cells * 36.0) / (1024.0 * 1024.0)) as f32;
    // Fast-gzip compresses quantized fields to ~38% of raw size on disk
    let disk_mb = total_frame_mb * 0.38 + summary_mb * 0.5;

    let streaming = cfg.stream_to_disk_path.is_some();
    let mut ram_mb = if streaming {
        let cached = (cfg.stream_cache_frames.clamp(4, 256) as f64).min(kf);
        ((cells * 31.0 * cached) / (1024.0 * 1024.0)) as f32 + summary_mb * 1.5
    } else {
        total_frame_mb + summary_mb
    };

    let base_lvl = match cfg.strategy {
        ClimateResolutionStrategy::OrographicDownscale { base_gcm_level } => {
            base_gcm_level.clamp(4, 7).min(lvl)
        }
        ClimateResolutionStrategy::FullNativeGcm => lvl,
    };
    let native = base_lvl == lvl;
    if native && lvl >= 6 {
        // 5-layer prognostic state working buffers (~240 B/cell)
        ram_mb += ((cells * 240.0) / (1024.0 * 1024.0)) as f32;
    }
    let eta = match base_lvl {
        4 => {
            if lvl <= 6 {
                "~1–4s"
            } else if lvl <= 8 {
                "~4–15s"
            } else {
                "~15–70s"
            }
        }
        5 => {
            if lvl <= 7 {
                "~6–18s"
            } else {
                "~20–80s"
            }
        }
        6 => "~30–75s",
        7 => "~4–8 min",
        8 => "~25–45 min",
        9 => "~2.5–5 hr",
        _ => "~18+ hr (or use partial span)",
    };
    (ram_mb, disk_mb, frames, eta)
}

#[inline]
fn quant_i16(v: f32, scale: f32) -> i16 {
    (v * scale).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

#[inline]
fn quant_u16(v: f32, scale: f32) -> u16 {
    (v * scale).round().clamp(0.0, u16::MAX as f32) as u16
}

#[inline]
fn quant_u8_unit(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Complete prognostic 5-layer atmospheric, shallow-water oceanic & cryosphere state
/// at the end of a simulation run, allowing seamless continuation without cold spin-up.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeatherCheckpoint {
    pub gcm_level: u8,
    pub sim_time_days: f64,
    pub t_sea_level: Vec<f32>,
    pub sst: Vec<f32>,
    pub air_temp: Vec<f32>,
    pub humidity: Vec<f32>,
    pub cloud_cover: Vec<[f32; 3]>,
    pub wind_lower: Vec<[f32; 2]>,
    pub wind_upper: Vec<[f32; 2]>,
    pub ocean_vel: Vec<[f32; 2]>,
    pub upwelling_cool: Vec<f32>,
    pub ocean_psi: Vec<f32>,
    pub precip_prev: Vec<f32>,
    /// Prognostic sea-ice thickness in meters (0..5 m).
    #[serde(default)]
    pub sea_ice_m: Vec<f32>,
    /// Prognostic land snowpack / ice-cap water-equivalent depth in meters (0..6 m).
    #[serde(default)]
    pub snow_depth_m: Vec<f32>,
    /// Prognostic 5-layer σ-level winds `u` (True East, m/s).
    #[serde(default)]
    pub sigma_u: Vec<[f32; 5]>,
    /// Prognostic 5-layer σ-level winds `v` (True North, m/s).
    #[serde(default)]
    pub sigma_v: Vec<[f32; 5]>,
    /// Prognostic 5-layer σ-level air temperatures (K).
    #[serde(default)]
    pub sigma_t_k: Vec<[f32; 5]>,
    /// Prognostic sea-level-reduced surface pressure (hPa).
    #[serde(default)]
    pub ps_msl_hpa: Vec<f32>,
    /// Prognostic specific humidity in the 3 tropospheric layers (kg/kg).
    #[serde(default)]
    pub sigma_q: Vec<[f32; 3]>,
    /// Prognostic ocean free-surface / thermocline height anomaly (m).
    #[serde(default)]
    pub ocean_eta: Vec<f32>,
}

/// Compact 31-byte/cell physical atmospheric, oceanic & cryosphere state at a single timestamp.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClimateKeyframe {
    pub year_frac: f64,
    /// Absolute simulation timestamp in Earth days (for partial-year / day-by-day / 3h timelines).
    #[serde(default)]
    pub sim_time_days: f64,
    /// Diurnal local solar clock fraction (`0.0..1.0`) for sub-daily (`3h–12h`) runs.
    #[serde(default)]
    pub day_frac: f64,
    pub air_temp_q: Vec<i16>,
    pub sea_temp_q: Vec<i16>,
    pub pressure_q: Vec<i16>,
    pub wind_lower_q: Vec<[i16; 2]>,
    pub wind_upper_q: Vec<[i16; 2]>,
    pub vertical_w_q: Vec<i16>,
    pub ocean_vel_q: Vec<[i16; 2]>,
    pub precip_q: Vec<u16>,
    pub snow_frac_q: Vec<u8>,
    pub humidity_q: Vec<u8>,
    pub cloud_cover_q: Vec<[u8; 3]>,
    pub insolation_q: Vec<u16>,
    /// Quantized sea-ice thickness (`0..255` -> `0.0..=5.0 m`).
    #[serde(default)]
    pub sea_ice_q: Vec<u8>,
    /// Quantized land snowpack / polar ice-cap depth (`0..255` -> `0.0..=6.0 m` SWE).
    #[serde(default)]
    pub snow_depth_q: Vec<u8>,
}

impl ClimateKeyframe {
    /// Builds a safe zeroed placeholder keyframe for `cell_count` cells (prevents OOB panics if
    /// an archive is empty or an external `.tnwxs` file cannot be read).
    pub fn empty_placeholder(cell_count: usize) -> Self {
        Self {
            year_frac: 0.0,
            sim_time_days: 0.0,
            day_frac: 0.5,
            air_temp_q: vec![0; cell_count],
            sea_temp_q: vec![0; cell_count],
            pressure_q: vec![10_132; cell_count],
            wind_lower_q: vec![[0, 0]; cell_count],
            wind_upper_q: vec![[0, 0]; cell_count],
            vertical_w_q: vec![0; cell_count],
            ocean_vel_q: vec![[0, 0]; cell_count],
            precip_q: vec![0; cell_count],
            snow_frac_q: vec![0; cell_count],
            humidity_q: vec![128; cell_count],
            cloud_cover_q: vec![[0, 0, 0]; cell_count],
            insolation_q: vec![0; cell_count],
            sea_ice_q: vec![0; cell_count],
            snow_depth_q: vec![0; cell_count],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_fields(
        year_frac: f64,
        sim_time_days: f64,
        day_frac: f64,
        air_temp_c: &[f32],
        sea_temp_c: &[f32],
        pressure_hpa: &[f32],
        wind_lower: &[[f32; 2]],
        wind_upper: &[[f32; 2]],
        vertical_w: &[f32],
        ocean_vel: &[[f32; 2]],
        precip_mm_day: &[f32],
        snow_frac: &[f32],
        humidity: &[f32],
        cloud_cover: &[[f32; 3]],
        insolation_net_w_m2: &[f32],
        sea_ice_m: &[f32],
        snow_depth_m: &[f32],
    ) -> Self {
        Self {
            year_frac,
            sim_time_days,
            day_frac,
            air_temp_q: air_temp_c.iter().map(|&v| quant_i16(v, 100.0)).collect(),
            sea_temp_q: sea_temp_c.iter().map(|&v| quant_i16(v, 100.0)).collect(),
            pressure_q: pressure_hpa.iter().map(|&v| quant_i16(v, 10.0)).collect(),
            wind_lower_q: wind_lower
                .iter()
                .map(|&v| [quant_i16(v[0], 100.0), quant_i16(v[1], 100.0)])
                .collect(),
            wind_upper_q: wind_upper
                .iter()
                .map(|&v| [quant_i16(v[0], 100.0), quant_i16(v[1], 100.0)])
                .collect(),
            vertical_w_q: vertical_w.iter().map(|&v| quant_i16(v, 1000.0)).collect(),
            ocean_vel_q: ocean_vel
                .iter()
                .map(|&v| [quant_i16(v[0], 1000.0), quant_i16(v[1], 1000.0)])
                .collect(),
            precip_q: precip_mm_day.iter().map(|&v| quant_u16(v, 100.0)).collect(),
            snow_frac_q: snow_frac.iter().map(|&v| quant_u8_unit(v)).collect(),
            humidity_q: humidity.iter().map(|&v| quant_u8_unit(v)).collect(),
            cloud_cover_q: cloud_cover
                .iter()
                .map(|&c| [quant_u8_unit(c[0]), quant_u8_unit(c[1]), quant_u8_unit(c[2])])
                .collect(),
            insolation_q: insolation_net_w_m2.iter().map(|&v| quant_u16(v, 10.0)).collect(),
            sea_ice_q: sea_ice_m
                .iter()
                .map(|&v| quant_u8_unit(v / 5.0))
                .collect(),
            snow_depth_q: snow_depth_m
                .iter()
                .map(|&v| quant_u8_unit(v / 6.0))
                .collect(),
        }
    }

    #[inline]
    pub fn air_temp_c(&self, i: usize) -> f32 {
        self.air_temp_q[i] as f32 * 0.01
    }
    #[inline]
    pub fn sea_temp_c(&self, i: usize) -> f32 {
        self.sea_temp_q[i] as f32 * 0.01
    }
    #[inline]
    pub fn pressure_hpa(&self, i: usize) -> f32 {
        self.pressure_q[i] as f32 * 0.1
    }
    #[inline]
    pub fn wind_lower(&self, i: usize) -> [f32; 2] {
        let w = self.wind_lower_q[i];
        [w[0] as f32 * 0.01, w[1] as f32 * 0.01]
    }
    #[inline]
    pub fn wind_upper(&self, i: usize) -> [f32; 2] {
        let w = self.wind_upper_q[i];
        [w[0] as f32 * 0.01, w[1] as f32 * 0.01]
    }
    #[inline]
    pub fn vertical_w(&self, i: usize) -> f32 {
        self.vertical_w_q[i] as f32 * 0.001
    }
    #[inline]
    pub fn ocean_vel(&self, i: usize) -> [f32; 2] {
        let v = self.ocean_vel_q[i];
        [v[0] as f32 * 0.001, v[1] as f32 * 0.001]
    }
    #[inline]
    pub fn precip_mm_day(&self, i: usize) -> f32 {
        self.precip_q[i] as f32 * 0.01
    }
    #[inline]
    pub fn snow_frac(&self, i: usize) -> f32 {
        self.snow_frac_q[i] as f32 / 255.0
    }
    #[inline]
    pub fn humidity(&self, i: usize) -> f32 {
        self.humidity_q[i] as f32 / 255.0
    }
    #[inline]
    pub fn cloud_cover(&self, i: usize) -> [f32; 3] {
        let c = self.cloud_cover_q[i];
        [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
    }
    #[inline]
    pub fn insolation_net_w_m2(&self, i: usize) -> f32 {
        self.insolation_q[i] as f32 * 0.1
    }
    #[inline]
    pub fn sea_ice_m(&self, i: usize) -> f32 {
        self.sea_ice_q.get(i).copied().unwrap_or(0) as f32 * (5.0 / 255.0)
    }
    #[inline]
    pub fn snow_depth_m(&self, i: usize) -> f32 {
        self.snow_depth_q.get(i).copied().unwrap_or(0) as f32 * (6.0 / 255.0)
    }
}

/// Serializable standalone `.tnwx` / embedded weather archive containing both the timeline
/// keyframes AND the exact prognostic `WeatherCheckpoint` for continuing simulation later.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedWeatherArchive {
    pub format_version: u32,
    pub mesh_level: u8,
    pub base_gcm_level: u8,
    pub sim_start_day: f64,
    pub sim_end_day: f64,
    pub is_periodic_full_year: bool,
    pub sublimation_warning: bool,
    pub hadley_cells_per_hemisphere: u8,
    pub config: ClimateSimConfig,
    pub keyframes: Vec<ClimateKeyframe>,
    pub checkpoint: Option<WeatherCheckpoint>,
}

/// Interpolated instantaneous weather values sampled at a point on the sphere.
#[derive(Debug, Clone, Copy, Default)]
pub struct InstantWeatherSample {
    pub air_temp_c: f32,
    pub sea_temp_c: f32,
    pub pressure_hpa: f32,
    pub wind_lower: [f32; 2],
    pub wind_upper: [f32; 2],
    pub vertical_w: f32,
    pub ocean_vel: [f32; 2],
    pub precip_mm_day: f32,
    pub snow_frac: f32,
    pub humidity: f32,
    pub cloud_cover: [f32; 3],
    pub insolation_net_w_m2: f32,
    /// Prognostic sea-ice thickness in meters (`0.0..=5.0 m`).
    pub sea_ice_m: f32,
    /// Prognostic land snowpack / polar ice-cap water-equivalent depth in meters (`0.0..=6.0 m`).
    pub snow_depth_m: f32,
}

impl InstantWeatherSample {
    pub fn sea_ice_frac(self) -> f32 {
        (self.sea_ice_m / 0.55).clamp(0.0, 1.0)
    }

    pub fn snow_cover_frac(self) -> f32 {
        (self.snow_depth_m / 0.18).clamp(0.0, 1.0)
    }
    pub fn wind_speed_lower(self) -> f32 {
        (self.wind_lower[0] * self.wind_lower[0] + self.wind_lower[1] * self.wind_lower[1]).sqrt()
    }

    pub fn wind_speed_upper(self) -> f32 {
        (self.wind_upper[0] * self.wind_upper[0] + self.wind_upper[1] * self.wind_upper[1]).sqrt()
    }

    pub fn ocean_speed(self) -> f32 {
        (self.ocean_vel[0] * self.ocean_vel[0] + self.ocean_vel[1] * self.ocean_vel[1]).sqrt()
    }

    pub fn total_cloud(self) -> f32 {
        let clear = (1.0 - self.cloud_cover[0].clamp(0.0, 1.0))
            * (1.0 - self.cloud_cover[1].clamp(0.0, 1.0))
            * (1.0 - self.cloud_cover[2].clamp(0.0, 1.0));
        (1.0 - clear).clamp(0.0, 1.0)
    }
}

/// Complete annual, partial-year, or sub-daily (`3h`+) weather simulation dataset on `sim_mesh` (`L5–L10`),
/// supporting BOTH in-RAM keyframes AND zero-bloat direct-to-disk `.tnwxs` chunked LRU streaming!
#[derive(Debug, Clone)]
pub struct AnnualClimate {
    pub mesh_level: u8,
    pub base_gcm_level: u8,
    pub sim_mesh: Arc<GeodesicMesh>,
    pub sim_land_mask: Vec<bool>,
    pub config: ClimateSimConfig,
    pub sim_start_day: f64,
    pub sim_end_day: f64,
    pub is_periodic_full_year: bool,
    /// In-RAM keyframes (empty when backed by a disk-streamed `.tnwxs` `stream_reader`!).
    pub keyframes: Vec<Arc<ClimateKeyframe>>,
    /// Optional bounded-RAM LRU reader pulling compressed frames on demand from a `.tnwxs` file on disk.
    pub stream_reader: Option<Arc<StreamedClimateReader>>,
    /// Path of the linked `.tnwxs` file on disk (stored as a lightweight link inside `.terranova`!).
    pub stream_file_path: Option<PathBuf>,
    pub checkpoint: Option<WeatherCheckpoint>,

    // Precomputed summary fields on `sim_mesh`
    pub mean_air_temp_c: Vec<f32>,
    pub min_air_temp_c: Vec<f32>,
    pub max_air_temp_c: Vec<f32>,
    pub annual_precip_mm: Vec<f32>,
    pub mean_sst_c: Vec<f32>,
    pub mean_wind_lower: Vec<[f32; 2]>,
    pub mean_ocean_vel: Vec<[f32; 2]>,

    // Global diagnostics
    pub global_mean_temp_c: f32,
    pub global_mean_sst_c: f32,
    pub global_mean_precip_mm_yr: f32,
    pub max_wind_ms: f32,
    pub max_ocean_ms: f32,
    pub sublimation_warning: bool,
    pub hadley_cells_per_hemisphere: u8,
}

impl AnnualClimate {
    /// Total number of recorded frames (whether stored in RAM or indexed on disk in `.tnwxs`).
    #[inline]
    pub fn frame_count(&self) -> usize {
        if let Some(ref r) = self.stream_reader {
            r.frame_count()
        } else {
            self.keyframes.len()
        }
    }

    /// True if frames are streamed lazily from a `.tnwxs` file on disk via bounded LRU cache.
    #[inline]
    pub fn is_disk_streamed(&self) -> bool {
        self.stream_reader.is_some()
    }

    /// True if this climate dataset spans a full planetary year and is valid for annual
    /// Hydrology, SIA Glaciers, Biomes, Realism Scorecard, and Annual Climographs.
    #[inline]
    pub fn covers_full_year(&self, year_length_earth_days: f64) -> bool {
        if self.frame_count() == 0 {
            return false;
        }
        if self.is_periodic_full_year {
            return true;
        }
        let yr = year_length_earth_days.max(1.0);
        let span = (self.sim_end_day - self.sim_start_day).max(0.0);
        self.frame_count() >= 4 && span >= yr * 0.995
    }

    /// Remaining simulated Earth days needed for an in-progress partial simulation to complete
    /// one full planetary year (`0.0` if already full-year).
    #[inline]
    pub fn remaining_days_to_full_year(&self, year_length_earth_days: f64) -> f64 {
        if self.is_periodic_full_year {
            return 0.0;
        }
        let yr = year_length_earth_days.max(1.0);
        let span = (self.sim_end_day - self.sim_start_day).max(0.0);
        (yr - span).max(0.0)
    }

    /// When a non-periodic partial/continued simulation reaches or crosses `1.0` full planetary year,
    /// splits it cleanly into:
    /// - `completed_year`: exact 1-year periodic `AnnualClimate` covering `[sim_start_day .. sim_start_day + yr]`
    ///   (ready for Hydrology, Glaciers, Biomes, and Annual Climographs), and
    /// - `overflow_next_year`: optional `AnnualClimate` containing any extra frames simulated past
    ///   `sim_start_day + yr` (counted toward the next year, with the live continuation checkpoint!).
    ///
    /// Returns `None` if this simulation has not yet reached a full planetary year or is already periodic.
    pub fn split_completed_year(
        &self,
        year_length_earth_days: f64,
        params: &PlanetParams,
    ) -> Option<(AnnualClimate, Option<AnnualClimate>)> {
        let yr = year_length_earth_days.max(1.0);
        if self.is_periodic_full_year || !self.covers_full_year(yr) {
            return None;
        }
        let n_fr = self.frame_count();
        let cutoff_day = self.sim_start_day + yr;
        let avg_step_d = ((self.sim_end_day - self.sim_start_day) / (n_fr.saturating_sub(1).max(1)) as f64)
            .max(1.0 / 96.0);
        let has_overflow = self.sim_end_day > cutoff_day + avg_step_d * 0.45;

        // Disk-streamed `.tnwxs`: extract a compact 24-frame representative annual summary from
        // the exact first planetary year `[sim_start_day .. cutoff_day]` so Hydrology/Biomes work
        // with zero RAM bloat, while extracting only true post-cutoff frames into overflow!
        if self.is_disk_streamed() {
            let n_rep = n_fr.clamp(4, 24);
            let mut rep_kfs = Vec::with_capacity(n_rep);
            for k in 0..n_rep {
                let target_d = self.sim_start_day + (k as f64 / n_rep as f64) * yr;
                let (i0, _, _) = self.keyframe_blend_at_day(target_d);
                let mut kf = (*self.get_frame_arc(i0)).clone();
                kf.year_frac = (target_d / yr).rem_euclid(1.0);
                rep_kfs.push(kf);
            }
            rep_kfs.sort_by(|a, b| a.year_frac.total_cmp(&b.year_frac));
            let annual = crate::atmosphere::finalize_annual_climate(
                self.sim_mesh.clone(),
                self.sim_land_mask.clone(),
                self.base_gcm_level,
                params,
                &self.config,
                0.0,
                yr,
                true,
                rep_kfs,
                if has_overflow { None } else { self.checkpoint.clone() },
                self.sublimation_warning,
                self.hadley_cells_per_hemisphere,
            );
            let overflow = if has_overflow {
                let mut ov_indices = Vec::new();
                for idx in 0..n_fr {
                    if self.frame_timestamp(idx).1 >= cutoff_day - avg_step_d * 0.25 {
                        ov_indices.push(idx);
                    }
                }
                if ov_indices.len() >= 2 {
                    let cap = 512usize;
                    let sampled: Vec<ClimateKeyframe> = if ov_indices.len() <= cap {
                        ov_indices.iter().map(|&idx| (*self.get_frame_arc(idx)).clone()).collect()
                    } else {
                        (0..cap)
                            .map(|k| {
                                let pos = (k * (ov_indices.len() - 1)) / (cap - 1);
                                (*self.get_frame_arc(ov_indices[pos])).clone()
                            })
                            .collect()
                    };
                    let ov_start = sampled.first().map(|k| k.sim_time_days).unwrap_or(cutoff_day);
                    let ov_end = sampled.last().map(|k| k.sim_time_days).unwrap_or(self.sim_end_day);
                    Some(crate::atmosphere::finalize_annual_climate(
                        self.sim_mesh.clone(),
                        self.sim_land_mask.clone(),
                        self.base_gcm_level,
                        params,
                        &self.config,
                        ov_start,
                        ov_end,
                        false,
                        sampled,
                        self.checkpoint.clone(),
                        self.sublimation_warning,
                        self.hadley_cells_per_hemisphere,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            return Some((annual, overflow));
        }

        // In-RAM keyframes: split cleanly into exact 1-year periodic keyframes + optional Year-2 overflow!
        let mut year_kfs: Vec<ClimateKeyframe> = Vec::new();
        let mut overflow_kfs: Vec<ClimateKeyframe> = Vec::new();

        for kf_arc in &self.keyframes {
            let t = kf_arc.sim_time_days;
            if t < cutoff_day - avg_step_d * 0.25 {
                year_kfs.push((**kf_arc).clone());
            } else if t <= cutoff_day + avg_step_d * 0.25 {
                // Boundary frame right at +1.0 year: starts Year 2 if overflow exists; otherwise
                // omitted from periodic wrap if we already have >=4 frames so Year 0 == Year 1 cleanly.
                if has_overflow {
                    overflow_kfs.push((**kf_arc).clone());
                } else if year_kfs.len() < 4 {
                    year_kfs.push((**kf_arc).clone());
                }
            } else {
                overflow_kfs.push((**kf_arc).clone());
            }
        }
        if year_kfs.len() < 2 {
            return None;
        }
        // Sort/rotate periodic keyframes by `year_frac` (0..1) and anchor periodic span to `[0.0 .. yr]`
        // so seasonal playback, climographs, and `day_at_phase(0.0)` align cleanly with `year_frac = 0.0`!
        year_kfs.sort_by(|a, b| a.year_frac.total_cmp(&b.year_frac));

        let annual = crate::atmosphere::finalize_annual_climate(
            self.sim_mesh.clone(),
            self.sim_land_mask.clone(),
            self.base_gcm_level,
            params,
            &self.config,
            0.0,
            yr,
            true,
            year_kfs,
            if overflow_kfs.len() >= 2 {
                None
            } else {
                self.checkpoint.clone()
            },
            self.sublimation_warning,
            self.hadley_cells_per_hemisphere,
        );

        let overflow = if overflow_kfs.len() >= 2 {
            let ov_start = overflow_kfs.first().map(|k| k.sim_time_days).unwrap_or(cutoff_day);
            let ov_end = overflow_kfs.last().map(|k| k.sim_time_days).unwrap_or(self.sim_end_day);
            Some(crate::atmosphere::finalize_annual_climate(
                self.sim_mesh.clone(),
                self.sim_land_mask.clone(),
                self.base_gcm_level,
                params,
                &self.config,
                ov_start,
                ov_end,
                false,
                overflow_kfs,
                self.checkpoint.clone(),
                self.sublimation_warning,
                self.hadley_cells_per_hemisphere,
            ))
        } else {
            None
        };

        Some((annual, overflow))
    }

    /// Returns `(year_frac, sim_time_days, day_frac)` for frame `idx` without decoding frame data!
    #[inline]
    pub fn frame_timestamp(&self, idx: usize) -> (f64, f64, f64) {
        if let Some(ref r) = self.stream_reader {
            if let Some(e) = r.frame_index.get(idx).or_else(|| r.frame_index.last()) {
                return (e.year_frac, e.sim_time_days, e.day_frac);
            }
            return (0.0, self.sim_start_day, 0.0);
        }
        if let Some(kf) = self.keyframes.get(idx).or_else(|| self.keyframes.last()) {
            (kf.year_frac, kf.sim_time_days, kf.day_frac)
        } else {
            (0.0, self.sim_start_day, 0.0)
        }
    }

    /// Releases any open `.tnwxs` OS file handle so Windows can safely replace the file in-place.
    pub fn release_stream_handle(&self) {
        if let Some(ref r) = self.stream_reader {
            r.release_file_handle();
        }
    }

    /// Retrieves frame `idx` as an `Arc<ClimateKeyframe>` (instant in RAM or O(1) LRU seek from disk).
    #[inline]
    pub fn get_frame_arc(&self, idx: usize) -> Arc<ClimateKeyframe> {
        if let Some(ref r) = self.stream_reader {
            if let Ok(arc) = r.get_frame(idx) {
                return arc;
            }
        }
        if self.keyframes.is_empty() {
            return Arc::new(ClimateKeyframe::empty_placeholder(self.sim_mesh.cell_count()));
        }
        let clamped = idx.min(self.keyframes.len() - 1);
        self.keyframes[clamped].clone()
    }

    /// Resolves the bracketing `(frame_0, frame_1, t)` ONCE before tight parallel render loops
    /// so sampling 500k+ pixels touches the disk LRU cache at most twice with zero lock contention!
    #[inline]
    pub fn resolve_frame_pair(
        &self,
        phase_01: f64,
    ) -> (Arc<ClimateKeyframe>, Arc<ClimateKeyframe>, f32) {
        let (k0, k1, t) = self.keyframe_blend(phase_01);
        let a = self.get_frame_arc(k0);
        let b = if k1 == k0 {
            a.clone()
        } else {
            self.get_frame_arc(k1)
        };
        (a, b, t)
    }

    /// Evaluates one cell directly from a single keyframe (lock-free!).
    #[inline]
    pub fn sample_single_cell(a: &ClimateKeyframe, cell: usize) -> InstantWeatherSample {
        InstantWeatherSample {
            air_temp_c: a.air_temp_c(cell),
            sea_temp_c: a.sea_temp_c(cell),
            pressure_hpa: a.pressure_hpa(cell),
            wind_lower: a.wind_lower(cell),
            wind_upper: a.wind_upper(cell),
            vertical_w: a.vertical_w(cell),
            ocean_vel: a.ocean_vel(cell),
            precip_mm_day: a.precip_mm_day(cell),
            snow_frac: a.snow_frac(cell),
            humidity: a.humidity(cell),
            cloud_cover: a.cloud_cover(cell),
            insolation_net_w_m2: a.insolation_net_w_m2(cell),
            sea_ice_m: a.sea_ice_m(cell),
            snow_depth_m: a.snow_depth_m(cell),
        }
    }

    /// Evaluates barycentric cloud cover, precipitation, and snow fraction from a single keyframe
    /// at an arbitrary unit direction (used for domain-warped dual-advected cloud compositing!).
    #[inline]
    pub fn sample_clouds_single_unit(
        &self,
        a: &ClimateKeyframe,
        pos_unit: DVec3,
    ) -> ([f32; 3], f32, f32) {
        let (tri, w) = self.sim_mesh.locate_barycentric(pos_unit);
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let w0 = w[0] as f32;
        let w1 = w[1] as f32;
        let w2 = w[2] as f32;
        let c0 = a.cloud_cover(i0);
        let c1 = a.cloud_cover(i1);
        let c2 = a.cloud_cover(i2);
        let cc = [
            c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
            c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
            c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
        ];
        let pr = a.precip_mm_day(i0) * w0 + a.precip_mm_day(i1) * w1 + a.precip_mm_day(i2) * w2;
        let sf = a.snow_frac(i0) * w0 + a.snow_frac(i1) * w1 + a.snow_frac(i2) * w2;
        (cc, pr, sf)
    }

    /// Evaluates one cell directly from a pre-resolved `(a, b, t)` keyframe pair (lock-free!).
    #[inline]
    pub fn sample_pair_cell(
        a: &ClimateKeyframe,
        b: &ClimateKeyframe,
        t: f32,
        cell: usize,
    ) -> InstantWeatherSample {
        let lerp = |x: f32, y: f32| x + (y - x) * t;
        let lerp2 = |x: [f32; 2], y: [f32; 2]| [lerp(x[0], y[0]), lerp(x[1], y[1])];
        let lerp3 =
            |x: [f32; 3], y: [f32; 3]| [lerp(x[0], y[0]), lerp(x[1], y[1]), lerp(x[2], y[2])];

        InstantWeatherSample {
            air_temp_c: lerp(a.air_temp_c(cell), b.air_temp_c(cell)),
            sea_temp_c: lerp(a.sea_temp_c(cell), b.sea_temp_c(cell)),
            pressure_hpa: lerp(a.pressure_hpa(cell), b.pressure_hpa(cell)),
            wind_lower: lerp2(a.wind_lower(cell), b.wind_lower(cell)),
            wind_upper: lerp2(a.wind_upper(cell), b.wind_upper(cell)),
            vertical_w: lerp(a.vertical_w(cell), b.vertical_w(cell)),
            ocean_vel: lerp2(a.ocean_vel(cell), b.ocean_vel(cell)),
            precip_mm_day: lerp(a.precip_mm_day(cell), b.precip_mm_day(cell)),
            snow_frac: lerp(a.snow_frac(cell), b.snow_frac(cell)),
            humidity: lerp(a.humidity(cell), b.humidity(cell)),
            cloud_cover: lerp3(a.cloud_cover(cell), b.cloud_cover(cell)),
            insolation_net_w_m2: lerp(a.insolation_net_w_m2(cell), b.insolation_net_w_m2(cell)),
            sea_ice_m: lerp(a.sea_ice_m(cell), b.sea_ice_m(cell)),
            snow_depth_m: lerp(a.snow_depth_m(cell), b.snow_depth_m(cell)),
        }
    }

    /// Evaluates barycentric weather directly from a pre-resolved `(a, b, t)` keyframe pair (lock-free!).
    pub fn sample_pair_unit(
        &self,
        a: &ClimateKeyframe,
        b: &ClimateKeyframe,
        t: f32,
        pos_unit: DVec3,
    ) -> InstantWeatherSample {
        let (tri, w) = self.sim_mesh.locate_barycentric(pos_unit);
        let s0 = Self::sample_pair_cell(a, b, t, tri[0] as usize);
        let s1 = Self::sample_pair_cell(a, b, t, tri[1] as usize);
        let s2 = Self::sample_pair_cell(a, b, t, tri[2] as usize);
        let w0 = w[0] as f32;
        let w1 = w[1] as f32;
        let w2 = w[2] as f32;
        let mix = |x: f32, y: f32, z: f32| x * w0 + y * w1 + z * w2;
        let mix2 = |x: [f32; 2], y: [f32; 2], z: [f32; 2]| {
            [mix(x[0], y[0], z[0]), mix(x[1], y[1], z[1])]
        };
        let mix3 = |x: [f32; 3], y: [f32; 3], z: [f32; 3]| {
            [
                mix(x[0], y[0], z[0]),
                mix(x[1], y[1], z[1]),
                mix(x[2], y[2], z[2]),
            ]
        };

        InstantWeatherSample {
            air_temp_c: mix(s0.air_temp_c, s1.air_temp_c, s2.air_temp_c),
            sea_temp_c: mix(s0.sea_temp_c, s1.sea_temp_c, s2.sea_temp_c),
            pressure_hpa: mix(s0.pressure_hpa, s1.pressure_hpa, s2.pressure_hpa),
            wind_lower: mix2(s0.wind_lower, s1.wind_lower, s2.wind_lower),
            wind_upper: mix2(s0.wind_upper, s1.wind_upper, s2.wind_upper),
            vertical_w: mix(s0.vertical_w, s1.vertical_w, s2.vertical_w),
            ocean_vel: mix2(s0.ocean_vel, s1.ocean_vel, s2.ocean_vel),
            precip_mm_day: mix(s0.precip_mm_day, s1.precip_mm_day, s2.precip_mm_day),
            snow_frac: mix(s0.snow_frac, s1.snow_frac, s2.snow_frac),
            humidity: mix(s0.humidity, s1.humidity, s2.humidity),
            cloud_cover: mix3(s0.cloud_cover, s1.cloud_cover, s2.cloud_cover),
            insolation_net_w_m2: mix(
                s0.insolation_net_w_m2,
                s1.insolation_net_w_m2,
                s2.insolation_net_w_m2,
            ),
            sea_ice_m: mix(s0.sea_ice_m, s1.sea_ice_m, s2.sea_ice_m),
            snow_depth_m: mix(s0.snow_depth_m, s1.snow_depth_m, s2.snow_depth_m),
        }
    }

    /// Returns the simulated Earth-day timestamp corresponding to normalized timeline phase `phase_01 in [0, 1]`.
    #[inline]
    pub fn day_at_phase(&self, phase_01: f64) -> f64 {
        let span = (self.sim_end_day - self.sim_start_day).max(1e-6);
        if self.is_periodic_full_year {
            self.sim_start_day + phase_01.rem_euclid(1.0) * span
        } else {
            self.sim_start_day + phase_01.clamp(0.0, 1.0) * span
        }
    }

    /// Returns the normalized timeline phase `phase_01 in [0, 1]` corresponding to frame index `idx`.
    #[inline]
    pub fn frame_phase_01(&self, idx: usize) -> f64 {
        let n = self.frame_count();
        if n <= 1 {
            return 0.0;
        }
        let clamped = idx.min(n - 1);
        if self.is_periodic_full_year {
            self.frame_timestamp(clamped).0.rem_euclid(1.0)
        } else {
            let span = (self.sim_end_day - self.sim_start_day).max(1e-6);
            let d = self.frame_timestamp(clamped).1;
            ((d - self.sim_start_day) / span).clamp(0.0, 1.0)
        }
    }

    /// Returns bracketing keyframe indices `(k0, k1)` and linear blend weight `t in [0, 1]`
    /// for normalized timeline phase `phase_01 in [0, 1]` (or periodic `year_frac` for full-year runs).
    /// Both periodic and non-periodic timelines use exact `O(log N)` binary search on real timestamps
    /// so uniform AND mixed-interval timelines scrub smoothly at true physical time!
    #[inline]
    pub fn keyframe_blend(&self, phase_01: f64) -> (usize, usize, f32) {
        let n = self.frame_count();
        if n <= 1 {
            return (0, 0, 0.0);
        }
        if self.is_periodic_full_year {
            let yf = phase_01.rem_euclid(1.0);
            let t0 = self.frame_timestamp(0).0.rem_euclid(1.0);
            let t_last = self.frame_timestamp(n - 1).0.rem_euclid(1.0);
            if yf < t0 || yf >= t_last {
                let span = (1.0 - t_last + t0).max(1e-9);
                let dist = if yf >= t_last {
                    yf - t_last
                } else {
                    (1.0 - t_last) + yf
                };
                return (n - 1, 0, (dist / span).clamp(0.0, 1.0) as f32);
            }
            let mut lo = 0usize;
            let mut hi = n - 1;
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if self.frame_timestamp(mid).0.rem_euclid(1.0) <= yf {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let ta = self.frame_timestamp(lo).0.rem_euclid(1.0);
            let tb = self.frame_timestamp(hi).0.rem_euclid(1.0);
            let t = if tb > ta + 1e-9 {
                ((yf - ta) / (tb - ta)).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            (lo, hi, t)
        } else {
            let target_day = self.day_at_phase(phase_01);
            self.keyframe_blend_at_day(target_day)
        }
    }

    /// Returns bracketing keyframe indices & blend weight for a specific Earth-day timestamp `sim_day`
    /// via exact `O(log N)` binary search over recorded frame timestamps (handles mixed coarse+fine runs!).
    #[inline]
    pub fn keyframe_blend_at_day(&self, sim_day: f64) -> (usize, usize, f32) {
        let n = self.frame_count();
        if n <= 1 {
            return (0, 0, 0.0);
        }
        if self.is_periodic_full_year {
            let span = (self.sim_end_day - self.sim_start_day).max(1e-6);
            let phase = ((sim_day - self.sim_start_day) / span).rem_euclid(1.0);
            return self.keyframe_blend(phase);
        }
        let t_first = self.frame_timestamp(0).1;
        let t_last = self.frame_timestamp(n - 1).1;
        if sim_day <= t_first {
            return (0, 0, 0.0);
        }
        if sim_day >= t_last {
            return (n - 1, n - 1, 0.0);
        }
        // Binary search for largest `lo` with `frame_timestamp(lo).1 <= sim_day`
        let mut lo = 0usize;
        let mut hi = n - 1;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if self.frame_timestamp(mid).1 <= sim_day {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let d0 = self.frame_timestamp(lo).1;
        let d1 = self.frame_timestamp(hi).1;
        let dt = (d1 - d0).max(1e-9);
        let frac = ((sim_day - d0) / dt).clamp(0.0, 1.0) as f32;
        (lo, hi, frac)
    }

    /// Samples time-interpolated weather at a specific cell index of `sim_mesh`.
    #[inline]
    pub fn sample_sim_cell(&self, cell: usize, phase_01: f64) -> InstantWeatherSample {
        let (a, b, t) = self.resolve_frame_pair(phase_01);
        Self::sample_pair_cell(&a, &b, t, cell)
    }

    /// Smoothly barycentrically samples weather at any unit-sphere direction and timeline phase.
    pub fn sample_unit(&self, pos_unit: DVec3, phase_01: f64) -> InstantWeatherSample {
        let (a, b, t) = self.resolve_frame_pair(phase_01);
        self.sample_pair_unit(&a, &b, t, pos_unit)
    }

    /// Serializes an in-RAM weather timeline + resumable checkpoint into fast parallel binary
    /// `TNWX02` bytes (reuses the compact binary keyframe codec across all CPU cores — ~15–30×
    /// faster than legacy JSON `TNWX01`).
    /// (Returns `Err` if backed by a huge disk stream — save the linked `.tnwxs` path instead!)
    pub fn to_archive_bytes(&self) -> Result<Vec<u8>, String> {
        if self.is_disk_streamed() {
            return Err("Disk-streamed weather (.tnwxs) is linked externally rather than embedded".to_owned());
        }
        #[derive(Serialize)]
        struct WeatherMetaV2<'a> {
            format_version: u32,
            mesh_level: u8,
            base_gcm_level: u8,
            sim_start_day: f64,
            sim_end_day: f64,
            is_periodic_full_year: bool,
            sublimation_warning: bool,
            hadley_cells_per_hemisphere: u8,
            config: &'a ClimateSimConfig,
            checkpoint: &'a Option<WeatherCheckpoint>,
        }

        let meta = WeatherMetaV2 {
            format_version: 2,
            mesh_level: self.mesh_level,
            base_gcm_level: self.base_gcm_level,
            sim_start_day: self.sim_start_day,
            sim_end_day: self.sim_end_day,
            is_periodic_full_year: self.is_periodic_full_year,
            sublimation_warning: self.sublimation_warning,
            hadley_cells_per_hemisphere: self.hadley_cells_per_hemisphere,
            config: &self.config,
            checkpoint: &self.checkpoint,
        };
        let meta_json = serde_json::to_vec(&meta)
            .map_err(|e| format!("Failed to serialize weather metadata: {e}"))?;
        let mut meta_gz = GzEncoder::new(Vec::with_capacity(meta_json.len() / 2 + 64), Compression::fast());
        meta_gz
            .write_all(&meta_json)
            .map_err(|e| format!("Failed to compress weather metadata: {e}"))?;
        let meta_gz = meta_gz
            .finish()
            .map_err(|e| format!("Failed to finish weather metadata compression: {e}"))?;

        // Parallel binary encoding + fast-gzip of all keyframes across all CPU cores!
        let encoded_frames: Vec<Vec<u8>> = self
            .keyframes
            .par_iter()
            .map(|kf| encode_keyframe_compressed(kf))
            .collect::<Result<Vec<_>, _>>()?;

        let total_frame_bytes: usize = encoded_frames.iter().map(|b| 4 + b.len()).sum();
        let mut out = Vec::with_capacity(
            TNWX_MAGIC_V2.len() + 8 + meta_gz.len() + 4 + total_frame_bytes,
        );
        out.extend_from_slice(TNWX_MAGIC_V2);
        out.extend_from_slice(&(meta_gz.len() as u64).to_le_bytes());
        out.extend_from_slice(&meta_gz);
        out.extend_from_slice(&(encoded_frames.len() as u32).to_le_bytes());
        for frame in &encoded_frames {
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(frame);
        }
        Ok(out)
    }

    /// Loads either a compact `.tnwx` archive OR an indexed disk-streamed `.tnwxs` archive seamlessly!
    pub fn load_weather_file_auto(
        path: &Path,
        world_mesh: &GeodesicMesh,
        world_terrain: &PlanetTerrain,
        params: &PlanetParams,
    ) -> Result<Self, String> {
        let mut f = File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
        let mut hdr = [0u8; 8];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("Failed to read header of '{}': {e}", path.display()))?;
        drop(f);
        if &hdr == b"TNWXS002" || &hdr == b"TNWXS003" {
            StreamedClimateReader::load_streamed_climate_file(path, world_mesh, world_terrain, params)
        } else {
            Self::load_tnwx_file(path, world_mesh, world_terrain, params)
        }
    }

    /// Helper for unused import silencing if needed
    pub fn stream_frame_index(&self) -> Option<&[StreamFrameEntry]> {
        self.stream_reader.as_ref().map(|r| r.frame_index.as_slice())
    }

    /// Reconstructs a full live `AnnualClimate` + resumable checkpoint from `.tnwx` bytes
    /// (supports both fast parallel binary `TNWX02` and legacy gzip-JSON `TNWX01`).
    pub fn from_archive_bytes(
        bytes: &[u8],
        world_mesh: &GeodesicMesh,
        world_terrain: &PlanetTerrain,
        params: &PlanetParams,
    ) -> Result<Self, String> {
        if bytes.len() < TNWX_MAGIC.len() {
            return Err("Invalid .tnwx weather checkpoint header".to_owned());
        }

        let arch: SavedWeatherArchive = if &bytes[..TNWX_MAGIC_V2.len()] == TNWX_MAGIC_V2 {
            #[derive(Deserialize)]
            struct WeatherMetaV2Owned {
                format_version: u32,
                mesh_level: u8,
                base_gcm_level: u8,
                sim_start_day: f64,
                sim_end_day: f64,
                is_periodic_full_year: bool,
                #[serde(default)]
                sublimation_warning: bool,
                #[serde(default)]
                hadley_cells_per_hemisphere: u8,
                config: ClimateSimConfig,
                checkpoint: Option<WeatherCheckpoint>,
            }
            let mut pos = TNWX_MAGIC_V2.len();
            if pos + 8 > bytes.len() {
                return Err("Truncated TNWX02 metadata length".to_owned());
            }
            let meta_len = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if pos + meta_len + 4 > bytes.len() {
                return Err("Truncated TNWX02 metadata payload".to_owned());
            }
            let mut dec = GzDecoder::new(&bytes[pos..pos + meta_len]);
            let mut meta_json = Vec::new();
            dec.read_to_end(&mut meta_json)
                .map_err(|e| format!("Failed to decompress TNWX02 metadata: {e}"))?;
            let meta: WeatherMetaV2Owned = serde_json::from_slice(&meta_json)
                .map_err(|e| format!("Failed to parse TNWX02 metadata: {e}"))?;
            pos += meta_len;

            let frame_count =
                u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut frame_slices = Vec::with_capacity(frame_count);
            for _ in 0..frame_count {
                if pos + 4 > bytes.len() {
                    return Err("Truncated TNWX02 frame header".to_owned());
                }
                let flen =
                    u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + flen > bytes.len() {
                    return Err("Truncated TNWX02 frame payload".to_owned());
                }
                frame_slices.push(&bytes[pos..pos + flen]);
                pos += flen;
            }
            let keyframes: Vec<ClimateKeyframe> = frame_slices
                .par_iter()
                .map(|sl| decode_keyframe_compressed(sl))
                .collect::<Result<Vec<_>, _>>()?;

            SavedWeatherArchive {
                format_version: meta.format_version,
                mesh_level: meta.mesh_level,
                base_gcm_level: meta.base_gcm_level,
                sim_start_day: meta.sim_start_day,
                sim_end_day: meta.sim_end_day,
                is_periodic_full_year: meta.is_periodic_full_year,
                sublimation_warning: meta.sublimation_warning,
                hadley_cells_per_hemisphere: meta.hadley_cells_per_hemisphere,
                config: meta.config,
                keyframes,
                checkpoint: meta.checkpoint,
            }
        } else if &bytes[..TNWX_MAGIC.len()] == TNWX_MAGIC {
            let mut dec = GzDecoder::new(&bytes[TNWX_MAGIC.len()..]);
            let mut json = Vec::new();
            dec.read_to_end(&mut json)
                .map_err(|e| format!("Failed to decompress weather archive: {e}"))?;
            serde_json::from_slice(&json)
                .map_err(|e| format!("Failed to parse weather archive JSON: {e}"))?
        } else {
            return Err("Invalid .tnwx weather checkpoint header".to_owned());
        };
        if arch.keyframes.is_empty() {
            return Err("Weather archive contains zero keyframes".to_owned());
        }

        let sim_mesh = if arch.mesh_level == world_mesh.level {
            Arc::new(world_mesh.clone())
        } else {
            Arc::new(GeodesicMesh::build(arch.mesh_level.clamp(3, 10)))
        };
        let n = sim_mesh.cell_count();
        if arch.keyframes[0].air_temp_q.len() != n {
            return Err("Weather archive cell count does not match geodesic mesh level".to_owned());
        }
        let sim_land_mask = if sim_mesh.level == world_mesh.level {
            world_terrain.land_mask.clone()
        } else {
            world_terrain
                .resample_to_mesh(world_mesh, &sim_mesh, params.sea_level_m as f32)
                .land_mask
        };

        Ok(crate::atmosphere::finalize_annual_climate(
            sim_mesh,
            sim_land_mask,
            arch.base_gcm_level,
            params,
            &arch.config,
            arch.sim_start_day,
            arch.sim_end_day,
            arch.is_periodic_full_year,
            arch.keyframes,
            arch.checkpoint,
            arch.sublimation_warning,
            arch.hadley_cells_per_hemisphere,
        ))
    }

    pub fn save_tnwx_file(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_archive_bytes()?;
        let mut f = File::create(path)
            .map_err(|e| format!("Failed to create '{}': {e}", path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
    }

    pub fn load_tnwx_file(
        path: &Path,
        world_mesh: &GeodesicMesh,
        world_terrain: &PlanetTerrain,
        params: &PlanetParams,
    ) -> Result<Self, String> {
        let mut f = File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        Self::from_archive_bytes(&bytes, world_mesh, world_terrain, params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

    #[test]
    fn partial_year_isolation_and_overflow_split_at_year_threshold() {
        let mesh = Arc::new(GeodesicMesh::build(2));
        let n = mesh.cell_count();
        let params = PlanetParams::earth_official();
        let yr = params.year_length_earth_days;
        let terrain = PlanetTerrain::new_ocean(&mesh, -2500.0);
        let cfg = ClimateSimConfig {
            sim_level: 2,
            interval: WeatherTimeInterval::Days10,
            start_day: 0.0,
            end_day: 420.0,
            ..Default::default()
        };

        let make_kf = |day: f64| {
            ClimateKeyframe::from_f32_fields(
                (day / yr).rem_euclid(1.0),
                day,
                0.5,
                &vec![15.0; n],
                &vec![16.0; n],
                &vec![1013.0; n],
                &vec![[2.0, 0.0]; n],
                &vec![[10.0, 0.0]; n],
                &vec![0.0; n],
                &vec![[0.1, 0.0]; n],
                &vec![2.5; n],
                &vec![0.0; n],
                &vec![0.6; n],
                &vec![[0.2, 0.2, 0.1]; n],
                &vec![250.0; n],
                &vec![0.0; n],
                &vec![0.0; n],
            )
        };

        // 1. Strictly partial (0..120 days): must NOT be treated as full year!
        let part_kfs: Vec<_> = (0..=12).map(|k| make_kf(k as f64 * 10.0)).collect();
        let partial = crate::atmosphere::finalize_annual_climate(
            mesh.clone(),
            terrain.land_mask.clone(),
            2,
            &params,
            &cfg,
            0.0,
            120.0,
            false,
            part_kfs,
            None,
            false,
            3,
        );
        assert!(!partial.covers_full_year(yr));
        assert!((partial.remaining_days_to_full_year(yr) - (yr - 120.0)).abs() < 0.01);
        assert!(partial.split_completed_year(yr, &params).is_none());

        // 2. Continued past 1 full year (0..420 days): promotes exact 1 year + splits Days 370..420 to Year 2!
        let over_kfs: Vec<_> = (0..=42).map(|k| make_kf(k as f64 * 10.0)).collect();
        let crossed = crate::atmosphere::finalize_annual_climate(
            mesh.clone(),
            terrain.land_mask.clone(),
            2,
            &params,
            &cfg,
            0.0,
            420.0,
            false,
            over_kfs,
            None,
            false,
            3,
        );
        assert!(crossed.covers_full_year(yr));
        let (full_yr, overflow) = crossed
            .split_completed_year(yr, &params)
            .expect("must split at 1-year threshold");
        assert!(full_yr.is_periodic_full_year);
        assert!(full_yr.covers_full_year(yr));
        assert!((full_yr.sim_end_day - yr).abs() < 1e-4);
        let ov = overflow.expect("extra 55 days past 1 year must carry to Year 2 partial");
        assert!(!ov.is_periodic_full_year);
        assert!(!ov.covers_full_year(yr));
        assert!(ov.sim_start_day >= yr - 5.0);
        assert!((ov.sim_end_day - 420.0).abs() < 1e-4);
    }

    #[test]
    fn mixed_interval_timeline_uses_exact_timestamp_binary_search() {
        let mesh = Arc::new(GeodesicMesh::build(2));
        let n = mesh.cell_count();
        let params = PlanetParams::earth_official();
        let yr = params.year_length_earth_days;
        let terrain = PlanetTerrain::new_ocean(&mesh, -2500.0);
        let cfg = ClimateSimConfig::default();

        let z = vec![0.0_f32; n];
        let z2 = vec![[0.0_f32; 2]; n];
        let z3 = vec![[0.0_f32; 3]; n];
        let make_kf = |day: f64| {
            ClimateKeyframe::from_f32_fields(
                (day / yr).rem_euclid(1.0),
                day,
                day.rem_euclid(1.0),
                &z,
                &z,
                &z,
                &z2,
                &z2,
                &z,
                &z2,
                &z,
                &z,
                &z,
                &z3,
                &z,
                &z,
                &z,
            )
        };

        // 10 coarse 10-day frames (0..90d) + 24 fine 1-hour frames (90..91d)
        let mut kfs: Vec<_> = (0..10).map(|k| make_kf(k as f64 * 10.0)).collect();
        for h in 1..=24 {
            kfs.push(make_kf(90.0 + h as f64 / 24.0));
        }
        let mixed = crate::atmosphere::finalize_annual_climate(
            mesh,
            terrain.land_mask,
            2,
            &params,
            &cfg,
            0.0,
            91.0,
            false,
            kfs,
            None,
            false,
            3,
        );

        // At midpoint day 45.0 (phase = 45/91), binary search MUST hit coarse frames 4..5 (40d..50d), NOT frame 16!
        let (k0, k1, ft) = mixed.keyframe_blend(45.0 / 91.0);
        assert_eq!((k0, k1), (4, 5));
        assert!((ft - 0.5).abs() < 1e-4);

        // Inside the fine 1-hour tail (day 90.5 = 12 hours into day 90), MUST hit exact hourly frame pair!
        let (f0, f1, fft) = mixed.keyframe_blend_at_day(90.5);
        assert_eq!((f0, f1), (21, 22));
        assert!(fft.abs() < 1e-3 || (fft - 1.0).abs() < 1e-3);
        assert!((mixed.frame_phase_01(21) - 90.5 / 91.0).abs() < 1e-5);
    }
}
