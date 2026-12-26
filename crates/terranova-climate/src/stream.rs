//! Direct-to-Disk Indexed Chunked Weather Archive (`TNWXS002` — `.tnwxs`) and Bounded-RAM
//! LRU Frame Cache Reader (`StreamedClimateReader`).
//!
//! Enables simulating thousands of frames (e.g., every 3 hours for a 675-day year = 5,400 frames)
//! or high-resolution `L8–L10` multi-hundred-frame runs directly to disk with constant low RAM,
//! then scrubbing, playing back, inspecting, or continuing seamlessly by pulling only cached chunks.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain};

use crate::state::{AnnualClimate, ClimateKeyframe, ClimateSimConfig, WeatherCheckpoint};

const TNWXS_MAGIC: &[u8; 8] = b"TNWXS003";
const TNWXS_MAGIC_V2: &[u8; 8] = b"TNWXS002";

/// Index entry locating one compressed `ClimateKeyframe` block inside a `.tnwxs` file.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StreamFrameEntry {
    pub offset: u64,
    pub compressed_len: u32,
    pub year_frac: f64,
    pub sim_time_days: f64,
    pub day_frac: f64,
}

/// Metadata, frame index table, precomputed annual summary fields, and final resumable checkpoint
/// written at the end of a `.tnwxs` streamed archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedWeatherFooter {
    pub format_version: u32,
    pub mesh_level: u8,
    pub base_gcm_level: u8,
    pub cell_count: usize,
    pub sim_start_day: f64,
    pub sim_end_day: f64,
    pub is_periodic_full_year: bool,
    pub sublimation_warning: bool,
    pub hadley_cells_per_hemisphere: u8,
    pub config: ClimateSimConfig,
    pub frame_index: Vec<StreamFrameEntry>,
    pub mean_air_temp_c: Vec<f32>,
    pub min_air_temp_c: Vec<f32>,
    pub max_air_temp_c: Vec<f32>,
    pub annual_precip_mm: Vec<f32>,
    pub mean_sst_c: Vec<f32>,
    pub mean_wind_lower: Vec<[f32; 2]>,
    pub mean_ocean_vel: Vec<[f32; 2]>,
    pub global_mean_temp_c: f32,
    pub global_mean_sst_c: f32,
    pub global_mean_precip_mm_yr: f32,
    pub max_wind_ms: f32,
    pub max_ocean_ms: f32,
    pub checkpoint: Option<WeatherCheckpoint>,
}

/// Encodes a `ClimateKeyframe` into compact little-endian binary bytes (31 bytes/cell + 28 byte header),
/// then fast-gzips it (~3x smaller and ~10x faster than JSON!).
pub fn encode_keyframe_compressed(kf: &ClimateKeyframe) -> Result<Vec<u8>, String> {
    let n = kf.air_temp_q.len();
    let mut raw = Vec::with_capacity(28 + n * 31);
    raw.extend_from_slice(&(n as u32).to_le_bytes());
    raw.extend_from_slice(&kf.year_frac.to_le_bytes());
    raw.extend_from_slice(&kf.sim_time_days.to_le_bytes());
    raw.extend_from_slice(&kf.day_frac.to_le_bytes());

    for &v in &kf.air_temp_q {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &kf.sea_temp_q {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &kf.pressure_q {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    for &[a, b] in &kf.wind_lower_q {
        raw.extend_from_slice(&a.to_le_bytes());
        raw.extend_from_slice(&b.to_le_bytes());
    }
    for &[a, b] in &kf.wind_upper_q {
        raw.extend_from_slice(&a.to_le_bytes());
        raw.extend_from_slice(&b.to_le_bytes());
    }
    for &v in &kf.vertical_w_q {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    for &[a, b] in &kf.ocean_vel_q {
        raw.extend_from_slice(&a.to_le_bytes());
        raw.extend_from_slice(&b.to_le_bytes());
    }
    for &v in &kf.precip_q {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw.extend_from_slice(&kf.snow_frac_q);
    raw.extend_from_slice(&kf.humidity_q);
    for &[a, b, c] in &kf.cloud_cover_q {
        raw.push(a);
        raw.push(b);
        raw.push(c);
    }
    for &v in &kf.insolation_q {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    if kf.sea_ice_q.len() == n {
        raw.extend_from_slice(&kf.sea_ice_q);
    } else {
        raw.resize(raw.len() + n, 0);
    }
    if kf.snow_depth_q.len() == n {
        raw.extend_from_slice(&kf.snow_depth_q);
    } else {
        raw.resize(raw.len() + n, 0);
    }

    let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
    enc.write_all(&raw)
        .map_err(|e| format!("Failed to compress weather frame: {e}"))?;
    enc.finish()
        .map_err(|e| format!("Failed to finish weather frame compression: {e}"))
}

/// Decodes a compressed binary frame block back into a `ClimateKeyframe`.
pub fn decode_keyframe_compressed(bytes: &[u8]) -> Result<ClimateKeyframe, String> {
    let mut dec = GzDecoder::new(bytes);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw)
        .map_err(|e| format!("Failed to decompress weather frame: {e}"))?;
    if raw.len() < 28 {
        return Err("Corrupt weather frame block (header too short)".to_owned());
    }
    let n = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let year_frac = f64::from_le_bytes(raw[4..12].try_into().unwrap());
    let sim_time_days = f64::from_le_bytes(raw[12..20].try_into().unwrap());
    let day_frac = f64::from_le_bytes(raw[20..28].try_into().unwrap());
    let expected_v2 = 28 + n * 29;
    let expected_v3 = 28 + n * 31;
    if raw.len() != expected_v2 && raw.len() != expected_v3 {
        return Err(format!(
            "Corrupt weather frame block: expected {expected_v3} (or {expected_v2}) bytes, got {}",
            raw.len()
        ));
    }

    let mut cur = 28usize;
    let read_i16 = |buf: &[u8], off: &mut usize| -> i16 {
        let v = i16::from_le_bytes([buf[*off], buf[*off + 1]]);
        *off += 2;
        v
    };
    let read_u16 = |buf: &[u8], off: &mut usize| -> u16 {
        let v = u16::from_le_bytes([buf[*off], buf[*off + 1]]);
        *off += 2;
        v
    };

    let mut air_temp_q = Vec::with_capacity(n);
    for _ in 0..n {
        air_temp_q.push(read_i16(&raw, &mut cur));
    }
    let mut sea_temp_q = Vec::with_capacity(n);
    for _ in 0..n {
        sea_temp_q.push(read_i16(&raw, &mut cur));
    }
    let mut pressure_q = Vec::with_capacity(n);
    for _ in 0..n {
        pressure_q.push(read_i16(&raw, &mut cur));
    }
    let mut wind_lower_q = Vec::with_capacity(n);
    for _ in 0..n {
        let a = read_i16(&raw, &mut cur);
        let b = read_i16(&raw, &mut cur);
        wind_lower_q.push([a, b]);
    }
    let mut wind_upper_q = Vec::with_capacity(n);
    for _ in 0..n {
        let a = read_i16(&raw, &mut cur);
        let b = read_i16(&raw, &mut cur);
        wind_upper_q.push([a, b]);
    }
    let mut vertical_w_q = Vec::with_capacity(n);
    for _ in 0..n {
        vertical_w_q.push(read_i16(&raw, &mut cur));
    }
    let mut ocean_vel_q = Vec::with_capacity(n);
    for _ in 0..n {
        let a = read_i16(&raw, &mut cur);
        let b = read_i16(&raw, &mut cur);
        ocean_vel_q.push([a, b]);
    }
    let mut precip_q = Vec::with_capacity(n);
    for _ in 0..n {
        precip_q.push(read_u16(&raw, &mut cur));
    }
    let snow_frac_q = raw[cur..cur + n].to_vec();
    cur += n;
    let humidity_q = raw[cur..cur + n].to_vec();
    cur += n;
    let mut cloud_cover_q = Vec::with_capacity(n);
    for _ in 0..n {
        cloud_cover_q.push([raw[cur], raw[cur + 1], raw[cur + 2]]);
        cur += 3;
    }
    let mut insolation_q = Vec::with_capacity(n);
    for _ in 0..n {
        insolation_q.push(read_u16(&raw, &mut cur));
    }
    let (sea_ice_q, snow_depth_q) = if raw.len() == expected_v3 {
        let si = raw[cur..cur + n].to_vec();
        cur += n;
        let sd = raw[cur..cur + n].to_vec();
        (si, sd)
    } else {
        (vec![0u8; n], vec![0u8; n])
    };

    Ok(ClimateKeyframe {
        year_frac,
        sim_time_days,
        day_frac,
        air_temp_q,
        sea_temp_q,
        pressure_q,
        wind_lower_q,
        wind_upper_q,
        vertical_w_q,
        ocean_vel_q,
        precip_q,
        snow_frac_q,
        humidity_q,
        cloud_cover_q,
        insolation_q,
        sea_ice_q,
        snow_depth_q,
    })
}

/// Incremental streaming writer that writes compressed `ClimateKeyframe`s straight to disk
/// one frame at a time while accumulating annual/global statistics in constant RAM!
pub struct StreamedClimateWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    cur_offset: u64,
    cell_count: usize,
    frame_index: Vec<StreamFrameEntry>,
    // Streaming summary accumulators (constant memory regardless of frame count!)
    sum_air: Vec<f64>,
    min_air: Vec<f32>,
    max_air: Vec<f32>,
    sum_precip: Vec<f64>,
    sum_sst: Vec<f64>,
    sum_wind: Vec<[f64; 2]>,
    sum_ocean: Vec<[f64; 2]>,
    max_wind_ms: f32,
    max_ocean_ms: f32,
}

impl StreamedClimateWriter {
    /// Creates a fresh `.tnwxs` streamed archive file ready to receive keyframes.
    pub fn create(path: &Path, cell_count: usize) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let file = File::create(path)
            .map_err(|e| format!("Failed to create streamed weather file '{}': {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(TNWXS_MAGIC)
            .map_err(|e| format!("Failed to write TNWXS header: {e}"))?;
        writer
            .write_all(&0u64.to_le_bytes())
            .map_err(|e| format!("Failed to reserve footer offset: {e}"))?;
        Ok(Self {
            path: path.to_path_buf(),
            writer,
            cur_offset: 16,
            cell_count,
            frame_index: Vec::new(),
            sum_air: vec![0.0; cell_count],
            min_air: vec![f32::INFINITY; cell_count],
            max_air: vec![f32::NEG_INFINITY; cell_count],
            sum_precip: vec![0.0; cell_count],
            sum_sst: vec![0.0; cell_count],
            sum_wind: vec![[0.0; 2]; cell_count],
            sum_ocean: vec![[0.0; 2]; cell_count],
            max_wind_ms: 0.0,
            max_ocean_ms: 0.0,
        })
    }

    /// Copies existing frames from an earlier `AnnualClimate` (either in-RAM or disk-streamed)
    /// into this writer before appending new continued frames!
    pub fn copy_existing_frames_from(&mut self, prev: &AnnualClimate) -> Result<(), String> {
        let count = prev.frame_count();
        for idx in 0..count {
            let kf = prev.get_frame_arc(idx);
            self.push_frame(&kf)?;
        }
        Ok(())
    }

    /// Compresses and writes a single `ClimateKeyframe` straight to disk, updating running stats.
    pub fn push_frame(&mut self, kf: &ClimateKeyframe) -> Result<(), String> {
        let n = self.cell_count;
        if kf.air_temp_q.len() != n {
            return Err("Streamed frame cell count mismatch".to_owned());
        }
        // Enforce strict monotonic timestamps (skip duplicate boundary frames & out-of-order writes
        // so O(log N) binary search in `keyframe_blend_at_day` always stays valid!)
        if let Some(last) = self.frame_index.last() {
            if kf.sim_time_days <= last.sim_time_days + 1e-5 {
                return Ok(());
            }
        }
        for i in 0..n {
            let at = kf.air_temp_c(i);
            self.sum_air[i] += at as f64;
            if at < self.min_air[i] {
                self.min_air[i] = at;
            }
            if at > self.max_air[i] {
                self.max_air[i] = at;
            }
            self.sum_precip[i] += kf.precip_mm_day(i) as f64;
            self.sum_sst[i] += kf.sea_temp_c(i) as f64;
            let wl = kf.wind_lower(i);
            self.sum_wind[i][0] += wl[0] as f64;
            self.sum_wind[i][1] += wl[1] as f64;
            let wspd = (wl[0] * wl[0] + wl[1] * wl[1]).sqrt();
            if wspd > self.max_wind_ms {
                self.max_wind_ms = wspd;
            }
            let ov = kf.ocean_vel(i);
            self.sum_ocean[i][0] += ov[0] as f64;
            self.sum_ocean[i][1] += ov[1] as f64;
            let ospd = (ov[0] * ov[0] + ov[1] * ov[1]).sqrt();
            if ospd > self.max_ocean_ms {
                self.max_ocean_ms = ospd;
            }
        }

        let comp = encode_keyframe_compressed(kf)?;
        let len = comp.len() as u32;
        self.writer
            .write_all(&comp)
            .map_err(|e| format!("Failed to write weather frame block: {e}"))?;
        self.frame_index.push(StreamFrameEntry {
            offset: self.cur_offset,
            compressed_len: len,
            year_frac: kf.year_frac,
            sim_time_days: kf.sim_time_days,
            day_frac: kf.day_frac,
        });
        self.cur_offset += comp.len() as u64;
        Ok(())
    }

    /// Writes the indexed footer, patches the header pointer, and opens a live LRU `AnnualClimate`!
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        mut self,
        sim_mesh: Arc<GeodesicMesh>,
        sim_land_mask: Vec<bool>,
        base_gcm_level: u8,
        params: &PlanetParams,
        sim_cfg: &ClimateSimConfig,
        sim_start_day: f64,
        sim_end_day: f64,
        is_periodic_full_year: bool,
        checkpoint: Option<WeatherCheckpoint>,
        sublimation_warning: bool,
        hadley_cells: u8,
    ) -> Result<AnnualClimate, String> {
        if self.frame_index.is_empty() {
            return Err("Cannot finish streamed weather archive with zero keyframes".to_owned());
        }
        let n = self.cell_count;
        let nf = self.frame_index.len().max(1) as f64;
        let yr_days = params.year_length_earth_days.max(1.0);

        let mean_air_temp_c: Vec<f32> = self.sum_air.iter().map(|&s| (s / nf) as f32).collect();
        let min_air_temp_c: Vec<f32> = self
            .min_air
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        let max_air_temp_c: Vec<f32> = self
            .max_air
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        let annual_precip_mm: Vec<f32> = self
            .sum_precip
            .iter()
            .map(|&s| ((s / nf) * yr_days) as f32)
            .collect();
        let mean_sst_c: Vec<f32> = self.sum_sst.iter().map(|&s| (s / nf) as f32).collect();
        let mean_wind_lower: Vec<[f32; 2]> = self
            .sum_wind
            .iter()
            .map(|&[u, v]| [(u / nf) as f32, (v / nf) as f32])
            .collect();
        let mean_ocean_vel: Vec<[f32; 2]> = self
            .sum_ocean
            .iter()
            .map(|&[u, v]| [(u / nf) as f32, (v / nf) as f32])
            .collect();

        let mut g_t = 0.0_f64;
        let mut g_p = 0.0_f64;
        let mut g_sst = 0.0_f64;
        let mut ocean_cnt = 0usize;
        for i in 0..n {
            g_t += mean_air_temp_c[i] as f64;
            g_p += annual_precip_mm[i] as f64;
            if !sim_land_mask[i] {
                g_sst += mean_sst_c[i] as f64;
                ocean_cnt += 1;
            }
        }
        let global_mean_temp_c = (g_t / n.max(1) as f64) as f32;
        let global_mean_precip_mm_yr = (g_p / n.max(1) as f64) as f32;
        let global_mean_sst_c = if ocean_cnt > 0 {
            (g_sst / ocean_cnt as f64) as f32
        } else {
            global_mean_temp_c
        };

        let footer = StreamedWeatherFooter {
            format_version: 2,
            mesh_level: sim_mesh.level,
            base_gcm_level,
            cell_count: n,
            sim_start_day,
            sim_end_day,
            is_periodic_full_year,
            sublimation_warning,
            hadley_cells_per_hemisphere: hadley_cells,
            config: sim_cfg.clone(),
            frame_index: self.frame_index.clone(),
            mean_air_temp_c: mean_air_temp_c.clone(),
            min_air_temp_c: min_air_temp_c.clone(),
            max_air_temp_c: max_air_temp_c.clone(),
            annual_precip_mm: annual_precip_mm.clone(),
            mean_sst_c: mean_sst_c.clone(),
            mean_wind_lower: mean_wind_lower.clone(),
            mean_ocean_vel: mean_ocean_vel.clone(),
            global_mean_temp_c,
            global_mean_sst_c,
            global_mean_precip_mm_yr,
            max_wind_ms: self.max_wind_ms,
            max_ocean_ms: self.max_ocean_ms,
            checkpoint: checkpoint.clone(),
        };

        let footer_json = serde_json::to_vec(&footer)
            .map_err(|e| format!("Failed to serialize TNWXS footer: {e}"))?;
        let mut f_enc = GzEncoder::new(Vec::new(), Compression::fast());
        f_enc
            .write_all(&footer_json)
            .map_err(|e| format!("Failed to compress TNWXS footer: {e}"))?;
        let footer_comp = f_enc
            .finish()
            .map_err(|e| format!("Failed to finish TNWXS footer compression: {e}"))?;

        let footer_offset = self.cur_offset;
        self.writer
            .write_all(&footer_comp)
            .map_err(|e| format!("Failed to write TNWXS footer: {e}"))?;
        self.writer
            .flush()
            .map_err(|e| format!("Failed to flush TNWXS file: {e}"))?;

        // Patch footer offset at byte 8..16
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| format!("Failed to unwrap TNWXS writer: {e}"))?;
        file.seek(SeekFrom::Start(8))
            .map_err(|e| format!("Failed to seek TNWXS header: {e}"))?;
        file.write_all(&footer_offset.to_le_bytes())
            .map_err(|e| format!("Failed to patch TNWXS footer offset: {e}"))?;
        file.flush()
            .map_err(|e| format!("Failed to flush patched TNWXS header: {e}"))?;
        drop(file);

        let cache_cap = sim_cfg.stream_cache_frames.clamp(4, 256);
        let reader = Arc::new(StreamedClimateReader::open(
            self.path.clone(),
            self.frame_index,
            cache_cap,
        )?);

        Ok(AnnualClimate {
            mesh_level: sim_mesh.level,
            base_gcm_level,
            sim_mesh,
            sim_land_mask,
            config: sim_cfg.clone(),
            sim_start_day,
            sim_end_day,
            is_periodic_full_year,
            keyframes: Vec::new(), // Kept empty in RAM — pulled on demand via `stream_reader`!
            stream_reader: Some(reader),
            stream_file_path: Some(self.path),
            checkpoint,
            mean_air_temp_c,
            min_air_temp_c,
            max_air_temp_c,
            annual_precip_mm,
            mean_sst_c,
            mean_wind_lower,
            mean_ocean_vel,
            global_mean_temp_c,
            global_mean_sst_c,
            global_mean_precip_mm_yr,
            max_wind_ms: self.max_wind_ms,
            max_ocean_ms: self.max_ocean_ms,
            sublimation_warning,
            hadley_cells_per_hemisphere: hadley_cells,
        })
    }
}

struct StreamReaderInner {
    file: Option<File>,
    lru: VecDeque<(usize, Arc<ClimateKeyframe>)>,
    max_cached: usize,
}

/// Random-access chunked LRU disk reader for `.tnwxs` weather files.
#[derive(Debug)]
pub struct StreamedClimateReader {
    pub path: PathBuf,
    pub frame_index: Vec<StreamFrameEntry>,
    inner: Mutex<StreamReaderInner>,
}

impl std::fmt::Debug for StreamReaderInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamReaderInner")
            .field("cached_frames", &self.lru.len())
            .field("max_cached", &self.max_cached)
            .finish()
    }
}

impl StreamedClimateReader {
    pub fn open(
        path: PathBuf,
        frame_index: Vec<StreamFrameEntry>,
        max_cached: usize,
    ) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .open(&path)
            .map_err(|e| format!("Failed to open streamed weather '{}': {e}", path.display()))?;
        Ok(Self {
            path,
            frame_index,
            inner: Mutex::new(StreamReaderInner {
                file: Some(file),
                lru: VecDeque::with_capacity(max_cached.max(4)),
                max_cached: max_cached.clamp(4, 256),
            }),
        })
    }

    /// Drops the underlying OS file handle (lazily reopened on next cache miss) so Windows can
    /// replace the `.tnwxs` file in-place during checkpoint continuation.
    pub fn release_file_handle(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.file = None;
        }
    }

    pub fn frame_count(&self) -> usize {
        self.frame_index.len()
    }

    pub fn cached_frame_count(&self) -> usize {
        self.inner.lock().map(|g| g.lru.len()).unwrap_or(0)
    }

    /// Loads frame `idx` from the bounded LRU cache or pulls it directly from disk in O(1) seek time.
    pub fn get_frame(&self, idx: usize) -> Result<Arc<ClimateKeyframe>, String> {
        if self.frame_index.is_empty() {
            return Err("Streamed weather archive contains no frames".to_owned());
        }
        let idx = idx.min(self.frame_index.len() - 1);
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "StreamedClimateReader lock poisoned".to_owned())?;

        if let Some(pos) = guard.lru.iter().position(|(i, _)| *i == idx) {
            let entry = guard.lru.remove(pos).unwrap();
            let arc = entry.1.clone();
            guard.lru.push_back(entry);
            return Ok(arc);
        }

        if guard.file.is_none() {
            let reopened = OpenOptions::new()
                .read(true)
                .open(&self.path)
                .map_err(|e| format!("Failed to reopen streamed weather '{}': {e}", self.path.display()))?;
            guard.file = Some(reopened);
        }
        let meta = self.frame_index[idx];
        let file = guard
            .file
            .as_mut()
            .ok_or_else(|| "Streamed weather file handle unavailable".to_owned())?;
        file.seek(SeekFrom::Start(meta.offset))
            .map_err(|e| format!("Failed to seek frame {idx}: {e}"))?;
        let mut buf = vec![0u8; meta.compressed_len as usize];
        file.read_exact(&mut buf)
            .map_err(|e| format!("Failed to read frame {idx}: {e}"))?;
        let kf = Arc::new(decode_keyframe_compressed(&buf)?);

        while guard.lru.len() >= guard.max_cached {
            guard.lru.pop_front();
        }
        guard.lru.push_back((idx, kf.clone()));
        Ok(kf)
    }

    /// Opens an existing `.tnwxs` disk archive without loading all frames into RAM!
    pub fn load_streamed_climate_file(
        path: &Path,
        world_mesh: &GeodesicMesh,
        world_terrain: &PlanetTerrain,
        params: &PlanetParams,
    ) -> Result<AnnualClimate, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)
            .map_err(|e| format!("Failed to read TNWXS header: {e}"))?;
        if &magic != TNWXS_MAGIC && &magic != TNWXS_MAGIC_V2 {
            return Err("File is not a valid TNWXS002/TNWXS003 streamed weather archive".to_owned());
        }
        let mut off_bytes = [0u8; 8];
        file.read_exact(&mut off_bytes)
            .map_err(|e| format!("Failed to read TNWXS footer offset: {e}"))?;
        let footer_offset = u64::from_le_bytes(off_bytes);
        if footer_offset < 16 {
            return Err("TNWXS file appears incomplete (footer not finalized)".to_owned());
        }
        file.seek(SeekFrom::Start(footer_offset))
            .map_err(|e| format!("Failed to seek TNWXS footer: {e}"))?;
        let mut footer_comp = Vec::new();
        file.read_to_end(&mut footer_comp)
            .map_err(|e| format!("Failed to read TNWXS footer: {e}"))?;

        let mut dec = GzDecoder::new(&footer_comp[..]);
        let mut footer_json = Vec::new();
        dec.read_to_end(&mut footer_json)
            .map_err(|e| format!("Failed to decompress TNWXS footer: {e}"))?;
        let footer: StreamedWeatherFooter = serde_json::from_slice(&footer_json)
            .map_err(|e| format!("Failed to parse TNWXS footer JSON: {e}"))?;
        if footer.frame_index.is_empty() {
            return Err("Streamed weather file contains zero frames".to_owned());
        }

        let sim_mesh = if footer.mesh_level == world_mesh.level {
            Arc::new(world_mesh.clone())
        } else {
            Arc::new(GeodesicMesh::build(footer.mesh_level.clamp(3, 10)))
        };
        if sim_mesh.cell_count() != footer.cell_count {
            return Err("Streamed weather mesh cell count mismatch".to_owned());
        }
        let sim_land_mask = if sim_mesh.level == world_mesh.level {
            world_terrain.land_mask.clone()
        } else {
            world_terrain
                .resample_to_mesh(world_mesh, &sim_mesh, params.sea_level_m as f32)
                .land_mask
        };

        let cache_cap = footer.config.stream_cache_frames.clamp(4, 256);
        let reader = Arc::new(StreamedClimateReader::open(
            path.to_path_buf(),
            footer.frame_index,
            cache_cap,
        )?);

        Ok(AnnualClimate {
            mesh_level: footer.mesh_level,
            base_gcm_level: footer.base_gcm_level,
            sim_mesh,
            sim_land_mask,
            config: footer.config,
            sim_start_day: footer.sim_start_day,
            sim_end_day: footer.sim_end_day,
            is_periodic_full_year: footer.is_periodic_full_year,
            keyframes: Vec::new(),
            stream_reader: Some(reader),
            stream_file_path: Some(path.to_path_buf()),
            checkpoint: footer.checkpoint,
            mean_air_temp_c: footer.mean_air_temp_c,
            min_air_temp_c: footer.min_air_temp_c,
            max_air_temp_c: footer.max_air_temp_c,
            annual_precip_mm: footer.annual_precip_mm,
            mean_sst_c: footer.mean_sst_c,
            mean_wind_lower: footer.mean_wind_lower,
            mean_ocean_vel: footer.mean_ocean_vel,
            global_mean_temp_c: footer.global_mean_temp_c,
            global_mean_sst_c: footer.global_mean_sst_c,
            global_mean_precip_mm_yr: footer.global_mean_precip_mm_yr,
            max_wind_ms: footer.max_wind_ms,
            max_ocean_ms: footer.max_ocean_ms,
            sublimation_warning: footer.sublimation_warning,
            hadley_cells_per_hemisphere: footer.hadley_cells_per_hemisphere,
        })
    }
}
