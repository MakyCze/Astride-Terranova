//! Non-destructive `.terranova` project save/load.
//!
//! - **`TNVA02` (current):** Fast binary container with a tiny JSON metadata header, raw
//!   little-endian fast-gzipped terrain arrays (zero ASCII JSON float formatting), and raw
//!   length-prefixed embedded weather archives (zero `[u8]` JSON blowup or double-compression).
//!   ~20×–50× faster than legacy `TNVA01` on `L8–L10` worlds!
//! - **`TNVA01` (legacy):** Gzip-compressed JSON, still loaded seamlessly for full backward compatibility.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};

use crate::insolation::WeatherStation;
use crate::orbit::OrbitalSystem;
use crate::planet::{PlanetParams, SimulationMode};
use crate::system::StarSystem;
use crate::terrain::{LandmassInfo, PlanetTerrain, ShorelineModifier, TerrainRegionKind};

const PROJECT_MAGIC_V1: &[u8; 6] = b"TNVA01";
const PROJECT_MAGIC_V2: &[u8; 6] = b"TNVA02";

/// Saved snapshot of another simulable planet inside the same Star System.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedSecondaryWorld {
    pub body_id: u32,
    pub simulation_mode: SimulationMode,
    pub planet: PlanetParams,
    pub orbit: OrbitalSystem,
    pub terrain: PlanetTerrain,
    #[serde(default)]
    pub weather_checkpoint_bytes: Option<Vec<u8>>,
    /// External link to a large disk-streamed `.tnwxs` weather file (keeps `.terranova` lightweight!).
    #[serde(default)]
    pub linked_weather_stream_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerranovaProject {
    pub format_version: u32,
    pub simulation_mode: SimulationMode,
    pub planet: PlanetParams,
    pub orbit: OrbitalSystem,
    pub terrain: PlanetTerrain,
    /// Optional multi-body Star System (with co-orbital/binary planets & simulable worlds).
    #[serde(default)]
    pub star_system: Option<StarSystem>,
    /// Serialized standalone `.tnwx` weather state embedded inside the project save (for small RAM runs).
    #[serde(default)]
    pub weather_checkpoint_bytes: Option<Vec<u8>>,
    /// External linked file path to a large disk-streamed `.tnwxs` weather archive (avoids inflating `.terranova`).
    #[serde(default)]
    pub linked_weather_stream_path: Option<String>,
    /// Other simulable planets in the Star System that have been initialized/edited.
    #[serde(default)]
    pub secondary_worlds: Vec<SavedSecondaryWorld>,
    /// Serialized `ClimateForcingConfig` JSON (Updrafts/Downdrafts, Temp Sources, Custom Biomes, Backward Mode).
    #[serde(default)]
    pub climate_forcing_json: Option<String>,
    /// Pinned Weather Stations for solar & climate diagrams.
    #[serde(default)]
    pub stations: Vec<WeatherStation>,
    /// Persisted pipeline LED states (`[Geo, Clim, Hydr, Cryo, Bio, Food]`: `0=NotRun, 1=Stale, 2=UpToDate`).
    #[serde(default)]
    pub pipeline_stage_states: Option<[u8; 6]>,
    /// Persisted index (`0..6`) of the last simulated pipeline stage (Orange LED).
    #[serde(default)]
    pub last_simulated_stage: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TerrainHeaderV2 {
    mesh_level: u8,
    two_tone_mode: bool,
    landmasses: Vec<LandmassInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SecondaryHeaderV2 {
    body_id: u32,
    simulation_mode: SimulationMode,
    planet: PlanetParams,
    orbit: OrbitalSystem,
    terrain_header: TerrainHeaderV2,
    linked_weather_stream_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProjectHeaderV2 {
    format_version: u32,
    simulation_mode: SimulationMode,
    planet: PlanetParams,
    orbit: OrbitalSystem,
    terrain_header: TerrainHeaderV2,
    star_system: Option<StarSystem>,
    linked_weather_stream_path: Option<String>,
    secondary_headers: Vec<SecondaryHeaderV2>,
    climate_forcing_json: Option<String>,
    stations: Vec<WeatherStation>,
    #[serde(default)]
    pipeline_stage_states: Option<[u8; 6]>,
    #[serde(default)]
    last_simulated_stage: Option<u8>,
}

fn shoreline_from_u8(v: u8) -> ShorelineModifier {
    match v {
        1 => ShorelineModifier::Cliff,
        2 => ShorelineModifier::Fjord,
        3 => ShorelineModifier::DeltaMarsh,
        4 => ShorelineModifier::CoralReef,
        _ => ShorelineModifier::NormalBeach,
    }
}

fn region_from_u8(v: u8) -> TerrainRegionKind {
    match v {
        1 => TerrainRegionKind::Flatlands,
        2 => TerrainRegionKind::Lowlands,
        3 => TerrainRegionKind::Hills,
        4 => TerrainRegionKind::Midlands,
        5 => TerrainRegionKind::Highlands,
        6 => TerrainRegionKind::Mountains,
        7 => TerrainRegionKind::ExtremePeaks,
        8 => TerrainRegionKind::Cliffs,
        9 => TerrainRegionKind::RiftValley,
        10 => TerrainRegionKind::ShallowShelf,
        11 => TerrainRegionKind::AbyssalPlain,
        12 => TerrainRegionKind::OceanRidge,
        13 => TerrainRegionKind::DeepTrench,
        _ => TerrainRegionKind::Auto,
    }
}

/// Fast-gzips all 9 per-cell `PlanetTerrain` arrays as raw little-endian binary (23 bytes/cell raw).
fn encode_terrain_arrays_gz(terrain: &PlanetTerrain) -> Result<Vec<u8>, String> {
    let n = terrain.elevation_m.len();
    let mut enc = GzEncoder::new(Vec::with_capacity((n * 6).max(1024)), Compression::fast());
    let mut buf = Vec::<u8>::with_capacity(65_536);

    enc.write_all(&(n as u32).to_le_bytes())
        .map_err(|e| format!("Failed to write terrain cell count: {e}"))?;

    // Helper macro to flush chunked little-endian writes into GzEncoder without big temp Vecs
    let write_f32_slice = |enc: &mut GzEncoder<Vec<u8>>, buf: &mut Vec<u8>, data: &[f32]| -> Result<(), String> {
        for chunk in data.chunks(16_384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            enc.write_all(buf)
                .map_err(|e| format!("Failed to compress terrain f32 array: {e}"))?;
        }
        Ok(())
    };

    write_f32_slice(&mut enc, &mut buf, &terrain.elevation_m)?;

    for chunk in terrain.land_mask.chunks(65_536) {
        buf.clear();
        for &b in chunk {
            buf.push(u8::from(b));
        }
        enc.write_all(&buf)
            .map_err(|e| format!("Failed to compress land_mask: {e}"))?;
    }

    write_f32_slice(&mut enc, &mut buf, &terrain.bathymetry_hint)?;

    for chunk in terrain.shoreline_mod.chunks(65_536) {
        buf.clear();
        for &m in chunk {
            buf.push(m as u8);
        }
        enc.write_all(&buf)
            .map_err(|e| format!("Failed to compress shoreline_mod: {e}"))?;
    }

    for chunk in terrain.landmass_id.chunks(16_384) {
        buf.clear();
        for &id in chunk {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        enc.write_all(&buf)
            .map_err(|e| format!("Failed to compress landmass_id: {e}"))?;
    }

    for chunk in terrain.plate_id.chunks(32_768) {
        buf.clear();
        for &pid in chunk {
            buf.extend_from_slice(&pid.to_le_bytes());
        }
        enc.write_all(&buf)
            .map_err(|e| format!("Failed to compress plate_id: {e}"))?;
    }

    write_f32_slice(&mut enc, &mut buf, &terrain.coastline_lock)?;

    for chunk in terrain.biome_override.chunks(32_768) {
        buf.clear();
        for &bo in chunk {
            buf.extend_from_slice(&bo.to_le_bytes());
        }
        enc.write_all(&buf)
            .map_err(|e| format!("Failed to compress biome_override: {e}"))?;
    }

    if terrain.relief_mask.len() == n {
        for chunk in terrain.relief_mask.chunks(65_536) {
            buf.clear();
            for &rm in chunk {
                buf.push(rm as u8);
            }
            enc.write_all(&buf)
                .map_err(|e| format!("Failed to compress relief_mask: {e}"))?;
        }
    } else {
        let zeros = [0u8; 4096];
        let mut rem = n;
        while rem > 0 {
            let take = rem.min(zeros.len());
            enc.write_all(&zeros[..take])
                .map_err(|e| format!("Failed to compress default relief_mask: {e}"))?;
            rem -= take;
        }
    }

    enc.finish()
        .map_err(|e| format!("Failed to finish terrain compression: {e}"))
}

fn decode_terrain_arrays_gz(
    gz_bytes: &[u8],
    header: TerrainHeaderV2,
) -> Result<PlanetTerrain, String> {
    let mut dec = GzDecoder::new(gz_bytes);
    let mut n_buf = [0u8; 4];
    dec.read_exact(&mut n_buf)
        .map_err(|e| format!("Failed to read terrain cell count: {e}"))?;
    let n = u32::from_le_bytes(n_buf) as usize;

    let read_f32_vec = |dec: &mut GzDecoder<&[u8]>| -> Result<Vec<f32>, String> {
        let mut raw = vec![0u8; n * 4];
        dec.read_exact(&mut raw)
            .map_err(|e| format!("Failed to decompress terrain f32 array: {e}"))?;
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    };

    let elevation_m = read_f32_vec(&mut dec)?;

    let mut lm_raw = vec![0u8; n];
    dec.read_exact(&mut lm_raw)
        .map_err(|e| format!("Failed to decompress land_mask: {e}"))?;
    let land_mask: Vec<bool> = lm_raw.into_iter().map(|b| b != 0).collect();

    let bathymetry_hint = read_f32_vec(&mut dec)?;

    let mut sm_raw = vec![0u8; n];
    dec.read_exact(&mut sm_raw)
        .map_err(|e| format!("Failed to decompress shoreline_mod: {e}"))?;
    let shoreline_mod: Vec<ShorelineModifier> =
        sm_raw.into_iter().map(shoreline_from_u8).collect();

    let mut lid_raw = vec![0u8; n * 4];
    dec.read_exact(&mut lid_raw)
        .map_err(|e| format!("Failed to decompress landmass_id: {e}"))?;
    let mut landmass_id = Vec::with_capacity(n);
    for c in lid_raw.chunks_exact(4) {
        landmass_id.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }

    let mut pid_raw = vec![0u8; n * 2];
    dec.read_exact(&mut pid_raw)
        .map_err(|e| format!("Failed to decompress plate_id: {e}"))?;
    let mut plate_id = Vec::with_capacity(n);
    for c in pid_raw.chunks_exact(2) {
        plate_id.push(u16::from_le_bytes([c[0], c[1]]));
    }

    let coastline_lock = read_f32_vec(&mut dec)?;

    let mut bo_raw = vec![0u8; n * 2];
    dec.read_exact(&mut bo_raw)
        .map_err(|e| format!("Failed to decompress biome_override: {e}"))?;
    let mut biome_override = Vec::with_capacity(n);
    for c in bo_raw.chunks_exact(2) {
        biome_override.push(u16::from_le_bytes([c[0], c[1]]));
    }

    let mut rm_raw = vec![0u8; n];
    dec.read_exact(&mut rm_raw)
        .map_err(|e| format!("Failed to decompress relief_mask: {e}"))?;
    let relief_mask: Vec<TerrainRegionKind> = rm_raw.into_iter().map(region_from_u8).collect();

    Ok(PlanetTerrain {
        mesh_level: header.mesh_level,
        elevation_m,
        two_tone_mode: header.two_tone_mode,
        land_mask,
        bathymetry_hint,
        shoreline_mod,
        landmass_id,
        landmasses: header.landmasses,
        plate_id,
        coastline_lock,
        biome_override,
        relief_mask,
    })
}

fn write_blob<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), String> {
    w.write_all(&(bytes.len() as u64).to_le_bytes())
        .map_err(|e| format!("Failed to write chunk length: {e}"))?;
    w.write_all(bytes)
        .map_err(|e| format!("Failed to write chunk payload: {e}"))
}

fn read_blob<R: Read>(r: &mut R) -> Result<Vec<u8>, String> {
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf)
        .map_err(|e| format!("Failed to read chunk length: {e}"))?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut out = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut out)
            .map_err(|e| format!("Failed to read chunk payload ({len} bytes): {e}"))?;
    }
    Ok(out)
}

impl TerranovaProject {
    pub const CURRENT_VERSION: u32 = 3;

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let header = ProjectHeaderV2 {
            format_version: self.format_version,
            simulation_mode: self.simulation_mode,
            planet: self.planet.clone(),
            orbit: self.orbit.clone(),
            terrain_header: TerrainHeaderV2 {
                mesh_level: self.terrain.mesh_level,
                two_tone_mode: self.terrain.two_tone_mode,
                landmasses: self.terrain.landmasses.clone(),
            },
            star_system: self.star_system.clone(),
            linked_weather_stream_path: self.linked_weather_stream_path.clone(),
            secondary_headers: self
                .secondary_worlds
                .iter()
                .map(|sw| SecondaryHeaderV2 {
                    body_id: sw.body_id,
                    simulation_mode: sw.simulation_mode,
                    planet: sw.planet.clone(),
                    orbit: sw.orbit.clone(),
                    terrain_header: TerrainHeaderV2 {
                        mesh_level: sw.terrain.mesh_level,
                        two_tone_mode: sw.terrain.two_tone_mode,
                        landmasses: sw.terrain.landmasses.clone(),
                    },
                    linked_weather_stream_path: sw.linked_weather_stream_path.clone(),
                })
                .collect(),
            climate_forcing_json: self.climate_forcing_json.clone(),
            stations: self.stations.clone(),
            pipeline_stage_states: self.pipeline_stage_states,
            last_simulated_stage: self.last_simulated_stage,
        };

        let header_json = serde_json::to_vec(&header)
            .map_err(|e| format!("Failed to serialize project metadata: {e}"))?;
        let mut header_gz = GzEncoder::new(Vec::with_capacity(header_json.len() / 2 + 64), Compression::fast());
        header_gz
            .write_all(&header_json)
            .map_err(|e| format!("Failed to compress project metadata: {e}"))?;
        let header_gz = header_gz
            .finish()
            .map_err(|e| format!("Failed to finish project metadata compression: {e}"))?;

        let primary_terrain_gz = encode_terrain_arrays_gz(&self.terrain)?;
        let mut sec_terrains_gz = Vec::with_capacity(self.secondary_worlds.len());
        for sw in &self.secondary_worlds {
            sec_terrains_gz.push(encode_terrain_arrays_gz(&sw.terrain)?);
        }

        // Atomic write via sibling `.tmp` file so a disk/serialization error never truncates an existing save
        let tmp_path = path.with_extension("terranova.tmp");
        {
            let file = File::create(&tmp_path)
                .map_err(|e| format!("Failed to create '{}': {e}", tmp_path.display()))?;
            let mut w = BufWriter::with_capacity(262_144, file);
            w.write_all(PROJECT_MAGIC_V2)
                .map_err(|e| format!("Failed to write header: {e}"))?;
            write_blob(&mut w, &header_gz)?;
            write_blob(&mut w, &primary_terrain_gz)?;
            write_blob(
                &mut w,
                self.weather_checkpoint_bytes.as_deref().unwrap_or(&[]),
            )?;
            for (sw, st_gz) in self.secondary_worlds.iter().zip(sec_terrains_gz.iter()) {
                write_blob(&mut w, st_gz)?;
                write_blob(
                    &mut w,
                    sw.weather_checkpoint_bytes.as_deref().unwrap_or(&[]),
                )?;
            }
            w.flush()
                .map_err(|e| format!("Failed to flush project file: {e}"))?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("Failed to finalize project save '{}': {e}", path.display())
        })?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
        let mut r = BufReader::with_capacity(262_144, file);
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)
            .map_err(|e| format!("Failed to read project header: {e}"))?;

        let mut proj: Self = if &magic == PROJECT_MAGIC_V2 {
            let header_gz = read_blob(&mut r)?;
            let mut dec = GzDecoder::new(header_gz.as_slice());
            let mut header_json = Vec::new();
            dec.read_to_end(&mut header_json)
                .map_err(|e| format!("Failed to decompress project metadata: {e}"))?;
            let header: ProjectHeaderV2 = serde_json::from_slice(&header_json)
                .map_err(|e| format!("Failed to parse project metadata: {e}"))?;

            let primary_terrain_gz = read_blob(&mut r)?;
            let terrain = decode_terrain_arrays_gz(&primary_terrain_gz, header.terrain_header)?;
            let primary_wx = read_blob(&mut r)?;
            let weather_checkpoint_bytes = if primary_wx.is_empty() {
                None
            } else {
                Some(primary_wx)
            };

            let mut secondary_worlds = Vec::with_capacity(header.secondary_headers.len());
            for sh in header.secondary_headers {
                let st_gz = read_blob(&mut r)?;
                let st_terrain = decode_terrain_arrays_gz(&st_gz, sh.terrain_header)?;
                let sw_wx = read_blob(&mut r)?;
                secondary_worlds.push(SavedSecondaryWorld {
                    body_id: sh.body_id,
                    simulation_mode: sh.simulation_mode,
                    planet: sh.planet,
                    orbit: sh.orbit,
                    terrain: st_terrain,
                    weather_checkpoint_bytes: if sw_wx.is_empty() { None } else { Some(sw_wx) },
                    linked_weather_stream_path: sh.linked_weather_stream_path,
                });
            }

            Self {
                format_version: header.format_version,
                simulation_mode: header.simulation_mode,
                planet: header.planet,
                orbit: header.orbit,
                terrain,
                star_system: header.star_system,
                weather_checkpoint_bytes,
                linked_weather_stream_path: header.linked_weather_stream_path,
                secondary_worlds,
                climate_forcing_json: header.climate_forcing_json,
                stations: header.stations,
                pipeline_stage_states: header.pipeline_stage_states,
                last_simulated_stage: header.last_simulated_stage,
            }
        } else if &magic == PROJECT_MAGIC_V1 {
            let mut dec = GzDecoder::new(r);
            let mut json = Vec::new();
            dec.read_to_end(&mut json)
                .map_err(|e| format!("Failed to decompress legacy project: {e}"))?;
            serde_json::from_slice(&json)
                .map_err(|e| format!("Failed to deserialize legacy project JSON: {e}"))?
        } else {
            return Err("File is not a valid Astride-Terranova (.terranova) project".to_owned());
        };

        if proj.format_version > Self::CURRENT_VERSION {
            return Err(format!(
                "Project format version {} is newer than supported version {}",
                proj.format_version,
                Self::CURRENT_VERSION
            ));
        }

        fn validate_and_upgrade_terrain(terrain: &mut PlanetTerrain, label: &str) -> Result<(), String> {
            if !(1..=11).contains(&terrain.mesh_level) {
                return Err(format!(
                    "{label}: invalid geodesic mesh level {} (expected 1..=11)",
                    terrain.mesh_level
                ));
            }
            let expected = crate::mesh::GeodesicMesh::expected_cell_count(terrain.mesh_level);
            if terrain.elevation_m.len() != expected
                || terrain.land_mask.len() != expected
                || terrain.bathymetry_hint.len() != expected
                || terrain.shoreline_mod.len() != expected
                || terrain.landmass_id.len() != expected
                || terrain.plate_id.len() != expected
                || terrain.coastline_lock.len() != expected
            {
                return Err(format!(
                    "{label}: terrain cell array length mismatch for L{} (expected {expected})",
                    terrain.mesh_level
                ));
            }
            if terrain.biome_override.len() != expected {
                terrain.biome_override.resize(expected, 0);
            }
            terrain.ensure_relief_mask_len();
            Ok(())
        }

        validate_and_upgrade_terrain(&mut proj.terrain, "Primary world")?;
        proj.planet.clamp_valid();
        for (idx, sw) in proj.secondary_worlds.iter_mut().enumerate() {
            validate_and_upgrade_terrain(&mut sw.terrain, &format!("Secondary world #{idx}"))?;
            sw.planet.clamp_valid();
        }
        Ok(proj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::GeodesicMesh;

    #[test]
    fn project_save_and_load_roundtrip() {
        let mesh = GeodesicMesh::build(3);
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2500.0);
        terrain.elevation_m[0] = 1200.0;
        terrain.land_mask[0] = true;
        let proj = TerranovaProject {
            format_version: TerranovaProject::CURRENT_VERSION,
            simulation_mode: SimulationMode::FastInteractive,
            planet: PlanetParams::default(),
            orbit: OrbitalSystem::default(),
            terrain,
            star_system: Some(StarSystem::default()),
            weather_checkpoint_bytes: None,
            linked_weather_stream_path: None,
            secondary_worlds: Vec::new(),
            climate_forcing_json: None,
            stations: Vec::new(),
            pipeline_stage_states: None,
            last_simulated_stage: None,
        };
        let path = std::env::temp_dir().join("terranova_test_roundtrip.terranova");
        proj.save_to_file(&path).unwrap();
        let loaded = TerranovaProject::load_from_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.planet.name, proj.planet.name);
        assert_eq!(loaded.terrain.elevation_m[0], 1200.0);
        assert!(loaded.terrain.land_mask[0]);
    }
}
