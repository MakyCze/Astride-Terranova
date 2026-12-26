//! Non-destructive `.terranova` project save/load (magic header + gzip-compressed JSON).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};

use crate::insolation::WeatherStation;
use crate::orbit::OrbitalSystem;
use crate::planet::{PlanetParams, SimulationMode};
use crate::system::StarSystem;
use crate::terrain::PlanetTerrain;

const PROJECT_MAGIC: &[u8; 6] = b"TNVA01";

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
}

impl TerranovaProject {
    pub const CURRENT_VERSION: u32 = 3;

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_vec(self)
            .map_err(|e| format!("Failed to serialize Terranova project: {e}"))?;
        // Atomic write via sibling `.tmp` file so a disk/serialization error never truncates an existing save
        let tmp_path = path.with_extension("terranova.tmp");
        {
            let mut file = File::create(&tmp_path)
                .map_err(|e| format!("Failed to create '{}': {e}", tmp_path.display()))?;
            file.write_all(PROJECT_MAGIC)
                .map_err(|e| format!("Failed to write header: {e}"))?;
            let mut enc = GzEncoder::new(file, Compression::default());
            enc.write_all(&json)
                .map_err(|e| format!("Failed to compress project: {e}"))?;
            let mut f = enc
                .finish()
                .map_err(|e| format!("Failed to finish project file: {e}"))?;
            f.flush()
                .map_err(|e| format!("Failed to flush project file: {e}"))?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("Failed to finalize project save '{}': {e}", path.display())
        })?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
        let mut magic = [0u8; 6];
        file.read_exact(&mut magic)
            .map_err(|e| format!("Failed to read project header: {e}"))?;
        if &magic != PROJECT_MAGIC {
            return Err("File is not a valid Astride-Terranova (.terranova) project".to_owned());
        }
        let mut dec = GzDecoder::new(file);
        let mut json = Vec::new();
        dec.read_to_end(&mut json)
            .map_err(|e| format!("Failed to decompress project: {e}"))?;
        let mut proj: Self = serde_json::from_slice(&json)
            .map_err(|e| format!("Failed to deserialize project JSON: {e}"))?;

        if proj.format_version > Self::CURRENT_VERSION {
            return Err(format!(
                "Project format version {} is newer than supported version {}",
                proj.format_version,
                Self::CURRENT_VERSION
            ));
        }

        fn validate_and_upgrade_terrain(terrain: &mut PlanetTerrain, label: &str) -> Result<(), String> {
            if !(1..=10).contains(&terrain.mesh_level) {
                return Err(format!(
                    "{label}: invalid geodesic mesh level {} (expected 1..=10)",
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
