//! Per-cell planetary terrain fields, landmasses, and paintable shoreline modifiers.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::mesh::GeodesicMesh;

/// Paintable coastal geomorphology modifier controlling how coastlines transition
/// between sea level, continental shelf, and inland elevation (and local coastal lift).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ShorelineModifier {
    /// Normal gentle beach / coastal plain transitioning smoothly to shallow shelf.
    #[default]
    NormalBeach = 0,
    /// Steep sea cliffs / uplifted coastal escarpment right at the shoreline.
    Cliff = 1,
    /// Deep, steep glacially carved coastal fjords and narrow sea inlets.
    Fjord = 2,
    /// Broad low-lying alluvial river delta / tidal flats / coastal marsh.
    DeltaMarsh = 3,
    /// Shallow offshore lagoon & barrier reef terrace.
    CoralReef = 4,
}

impl ShorelineModifier {
    pub const ALL: [Self; 5] = [
        Self::NormalBeach,
        Self::Cliff,
        Self::Fjord,
        Self::DeltaMarsh,
        Self::CoralReef,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::NormalBeach => "Normal (Beaches / Shelf)",
            Self::Cliff => "Cliffs / Escarpment",
            Self::Fjord => "Fjords (Steep Glacial)",
            Self::DeltaMarsh => "Deltas / Marshes",
            Self::CoralReef => "Coral / Barrier Reefs",
        }
    }

    pub fn overlay_rgb(self) -> [u8; 3] {
        match self {
            Self::NormalBeach => [235, 210, 145],
            Self::Cliff => [215, 75, 65],
            Self::Fjord => [115, 165, 245],
            Self::DeltaMarsh => [80, 195, 130],
            Self::CoralReef => [65, 225, 215],
        }
    }
}

/// Paintable elevation-range / geomorphological relief mask (NOT exact heights — target height
/// bands used to synthesize non-tectonic terrain on Two-Tone maps and infer backward tectonics).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TerrainRegionKind {
    #[default]
    Auto = 0,
    Flatlands = 1,
    Lowlands = 2,
    Hills = 3,
    Midlands = 4,
    Highlands = 5,
    Mountains = 6,
    ExtremePeaks = 7,
    Cliffs = 8,
    RiftValley = 9,
    ShallowShelf = 10,
    AbyssalPlain = 11,
    OceanRidge = 12,
    DeepTrench = 13,
}

impl TerrainRegionKind {
    pub const ALL: [Self; 14] = [
        Self::Auto,
        Self::Flatlands,
        Self::Lowlands,
        Self::Hills,
        Self::Midlands,
        Self::Highlands,
        Self::Mountains,
        Self::ExtremePeaks,
        Self::Cliffs,
        Self::RiftValley,
        Self::ShallowShelf,
        Self::AbyssalPlain,
        Self::OceanRidge,
        Self::DeepTrench,
    ];

    pub const LAND_REGIONS: [Self; 10] = [
        Self::Auto,
        Self::Flatlands,
        Self::Lowlands,
        Self::Hills,
        Self::Midlands,
        Self::Highlands,
        Self::Mountains,
        Self::ExtremePeaks,
        Self::Cliffs,
        Self::RiftValley,
    ];

    pub const OCEAN_REGIONS: [Self; 5] = [
        Self::Auto,
        Self::ShallowShelf,
        Self::AbyssalPlain,
        Self::OceanRidge,
        Self::DeepTrench,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Unpainted)",
            Self::Flatlands => "Flatlands / Plains",
            Self::Lowlands => "Lowlands / Coastal",
            Self::Hills => "Hills / Rolling",
            Self::Midlands => "Midlands / Foothills",
            Self::Highlands => "Highlands / Plateau",
            Self::Mountains => "Mountains / Alpine",
            Self::ExtremePeaks => "Extreme Peaks",
            Self::Cliffs => "Cliffs / Escarpment",
            Self::RiftValley => "Rift Valley / Dry Basin",
            Self::ShallowShelf => "Ocean: Shallow Shelf",
            Self::AbyssalPlain => "Ocean: Abyssal Plain",
            Self::OceanRidge => "Ocean: Mid-Ocean Ridge",
            Self::DeepTrench => "Ocean: Deep Trench",
        }
    }

    pub fn is_ocean_region(self) -> bool {
        matches!(
            self,
            Self::ShallowShelf | Self::AbyssalPlain | Self::OceanRidge | Self::DeepTrench
        )
    }

    pub fn overlay_rgb(self) -> [u8; 3] {
        match self {
            Self::Auto => [92, 102, 118],
            Self::Flatlands => [156, 212, 118],
            Self::Lowlands => [96, 178, 108],
            Self::Hills => [194, 206, 102],
            Self::Midlands => [218, 172, 92],
            Self::Highlands => [198, 128, 78],
            Self::Mountains => [162, 106, 92],
            Self::ExtremePeaks => [236, 234, 242],
            Self::Cliffs => [224, 78, 72],
            Self::RiftValley => [186, 134, 198],
            Self::ShallowShelf => [76, 188, 224],
            Self::AbyssalPlain => [26, 62, 128],
            Self::OceanRidge => [64, 152, 168],
            Self::DeepTrench => [46, 36, 122],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LandmassClass {
    Continental,
    Microcontinent,
    Island,
    Archipelago,
}

impl LandmassClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::Continental => "Continent",
            Self::Microcontinent => "Microcontinent",
            Self::Island => "Island",
            Self::Archipelago => "Archipelago",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandmassInfo {
    pub id: u32,
    pub name: String,
    pub class: LandmassClass,
    pub cell_count: usize,
    pub area_km2: f64,
    pub centroid_unit: DVec3,
    pub mean_elevation_m: f32,
    pub max_elevation_m: f32,
}

/// Complete planetary surface state stored on the geodesic spherical mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanetTerrain {
    pub mesh_level: u8,
    /// Elevation in meters relative to datum (`0.0 m`). Positive = land, negative = ocean.
    pub elevation_m: Vec<f32>,
    /// True when operating in flat Two-Tone (no terrain heightmap) land/sea mask mode.
    pub two_tone_mode: bool,
    /// Explicit land/ocean mask (`true` = land). Always synchronized with `elevation_m >= sea_level`
    /// in heightmap mode, or authoritative in two-tone mode.
    pub land_mask: Vec<bool>,
    /// Optional painted ocean depth hint in `[-1.0, 1.0]` (`-1` = abyssal/trench, `0` = auto, `+1` = shallow shelf).
    pub bathymetry_hint: Vec<f32>,
    /// Paintable shoreline geomorphology modifier per cell.
    pub shoreline_mod: Vec<ShorelineModifier>,
    /// Connected-component landmass ID (`0` = ocean, `1..=N` = distinct landmass).
    pub landmass_id: Vec<u32>,
    /// Summary metadata for each detected landmass.
    pub landmasses: Vec<LandmassInfo>,
    /// Tectonic plate assignment per cell (populated in Milestone 2).
    pub plate_id: Vec<u16>,
    /// Coastline lock strength `0.0..1.0` for pre-based tectonic uplift (Milestone 2).
    pub coastline_lock: Vec<f32>,
    /// Optional user-painted target biome ID per cell (`0` = none, `1..` = biome id + 1) for compact RAM at L8–L10.
    pub biome_override: Vec<u16>,
    /// Paintable elevation-range / height-biome relief mask per cell (for Two-Tone terrain synthesis & backward tectonics).
    #[serde(default)]
    pub relief_mask: Vec<TerrainRegionKind>,
}

impl PlanetTerrain {
    /// Creates a blank all-ocean canvas at the mesh's resolution.
    pub fn new_ocean(mesh: &GeodesicMesh, default_ocean_depth_m: f32) -> Self {
        let n = mesh.cell_count();
        Self {
            mesh_level: mesh.level,
            elevation_m: vec![default_ocean_depth_m; n],
            two_tone_mode: false,
            land_mask: vec![false; n],
            bathymetry_hint: vec![0.0; n],
            shoreline_mod: vec![ShorelineModifier::NormalBeach; n],
            landmass_id: vec![0; n],
            landmasses: Vec::new(),
            plate_id: vec![0; n],
            coastline_lock: vec![1.0; n],
            biome_override: vec![0; n],
            relief_mask: vec![TerrainRegionKind::Auto; n],
        }
    }

    /// Converts the surface into a completely dry world (preserving 100% of existing terrain elevations
    /// and basins, simply removing all standing oceans/liquids).
    pub fn apply_dry_surface_mode(&mut self) {
        self.land_mask.fill(true);
    }

    /// Ensures `relief_mask` matches `cell_count()` (safe upgrade path for older `.terranova` files).
    pub fn ensure_relief_mask_len(&mut self) {
        let n = self.elevation_m.len();
        if self.relief_mask.len() != n {
            self.relief_mask.resize(n, TerrainRegionKind::Auto);
        }
    }

    pub fn cell_count(&self) -> usize {
        self.elevation_m.len()
    }

    /// Synchronizes `land_mask` from `elevation_m >= sea_level_m`, optionally preserving
    /// landlocked dry depressions down to `min_dry_land_m` that are not connected to the global ocean.
    pub fn sync_land_mask_from_elevation(&mut self, sea_level_m: f32) {
        for (m, &e) in self.land_mask.iter_mut().zip(self.elevation_m.iter()) {
            *m = e >= sea_level_m;
        }
    }

    /// Flood-fills ocean connectivity from the deepest sea basins so enclosed inland depressions
    /// below `sea_level_m` (down to `min_dry_land_m`) remain **dry below-sea-level land**!
    pub fn classify_ocean_and_dry_depressions(
        &mut self,
        mesh: &GeodesicMesh,
        sea_level_m: f32,
        min_dry_land_m: f32,
    ) {
        use std::collections::VecDeque;

        let n = self.cell_count();
        if min_dry_land_m >= sea_level_m - 1.0 {
            self.sync_land_mask_from_elevation(sea_level_m);
            return;
        }

        // Seed ocean flood-fill from cells deeper than `min_dry_land_m` (guaranteed true ocean basins)
        let mut is_ocean = vec![false; n];
        let mut queue = VecDeque::with_capacity(n / 8);
        for i in 0..n {
            if self.elevation_m[i] < min_dry_land_m {
                is_ocean[i] = true;
                queue.push_back(i);
            }
        }
        // Fallback if no cell is below min_dry_land_m: seed from lowest cell below sea level
        if queue.is_empty() {
            if let Some((min_i, &min_e)) = self
                .elevation_m
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
            {
                if min_e < sea_level_m {
                    is_ocean[min_i] = true;
                    queue.push_back(min_i);
                }
            }
        }

        while let Some(c) = queue.pop_front() {
            for &nb in mesh.cell_neighbors(c) {
                let nbi = nb as usize;
                if !is_ocean[nbi] && self.elevation_m[nbi] < sea_level_m {
                    is_ocean[nbi] = true;
                    queue.push_back(nbi);
                }
            }
        }

        for i in 0..n {
            self.land_mask[i] = !is_ocean[i];
        }
    }

    /// Converts two-tone land mask into flat elevation (`+350 m` land, `-2800 m` ocean or bathymetry hint).
    pub fn apply_two_tone_flat_elevation(&mut self, sea_level_m: f32) {
        for i in 0..self.cell_count() {
            if self.land_mask[i] {
                self.elevation_m[i] = sea_level_m + 350.0;
            } else {
                let hint = self.bathymetry_hint[i].clamp(-1.0, 1.0);
                // hint = +1 => shallow shelf (-180 m), 0 => -2800 m, -1 => abyssal (-7200 m)
                let depth = if hint >= 0.0 {
                    -2800.0 * (1.0 - hint) + (-180.0) * hint
                } else {
                    -2800.0 * (1.0 + hint) + (-7200.0) * (-hint)
                };
                self.elevation_m[i] = sea_level_m + depth;
            }
        }
    }

    /// Fraction of planet surface area currently above sea level.
    pub fn land_area_fraction(&self, mesh: &GeodesicMesh) -> f64 {
        let mut land_sr = 0.0_f64;
        let mut total_sr = 0.0_f64;
        for (i, &sr) in mesh.cell_steradians.iter().enumerate() {
            let sr = sr as f64;
            total_sr += sr;
            if self.land_mask[i] {
                land_sr += sr;
            }
        }
        if total_sr > 0.0 {
            land_sr / total_sr
        } else {
            0.0
        }
    }

    /// Resamples this terrain onto a new geodesic mesh level (parallelized for fast L8–L10 upgrades).
    pub fn resample_to_mesh(&self, old_mesh: &GeodesicMesh, new_mesh: &GeodesicMesh, sea_level_m: f32) -> Self {
        use rayon::prelude::*;

        let n = new_mesh.cell_count();
        let mut out = Self::new_ocean(new_mesh, -2800.0);
        out.two_tone_mode = self.two_tone_mode;

        let sampled: Vec<(f32, f32, f32, ShorelineModifier, u16, u16, TerrainRegionKind, bool)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let p = new_mesh.pos_dvec3(i);
                let ([i0, i1, i2], [w0, w1, w2]) = old_mesh.locate_barycentric(p);
                let nearest = if w0 >= w1 && w0 >= w2 {
                    i0
                } else if w1 >= w2 {
                    i1
                } else {
                    i2
                };

                let el = (self.elevation_m[i0] as f64 * w0
                    + self.elevation_m[i1] as f64 * w1
                    + self.elevation_m[i2] as f64 * w2) as f32;
                let bath = (self.bathymetry_hint[i0] as f64 * w0
                    + self.bathymetry_hint[i1] as f64 * w1
                    + self.bathymetry_hint[i2] as f64 * w2) as f32;
                let lock = (self.coastline_lock[i0] as f64 * w0
                    + self.coastline_lock[i1] as f64 * w1
                    + self.coastline_lock[i2] as f64 * w2) as f32;
                let sm = self.shoreline_mod[nearest];
                let pid = self.plate_id[nearest];
                let bio = self.biome_override[nearest];
                let rel = self
                    .relief_mask
                    .get(nearest)
                    .copied()
                    .unwrap_or(TerrainRegionKind::Auto);
                let is_land = if self.two_tone_mode {
                    self.land_mask[nearest]
                } else {
                    // Preserve enclosed below-sea-level dry basins (all 3 enclosing coarse cells are land)
                    // without turning underwater coastal slopes into blocky land staircases!
                    el >= sea_level_m
                        || (self.land_mask[i0] && self.land_mask[i1] && self.land_mask[i2])
                };
                (el, bath, lock, sm, pid, bio, rel, is_land)
            })
            .collect();

        for (i, (el, bath, lock, sm, pid, bio, rel, is_land)) in sampled.into_iter().enumerate() {
            out.elevation_m[i] = el;
            out.bathymetry_hint[i] = bath;
            out.coastline_lock[i] = lock;
            out.shoreline_mod[i] = sm;
            out.plate_id[i] = pid;
            out.biome_override[i] = bio;
            out.relief_mask[i] = rel;
            out.land_mask[i] = is_land;
        }

        out
    }

    /// Computes true coastline cells (land cells that have at least one ocean neighbor).
    pub fn coastal_land_cells(&self, mesh: &GeodesicMesh) -> Vec<bool> {
        let n = self.cell_count();
        let mut is_coast = vec![false; n];
        for i in 0..n {
            if !self.land_mask[i] {
                continue;
            }
            for &nb in mesh.cell_neighbors(i) {
                if !self.land_mask[nb as usize] {
                    is_coast[i] = true;
                    break;
                }
            }
        }
        is_coast
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enclosed_below_sea_level_basin_stays_dry_land() {
        let mesh = GeodesicMesh::build(3);
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -3000.0);

        // Create a continent around cell 0: cell 0 and all its neighbors are high land,
        // except cell 0 itself dips to -250 m (above min_dry_land_m = -430 m)
        let center = 0usize;
        terrain.elevation_m[center] = -250.0;
        for &nb in mesh.cell_neighbors(center) {
            terrain.elevation_m[nb as usize] = 600.0;
        }

        terrain.classify_ocean_and_dry_depressions(&mesh, 0.0, -430.0);
        assert!(
            terrain.land_mask[center],
            "enclosed depression above min_dry_land_m should remain dry land"
        );
        // Far ocean cells must remain ocean
        let far_cell = mesh.cell_count() - 1;
        assert!(!terrain.land_mask[far_cell]);
    }
}
