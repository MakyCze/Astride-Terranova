//! Connected-component continent & island segmentation and selection operations.

use std::collections::VecDeque;

use glam::DVec3;
use terranova_core::{
    GeodesicMesh, LandmassClass, LandmassInfo, PlanetParams, PlanetTerrain, ShorelineModifier,
};

/// Recomputes connected-component landmasses on the geodesic sphere and classifies each
/// into Continent / Microcontinent / Island / Archipelago based on physical area.
pub fn segment_landmasses(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
) {
    let n = mesh.cell_count();
    let mut raw_id = vec![0u32; n];
    let mut raw_groups: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::with_capacity(256);

    for start in 0..n {
        if !terrain.land_mask[start] || raw_id[start] != 0 {
            continue;
        }
        let gid = (raw_groups.len() + 1) as u32;
        raw_id[start] = gid;
        queue.push_back(start);
        let mut members = Vec::with_capacity(64);

        while let Some(c) = queue.pop_front() {
            members.push(c);
            for &nb in mesh.cell_neighbors(c) {
                let nbi = nb as usize;
                if terrain.land_mask[nbi] && raw_id[nbi] == 0 {
                    raw_id[nbi] = gid;
                    queue.push_back(nbi);
                }
            }
        }
        raw_groups.push(members);
    }

    let r_km = params.radius_km();
    let planet_area_km2 = params.surface_area_km2().max(1.0);

    // Compute stats per component and sort largest -> smallest
    let mut entries: Vec<(f64, Vec<usize>, DVec3, f32, f32)> = raw_groups
        .into_iter()
        .map(|members| {
            let mut area = 0.0_f64;
            let mut centroid = DVec3::ZERO;
            let mut el_sum = 0.0_f64;
            let mut el_max = f32::NEG_INFINITY;
            for &c in &members {
                let a = mesh.cell_area_km2(c, r_km);
                area += a;
                centroid += mesh.pos_dvec3(c) * a;
                let e = terrain.elevation_m[c];
                el_sum += e as f64;
                if e > el_max {
                    el_max = e;
                }
            }
            let c_unit = if centroid.length_squared() > 1e-12 {
                centroid.normalize()
            } else {
                mesh.pos_dvec3(members[0])
            };
            let mean_el = (el_sum / members.len().max(1) as f64) as f32;
            (area, members, c_unit, mean_el, el_max)
        })
        .collect();

    entries.sort_by(|a, b| b.0.total_cmp(&a.0));

    terrain.landmass_id.fill(0);
    terrain.landmasses.clear();
    terrain.landmasses.reserve(entries.len());

    let mut cont_num = 0usize;
    let mut micro_num = 0usize;
    let mut island_num = 0usize;

    for (rank, (area_km2, members, centroid_unit, mean_elevation_m, max_elevation_m)) in
        entries.into_iter().enumerate()
    {
        let id = (rank + 1) as u32;
        let frac = area_km2 / planet_area_km2;
        let (class, name) = if frac >= 0.025 {
            cont_num += 1;
            (LandmassClass::Continental, format!("Continent {cont_num}"))
        } else if frac >= 0.004 {
            micro_num += 1;
            (
                LandmassClass::Microcontinent,
                format!("Microcontinent {micro_num}"),
            )
        } else {
            island_num += 1;
            (LandmassClass::Island, format!("Island {island_num}"))
        };

        for &c in &members {
            terrain.landmass_id[c] = id;
        }

        terrain.landmasses.push(LandmassInfo {
            id,
            name,
            class,
            cell_count: members.len(),
            area_km2,
            centroid_unit,
            mean_elevation_m,
            max_elevation_m,
        });
    }
}

/// Raises or lowers all cells belonging to `landmass_id` by `delta_m`.
pub fn shift_landmass_elevation(
    terrain: &mut PlanetTerrain,
    landmass_id: u32,
    delta_m: f32,
    sea_level_m: f32,
    min_bath_m: f32,
    max_el_m: f32,
) {
    if landmass_id == 0 {
        return;
    }
    terrain.two_tone_mode = false;
    for i in 0..terrain.cell_count() {
        if terrain.landmass_id[i] == landmass_id {
            terrain.elevation_m[i] =
                (terrain.elevation_m[i] + delta_m).clamp(min_bath_m, max_el_m);
            terrain.land_mask[i] = terrain.elevation_m[i] >= sea_level_m;
        }
    }
}

/// Submerges the selected landmass back into ocean.
pub fn erase_landmass(terrain: &mut PlanetTerrain, landmass_id: u32, sea_level_m: f32) {
    if landmass_id == 0 {
        return;
    }
    for i in 0..terrain.cell_count() {
        if terrain.landmass_id[i] == landmass_id {
            terrain.land_mask[i] = false;
            terrain.elevation_m[i] = sea_level_m - 2200.0;
        }
    }
}

/// Keeps only the selected landmass and submerges all others.
pub fn keep_only_landmass(terrain: &mut PlanetTerrain, landmass_id: u32, sea_level_m: f32) {
    if landmass_id == 0 {
        return;
    }
    for i in 0..terrain.cell_count() {
        if terrain.land_mask[i] && terrain.landmass_id[i] != landmass_id {
            terrain.land_mask[i] = false;
            terrain.elevation_m[i] = sea_level_m - 2200.0;
        }
    }
}

/// Tags the entire shoreline band of a specific landmass with a `ShorelineModifier`.
pub fn apply_shoreline_to_landmass(
    mesh: &GeodesicMesh,
    terrain: &mut PlanetTerrain,
    landmass_id: u32,
    modifier: ShorelineModifier,
) {
    if landmass_id == 0 {
        return;
    }
    let n = mesh.cell_count();
    let mut coast_band = Vec::new();
    for i in 0..n {
        if terrain.landmass_id[i] != landmass_id {
            continue;
        }
        let near_sea = mesh
            .cell_neighbors(i)
            .iter()
            .any(|&nb| !terrain.land_mask[nb as usize]);
        if near_sea {
            coast_band.push(i);
            for &nb in mesh.cell_neighbors(i) {
                let nbi = nb as usize;
                coast_band.push(nbi);
                // Expand 1 additional hop offshore so shelf modifiers like CoralReef tag nearshore reefs
                if !terrain.land_mask[nbi] {
                    for &nb2 in mesh.cell_neighbors(nbi) {
                        if !terrain.land_mask[nb2 as usize] {
                            coast_band.push(nb2 as usize);
                        }
                    }
                }
            }
        }
    }
    for idx in coast_band {
        terrain.shoreline_mod[idx] = modifier;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn segmentation_finds_all_land_cells() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());
        let sum_cells: usize = terrain.landmasses.iter().map(|l| l.cell_count).sum();
        let mask_cells = terrain.land_mask.iter().filter(|&&b| b).count();
        assert_eq!(sum_cells, mask_cells);
        assert!(!terrain.landmasses.is_empty());
    }
}
