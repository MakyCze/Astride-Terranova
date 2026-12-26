//! Publication-grade **SVG** and **GeoJSON** (`FeatureCollection`) planetary vector exporters
//! covering Coastlines, Strahler-scaled Rivers, Watershed Basin Divides, and Tectonic Plate Boundaries.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use terranova_climate::HydrologyState;
use terranova_core::{GeodesicMesh, PlanetTerrain, lat_lon_from_unit, uv_from_unit};
use terranova_tectonics::{BoundaryKind, TectonicState};

/// Controls which vector layers and visual styling are included in SVG & GeoJSON exports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorExportOptions {
    pub include_coastlines: bool,
    pub include_rivers: bool,
    pub include_basins: bool,
    pub include_plates: bool,
    pub min_river_strahler: u8,
    pub svg_width: u32,
    pub svg_height: u32,
}

impl Default for VectorExportOptions {
    fn default() -> Self {
        Self {
            include_coastlines: true,
            include_rivers: true,
            include_basins: true,
            include_plates: true,
            min_river_strahler: 2,
            svg_width: 2048,
            svg_height: 1024,
        }
    }
}

/// Extracts dual-edge midpoint boundary segments between cells where `predicate(cell_a, cell_b)` is true.
fn extract_boundary_segments<F>(mesh: &GeodesicMesh, mut is_boundary: F) -> Vec<(DVec3, DVec3)>
where
    F: FnMut(usize, usize) -> bool,
{
    let n = mesh.cell_count();
    let mut segs = Vec::new();
    for i in 0..n {
        let nbrs = mesh.cell_neighbors(i);
        let deg = nbrs.len();
        if deg < 3 {
            continue;
        }
        let pi = mesh.pos_dvec3(i);
        for k in 0..deg {
            let j = nbrs[k] as usize;
            if j <= i || !is_boundary(i, j) {
                continue;
            }
            // Dual Voronoi edge separating cell `i` and cell `j` connects the two shared triangle circumcenters!
            let j_prev = nbrs[(k + deg - 1) % deg] as usize;
            let j_next = nbrs[(k + 1) % deg] as usize;
            let pj = mesh.pos_dvec3(j);
            let p_prev = mesh.pos_dvec3(j_prev);
            let p_next = mesh.pos_dvec3(j_next);
            let v0 = (pi + pj + p_prev).normalize();
            let v1 = (pi + pj + p_next).normalize();
            segs.push((v0, v1));
        }
    }
    segs
}

/// Chains unordered spherical segments `(a, b)` into clean continuous polylines by quantized endpoint matching.
fn chain_segments(segs: &[(DVec3, DVec3)]) -> Vec<Vec<DVec3>> {
    if segs.is_empty() {
        return Vec::new();
    }
    let key_of = |p: DVec3| -> (i32, i32, i32) {
        (
            (p.x * 100_000.0).round() as i32,
            (p.y * 100_000.0).round() as i32,
            (p.z * 100_000.0).round() as i32,
        )
    };
    let mut adj: HashMap<(i32, i32, i32), Vec<(usize, bool)>> = HashMap::with_capacity(segs.len());
    for (si, &(a, b)) in segs.iter().enumerate() {
        adj.entry(key_of(a)).or_default().push((si, false));
        adj.entry(key_of(b)).or_default().push((si, true));
    }

    let mut used = vec![false; segs.len()];
    let mut lines = Vec::new();

    for start_i in 0..segs.len() {
        if used[start_i] {
            continue;
        }
        used[start_i] = true;
        let (a0, b0) = segs[start_i];
        let mut chain = vec![a0, b0];

        // Extend forward from tail
        loop {
            let tail_k = key_of(*chain.last().unwrap());
            let next_opt = adj.get(&tail_k).and_then(|list| {
                list.iter()
                    .copied()
                    .find(|&(si, _)| !used[si])
            });
            let Some((si, is_b)) = next_opt else {
                break;
            };
            used[si] = true;
            let (sa, sb) = segs[si];
            chain.push(if is_b { sa } else { sb });
        }

        // Extend backward from head
        chain.reverse();
        loop {
            let tail_k = key_of(*chain.last().unwrap());
            let next_opt = adj.get(&tail_k).and_then(|list| {
                list.iter()
                    .copied()
                    .find(|&(si, _)| !used[si])
            });
            let Some((si, is_b)) = next_opt else {
                break;
            };
            used[si] = true;
            let (sa, sb) = segs[si];
            chain.push(if is_b { sa } else { sb });
        }

        lines.push(chain);
    }
    lines
}

/// Splits a spherical polyline into antimeridian-safe `(lon_deg, lat_deg)` runs,
/// clipping and interpolating cleanly at `±180°` so coastlines, rivers, and plates have zero gaps!
fn split_lon_lat_runs(pts: &[DVec3]) -> Vec<Vec<(f64, f64)>> {
    let mut runs = Vec::new();
    let mut cur: Vec<(f64, f64)> = Vec::new();
    for &p in pts {
        let (lat, lon) = lat_lon_from_unit(p);
        let ll = (lon.to_degrees(), lat.to_degrees());
        if let Some(&(prev_lon, prev_lat)) = cur.last() {
            let dlon = ll.0 - prev_lon;
            if dlon.abs() > 180.0 {
                // Unwrap across the ±180° antimeridian and linearly interpolate crossing latitude
                let (edge_out, edge_in, unwrapped_lon) = if dlon > 180.0 {
                    // Crossed westward: prev_lon near -180°, ll.0 near +180°
                    (-180.0_f64, 180.0_f64, ll.0 - 360.0)
                } else {
                    // Crossed eastward: prev_lon near +180°, ll.0 near -180°
                    (180.0_f64, -180.0_f64, ll.0 + 360.0)
                };
                let denom = unwrapped_lon - prev_lon;
                let t = if denom.abs() > 1e-9 {
                    ((edge_out - prev_lon) / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let lat_cross = prev_lat + (ll.1 - prev_lat) * t;
                cur.push((edge_out, lat_cross));
                if cur.len() >= 2 {
                    runs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                cur.push((edge_in, lat_cross));
            }
        }
        cur.push(ll);
    }
    if cur.len() >= 2 {
        runs.push(cur);
    }
    runs
}

struct RiverChain {
    pts: Vec<DVec3>,
    strahler: u8,
    discharge_m3s: f32,
    endorheic: bool,
}

fn extract_river_chains(
    mesh: &GeodesicMesh,
    hydro: &HydrologyState,
    min_strahler: u8,
) -> Vec<RiverChain> {
    let n = mesh.cell_count().min(hydro.flow_receiver.len());
    let mut in_deg = vec![0u32; n];
    for i in 0..n {
        if hydro.strahler_order[i] < min_strahler {
            continue;
        }
        let r = hydro.flow_receiver[i];
        if r != u32::MAX && (r as usize) < n {
            in_deg[r as usize] += 1;
        }
    }

    let mut visited = vec![false; n];
    let mut chains = Vec::new();
    // Start from headwaters (`in_deg == 0`), then any remaining junctions
    for pass in 0..2 {
        for start in 0..n {
            if visited[start] || hydro.strahler_order[start] < min_strahler {
                continue;
            }
            if pass == 0 && in_deg[start] != 0 {
                continue;
            }
            let r0 = hydro.flow_receiver[start];
            if r0 == u32::MAX || (r0 as usize) >= n {
                continue;
            }
            let mut pts = vec![mesh.pos_dvec3(start)];
            let cur_ord = hydro.strahler_order[start];
            let mut max_q = hydro.discharge_m3s[start];
            let endo = hydro.basin_is_endorheic[start];

            let mut cur = start;
            let mut guard = 0usize;
            let max_hops = n.max(2048);
            while guard < max_hops {
                guard += 1;
                visited[cur] = true;
                let nxt = hydro.flow_receiver[cur];
                if nxt == u32::MAX || (nxt as usize) >= n {
                    break;
                }
                let ni = nxt as usize;
                pts.push(mesh.pos_dvec3(ni));
                // Break cleanly at Strahler order confluences (sharing the junction vertex so
                // geometry stays connected while small tributaries keep their true order/width!)
                if visited[ni] || hydro.strahler_order[ni] != cur_ord {
                    break;
                }
                max_q = max_q.max(hydro.discharge_m3s[ni]);
                cur = ni;
            }
            if pts.len() >= 2 {
                chains.push(RiverChain {
                    pts,
                    strahler: cur_ord,
                    discharge_m3s: max_q,
                    endorheic: endo,
                });
            }
        }
    }
    chains
}

/// Exports Coastlines, Major Rivers, Watershed Basins, and Tectonic Plate Boundaries as a clean layered **SVG** map.
pub fn export_vectors_svg(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    tectonics: Option<&TectonicState>,
    hydrology: Option<&HydrologyState>,
    opts: &VectorExportOptions,
) -> Result<(), String> {
    let w = opts.svg_width.max(256) as f64;
    let h = opts.svg_height.max(128) as f64;
    let mut svg = String::with_capacity(64 * 1024);

    svg.push_str(&format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"{w:.0}\" height=\"{h:.0}\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#0b1322\"/>\n"
    ));

    let write_path_d = |run: &[(f64, f64)]| -> String {
        let mut d = String::with_capacity(run.len() * 14);
        for (idx, &(lon_deg, lat_deg)) in run.iter().enumerate() {
            let x = ((lon_deg / 360.0) + 0.5).clamp(0.0, 1.0) * w;
            let y = (0.5 - lat_deg / 180.0).clamp(0.0, 1.0) * h;
            if idx == 0 {
                d.push_str(&format!("M{x:.1},{y:.1}"));
            } else {
                d.push_str(&format!(" L{x:.1},{y:.1}"));
            }
        }
        d
    };

    // Layer 1: Graticule (30° grid)
    svg.push_str("<g id=\"graticule\" fill=\"none\" stroke=\"#1d2e4a\" stroke-width=\"0.7\">\n");
    for lat in (-60..=60).step_by(30) {
        let y = (0.5 - lat as f64 / 180.0) * h;
        svg.push_str(&format!("  <line x1=\"0\" y1=\"{y:.1}\" x2=\"{w:.0}\" y2=\"{y:.1}\"/>\n"));
    }
    for lon in (-150..=150).step_by(30) {
        let x = (lon as f64 / 360.0 + 0.5) * w;
        svg.push_str(&format!("  <line x1=\"{x:.1}\" y1=\"0\" x2=\"{x:.1}\" y2=\"{h:.0}\"/>\n"));
    }
    svg.push_str("</g>\n");

    // Layer 2: Watershed / Rainfall Basin Divides
    if opts.include_basins {
        if let Some(hy) = hydrology {
            let segs = extract_boundary_segments(mesh, |a, b| {
                a < hy.basin_id.len()
                    && b < hy.basin_id.len()
                    && terrain.land_mask[a]
                    && terrain.land_mask[b]
                    && hy.basin_id[a] != 0
                    && hy.basin_id[b] != 0
                    && hy.basin_id[a] != hy.basin_id[b]
            });
            let chains = chain_segments(&segs);
            svg.push_str("<g id=\"watershed_basins\" fill=\"none\" stroke=\"#6c88a8\" stroke-opacity=\"0.42\" stroke-width=\"0.9\">\n");
            for ch in &chains {
                for run in split_lon_lat_runs(ch) {
                    svg.push_str(&format!("  <path d=\"{}\"/>\n", write_path_d(&run)));
                }
            }
            svg.push_str("</g>\n");
        }
    }

    // Layer 3: Coastlines
    if opts.include_coastlines {
        let segs = extract_boundary_segments(mesh, |a, b| {
            terrain.land_mask[a] != terrain.land_mask[b]
        });
        let chains = chain_segments(&segs);
        svg.push_str("<g id=\"coastlines\" fill=\"none\" stroke=\"#d8e8f8\" stroke-width=\"1.45\" stroke-linecap=\"round\" stroke-linejoin=\"round\">\n");
        for ch in &chains {
            for run in split_lon_lat_runs(ch) {
                svg.push_str(&format!("  <path d=\"{}\"/>\n", write_path_d(&run)));
            }
        }
        svg.push_str("</g>\n");
    }

    // Layer 4: Major Rivers (Strahler-scaled!)
    if opts.include_rivers {
        if let Some(hy) = hydrology {
            let rivers = extract_river_chains(mesh, hy, opts.min_river_strahler.max(1));
            svg.push_str("<g id=\"rivers\" fill=\"none\" stroke-linecap=\"round\" stroke-linejoin=\"round\">\n");
            for rv in &rivers {
                let sw = (0.7 + (rv.strahler.saturating_sub(1) as f64) * 0.55).clamp(0.7, 4.2);
                let col = if rv.endorheic { "#48d2d2" } else { "#4faeff" };
                for run in split_lon_lat_runs(&rv.pts) {
                    svg.push_str(&format!(
                        "  <path d=\"{}\" stroke=\"{col}\" stroke-width=\"{sw:.2}\"/>\n",
                        write_path_d(&run)
                    ));
                }
            }
            svg.push_str("</g>\n");
        }
    }

    // Layer 5: Tectonic Plate Boundaries
    if opts.include_plates {
        if let Some(tec) = tectonics {
            let segs = extract_boundary_segments(mesh, |a, b| {
                terrain.plate_id[a] != 0
                    && terrain.plate_id[b] != 0
                    && terrain.plate_id[a] != terrain.plate_id[b]
            });
            let chains = chain_segments(&segs);
            svg.push_str("<g id=\"tectonic_plates\" fill=\"none\" stroke=\"#ff8a4c\" stroke-width=\"1.5\" stroke-dasharray=\"6,4\">\n");
            let _ = tec;
            for ch in &chains {
                for run in split_lon_lat_runs(ch) {
                    svg.push_str(&format!("  <path d=\"{}\"/>\n", write_path_d(&run)));
                }
            }
            svg.push_str("</g>\n");
        }
    }

    svg.push_str("</svg>\n");
    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create SVG '{}': {e}", path.display()))?;
    file.write_all(svg.as_bytes())
        .map_err(|e| format!("Failed to write SVG '{}': {e}", path.display()))?;
    Ok(())
}

/// Exports Coastlines, Major Rivers, Watershed Basins, and Tectonic Plate Boundaries as standard **GeoJSON** (`FeatureCollection`).
pub fn export_vectors_geojson(
    path: &Path,
    mesh: &GeodesicMesh,
    terrain: &PlanetTerrain,
    tectonics: Option<&TectonicState>,
    hydrology: Option<&HydrologyState>,
    opts: &VectorExportOptions,
) -> Result<(), String> {
    let mut features: Vec<Value> = Vec::new();

    let push_linestrings = |features: &mut Vec<Value>, runs: Vec<Vec<(f64, f64)>>, props: Value| {
        for run in runs {
            let coords: Vec<[f64; 2]> = run
                .into_iter()
                .map(|(lon, lat)| [(lon * 1000.0).round() / 1000.0, (lat * 1000.0).round() / 1000.0])
                .collect();
            features.push(json!({
                "type": "Feature",
                "properties": props,
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords
                }
            }));
        }
    };

    if opts.include_coastlines {
        let segs = extract_boundary_segments(mesh, |a, b| {
            terrain.land_mask[a] != terrain.land_mask[b]
        });
        for ch in chain_segments(&segs) {
            push_linestrings(
                &mut features,
                split_lon_lat_runs(&ch),
                json!({ "layer": "coastline" }),
            );
        }
    }

    if opts.include_rivers {
        if let Some(hy) = hydrology {
            for rv in extract_river_chains(mesh, hy, opts.min_river_strahler.max(1)) {
                push_linestrings(
                    &mut features,
                    split_lon_lat_runs(&rv.pts),
                    json!({
                        "layer": "river",
                        "strahler_order": rv.strahler,
                        "discharge_m3s": (rv.discharge_m3s * 10.0).round() / 10.0,
                        "endorheic": rv.endorheic
                    }),
                );
            }
        }
    }

    if opts.include_basins {
        if let Some(hy) = hydrology {
            let segs = extract_boundary_segments(mesh, |a, b| {
                a < hy.basin_id.len()
                    && b < hy.basin_id.len()
                    && terrain.land_mask[a]
                    && terrain.land_mask[b]
                    && hy.basin_id[a] != 0
                    && hy.basin_id[b] != 0
                    && hy.basin_id[a] != hy.basin_id[b]
            });
            for ch in chain_segments(&segs) {
                push_linestrings(
                    &mut features,
                    split_lon_lat_runs(&ch),
                    json!({ "layer": "watershed_divide" }),
                );
            }
        }
    }

    if opts.include_plates {
        if let Some(tec) = tectonics {
            let classify = |a: usize, b: usize| -> &'static str {
                let ka = tec.boundary_kind.get(a).copied().unwrap_or(BoundaryKind::Interior);
                let kb = tec.boundary_kind.get(b).copied().unwrap_or(BoundaryKind::Interior);
                match (ka, kb) {
                    (
                        BoundaryKind::ContinentContinentConvergent
                        | BoundaryKind::OceanContinentSubduction
                        | BoundaryKind::OceanOceanSubduction,
                        _,
                    )
                    | (
                        _,
                        BoundaryKind::ContinentContinentConvergent
                        | BoundaryKind::OceanContinentSubduction
                        | BoundaryKind::OceanOceanSubduction,
                    ) => "convergent",
                    (
                        BoundaryKind::OceanOceanDivergent | BoundaryKind::ContinentContinentDivergent,
                        _,
                    )
                    | (
                        _,
                        BoundaryKind::OceanOceanDivergent | BoundaryKind::ContinentContinentDivergent,
                    ) => "divergent",
                    (BoundaryKind::Transform, _) | (_, BoundaryKind::Transform) => "transform",
                    _ => "plate_boundary",
                }
            };
            let mut by_kind: HashMap<&'static str, Vec<(DVec3, DVec3)>> = HashMap::new();
            let n = mesh.cell_count();
            for i in 0..n {
                let nbrs = mesh.cell_neighbors(i);
                let deg = nbrs.len();
                if deg < 3 || terrain.plate_id[i] == 0 {
                    continue;
                }
                let pi = mesh.pos_dvec3(i);
                for k in 0..deg {
                    let j = nbrs[k] as usize;
                    if j <= i || terrain.plate_id[j] == 0 || terrain.plate_id[i] == terrain.plate_id[j] {
                        continue;
                    }
                    let pj = mesh.pos_dvec3(j);
                    let v0 = (pi + pj + mesh.pos_dvec3(nbrs[(k + deg - 1) % deg] as usize)).normalize();
                    let v1 = (pi + pj + mesh.pos_dvec3(nbrs[(k + 1) % deg] as usize)).normalize();
                    by_kind.entry(classify(i, j)).or_default().push((v0, v1));
                }
            }
            for (kind_str, segs) in by_kind {
                for ch in chain_segments(&segs) {
                    push_linestrings(
                        &mut features,
                        split_lon_lat_runs(&ch),
                        json!({
                            "layer": "tectonic_plate_boundary",
                            "boundary_kind": kind_str
                        }),
                    );
                }
            }
        }
    }

    let _ = uv_from_unit; // keep convention consistent
    let doc = json!({
        "type": "FeatureCollection",
        "generator": format!("Astride-Terranova {}", env!("CARGO_PKG_VERSION")),
        "features": features
    });
    let text = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("Failed to serialize GeoJSON: {e}"))?;
    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create GeoJSON '{}': {e}", path.display()))?;
    file.write_all(text.as_bytes())
        .map_err(|e| format!("Failed to write GeoJSON '{}': {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use terranova_core::PlanetParams;
    use terranova_tectonics::{PlateGenConfig, ScratchGenConfig, generate_from_scratch};

    #[test]
    fn svg_and_geojson_vector_exports_produce_valid_outputs() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let mut terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());
        let tec = TectonicState::init_from_scratch(&mesh, &params, &mut terrain, PlateGenConfig::default());

        let tmp = std::env::temp_dir();
        let svg_p = tmp.join("terranova_test_vectors.svg");
        let geo_p = tmp.join("terranova_test_vectors.geojson");
        let opts = VectorExportOptions::default();

        export_vectors_svg(&svg_p, &mesh, &terrain, Some(&tec), None, &opts).unwrap();
        export_vectors_geojson(&geo_p, &mesh, &terrain, Some(&tec), None, &opts).unwrap();

        let svg_txt = std::fs::read_to_string(&svg_p).unwrap();
        assert!(svg_txt.contains("<svg") && svg_txt.contains("id=\"coastlines\""));
        assert!(svg_txt.contains("id=\"tectonic_plates\""));

        let geo_txt = std::fs::read_to_string(&geo_p).unwrap();
        let parsed: Value = serde_json::from_str(&geo_txt).unwrap();
        assert_eq!(parsed["type"], "FeatureCollection");
        assert!(!parsed["features"].as_array().unwrap().is_empty());

        let _ = std::fs::remove_file(svg_p);
        let _ = std::fs::remove_file(geo_p);
    }
}
