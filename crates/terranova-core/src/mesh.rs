//! Multiresolution Geodesic Icosahedral Voronoi Mesh on the unit sphere $S^2$.
//!
//! Engineered for memory efficiency and speed from Level 4 (2,562 cells) all the way
//! up to Level 10 (10,485,762 cells):
//! - Compact `Vec3` (`f32`) unit positions promoted to `DVec3` during exact `f64` spherical ops
//! - Zero per-vertex heap allocations during adjacency construction (flat `[u32; 6]` table)
//! - Parallel neighbor CCW sorting via `rayon`
//! - Hierarchical `O(level)` exact point location and barycentric interpolation

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::{PI, TAU};

use glam::{DVec3, Vec3};
use rayon::prelude::*;

/// Converts `(lat_rad, lon_rad)` to unit-sphere vector using Project Astride's exact convention:
/// `lon = z.atan2(x) in [-PI, PI]`, `lat = y.asin() in [-PI/2, PI/2]`.
#[inline]
pub fn unit_from_lat_lon(lat_rad: f64, lon_rad: f64) -> DVec3 {
    let cl = lat_rad.cos();
    DVec3::new(cl * lon_rad.cos(), lat_rad.sin(), cl * lon_rad.sin())
}

/// Converts unit-sphere vector to `(lat_rad, lon_rad)` in `([-PI/2, PI/2], [-PI, PI])`.
#[inline]
pub fn lat_lon_from_unit(u: DVec3) -> (f64, f64) {
    let lat = u.y.clamp(-1.0, 1.0).asin();
    let lon = u.z.atan2(u.x);
    (lat, lon)
}

/// Converts unit-sphere vector to equirectangular UV `(u_tex, v_tex)` in `[0, 1]^2`:
/// `u_tex = 0` at `lon = -PI`, `0.5` at `lon = 0`; `v_tex = 0` at North Pole, `1` at South Pole.
#[inline]
pub fn uv_from_unit(u: DVec3) -> (f64, f64) {
    let (lat, lon) = lat_lon_from_unit(u);
    let u_tex = (lon / TAU + 0.5).rem_euclid(1.0);
    let v_tex = (0.5 - lat / PI).clamp(0.0, 1.0);
    (u_tex, v_tex)
}

/// Converts equirectangular UV `(u_tex, v_tex)` in `[0, 1]^2` to unit-sphere vector.
#[inline]
pub fn unit_from_uv(u_tex: f64, v_tex: f64) -> DVec3 {
    let lon = (u_tex - 0.5) * TAU;
    let lat = (0.5 - v_tex) * PI;
    unit_from_lat_lon(lat, lon)
}

#[derive(Debug, Clone, Copy)]
struct TriNode {
    verts: [u32; 3],
    /// Index of first child in next level (`4` contiguous children), or `u32::MAX` if leaf.
    first_child: u32,
}

/// Geodesic spherical mesh built by recursive midpoint subdivision of a regular icosahedron.
/// Supports Levels 1..=10 (L5 = 10k, L6 = 41k, L7 = 164k, L8 = 655k, L9 = 2.6M, L10 = 10.5M cells).
#[derive(Debug, Clone)]
pub struct GeodesicMesh {
    pub level: u8,
    /// Unit-sphere positions for every cell center (compact `f32`; promote via `pos_dvec3`).
    pub positions: Vec<Vec3>,
    /// CSR offsets into `neighbors` (`len = cell_count + 1`).
    pub neighbor_offsets: Vec<u32>,
    /// Counter-clockwise ordered neighbor indices for each cell (5 or 6 neighbors).
    pub neighbors: Vec<u32>,
    /// Spherical solid angle (steradians) of each Voronoi cell. Sum ≈ 4π.
    pub cell_steradians: Vec<f32>,
    /// Mean geodesic edge spacing in radians at this subdivision level.
    pub mean_arc_rad: f64,
    /// Per-level triangle hierarchy for O(level) spherical point location.
    levels: Vec<Vec<TriNode>>,
}

impl GeodesicMesh {
    /// Exact number of cells for subdivision level `level`: `10 * 4^level + 2`.
    #[inline]
    pub const fn expected_cell_count(level: u8) -> usize {
        10usize * (1usize << (2 * level as usize)) + 2
    }

    /// Builds the geodesic mesh at subdivision `level` (`1..=11`).
    /// Note: `L11` (`41.94M` cells) requires 32 GB+ system RAM.
    pub fn build(level: u8) -> Self {
        let level = level.clamp(1, 11);
        let expected_verts = Self::expected_cell_count(level);

        // 1. Base icosahedron (12 vertices, 20 outward CCW faces)
        let phi = (1.0 + 5.0_f64.sqrt()) * 0.5;
        let raw_verts = [
            DVec3::new(-1.0, phi, 0.0),
            DVec3::new(1.0, phi, 0.0),
            DVec3::new(-1.0, -phi, 0.0),
            DVec3::new(1.0, -phi, 0.0),
            DVec3::new(0.0, -1.0, phi),
            DVec3::new(0.0, 1.0, phi),
            DVec3::new(0.0, -1.0, -phi),
            DVec3::new(0.0, 1.0, -phi),
            DVec3::new(phi, 0.0, -1.0),
            DVec3::new(phi, 0.0, 1.0),
            DVec3::new(-phi, 0.0, -1.0),
            DVec3::new(-phi, 0.0, 1.0),
        ];

        let mut positions: Vec<Vec3> = Vec::with_capacity(expected_verts);
        for v in raw_verts {
            let n = v.normalize();
            positions.push(Vec3::new(n.x as f32, n.y as f32, n.z as f32));
        }

        let base_faces: [[u32; 3]; 20] = [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];

        let mut level0: Vec<TriNode> = base_faces
            .into_iter()
            .map(|mut f| {
                let a = positions[f[0] as usize].as_dvec3();
                let b = positions[f[1] as usize].as_dvec3();
                let c = positions[f[2] as usize].as_dvec3();
                if a.cross(b).dot(c) < 0.0 {
                    f.swap(1, 2);
                }
                TriNode {
                    verts: f,
                    first_child: u32::MAX,
                }
            })
            .collect();

        let mut levels: Vec<Vec<TriNode>> = Vec::with_capacity(level as usize + 1);
        levels.push(std::mem::take(&mut level0));

        // 2. Subdivide recursively up to target `level`
        for cur_lvl in 0..level as usize {
            let parent_count = levels[cur_lvl].len();
            let mut next_nodes = Vec::with_capacity(parent_count * 4);
            let mut midpoint_cache: HashMap<u64, u32> =
                HashMap::with_capacity(parent_count * 3 / 2);

            let mut get_mid = |u: u32, v: u32, pos: &mut Vec<Vec3>| -> u32 {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                let key = ((lo as u64) << 32) | (hi as u64);
                if let Some(&idx) = midpoint_cache.get(&key) {
                    return idx;
                }
                let pu = pos[u as usize].as_dvec3();
                let pv = pos[v as usize].as_dvec3();
                let mid = (pu + pv).normalize();
                let idx = pos.len() as u32;
                pos.push(Vec3::new(mid.x as f32, mid.y as f32, mid.z as f32));
                midpoint_cache.insert(key, idx);
                idx
            };

            for p_idx in 0..parent_count {
                let [a, b, c] = levels[cur_lvl][p_idx].verts;
                let ab = get_mid(a, b, &mut positions);
                let bc = get_mid(b, c, &mut positions);
                let ca = get_mid(c, a, &mut positions);

                let first_child = next_nodes.len() as u32;
                levels[cur_lvl][p_idx].first_child = first_child;

                next_nodes.push(TriNode {
                    verts: [a, ab, ca],
                    first_child: u32::MAX,
                });
                next_nodes.push(TriNode {
                    verts: [b, bc, ab],
                    first_child: u32::MAX,
                });
                next_nodes.push(TriNode {
                    verts: [c, ca, bc],
                    first_child: u32::MAX,
                });
                next_nodes.push(TriNode {
                    verts: [ab, bc, ca],
                    first_child: u32::MAX,
                });
            }
            levels.push(next_nodes);
        }

        let n = positions.len();
        let leaf_tris = levels.last().expect("at least one level");

        // 3. Build flat fixed-6 vertex adjacency (0 per-vertex heap allocations!) + Voronoi solid angles
        let mut adj_fixed = vec![[u32::MAX; 6]; n];
        let mut adj_deg = vec![0u8; n];
        let mut cell_steradians_f64 = vec![0.0_f64; n];
        let mut arc_sum = 0.0_f64;
        let mut arc_cnt = 0_u64;

        #[inline]
        fn push_unique_nbr(row: &mut [u32; 6], deg: &mut u8, nbr: u32) {
            let d = *deg as usize;
            for k in 0..d {
                if row[k] == nbr {
                    return;
                }
            }
            if d < 6 {
                row[d] = nbr;
                *deg = (d + 1) as u8;
            }
        }

        for node in leaf_tris {
            let [a, b, c] = node.verts;
            let ia = a as usize;
            let ib = b as usize;
            let ic = c as usize;

            let pa = positions[ia].as_dvec3();
            let pb = positions[ib].as_dvec3();
            let pc = positions[ic].as_dvec3();

            let area = spherical_triangle_area(pa, pb, pc);
            let third = area / 3.0;
            cell_steradians_f64[ia] += third;
            cell_steradians_f64[ib] += third;
            cell_steradians_f64[ic] += third;

            // Sample arc length on a bounded subset for huge levels to keep build instantaneous
            if leaf_tris.len() <= 400_000 || (ia & 15) == 0 {
                arc_sum += pa.dot(pb).clamp(-1.0, 1.0).acos();
                arc_sum += pb.dot(pc).clamp(-1.0, 1.0).acos();
                arc_sum += pc.dot(pa).clamp(-1.0, 1.0).acos();
                arc_cnt += 3;
            }

            push_unique_nbr(&mut adj_fixed[ia], &mut adj_deg[ia], b);
            push_unique_nbr(&mut adj_fixed[ia], &mut adj_deg[ia], c);
            push_unique_nbr(&mut adj_fixed[ib], &mut adj_deg[ib], a);
            push_unique_nbr(&mut adj_fixed[ib], &mut adj_deg[ib], c);
            push_unique_nbr(&mut adj_fixed[ic], &mut adj_deg[ic], a);
            push_unique_nbr(&mut adj_fixed[ic], &mut adj_deg[ic], b);
        }

        // Parallel CCW ordering of every cell's 5 or 6 neighbors around outward normal `positions[i]`
        let pos_ref = &positions;
        adj_fixed
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, row)| {
                let d = adj_deg[i] as usize;
                let p = pos_ref[i].as_dvec3();
                let ref_axis = if p.y.abs() < 0.9 {
                    DVec3::Y
                } else {
                    DVec3::X
                };
                let t1 = p.cross(ref_axis).normalize();
                let t2 = p.cross(t1).normalize();

                // Small insertion sort on 5–6 angles (faster than sort_by and zero alloc)
                let mut angles = [0.0_f64; 6];
                for k in 0..d {
                    let dp = pos_ref[row[k] as usize].as_dvec3() - p;
                    angles[k] = dp.dot(t2).atan2(dp.dot(t1));
                }
                for a_i in 1..d {
                    let key_n = row[a_i];
                    let key_a = angles[a_i];
                    let mut j = a_i;
                    while j > 0 && angles[j - 1] > key_a {
                        row[j] = row[j - 1];
                        angles[j] = angles[j - 1];
                        j -= 1;
                    }
                    row[j] = key_n;
                    angles[j] = key_a;
                }
            });

        // Pack into compact CSR arrays
        let mut neighbor_offsets = Vec::with_capacity(n + 1);
        let total_edges: usize = adj_deg.iter().map(|&d| d as usize).sum();
        let mut neighbors = Vec::with_capacity(total_edges);
        neighbor_offsets.push(0);
        for i in 0..n {
            let d = adj_deg[i] as usize;
            neighbors.extend_from_slice(&adj_fixed[i][..d]);
            neighbor_offsets.push(neighbors.len() as u32);
        }

        let cell_steradians: Vec<f32> = cell_steradians_f64.into_iter().map(|s| s as f32).collect();
        let mean_arc_rad = if arc_cnt > 0 {
            arc_sum / (arc_cnt as f64)
        } else {
            0.1
        };

        Self {
            level,
            positions,
            neighbor_offsets,
            neighbors,
            cell_steradians,
            mean_arc_rad,
            levels,
        }
    }

    #[inline]
    pub fn cell_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn pos_dvec3(&self, cell: usize) -> DVec3 {
        self.positions[cell].as_dvec3()
    }

    #[inline]
    pub fn cell_lat_lon(&self, cell: usize) -> (f64, f64) {
        lat_lon_from_unit(self.pos_dvec3(cell))
    }

    #[inline]
    pub fn cell_neighbors(&self, cell: usize) -> &[u32] {
        let start = self.neighbor_offsets[cell] as usize;
        let end = self.neighbor_offsets[cell + 1] as usize;
        &self.neighbors[start..end]
    }

    /// Physical area of `cell` in square kilometers for a planet of `radius_km`.
    #[inline]
    pub fn cell_area_km2(&self, cell: usize, radius_km: f64) -> f64 {
        (self.cell_steradians[cell] as f64) * radius_km * radius_km
    }

    /// Approximate physical cell spacing in kilometers for a planet of `radius_km`.
    #[inline]
    pub fn mean_spacing_km(&self, radius_km: f64) -> f64 {
        self.mean_arc_rad * radius_km
    }

    /// Locates the leaf triangle containing unit vector `u` and returns
    /// `(vertex_indices, barycentric_weights)` in O(level) time.
    pub fn locate_barycentric(&self, u: DVec3) -> ([usize; 3], [f64; 3]) {
        let u = u.normalize();

        let mut best_idx = 0usize;
        let mut best_min_dot = f64::NEG_INFINITY;
        for (idx, node) in self.levels[0].iter().enumerate() {
            let m = self.tri_min_edge_dot(u, node.verts);
            if m >= -1e-10 {
                best_idx = idx;
                break;
            }
            if m > best_min_dot {
                best_min_dot = m;
                best_idx = idx;
            }
        }

        let mut cur_idx = best_idx;
        for lvl in 0..self.level as usize {
            let first = self.levels[lvl][cur_idx].first_child as usize;
            let next_lvl = &self.levels[lvl + 1];
            let mut chosen = first;
            let mut chosen_min = f64::NEG_INFINITY;
            for c in first..(first + 4) {
                let m = self.tri_min_edge_dot(u, next_lvl[c].verts);
                if m >= -1e-10 {
                    chosen = c;
                    break;
                }
                if m > chosen_min {
                    chosen_min = m;
                    chosen = c;
                }
            }
            cur_idx = chosen;
        }

        let verts = self.levels[self.level as usize][cur_idx].verts;
        let i0 = verts[0] as usize;
        let i1 = verts[1] as usize;
        let i2 = verts[2] as usize;
        let a = self.pos_dvec3(i0);
        let b = self.pos_dvec3(i1);
        let c = self.pos_dvec3(i2);

        let w0 = u.dot(b.cross(c)).max(0.0);
        let w1 = u.dot(c.cross(a)).max(0.0);
        let w2 = u.dot(a.cross(b)).max(0.0);
        let sum = w0 + w1 + w2;
        if sum > 1e-18 {
            ([i0, i1, i2], [w0 / sum, w1 / sum, w2 / sum])
        } else {
            ([i0, i1, i2], [1.0, 0.0, 0.0])
        }
    }

    #[inline]
    fn tri_min_edge_dot(&self, u: DVec3, verts: [u32; 3]) -> f64 {
        let a = self.pos_dvec3(verts[0] as usize);
        let b = self.pos_dvec3(verts[1] as usize);
        let c = self.pos_dvec3(verts[2] as usize);
        let d0 = u.dot(a.cross(b));
        let d1 = u.dot(b.cross(c));
        let d2 = u.dot(c.cross(a));
        d0.min(d1).min(d2)
    }

    /// Returns the nearest Voronoi cell index to unit-sphere direction `u`.
    #[inline]
    pub fn locate_cell(&self, u: DVec3) -> usize {
        let (verts, _) = self.locate_barycentric(u);
        let u = u.normalize();
        let mut best = verts[0];
        let mut best_dot = u.dot(self.pos_dvec3(best));
        for &v in &verts[1..] {
            let d = u.dot(self.pos_dvec3(v));
            if d > best_dot {
                best_dot = d;
                best = v;
            }
        }
        best
    }

    /// Smoothly interpolates a per-cell `f32` scalar field at unit vector `u`.
    #[inline]
    pub fn sample_f32(&self, field: &[f32], u: DVec3) -> f32 {
        let ([i0, i1, i2], [w0, w1, w2]) = self.locate_barycentric(u);
        (field[i0] as f64 * w0 + field[i1] as f64 * w1 + field[i2] as f64 * w2) as f32
    }

    /// Collects all cells within angular distance `max_arc_rad` of `center_unit`,
    /// returning `(cell_index, arc_distance_rad)` via fast graph BFS.
    pub fn cells_within_arc(&self, center_unit: DVec3, max_arc_rad: f64) -> Vec<(usize, f64)> {
        let center = center_unit.normalize();
        let start = self.locate_cell(center);
        let max_arc = max_arc_rad.max(self.mean_arc_rad * 0.6);
        let cos_thresh = (max_arc + self.mean_arc_rad * 1.15).min(PI).cos();

        let mut visited: HashSet<usize> = HashSet::with_capacity(64);
        let mut queue = VecDeque::with_capacity(64);
        let mut out = Vec::with_capacity(64);

        visited.insert(start);
        queue.push_back(start);

        while let Some(c) = queue.pop_front() {
            let dot = center.dot(self.pos_dvec3(c)).clamp(-1.0, 1.0);
            let arc = dot.acos();
            if arc <= max_arc {
                out.push((c, arc));
            }
            if dot >= cos_thresh {
                for &nb in self.cell_neighbors(c) {
                    let nb_i = nb as usize;
                    if visited.insert(nb_i) {
                        queue.push_back(nb_i);
                    }
                }
            }
        }

        if out.is_empty() {
            let arc = center.dot(self.pos_dvec3(start)).clamp(-1.0, 1.0).acos();
            out.push((start, arc));
        }
        out
    }

    /// Precomputes an equirectangular barycentric lookup table `(width x height)` so
    /// re-rendering 2D/3D textures during interactive painting is an ultra-fast linear gather.
    pub fn build_equirect_lut(&self, width: usize, height: usize) -> EquirectLut {
        let total = width * height;
        let entries: Vec<EquirectSample> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let x = idx % width;
                let y = idx / width;
                let u_tex = (x as f64 + 0.5) / (width as f64);
                let v_tex = (y as f64 + 0.5) / (height as f64);
                let dir = unit_from_uv(u_tex, v_tex);
                let ([i0, i1, i2], [w0, w1, w2]) = self.locate_barycentric(dir);
                let nearest = if w0 >= w1 && w0 >= w2 {
                    i0
                } else if w1 >= w2 {
                    i1
                } else {
                    i2
                };
                EquirectSample {
                    verts: [i0 as u32, i1 as u32, i2 as u32],
                    weights: [w0 as f32, w1 as f32, w2 as f32],
                    nearest: nearest as u32,
                }
            })
            .collect();

        EquirectLut {
            mesh_level: self.level,
            width,
            height,
            entries,
        }
    }

    /// Resamples a scalar `f32` field from the geodesic mesh to a `width x height` equirectangular grid.
    pub fn rasterize_scalar_f32(&self, field: &[f32], width: usize, height: usize) -> Vec<f32> {
        let total = width * height;
        (0..total)
            .into_par_iter()
            .map(|idx| {
                let x = idx % width;
                let y = idx / width;
                let u_tex = (x as f64 + 0.5) / (width as f64);
                let v_tex = (y as f64 + 0.5) / (height as f64);
                self.sample_f32(field, unit_from_uv(u_tex, v_tex))
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EquirectSample {
    pub verts: [u32; 3],
    pub weights: [f32; 3],
    pub nearest: u32,
}

/// Cached barycentric lookup mapping every pixel of a `width x height` equirectangular
/// raster onto a specific `GeodesicMesh` level.
#[derive(Debug, Clone)]
pub struct EquirectLut {
    pub mesh_level: u8,
    pub width: usize,
    pub height: usize,
    pub entries: Vec<EquirectSample>,
}

impl EquirectLut {
    #[inline]
    pub fn sample_f32(&self, field: &[f32], pixel_idx: usize) -> f32 {
        let s = self.entries[pixel_idx];
        field[s.verts[0] as usize] * s.weights[0]
            + field[s.verts[1] as usize] * s.weights[1]
            + field[s.verts[2] as usize] * s.weights[2]
    }
}

/// Exact solid angle of a spherical triangle on the unit sphere (van Oosterom & Strackee, 1983).
#[inline]
fn spherical_triangle_area(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let num = a.dot(b.cross(c)).abs();
    let den = 1.0 + a.dot(b) + b.dot(c) + c.dot(a);
    2.0 * num.atan2(den)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geodesic_mesh_area_and_counts() {
        let m4 = GeodesicMesh::build(4);
        assert_eq!(m4.cell_count(), 2562);
        let total_sr: f64 = m4.cell_steradians.iter().map(|&s| s as f64).sum();
        assert!((total_sr - 4.0 * PI).abs() < 1e-4, "sum={total_sr}");

        let m5 = GeodesicMesh::build(5);
        assert_eq!(m5.cell_count(), 10242);
        assert_eq!(GeodesicMesh::expected_cell_count(8), 655_362);
        assert_eq!(GeodesicMesh::expected_cell_count(9), 2_621_442);
        assert_eq!(GeodesicMesh::expected_cell_count(10), 10_485_762);
    }

    #[test]
    fn barycentric_location_roundtrip() {
        let mesh = GeodesicMesh::build(4);
        for i in (0..mesh.cell_count()).step_by(17) {
            let p = mesh.pos_dvec3(i);
            assert_eq!(mesh.locate_cell(p), i);
            let (verts, weights) = mesh.locate_barycentric(p);
            let wsum: f64 = weights.iter().sum();
            assert!((wsum - 1.0).abs() < 1e-6);
            let recon = mesh.pos_dvec3(verts[0]) * weights[0]
                + mesh.pos_dvec3(verts[1]) * weights[1]
                + mesh.pos_dvec3(verts[2]) * weights[2];
            assert!((recon.normalize() - p).length() < 1e-5);
        }
    }

    #[test]
    fn uv_roundtrip_matches_astride_convention() {
        for &(lat, lon) in &[(0.0, 0.0), (0.5, -1.2), (-0.8, 2.5)] {
            let u = unit_from_lat_lon(lat, lon);
            let (lat2, lon2) = lat_lon_from_unit(u);
            assert!((lat - lat2).abs() < 1e-12);
            assert!((lon - lon2).abs() < 1e-12);
            let (ut, vt) = uv_from_unit(u);
            let u2 = unit_from_uv(ut, vt);
            assert!((u - u2).length() < 1e-12);
        }
    }
}
