//! Interactive spherical canvas painting & terrain sculpting brushes.

use glam::DVec3;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier, TerrainRegionKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrushKind {
    /// Click any point on the 2D map or 3D globe to inspect all geological, solar, tectonic & climate stats.
    InspectPoint,
    /// Draw landmasses (continental/island brush — works in both Two-Tone and Heightmap modes).
    PaintLand,
    /// Erase land back to ocean.
    PaintOcean,
    /// Raise elevation smoothly.
    RaiseTerrain,
    /// Lower elevation smoothly.
    LowerTerrain,
    /// Flatten elevation toward `target_elevation_m`.
    Flatten,
    /// Smooth local elevation using geodesic neighbor averaging.
    Smooth,
    /// Paint ocean depth hint (`+1` shallow shelf, `-1` deep abyssal trench).
    PaintBathymetry,
    /// Paint shoreline geomorphology modifier (Beaches, Cliffs, Fjords, Deltas, Reefs).
    PaintShoreline,
    /// Paint elevation-range / height-biome relief mask (Mountains, Highlands, Hills, Flatlands, Rifts, etc.).
    PaintReliefMask,
    /// Paint target biome areas (Desert, Rainforest, Temperate, Glacier, Custom) for Backward Climate Solving.
    PaintBiome,
    /// Click any continent/island to select it (non-destructive).
    SelectLandmass,
    /// Click any tectonic plate on the 2D map or 3D globe to inspect/edit its Euler drift.
    SelectPlate,
    /// Click anywhere on the 2D map or 3D globe to drop or select a Weather Station pin.
    PlaceStation,
    /// Click anywhere on the 2D map or 3D globe to place or select a Forced Updraft/Downdraft zone.
    PlaceVerticalZone,
    /// Click or drag on the 2D map or 3D globe to paint a Forced Jet Stream / Wind River / Ocean Current.
    PlaceJetStream,
    /// Click anywhere on the 2D map or 3D globe to place a Forced Swirl / Eternal Hurricane / Ocean Whirlpool.
    PlaceSwirlVortex,
    /// Click anywhere on the 2D map or 3D globe to place or select a Forced Temperature Source.
    PlaceTempSource,
}

impl BrushKind {
    pub const ALL: [Self; 18] = [
        Self::InspectPoint,
        Self::SelectLandmass,
        Self::SelectPlate,
        Self::PlaceStation,
        Self::PlaceVerticalZone,
        Self::PlaceJetStream,
        Self::PlaceSwirlVortex,
        Self::PlaceTempSource,
        Self::PaintLand,
        Self::PaintOcean,
        Self::PaintReliefMask,
        Self::PaintBiome,
        Self::RaiseTerrain,
        Self::LowerTerrain,
        Self::Flatten,
        Self::Smooth,
        Self::PaintBathymetry,
        Self::PaintShoreline,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::InspectPoint => "Inspect Point",
            Self::SelectLandmass => "Select Landmass",
            Self::SelectPlate => "Select Plate",
            Self::PlaceStation => "Pin Weather Station",
            Self::PlaceVerticalZone => "Place Updraft/Downdraft",
            Self::PlaceJetStream => "Draw Forced Jet Stream",
            Self::PlaceSwirlVortex => "Place Swirl / Vortex",
            Self::PlaceTempSource => "Place Temp Source",
            Self::PaintLand => "Draw Land",
            Self::PaintOcean => "Erase to Ocean",
            Self::PaintReliefMask => "Relief Biome Mask",
            Self::PaintBiome => "Paint Target Biome",
            Self::RaiseTerrain => "Raise Elevation",
            Self::LowerTerrain => "Lower Elevation",
            Self::Flatten => "Flatten Elevation",
            Self::Smooth => "Smooth Terrain",
            Self::PaintBathymetry => "Ocean Depth Zone",
            Self::PaintShoreline => "Shoreline Modifier",
        }
    }

    pub fn modifies_terrain(self) -> bool {
        !matches!(
            self,
            Self::InspectPoint
                | Self::SelectLandmass
                | Self::SelectPlate
                | Self::PlaceStation
                | Self::PlaceVerticalZone
                | Self::PlaceJetStream
                | Self::PlaceSwirlVortex
                | Self::PlaceTempSource
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BrushShape {
    #[default]
    Circle,
    Square,
    Ellipse,
    Organic,
    Scatter,
}

impl BrushShape {
    pub const ALL: [Self; 5] = [
        Self::Circle,
        Self::Square,
        Self::Ellipse,
        Self::Organic,
        Self::Scatter,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Circle => "Circle",
            Self::Square => "Square",
            Self::Ellipse => "Ellipse",
            Self::Organic => "Organic",
            Self::Scatter => "Scatter / Islands",
        }
    }
}

/// Controls whether `BrushKind::PaintReliefMask` is restricted to Land, Ocean, or auto-matched
/// to the selected `TerrainRegionKind` so painting inland mountains never spills into the ocean
/// (and ocean ridges/trenches never spill onto land).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ReliefPaintDomain {
    /// Automatically locks land relief masks to Land cells and ocean relief masks to Ocean cells
    /// (`Auto` erases across both).
    #[default]
    AutoMatch,
    /// Only paint on Land cells (never spills into ocean).
    LandOnly,
    /// Only paint on Ocean cells (never spills onto land).
    OceanOnly,
    /// Paint freely across both Land and Ocean cells.
    Both,
}

impl ReliefPaintDomain {
    pub const ALL: [Self; 4] = [
        Self::AutoMatch,
        Self::LandOnly,
        Self::OceanOnly,
        Self::Both,
    ];

    pub fn short_label(self) -> &'static str {
        match self {
            Self::AutoMatch => "Auto",
            Self::LandOnly => "Land",
            Self::OceanOnly => "Ocean",
            Self::Both => "Both",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::AutoMatch => "Auto-lock: land masks only paint on Land, ocean masks only paint on Ocean (Auto erases both)",
            Self::LandOnly => "Restrict painting/erasing strictly to Land cells",
            Self::OceanOnly => "Restrict painting/erasing strictly to Ocean cells",
            Self::Both => "Paint freely across both Land and Ocean cells",
        }
    }

    #[inline]
    pub fn allows_cell(self, is_land: bool, region: TerrainRegionKind) -> bool {
        match self {
            Self::Both => true,
            Self::LandOnly => is_land,
            Self::OceanOnly => !is_land,
            Self::AutoMatch => {
                if region == TerrainRegionKind::Auto {
                    true
                } else if region.is_ocean_region() {
                    !is_land
                } else {
                    is_land
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrushSettings {
    pub kind: BrushKind,
    #[serde(default)]
    pub shape: BrushShape,
    /// Physical brush radius on the planet surface in km.
    pub radius_km: f64,
    /// Brush strength per stroke step (`0.05..1.0`).
    pub strength: f32,
    /// Edge falloff hardness (`0.0` = soft Gaussian, `1.0` = crisp disc).
    pub hardness: f32,
    /// Rotation angle in degrees for Square / Ellipse / Organic brushes (`-180..=180`).
    #[serde(default)]
    pub angle_deg: f32,
    /// Minor/major axis ratio for Ellipse brush (`0.15..=1.0`).
    #[serde(default = "default_aspect_ratio")]
    pub aspect_ratio: f32,
    /// Edge irregularity for Organic brush (`0.1..=0.85`).
    #[serde(default = "default_organic_roughness")]
    pub organic_roughness: f32,
    /// Sub-dab count for Scatter / Archipelago brush (`3..=16`).
    #[serde(default = "default_scatter_count")]
    pub scatter_count: u8,
    /// Deterministic seed for Organic / Scatter shapes.
    #[serde(default = "default_shape_seed")]
    pub shape_seed: u32,
    /// Target elevation for Flatten brush (m).
    pub target_elevation_m: f32,
    /// Bathymetry hint value for PaintBathymetry (`-1.0` trench .. `+1.0` shallow shelf).
    pub bathymetry_value: f32,
    /// Shoreline modifier tag for PaintShoreline.
    pub shoreline_mod: ShorelineModifier,
    /// Height-biome relief region painted by `BrushKind::PaintReliefMask`.
    #[serde(default)]
    pub relief_region: TerrainRegionKind,
    /// Land/ocean spill filter for `BrushKind::PaintReliefMask` (defaults to `AutoMatch`).
    #[serde(default)]
    pub relief_paint_domain: ReliefPaintDomain,
    /// When true, brushes evaluate in undistorted 2:1 Equirectangular map coordinates so
    /// shapes and previews never stretch horizontally near the poles.
    #[serde(default = "default_planar_2d_brush")]
    pub planar_2d_brush: bool,
    /// Target biome override ID painted by `BrushKind::PaintBiome`
    /// (`0` = Clear/Natural, `1..=18` = `BiomeKind as u16 + 1`, `100+` = `CustomBiomeDef::id`).
    #[serde(default = "default_target_biome_override")]
    pub target_biome_override: u16,
}

fn default_target_biome_override() -> u16 {
    7 // Hot Desert (BiomeKind::HotDesert = 6 -> override code 7)
}

fn default_aspect_ratio() -> f32 {
    0.45
}
fn default_organic_roughness() -> f32 {
    0.45
}
fn default_scatter_count() -> u8 {
    6
}
fn default_shape_seed() -> u32 {
    1337
}
fn default_planar_2d_brush() -> bool {
    true
}

impl Default for BrushSettings {
    fn default() -> Self {
        Self {
            kind: BrushKind::PaintLand,
            shape: BrushShape::Circle,
            radius_km: 550.0,
            strength: 0.45,
            hardness: 0.45,
            angle_deg: 0.0,
            aspect_ratio: 0.45,
            organic_roughness: 0.45,
            scatter_count: 6,
            shape_seed: 1337,
            target_elevation_m: 600.0,
            bathymetry_value: 0.75,
            shoreline_mod: ShorelineModifier::Cliff,
            relief_region: TerrainRegionKind::Mountains,
            relief_paint_domain: ReliefPaintDomain::AutoMatch,
            planar_2d_brush: default_planar_2d_brush(),
            target_biome_override: default_target_biome_override(),
        }
    }
}

/// Builds a right-handed tangent basis `(east, north)` on the unit sphere at `center`.
fn tangent_basis(center: DVec3) -> (DVec3, DVec3) {
    let n = center.normalize();
    let ref_up = if n.y.abs() < 0.96 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let east = ref_up.cross(n).normalize();
    let north = n.cross(east).normalize();
    (east, north)
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_f64(seed: u32) -> f64 {
    (hash_u32(seed) as f64) / (u32::MAX as f64)
}

/// Multi-harmonic periodic angular perturbation in `[-1, 1]` for Organic brush boundaries.
fn organic_radius_scale(theta: f64, roughness: f32, seed: u32) -> f64 {
    let rough = (roughness as f64).clamp(0.05, 0.88);
    let mut wave = 0.0_f64;
    let mut amp = 0.48_f64;
    for k in 0u32..5 {
        let freq = (k + 2) as f64;
        let phase = hash_f64(seed.wrapping_mul(31).wrapping_add(k * 97 + 13)) * std::f64::consts::TAU;
        wave += amp * (freq * theta + phase).sin();
        amp *= 0.54;
    }
    // Smooth bump mapped into ~[1 - 0.55*rough, 1 + 0.35*rough]
    (1.0 - 0.14 * rough + 0.44 * rough * wave).clamp(0.32, 1.35)
}

/// Deterministic sub-dab offsets `(dx_norm, dy_norm, sub_radius_norm)` for Scatter brush.
fn scatter_sub_dabs(center: DVec3, brush: &BrushSettings) -> Vec<(f64, f64, f64)> {
    let count = brush.scatter_count.clamp(3, 16) as u32;
    // Quantize center slightly so nearby cells share the same dab pattern during a single dab
    let qx = (center.x * 40.0).round() as i32 as u32;
    let qy = (center.y * 40.0).round() as i32 as u32;
    let qz = (center.z * 40.0).round() as i32 as u32;
    let base_seed = brush
        .shape_seed
        .wrapping_mul(1664525)
        .wrapping_add(qx.wrapping_mul(73856093))
        .wrapping_add(qy.wrapping_mul(19349663))
        .wrapping_add(qz.wrapping_mul(83492791));

    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let s = base_seed.wrapping_add(i.wrapping_mul(2654435761));
        let ang = hash_f64(s ^ 0xA1B2_C3D4) * std::f64::consts::TAU;
        let dist = hash_f64(s ^ 0x1357_9BDF).sqrt() * 0.78;
        let sub_r = 0.17 + 0.19 * hash_f64(s ^ 0x2468_ACE0);
        out.push((ang.cos() * dist, ang.sin() * dist, sub_r));
    }
    out
}

/// Converts a normalized shape distance `d` (`0` = center, `1` = edge) into smooth falloff weight.
#[inline]
fn dist_to_falloff(d: f64, hardness: f32) -> f32 {
    if d >= 1.0 {
        return 0.0;
    }
    let t = d.clamp(0.0, 1.0) as f32;
    if t <= hardness {
        1.0
    } else {
        let u = ((t - hardness) / (1.0 - hardness).max(1e-4)).clamp(0.0, 1.0);
        let s = 1.0 - u;
        s * s * (3.0 - 2.0 * s)
    }
}

/// Projects `p_unit` into the rotated tangent-plane coordinates `(u, v)` in radians relative to `center`.
#[inline]
fn project_tangent_uv(
    center: DVec3,
    east: DVec3,
    north: DVec3,
    cos_a: f64,
    sin_a: f64,
    p_unit: DVec3,
    arc: f64,
) -> (f64, f64) {
    if arc < 1e-9 {
        return (0.0, 0.0);
    }
    let tan = p_unit - center * center.dot(p_unit);
    let len = tan.length();
    if len < 1e-12 {
        return (0.0, 0.0);
    }
    let dir = tan / len;
    let raw_u = dir.dot(east) * arc;
    let raw_v = dir.dot(north) * arc;
    (raw_u * cos_a + raw_v * sin_a, -raw_u * sin_a + raw_v * cos_a)
}

/// Generates 1 (or N for Scatter) closed geodesic footprint loops on the unit sphere so 2D/3D
/// viewports can draw an exact, pole-accurate cursor preview matching `apply_brush`.
pub fn brush_preview_outline_units(
    center_unit: DVec3,
    radius_rad: f64,
    brush: &BrushSettings,
) -> Vec<Vec<DVec3>> {
    let c = center_unit.normalize();
    let (east, north) = tangent_basis(c);
    let (lat_c, lon_c) = terranova_core::lat_lon_from_unit(c);
    let ang = (brush.angle_deg as f64).to_radians();
    let cos_a = ang.cos();
    let sin_a = ang.sin();
    let planar = brush.planar_2d_brush;

    // Map local rotated offset (u, v) in radians onto the unit sphere.
    // In `planar_2d_brush` mode, offsets apply directly in 2:1 Equirectangular (lon, lat) space
    // so tools remain completely undistorted by polar horizontal stretching!
    let lift_uv = |u: f64, v: f64| -> DVec3 {
        let raw_u = u * cos_a - v * sin_a;
        let raw_v = u * sin_a + v * cos_a;
        if planar {
            let lat_p = (lat_c + raw_v)
                .clamp(-std::f64::consts::FRAC_PI_2 + 1e-4, std::f64::consts::FRAC_PI_2 - 1e-4);
            let lon_p = lon_c + raw_u;
            return terranova_core::unit_from_lat_lon(lat_p, lon_p);
        }
        let r = (raw_u * raw_u + raw_v * raw_v).sqrt();
        if r < 1e-9 {
            return c;
        }
        let dir = (east * raw_u + north * raw_v) / r;
        (c * r.cos() + dir * r.sin()).normalize()
    };

    match brush.shape {
        BrushShape::Circle => {
            let mut loop_pts = Vec::with_capacity(49);
            for k in 0..=48 {
                let t = (k as f64 / 48.0) * std::f64::consts::TAU;
                loop_pts.push(lift_uv(t.cos() * radius_rad, t.sin() * radius_rad));
            }
            vec![loop_pts]
        }
        BrushShape::Square => {
            let corners = [
                (-radius_rad, -radius_rad),
                (radius_rad, -radius_rad),
                (radius_rad, radius_rad),
                (-radius_rad, radius_rad),
            ];
            let mut loop_pts = Vec::with_capacity(41);
            for edge in 0..4 {
                let (u0, v0) = corners[edge];
                let (u1, v1) = corners[(edge + 1) % 4];
                for s in 0..10 {
                    let f = s as f64 / 10.0;
                    loop_pts.push(lift_uv(u0 + (u1 - u0) * f, v0 + (v1 - v0) * f));
                }
            }
            if let Some(&first) = loop_pts.first() {
                loop_pts.push(first);
            }
            vec![loop_pts]
        }
        BrushShape::Ellipse => {
            let aspect = (brush.aspect_ratio as f64).clamp(0.15, 1.0);
            let mut loop_pts = Vec::with_capacity(49);
            for k in 0..=48 {
                let t = (k as f64 / 48.0) * std::f64::consts::TAU;
                loop_pts.push(lift_uv(t.cos() * radius_rad, t.sin() * radius_rad * aspect));
            }
            vec![loop_pts]
        }
        BrushShape::Organic => {
            let mut loop_pts = Vec::with_capacity(65);
            for k in 0..=64 {
                let t = (k as f64 / 64.0) * std::f64::consts::TAU;
                let r = radius_rad * organic_radius_scale(t, brush.organic_roughness, brush.shape_seed);
                loop_pts.push(lift_uv(t.cos() * r, t.sin() * r));
            }
            vec![loop_pts]
        }
        BrushShape::Scatter => {
            let dabs = scatter_sub_dabs(c, brush);
            let mut loops = Vec::with_capacity(dabs.len() + 1);
            // Outer guide circle + inner island dab rings
            let mut outer = Vec::with_capacity(37);
            for k in 0..=36 {
                let t = (k as f64 / 36.0) * std::f64::consts::TAU;
                outer.push(lift_uv(t.cos() * radius_rad, t.sin() * radius_rad));
            }
            loops.push(outer);
            for (du, dv, sr) in dabs {
                let mut ring = Vec::with_capacity(17);
                for k in 0..=16 {
                    let t = (k as f64 / 16.0) * std::f64::consts::TAU;
                    ring.push(lift_uv(
                        (du + t.cos() * sr) * radius_rad,
                        (dv + t.sin() * sr) * radius_rad,
                    ));
                }
                loops.push(ring);
            }
            loops
        }
    }
}

/// Applies one interactive brush dab centered at unit-sphere direction `center_unit`.
/// Returns `true` if any cell state changed.
pub fn apply_brush(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    center_unit: DVec3,
    brush: &BrushSettings,
) -> bool {
    if !brush.kind.modifies_terrain() {
        return false;
    }

    let c = center_unit.normalize();
    let (lat_c, lon_c) = terranova_core::lat_lon_from_unit(c);
    let radius_rad = (brush.radius_km / params.radius_km().max(1.0))
        .clamp(mesh.mean_arc_rad * 0.55, 1.5);
    let search_rad = match brush.shape {
        BrushShape::Square => (radius_rad * std::f64::consts::SQRT_2).min(1.55),
        BrushShape::Organic => (radius_rad * 1.38).min(1.55),
        BrushShape::Scatter => (radius_rad * 1.18).min(1.55),
        BrushShape::Circle | BrushShape::Ellipse => radius_rad,
    };

    let mut raw_affected = mesh.cells_within_arc(c, search_rad);
    if raw_affected.is_empty() {
        raw_affected.push((mesh.locate_cell(c), 0.0));
    }

    let (east, north) = tangent_basis(c);
    let ang = (brush.angle_deg as f64).to_radians();
    let cos_a = ang.cos();
    let sin_a = ang.sin();
    let aspect = (brush.aspect_ratio as f64).clamp(0.15, 1.0);
    let scatter_dabs = if brush.shape == BrushShape::Scatter {
        scatter_sub_dabs(c, brush)
    } else {
        Vec::new()
    };

    let sea_lvl = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let strength = brush.strength.clamp(0.01, 1.0);
    let hardness = brush.hardness.clamp(0.0, 0.99);
    let planar = brush.planar_2d_brush;

    // Precompute shape-weighted `(cell_idx, weight)` list
    let mut weighted: Vec<(usize, f32)> = Vec::with_capacity(raw_affected.len());
    for &(idx, arc) in &raw_affected {
        let (u, v, dist_r) = if planar {
            let (lat_i, lon_i) = terranova_core::lat_lon_from_unit(mesh.pos_dvec3(idx));
            let mut dlon = (lon_i - lon_c).rem_euclid(std::f64::consts::TAU);
            if dlon > std::f64::consts::PI {
                dlon -= std::f64::consts::TAU;
            }
            let dlat = lat_i - lat_c;
            let ru = dlon * cos_a + dlat * sin_a;
            let rv = -dlon * sin_a + dlat * cos_a;
            (ru, rv, dlon.hypot(dlat))
        } else {
            let (ru, rv) =
                project_tangent_uv(c, east, north, cos_a, sin_a, mesh.pos_dvec3(idx), arc);
            (ru, rv, arc)
        };
        let w = match brush.shape {
            BrushShape::Circle => dist_to_falloff(dist_r / radius_rad, hardness),
            BrushShape::Square => {
                let d = u.abs().max(v.abs()) / radius_rad;
                dist_to_falloff(d, hardness)
            }
            BrushShape::Ellipse => {
                let d = ((u / radius_rad).powi(2) + (v / (radius_rad * aspect)).powi(2)).sqrt();
                dist_to_falloff(d, hardness)
            }
            BrushShape::Organic => {
                let theta = v.atan2(u);
                let r_eff =
                    radius_rad * organic_radius_scale(theta, brush.organic_roughness, brush.shape_seed);
                dist_to_falloff(dist_r / r_eff, hardness)
            }
            BrushShape::Scatter => {
                let mut best = 0.0_f32;
                let min_sub_rad = mesh.mean_arc_rad * 0.9;
                for &(du, dv, sr) in &scatter_dabs {
                    let sub_r = (sr * radius_rad).max(min_sub_rad);
                    let cu = du * radius_rad;
                    let cv = dv * radius_rad;
                    let d = ((u - cu).powi(2) + (v - cv).powi(2)).sqrt() / sub_r;
                    let sw = dist_to_falloff(d, hardness);
                    if sw > best {
                        best = sw;
                    }
                }
                best
            }
        };
        if w > 0.005 {
            weighted.push((idx, w));
        }
    }

    if weighted.is_empty() {
        return false;
    }

    match brush.kind {
        BrushKind::PaintLand => {
            for &(idx, w) in &weighted {
                if w <= 0.01 {
                    continue;
                }
                if terrain.two_tone_mode {
                    if w >= 0.25 {
                        terrain.land_mask[idx] = true;
                        terrain.elevation_m[idx] = sea_lvl + 350.0;
                    }
                } else {
                    let target = sea_lvl + 420.0 + 450.0 * w;
                    if terrain.elevation_m[idx] < target {
                        let step = (strength * 0.85 * w).clamp(0.0, 1.0);
                        let mut next = terrain.elevation_m[idx] * (1.0 - step) + target * step;
                        if w * strength >= 0.45 && next < sea_lvl + 90.0 {
                            next = sea_lvl + 90.0 * w;
                        }
                        terrain.elevation_m[idx] = next;
                    }
                    terrain.land_mask[idx] = terrain.elevation_m[idx] >= sea_lvl;
                }
            }
        }
        BrushKind::PaintOcean => {
            for &(idx, w) in &weighted {
                if w <= 0.01 {
                    continue;
                }
                if terrain.two_tone_mode {
                    if w >= 0.25 {
                        terrain.land_mask[idx] = false;
                        terrain.elevation_m[idx] = sea_lvl - 2800.0;
                    }
                } else {
                    let target = sea_lvl - 1800.0 * w - 250.0;
                    if terrain.elevation_m[idx] > target {
                        let step = (strength * 0.65 * w).clamp(0.0, 1.0);
                        terrain.elevation_m[idx] =
                            terrain.elevation_m[idx] * (1.0 - step) + target * step;
                    }
                    terrain.land_mask[idx] = terrain.elevation_m[idx] >= sea_lvl;
                }
            }
        }
        BrushKind::RaiseTerrain => {
            terrain.two_tone_mode = false;
            let has_liq = params.has_surface_liquid();
            let delta_scale = (max_el * 0.08).max(180.0) * strength;
            for &(idx, w) in &weighted {
                terrain.elevation_m[idx] =
                    (terrain.elevation_m[idx] + delta_scale * w).clamp(min_bath, max_el);
                terrain.land_mask[idx] = !has_liq || terrain.elevation_m[idx] >= sea_lvl;
            }
        }
        BrushKind::LowerTerrain => {
            terrain.two_tone_mode = false;
            let has_liq = params.has_surface_liquid();
            let delta_scale = (max_el * 0.08).max(180.0) * strength;
            for &(idx, w) in &weighted {
                let new_el = (terrain.elevation_m[idx] - delta_scale * w).clamp(min_bath, max_el);
                terrain.elevation_m[idx] = new_el;
                if !has_liq {
                    terrain.land_mask[idx] = true;
                } else if terrain.land_mask[idx] {
                    // Keep landlocked dry basins dry down to `min_dry_land_m`; below that or touching ocean becomes sea
                    let touches_sea = mesh
                        .cell_neighbors(idx)
                        .iter()
                        .any(|&nb| !terrain.land_mask[nb as usize]);
                    if new_el < min_dry || (touches_sea && new_el < sea_lvl) {
                        terrain.land_mask[idx] = false;
                    }
                }
            }
        }
        BrushKind::Flatten => {
            terrain.two_tone_mode = false;
            let has_liq = params.has_surface_liquid();
            let target = brush.target_elevation_m.clamp(min_bath, max_el);
            for &(idx, w) in &weighted {
                let ww = (w * strength).clamp(0.0, 1.0);
                terrain.elevation_m[idx] = terrain.elevation_m[idx] * (1.0 - ww) + target * ww;
                terrain.land_mask[idx] = !has_liq || terrain.elevation_m[idx] >= sea_lvl;
            }
        }
        BrushKind::Smooth => {
            let has_liq = params.has_surface_liquid();
            let mut updates = Vec::with_capacity(weighted.len());
            for &(idx, w) in &weighted {
                let ww = (w * strength * 0.65).clamp(0.0, 0.85);
                let nbrs = mesh.cell_neighbors(idx);
                if nbrs.is_empty() {
                    continue;
                }
                let avg: f32 = nbrs.iter().map(|&n| terrain.elevation_m[n as usize]).sum::<f32>()
                    / (nbrs.len() as f32);
                let new_val = terrain.elevation_m[idx] * (1.0 - ww) + avg * ww;
                updates.push((idx, new_val));
            }
            for (idx, val) in updates {
                terrain.elevation_m[idx] = val;
                if !terrain.two_tone_mode {
                    terrain.land_mask[idx] = !has_liq || val >= sea_lvl;
                }
            }
        }
        BrushKind::PaintBathymetry => {
            let target = brush.bathymetry_value.clamp(-1.0, 1.0);
            let max_depth = (min_bath - sea_lvl).min(-200.0);
            let mid_depth = (max_depth * 0.30).clamp(max_depth, -140.0);
            for &(idx, w) in &weighted {
                let ww = (w * strength).clamp(0.0, 1.0);
                if ww <= 0.01 {
                    continue;
                }
                terrain.bathymetry_hint[idx] =
                    terrain.bathymetry_hint[idx] * (1.0 - ww) + target * ww;
                if !terrain.land_mask[idx] {
                    // Also nudge ocean floor depth immediately relative to `sea_lvl` without double-counting
                    let h = terrain.bathymetry_hint[idx];
                    let goal_depth = if h >= 0.0 {
                        mid_depth * (1.0 - h) + (-140.0_f32.max(max_depth)) * h
                    } else {
                        mid_depth * (1.0 + h) + (max_depth * 0.88) * (-h)
                    };
                    terrain.elevation_m[idx] = (terrain.elevation_m[idx] * (1.0 - ww * 0.6)
                        + (sea_lvl + goal_depth) * (ww * 0.6))
                        .clamp(min_bath, sea_lvl - 5.0);
                }
            }
        }
        BrushKind::PaintShoreline => {
            for &(idx, w) in &weighted {
                if w >= 0.25 {
                    terrain.shoreline_mod[idx] = brush.shoreline_mod;
                }
            }
        }
        BrushKind::PaintReliefMask => {
            terrain.ensure_relief_mask_len();
            let reg = brush.relief_region;
            let dom = brush.relief_paint_domain;
            for &(idx, w) in &weighted {
                if w >= 0.25 && dom.allows_cell(terrain.land_mask[idx], reg) {
                    terrain.relief_mask[idx] = reg;
                }
            }
        }
        BrushKind::PaintBiome => {
            let n_cells = mesh.cell_count();
            if terrain.biome_override.len() != n_cells {
                terrain.biome_override.resize(n_cells, 0);
            }
            for &(idx, w) in &weighted {
                if w >= 0.25 {
                    if brush.target_biome_override == 0 || terrain.land_mask[idx] {
                        terrain.biome_override[idx] = brush.target_biome_override;
                    }
                }
            }
        }
        BrushKind::InspectPoint
        | BrushKind::SelectLandmass
        | BrushKind::SelectPlate
        | BrushKind::PlaceStation
        | BrushKind::PlaceVerticalZone
        | BrushKind::PlaceJetStream
        | BrushKind::PlaceSwirlVortex
        | BrushKind::PlaceTempSource => {}
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_brush_shapes_paint_and_generate_outlines() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let center = DVec3::new(1.0, 0.25, 0.0).normalize();
        for shape in BrushShape::ALL {
            let mut terrain = PlanetTerrain::new_ocean(&mesh, -2500.0);
            let brush = BrushSettings {
                kind: BrushKind::PaintLand,
                shape,
                radius_km: 1_200.0,
                strength: 1.0,
                hardness: 0.6,
                angle_deg: 25.0,
                aspect_ratio: 0.45,
                organic_roughness: 0.5,
                scatter_count: 5,
                shape_seed: 42,
                ..Default::default()
            };
            assert!(apply_brush(&mesh, &params, &mut terrain, center, &brush));
            assert!(terrain.land_mask.iter().any(|&l| l));
            let loops = brush_preview_outline_units(center, 0.2, &brush);
            assert!(!loops.is_empty());
            assert!(loops[0].len() >= 16);
        }
    }
}
