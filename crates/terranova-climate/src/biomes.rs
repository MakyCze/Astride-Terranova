//! Physical Biome Taxonomy (~18 Biomes + Custom User Biomes), Target Climate Envelopes
//! (for Backward Biome-Constrained Climate Solving), and Whittaker/Köppen Biome Classification.

use std::collections::HashMap;

use rayon::prelude::*;
use terranova_core::{GeodesicMesh, PlanetParams, PlanetTerrain, ShorelineModifier};

use crate::cryosphere::{CryoClass, CryosphereState};
use crate::hydrology::{HydrologyState, estimate_pet_mm_yr};
use crate::state::AnnualClimate;
use crate::{BiomeKind, BiomePalette, CustomBiomeDef};

/// Physical climate envelope associated with a standard or custom biome.
/// Used by both forward validation and the Milestone 5 backward biome-constrained climate solver.
#[derive(Debug, Clone, Copy)]
pub struct BiomeEnvelope {
    pub temp_min_c: f32,
    pub temp_max_c: f32,
    pub precip_min_mm: f32,
    pub precip_max_mm: f32,
    pub surface_albedo: f32,
}

impl BiomeEnvelope {
    #[inline]
    pub fn target_temp_c(self) -> f32 {
        0.5 * (self.temp_min_c + self.temp_max_c)
    }

    #[inline]
    pub fn target_precip_mm(self) -> f32 {
        0.5 * (self.precip_min_mm + self.precip_max_mm)
    }

    /// Signed temperature error needed to bring `t_c` inside `[temp_min_c, temp_max_c]` (`0.0` if satisfied!).
    #[inline]
    pub fn temp_residual_c(self, t_c: f32) -> f32 {
        if t_c < self.temp_min_c {
            self.temp_min_c - t_c
        } else if t_c > self.temp_max_c {
            self.temp_max_c - t_c
        } else {
            0.0
        }
    }

    /// Signed annual precipitation error needed to bring `p_mm` inside `[precip_min_mm, precip_max_mm]` (`0.0` if satisfied!).
    #[inline]
    pub fn precip_residual_mm(self, p_mm: f32) -> f32 {
        if p_mm < self.precip_min_mm {
            self.precip_min_mm - p_mm
        } else if p_mm > self.precip_max_mm {
            self.precip_max_mm - p_mm
        } else {
            0.0
        }
    }

    /// True if `(t_c, p_mm)` lies within this biome's physical envelope (with small tolerance margin).
    #[inline]
    pub fn is_satisfied(self, t_c: f32, p_mm: f32) -> bool {
        self.temp_residual_c(t_c).abs() <= 2.2 && self.precip_residual_mm(p_mm).abs() <= 140.0
    }
}

/// Returns the physical target climate envelope for any standard `BiomeKind`.
pub fn biome_kind_envelope(kind: BiomeKind) -> BiomeEnvelope {
    match kind {
        BiomeKind::OpenOcean => BiomeEnvelope {
            temp_min_c: -2.0,
            temp_max_c: 32.0,
            precip_min_mm: 100.0,
            precip_max_mm: 3500.0,
            surface_albedo: 0.08,
        },
        BiomeKind::CoastalShelf => BiomeEnvelope {
            temp_min_c: 0.0,
            temp_max_c: 32.0,
            precip_min_mm: 100.0,
            precip_max_mm: 3500.0,
            surface_albedo: 0.10,
        },
        BiomeKind::PolarSeaIce => BiomeEnvelope {
            temp_min_c: -45.0,
            temp_max_c: -2.0,
            precip_min_mm: 20.0,
            precip_max_mm: 600.0,
            surface_albedo: 0.76,
        },
        BiomeKind::TropicalRainforest => BiomeEnvelope {
            temp_min_c: 22.0,
            temp_max_c: 32.0,
            precip_min_mm: 1900.0,
            precip_max_mm: 4800.0,
            surface_albedo: 0.13,
        },
        BiomeKind::TropicalMonsoon => BiomeEnvelope {
            temp_min_c: 20.0,
            temp_max_c: 32.0,
            precip_min_mm: 1300.0,
            precip_max_mm: 3500.0,
            surface_albedo: 0.15,
        },
        BiomeKind::Savanna => BiomeEnvelope {
            temp_min_c: 19.0,
            temp_max_c: 32.0,
            precip_min_mm: 550.0,
            precip_max_mm: 1350.0,
            surface_albedo: 0.20,
        },
        BiomeKind::HotDesert => BiomeEnvelope {
            temp_min_c: 16.0,
            temp_max_c: 42.0,
            precip_min_mm: 0.0,
            precip_max_mm: 240.0,
            surface_albedo: 0.36,
        },
        BiomeKind::ColdDesert => BiomeEnvelope {
            temp_min_c: -6.0,
            temp_max_c: 15.0,
            precip_min_mm: 0.0,
            precip_max_mm: 240.0,
            surface_albedo: 0.30,
        },
        BiomeKind::SemiAridSteppe => BiomeEnvelope {
            temp_min_c: 2.0,
            temp_max_c: 22.0,
            precip_min_mm: 220.0,
            precip_max_mm: 520.0,
            surface_albedo: 0.25,
        },
        BiomeKind::MediterraneanChaparral => BiomeEnvelope {
            temp_min_c: 11.0,
            temp_max_c: 21.0,
            precip_min_mm: 380.0,
            precip_max_mm: 900.0,
            surface_albedo: 0.20,
        },
        BiomeKind::TemperateBroadleaf => BiomeEnvelope {
            temp_min_c: 6.0,
            temp_max_c: 18.0,
            precip_min_mm: 720.0,
            precip_max_mm: 1750.0,
            surface_albedo: 0.16,
        },
        BiomeKind::TemperateRainforest => BiomeEnvelope {
            temp_min_c: 5.0,
            temp_max_c: 17.0,
            precip_min_mm: 1750.0,
            precip_max_mm: 4200.0,
            surface_albedo: 0.14,
        },
        BiomeKind::TemperateGrassland => BiomeEnvelope {
            temp_min_c: 3.0,
            temp_max_c: 18.0,
            precip_min_mm: 420.0,
            precip_max_mm: 820.0,
            surface_albedo: 0.21,
        },
        BiomeKind::BorealTaiga => BiomeEnvelope {
            temp_min_c: -5.0,
            temp_max_c: 6.0,
            precip_min_mm: 320.0,
            precip_max_mm: 1100.0,
            surface_albedo: 0.17,
        },
        BiomeKind::Tundra => BiomeEnvelope {
            temp_min_c: -14.0,
            temp_max_c: -2.0,
            precip_min_mm: 80.0,
            precip_max_mm: 550.0,
            surface_albedo: 0.35,
        },
        BiomeKind::Alpine => BiomeEnvelope {
            temp_min_c: -10.0,
            temp_max_c: 4.0,
            precip_min_mm: 250.0,
            precip_max_mm: 1600.0,
            surface_albedo: 0.32,
        },
        BiomeKind::GlacierIceSheet => BiomeEnvelope {
            temp_min_c: -55.0,
            temp_max_c: -5.0,
            precip_min_mm: 40.0,
            precip_max_mm: 1800.0,
            surface_albedo: 0.80,
        },
        BiomeKind::WetlandSwamp => BiomeEnvelope {
            temp_min_c: 8.0,
            temp_max_c: 30.0,
            precip_min_mm: 1200.0,
            precip_max_mm: 3600.0,
            surface_albedo: 0.14,
        },
    }
}

/// Converts a stored `terrain.biome_override` u16 code (`0` = none, `1..=18` = `BiomeKind + 1`, `100+` = Custom)
/// into its physical target `BiomeEnvelope`, display name, and RGB color (Natural palette).
pub fn resolve_biome_override(
    override_code: u16,
    custom_biomes: &[CustomBiomeDef],
) -> Option<(BiomeEnvelope, String, [u8; 3])> {
    resolve_biome_override_with_palette(override_code, custom_biomes, BiomePalette::Natural)
}

/// Converts a stored `terrain.biome_override` u16 code using the requested `BiomePalette`.
pub fn resolve_biome_override_with_palette(
    override_code: u16,
    custom_biomes: &[CustomBiomeDef],
    palette: BiomePalette,
) -> Option<(BiomeEnvelope, String, [u8; 3])> {
    if override_code == 0 {
        return None;
    }
    if (1..=18).contains(&override_code) {
        let kind = BiomeKind::ALL[(override_code - 1) as usize];
        return Some((
            biome_kind_envelope(kind),
            kind.label().to_owned(),
            kind.color_rgb_with_palette(palette),
        ));
    }
    custom_biomes
        .iter()
        .find(|c| c.id == override_code)
        .map(|c| {
            let t = c.target_mean_temp_c;
            let p = c.target_annual_precip_mm.max(0.0);
            let p_span = (p * 0.25).max(120.0);
            (
                BiomeEnvelope {
                    temp_min_c: t - 3.5,
                    temp_max_c: t + 3.5,
                    precip_min_mm: (p - p_span).max(0.0),
                    precip_max_mm: p + p_span,
                    surface_albedo: if p < 250.0 { 0.32 } else { 0.18 },
                },
                c.name.clone(),
                c.color_rgb,
            )
        })
}

/// Returns `(color_rgb, display_name)` for a classified `biome_id` (`0..17` = `BiomeKind`, `100+` = Custom).
pub fn biome_color_and_name(biome_id: u16, custom_biomes: &[CustomBiomeDef]) -> ([u8; 3], String) {
    biome_color_and_name_with_palette(biome_id, custom_biomes, BiomePalette::Natural)
}

/// Returns `(color_rgb, display_name)` for a classified `biome_id` using the selected `BiomePalette`.
pub fn biome_color_and_name_with_palette(
    biome_id: u16,
    custom_biomes: &[CustomBiomeDef],
    palette: BiomePalette,
) -> ([u8; 3], String) {
    if (biome_id as usize) < BiomeKind::ALL.len() {
        let k = BiomeKind::ALL[biome_id as usize];
        return (k.color_rgb_with_palette(palette), k.label().to_owned());
    }
    if let Some(c) = custom_biomes.iter().find(|c| c.id == biome_id) {
        return (c.color_rgb, c.name.clone());
    }
    ([128, 128, 128], format!("Custom Biome #{biome_id}"))
}

/// Complete classified biome map across the geodesic world mesh.
#[derive(Debug, Clone)]
pub struct BiomeMap {
    pub mesh_level: u8,
    /// Classified biome ID per cell (`0..17` = `BiomeKind as u16`, `100+` = `CustomBiomeDef::id`).
    pub biome_id: Vec<u16>,
    /// Annual Aridity Index (`P / PET`) per cell (`<0.2` = hyper-arid desert, `>1.0` = humid forest).
    pub aridity_index: Vec<f32>,
    /// Global area-weighted coverage summary sorted descending: `(biome_id, name, rgb, land_or_total_pct)`.
    pub coverage_summary: Vec<(u16, String, [u8; 3], f32)>,
}

/// Classifies every cell on `mesh` into one of the 18 physical `BiomeKind` categories
/// (or a matching painted `CustomBiomeDef` when within envelope / overridden),
/// applying 1 default pass of elevation-aware spatial smoothing to eliminate isolated speckles.
pub fn classify_biomes(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    custom_biomes: &[CustomBiomeDef],
) -> BiomeMap {
    classify_biomes_with_smoothing(
        mesh,
        params,
        terrain,
        climate,
        hydrology,
        cryosphere,
        custom_biomes,
        1,
    )
}

/// Classifies biomes with configurable elevation-aware climate blending & majority-filter smoothing
/// (`smooth_passes` in `0..=3`: `0` = raw per-cell, `1` = default balanced, `2..=3` = macro atlas bands).
#[allow(clippy::too_many_arguments)]
pub fn classify_biomes_with_smoothing(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    custom_biomes: &[CustomBiomeDef],
    smooth_passes: u8,
) -> BiomeMap {
    let n = mesh.cell_count();
    let sea_lvl = params.sea_level_m as f32;
    let has_liquid = params.has_surface_liquid() && !climate.sublimation_warning;
    let freeze_c = params
        .liquid_cycle
        .properties
        .freezing_point_c(params.effective_pressure_bar()) as f32;
    const EARTH_YEAR_DAYS: f32 = 365.25;

    // Sample ALL keyframes (4..=24 evenly spaced across the year) into 4 seasonal quarter means
    // so traveling baroclinic storms never produce random single-frame desert/rainforest artifacts!
    let n_kf = climate.frame_count().clamp(4, 24);
    let sample_frames: Vec<(usize, _)> = (0..n_kf)
        .map(|k| {
            let yf = k as f64 / n_kf as f64;
            let q = ((yf * 4.0).floor() as usize).min(3);
            (q, climate.resolve_frame_pair(yf))
        })
        .collect();
    let mut q_counts = [0.0_f32; 4];
    for &(q, _) in &sample_frames {
        q_counts[q] += 1.0;
    }

    let rows: Vec<(u16, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p_unit = mesh.pos_dvec3(i);
            let is_land = !has_liquid || terrain.land_mask[i];

            let mut q_t = [0.0_f32; 4];
            let mut q_p = [0.0_f32; 4];
            let mut ins_sum = 0.0_f32;
            let mut max_sea_ice = 0.0_f32;
            let mut min_snow = f32::INFINITY;

            for (q, (kf0, kf1, ft)) in &sample_frames {
                let s = if climate.mesh_level == mesh.level {
                    AnnualClimate::sample_pair_cell(kf0, kf1, *ft, i)
                } else {
                    climate.sample_pair_unit(kf0, kf1, *ft, p_unit)
                };
                q_t[*q] += s.air_temp_c;
                // Normalize precipitation to 365.25-day Earth-year mm/yr to match PET & Whittaker/Köppen thresholds
                q_p[*q] += s.precip_mm_day * EARTH_YEAR_DAYS;
                ins_sum += s.insolation_net_w_m2 / n_kf as f32;
                max_sea_ice = max_sea_ice.max(s.sea_ice_m);
                min_snow = min_snow.min(s.snow_depth_m);
            }
            if !min_snow.is_finite() {
                min_snow = 0.0;
            }
            let mut t_sum = 0.0_f32;
            let mut t_max = f32::NEG_INFINITY;
            let mut t_min = f32::INFINITY;
            let mut p_yr = 0.0_f32;
            let mut p_min_q = f32::INFINITY;
            let mut p_max_q = 0.0_f32;
            let mut warm_q_idx = 0usize;
            for q in 0..4 {
                if q_counts[q] > 0.0 {
                    q_t[q] /= q_counts[q];
                    q_p[q] /= q_counts[q];
                }
                t_sum += q_t[q];
                if q_t[q] > t_max {
                    t_max = q_t[q];
                    warm_q_idx = q;
                }
                if q_t[q] < t_min {
                    t_min = q_t[q];
                }
                p_yr += q_p[q] * 0.25;
                p_min_q = p_min_q.min(q_p[q]);
                p_max_q = p_max_q.max(q_p[q]);
            }
            let t_mean = t_sum * 0.25;
            let pet = estimate_pet_mm_yr(t_mean, ins_sum, 1.0);
            let aridity = if has_liquid { p_yr / pet.max(1.0) } else { 0.0 };

            // Ocean classification
            if !is_land {
                let is_ice = cryosphere
                    .and_then(|c| c.cryo_class.get(i).copied())
                    .is_some_and(|cc| {
                        matches!(
                            cc,
                            CryoClass::PerennialSeaIce | CryoClass::SeasonalSeaIce | CryoClass::IceShelf
                        )
                    })
                    || max_sea_ice >= 0.20;
                if is_ice {
                    return (BiomeKind::PolarSeaIce as u16, aridity);
                }
                if terrain.elevation_m[i] >= sea_lvl - 420.0 {
                    return (BiomeKind::CoastalShelf as u16, aridity);
                }
                return (BiomeKind::OpenOcean as u16, aridity);
            }

            // If user painted a Custom Biome (`>= 100`) and climate matches its envelope (or nearby), label it!
            let ov = terrain.biome_override.get(i).copied().unwrap_or(0);
            if ov >= 100 {
                if let Some((env, _, _)) = resolve_biome_override(ov, custom_biomes) {
                    if env.temp_residual_c(t_mean).abs() <= 5.5
                        && env.precip_residual_mm(p_yr).abs() <= 380.0
                    {
                        return (ov, aridity);
                    }
                }
            }

            // Dry / Airless planets: classify cleanly by temperature into HotDesert / ColdDesert / Alpine
            if !has_liquid {
                let kind = if t_mean >= 14.0 {
                    BiomeKind::HotDesert
                } else if terrain.elevation_m[i] > sea_lvl + 2_600.0 {
                    BiomeKind::Alpine
                } else {
                    BiomeKind::ColdDesert
                };
                return (kind as u16, 0.0);
            }

            // 1. Glacier / Ice Sheet (SIA ice thickness >= 25 m OR true polar permanent freeze EF)
            let sia_ice = cryosphere
                .and_then(|c| c.ice_thickness_m.get(i).copied())
                .unwrap_or(0.0);
            if sia_ice >= 25.0
                || t_max <= freeze_c - 0.5
                || (cryosphere.is_none() && min_snow >= 0.45 && t_mean < freeze_c - 2.0)
            {
                return (BiomeKind::GlacierIceSheet as u16, aridity);
            }

            // 2. High-altitude Alpine zone
            let elev_above_sea = (terrain.elevation_m[i] - sea_lvl).max(0.0);
            if elev_above_sea >= 2_800.0 && t_mean < 8.0 {
                return (BiomeKind::Alpine as u16, aridity);
            }

            // 3. Polar Tundra (real Köppen ET: warmest-quarter temperature < 9.5°C!
            //    Cold-winter / warm-summer continental interiors belong to Boreal Taiga, not Tundra!)
            if t_max < 9.5 || (t_mean < -11.0 && t_max < 11.5) {
                return (BiomeKind::Tundra as u16, aridity);
            }

            // 4. Deserts & Semi-Arid Steppe (by Aridity Index & annual precipitation)
            if p_yr < 250.0 || aridity < 0.20 {
                let k = if t_mean >= 15.0 {
                    BiomeKind::HotDesert
                } else {
                    BiomeKind::ColdDesert
                };
                return (k as u16, aridity);
            }
            if p_yr < 480.0 || aridity < 0.42 {
                return (BiomeKind::SemiAridSteppe as u16, aridity);
            }

            // 5. Boreal / Taiga (subarctic conifer forest)
            if t_mean < 5.0 || (t_min < -6.5 && t_max < 19.5) {
                return (BiomeKind::BorealTaiga as u16, aridity);
            }

            // 6. Wetland / Swamp / Mangrove (Delta shoreline OR resolution-invariant mega-river floodplain)
            let mega_river_q = (2_200.0 * (params.diameter_km / 12_742.0).clamp(0.15, 4.0)) as f32;
            let high_river = hydrology
                .is_some_and(|h| {
                    h.strahler_order.get(i).copied().unwrap_or(0) >= 3
                        && h.discharge_m3s.get(i).copied().unwrap_or(0.0) >= mega_river_q
                })
                && elev_above_sea < 280.0
                && p_yr > 950.0;
            let is_delta = terrain.shoreline_mod[i] == ShorelineModifier::DeltaMarsh && p_yr > 650.0;
            if is_delta || high_river {
                return (BiomeKind::WetlandSwamp as u16, aridity);
            }

            // 7. Tropical Biomes (mean >= 19.5°C, frost-free)
            if t_mean >= 19.5 && t_min >= 11.0 {
                if p_yr >= 1_750.0 && p_min_q >= 550.0 {
                    return (BiomeKind::TropicalRainforest as u16, aridity);
                }
                if p_yr >= 1_250.0 || (p_yr >= 900.0 && p_max_q > p_min_q * 2.0) {
                    return (BiomeKind::TropicalMonsoon as u16, aridity);
                }
                return (BiomeKind::Savanna as u16, aridity);
            }

            // 8. Temperate Biomes
            // Mediterranean: dry warm summer quarter (`q_p[warm_q_idx]`) vs wet cooler season
            let summer_dry = q_p[warm_q_idx] < p_max_q * 0.45 && p_yr < 1_050.0 && t_mean >= 11.5;
            if summer_dry {
                return (BiomeKind::MediterraneanChaparral as u16, aridity);
            }
            if p_yr >= 1_750.0 {
                return (BiomeKind::TemperateRainforest as u16, aridity);
            }
            if p_yr >= 760.0 {
                return (BiomeKind::TemperateBroadleaf as u16, aridity);
            }
            (BiomeKind::TemperateGrassland as u16, aridity)
        })
        .collect();

    let mut biome_id = Vec::with_capacity(n);
    let mut aridity_index = Vec::with_capacity(n);
    for (bid, arid) in rows {
        biome_id.push(bid);
        aridity_index.push(arid);
    }

    // Elevation-aware majority-filter smoothing (removes isolated 1-cell storm/edge speckles
    // while strictly preserving oceans, glaciers, wetlands, alpine peaks & custom biome overrides!)
    let passes = smooth_passes.min(3);
    if passes > 0 {
        let mut next_bid = biome_id.clone();
        for _ in 0..passes {
            next_bid.par_iter_mut().enumerate().for_each(|(i, out)| {
                let cur = biome_id[i];
                *out = cur;
                if !terrain.land_mask[i]
                    || cur >= 100
                    || cur == BiomeKind::GlacierIceSheet as u16
                    || cur == BiomeKind::WetlandSwamp as u16
                    || cur == BiomeKind::Alpine as u16
                {
                    return;
                }
                if terrain.biome_override.get(i).copied().unwrap_or(0) != 0 {
                    return;
                }
                let el0 = terrain.elevation_m[i];
                let nbrs = mesh.cell_neighbors(i);
                let mut same_cnt = 0u8;
                let mut valid_cnt = 0u8;
                let mut counts: [(u16, u8); 6] = [(0, 0); 6];
                let mut n_uniq = 0usize;
                for &nb in nbrs {
                    let nbi = nb as usize;
                    if !terrain.land_mask[nbi] || (terrain.elevation_m[nbi] - el0).abs() > 650.0 {
                        continue;
                    }
                    let nb_b = biome_id[nbi];
                    if nb_b >= 100 {
                        continue;
                    }
                    valid_cnt += 1;
                    if nb_b == cur {
                        same_cnt += 1;
                    }
                    let mut found = false;
                    for slot in counts.iter_mut().take(n_uniq) {
                        if slot.0 == nb_b {
                            slot.1 += 1;
                            found = true;
                            break;
                        }
                    }
                    if !found && n_uniq < 6 {
                        counts[n_uniq] = (nb_b, 1);
                        n_uniq += 1;
                    }
                }
                if valid_cnt >= 3 && same_cnt <= 1 {
                    let mut best_b = cur;
                    let mut best_c = 0u8;
                    for &(b, c) in counts.iter().take(n_uniq) {
                        if c > best_c {
                            best_c = c;
                            best_b = b;
                        }
                    }
                    if best_c >= 3 && best_b != cur {
                        *out = best_b;
                    }
                }
            });
            std::mem::swap(&mut biome_id, &mut next_bid);
        }
    }

    let mut area_by_id: HashMap<u16, f64> = HashMap::new();
    let mut total_area = 0.0_f64;
    for (i, &bid) in biome_id.iter().enumerate() {
        let a = mesh.cell_steradians[i] as f64;
        total_area += a;
        *area_by_id.entry(bid).or_insert(0.0) += a;
    }

    let mut coverage_summary: Vec<(u16, String, [u8; 3], f32)> = area_by_id
        .into_iter()
        .map(|(bid, area)| {
            let (rgb, name) = biome_color_and_name(bid, custom_biomes);
            (bid, name, rgb, (area / total_area.max(1e-9) * 100.0) as f32)
        })
        .collect();
    coverage_summary.sort_by(|a, b| b.3.total_cmp(&a.3));

    BiomeMap {
        mesh_level: mesh.level,
        biome_id,
        aridity_index,
        coverage_summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_envelopes_cover_all_18_standard_and_custom_biomes() {
        for kind in BiomeKind::ALL {
            let env = biome_kind_envelope(kind);
            assert!(env.temp_max_c > env.temp_min_c);
            assert!(env.precip_max_mm >= env.precip_min_mm);
            assert!(env.is_satisfied(env.target_temp_c(), env.target_precip_mm()));
        }
        let custom = vec![CustomBiomeDef {
            id: 100,
            name: "Crystal Geothermal Basin".to_owned(),
            color_rgb: [190, 90, 240],
            target_mean_temp_c: 34.0,
            target_annual_precip_mm: 450.0,
        }];
        let (env, name, _) = resolve_biome_override(100, &custom).expect("resolve custom biome");
        assert_eq!(name, "Crystal Geothermal Basin");
        assert!(env.is_satisfied(34.0, 450.0));
    }
}
