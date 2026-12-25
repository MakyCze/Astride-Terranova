//! Weather Station Climograph extraction, 8-sector Wind Rose binning, and Köppen-Geiger classification.

use glam::DVec3;
use terranova_core::PlanetParams;

use crate::state::AnnualClimate;

/// One seasonal/monthly bin in a Weather Station's annual climograph.
#[derive(Debug, Clone, Copy)]
pub struct MonthlyClimateBin {
    pub year_frac: f64,
    pub air_temp_c: f32,
    pub sea_temp_c: f32,
    pub precip_mm: f32,
    pub snow_mm: f32,
    pub humidity_pct: f32,
    pub pressure_hpa: f32,
    pub wind_speed_ms: f32,
    pub wind_dir_deg: f32,
}

/// Extracted annual meteorological profile for any pinned Weather Station on the planet.
#[derive(Debug, Clone)]
pub struct StationClimograph {
    pub bins: Vec<MonthlyClimateBin>,
    pub mean_temp_c: f32,
    pub min_temp_c: f32,
    pub max_temp_c: f32,
    pub annual_precip_mm: f32,
    pub annual_snow_mm: f32,
    pub mean_wind_ms: f32,
    /// 8-sector Wind Rose (`[N, NE, E, SE, S, SW, W, NW]` — direction wind blows TOWARD / FROM normalized):
    /// `(frequency_0_to_1, mean_speed_ms)` per sector (standard meteorological "blowing FROM" compass).
    pub wind_rose_from: [(f32, f32); 8],
    pub koppen_code: &'static str,
    pub koppen_name: &'static str,
}

impl StationClimograph {
    pub fn extract(pos_unit: DVec3, params: &PlanetParams, climate: &AnnualClimate) -> Self {
        let n = climate.frame_count().clamp(1, 24);
        let days_per_bin = (params.year_length_earth_days / n as f64) as f32;

        let mut bins = Vec::with_capacity(n);
        let mut sum_t = 0.0_f32;
        let mut min_t = f32::INFINITY;
        let mut max_t = f32::NEG_INFINITY;
        let mut sum_pr = 0.0_f32;
        let mut sum_sn = 0.0_f32;
        let mut sum_ws = 0.0_f32;

        let mut rose_cnt = [0.0_f32; 8];
        let mut rose_spd = [0.0_f32; 8];

        for kf_i in 0..n {
            let yf = kf_i as f64 / n as f64;
            let s = climate.sample_unit(pos_unit, yf);
            let pr_mm = s.precip_mm_day * days_per_bin;
            let sn_mm = pr_mm * s.snow_frac;
            let ws = s.wind_speed_lower();
            // Meteorological direction wind is blowing FROM (0°=N, 90°=E, 180°=S, 270°=W)
            let from_deg = ((-s.wind_lower[0]).atan2(-s.wind_lower[1]).to_degrees()).rem_euclid(360.0);
            let sector = (((from_deg + 22.5) / 45.0).floor() as usize) % 8;
            rose_cnt[sector] += 1.0;
            rose_spd[sector] += ws;

            sum_t += s.air_temp_c;
            min_t = min_t.min(s.air_temp_c);
            max_t = max_t.max(s.air_temp_c);
            sum_pr += pr_mm;
            sum_sn += sn_mm;
            sum_ws += ws;

            bins.push(MonthlyClimateBin {
                year_frac: yf,
                air_temp_c: s.air_temp_c,
                sea_temp_c: s.sea_temp_c,
                precip_mm: pr_mm,
                snow_mm: sn_mm,
                humidity_pct: s.humidity * 100.0,
                pressure_hpa: s.pressure_hpa,
                wind_speed_ms: ws,
                wind_dir_deg: from_deg,
            });
        }

        let mean_temp_c = sum_t / n as f32;
        let mean_wind_ms = sum_ws / n as f32;
        let mut wind_rose_from = [(0.0_f32, 0.0_f32); 8];
        for k in 0..8 {
            if rose_cnt[k] > 0.0 {
                wind_rose_from[k] = (rose_cnt[k] / n as f32, rose_spd[k] / rose_cnt[k]);
            }
        }

        let (koppen_code, koppen_name) =
            classify_koppen(&bins, mean_temp_c, min_t, max_t, sum_pr, params);

        Self {
            bins,
            mean_temp_c,
            min_temp_c: min_t,
            max_temp_c: max_t,
            annual_precip_mm: sum_pr,
            annual_snow_mm: sum_sn,
            mean_wind_ms,
            wind_rose_from,
            koppen_code,
            koppen_name,
        }
    }
}

/// Standard Köppen-Geiger climate classification (normalized to 365-day equivalent precipitation).
fn classify_koppen(
    bins: &[MonthlyClimateBin],
    mean_t: f32,
    min_t: f32,
    max_t: f32,
    annual_p_raw: f32,
    params: &PlanetParams,
) -> (&'static str, &'static str) {
    let yr_norm = (365.25 / params.year_length_earth_days.max(1.0)) as f32;
    let p_ann = annual_p_raw * yr_norm;

    // E: Polar / Glacial
    if max_t < 0.0 {
        return ("EF", "Ice Cap / Perpetual Frost");
    }
    if max_t < 10.0 {
        return ("ET", "Tundra / Alpine");
    }

    // B: Arid (Desert / Steppe)
    let arid_thresh = (20.0 * mean_t.max(0.0) + 140.0).max(140.0);
    if p_ann < arid_thresh * 0.5 {
        return if mean_t >= 18.0 {
            ("BWh", "Hot Desert")
        } else {
            ("BWk", "Cold Desert")
        };
    }
    if p_ann < arid_thresh {
        return if mean_t >= 18.0 {
            ("BSh", "Hot Semi-Arid Steppe")
        } else {
            ("BSk", "Cold Semi-Arid Steppe")
        };
    }

    // Monthly-equivalent min/max precipitation for seasonality
    let month_scale = (bins.len() as f32 / 12.0) * yr_norm;
    let min_p_m = bins
        .iter()
        .map(|b| b.precip_mm * month_scale)
        .fold(f32::INFINITY, f32::min);

    // A: Tropical (coldest month >= 18°C)
    if min_t >= 18.0 {
        if min_p_m >= 60.0 {
            return ("Af", "Tropical Rainforest");
        }
        let mon_thresh = 100.0 - p_ann / 25.0;
        if min_p_m >= mon_thresh {
            return ("Am", "Tropical Monsoon");
        }
        return ("Aw", "Tropical Savanna");
    }

    // Warmest half vs coldest half precipitation ratio
    let mut warm_p = 0.0_f32;
    let mut cool_p = 0.0_f32;
    for b in bins {
        if b.air_temp_c >= mean_t {
            warm_p += b.precip_mm;
        } else {
            cool_p += b.precip_mm;
        }
    }

    // C: Temperate (coldest month > -3°C)
    if min_t > -3.0 {
        if cool_p > warm_p * 1.8 && min_p_m < 40.0 {
            return if max_t >= 22.0 {
                ("Csa", "Hot-Summer Mediterranean")
            } else {
                ("Csb", "Warm-Summer Mediterranean")
            };
        }
        if warm_p > cool_p * 2.2 {
            return ("Cwa", "Monsoon-Influenced Humid Subtropical");
        }
        return if max_t >= 22.0 {
            ("Cfa", "Humid Subtropical")
        } else {
            ("Cfb", "Oceanic Temperate")
        };
    }

    // D: Continental / Boreal (coldest month <= -3°C)
    let warm_months = bins
        .iter()
        .filter(|b| b.air_temp_c >= 10.0)
        .count() as f32
        * (12.0 / bins.len().max(1) as f32);
    if warm_months < 4.0 {
        ("Dfc", "Subarctic / Boreal Taiga")
    } else if max_t >= 22.0 {
        ("Dfa", "Hot-Summer Continental")
    } else {
        ("Dfb", "Warm-Summer Continental")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClimateForcingConfig, ClimateSimConfig, simulate_annual_climate};
    use terranova_core::{GeodesicMesh, OrbitalSystem, PlanetTerrain, unit_from_lat_lon};

    #[test]
    fn climograph_extracts_valid_wind_rose_and_koppen_code() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let mut orbit = OrbitalSystem::default();
        if let Some(r) = orbit.primary_ring_mut() {
            r.enabled = false;
        }
        let terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);
        let cfg = ClimateSimConfig {
            keyframe_count: 12,
            sim_level: 3,
            spinup_years: 1,
            ..Default::default()
        };
        let clim = simulate_annual_climate(
            &mesh,
            &terrain,
            &params,
            &orbit,
            &ClimateForcingConfig::default(),
            &cfg,
        );
        let cg = StationClimograph::extract(unit_from_lat_lon(0.1, 0.0), &params, &clim);
        assert_eq!(cg.bins.len(), 12);
        let freq_sum: f32 = cg.wind_rose_from.iter().map(|&(f, _)| f).sum();
        assert!((freq_sum - 1.0).abs() < 1e-3, "wind rose freq_sum={freq_sum}");
        assert!(!cg.koppen_code.is_empty());
    }
}
