//! Planetary Almanac **JSON** summary exporter & Weather Stations **CSV** tabular exporter
//! for writers, game developers, worldbuilding wikis, and external data pipelines.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use serde::Serialize;
use terranova_climate::{
    AnnualClimate, BiomeMap, ClimateForcingConfig, CryosphereState, HydrologyState,
    StationClimograph, biome_color_and_name,
};
use terranova_core::{
    GeodesicMesh, OrbitalSystem, PlanetParams, PlanetTerrain, WeatherStation,
    compute_annual_solar_profile, lat_lon_from_unit,
};
use terranova_tectonics::TectonicState;

#[derive(Serialize)]
struct AlmanacDocument {
    generator: String,
    planet: AlmanacPlanet,
    terrain: AlmanacTerrain,
    tectonics: Option<AlmanacTectonics>,
    climate: Option<AlmanacClimate>,
    hydrology: Option<AlmanacHydrology>,
    cryosphere: Option<AlmanacCryosphere>,
    biomes: Vec<AlmanacBiomeEntry>,
    forced_sources: AlmanacForcings,
    stations: Vec<AlmanacStation>,
}

#[derive(Serialize)]
struct AlmanacPlanet {
    name: String,
    diameter_km: f64,
    radius_km: f64,
    surface_area_km2: f64,
    gravity_ms2: f64,
    mass_earth: f64,
    surface_pressure_bar: f64,
    day_length_hours: f64,
    year_length_earth_days: f64,
    axial_tilt_deg: f64,
    eccentricity: f64,
    retrograde: bool,
    tidally_locked: bool,
    liquid_name: String,
    has_rings: bool,
    ring_inner_alt_km: f64,
    ring_outer_alt_km: f64,
    ring_inclination_deg: f64,
    primary_star_solar_constant_w_m2: f64,
}

#[derive(Serialize)]
struct AlmanacTerrain {
    mesh_level: u8,
    cell_count: usize,
    land_fraction_pct: f64,
    ocean_fraction_pct: f64,
    highest_elevation_m: f32,
    lowest_elevation_m: f32,
    sea_level_m: f64,
    landmass_count: usize,
}

#[derive(Serialize)]
struct AlmanacTectonics {
    plate_count: usize,
    geological_age_ma: f64,
    hotspot_count: usize,
}

#[derive(Serialize)]
struct AlmanacClimate {
    gcm_level: u8,
    frame_count: usize,
    is_periodic_full_year: bool,
    sim_start_day: f64,
    sim_end_day: f64,
    global_mean_air_temp_c: f32,
    global_mean_sst_c: f32,
    global_mean_precip_mm_yr: f32,
    peak_wind_ms: f32,
    peak_ocean_ms: f32,
    hadley_cells_per_hemisphere: u8,
}

#[derive(Serialize)]
struct AlmanacHydrology {
    exorheic_basins: usize,
    endorheic_basins: usize,
    freshwater_lakes: usize,
    saline_lakes: usize,
    playa_lakes: usize,
    max_river_discharge_m3s: f32,
    max_strahler_order: u8,
    top_basins: Vec<AlmanacBasin>,
    top_lakes: Vec<AlmanacLake>,
}

#[derive(Serialize)]
struct AlmanacBasin {
    id: u32,
    outlet_lat_deg: f64,
    outlet_lon_deg: f64,
    is_endorheic: bool,
    area_km2: f64,
    discharge_m3s: f32,
}

#[derive(Serialize)]
struct AlmanacLake {
    id: u32,
    lat_deg: f64,
    lon_deg: f64,
    kind: String,
    area_km2: f64,
    max_depth_m: f32,
}

#[derive(Serialize)]
struct AlmanacCryosphere {
    land_ice_volume_km3: f64,
    max_ice_thickness_m: f32,
    glaciated_land_pct: f32,
    perennial_sea_ice_pct: f32,
    eustatic_sea_level_drawdown_m: f32,
}

#[derive(Serialize)]
struct AlmanacBiomeEntry {
    biome_id: u16,
    name: String,
    area_pct: f32,
}

#[derive(Serialize)]
struct AlmanacForcings {
    vertical_zones: usize,
    jet_streams: usize,
    swirl_vortices: usize,
    temperature_sources: usize,
    custom_biomes: usize,
}

#[derive(Serialize)]
struct AlmanacStation {
    id: u32,
    name: String,
    lat_deg: f64,
    lon_deg: f64,
    elevation_m: f32,
    is_land: bool,
    biome: String,
    koppen_code: String,
    mean_temp_c: Option<f32>,
    min_month_temp_c: Option<f32>,
    max_month_temp_c: Option<f32>,
    annual_precip_mm: Option<f32>,
    peak_wind_ms: Option<f32>,
    min_daylight_hours: f64,
    max_daylight_hours: f64,
    ring_shadow_days: usize,
}

/// Exports a rich, self-contained **Planetary Almanac JSON** document covering astronomy, terrain,
/// tectonics, climate, hydrology, cryosphere, biomes, forced sources, and weather stations.
#[allow(clippy::too_many_arguments)]
pub fn export_planetary_almanac_json(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    terrain: &PlanetTerrain,
    tectonics: Option<&TectonicState>,
    climate: Option<&AnnualClimate>,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    biome_map: Option<&BiomeMap>,
    forcing_cfg: &ClimateForcingConfig,
    stations: &[WeatherStation],
) -> Result<(), String> {
    let (has_rings, r_in, r_out, r_inc) = orbit
        .primary_ring()
        .map(|r| (r.enabled, r.inner_altitude_km, r.outer_altitude_km, r.inclination_deg))
        .unwrap_or((false, 0.0, 0.0, 0.0));
    let primary_flux = orbit
        .lights
        .iter()
        .find(|l| l.enabled)
        .map(|l| l.solar_constant_w_m2())
        .unwrap_or(0.0);

    let land_frac = terrain.land_area_fraction(mesh) * 100.0;
    let hi_el = terrain
        .elevation_m
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let lo_el = terrain
        .elevation_m
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);

    let almanac_tec = tectonics.map(|t| AlmanacTectonics {
        plate_count: t.plates.len(),
        geological_age_ma: t.time_ma,
        hotspot_count: t.hotspots.iter().filter(|h| h.enabled).count(),
    });

    let almanac_clim = climate.map(|c| AlmanacClimate {
        gcm_level: c.base_gcm_level,
        frame_count: c.frame_count(),
        is_periodic_full_year: c.is_periodic_full_year,
        sim_start_day: c.sim_start_day,
        sim_end_day: c.sim_end_day,
        global_mean_air_temp_c: c.global_mean_temp_c,
        global_mean_sst_c: c.global_mean_sst_c,
        global_mean_precip_mm_yr: c.global_mean_precip_mm_yr,
        peak_wind_ms: c.max_wind_ms,
        peak_ocean_ms: c.max_ocean_ms,
        hadley_cells_per_hemisphere: c.hadley_cells_per_hemisphere,
    });

    let almanac_hydro = hydrology.map(|hy| AlmanacHydrology {
        exorheic_basins: hy.ocean_basin_count,
        endorheic_basins: hy.endorheic_basin_count,
        freshwater_lakes: hy.freshwater_lake_count,
        saline_lakes: hy.saline_lake_count,
        playa_lakes: hy.playa_count,
        max_river_discharge_m3s: hy.max_discharge_m3s,
        max_strahler_order: hy.max_strahler,
        top_basins: hy
            .basins
            .iter()
            .take(15)
            .filter(|b| b.outlet_cell < mesh.cell_count())
            .map(|b| {
                let (lat, lon) = lat_lon_from_unit(mesh.pos_dvec3(b.outlet_cell));
                AlmanacBasin {
                    id: b.id,
                    outlet_lat_deg: lat.to_degrees(),
                    outlet_lon_deg: lon.to_degrees(),
                    is_endorheic: b.is_endorheic,
                    area_km2: b.area_km2,
                    discharge_m3s: b.total_discharge_m3s,
                }
            })
            .collect(),
        top_lakes: hy
            .lakes
            .iter()
            .take(15)
            .map(|lk| {
                let (lat, lon) = lat_lon_from_unit(lk.center_unit);
                AlmanacLake {
                    id: lk.id,
                    lat_deg: lat.to_degrees(),
                    lon_deg: lon.to_degrees(),
                    kind: lk.kind.label().to_owned(),
                    area_km2: lk.surface_area_km2,
                    max_depth_m: lk.max_depth_m,
                }
            })
            .collect(),
    });

    let almanac_cryo = cryosphere.map(|cr| AlmanacCryosphere {
        land_ice_volume_km3: cr.total_land_ice_volume_km3,
        max_ice_thickness_m: cr.max_ice_thickness_m,
        glaciated_land_pct: cr.glaciated_land_fraction * 100.0,
        perennial_sea_ice_pct: cr.perennial_sea_ice_fraction * 100.0,
        eustatic_sea_level_drawdown_m: cr.sea_level_drawdown_m,
    });

    let biomes = biome_map
        .map(|bm| {
            bm.coverage_summary
                .iter()
                .map(|&(id, ref name, _, pct)| AlmanacBiomeEntry {
                    biome_id: id,
                    name: name.clone(),
                    area_pct: pct,
                })
                .collect()
        })
        .unwrap_or_default();

    let mut station_rows = Vec::with_capacity(stations.len());
    for st in stations {
        let (lat_deg, lon_deg) = st.lat_lon_deg();
        let cell = mesh.locate_cell(st.pos_unit);
        let solar = compute_annual_solar_profile(st.pos_unit, params, orbit, 36, 24);
        let min_dl = solar
            .days
            .iter()
            .map(|d| d.daylight_hours)
            .fold(f64::INFINITY, f64::min);
        let max_dl = solar
            .days
            .iter()
            .map(|d| d.daylight_hours)
            .fold(0.0_f64, f64::max);
        let ring_samples = solar
            .days
            .iter()
            .filter(|d| d.ring_shadow_loss_frac > 0.05)
            .count();
        let ring_days = ((ring_samples as f64 / solar.days.len().max(1) as f64)
            * params.year_length_earth_days.max(1.0))
        .round() as usize;

        let biome_name = biome_map
            .and_then(|bm| bm.biome_id.get(cell).copied())
            .map(|bid| biome_color_and_name(bid, &forcing_cfg.custom_biomes).1)
            .unwrap_or_else(|| {
                if terrain.land_mask[cell] {
                    "Land".to_owned()
                } else {
                    "Ocean".to_owned()
                }
            });

        let cg = climate.map(|c| StationClimograph::extract(st.pos_unit, params, c));
        let (koppen, mt, mint, maxt, pr, pw) = if let Some(c) = cg {
            let peak_w = c.bins.iter().map(|m| m.wind_speed_ms).fold(0.0_f32, f32::max);
            (
                c.koppen_code.to_owned(),
                Some(c.mean_temp_c),
                Some(c.min_temp_c),
                Some(c.max_temp_c),
                Some(c.annual_precip_mm),
                Some(peak_w),
            )
        } else {
            ("N/A".to_owned(), None, None, None, None, None)
        };

        station_rows.push(AlmanacStation {
            id: st.id,
            name: st.name.clone(),
            lat_deg,
            lon_deg,
            elevation_m: terrain.elevation_m[cell],
            is_land: terrain.land_mask[cell],
            biome: biome_name,
            koppen_code: koppen,
            mean_temp_c: mt,
            min_month_temp_c: mint,
            max_month_temp_c: maxt,
            annual_precip_mm: pr,
            peak_wind_ms: pw,
            min_daylight_hours: if min_dl.is_finite() { min_dl } else { 0.0 },
            max_daylight_hours: max_dl,
            ring_shadow_days: ring_days,
        });
    }

    let doc = AlmanacDocument {
        generator: format!("Astride-Terranova {}", env!("CARGO_PKG_VERSION")),
        planet: AlmanacPlanet {
            name: params.name.clone(),
            diameter_km: params.diameter_km,
            radius_km: params.radius_km(),
            surface_area_km2: 4.0 * std::f64::consts::PI * params.radius_km().powi(2),
            gravity_ms2: params.effective_gravity_ms2(),
            mass_earth: params.mass_earth(),
            surface_pressure_bar: params.effective_pressure_bar(),
            day_length_hours: params.day_length_hours,
            year_length_earth_days: params.year_length_earth_days,
            axial_tilt_deg: params.axial_tilt_deg,
            eccentricity: params.orbital_eccentricity,
            retrograde: params.retrograde,
            tidally_locked: params.tidally_locked,
            liquid_name: params.liquid_cycle.properties.name.clone(),
            has_rings,
            ring_inner_alt_km: r_in,
            ring_outer_alt_km: r_out,
            ring_inclination_deg: r_inc,
            primary_star_solar_constant_w_m2: primary_flux,
        },
        terrain: AlmanacTerrain {
            mesh_level: mesh.level,
            cell_count: mesh.cell_count(),
            land_fraction_pct: land_frac,
            ocean_fraction_pct: 100.0 - land_frac,
            highest_elevation_m: hi_el,
            lowest_elevation_m: lo_el,
            sea_level_m: params.sea_level_m,
            landmass_count: terrain.landmasses.len(),
        },
        tectonics: almanac_tec,
        climate: almanac_clim,
        hydrology: almanac_hydro,
        cryosphere: almanac_cryo,
        biomes,
        forced_sources: AlmanacForcings {
            vertical_zones: forcing_cfg.vertical_zones.iter().filter(|z| z.enabled).count(),
            jet_streams: forcing_cfg.jet_streams.iter().filter(|j| j.enabled).count(),
            swirl_vortices: forcing_cfg.swirl_vortices.iter().filter(|s| s.enabled).count(),
            temperature_sources: forcing_cfg.temp_sources.iter().filter(|t| t.enabled).count(),
            custom_biomes: forcing_cfg.custom_biomes.len(),
        },
        stations: station_rows,
    };

    let json_txt = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("Failed to serialize Planetary Almanac JSON: {e}"))?;
    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create Almanac '{}': {e}", path.display()))?;
    file.write_all(json_txt.as_bytes())
        .map_err(|e| format!("Failed to write Almanac '{}': {e}", path.display()))?;
    Ok(())
}

/// Exports all pinned Weather Stations (coordinates, elevation, biome, Köppen code, annual & 12-month
/// climate stats, daylight min/max hours) as a UTF-8 **CSV** spreadsheet.
#[allow(clippy::too_many_arguments)]
pub fn export_weather_stations_csv(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    terrain: &PlanetTerrain,
    climate: Option<&AnnualClimate>,
    biome_map: Option<&BiomeMap>,
    forcing_cfg: &ClimateForcingConfig,
    stations: &[WeatherStation],
) -> Result<(), String> {
    let mut csv = String::with_capacity(4096);
    csv.push_str(
        "id,name,lat_deg,lon_deg,elevation_m,is_land,biome,koppen,mean_temp_c,min_month_c,max_month_c,annual_precip_mm,peak_wind_ms,min_daylight_h,max_daylight_h",
    );
    for m in 1..=12 {
        csv.push_str(&format!(",m{m:02}_temp_c,m{m:02}_precip_mm"));
    }
    csv.push('\n');

    let esc = |s: &str| -> String {
        if s.contains(',') || s.contains('"') || s.contains('\n') {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_owned()
        }
    };

    for st in stations {
        let (lat_deg, lon_deg) = st.lat_lon_deg();
        let cell = mesh.locate_cell(st.pos_unit);
        let solar = compute_annual_solar_profile(st.pos_unit, params, orbit, 24, 24);
        let min_dl = solar
            .days
            .iter()
            .map(|d| d.daylight_hours)
            .fold(f64::INFINITY, f64::min);
        let max_dl = solar
            .days
            .iter()
            .map(|d| d.daylight_hours)
            .fold(0.0_f64, f64::max);
        let biome_name = biome_map
            .and_then(|bm| bm.biome_id.get(cell).copied())
            .map(|bid| biome_color_and_name(bid, &forcing_cfg.custom_biomes).1)
            .unwrap_or_else(|| if terrain.land_mask[cell] { "Land".to_owned() } else { "Ocean".to_owned() });

        if let Some(clim) = climate {
            let cg = StationClimograph::extract(st.pos_unit, params, clim);
            let peak_w = cg.bins.iter().map(|m| m.wind_speed_ms).fold(0.0_f32, f32::max);
            csv.push_str(&format!(
                "{},{},{:.3},{:.3},{:.1},{},{},{},{:.2},{:.2},{:.2},{:.1},{:.2},{:.2},{:.2}",
                st.id,
                esc(&st.name),
                lat_deg,
                lon_deg,
                terrain.elevation_m[cell],
                terrain.land_mask[cell],
                esc(&biome_name),
                esc(cg.koppen_code),
                cg.mean_temp_c,
                cg.min_temp_c,
                cg.max_temp_c,
                cg.annual_precip_mm,
                peak_w,
                if min_dl.is_finite() { min_dl } else { 0.0 },
                max_dl,
            ));
            let yr_days = params.year_length_earth_days.max(1.0) as f32;
            let month_days = yr_days / 12.0;
            for m_idx in 0..12 {
                // Integrate 2 evenly spaced samples per 1/12-year month so sum(m01..m12) matches annual_precip_mm!
                let mut t_sum = 0.0_f32;
                let mut p_day_sum = 0.0_f32;
                for sub in 0..2 {
                    let yf = ((m_idx as f64) + (sub as f64 + 0.5) * 0.5) / 12.0;
                    let s = clim.sample_unit(st.pos_unit, yf);
                    t_sum += s.air_temp_c;
                    p_day_sum += s.precip_mm_day;
                }
                csv.push_str(&format!(",{:.2},{:.1}", t_sum * 0.5, (p_day_sum * 0.5) * month_days));
            }
            csv.push('\n');
        } else {
            csv.push_str(&format!(
                "{},{},{:.3},{:.3},{:.1},{},{},N/A,,,,,,{:.2},{:.2}",
                st.id,
                esc(&st.name),
                lat_deg,
                lon_deg,
                terrain.elevation_m[cell],
                terrain.land_mask[cell],
                esc(&biome_name),
                if min_dl.is_finite() { min_dl } else { 0.0 },
                max_dl,
            ));
            for _ in 0..24 {
                csv.push(',');
            }
            csv.push('\n');
        }
    }

    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create Stations CSV '{}': {e}", path.display()))?;
    file.write_all(csv.as_bytes())
        .map_err(|e| format!("Failed to write Stations CSV '{}': {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use terranova_tectonics::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn almanac_json_and_stations_csv_export_cleanly() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());
        let stations = WeatherStation::earth_reference_stations();
        let forcing = ClimateForcingConfig::default();

        let tmp = std::env::temp_dir();
        let json_p = tmp.join("terranova_test_almanac.json");
        let csv_p = tmp.join("terranova_test_stations.csv");

        export_planetary_almanac_json(
            &json_p, &mesh, &params, &orbit, &terrain, None, None, None, None, None, &forcing, &stations,
        )
        .unwrap();
        export_weather_stations_csv(
            &csv_p, &mesh, &params, &orbit, &terrain, None, None, &forcing, &stations,
        )
        .unwrap();

        let j_txt = std::fs::read_to_string(&json_p).unwrap();
        let v: serde_json::Value = serde_json::from_str(&j_txt).unwrap();
        assert_eq!(v["stations"].as_array().unwrap().len(), stations.len());

        let c_txt = std::fs::read_to_string(&csv_p).unwrap();
        assert!(c_txt.starts_with("id,name,lat_deg,lon_deg"));
        assert_eq!(c_txt.lines().count(), stations.len() + 1);

        let _ = std::fs::remove_file(json_p);
        let _ = std::fs::remove_file(csv_p);
    }
}
