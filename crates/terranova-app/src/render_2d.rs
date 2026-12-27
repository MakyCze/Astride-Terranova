//! 2D Map rendering (Equirectangular 2:1 & Equal-Area Mollweide), zoom-adaptive crisp
//! L7–L10 detail tile rasterizer, Height Map Legend HUD, overlays, hillshade, contours,
//! live day/night & ring-shadow preview, and exact cursor picking.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, RichText, Stroke, TextureHandle, Vec2};
use glam::DVec3;
use rayon::prelude::*;
use terranova_climate::{
    AnnualClimate, BiomeKind, BiomeMap, BiomePalette, ClimateKeyframe, CryoClass, CryosphereState,
    CustomBiomeDef, FoodState, GeologyState, HydrologyState, InstantWeatherSample,
    InverseClimateReport, LakeKind, LifestyleKind, OceanForcingCoupling, ResourceViewMode,
    RockClass, StapleKind, TempSourceLayer, VerticalForcingDir, WindForcingLayer, WindForcingMode,
    biome_color_and_name_with_palette, evaluate_temp_source_c,
    resolve_biome_override_with_palette,
};
use terranova_core::{
    ShorelineModifier, TerrainRegionKind, compute_day_solar_summary, evaluate_instant_solar,
    lat_lon_from_unit, unit_from_lat_lon, unit_from_uv, uv_from_unit,
};
use terranova_format::{
    AwxLiveSampleFast, AwxStormKind, AwxWeatherRuntime, air_temp_rgb, blend_cryosphere_rgb,
    cryosphere_overlay_rgb, hypsometric_rgb, precip_rgb, pressure_rgb, shade_sunset_pixel, sst_rgb,
    vertical_w_rgb, wind_speed_rgb,
};
use terranova_tectonics::{BoundaryKind, TectonicState, brush_preview_outline_units};

use crate::state::{
    CLOUD_TEX_H, CLOUD_TEX_W, LiveAwxMapMode, MapOverlay, PREVIEW_TEX_H, PREVIEW_TEX_W,
    Projection2D, WorldState,
};

const DETAIL_TILE_W: usize = 960;
const DETAIL_TILE_H: usize = 540;

#[derive(Clone, Copy)]
struct M5RenderCtx<'a> {
    hydrology: Option<&'a HydrologyState>,
    cryosphere: Option<&'a CryosphereState>,
    biome_map: Option<&'a BiomeMap>,
    inverse_report: Option<&'a InverseClimateReport>,
    geology: Option<&'a GeologyState>,
    resource_view_mode: ResourceViewMode,
    food: Option<&'a FoodState>,
    custom_biomes: &'a [CustomBiomeDef],
    biome_override: &'a [u16],
    biome_palette: BiomePalette,
    show_rivers_and_lakes: bool,
    show_painted_biome_targets: bool,
    muted_keys: Option<&'a std::collections::HashSet<u32>>,
}

impl<'a> M5RenderCtx<'a> {
    #[inline]
    fn is_muted(&self, key: u32) -> bool {
        self.muted_keys.is_some_and(|set| set.contains(&key))
    }
}

const MUTED_LEGEND_MAP_RGB: [u8; 3] = [66, 70, 78];

/// Rebuilds the cached `1024x512` Equirectangular RGBA map (and Mollweide RGBA if selected).
pub fn rebuild_preview_textures(state: &mut WorldState) {
    // Keep cached 60 FPS Lagrangian merging cyclones & storms synchronized whenever Live Weather is active!
    if state.overlay == MapOverlay::LiveWeatherAwx {
        state.refresh_live_storm_snapshot();
    }
    let w = PREVIEW_TEX_W;
    let h = PREVIEW_TEX_H;
    let lut = &state.equirect_lut;
    let terrain = &state.terrain;
    let params = &state.planet;
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let has_liquid = params.has_surface_liquid();
    let min_bath = params.min_bathymetry_m as f32;
    let min_dry = if has_liquid {
        params.min_dry_land_m as f32
    } else {
        min_bath
    };
    let liquid_rgb = params.liquid_cycle.properties.liquid_color;
    let selected_id = state.selected_landmass_id;
    let selected_plate = state.selected_plate_id;
    let tectonics = state.tectonics.as_ref();
    let m5 = M5RenderCtx {
        hydrology: state.hydrology.as_ref(),
        cryosphere: state.cryosphere.as_ref(),
        biome_map: state.biome_map.as_ref(),
        inverse_report: state.inverse_report.as_ref(),
        geology: state.geology.as_ref(),
        resource_view_mode: state.resource_view_mode,
        food: state.food.as_ref(),
        custom_biomes: &state.climate_cfg.custom_biomes,
        biome_override: &terrain.biome_override,
        biome_palette: state.biome_palette,
        show_rivers_and_lakes: state.show_rivers_and_lakes && has_liquid,
        show_painted_biome_targets: state.show_painted_biome_targets,
        muted_keys: state.muted_legend_keys.get(&state.overlay).filter(|s| !s.is_empty()),
    };
    let climate = state.climate.as_ref();
    let climate_lut = state.climate_lut.as_ref();
    let p_base_hpa = (params.effective_pressure_bar() * 1000.0) as f32;
    let climate_pair = climate.map(|c| c.resolve_frame_pair(state.preview_year_frac));

    let elev_grid: Vec<f32> = (0..(w * h))
        .into_par_iter()
        .map(|idx| lut.sample_f32(&terrain.elevation_m, idx))
        .collect();

    let hill_sun = glam::Vec3::new(-0.55, 0.65, 0.52).normalize();
    let relief_scale = (max_el * 0.045).max(260.0);
    let contour_step = (max_el / 12.0).max(250.0);

    let show_hillshade = state.show_hillshade && !terrain.two_tone_mode;
    let show_contours = state.show_contours && !terrain.two_tone_mode;
    let show_day_night = state.show_day_night;
    let show_ring_shadow = state.show_ring_shadow;
    let show_clouds_layer = state.show_animated_clouds;
    let show_snow_and_ice = state.show_snow_and_ice && has_liquid && params.has_atmosphere();
    let cloud_drift_phase = state.cloud_drift_phase;
    let overlay = state.overlay;
    let (year_frac, day_frac) = state.effective_solar_year_day_frac();
    let orbit = &state.orbit;

    // Fast 192x96 parallel daily-solar grid when one of the daily solar overlays is active (~2 ms!)
    let solar_w = 192usize;
    let solar_h = 96usize;
    let daily_solar_grid: Option<Vec<(f32, f32, f32)>> = if matches!(
        overlay,
        MapOverlay::DaylightHours | MapOverlay::DailyInsolation | MapOverlay::RingShadowDaily
    ) {
        let day_len = params.day_length_hours.max(1.0);
        Some(
            (0..(solar_w * solar_h))
                .into_par_iter()
                .map(|idx| {
                    let sx = idx % solar_w;
                    let sy = idx / solar_w;
                    let u_tex = (sx as f64 + 0.5) / solar_w as f64;
                    let v_tex = (sy as f64 + 0.5) / solar_h as f64;
                    let s = compute_day_solar_summary(
                        unit_from_uv(u_tex, v_tex),
                        params,
                        orbit,
                        year_frac,
                        18,
                    );
                    (
                        (s.daylight_hours / day_len).clamp(0.0, 1.0) as f32,
                        s.daily_mean_net_w_m2 as f32,
                        s.ring_shadow_loss_frac as f32,
                    )
                })
                .collect(),
        )
    } else {
        None
    };

    let sample_daily_solar = |u_tex: f64, v_tex: f64| -> (f32, f32, f32) {
        let Some(ref grid) = daily_solar_grid else {
            return (0.5, 300.0, 0.0);
        };
        let fx = u_tex * solar_w as f64 - 0.5;
        let fy = v_tex * solar_h as f64 - 0.5;
        let x0 = (fx.floor() as isize).rem_euclid(solar_w as isize) as usize;
        let x1 = (x0 + 1) % solar_w;
        let y0 = (fy.floor() as isize).clamp(0, solar_h as isize - 1) as usize;
        let y1 = (y0 + 1).min(solar_h - 1);
        let tx = (fx - fx.floor()) as f32;
        let ty = (fy - fy.floor()) as f32;
        let a = grid[y0 * solar_w + x0];
        let b = grid[y0 * solar_w + x1];
        let c = grid[y1 * solar_w + x0];
        let d = grid[y1 * solar_w + x1];
        let lerp3 = |p: (f32, f32, f32), q: (f32, f32, f32), t: f32| {
            (
                p.0 + (q.0 - p.0) * t,
                p.1 + (q.1 - p.1) * t,
                p.2 + (q.2 - p.2) * t,
            )
        };
        lerp3(lerp3(a, b, tx), lerp3(c, d, tx), ty)
    };
    let solar_ref_flux = orbit
        .lights
        .iter()
        .filter(|l| l.enabled)
        .map(|l| l.solar_constant_w_m2())
        .sum::<f64>()
        .max(200.0) as f32
        * 0.45;

    // Fast 256×128 parallel Live Weather (AWX) grid when `MapOverlay::LiveWeatherAwx` is active (~1.5 ms!)
    const LIVE_W: usize = 256;
    const LIVE_H: usize = 128;
    let live_awx_mode = state.live_awx_mode;
    let live_awx_grid: Option<Vec<AwxLiveSampleFast>> = if overlay == MapOverlay::LiveWeatherAwx {
        let rt_opt = state.live_awx_runtime.as_ref();
        let clim_opt = climate;
        if rt_opt.is_some() || clim_opt.is_some() {
            let day_h = rt_opt
                .map(|r| r.manifest.day_length_hours)
                .unwrap_or(params.day_length_hours)
                .max(1.0);
            let sim_day = if state.live_awx_playing || rt_opt.is_some() {
                state.live_awx_sim_day
            } else if let Some(c) = clim_opt {
                c.day_at_phase(state.preview_year_frac)
            } else {
                state.live_awx_sim_day
            };
            let utc_hr = state.preview_day_frac * day_h;
            let seed = state.live_weather_seed;
            let markov = &state.awx_export_opts.markov_params;
            let storm_snap = &state.live_storm_snapshot;
            Some(
                (0..(LIVE_W * LIVE_H))
                    .into_par_iter()
                    .map(|gi| {
                        let gx = gi % LIVE_W;
                        let gy = gi / LIVE_W;
                        let lon_deg = (((gx as f64 + 0.5) / LIVE_W as f64) - 0.5) * 360.0;
                        let lat_deg = (0.5 - (gy as f64 + 0.5) / LIVE_H as f64) * 180.0;
                        if let Some(rt) = rt_opt {
                            rt.sample_live_fast_with_storms(
                                Some(storm_snap),
                                lat_deg,
                                lon_deg,
                                sim_day,
                                utc_hr,
                                seed,
                            )
                        } else {
                            AwxWeatherRuntime::sample_live_fast_from_annual_with_orbit(
                                params,
                                Some(orbit),
                                clim_opt.unwrap(),
                                markov,
                                Some(storm_snap),
                                lat_deg,
                                lon_deg,
                                sim_day,
                                utc_hr,
                                seed,
                            )
                        }
                    })
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };

    let sample_live_grid = |u_tex: f64, v_tex: f64| -> Option<AwxLiveSampleFast> {
        let grid = live_awx_grid.as_ref()?;
        let fx = u_tex * LIVE_W as f64 - 0.5;
        let fy = v_tex * LIVE_H as f64 - 0.5;
        let x0 = (fx.floor() as isize).rem_euclid(LIVE_W as isize) as usize;
        let x1 = (x0 + 1) % LIVE_W;
        let y0 = (fy.floor() as isize).clamp(0, LIVE_H as isize - 1) as usize;
        let y1 = (y0 + 1).min(LIVE_H - 1);
        let tx = (fx - fx.floor()) as f32;
        let ty = (fy - fy.floor()).clamp(0.0, 1.0) as f32;
        let a = grid[y0 * LIVE_W + x0];
        let b = grid[y0 * LIVE_W + x1];
        let c = grid[y1 * LIVE_W + x0];
        let d = grid[y1 * LIVE_W + x1];
        let bilerp = |fa: f32, fb: f32, fc: f32, fd: f32| -> f32 {
            let top = fa + (fb - fa) * tx;
            let bot = fc + (fd - fc) * tx;
            top + (bot - top) * ty
        };
        Some(AwxLiveSampleFast {
            temp_c: bilerp(a.temp_c, b.temp_c, c.temp_c, d.temp_c),
            pressure_hpa: bilerp(a.pressure_hpa, b.pressure_hpa, c.pressure_hpa, d.pressure_hpa),
            wind_u: bilerp(a.wind_u, b.wind_u, c.wind_u, d.wind_u),
            wind_v: bilerp(a.wind_v, b.wind_v, c.wind_v, d.wind_v),
            wind_speed_ms: bilerp(a.wind_speed_ms, b.wind_speed_ms, c.wind_speed_ms, d.wind_speed_ms),
            wind_gust_ms: bilerp(a.wind_gust_ms, b.wind_gust_ms, c.wind_gust_ms, d.wind_gust_ms),
            cloud: bilerp(a.cloud, b.cloud, c.cloud, d.cloud),
            precip_mm_hr: bilerp(a.precip_mm_hr, b.precip_mm_hr, c.precip_mm_hr, d.precip_mm_hr),
            snow_frac: bilerp(a.snow_frac, b.snow_frac, c.snow_frac, d.snow_frac),
            humidity: bilerp(a.humidity, b.humidity, c.humidity, d.humidity),
            is_land: a.is_land,
            sea_ice_m: bilerp(a.sea_ice_m, b.sea_ice_m, c.sea_ice_m, d.sea_ice_m),
            snow_depth_m: bilerp(a.snow_depth_m, b.snow_depth_m, c.snow_depth_m, d.snow_depth_m),
        })
    };

    let rgba: Vec<u8> = (0..h)
        .into_par_iter()
        .flat_map(|y| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            let v_tex = (y as f64 + 0.5) / h as f64;
            let mut row = Vec::with_capacity(w * 4);

            for x in 0..w {
                let idx = y * w + x;
                let cell = lut.entries[idx].nearest as usize;
                let e = elev_grid[idx];
                let is_land = terrain.land_mask[cell] || !has_liquid;
                let u_tex = (x as f64 + 0.5) / w as f64;
                let is_solar_overlay = matches!(
                    overlay,
                    MapOverlay::SunsetTerminator
                        | MapOverlay::DaylightHours
                        | MapOverlay::DailyInsolation
                        | MapOverlay::RingShadowDaily
                );

                let mut rgb = match overlay {
                    MapOverlay::SunsetTerminator => {
                        let base = hypsometric_rgb(
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                        );
                        shade_sunset_pixel(
                            unit_from_uv(u_tex, v_tex),
                            base,
                            params,
                            orbit,
                            year_frac,
                            day_frac,
                            false,
                        )
                    }
                    MapOverlay::DaylightHours => {
                        let (dl_frac, _, _) = sample_daily_solar(u_tex, v_tex);
                        daylight_heatmap_rgb(dl_frac)
                    }
                    MapOverlay::DailyInsolation => {
                        let (_, net_w, _) = sample_daily_solar(u_tex, v_tex);
                        insolation_heatmap_rgb((net_w / solar_ref_flux).clamp(0.0, 1.0))
                    }
                    MapOverlay::RingShadowDaily => {
                        let (_, _, loss) = sample_daily_solar(u_tex, v_tex);
                        ring_loss_heatmap_rgb(loss, is_land)
                    }
                    MapOverlay::LiveWeatherAwx => {
                        let base = hypsometric_rgb(
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                        );
                        if let Some(ls) = sample_live_grid(u_tex, v_tex) {
                            shade_live_awx_pixel(base, is_land, ls, live_awx_mode, show_snow_and_ice)
                        } else {
                            base
                        }
                    }
                    ov if ov.is_weather_overlay() => {
                        let base = hypsometric_rgb(
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                        );
                        if let (Some(clim), Some((kf0, kf1, ft))) =
                            (climate, climate_pair.as_ref())
                        {
                            let u_dir = unit_from_uv(u_tex, v_tex);
                            let mut s = if let Some(clut) = climate_lut {
                                sample_climate_lut_pair(kf0, kf1, *ft, clut, idx)
                            } else {
                                clim.sample_pair_unit(kf0, kf1, *ft, u_dir)
                            };
                            if has_liquid
                                && params.has_atmosphere()
                                && matches!(
                                    ov,
                                    MapOverlay::WeatherComposite | MapOverlay::CloudCover
                                )
                                && (ov == MapOverlay::CloudCover || show_clouds_layer)
                            {
                                s = sample_warped_advected_clouds(clim, kf0, kf1, *ft, u_dir, s);
                            }
                            shade_weather_overlay(
                                ov,
                                base,
                                is_land,
                                u_dir,
                                s,
                                p_base_hpa,
                                cloud_drift_phase,
                                show_clouds_layer && has_liquid && params.has_atmosphere(),
                                show_snow_and_ice,
                            )
                        } else {
                            base
                        }
                    }
                    _ => {
                        let base_px = shade_base_pixel(
                            overlay,
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                            terrain.landmass_id[cell],
                            terrain.plate_id[cell],
                            terrain.shoreline_mod[cell],
                            terrain
                                .relief_mask
                                .get(cell)
                                .copied()
                                .unwrap_or(TerrainRegionKind::Auto),
                            lut.sample_f32(&terrain.bathymetry_hint, idx),
                            cell,
                            tectonics,
                            selected_plate,
                            m5,
                        );
                        if overlay == MapOverlay::Elevation && show_snow_and_ice {
                            if let (Some(clim), Some((kf0, kf1, ft))) =
                                (climate, climate_pair.as_ref())
                            {
                                let s = if let Some(clut) = climate_lut {
                                    sample_climate_lut_pair(kf0, kf1, *ft, clut, idx)
                                } else {
                                    clim.sample_pair_unit(kf0, kf1, *ft, unit_from_uv(u_tex, v_tex))
                                };
                                blend_cryosphere_rgb(base_px, is_land, s)
                            } else {
                                base_px
                            }
                        } else {
                            base_px
                        }
                    }
                };

                if let Some(sel) = selected_id {
                    if terrain.landmass_id[cell] == sel {
                        rgb = [
                            ((rgb[0] as f32 * 0.62 + 255.0 * 0.38).min(255.0)) as u8,
                            ((rgb[1] as f32 * 0.62 + 225.0 * 0.38).min(255.0)) as u8,
                            ((rgb[2] as f32 * 0.62 + 80.0 * 0.38).min(255.0)) as u8,
                        ];
                    }
                }

                let xm = (x + w - 1) % w;
                let xp = (x + 1) % w;

                if show_hillshade
                    && is_land
                    && overlay != MapOverlay::TwoToneMask
                    && !matches!(overlay, MapOverlay::WeatherComposite | MapOverlay::CloudCover)
                {
                    let gx = (elev_grid[y * w + xp] - elev_grid[y * w + xm]) / relief_scale;
                    let gy = (elev_grid[yp * w + x] - elev_grid[ym * w + x]) / relief_scale;
                    let n = glam::Vec3::new(-gx, gy, 1.0).normalize();
                    let shade = (0.48 + 0.62 * n.dot(hill_sun).max(0.0)).clamp(0.38, 1.16);
                    rgb = [
                        (rgb[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (rgb[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (rgb[2] as f32 * shade).clamp(0.0, 255.0) as u8,
                    ];
                }

                let cell_l = lut.entries[y * w + xm].nearest as usize;
                let cell_u = lut.entries[ym * w + x].nearest as usize;
                let crossed_coast = has_liquid
                    && (is_land != terrain.land_mask[cell_l]
                        || is_land != terrain.land_mask[cell_u]);
                if crossed_coast {
                    rgb = [
                        (rgb[0] as f32 * 0.55) as u8,
                        (rgb[1] as f32 * 0.55) as u8,
                        (rgb[2] as f32 * 0.55) as u8,
                    ];
                } else if overlay == MapOverlay::RainfallBasins {
                    if let Some(hy) = m5.hydrology {
                        if cell < hy.basin_id.len()
                            && cell_l < hy.basin_id.len()
                            && cell_u < hy.basin_id.len()
                            && hy.basin_id[cell] != 0
                            && (hy.basin_id[cell] != hy.basin_id[cell_l]
                                || hy.basin_id[cell] != hy.basin_id[cell_u])
                        {
                            rgb = [
                                (rgb[0] as f32 * 0.58) as u8,
                                (rgb[1] as f32 * 0.58) as u8,
                                (rgb[2] as f32 * 0.58) as u8,
                            ];
                        }
                    }
                } else if overlay == MapOverlay::Biomes && m5.show_painted_biome_targets {
                    let ov0 = m5.biome_override.get(cell).copied().unwrap_or(0);
                    let ovl = m5.biome_override.get(cell_l).copied().unwrap_or(0);
                    let ovu = m5.biome_override.get(cell_u).copied().unwrap_or(0);
                    if (ov0 != 0 || ovl != 0 || ovu != 0) && (ov0 != ovl || ov0 != ovu) {
                        rgb = [255, 232, 118];
                    }
                } else if show_contours && is_land {
                    let e_l = elev_grid[y * w + xm];
                    let e_u = elev_grid[ym * w + x];
                    let b0 = ((e - sea) / contour_step).floor();
                    let bl = ((e_l - sea) / contour_step).floor();
                    let bu = ((e_u - sea) / contour_step).floor();
                    if b0 != bl || b0 != bu {
                        rgb = [
                            (rgb[0] as f32 * 0.78) as u8,
                            (rgb[1] as f32 * 0.78) as u8,
                            (rgb[2] as f32 * 0.78) as u8,
                        ];
                    }
                }

                if !is_solar_overlay && (show_day_night || show_ring_shadow) {
                    let unit = unit_from_uv(u_tex, v_tex);
                    let s = evaluate_instant_solar(unit, params, orbit, year_frac, day_frac);
                    let mut light = 1.0_f64;
                    if show_day_night {
                        let day_fac = ((s.primary_elevation_deg + 6.0) / 12.0).clamp(0.0, 1.0);
                        light *= 0.24 + 0.76 * day_fac;
                    }
                    if show_ring_shadow && s.primary_elevation_deg > -3.0 {
                        let occ = (s.ring_transmittance * s.companion_transmittance).clamp(0.0, 1.0);
                        light *= 0.28 + 0.72 * occ;
                    }
                    rgb = [
                        (rgb[0] as f64 * light).clamp(0.0, 255.0) as u8,
                        (rgb[1] as f64 * light).clamp(0.0, 255.0) as u8,
                        (rgb[2] as f64 * light).clamp(0.0, 255.0) as u8,
                    ];
                }

                row.push(rgb[0]);
                row.push(rgb[1]);
                row.push(rgb[2]);
                row.push(255);
            }
            row
        })
        .collect();

    state.equirect_rgba = rgba;
    state.shared_equirect_rgba = Arc::new(state.equirect_rgba.clone());

    // Build compact 512x256 RGBA8 cloud/rain/wind-drift texture for live 60 FPS 3D GPU cloud animation
    // Uses domain-warped dual-advected cloud sampling so 3D globe clouds also have zero hexagons or popping!
    if let (Some(clim), Some((kf0, kf1, ft)), Some(clut)) =
        (climate, climate_pair.as_ref(), state.climate_lut.as_ref())
    {
        let cw = CLOUD_TEX_W;
        let ch = CLOUD_TEX_H;
        let cbuf: Vec<u8> = (0..ch)
            .into_par_iter()
            .flat_map(|cy| {
                let sy = (cy * PREVIEW_TEX_H) / ch;
                let vt = (cy as f64 + 0.5) / ch as f64;
                let mut row = Vec::with_capacity(cw * 4);
                for cx in 0..cw {
                    let sx = (cx * PREVIEW_TEX_W) / cw;
                    let ut = (cx as f64 + 0.5) / cw as f64;
                    let u_dir = unit_from_uv(ut, vt);
                    let base_s = sample_climate_lut_pair(kf0, kf1, *ft, clut, sy * PREVIEW_TEX_W + sx);
                    let s = if has_liquid && params.has_atmosphere() {
                        sample_warped_advected_clouds(clim, kf0, kf1, *ft, u_dir, base_s)
                    } else {
                        base_s
                    };
                    row.push((s.total_cloud().clamp(0.0, 1.0) * 255.0).round() as u8);
                    row.push(((s.precip_mm_day / 14.0).clamp(0.0, 1.0) * 255.0).round() as u8);
                    row.push((s.snow_frac.clamp(0.0, 1.0) * 255.0).round() as u8);
                    let wu = ((s.wind_lower[0] / 25.0).clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0;
                    row.push(wu.round() as u8);
                }
                row
            })
            .collect();
        state.shared_weather_cloud_rgba = Arc::new(cbuf);
        state.weather_cloud_rev = crate::state::next_global_tex_rev();
    }

    if state.projection_2d == Projection2D::Mollweide {
        let eq = &state.equirect_rgba;
        let moll: Vec<u8> = (0..h)
            .into_par_iter()
            .flat_map(|y| {
                let ny = 1.0 - 2.0 * ((y as f64 + 0.5) / h as f64);
                let mut row = Vec::with_capacity(w * 4);
                for x in 0..w {
                    let nx = 2.0 * ((x as f64 + 0.5) / w as f64) - 1.0;
                    if let Some((lat, lon)) = mollweide_inverse(nx, ny) {
                        let u = (lon / TAU + 0.5).rem_euclid(1.0);
                        let v = (0.5 - lat / PI).clamp(0.0, 1.0);
                        let sx = ((u * w as f64) as usize).min(w - 1);
                        let sy = ((v * h as f64) as usize).min(h - 1);
                        let off = (sy * w + sx) * 4;
                        row.extend_from_slice(&eq[off..off + 4]);
                    } else {
                        row.extend_from_slice(&[11, 15, 24, 255]);
                    }
                }
                row
            })
            .collect();
        state.mollweide_rgba = moll;
    }

    state.texture_dirty = false;
    state.texture_revision = crate::state::next_global_tex_rev();
    state.detail_tile_rev = u64::MAX;
}

/// Rasterizes the currently visible sub-window `[u0, v0, u1, v1]` directly from the geodesic mesh
/// when zoomed into high-detail meshes (`L7`, `L8`, `L9`, `L10`), revealing crisp true cell detail!
pub fn rebuild_zoom_detail_tile(state: &mut WorldState, uv_bounds: [f64; 4]) -> (usize, usize) {
    let w = DETAIL_TILE_W;
    let h = DETAIL_TILE_H;
    let [u0, v0, u1, v1] = uv_bounds;
    let du = (u1 - u0).max(1e-5);
    let dv = (v1 - v0).max(1e-5);

    let mesh = &state.mesh;
    let terrain = &state.terrain;
    let params = &state.planet;
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let has_liquid = params.has_surface_liquid();
    let min_bath = params.min_bathymetry_m as f32;
    let min_dry = if has_liquid {
        params.min_dry_land_m as f32
    } else {
        min_bath
    };
    let liquid_rgb = params.liquid_cycle.properties.liquid_color;
    let selected_id = state.selected_landmass_id;
    let selected_plate = state.selected_plate_id;
    let tectonics = state.tectonics.as_ref();
    let m5 = M5RenderCtx {
        hydrology: state.hydrology.as_ref(),
        cryosphere: state.cryosphere.as_ref(),
        biome_map: state.biome_map.as_ref(),
        inverse_report: state.inverse_report.as_ref(),
        geology: state.geology.as_ref(),
        resource_view_mode: state.resource_view_mode,
        food: state.food.as_ref(),
        custom_biomes: &state.climate_cfg.custom_biomes,
        biome_override: &terrain.biome_override,
        biome_palette: state.biome_palette,
        show_rivers_and_lakes: state.show_rivers_and_lakes && has_liquid,
        show_painted_biome_targets: state.show_painted_biome_targets,
        muted_keys: state.muted_legend_keys.get(&state.overlay).filter(|s| !s.is_empty()),
    };

    let samples: Vec<(f32, usize, f32)> = (0..(w * h))
        .into_par_iter()
        .map(|idx| {
            let x = idx % w;
            let y = idx / w;
            let u = u0 + ((x as f64 + 0.5) / w as f64) * du;
            let v = v0 + ((y as f64 + 0.5) / h as f64) * dv;
            let dir = unit_from_uv(u, v);
            let ([i0, i1, i2], [w0, w1, w2]) = mesh.locate_barycentric(dir);
            let nearest = if w0 >= w1 && w0 >= w2 {
                i0
            } else if w1 >= w2 {
                i1
            } else {
                i2
            };
            let el = (terrain.elevation_m[i0] as f64 * w0
                + terrain.elevation_m[i1] as f64 * w1
                + terrain.elevation_m[i2] as f64 * w2) as f32;
            let bath = (terrain.bathymetry_hint[i0] as f64 * w0
                + terrain.bathymetry_hint[i1] as f64 * w1
                + terrain.bathymetry_hint[i2] as f64 * w2) as f32;
            (el, nearest, bath)
        })
        .collect();

    let hill_sun = glam::Vec3::new(-0.55, 0.65, 0.52).normalize();
    let zoom_scale = (1.0 / du as f32).clamp(1.0, 24.0);
    let relief_scale = ((max_el * 0.045) / zoom_scale.sqrt()).max(110.0);
    let contour_step = (max_el / 14.0).max(200.0);
    let climate = state.climate.as_ref();
    let climate_pair = climate.map(|c| c.resolve_frame_pair(state.preview_year_frac));
    let p_base_hpa = (params.effective_pressure_bar() * 1000.0) as f32;

    let show_hillshade = state.show_hillshade && !terrain.two_tone_mode;
    let show_contours = state.show_contours && !terrain.two_tone_mode;
    let show_day_night = state.show_day_night;
    let show_ring_shadow = state.show_ring_shadow;
    let show_clouds_layer = state.show_animated_clouds;
    let show_snow_and_ice = state.show_snow_and_ice && has_liquid && params.has_atmosphere();
    let cloud_drift_phase = state.cloud_drift_phase;
    let overlay = state.overlay;
    let (year_frac, day_frac) = state.effective_solar_year_day_frac();
    let orbit = &state.orbit;

    // Fast 192x96 parallel daily-solar grid when one of the daily solar overlays is active (~2 ms!)
    let solar_w = 192usize;
    let solar_h = 96usize;
    let daily_solar_grid: Option<Vec<(f32, f32, f32)>> = if matches!(
        overlay,
        MapOverlay::DaylightHours | MapOverlay::DailyInsolation | MapOverlay::RingShadowDaily
    ) {
        let day_len = params.day_length_hours.max(1.0);
        Some(
            (0..(solar_w * solar_h))
                .into_par_iter()
                .map(|idx| {
                    let sx = idx % solar_w;
                    let sy = idx / solar_w;
                    let u_tex = (sx as f64 + 0.5) / solar_w as f64;
                    let v_tex = (sy as f64 + 0.5) / solar_h as f64;
                    let s = compute_day_solar_summary(
                        unit_from_uv(u_tex, v_tex),
                        params,
                        orbit,
                        year_frac,
                        18,
                    );
                    (
                        (s.daylight_hours / day_len).clamp(0.0, 1.0) as f32,
                        s.daily_mean_net_w_m2 as f32,
                        s.ring_shadow_loss_frac as f32,
                    )
                })
                .collect(),
        )
    } else {
        None
    };

    let sample_daily_solar = |u_tex: f64, v_tex: f64| -> (f32, f32, f32) {
        let Some(ref grid) = daily_solar_grid else {
            return (0.5, 300.0, 0.0);
        };
        let fx = u_tex * solar_w as f64 - 0.5;
        let fy = v_tex * solar_h as f64 - 0.5;
        let x0 = (fx.floor() as isize).rem_euclid(solar_w as isize) as usize;
        let x1 = (x0 + 1) % solar_w;
        let y0 = (fy.floor() as isize).clamp(0, solar_h as isize - 1) as usize;
        let y1 = (y0 + 1).min(solar_h - 1);
        let tx = (fx - fx.floor()) as f32;
        let ty = (fy - fy.floor()) as f32;
        let a = grid[y0 * solar_w + x0];
        let b = grid[y0 * solar_w + x1];
        let c = grid[y1 * solar_w + x0];
        let d = grid[y1 * solar_w + x1];
        let lerp3 = |p: (f32, f32, f32), q: (f32, f32, f32), t: f32| {
            (
                p.0 + (q.0 - p.0) * t,
                p.1 + (q.1 - p.1) * t,
                p.2 + (q.2 - p.2) * t,
            )
        };
        lerp3(lerp3(a, b, tx), lerp3(c, d, tx), ty)
    };
    let solar_ref_flux = orbit
        .lights
        .iter()
        .filter(|l| l.enabled)
        .map(|l| l.solar_constant_w_m2())
        .sum::<f64>()
        .max(200.0) as f32
        * 0.45;

    let rgba: Vec<u8> = (0..h)
        .into_par_iter()
        .flat_map(|y| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            let v_tex = v0 + ((y as f64 + 0.5) / h as f64) * dv;
            let mut row = Vec::with_capacity(w * 4);

            for x in 0..w {
                let idx = y * w + x;
                let (e, cell, bath_h) = samples[idx];
                let is_land = terrain.land_mask[cell] || !has_liquid;
                let u_tex = u0 + ((x as f64 + 0.5) / w as f64) * du;
                let is_solar_overlay = matches!(
                    overlay,
                    MapOverlay::SunsetTerminator
                        | MapOverlay::DaylightHours
                        | MapOverlay::DailyInsolation
                        | MapOverlay::RingShadowDaily
                );

                let mut rgb = match overlay {
                    MapOverlay::SunsetTerminator => {
                        let base = hypsometric_rgb(
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                        );
                        shade_sunset_pixel(
                            unit_from_uv(u_tex, v_tex),
                            base,
                            params,
                            orbit,
                            year_frac,
                            day_frac,
                            false,
                        )
                    }
                    MapOverlay::DaylightHours => {
                        let (dl_frac, _, _) = sample_daily_solar(u_tex, v_tex);
                        daylight_heatmap_rgb(dl_frac)
                    }
                    MapOverlay::DailyInsolation => {
                        let (_, net_w, _) = sample_daily_solar(u_tex, v_tex);
                        insolation_heatmap_rgb((net_w / solar_ref_flux).clamp(0.0, 1.0))
                    }
                    MapOverlay::RingShadowDaily => {
                        let (_, _, loss) = sample_daily_solar(u_tex, v_tex);
                        ring_loss_heatmap_rgb(loss, is_land)
                    }
                    MapOverlay::LiveWeatherAwx => {
                        let base = hypsometric_rgb(
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                        );
                        let lon_deg = (u_tex - 0.5) * 360.0;
                        let lat_deg = (0.5 - v_tex) * 180.0;
                        let rt_opt = state.live_awx_runtime.as_ref();
                        if rt_opt.is_some() || climate.is_some() {
                            let day_h = rt_opt
                                .map(|r| r.manifest.day_length_hours)
                                .unwrap_or(params.day_length_hours)
                                .max(1.0);
                            let sim_day = if state.live_awx_playing || rt_opt.is_some() {
                                state.live_awx_sim_day
                            } else if let Some(c) = climate {
                                c.day_at_phase(state.preview_year_frac)
                            } else {
                                state.live_awx_sim_day
                            };
                            let utc_hr = state.preview_day_frac * day_h;
                            let storm_snap = &state.live_storm_snapshot;
                            let ls = if let Some(rt) = rt_opt {
                                rt.sample_live_fast_with_storms(
                                    Some(storm_snap),
                                    lat_deg,
                                    lon_deg,
                                    sim_day,
                                    utc_hr,
                                    state.live_weather_seed,
                                )
                            } else {
                                AwxWeatherRuntime::sample_live_fast_from_annual_with_orbit(
                                    params,
                                    Some(&state.orbit),
                                    climate.unwrap(),
                                    &state.awx_export_opts.markov_params,
                                    Some(storm_snap),
                                    lat_deg,
                                    lon_deg,
                                    sim_day,
                                    utc_hr,
                                    state.live_weather_seed,
                                )
                            };
                            shade_live_awx_pixel(base, is_land, ls, state.live_awx_mode, show_snow_and_ice)
                        } else {
                            base
                        }
                    }
                    ov if ov.is_weather_overlay() => {
                        let base = hypsometric_rgb(
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                        );
                        if let (Some(clim), Some((kf0, kf1, ft))) =
                            (climate, climate_pair.as_ref())
                        {
                            let u_dir = unit_from_uv(u_tex, v_tex);
                            let mut s = clim.sample_pair_unit(kf0, kf1, *ft, u_dir);
                            if has_liquid
                                && params.has_atmosphere()
                                && matches!(
                                    ov,
                                    MapOverlay::WeatherComposite | MapOverlay::CloudCover
                                )
                                && (ov == MapOverlay::CloudCover || show_clouds_layer)
                            {
                                s = sample_warped_advected_clouds(clim, kf0, kf1, *ft, u_dir, s);
                            }
                            shade_weather_overlay(
                                ov,
                                base,
                                is_land,
                                u_dir,
                                s,
                                p_base_hpa,
                                cloud_drift_phase,
                                show_clouds_layer && has_liquid && params.has_atmosphere(),
                                show_snow_and_ice,
                            )
                        } else {
                            base
                        }
                    }
                    _ => {
                        let base_px = shade_base_pixel(
                            overlay,
                            e,
                            is_land,
                            sea,
                            min_dry,
                            min_bath,
                            max_el,
                            liquid_rgb,
                            terrain.two_tone_mode,
                            terrain.landmass_id[cell],
                            terrain.plate_id[cell],
                            terrain.shoreline_mod[cell],
                            terrain
                                .relief_mask
                                .get(cell)
                                .copied()
                                .unwrap_or(TerrainRegionKind::Auto),
                            bath_h,
                            cell,
                            tectonics,
                            selected_plate,
                            m5,
                        );
                        if overlay == MapOverlay::Elevation && show_snow_and_ice {
                            if let (Some(clim), Some((kf0, kf1, ft))) =
                                (climate, climate_pair.as_ref())
                            {
                                let s = clim.sample_pair_unit(
                                    kf0,
                                    kf1,
                                    *ft,
                                    unit_from_uv(u_tex, v_tex),
                                );
                                blend_cryosphere_rgb(base_px, is_land, s)
                            } else {
                                base_px
                            }
                        } else {
                            base_px
                        }
                    }
                };

                if let Some(sel) = selected_id {
                    if terrain.landmass_id[cell] == sel {
                        rgb = [
                            ((rgb[0] as f32 * 0.62 + 255.0 * 0.38).min(255.0)) as u8,
                            ((rgb[1] as f32 * 0.62 + 225.0 * 0.38).min(255.0)) as u8,
                            ((rgb[2] as f32 * 0.62 + 80.0 * 0.38).min(255.0)) as u8,
                        ];
                    }
                }

                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);

                if show_hillshade
                    && is_land
                    && overlay != MapOverlay::TwoToneMask
                    && !matches!(overlay, MapOverlay::WeatherComposite | MapOverlay::CloudCover)
                {
                    let gx = (samples[y * w + xp].0 - samples[y * w + xm].0) / relief_scale;
                    let gy = (samples[yp * w + x].0 - samples[ym * w + x].0) / relief_scale;
                    let n = glam::Vec3::new(-gx, gy, 1.0).normalize();
                    let shade = (0.48 + 0.62 * n.dot(hill_sun).max(0.0)).clamp(0.38, 1.16);
                    rgb = [
                        (rgb[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (rgb[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (rgb[2] as f32 * shade).clamp(0.0, 255.0) as u8,
                    ];
                }

                let cell_l = samples[y * w + xm].1;
                let cell_u = samples[ym * w + x].1;
                let crossed_coast = is_land != terrain.land_mask[cell_l]
                    || is_land != terrain.land_mask[cell_u];
                if crossed_coast {
                    rgb = [
                        (rgb[0] as f32 * 0.55) as u8,
                        (rgb[1] as f32 * 0.55) as u8,
                        (rgb[2] as f32 * 0.55) as u8,
                    ];
                } else if overlay == MapOverlay::RainfallBasins {
                    if let Some(hy) = m5.hydrology {
                        if cell < hy.basin_id.len()
                            && cell_l < hy.basin_id.len()
                            && cell_u < hy.basin_id.len()
                            && hy.basin_id[cell] != 0
                            && (hy.basin_id[cell] != hy.basin_id[cell_l]
                                || hy.basin_id[cell] != hy.basin_id[cell_u])
                        {
                            rgb = [
                                (rgb[0] as f32 * 0.58) as u8,
                                (rgb[1] as f32 * 0.58) as u8,
                                (rgb[2] as f32 * 0.58) as u8,
                            ];
                        }
                    }
                } else if overlay == MapOverlay::Biomes && m5.show_painted_biome_targets {
                    let ov0 = m5.biome_override.get(cell).copied().unwrap_or(0);
                    let ovl = m5.biome_override.get(cell_l).copied().unwrap_or(0);
                    let ovu = m5.biome_override.get(cell_u).copied().unwrap_or(0);
                    if (ov0 != 0 || ovl != 0 || ovu != 0) && (ov0 != ovl || ov0 != ovu) {
                        rgb = [255, 232, 118];
                    }
                } else if show_contours && is_land {
                    let b0 = ((e - sea) / contour_step).floor();
                    let bl = ((samples[y * w + xm].0 - sea) / contour_step).floor();
                    let bu = ((samples[ym * w + x].0 - sea) / contour_step).floor();
                    if b0 != bl || b0 != bu {
                        rgb = [
                            (rgb[0] as f32 * 0.78) as u8,
                            (rgb[1] as f32 * 0.78) as u8,
                            (rgb[2] as f32 * 0.78) as u8,
                        ];
                    }
                }

                if !is_solar_overlay && (show_day_night || show_ring_shadow) {
                    let unit = unit_from_uv(u_tex, v_tex);
                    let s = evaluate_instant_solar(unit, params, orbit, year_frac, day_frac);
                    let mut light = 1.0_f64;
                    if show_day_night {
                        let day_fac = ((s.primary_elevation_deg + 6.0) / 12.0).clamp(0.0, 1.0);
                        light *= 0.24 + 0.76 * day_fac;
                    }
                    if show_ring_shadow && s.primary_elevation_deg > -3.0 {
                        let occ = (s.ring_transmittance * s.companion_transmittance).clamp(0.0, 1.0);
                        light *= 0.28 + 0.72 * occ;
                    }
                    rgb = [
                        (rgb[0] as f64 * light).clamp(0.0, 255.0) as u8,
                        (rgb[1] as f64 * light).clamp(0.0, 255.0) as u8,
                        (rgb[2] as f64 * light).clamp(0.0, 255.0) as u8,
                    ];
                }

                row.push(rgb[0]);
                row.push(rgb[1]);
                row.push(rgb[2]);
                row.push(255);
            }
            row
        })
        .collect();

    state.detail_tile_rgba = rgba;
    state.detail_tile_uv = uv_bounds;
    state.detail_tile_rev = state.texture_revision;
    state.detail_tile_active = true;
    (w, h)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shade_base_pixel(
    overlay: MapOverlay,
    e: f32,
    is_land: bool,
    sea: f32,
    min_dry: f32,
    min_bath: f32,
    max_el: f32,
    liquid_rgb: [f32; 3],
    two_tone: bool,
    landmass_id: u32,
    plate_id: u16,
    shoreline_mod: ShorelineModifier,
    relief_region: TerrainRegionKind,
    bath_hint: f32,
    cell: usize,
    tectonics: Option<&TectonicState>,
    selected_plate: Option<u16>,
    m5: M5RenderCtx<'_>,
) -> [u8; 3] {
    match overlay {
        MapOverlay::Elevation => {
            let mut base =
                hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone);
            if m5.show_rivers_and_lakes {
                if let Some(hy) = m5.hydrology {
                    if let Some(&lk) = hy.lake_kind.get(cell) {
                        match lk {
                            LakeKind::FreshwaterExorheic => base = [42, 152, 232],
                            LakeKind::SalineEndorheic => base = [72, 198, 194],
                            LakeKind::SaltFlatPlaya => base = [228, 224, 206],
                            LakeKind::None => {}
                        }
                    }
                }
            }
            base
        }
        MapOverlay::HeightmapGray => {
            let norm = ((e - min_bath) / (max_el - min_bath).max(1.0)).clamp(0.0, 1.0);
            let g = (norm * 255.0) as u8;
            [g, g, g]
        }
        MapOverlay::TwoToneMask => {
            if is_land {
                [228, 232, 224]
            } else {
                [22, 34, 52]
            }
        }
        MapOverlay::Landmasses => {
            if landmass_id == 0 {
                [18, 40, 68]
            } else {
                landmass_color(landmass_id)
            }
        }
        MapOverlay::TectonicPlates => {
            let Some(tec) = tectonics else {
                return [32, 40, 56];
            };
            let bk = tec
                .boundary_kind
                .get(cell)
                .copied()
                .unwrap_or(BoundaryKind::Interior);
            if bk != BoundaryKind::Interior {
                return bk.overlay_rgb();
            }
            let mut base = if plate_id >= 1 && (plate_id as usize) <= tec.plates.len() {
                tec.plates[(plate_id - 1) as usize].color_rgb
            } else {
                [46, 56, 74]
            };
            // Subtle land/ocean distinction inside each plate
            if !is_land {
                base = [
                    (base[0] as f32 * 0.62) as u8,
                    (base[1] as f32 * 0.62) as u8,
                    (base[2] as f32 * 0.72) as u8,
                ];
            }
            if selected_plate == Some(plate_id) {
                base = [
                    ((base[0] as f32 * 0.55 + 255.0 * 0.45).min(255.0)) as u8,
                    ((base[1] as f32 * 0.55 + 230.0 * 0.45).min(255.0)) as u8,
                    ((base[2] as f32 * 0.55 + 95.0 * 0.45).min(255.0)) as u8,
                ];
            }
            base
        }
        MapOverlay::CrustalAge => {
            let Some(tec) = tectonics else {
                return [28, 36, 52];
            };
            let age = tec.crust_age_ma.get(cell).copied().unwrap_or(80.0);
            if tec.is_continental.get(cell).copied().unwrap_or(false) {
                // Continental cratons: warm earth-purple to ancient olive-gold
                let t = ((age - 200.0) / 2200.0).clamp(0.0, 1.0);
                [
                    (118.0 + 48.0 * t) as u8,
                    (104.0 + 28.0 * t) as u8,
                    (128.0 - 44.0 * t) as u8,
                ]
            } else {
                // Oceanic spreading age: 0 Ma glowing ridge red -> yellow -> cyan -> 200 Ma deep navy
                let t = (age / 200.0).clamp(0.0, 1.0);
                if t < 0.25 {
                    let f = t / 0.25;
                    [238, (55.0 + 160.0 * f) as u8, (35.0 + 25.0 * f) as u8]
                } else if t < 0.55 {
                    let f = (t - 0.25) / 0.30;
                    [(238.0 * (1.0 - f) + 52.0 * f) as u8, (215.0 * (1.0 - f) + 195.0 * f) as u8, (60.0 + 150.0 * f) as u8]
                } else {
                    let f = (t - 0.55) / 0.45;
                    [(52.0 * (1.0 - f) + 18.0 * f) as u8, (195.0 * (1.0 - f) + 46.0 * f) as u8, (210.0 * (1.0 - f) + 128.0 * f) as u8]
                }
            }
        }
        MapOverlay::BoundaryStress => {
            let Some(tec) = tectonics else {
                return [30, 36, 48];
            };
            let s = tec.boundary_stress.get(cell).copied().unwrap_or(0.0);
            if s > 0.05 {
                let t = (s / 1.5).clamp(0.0, 1.0);
                [(48.0 + 205.0 * t) as u8, (44.0 + 60.0 * (1.0 - t)) as u8, (52.0 * (1.0 - t)) as u8]
            } else if s < -0.05 {
                let t = (-s / 1.5).clamp(0.0, 1.0);
                [(42.0 * (1.0 - t)) as u8, (62.0 + 172.0 * t) as u8, (88.0 + 162.0 * t) as u8]
            } else if is_land {
                [54, 62, 74]
            } else {
                [26, 34, 48]
            }
        }
        MapOverlay::SunsetTerminator
        | MapOverlay::DaylightHours
        | MapOverlay::DailyInsolation
        | MapOverlay::RingShadowDaily => {
            hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone)
        }
        MapOverlay::ShorelineModifiers => {
            let base =
                hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone);
            let mod_rgb = shoreline_mod.overlay_rgb();
            [
                (base[0] as f32 * 0.42 + mod_rgb[0] as f32 * 0.58) as u8,
                (base[1] as f32 * 0.42 + mod_rgb[1] as f32 * 0.58) as u8,
                (base[2] as f32 * 0.42 + mod_rgb[2] as f32 * 0.58) as u8,
            ]
        }
        MapOverlay::ReliefMasks => {
            if relief_region == TerrainRegionKind::Auto {
                if is_land {
                    [104, 138, 94]
                } else {
                    [20, 44, 78]
                }
            } else {
                let base =
                    hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone);
                let mr = relief_region.overlay_rgb();
                [
                    (base[0] as f32 * 0.28 + mr[0] as f32 * 0.72) as u8,
                    (base[1] as f32 * 0.28 + mr[1] as f32 * 0.72) as u8,
                    (base[2] as f32 * 0.28 + mr[2] as f32 * 0.72) as u8,
                ]
            }
        }
        MapOverlay::BathymetryHints => {
            if is_land {
                [90, 112, 84]
            } else {
                let h_val = bath_hint.clamp(-1.0, 1.0);
                if h_val >= 0.0 {
                    [
                        (28.0 + 95.0 * h_val) as u8,
                        (92.0 + 130.0 * h_val) as u8,
                        (145.0 + 85.0 * h_val) as u8,
                    ]
                } else {
                    let t = -h_val;
                    [
                        (28.0 + 55.0 * t) as u8,
                        (92.0 * (1.0 - 0.85 * t)) as u8,
                        (145.0 * (1.0 - 0.35 * t)) as u8,
                    ]
                }
            }
        }
        MapOverlay::Biomes => {
            let painted_ov = m5.biome_override.get(cell).copied().unwrap_or(0);
            let mut cell_muted = false;
            let mut col = if let Some(bm) = m5.biome_map {
                if let Some(&bid) = bm.biome_id.get(cell) {
                    if m5.is_muted(bid as u32) {
                        cell_muted = true;
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        biome_color_and_name_with_palette(bid, m5.custom_biomes, m5.biome_palette).0
                    }
                } else {
                    hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone)
                }
            } else {
                let raw = hypsometric_rgb(
                    e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone,
                );
                [
                    (raw[0] as f32 * 0.55) as u8,
                    (raw[1] as f32 * 0.55) as u8,
                    (raw[2] as f32 * 0.62) as u8,
                ]
            };
            if !cell_muted && m5.show_painted_biome_targets && painted_ov != 0 {
                if let Some((_, _, targ_rgb)) = resolve_biome_override_with_palette(
                    painted_ov,
                    m5.custom_biomes,
                    m5.biome_palette,
                ) {
                    let w_targ = if m5.biome_map.is_some() { 0.35 } else { 0.82 };
                    col = lerp_rgb_u8(col, targ_rgb, w_targ);
                }
            }
            if !cell_muted && m5.show_rivers_and_lakes {
                if let Some(hy) = m5.hydrology {
                    if let Some(&lk) = hy.lake_kind.get(cell) {
                        match lk {
                            LakeKind::FreshwaterExorheic => col = [42, 152, 232],
                            LakeKind::SalineEndorheic => col = [72, 198, 194],
                            LakeKind::SaltFlatPlaya => col = [228, 224, 206],
                            LakeKind::None => {}
                        }
                    }
                }
            }
            col
        }
        MapOverlay::RainfallBasins => {
            let Some(hy) = m5.hydrology else {
                return if is_land { [44, 52, 64] } else { [14, 30, 54] };
            };
            if !is_land || cell >= hy.basin_id.len() || hy.basin_id[cell] == 0 {
                return [14, 30, 54];
            }
            match hy.lake_kind.get(cell).copied().unwrap_or(LakeKind::None) {
                LakeKind::FreshwaterExorheic => return [44, 162, 244],
                LakeKind::SalineEndorheic => return [78, 212, 204],
                LakeKind::SaltFlatPlaya => return [236, 228, 206],
                LakeKind::None => {}
            }
            let bid = hy.basin_id[cell];
            let is_endo = hy.basin_is_endorheic.get(cell).copied().unwrap_or(false);
            let h = ((bid.wrapping_mul(137).wrapping_add(41) % 360) as f32) / 360.0;
            if is_endo {
                let h_warm = 0.04 + (h * 0.12);
                hsv_to_rgb(h_warm, 0.58, 0.72)
            } else {
                let h_cool = 0.24 + (h * 0.62);
                hsv_to_rgb(h_cool, 0.52, 0.74)
            }
        }
        MapOverlay::RiversAndLakes => {
            let raw =
                hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone);
            let mut col = if is_land {
                lerp_rgb_u8(raw, [56, 66, 62], 0.42)
            } else {
                lerp_rgb_u8(raw, [14, 28, 48], 0.45)
            };
            if let Some(hy) = m5.hydrology {
                if cell < hy.lake_kind.len() {
                    match hy.lake_kind[cell] {
                        LakeKind::FreshwaterExorheic => {
                            col = if m5.is_muted(1) { MUTED_LEGEND_MAP_RGB } else { [42, 158, 244] };
                        }
                        LakeKind::SalineEndorheic => {
                            col = if m5.is_muted(2) { MUTED_LEGEND_MAP_RGB } else { [72, 210, 202] };
                        }
                        LakeKind::SaltFlatPlaya => {
                            col = if m5.is_muted(3) { MUTED_LEGEND_MAP_RGB } else { [232, 226, 208] };
                        }
                        LakeKind::None => {
                            let ord = hy.strahler_order[cell];
                            if ord >= 2 && !m5.is_muted(0) {
                                let t = ((ord as f32 - 1.0) / 5.0).clamp(0.25, 1.0);
                                col = lerp_rgb_u8(col, [58, 186, 255], t);
                            }
                        }
                    }
                }
            }
            col
        }
        MapOverlay::GlaciersAndSeaIce => {
            let Some(cr) = m5.cryosphere else {
                return if is_land { [42, 50, 60] } else { [14, 28, 52] };
            };
            let cls = cr.cryo_class.get(cell).copied().unwrap_or(CryoClass::IceFree);
            match cls {
                CryoClass::IceFree => {
                    if is_land {
                        let raw = hypsometric_rgb(
                            e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone,
                        );
                        lerp_rgb_u8(raw, [34, 44, 54], 0.62)
                    } else {
                        [14, 30, 56]
                    }
                }
                CryoClass::ContinentalIceSheet | CryoClass::AlpineGlacier => {
                    let h_ice = cr.ice_thickness_m.get(cell).copied().unwrap_or(0.0);
                    let t = (h_ice / 2600.0).clamp(0.0, 1.0);
                    let mut c = lerp_rgb_u8([142, 212, 248], [248, 252, 255], t);
                    let band = (h_ice / 500.0).fract();
                    if h_ice > 120.0 && band < 0.08 {
                        c = lerp_rgb_u8(c, [96, 168, 216], 0.45);
                    }
                    c
                }
                _ => cls.color_rgb(),
            }
        }
        MapOverlay::BiomeAnomaly => {
            let raw =
                hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone);
            let mut base = if is_land {
                lerp_rgb_u8(raw, [30, 38, 48], 0.65)
            } else {
                [14, 24, 40]
            };
            if let Some(rep) = m5.inverse_report {
                let score = rep.anomaly_score.get(cell).copied().unwrap_or(0.0);
                let is_painted = m5.biome_override.get(cell).copied().unwrap_or(0) != 0;
                if is_painted || score > 0.02 {
                    let heat = if score < 0.5 {
                        lerp_rgb_u8([52, 206, 128], [246, 198, 66], score / 0.5)
                    } else {
                        lerp_rgb_u8(
                            [246, 198, 66],
                            [238, 56, 70],
                            ((score - 0.5) / 0.85).clamp(0.0, 1.0),
                        )
                    };
                    let blend = if is_painted {
                        0.82
                    } else {
                        (score * 0.85).clamp(0.18, 0.78)
                    };
                    base = lerp_rgb_u8(base, heat, blend);
                }
            }
            base
        }
        MapOverlay::SurfaceGeology => {
            if let Some(geo) = m5.geology {
                if is_land {
                    let rc = geo
                        .rock_class
                        .get(cell)
                        .copied()
                        .unwrap_or(RockClass::OceanFloor);
                    if m5.is_muted(rc as u32) {
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        rc.map_rgb()
                    }
                } else {
                    [26, 46, 76]
                }
            } else if is_land {
                [56, 62, 74]
            } else {
                [20, 34, 56]
            }
        }
        MapOverlay::MineralResources => {
            if let Some(geo) = m5.geology {
                geo.resource_overlay_rgb(cell, is_land, m5.resource_view_mode)
            } else if is_land {
                [48, 54, 66]
            } else {
                [18, 30, 48]
            }
        }
        MapOverlay::SoilFertility => {
            if let Some(fd) = m5.food {
                if is_land {
                    let f = fd.soil_fertility.get(cell).copied().unwrap_or(0.0);
                    let bucket = if f >= 0.80 {
                        0
                    } else if f >= 0.50 {
                        1
                    } else if f >= 0.25 {
                        2
                    } else {
                        3
                    };
                    if m5.is_muted(bucket) {
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        fd.soil_overlay_rgb(cell, true)
                    }
                } else {
                    fd.soil_overlay_rgb(cell, false)
                }
            } else if is_land {
                [56, 62, 70]
            } else {
                [20, 34, 56]
            }
        }
        MapOverlay::FarmlandSuitability => {
            if let Some(fd) = m5.food {
                if is_land {
                    let v = fd.farmland_score.get(cell).copied().unwrap_or(0.0);
                    let irr = fd.irrigated_only.get(cell).copied().unwrap_or(false);
                    let bucket = if v < 0.08 {
                        3
                    } else if irr {
                        2
                    } else if v >= 0.50 {
                        0
                    } else {
                        1
                    };
                    if m5.is_muted(bucket) {
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        fd.farmland_overlay_rgb(cell, true)
                    }
                } else {
                    fd.farmland_overlay_rgb(cell, false)
                }
            } else if is_land {
                [52, 58, 66]
            } else {
                [20, 34, 56]
            }
        }
        MapOverlay::StapleFoods => {
            if let Some(fd) = m5.food {
                if is_land {
                    let st = fd.best_staple.get(cell).copied().unwrap_or(StapleKind::None);
                    if m5.is_muted(st as u32) {
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        st.map_rgb()
                    }
                } else {
                    [20, 36, 58]
                }
            } else if is_land {
                [50, 56, 64]
            } else {
                [20, 34, 56]
            }
        }
        MapOverlay::PrimaryLifestyles => {
            if let Some(fd) = m5.food {
                if is_land {
                    let lf = fd
                        .primary_lifestyle
                        .get(cell)
                        .copied()
                        .unwrap_or(LifestyleKind::Uninhabited);
                    if m5.is_muted(lf as u32) {
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        lf.map_rgb()
                    }
                } else {
                    [20, 36, 58]
                }
            } else if is_land {
                [50, 56, 64]
            } else {
                [20, 34, 56]
            }
        }
        MapOverlay::PopulationCapacity => {
            if let Some(fd) = m5.food {
                if is_land {
                    let p = fd.people_per_km2.get(cell).copied().unwrap_or(0.0);
                    let bucket = if p >= 80.0 {
                        0
                    } else if p >= 15.0 {
                        1
                    } else if p >= 2.0 {
                        2
                    } else {
                        3
                    };
                    if m5.is_muted(bucket) {
                        MUTED_LEGEND_MAP_RGB
                    } else {
                        fd.population_overlay_rgb(cell, true)
                    }
                } else {
                    fd.population_overlay_rgb(cell, false)
                }
            } else if is_land {
                [46, 52, 62]
            } else {
                [18, 30, 48]
            }
        }
        MapOverlay::WeatherComposite
        | MapOverlay::LiveWeatherAwx
        | MapOverlay::CloudCover
        | MapOverlay::AirTemperature
        | MapOverlay::SeaTemperatureAndCurrents
        | MapOverlay::Precipitation
        | MapOverlay::SurfacePressureAndWinds
        | MapOverlay::UpperJetStreams
        | MapOverlay::VerticalAirMotion
        | MapOverlay::SnowAndSeaIce => {
            hypsometric_rgb(e, is_land, sea, min_dry, min_bath, max_el, liquid_rgb, two_tone)
        }
    }
}

#[inline]
pub fn mollweide_inverse(nx: f64, ny: f64) -> Option<(f64, f64)> {
    if nx * nx + ny * ny > 1.0 {
        return None;
    }
    let theta = ny.clamp(-1.0, 1.0).asin();
    let cos_t = theta.cos();
    let sin_lat = ((2.0 * theta + (2.0 * theta).sin()) / PI).clamp(-1.0, 1.0);
    let lat = sin_lat.asin();
    let lon = if cos_t.abs() > 1e-6 {
        (PI * nx / cos_t).clamp(-PI, PI)
    } else {
        0.0
    };
    Some((lat, lon))
}

#[inline]
pub fn mollweide_forward(lat: f64, lon: f64) -> (f64, f64) {
    let target = PI * lat.sin();
    let mut theta = lat;
    for _ in 0..8 {
        let f = 2.0 * theta + (2.0 * theta).sin() - target;
        let fp = 2.0 + 2.0 * (2.0 * theta).cos();
        if fp.abs() < 1e-9 {
            break;
        }
        theta -= f / fp;
    }
    let nx = (lon / PI) * theta.cos();
    let ny = theta.sin();
    (nx, ny)
}

#[inline]
fn landmass_color(id: u32) -> [u8; 3] {
    let h = ((id.wrapping_mul(137) % 360) as f32) / 360.0;
    let s = 0.56;
    let v = 0.78 - ((id % 3) as f32) * 0.08;
    hsv_to_rgb(h, s, v)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [u8; 3] {
    let h6 = (h.fract() + 1.0).fract() * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match i % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

pub fn compute_map_rect(viewport_rect: Rect, pan: [f32; 2], zoom: f32) -> Rect {
    let avail = viewport_rect.size();
    let base_w = avail.x.min(avail.y * 2.0) * 0.96;
    let base_h = base_w * 0.5;
    let size = Vec2::new(base_w * zoom, base_h * zoom);
    let center = viewport_rect.center() + Vec2::new(pan[0], pan[1]);
    Rect::from_center_size(center, size)
}

pub fn screen_to_unit_2d(pos: Pos2, map_rect: Rect, projection: Projection2D) -> Option<DVec3> {
    if !map_rect.contains(pos) {
        return None;
    }
    let u = ((pos.x - map_rect.left()) / map_rect.width().max(1.0)) as f64;
    let v = ((pos.y - map_rect.top()) / map_rect.height().max(1.0)) as f64;
    match projection {
        Projection2D::Equirectangular => Some(unit_from_uv(u, v)),
        Projection2D::Mollweide => {
            let nx = 2.0 * u - 1.0;
            let ny = 1.0 - 2.0 * v;
            let (lat, lon) = mollweide_inverse(nx, ny)?;
            Some(unit_from_lat_lon(lat, lon))
        }
    }
}

/// Computes the visible UV window `[u0, v0, u1, v1]` of `map_rect` inside `viewport_rect`.
pub fn visible_uv_window(viewport_rect: Rect, map_rect: Rect) -> Option<[f64; 4]> {
    let inter = viewport_rect.intersect(map_rect);
    if inter.width() < 4.0 || inter.height() < 4.0 {
        return None;
    }
    let u0 = ((inter.left() - map_rect.left()) / map_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
    let u1 = ((inter.right() - map_rect.left()) / map_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
    let v0 = ((inter.top() - map_rect.top()) / map_rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
    let v1 = ((inter.bottom() - map_rect.top()) / map_rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
    if u1 - u0 < 1e-4 || v1 - v0 < 1e-4 {
        return None;
    }
    Some([u0, v0, u1, v1])
}

/// Renders the interactive 2D Map viewport, handling pan/zoom, zoom-crisp L7–L10 tiles,
/// graticule, Height Legend HUD, brush ring, and painting.
#[allow(clippy::too_many_arguments)]
pub fn show_2d_viewport(
    ui: &mut egui::Ui,
    state: &mut WorldState,
    tex_2d: &TextureHandle,
    tex_detail: Option<&TextureHandle>,
    viewport_rect: Rect,
    on_stroke: &mut dyn FnMut(&mut WorldState, DVec3, bool),
) {
    let response = ui.allocate_rect(viewport_rect, egui::Sense::click_and_drag());
    let painter = ui.painter_at(viewport_rect);
    painter.rect_filled(viewport_rect, 0.0, Color32::from_rgb(10, 14, 22));

    // Scroll wheel zoom around cursor (supports up to 48x zoom for L8–L10 inspection!)
    let max_zoom = if state.mesh.level >= 8 { 48.0 } else { 18.0 };
    if response.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let factor = (1.0 + scroll_y * 0.0022).clamp(0.75, 1.35);
            let old_zoom = state.map2d_zoom;
            let new_zoom = (old_zoom * factor).clamp(0.65, max_zoom);
            if let Some(cursor) = response.hover_pos() {
                let rel = cursor
                    - (viewport_rect.center() + Vec2::new(state.map2d_pan[0], state.map2d_pan[1]));
                let ratio = new_zoom / old_zoom;
                state.map2d_pan[0] += rel.x * (1.0 - ratio);
                state.map2d_pan[1] += rel.y * (1.0 - ratio);
            }
            state.map2d_zoom = new_zoom;
        }
    }

    let shift_held = ui.input(|i| i.modifiers.shift);
    let pan_drag = response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle)
        || (shift_held && response.dragged_by(egui::PointerButton::Primary));
    if pan_drag {
        let d = response.drag_delta();
        state.map2d_pan[0] += d.x;
        state.map2d_pan[1] += d.y;
    }

    let map_rect = compute_map_rect(viewport_rect, state.map2d_pan, state.map2d_zoom);

    // Draw base equirectangular / Mollweide texture
    painter.image(
        tex_2d.id(),
        map_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );

    // Overlay crisp zoom-adaptive L7–L10 detail tile when zoomed in on Equirectangular
    if state.detail_tile_active && state.projection_2d == Projection2D::Equirectangular {
        if let Some(dt_tex) = tex_detail {
            let [u0, v0, u1, v1] = state.detail_tile_uv;
            let tile_rect = Rect::from_min_max(
                Pos2::new(
                    map_rect.left() + (u0 as f32) * map_rect.width(),
                    map_rect.top() + (v0 as f32) * map_rect.height(),
                ),
                Pos2::new(
                    map_rect.left() + (u1 as f32) * map_rect.width(),
                    map_rect.top() + (v1 as f32) * map_rect.height(),
                ),
            );
            painter.image(
                dt_tex.id(),
                tile_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    painter.rect_stroke(
        map_rect,
        0.0,
        Stroke::new(1.0, Color32::from_rgb(52, 72, 102)),
        egui::StrokeKind::Outside,
    );

    if state.show_graticule {
        draw_graticule_2d(&painter, map_rect, state.projection_2d);
    }

    if state.show_plate_vectors {
        if let Some(ref tec) = state.tectonics {
            draw_tectonic_vectors_2d(
                &painter,
                map_rect,
                state.projection_2d,
                tec,
                state.planet.radius_km(),
                state.selected_plate_id,
            );
        }
    }

    if state.show_rivers_and_lakes
        && matches!(
            state.overlay,
            MapOverlay::Elevation
                | MapOverlay::Biomes
                | MapOverlay::RainfallBasins
                | MapOverlay::RiversAndLakes
        )
    {
        if let Some(ref hy) = state.hydrology {
            draw_rivers_2d(
                &painter,
                map_rect,
                state.projection_2d,
                &state.mesh,
                hy,
                state.preview_year_frac,
                state.overlay == MapOverlay::RiversAndLakes,
                state.show_hydro_labels,
            );
        }
    }

    if state.show_stations && !state.stations.is_empty() {
        draw_weather_stations_2d(
            &painter,
            map_rect,
            state.projection_2d,
            &state.stations,
            state.selected_station_id,
        );
    }

    // Silky Windy / Earth-Nullschool-style RK2 Streamlines (smoothly curved, tapered, zero dot clutter!)
    if let Some(ref clim) = state.climate {
        let has_atmo = state.planet.has_atmosphere();
        let has_liq = state.planet.has_surface_liquid();
        let want_ocean = has_liq
            && has_atmo
            && state.show_ocean_currents
            && matches!(
                state.overlay,
                MapOverlay::SeaTemperatureAndCurrents | MapOverlay::Elevation
            );
        let want_upper =
            has_atmo && (state.show_upper_jets || state.overlay == MapOverlay::UpperJetStreams);
        let want_lower = has_atmo
            && state.show_wind_streamlines
            && matches!(
                state.overlay,
                MapOverlay::WeatherComposite
                    | MapOverlay::LiveWeatherAwx
                    | MapOverlay::SurfacePressureAndWinds
                    | MapOverlay::AirTemperature
                    | MapOverlay::Precipitation
                    | MapOverlay::VerticalAirMotion
            );

        if want_ocean {
            draw_flow_streamlines_2d(
                &painter,
                map_rect,
                state,
                clim,
                state.preview_year_frac,
                state.streamline_phase,
                FlowLayer::Ocean,
            );
        }
        if want_lower {
            draw_flow_streamlines_2d(
                &painter,
                map_rect,
                state,
                clim,
                state.preview_year_frac,
                state.streamline_phase,
                FlowLayer::LowerWind,
            );
        }
        if want_upper {
            draw_flow_streamlines_2d(
                &painter,
                map_rect,
                state,
                clim,
                state.preview_year_frac,
                state.streamline_phase,
                FlowLayer::UpperJets,
            );
        }
    }

    // Active Live Weather (AWX) merging cyclone & storm center markers + track tails!
    if state.overlay == MapOverlay::LiveWeatherAwx
        && state.show_live_storm_markers
        && !state.live_storm_snapshot.storms.is_empty()
    {
        draw_live_storms_2d(&painter, map_rect, state);
    }

    // Forced Vertical Air Zones, Forced Jet Streams, Forced Swirls & Forced Temperature Sources markers
    if state.show_forcing_markers
        && (!state.climate_cfg.vertical_zones.is_empty()
            || !state.climate_cfg.temp_sources.is_empty()
            || !state.climate_cfg.jet_streams.is_empty()
            || !state.climate_cfg.swirl_vortices.is_empty()
            || !state.jet_draft_points.is_empty())
    {
        draw_climate_forcings_2d(&painter, map_rect, state);
    }

    // Active Inspect Point crosshair pin
    if let Some(insp_u) = state.inspected_unit {
        let pos = unit_to_screen_2d(insp_u, map_rect, state.projection_2d);
        let col = Color32::from_rgb(104, 248, 192);
        painter.circle_stroke(pos, 9.0, Stroke::new(1.8, col));
        painter.line_segment(
            [pos - Vec2::new(13.0, 0.0), pos - Vec2::new(4.0, 0.0)],
            Stroke::new(1.6, col),
        );
        painter.line_segment(
            [pos + Vec2::new(4.0, 0.0), pos + Vec2::new(13.0, 0.0)],
            Stroke::new(1.6, col),
        );
        painter.line_segment(
            [pos - Vec2::new(0.0, 13.0), pos - Vec2::new(0.0, 4.0)],
            Stroke::new(1.6, col),
        );
        painter.line_segment(
            [pos + Vec2::new(0.0, 4.0), pos + Vec2::new(0.0, 13.0)],
            Stroke::new(1.6, col),
        );
    }

    // Hover picking & brush footprint circle
    if let Some(pos) = response.hover_pos() {
        if let Some(unit) = screen_to_unit_2d(pos, map_rect, state.projection_2d) {
            state.hover_unit = Some(unit);
            state.hover_cell = Some(state.mesh.locate_cell(unit));

            if state.brush.kind.modifies_terrain() {
                let rad_rad = (state.brush.radius_km / state.planet.radius_km().max(1.0))
                    .clamp(state.mesh.mean_arc_rad * 0.65, 1.5);
                let loops = brush_preview_outline_units(unit, rad_rad, &state.brush);
                let jump_thresh = map_rect.width() * 0.35;
                for (li, loop_units) in loops.iter().enumerate() {
                    let is_outer_guide = loops.len() > 1 && li == 0;
                    let stroke = if is_outer_guide {
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 232, 130, 110))
                    } else {
                        Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 232, 130, 225))
                    };
                    let mut seg: Vec<Pos2> = Vec::with_capacity(loop_units.len());
                    for &u_pt in loop_units {
                        let sp = unit_to_screen_2d(u_pt, map_rect, state.projection_2d);
                        if let Some(&prev) = seg.last() {
                            if (sp.x - prev.x).abs() > jump_thresh {
                                if seg.len() >= 2 {
                                    painter.add(egui::Shape::line(std::mem::take(&mut seg), stroke));
                                } else {
                                    seg.clear();
                                }
                            }
                        }
                        seg.push(sp);
                    }
                    if seg.len() >= 2 {
                        painter.add(egui::Shape::line(seg, stroke));
                    }
                }
            }
        }
    }

    // Left-click / drag to paint, draw freehand jets, or select/inspect (non-painting clicks never wipe landmass names!)
    let is_freehand_jet = state.brush.kind == terranova_tectonics::BrushKind::PlaceJetStream
        && state.jet_draw_mode == crate::state::JetDrawMode::FreehandRibbon;
    let is_stroke_tool = state.brush.kind.modifies_terrain() || is_freehand_jet;
    if !shift_held {
        let primary_down = response.dragged_by(egui::PointerButton::Primary)
            || response.clicked_by(egui::PointerButton::Primary);
        if primary_down {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some(unit) = screen_to_unit_2d(pos, map_rect, state.projection_2d) {
                    let is_start = !state.stroke_in_progress;
                    if is_stroke_tool {
                        state.stroke_in_progress = true;
                    }
                    on_stroke(state, unit, is_start);
                }
            }
        }
    }
    // Always terminate an active stroke on pointer release even if Shift was pressed mid-stroke!
    if state.stroke_in_progress && !ui.input(|i| i.pointer.primary_down()) {
        state.stroke_in_progress = false;
        state.resegment_and_mark_dirty();
    }

    let detail_badge = if state.detail_tile_active {
        format!("  •  HD Zoom Tile (L{})", state.mesh.level)
    } else {
        format!("  •  L{}", state.mesh.level)
    };
    let tag = format!(
        "2D {}{}  •  Zoom {:.1}x  •  RMB/Shift: Pan  •  Scroll: Zoom",
        state.projection_2d.label(),
        detail_badge,
        state.map2d_zoom
    );
    painter.text(
        viewport_rect.left_top() + Vec2::new(10.0, 8.0),
        egui::Align2::LEFT_TOP,
        tag,
        egui::FontId::monospace(11.5),
        Color32::from_rgba_unmultiplied(210, 225, 245, 210),
    );

    if state.show_legend {
        draw_map_legend(ui, &painter, viewport_rect, state);
    }
}

/// Draws a clickable legend card in the bottom-left corner of the viewport.
/// - **Left-click** a swatch row to toggle it muted ↔ active (turns gray in legend & on map).
/// - **Right-click / Shift+Click** a swatch row to **Solo** just that category.
/// - Includes a compact **Reset** button whenever any category is muted.
fn draw_clickable_legend_card(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    viewport_rect: Rect,
    state: &mut WorldState,
    title: &str,
    title_col: Color32,
    card_w: f32,
    rows: &[(u32, [u8; 3], String)],
) {
    let overlay = state.overlay;
    let has_muted = state
        .muted_legend_keys
        .get(&overlay)
        .is_some_and(|s| !s.is_empty());
    let cols = if rows.len() > 8 { 2usize } else { 1usize };
    let rows_per_col = (rows.len() + cols - 1) / cols;
    let col_w = if cols == 2 { 208.0 } else { card_w };
    let total_w = if cols == 2 { col_w * 2.0 + 12.0 } else { card_w };
    let card_h = 34.0 + rows_per_col as f32 * 18.5;
    let card_rect = Rect::from_min_size(
        Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
        Vec2::new(total_w, card_h),
    );
    painter.rect_filled(
        card_rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(12, 17, 28, 234),
    );
    painter.rect_stroke(
        card_rect,
        CornerRadius::same(7),
        Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
        egui::Align2::LEFT_TOP,
        title,
        egui::FontId::proportional(11.5),
        title_col,
    );

    // Compact "None" (Mute All) & "All" (Reset) buttons in the top-right of the legend card
    let none_rect = Rect::from_min_size(
        Pos2::new(card_rect.right() - 44.0, card_rect.top() + 5.0),
        Vec2::new(36.0, 16.0),
    );
    let none_resp = ui.interact(
        none_rect,
        ui.scope_id().with(("legend_mute_all", overlay)),
        egui::Sense::click(),
    );
    painter.rect_filled(
        none_rect,
        CornerRadius::same(3),
        if none_resp.hovered() {
            Color32::from_rgb(84, 58, 66)
        } else {
            Color32::from_rgb(52, 40, 48)
        },
    );
    painter.text(
        none_rect.center(),
        egui::Align2::CENTER_CENTER,
        "None",
        egui::FontId::proportional(9.5),
        Color32::from_rgb(235, 215, 220),
    );
    if none_resp
        .on_hover_text("Mute all categories to gray so you can enable just 1–2 items")
        .clicked()
    {
        let all_keys: std::collections::HashSet<u32> = rows.iter().map(|(k, _, _)| *k).collect();
        state.muted_legend_keys.insert(overlay, all_keys);
        state.mark_dirty();
    }

    if has_muted {
        let reset_rect = Rect::from_min_size(
            Pos2::new(none_rect.left() - 42.0, card_rect.top() + 5.0),
            Vec2::new(38.0, 16.0),
        );
        let reset_resp = ui.interact(
            reset_rect,
            ui.scope_id().with(("legend_reset", overlay)),
            egui::Sense::click(),
        );
        painter.rect_filled(
            reset_rect,
            CornerRadius::same(3),
            if reset_resp.hovered() {
                Color32::from_rgb(64, 92, 134)
            } else {
                Color32::from_rgb(42, 58, 86)
            },
        );
        painter.text(
            reset_rect.center(),
            egui::Align2::CENTER_CENTER,
            "All",
            egui::FontId::proportional(9.5),
            Color32::from_rgb(225, 238, 255),
        );
        if reset_resp.on_hover_text("Show all categories").clicked() {
            state.muted_legend_keys.remove(&overlay);
            state.mark_dirty();
        }
    }

    let mut toggle_key: Option<u32> = None;
    let mut solo_key: Option<u32> = None;

    for (idx, (key, c, lbl)) in rows.iter().enumerate() {
        let col_idx = idx / rows_per_col;
        let row_idx = idx % rows_per_col;
        let x0 = card_rect.left() + 6.0 + col_idx as f32 * (col_w + 4.0);
        let y = card_rect.top() + 28.0 + row_idx as f32 * 18.5;
        let row_rect = Rect::from_min_size(
            Pos2::new(x0, y - 2.0),
            Vec2::new(col_w - 8.0, 16.5),
        );
        let resp = ui.interact(
            row_rect,
            ui.scope_id().with(("legend_row", overlay, *key, idx)),
            egui::Sense::click(),
        );
        let is_muted = state
            .muted_legend_keys
            .get(&overlay)
            .is_some_and(|s| s.contains(key));

        if resp.hovered() {
            painter.rect_filled(
                row_rect,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(255, 255, 255, 22),
            );
        }

        let swatch_rect = Rect::from_min_size(Pos2::new(x0 + 4.0, y), Vec2::splat(11.5));
        let swatch_col = if is_muted {
            Color32::from_rgb(86, 90, 98)
        } else {
            Color32::from_rgb(c[0], c[1], c[2])
        };
        painter.rect_filled(swatch_rect, CornerRadius::same(2), swatch_col);
        painter.rect_stroke(
            swatch_rect,
            CornerRadius::same(2),
            Stroke::new(
                1.0,
                if is_muted {
                    Color32::from_rgb(130, 136, 148)
                } else {
                    Color32::from_rgba_unmultiplied(255, 255, 255, 65)
                },
            ),
            egui::StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(x0 + 20.0, y + 5.75),
            egui::Align2::LEFT_CENTER,
            lbl,
            egui::FontId::proportional(10.0),
            if is_muted {
                Color32::from_rgb(122, 130, 144)
            } else {
                Color32::from_rgb(218, 230, 245)
            },
        );

        let shift_held = ui.input(|i| i.modifiers.shift);
        if resp.secondary_clicked() || (resp.clicked() && shift_held) {
            solo_key = Some(*key);
        } else if resp.clicked() {
            toggle_key = Some(*key);
        }
        resp.on_hover_text(if is_muted {
            "Muted (gray) — Left-click to restore • Right-click / Shift+Click to Solo"
        } else {
            "Left-click to mute to gray • Right-click / Shift+Click to Solo"
        });
    }

    if let Some(k) = toggle_key {
        let set = state.muted_legend_keys.entry(overlay).or_default();
        if !set.remove(&k) {
            set.insert(k);
        }
        state.mark_dirty();
    } else if let Some(k) = solo_key {
        let all_others: std::collections::HashSet<u32> = rows
            .iter()
            .map(|(rk, _, _)| *rk)
            .filter(|&rk| rk != k)
            .collect();
        let already_solo = state
            .muted_legend_keys
            .get(&overlay)
            .is_some_and(|s| *s == all_others);
        if already_solo {
            state.muted_legend_keys.remove(&overlay);
        } else {
            state.muted_legend_keys.insert(overlay, all_others);
        }
        state.mark_dirty();
    }
}

/// Draws a publication-grade Height Map / Overlay Legend Card in the bottom-left corner of the viewport.
pub fn draw_map_legend(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    viewport_rect: Rect,
    state: &mut WorldState,
) {
    let sea = state.planet.sea_level_m as f32;
    let max_el = state.planet.max_elevation_m as f32;
    let min_dry = state.planet.min_dry_land_m as f32;
    let min_bath = state.planet.min_bathymetry_m as f32;
    let liquid_rgb = state.planet.liquid_cycle.properties.liquid_color;

    match state.overlay {
        MapOverlay::Elevation | MapOverlay::HeightmapGray => {
            let has_liquid = state.planet.has_surface_liquid();
            let eff_min_dry = if has_liquid { min_dry } else { min_bath };
            let has_dry_dep = (eff_min_dry < sea - 5.0 || !has_liquid) && !state.terrain.two_tone_mode;
            let card_w = 182.0;
            let card_h = if !has_liquid {
                172.0
            } else if has_dry_dep {
                224.0
            } else {
                196.0
            };
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(card_w, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );

            let title = if state.overlay == MapOverlay::Elevation {
                if has_liquid {
                    "ELEVATION LEGEND"
                } else {
                    "DRY SURFACE ELEVATION"
                }
            } else {
                "HEIGHTMAP SCALE"
            };
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                title,
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );

            let bar_x = card_rect.left() + 12.0;
            let bar_w = 18.0;
            let land_top = card_rect.top() + 28.0;
            let land_h = if has_liquid { 84.0 } else { 76.0 };
            let dry_h = if !has_liquid {
                54.0
            } else if has_dry_dep {
                26.0
            } else {
                0.0
            };
            let sea_top = land_top + land_h + dry_h + 6.0;
            let sea_h = (card_rect.bottom() - sea_top - 12.0).max(0.0);

            // Land gradient (Peak -> Sea Level)
            let steps = 28;
            for s in 0..steps {
                let t0 = s as f32 / steps as f32;
                let t1 = (s + 1) as f32 / steps as f32;
                let e = max_el - (max_el - sea) * ((t0 + t1) * 0.5);
                let rgb = if state.overlay == MapOverlay::Elevation {
                    hypsometric_rgb(e, true, sea, eff_min_dry, min_bath, max_el, liquid_rgb, false)
                } else {
                    let g = (((e - min_bath) / (max_el - min_bath).max(1.0)).clamp(0.0, 1.0) * 255.0) as u8;
                    [g, g, g]
                };
                let r = Rect::from_min_max(
                    Pos2::new(bar_x, land_top + t0 * land_h),
                    Pos2::new(bar_x + bar_w, land_top + t1 * land_h + 0.6),
                );
                painter.rect_filled(r, 0.0, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
            }

            // Optional Dry Below-Sea-Level Depression Band (or full dry basin band when no surface liquid)
            if has_dry_dep {
                let dry_top = land_top + land_h;
                let d_steps = if has_liquid { 8 } else { 18 };
                for s in 0..d_steps {
                    let t0 = s as f32 / d_steps as f32;
                    let t1 = (s + 1) as f32 / d_steps as f32;
                    let e = sea - (sea - eff_min_dry) * ((t0 + t1) * 0.5);
                    let rgb = if state.overlay == MapOverlay::Elevation {
                        hypsometric_rgb(e, true, sea, eff_min_dry, min_bath, max_el, liquid_rgb, false)
                    } else {
                        let g = (((e - min_bath) / (max_el - min_bath).max(1.0)).clamp(0.0, 1.0) * 255.0) as u8;
                        [g, g, g]
                    };
                    let r = Rect::from_min_max(
                        Pos2::new(bar_x, dry_top + t0 * dry_h),
                        Pos2::new(bar_x + bar_w, dry_top + t1 * dry_h + 0.6),
                    );
                    painter.rect_filled(r, 0.0, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                }
            }

            // Datum / Sea Level Divider Tick
            let sea_div_y = land_top + land_h;
            painter.line_segment(
                [Pos2::new(bar_x - 3.0, sea_div_y), Pos2::new(bar_x + bar_w + 4.0, sea_div_y)],
                Stroke::new(1.4, Color32::from_rgb(245, 248, 255)),
            );

            // Ocean Depth Gradient (only when surface liquid is enabled!)
            if has_liquid && sea_h > 4.0 {
                for s in 0..20 {
                    let t0 = s as f32 / 20.0;
                    let t1 = (s + 1) as f32 / 20.0;
                    let e = sea - (sea - min_bath) * ((t0 + t1) * 0.5);
                    let rgb = if state.overlay == MapOverlay::Elevation {
                        hypsometric_rgb(e, false, sea, eff_min_dry, min_bath, max_el, liquid_rgb, false)
                    } else {
                        let g = (((e - min_bath) / (max_el - min_bath).max(1.0)).clamp(0.0, 1.0) * 255.0) as u8;
                        [g, g, g]
                    };
                    let r = Rect::from_min_max(
                        Pos2::new(bar_x, sea_top + t0 * sea_h),
                        Pos2::new(bar_x + bar_w, sea_top + t1 * sea_h + 0.6),
                    );
                    painter.rect_filled(r, 0.0, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                }
            }

            // Bar outlines
            painter.rect_stroke(
                Rect::from_min_size(Pos2::new(bar_x, land_top), Vec2::new(bar_w, land_h + dry_h)),
                0.0,
                Stroke::new(1.0, Color32::from_rgb(90, 110, 140)),
                egui::StrokeKind::Outside,
            );
            if has_liquid && sea_h > 4.0 {
                painter.rect_stroke(
                    Rect::from_min_size(Pos2::new(bar_x, sea_top), Vec2::new(bar_w, sea_h)),
                    0.0,
                    Stroke::new(1.0, Color32::from_rgb(90, 110, 140)),
                    egui::StrokeKind::Outside,
                );
            }

            // Numeric Altitude Labels
            let lx = bar_x + bar_w + 8.0;
            let font = egui::FontId::monospace(10.5);
            let txt_col = Color32::from_rgb(218, 230, 245);
            let sub_col = Color32::from_rgb(168, 190, 218);

            painter.text(
                Pos2::new(lx, land_top),
                egui::Align2::LEFT_TOP,
                format!("+{:.0} m Peak", max_el),
                font.clone(),
                txt_col,
            );
            painter.text(
                Pos2::new(lx, land_top + land_h * 0.5),
                egui::Align2::LEFT_CENTER,
                format!("+{:.0} m", (max_el + sea) * 0.5),
                font.clone(),
                sub_col,
            );
            painter.text(
                Pos2::new(lx, sea_div_y),
                egui::Align2::LEFT_CENTER,
                if has_liquid {
                    format!("{:.0} m Sea Level", sea)
                } else {
                    format!("{:.0} m Datum", sea)
                },
                font.clone(),
                Color32::from_rgb(245, 248, 255),
            );
            if has_dry_dep {
                painter.text(
                    Pos2::new(lx, land_top + land_h + dry_h - 2.0),
                    egui::Align2::LEFT_BOTTOM,
                    if has_liquid {
                        format!("{:.0} m Dry Min", eff_min_dry)
                    } else {
                        format!("{:.0} m Deep Basin", eff_min_dry)
                    },
                    font.clone(),
                    Color32::from_rgb(235, 198, 138),
                );
            }
            if has_liquid && sea_h > 4.0 {
                painter.text(
                    Pos2::new(lx, sea_top + 2.0),
                    egui::Align2::LEFT_TOP,
                    "Shelf / Shallow",
                    font.clone(),
                    Color32::from_rgb(132, 205, 238),
                );
                painter.text(
                    Pos2::new(lx, sea_top + sea_h),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{:.0} m Abyss", min_bath),
                    font,
                    Color32::from_rgb(130, 165, 220),
                );
            }
        }
        MapOverlay::ShorelineModifiers => {
            let card_w = 186.0;
            let card_h = 132.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(card_w, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "SHORELINE MODIFIERS",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            for (idx, sm) in ShorelineModifier::ALL.iter().enumerate() {
                let y = card_rect.top() + 30.0 + idx as f32 * 19.0;
                let c = sm.overlay_rgb();
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    sm.label(),
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::ReliefMasks => {
            let card_w = 276.0;
            let card_h = 166.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(card_w, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "HEIGHT-BIOME RELIEF MASKS",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            for (idx, reg) in TerrainRegionKind::ALL.iter().enumerate() {
                let col_i = idx / 7;
                let row_i = idx % 7;
                let x = card_rect.left() + 10.0 + col_i as f32 * 134.0;
                let y = card_rect.top() + 29.0 + row_i as f32 * 18.5;
                let c = reg.overlay_rgb();
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(x, y), Vec2::splat(11.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                let short = reg.label().split('/').next().unwrap_or(reg.label()).trim();
                painter.text(
                    Pos2::new(x + 16.0, y + 5.5),
                    egui::Align2::LEFT_CENTER,
                    short,
                    egui::FontId::proportional(10.2),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::TwoToneMask | MapOverlay::BathymetryHints => {
            let card_w = 166.0;
            let card_h = 74.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(card_w, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            let (title, rows): (&str, [([u8; 3], &str); 2]) =
                if state.overlay == MapOverlay::TwoToneMask {
                    ("TWO-TONE MASK", [([228, 232, 224], "Land"), ([22, 34, 52], "Ocean")])
                } else {
                    (
                        "BATHYMETRY HINTS",
                        [([120, 220, 230], "Shallow Shelf (+1)"), ([82, 22, 100], "Deep Trench (-1)")],
                    )
                };
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                title,
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 30.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    *lbl,
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::Landmasses => {
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - 56.0),
                Vec2::new(186.0, 44.0),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                RichText::new("LANDMASSES").text(),
                egui::FontId::proportional(11.0),
                Color32::from_rgb(175, 210, 248),
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 24.0),
                egui::Align2::LEFT_TOP,
                format!("{} detected  •  Gold = Selected", state.terrain.landmasses.len()),
                egui::FontId::proportional(11.0),
                Color32::from_rgb(225, 218, 165),
            );
        }
        MapOverlay::TectonicPlates => {
            let card_w = 206.0;
            let card_h = 152.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(card_w, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "TECTONIC BOUNDARIES",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            let rows = [
                BoundaryKind::ContinentContinentConvergent,
                BoundaryKind::OceanContinentSubduction,
                BoundaryKind::OceanOceanSubduction,
                BoundaryKind::OceanOceanDivergent,
                BoundaryKind::ContinentContinentDivergent,
                BoundaryKind::Transform,
            ];
            for (idx, bk) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                let c = bk.overlay_rgb();
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    bk.label(),
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::CrustalAge => {
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - 104.0),
                Vec2::new(186.0, 92.0),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "CRUSTAL AGE (Ma)",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            let rows = [
                ([238, 58, 36], "0 Ma — Mid-Ocean Ridge"),
                ([140, 205, 135], "~90 Ma — Mid-Basin"),
                ([22, 54, 134], "200+ Ma — Old Subducting"),
            ];
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    *lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::BoundaryStress => {
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - 84.0),
                Vec2::new(192.0, 72.0),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "BOUNDARY STRESS",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            for (idx, (c, lbl)) in [
                ([245, 72, 62], "Convergence (Orogeny)"),
                ([42, 224, 242], "Divergence (Rift/Ridge)"),
            ]
            .iter()
            .enumerate()
            {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    *lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::SunsetTerminator => {
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - 122.0),
                Vec2::new(196.0, 110.0),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "SUNSET / TWILIGHT",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(248, 206, 128),
            );
            let rows = [
                ([245, 176, 86], "Golden Hour (0°..+8°)"),
                ([155, 86, 98], "Civil Twilight (-6°..0°)"),
                ([52, 68, 122], "Nautical / Astro (-18°..-6°)"),
                ([18, 22, 34], "Night / Ring Shadow"),
            ];
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    *lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::DaylightHours | MapOverlay::DailyInsolation | MapOverlay::RingShadowDaily => {
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - 104.0),
                Vec2::new(196.0, 92.0),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            let day_h = state.planet.day_length_hours;
            let (title, rows): (&str, [([u8; 3], String); 3]) = match state.overlay {
                MapOverlay::DaylightHours => (
                    "DAILY DAYLIGHT HOURS",
                    [
                        (daylight_heatmap_rgb(1.0), format!("{day_h:.0} h (Polar Day)")),
                        (daylight_heatmap_rgb(0.5), format!("{:.1} h (Equinox)", day_h * 0.5)),
                        (daylight_heatmap_rgb(0.0), "0 h (Polar Night)".to_owned()),
                    ],
                ),
                MapOverlay::DailyInsolation => (
                    "DAILY INSOLATION (W/m²)",
                    [
                        (insolation_heatmap_rgb(1.0), "Peak Tropical / Summer".to_owned()),
                        (insolation_heatmap_rgb(0.5), "Moderate Mid-Lat".to_owned()),
                        (insolation_heatmap_rgb(0.0), "0 W/m² (Polar/Shadow)".to_owned()),
                    ],
                ),
                _ => (
                    "RING SHADOW LOSS (%)",
                    [
                        (ring_loss_heatmap_rgb(1.0, true), "100% — Total Ring Winter".to_owned()),
                        (ring_loss_heatmap_rgb(0.5, true), "50% — Partial Eclipse".to_owned()),
                        (ring_loss_heatmap_rgb(0.0, true), "0% — Unshadowed".to_owned()),
                    ],
                ),
            };
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                title,
                egui::FontId::proportional(11.5),
                Color32::from_rgb(175, 210, 248),
            );
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::Biomes => {
            let pal = state.biome_palette;
            let mut rows: Vec<(u32, [u8; 3], String)> = Vec::new();
            if let Some(ref bm) = state.biome_map {
                for (bid, name, _, pct) in &bm.coverage_summary {
                    let (rgb, _) =
                        biome_color_and_name_with_palette(*bid, &state.climate_cfg.custom_biomes, pal);
                    rows.push((*bid as u32, rgb, format!("{name} ({pct:.1}%)")));
                }
            } else {
                rows.push((
                    BiomeKind::TropicalRainforest as u32,
                    BiomeKind::TropicalRainforest.color_rgb_with_palette(pal),
                    "Tropical Rainforest".to_owned(),
                ));
                rows.push((
                    BiomeKind::HotDesert as u32,
                    BiomeKind::HotDesert.color_rgb_with_palette(pal),
                    "Hot Desert".to_owned(),
                ));
                rows.push((
                    BiomeKind::TemperateBroadleaf as u32,
                    BiomeKind::TemperateBroadleaf.color_rgb_with_palette(pal),
                    "Temperate Forest".to_owned(),
                ));
                rows.push((
                    BiomeKind::GlacierIceSheet as u32,
                    BiomeKind::GlacierIceSheet.color_rgb_with_palette(pal),
                    "Ice Sheet / Glacier".to_owned(),
                ));
            }
            draw_clickable_legend_card(
                ui,
                painter,
                viewport_rect,
                state,
                "PLANETARY BIOMES",
                Color32::from_rgb(154, 232, 182),
                234.0,
                &rows,
            );
        }
        MapOverlay::RiversAndLakes => {
            let rows = vec![
                (0u32, [64, 194, 255], "Major Trunk River (High Order)".to_owned()),
                (1u32, [42, 158, 244], "Freshwater Spill-Point Lake".to_owned()),
                (2u32, [72, 210, 202], "Saline Closed-Basin Lake".to_owned()),
                (3u32, [232, 226, 208], "Arid Salt Flat / Playa".to_owned()),
            ];
            draw_clickable_legend_card(
                ui,
                painter,
                viewport_rect,
                state,
                "RIVERS & LAKES (STRAHLER)",
                Color32::from_rgb(138, 216, 255),
                238.0,
                &rows,
            );
        }
        MapOverlay::RainfallBasins => {
            let (title, rows): (&str, Vec<([u8; 3], &str)>) = (
                "RAINFALL BASINS / WATERSHEDS",
                vec![
                    ([64, 182, 146], "Exorheic (Drains to Ocean)"),
                    ([202, 134, 72], "Endorheic (Closed Inland Basin)"),
                    ([44, 162, 244], "Freshwater Lake (Exorheic)"),
                    ([78, 212, 204], "Saline Lake (Endorheic)"),
                    ([236, 228, 206], "Salt Flat / Playa"),
                ],
            );
            let card_h = 34.0 + rows.len() as f32 * 19.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(214.0, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                title,
                egui::FontId::proportional(11.5),
                Color32::from_rgb(138, 218, 248),
            );
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    *lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::GlaciersAndSeaIce => {
            let rows = [
                CryoClass::ContinentalIceSheet,
                CryoClass::AlpineGlacier,
                CryoClass::IceShelf,
                CryoClass::PerennialSeaIce,
                CryoClass::SeasonalSeaIce,
                CryoClass::SeasonalSnow,
                CryoClass::PermafrostTundra,
            ];
            let card_h = 34.0 + rows.len() as f32 * 18.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(208.0, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "SIA GLACIERS & SEA ICE",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(174, 228, 255),
            );
            for (idx, cls) in rows.iter().enumerate() {
                let y = card_rect.top() + 28.0 + idx as f32 * 18.0;
                let c = cls.color_rgb();
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(11.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 26.0, y + 5.5),
                    egui::Align2::LEFT_CENTER,
                    cls.label(),
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::BiomeAnomaly => {
            let rows = [
                ([52, 206, 128], "0.0  Natural Physical Fit"),
                ([246, 198, 66], "0.5  Moderate Forcing Anomaly"),
                ([238, 56, 70], "1.2+ Strong Magic / Thermal Anomaly"),
            ];
            let card_h = 34.0 + rows.len() as f32 * 19.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(222.0, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "NATURALNESS / ANOMALY MAP",
                egui::FontId::proportional(11.5),
                Color32::from_rgb(248, 212, 128),
            );
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    *lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
        MapOverlay::SurfaceGeology
        | MapOverlay::MineralResources
        | MapOverlay::SoilFertility
        | MapOverlay::FarmlandSuitability
        | MapOverlay::StapleFoods
        | MapOverlay::PrimaryLifestyles
        | MapOverlay::PopulationCapacity => {
            let (title, rows): (&str, Vec<(u32, [u8; 3], String)>) = match state.overlay {
                MapOverlay::SurfaceGeology => {
                    let mut r = Vec::new();
                    if let Some(ref geo) = state.geology {
                        for &(rc, pct) in &geo.rock_coverage {
                            r.push((rc as u32, rc.map_rgb(), format!("{} ({pct:.1}%)", rc.label())));
                        }
                    } else {
                        for rc in [
                            RockClass::YoungSediment,
                            RockClass::Sandstone,
                            RockClass::Limestone,
                            RockClass::Basalt,
                            RockClass::Granite,
                            RockClass::CratonShield,
                        ] {
                            r.push((rc as u32, rc.map_rgb(), rc.label().to_owned()));
                        }
                    }
                    ("SURFACE GEOLOGY (BEDROCK)", r)
                }
                MapOverlay::MineralResources => {
                    let mut r = Vec::new();
                    match state.resource_view_mode {
                        ResourceViewMode::ByTechAge(age) => {
                            for &rk in age.active_resources().iter().take(8) {
                                r.push((rk as u32, rk.map_rgb(), rk.label().to_owned()));
                            }
                        }
                        ResourceViewMode::BronzePotential => {
                            r.push((0, [228, 168, 72], "High Bronze Potential (Cu×Sn×Fuel)".to_owned()));
                        }
                        ResourceViewMode::IronPotential => {
                            r.push((0, [216, 84, 72], "High Iron Potential (Fe×Fuel)".to_owned()));
                        }
                        ResourceViewMode::FuelPotential => {
                            r.push((0, [96, 198, 112], "High Fuel (Timber / Peat / Coal)".to_owned()));
                        }
                        ResourceViewMode::SingleResource(rk) => {
                            r.push((rk as u32, rk.map_rgb(), rk.label().to_owned()));
                        }
                    }
                    ("MINERAL & FUEL DEPOSITS", r)
                }
                MapOverlay::SoilFertility => (
                    "SOIL FERTILITY",
                    vec![
                        (0, [52, 134, 72], "0.80–1.00  Alluvium / Loess / Chernozem".to_owned()),
                        (1, [134, 174, 84], "0.50–0.80  Volcanic / Temperate Loam".to_owned()),
                        (2, [186, 152, 98], "0.25–0.50  Leached Laterite / Podzol".to_owned()),
                        (3, [126, 118, 108], "0.00–0.25  Arid Sand / Salt / Rock".to_owned()),
                    ],
                ),
                MapOverlay::FarmlandSuitability => (
                    "FARMLAND SUITABILITY",
                    vec![
                        (0, [74, 214, 96], "Excellent Rain-Fed Cropland".to_owned()),
                        (1, [108, 126, 76], "Marginal Rain-Fed Farmland".to_owned()),
                        (2, [72, 232, 214], "Irrigated Only (River / Canal Oasis)".to_owned()),
                        (3, [54, 58, 64], "Non-Arable / Unfarmable".to_owned()),
                    ],
                ),
                MapOverlay::StapleFoods => (
                    "ARCHETYPAL STAPLE FOODS",
                    StapleKind::ALL
                        .iter()
                        .skip(1)
                        .map(|&s| (s as u32, s.map_rgb(), s.label().to_owned()))
                        .collect(),
                ),
                MapOverlay::PrimaryLifestyles => (
                    "PRIMARY LIFESTYLES",
                    LifestyleKind::ALL
                        .iter()
                        .map(|&l| (l as u32, l.map_rgb(), l.label().to_owned()))
                        .collect(),
                ),
                _ => (
                    "CARRYING CAPACITY (PEOPLE / KM²)",
                    vec![
                        (0, [244, 78, 62], "120+ / km²  Multi-Harvest Heartland".to_owned()),
                        (1, [234, 198, 78], "30–80 / km²  Dense Farming".to_owned()),
                        (2, [86, 158, 138], "2–15 / km²   Fallow / Herding".to_owned()),
                        (3, [48, 68, 98], "0.05–2 / km² Coastal / Wild Foragers".to_owned()),
                    ],
                ),
            };
            draw_clickable_legend_card(
                ui,
                painter,
                viewport_rect,
                state,
                title,
                Color32::from_rgb(174, 228, 200),
                258.0,
                &rows,
            );
        }
        MapOverlay::WeatherComposite
        | MapOverlay::LiveWeatherAwx
        | MapOverlay::CloudCover
        | MapOverlay::AirTemperature
        | MapOverlay::SeaTemperatureAndCurrents
        | MapOverlay::Precipitation
        | MapOverlay::SurfacePressureAndWinds
        | MapOverlay::UpperJetStreams
        | MapOverlay::VerticalAirMotion
        | MapOverlay::SnowAndSeaIce => {
            let p_base = (state.planet.effective_pressure_bar() * 1000.0) as f32;
            let (title, rows): (&str, Vec<([u8; 3], String)>) = match state.overlay {
                MapOverlay::SnowAndSeaIce => (
                    "SNOWPACK & SEA ICE",
                    vec![
                        ([248, 252, 255], "2+ m   Polar Ice Cap / Glacier".to_owned()),
                        ([206, 224, 240], "0.1 m  Seasonal Land Snow".to_owned()),
                        ([224, 244, 255], "2.5+ m Perennial Sea Ice".to_owned()),
                        ([154, 202, 232], "0.3 m  Seasonal Pack Ice".to_owned()),
                    ],
                ),
                MapOverlay::LiveWeatherAwx => match state.live_awx_mode {
                    LiveAwxMapMode::CompositeRadar => (
                        "LIVE WEATHER RADAR (AWX)",
                        vec![
                            ([236, 244, 255], "Live Cloud Fronts".to_owned()),
                            ([56, 212, 118], "Light / Mod Rain (0.3+ mm/h)".to_owned()),
                            ([250, 214, 52], "Heavy Rain (1.5+ mm/h)".to_owned()),
                            ([242, 66, 98], "Thunderstorm Core (3.5+ mm/h)".to_owned()),
                            ([120, 236, 255], "Live Snow / Blizzard".to_owned()),
                        ],
                    ),
                    LiveAwxMapMode::LiveTempDiurnal => (
                        "LIVE TEMP + DIURNAL WAVE",
                        vec![
                            (air_temp_rgb(40.0), "+40°C  Afternoon Hot Core".to_owned()),
                            (air_temp_rgb(20.0), "+20°C  Warm / Tropical".to_owned()),
                            (air_temp_rgb(4.0), "+4°C   Cool Front".to_owned()),
                            (air_temp_rgb(-24.0), "-24°C  Freezing / Polar".to_owned()),
                        ],
                    ),
                    LiveAwxMapMode::LivePrecipStorms => (
                        "LIVE PRECIP RADAR (mm/h)",
                        vec![
                            ([242, 66, 98], "3.5+ mm/h  Severe Storm".to_owned()),
                            ([250, 214, 52], "1.5 mm/h   Heavy Showers".to_owned()),
                            ([56, 212, 118], "0.2 mm/h   Light Rain".to_owned()),
                            ([120, 236, 255], "Active Snow / Blizzard".to_owned()),
                        ],
                    ),
                    LiveAwxMapMode::LiveWindGusts => (
                        "LIVE WIND GUSTS (m/s)",
                        vec![
                            (wind_speed_rgb(32.0, 34.0), "30+ m/s  Storm / Hurricane Gust".to_owned()),
                            (wind_speed_rgb(18.0, 34.0), "18 m/s   Gale Front".to_owned()),
                            (wind_speed_rgb(8.0, 34.0), "8 m/s    Breezy".to_owned()),
                        ],
                    ),
                },
                MapOverlay::WeatherComposite => (
                    "WEATHER COMPOSITE",
                    vec![
                        ([240, 246, 255], "Dense Cloud / Cirrus".to_owned()),
                        ([58, 134, 236], "Heavy Rainfall Core".to_owned()),
                        ([188, 236, 255], "Active Snowfall".to_owned()),
                    ],
                ),
                MapOverlay::CloudCover => (
                    "3-LAYER CLOUDS & STORMS",
                    vec![
                        ([138, 174, 198], "Low Stratus / Marine Fog".to_owned()),
                        ([238, 244, 252], "Mid Cumulus / Orographic Cap".to_owned()),
                        ([216, 224, 255], "High Cirrus (Jet Plumes)".to_owned()),
                        ([56, 136, 246], "Active Rain Storm Core".to_owned()),
                        ([176, 236, 255], "Active Snow Storm".to_owned()),
                    ],
                ),
                MapOverlay::AirTemperature => (
                    "AIR TEMPERATURE (°C)",
                    vec![
                        (air_temp_rgb(40.0), "+40°C  Extreme Heat".to_owned()),
                        (air_temp_rgb(22.0), "+22°C  Warm / Tropical".to_owned()),
                        (air_temp_rgb(8.0), "+8°C   Temperate".to_owned()),
                        (air_temp_rgb(0.0), "0°C    Freezing Point".to_owned()),
                        (air_temp_rgb(-30.0), "-30°C  Polar / Alpine".to_owned()),
                    ],
                ),
                MapOverlay::SeaTemperatureAndCurrents => (
                    "SEA TEMP & CURRENTS",
                    vec![
                        (sst_rgb(30.0, false), "+30°C  Warm Gyre / Equator".to_owned()),
                        (sst_rgb(18.0, false), "+18°C  Subtropical".to_owned()),
                        (sst_rgb(8.0, false), "+8°C   Cool / Upwelling".to_owned()),
                        (sst_rgb(-2.0, false), "-2°C   Sea Ice / Polar".to_owned()),
                    ],
                ),
                MapOverlay::Precipitation => (
                    "PRECIPITATION (mm/d)",
                    vec![
                        (precip_rgb(16.0, 0.0), "15+ mm/d  Torrential / Monsoon".to_owned()),
                        (precip_rgb(5.0, 0.0), "5 mm/d    Humid / Forest".to_owned()),
                        (precip_rgb(0.2, 0.0), "<0.5 mm/d Arid / Rain Shadow".to_owned()),
                        (precip_rgb(6.0, 0.9), "Snow / Glacial Accumulation".to_owned()),
                    ],
                ),
                MapOverlay::SurfacePressureAndWinds => (
                    "PRESSURE & SURFACE WINDS",
                    vec![
                        (pressure_rgb(p_base + 20.0, p_base), format!("{:.0} hPa High (Anticyclone)", p_base + 20.0)),
                        (pressure_rgb(p_base, p_base), format!("{:.0} hPa Mean Sea Level", p_base)),
                        (pressure_rgb(p_base - 20.0, p_base), format!("{:.0} hPa Low (Cyclone/ITCZ)", p_base - 20.0)),
                    ],
                ),
                MapOverlay::UpperJetStreams => (
                    "UPPER JET STREAMS (L2)",
                    vec![
                        (wind_speed_rgb(55.0, 58.0), "55+ m/s  Strong Jet Core".to_owned()),
                        (wind_speed_rgb(30.0, 58.0), "30 m/s   Upper Westerlies".to_owned()),
                        (wind_speed_rgb(8.0, 58.0), "8 m/s    Weak Upper Flow".to_owned()),
                    ],
                ),
                _ => (
                    "VERTICAL AIR MOTION",
                    vec![
                        (vertical_w_rgb(2.0), "Strong Updraft / Convection".to_owned()),
                        (vertical_w_rgb(0.0), "Neutral Stratification".to_owned()),
                        (vertical_w_rgb(-2.0), "Strong Downdraft / Subsidence".to_owned()),
                    ],
                ),
            };
            let card_h = 34.0 + rows.len() as f32 * 19.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(viewport_rect.left() + 12.0, viewport_rect.bottom() - card_h - 12.0),
                Vec2::new(212.0, card_h),
            );
            painter.rect_filled(
                card_rect,
                CornerRadius::same(7),
                Color32::from_rgba_unmultiplied(12, 17, 28, 226),
            );
            painter.rect_stroke(
                card_rect,
                CornerRadius::same(7),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                Pos2::new(card_rect.left() + 10.0, card_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                title,
                egui::FontId::proportional(11.5),
                Color32::from_rgb(138, 218, 248),
            );
            for (idx, (c, lbl)) in rows.iter().enumerate() {
                let y = card_rect.top() + 29.0 + idx as f32 * 19.0;
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(card_rect.left() + 10.0, y), Vec2::splat(12.0)),
                    CornerRadius::same(2),
                    Color32::from_rgb(c[0], c[1], c[2]),
                );
                painter.text(
                    Pos2::new(card_rect.left() + 28.0, y + 6.0),
                    egui::Align2::LEFT_CENTER,
                    lbl,
                    egui::FontId::proportional(10.5),
                    Color32::from_rgb(218, 230, 245),
                );
            }
        }
    }
}

#[inline]
fn sample_climate_lut_pair(
    kf0: &ClimateKeyframe,
    kf1: &ClimateKeyframe,
    ft: f32,
    clut: &terranova_core::mesh::EquirectLut,
    idx: usize,
) -> InstantWeatherSample {
    let e = &clut.entries[idx];
    let s0 = AnnualClimate::sample_pair_cell(kf0, kf1, ft, e.verts[0] as usize);
    let s1 = AnnualClimate::sample_pair_cell(kf0, kf1, ft, e.verts[1] as usize);
    let s2 = AnnualClimate::sample_pair_cell(kf0, kf1, ft, e.verts[2] as usize);
    let [w0, w1, w2] = e.weights;
    let m = |a: f32, b: f32, c: f32| a * w0 + b * w1 + c * w2;
    InstantWeatherSample {
        air_temp_c: m(s0.air_temp_c, s1.air_temp_c, s2.air_temp_c),
        sea_temp_c: m(s0.sea_temp_c, s1.sea_temp_c, s2.sea_temp_c),
        pressure_hpa: m(s0.pressure_hpa, s1.pressure_hpa, s2.pressure_hpa),
        wind_lower: [
            m(s0.wind_lower[0], s1.wind_lower[0], s2.wind_lower[0]),
            m(s0.wind_lower[1], s1.wind_lower[1], s2.wind_lower[1]),
        ],
        wind_upper: [
            m(s0.wind_upper[0], s1.wind_upper[0], s2.wind_upper[0]),
            m(s0.wind_upper[1], s1.wind_upper[1], s2.wind_upper[1]),
        ],
        vertical_w: m(s0.vertical_w, s1.vertical_w, s2.vertical_w),
        ocean_vel: [
            m(s0.ocean_vel[0], s1.ocean_vel[0], s2.ocean_vel[0]),
            m(s0.ocean_vel[1], s1.ocean_vel[1], s2.ocean_vel[1]),
        ],
        precip_mm_day: m(s0.precip_mm_day, s1.precip_mm_day, s2.precip_mm_day),
        snow_frac: m(s0.snow_frac, s1.snow_frac, s2.snow_frac),
        humidity: m(s0.humidity, s1.humidity, s2.humidity),
        cloud_cover: [
            m(s0.cloud_cover[0], s1.cloud_cover[0], s2.cloud_cover[0]),
            m(s0.cloud_cover[1], s1.cloud_cover[1], s2.cloud_cover[1]),
            m(s0.cloud_cover[2], s1.cloud_cover[2], s2.cloud_cover[2]),
        ],
        insolation_net_w_m2: m(
            s0.insolation_net_w_m2,
            s1.insolation_net_w_m2,
            s2.insolation_net_w_m2,
        ),
        sea_ice_m: m(s0.sea_ice_m, s1.sea_ice_m, s2.sea_ice_m),
        snow_depth_m: m(s0.snow_depth_m, s1.snow_depth_m, s2.snow_depth_m),
    }
}

#[inline]
fn hash3_f32(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = (ix.wrapping_mul(374_761_393))
        ^ (iy.wrapping_mul(668_265_263))
        ^ (iz.wrapping_mul(2_147_483_647));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) as u32 & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn smooth_noise_3d(x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash3_f32(ix, iy, iz);
    let c100 = hash3_f32(ix + 1, iy, iz);
    let c010 = hash3_f32(ix, iy + 1, iz);
    let c110 = hash3_f32(ix + 1, iy + 1, iz);
    let c001 = hash3_f32(ix, iy, iz + 1);
    let c101 = hash3_f32(ix + 1, iy, iz + 1);
    let c011 = hash3_f32(ix, iy + 1, iz + 1);
    let c111 = hash3_f32(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

#[inline]
fn cloud_fbm_3d(x: f32, y: f32, z: f32) -> f32 {
    let n1 = smooth_noise_3d(x, y, z);
    let n2 = smooth_noise_3d(x * 2.03 + 13.7, y * 2.03 - 7.1, z * 2.03 + 5.3);
    let n3 = smooth_noise_3d(x * 4.11 - 4.9, y * 4.11 + 19.2, z * 4.11 - 11.4);
    let n4 = smooth_noise_3d(x * 8.27 + 21.3, y * 8.27 - 15.8, z * 8.27 + 8.9);
    n1 * 0.50 + n2 * 0.26 + n3 * 0.15 + n4 * 0.09
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_rgb_u8(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let f = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * f).clamp(0.0, 255.0) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * f).clamp(0.0, 255.0) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * f).clamp(0.0, 255.0) as u8,
    ]
}

/// Breaks up geodesic Voronoi hexagon outlines on coarse climate meshes (`L4`/`L5`) AND prevents
/// isolated 1-cell hexagonal cloud pop-ups by combining:
/// 1. Adaptive 3D FBM domain warping (stronger on newly nucleating wispy clouds, subtler in overcast),
/// 2. Wind-aligned anisotropic 5-tap Gaussian kernel reconstruction (stretches emerging cumulus downwind),
/// 3. Dual-advected keyframe blending (`kf0` shifted upwind, `kf1` shifted downwind along local wind).
#[inline]
fn sample_warped_advected_clouds(
    clim: &AnnualClimate,
    kf0: &ClimateKeyframe,
    kf1: &ClimateKeyframe,
    ft: f32,
    unit: DVec3,
    mut base_s: InstantWeatherSample,
) -> InstantWeatherSample {
    let cell_arc = clim.sim_mesh.mean_arc_rad;
    let c_raw_tot = 1.0
        - (1.0 - base_s.cloud_cover[0])
            * (1.0 - base_s.cloud_cover[1])
            * (1.0 - base_s.cloud_cover[2]);
    // Stronger organic edge breakup for newly nucleating cumulus (c < 0.40), calmer in thick overcast
    let emerg_boost = 1.0 + 0.45 * (1.0 - (c_raw_tot / 0.45).clamp(0.0, 1.0));
    let warp_amp = (cell_arc * 0.66 * emerg_boost as f64).clamp(0.004, 0.068);

    let ref_up = if unit.y.abs() < 0.985 { DVec3::Y } else { DVec3::X };
    let east = unit.cross(ref_up).normalize();
    let north = east.cross(unit).normalize();

    // 2-octave smooth spherical FBM domain warp (pole- & antimeridian-seamless!)
    let fx = unit.x as f32 * 6.8;
    let fy = unit.y as f32 * 6.8;
    let fz = unit.z as f32 * 6.8;
    let wx = (smooth_noise_3d(fx, fy, fz) * 0.62
        + smooth_noise_3d(fx * 2.15 + 11.3, fy * 2.15 - 6.7, fz * 2.15 + 4.9) * 0.38
        - 0.5) as f64
        * 2.0;
    let wy = (smooth_noise_3d(fx + 17.1, fy - 9.4, fz + 13.8) * 0.62
        + smooth_noise_3d(fx * 2.15 - 5.2, fy * 2.15 + 14.6, fz * 2.15 - 8.3) * 0.38
        - 0.5) as f64
        * 2.0;
    let u_warped = (unit + east * (wx * warp_amp) + north * (wy * warp_amp)).normalize();

    // Blend surface & mid/upper wind for coherent synoptic cloud-system transport & anisotropic stretch
    let wu_x = base_s.wind_lower[0] * 0.72 + base_s.wind_upper[0] * 0.28;
    let wu_y = base_s.wind_lower[1] * 0.72 + base_s.wind_upper[1] * 0.28;
    let w_spd = wu_x.hypot(wu_y);
    let w_dir = if w_spd > 0.25 {
        (east * (wu_x / w_spd) as f64 + north * (wu_y / w_spd) as f64).normalize()
    } else {
        east
    };
    let w_cross = unit.cross(w_dir).normalize();

    // Wind-elongated 5-tap anisotropic Gaussian reconstruction eliminates 1-cell hexagonal pyramids!
    let along_r = (cell_arc * 0.52).clamp(0.002, 0.048);
    let cross_r = (cell_arc * 0.26).clamp(0.001, 0.024);
    let sample_aniso = |kf: &ClimateKeyframe, center: DVec3| -> ([f32; 3], f32, f32) {
        let (cc0, p0, s0) = clim.sample_clouds_single_unit(kf, center);
        let (cc1, p1, s1) = clim.sample_clouds_single_unit(kf, (center + w_dir * along_r).normalize());
        let (cc2, p2, s2) = clim.sample_clouds_single_unit(kf, (center - w_dir * along_r).normalize());
        let (cc3, p3, s3) = clim.sample_clouds_single_unit(kf, (center + w_cross * cross_r).normalize());
        let (cc4, p4, s4) = clim.sample_clouds_single_unit(kf, (center - w_cross * cross_r).normalize());
        let cc = [
            cc0[0] * 0.38 + (cc1[0] + cc2[0]) * 0.19 + (cc3[0] + cc4[0]) * 0.12,
            cc0[1] * 0.38 + (cc1[1] + cc2[1]) * 0.19 + (cc3[1] + cc4[1]) * 0.12,
            cc0[2] * 0.38 + (cc1[2] + cc2[2]) * 0.19 + (cc3[2] + cc4[2]) * 0.12,
        ];
        let pr = p0 * 0.44 + (p1 + p2) * 0.17 + (p3 + p4) * 0.11;
        let sf = s0 * 0.44 + (s1 + s2) * 0.17 + (s3 + s4) * 0.11;
        (cc, pr, sf)
    };

    let (cc, pr, sf) = if ft <= 1e-4 || std::ptr::eq(kf0, kf1) {
        sample_aniso(kf0, u_warped)
    } else {
        let adv_scale = (cell_arc * 0.95 * (w_spd / 14.0).clamp(0.15, 1.35) as f64).min(0.085);
        let u0 = (u_warped - w_dir * (ft as f64 * adv_scale)).normalize();
        let u1 = (u_warped + w_dir * ((1.0 - ft) as f64 * adv_scale)).normalize();
        let (c0, p0, s0) = sample_aniso(kf0, u0);
        let (c1, p1, s1) = sample_aniso(kf1, u1);
        let st = ft * ft * (3.0 - 2.0 * ft);
        let omt = 1.0 - st;
        (
            [
                c0[0] * omt + c1[0] * st,
                c0[1] * omt + c1[1] * st,
                c0[2] * omt + c1[2] * st,
            ],
            p0 * omt + p1 * st,
            s0 * omt + s1 * st,
        )
    };

    base_s.cloud_cover = cc;
    base_s.precip_mm_day = pr;
    base_s.snow_frac = sf;
    base_s
}

/// Satellite-grade wind-sheared 3-layer cloud & storm compositor (NOAA GOES / Himawari aesthetic).
/// Replaces discrete dot stamping with continuous domain-warped FBM filaments aligned to real winds!
#[allow(clippy::too_many_arguments)]
#[inline]
fn shade_satellite_clouds(
    base: [u8; 3],
    unit: DVec3,
    s: InstantWeatherSample,
    drift_phase: f32,
    sky_only: bool,
    is_land: bool,
) -> [u8; 3] {
    let mut col = if sky_only {
        if is_land { [32, 39, 48] } else { [14, 24, 42] }
    } else {
        base
    };

    let low_c = s.cloud_cover[0];
    let mid_c = s.cloud_cover[1];
    let high_c = s.cloud_cover[2];
    if low_c < 0.01 && mid_c < 0.01 && high_c < 0.01 && s.precip_mm_day < 0.4 {
        return col;
    }

    // Local spherical tangent basis matching mesh.rs (TRUE EAST = unit × ref_up, TRUE NORTH = east × unit)
    let ref_up = if unit.y.abs() < 0.985 { DVec3::Y } else { DVec3::X };
    let east = unit.cross(ref_up).normalize();
    let north = east.cross(unit).normalize();

    let wl_spd = (s.wind_lower[0] * s.wind_lower[0] + s.wind_lower[1] * s.wind_lower[1]).sqrt();
    let w1_dir = if wl_spd > 0.25 {
        east * (s.wind_lower[0] / wl_spd) as f64 + north * (s.wind_lower[1] / wl_spd) as f64
    } else {
        east
    };
    let wu_spd = (s.wind_upper[0] * s.wind_upper[0] + s.wind_upper[1] * s.wind_upper[1]).sqrt();
    let w2_dir = if wu_spd > 0.5 {
        east * (s.wind_upper[0] / wu_spd) as f64 + north * (s.wind_upper[1] / wu_spd) as f64
    } else {
        w1_dir
    };

    // Advect coordinates smoothly along local wind + subtle swirl warp for realistic comma-front texture
    let adv1 = (drift_phase * 0.22 * (wl_spd / 12.0).clamp(0.35, 1.8)) as f64;
    let p1 = unit - w1_dir * adv1;
    let wx = (cloud_fbm_3d(p1.x as f32 * 5.2, p1.y as f32 * 5.2, p1.z as f32 * 5.2) - 0.5) * 0.42;
    let wy = (cloud_fbm_3d(
        p1.x as f32 * 5.2 + 9.4,
        p1.y as f32 * 5.2 - 3.8,
        p1.z as f32 * 5.2 + 6.1,
    ) - 0.5)
        * 0.42;
    let p_warped = p1 + east * wx as f64 + north * wy as f64;

    // 1. Low Marine Stratus / Cellular Stratocumulus Deck (smooth Hermite fade prevents rim popping!)
    if low_c > 0.015 {
        let n_low = cloud_fbm_3d(
            p_warped.x as f32 * 11.5,
            p_warped.y as f32 * 11.5,
            p_warped.z as f32 * 11.5,
        );
        let env_l = smoothstep_f32(0.02, 0.28, low_c);
        let a_low = ((low_c * 1.25 - 0.28 + (n_low - 0.48) * 0.72) * env_l).clamp(0.0, 0.74);
        if a_low > 0.005 {
            let tint = if sky_only { [148, 182, 206] } else { [214, 224, 236] };
            col = lerp_rgb_u8(col, tint, a_low);
        }
    }

    // 2. Mid Cumulus, Frontal Comma Bands & Orographic Caps (FBM-modulated even inside heavy equatorial rain cores!)
    let raw_rain_cov = (s.precip_mm_day / 16.0).clamp(0.0, 0.78);
    let m_cov_probe = mid_c.max(raw_rain_cov);
    if m_cov_probe > 0.015 {
        let n_mid = cloud_fbm_3d(
            (p_warped.x * 8.6 + w1_dir.x * 0.16) as f32,
            (p_warped.y * 8.6 + w1_dir.y * 0.16) as f32,
            (p_warped.z * 8.6 + w1_dir.z * 0.16) as f32,
        );
        // Modulate rain contribution with 3D FBM so intense equatorial showers stay fluffy instead of solid hexagons!
        let m_cov = mid_c.max(raw_rain_cov * (0.48 + 0.72 * n_mid));
        let env_m = smoothstep_f32(0.02, 0.28, m_cov);
        let a_mid = ((m_cov * 1.24 - 0.22 + (n_mid - 0.46) * 0.84) * env_m).clamp(0.0, 0.90);
        if a_mid > 0.005 {
            if !sky_only {
                let sh = 1.0 - a_mid * 0.18;
                col = [
                    (col[0] as f32 * sh) as u8,
                    (col[1] as f32 * sh) as u8,
                    (col[2] as f32 * sh) as u8,
                ];
            }
            let mut mid_col = lerp_rgb_u8([218, 226, 238], [250, 252, 255], (n_mid * 1.4).clamp(0.0, 1.0));
            if s.precip_mm_day > 1.4 {
                let rain_fbm = smoothstep_f32(0.24, 0.78, n_mid);
                let storm_t = (((s.precip_mm_day - 1.4) / 16.0).clamp(0.0, 0.62) * (0.35 + 0.65 * rain_fbm))
                    .clamp(0.0, 0.62);
                let storm_tint = if s.snow_frac > 0.55 {
                    [202, 238, 255]
                } else if sky_only {
                    [66, 142, 236]
                } else {
                    [92, 136, 198]
                };
                mid_col = lerp_rgb_u8(mid_col, storm_tint, storm_t);
            }
            col = lerp_rgb_u8(col, mid_col, a_mid);
        }
    }

    // 3. High Cirrus Anvils & Jet-Stream Filaments (continuous 3D flow-warped wisps — zero meridian smears!)
    if high_c > 0.015 {
        let adv2 = (drift_phase * 0.34 * (wu_spd / 25.0).clamp(0.4, 2.2)) as f64;
        let p2 = (unit - w2_dir * adv2).normalize();
        let cw = (cloud_fbm_3d(
            p2.x as f32 * 5.8 + 19.3,
            p2.y as f32 * 5.8 - 11.7,
            p2.z as f32 * 5.8 + 7.4,
        ) - 0.5)
            * 0.24;
        let p_ci = p2 + w2_dir * cw as f64;
        let n_hi = cloud_fbm_3d(
            p_ci.x as f32 * 10.5 + 31.0,
            p_ci.y as f32 * 10.5 - 17.0,
            p_ci.z as f32 * 10.5 + 11.0,
        );
        let env_h = smoothstep_f32(0.02, 0.28, high_c);
        let a_hi = ((high_c * 1.22 - 0.30 + (n_hi - 0.48) * 0.72) * env_h).clamp(0.0, 0.68);
        if a_hi > 0.005 {
            let hi_col = if sky_only { [214, 224, 255] } else { [240, 246, 255] };
            col = lerp_rgb_u8(col, hi_col, a_hi);
        }
    }

    col
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shade_weather_overlay(
    ov: MapOverlay,
    base: [u8; 3],
    is_land: bool,
    unit: DVec3,
    s: InstantWeatherSample,
    p_base_hpa: f32,
    drift_phase: f32,
    show_clouds: bool,
    show_snow_and_ice: bool,
) -> [u8; 3] {
    match ov {
        MapOverlay::WeatherComposite => {
            let surf = if show_snow_and_ice {
                blend_cryosphere_rgb(base, is_land, s)
            } else {
                base
            };
            if show_clouds {
                shade_satellite_clouds(surf, unit, s, drift_phase, false, is_land)
            } else {
                surf
            }
        }
        MapOverlay::CloudCover => shade_satellite_clouds(base, unit, s, drift_phase, true, is_land),
        MapOverlay::AirTemperature => air_temp_rgb(s.air_temp_c),
        MapOverlay::SeaTemperatureAndCurrents => {
            let col = sst_rgb(s.sea_temp_c, is_land);
            if !is_land && show_snow_and_ice && s.sea_ice_m > 0.08 {
                let ice_t = ((s.sea_ice_m - 0.08) / 1.4).clamp(0.0, 0.90);
                lerp_rgb_u8(col, [224, 242, 255], ice_t)
            } else {
                col
            }
        }
        MapOverlay::Precipitation => precip_rgb(s.precip_mm_day, s.snow_frac),
        MapOverlay::SurfacePressureAndWinds => pressure_rgb(s.pressure_hpa, p_base_hpa),
        MapOverlay::UpperJetStreams => wind_speed_rgb(s.wind_speed_upper(), 58.0),
        MapOverlay::VerticalAirMotion => vertical_w_rgb(s.vertical_w),
        MapOverlay::SnowAndSeaIce => cryosphere_overlay_rgb(is_land, s),
        _ => base,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlowLayer {
    LowerWind,
    UpperJets,
    Ocean,
}

/// Draws dense `earth.nullschool.net`-style silky flowing RK2 streamlines with smooth speed-colored
/// tapered trails. Samples onto a fast smoothed 128×64 velocity field so 1,800+ long trails render
/// at 60 FPS with zero 1-cell hairpin kinks!
fn draw_flow_streamlines_2d(
    painter: &egui::Painter,
    map_rect: Rect,
    state: &WorldState,
    clim: &AnnualClimate,
    year_frac: f64,
    phase: f32,
    layer: FlowLayer,
) {
    let projection = state.projection_2d;
    const GW: usize = 128;
    const GH: usize = 64;
    let (kf0, kf1, ft) = clim.resolve_frame_pair(year_frac);
    let use_live_wind = state.overlay == MapOverlay::LiveWeatherAwx && layer == FlowLayer::LowerWind;
    let rt_opt = state.live_awx_runtime.as_ref();
    let day_h = rt_opt
        .map(|r| r.manifest.day_length_hours)
        .unwrap_or(state.planet.day_length_hours)
        .max(1.0);
    let sim_day = if state.live_awx_playing || rt_opt.is_some() {
        state.live_awx_sim_day
    } else {
        clim.day_at_phase(state.preview_year_frac)
    };
    let utc_hr = state.preview_day_frac * day_h;
    let seed = state.live_weather_seed;
    let markov = &state.awx_export_opts.markov_params;
    let storm_snap = &state.live_storm_snapshot;

    // 1. Sample velocity onto a lightweight 128×64 equirectangular grid + 1 gentle spherical smoothing pass
    let mut raw_u = vec![0.0_f32; GW * GH];
    let mut raw_v = vec![0.0_f32; GW * GH];
    let mut ocean_ok = vec![true; GW * GH];
    for gy in 0..GH {
        let v_t = (gy as f64 + 0.5) / GH as f64;
        let lat = (0.5 - v_t) * PI;
        let lat_deg = lat.to_degrees();
        for gx in 0..GW {
            let u_t = (gx as f64 + 0.5) / GW as f64;
            let lon = (u_t - 0.5) * TAU;
            let pt = unit_from_lat_lon(lat, lon);
            let idx = gy * GW + gx;
            if layer == FlowLayer::Ocean {
                let cell = clim.sim_mesh.locate_cell(pt);
                if clim.sim_land_mask[cell] {
                    ocean_ok[idx] = false;
                    continue;
                }
            }
            if use_live_wind {
                let lon_deg = lon.to_degrees();
                let ls = if let Some(rt) = rt_opt {
                    rt.sample_live_fast_with_storms(
                        Some(storm_snap),
                        lat_deg,
                        lon_deg,
                        sim_day,
                        utc_hr,
                        seed,
                    )
                } else {
                    AwxWeatherRuntime::sample_live_fast_from_annual_with_orbit(
                        &state.planet,
                        Some(&state.orbit),
                        clim,
                        markov,
                        Some(storm_snap),
                        lat_deg,
                        lon_deg,
                        sim_day,
                        utc_hr,
                        seed,
                    )
                };
                raw_u[idx] = ls.wind_u;
                raw_v[idx] = ls.wind_v;
            } else {
                let s = clim.sample_pair_unit(&kf0, &kf1, ft, pt);
                let vel = match layer {
                    FlowLayer::LowerWind => s.wind_lower,
                    FlowLayer::UpperJets => s.wind_upper,
                    FlowLayer::Ocean => s.ocean_vel,
                };
                raw_u[idx] = vel[0];
                raw_v[idx] = vel[1];
            }
        }
    }

    let mut vel_u = raw_u.clone();
    let mut vel_v = raw_v.clone();
    for gy in 0..GH {
        let ym = gy.saturating_sub(1);
        let yp = (gy + 1).min(GH - 1);
        for gx in 0..GW {
            let idx = gy * GW + gx;
            if !ocean_ok[idx] {
                continue;
            }
            let xm = (gx + GW - 1) % GW;
            let xp = (gx + 1) % GW;
            let nbs = [gy * GW + xm, gy * GW + xp, ym * GW + gx, yp * GW + gx];
            let mut su = raw_u[idx] * 2.0;
            let mut sv = raw_v[idx] * 2.0;
            let mut w = 2.0_f32;
            for &ni in &nbs {
                if ocean_ok[ni] {
                    su += raw_u[ni];
                    sv += raw_v[ni];
                    w += 1.0;
                }
            }
            vel_u[idx] = su / w;
            vel_v[idx] = sv / w;
        }
    }

    // O(1) bilinear velocity sampling on the smoothed spherical grid!
    let sample_vel = |pt: DVec3| -> Option<([f32; 2], f32)> {
        let (lat, lon) = lat_lon_from_unit(pt);
        let fx = ((lon / TAU + 0.5).rem_euclid(1.0) * GW as f64) - 0.5;
        let fy = ((0.5 - lat / PI).clamp(0.0, 0.9999) * GH as f64) - 0.5;
        let x0 = (fx.floor() as isize).rem_euclid(GW as isize) as usize;
        let x1 = (x0 + 1) % GW;
        let y0 = (fy.floor().max(0.0) as usize).min(GH - 1);
        let y1 = (y0 + 1).min(GH - 1);
        let tx = (fx - fx.floor()) as f32;
        let ty = (fy - fy.floor()).clamp(0.0, 1.0) as f32;

        let i00 = y0 * GW + x0;
        let i10 = y0 * GW + x1;
        let i01 = y1 * GW + x0;
        let i11 = y1 * GW + x1;
        if layer == FlowLayer::Ocean && (!ocean_ok[i00] && !ocean_ok[i10] && !ocean_ok[i01] && !ocean_ok[i11]) {
            return None;
        }
        let u0 = vel_u[i00] * (1.0 - tx) + vel_u[i10] * tx;
        let u1 = vel_u[i01] * (1.0 - tx) + vel_u[i11] * tx;
        let v0 = vel_v[i00] * (1.0 - tx) + vel_v[i10] * tx;
        let v1 = vel_v[i01] * (1.0 - tx) + vel_v[i11] * tx;
        let u = u0 * (1.0 - ty) + u1 * ty;
        let v = v0 * (1.0 - ty) + v1 * ty;
        let spd = u.hypot(v);
        Some(([u, v], spd))
    };

    let advance_unit = |pt: DVec3, vel: [f32; 2], spd: f32, arc: f64| -> DVec3 {
        let ref_up = if pt.y.abs() < 0.985 { DVec3::Y } else { DVec3::X };
        let east = pt.cross(ref_up).normalize();
        let north = east.cross(pt).normalize();
        let dir = (east * vel[0] as f64 + north * vel[1] as f64) / spd.max(1e-5) as f64;
        (pt * arc.cos() + dir * arc.sin()).normalize()
    };

    // Dense flowing stream field (1,500–2,048 smooth ribbons!)
    let (nx, ny) = match layer {
        FlowLayer::Ocean => (56usize, 28usize),
        FlowLayer::LowerWind => (60usize, 30usize),
        FlowLayer::UpperJets => (52usize, 26usize),
    };
    let jump_thresh = map_rect.width() * 0.25;
    let total_steps = match layer {
        FlowLayer::Ocean => 24usize,
        FlowLayer::LowerWind => 24usize,
        FlowLayer::UpperJets => 28usize,
    };
    let tail_len = 14usize;
    let min_spd = match layer {
        FlowLayer::Ocean => 0.04,
        FlowLayer::LowerWind => 1.0,
        FlowLayer::UpperJets => 5.0,
    };

    let mut path_pts: Vec<(Pos2, f32)> = Vec::with_capacity(total_steps);

    for iy in 0..ny {
        for ix in 0..nx {
            let h1 = (((ix * 73 + iy * 197 + ix * iy * 13) % 997) as f64) / 997.0;
            let h2 = (((ix * 151 + iy * 89 + iy * 31) % 991) as f64) / 991.0;
            let lat_deg = -78.0 + ((iy as f64 + 0.12 + 0.76 * h2) / ny as f64) * 156.0;
            let lon_deg = -180.0 + ((ix as f64 + 0.12 + 0.76 * h1) / nx as f64) * 360.0;
            let mut p = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());

            // Trace a long coherent streamline first, then slide a glowing comet window along it smoothly!
            path_pts.clear();
            for _ in 0..total_steps {
                let Some((v1, spd1)) = sample_vel(p) else {
                    break;
                };
                if spd1 < min_spd * 0.6 {
                    break;
                }
                path_pts.push((unit_to_screen_2d(p, map_rect, projection), spd1));

                let step_arc = match layer {
                    FlowLayer::Ocean => (0.0055 + 0.0075 * (spd1 / 0.85).min(1.8)) as f64,
                    FlowLayer::LowerWind => (0.0065 + 0.0090 * (spd1 / 14.0).min(1.8)) as f64,
                    FlowLayer::UpperJets => (0.0085 + 0.0115 * (spd1 / 40.0).min(1.8)) as f64,
                };
                let p_mid = advance_unit(p, v1, spd1, step_arc * 0.5);
                if let Some((v2, spd2)) = sample_vel(p_mid) {
                    if spd2 > min_spd * 0.45 {
                        p = advance_unit(p, v2, spd2, step_arc);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            if path_pts.len() < 4 {
                continue;
            }

            // Sliding glowing comet pulse glides seamlessly along the traced curve from start -> end!
            let anim = (phase + h1 as f32).fract();
            let head_f = anim * (path_pts.len() as f32 + tail_len as f32 * 0.5);
            let life_alpha = (anim * std::f32::consts::PI).sin().clamp(0.18, 1.0);

            for si in 0..(path_pts.len() - 1) {
                let (p0, _) = path_pts[si];
                let (p1, spd) = path_pts[si + 1];
                if (p1.x - p0.x).abs() > jump_thresh {
                    continue;
                }
                let seg_pos = si as f32 + 1.0;
                let dist_behind = head_f - seg_pos;
                if dist_behind < 0.0 || dist_behind > tail_len as f32 {
                    continue;
                }
                let t = 1.0 - (dist_behind / tail_len as f32); // 0 = faint tail, 1 = crisp glowing head
                let fade = (t * t) * life_alpha;
                let (col, width) = match layer {
                    FlowLayer::Ocean => {
                        let k = (spd / 0.85).clamp(0.15, 1.0);
                        (
                            Color32::from_rgba_unmultiplied(
                                (76.0 + 168.0 * k) as u8,
                                (220.0 + 35.0 * k) as u8,
                                255,
                                (fade * (145.0 + 100.0 * k)) as u8,
                            ),
                            0.65 + t * (0.95 + 0.75 * k),
                        )
                    }
                    FlowLayer::LowerWind => {
                        // Crisp bright cyan-white -> golden-white streaks as wind speed rises
                        let k = (spd / 20.0).clamp(0.15, 1.0);
                        let r = (210.0 + 45.0 * k) as u8;
                        let g = (242.0 - 12.0 * k) as u8;
                        let b = (255.0 - 45.0 * k * k) as u8;
                        (
                            Color32::from_rgba_unmultiplied(r, g, b, (fade * (120.0 + 115.0 * k)) as u8),
                            0.55 + t * (0.80 + 0.55 * k),
                        )
                    }
                    FlowLayer::UpperJets => {
                        // earth.nullschool.net jet-stream palette: emerald -> gold -> magenta -> bright white core!
                        let k = (spd / 48.0).clamp(0.0, 1.0);
                        let (r, g, b) = if k < 0.35 {
                            let f = k / 0.35;
                            ((90.0 + 165.0 * f) as u8, (235.0 - 15.0 * f) as u8, (180.0 - 110.0 * f) as u8)
                        } else if k < 0.72 {
                            let f = (k - 0.35) / 0.37;
                            (255, (220.0 - 140.0 * f) as u8, (70.0 + 165.0 * f) as u8)
                        } else {
                            let f = (k - 0.72) / 0.28;
                            (255, (80.0 + 175.0 * f) as u8, (235.0 + 20.0 * f) as u8)
                        };
                        (
                            Color32::from_rgba_unmultiplied(r, g, b, (fade * (135.0 + 115.0 * k)) as u8),
                            0.65 + t * (1.05 + 0.85 * k),
                        )
                    }
                };
                painter.line_segment([p0, p1], Stroke::new(width, col));
            }
        }
    }
}

/// Renders Forced Updraft/Downdraft Zones and Forced Static/Dynamic Temperature Sources on the 2D map.
fn draw_climate_forcings_2d(painter: &egui::Painter, map_rect: Rect, state: &WorldState) {
    let r_km = state.planet.radius_km().max(1.0);
    let yr_days = state.planet.year_length_earth_days;

    for zone in &state.climate_cfg.vertical_zones {
        if !zone.enabled {
            continue;
        }
        let pos = unit_to_screen_2d(zone.center_unit, map_rect, state.projection_2d);
        let col = match zone.direction {
            VerticalForcingDir::Updraft => Color32::from_rgb(76, 224, 255),
            VerticalForcingDir::Downdraft => Color32::from_rgb(255, 168, 72),
        };
        let rad_px = ((zone.radius_km / r_km) / PI) as f32 * map_rect.height();
        painter.circle_stroke(
            pos,
            rad_px.clamp(8.0, 120.0),
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 165)),
        );
        painter.circle_filled(pos, 5.5, col);
        let sym = match zone.direction {
            VerticalForcingDir::Updraft => {
                if zone.swirl_override_rad_s.is_some() {
                    "↑🌀"
                } else {
                    "↑"
                }
            }
            VerticalForcingDir::Downdraft => {
                if zone.swirl_override_rad_s.is_some() {
                    "↓🌀"
                } else {
                    "↓"
                }
            }
        };
        painter.text(
            pos + Vec2::new(8.0, -7.0),
            egui::Align2::LEFT_TOP,
            format!("{sym} {}", zone.name),
            egui::FontId::proportional(10.5),
            col,
        );
    }

    for src in &state.climate_cfg.temp_sources {
        if !src.enabled {
            continue;
        }
        let pos = unit_to_screen_2d(src.center_unit, map_rect, state.projection_2d);
        let cur_t = evaluate_temp_source_c(
            src,
            state.preview_year_frac,
            yr_days,
            state.climate_sim_cfg.multi_year_offset,
        );
        let col = if cur_t >= 18.0 {
            Color32::from_rgb(255, 108, 86)
        } else if cur_t <= 2.0 {
            Color32::from_rgb(112, 198, 255)
        } else {
            Color32::from_rgb(245, 212, 108)
        };
        let rad_px = ((src.radius_km / r_km) / PI) as f32 * map_rect.height();
        painter.circle_stroke(
            pos,
            rad_px.clamp(8.0, 120.0),
            Stroke::new(1.4, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 155)),
        );
        painter.rect_filled(
            Rect::from_center_size(pos, Vec2::splat(8.0)),
            CornerRadius::same(2),
            col,
        );
        let layer_tag = match src.layer {
            TempSourceLayer::Surface => "Surf",
            TempSourceLayer::Air => "Air",
            TempSourceLayer::Sea => "Sea",
        };
        painter.text(
            pos + Vec2::new(8.0, -7.0),
            egui::Align2::LEFT_TOP,
            format!("{} [{layer_tag} {:+.0}°C]", src.name, cur_t),
            egui::FontId::proportional(10.5),
            col,
        );
    }

    let jump_thresh = map_rect.width() * 0.30;

    // Forced Jet Streams (glowing directional ribbons + arrowheads!)
    let draw_ribbon = |pts: &[DVec3], closed: bool, col: Color32, width_px: f32, label: Option<&str>| {
        if pts.len() < 2 {
            return;
        }
        let seg_cnt = if closed && pts.len() >= 3 { pts.len() } else { pts.len() - 1 };
        let glow = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 64);
        for s in 0..seg_cnt {
            let a = pts[s].normalize();
            let b = pts[(s + 1) % pts.len()].normalize();
            // Subdivide long geodesic arcs smoothly into 6 screen steps
            let mut prev = unit_to_screen_2d(a, map_rect, state.projection_2d);
            for k in 1..=6 {
                let t = k as f64 / 6.0;
                let u = (a * (1.0 - t) + b * t).normalize();
                let cur = unit_to_screen_2d(u, map_rect, state.projection_2d);
                if (cur.x - prev.x).abs() <= jump_thresh {
                    painter.line_segment([prev, cur], Stroke::new(width_px.clamp(3.0, 14.0), glow));
                    painter.line_segment([prev, cur], Stroke::new(2.1, col));
                    if k == 3 {
                        let d = cur - prev;
                        let len = d.length();
                        if len > 2.0 {
                            let dir = d / len;
                            let perp = Vec2::new(-dir.y, dir.x);
                            let mid = prev.lerp(cur, 0.5);
                            painter.line_segment([mid, mid - dir * 7.0 + perp * 4.5], Stroke::new(1.8, col));
                            painter.line_segment([mid, mid - dir * 7.0 - perp * 4.5], Stroke::new(1.8, col));
                        }
                    }
                }
                prev = cur;
            }
        }
        for &wp in pts {
            let sp = unit_to_screen_2d(wp.normalize(), map_rect, state.projection_2d);
            painter.circle_filled(sp, 3.2, col);
        }
        if let Some(txt) = label {
            let p0 = unit_to_screen_2d(pts[0].normalize(), map_rect, state.projection_2d);
            painter.text(
                p0 + Vec2::new(7.0, -9.0),
                egui::Align2::LEFT_TOP,
                txt,
                egui::FontId::proportional(10.5),
                col,
            );
        }
    };

    for jet in &state.climate_cfg.jet_streams {
        if !jet.enabled || jet.waypoints.len() < 2 {
            continue;
        }
        let col = match jet.layer {
            WindForcingLayer::SurfaceLower => Color32::from_rgb(102, 236, 255),
            WindForcingLayer::UpperJet => Color32::from_rgb(248, 128, 255),
            WindForcingLayer::FullColumn => Color32::from_rgb(255, 198, 92),
            WindForcingLayer::OceanCurrent => Color32::from_rgb(64, 232, 182),
        };
        let w_px = ((jet.width_km / r_km) / PI) as f32 * map_rect.height() * 0.55;
        let mode_tag = if jet.mode == WindForcingMode::HardOverride { "OVR" } else { "ADD" };
        let coup_tag = if jet.ocean_coupling == OceanForcingCoupling::Decoupled { "Decoup" } else { "Coup" };
        let lbl = format!("➤ {} [{} {:.1}m/s {mode_tag}/{coup_tag}]", jet.name, jet.layer.short_tag(), jet.speed_ms);
        draw_ribbon(&jet.waypoints, jet.closed_loop, col, w_px, Some(&lbl));
    }

    // Live in-progress Jet Stream draft preview!
    if !state.jet_draft_points.is_empty() {
        let draft_col = Color32::from_rgb(255, 240, 120);
        if state.jet_draft_points.len() == 1 {
            let p0 = unit_to_screen_2d(state.jet_draft_points[0], map_rect, state.projection_2d);
            painter.circle_filled(p0, 4.5, draft_col);
            painter.circle_stroke(p0, 8.0, Stroke::new(1.4, draft_col));
        } else {
            draw_ribbon(&state.jet_draft_points, state.jet_draft_closed, draft_col, 6.0, Some("Draft Jet (Enter/Finish)"));
        }
    }

    // Standalone Forced Swirl Vortices (calm eye + eyewall ring + animated CW/CCW spiral arcs!)
    for sw in &state.climate_cfg.swirl_vortices {
        if !sw.enabled {
            continue;
        }
        let pos = unit_to_screen_2d(sw.center_unit, map_rect, state.projection_2d);
        let col = match sw.layer {
            WindForcingLayer::SurfaceLower => Color32::from_rgb(96, 224, 255),
            WindForcingLayer::UpperJet => Color32::from_rgb(245, 126, 255),
            WindForcingLayer::FullColumn => Color32::from_rgb(255, 186, 86),
            WindForcingLayer::OceanCurrent => Color32::from_rgb(64, 242, 198),
        };
        let rad_px = (((sw.radius_km / r_km) / PI) as f32 * map_rect.height()).clamp(12.0, 130.0);
        let eye_px = (rad_px * sw.eyewall_ratio.clamp(0.12, 0.75)).max(4.0);
        painter.circle_stroke(
            pos,
            rad_px,
            Stroke::new(1.3, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 145)),
        );
        painter.circle_stroke(pos, eye_px, Stroke::new(1.8, col));

        // 3 animated curved spiral arms showing exact CW (-) vs CCW (+) rotation!
        let spin_sign = if sw.peak_speed_ms >= 0.0 { -1.0_f32 } else { 1.0_f32 }; // screen Y-down -> CCW is -angle
        let phase_ang = state.streamline_phase * std::f32::consts::TAU * spin_sign;
        for arm in 0..3 {
            let base_a = phase_ang + (arm as f32) * (std::f32::consts::TAU / 3.0);
            let mut pts = Vec::with_capacity(8);
            for k in 0..8 {
                let t = k as f32 / 7.0;
                let r = eye_px + (rad_px - eye_px) * t;
                let a = base_a + spin_sign * t * 1.15;
                pts.push(pos + Vec2::new(a.cos() * r, a.sin() * r));
            }
            painter.add(egui::Shape::line(
                pts,
                Stroke::new(1.6, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 210)),
            ));
        }
        let dir_lbl = if sw.peak_speed_ms >= 0.0 { "CCW" } else { "CW" };
        painter.text(
            pos + Vec2::new(rad_px * 0.45 + 6.0, -7.0),
            egui::Align2::LEFT_TOP,
            format!("🌀 {} [{} {:.1}m/s {dir_lbl}]", sw.name, sw.layer.short_tag(), sw.peak_speed_ms.abs()),
            egui::FontId::proportional(10.5),
            col,
        );
    }
}

/// Shades a single pixel for `MapOverlay::LiveWeatherAwx` (Doppler radar / diurnal temp / gusts).
#[inline]
fn shade_live_awx_pixel(
    base: [u8; 3],
    is_land: bool,
    ls: AwxLiveSampleFast,
    mode: LiveAwxMapMode,
    show_snow_and_ice: bool,
) -> [u8; 3] {
    let radar_color = |p_hr: f32, snow_frac: f32| -> Option<([u8; 3], f32)> {
        if p_hr < 0.08 {
            return None;
        }
        if snow_frac > 0.55 {
            let k = ((p_hr - 0.08) / 2.2).clamp(0.0, 1.0);
            let col = [
                (118.0 + 132.0 * k) as u8,
                (226.0 + 26.0 * k) as u8,
                255,
            ];
            Some((col, (0.45 + 0.50 * k).clamp(0.0, 0.95)))
        } else {
            // Classic Doppler radar ramp: emerald -> yellow -> orange -> severe crimson/magenta!
            let k = ((p_hr - 0.08) / 4.0).clamp(0.0, 1.0);
            let col = if k < 0.35 {
                let f = k / 0.35;
                [(48.0 + 196.0 * f) as u8, (206.0 + 18.0 * f) as u8, (112.0 - 62.0 * f) as u8]
            } else if k < 0.72 {
                let f = (k - 0.35) / 0.37;
                [248, (220.0 - 118.0 * f) as u8, (50.0 - 10.0 * f) as u8]
            } else {
                let f = (k - 0.72) / 0.28;
                [246, (102.0 - 44.0 * f) as u8, (40.0 + 115.0 * f) as u8]
            };
            Some((col, (0.42 + 0.55 * k).clamp(0.0, 0.96)))
        }
    };

    match mode {
        LiveAwxMapMode::CompositeRadar => {
            let mut rgb = base;
            if show_snow_and_ice {
                if !is_land && ls.sea_ice_m > 0.08 {
                    let t = ((ls.sea_ice_m - 0.08) / 1.5).clamp(0.0, 0.85);
                    rgb = lerp_rgb_u8(rgb, [218, 238, 252], t);
                } else if is_land && ls.snow_depth_m > 0.04 {
                    let t = ((ls.snow_depth_m - 0.04) / 0.55).clamp(0.0, 0.88);
                    rgb = lerp_rgb_u8(rgb, [238, 244, 250], t);
                }
            }
            if ls.cloud > 0.14 {
                let ca = ((ls.cloud - 0.14) / 0.86).powf(1.25).clamp(0.0, 0.80);
                rgb = lerp_rgb_u8(rgb, [236, 242, 252], ca);
            }
            if let Some((rc, ra)) = radar_color(ls.precip_mm_hr, ls.snow_frac) {
                rgb = lerp_rgb_u8(rgb, rc, ra);
            }
            rgb
        }
        LiveAwxMapMode::LiveTempDiurnal => air_temp_rgb(ls.temp_c),
        LiveAwxMapMode::LivePrecipStorms => {
            let bg = if is_land { [32, 42, 46] } else { [14, 22, 36] };
            let mut rgb = lerp_rgb_u8(bg, [76, 92, 114], (ls.cloud * 0.45).clamp(0.0, 0.45));
            if let Some((rc, ra)) = radar_color(ls.precip_mm_hr, ls.snow_frac) {
                rgb = lerp_rgb_u8(rgb, rc, ra.max(0.55));
            }
            rgb
        }
        LiveAwxMapMode::LiveWindGusts => wind_speed_rgb(ls.wind_gust_ms, 34.0),
    }
}

#[inline]
fn daylight_heatmap_rgb(frac: f32) -> [u8; 3] {
    let t = frac.clamp(0.0, 1.0);
    if t < 0.25 {
        let f = t / 0.25;
        [(14.0 + 18.0 * f) as u8, (20.0 + 48.0 * f) as u8, (58.0 + 82.0 * f) as u8]
    } else if t < 0.55 {
        let f = (t - 0.25) / 0.30;
        [(32.0 + 46.0 * f) as u8, (68.0 + 110.0 * f) as u8, (140.0 + 38.0 * f) as u8]
    } else if t < 0.85 {
        let f = (t - 0.55) / 0.30;
        [(78.0 + 162.0 * f) as u8, (178.0 + 24.0 * f) as u8, (178.0 - 110.0 * f) as u8]
    } else {
        let f = (t - 0.85) / 0.15;
        [(240.0 + 15.0 * f) as u8, (202.0 + 46.0 * f) as u8, (68.0 + 122.0 * f) as u8]
    }
}

#[inline]
fn insolation_heatmap_rgb(norm: f32) -> [u8; 3] {
    let t = norm.clamp(0.0, 1.0);
    if t < 0.33 {
        let f = t / 0.33;
        [(14.0 + 78.0 * f) as u8, (18.0 + 20.0 * f) as u8, (46.0 + 96.0 * f) as u8]
    } else if t < 0.66 {
        let f = (t - 0.33) / 0.33;
        [(92.0 + 144.0 * f) as u8, (38.0 + 82.0 * f) as u8, (142.0 - 94.0 * f) as u8]
    } else {
        let f = (t - 0.66) / 0.34;
        [(236.0 + 19.0 * f) as u8, (120.0 + 126.0 * f) as u8, (48.0 + 132.0 * f) as u8]
    }
}

#[inline]
fn ring_loss_heatmap_rgb(loss: f32, is_land: bool) -> [u8; 3] {
    let t = loss.clamp(0.0, 1.0);
    if t < 0.02 {
        return if is_land { [56, 72, 66] } else { [24, 38, 58] };
    }
    if t < 0.5 {
        let f = t / 0.5;
        [(72.0 + 166.0 * f) as u8, (64.0 + 92.0 * f) as u8, (88.0 - 48.0 * f) as u8]
    } else {
        let f = (t - 0.5) / 0.5;
        [(238.0 - 28.0 * f) as u8, (156.0 - 118.0 * f) as u8, (40.0 + 72.0 * f) as u8]
    }
}

/// Renders pinned clickable Weather Station markers and labels onto the 2D map.
fn draw_weather_stations_2d(
    painter: &egui::Painter,
    map_rect: Rect,
    projection: Projection2D,
    stations: &[terranova_core::WeatherStation],
    selected_id: Option<u32>,
) {
    for st in stations {
        let pos = unit_to_screen_2d(st.pos_unit, map_rect, projection);
        let col = Color32::from_rgb(st.color_rgb[0], st.color_rgb[1], st.color_rgb[2]);
        let is_sel = selected_id == Some(st.id);
        if is_sel {
            painter.circle_stroke(pos, 10.0, Stroke::new(2.0, Color32::WHITE));
        }
        painter.circle_filled(pos, 5.0, col);
        painter.circle_stroke(pos, 5.0, Stroke::new(1.4, Color32::from_rgb(10, 14, 22)));
        painter.text(
            pos + Vec2::new(8.0, -7.0),
            egui::Align2::LEFT_TOP,
            &st.name,
            egui::FontId::proportional(if is_sel { 11.5 } else { 10.5 }),
            if is_sel { Color32::WHITE } else { col },
        );
    }
}

fn unit_to_screen_2d(u: DVec3, map_rect: Rect, projection: Projection2D) -> Pos2 {
    match projection {
        Projection2D::Equirectangular => {
            let (ut, vt) = uv_from_unit(u);
            Pos2::new(
                map_rect.left() + (ut as f32) * map_rect.width(),
                map_rect.top() + (vt as f32) * map_rect.height(),
            )
        }
        Projection2D::Mollweide => {
            let (lat, lon) = lat_lon_from_unit(u);
            let (nx, ny) = mollweide_forward(lat, lon);
            let ut = (nx * 0.5 + 0.5) as f32;
            let vt = (0.5 - ny * 0.5) as f32;
            Pos2::new(
                map_rect.left() + ut * map_rect.width(),
                map_rect.top() + vt * map_rect.height(),
            )
        }
    }
}

/// Renders Strahler-scaled seasonal river networks across the 2D map viewport.
/// Width and vividness respond live to `year_frac` seasonal discharge (monsoons & spring melt!).
#[allow(clippy::too_many_arguments)]
fn draw_rivers_2d(
    painter: &egui::Painter,
    map_rect: Rect,
    projection: Projection2D,
    mesh: &terranova_core::GeodesicMesh,
    hydro: &HydrologyState,
    year_frac: f64,
    prominent: bool,
    show_labels: bool,
) {
    let n = mesh.cell_count().min(hydro.flow_receiver.len());
    let jump_thresh = map_rect.width() * 0.30;
    let q_ref = (hydro.max_discharge_m3s * 0.10).max(400.0);
    let min_ord: u8 = if n > 120_000 && !prominent { 2 } else { 1 };

    for i in 0..n {
        let ord = hydro.strahler_order[i];
        if ord < min_ord {
            continue;
        }
        let r = hydro.flow_receiver[i];
        if r == u32::MAX || (r as usize) >= n {
            continue;
        }
        let ri = r as usize;
        if hydro.lake_id[i] != 0 && hydro.lake_id[i] == hydro.lake_id[ri] {
            continue;
        }
        let p0 = unit_to_screen_2d(mesh.pos_dvec3(i), map_rect, projection);
        let p1 = unit_to_screen_2d(mesh.pos_dvec3(ri), map_rect, projection);
        if (p1.x - p0.x).abs() > jump_thresh {
            continue;
        }
        let q_now = hydro.discharge_at_year_frac(i, year_frac);
        let q_ann = hydro.discharge_m3s[i].max(1.0);
        let season_mod = (q_now / q_ann).clamp(0.45, 1.55);
        let log_q = ((1.0 + q_now / q_ref).ln() / 2.6).clamp(0.0, 1.0);
        let base_w = 0.65 + (ord.saturating_sub(1) as f32) * 0.42 + log_q * 1.45;
        let width = (base_w * (0.82 + 0.18 * season_mod) * if prominent { 1.15 } else { 0.92 })
            .clamp(0.6, 4.4);
        let alpha = if prominent {
            (165.0 + 85.0 * log_q).clamp(150.0, 250.0) as u8
        } else {
            (130.0 + 100.0 * log_q).clamp(115.0, 232.0) as u8
        };
        let is_endo = hydro.basin_is_endorheic[i];
        let col = if is_endo {
            Color32::from_rgba_unmultiplied(74, 206, 206, alpha)
        } else {
            Color32::from_rgba_unmultiplied(
                (52.0 + 48.0 * log_q) as u8,
                (156.0 + 56.0 * log_q) as u8,
                252,
                alpha,
            )
        };
        painter.line_segment([p0, p1], Stroke::new(width, col));
    }

    // Optional crisp labels for top major Lakes & Exorheic River Mouths (never cluttered!)
    if show_labels {
        let font = egui::FontId::proportional(10.0);
        for lk in hydro.lakes.iter().take(6) {
            if lk.surface_area_km2 < 12_000.0 {
                continue;
            }
            let pos = unit_to_screen_2d(lk.center_unit, map_rect, projection);
            if !map_rect.contains(pos) {
                continue;
            }
            let (tag, col) = match lk.kind {
                LakeKind::FreshwaterExorheic => ("Fresh", Color32::from_rgb(138, 214, 255)),
                LakeKind::SalineEndorheic => ("Saline", Color32::from_rgb(112, 236, 224)),
                LakeKind::SaltFlatPlaya => ("Playa", Color32::from_rgb(236, 228, 198)),
                LakeKind::None => continue,
            };
            let lbl = if lk.surface_area_km2 >= 100_000.0 {
                format!("L{} {tag} ({:.0}k km²)", lk.id, lk.surface_area_km2 * 0.001)
            } else {
                format!("L{} {tag} ({:.1}k km²)", lk.id, lk.surface_area_km2 * 0.001)
            };
            let galley = painter.layout_no_wrap(lbl, font.clone(), col);
            let bg = Rect::from_min_size(
                pos + Vec2::new(-galley.size().x * 0.5 - 3.0, -galley.size().y * 0.5 - 1.5),
                galley.size() + Vec2::new(6.0, 3.0),
            );
            painter.rect_filled(bg, CornerRadius::same(3), Color32::from_rgba_unmultiplied(10, 16, 26, 185));
            painter.galley(bg.min + Vec2::new(3.0, 1.5), galley, col);
        }

        let mut shown_rivers = 0usize;
        for b in hydro.basins.iter() {
            if shown_rivers >= 5 {
                break;
            }
            if b.is_endorheic || b.total_discharge_m3s < 8_000.0 || b.outlet_cell >= n {
                continue;
            }
            let ord = hydro.strahler_order[b.outlet_cell];
            if ord < 3 {
                continue;
            }
            let pos = unit_to_screen_2d(mesh.pos_dvec3(b.outlet_cell), map_rect, projection);
            if !map_rect.contains(pos) {
                continue;
            }
            let col = Color32::from_rgb(176, 228, 255);
            let lbl = format!("R{} ({:.0}k m³/s • O{ord})", b.id, b.total_discharge_m3s * 0.001);
            let galley = painter.layout_no_wrap(lbl, font.clone(), col);
            let bg = Rect::from_min_size(
                pos + Vec2::new(4.0, -galley.size().y * 0.5 - 1.5),
                galley.size() + Vec2::new(6.0, 3.0),
            );
            painter.rect_filled(bg, CornerRadius::same(3), Color32::from_rgba_unmultiplied(10, 18, 30, 185));
            painter.galley(bg.min + Vec2::new(3.0, 1.5), galley, col);
            shown_rivers += 1;
        }
    }
}

/// Draws Euler-pole plate velocity arrows and stationary mantle hotspot markers on the 2D map.
fn draw_tectonic_vectors_2d(
    painter: &egui::Painter,
    map_rect: Rect,
    projection: Projection2D,
    tec: &TectonicState,
    radius_km: f64,
    selected_plate: Option<u16>,
) {
    // 1. Plate drift velocity arrows at each plate's centroid
    for pl in &tec.plates {
        let p = pl.seed_unit.normalize();
        let origin = unit_to_screen_2d(p, map_rect, projection);
        let speed_cm_yr = pl.speed_cm_per_yr(p, radius_km);
        let vel = pl.velocity_km_per_ma(p, radius_km);
        if vel.length_squared() < 1e-12 {
            continue;
        }
        let step_dir = vel.normalize();
        let p_tip = (p + step_dir * 0.08).normalize();
        let tip_raw = unit_to_screen_2d(p_tip, map_rect, projection);
        let dir2 = tip_raw - origin;
        if dir2.length() < 1.0 || dir2.length() > map_rect.width() * 0.35 {
            continue;
        }
        let len_px = (14.0 + speed_cm_yr as f32 * 4.2).clamp(14.0, 48.0);
        let unit2 = dir2.normalized();
        let tip = origin + unit2 * len_px;
        let perp = Vec2::new(-unit2.y, unit2.x);

        let is_sel = selected_plate == Some(pl.id);
        let col = if is_sel {
            Color32::from_rgb(255, 232, 96)
        } else {
            Color32::from_rgba_unmultiplied(238, 245, 255, 220)
        };
        let stroke = Stroke::new(if is_sel { 2.4 } else { 1.7 }, col);

        painter.circle_filled(origin, 3.0, col);
        painter.line_segment([origin, tip], stroke);
        painter.line_segment([tip, tip - unit2 * 7.0 + perp * 4.5], stroke);
        painter.line_segment([tip, tip - unit2 * 7.0 - perp * 4.5], stroke);
        painter.text(
            origin + Vec2::new(0.0, 8.0),
            egui::Align2::CENTER_TOP,
            format!("P{} ({:.1} cm/y)", pl.id, speed_cm_yr),
            egui::FontId::monospace(10.0),
            col,
        );
    }

    // 2. Stationary Mantle Hotspot markers
    for hs in &tec.hotspots {
        if !hs.enabled {
            continue;
        }
        let pos = unit_to_screen_2d(hs.pos_unit, map_rect, projection);
        painter.circle_stroke(
            pos,
            7.0,
            Stroke::new(1.8, Color32::from_rgb(255, 128, 48)),
        );
            painter.circle_filled(pos, 3.2, Color32::from_rgb(255, 210, 90));
    }
}

/// Renders active Live Weather (AWX) Tropical Cyclones, Frontal Lows, Storm Clusters,
/// storm track tails, spinning spiral eye glyphs, and golden Fujiwhara merger badges!
fn draw_live_storms_2d(painter: &egui::Painter, map_rect: Rect, state: &WorldState) {
    let jump_thresh = map_rect.width() * 0.35;
    let clip = map_rect;

    for st in &state.live_storm_snapshot.storms {
        if st.alpha < 0.08 {
            continue;
        }
        let a_u8 = (st.alpha * 235.0).round().clamp(24.0, 245.0) as u8;
        let (base_col, halo_col) = match st.kind {
            AwxStormKind::TropicalCyclone => (
                Color32::from_rgba_unmultiplied(255, 108, 86, a_u8),
                Color32::from_rgba_unmultiplied(255, 214, 102, a_u8),
            ),
            AwxStormKind::ExtratropicalCyclone => (
                Color32::from_rgba_unmultiplied(102, 206, 255, a_u8),
                Color32::from_rgba_unmultiplied(255, 218, 112, a_u8),
            ),
            AwxStormKind::ConvectiveCluster => (
                Color32::from_rgba_unmultiplied(210, 152, 255, (a_u8 as f32 * 0.85) as u8),
                Color32::from_rgba_unmultiplied(255, 224, 126, a_u8),
            ),
        };

        // 1. Storm Track Tail (fading segments with antimeridian wrap guard)
        if st.track.len() >= 2 {
            let n_pts = st.track.len();
            for k in 0..(n_pts - 1) {
                let u0 = unit_from_lat_lon(
                    (st.track[k][0] as f64).to_radians(),
                    (st.track[k][1] as f64).to_radians(),
                );
                let u1 = unit_from_lat_lon(
                    (st.track[k + 1][0] as f64).to_radians(),
                    (st.track[k + 1][1] as f64).to_radians(),
                );
                let p0 = unit_to_screen_2d(u0, map_rect, state.projection_2d);
                let p1 = unit_to_screen_2d(u1, map_rect, state.projection_2d);
                if (p1.x - p0.x).abs() > jump_thresh {
                    continue;
                }
                let frac = (k as f32 + 1.0) / n_pts as f32;
                let ta = (frac * st.alpha * 175.0).round().clamp(18.0, 190.0) as u8;
                let col = Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), ta);
                painter.line_segment([p0, p1], Stroke::new(1.2 + frac * 1.1, col));
            }
        }

        let pos = unit_to_screen_2d(st.unit, map_rect, state.projection_2d);
        if !clip.expand(24.0).contains(pos) {
            continue;
        }

        // 2. Golden outer merger halo when 2+ storms have physically fused into this system!
        if st.merge_count > 0 {
            let hr = match st.kind {
                AwxStormKind::TropicalCyclone => 13.5,
                AwxStormKind::ExtratropicalCyclone => 12.5,
                AwxStormKind::ConvectiveCluster => 9.5,
            };
            painter.circle_stroke(pos, hr, Stroke::new(1.8, halo_col));
        }

        // 3. Archetype-specific center glyph
        match st.kind {
            AwxStormKind::TropicalCyclone => {
                // Rotating 2-arm cyclone spiral symbol + eye
                let r_eye = 4.2_f32;
                painter.circle_filled(
                    pos,
                    r_eye,
                    Color32::from_rgba_unmultiplied(18, 22, 34, a_u8),
                );
                painter.circle_stroke(pos, r_eye, Stroke::new(2.0, base_col));
                for arm in 0..2 {
                    let a0 = st.spiral_phase + (arm as f32) * std::f32::consts::PI;
                    let mut pts = Vec::with_capacity(7);
                    for j in 0..7 {
                        let t = j as f32 / 6.0;
                        let rad = r_eye + t * 8.5;
                        let ang = a0 + st.spin_sign * t * 1.45;
                        pts.push(pos + Vec2::new(ang.cos() * rad, -ang.sin() * rad));
                    }
                    painter.add(egui::Shape::line(pts, Stroke::new(1.8, base_col)));
                }
            }
            AwxStormKind::ExtratropicalCyclone => {
                painter.circle_filled(
                    pos,
                    7.5,
                    Color32::from_rgba_unmultiplied(12, 22, 38, (a_u8 as f32 * 0.85) as u8),
                );
                painter.circle_stroke(pos, 7.5, Stroke::new(1.7, base_col));
                painter.text(
                    pos,
                    egui::Align2::CENTER_CENTER,
                    "L",
                    egui::FontId::proportional(11.0),
                    base_col,
                );
            }
            AwxStormKind::ConvectiveCluster => {
                painter.circle_filled(pos, 4.2, base_col);
                painter.circle_stroke(
                    pos,
                    6.2,
                    Stroke::new(1.1, Color32::from_rgba_unmultiplied(255, 240, 210, a_u8 / 2)),
                );
            }
        }

        // 4. Compact telemetry label for major storms & merged superstorms
        if st.kind != AwxStormKind::ConvectiveCluster || st.merge_count > 0 {
            let m_tag = if st.merge_count > 0 {
                format!(" ×{}", st.merge_count + 1)
            } else {
                String::new()
            };
            let lbl = format!("{} {:.0}hPa{}", st.name, st.central_pressure_hpa, m_tag);
            let txt_pos = pos + Vec2::new(11.0, -9.0);
            painter.text(
                txt_pos + Vec2::new(1.0, 1.0),
                egui::Align2::LEFT_CENTER,
                &lbl,
                egui::FontId::proportional(10.0),
                Color32::from_rgba_unmultiplied(6, 10, 18, a_u8),
            );
            painter.text(
                txt_pos,
                egui::Align2::LEFT_CENTER,
                lbl,
                egui::FontId::proportional(10.0),
                if st.merge_count > 0 { halo_col } else { Color32::from_rgba_unmultiplied(238, 246, 255, a_u8) },
            );
        }
    }
}

fn draw_graticule_2d(painter: &egui::Painter, map_rect: Rect, projection: Projection2D) {
    let line_col = Color32::from_rgba_unmultiplied(185, 210, 240, 42);
    let eq_col = Color32::from_rgba_unmultiplied(220, 235, 255, 78);

    match projection {
        Projection2D::Equirectangular => {
            for deg in (-60..=60).step_by(30) {
                let v = (0.5 - (deg as f32) / 180.0).clamp(0.0, 1.0);
                let y = map_rect.top() + v * map_rect.height();
                let col = if deg == 0 { eq_col } else { line_col };
                painter.line_segment(
                    [Pos2::new(map_rect.left(), y), Pos2::new(map_rect.right(), y)],
                    Stroke::new(1.0, col),
                );
            }
            for deg in (-150..=150).step_by(30) {
                let u = ((deg as f32) / 360.0 + 0.5).clamp(0.0, 1.0);
                let x = map_rect.left() + u * map_rect.width();
                let col = if deg == 0 { eq_col } else { line_col };
                painter.line_segment(
                    [Pos2::new(x, map_rect.top()), Pos2::new(x, map_rect.bottom())],
                    Stroke::new(1.0, col),
                );
            }
        }
        Projection2D::Mollweide => {
            let to_screen = |nx: f64, ny: f64| -> Pos2 {
                let u = (nx * 0.5 + 0.5) as f32;
                let v = (0.5 - ny * 0.5) as f32;
                Pos2::new(
                    map_rect.left() + u * map_rect.width(),
                    map_rect.top() + v * map_rect.height(),
                )
            };
            for deg in (-60..=60).step_by(30) {
                let lat = (deg as f64).to_radians();
                let (nx_l, ny) = mollweide_forward(lat, -PI);
                let (nx_r, _) = mollweide_forward(lat, PI);
                let col = if deg == 0 { eq_col } else { line_col };
                painter.line_segment([to_screen(nx_l, ny), to_screen(nx_r, ny)], Stroke::new(1.0, col));
            }
            for deg in (-150..=150).step_by(30) {
                let lon = (deg as f64).to_radians();
                let col = if deg == 0 { eq_col } else { line_col };
                let mut pts = Vec::with_capacity(37);
                for k in -18..=18 {
                    let lat = ((k * 5) as f64).to_radians();
                    let (nx, ny) = mollweide_forward(lat, lon);
                    pts.push(to_screen(nx, ny));
                }
                painter.add(egui::Shape::line(pts, Stroke::new(1.0, col)));
            }
        }
    }
}
