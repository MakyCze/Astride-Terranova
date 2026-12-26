//! Reusable pure-Rust animated GIF exporter supporting:
//! - Tectonic Drift over Geological Time (Milestone 2)
//! - All 3 Sunset/Sundown & Ring Shadow over Year modes in 2D or 3D Globe (Milestone 3)
//! - Weather over Year (Milestone 4)

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use glam::DVec3;
use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_climate::{AnnualClimate, InstantWeatherSample};
use terranova_core::{
    GeodesicMesh, Occluder, OrbitalSystem, PlanetParams, PlanetTerrain, SolarCondition,
    compute_day_solar_summary, evaluate_instant_solar, unit_from_uv, uv_from_unit,
};
use terranova_tectonics::TectonicSnapshot;

use crate::export::hypsometric_rgb;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GifExportOptions {
    pub width: u32,
    pub height: u32,
    /// Playback frame rate (`2..=30 FPS`).
    pub fps: u16,
    /// Color quantization speed (`1` = highest quality/slowest, `10` = balanced, `30` = fastest).
    pub quant_speed: i32,
    pub loop_forever: bool,
}

impl Default for GifExportOptions {
    fn default() -> Self {
        Self {
            width: 640,
            height: 320,
            fps: 10,
            quant_speed: 10,
            loop_forever: true,
        }
    }
}

/// The three selectable Sunset/Sundown animation modes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SunsetGifMode {
    /// Mode (a): Smooth seasonal sweep of daily daylight duration & ring-shadow winter migration over 1 year.
    SeasonalDaylightAndRingSweep,
    /// Mode (b): Full 1-local-day diurnal sunrise/sunset/twilight terminator & ring/eclipse sweep on chosen day.
    DiurnalDaySweep { year_frac: f64 },
    /// Mode (c): Fixed planetary clock hour daily snapshots across the full year (analemma/terminator tilt, zero strobing).
    FixedClockAnnualSweep { day_frac: f64 },
}

impl SunsetGifMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SeasonalDaylightAndRingSweep => "Seasonal Daylight + Ring Shadow Sweep (Year)",
            Self::DiurnalDaySweep { .. } => "1-Day Diurnal Sunrise/Sunset Terminator Sweep",
            Self::FixedClockAnnualSweep { .. } => "Fixed-Clock Annual Terminator Tilt Sweep",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SunsetGifProjection {
    Equirectangular2D,
    Globe3D { yaw: f32, pitch: f32, distance: f32 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SunsetGifConfig {
    pub mode: SunsetGifMode,
    pub projection: SunsetGifProjection,
    pub frame_count: usize,
    pub gif: GifExportOptions,
}

impl Default for SunsetGifConfig {
    fn default() -> Self {
        Self {
            mode: SunsetGifMode::FixedClockAnnualSweep { day_frac: 0.35 },
            projection: SunsetGifProjection::Equirectangular2D,
            frame_count: 48,
            gif: GifExportOptions::default(),
        }
    }
}

/// Encodes a sequence of RGBA8 frames (`width * height * 4` bytes each) into an animated GIF.
pub fn write_animated_gif(
    path: &Path,
    frames_rgba: Vec<Vec<u8>>,
    opts: &GifExportOptions,
) -> Result<(), String> {
    if frames_rgba.is_empty() {
        return Err("Cannot export GIF with zero frames".to_owned());
    }
    let file = File::create(path)
        .map_err(|e| format!("Failed to create GIF '{}': {e}", path.display()))?;
    let writer = BufWriter::new(file);
    let mut encoder = GifEncoder::new_with_speed(writer, opts.quant_speed.clamp(1, 30));
    encoder
        .set_repeat(if opts.loop_forever {
            Repeat::Infinite
        } else {
            Repeat::Finite(0)
        })
        .map_err(|e| format!("Failed to configure GIF repeat: {e}"))?;

    let delay_ms = (1000 / opts.fps.clamp(1, 30) as u32).max(20);
    let delay = Delay::from_numer_denom_ms(delay_ms, 1);

    for rgba in frames_rgba {
        let img = RgbaImage::from_raw(opts.width, opts.height, rgba)
            .ok_or_else(|| "GIF frame RGBA buffer size mismatch".to_owned())?;
        let frame = Frame::from_parts(img, 0, 0, delay);
        encoder
            .encode_frame(frame)
            .map_err(|e| format!("Failed to encode GIF frame: {e}"))?;
    }
    Ok(())
}

/// Renders all recorded `TectonicSnapshot` epochs into an animated Tectonic Drift GIF.
pub fn export_tectonic_drift_gif(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    snapshots: &[TectonicSnapshot],
    opts: &GifExportOptions,
) -> Result<(), String> {
    if snapshots.is_empty() {
        return Err(
            "No tectonic snapshots recorded yet — initialize or step tectonics first".to_owned(),
        );
    }
    let w = opts.width as usize;
    let h = opts.height as usize;
    let lut = mesh.build_equirect_lut(w, h);

    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let liquid_rgb = params.liquid_cycle.properties.liquid_color;
    let hill_sun = glam::Vec3::new(-0.55, 0.65, 0.52).normalize();
    let relief_scale = (max_el * 0.045).max(260.0);

    let frames_rgba: Vec<Vec<u8>> = snapshots
        .par_iter()
        .enumerate()
        .map(|(fi, snap)| {
            let elev: Vec<f32> = (0..(w * h))
                .map(|idx| lut.sample_f32(&snap.elevation_m, idx))
                .collect();
            let mut rgba = Vec::with_capacity(w * h * 4);
            for y in 0..h {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                for x in 0..w {
                    let idx = y * w + x;
                    let cell = lut.entries[idx].nearest as usize;
                    let e = elev[idx];
                    let is_land = snap.land_mask[cell];
                    let mut rgb = hypsometric_rgb(
                        e,
                        is_land,
                        sea,
                        min_dry,
                        min_bath,
                        max_el,
                        liquid_rgb,
                        false,
                    );
                    let xm = (x + w - 1) % w;
                    let xp = (x + 1) % w;
                    if is_land {
                        let gx = (elev[y * w + xp] - elev[y * w + xm]) / relief_scale;
                        let gy = (elev[yp * w + x] - elev[ym * w + x]) / relief_scale;
                        let n = glam::Vec3::new(-gx, gy, 1.0).normalize();
                        let shade = (0.48 + 0.62 * n.dot(hill_sun).max(0.0)).clamp(0.38, 1.15);
                        rgb = [
                            (rgb[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                            (rgb[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                            (rgb[2] as f32 * shade).clamp(0.0, 255.0) as u8,
                        ];
                    }
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
            let frac = fi as f32 / (snapshots.len().saturating_sub(1).max(1)) as f32;
            stamp_progress_bar(&mut rgba, w, h, frac, [110, 215, 170]);
            rgba
        })
        .collect();

    write_animated_gif(path, frames_rgba, opts)
}

/// Exports a Sunset/Sundown & Ring Shadow animation GIF in any of the 3 modes and either
/// 2D Equirectangular or 3D Ray-Cast Globe projection (with visible 3D rings!).
pub fn export_sunset_gif(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    terrain: &PlanetTerrain,
    cfg: &SunsetGifConfig,
) -> Result<(), String> {
    let n_frames = cfg.frame_count.clamp(8, 180);
    let w = cfg.gif.width as usize;
    let h = cfg.gif.height as usize;

    // Precompute base terrain albedo on an equirectangular map for ultra-fast parallel frame shading
    let base_w = 512usize;
    let base_h = 256usize;
    let base_lut = mesh.build_equirect_lut(base_w, base_h);
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let liquid_rgb = params.liquid_cycle.properties.liquid_color;
    let base_rgb: Vec<[u8; 3]> = (0..(base_w * base_h))
        .into_par_iter()
        .map(|idx| {
            let cell = base_lut.entries[idx].nearest as usize;
            let e = base_lut.sample_f32(&terrain.elevation_m, idx);
            hypsometric_rgb(
                e,
                terrain.land_mask[cell],
                sea,
                min_dry,
                min_bath,
                max_el,
                liquid_rgb,
                terrain.two_tone_mode,
            )
        })
        .collect();

    let sample_albedo = |u_dir: DVec3| -> [u8; 3] {
        let (ut, vt) = uv_from_unit(u_dir);
        let sx = ((ut * base_w as f64) as usize).min(base_w - 1);
        let sy = ((vt * base_h as f64) as usize).min(base_h - 1);
        base_rgb[sy * base_w + sx]
    };

    let frames_rgba: Vec<Vec<u8>> = (0..n_frames)
        .into_par_iter()
        .map(|fi| {
            let t_frac = fi as f64 / n_frames as f64;
            let (year_frac, day_frac, is_seasonal_daylight) = match cfg.mode {
                SunsetGifMode::SeasonalDaylightAndRingSweep => (t_frac, 0.5, true),
                SunsetGifMode::DiurnalDaySweep { year_frac } => (year_frac, t_frac, false),
                SunsetGifMode::FixedClockAnnualSweep { day_frac } => (t_frac, day_frac, false),
            };

            let mut rgba = vec![0u8; w * h * 4];
            match cfg.projection {
                SunsetGifProjection::Equirectangular2D => {
                    for y in 0..h {
                        let v_tex = (y as f64 + 0.5) / h as f64;
                        for x in 0..w {
                            let u_tex = (x as f64 + 0.5) / w as f64;
                            let unit = unit_from_uv(u_tex, v_tex);
                            let base = sample_albedo(unit);
                            let rgb = shade_sunset_pixel(
                                unit,
                                base,
                                params,
                                orbit,
                                year_frac,
                                day_frac,
                                is_seasonal_daylight,
                            );
                            let off = (y * w + x) * 4;
                            rgba[off] = rgb[0];
                            rgba[off + 1] = rgb[1];
                            rgba[off + 2] = rgb[2];
                            rgba[off + 3] = 255;
                        }
                    }
                }
                SunsetGifProjection::Globe3D {
                    yaw,
                    pitch,
                    distance,
                } => {
                    let pitch_r = (pitch as f64).clamp(-1.45, 1.45);
                    let cp = pitch_r.cos();
                    let cam_pos = DVec3::new(
                        cp * (yaw as f64).cos(),
                        pitch_r.sin(),
                        -cp * (yaw as f64).sin(),
                    ) * (distance as f64).clamp(1.4, 12.0);
                    let fwd = (-cam_pos).normalize();
                    // `+Z` is `+90° E` in `terranova-core`, so screen-right = `Y × fwd` keeps East on the right!
                    let right = DVec3::Y.cross(fwd).normalize();
                    let up = fwd.cross(right).normalize();
                    let tan_f = (40.0_f64.to_radians() * 0.5).tan();
                    let aspect = w as f64 / h.max(1) as f64;
                    let sun_dir = orbit.primary_sun_dir(params, year_frac, day_frac);
                    let tilt_rad = params.axial_tilt_deg.to_radians();

                    for y in 0..h {
                        let ndc_y = 1.0 - 2.0 * ((y as f64 + 0.5) / h as f64);
                        for x in 0..w {
                            let ndc_x = 2.0 * ((x as f64 + 0.5) / w as f64) - 1.0;
                            let rd = (fwd
                                + right * (ndc_x * aspect * tan_f)
                                + up * (ndc_y * tan_f))
                                .normalize();

                            let b = cam_pos.dot(rd);
                            let c = cam_pos.dot(cam_pos) - 1.0;
                            let disc = b * b - c;
                            let mut planet_t = f64::INFINITY;
                            if disc >= 0.0 {
                                let t = -b - disc.sqrt();
                                if t > 0.0 {
                                    planet_t = t;
                                }
                            }

                            let mut col = [7.0_f64, 10.0, 17.0];
                            if planet_t.is_finite() {
                                let p = (cam_pos + rd * planet_t).normalize();
                                let base = sample_albedo(p);
                                let shaded = shade_sunset_pixel(
                                    p,
                                    base,
                                    params,
                                    orbit,
                                    year_frac,
                                    day_frac,
                                    is_seasonal_daylight,
                                );
                                let vn = p.dot(-rd).max(0.0);
                                let limb = 0.72 + 0.28 * vn.powf(0.35);
                                let fres = (1.0 - vn).powf(3.2) * (0.15 + 0.55 * p.dot(sun_dir).clamp(0.0, 1.0));
                                col = [
                                    (shaded[0] as f64 * limb + 80.0 * fres).clamp(0.0, 255.0),
                                    (shaded[1] as f64 * limb + 155.0 * fres).clamp(0.0, 255.0),
                                    (shaded[2] as f64 * limb + 245.0 * fres).clamp(0.0, 255.0),
                                ];
                                // Front rings
                                if let Some((rc, ra)) = eval_cpu_ring_hit(
                                    cam_pos, rd, planet_t, sun_dir, orbit, params, tilt_rad, year_frac,
                                ) {
                                    for ch in 0..3 {
                                        col[ch] = col[ch] * (1.0 - ra) + rc[ch] * ra;
                                    }
                                }
                            } else if let Some((rc, ra)) = eval_cpu_ring_hit(
                                cam_pos, rd, 1e8, sun_dir, orbit, params, tilt_rad, year_frac,
                            ) {
                                for ch in 0..3 {
                                    col[ch] = col[ch] * (1.0 - ra) + rc[ch] * ra;
                                }
                            }

                            let off = (y * w + x) * 4;
                            rgba[off] = col[0].clamp(0.0, 255.0) as u8;
                            rgba[off + 1] = col[1].clamp(0.0, 255.0) as u8;
                            rgba[off + 2] = col[2].clamp(0.0, 255.0) as u8;
                            rgba[off + 3] = 255;
                        }
                    }
                }
            }

            let bar_col = if is_seasonal_daylight {
                [245, 195, 80]
            } else {
                [115, 185, 255]
            };
            stamp_progress_bar(&mut rgba, w, h, t_frac as f32, bar_col);
            rgba
        })
        .collect();

    write_animated_gif(path, frames_rgba, &cfg.gif)
}

/// Shades a pixel with rich golden sunrise/sunset twilight, night-side ring-shine, and crisp
/// planetary ring + companion eclipse shadows (or seasonal daylight-duration + ring shadow).
pub fn shade_sunset_pixel(
    unit: DVec3,
    base: [u8; 3],
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    year_frac: f64,
    day_frac: f64,
    seasonal_daylight_mode: bool,
) -> [u8; 3] {
    if seasonal_daylight_mode {
        let day = compute_day_solar_summary(unit, params, orbit, year_frac, 16);
        let dl_frac = (day.daylight_hours / params.day_length_hours.max(1.0)).clamp(0.0, 1.0);
        let ring_keep = 1.0 - 0.72 * day.ring_shadow_loss_frac;
        let light = (0.14 + 0.92 * dl_frac.powf(0.75)) * ring_keep;
        // Tint polar night deep cool indigo and polar day warm gold
        let mut r = base[0] as f64 * light;
        let mut g = base[1] as f64 * light;
        let mut b = base[2] as f64 * light;
        if day.polar_night {
            b += 18.0;
        } else if day.polar_day {
            r += 24.0 * ring_keep;
            g += 14.0 * ring_keep;
        }
        return [
            r.clamp(0.0, 255.0) as u8,
            g.clamp(0.0, 255.0) as u8,
            b.clamp(0.0, 255.0) as u8,
        ];
    }

    let sample = evaluate_instant_solar(unit, params, orbit, year_frac, day_frac);
    let elev = sample.primary_elevation_deg;
    let occ_t = (sample.ring_transmittance * sample.companion_transmittance).clamp(0.0, 1.0);

    let (mut r, mut g, mut b) = (base[0] as f64, base[1] as f64, base[2] as f64);

    match sample.condition {
        SolarCondition::Daylight | SolarCondition::EclipsedDaylight => {
            let sun_fac = (elev / 25.0).clamp(0.0, 1.0);
            let light = (0.42 + 0.65 * sun_fac.powf(0.55)) * (0.20 + 0.80 * occ_t);
            r *= light;
            g *= light;
            b *= light;
            // Warm golden-hour glow near sunrise/sunset (0°..8° elevation)
            if elev < 8.0 {
                let warm = (1.0 - elev / 8.0).clamp(0.0, 1.0) * occ_t;
                r += 62.0 * warm;
                g += 24.0 * warm;
                b -= 10.0 * warm;
            }
        }
        SolarCondition::CivilTwilight => {
            let t = ((elev + 6.0) / 6.0).clamp(0.0, 1.0);
            let light = 0.22 + 0.22 * t;
            r = r * light + 54.0 * t;
            g = g * light + 22.0 * t;
            b = b * light + 28.0 * (1.0 - t * 0.4);
        }
        SolarCondition::NauticalTwilight => {
            let t = ((elev + 12.0) / 6.0).clamp(0.0, 1.0);
            let light = 0.14 + 0.08 * t;
            r = r * light + 14.0 * t;
            g = g * light + 16.0 * t;
            b = b * light + 34.0 * (0.4 + 0.6 * t);
        }
        SolarCondition::AstronomicalTwilight => {
            let t = ((elev + 18.0) / 6.0).clamp(0.0, 1.0);
            let light = 0.09 + 0.05 * t;
            r *= light;
            g *= light;
            b = b * light + 18.0 * t;
        }
        SolarCondition::Night => {
            let shine_boost = (sample.ring_shine_w_m2 / 22.0).clamp(0.0, 0.14);
            let light = 0.085 + shine_boost;
            r = r * light + 14.0 * shine_boost;
            g = g * light + 16.0 * shine_boost;
            b = b * light + 26.0 * shine_boost;
        }
    }

    [
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
    ]
}

#[allow(clippy::too_many_arguments)]
fn eval_cpu_ring_hit(
    ro: DVec3,
    rd: DVec3,
    t_max: f64,
    sun: DVec3,
    orbit: &OrbitalSystem,
    params: &PlanetParams,
    tilt_rad: f64,
    year_frac: f64,
) -> Option<([f64; 3], f64)> {
    let ring = orbit.occluders.iter().find_map(|o| match o {
        Occluder::Ring(r) if r.enabled => Some(r),
        _ => None,
    })?;
    let n = ring.plane_normal_planet_frame(tilt_rad, year_frac);
    let denom = rd.dot(n);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = -ro.dot(n) / denom;
    if t <= 0.0 || t >= t_max {
        return None;
    }
    let hit = ro + rd * t;
    let r = hit.length();
    let r_km = params.radius_km().max(1.0);
    let r_in = 1.0 + ring.inner_altitude_km / r_km;
    let r_out = 1.0 + ring.outer_altitude_km / r_km;
    if r < r_in || r > r_out || r_out <= r_in {
        return None;
    }
    let tau = ring.profile.sample_tau((r - r_in) / (r_out - r_in)) * ring.opacity_scale as f64;
    if tau <= 0.002 {
        return None;
    }
    let alpha = (1.0 - (-tau / denom.abs().max(0.12)).exp()).clamp(0.0, 0.96);

    // Planet shadow cone cast onto ring
    let mut lit = 1.0_f64;
    let b = hit.dot(sun);
    if b < 0.0 {
        let perp2 = hit.dot(hit) - b * b;
        if perp2 < 1.0 {
            lit = 0.08;
        }
    }
    let tilt_lit = 0.35 + 0.65 * n.dot(sun).abs();
    let mult = lit * tilt_lit * 255.0;
    Some((
        [
            ring.color_rgb[0] as f64 * mult,
            ring.color_rgb[1] as f64 * mult,
            ring.color_rgb[2] as f64 * mult,
        ],
        alpha,
    ))
}

/// Stamps a clean 4 px timeline progress bar across the bottom of each exported GIF frame.
fn stamp_progress_bar(rgba: &mut [u8], w: usize, h: usize, frac: f32, col: [u8; 3]) {
    if h < 8 || w < 16 {
        return;
    }
    let fill_x = ((frac.clamp(0.0, 1.0) * w as f32).round() as usize).min(w);
    for y in (h - 4)..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            if x <= fill_x {
                rgba[off] = col[0];
                rgba[off + 1] = col[1];
                rgba[off + 2] = col[2];
            } else {
                rgba[off] = 16;
                rgba[off + 1] = 22;
                rgba[off + 2] = 34;
            }
            rgba[off + 3] = 255;
        }
    }
}

// =========================================================================
// Shared Meteorological Color Ramps & Weather over Year GIF Exporter (M4)
// =========================================================================

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let f = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * f) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * f) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * f) as u8,
    ]
}

fn eval_ramp(stops: &[(f32, [u8; 3])], val: f32) -> [u8; 3] {
    if val <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if val <= w[1].0 {
            let t = (val - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
            return lerp_rgb(w[0].1, w[1].1, t);
        }
    }
    stops.last().unwrap().1
}

/// Publication-grade air temperature palette (`-50°C` polar violet -> `0°C` ice-cyan -> `+45°C` crimson).
pub fn air_temp_rgb(temp_c: f32) -> [u8; 3] {
    const STOPS: &[(f32, [u8; 3])] = &[
        (-50.0, [74, 42, 134]),
        (-25.0, [42, 86, 186]),
        (-5.0, [68, 168, 224]),
        (0.0, [156, 228, 242]),
        (10.0, [88, 194, 132]),
        (20.0, [238, 214, 96]),
        (32.0, [238, 122, 52]),
        (45.0, [186, 36, 46]),
    ];
    eval_ramp(STOPS, temp_c)
}

/// Sea-surface temperature palette on ocean (`-2°C` ice -> `+34°C` tropical red); muted slate on land.
pub fn sst_rgb(sst_c: f32, is_land: bool) -> [u8; 3] {
    if is_land {
        return [48, 52, 58];
    }
    const STOPS: &[(f32, [u8; 3])] = &[
        (-2.0, [196, 226, 246]),
        (2.0, [52, 108, 198]),
        (10.0, [42, 168, 184]),
        (18.0, [96, 206, 138]),
        (25.0, [242, 198, 76]),
        (32.0, [224, 72, 56]),
    ];
    eval_ramp(STOPS, sst_c)
}

/// Precipitation rate palette (`0..18 mm/day`), blending icy blue-white when falling as snow.
pub fn precip_rgb(mm_day: f32, snow_frac: f32) -> [u8; 3] {
    const RAIN_STOPS: &[(f32, [u8; 3])] = &[
        (0.0, [196, 174, 132]),
        (0.4, [184, 182, 122]),
        (1.5, [118, 176, 104]),
        (4.0, [48, 166, 148]),
        (9.0, [42, 114, 208]),
        (18.0, [118, 62, 204]),
    ];
    let rain = eval_ramp(RAIN_STOPS, mm_day.max(0.0));
    if snow_frac > 0.25 && mm_day > 0.2 {
        let snow_col = lerp_rgb([165, 208, 236], [244, 250, 255], (mm_day / 8.0).clamp(0.0, 1.0));
        lerp_rgb(rain, snow_col, ((snow_frac - 0.25) / 0.75).clamp(0.0, 0.92))
    } else {
        rain
    }
}

/// Sea-level pressure anomaly palette (`-28 hPa` cyclone blue -> `0` neutral -> `+28 hPa` anticyclone red).
pub fn pressure_rgb(p_hpa: f32, p_base_hpa: f32) -> [u8; 3] {
    const STOPS: &[(f32, [u8; 3])] = &[
        (-28.0, [74, 46, 168]),
        (-14.0, [46, 118, 212]),
        (-4.0, [92, 172, 206]),
        (0.0, [118, 134, 148]),
        (8.0, [218, 184, 102]),
        (22.0, [218, 86, 62]),
    ];
    eval_ramp(STOPS, p_hpa - p_base_hpa)
}

/// Wind / jet speed heatmap (`0..max_scale` m/s).
pub fn wind_speed_rgb(speed_ms: f32, max_scale: f32) -> [u8; 3] {
    const STOPS: &[(f32, [u8; 3])] = &[
        (0.0, [18, 30, 58]),
        (0.22, [34, 98, 152]),
        (0.45, [54, 184, 162]),
        (0.68, [238, 212, 82]),
        (0.86, [242, 102, 58]),
        (1.0, [238, 108, 224]),
    ];
    eval_ramp(STOPS, (speed_ms / max_scale.max(1.0)).clamp(0.0, 1.0))
}

/// Vertical velocity palette (`-2.5` downdraft amber -> `0` slate -> `+2.5` updraft cyan-magenta).
pub fn vertical_w_rgb(w: f32) -> [u8; 3] {
    const STOPS: &[(f32, [u8; 3])] = &[
        (-2.2, [196, 86, 36]),
        (-0.8, [218, 168, 86]),
        (0.0, [52, 62, 78]),
        (0.8, [62, 198, 218]),
        (2.2, [196, 86, 238]),
    ];
    eval_ramp(STOPS, w)
}

/// Blends prognostic polar/seasonal snowpack and sea-ice cover onto a base hypsometric terrain/ocean RGB.
pub fn blend_cryosphere_rgb(base: [u8; 3], is_land: bool, s: InstantWeatherSample) -> [u8; 3] {
    if !is_land {
        if s.sea_ice_m > 0.04 {
            let frac = s.sea_ice_frac();
            let thick = ((s.sea_ice_m - 0.15) / 2.8).clamp(0.0, 1.0);
            let ice_col = lerp_rgb([184, 218, 240], [238, 247, 255], thick);
            return lerp_rgb(base, ice_col, (0.28 + 0.68 * frac).clamp(0.0, 0.94));
        }
        base
    } else if s.snow_depth_m > 0.02 {
        let frac = s.snow_cover_frac();
        let thick = ((s.snow_depth_m - 0.12) / 2.4).clamp(0.0, 1.0);
        let snow_col = lerp_rgb([226, 236, 246], [248, 252, 255], thick);
        lerp_rgb(base, snow_col, (0.25 + 0.71 * frac).clamp(0.0, 0.95))
    } else {
        base
    }
}

/// Dedicated Snowpack & Sea Ice (Cryosphere) visualization palette.
pub fn cryosphere_overlay_rgb(is_land: bool, s: InstantWeatherSample) -> [u8; 3] {
    if !is_land {
        let bg = [15, 29, 52];
        if s.sea_ice_m <= 0.03 {
            return bg;
        }
        let frac = s.sea_ice_frac();
        let t = (s.sea_ice_m / 3.8).clamp(0.0, 1.0);
        let col = if t < 0.4 {
            lerp_rgb([92, 188, 232], [176, 230, 252], t / 0.4)
        } else {
            lerp_rgb([176, 230, 252], [238, 250, 255], (t - 0.4) / 0.6)
        };
        lerp_rgb(bg, col, (0.35 + 0.65 * frac).clamp(0.0, 1.0))
    } else {
        let bg = [44, 52, 48];
        if s.snow_depth_m <= 0.015 {
            return bg;
        }
        let frac = s.snow_cover_frac();
        let t = (s.snow_depth_m / 4.0).clamp(0.0, 1.0);
        let col = if t < 0.35 {
            lerp_rgb([182, 206, 232], [228, 238, 250], t / 0.35)
        } else {
            lerp_rgb([228, 238, 250], [250, 253, 255], (t - 0.35) / 0.65)
        };
        lerp_rgb(bg, col, (0.35 + 0.65 * frac).clamp(0.0, 1.0))
    }
}

/// Blends 3-layer clouds and active rain/snow cores over a base terrain/ocean albedo.
pub fn weather_composite_rgb(base: [u8; 3], s: InstantWeatherSample) -> [u8; 3] {
    let cloud = s.total_cloud();
    // Stratus = soft pearl, Cumulus/Cirrus = crisp bright white
    let cloud_tint = if s.cloud_cover[2] > s.cloud_cover[0] {
        [242, 248, 255]
    } else {
        [218, 226, 238]
    };
    let mut rgb = lerp_rgb(base, cloud_tint, (cloud * 0.84).clamp(0.0, 0.88));
    if s.precip_mm_day > 1.2 {
        let rain_t = ((s.precip_mm_day - 1.2) / 14.0).clamp(0.0, 0.65);
        let core = if s.snow_frac > 0.55 {
            [188, 236, 255]
        } else {
            [52, 128, 236]
        };
        rgb = lerp_rgb(rgb, core, rain_t);
    }
    rgb
}

/// Dedicated 3-Layer Cloud Cover & Rain/Snow Storm visualization over deep slate sky.
/// Distinguishes Low Stratus (cool mist), Mid Cumulus/Orographic (bright white),
/// High Cirrus jets (icy pale lavender), and active Rain/Snow cores.
pub fn cloud_cover_rgb(s: InstantWeatherSample, is_land: bool) -> [u8; 3] {
    let bg = if is_land { [24, 30, 38] } else { [12, 20, 36] };
    let low = s.cloud_cover[0].clamp(0.0, 1.0);
    let mid = s.cloud_cover[1].clamp(0.0, 1.0);
    let high = s.cloud_cover[2].clamp(0.0, 1.0);
    let mut rgb = lerp_rgb(bg, [138, 174, 198], low * 0.72);
    rgb = lerp_rgb(rgb, [238, 244, 252], mid * 0.88);
    rgb = lerp_rgb(rgb, [216, 224, 255], high * 0.65);
    if s.precip_mm_day > 1.0 {
        let rt = ((s.precip_mm_day - 1.0) / 14.0).clamp(0.0, 0.75);
        let core = if s.snow_frac > 0.55 {
            [176, 236, 255]
        } else {
            [56, 136, 246]
        };
        rgb = lerp_rgb(rgb, core, rt);
    }
    rgb
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeatherGifLayer {
    CompositeWeather,
    CloudCover,
    AirTemperature,
    Precipitation,
    PressureAndWinds,
    OceanCurrentsAndSst,
    UpperJetStreams,
    VerticalAirMotion,
    SnowAndSeaIce,
}

impl WeatherGifLayer {
    pub const ALL: [Self; 9] = [
        Self::CompositeWeather,
        Self::CloudCover,
        Self::AirTemperature,
        Self::Precipitation,
        Self::PressureAndWinds,
        Self::OceanCurrentsAndSst,
        Self::UpperJetStreams,
        Self::VerticalAirMotion,
        Self::SnowAndSeaIce,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CompositeWeather => "Composite Weather (Clouds + Rain/Snow)",
            Self::CloudCover => "3-Layer Clouds & Storm Bands",
            Self::AirTemperature => "Air Temperature (°C)",
            Self::Precipitation => "Precipitation (Rain / Snow)",
            Self::PressureAndWinds => "Pressure & Surface Winds",
            Self::OceanCurrentsAndSst => "Sea Temp & Ocean Currents",
            Self::UpperJetStreams => "Upper Jet Streams (250 hPa)",
            Self::VerticalAirMotion => "Vertical Air (Updrafts / Downdrafts)",
            Self::SnowAndSeaIce => "Snowpack & Sea Ice (Cryosphere)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeatherGifConfig {
    pub layer: WeatherGifLayer,
    pub projection: SunsetGifProjection,
    pub frame_count: usize,
    pub draw_flow_arrows: bool,
    pub gif: GifExportOptions,
}

impl Default for WeatherGifConfig {
    fn default() -> Self {
        Self {
            layer: WeatherGifLayer::CompositeWeather,
            projection: SunsetGifProjection::Equirectangular2D,
            frame_count: 36,
            draw_flow_arrows: true,
            gif: GifExportOptions::default(),
        }
    }
}

fn draw_pixel_line(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    col: [u8; 3],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let px = (x0 + dx * t).round() as i32;
        let py = (y0 + dy * t).round() as i32;
        if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
            let off = (py as usize * w + px as usize) * 4;
            rgba[off] = ((rgba[off] as u16 * 3 + col[0] as u16 * 5) / 8) as u8;
            rgba[off + 1] = ((rgba[off + 1] as u16 * 3 + col[1] as u16 * 5) / 8) as u8;
            rgba[off + 2] = ((rgba[off + 2] as u16 * 3 + col[2] as u16 * 5) / 8) as u8;
            rgba[off + 3] = 255;
        }
    }
}

/// Exports a full-year animated Weather over Year GIF (in 2D Equirectangular or 3D Ray-Cast Globe + Rings)
/// smoothly interpolated across `AnnualClimate` keyframes, with optional animated wind/ocean flow vectors!
pub fn export_weather_gif(
    path: &Path,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    terrain: &PlanetTerrain,
    climate: &AnnualClimate,
    cfg: &WeatherGifConfig,
) -> Result<(), String> {
    if climate.frame_count() == 0 {
        return Err("Cannot export Weather GIF: climate archive has zero keyframes".to_owned());
    }
    let n_frames = cfg.frame_count.clamp(8, 120);
    let w = cfg.gif.width as usize;
    let h = cfg.gif.height as usize;
    let p_base_hpa = (params.effective_pressure_bar() * 1000.0) as f32;

    // Precompute base terrain albedo + landmask on an equirectangular lookup grid
    let base_w = 512usize;
    let base_h = 256usize;
    let base_lut = mesh.build_equirect_lut(base_w, base_h);
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let min_dry = params.min_dry_land_m as f32;
    let min_bath = params.min_bathymetry_m as f32;
    let liquid_rgb = params.liquid_cycle.properties.liquid_color;

    let base_albedo: Vec<([u8; 3], bool)> = (0..(base_w * base_h))
        .into_par_iter()
        .map(|idx| {
            let cell = base_lut.entries[idx].nearest as usize;
            let e = base_lut.sample_f32(&terrain.elevation_m, idx);
            let is_land = terrain.land_mask[cell];
            (
                hypsometric_rgb(
                    e,
                    is_land,
                    sea,
                    min_dry,
                    min_bath,
                    max_el,
                    liquid_rgb,
                    terrain.two_tone_mode,
                ),
                is_land,
            )
        })
        .collect();

    let frames_rgba: Vec<Vec<u8>> = (0..n_frames)
        .into_par_iter()
        .map(|fi| {
            let yf = fi as f64 / n_frames as f64;
            // Resolve the keyframe pair ONCE per frame (lock-free & fast on disk-streamed .tnwxs!)
            let (kf0, kf1, ft) = climate.resolve_frame_pair(yf);
            let shade_weather_dir = |u_dir: DVec3| -> [u8; 3] {
                let (ut, vt) = uv_from_unit(u_dir);
                let sx = ((ut * base_w as f64) as usize).min(base_w - 1);
                let sy = ((vt * base_h as f64) as usize).min(base_h - 1);
                let (base_col, is_land) = base_albedo[sy * base_w + sx];
                let s = climate.sample_pair_unit(&kf0, &kf1, ft, u_dir);
                match cfg.layer {
                    WeatherGifLayer::CompositeWeather => {
                        let cryo = blend_cryosphere_rgb(base_col, is_land, s);
                        weather_composite_rgb(cryo, s)
                    }
                    WeatherGifLayer::CloudCover => cloud_cover_rgb(s, is_land),
                    WeatherGifLayer::AirTemperature => air_temp_rgb(s.air_temp_c),
                    WeatherGifLayer::Precipitation => precip_rgb(s.precip_mm_day, s.snow_frac),
                    WeatherGifLayer::PressureAndWinds => pressure_rgb(s.pressure_hpa, p_base_hpa),
                    WeatherGifLayer::OceanCurrentsAndSst => sst_rgb(s.sea_temp_c, is_land),
                    WeatherGifLayer::UpperJetStreams => wind_speed_rgb(s.wind_speed_upper(), 58.0),
                    WeatherGifLayer::VerticalAirMotion => vertical_w_rgb(s.vertical_w),
                    WeatherGifLayer::SnowAndSeaIce => cryosphere_overlay_rgb(is_land, s),
                }
            };
            let mut rgba = vec![0u8; w * h * 4];

            match cfg.projection {
                SunsetGifProjection::Equirectangular2D => {
                    for y in 0..h {
                        let vt = (y as f64 + 0.5) / h as f64;
                        for x in 0..w {
                            let ut = (x as f64 + 0.5) / w as f64;
                            let rgb = shade_weather_dir(unit_from_uv(ut, vt));
                            let off = (y * w + x) * 4;
                            rgba[off] = rgb[0];
                            rgba[off + 1] = rgb[1];
                            rgba[off + 2] = rgb[2];
                            rgba[off + 3] = 255;
                        }
                    }

                    // Draw crisp animated wind or ocean-current vectors directly on 2D GIF frames!
                    if cfg.draw_flow_arrows {
                        let gx = 28usize;
                        let gy = 14usize;
                        let is_ocean = cfg.layer == WeatherGifLayer::OceanCurrentsAndSst;
                        let is_upper = cfg.layer == WeatherGifLayer::UpperJetStreams;
                        let arrow_col = if is_ocean {
                            [168, 245, 255]
                        } else if is_upper {
                            [255, 224, 132]
                        } else {
                            [242, 248, 255]
                        };
                        for iy in 0..gy {
                            let vt = (iy as f64 + 0.5) / gy as f64;
                            for ix in 0..gx {
                                let ut = (ix as f64 + 0.5) / gx as f64;
                                let u_dir = unit_from_uv(ut, vt);
                                let sx = ((ut * base_w as f64) as usize).min(base_w - 1);
                                let sy = ((vt * base_h as f64) as usize).min(base_h - 1);
                                let (_, is_land) = base_albedo[sy * base_w + sx];
                                if is_ocean && is_land {
                                    continue;
                                }
                                let s = climate.sample_pair_unit(&kf0, &kf1, ft, u_dir);
                                let vel = if is_ocean {
                                    s.ocean_vel
                                } else if is_upper {
                                    s.wind_upper
                                } else {
                                    s.wind_lower
                                };
                                let spd = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
                                let min_spd = if is_ocean { 0.06 } else { 1.2 };
                                if spd < min_spd {
                                    continue;
                                }
                                let scale = if is_ocean {
                                    (spd / 1.4).clamp(0.25, 1.3) * 14.0
                                } else if is_upper {
                                    (spd / 45.0).clamp(0.25, 1.4) * 15.0
                                } else {
                                    (spd / 16.0).clamp(0.25, 1.3) * 14.0
                                };
                                let ux = vel[0] / spd;
                                let uy = -vel[1] / spd; // screen Y points south
                                let x0 = (ut as f32) * w as f32;
                                let y0 = (vt as f32) * h as f32;
                                let x1 = x0 + ux * scale;
                                let y1 = y0 + uy * scale;
                                draw_pixel_line(&mut rgba, w, h, x0, y0, x1, y1, arrow_col);
                                // Small arrowhead
                                let hx = x1 - ux * 3.5;
                                let hy = y1 - uy * 3.5;
                                draw_pixel_line(
                                    &mut rgba,
                                    w,
                                    h,
                                    x1,
                                    y1,
                                    hx - uy * 2.2,
                                    hy + ux * 2.2,
                                    arrow_col,
                                );
                                draw_pixel_line(
                                    &mut rgba,
                                    w,
                                    h,
                                    x1,
                                    y1,
                                    hx + uy * 2.2,
                                    hy - ux * 2.2,
                                    arrow_col,
                                );
                            }
                        }
                    }
                }
                SunsetGifProjection::Globe3D {
                    yaw,
                    pitch,
                    distance,
                } => {
                    let yaw_r = yaw as f64;
                    let pitch_r = (pitch as f64).clamp(-1.45, 1.45);
                    let dist = (distance as f64).max(1.4);
                    let cam_pos = DVec3::new(
                        dist * pitch_r.cos() * yaw_r.cos(),
                        dist * pitch_r.sin(),
                        -dist * pitch_r.cos() * yaw_r.sin(),
                    );
                    let fwd = (-cam_pos).normalize();
                    // `+Z` is `+90° E` in `terranova-core`, so screen-right = `Y × fwd` keeps East on the right!
                    let right = DVec3::Y.cross(fwd).normalize();
                    let up = fwd.cross(right).normalize();
                    let aspect = w as f64 / h.max(1) as f64;
                    let fov_tan = (36.0_f64.to_radians() * 0.5).tan();
                    let (solar_yf, solar_df) = if climate.is_periodic_full_year {
                        (yf, 0.35)
                    } else {
                        let sim_day = climate.day_at_phase(yf);
                        let yr_len = params.year_length_earth_days.max(1.0);
                        let day_len_earth = (params.day_length_hours.max(0.5) / 24.0).max(1.0 / 24.0);
                        (
                            (sim_day / yr_len).rem_euclid(1.0),
                            if climate.config.interval.is_subdaily() {
                                (sim_day / day_len_earth).rem_euclid(1.0)
                            } else {
                                0.35
                            },
                        )
                    };
                    let sun_dir = orbit.primary_sun_dir(params, solar_yf, solar_df);
                    let tilt_rad = params.axial_tilt_deg.to_radians();

                    for y in 0..h {
                        let ndc_y = 1.0 - 2.0 * ((y as f64 + 0.5) / h as f64);
                        for x in 0..w {
                            let ndc_x = 2.0 * ((x as f64 + 0.5) / w as f64) - 1.0;
                            let rd = (fwd + right * (ndc_x * aspect * fov_tan) + up * (ndc_y * fov_tan))
                                .normalize();

                            let b_dot = cam_pos.dot(rd);
                            let c_dot = cam_pos.dot(cam_pos) - 1.0;
                            let disc = b_dot * b_dot - c_dot;
                            let t_planet = if disc >= 0.0 {
                                let t = -b_dot - disc.sqrt();
                                if t > 0.0 { Some(t) } else { None }
                            } else {
                                None
                            };

                            let mut col = [10.0_f64, 14.0, 24.0];
                            if let Some(tp) = t_planet {
                                let hit = (cam_pos + rd * tp).normalize();
                                let base = shade_weather_dir(hit);
                                let ndotl = (0.35 + 0.72 * hit.dot(sun_dir).max(0.0)).min(1.08);
                                let rim = (1.0 - (-rd).dot(hit).max(0.0)).powf(3.2) * 38.0;
                                col = [
                                    base[0] as f64 * ndotl + rim * 0.55,
                                    base[1] as f64 * ndotl + rim * 0.85,
                                    base[2] as f64 * ndotl + rim * 1.15,
                                ];
                                if let Some((rc, ra)) = eval_cpu_ring_hit(
                                    cam_pos, rd, tp, sun_dir, orbit, params, tilt_rad, solar_yf,
                                ) {
                                    for ch in 0..3 {
                                        col[ch] = col[ch] * (1.0 - ra) + rc[ch] * ra;
                                    }
                                }
                            } else if let Some((rc, ra)) = eval_cpu_ring_hit(
                                cam_pos, rd, 1e8, sun_dir, orbit, params, tilt_rad, solar_yf,
                            ) {
                                for ch in 0..3 {
                                    col[ch] = col[ch] * (1.0 - ra) + rc[ch] * ra;
                                }
                            }

                            let off = (y * w + x) * 4;
                            rgba[off] = col[0].clamp(0.0, 255.0) as u8;
                            rgba[off + 1] = col[1].clamp(0.0, 255.0) as u8;
                            rgba[off + 2] = col[2].clamp(0.0, 255.0) as u8;
                            rgba[off + 3] = 255;
                        }
                    }
                }
            }

            stamp_progress_bar(&mut rgba, w, h, yf as f32, [96, 212, 245]);
            rgba
        })
        .collect();

    write_animated_gif(path, frames_rgba, &cfg.gif)
}

#[cfg(test)]
mod tests {
    use super::*;
    use terranova_climate::{ClimateForcingConfig, ClimateSimConfig, simulate_annual_climate};
    use terranova_tectonics::{ScratchGenConfig, generate_from_scratch};

    #[test]
    fn animated_gif_writes_valid_gif89a_header() {
        let tmp = std::env::temp_dir().join("terranova_test_anim.gif");
        let f1 = vec![40u8, 90, 180, 255].repeat(32 * 16);
        let f2 = vec![90u8, 160, 80, 255].repeat(32 * 16);
        let opts = GifExportOptions {
            width: 32,
            height: 16,
            fps: 6,
            quant_speed: 20,
            loop_forever: true,
        };
        write_animated_gif(&tmp, vec![f1, f2], &opts).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(bytes.starts_with(b"GIF89a"), "expected valid GIF89a header");
        assert!(bytes.len() > 64);
    }

    #[test]
    fn sunset_gif_exports_cleanly_in_2d_and_3d() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());

        let tmp2d = std::env::temp_dir().join("terranova_test_sunset_2d.gif");
        let cfg2d = SunsetGifConfig {
            mode: SunsetGifMode::FixedClockAnnualSweep { day_frac: 0.5 },
            projection: SunsetGifProjection::Equirectangular2D,
            frame_count: 8,
            gif: GifExportOptions {
                width: 64,
                height: 32,
                fps: 8,
                quant_speed: 25,
                loop_forever: true,
            },
        };
        export_sunset_gif(&tmp2d, &mesh, &params, &orbit, &terrain, &cfg2d).unwrap();
        assert!(std::fs::read(&tmp2d).unwrap().starts_with(b"GIF89a"));
        let _ = std::fs::remove_file(tmp2d);

        let tmp3d = std::env::temp_dir().join("terranova_test_sunset_3d.gif");
        let cfg3d = SunsetGifConfig {
            mode: SunsetGifMode::DiurnalDaySweep { year_frac: 0.25 },
            projection: SunsetGifProjection::Globe3D {
                yaw: -0.4,
                pitch: 0.3,
                distance: 2.8,
            },
            frame_count: 8,
            gif: GifExportOptions {
                width: 48,
                height: 48,
                fps: 8,
                quant_speed: 25,
                loop_forever: true,
            },
        };
        export_sunset_gif(&tmp3d, &mesh, &params, &orbit, &terrain, &cfg3d).unwrap();
        assert!(std::fs::read(&tmp3d).unwrap().starts_with(b"GIF89a"));
        let _ = std::fs::remove_file(tmp3d);
    }

    #[test]
    fn weather_gif_exports_cleanly_in_2d() {
        let mesh = GeodesicMesh::build(3);
        let params = PlanetParams::default();
        let orbit = OrbitalSystem::default();
        let terrain = generate_from_scratch(&mesh, &params, &ScratchGenConfig::default());
        let clim_cfg = ClimateSimConfig {
            keyframe_count: 6,
            sim_level: 3,
            spinup_years: 1,
            ..Default::default()
        };
        let climate = simulate_annual_climate(
            &mesh,
            &terrain,
            &params,
            &orbit,
            &ClimateForcingConfig::default(),
            &clim_cfg,
        );
        let tmp = std::env::temp_dir().join("terranova_test_weather.gif");
        let cfg = WeatherGifConfig {
            layer: WeatherGifLayer::CompositeWeather,
            projection: SunsetGifProjection::Equirectangular2D,
            frame_count: 8,
            draw_flow_arrows: true,
            gif: GifExportOptions {
                width: 64,
                height: 32,
                fps: 8,
                quant_speed: 25,
                loop_forever: true,
            },
        };
        export_weather_gif(&tmp, &mesh, &params, &orbit, &terrain, &climate, &cfg).unwrap();
        assert!(std::fs::read(&tmp).unwrap().starts_with(b"GIF89a"));
        let _ = std::fs::remove_file(tmp);
    }
}
