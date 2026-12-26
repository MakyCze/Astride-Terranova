//! Exact diurnal & seasonal insolation, sunrise/sunset/twilight classification,
//! planetary ring & companion eclipse integration, and Weather Station annual solar profiles.

use std::f64::consts::PI;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::mesh::{lat_lon_from_unit, unit_from_lat_lon};
use crate::orbit::OrbitalSystem;
use crate::planet::PlanetParams;

/// Twilight & daylight classification based on primary star elevation above horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolarCondition {
    /// Sun above horizon (`> 0°`), unshadowed.
    Daylight,
    /// Sun above horizon (`> 0°`), significantly attenuated by planetary ring or companion eclipse.
    EclipsedDaylight,
    /// Sun between `0°` and `-6°` below horizon (golden hour / civil twilight).
    CivilTwilight,
    /// Sun between `-6°` and `-12°` below horizon.
    NauticalTwilight,
    /// Sun between `-12°` and `-18°` below horizon.
    AstronomicalTwilight,
    /// Sun below `-18°` (full astronomical night).
    Night,
}

impl SolarCondition {
    pub fn label(self) -> &'static str {
        match self {
            Self::Daylight => "Daylight",
            Self::EclipsedDaylight => "Ring/Moon Eclipse",
            Self::CivilTwilight => "Civil Twilight",
            Self::NauticalTwilight => "Nautical Twilight",
            Self::AstronomicalTwilight => "Astro. Twilight",
            Self::Night => "Night",
        }
    }
}

/// Clickable surface probe / city pin used for annual Sunrise/Sunset/Ring-Eclipse charts
/// (Milestone 3) and Climate Climographs / Wind Roses (Milestone 4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeatherStation {
    pub id: u32,
    pub name: String,
    pub pos_unit: DVec3,
    pub color_rgb: [u8; 3],
}

impl WeatherStation {
    pub fn lat_lon_deg(&self) -> (f64, f64) {
        let (lat, lon) = lat_lon_from_unit(self.pos_unit);
        (lat.to_degrees(), lon.to_degrees())
    }

    /// Eight iconic real-world Earth verification stations spanning rainforest, desert, monsoon,
    /// Gulf Stream maritime Europe, US East Coast, Kuroshio Asia, Arctic sea ice, and Antarctica.
    pub fn earth_reference_stations() -> Vec<Self> {
        let mk = |id: u32, name: &str, lat_deg: f64, lon_deg: f64, color_rgb: [u8; 3]| Self {
            id,
            name: name.to_owned(),
            pos_unit: unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians()),
            color_rgb,
        };
        vec![
            mk(1, "Manaus (Amazon)", -3.1, -60.0, [78, 224, 126]),
            mk(2, "Tamanrasset (Sahara)", 22.8, 5.5, [248, 198, 86]),
            mk(3, "Mumbai (Monsoon)", 19.1, 72.9, [88, 196, 255]),
            mk(4, "London (Gulf Stream)", 51.5, -0.1, [142, 232, 184]),
            mk(5, "New York (Mid-Lat)", 40.7, -74.0, [255, 168, 92]),
            mk(6, "Tokyo (Kuroshio)", 35.7, 139.7, [255, 126, 168]),
            mk(7, "North Pole (Arctic Ice)", 85.0, 0.0, [196, 238, 255]),
            mk(8, "Vostok (Antarctica)", -78.5, 106.9, [232, 244, 255]),
        ]
    }
}

/// Instantaneous top-of-atmosphere & zenith-attenuated surface solar state at `(year_frac, day_frac)`.
#[derive(Debug, Clone, Copy)]
pub struct InstantSolarSample {
    /// Primary star elevation angle above local horizon in degrees (`-90°..+90°`).
    pub primary_elevation_deg: f64,
    /// Unoccluded total direct TOA irradiance from all enabled stars (W/m²).
    pub clear_flux_w_m2: f64,
    /// Net TOA irradiance after planetary ring shadows, companion eclipses, and optional ring-shine (W/m²).
    pub net_flux_w_m2: f64,
    /// Clear-sky surface shortwave irradiance after Kasten–Young slant air-mass scattering & absorption (W/m²).
    pub surface_sw_flux_w_m2: f64,
    /// Ring transmittance for the primary star (`0.0..1.0`).
    pub ring_transmittance: f64,
    /// Companion body eclipse transmittance for the primary star (`0.0..1.0`).
    pub companion_transmittance: f64,
    /// Reflected diffuse ring-shine flux (W/m²).
    pub ring_shine_w_m2: f64,
    /// Classification (Daylight, Eclipsed, Civil/Nautical/Astro Twilight, Night).
    pub condition: SolarCondition,
}

/// Kasten–Young (1989) atmospheric optical air mass `m(elev_deg)` and clear-sky shortwave transmittance.
/// Properly weakens low-angle grazing sunlight at polar latitudes (24h polar summer sun at 66.5° zenith!)
/// while approaching 1.0 seamlessly in vacuum (`p_bar = 0`).
#[inline]
pub fn clear_sky_sw_transmittance(sin_el: f64, elev_deg: f64, pressure_bar: f64) -> f64 {
    if sin_el <= 0.0 {
        return 0.0;
    }
    if pressure_bar <= 1e-5 {
        return 1.0;
    }
    let air_mass = (1.0 / (sin_el + 0.15 * (elev_deg.max(0.0) + 3.885).powf(-1.253))).clamp(1.0, 38.0);
    (-0.242 * pressure_bar.powf(0.55) * air_mass.powf(0.72)).exp().clamp(0.02, 1.0)
}

/// Evaluates instantaneous insolation across all enabled stars, rings, and companion eclipses.
pub fn evaluate_instant_solar(
    surface_unit: DVec3,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    year_frac: f64,
    day_frac: f64,
) -> InstantSolarSample {
    let stars = orbit.star_illuminations(params, year_frac, day_frac);

    let mut clear_flux = 0.0_f64;
    let mut net_flux = 0.0_f64;
    let mut surf_sw_flux = 0.0_f64;
    let mut ring_shine = 0.0_f64;
    let p_bar = params.effective_pressure_bar();

    let mut primary_elev_deg = -90.0_f64;
    let mut primary_ring_t = 1.0_f64;
    let mut primary_comp_t = 1.0_f64;

    for (idx, star) in stars.iter().enumerate() {
        let sin_el = surface_unit.dot(star.dir).clamp(-1.0, 1.0);
        let elev_deg = sin_el.asin().to_degrees();
        let ring_t = if sin_el > -0.02 {
            orbit.total_ring_transmittance(surface_unit, star.dir, params, year_frac)
        } else {
            1.0
        };
        let comp_t = if sin_el > -0.02 {
            orbit.total_companion_transmittance(surface_unit, star.dir, params, year_frac, day_frac)
        } else {
            1.0
        };
        let rs = orbit.ring_shine_flux_w_m2(
            surface_unit,
            star.dir,
            star.flux_w_m2,
            params,
            year_frac,
        );

        if sin_el > 0.0 {
            let direct = star.flux_w_m2 * sin_el;
            let net_dir = direct * ring_t * comp_t;
            clear_flux += direct;
            net_flux += net_dir;
            let tau_sw = clear_sky_sw_transmittance(sin_el, elev_deg, p_bar);
            surf_sw_flux += net_dir * tau_sw;
        }
        ring_shine += rs;
        net_flux += rs;
        surf_sw_flux += rs * if p_bar > 1e-5 { 0.78 } else { 1.0 };

        if idx == 0 {
            primary_elev_deg = elev_deg;
            primary_ring_t = ring_t;
            primary_comp_t = comp_t;
        }
    }

    let condition = if primary_elev_deg > 0.0 {
        if primary_ring_t * primary_comp_t < 0.72 {
            SolarCondition::EclipsedDaylight
        } else {
            SolarCondition::Daylight
        }
    } else if primary_elev_deg > -6.0 {
        SolarCondition::CivilTwilight
    } else if primary_elev_deg > -12.0 {
        SolarCondition::NauticalTwilight
    } else if primary_elev_deg > -18.0 {
        SolarCondition::AstronomicalTwilight
    } else {
        SolarCondition::Night
    };

    InstantSolarSample {
        primary_elevation_deg: primary_elev_deg,
        clear_flux_w_m2: clear_flux,
        net_flux_w_m2: net_flux,
        surface_sw_flux_w_m2: surf_sw_flux,
        ring_transmittance: primary_ring_t,
        companion_transmittance: primary_comp_t,
        ring_shine_w_m2: ring_shine,
        condition,
    }
}

/// Integrated solar summary across 1 full local rotation at `(surface_unit, year_frac)`.
#[derive(Debug, Clone)]
pub struct DaySolarSummary {
    pub year_frac: f64,
    /// Local solar sunrise hour (`0..day_length_hours`), `None` if Polar Day or Polar Night.
    pub sunrise_local_h: Option<f64>,
    /// Local solar sunset hour (`0..day_length_hours`), `None` if Polar Day or Polar Night.
    pub sunset_local_h: Option<f64>,
    /// Total hours of geometric daylight (`0..day_length_hours`).
    pub daylight_hours: f64,
    /// Total hours of civil+nautical twilight (`-12°..0°`).
    pub twilight_hours: f64,
    /// True if sun stays above horizon all day.
    pub polar_day: bool,
    /// True if sun stays below horizon all day.
    pub polar_night: bool,
    /// Daily-mean TOA insolation without rings/eclipses (W/m²).
    pub daily_mean_clear_w_m2: f64,
    /// Daily-mean net TOA insolation with ring shadows, eclipses, and ring-shine (W/m²).
    pub daily_mean_net_w_m2: f64,
    /// Daily-mean clear-sky surface shortwave flux after zenith air-mass scattering & absorption (W/m²).
    pub daily_mean_surface_sw_w_m2: f64,
    /// Flux-weighted mean solar elevation sine `sin(elev) = cos(zenith)` during daylight (for Fresnel ocean albedo).
    pub mean_daylight_cos_zenith: f64,
    /// Fraction of daily clear-sky sunlight lost to ring/companion shadows (`0.0..1.0`).
    pub ring_shadow_loss_frac: f64,
    /// Hours during this local day when the sun is above the horizon AND attenuated by ring shadow.
    pub ring_eclipse_hours: f64,
    /// Local-hour condition timeline (`n_bins` samples from local `0h` midnight -> noon -> `day_len`).
    pub hourly_conditions: Vec<SolarCondition>,
}

/// Integrates one full local solar day at `(surface_unit, year_frac)` using `n_samples` time steps
/// centered around local solar noon (`local_hour = day_length_hours / 2`).
pub fn compute_day_solar_summary(
    surface_unit: DVec3,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    year_frac: f64,
    n_samples: usize,
) -> DaySolarSummary {
    let n_samples = n_samples.clamp(12, 96);
    let (lat, lon) = lat_lon_from_unit(surface_unit);
    let day_len = params.day_length_hours.max(1.0);

    // Tidally locked worlds have permanent sun position at `(lat, lon)` for a given `year_frac`,
    // except companion eclipses which still sweep across `day_frac`!
    if params.tidally_locked {
        let has_comp = orbit.occluders.iter().any(|o| matches!(o, crate::orbit::Occluder::Companion(c) if c.enabled));
        if !has_comp {
            let s = evaluate_instant_solar(surface_unit, params, orbit, year_frac, 0.5);
            let is_day = s.primary_elevation_deg > 0.0;
            let is_twi = s.primary_elevation_deg <= 0.0 && s.primary_elevation_deg > -12.0;
            let loss = if s.clear_flux_w_m2 > 1e-3 {
                (1.0 - (s.net_flux_w_m2 - s.ring_shine_w_m2).max(0.0) / s.clear_flux_w_m2)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };
            return DaySolarSummary {
                year_frac,
                sunrise_local_h: None,
                sunset_local_h: None,
                daylight_hours: if is_day { day_len } else { 0.0 },
                twilight_hours: if is_twi { day_len } else { 0.0 },
                polar_day: is_day,
                polar_night: !is_day,
                daily_mean_clear_w_m2: s.clear_flux_w_m2,
                daily_mean_net_w_m2: s.net_flux_w_m2,
                daily_mean_surface_sw_w_m2: s.surface_sw_flux_w_m2,
                mean_daylight_cos_zenith: s.primary_elevation_deg.to_radians().sin().max(0.0),
                ring_shadow_loss_frac: loss,
                ring_eclipse_hours: if s.condition == SolarCondition::EclipsedDaylight {
                    day_len
                } else {
                    0.0
                },
                hourly_conditions: vec![s.condition; n_samples],
            };
        }
        let mut clear_s = 0.0_f64;
        let mut net_s = 0.0_f64;
        let mut sw_s = 0.0_f64;
        let mut shine_s = 0.0_f64;
        let mut ecl_c = 0usize;
        let mut conds = Vec::with_capacity(n_samples);
        let mut last_el = 0.0_f64;
        for k in 0..n_samples {
            let df = (k as f64 + 0.5) / n_samples as f64;
            let s = evaluate_instant_solar(surface_unit, params, orbit, year_frac, df);
            clear_s += s.clear_flux_w_m2;
            net_s += s.net_flux_w_m2;
            sw_s += s.surface_sw_flux_w_m2;
            shine_s += s.ring_shine_w_m2;
            last_el = s.primary_elevation_deg;
            if s.condition == SolarCondition::EclipsedDaylight {
                ecl_c += 1;
            }
            conds.push(s.condition);
        }
        let inv_n = 1.0 / n_samples as f64;
        let is_day = last_el > 0.0;
        let is_twi = last_el <= 0.0 && last_el > -12.0;
        let dc = clear_s * inv_n;
        let dn = net_s * inv_n;
        let ds = shine_s * inv_n;
        let loss = if dc > 1e-3 {
            (1.0 - (dn - ds).max(0.0) / dc).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return DaySolarSummary {
            year_frac,
            sunrise_local_h: None,
            sunset_local_h: None,
            daylight_hours: if is_day { day_len } else { 0.0 },
            twilight_hours: if is_twi { day_len } else { 0.0 },
            polar_day: is_day,
            polar_night: !is_day,
            daily_mean_clear_w_m2: dc,
            daily_mean_net_w_m2: dn,
            daily_mean_surface_sw_w_m2: sw_s * inv_n,
            mean_daylight_cos_zenith: last_el.to_radians().sin().max(0.0),
            ring_shadow_loss_frac: loss,
            ring_eclipse_hours: (ecl_c as f64) * inv_n * day_len,
            hourly_conditions: conds,
        };
    }

    // Offset planetary clock so `local_frac = 0.5` puts the primary sun directly on `lon` (local solar noon)
    // and `day_frac` always advances forward in time as `local_frac` sweeps 0.0 -> 1.0!
    let dir_sign = if params.retrograde { 1.0 } else { -1.0 };
    let lon_offset = lon / (2.0 * PI); // [-0.5, 0.5]
    let primary_phase_frac = orbit
        .lights
        .iter()
        .find(|l| l.enabled)
        .map(|l| l.phase_offset_deg / 360.0)
        .unwrap_or(0.0);

    let mut clear_sum = 0.0_f64;
    let mut net_sum = 0.0_f64;
    let mut surf_sw_sum = 0.0_f64;
    let mut cos_z_num = 0.0_f64;
    let mut cos_z_den = 0.0_f64;
    let mut shine_sum = 0.0_f64;
    let mut day_count = 0usize;
    let mut twi_count = 0usize;
    let mut ecl_count = 0usize;
    let mut hourly_conditions = Vec::with_capacity(n_samples);

    let mut first_day_frac: Option<f64> = None;
    let mut last_day_frac: Option<f64> = None;

    for k in 0..n_samples {
        let local_frac = (k as f64 + 0.5) / n_samples as f64; // 0 = local midnight, 0.5 = local noon
        // subsolar_lon = dir_sign * (day_frac - 0.5) * TAU + primary_phase_rad (mod TAU)
        // Setting subsolar_lon == lon at local_frac == 0.5 gives:
        let day_frac = (local_frac + dir_sign * (lon_offset - primary_phase_frac)).rem_euclid(1.0);
        // Evaluate at the point's latitude/longitude directly
        let sample = evaluate_instant_solar(
            unit_from_lat_lon(lat, lon),
            params,
            orbit,
            year_frac,
            day_frac,
        );
        clear_sum += sample.clear_flux_w_m2;
        net_sum += sample.net_flux_w_m2;
        surf_sw_sum += sample.surface_sw_flux_w_m2;
        if sample.primary_elevation_deg > 0.0 && sample.surface_sw_flux_w_m2 > 0.0 {
            let cz = sample.primary_elevation_deg.to_radians().sin().clamp(0.0, 1.0);
            cos_z_num += cz * sample.surface_sw_flux_w_m2;
            cos_z_den += sample.surface_sw_flux_w_m2;
        }
        shine_sum += sample.ring_shine_w_m2;
        hourly_conditions.push(sample.condition);

        if sample.primary_elevation_deg > 0.0 {
            day_count += 1;
            if first_day_frac.is_none() {
                first_day_frac = Some(local_frac);
            }
            last_day_frac = Some(local_frac);
            if sample.condition == SolarCondition::EclipsedDaylight {
                ecl_count += 1;
            }
        } else if sample.primary_elevation_deg > -12.0 {
            twi_count += 1;
        }
    }

    let inv_n = 1.0 / n_samples as f64;
    let daily_clear = clear_sum * inv_n;
    let daily_net = net_sum * inv_n;
    let daily_shine = shine_sum * inv_n;
    let polar_day = day_count == n_samples;
    let polar_night = day_count == 0;

    // Exact analytical sunrise/sunset refinement using primary declination for crisp symmetry
    // Clamp latitude away from ±90° so `tan(±90°) * 1e-16` never amplifies equinox rounding error!
    let primary_dec = orbit.star_illuminations(params, year_frac, 0.5)[0].declination_rad;
    let lat_safe = lat.clamp(-89.99_f64.to_radians(), 89.99_f64.to_radians());
    let cos_h0 = if primary_dec.abs() < 1e-7 {
        0.0
    } else {
        -(lat_safe.tan() * primary_dec.tan())
    };
    let (sunrise_local_h, sunset_local_h, daylight_hours) = if cos_h0 <= -1.0 {
        (None, None, day_len)
    } else if cos_h0 >= 1.0 {
        (None, None, 0.0)
    } else {
        let h0_frac = cos_h0.acos() / (2.0 * PI); // half-day fraction
        let dl = (2.0 * h0_frac * day_len).clamp(0.0, day_len);
        (
            Some(((0.5 - h0_frac) * day_len).clamp(0.0, day_len)),
            Some(((0.5 + h0_frac) * day_len).clamp(0.0, day_len)),
            dl,
        )
    };

    // Fallback to numerical sunrise/sunset if multi-star altered daylight bounds
    let (sr_h, ss_h) = if orbit.lights.iter().filter(|l| l.enabled).count() <= 1 {
        (sunrise_local_h, sunset_local_h)
    } else if polar_day || polar_night {
        (None, None)
    } else {
        (
            first_day_frac.map(|f| f * day_len),
            last_day_frac.map(|f| f * day_len),
        )
    };

    let loss = if daily_clear > 1e-3 {
        (1.0 - (daily_net - daily_shine).max(0.0) / daily_clear).clamp(0.0, 1.0)
    } else {
        0.0
    };

    DaySolarSummary {
        year_frac,
        sunrise_local_h: sr_h,
        sunset_local_h: ss_h,
        daylight_hours,
        twilight_hours: (twi_count as f64 * inv_n) * day_len,
        polar_day,
        polar_night,
        daily_mean_clear_w_m2: daily_clear,
        daily_mean_net_w_m2: daily_net,
        daily_mean_surface_sw_w_m2: surf_sw_sum * inv_n,
        mean_daylight_cos_zenith: if cos_z_den > 1e-6 {
            (cos_z_num / cos_z_den).clamp(0.0, 1.0)
        } else {
            0.0
        },
        ring_shadow_loss_frac: loss,
        ring_eclipse_hours: (ecl_count as f64 * inv_n) * day_len,
        hourly_conditions,
    }
}

/// Full-year solar profile at a pinned Weather Station (used for interactive annual Sunrise/Sunset/
/// Twilight & Ring-Eclipse charts and annual insolation graphs).
#[derive(Debug, Clone)]
pub struct AnnualSolarProfile {
    pub days: Vec<DaySolarSummary>,
    pub annual_mean_clear_w_m2: f64,
    pub annual_mean_net_w_m2: f64,
    pub min_daylight_hours: f64,
    pub max_daylight_hours: f64,
    pub max_ring_loss_frac: f64,
    pub days_with_ring_eclipse: usize,
}

pub fn compute_annual_solar_profile(
    surface_unit: DVec3,
    params: &PlanetParams,
    orbit: &OrbitalSystem,
    n_dates: usize,
    n_hour_bins: usize,
) -> AnnualSolarProfile {
    let n_dates = n_dates.clamp(12, 120);
    let mut days = Vec::with_capacity(n_dates);
    let mut clear_sum = 0.0_f64;
    let mut net_sum = 0.0_f64;
    let mut min_dl = f64::INFINITY;
    let mut max_dl = 0.0_f64;
    let mut max_loss = 0.0_f64;
    let mut ecl_days = 0usize;

    for d in 0..n_dates {
        let yf = (d as f64 + 0.5) / n_dates as f64;
        let summary = compute_day_solar_summary(surface_unit, params, orbit, yf, n_hour_bins);
        clear_sum += summary.daily_mean_clear_w_m2;
        net_sum += summary.daily_mean_net_w_m2;
        min_dl = min_dl.min(summary.daylight_hours);
        max_dl = max_dl.max(summary.daylight_hours);
        max_loss = max_loss.max(summary.ring_shadow_loss_frac);
        if summary.ring_eclipse_hours > 0.01 {
            ecl_days += 1;
        }
        days.push(summary);
    }

    let inv = 1.0 / n_dates as f64;
    AnnualSolarProfile {
        days,
        annual_mean_clear_w_m2: clear_sum * inv,
        annual_mean_net_w_m2: net_sum * inv,
        min_daylight_hours: if min_dl.is_finite() { min_dl } else { 0.0 },
        max_daylight_hours: max_dl,
        max_ring_loss_frac: max_loss,
        days_with_ring_eclipse: ecl_days,
    }
}

/// Human-readable seasonal phase label for `year_frac in [0, 1)`.
pub fn season_label(year_frac: f64) -> &'static str {
    let f = year_frac.rem_euclid(1.0);
    if f < 0.06 || f >= 0.94 {
        "N. Vernal Equinox"
    } else if f < 0.19 {
        "N. Spring / S. Autumn"
    } else if f < 0.31 {
        "N. Summer Solstice"
    } else if f < 0.44 {
        "N. Late Summer / S. Winter"
    } else if f < 0.56 {
        "N. Autumnal Equinox"
    } else if f < 0.69 {
        "N. Autumn / S. Spring"
    } else if f < 0.81 {
        "N. Winter Solstice"
    } else {
        "N. Late Winter / S. Summer"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::{Occluder, PlanetaryRing};

    #[test]
    fn earth_equinox_and_solstice_daylight_hours_match_astronomy() {
        let params = PlanetParams::default(); // 23.44 deg tilt, 24h day
        let orbit = OrbitalSystem::default();

        // At vernal equinox (year_frac = 0.0), 45°N has ~12h daylight AND noon=Daylight / midnight=Night!
        let p45 = unit_from_lat_lon(45.0_f64.to_radians(), 0.0);
        let eq = compute_day_solar_summary(p45, &params, &orbit, 0.0, 48);
        assert!(
            (eq.daylight_hours - 12.0).abs() < 0.2,
            "equinox daylight={}",
            eq.daylight_hours
        );
        // Verify local solar noon (slot 24 = 12:15) is Daylight and local midnight (slot 0 = 00:15) is Night!
        assert_eq!(eq.hourly_conditions[24], SolarCondition::Daylight);
        assert_eq!(eq.hourly_conditions[0], SolarCondition::Night);
        // Direct instant check: day_frac = 0.5 (12:00 UTC) must put sun overhead at lon = 0°
        let noon_0 = evaluate_instant_solar(unit_from_lat_lon(0.0, 0.0), &params, &orbit, 0.0, 0.5);
        let mid_0 = evaluate_instant_solar(unit_from_lat_lon(0.0, 0.0), &params, &orbit, 0.0, 0.0);
        assert!(noon_0.primary_elevation_deg > 80.0, "noon elev={}", noon_0.primary_elevation_deg);
        assert!(mid_0.primary_elevation_deg < -80.0, "midnight elev={}", mid_0.primary_elevation_deg);

        // At N. summer solstice (year_frac = 0.25), 75°N has 24h polar day and 75°S has 0h polar night
        let p75n = unit_from_lat_lon(75.0_f64.to_radians(), 0.0);
        let p75s = unit_from_lat_lon((-75.0_f64).to_radians(), 0.0);
        let sum_n = compute_day_solar_summary(p75n, &params, &orbit, 0.25, 48);
        let sum_s = compute_day_solar_summary(p75s, &params, &orbit, 0.25, 48);
        assert!(sum_n.polar_day && (sum_n.daylight_hours - 24.0).abs() < 0.1);
        assert!(sum_s.polar_night && sum_s.daylight_hours < 0.1);
    }

    #[test]
    fn ringed_world_annual_profile_detects_winter_ring_eclipses() {
        let params = PlanetParams::default();
        let mut orbit = OrbitalSystem::default();
        if let Some(Occluder::Ring(ring)) = orbit.occluders.first_mut() {
            *ring = PlanetaryRing {
                enabled: true,
                inner_altitude_km: 2_500.0,
                outer_altitude_km: 26_000.0,
                inclination_deg: 0.0,
                ..Default::default()
            };
        }
        let mid_north = unit_from_lat_lon(25.0_f64.to_radians(), 0.0);
        let prof = compute_annual_solar_profile(mid_north, &params, &orbit, 36, 36);
        assert!(
            prof.days_with_ring_eclipse > 4,
            "expected ring eclipse days in winter, got {}",
            prof.days_with_ring_eclipse
        );
        assert!(prof.annual_mean_net_w_m2 < prof.annual_mean_clear_w_m2);
    }
}
