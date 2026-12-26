//! Multi-body Light Source & Occluder system (stars, planetary rings, companion bodies)
//! plus exact insolation geometry and Beer-Lambert ring shadow transmittance.

use std::f64::consts::{PI, TAU};

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::planet::PlanetParams;

pub const KM_PER_AU: f64 = 149_597_870.7;
pub const KM_PER_MILE: f64 = 1.609_344;

/// Distance display/input unit for Stars and Companion Moons/Planets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DistanceUnit {
    #[default]
    Km,
    Miles,
    Au,
}

impl DistanceUnit {
    pub const ALL: [Self; 3] = [Self::Km, Self::Miles, Self::Au];

    pub fn label(self) -> &'static str {
        match self {
            Self::Km => "km",
            Self::Miles => "miles",
            Self::Au => "AU",
        }
    }

    #[inline]
    pub fn from_km(self, km: f64) -> f64 {
        match self {
            Self::Km => km,
            Self::Miles => km / KM_PER_MILE,
            Self::Au => km / KM_PER_AU,
        }
    }

    #[inline]
    pub fn to_km(self, val: f64) -> f64 {
        match self {
            Self::Km => val,
            Self::Miles => val * KM_PER_MILE,
            Self::Au => val * KM_PER_AU,
        }
    }

    #[inline]
    pub fn from_au(self, au: f64) -> f64 {
        self.from_km(au * KM_PER_AU)
    }

    #[inline]
    pub fn to_au(self, val: f64) -> f64 {
        self.to_km(val) / KM_PER_AU
    }
}

fn default_star_unit() -> DistanceUnit {
    DistanceUnit::Au
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightSource {
    pub name: String,
    pub enabled: bool,
    /// Relative bolometric luminosity (1.0 = Sol).
    pub luminosity_solar: f64,
    /// Effective color temperature in Kelvin (e.g., 5778 K Sol, 8000 K Astride).
    pub color_temp_k: f64,
    /// Orbital distance from planet in AU.
    pub distance_au: f64,
    /// Preferred display/edit unit for distance (`km`, `miles`, or `AU`).
    #[serde(default = "default_star_unit")]
    pub distance_unit: DistanceUnit,
    /// Phase offset along orbital longitude in degrees (useful for binary/multi-star setups).
    pub phase_offset_deg: f64,
    /// Orbital plane inclination relative to ecliptic in degrees.
    pub inclination_deg: f64,
}

impl Default for LightSource {
    fn default() -> Self {
        Self {
            name: "Primary Star".to_owned(),
            enabled: true,
            luminosity_solar: 1.0,
            color_temp_k: 5_778.0,
            distance_au: 1.0,
            distance_unit: DistanceUnit::Au,
            phase_offset_deg: 0.0,
            inclination_deg: 0.0,
        }
    }
}

impl LightSource {
    /// Top-of-atmosphere solar constant `S_0` in W/m^2 at this star's distance.
    pub fn solar_constant_w_m2(&self) -> f64 {
        1_361.0 * self.luminosity_solar / self.distance_au.max(0.05).powi(2)
    }

    /// Approximate RGB star tint from blackbody color temperature.
    pub fn tint_rgb(&self) -> [f32; 3] {
        let t = (self.color_temp_k / 100.0).clamp(15.0, 200.0);
        let r = if t <= 66.0 {
            1.0
        } else {
            (1.292936 * (t - 60.0).powf(-0.133205)).clamp(0.0, 1.0)
        };
        let g = if t <= 66.0 {
            (0.390081 * t.ln() - 0.631841).clamp(0.0, 1.0)
        } else {
            (1.129891 * (t - 60.0).powf(-0.075515)).clamp(0.0, 1.0)
        };
        let b = if t >= 66.0 {
            1.0
        } else if t <= 19.0 {
            0.0
        } else {
            (0.543207 * (t - 10.0).ln() - 1.196254).clamp(0.0, 1.0)
        };
        [r as f32, g as f32, b as f32]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RingReferenceFrame {
    /// Ring stays fixed at `inclination_deg` relative to the planet's equatorial plane (co-tilts with axial tilt).
    EquatorialLocked,
    /// Ring plane stays fixed in inertial/orbital space regardless of planet axial tilt.
    InertialLocked,
}

impl RingReferenceFrame {
    pub fn label(self) -> &'static str {
        match self {
            Self::EquatorialLocked => "Equatorial-Locked",
            Self::InertialLocked => "Inertial / Orbital-Locked",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RingPreset {
    CassiniMultiBand,
    ThreeBandResia,
    UniformDense,
    DelicateRinglets,
}

impl RingPreset {
    pub const ALL: [Self; 4] = [
        Self::CassiniMultiBand,
        Self::ThreeBandResia,
        Self::UniformDense,
        Self::DelicateRinglets,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CassiniMultiBand => "Cassini Multi-Band",
            Self::ThreeBandResia => "3-Band Broad Ring",
            Self::UniformDense => "Uniform Band",
            Self::DelicateRinglets => "Fine Ringlets",
        }
    }
}

/// 1D radial optical depth profile `tau(r)` sampled across `[inner_alt, outer_alt]`.
/// Supports both auto-generation and direct UI brush painting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingBandProfile {
    /// Optical depth samples (`0.0` = transparent gap, `~1.5..3.5` = dense opaque band).
    pub optical_depth: Vec<f32>,
}

impl Default for RingBandProfile {
    fn default() -> Self {
        Self::generate(RingPreset::CassiniMultiBand, 128, 42)
    }
}

impl RingBandProfile {
    pub fn generate(preset: RingPreset, bins: usize, seed: u64) -> Self {
        let bins = bins.clamp(16, 512);
        let mut optical_depth = vec![0.0_f32; bins];

        for (i, slot) in optical_depth.iter_mut().enumerate() {
            let t = (i as f64 + 0.5) / (bins as f64);
            let h = hash_f64(seed.wrapping_add(i as u64));
            let fine = ((t * 47.0 + seed as f64).sin() * 0.5 + 0.5) * 0.16;

            let val = match preset {
                RingPreset::UniformDense => {
                    let edge = smoothstep(0.0, 0.05, t) * smoothstep(1.0, 0.94, t);
                    edge * (1.25 + fine * 0.3)
                }
                RingPreset::CassiniMultiBand => {
                    // C ring (faint inner), B ring (dense), Cassini gap, A ring + Encke gap
                    let c_ring = if t < 0.24 { 0.28 + 0.12 * t / 0.24 } else { 0.0 };
                    let b_ring = if (0.24..0.60).contains(&t) {
                        1.55 + 0.35 * ((t - 0.24) * 18.0).sin().abs()
                    } else {
                        0.0
                    };
                    let cassini_gap = (0.60..0.68).contains(&t);
                    let a_ring = if (0.68..0.96).contains(&t) {
                        0.95 + 0.20 * ((t - 0.68) * 28.0).cos().abs()
                    } else {
                        0.0
                    };
                    let encke_gap = (0.87..0.895).contains(&t);
                    if cassini_gap || encke_gap {
                        0.04
                    } else {
                        let edge = smoothstep(0.0, 0.04, t) * smoothstep(1.0, 0.96, t);
                        (c_ring + b_ring + a_ring + fine * 0.5) * edge
                    }
                }
                RingPreset::ThreeBandResia => {
                    let b1 = if (0.04..0.30).contains(&t) { 1.15 } else { 0.0 };
                    let b2 = if (0.37..0.66).contains(&t) { 1.50 } else { 0.0 };
                    let b3 = if (0.73..0.95).contains(&t) { 0.85 } else { 0.0 };
                    let mod_w = 0.82 + 0.18 * ((t * 65.0).sin() + h * 0.4);
                    (b1 + b2 + b3) * mod_w.max(0.0)
                }
                RingPreset::DelicateRinglets => {
                    let waves = ((t * 34.0 * PI).sin().abs().powf(3.0))
                        * (0.6 + 0.6 * (t * 9.0 * PI).cos().abs());
                    let edge = smoothstep(0.0, 0.05, t) * smoothstep(1.0, 0.95, t);
                    (waves * 1.45 * edge).max(0.0)
                }
            };
            *slot = val.clamp(0.0, 4.0) as f32;
        }

        Self { optical_depth }
    }

    #[inline]
    pub fn sample_tau(&self, t_norm: f64) -> f64 {
        if self.optical_depth.is_empty() || !(0.0..=1.0).contains(&t_norm) {
            return 0.0;
        }
        let n = self.optical_depth.len();
        let f = t_norm * (n - 1) as f64;
        let i0 = (f.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let frac = f - i0 as f64;
        self.optical_depth[i0] as f64 * (1.0 - frac) + self.optical_depth[i1] as f64 * frac
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanetaryRing {
    pub name: String,
    pub enabled: bool,
    /// Ring inner edge altitude above planet surface (km).
    pub inner_altitude_km: f64,
    /// Ring outer edge altitude above planet surface (km).
    pub outer_altitude_km: f64,
    /// Inclination angle compared to planet equator (degrees, 0° by default).
    pub inclination_deg: f64,
    /// Ascending node longitude (degrees).
    pub ascending_node_deg: f64,
    /// Equatorial-locked vs Inertial-locked ring orientation.
    pub frame: RingReferenceFrame,
    /// Global optical-depth multiplier.
    pub opacity_scale: f32,
    /// Bond albedo of ring particles (for reflected ring-shine onto the winter/night hemisphere).
    pub albedo: f32,
    /// Ring tint color (sRGB 0..1).
    pub color_rgb: [f32; 3],
    /// Radial multi-band optical depth profile.
    pub profile: RingBandProfile,
}

impl Default for PlanetaryRing {
    fn default() -> Self {
        Self {
            name: "Main Ring System".to_owned(),
            enabled: false,
            inner_altitude_km: 3_500.0,
            outer_altitude_km: 18_500.0,
            inclination_deg: 0.0,
            ascending_node_deg: 0.0,
            frame: RingReferenceFrame::EquatorialLocked,
            opacity_scale: 1.0,
            albedo: 0.45,
            color_rgb: [0.85, 0.80, 0.72],
            profile: RingBandProfile::default(),
        }
    }
}

impl PlanetaryRing {
    /// Unit normal vector of the ring plane in the planet's equatorial frame (`+Y` = North Pole).
    pub fn plane_normal_planet_frame(&self, axial_tilt_rad: f64, year_frac: f64) -> DVec3 {
        let inc = self.inclination_deg.to_radians();
        let node = self.ascending_node_deg.to_radians();
        match self.frame {
            RingReferenceFrame::EquatorialLocked => {
                // Tilted by `inc` from planet's +Y axis around `node`
                DVec3::new(inc.sin() * node.sin(), inc.cos(), -inc.sin() * node.cos()).normalize()
            }
            RingReferenceFrame::InertialLocked => {
                // Fixed in orbital ecliptic frame, rotated into the tilted planet equatorial frame
                // FIRST (around X by -axial_tilt), then precessed in longitude by `year_frac * TAU`
                // so even 0°-inclination ecliptic rings sweep realistically across seasons!
                let n_orb = DVec3::new(inc.sin() * node.sin(), inc.cos(), -inc.sin() * node.cos());
                let ca = axial_tilt_rad.cos();
                let sa = axial_tilt_rad.sin();
                let n_eq = DVec3::new(
                    n_orb.x,
                    n_orb.y * ca + n_orb.z * sa,
                    -n_orb.y * sa + n_orb.z * ca,
                );
                let phi = year_frac * TAU;
                DVec3::new(
                    n_eq.x * phi.cos() + n_eq.z * phi.sin(),
                    n_eq.y,
                    -n_eq.x * phi.sin() + n_eq.z * phi.cos(),
                )
                .normalize()
            }
        }
    }

    /// Computes Beer-Lambert sunlight transmission `T in [0, 1]` through this ring
    /// for a surface point `surface_unit` (on unit sphere) looking toward `sun_dir`.
    pub fn shadow_transmittance(
        &self,
        surface_unit: DVec3,
        sun_dir: DVec3,
        planet_radius_km: f64,
        axial_tilt_rad: f64,
        year_frac: f64,
    ) -> f64 {
        if !self.enabled || self.outer_altitude_km <= self.inner_altitude_km {
            return 1.0;
        }
        let n_ring = self.plane_normal_planet_frame(axial_tilt_rad, year_frac);
        let denom = n_ring.dot(sun_dir);
        if denom.abs() < 1e-6 {
            return 1.0;
        }
        let s = -n_ring.dot(surface_unit) / denom;
        if s <= 0.0 {
            return 1.0;
        }
        let hit = surface_unit + sun_dir * s;
        let r_hit_norm = hit.length();
        let r_in = 1.0 + self.inner_altitude_km / planet_radius_km.max(1.0);
        let r_out = 1.0 + self.outer_altitude_km / planet_radius_km.max(1.0);
        if r_hit_norm < r_in || r_hit_norm > r_out {
            return 1.0;
        }
        let t_norm = (r_hit_norm - r_in) / (r_out - r_in).max(1e-9);
        let tau = self.profile.sample_tau(t_norm) * self.opacity_scale.max(0.0) as f64;
        let slant = denom.abs().max(0.08);
        (-tau / slant).exp().clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompanionOccluder {
    pub name: String,
    pub enabled: bool,
    pub radius_km: f64,
    pub orbital_distance_km: f64,
    /// Preferred display/edit unit for orbital distance (`km`, `miles`, or `AU`).
    #[serde(default)]
    pub distance_unit: DistanceUnit,
    pub orbital_period_days: f64,
    pub inclination_deg: f64,
    pub phase_offset_deg: f64,
}

impl Default for CompanionOccluder {
    fn default() -> Self {
        Self {
            name: "Companion Moon".to_owned(),
            enabled: false,
            radius_km: 1_737.0,
            orbital_distance_km: 384_400.0,
            distance_unit: DistanceUnit::Km,
            orbital_period_days: 27.32,
            inclination_deg: 5.14,
            phase_offset_deg: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Occluder {
    Ring(PlanetaryRing),
    Companion(CompanionOccluder),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrbitalSystem {
    pub lights: Vec<LightSource>,
    pub occluders: Vec<Occluder>,
    pub enable_ring_shine: bool,
}

impl Default for OrbitalSystem {
    fn default() -> Self {
        Self {
            lights: vec![LightSource::default()],
            occluders: vec![Occluder::Ring(PlanetaryRing::default())],
            enable_ring_shine: true,
        }
    }
}

impl OrbitalSystem {
    /// Exact Sun + Moon orbital configuration for real Earth:
    /// - **Sun (Sol):** `1.000 L☉` (`1,361.0 W/m²` at `1.000 AU`), IAU `5,772 K`, `0°` inclination
    /// - **Moon (Luna):** `R = 1,737.4 km`, semi-major axis `384,400 km`, sidereal period `27.32166 d`
    ///   (`1.022 km/s` mean orbital speed, `29.53 d` synodic cycle), `5.145°` ecliptic inclination
    /// - **Planetary Rings:** Disabled.
    pub fn earth_sun_moon() -> Self {
        let mut ring = PlanetaryRing::default();
        ring.enabled = false;
        Self {
            lights: vec![LightSource {
                name: "Sun (Sol)".to_owned(),
                enabled: true,
                luminosity_solar: 1.0,
                color_temp_k: 5_772.0,
                distance_au: 1.0,
                distance_unit: DistanceUnit::Au,
                phase_offset_deg: 0.0,
                inclination_deg: 0.0,
            }],
            occluders: vec![
                Occluder::Ring(ring),
                Occluder::Companion(CompanionOccluder {
                    name: "Moon (Luna)".to_owned(),
                    enabled: true,
                    radius_km: 1_737.4,
                    orbital_distance_km: 384_400.0,
                    distance_unit: DistanceUnit::Km,
                    orbital_period_days: 27.32166,
                    inclination_deg: 5.145,
                    phase_offset_deg: 0.0,
                }),
            ],
            enable_ring_shine: false,
        }
    }
}

/// Evaluated instantaneous star direction and TOA flux in the planet's equatorial frame.
#[derive(Debug, Clone, Copy)]
pub struct StarIllumination {
    /// Unit vector pointing from planet center toward this star (planet-fixed equatorial frame).
    pub dir: DVec3,
    /// Instantaneous top-of-atmosphere flux in W/m² (accounting for orbital eccentricity `1/r²`).
    pub flux_w_m2: f64,
    /// Star RGB tint.
    pub tint_rgb: [f32; 3],
    /// Solar declination angle in radians.
    pub declination_rad: f64,
}

impl CompanionOccluder {
    /// Position of the companion body in planet-radius units (planet-fixed equatorial frame).
    pub fn position_planet_radii(
        &self,
        params: &PlanetParams,
        year_frac: f64,
        day_frac: f64,
    ) -> DVec3 {
        let elapsed_earth_days = year_frac * params.year_length_earth_days
            + day_frac * (params.day_length_hours / 24.0);
        let orb_phase = (elapsed_earth_days / self.orbital_period_days.max(0.1)) * TAU
            + self.phase_offset_deg.to_radians();
        let inc = self.inclination_deg.to_radians();
        let r_norm = self.orbital_distance_km / params.radius_km().max(1.0);

        // Orbit in an orthonormal tilted inertial plane (remains a true circle even at 90° polar
        // inclination, and declination depends only on orbital phase, never daily spin!), then
        // rotate around +Y by -spin_angle into the planet-fixed equatorial frame.
        let x_in = r_norm * orb_phase.cos();
        let y_in = r_norm * orb_phase.sin() * inc.sin();
        let z_in = r_norm * orb_phase.sin() * inc.cos();

        let spin_angle = if params.tidally_locked {
            0.0
        } else {
            let dir = if params.retrograde { -1.0 } else { 1.0 };
            dir * day_frac * TAU
        };
        let cs = spin_angle.cos();
        let sn = spin_angle.sin();
        DVec3::new(x_in * cs + z_in * sn, y_in, -x_in * sn + z_in * cs)
    }

    /// Computes eclipse transmittance `T in [0, 1]` cast by this companion body onto `surface_unit`
    /// for star direction `sun_dir` (including realistic penumbral softening & annular transit depth).
    pub fn eclipse_transmittance(
        &self,
        surface_unit: DVec3,
        sun_dir: DVec3,
        params: &PlanetParams,
        year_frac: f64,
        day_frac: f64,
    ) -> f64 {
        if !self.enabled || self.radius_km <= 0.5 {
            return 1.0;
        }
        let comp_pos = self.position_planet_radii(params, year_frac, day_frac);
        let to_comp = comp_pos - surface_unit;
        let proj = to_comp.dot(sun_dir);
        if proj <= 0.0 {
            return 1.0; // Companion is behind the surface point relative to the star
        }
        let perp_dist = (to_comp - sun_dir * proj).length();
        let r_comp = self.radius_km / params.radius_km().max(1.0);
        // Projected solar disk radius at companion distance (solar angular half-angle ~0.27° = 0.0047 rad)
        let r_sun = (proj * 0.0047).max(r_comp * 0.06);
        let umbra_r = (r_comp - r_sun).max(0.0);
        let outer_r = r_comp + r_sun;
        // Maximum fractional solar disk blockage (total eclipse -> 0.98; tiny moon / annular transit -> (r_comp/r_sun)^2)
        let max_block = ((r_comp / r_sun.max(1e-6)).powi(2)).min(0.98);
        let min_t = 1.0 - max_block;
        if perp_dist >= outer_r {
            1.0
        } else if perp_dist <= umbra_r {
            min_t
        } else {
            let t = ((perp_dist - umbra_r) / (outer_r - umbra_r).max(1e-6)).clamp(0.0, 1.0);
            min_t + max_block * (t * t * (3.0 - 2.0 * t))
        }
    }
}

impl OrbitalSystem {
    /// Returns the first planetary ring if any exists in the occluder list.
    pub fn primary_ring(&self) -> Option<&PlanetaryRing> {
        self.occluders.iter().find_map(|o| match o {
            Occluder::Ring(r) => Some(r),
            _ => None,
        })
    }

    pub fn primary_ring_mut(&mut self) -> Option<&mut PlanetaryRing> {
        self.occluders.iter_mut().find_map(|o| match o {
            Occluder::Ring(r) => Some(r),
            _ => None,
        })
    }

    /// Evaluates every enabled star's unit direction, declination, and eccentricity-adjusted flux
    /// in the planet-fixed equatorial frame at `(year_frac, day_frac)`.
    pub fn star_illuminations(
        &self,
        params: &PlanetParams,
        year_frac: f64,
        day_frac: f64,
    ) -> Vec<StarIllumination> {
        let mut out = Vec::with_capacity(self.lights.len().max(1));
        let mean_lon = year_frac * TAU;
        let peri = params.periapsis_lon_deg.to_radians();
        let ecc = params.orbital_eccentricity.clamp(0.0, 0.75);
        let true_lon_base = solve_true_anomaly(mean_lon, ecc, peri);
        // Keplerian radius ratio r/a = (1 - e^2) / (1 + e cos(nu))
        let nu = true_lon_base - peri;
        let r_ratio = ((1.0 - ecc * ecc) / (1.0 + ecc * nu.cos()).max(0.1)).clamp(0.25, 4.0);
        let flux_ecc_mult = 1.0 / (r_ratio * r_ratio);
        let tilt = params.axial_tilt_deg.to_radians();

        let subsolar_base = if params.tidally_locked {
            0.0
        } else {
            let dir = if params.retrograde { 1.0 } else { -1.0 };
            // Maps day_frac = 0.5 (12:00 UTC) -> subsolar_base = 0.0 (local noon at lon = 0°),
            // day_frac = 0.0 (00:00 UTC) -> subsolar_base = -PI (local midnight at lon = 0°).
            (dir * (day_frac - 0.5) * TAU + PI).rem_euclid(TAU) - PI
        };

        for light in &self.lights {
            if !light.enabled {
                continue;
            }
            let phase_rad = light.phase_offset_deg.to_radians();
            let orbital_lon = true_lon_base + phase_rad;
            // Combine star's orbital inclination & planet's own orbital plane tilt!
            let inc_rad = (light.inclination_deg + params.orbital_inclination_deg).to_radians();
            let node_rad = params.ascending_node_deg.to_radians();
            let dec = (tilt.sin() * orbital_lon.sin()
                + inc_rad.sin() * (orbital_lon - node_rad).sin() * 0.5)
                .clamp(-1.0, 1.0)
                .asin();
            let subsolar_lon = subsolar_base + phase_rad;
            let dir = DVec3::new(
                dec.cos() * subsolar_lon.cos(),
                dec.sin(),
                dec.cos() * subsolar_lon.sin(),
            )
            .normalize();
            out.push(StarIllumination {
                dir,
                flux_w_m2: light.solar_constant_w_m2() * flux_ecc_mult,
                tint_rgb: light.tint_rgb(),
                declination_rad: dec,
            });
        }

        if out.is_empty() {
            let fallback = LightSource::default();
            let dec = (tilt.sin() * true_lon_base.sin()).clamp(-1.0, 1.0).asin();
            let dir = DVec3::new(
                dec.cos() * subsolar_base.cos(),
                dec.sin(),
                dec.cos() * subsolar_base.sin(),
            )
            .normalize();
            out.push(StarIllumination {
                dir,
                flux_w_m2: fallback.solar_constant_w_m2() * flux_ecc_mult,
                tint_rgb: fallback.tint_rgb(),
                declination_rad: dec,
            });
        }
        out
    }

    /// Computes primary sun unit direction in planet-fixed equatorial coordinates
    /// for orbital year fraction `year_frac in [0, 1)` and local day fraction `day_frac in [0, 1)`.
    pub fn primary_sun_dir(&self, params: &PlanetParams, year_frac: f64, day_frac: f64) -> DVec3 {
        self.star_illuminations(params, year_frac, day_frac)[0].dir
    }

    /// Combined transmittance from all enabled ring occluders for a surface point and sun direction.
    pub fn total_ring_transmittance(
        &self,
        surface_unit: DVec3,
        sun_dir: DVec3,
        params: &PlanetParams,
        year_frac: f64,
    ) -> f64 {
        let tilt = params.axial_tilt_deg.to_radians();
        let mut t = 1.0;
        for occ in &self.occluders {
            if let Occluder::Ring(ring) = occ {
                t *= ring.shadow_transmittance(
                    surface_unit,
                    sun_dir,
                    params.radius_km(),
                    tilt,
                    year_frac,
                );
            }
        }
        t
    }

    /// Combined eclipse transmittance from all enabled companion bodies (moons / binary partner).
    pub fn total_companion_transmittance(
        &self,
        surface_unit: DVec3,
        sun_dir: DVec3,
        params: &PlanetParams,
        year_frac: f64,
        day_frac: f64,
    ) -> f64 {
        let mut t = 1.0;
        for occ in &self.occluders {
            if let Occluder::Companion(comp) = occ {
                t *= comp.eclipse_transmittance(surface_unit, sun_dir, params, year_frac, day_frac);
            }
        }
        t
    }

    /// Approximate reflected diffuse irradiance (W/m²) cast by sunlit planetary rings onto
    /// a surface point facing the illuminated side of the ring (subtle night/winter warming).
    pub fn ring_shine_flux_w_m2(
        &self,
        surface_unit: DVec3,
        sun_dir: DVec3,
        star_flux_w_m2: f64,
        params: &PlanetParams,
        year_frac: f64,
    ) -> f64 {
        if !self.enable_ring_shine {
            return 0.0;
        }
        let tilt = params.axial_tilt_deg.to_radians();
        let mut flux = 0.0;
        for occ in &self.occluders {
            let Occluder::Ring(ring) = occ else {
                continue;
            };
            if !ring.enabled || ring.outer_altitude_km <= ring.inner_altitude_km {
                continue;
            }
            let n_ring = ring.plane_normal_planet_frame(tilt, year_frac);
            // Ring-shine is strongest in the hemisphere on the SAME side of the ring plane as the sun
            let sun_side = n_ring.dot(sun_dir);
            let pt_side = n_ring.dot(surface_unit);
            if sun_side * pt_side <= 0.0 {
                continue;
            }
            let mean_tau: f64 = ring
                .profile
                .optical_depth
                .iter()
                .map(|&v| v as f64)
                .sum::<f64>()
                / ring.profile.optical_depth.len().max(1) as f64;
            let refl = (1.0 - (-mean_tau * ring.opacity_scale as f64).exp()) * ring.albedo as f64;
            // Geometric sky-view factor peaks at mid-latitudes facing the broad ring arch
            let view_fac = (pt_side.abs() * (1.0 - pt_side.abs())).clamp(0.0, 0.25) * 4.0;
            flux += star_flux_w_m2 * 0.035 * refl * sun_side.abs() * view_fac;
        }
        flux
    }
}

/// Solves Kepler's equation `M = E - e sin(E)` (Newton-Raphson) and returns true solar longitude.
pub fn solve_true_anomaly(mean_lon: f64, ecc: f64, periapsis_lon: f64) -> f64 {
    if ecc.abs() < 1e-6 {
        return mean_lon;
    }
    let m = (mean_lon - periapsis_lon).rem_euclid(TAU);
    let mut e = m;
    for _ in 0..6 {
        let f = e - ecc * e.sin() - m;
        let fp = 1.0 - ecc * e.cos();
        e -= f / fp.max(1e-6);
    }
    let half_e = (e * 0.5).tan();
    let nu = 2.0 * (((1.0 + ecc) / (1.0 - ecc).max(1e-6)).sqrt() * half_e).atan();
    (nu + periapsis_lon).rem_euclid(TAU)
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash_f64(mut x: u64) -> f64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equatorial_ring_casts_shadow_in_winter_hemisphere() {
        let mut ring = PlanetaryRing::default();
        ring.enabled = true;
        ring.inner_altitude_km = 2_500.0;
        ring.outer_altitude_km = 25_000.0;
        ring.inclination_deg = 0.0;

        // Sun at +23.4° North declination
        let sun = DVec3::new(23.4_f64.to_radians().cos(), 23.4_f64.to_radians().sin(), 0.0).normalize();
        // Southern winter point near -20° lat on sunlit meridian should be shadowed
        let south = DVec3::new((-20.0_f64).to_radians().cos(), (-20.0_f64).to_radians().sin(), 0.0).normalize();
        let t_south = ring.shadow_transmittance(south, sun, 6_371.0, 23.4_f64.to_radians(), 0.25);
        assert!(t_south < 0.85, "expected shadow in winter hemisphere, got T={t_south}");

        // Northern summer point should NOT be shadowed by equatorial ring
        let north = DVec3::new(20.0_f64.to_radians().cos(), 20.0_f64.to_radians().sin(), 0.0).normalize();
        let t_north = ring.shadow_transmittance(north, sun, 6_371.0, 23.4_f64.to_radians(), 0.25);
        assert!((t_north - 1.0).abs() < 1e-9, "summer hemisphere should be unshadowed");
    }

    #[test]
    fn distance_unit_conversions_roundtrip() {
        let km = 384_400.0;
        let mi = DistanceUnit::Miles.from_km(km);
        assert!((mi - 238_855.0).abs() < 10.0);
        assert!((DistanceUnit::Miles.to_km(mi) - km).abs() < 1e-6);

        let au = DistanceUnit::Au.from_km(KM_PER_AU);
        assert!((au - 1.0).abs() < 1e-9);
        assert!((DistanceUnit::Au.to_km(1.0) - KM_PER_AU).abs() < 1e-6);
    }
}
