//! Reusable Star System & Co-Orbital Mechanics (Stars, Planets, Gas Giants, Moons,
//! Binary Planet Barycenter pairs like Decillon–Leiner, and Trojan L4/L5 co-orbitals).

use std::f64::consts::TAU;
use std::path::Path;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::orbit::{
    CompanionOccluder, DistanceUnit, KM_PER_AU, LightSource, Occluder, OrbitalSystem,
    PlanetaryRing, RingBandProfile, RingPreset,
};
use crate::planet::{PlanetParams, PlanetPreset};

const EARTH_MASS_IN_SOLAR: f64 = 3.003_489_6e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SystemBodyKind {
    Star,
    TerrestrialPlanet,
    GasGiant,
    Moon,
}

impl SystemBodyKind {
    pub const ALL: [Self; 4] = [
        Self::Star,
        Self::TerrestrialPlanet,
        Self::GasGiant,
        Self::Moon,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Star => "Star",
            Self::TerrestrialPlanet => "Terrestrial Planet",
            Self::GasGiant => "Gas Giant",
            Self::Moon => "Moon",
        }
    }

    pub fn can_be_simulable(self) -> bool {
        matches!(self, Self::TerrestrialPlanet | Self::Moon)
    }
}

/// Co-orbital / multi-body arrangement for planets or moons sharing an orbital zone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum CoOrbitalKind {
    #[default]
    None,
    /// Two planets orbiting a shared barycenter (e.g. Decillon & Leiner in Astride)
    /// while the barycenter orbits the parent star.
    BinaryBarycenter {
        /// ID of the binary partner body (must exist in `StarSystem::bodies`).
        partner_id: u32,
        /// Distance from THIS body to the shared binary barycenter (km).
        barycenter_dist_km: f64,
        /// Mutual orbital period around the binary barycenter (Earth days).
        local_orbit_days: f64,
        /// Local binary orbital inclination relative to ecliptic (deg).
        local_inclination_deg: f64,
        /// Starting phase angle around the barycenter (deg; opposite partners differ by 180°).
        local_phase_deg: f64,
    },
    /// Co-orbital Trojan locked +60° ahead of `host_id` on the same orbit around parent.
    TrojanL4 { host_id: u32 },
    /// Co-orbital Trojan locked -60° behind `host_id` on the same orbit around parent.
    TrojanL5 { host_id: u32 },
}

impl CoOrbitalKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::None => "Standard Orbit",
            Self::BinaryBarycenter { .. } => "Binary Planet Pair (Barycenter)",
            Self::TrojanL4 { .. } => "Trojan L4 (+60°)",
            Self::TrojanL5 { .. } => "Trojan L5 (-60°)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemBody {
    pub id: u32,
    pub name: String,
    pub kind: SystemBodyKind,
    /// `None` for the central star; `Some(star_id)` for planets; `Some(planet_id)` for moons.
    pub parent_id: Option<u32>,
    /// Marks this terrestrial planet or moon as a full simulable world you can switch to.
    pub simulable: bool,
    pub radius_km: f64,
    /// Solar masses (`M☉`) for Stars; Earth masses (`M⊕`) for Planets & Moons.
    pub mass_ref: f64,
    /// Bolometric luminosity relative to Sol (`L☉`; used when `kind == Star`).
    pub luminosity_solar: f64,
    /// Effective temperature in Kelvin (used when `kind == Star`).
    pub color_temp_k: f64,
    /// Semi-major axis around `parent_id` in AU (`0.0` for central star).
    pub orbit_distance_au: f64,
    /// Preferred UI display/edit unit for orbital distance (`km`, `miles`, or `AU`).
    #[serde(default)]
    pub distance_unit: DistanceUnit,
    /// Orbital period around `parent_id` in Earth days.
    pub orbit_period_days: f64,
    /// When true, `orbit_period_days` auto-updates from Kepler's 3rd Law; when false, stays manual.
    pub auto_kepler_period: bool,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub initial_phase_deg: f64,
    pub co_orbital: CoOrbitalKind,
    pub has_rings: bool,
    pub ring_inner_alt_km: f64,
    pub ring_outer_alt_km: f64,
    pub ring_preset: RingPreset,
    pub display_rgb: [u8; 3],
    /// Planet physical simulation settings used whenever this body is marked `simulable`.
    pub planet_params: PlanetParams,
}

impl SystemBody {
    pub fn effective_diameter_km(&self) -> f64 {
        let max_d = if self.kind == SystemBodyKind::GasGiant
            || self.planet_params.composition.is_giant()
        {
            240_000.0
        } else {
            50_000.0
        };
        (self.radius_km * 2.0).clamp(500.0, max_d)
    }

    pub fn sync_planet_params_from_body(&mut self) {
        self.planet_params.name = self.name.clone();
        if self.kind == SystemBodyKind::GasGiant && !self.planet_params.composition.is_giant() {
            self.planet_params.composition = crate::planet::PlanetComposition::GasGiant;
        }
        self.planet_params.diameter_km = self.effective_diameter_km();
        self.planet_params.orbital_eccentricity = self.eccentricity.clamp(0.0, 0.75);
        self.planet_params.orbital_inclination_deg = self.inclination_deg.clamp(-89.0, 89.0);
        if self.orbit_period_days > 1.0 && matches!(self.kind, SystemBodyKind::TerrestrialPlanet) {
            self.planet_params.year_length_earth_days = self.orbit_period_days;
        }
        self.planet_params.clamp_valid();
    }

    /// Syncs orbital body radius, mass (`M⊕`), name, eccentricity, inclination, and period back from `planet_params`.
    pub fn sync_body_from_planet_params(&mut self) {
        self.planet_params.clamp_valid();
        self.name = self.planet_params.name.clone();
        self.radius_km = self.planet_params.radius_km();
        if self.kind != SystemBodyKind::Star {
            self.mass_ref = self.planet_params.mass_earth();
        }
        self.eccentricity = self.planet_params.orbital_eccentricity;
        self.inclination_deg = self.planet_params.orbital_inclination_deg;
        if !self.auto_kepler_period && matches!(self.kind, SystemBodyKind::TerrestrialPlanet) {
            self.orbit_period_days = self.planet_params.year_length_earth_days;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StarSystemPreset {
    SolarSystem,
    AstrideBinary,
    SolLike,
    BinaryStars,
    HabitableMoonSystem,
}

impl StarSystemPreset {
    pub const ALL: [Self; 5] = [
        Self::SolarSystem,
        Self::AstrideBinary,
        Self::SolLike,
        Self::BinaryStars,
        Self::HabitableMoonSystem,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SolarSystem => "Solar System (Real Sun, Earth & Moon)",
            Self::AstrideBinary => "Astride System (Canonical 10-Body: Decillon, Leiner & Resia Rings)",
            Self::SolLike => "Single Star (Sol-Like System)",
            Self::BinaryStars => "Circumbinary Twin Stars",
            Self::HabitableMoonSystem => "Habitable Moon of Ringed Gas Giant",
        }
    }
}

/// Complete multi-body Star System supporting reusable presets, co-orbital/binary planets,
/// multiple simulable worlds, and a shared synchronized orbital clock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StarSystem {
    pub name: String,
    /// ID of the currently active simulable planet/moon being edited/viewed.
    pub active_body_id: u32,
    /// Shared universal orbital clock in Earth days (synchronized across all simulable bodies!).
    pub system_time_earth_days: f64,
    pub bodies: Vec<SystemBody>,
}

impl Default for StarSystem {
    fn default() -> Self {
        Self::from_preset(StarSystemPreset::SolLike)
    }
}

impl StarSystem {
    /// Kepler's 3rd Law period (Earth days) for an orbit of radius `dist_au` around `parent_mass_solar`.
    pub fn kepler_period_days(parent_mass_solar: f64, dist_au: f64) -> f64 {
        let m = parent_mass_solar.max(1e-12);
        let a = dist_au.max(1e-6);
        365.25636 * (a.powi(3) / m).sqrt()
    }

    pub fn from_preset(preset: StarSystemPreset) -> Self {
        match preset {
            StarSystemPreset::SolarSystem => {
                let earth_p = PlanetParams::earth_official();

                let mut mercury_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                mercury_p.name = "Mercury".to_owned();
                mercury_p.composition = crate::planet::PlanetComposition::IronRich;
                mercury_p.diameter_km = 4_879.4;
                mercury_p.bulk_density_kg_m3 = 5_427.0;
                mercury_p.gravity_override_ms2 = Some(3.70);
                mercury_p.day_length_hours = 4_222.6;
                mercury_p.year_length_earth_days = 87.969;
                mercury_p.axial_tilt_deg = 0.034;
                mercury_p.orbital_eccentricity = 0.2056;
                mercury_p.orbital_inclination_deg = 7.005;
                mercury_p.set_weather_mode(crate::planet::PlanetWeatherMode::NoAtmosphere);

                let mut venus_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                venus_p.name = "Venus".to_owned();
                venus_p.diameter_km = 12_103.6;
                venus_p.bulk_density_kg_m3 = 5_243.0;
                venus_p.gravity_override_ms2 = Some(8.87);
                venus_p.day_length_hours = 2_802.0;
                venus_p.year_length_earth_days = 224.701;
                venus_p.axial_tilt_deg = 2.64;
                venus_p.retrograde = true;
                venus_p.orbital_eccentricity = 0.0068;
                venus_p.orbital_inclination_deg = 3.395;
                venus_p.set_weather_mode(crate::planet::PlanetWeatherMode::DryAtmosphere);
                venus_p.pressure_override_bar = Some(92.0);
                venus_p.atmo_molar_mass_kg_mol = 0.04345;
                venus_p.atmo_cp_j_kg_k = 850.0;
                venus_p.greenhouse_factor = 4.5;

                let mut moon_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                moon_p.name = "Moon (Luna)".to_owned();
                moon_p.composition = crate::planet::PlanetComposition::LightRocky;
                moon_p.diameter_km = 3_474.8;
                moon_p.bulk_density_kg_m3 = 3_344.0;
                moon_p.gravity_override_ms2 = Some(1.622);
                moon_p.day_length_hours = 708.73;
                moon_p.year_length_earth_days = 365.25636;
                moon_p.axial_tilt_deg = 1.54;
                moon_p.set_weather_mode(crate::planet::PlanetWeatherMode::NoAtmosphere);

                let mut mars_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                mars_p.name = "Mars".to_owned();
                mars_p.diameter_km = 6_779.0;
                mars_p.bulk_density_kg_m3 = 3_933.0;
                mars_p.gravity_override_ms2 = Some(3.721);
                mars_p.day_length_hours = 24.6597;
                mars_p.year_length_earth_days = 686.98;
                mars_p.axial_tilt_deg = 25.19;
                mars_p.orbital_eccentricity = 0.0934;
                mars_p.orbital_inclination_deg = 1.85;
                mars_p.max_elevation_m = 21_229.0;
                mars_p.min_bathymetry_m = -8_200.0;
                mars_p.set_weather_mode(crate::planet::PlanetWeatherMode::DryAtmosphere);
                mars_p.pressure_override_bar = Some(0.00636);
                mars_p.atmo_molar_mass_kg_mol = 0.04334;
                mars_p.atmo_cp_j_kg_k = 736.0;
                mars_p.baseline_mean_temp_c = -63.0;

                Self {
                    name: "Solar System".to_owned(),
                    active_body_id: 4, // Earth
                    system_time_earth_days: 91.314,
                    bodies: vec![
                        SystemBody {
                            id: 1,
                            name: "Sun (Sol)".to_owned(),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 695_700.0,
                            mass_ref: 1.0,
                            luminosity_solar: 1.0,
                            color_temp_k: 5_772.0,
                            orbit_distance_au: 0.0,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 0.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [255, 236, 168],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 2,
                            name: "Mercury".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 2_439.7,
                            mass_ref: 0.0553,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 0.3871,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 87.969,
                            auto_kepler_period: true,
                            eccentricity: 0.2056,
                            inclination_deg: 7.005,
                            initial_phase_deg: 252.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [176, 170, 162],
                            planet_params: mercury_p,
                        },
                        SystemBody {
                            id: 3,
                            name: "Venus".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 6_051.8,
                            mass_ref: 0.815,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 0.7233,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 224.701,
                            auto_kepler_period: true,
                            eccentricity: 0.0068,
                            inclination_deg: 3.395,
                            initial_phase_deg: 181.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [232, 206, 154],
                            planet_params: venus_p,
                        },
                        SystemBody {
                            id: 4,
                            name: "Earth".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: true,
                            radius_km: 6_371.0,
                            mass_ref: 1.0,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.0,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 365.25636,
                            auto_kepler_period: true,
                            eccentricity: 0.0167086,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 3_000.0,
                            ring_outer_alt_km: 18_000.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [72, 168, 242],
                            planet_params: earth_p,
                        },
                        SystemBody {
                            id: 5,
                            name: "Moon (Luna)".to_owned(),
                            kind: SystemBodyKind::Moon,
                            parent_id: Some(4),
                            simulable: false,
                            radius_km: 1_737.4,
                            mass_ref: 0.01230,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 384_400.0 / KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 27.32166,
                            auto_kepler_period: false,
                            eccentricity: 0.0549,
                            inclination_deg: 5.145,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [204, 206, 212],
                            planet_params: moon_p,
                        },
                        SystemBody {
                            id: 6,
                            name: "Mars".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: true,
                            radius_km: 3_389.5,
                            mass_ref: 0.1074,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.5237,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 686.98,
                            auto_kepler_period: true,
                            eccentricity: 0.0934,
                            inclination_deg: 1.85,
                            initial_phase_deg: 355.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [216, 114, 78],
                            planet_params: mars_p,
                        },
                        SystemBody {
                            id: 7,
                            name: "Jupiter".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 69_911.0,
                            mass_ref: 317.83,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 5.2044,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 4_332.59,
                            auto_kepler_period: true,
                            eccentricity: 0.0489,
                            inclination_deg: 1.303,
                            initial_phase_deg: 34.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::DelicateRinglets,
                            display_rgb: [224, 184, 140],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 8,
                            name: "Saturn".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 58_232.0,
                            mass_ref: 95.16,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 9.5826,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 10_759.22,
                            auto_kepler_period: true,
                            eccentricity: 0.0565,
                            inclination_deg: 2.485,
                            initial_phase_deg: 50.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: true,
                            ring_inner_alt_km: 16_300.0,
                            ring_outer_alt_km: 78_500.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [236, 212, 158],
                            planet_params: PlanetParams::default(),
                        },
                    ],
                }
            }
            StarSystemPreset::AstrideBinary => {
                // Canonical Astride System (100% matched to `E:\Astride\src\data.rs` & `stellar_map.rs`):
                // Astride (8000 K Star) -> Esaron -> Xinan (+ Estris, Eros) -> Decillon (+ Resia Rings) & Leiner (+ Stella) Binary -> Censer -> Solice
                let mut esaron_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                esaron_p.name = "Esaron".to_owned();
                esaron_p.composition = crate::planet::PlanetComposition::RockySilicate;
                esaron_p.diameter_km = 4_757.6;
                esaron_p.gravity_override_ms2 = Some(1.96);
                esaron_p.day_length_hours = 960.0; // 40 Earth days
                esaron_p.year_length_earth_days = 139.7;
                esaron_p.orbital_eccentricity = 0.04;
                esaron_p.orbital_inclination_deg = 1.7;
                esaron_p.max_elevation_m = 9_500.0;
                esaron_p.set_weather_mode(crate::planet::PlanetWeatherMode::NoAtmosphere);

                let mut xinan_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                xinan_p.name = "Xinan".to_owned();
                xinan_p.composition = crate::planet::PlanetComposition::GasGiant;
                xinan_p.diameter_km = 15_307.44;
                xinan_p.gravity_override_ms2 = Some(2.94);
                xinan_p.pressure_override_bar = Some(70.0);
                xinan_p.day_length_hours = 8_208.0; // 342 Earth days
                xinan_p.year_length_earth_days = 294.0;
                xinan_p.set_weather_mode(crate::planet::PlanetWeatherMode::DryAtmosphere);

                let mut estris_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                estris_p.name = "Estris".to_owned();
                estris_p.composition = crate::planet::PlanetComposition::RockySilicate;
                estris_p.diameter_km = 1_913.42;
                estris_p.gravity_override_ms2 = Some(2.36);
                estris_p.day_length_hours = 41.0;
                estris_p.year_length_earth_days = 294.0;
                estris_p.max_elevation_m = 4_200.0;
                estris_p.set_weather_mode(crate::planet::PlanetWeatherMode::NoAtmosphere);

                let mut eros_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                eros_p.name = "Eros".to_owned();
                eros_p.composition = crate::planet::PlanetComposition::LightRocky;
                eros_p.diameter_km = 765.34;
                eros_p.gravity_override_ms2 = Some(1.07);
                eros_p.day_length_hours = 806_000.0; // ~92 Earth years
                eros_p.year_length_earth_days = 294.0;
                eros_p.max_elevation_m = 3_200.0;
                eros_p.set_weather_mode(crate::planet::PlanetWeatherMode::NoAtmosphere);

                let mut decillon_p = PlanetParams::from_preset(PlanetPreset::SuperWorldRinged);
                decillon_p.name = "Decillon".to_owned();
                decillon_p.composition = crate::planet::PlanetComposition::RockySilicate;
                decillon_p.diameter_km = 30_614.0;
                decillon_p.gravity_override_ms2 = Some(12.56);
                decillon_p.pressure_override_bar = Some(1.3);
                decillon_p.day_length_hours = 32.0; // 506.25 local days/yr
                decillon_p.year_length_earth_days = 675.0;
                decillon_p.axial_tilt_deg = 22.5;
                decillon_p.orbital_eccentricity = 0.015;
                decillon_p.baseline_mean_temp_c = 19.0;
                decillon_p.max_elevation_m = 16_000.0;
                decillon_p.min_bathymetry_m = -11_000.0;
                decillon_p.sea_level_m = 0.0;
                decillon_p.min_dry_land_m = -400.0;
                decillon_p.clamp_valid();

                let mut leiner_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                leiner_p.name = "Leiner".to_owned();
                leiner_p.composition = crate::planet::PlanetComposition::RockySilicate;
                leiner_p.diameter_km = 14_030.0;
                leiner_p.gravity_override_ms2 = Some(8.73);
                leiner_p.pressure_override_bar = Some(1.1);
                leiner_p.day_length_hours = 25.0; // 648 local days/yr
                leiner_p.year_length_earth_days = 675.0;
                leiner_p.axial_tilt_deg = 20.0;
                leiner_p.orbital_eccentricity = 0.015;
                leiner_p.baseline_mean_temp_c = 16.0;
                leiner_p.max_elevation_m = 9_200.0;
                leiner_p.min_bathymetry_m = -8_500.0;
                leiner_p.sea_level_m = 0.0;
                leiner_p.min_dry_land_m = -250.0;
                leiner_p.clamp_valid();

                let mut stella_p = PlanetParams::from_preset(PlanetPreset::MiniWorld);
                stella_p.name = "Stella".to_owned();
                stella_p.composition = crate::planet::PlanetComposition::LightRocky;
                stella_p.diameter_km = 3_826.8;
                stella_p.gravity_override_ms2 = Some(2.94);
                stella_p.day_length_hours = 864.0; // 36.0 Earth days (tidally locked to Leiner)
                stella_p.year_length_earth_days = 675.0;
                stella_p.tidally_locked = true;
                stella_p.max_elevation_m = 5_400.0;
                stella_p.set_weather_mode(crate::planet::PlanetWeatherMode::NoAtmosphere);

                let mut censer_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                censer_p.name = "Censer".to_owned();
                censer_p.composition = crate::planet::PlanetComposition::GasGiant;
                censer_p.diameter_km = 56_502.0;
                censer_p.gravity_override_ms2 = Some(16.19);
                censer_p.pressure_override_bar = Some(124.0);
                censer_p.day_length_hours = 504.0; // 21 Earth days
                censer_p.year_length_earth_days = 1_820.0;
                censer_p.set_weather_mode(crate::planet::PlanetWeatherMode::DryAtmosphere);

                let mut solice_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                solice_p.name = "Solice".to_owned();
                solice_p.composition = crate::planet::PlanetComposition::GasGiant;
                solice_p.diameter_km = 69_402.0;
                solice_p.gravity_override_ms2 = Some(6.72);
                solice_p.pressure_override_bar = Some(46.0);
                solice_p.day_length_hours = 9.0; // rapid 9h rotation
                solice_p.year_length_earth_days = 5_272.0;
                solice_p.set_weather_mode(crate::planet::PlanetWeatherMode::DryAtmosphere);

                Self {
                    name: "Astride System".to_owned(),
                    active_body_id: 4, // Decillon
                    system_time_earth_days: 168.75,
                    bodies: vec![
                        SystemBody {
                            id: 1,
                            name: "Astride".to_owned(),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 823_541.0,
                            mass_ref: 1.2,
                            luminosity_solar: 2.56, // 1.6^2 = 2.56 L☉ -> exact 1,361 W/m² Earth-like noon at Decillon & Leiner!
                            color_temp_k: 8_000.0,
                            orbit_distance_au: 0.0,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 0.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [225, 240, 255],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 2,
                            name: "Esaron".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: true,
                            radius_km: 2_378.8,
                            mass_ref: 0.027,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 0.56,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 139.7,
                            auto_kepler_period: false,
                            eccentricity: 0.04,
                            inclination_deg: 1.7,
                            initial_phase_deg: 23.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [165, 130, 110],
                            planet_params: esaron_p,
                        },
                        SystemBody {
                            id: 3,
                            name: "Xinan".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 7_653.72,
                            mass_ref: 0.43,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 0.92,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 294.0,
                            auto_kepler_period: false,
                            eccentricity: 0.02,
                            inclination_deg: -1.1,
                            initial_phase_deg: 120.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [205, 175, 115],
                            planet_params: xinan_p,
                        },
                        SystemBody {
                            id: 7,
                            name: "Estris".to_owned(),
                            kind: SystemBodyKind::Moon,
                            parent_id: Some(3),
                            simulable: true,
                            radius_km: 956.71,
                            mass_ref: 0.0054,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 72_431.0 / KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 12.0,
                            auto_kepler_period: false,
                            eccentricity: 0.01,
                            inclination_deg: 6.8,
                            initial_phase_deg: 52.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [180, 175, 168],
                            planet_params: estris_p,
                        },
                        SystemBody {
                            id: 8,
                            name: "Eros".to_owned(),
                            kind: SystemBodyKind::Moon,
                            parent_id: Some(3),
                            simulable: true,
                            radius_km: 382.67,
                            mass_ref: 0.00039,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 182_211.0 / KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 72.0,
                            auto_kepler_period: false,
                            eccentricity: 0.03,
                            inclination_deg: -10.2,
                            initial_phase_deg: 212.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [155, 150, 145],
                            planet_params: eros_p,
                        },
                        SystemBody {
                            id: 4,
                            name: "Decillon".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: true,
                            radius_km: 15_307.0,
                            mass_ref: 7.48,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.60,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 675.0,
                            auto_kepler_period: false,
                            eccentricity: 0.015,
                            inclination_deg: 0.6,
                            initial_phase_deg: 320.0,
                            co_orbital: CoOrbitalKind::BinaryBarycenter {
                                partner_id: 5,
                                barycenter_dist_km: 172_064.0,
                                local_orbit_days: 31.0,
                                local_inclination_deg: 4.6,
                                local_phase_deg: 17.0,
                            },
                            has_rings: true,
                            ring_inner_alt_km: 2_500.0,
                            ring_outer_alt_km: 47_500.0,
                            ring_preset: RingPreset::ThreeBandResia,
                            display_rgb: [70, 145, 200],
                            planet_params: decillon_p,
                        },
                        SystemBody {
                            id: 5,
                            name: "Leiner".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: true,
                            radius_km: 7_015.0,
                            mass_ref: 1.08,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.60,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 675.0,
                            auto_kepler_period: false,
                            eccentricity: 0.015,
                            inclination_deg: 0.6,
                            initial_phase_deg: 320.0,
                            co_orbital: CoOrbitalKind::BinaryBarycenter {
                                partner_id: 4,
                                barycenter_dist_km: 1_362_675.0,
                                local_orbit_days: 31.0,
                                local_inclination_deg: 4.6,
                                local_phase_deg: 197.0,
                            },
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [85, 160, 165],
                            planet_params: leiner_p,
                        },
                        SystemBody {
                            id: 6,
                            name: "Stella".to_owned(),
                            kind: SystemBodyKind::Moon,
                            parent_id: Some(5),
                            simulable: true,
                            radius_km: 1_913.4,
                            mass_ref: 0.027,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 421_354.0 / KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 36.0,
                            auto_kepler_period: false,
                            eccentricity: 0.02,
                            inclination_deg: 8.5,
                            initial_phase_deg: 80.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [215, 228, 245],
                            planet_params: stella_p,
                        },
                        SystemBody {
                            id: 9,
                            name: "Censer".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 28_251.0,
                            mass_ref: 32.41,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 3.10,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 1_820.0,
                            auto_kepler_period: false,
                            eccentricity: 0.025,
                            inclination_deg: -1.7,
                            initial_phase_deg: 235.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [215, 155, 110],
                            planet_params: censer_p,
                        },
                        SystemBody {
                            id: 10,
                            name: "Solice".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 34_701.0,
                            mass_ref: 20.3,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 6.30,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 5_272.0,
                            auto_kepler_period: false,
                            eccentricity: 0.03,
                            inclination_deg: 1.4,
                            initial_phase_deg: 310.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [120, 185, 195],
                            planet_params: solice_p,
                        },
                    ],
                }
            }
            StarSystemPreset::SolLike => {
                let mut terra = PlanetParams::from_preset(PlanetPreset::EarthLike);
                terra.name = "Terra Nova".to_owned();
                Self {
                    name: "Sol-Like System".to_owned(),
                    active_body_id: 2,
                    system_time_earth_days: 91.3,
                    bodies: vec![
                        SystemBody {
                            id: 1,
                            name: "Solis".to_owned(),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 696_340.0,
                            mass_ref: 1.0,
                            luminosity_solar: 1.0,
                            color_temp_k: 5_778.0,
                            orbit_distance_au: 0.0,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 0.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [255, 232, 152],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 2,
                            name: "Terra Nova".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: Some(1),
                            simulable: true,
                            radius_km: 6_371.0,
                            mass_ref: 1.0,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.0,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 365.25,
                            auto_kepler_period: true,
                            eccentricity: 0.0167,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 3_000.0,
                            ring_outer_alt_km: 18_000.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [88, 178, 235],
                            planet_params: terra,
                        },
                        SystemBody {
                            id: 3,
                            name: "Luna".to_owned(),
                            kind: SystemBodyKind::Moon,
                            parent_id: Some(2),
                            simulable: false,
                            radius_km: 1_737.4,
                            mass_ref: 0.0123,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 384_400.0 / KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 27.32,
                            auto_kepler_period: true,
                            eccentricity: 0.055,
                            inclination_deg: 5.1,
                            initial_phase_deg: 45.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [195, 198, 206],
                            planet_params: PlanetParams::from_preset(PlanetPreset::MiniWorld),
                        },
                        SystemBody {
                            id: 4,
                            name: "Aurelia Giant".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 58_000.0,
                            mass_ref: 95.0,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 3.1,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 1994.0,
                            auto_kepler_period: true,
                            eccentricity: 0.04,
                            inclination_deg: 1.3,
                            initial_phase_deg: 215.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: true,
                            ring_inner_alt_km: 12_000.0,
                            ring_outer_alt_km: 75_000.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [222, 186, 128],
                            planet_params: PlanetParams::default(),
                        },
                    ],
                }
            }
            StarSystemPreset::BinaryStars => {
                let mut world_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                world_p.name = "Helios Prime".to_owned();
                world_p.year_length_earth_days = 440.0;
                Self {
                    name: "Twin-Sun System".to_owned(),
                    active_body_id: 3,
                    system_time_earth_days: 110.0,
                    bodies: vec![
                        SystemBody {
                            id: 1,
                            name: "Helios A".to_owned(),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 720_000.0,
                            mass_ref: 1.05,
                            luminosity_solar: 1.15,
                            color_temp_k: 6_100.0,
                            orbit_distance_au: 0.06,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 22.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [255, 240, 188],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 2,
                            name: "Helios B".to_owned(),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 520_000.0,
                            mass_ref: 0.68,
                            luminosity_solar: 0.32,
                            color_temp_k: 4_350.0,
                            orbit_distance_au: 0.09,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 22.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 180.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [255, 178, 108],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 3,
                            name: "Helios Prime".to_owned(),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: None,
                            simulable: true,
                            radius_km: 6_600.0,
                            mass_ref: 1.12,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.25,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 440.0,
                            auto_kepler_period: false,
                            eccentricity: 0.02,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [108, 198, 212],
                            planet_params: world_p,
                        },
                    ],
                }
            }
            StarSystemPreset::HabitableMoonSystem => {
                let mut moon_p = PlanetParams::from_preset(PlanetPreset::EarthLike);
                moon_p.name = "Verdant Moon".to_owned();
                moon_p.diameter_km = 9_600.0;
                moon_p.day_length_hours = 42.0;
                moon_p.year_length_earth_days = 420.0;
                Self {
                    name: "Giant-Moon System".to_owned(),
                    active_body_id: 3,
                    system_time_earth_days: 105.0,
                    bodies: vec![
                        SystemBody {
                            id: 1,
                            name: "Vega Minor".to_owned(),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 760_000.0,
                            mass_ref: 1.12,
                            luminosity_solar: 1.35,
                            color_temp_k: 6_350.0,
                            orbit_distance_au: 0.0,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 0.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [242, 246, 255],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 2,
                            name: "Leviathan".to_owned(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: Some(1),
                            simulable: false,
                            radius_km: 64_000.0,
                            mass_ref: 280.0,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 1.15,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 420.0,
                            auto_kepler_period: true,
                            eccentricity: 0.02,
                            inclination_deg: 0.0,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: true,
                            ring_inner_alt_km: 20_000.0,
                            ring_outer_alt_km: 120_000.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [216, 168, 128],
                            planet_params: PlanetParams::default(),
                        },
                        SystemBody {
                            id: 3,
                            name: "Verdant Moon".to_owned(),
                            kind: SystemBodyKind::Moon,
                            parent_id: Some(2),
                            simulable: true,
                            radius_km: 4_800.0,
                            mass_ref: 0.42,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 680_000.0 / KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 8.6,
                            auto_kepler_period: false,
                            eccentricity: 0.01,
                            inclination_deg: 0.8,
                            initial_phase_deg: 0.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [94, 212, 146],
                            planet_params: moon_p,
                        },
                    ],
                }
            }
        }
    }

    pub fn next_body_id(&self) -> u32 {
        self.bodies.iter().map(|b| b.id).max().unwrap_or(0) + 1
    }

    pub fn body(&self, id: u32) -> Option<&SystemBody> {
        self.bodies.iter().find(|b| b.id == id)
    }

    pub fn body_mut(&mut self, id: u32) -> Option<&mut SystemBody> {
        self.bodies.iter_mut().find(|b| b.id == id)
    }

    pub fn simulable_bodies(&self) -> Vec<&SystemBody> {
        self.bodies.iter().filter(|b| b.simulable).collect()
    }

    /// Recomputes Keplerian orbital periods for every body with `auto_kepler_period = true`.
    pub fn recompute_auto_periods(&mut self) {
        let masses: Vec<(u32, SystemBodyKind, f64)> = self
            .bodies
            .iter()
            .map(|b| (b.id, b.kind, b.mass_ref))
            .collect();
        for b in &mut self.bodies {
            if !b.auto_kepler_period || b.orbit_distance_au <= 1e-7 {
                continue;
            }
            if let Some(pid) = b.parent_id {
                let parent_solar = masses
                    .iter()
                    .find(|(id, _, _)| *id == pid)
                    .map(|(_, k, m)| match k {
                        SystemBodyKind::Star => *m,
                        _ => *m * EARTH_MASS_IN_SOLAR,
                    })
                    .unwrap_or(1.0);
                b.orbit_period_days = Self::kepler_period_days(parent_solar, b.orbit_distance_au);
            }
        }
    }

    /// Computes exact 3D heliocentric position (AU) of `body_id` at universal `time_earth_days`,
    /// handling binary barycenters, Trojan L4/L5 ±60° locks, and nested planet→moon orbits.
    pub fn body_position_au(&self, body_id: u32, time_earth_days: f64) -> DVec3 {
        self.body_position_au_depth(body_id, time_earth_days, 0)
    }

    fn body_position_au_depth(&self, body_id: u32, t_days: f64, depth: u8) -> DVec3 {
        if depth > 6 {
            return DVec3::ZERO;
        }
        let Some(b) = self.body(body_id) else {
            return DVec3::ZERO;
        };

        // Handle Trojan L4/L5 co-orbitals locked ±60° relative to host in the host's orbital plane!
        match b.co_orbital {
            CoOrbitalKind::TrojanL4 { host_id } | CoOrbitalKind::TrojanL5 { host_id } => {
                if let Some(host) = self.body(host_id) {
                    let parent_pos = host
                        .parent_id
                        .map(|pid| self.body_position_au_depth(pid, t_days, depth + 1))
                        .unwrap_or(DVec3::ZERO);
                    let host_rel =
                        self.body_position_au_depth(host_id, t_days, depth + 1) - parent_pos;
                    let sign = if matches!(b.co_orbital, CoOrbitalKind::TrojanL4 { .. }) {
                        1.0
                    } else {
                        -1.0
                    };
                    let ang = sign * 60.0_f64.to_radians();
                    let inc = host.inclination_deg.to_radians();
                    // Host orbital plane normal for (cos θ, sin θ sin i, sin θ cos i) is (0, cos i, -sin i)
                    let axis = DVec3::new(0.0, inc.cos(), -inc.sin()).normalize();
                    let (c, s) = (ang.cos(), ang.sin());
                    // Rodrigues rotation of `host_rel` around `axis` by `ang`
                    let rot = host_rel * c
                        + axis.cross(host_rel) * s
                        + axis * (axis.dot(host_rel) * (1.0 - c));
                    return parent_pos + rot;
                }
            }
            _ => {}
        }

        let parent_pos = b
            .parent_id
            .map(|pid| self.body_position_au_depth(pid, t_days, depth + 1))
            .unwrap_or(DVec3::ZERO);

        let a = b.orbit_distance_au;
        let rel = if a <= 1e-9 || b.orbit_period_days <= 1e-6 {
            DVec3::ZERO
        } else {
            let mean_phase =
                b.initial_phase_deg.to_radians() + (t_days / b.orbit_period_days) * TAU;
            let e = b.eccentricity.clamp(0.0, 0.75);
            let phase = crate::orbit::solve_true_anomaly(mean_phase, e, 0.0);
            let r = a * (1.0 - e * e) / (1.0 + e * phase.cos()).max(0.15);
            let inc = b.inclination_deg.to_radians();
            DVec3::new(
                r * phase.cos(),
                r * phase.sin() * inc.sin(),
                r * phase.sin() * inc.cos(),
            )
        };

        // Add binary barycenter offset (e.g. Decillon & Leiner orbiting their shared barycenter!)
        let bary_offset = match b.co_orbital {
            CoOrbitalKind::BinaryBarycenter {
                barycenter_dist_km,
                local_orbit_days,
                local_inclination_deg,
                local_phase_deg,
                ..
            } if local_orbit_days > 1e-4 => {
                let r_au = barycenter_dist_km / KM_PER_AU;
                let ang = local_phase_deg.to_radians() + (t_days / local_orbit_days) * TAU;
                let inc = local_inclination_deg.to_radians();
                DVec3::new(
                    r_au * ang.cos(),
                    r_au * ang.sin() * inc.sin(),
                    r_au * ang.sin() * inc.cos(),
                )
            }
            _ => DVec3::ZERO,
        };

        parent_pos + rel + bary_offset
    }

    /// Translates this Star System's stellar flux, rings, moons, host gas giants, and binary/co-orbital
    /// partners into the exact `OrbitalSystem` consumed by the insolation & climate engines for `body_id`!
    pub fn build_orbital_system_for_body(&self, body_id: u32) -> OrbitalSystem {
        let Some(target) = self.body(body_id) else {
            return OrbitalSystem::default();
        };

        // Determine nominal distance from the central star/barycenter for target:
        // Moons use their parent planet's distance; Trojans with 0 AU inherit their host's distance!
        let star_dist_au = match target.kind {
            SystemBodyKind::Moon => target
                .parent_id
                .and_then(|pid| self.body(pid))
                .map(|p| p.orbit_distance_au)
                .unwrap_or(1.0)
                .max(0.05),
            _ => {
                let raw = if target.orbit_distance_au <= 1e-6 {
                    match target.co_orbital {
                        CoOrbitalKind::TrojanL4 { host_id }
                        | CoOrbitalKind::TrojanL5 { host_id } => self
                            .body(host_id)
                            .map(|h| h.orbit_distance_au)
                            .unwrap_or(1.0),
                        _ => target.orbit_distance_au,
                    }
                } else {
                    target.orbit_distance_au
                };
                raw.max(0.05)
            }
        };

        let mut lights = Vec::new();
        for s in self.bodies.iter().filter(|b| b.kind == SystemBodyKind::Star) {
            // For close circumbinary stars (orbiting shared barycenter inside the planet's orbit),
            // project their small physical separation into a realistic sky angular offset (few degrees)
            // instead of placing twin suns 180° apart with zero night!
            let sky_phase_deg = if s.orbit_distance_au > 1e-6 && s.orbit_distance_au < star_dist_au * 0.5 {
                let proj = s.orbit_distance_au * s.initial_phase_deg.to_radians().cos();
                (proj / star_dist_au).atan().to_degrees()
            } else {
                s.initial_phase_deg
            };
            lights.push(LightSource {
                name: s.name.clone(),
                enabled: true,
                luminosity_solar: s.luminosity_solar.max(0.001),
                color_temp_k: s.color_temp_k.clamp(1800.0, 30_000.0),
                distance_au: star_dist_au,
                distance_unit: DistanceUnit::Au,
                phase_offset_deg: sky_phase_deg,
                inclination_deg: s.inclination_deg,
            });
        }
        if lights.is_empty() {
            lights.push(LightSource::default());
        }

        let mut occluders = Vec::new();
        // 1. Target body's own planetary ring system
        let ring_inner = target.ring_inner_alt_km.max(200.0);
        let ring_outer = target.ring_outer_alt_km.max(ring_inner + 500.0);
        let mut ring = PlanetaryRing {
            enabled: target.has_rings,
            inner_altitude_km: ring_inner,
            outer_altitude_km: ring_outer,
            profile: RingBandProfile::generate(target.ring_preset, 128, target.id as u64 + 7),
            ..Default::default()
        };
        if !target.has_rings {
            ring.enabled = false;
        }
        occluders.push(Occluder::Ring(ring));

        // 2. Binary Planet Partner (e.g., Leiner eclipsing Decillon, or Decillon eclipsing Leiner!)
        if let CoOrbitalKind::BinaryBarycenter {
            partner_id,
            barycenter_dist_km,
            local_orbit_days,
            local_inclination_deg,
            local_phase_deg,
        } = target.co_orbital
        {
            if let Some(partner) = self.body(partner_id) {
                let partner_bary = match partner.co_orbital {
                    CoOrbitalKind::BinaryBarycenter {
                        barycenter_dist_km: pb,
                        ..
                    } => pb,
                    _ => barycenter_dist_km,
                };
                occluders.push(Occluder::Companion(CompanionOccluder {
                    name: format!("{} (Binary Partner)", partner.name),
                    enabled: true,
                    radius_km: partner.radius_km,
                    orbital_distance_km: (barycenter_dist_km + partner_bary).max(10_000.0),
                    distance_unit: DistanceUnit::Km,
                    orbital_period_days: local_orbit_days.max(0.5),
                    inclination_deg: local_inclination_deg,
                    phase_offset_deg: (local_phase_deg + 180.0).rem_euclid(360.0),
                }));
            }
        }

        // 3. Direct Moons orbiting `target`
        for m in self
            .bodies
            .iter()
            .filter(|b| b.parent_id == Some(target.id) && b.kind == SystemBodyKind::Moon)
        {
            occluders.push(Occluder::Companion(CompanionOccluder {
                name: m.name.clone(),
                enabled: true,
                radius_km: m.radius_km,
                orbital_distance_km: (m.orbit_distance_au * KM_PER_AU).max(1_000.0),
                distance_unit: m.distance_unit,
                orbital_period_days: m.orbit_period_days.max(0.2),
                inclination_deg: m.inclination_deg,
                phase_offset_deg: m.initial_phase_deg,
            }));
        }

        // 4. If `target` is a Habitable Moon, its Host Gas Giant casts huge regular eclipses!
        if target.kind == SystemBodyKind::Moon {
            if let Some(host) = target.parent_id.and_then(|pid| self.body(pid)) {
                occluders.push(Occluder::Companion(CompanionOccluder {
                    name: format!("{} (Host Planet)", host.name),
                    enabled: true,
                    radius_km: host.radius_km,
                    orbital_distance_km: (target.orbit_distance_au * KM_PER_AU).max(5_000.0),
                    distance_unit: DistanceUnit::Km,
                    orbital_period_days: target.orbit_period_days.max(0.5),
                    inclination_deg: target.inclination_deg,
                    phase_offset_deg: (target.initial_phase_deg + 180.0).rem_euclid(360.0),
                }));
            }
        }

        OrbitalSystem {
            lights,
            occluders,
            enable_ring_shine: target.has_rings,
        }
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize star system: {e}"))?;
        std::fs::write(path, json)
            .map_err(|e| format!("Failed to write star system '{}': {e}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read star system '{}': {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse star system JSON: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn astride_binary_system_maintains_decillon_leiner_barycenter_and_eclipses() {
        let sys = StarSystem::from_preset(StarSystemPreset::AstrideBinary);
        // Full canonical 10-body Astride System: Astride, Esaron, Xinan, Estris, Eros, Decillon, Leiner, Stella, Censer, Solice
        assert_eq!(sys.bodies.len(), 10);
        // Simulable terrestrial planets & moons: Esaron, Estris, Eros, Decillon, Leiner, Stella
        assert_eq!(sys.simulable_bodies().len(), 6);

        let p_dec = sys.body_position_au(4, 0.0);
        let p_lei = sys.body_position_au(5, 0.0);
        let sep_km = (p_dec - p_lei).length() * KM_PER_AU;
        // 172,064 + 1,362,675 = 1,534,739 km exact separation!
        assert!(
            (sep_km - 1_534_739.0).abs() < 200.0,
            "expected Decillon-Leiner separation ~1,534,739 km, got {sep_km:.0}"
        );

        let orb = sys.build_orbital_system_for_body(4);
        assert!(orb.primary_ring().is_some_and(|r| r.enabled));
        let has_leiner = orb
            .occluders
            .iter()
            .any(|o| matches!(o, Occluder::Companion(c) if c.name.contains("Leiner")));
        assert!(has_leiner, "expected Leiner binary partner as CompanionOccluder");

        let stella = sys.body(6).expect("Stella moon");
        assert!((stella.radius_km - 1_913.4).abs() < 0.1);
        assert!((stella.orbit_period_days - 36.0).abs() < 0.01);
        assert!(stella.planet_params.tidally_locked);
    }

    #[test]
    fn kepler_period_matches_earth_1_au() {
        let t = StarSystem::kepler_period_days(1.0, 1.0);
        assert!((t - 365.256).abs() < 0.01);
    }
}
