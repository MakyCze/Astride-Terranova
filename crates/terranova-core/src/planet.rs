//! Planetary physical parameters spanning 500 km to 50,000 km diameter.
//!
//! By default, surface gravity, atmospheric pressure, scale height, lapse rate, and
//! expected overturning circulation regimes are auto-derived from planetary size and
//! bulk density, while every key quantity can be overridden manually for creative freedom.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::chemistry::{LiquidCycle, LiquidKind};

const G_NEWTON: f64 = 6.674_30e-11; // m^3 / (kg * s^2)
const R_GAS: f64 = 8.314_462_618; // J / (mol * K)
const EARTH_RADIUS_KM: f64 = 6_371.0;
const EARTH_GRAVITY_MS2: f64 = 9.80665;
const EARTH_DENSITY_KG_M3: f64 = 5_514.0;
const EARTH_MASS_KG: f64 = 5.972_168e24;

fn default_min_dry_land_m() -> f64 {
    -430.0
}

/// High-level atmospheric & hydrologic simulation class of a planet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PlanetWeatherMode {
    /// Vacuum / airless world: no winds, no rainfall, no ocean currents, and surface liquids blocked.
    NoAtmosphere,
    /// Dry atmosphere (e.g. Mars / Dune): full Coriolis winds, jets & pressure systems, no liquids/rainfall.
    DryAtmosphere,
    /// Full coupled atmosphere, clouds, rainfall, and wind-driven ocean currents.
    #[default]
    Full,
}

impl PlanetWeatherMode {
    pub const ALL: [Self; 3] = [Self::NoAtmosphere, Self::DryAtmosphere, Self::Full];

    pub fn label(self) -> &'static str {
        match self {
            Self::NoAtmosphere => "No Atmosphere (Airless — No Winds/Liquids)",
            Self::DryAtmosphere => "No Liquids (Dry Atmosphere — Winds Only)",
            Self::Full => "Full Weather & Ocean Currents",
        }
    }

    pub fn has_atmosphere(self) -> bool {
        !matches!(self, Self::NoAtmosphere)
    }

    pub fn has_surface_liquid(self) -> bool {
        matches!(self, Self::Full)
    }
}

/// Planetary interior composition class used for forward & backwards
/// (Sea-Level Gravity → Self-Compressed Density, Diameter & Mass) physical solving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PlanetComposition {
    /// Earth/Venus/Mars-like iron core + silicate mantle.
    #[default]
    RockySilicate,
    /// Mercury-like dense iron-rich core.
    IronRich,
    /// Moon/Ceres-like low-iron silicate rock.
    LightRocky,
    /// Europa/Ganymede/Titan-like water/ice + rock interior.
    OceanIceWorld,
    /// Neptune/Uranus-like volatile mantle + H/He envelope.
    IceGiant,
    /// Jupiter/Saturn-like hydrogen-helium giant.
    GasGiant,
    /// User-defined manual bulk density.
    Custom,
}

impl PlanetComposition {
    pub const ALL: [Self; 7] = [
        Self::RockySilicate,
        Self::IronRich,
        Self::LightRocky,
        Self::OceanIceWorld,
        Self::IceGiant,
        Self::GasGiant,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::RockySilicate => "Rocky / Silicate (Earth-Like)",
            Self::IronRich => "Iron-Rich Core (Mercury-Like)",
            Self::LightRocky => "Light Silicate (Moon-Like)",
            Self::OceanIceWorld => "Ocean / Ice World (Titan-Like)",
            Self::IceGiant => "Ice Giant (Neptune-Like)",
            Self::GasGiant => "Gas Giant (Jupiter-Like)",
            Self::Custom => "Custom Density",
        }
    }

    /// Reference uncompressed/Earth-like bulk density (kg/m³).
    pub fn reference_density_kg_m3(self) -> f64 {
        match self {
            Self::RockySilicate => 5_514.0,
            Self::IronRich => 6_850.0,
            Self::LightRocky => 3_344.0,
            Self::OceanIceWorld => 2_150.0,
            Self::IceGiant => 1_638.0,
            Self::GasGiant => 1_326.0,
            Self::Custom => 5_514.0,
        }
    }

    /// Estimates realistic self-compressed bulk density (kg/m³) at a given sea-level gravity `g_ms2`.
    pub fn density_at_gravity(self, g_ms2: f64, fallback_density: f64) -> f64 {
        let g = g_ms2.max(0.1);
        match self {
            Self::RockySilicate => (5_514.0 * (g / 9.80665).powf(0.22)).clamp(2_800.0, 11_500.0),
            Self::IronRich => (6_850.0 * (g / 9.80665).powf(0.16)).clamp(4_800.0, 13_500.0),
            Self::LightRocky => (3_344.0 * (g / 1.62).powf(0.14)).clamp(2_200.0, 6_500.0),
            Self::OceanIceWorld => (2_150.0 * (g / 2.0).powf(0.18)).clamp(950.0, 4_200.0),
            Self::IceGiant => (1_638.0 * (g / 11.15).powf(0.30)).clamp(850.0, 3_600.0),
            Self::GasGiant => (1_326.0 * (g / 24.79).powf(0.55)).clamp(450.0, 4_500.0),
            Self::Custom => fallback_density.clamp(350.0, 15_000.0),
        }
    }

    pub fn is_giant(self) -> bool {
        matches!(self, Self::IceGiant | Self::GasGiant)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimulationMode {
    /// Fast interactive iteration (Geodesic Level 5–6).
    FastInteractive,
    /// High-resolution bake (Geodesic Level 7–8) for final rivers, glaciers, and exports.
    HighResBake,
}

impl SimulationMode {
    pub fn default_mesh_level(self) -> u8 {
        match self {
            Self::FastInteractive => 5,
            Self::HighResBake => 7,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FastInteractive => "Fast Interactive",
            Self::HighResBake => "High-Res Bake",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanetPreset {
    EarthLike,
    SuperWorldRinged,
    MiniWorld,
    TitanExotic,
    TidallyLocked,
}

impl PlanetPreset {
    pub const ALL: [Self; 5] = [
        Self::EarthLike,
        Self::SuperWorldRinged,
        Self::MiniWorld,
        Self::TitanExotic,
        Self::TidallyLocked,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::EarthLike => "Earth-Like (12,742 km)",
            Self::SuperWorldRinged => "Super-World w/ Rings (30,614 km)",
            Self::MiniWorld => "Small World (1,800 km)",
            Self::TitanExotic => "Cryogenic Methane World (5,150 km)",
            Self::TidallyLocked => "Tidally Locked World (11,200 km)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanetParams {
    pub name: String,
    /// Interior composition preset (Rocky, Iron-Rich, Ocean/Ice, Ice Giant, Gas Giant, Custom).
    #[serde(default)]
    pub composition: PlanetComposition,
    /// Weather & liquid regime (No Atmosphere / Dry Wind-Only / Full Atmosphere + Liquids).
    #[serde(default)]
    pub weather_mode: PlanetWeatherMode,
    /// Planet diameter in km (500..50,000 km for terrestrial worlds; up to 220,000 km for gas giants).
    pub diameter_km: f64,
    /// Bulk planetary density (kg/m^3), used to auto-derive surface gravity.
    pub bulk_density_kg_m3: f64,
    /// Optional manual surface gravity override (m/s^2).
    pub gravity_override_ms2: Option<f64>,
    /// Local solar day length in Earth hours (positive; use `retrograde` for reverse spin).
    pub day_length_hours: f64,
    /// Orbital year length in Earth days.
    pub year_length_earth_days: f64,
    /// Axial tilt / obliquity in degrees (0..90).
    pub axial_tilt_deg: f64,
    /// Orbital eccentricity (0.0 = circular, up to 0.75).
    pub orbital_eccentricity: f64,
    /// Orbital plane inclination / tilt relative to system ecliptic in degrees (-89..=89).
    #[serde(default)]
    pub orbital_inclination_deg: f64,
    /// Longitude of ascending node of the orbital plane in degrees (0..360).
    #[serde(default)]
    pub ascending_node_deg: f64,
    /// Longitude of periapsis in degrees (0..360).
    pub periapsis_lon_deg: f64,
    /// If true, spins clockwise viewed from north pole (flips Coriolis sign).
    pub retrograde: bool,
    /// If true, rotation locks 1:1 to orbital period (permanent substellar point).
    pub tidally_locked: bool,
    /// Optional manual sea-level atmospheric pressure override (bar).
    pub pressure_override_bar: Option<f64>,
    /// Mean atmospheric molar mass (kg/mol; Earth N2/O2 ≈ 0.02897).
    pub atmo_molar_mass_kg_mol: f64,
    /// Isobaric specific heat capacity c_p (J/(kg·K); Earth air ≈ 1004).
    pub atmo_cp_j_kg_k: f64,
    /// Radiative greenhouse strength multiplier (1.0 ≈ Earth-like).
    pub greenhouse_factor: f64,
    /// Baseline global mean surface temperature target (°C).
    pub baseline_mean_temp_c: f64,
    /// Global sea-level offset in meters (0.0 m default).
    pub sea_level_m: f64,
    /// Peak positive land elevation in meters (highest mountain altitude).
    pub max_elevation_m: f64,
    /// Lowest dry-land depression altitude in meters (<= sea_level_m; e.g., -430 m Dead Sea basin).
    #[serde(default = "default_min_dry_land_m")]
    pub min_dry_land_m: f64,
    /// Deepest ocean bathymetry depth in meters (negative).
    pub min_bathymetry_m: f64,
    /// Condensable liquid cycle (Water default; optional experimental exotic liquids).
    pub liquid_cycle: LiquidCycle,
}

impl Default for PlanetParams {
    fn default() -> Self {
        Self::from_preset(PlanetPreset::EarthLike)
    }
}

impl PlanetParams {
    pub fn from_preset(preset: PlanetPreset) -> Self {
        match preset {
            PlanetPreset::EarthLike => Self {
                name: "Terra Nova".to_owned(),
                composition: PlanetComposition::RockySilicate,
                weather_mode: PlanetWeatherMode::Full,
                diameter_km: 12_742.0,
                bulk_density_kg_m3: EARTH_DENSITY_KG_M3,
                gravity_override_ms2: None,
                day_length_hours: 24.0,
                year_length_earth_days: 365.25,
                axial_tilt_deg: 23.44,
                orbital_eccentricity: 0.0167,
                orbital_inclination_deg: 0.0,
                ascending_node_deg: 0.0,
                periapsis_lon_deg: 282.9,
                retrograde: false,
                tidally_locked: false,
                pressure_override_bar: None,
                atmo_molar_mass_kg_mol: 0.02897,
                atmo_cp_j_kg_k: 1004.0,
                greenhouse_factor: 1.0,
                baseline_mean_temp_c: 15.0,
                sea_level_m: 0.0,
                max_elevation_m: 8_850.0,
                min_dry_land_m: -430.0,
                min_bathymetry_m: -10_980.0,
                liquid_cycle: LiquidCycle::from_kind(LiquidKind::Water),
            },
            PlanetPreset::SuperWorldRinged => Self {
                name: "Ringed Super-World".to_owned(),
                composition: PlanetComposition::LightRocky,
                weather_mode: PlanetWeatherMode::Full,
                diameter_km: 30_614.0,
                bulk_density_kg_m3: 2_930.0,
                gravity_override_ms2: Some(12.56),
                day_length_hours: 32.0,
                year_length_earth_days: 675.0,
                axial_tilt_deg: 21.0,
                orbital_eccentricity: 0.02,
                orbital_inclination_deg: 0.0,
                ascending_node_deg: 0.0,
                periapsis_lon_deg: 45.0,
                retrograde: false,
                tidally_locked: false,
                pressure_override_bar: Some(1.30),
                atmo_molar_mass_kg_mol: 0.0288,
                atmo_cp_j_kg_k: 1005.0,
                greenhouse_factor: 1.15,
                baseline_mean_temp_c: 19.0,
                sea_level_m: 0.0,
                max_elevation_m: 16_000.0,
                min_dry_land_m: -750.0,
                min_bathymetry_m: -12_000.0,
                liquid_cycle: LiquidCycle::from_kind(LiquidKind::Water),
            },
            PlanetPreset::MiniWorld => Self {
                name: "Pebble Haven".to_owned(),
                composition: PlanetComposition::RockySilicate,
                weather_mode: PlanetWeatherMode::Full,
                diameter_km: 1_800.0,
                bulk_density_kg_m3: 5_200.0,
                gravity_override_ms2: None,
                day_length_hours: 18.0,
                year_length_earth_days: 220.0,
                axial_tilt_deg: 16.0,
                orbital_eccentricity: 0.03,
                orbital_inclination_deg: 0.0,
                ascending_node_deg: 0.0,
                periapsis_lon_deg: 0.0,
                retrograde: false,
                tidally_locked: false,
                pressure_override_bar: Some(0.65),
                atmo_molar_mass_kg_mol: 0.02897,
                atmo_cp_j_kg_k: 1004.0,
                greenhouse_factor: 1.05,
                baseline_mean_temp_c: 11.0,
                sea_level_m: 0.0,
                max_elevation_m: 6_500.0,
                min_dry_land_m: -200.0,
                min_bathymetry_m: -5_000.0,
                liquid_cycle: LiquidCycle::from_kind(LiquidKind::Water),
            },
            PlanetPreset::TitanExotic => Self {
                name: "Cryo-Methane World".to_owned(),
                composition: PlanetComposition::OceanIceWorld,
                weather_mode: PlanetWeatherMode::Full,
                diameter_km: 5_150.0,
                bulk_density_kg_m3: 1_880.0,
                gravity_override_ms2: Some(1.35),
                day_length_hours: 382.0,
                year_length_earth_days: 1_200.0,
                axial_tilt_deg: 26.7,
                orbital_eccentricity: 0.05,
                orbital_inclination_deg: 0.0,
                ascending_node_deg: 0.0,
                periapsis_lon_deg: 90.0,
                retrograde: false,
                tidally_locked: false,
                pressure_override_bar: Some(1.45),
                atmo_molar_mass_kg_mol: 0.0278,
                atmo_cp_j_kg_k: 1040.0,
                greenhouse_factor: 1.25,
                baseline_mean_temp_c: -179.0,
                sea_level_m: 0.0,
                max_elevation_m: 3_500.0,
                min_dry_land_m: -180.0,
                min_bathymetry_m: -2_500.0,
                liquid_cycle: LiquidCycle::from_kind(LiquidKind::Methane),
            },
            PlanetPreset::TidallyLocked => Self {
                name: "Eyeball Prime".to_owned(),
                composition: PlanetComposition::RockySilicate,
                weather_mode: PlanetWeatherMode::Full,
                diameter_km: 11_200.0,
                bulk_density_kg_m3: 5_400.0,
                gravity_override_ms2: None,
                day_length_hours: 360.0,
                year_length_earth_days: 15.0,
                axial_tilt_deg: 0.5,
                orbital_eccentricity: 0.01,
                orbital_inclination_deg: 0.0,
                ascending_node_deg: 0.0,
                periapsis_lon_deg: 0.0,
                retrograde: false,
                tidally_locked: true,
                pressure_override_bar: Some(1.2),
                atmo_molar_mass_kg_mol: 0.02897,
                atmo_cp_j_kg_k: 1004.0,
                greenhouse_factor: 1.1,
                baseline_mean_temp_c: 8.0,
                sea_level_m: 0.0,
                max_elevation_m: 8_000.0,
                min_dry_land_m: -350.0,
                min_bathymetry_m: -8_000.0,
                liquid_cycle: LiquidCycle::from_kind(LiquidKind::Water),
            },
        }
    }

    /// Exact NASA Earth Fact Sheet physical & orbital parameters for the bundled Official Earth preset.
    /// - Mean diameter `12,742 km`, bulk density `5,514 kg/m³`, standard gravity `9.80665 m/s²` (`1.000 M⊕`)
    /// - Sea-level pressure `1.01325 bar` (`1013.25 hPa`), dry air `0.028965 kg/mol`, `c_p = 1004.6 J/(kg·K)`
    /// - Solar day `24.0 h`, sidereal year `365.25636 d`, obliquity `23.4393°`, eccentricity `0.0167086`
    /// - Geocentric solar longitude of perihelion `282.9°` (January 3 perihelion / July 4 aphelion)
    /// - Altitude bounds: Mt. Everest `+8,849 m`, Sea Level `0 m`, Dead Sea `-430 m`, Challenger Deep `-10,984 m`.
    pub fn earth_official() -> Self {
        Self {
            name: "Earth".to_owned(),
            composition: PlanetComposition::RockySilicate,
            weather_mode: PlanetWeatherMode::Full,
            diameter_km: 12_742.0,
            bulk_density_kg_m3: EARTH_DENSITY_KG_M3,
            gravity_override_ms2: Some(EARTH_GRAVITY_MS2),
            day_length_hours: 24.0,
            year_length_earth_days: 365.25636,
            axial_tilt_deg: 23.4393,
            orbital_eccentricity: 0.0167086,
            orbital_inclination_deg: 0.0,
            ascending_node_deg: 0.0,
            periapsis_lon_deg: 282.9,
            retrograde: false,
            tidally_locked: false,
            pressure_override_bar: Some(1.01325),
            atmo_molar_mass_kg_mol: 0.028965,
            atmo_cp_j_kg_k: 1004.6,
            greenhouse_factor: 1.0,
            baseline_mean_temp_c: 15.0,
            sea_level_m: 0.0,
            max_elevation_m: 8_849.0,
            min_dry_land_m: -430.0,
            min_bathymetry_m: -10_984.0,
            liquid_cycle: LiquidCycle::from_kind(LiquidKind::Water),
        }
    }

    /// Switches the planet's weather simulation mode, enforcing physical vacuum/dry-surface rules:
    /// - `NoAtmosphere`: blocks surface liquids (`LiquidKind::None`) and sets pressure to 0 bar.
    /// - `DryAtmosphere`: removes surface liquids (`LiquidKind::None`), keeping atmosphere & winds.
    /// - `Full`: ensures an active surface liquid (defaults to Water if previously `None`).
    pub fn set_weather_mode(&mut self, mode: PlanetWeatherMode) {
        self.weather_mode = mode;
        match mode {
            PlanetWeatherMode::NoAtmosphere => {
                self.liquid_cycle = LiquidCycle::from_kind(LiquidKind::None);
                self.pressure_override_bar = Some(0.0);
            }
            PlanetWeatherMode::DryAtmosphere => {
                self.liquid_cycle = LiquidCycle::from_kind(LiquidKind::None);
                if self.pressure_override_bar.is_some_and(|p| p < 1e-4) {
                    self.pressure_override_bar = None;
                }
            }
            PlanetWeatherMode::Full => {
                if self.liquid_cycle.kind.is_none() {
                    self.liquid_cycle = LiquidCycle::from_kind(LiquidKind::Water);
                }
                if self.pressure_override_bar.is_some_and(|p| p < 1e-4) {
                    self.pressure_override_bar = None;
                }
            }
        }
        self.clamp_valid();
    }

    #[inline]
    pub fn has_atmosphere(&self) -> bool {
        self.weather_mode.has_atmosphere()
    }

    #[inline]
    pub fn has_surface_liquid(&self) -> bool {
        self.weather_mode.has_surface_liquid() && !self.liquid_cycle.kind.is_none()
    }

    pub fn clamp_valid(&mut self) {
        let max_d = if self.composition.is_giant() {
            240_000.0
        } else {
            50_000.0
        };
        self.diameter_km = self.diameter_km.clamp(500.0, max_d);
        self.bulk_density_kg_m3 = self.bulk_density_kg_m3.clamp(350.0, 15_000.0);
        self.day_length_hours = self.day_length_hours.clamp(1.0, 50_000.0);
        self.year_length_earth_days = self.year_length_earth_days.clamp(2.0, 100_000.0);
        self.axial_tilt_deg = self.axial_tilt_deg.clamp(0.0, 90.0);
        self.orbital_eccentricity = self.orbital_eccentricity.clamp(0.0, 0.75);
        self.orbital_inclination_deg = self.orbital_inclination_deg.clamp(-89.0, 89.0);
        self.ascending_node_deg = self.ascending_node_deg.rem_euclid(360.0);
        self.periapsis_lon_deg = self.periapsis_lon_deg.rem_euclid(360.0);
        self.max_elevation_m = if self.max_elevation_m.is_finite() {
            self.max_elevation_m.clamp(500.0, 60_000.0)
        } else {
            8_848.0
        };
        self.min_bathymetry_m = if self.min_bathymetry_m.is_finite() {
            self.min_bathymetry_m.clamp(-60_000.0, -200.0)
        } else {
            -10_984.0
        };
        let sea_lo = (self.min_bathymetry_m + 100.0).min(self.max_elevation_m - 100.0);
        let sea_hi = (self.max_elevation_m - 100.0).max(sea_lo);
        self.sea_level_m = if self.sea_level_m.is_finite() {
            self.sea_level_m.clamp(sea_lo, sea_hi)
        } else {
            0.0_f64.clamp(sea_lo, sea_hi)
        };
        let dry_min = self.min_bathymetry_m.max(-10_000.0).min(self.sea_level_m);
        self.min_dry_land_m = if self.min_dry_land_m.is_finite() {
            self.min_dry_land_m.clamp(dry_min, self.sea_level_m)
        } else {
            self.sea_level_m
        };
        if let Some(g) = &mut self.gravity_override_ms2 {
            *g = g.clamp(0.1, 80.0);
        }
        match self.weather_mode {
            PlanetWeatherMode::NoAtmosphere => {
                if !self.liquid_cycle.kind.is_none() {
                    self.liquid_cycle = LiquidCycle::from_kind(LiquidKind::None);
                }
                self.pressure_override_bar = Some(0.0);
            }
            PlanetWeatherMode::DryAtmosphere => {
                if !self.liquid_cycle.kind.is_none() {
                    self.liquid_cycle = LiquidCycle::from_kind(LiquidKind::None);
                }
                if let Some(p) = &mut self.pressure_override_bar {
                    *p = p.clamp(0.005, 100.0);
                }
            }
            PlanetWeatherMode::Full => {
                if self.liquid_cycle.kind.is_none() {
                    self.weather_mode = PlanetWeatherMode::DryAtmosphere;
                }
                if let Some(p) = &mut self.pressure_override_bar {
                    *p = p.clamp(0.005, 100.0);
                }
            }
        }
    }

    /// Planetary mass in kilograms (`M = g * R^2 / G`, matching effective gravity & radius).
    #[inline]
    pub fn mass_kg(&self) -> f64 {
        let r = self.radius_m();
        (self.effective_gravity_ms2() * r * r) / G_NEWTON
    }

    /// Planetary mass in Earth masses (`M⊕`).
    #[inline]
    pub fn mass_earth(&self) -> f64 {
        self.mass_kg() / EARTH_MASS_KG
    }

    /// Backwards solver (Mode A): given `composition` and target sea-level gravity `target_g_ms2`,
    /// computes self-compressed bulk density `rho(g)`, required diameter `D = 2 * 3g / (4*pi*G*rho)`,
    /// and resulting mass (`M⊕`), clearing any manual gravity override so physics are 100% consistent!
    pub fn solve_from_composition_and_gravity(&mut self, target_g_ms2: f64) {
        let g = target_g_ms2.clamp(0.1, 80.0);
        let rho = self.composition.density_at_gravity(g, self.bulk_density_kg_m3);
        let r_m = (3.0 * g) / (4.0 * PI * G_NEWTON * rho);
        self.bulk_density_kg_m3 = rho;
        self.diameter_km = (r_m * 2.0) / 1000.0;
        self.gravity_override_ms2 = None;
        self.clamp_valid();
    }

    /// Backwards solver (Mode B): keeps current `diameter_km` fixed and solves the exact required
    /// `bulk_density_kg_m3 = 3g / (4*pi*G*R)` and mass from sea-level gravity `target_g_ms2`.
    pub fn solve_density_from_gravity_keeping_diameter(&mut self, target_g_ms2: f64) {
        let g = target_g_ms2.clamp(0.1, 80.0);
        let r_m = self.radius_m().max(1_000.0);
        let rho = (3.0 * g) / (4.0 * PI * G_NEWTON * r_m);
        self.bulk_density_kg_m3 = rho.clamp(350.0, 15_000.0);
        self.composition = PlanetComposition::Custom;
        self.gravity_override_ms2 = None;
        self.clamp_valid();
    }

    /// Backwards solver (Mode C): given target mass `target_mass_earth` (`M⊕`) and current bulk density,
    /// solves `diameter_km` and resulting surface gravity!
    pub fn solve_diameter_from_mass_keeping_density(&mut self, target_mass_earth: f64) {
        let m_kg = target_mass_earth.clamp(1e-4, 4_000.0) * EARTH_MASS_KG;
        let rho = self.bulk_density_kg_m3.max(350.0);
        let r_m = ((3.0 * m_kg) / (4.0 * PI * rho)).cbrt();
        self.diameter_km = (r_m * 2.0) / 1000.0;
        self.gravity_override_ms2 = None;
        self.clamp_valid();
    }

    /// Backwards solver (Mode D): keeps current `diameter_km` fixed and solves `bulk_density_kg_m3`
    /// and gravity from target mass `target_mass_earth` (`M⊕`).
    pub fn solve_density_from_mass_keeping_diameter(&mut self, target_mass_earth: f64) {
        let m_kg = target_mass_earth.clamp(1e-4, 4_000.0) * EARTH_MASS_KG;
        let r_m = self.radius_m().max(1_000.0);
        let vol = (4.0 / 3.0) * PI * r_m.powi(3);
        self.bulk_density_kg_m3 = (m_kg / vol).clamp(350.0, 15_000.0);
        self.composition = PlanetComposition::Custom;
        self.gravity_override_ms2 = None;
        self.clamp_valid();
    }

    #[inline]
    pub fn radius_km(&self) -> f64 {
        self.diameter_km * 0.5
    }

    #[inline]
    pub fn radius_m(&self) -> f64 {
        self.radius_km() * 1000.0
    }

    #[inline]
    pub fn circumference_km(&self) -> f64 {
        PI * self.diameter_km
    }

    #[inline]
    pub fn surface_area_km2(&self) -> f64 {
        4.0 * PI * self.radius_km() * self.radius_km()
    }

    /// Auto-derived Newtonian surface gravity from radius and bulk density: `g = (4/3) * pi * G * rho * R`.
    #[inline]
    pub fn auto_gravity_ms2(&self) -> f64 {
        (4.0 / 3.0) * PI * G_NEWTON * self.bulk_density_kg_m3 * self.radius_m()
    }

    /// Effective surface gravity (m/s^2), using manual override if present.
    #[inline]
    pub fn effective_gravity_ms2(&self) -> f64 {
        self.gravity_override_ms2
            .unwrap_or_else(|| self.auto_gravity_ms2())
            .max(0.05)
    }

    /// Auto-derived baseline sea-level atmospheric pressure (bar) scaling gently with gravity & radius.
    #[inline]
    pub fn auto_pressure_bar(&self) -> f64 {
        let g_rel = self.effective_gravity_ms2() / EARTH_GRAVITY_MS2;
        let r_rel = self.radius_km() / EARTH_RADIUS_KM;
        // Empirical terrestrial scaling bounded to sensible rocky-world retention range
        (1.01325 * g_rel.powf(0.85) * r_rel.powf(0.25)).clamp(0.02, 20.0)
    }

    /// Effective sea-level atmospheric pressure in bar (`0.0` in `NoAtmosphere` mode).
    #[inline]
    pub fn effective_pressure_bar(&self) -> f64 {
        if !self.has_atmosphere() {
            return 0.0;
        }
        self.pressure_override_bar
            .unwrap_or_else(|| self.auto_pressure_bar())
            .max(0.005)
    }

    /// Atmospheric scale height `H = R_specific * T / g` in km.
    #[inline]
    pub fn scale_height_km(&self) -> f64 {
        let r_spec = R_GAS / self.atmo_molar_mass_kg_mol.max(0.002);
        let t_k = (self.baseline_mean_temp_c + 273.15).max(30.0);
        (r_spec * t_k / self.effective_gravity_ms2()) / 1000.0
    }

    /// Dry adiabatic lapse rate `g / c_p` in °C per km of elevation.
    #[inline]
    pub fn dry_lapse_rate_c_per_km(&self) -> f64 {
        (self.effective_gravity_ms2() / self.atmo_cp_j_kg_k.max(200.0)) * 1000.0
    }

    /// Approximate moist environmental lapse rate (~65% of dry lapse rate) in °C/km.
    #[inline]
    pub fn moist_lapse_rate_c_per_km(&self) -> f64 {
        self.dry_lapse_rate_c_per_km() * 0.66
    }

    /// Number of local solar days per planetary year.
    #[inline]
    pub fn local_days_per_year(&self) -> f64 {
        if self.tidally_locked {
            1.0
        } else {
            (self.year_length_earth_days * 24.0) / self.day_length_hours.max(1.0)
        }
    }

    /// Signed planetary angular rotation rate `Omega` (rad/s). Negative if retrograde.
    #[inline]
    pub fn omega_rad_s(&self) -> f64 {
        let period_s = if self.tidally_locked {
            self.year_length_earth_days * 86_400.0
        } else {
            self.day_length_hours * 3_600.0
        };
        let mag = (2.0 * PI) / period_s.max(60.0);
        if self.retrograde { -mag } else { mag }
    }

    /// Dimensionless Held-Hou thermal Rossby number `Ro_T = (g * H * dTheta/Theta) / (Omega^2 * R^2)`.
    #[inline]
    pub fn thermal_rossby_number(&self) -> f64 {
        let g = self.effective_gravity_ms2();
        let h_m = self.scale_height_km() * 1000.0;
        let omega = self.omega_rad_s().abs();
        let r = self.radius_m();
        let dtheta_frac = 0.22; // typical equator-to-pole fractional potential temp contrast
        let denom = (omega * r).powi(2).max(1e-6);
        (g * h_m * dtheta_frac) / denom
    }

    /// Estimated atmospheric circulation regime label based on weather mode, Rossby number & tidal locking.
    pub fn circulation_regime_summary(&self) -> String {
        if !self.has_atmosphere() {
            return "Airless Vacuum (Radiative Surface Only — No Winds/Liquids)".to_owned();
        }
        if self.tidally_locked {
            return if self.has_surface_liquid() {
                "Tidally Locked (Substellar–Antistellar Overturning)".to_owned()
            } else {
                "Tidally Locked Dry Atmosphere (Winds Only)".to_owned()
            };
        }
        let ro = self.thermal_rossby_number();
        let spin = if self.retrograde { "Retrograde" } else { "Prograde" };
        let dry_tag = if self.has_surface_liquid() { "" } else { ", Dry/No Liquids" };
        if ro > 0.35 {
            format!("1-Cell / Hem. (Slow/Small Hadley, {spin}{dry_tag}, Ro={ro:.2})")
        } else if ro > 0.035 {
            format!("3-Cell / Hem. (Earth-like Hadley–Ferrel–Polar, {spin}{dry_tag}, Ro={ro:.3})")
        } else if ro > 0.008 {
            format!("5-Cell / Hem. (Multi-Jet Super-World, {spin}{dry_tag}, Ro={ro:.4})")
        } else {
            format!("7+ Banded Jets / Hem. (Rapid Giant Regime, {spin}{dry_tag}, Ro={ro:.4})")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earth_defaults_match_physics() {
        let e = PlanetParams::default();
        assert!((e.effective_gravity_ms2() - 9.81).abs() < 0.05);
        assert!((e.scale_height_km() - 8.4).abs() < 0.5);
        assert!((e.dry_lapse_rate_c_per_km() - 9.77).abs() < 0.2);
        let ro = e.thermal_rossby_number();
        assert!(ro > 0.04 && ro < 0.15, "Earth Ro_T={ro}");
    }

    #[test]
    fn clamp_valid_never_panics_on_inverted_altitude_bounds_or_nan() {
        let mut p = PlanetParams::default();
        p.min_bathymetry_m = -200.0;
        p.sea_level_m = -1500.0;
        p.min_dry_land_m = -5000.0;
        p.clamp_valid();
        assert!(p.min_bathymetry_m < p.sea_level_m);
        assert!(p.min_dry_land_m <= p.sea_level_m);

        p.max_elevation_m = 500.0;
        p.sea_level_m = 2000.0;
        p.clamp_valid();
        assert!(p.sea_level_m < p.max_elevation_m);

        p.sea_level_m = f64::NAN;
        p.min_dry_land_m = f64::NAN;
        p.clamp_valid();
        assert!(p.sea_level_m.is_finite() && p.min_dry_land_m.is_finite());
    }

    #[test]
    fn super_world_has_lower_rossby_than_mini_world() {
        let mini = PlanetParams::from_preset(PlanetPreset::MiniWorld);
        let super_w = PlanetParams::from_preset(PlanetPreset::SuperWorldRinged);
        assert!(mini.thermal_rossby_number() > super_w.thermal_rossby_number() * 10.0);
    }

    #[test]
    fn reverse_gravity_and_composition_solvers_match_earth_and_jupiter() {
        // Earth rocky composition @ 9.81 m/s² -> ~12,726 km diameter, ~1.0 M⊕
        let mut p = PlanetParams::default();
        p.composition = PlanetComposition::RockySilicate;
        p.solve_from_composition_and_gravity(9.80665);
        assert!((p.diameter_km - 12_726.0).abs() < 150.0, "D={}", p.diameter_km);
        assert!((p.mass_earth() - 1.0).abs() < 0.05, "M={}", p.mass_earth());

        // Jupiter gas giant composition @ 24.79 m/s² -> ~133,800 km diameter, ~278 M⊕
        let mut j = PlanetParams::default();
        j.composition = PlanetComposition::GasGiant;
        j.solve_from_composition_and_gravity(24.79);
        assert!(j.diameter_km > 110_000.0 && j.diameter_km < 160_000.0, "D={}", j.diameter_km);
        assert!(j.mass_earth() > 200.0 && j.mass_earth() < 360.0, "M={}", j.mass_earth());
        assert!((j.effective_gravity_ms2() - 24.79).abs() < 0.2);

        // Keep diameter fixed, solve density backwards from gravity
        let mut custom = PlanetParams::default();
        custom.diameter_km = 12_742.0;
        custom.solve_density_from_gravity_keeping_diameter(14.7);
        assert!((custom.effective_gravity_ms2() - 14.7).abs() < 0.05);
        assert!(custom.bulk_density_kg_m3 > 8_000.0);
    }
}
