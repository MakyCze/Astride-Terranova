//! `terranova-climate` — Coupled 2-layer atmospheric GCM, Stommel-Munk ocean currents &
//! coastal upwelling, forced updrafts/downdrafts & static/dynamic temperature sources,
//! climographs & Köppen-Geiger classification (Milestone 4), plus hydrology/glaciers/biomes
//! (Milestone 5).

pub mod atmosphere;
pub mod biomes;
pub mod climograph;
pub mod cryosphere;
pub mod food;
pub mod forcing;
pub mod geology;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod hydrology;
pub mod inverse;
pub mod ocean;
pub mod state;
pub mod stream;

pub use atmosphere::{
    estimate_hadley_cells, simulate_annual_climate, simulate_climate_with_continuation,
    simulate_climate_with_progress,
};
pub use biomes::{
    BiomeEnvelope, BiomeMap, biome_color_and_name, biome_color_and_name_with_palette,
    biome_kind_envelope, classify_biomes, classify_biomes_with_smoothing, resolve_biome_override,
    resolve_biome_override_with_palette,
};
pub use climograph::{MonthlyClimateBin, StationClimograph};
pub use cryosphere::{CryoClass, CryosphereConfig, CryosphereState, solve_cryosphere};
pub use food::{
    FarmingTech, FoodConfig, FoodState, LifestyleKind, SoilKind, StapleKind, solve_food,
};
pub use forcing::{
    evaluate_temp_source_c, sample_temp_source_curve, simplify_spherical_polyline,
};
pub use geology::{
    GeologyConfig, GeologyState, GeologyTectonicHints, ResourceDistrict, ResourceKind,
    ResourceViewMode, RockClass, TechAge, solve_geology,
};
pub use hydrology::{
    BasinInfo, HydrologyConfig, HydrologyState, LakeInfo, LakeKind, carve_river_valleys,
    estimate_pet_mm_yr, solve_hydrology, solve_hydrology_with_geology,
};
pub use inverse::{
    BiomeConflictDiagnostic, InverseClimateReport, solve_backward_biome_climate,
};
pub use state::{
    AnnualClimate, ClimateKeyframe, ClimateProgressTracker, ClimateResolutionStrategy,
    ClimateSimConfig, ComputeBackend, InstantWeatherSample, SavedWeatherArchive, WeatherCheckpoint,
    WeatherTimeInterval, estimate_climate_resources,
};
pub use stream::{StreamFrameEntry, StreamedClimateReader, StreamedClimateWriter};

/// Returns a human-readable summary of the active hardware compute GPU (e.g. `"AMD Radeon RX 9070 XT (Vulkan)"`),
/// or `None` if GPU compute is disabled or no compatible hardware adapter is present.
pub fn gpu_device_summary() -> Option<String> {
    #[cfg(feature = "gpu")]
    {
        gpu::gpu_device_summary()
    }
    #[cfg(not(feature = "gpu"))]
    {
        None
    }
}

use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Selectable color palette for rendering classified biomes & biome legends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BiomePalette {
    /// Earth-like satellite / atlas colors.
    #[default]
    Natural,
    /// Bright, maximally distinct colors across the hue wheel so adjacent biomes pop apart immediately.
    HighContrast,
}

impl BiomePalette {
    pub fn label(self) -> &'static str {
        match self {
            Self::Natural => "Natural",
            Self::HighContrast => "High Contrast",
        }
    }
}

/// Core physical biome taxonomy (~18 standard biomes) used for both climate classification
/// and backward biome-constrained climate painting.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BiomeKind {
    OpenOcean = 0,
    CoastalShelf = 1,
    PolarSeaIce = 2,
    TropicalRainforest = 3,
    TropicalMonsoon = 4,
    Savanna = 5,
    HotDesert = 6,
    ColdDesert = 7,
    SemiAridSteppe = 8,
    MediterraneanChaparral = 9,
    TemperateBroadleaf = 10,
    TemperateRainforest = 11,
    TemperateGrassland = 12,
    BorealTaiga = 13,
    Tundra = 14,
    Alpine = 15,
    GlacierIceSheet = 16,
    WetlandSwamp = 17,
}

impl BiomeKind {
    pub const ALL: [Self; 18] = [
        Self::OpenOcean,
        Self::CoastalShelf,
        Self::PolarSeaIce,
        Self::TropicalRainforest,
        Self::TropicalMonsoon,
        Self::Savanna,
        Self::HotDesert,
        Self::ColdDesert,
        Self::SemiAridSteppe,
        Self::MediterraneanChaparral,
        Self::TemperateBroadleaf,
        Self::TemperateRainforest,
        Self::TemperateGrassland,
        Self::BorealTaiga,
        Self::Tundra,
        Self::Alpine,
        Self::GlacierIceSheet,
        Self::WetlandSwamp,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenOcean => "Open Ocean",
            Self::CoastalShelf => "Coastal Shelf",
            Self::PolarSeaIce => "Polar Sea Ice",
            Self::TropicalRainforest => "Tropical Rainforest",
            Self::TropicalMonsoon => "Tropical Monsoon Forest",
            Self::Savanna => "Savanna",
            Self::HotDesert => "Hot Desert",
            Self::ColdDesert => "Cold Desert",
            Self::SemiAridSteppe => "Semi-Arid Steppe",
            Self::MediterraneanChaparral => "Mediterranean / Chaparral",
            Self::TemperateBroadleaf => "Temperate Broadleaf Forest",
            Self::TemperateRainforest => "Temperate Rainforest",
            Self::TemperateGrassland => "Temperate Grassland",
            Self::BorealTaiga => "Boreal / Taiga",
            Self::Tundra => "Tundra",
            Self::Alpine => "Alpine / High Mountain",
            Self::GlacierIceSheet => "Glacier / Ice Sheet",
            Self::WetlandSwamp => "Wetland / Swamp / Mangrove",
        }
    }

    pub fn color_rgb(self) -> [u8; 3] {
        match self {
            Self::OpenOcean => [18, 52, 102],
            Self::CoastalShelf => [38, 105, 152],
            Self::PolarSeaIce => [205, 226, 240],
            Self::TropicalRainforest => [20, 102, 42],
            Self::TropicalMonsoon => [44, 128, 54],
            Self::Savanna => [164, 174, 72],
            Self::HotDesert => [226, 198, 134],
            Self::ColdDesert => [194, 178, 146],
            Self::SemiAridSteppe => [198, 176, 108],
            Self::MediterraneanChaparral => [146, 148, 78],
            Self::TemperateBroadleaf => [68, 136, 68],
            Self::TemperateRainforest => [34, 114, 76],
            Self::TemperateGrassland => [138, 176, 86],
            Self::BorealTaiga => [56, 98, 76],
            Self::Tundra => [142, 152, 132],
            Self::Alpine => [148, 142, 138],
            Self::GlacierIceSheet => [234, 242, 248],
            Self::WetlandSwamp => [54, 122, 102],
        }
    }

    /// Bright, maximally distinct colors across the hue wheel so adjacent biomes stand out clearly.
    pub fn high_contrast_color_rgb(self) -> [u8; 3] {
        match self {
            Self::OpenOcean => [12, 34, 92],
            Self::CoastalShelf => [0, 148, 255],
            Self::PolarSeaIce => [208, 246, 255],
            Self::TropicalRainforest => [0, 176, 54],
            Self::TropicalMonsoon => [108, 242, 32],
            Self::Savanna => [255, 166, 0],
            Self::HotDesert => [255, 242, 54],
            Self::ColdDesert => [212, 150, 112],
            Self::SemiAridSteppe => [255, 102, 38],
            Self::MediterraneanChaparral => [236, 46, 136],
            Self::TemperateBroadleaf => [36, 218, 128],
            Self::TemperateRainforest => [0, 186, 170],
            Self::TemperateGrassland => [186, 232, 66],
            Self::BorealTaiga => [126, 78, 224],
            Self::Tundra => [206, 146, 255],
            Self::Alpine => [228, 48, 56],
            Self::GlacierIceSheet => [252, 254, 255],
            Self::WetlandSwamp => [0, 238, 224],
        }
    }

    #[inline]
    pub fn color_rgb_with_palette(self, palette: BiomePalette) -> [u8; 3] {
        match palette {
            BiomePalette::Natural => self.color_rgb(),
            BiomePalette::HighContrast => self.high_contrast_color_rgb(),
        }
    }
}

/// Custom user-defined biome target envelope for worldbuilding & backward climate solving.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomBiomeDef {
    pub id: u16,
    pub name: String,
    pub color_rgb: [u8; 3],
    pub target_mean_temp_c: f32,
    pub target_annual_precip_mm: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerticalForcingDir {
    /// Throws air constantly from lower layer to upper layer (low pressure, convergence, storms).
    Updraft,
    /// Forces air constantly from upper layer to lower layer (high pressure, divergence, dry dome).
    Downdraft,
}

/// Paintable/placed forced vertical air plume with optional artificial swirl override.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForcedVerticalAirZone {
    pub name: String,
    pub enabled: bool,
    pub direction: VerticalForcingDir,
    pub center_unit: DVec3,
    pub radius_km: f64,
    /// Vertical velocity forcing magnitude (m/s equivalent mass flux).
    pub strength: f32,
    /// Optional forced rotation/swirl rate (rad/s). When `None`, natural planetary Coriolis takes over.
    pub swirl_override_rad_s: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TempSourceLayer {
    Surface,
    Air,
    Sea,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TempSourceMode {
    Static {
        target_temp_c: f32,
    },
    /// Smoothly varying deterministic random temperature within `[min_temp_c, max_temp_c]`.
    DynamicSmoothRandom {
        min_temp_c: f32,
        max_temp_c: f32,
        /// Characteristic fluctuation timescale in Earth days.
        timescale_days: f32,
        seed: u64,
        /// If true, loops seamlessly over 1 planetary year; if false, drifts freely across multiple years.
        loop_with_year: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForcedTemperatureSource {
    pub name: String,
    pub enabled: bool,
    pub layer: TempSourceLayer,
    pub center_unit: DVec3,
    pub radius_km: f64,
    pub mode: TempSourceMode,
}

/// Controls how strictly the backward biome-constrained climate solver adheres to raw physics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BackwardBiomeMode {
    /// Adjusts only realistic physical boundary levers and reports physical conflicts.
    StrictPhysics,
    /// Smoothly blends physical boundary levers with minimal compensating forcing (`0.0..1.0`).
    GuidedAssimilation { enforcement: f32 },
    /// Synthesizes compensating forcing so painted biomes always succeed and ripple downstream.
    EnforcedBiomes,
}

impl BackwardBiomeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::StrictPhysics => "Strict Physics",
            Self::GuidedAssimilation { .. } => "Guided Assimilation",
            Self::EnforcedBiomes => "Enforced Biomes",
        }
    }
}

impl Default for BackwardBiomeMode {
    fn default() -> Self {
        Self::GuidedAssimilation { enforcement: 0.6 }
    }
}

/// Vertical atmospheric or oceanic band pushed by a Forced Jet Stream or Forced Swirl Vortex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WindForcingLayer {
    /// Lower troposphere (`L0–L1`, surface winds & storm boundary layer).
    SurfaceLower,
    /// Upper troposphere jet core (`L2–L3`, ~500–250 hPa).
    #[default]
    UpperJet,
    /// Full tropospheric column (`L0–L3`, planet-sculpting mega-stream).
    FullColumn,
    /// Direct 1.5-layer shallow-water ocean current / whirlpool forcing.
    OceanCurrent,
}

impl WindForcingLayer {
    pub const ALL: [Self; 4] = [
        Self::SurfaceLower,
        Self::UpperJet,
        Self::FullColumn,
        Self::OceanCurrent,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SurfaceLower => "Surface Wind (L0–L1)",
            Self::UpperJet => "Upper Jet (L2–L3)",
            Self::FullColumn => "Full Air Column (L0–L3)",
            Self::OceanCurrent => "Ocean Current / Sea",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::SurfaceLower => "Surf",
            Self::UpperJet => "Jet",
            Self::FullColumn => "FullAir",
            Self::OceanCurrent => "Ocean",
        }
    }
}

/// Controls how a Forced Jet Stream or Swirl blends with natural Coriolis & pressure dynamics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WindForcingMode {
    /// Adds smooth directional acceleration so Coriolis, mountains & storms still interact organically.
    #[default]
    AdditivePush,
    /// Strongly relaxes velocity toward the exact target vector ("Abandon Reality" — overpowers Coriolis!).
    HardOverride,
}

impl WindForcingMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AdditivePush => "Additive Push (Natural)",
            Self::HardOverride => "Hard Override (Ignore Coriolis)",
        }
    }
}

/// Controls whether forced air & ocean streams couple via wind stress or remain decoupled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OceanForcingCoupling {
    /// Coupled: forced air winds push ocean gyres naturally; forced ocean currents blend with local wind stress.
    #[default]
    Coupled,
    /// Decoupled: forced air winds leave ocean gyres untouched; forced ocean currents ignore surface wind stress.
    Decoupled,
}

impl OceanForcingCoupling {
    pub fn label(self) -> &'static str {
        match self {
            Self::Coupled => "Coupled (Air ↔ Sea)",
            Self::Decoupled => "Decoupled (Independent)",
        }
    }
}

/// Paintable curved planetary wind river / fantasy jet stream / custom ocean current.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForcedJetStream {
    pub name: String,
    pub enabled: bool,
    /// Ordered unit-sphere waypoints defining the stream centerline (2+ points).
    pub waypoints: Vec<DVec3>,
    /// When true, connects the last waypoint seamlessly back to the first.
    pub closed_loop: bool,
    /// Corridor half-width in km (smooth Gaussian cross-section).
    pub width_km: f64,
    /// Target speed along the path in m/s (air: `5..90 m/s`, ocean: `0.2..2.2 m/s`).
    pub speed_ms: f32,
    pub layer: WindForcingLayer,
    pub mode: WindForcingMode,
    pub ocean_coupling: OceanForcingCoupling,
}

/// Standalone eternal hurricane / Great Red Spot / anticyclone / ocean maelstrom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForcedSwirlVortex {
    pub name: String,
    pub enabled: bool,
    pub center_unit: DVec3,
    pub radius_km: f64,
    /// Fraction of `radius_km` where peak eyewall speed occurs (`0.15..0.75`; calm eye inside).
    pub eyewall_ratio: f32,
    /// Peak tangential speed in m/s (`-85..+85` air, `-2.2..+2.2` ocean; `-` = CW, `+` = CCW).
    pub peak_speed_ms: f32,
    /// Inflow (`+`) / outflow (`-`) spiral angle in degrees (`-45..+45`; `0` = pure vortex).
    pub spiral_angle_deg: f32,
    /// Optional core vertical draft (`-2.0..+2.0`: `+` storm updraft eyewall, `-` clear-sky dome).
    pub vertical_core: f32,
    pub layer: WindForcingLayer,
    pub mode: WindForcingMode,
    pub ocean_coupling: OceanForcingCoupling,
}

/// User-configured weather/climate settings container (expanded with full solvers in Milestones 4–5).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClimateForcingConfig {
    pub vertical_zones: Vec<ForcedVerticalAirZone>,
    pub temp_sources: Vec<ForcedTemperatureSource>,
    #[serde(default)]
    pub jet_streams: Vec<ForcedJetStream>,
    #[serde(default)]
    pub swirl_vortices: Vec<ForcedSwirlVortex>,
    pub custom_biomes: Vec<CustomBiomeDef>,
    pub backward_mode: BackwardBiomeMode,
}

impl ClimateForcingConfig {
    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("Failed to serialize climate config: {e}"))
    }

    pub fn from_json_string(s: &str) -> Result<Self, String> {
        serde_json::from_str(s).map_err(|e| format!("Failed to deserialize climate config: {e}"))
    }
}
