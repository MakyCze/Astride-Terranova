//! `terranova-core` — Shared planetary spherical geometry, physical parameters,
//! orbital light/occluder system, liquid chemistry, terrain fields, and `.terranova` project I/O.

pub mod chemistry;
pub mod insolation;
pub mod mesh;
pub mod orbit;
pub mod planet;
pub mod project;
pub mod system;
pub mod terrain;

pub use chemistry::{LiquidCycle, LiquidKind, LiquidProperties};
pub use insolation::{
    AnnualSolarProfile, DaySolarSummary, InstantSolarSample, SolarCondition, WeatherStation,
    compute_annual_solar_profile, compute_day_solar_summary, evaluate_instant_solar, season_label,
};
pub use mesh::{GeodesicMesh, lat_lon_from_unit, unit_from_lat_lon, uv_from_unit, unit_from_uv};
pub use orbit::{
    CompanionOccluder, DistanceUnit, LightSource, Occluder, OrbitalSystem, PlanetaryRing,
    RingBandProfile, RingPreset, RingReferenceFrame, StarIllumination,
};
pub use planet::{PlanetComposition, PlanetParams, PlanetPreset, PlanetWeatherMode, SimulationMode};
pub use project::{SavedSecondaryWorld, TerranovaProject};
pub use system::{CoOrbitalKind, StarSystem, StarSystemPreset, SystemBody, SystemBodyKind};
pub use terrain::{LandmassClass, LandmassInfo, PlanetTerrain, ShorelineModifier, TerrainRegionKind};
