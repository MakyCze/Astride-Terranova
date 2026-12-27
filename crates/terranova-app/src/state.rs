//! Application state, Start/Wizard/Workbench screen flow, async background world/mesh
//! builder (for smooth L5–L10 support), adaptive undo history, and viewport configuration.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};

/// Globally unique, strictly monotonic texture revision counter shared across all worlds,
/// 3D globe GPU caches, and Creator Map Editor canvases so loading a new project or resetting
/// a canvas can never collide (`1 == 1`) with an old GPU texture cache.
pub fn next_global_tex_rev() -> u64 {
    static NEXT_REV: AtomicU64 = AtomicU64::new(1);
    NEXT_REV.fetch_add(1, Ordering::Relaxed)
}

use crate::pixel_canvas::PixelMapCanvas;

use glam::DVec3;
use terranova_climate::{
    AnnualClimate, BiomeMap, BiomePalette, ClimateForcingConfig, ClimateProgressTracker,
    ClimateResolutionStrategy, ClimateSimConfig, CryosphereConfig, CryosphereState, FoodConfig,
    FoodState, ForcedJetStream, GeologyConfig, GeologyState, GeologyTectonicHints, HydrologyConfig,
    HydrologyState, InverseClimateReport, OceanForcingCoupling, ResourceKind, ResourceViewMode,
    StationClimograph, TempSourceLayer, VerticalForcingDir, WindForcingLayer, WindForcingMode,
    carve_river_valleys, classify_biomes_with_smoothing, simplify_spherical_polyline,
    simulate_climate_with_progress, solve_backward_biome_climate, solve_cryosphere, solve_food,
    solve_geology, solve_hydrology_with_geology,
};
use terranova_core::{
    AnnualSolarProfile, GeodesicMesh, LandmassInfo, OrbitalSystem, PlanetParams, PlanetPreset,
    PlanetTerrain, PlanetaryRing, RingBandProfile, RingPreset, SavedSecondaryWorld, SimulationMode,
    StarSystem, StarSystemPreset, TerranovaProject, WeatherStation, compute_annual_solar_profile,
    mesh::EquirectLut, unit_from_lat_lon,
};
use terranova_format::{
    AwxExportOptions, AwxStormSnapshot, AwxWeatherRuntime, EARTH_HEIGHTMAP_BYTES, ExportResolution,
    GifExportOptions, HeightmapExportOptions, ImageInspectInfo, ImportPreviewSource,
    MapExportStyle, MapImportOptions, PreviewRenderMode, StormSimCache, SunsetGifConfig,
    VectorExportOptions,
    WeatherGifConfig, earth_heightmap_import_options, import_earth_preset_terrain,
    import_map_to_terrain, inspect_image_bytes,
};
use terranova_tectonics::{
    BrushKind, BrushSettings, ClimateErosionConfig, CoastlineOptions, ErosionConfig,
    PlateGenConfig, ReliefSynthConfig, ScratchGenConfig, TectonicState,
    apply_climate_coupled_erosion, apply_coastline_processing, apply_geological_erosion,
    apply_lithology_relief_feedback, generate_from_scratch, infer_tectonics_from_relief_masks,
    segment_landmasses, synthesize_nontectonic_terrain_from_masks,
};

pub const PREVIEW_TEX_W: usize = 1024;
pub const PREVIEW_TEX_H: usize = 512;
pub const CLOUD_TEX_W: usize = 512;
pub const CLOUD_TEX_H: usize = 256;
pub const IMPORT_PREVIEW_W: usize = 480;
pub const IMPORT_PREVIEW_H: usize = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppScreen {
    /// Clean welcome screen — no terrain or heavy mesh allocated on launch.
    Start,
    /// Full planetary + map setup screen before clicking "Create World".
    CreateProject,
    /// Full-screen live 2D Map / Two-Tone / Heightmap / Coast-Mask / Relief-Mask Editor inside Creator.
    CreatorMapEditor,
    /// Full-screen Interactive Star System & Co-Orbital Studio inside Creator.
    StellarCreator,
    /// Main 2D/3D studio workbench.
    Workbench,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreationSource {
    GenerateFromScratch,
    OfficialEarth,
    AstrideSystem,
    CreateTwoTone,
    CreateHeightmap,
    ImportMap,
}

impl CreationSource {
    pub const ALL: [Self; 6] = [
        Self::GenerateFromScratch,
        Self::OfficialEarth,
        Self::AstrideSystem,
        Self::CreateTwoTone,
        Self::CreateHeightmap,
        Self::ImportMap,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::GenerateFromScratch => "Generate From Scratch",
            Self::OfficialEarth => "🌍 Official Earth (Real Terrain)",
            Self::AstrideSystem => "🪐 Astride System (Decillon / Leiner)",
            Self::CreateTwoTone => "Create / Edit Two-Tone",
            Self::CreateHeightmap => "Create / Edit Heightmap",
            Self::ImportMap => "Import Existing Map",
        }
    }
}

/// Resolution choice when creating a Two-Tone or Heightmap canvas from scratch in the Creator.
/// Lets the user choose either a Geodesic Mesh Level (L5–L8 live, L5–L10 bake) OR a 2D Pixel Grid preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreatorCanvasResolution {
    GeodesicLevel(u8),
    PixelGrid(u32, u32),
}

impl Default for CreatorCanvasResolution {
    fn default() -> Self {
        Self::GeodesicLevel(6)
    }
}

impl CreatorCanvasResolution {
    pub const GEODESIC_OPTIONS: [u8; 6] = [5, 6, 7, 8, 9, 10];
    pub const PIXEL_PRESETS: [(u32, u32); 6] = [
        (512, 256),
        (1024, 512),
        (2048, 1024),
        (4096, 2048),
        (8192, 4096),
        (16384, 8192),
    ];

    pub fn label(self) -> String {
        match self {
            Self::GeodesicLevel(lvl) => format!(
                "Geodesic L{lvl} ({} cells)",
                format_cell_count(GeodesicMesh::expected_cell_count(lvl))
            ),
            Self::PixelGrid(w, h) => {
                let ram_mb = (w as f64 * h as f64 * 6.0) / (1024.0 * 1024.0);
                format!(
                    "2D Pixel Map {w}×{h} (~L{}, {:.0} MB)",
                    self.suggested_world_level(),
                    ram_mb
                )
            }
        }
    }

    /// Geodesic level used while live-painting in Geodesic Mesh mode (capped at L7 for silky brush FPS; final bake uses target level).
    pub fn live_edit_level(self) -> u8 {
        match self {
            Self::GeodesicLevel(l) => l.clamp(5, 7),
            Self::PixelGrid(w, _) => match w {
                0..=512 => 5,
                513..=1024 => 6,
                _ => 7,
            },
        }
    }

    /// Suggested world mesh level (`L5..=L10`) matching this canvas resolution.
    pub fn suggested_world_level(self) -> u8 {
        match self {
            Self::GeodesicLevel(l) => l.clamp(5, 10),
            Self::PixelGrid(w, _) => match w {
                0..=512 => 5,
                513..=1024 => 6,
                1025..=2048 => 7,
                2049..=4096 => 8,
                4097..=8192 => 9,
                _ => 10,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreatorTectonicMode {
    None,
    /// Generates plates and runs a tectonic genesis spin-up (Ma) from scratch.
    SimulateFromScratch,
    /// Pre-slices / pre-fits plates onto the generated or imported terrain / heightmap.
    PreFitToTerrain,
    /// Infers tectonic plates & convergent/divergent Euler poles backwards from painted relief masks.
    BackwardFromReliefMasks,
}

impl CreatorTectonicMode {
    pub const ALL: [Self; 4] = [
        Self::None,
        Self::SimulateFromScratch,
        Self::PreFitToTerrain,
        Self::BackwardFromReliefMasks,
    ];

    pub fn label(self, is_import: bool) -> &'static str {
        match self {
            Self::None => "None (Configure Later in Workbench)",
            Self::SimulateFromScratch => "Simulate From Scratch (Tectonic Genesis)",
            Self::PreFitToTerrain if is_import => "Pre-Slice Imported Map into Tectonic Plates",
            Self::PreFitToTerrain => "Pre-Fit Tectonic Plates to Terrain",
            Self::BackwardFromReliefMasks => "Infer Backward Tectonics from Relief Masks",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreatorTectonicResolution {
    /// Runs tectonic pre-generation / pre-slicing at fast L6 and cleanly upsamples to L7–L10.
    FastProxyThenUpsample,
    /// Runs tectonic pre-generation / pre-slicing natively at the exact chosen mesh level.
    NativeTargetLevel,
}

impl CreatorTectonicResolution {
    pub fn label(self) -> &'static str {
        match self {
            Self::FastProxyThenUpsample => "Fast L6 Proxy → Upsample (Fastest for L7–L10)",
            Self::NativeTargetLevel => "Native Target Mesh Level (Exact L5–L10)",
        }
    }
}

/// Configuration staged in the "Create New Project" screen before clicking "Create World".
#[derive(Clone)]
pub struct NewProjectDraft {
    pub use_star_system: bool,
    pub star_system: StarSystem,
    pub planet: PlanetParams,
    pub orbit: OrbitalSystem,
    pub source: CreationSource,
    pub mesh_level: u8,
    pub creator_res: CreatorCanvasResolution,
    pub scratch_cfg: ScratchGenConfig,
    pub relief_synth_cfg: ReliefSynthConfig,
    pub synthesize_nontectonic_on_create: bool,
    pub import_path: Option<PathBuf>,
    pub import_info: Option<ImageInspectInfo>,
    pub grayscale_confirmed: bool,
    pub import_opts: MapImportOptions,
    pub import_preview_src: Option<Arc<ImportPreviewSource>>,
    pub import_preview_path_loaded: Option<PathBuf>,
    pub import_preview_mode: PreviewRenderMode,
    pub import_preview_rgba: Vec<u8>,
    pub import_preview_land_pct: f32,
    pub import_preview_dirty: bool,
    pub import_preview_rev: u64,
    pub apply_coastline_pass_on_create: bool,
    pub coastline_opts: CoastlineOptions,
    pub tectonic_mode: CreatorTectonicMode,
    pub tectonic_res: CreatorTectonicResolution,
    pub plate_gen_cfg: PlateGenConfig,
    pub tectonic_spinup_ma: f32,
    pub prefit_relief_ma: f32,
    pub prefit_coastline_lock: f32,
    pub ring_preset: RingPreset,
    pub ring_seed: u64,
}

impl Default for NewProjectDraft {
    fn default() -> Self {
        let mut orbit = OrbitalSystem::default();
        if let Some(ring) = orbit.primary_ring_mut() {
            ring.enabled = false;
        }
        Self {
            use_star_system: false,
            star_system: StarSystem::default(),
            planet: PlanetParams::default(),
            orbit,
            source: CreationSource::GenerateFromScratch,
            mesh_level: 6,
            creator_res: CreatorCanvasResolution::GeodesicLevel(6),
            scratch_cfg: ScratchGenConfig::default(),
            relief_synth_cfg: ReliefSynthConfig::default(),
            synthesize_nontectonic_on_create: true,
            import_path: None,
            import_info: None,
            grayscale_confirmed: true,
            import_opts: MapImportOptions::default(),
            import_preview_src: None,
            import_preview_path_loaded: None,
            import_preview_mode: PreviewRenderMode::Hypsometric,
            import_preview_rgba: Vec::new(),
            import_preview_land_pct: 0.0,
            import_preview_dirty: false,
            import_preview_rev: 0,
            apply_coastline_pass_on_create: false,
            coastline_opts: CoastlineOptions::default(),
            tectonic_mode: CreatorTectonicMode::None,
            tectonic_res: CreatorTectonicResolution::FastProxyThenUpsample,
            plate_gen_cfg: PlateGenConfig::default(),
            tectonic_spinup_ma: 60.0,
            prefit_relief_ma: 0.0,
            prefit_coastline_lock: 1.0,
            ring_preset: RingPreset::CassiniMultiBand,
            ring_seed: 42,
        }
    }
}

impl NewProjectDraft {
    /// Pre-configured Official Earth preset using the bundled NASA/ETOPO real Earth heightmap,
    /// exact NASA Earth physical/orbital constants, Sun (1.000 L☉, 1,361 W/m², 5,772 K @ 1.000 AU),
    /// Moon (384,400 km, 27.32166 d sidereal period, 5.145° inclination, 1,737.4 km radius),
    /// and the full Solar System.
    pub fn official_earth() -> Self {
        let star_system = StarSystem::from_preset(StarSystemPreset::SolarSystem);
        let planet = PlanetParams::earth_official();
        let orbit = OrbitalSystem::earth_sun_moon();
        let import_opts = earth_heightmap_import_options();
        let import_info = inspect_image_bytes(EARTH_HEIGHTMAP_BYTES).ok();
        let preview_src = ImportPreviewSource::from_bytes(EARTH_HEIGHTMAP_BYTES)
            .ok()
            .map(Arc::new);
        let mut draft = Self {
            use_star_system: true,
            star_system,
            planet,
            orbit,
            source: CreationSource::OfficialEarth,
            mesh_level: 6,
            creator_res: CreatorCanvasResolution::GeodesicLevel(6),
            import_path: None,
            import_info,
            grayscale_confirmed: true,
            import_opts,
            import_preview_src: preview_src,
            import_preview_path_loaded: None,
            import_preview_mode: PreviewRenderMode::Hypsometric,
            import_preview_dirty: true,
            apply_coastline_pass_on_create: false,
            tectonic_mode: CreatorTectonicMode::None,
            ..Default::default()
        };
        draft.refresh_import_preview();
        draft
    }

    /// Pre-configured canonical **Astride System Preset** (all 10 bodies matched 1:1 to `astride_assistant`:
    /// Astride 8,000 K Star, Esaron, Xinan + Estris/Eros, Decillon + Resia 3-band rings & Leiner + Stella
    /// co-orbital binary system, Censer, and Solice), focused on Decillon and ready to generate, edit, or import!
    pub fn astride_system() -> Self {
        let star_system = StarSystem::from_preset(StarSystemPreset::AstrideBinary);
        let aid = star_system.active_body_id; // Decillon (id 4)
        let planet = star_system
            .body(aid)
            .map(|b| b.planet_params.clone())
            .unwrap_or_else(|| PlanetParams::from_preset(PlanetPreset::SuperWorldRinged));
        let orbit = star_system.build_orbital_system_for_body(aid);
        let mut import_opts = MapImportOptions::default();
        import_opts.kind = terranova_format::MapImportKind::Heightmap {
            min_elevation_m: planet.min_bathymetry_m as f32,
            max_elevation_m: planet.max_elevation_m as f32,
            invert: false,
            grayscale_mode: terranova_format::GrayscaleConversion::LuminanceRec709,
        };
        Self {
            use_star_system: true,
            star_system,
            planet,
            orbit,
            source: CreationSource::AstrideSystem,
            mesh_level: 6,
            creator_res: CreatorCanvasResolution::GeodesicLevel(6),
            import_opts,
            ring_preset: RingPreset::ThreeBandResia,
            ring_seed: 7,
            ..Default::default()
        }
    }

    pub fn sync_from_active_system_body(&mut self) {
        if !self.use_star_system {
            return;
        }
        let aid = self.star_system.active_body_id;
        if let Some(b) = self.star_system.body_mut(aid) {
            b.sync_planet_params_from_body();
            self.planet = b.planet_params.clone();
        }
        self.orbit = self.star_system.build_orbital_system_for_body(aid);
    }

    /// Ensures the cached downsampled import preview image is loaded and re-rendered when dirty.
    pub fn refresh_import_preview(&mut self) {
        if self.source == CreationSource::OfficialEarth {
            if self.import_preview_src.is_none() || self.import_preview_path_loaded.is_some() {
                self.import_preview_path_loaded = None;
                self.import_preview_src = ImportPreviewSource::from_bytes(EARTH_HEIGHTMAP_BYTES)
                    .ok()
                    .map(Arc::new);
                self.import_preview_dirty = true;
            }
        } else if self.import_path != self.import_preview_path_loaded {
            self.import_preview_path_loaded = self.import_path.clone();
            self.import_preview_src = self
                .import_path
                .as_ref()
                .and_then(|p| ImportPreviewSource::load(p).ok().map(Arc::new));
            self.import_preview_dirty = true;
        }
        if self.import_preview_dirty {
            if let Some(ref src) = self.import_preview_src {
                let (rgba, land_frac) = src.render_preview_rgba(
                    &self.planet,
                    &self.import_opts,
                    self.import_preview_mode,
                    IMPORT_PREVIEW_W,
                    IMPORT_PREVIEW_H,
                );
                self.import_preview_rgba = rgba;
                self.import_preview_land_pct = land_frac * 100.0;
                self.import_preview_rev = self.import_preview_rev.wrapping_add(1);
            } else {
                self.import_preview_rgba.clear();
                self.import_preview_land_pct = 0.0;
            }
            self.import_preview_dirty = false;
        }
    }
    pub fn apply_preset(&mut self, preset: PlanetPreset) {
        self.planet = PlanetParams::from_preset(preset);
        if let Some(ring) = self.orbit.primary_ring_mut() {
            match preset {
                PlanetPreset::SuperWorldRinged => {
                    ring.enabled = true;
                    ring.inner_altitude_km = 2_500.0;
                    ring.outer_altitude_km = 47_500.0;
                    ring.inclination_deg = 0.0;
                    ring.profile = RingBandProfile::generate(RingPreset::ThreeBandResia, 128, 7);
                    self.ring_preset = RingPreset::ThreeBandResia;
                }
                _ => {
                    ring.enabled = false;
                }
            }
        }
    }

    pub fn ensure_primary_ring(&mut self) -> &mut PlanetaryRing {
        if self.orbit.primary_ring().is_none() {
            self.orbit
                .occluders
                .push(terranova_core::Occluder::Ring(PlanetaryRing::default()));
        }
        self.orbit.primary_ring_mut().expect("ring ensured")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Map2D,
    Globe3D,
    /// Side-by-side: 2D Map on left, 3D Globe on right.
    SplitHorizontal,
    /// Stacked vertically: 2D Map on top, 3D Globe on bottom.
    SplitVertical,
}

impl ViewMode {
    pub fn has_2d(self) -> bool {
        !matches!(self, Self::Globe3D)
    }

    pub fn has_3d(self) -> bool {
        !matches!(self, Self::Map2D)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection2D {
    Equirectangular,
    Mollweide,
}

impl Projection2D {
    pub fn label(self) -> &'static str {
        match self {
            Self::Equirectangular => "Equirectangular (2:1)",
            Self::Mollweide => "Mollweide (Equal-Area)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapOverlay {
    Elevation,
    HeightmapGray,
    TwoToneMask,
    Landmasses,
    TectonicPlates,
    CrustalAge,
    BoundaryStress,
    SunsetTerminator,
    DaylightHours,
    DailyInsolation,
    RingShadowDaily,
    WeatherComposite,
    LiveWeatherAwx,
    CloudCover,
    AirTemperature,
    SeaTemperatureAndCurrents,
    Precipitation,
    SurfacePressureAndWinds,
    UpperJetStreams,
    VerticalAirMotion,
    SnowAndSeaIce,
    Biomes,
    RainfallBasins,
    RiversAndLakes,
    GlaciersAndSeaIce,
    BiomeAnomaly,
    SurfaceGeology,
    MineralResources,
    SoilFertility,
    FarmlandSuitability,
    StapleFoods,
    PrimaryLifestyles,
    PopulationCapacity,
    ShorelineModifiers,
    ReliefMasks,
    BathymetryHints,
}

impl MapOverlay {
    pub const ALL: [Self; 36] = [
        Self::Elevation,
        Self::HeightmapGray,
        Self::TwoToneMask,
        Self::ReliefMasks,
        Self::Landmasses,
        Self::TectonicPlates,
        Self::CrustalAge,
        Self::BoundaryStress,
        Self::SunsetTerminator,
        Self::DaylightHours,
        Self::DailyInsolation,
        Self::RingShadowDaily,
        Self::WeatherComposite,
        Self::LiveWeatherAwx,
        Self::CloudCover,
        Self::AirTemperature,
        Self::SeaTemperatureAndCurrents,
        Self::Precipitation,
        Self::SurfacePressureAndWinds,
        Self::UpperJetStreams,
        Self::VerticalAirMotion,
        Self::SnowAndSeaIce,
        Self::Biomes,
        Self::RainfallBasins,
        Self::RiversAndLakes,
        Self::GlaciersAndSeaIce,
        Self::BiomeAnomaly,
        Self::SurfaceGeology,
        Self::MineralResources,
        Self::SoilFertility,
        Self::FarmlandSuitability,
        Self::StapleFoods,
        Self::PrimaryLifestyles,
        Self::PopulationCapacity,
        Self::ShorelineModifiers,
        Self::BathymetryHints,
    ];

    pub fn is_weather_overlay(self) -> bool {
        matches!(
            self,
            Self::WeatherComposite
                | Self::LiveWeatherAwx
                | Self::CloudCover
                | Self::AirTemperature
                | Self::SeaTemperatureAndCurrents
                | Self::Precipitation
                | Self::SurfacePressureAndWinds
                | Self::UpperJetStreams
                | Self::VerticalAirMotion
                | Self::SnowAndSeaIce
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Elevation => "Height Map (Hypsometric)",
            Self::HeightmapGray => "Heightmap (Grayscale)",
            Self::TwoToneMask => "Two-Tone Landmask",
            Self::Landmasses => "Landmasses (IDs)",
            Self::TectonicPlates => "Tectonic Plates & Boundaries",
            Self::CrustalAge => "Crustal Age (Ma)",
            Self::BoundaryStress => "Boundary Stress / Orogeny",
            Self::SunsetTerminator => "Sunset / Sundown Terminator",
            Self::DaylightHours => "Daily Daylight Hours",
            Self::DailyInsolation => "Daily Insolation (W/m²)",
            Self::RingShadowDaily => "Ring Shadow Attenuation (%)",
            Self::WeatherComposite => "Weather Composite (Clouds+Rain)",
            Self::LiveWeatherAwx => "Live Weather (AWX Radar / Fronts)",
            Self::CloudCover => "Cloud Cover (3-Layer + Storms)",
            Self::AirTemperature => "Air Temperature (°C)",
            Self::SeaTemperatureAndCurrents => "Sea Temp & Ocean Currents",
            Self::Precipitation => "Precipitation (Rain / Snow)",
            Self::SurfacePressureAndWinds => "Surface Pressure & Winds",
            Self::UpperJetStreams => "Upper Jet Streams (250 hPa)",
            Self::VerticalAirMotion => "Vertical Air (Updraft/Downdraft)",
            Self::SnowAndSeaIce => "Snowpack & Sea Ice (Cryosphere)",
            Self::Biomes => "Biomes (18 Physical + Custom)",
            Self::RainfallBasins => "Rainfall Basins / Watersheds",
            Self::RiversAndLakes => "Rivers & Lakes (Fresh / Saline)",
            Self::GlaciersAndSeaIce => "Glaciers, Ice Sheets & Sea Ice (SIA)",
            Self::BiomeAnomaly => "Biome Naturalness / Anomaly Map",
            Self::SurfaceGeology => "Surface Geology (Bedrock Rocks)",
            Self::MineralResources => "Mineral & Fuel Deposits (Tech Ages)",
            Self::SoilFertility => "Soil Fertility & Pedogenesis",
            Self::FarmlandSuitability => "Farmland (Rain-Fed & Irrigated)",
            Self::StapleFoods => "Archetypal Staple Food Sources",
            Self::PrimaryLifestyles => "Primary Lifestyles (Farm/Herd/Gather)",
            Self::PopulationCapacity => "Pre-Industrial Carrying Capacity",
            Self::ShorelineModifiers => "Shoreline Modifiers",
            Self::ReliefMasks => "Height-Biome Relief Masks",
            Self::BathymetryHints => "Ocean Depth Hints",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitPlayMode {
    /// Sweeps day-of-year at fixed clock hour (smooth seasonal tilt & ring shadow migration).
    AnnualFixedClock,
    /// Sweeps 1 full local day on the chosen day-of-year (live sunrise/sunset terminator).
    DiurnalDay,
    /// Advances both day-of-year and local clock simultaneously.
    CombinedOrbit,
}

impl OrbitPlayMode {
    pub const ALL: [Self; 3] = [
        Self::AnnualFixedClock,
        Self::DiurnalDay,
        Self::CombinedOrbit,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AnnualFixedClock => "Annual Tilt (Fixed Clock)",
            Self::DiurnalDay => "1-Day Diurnal Sweep",
            Self::CombinedOrbit => "Combined Spin + Orbit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    PointInfo,
    PlanetAndRings,
    TerrainAndCoast,
    Tectonics,
    Geology,
    Insolation,
    Climate,
    HydrologyAndBiomes,
    Food,
    LiveWeather,
    WeatherStations,
    ImportExport,
}

impl InspectorTab {
    pub fn label(self) -> &'static str {
        match self {
            Self::PointInfo => "Point Info",
            Self::PlanetAndRings => "0. Planet & Rings",
            Self::TerrainAndCoast => "1. Terrain",
            Self::Tectonics => "2. Tectonics",
            Self::Geology => "3. Geology",
            Self::Insolation => "4. Insolation & Sun",
            Self::Climate => "5. Climate & Weather",
            Self::HydrologyAndBiomes => "6. Hydrology & Cryo",
            Self::Food => "7. Food",
            Self::LiveWeather => "8. Live Weather",
            Self::WeatherStations => "9. Weather Stations",
            Self::ImportExport => "10. Import / Export",
        }
    }
}

/// Single prerequisite row displayed in the pipeline order dialog.
#[derive(Debug, Clone)]
pub struct PipelinePrereqItem {
    pub label: String,
    pub met: bool,
    pub optional: bool,
    pub target_tab: InspectorTab,
    pub detail: String,
}

/// Modal dialog shown when the user attempts to run a simulation step before its prerequisites.
#[derive(Debug, Clone)]
pub struct PipelinePrereqDialog {
    pub action_title: String,
    pub items: Vec<PipelinePrereqItem>,
}

/// Ordered physical world-simulation stages tracked by the Top Bar LED strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineStage {
    Geology = 0,
    Climate = 1,
    Hydrology = 2,
    Cryosphere = 3,
    Biomes = 4,
    Food = 5,
}

impl PipelineStage {
    pub const ALL: [Self; 6] = [
        Self::Geology,
        Self::Climate,
        Self::Hydrology,
        Self::Cryosphere,
        Self::Biomes,
        Self::Food,
    ];

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Geology => "Geo",
            Self::Climate => "Clim",
            Self::Hydrology => "Hydr",
            Self::Cryosphere => "Cryo",
            Self::Biomes => "Bio",
            Self::Food => "Food",
        }
    }

    pub fn full_label(self) -> &'static str {
        match self {
            Self::Geology => "Surface Geology",
            Self::Climate => "Climate & Weather",
            Self::Hydrology => "Hydrology (Rivers & Lakes)",
            Self::Cryosphere => "Cryosphere (Glaciers & Ice)",
            Self::Biomes => "Biomes",
            Self::Food => "Food & Habitability",
        }
    }

    pub fn inspector_tab(self) -> InspectorTab {
        match self {
            Self::Geology => InspectorTab::Geology,
            Self::Climate => InspectorTab::Climate,
            Self::Hydrology | Self::Cryosphere | Self::Biomes => InspectorTab::HydrologyAndBiomes,
            Self::Food => InspectorTab::Food,
        }
    }
}

/// Simulation freshness status for a single pipeline stage LED.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageRunState {
    /// Never simulated yet (Red LED).
    NotRun,
    /// Previously simulated, but an upstream stage changed since (Red LED + Stale Data warning).
    Stale,
    /// Simulated and up to date with all upstream inputs (Green LED, or Orange LED if last simulated).
    UpToDate,
}

/// Shared progress & active-stage tracker for any background calculation job.
#[derive(Debug)]
pub struct JobProgress {
    /// Progress in `0..=1000` (`0.0%` to `100.0%`).
    pub permille: std::sync::atomic::AtomicU32,
    /// Currently executing pipeline stage (lights up its top-bar LED in Purple).
    pub active_stage: std::sync::Mutex<Option<PipelineStage>>,
    /// Human-readable sub-step description.
    pub detail: std::sync::Mutex<String>,
}

impl JobProgress {
    pub fn new(stage: Option<PipelineStage>, detail: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            permille: std::sync::atomic::AtomicU32::new(0),
            active_stage: std::sync::Mutex::new(stage),
            detail: std::sync::Mutex::new(detail.into()),
        })
    }

    pub fn set(&self, frac: f32, stage: Option<PipelineStage>, detail: impl Into<String>) {
        let pm = (frac.clamp(0.0, 1.0) * 1000.0).round() as u32;
        self.permille
            .store(pm, std::sync::atomic::Ordering::Relaxed);
        if let Ok(mut st) = self.active_stage.lock() {
            *st = stage;
        }
        if let Ok(mut dt) = self.detail.lock() {
            *dt = detail.into();
        }
    }

    pub fn fraction(&self) -> f32 {
        self.permille.load(std::sync::atomic::Ordering::Relaxed) as f32 * 0.001
    }

    pub fn active_stage(&self) -> Option<PipelineStage> {
        self.active_stage.lock().ok().and_then(|g| *g)
    }

    pub fn detail(&self) -> String {
        self.detail
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

/// Unified progress snapshot rendered by both the minimizable modal and the top-bar mini bar.
#[derive(Debug, Clone)]
pub struct ActiveProgressSnapshot {
    pub title: String,
    pub detail: String,
    /// `Some(0.0..=1.0)` for determinate progress; `None` for indeterminate pulse bar.
    pub fraction: Option<f32>,
    pub active_stage: Option<PipelineStage>,
    pub can_cancel: bool,
    pub cancelling: bool,
    pub elapsed_secs: f32,
}

pub struct ClimateBuildOutput {
    pub climate: AnnualClimate,
    pub equirect_lut: EquirectLut,
    pub geology: Option<GeologyState>,
    pub hydrology: Option<HydrologyState>,
    pub cryosphere: Option<CryosphereState>,
    pub biome_map: Option<BiomeMap>,
    pub food: Option<FoodState>,
    pub inverse_report: Option<InverseClimateReport>,
    pub status: String,
    pub cancelled: bool,
    pub ran_geology_first: bool,
}

pub struct PendingClimateJob {
    pub label: String,
    pub rx: Receiver<ClimateBuildOutput>,
    pub progress: Arc<ClimateProgressTracker>,
    pub stage_progress: Arc<JobProgress>,
    pub started_at: std::time::Instant,
    pub world_epoch: u64,
    pub expected_cells: usize,
}

/// Completed output of any non-climate heavy background calculation (`PendingComputeJob`).
pub enum ComputeJobResult {
    /// Terrain replaced or modified (Regenerate, Relief Synthesis, Coastline Ops, Lithology Relief, River Carving, Climate Erosion).
    TerrainUpdate {
        terrain: PlanetTerrain,
        push_undo: bool,
        clear_tectonics: bool,
        clear_m5: bool,
        invalidate_from: Option<PipelineStage>,
        overlay: Option<MapOverlay>,
        status: String,
    },
    /// Landmass segmentation finished.
    Landmasses {
        landmass_ids: Vec<u32>,
        landmasses: Vec<LandmassInfo>,
        status: String,
    },
    /// Tectonic partition, backward inference, drift step, or geological erosion finished.
    TectonicsUpdate {
        terrain: Option<PlanetTerrain>,
        tectonics: TectonicState,
        push_undo: bool,
        invalidate_geology: bool,
        overlay: Option<MapOverlay>,
        status: String,
    },
    /// Surface Geology solver finished.
    Geology {
        geology: GeologyState,
        overlay: Option<MapOverlay>,
        status: String,
    },
    /// Hydrology solver finished (+ optional refreshed Geology placers).
    Hydrology {
        hydrology: HydrologyState,
        refreshed_geology: Option<GeologyState>,
        status: String,
    },
    /// Cryosphere solver finished.
    Cryosphere {
        cryosphere: CryosphereState,
        status: String,
    },
    /// Biome classification finished.
    Biomes {
        biome_map: BiomeMap,
        status: String,
    },
    /// Food & Habitability solver finished.
    Food {
        food: FoodState,
        status: String,
    },
    /// Cascade from Hydrology → Cryosphere → Biomes → Placer Refresh → Food finished.
    HydrologyToFoodCascade {
        hydrology: HydrologyState,
        cryosphere: CryosphereState,
        biome_map: BiomeMap,
        refreshed_geology: Option<GeologyState>,
        food: FoodState,
        status: String,
    },
}

/// Non-blocking background compute job for Terrain, Tectonics, Geology, Hydrology, Cryosphere, Biomes & Food.
pub struct PendingComputeJob {
    pub label: String,
    pub progress: Arc<JobProgress>,
    pub started_at: std::time::Instant,
    pub world_epoch: u64,
    pub expected_cells: usize,
    pub rx: Receiver<Result<ComputeJobResult, String>>,
}

/// Result returned asynchronously when building a new world or switching mesh level (L5–L10).
pub struct WorldBuildOutput {
    pub mesh: GeodesicMesh,
    pub equirect_lut: EquirectLut,
    pub terrain: PlanetTerrain,
    pub planet: PlanetParams,
    pub orbit: OrbitalSystem,
    pub star_system: Option<StarSystem>,
    pub secondary_worlds: Vec<SavedSecondaryWorld>,
    pub loaded_climate: Option<(AnnualClimate, EquirectLut)>,
    pub loaded_climate_cfg: Option<ClimateForcingConfig>,
    pub loaded_stations: Option<Vec<WeatherStation>>,
    pub simulation_mode: SimulationMode,
    pub scratch_cfg: ScratchGenConfig,
    pub coastline_opts: CoastlineOptions,
    pub plate_gen_cfg: PlateGenConfig,
    pub tectonics: Option<TectonicState>,
    pub loaded_project_path: Option<PathBuf>,
    pub loaded_pipeline_stages: Option<[u8; 6]>,
    pub loaded_last_stage: Option<u8>,
    pub status: String,
}

pub struct PendingJob {
    pub label: String,
    pub rx: Receiver<Result<WorldBuildOutput, String>>,
}

/// Completed result of a background import, export, or save task (`PendingIoJob`).
pub enum IoJobResult {
    /// Save or export finished with a status message.
    Message {
        msg: String,
        clear_world_unsaved: bool,
    },
    /// Workbench `.terranova` project saved cleanly (remembers path for direct future `Save` / `Ctrl+S`).
    SavedProject {
        path: PathBuf,
        msg: String,
    },
    /// Workbench map import (`import_map_to_terrain`) finished.
    ImportedTerrain {
        terrain: PlanetTerrain,
        status: String,
    },
    /// Weather checkpoint/stream file load finished.
    LoadedWeather {
        climate: AnnualClimate,
        lut: EquirectLut,
        status: String,
    },
    /// Creator 2D Pixel Editor `.tnpx` draft loaded.
    LoadedPixelDraft {
        canvas: PixelMapCanvas,
        status: String,
    },
    /// Creator Geodesic Editor `.terranova` draft loaded.
    LoadedCreatorTerrain {
        terrain: PlanetTerrain,
        status: String,
    },
    /// Creator draft saved cleanly (clears unsaved flag on the active Creator editor).
    SavedCreatorDraft {
        is_pixel: bool,
        status: String,
    },
}

/// Non-blocking background I/O task (saves, exports, imports) with elapsed timer for the loading bar.
pub struct PendingIoJob {
    pub label: String,
    pub started_at: std::time::Instant,
    pub rx: Receiver<Result<IoJobResult, String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveWeatherView {
    /// Complete full planetary year dataset (drives Hydrology, Glaciers, Biomes & Annual Climographs).
    FullYear,
    /// In-progress partial-span weather window (isolated from full-year climate until 1 year is completed).
    PartialWindow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiveAwxMapMode {
    /// Live synthesized clouds + weather radar (green/yellow/red rain & thunderstorm cores, cyan snow/blizzards).
    #[default]
    CompositeRadar,
    /// Live surface air temperature showing the east-to-west diurnal sun wave + synoptic warm/cold fronts.
    LiveTempDiurnal,
    /// Live precipitation radar (mm/hr rain, thunderstorm hot cells & snow/blizzard bands).
    LivePrecipStorms,
    /// Live synoptic surface wind & gust heatmap (gale/storm cores).
    LiveWindGusts,
}

impl LiveAwxMapMode {
    pub const ALL: [Self; 4] = [
        Self::CompositeRadar,
        Self::LiveTempDiurnal,
        Self::LivePrecipStorms,
        Self::LiveWindGusts,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CompositeRadar => "Radar Composite",
            Self::LiveTempDiurnal => "Live Temp (Diurnal)",
            Self::LivePrecipStorms => "Rain / Snow Radar",
            Self::LiveWindGusts => "Wind & Gusts",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JetDrawMode {
    /// Click individual waypoints on the map; click Finish / right-click / Enter to commit.
    ClickWaypoints,
    /// Click-and-drag a curved ribbon across the map; auto-simplifies into waypoints on release.
    #[default]
    FreehandRibbon,
}

/// Active loaded world data (present only once the user creates or opens a project).
pub struct WorldState {
    pub simulation_mode: SimulationMode,
    pub mesh: GeodesicMesh,
    pub equirect_lut: EquirectLut,

    pub planet: PlanetParams,
    pub orbit: OrbitalSystem,
    pub star_system: Option<StarSystem>,
    pub secondary_worlds: HashMap<u32, SavedSecondaryWorld>,
    pub terrain: PlanetTerrain,
    pub relief_synth_cfg: ReliefSynthConfig,
    pub climate_cfg: ClimateForcingConfig,
    pub climate_sim_cfg: ClimateSimConfig,
    /// Currently displayed & scrubbed weather dataset on the 2D/3D viewport (`FullYear` or `PartialWindow`).
    pub climate: Option<AnnualClimate>,
    pub climate_lut: Option<EquirectLut>,
    /// Canonical full-year weather dataset (the ONLY climate source used by Hydrology, Glaciers, Biomes & Climographs).
    pub annual_climate: Option<AnnualClimate>,
    pub annual_climate_lut: Option<EquirectLut>,
    /// Isolated partial-span weather simulation (`< 1` full planetary year) or Year 2+ overflow.
    pub partial_climate: Option<AnnualClimate>,
    pub partial_climate_lut: Option<EquirectLut>,
    pub active_weather_view: ActiveWeatherView,
    // Milestone 5: Hydrology, Lakes, Rainfall Basins, SIA Cryosphere, Biomes & Backward Solver
    pub hydrology: Option<HydrologyState>,
    pub hydrology_cfg: HydrologyConfig,
    pub cryosphere: Option<CryosphereState>,
    pub cryosphere_cfg: CryosphereConfig,
    pub climate_erosion_cfg: ClimateErosionConfig,
    pub biome_map: Option<BiomeMap>,
    pub biome_palette: BiomePalette,
    /// Number of elevation-aware majority-filter smoothing passes applied during biome classification (`0..=3`).
    pub biome_smooth_passes: u8,
    pub inverse_report: Option<InverseClimateReport>,
    // Milestone 7: Surface Geology (Bedrock/Lithology/Deposits) & Food / Habitability
    pub geology_cfg: GeologyConfig,
    pub geology: Option<GeologyState>,
    pub resource_view_mode: ResourceViewMode,
    pub food_cfg: FoodConfig,
    pub food: Option<FoodState>,
    pub show_rivers_and_lakes: bool,
    pub show_hydro_labels: bool,
    pub show_painted_biome_targets: bool,
    pub show_wind_streamlines: bool,
    pub show_upper_jets: bool,
    pub show_ocean_currents: bool,
    pub show_forcing_markers: bool,
    pub show_animated_clouds: bool,
    pub show_snow_and_ice: bool,
    pub streamline_phase: f32,
    pub cloud_drift_phase: f32,
    pub weather_playing: bool,
    pub weather_speed_yr_per_min: f64,
    pub weather_gif_cfg: WeatherGifConfig,
    pub place_vertical_dir: VerticalForcingDir,
    pub place_temp_layer: TempSourceLayer,
    pub place_wind_layer: WindForcingLayer,
    pub place_wind_mode: WindForcingMode,
    pub place_ocean_coupling: OceanForcingCoupling,
    pub jet_draw_mode: JetDrawMode,
    pub jet_draft_points: Vec<DVec3>,
    pub jet_draft_closed: bool,
    pub inspected_unit: Option<DVec3>,
    pub cached_climograph: Option<(u32, StationClimograph)>,
    pub climograph_dirty: bool,
    /// Compact `512x256` RGBA8 cloud/rain/wind-drift texture uploaded to the 3D globe shader.
    pub shared_weather_cloud_rgba: Arc<Vec<u8>>,
    pub weather_cloud_rev: u64,

    // Editing, generation & tectonic simulation state
    pub scratch_cfg: ScratchGenConfig,
    pub brush: BrushSettings,
    pub coastline_opts: CoastlineOptions,
    pub plate_gen_cfg: PlateGenConfig,
    pub tectonics: Option<TectonicState>,
    pub selected_plate_id: Option<u16>,
    pub show_plate_vectors: bool,
    pub tectonic_playing: bool,
    pub tectonic_speed_ma_per_s: f32,
    pub tectonic_step_accum_s: f64,
    pub standalone_erosion_cfg: ErosionConfig,
    pub gif_opts: GifExportOptions,
    pub sunset_gif_cfg: SunsetGifConfig,
    pub stations: Vec<WeatherStation>,
    pub selected_station_id: Option<u32>,
    pub show_stations: bool,
    pub cached_station_profile: Option<(u32, AnnualSolarProfile)>,
    pub solar_profile_dirty: bool,
    pub import_opts: MapImportOptions,
    pub export_opts: HeightmapExportOptions,
    pub aux_export_res: ExportResolution,
    pub export_map_style: MapExportStyle,
    pub export_single_resource: ResourceKind,
    pub pack_include_colored: bool,
    pub pack_include_masks: bool,
    pub normal_exaggeration: f32,
    pub awx_export_opts: AwxExportOptions,
    pub vector_export_opts: VectorExportOptions,
    pub live_weather_seed: u64,
    /// Optional `.awx` / `.awxm` archive loaded into the Live Weather Sandbox for inspection & map playback.
    pub live_awx_runtime: Option<Arc<AwxWeatherRuntime>>,
    pub live_awx_path: Option<PathBuf>,
    pub live_awx_playing: bool,
    pub live_awx_speed_hrs_per_sec: f64,
    pub live_awx_sim_day: f64,
    pub live_awx_mode: LiveAwxMapMode,
    /// Cached 60 FPS Lagrangian synoptic storm & Fujiwhara merger simulator state + latest snapshot.
    pub live_storm_cache: StormSimCache,
    pub live_storm_snapshot: AwxStormSnapshot,
    pub show_live_storm_markers: bool,

    pub selected_landmass_id: Option<u32>,
    pub active_tab: InspectorTab,
    pub prereq_dialog: Option<PipelinePrereqDialog>,

    // Viewports & visual toggles (2D only by default; 3D toggleable + side-by-side/stacked!)
    pub view_mode: ViewMode,
    /// Fraction of viewport allocated to the 2D map when split (`0.15..=0.85`).
    pub split_ratio: f32,
    pub projection_2d: Projection2D,
    pub overlay: MapOverlay,
    pub show_legend: bool,
    pub show_hillshade: bool,
    pub show_contours: bool,
    pub show_graticule: bool,
    pub show_day_night: bool,
    pub show_ring_shadow: bool,

    // Orbital time preview controls
    pub orbit_playing: bool,
    pub orbit_play_mode: OrbitPlayMode,
    pub preview_year_frac: f64,
    pub preview_day_frac: f64,
    pub orbit_speed_days_per_sec: f64,

    // 2D camera state
    pub map2d_pan: [f32; 2],
    pub map2d_zoom: f32,

    // 3D globe camera state
    pub globe_yaw: f32,
    pub globe_pitch: f32,
    pub globe_distance: f32,

    // Live hover telemetry (cleared before each viewport pass to prevent stale jumps)
    pub hover_unit: Option<DVec3>,
    pub hover_cell: Option<usize>,

    // Rasterized texture buffers
    pub equirect_rgba: Vec<u8>,
    pub shared_equirect_rgba: Arc<Vec<u8>>,
    pub mollweide_rgba: Vec<u8>,
    pub texture_dirty: bool,
    pub texture_revision: u64,
    pub ring_dirty: bool,

    // Zoom-adaptive crisp detail tile for L7–L10 when zoomed in on 2D Equirectangular
    pub detail_tile_rgba: Vec<u8>,
    pub detail_tile_uv: [f64; 4], // [u0, v0, u1, v1]
    pub detail_tile_rev: u64,
    pub detail_tile_active: bool,

    // Import & ring UI state
    pub import_path: Option<PathBuf>,
    pub import_info: Option<ImageInspectInfo>,
    pub grayscale_confirmed: bool,
    pub ring_preset: RingPreset,
    pub ring_seed: u64,

    // Undo / redo history (depth adapts automatically for L8–L10 RAM safety)
    undo_stack: Vec<PlanetTerrain>,
    redo_stack: Vec<PlanetTerrain>,
    pub stroke_in_progress: bool,
    /// Tracks whether this world (or Creator geodesic draft) has unsaved edits since last Save.
    pub has_unsaved_changes: bool,
    /// Last opened or saved `.terranova` file path so `Save` / `Ctrl+S` saves directly without prompting.
    pub current_project_path: Option<PathBuf>,
    /// Pipeline pass tracker LED states (`Geo, Clim, Hydr, Cryo, Bio, Food`).
    pub pipeline_stages: [StageRunState; 6],
    /// Most recently completed pipeline stage (highlighted Orange in the LED strip).
    pub last_simulated_stage: Option<PipelineStage>,
    /// Per-overlay muted legend category keys (clicked swatches turn gray on both legend & map).
    pub muted_legend_keys: HashMap<MapOverlay, HashSet<u32>>,
}

impl WorldState {
    pub fn from_build(out: WorldBuildOutput) -> Self {
        let is_earth = out.planet.name == "Earth";
        let mesh_level = out.mesh.level;
        let brush = BrushSettings {
            radius_km: (out.planet.diameter_km * 0.045).clamp(25.0, 4_000.0),
            ..Default::default()
        };
        let empty_rgba = vec![0u8; PREVIEW_TEX_W * PREVIEW_TEX_H * 4];
        let stations_init = if let Some(saved_st) = out.loaded_stations.filter(|v| !v.is_empty()) {
            saved_st
        } else if is_earth {
            WeatherStation::earth_reference_stations()
        } else {
            vec![
                WeatherStation {
                    id: 1,
                    name: "Northern Mid-Lat".to_owned(),
                    pos_unit: unit_from_lat_lon(38.0_f64.to_radians(), 12.0_f64.to_radians()),
                    color_rgb: [255, 210, 82],
                },
                WeatherStation {
                    id: 2,
                    name: "Subtropical Ring-Zone".to_owned(),
                    pos_unit: unit_from_lat_lon(22.0_f64.to_radians(), -45.0_f64.to_radians()),
                    color_rgb: [98, 224, 245],
                },
            ]
        };
        let first_station_id = stations_init.first().map(|s| s.id);
        let mut world = Self {
            simulation_mode: out.simulation_mode,
            mesh: out.mesh,
            equirect_lut: out.equirect_lut,
            planet: out.planet,
            orbit: out.orbit,
            star_system: out.star_system,
            secondary_worlds: out
                .secondary_worlds
                .into_iter()
                .map(|w| (w.body_id, w))
                .collect(),
            terrain: out.terrain,
            relief_synth_cfg: ReliefSynthConfig::default(),
            climate_cfg: out.loaded_climate_cfg.unwrap_or_default(),
            climate_sim_cfg: out
                .loaded_climate
                .as_ref()
                .map(|(c, _)| c.config.clone())
                .unwrap_or_else(|| {
                    if is_earth {
                        ClimateSimConfig::official_earth_benchmark(mesh_level)
                    } else {
                        ClimateSimConfig::default()
                    }
                }),
            climate: None,
            climate_lut: None,
            annual_climate: None,
            annual_climate_lut: None,
            partial_climate: None,
            partial_climate_lut: None,
            active_weather_view: ActiveWeatherView::FullYear,
            hydrology: None,
            hydrology_cfg: HydrologyConfig::default(),
            cryosphere: None,
            cryosphere_cfg: CryosphereConfig::default(),
            climate_erosion_cfg: ClimateErosionConfig::default(),
            biome_map: None,
            biome_palette: BiomePalette::Natural,
            biome_smooth_passes: 1,
            inverse_report: None,
            geology_cfg: GeologyConfig::default(),
            geology: None,
            resource_view_mode: ResourceViewMode::default(),
            food_cfg: FoodConfig::default_realistic(),
            food: None,
            show_rivers_and_lakes: true,
            show_hydro_labels: true,
            show_painted_biome_targets: true,
            show_wind_streamlines: true,
            show_upper_jets: false,
            show_ocean_currents: true,
            show_forcing_markers: true,
            show_animated_clouds: true,
            show_snow_and_ice: true,
            streamline_phase: 0.0,
            cloud_drift_phase: 0.0,
            weather_playing: false,
            weather_speed_yr_per_min: 4.5,
            weather_gif_cfg: WeatherGifConfig::default(),
            place_vertical_dir: VerticalForcingDir::Updraft,
            place_temp_layer: TempSourceLayer::Sea,
            place_wind_layer: WindForcingLayer::UpperJet,
            place_wind_mode: WindForcingMode::HardOverride,
            place_ocean_coupling: OceanForcingCoupling::Coupled,
            jet_draw_mode: JetDrawMode::FreehandRibbon,
            jet_draft_points: Vec::new(),
            jet_draft_closed: false,
            inspected_unit: None,
            cached_climograph: None,
            climograph_dirty: true,
            shared_weather_cloud_rgba: Arc::new(vec![0u8; CLOUD_TEX_W * CLOUD_TEX_H * 4]),
            weather_cloud_rev: next_global_tex_rev(),
            scratch_cfg: out.scratch_cfg,
            brush,
            coastline_opts: out.coastline_opts,
            plate_gen_cfg: out.plate_gen_cfg,
            tectonics: out.tectonics,
            selected_plate_id: None,
            show_plate_vectors: true,
            tectonic_playing: false,
            tectonic_speed_ma_per_s: 3.0,
            tectonic_step_accum_s: 0.0,
            standalone_erosion_cfg: ErosionConfig::default(),
            gif_opts: GifExportOptions::default(),
            sunset_gif_cfg: SunsetGifConfig::default(),
            stations: stations_init,
            selected_station_id: first_station_id,
            show_stations: true,
            cached_station_profile: None,
            solar_profile_dirty: true,
            import_opts: if is_earth {
                earth_heightmap_import_options()
            } else {
                MapImportOptions::default()
            },
            export_opts: HeightmapExportOptions::default(),
            aux_export_res: ExportResolution::Res2048,
            export_map_style: MapExportStyle::ColoredVisual,
            export_single_resource: ResourceKind::Iron,
            pack_include_colored: true,
            pack_include_masks: true,
            normal_exaggeration: 6.0,
            awx_export_opts: AwxExportOptions::default(),
            vector_export_opts: VectorExportOptions::default(),
            live_weather_seed: 2026,
            live_awx_runtime: None,
            live_awx_path: None,
            live_awx_playing: false,
            live_awx_speed_hrs_per_sec: 6.0,
            live_awx_sim_day: 112.0,
            live_awx_mode: LiveAwxMapMode::CompositeRadar,
            live_storm_cache: StormSimCache::default(),
            live_storm_snapshot: AwxStormSnapshot::default(),
            show_live_storm_markers: true,
            selected_landmass_id: None,
            active_tab: if is_earth {
                InspectorTab::Geology
            } else {
                InspectorTab::TerrainAndCoast
            },
            prereq_dialog: None,
            view_mode: ViewMode::Map2D, // Default: 2D viewport only (3D toggleable)
            split_ratio: 0.55,
            projection_2d: Projection2D::Equirectangular,
            overlay: MapOverlay::Elevation,
            show_legend: true,
            show_hillshade: true,
            show_contours: false,
            show_graticule: true,
            show_day_night: false,
            show_ring_shadow: !is_earth,
            orbit_playing: false,
            orbit_play_mode: OrbitPlayMode::AnnualFixedClock,
            preview_year_frac: if is_earth { 0.31 } else { 0.25 },
            preview_day_frac: 0.50,
            orbit_speed_days_per_sec: 12.0,
            map2d_pan: [0.0, 0.0],
            map2d_zoom: 1.0,
            globe_yaw: -0.45,
            globe_pitch: 0.32,
            globe_distance: 2.9,
            hover_unit: None,
            hover_cell: None,
            equirect_rgba: empty_rgba.clone(),
            shared_equirect_rgba: Arc::new(empty_rgba),
            mollweide_rgba: vec![0u8; PREVIEW_TEX_W * PREVIEW_TEX_H * 4],
            texture_dirty: true,
            texture_revision: next_global_tex_rev(),
            ring_dirty: true,
            detail_tile_rgba: Vec::new(),
            detail_tile_uv: [0.0, 0.0, 1.0, 1.0],
            detail_tile_rev: u64::MAX,
            detail_tile_active: false,
            import_path: None,
            import_info: None,
            grayscale_confirmed: true,
            ring_preset: RingPreset::CassiniMultiBand,
            ring_seed: 42,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            stroke_in_progress: false,
            has_unsaved_changes: !out.status.starts_with("Loaded project "),
            current_project_path: out.loaded_project_path,
            pipeline_stages: [StageRunState::NotRun; 6],
            last_simulated_stage: None,
            muted_legend_keys: HashMap::new(),
        };
        let mut has_loaded_clim = false;
        if let Some((clim, lut)) = out.loaded_climate {
            world.install_climate_dataset(clim, lut);
            has_loaded_clim = true;
        }
        if let Some(saved_states) = out.loaded_pipeline_stages {
            for i in 0..6 {
                let st = match saved_states[i] {
                    1 => StageRunState::Stale,
                    2 => StageRunState::UpToDate,
                    _ => StageRunState::NotRun,
                };
                // Climate is restored from the project; other derived layers (Geo/Hydr/Cryo/Bio/Food)
                // are not embedded in .terranova so if they were previously simulated, mark them Stale
                // (Red + Stale warning) so the user knows they need refreshing!
                world.pipeline_stages[i] = if i == PipelineStage::Climate as usize {
                    if has_loaded_clim { st } else { StageRunState::NotRun }
                } else if st == StageRunState::UpToDate {
                    StageRunState::Stale
                } else {
                    st
                };
            }
            if let Some(last_idx) = out.loaded_last_stage {
                let candidate = PipelineStage::ALL.get(last_idx as usize).copied();
                if let Some(st) = candidate {
                    if world.pipeline_stages[st as usize] == StageRunState::UpToDate {
                        world.last_simulated_stage = Some(st);
                    }
                }
            }
        } else if has_loaded_clim {
            world.pipeline_stages[PipelineStage::Climate as usize] = StageRunState::UpToDate;
            world.last_simulated_stage = Some(PipelineStage::Climate);
        }
        world
    }

    /// Marks `stage` as freshly simulated (Orange LED), keeps upstream stages Green, and flips
    /// any previously simulated downstream stages to `Stale` (Red LED + Stale Data warning).
    pub fn mark_stage_completed(&mut self, stage: PipelineStage) {
        self.pipeline_stages[stage as usize] = StageRunState::UpToDate;
        self.last_simulated_stage = Some(stage);
        // Biomes do not feed into Food; all other stages invalidate downstream stages.
        if stage != PipelineStage::Biomes {
            for idx in ((stage as usize) + 1)..6 {
                if self.pipeline_stages[idx] == StageRunState::UpToDate {
                    self.pipeline_stages[idx] = StageRunState::Stale;
                }
            }
        }
    }

    /// Flips every previously simulated stage at or downstream of `first_affected` to `Stale` (Red LED).
    pub fn invalidate_downstream_from(&mut self, first_affected: PipelineStage) {
        let start = first_affected as usize;
        for idx in start..6 {
            if self.pipeline_stages[idx] == StageRunState::UpToDate {
                self.pipeline_stages[idx] = StageRunState::Stale;
            }
        }
        if let Some(last) = self.last_simulated_stage {
            if (last as usize) >= start {
                self.last_simulated_stage = None;
            }
        }
    }

    /// Returns `true` if `stage` has older simulated data that is now stale due to upstream edits.
    pub fn is_stage_stale(&self, stage: PipelineStage) -> bool {
        self.pipeline_stages[stage as usize] == StageRunState::Stale
    }

    /// Returns `true` if any downstream stage currently holds stale simulated data.
    pub fn has_any_stale_stage(&self) -> bool {
        self.pipeline_stages
            .iter()
            .any(|&s| s == StageRunState::Stale)
    }

    /// Returns the true physical `(solar_year_frac, solar_day_frac)` matching the current timeline position.
    /// Locks 2D terminator, 3D sun/rings, hover telemetry & weather frames to the exact same physical instant
    /// across custom planet years, partial windows, sub-daily runs, and extended multi-year simulations!
    pub fn effective_solar_year_day_frac(&self) -> (f64, f64) {
        if let Some(ref clim) = self.climate {
            if !clim.is_periodic_full_year {
                let yr = self.planet.year_length_earth_days.max(1.0);
                let day_len = (self.planet.day_length_hours / 24.0).max(1.0 / 24.0);
                let sim_day = clim.day_at_phase(self.preview_year_frac);
                let yf = (sim_day / yr).rem_euclid(1.0);
                let df = if clim.config.interval.is_subdaily() {
                    (sim_day / day_len).rem_euclid(1.0)
                } else {
                    self.preview_day_frac
                };
                return (yf, df);
            }
        }
        (self.preview_year_frac, self.preview_day_frac)
    }

    /// Switches which simulated weather dataset is displayed & scrubbed on the 2D/3D map
    /// (`FullYear` vs. isolated `PartialWindow`), without overwriting either dataset.
    pub fn switch_weather_view(&mut self, view: ActiveWeatherView) {
        self.active_weather_view = view;
        self.weather_playing = false;
        match view {
            ActiveWeatherView::FullYear => {
                self.climate = self.annual_climate.clone();
                self.climate_lut = self.annual_climate_lut.clone();
            }
            ActiveWeatherView::PartialWindow => {
                self.climate = self.partial_climate.clone();
                self.climate_lut = self.partial_climate_lut.clone();
                self.preview_year_frac = 0.0;
            }
        }
        self.mark_dirty();
    }

    /// Routes a newly simulated or loaded weather dataset cleanly:
    /// - Full periodic year → stored in `annual_climate` (unlocks Hydrology/Glaciers/Biomes/Climographs).
    /// - Partial/continued sim reaching `>= 1.0` planetary year → splits exact 1-year slice into
    ///   `annual_climate` AND carries any extra overflow days into `partial_climate` for Year 2+.
    /// - Strictly partial sim (`< 1.0` year) → stored ONLY in `partial_climate` so full-year
    ///   weather, hydrology, glaciers, biomes, and climographs remain completely untouched!
    ///
    /// Returns `(updated_full_year, optional_promotion_message)`.
    pub fn install_climate_dataset(
        &mut self,
        clim: AnnualClimate,
        lut: EquirectLut,
    ) -> (bool, Option<String>) {
        self.reset_live_storm_cache();
        let yr_days = self.planet.year_length_earth_days.max(1.0);
        if clim.is_periodic_full_year {
            self.annual_climate = Some(clim);
            self.annual_climate_lut = Some(lut);
            self.switch_weather_view(ActiveWeatherView::FullYear);
            self.climograph_dirty = true;
            return (true, None);
        }

        if let Some((completed_year, overflow_next)) = clim.split_completed_year(yr_days, &self.planet) {
            let note = if let Some(ov) = overflow_next {
                let s0 = ov.sim_start_day;
                let s1 = ov.sim_end_day;
                self.partial_climate = Some(ov);
                self.partial_climate_lut = Some(lut.clone());
                format!(
                    "1 full year completed & promoted to Full-Year Climate! Extra Days {s0:.1}–{s1:.1} carried into Year 2 Partial Sim."
                )
            } else {
                self.partial_climate = None;
                self.partial_climate_lut = None;
                "1 full year completed & promoted to Full-Year Climate (Biomes/Hydrology/Glaciers unlocked!).".to_owned()
            };
            self.annual_climate = Some(completed_year);
            self.annual_climate_lut = Some(lut);
            self.switch_weather_view(ActiveWeatherView::FullYear);
            self.climograph_dirty = true;
            return (true, Some(note));
        }

        // Strictly partial (< 1 full year): keep completely isolated from full-year climate!
        self.partial_climate = Some(clim);
        self.partial_climate_lut = Some(lut);
        self.switch_weather_view(ActiveWeatherView::PartialWindow);
        (false, None)
    }

    fn max_undo_steps(&self) -> usize {
        match self.mesh.level {
            0..=6 => 24,
            7 => 8,
            8 => 3,
            _ => 1, // L9–L10 memory-safe undo budget
        }
    }

    pub fn push_undo_snapshot(&mut self) {
        let cap = self.max_undo_steps();
        while self.undo_stack.len() >= cap {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.terrain.clone());
        self.redo_stack.clear();
        self.has_unsaved_changes = true;
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        if let Some(prev) = self.undo_stack.pop() {
            if prev.mesh_level == self.mesh.level {
                let current = std::mem::replace(&mut self.terrain, prev);
                self.redo_stack.push(current);
                self.resegment_and_mark_dirty();
                return true;
            }
        }
        false
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_stack.pop() {
            if next.mesh_level == self.mesh.level {
                let current = std::mem::replace(&mut self.terrain, next);
                self.undo_stack.push(current);
                self.resegment_and_mark_dirty();
                return true;
            }
        }
        false
    }

    pub fn mark_dirty(&mut self) {
        self.texture_dirty = true;
        self.detail_tile_rev = u64::MAX;
    }

    pub fn mark_solar_dirty(&mut self) {
        self.solar_profile_dirty = true;
        self.climograph_dirty = true;
        self.mark_dirty();
    }

    /// Refreshes the cached Climograph + Wind Rose + Köppen classification for the selected station
    /// strictly from the canonical full-year climate (`annual_climate`), never from partial sims!
    pub fn ensure_selected_station_climograph(&mut self) -> Option<&StationClimograph> {
        let sel_id = self.selected_station_id?;
        let climate = self.annual_climate.as_ref()?;
        let needs = self.climograph_dirty
            || self
                .cached_climograph
                .as_ref()
                .map(|(id, _)| *id != sel_id)
                .unwrap_or(true);
        if needs {
            let st = self.stations.iter().find(|s| s.id == sel_id)?;
            let cg = StationClimograph::extract(st.pos_unit, &self.planet, climate);
            self.cached_climograph = Some((sel_id, cg));
            self.climograph_dirty = false;
        }
        self.cached_climograph.as_ref().map(|(_, c)| c)
    }

    /// Refreshes the cached annual Sunrise/Sunset/Ring-Eclipse profile for the selected station.
    pub fn ensure_selected_station_profile(&mut self) -> Option<&AnnualSolarProfile> {
        let sel_id = self.selected_station_id?;
        let needs = self.solar_profile_dirty
            || self
                .cached_station_profile
                .as_ref()
                .map(|(id, _)| *id != sel_id)
                .unwrap_or(true);
        if needs {
            let st = self.stations.iter().find(|s| s.id == sel_id)?;
            let prof = compute_annual_solar_profile(st.pos_unit, &self.planet, &self.orbit, 60, 48);
            self.cached_station_profile = Some((sel_id, prof));
            self.solar_profile_dirty = false;
        }
        self.cached_station_profile.as_ref().map(|(_, p)| p)
    }

    pub fn add_station_at(&mut self, pos_unit: DVec3) -> u32 {
        let next_id = self.stations.iter().map(|s| s.id).max().unwrap_or(0) + 1;
        const PALETTE: [[u8; 3]; 6] = [
            [255, 210, 82],
            [98, 224, 245],
            [245, 118, 148],
            [132, 238, 148],
            [202, 152, 255],
            [255, 158, 92],
        ];
        let color_rgb = PALETTE[(next_id as usize - 1) % PALETTE.len()];
        let (lat, lon) = terranova_core::lat_lon_from_unit(pos_unit);
        self.stations.push(WeatherStation {
            id: next_id,
            name: format!(
                "Station {} ({:+.0}°, {:+.0}°)",
                next_id,
                lat.to_degrees(),
                lon.to_degrees()
            ),
            pos_unit: pos_unit.normalize(),
            color_rgb,
        });
        self.selected_station_id = Some(next_id);
        self.solar_profile_dirty = true;
        self.climograph_dirty = true;
        self.has_unsaved_changes = true;
        next_id
    }

    pub fn resegment_and_mark_dirty(&mut self) {
        self.has_unsaved_changes = true;
        if self.brush.kind == BrushKind::PlaceJetStream
            && self.jet_draw_mode == JetDrawMode::FreehandRibbon
            && self.jet_draft_points.len() >= 2
        {
            self.commit_jet_stream_draft();
            return;
        }
        segment_landmasses(&self.mesh, &self.planet, &mut self.terrain);
        if let Some(sel) = self.selected_landmass_id {
            if !self.terrain.landmasses.iter().any(|l| l.id == sel) {
                self.selected_landmass_id = None;
            }
        }
        self.mark_dirty();
    }

    /// Commits `jet_draft_points` as a new `ForcedJetStream` with simplified smooth waypoints.
    pub fn commit_jet_stream_draft(&mut self) -> Option<String> {
        if self.jet_draft_points.len() < 2 {
            self.jet_draft_points.clear();
            return None;
        }
        let raw = std::mem::take(&mut self.jet_draft_points);
        let waypoints = if self.jet_draw_mode == JetDrawMode::FreehandRibbon {
            simplify_spherical_polyline(&raw, 0.055, 24)
        } else {
            raw.into_iter().map(|p| p.normalize()).collect()
        };
        if waypoints.len() < 2 {
            return None;
        }
        let idx = self.climate_cfg.jet_streams.len() + 1;
        let layer = self.place_wind_layer;
        let speed_ms = match layer {
            WindForcingLayer::OceanCurrent => 1.2,
            WindForcingLayer::SurfaceLower => 20.0,
            WindForcingLayer::UpperJet => 48.0,
            WindForcingLayer::FullColumn => 32.0,
        };
        let width_km = (self.planet.diameter_km * 0.075).clamp(220.0, 2200.0);
        let name = format!("{} Stream {idx}", layer.short_tag());
        self.climate_cfg.jet_streams.push(ForcedJetStream {
            name: name.clone(),
            enabled: true,
            waypoints,
            closed_loop: self.jet_draft_closed,
            width_km,
            speed_ms,
            layer,
            mode: self.place_wind_mode,
            ocean_coupling: self.place_ocean_coupling,
        });
        self.show_forcing_markers = true;
        self.active_tab = InspectorTab::Climate;
        Some(name)
    }

    /// Clears the cached Lagrangian storm state so the next Live Weather frame rebuilds cleanly
    /// for a newly loaded `.awx` archive, newly simulated climate, or switched planet.
    pub fn reset_live_storm_cache(&mut self) {
        self.live_storm_cache.invalidate();
        self.live_storm_snapshot.storms.clear();
    }

    /// Updates the cached 60 FPS Lagrangian merging-cyclone & storm snapshot to the current live clock.
    pub fn refresh_live_storm_snapshot(&mut self) {
        let sim_day = if self.live_awx_playing || self.live_awx_runtime.is_some() {
            self.live_awx_sim_day
        } else if let Some(ref c) = self.climate {
            c.day_at_phase(self.preview_year_frac)
        } else {
            self.live_awx_sim_day
        };
        let seed = self.live_weather_seed;
        if let Some(ref rt) = self.live_awx_runtime {
            self.live_storm_snapshot =
                rt.storm_snapshot_cached(&mut self.live_storm_cache, sim_day, seed);
        } else if let Some(ref clim) = self.climate {
            self.live_storm_snapshot = AwxWeatherRuntime::storm_snapshot_from_annual(
                &mut self.live_storm_cache,
                &self.planet,
                clim,
                &self.awx_export_opts.markov_params,
                sim_day,
                seed,
            );
        } else {
            self.live_storm_snapshot.storms.clear();
        }
    }

    pub fn apply_planet_preset(&mut self, preset: PlanetPreset) {
        self.planet = PlanetParams::from_preset(preset);
        if let Some(ring) = self.orbit.primary_ring_mut() {
            match preset {
                PlanetPreset::SuperWorldRinged => {
                    ring.enabled = true;
                    ring.inner_altitude_km = 2_500.0;
                    ring.outer_altitude_km = 47_500.0;
                    ring.inclination_deg = 0.0;
                    ring.profile = RingBandProfile::generate(RingPreset::ThreeBandResia, 128, 7);
                    self.ring_preset = RingPreset::ThreeBandResia;
                }
                _ => {
                    ring.enabled = false;
                }
            }
        }
        self.ring_dirty = true;
        self.solar_profile_dirty = true;
        self.brush.radius_km = (self.planet.diameter_km * 0.045).clamp(25.0, 4_000.0);
        self.resegment_and_mark_dirty();
    }

    /// Clears derived Milestone 5 & 7 layers after full terrain replacement.
    pub fn clear_derived_m5_layers(&mut self) {
        self.hydrology = None;
        self.cryosphere = None;
        self.biome_map = None;
        self.inverse_report = None;
        self.geology = None;
        self.food = None;
        self.pipeline_stages[PipelineStage::Geology as usize] = StageRunState::NotRun;
        self.pipeline_stages[PipelineStage::Hydrology as usize] = StageRunState::NotRun;
        self.pipeline_stages[PipelineStage::Cryosphere as usize] = StageRunState::NotRun;
        self.pipeline_stages[PipelineStage::Biomes as usize] = StageRunState::NotRun;
        self.pipeline_stages[PipelineStage::Food as usize] = StageRunState::NotRun;
        if self.pipeline_stages[PipelineStage::Climate as usize] == StageRunState::UpToDate {
            self.pipeline_stages[PipelineStage::Climate as usize] = StageRunState::Stale;
        }
        self.last_simulated_stage = None;
    }

    /// Computes Surface Geology (14 rock classes, climate-aware hardness, 15 mineral/fuel/stone/gem
    /// systems, downstream river placers & named districts). Works with or without tectonics/climate!
    #[allow(dead_code)]
    pub fn run_geology_solver(&mut self) -> String {
        let clim_ref = self.annual_climate.as_ref().or(self.climate.as_ref());
        let (bk_u8, hs_units): (Vec<u8>, Vec<DVec3>) = if let Some(ref tec) = self.tectonics {
            (
                tec.boundary_kind.iter().map(|&b| b as u8).collect(),
                tec.hotspots
                    .iter()
                    .filter(|h| h.enabled)
                    .map(|h| h.pos_unit)
                    .collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let tec_hints = self.tectonics.as_ref().map(|tec| GeologyTectonicHints {
            boundary_kind_u8: &bk_u8,
            boundary_stress: &tec.boundary_stress,
            crust_thickness_km: &tec.crust_thickness_km,
            crust_age_ma: &tec.crust_age_ma,
            hotspot_units: &hs_units,
        });
        let geo = solve_geology(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim_ref,
            self.hydrology.as_ref(),
            self.cryosphere.as_ref(),
            tec_hints.as_ref(),
            &self.geology_cfg,
        );
        let n_dist = geo.districts.len();
        let top_rock = geo
            .rock_coverage
            .first()
            .map(|(rc, pct)| format!("top: {} ({pct:.1}%)", rc.label()))
            .unwrap_or_default();
        self.geology = Some(geo);
        self.mark_dirty();
        format!("Solved surface geology & {n_dist} major mineral districts ({top_rock})")
    }

    /// Applies optional Lithology-to-Terrain differential weathering & erosion feedback onto terrain!
    #[allow(dead_code)]
    pub fn run_lithology_feedback(&mut self) -> Result<String, String> {
        if self.geology.is_none() {
            let _ = self.run_geology_solver();
        }
        let Some(ref geo) = self.geology else {
            return Err("Solve surface geology first".to_owned());
        };
        let hard = geo.hardness.clone();
        let sol = geo.solubility.clone();
        let str_val = self.geology_cfg.lithology_feedback_strength;
        self.push_undo_snapshot();
        apply_lithology_relief_feedback(
            &self.mesh,
            &self.planet,
            &mut self.terrain,
            &hard,
            &sol,
            str_val,
            true,
        );
        self.resegment_and_mark_dirty();
        Ok(format!(
            "Applied lithology relief feedback (strength {str_val:.2}; Ctrl+Z to undo)"
        ))
    }

    /// Computes Soils, Growing Season, Farmland Suitability, Staples, Lifestyles & Carrying Capacity.
    #[allow(dead_code)]
    pub fn run_food_solver(&mut self) -> String {
        if self.geology.is_none() {
            let _ = self.run_geology_solver();
        }
        let clim_ref = self.annual_climate.as_ref().or(self.climate.as_ref());
        let food = solve_food(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim_ref,
            self.hydrology.as_ref(),
            self.cryosphere.as_ref(),
            self.geology.as_ref(),
            &self.food_cfg,
        );
        let msg = if let Some(ref reason) = food.unavailable_reason {
            format!("Food / Agriculture unavailable: {reason}")
        } else {
            format!(
                "Solved Soils & Food (yr {:.2}× Earth): {:.1}M pre-industrial capacity • {:.1}% arable",
                food.year_length_scale,
                food.total_people / 1_000_000.0,
                food.arable_land_fraction * 100.0
            )
        };
        self.food = Some(food);
        self.mark_dirty();
        msg
    }

    pub fn new_empty_canvas(&mut self, two_tone_mode: bool) {
        self.push_undo_snapshot();
        self.terrain =
            PlanetTerrain::new_ocean(&self.mesh, (self.planet.sea_level_m - 2800.0) as f32);
        self.terrain.two_tone_mode = two_tone_mode;
        self.selected_landmass_id = None;
        self.clear_derived_m5_layers();
        self.resegment_and_mark_dirty();
    }

    #[allow(dead_code)]
    pub fn regenerate_from_scratch(&mut self) {
        self.push_undo_snapshot();
        self.terrain = generate_from_scratch(&self.mesh, &self.planet, &self.scratch_cfg);
        self.selected_landmass_id = None;
        self.clear_derived_m5_layers();
        self.mark_dirty();
    }

    /// Captures all project data quickly on the UI thread and returns a `Send` closure that
    /// compresses weather archives and writes the `.terranova` file entirely on a background thread.
    pub fn build_async_project_save_task(
        &self,
        path: PathBuf,
        is_creator_draft: bool,
    ) -> Box<dyn FnOnce() -> Result<IoJobResult, String> + Send> {
        let save_clim = self
            .annual_climate
            .as_ref()
            .or(self.partial_climate.as_ref())
            .cloned();
        let mut sys_clone = self.star_system.clone();
        if let Some(ref mut sys) = sys_clone {
            if let Some(b) = sys.body_mut(sys.active_body_id) {
                b.planet_params = self.planet.clone();
                b.sync_body_from_planet_params();
            }
        }
        let simulation_mode = self.simulation_mode;
        let planet = self.planet.clone();
        let orbit = self.orbit.clone();
        let terrain = self.terrain.clone();
        let secondary_worlds: Vec<SavedSecondaryWorld> =
            self.secondary_worlds.values().cloned().collect();
        let climate_forcing_json = self.climate_cfg.to_json_string().ok();
        let stations = self.stations.clone();
        let pipeline_stage_states = Some(self.encode_pipeline_stages_u8());
        let last_simulated_stage = self.last_simulated_stage.map(|s| s as u8);

        Box::new(move || {
            let (weather_checkpoint_bytes, linked_weather_stream_path) =
                if let Some(clim) = save_clim {
                    if clim.is_disk_streamed() {
                        (
                            None,
                            clim.stream_file_path
                                .as_ref()
                                .map(|p| p.to_string_lossy().into_owned()),
                        )
                    } else {
                        (clim.to_archive_bytes().ok(), None)
                    }
                } else {
                    (None, None)
                };
            let proj = TerranovaProject {
                format_version: TerranovaProject::CURRENT_VERSION,
                simulation_mode,
                planet,
                orbit,
                terrain,
                star_system: sys_clone,
                weather_checkpoint_bytes,
                linked_weather_stream_path,
                secondary_worlds,
                climate_forcing_json,
                stations,
                pipeline_stage_states,
                last_simulated_stage,
            };
            proj.save_to_file(&path)?;
            if is_creator_draft {
                Ok(IoJobResult::SavedCreatorDraft {
                    is_pixel: false,
                    status: format!("Saved Creator draft to '{}'", path.display()),
                })
            } else {
                Ok(IoJobResult::SavedProject {
                    msg: format!("Saved project to '{}'", path.display()),
                    path,
                })
            }
        })
    }

    pub fn to_project(&self) -> TerranovaProject {
        let save_clim = self.annual_climate.as_ref().or(self.partial_climate.as_ref());
        let (weather_checkpoint_bytes, linked_weather_stream_path) =
            if let Some(clim) = save_clim {
                if clim.is_disk_streamed() {
                    // Save lightweight file link so huge multi-GB .tnwxs streams never inflate .terranova!
                    (
                        None,
                        clim.stream_file_path
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned()),
                    )
                } else {
                    (clim.to_archive_bytes().ok(), None)
                }
            } else {
                (None, None)
            };
        let mut sys_clone = self.star_system.clone();
        if let Some(ref mut sys) = sys_clone {
            if let Some(b) = sys.body_mut(sys.active_body_id) {
                b.planet_params = self.planet.clone();
                b.sync_body_from_planet_params();
            }
        }
        TerranovaProject {
            format_version: TerranovaProject::CURRENT_VERSION,
            simulation_mode: self.simulation_mode,
            planet: self.planet.clone(),
            orbit: self.orbit.clone(),
            terrain: self.terrain.clone(),
            star_system: sys_clone,
            weather_checkpoint_bytes,
            linked_weather_stream_path,
            secondary_worlds: self.secondary_worlds.values().cloned().collect(),
            climate_forcing_json: self.climate_cfg.to_json_string().ok(),
            stations: self.stations.clone(),
            pipeline_stage_states: Some(self.encode_pipeline_stages_u8()),
            last_simulated_stage: self.last_simulated_stage.map(|s| s as u8),
        }
    }

    pub fn encode_pipeline_stages_u8(&self) -> [u8; 6] {
        let mut out = [0u8; 6];
        for i in 0..6 {
            out[i] = match self.pipeline_stages[i] {
                StageRunState::NotRun => 0,
                StageRunState::Stale => 1,
                StageRunState::UpToDate => 2,
            };
        }
        out
    }

    /// Synchronizes the shared Star System orbital clock from the active world's `preview_year_frac`.
    pub fn sync_clock_to_system(&mut self, delta_earth_days: f64) {
        if let Some(ref mut sys) = self.star_system {
            sys.system_time_earth_days = (sys.system_time_earth_days + delta_earth_days).max(0.0);
        }
    }

    /// Switches cleanly to another body marked `simulable` in the active Star System, preserving
    /// the current world (including its weather state!) and initializing the target body on demand.
    pub fn switch_active_system_body(&mut self, target_id: u32) -> Result<String, String> {
        self.switch_active_system_body_inner(target_id, false)
    }

    /// Replaces the attached Star System with a fresh preset, clearing stale cached secondary worlds
    /// and reloading the active world even when `active_body_id` matches the previous numeric ID.
    pub fn reload_star_system_active_body(&mut self, target_id: u32) -> Result<String, String> {
        self.secondary_worlds.clear();
        self.switch_active_system_body_inner(target_id, true)
    }

    fn switch_active_system_body_inner(
        &mut self,
        target_id: u32,
        force_reload: bool,
    ) -> Result<String, String> {
        let Some(mut sys) = self.star_system.take() else {
            return Err("No Star System attached to this project".to_owned());
        };
        if !force_reload && sys.active_body_id == target_id {
            self.star_system = Some(sys);
            return Ok("Already viewing that world".to_owned());
        }
        let Some(target_body) = sys.body(target_id).cloned() else {
            self.star_system = Some(sys);
            return Err("Target planet not found in Star System".to_owned());
        };
        if !target_body.simulable {
            self.star_system = Some(sys);
            return Err(format!("'{}' is not marked as Simulable", target_body.name));
        }

        // 1. Stash the outgoing active world into `secondary_worlds` (unless reloading a brand-new preset)
        if !force_reload {
            let old_id = sys.active_body_id;
            if let Some(ob) = sys.body_mut(old_id) {
                ob.planet_params = self.planet.clone();
                ob.sync_body_from_planet_params();
            }
            let save_clim = self.annual_climate.as_ref().or(self.partial_climate.as_ref());
            let (old_weather, old_stream_link) = if let Some(clim) = save_clim {
                if clim.is_disk_streamed() {
                    (
                        None,
                        clim.stream_file_path
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned()),
                    )
                } else {
                    (clim.to_archive_bytes().ok(), None)
                }
            } else {
                (None, None)
            };
            self.secondary_worlds.insert(
                old_id,
                SavedSecondaryWorld {
                    body_id: old_id,
                    simulation_mode: self.simulation_mode,
                    planet: self.planet.clone(),
                    orbit: self.orbit.clone(),
                    terrain: self.terrain.clone(),
                    weather_checkpoint_bytes: old_weather,
                    linked_weather_stream_path: old_stream_link,
                },
            );
        }

        // 2. Load stashed target world OR initialize it on-demand on first visit!
        let (new_planet, new_orbit, mut new_terrain, saved_wx, saved_stream_link) =
            if let Some(saved) = self.secondary_worlds.remove(&target_id) {
                (
                    saved.planet,
                    sys.build_orbital_system_for_body(target_id),
                    saved.terrain,
                    saved.weather_checkpoint_bytes,
                    saved.linked_weather_stream_path,
                )
            } else {
                let mut pp = target_body.planet_params.clone();
                pp.name = target_body.name.clone();
                pp.diameter_km = target_body.effective_diameter_km();
                if target_body.orbit_period_days > 1.0
                    && matches!(
                        target_body.kind,
                        terranova_core::SystemBodyKind::TerrestrialPlanet
                    )
                {
                    pp.year_length_earth_days = target_body.orbit_period_days;
                }
                pp.clamp_valid();
                let orb = sys.build_orbital_system_for_body(target_id);
                let mut sc = ScratchGenConfig::default();
                sc.seed = ((target_id as u64).wrapping_mul(2654435761) & 0x7FFF_FFFF) as i32;
                let mut terr = generate_from_scratch(&self.mesh, &pp, &sc);
                if !pp.has_surface_liquid() {
                    terr.apply_dry_surface_mode();
                }
                (pp, orb, terr, None, None)
            };

        if new_terrain.cell_count() != self.mesh.cell_count() {
            let old_m = GeodesicMesh::build(new_terrain.mesh_level.clamp(4, 11));
            new_terrain =
                new_terrain.resample_to_mesh(&old_m, &self.mesh, new_planet.sea_level_m as f32);
        }
        new_terrain.ensure_relief_mask_len();
        segment_landmasses(&self.mesh, &new_planet, &mut new_terrain);

        // 3. Synchronize active world clock with shared Star System clock!
        let yr_days = new_planet.year_length_earth_days.max(1.0);
        self.preview_year_frac = (sys.system_time_earth_days / yr_days).rem_euclid(1.0);
        sys.active_body_id = target_id;

        self.planet = new_planet;
        self.orbit = new_orbit;
        self.terrain = new_terrain;
        self.tectonics = None;
        self.hydrology = None;
        self.cryosphere = None;
        self.biome_map = None;
        self.inverse_report = None;
        self.selected_plate_id = None;
        self.selected_landmass_id = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.ring_dirty = true;
        self.solar_profile_dirty = true;
        self.climograph_dirty = true;
        self.weather_playing = false;
        self.orbit_playing = false;
        self.live_awx_playing = false;
        self.live_awx_runtime = None;
        self.live_awx_path = None;
        self.reset_live_storm_cache();

        // Restore linked .tnwxs weather stream OR embedded weather archive for this planet
        let restored_clim = saved_stream_link
            .as_deref()
            .filter(|p| Path::new(p).exists())
            .and_then(|p| {
                AnnualClimate::load_weather_file_auto(
                    Path::new(p),
                    &self.mesh,
                    &self.terrain,
                    &self.planet,
                )
                .ok()
            })
            .or_else(|| {
                saved_wx.as_deref().and_then(|bytes| {
                    AnnualClimate::from_archive_bytes(
                        bytes,
                        &self.mesh,
                        &self.terrain,
                        &self.planet,
                    )
                    .ok()
                })
            });
        self.climate = None;
        self.climate_lut = None;
        self.annual_climate = None;
        self.annual_climate_lut = None;
        self.partial_climate = None;
        self.partial_climate_lut = None;
        if let Some(clim) = restored_clim {
            let lut = clim
                .sim_mesh
                .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
            self.climate_sim_cfg = clim.config.clone();
            self.install_climate_dataset(clim, lut);
        }

        self.star_system = Some(sys);
        self.mark_dirty();
        Ok(format!(
            "Switched active world to '{}' (synced @ Day {:.1})",
            self.planet.name,
            self.star_system
                .as_ref()
                .map(|s| s.system_time_earth_days)
                .unwrap_or(0.0)
        ))
    }

    pub fn ensure_primary_ring(&mut self) -> &mut PlanetaryRing {
        if self.orbit.primary_ring().is_none() {
            self.orbit
                .occluders
                .push(terranova_core::Occluder::Ring(PlanetaryRing::default()));
        }
        self.orbit.primary_ring_mut().expect("ring just ensured")
    }

    /// Runs Milestone 5 Priority-Flood depression hierarchy, Exorheic/Endorheic lakes,
    /// global rainfall basins, Strahler stream orders, and seasonal river discharge.
    #[allow(dead_code)]
    pub fn run_hydrology(&mut self) -> Result<String, String> {
        let Some(ref clim) = self.annual_climate else {
            return Err(
                "Simulate a Full-Year Climate first (partial weather sims do not drive Hydrology & Lakes — use 'Finish Year Simulation' or run a Full Year)."
                    .to_owned(),
            );
        };
        let t0 = std::time::Instant::now();
        let hydro = solve_hydrology_with_geology(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim,
            self.geology.as_ref(),
            &self.hydrology_cfg,
        );
        let msg = format!(
            "Hydrology solved in {:.2}s — {} ocean basins, {} endorheic basins | {} freshwater & {} saline lakes | Peak {:.0} m³/s (Strahler {})",
            t0.elapsed().as_secs_f32(),
            hydro.ocean_basin_count,
            hydro.endorheic_basin_count,
            hydro.freshwater_lake_count,
            hydro.saline_lake_count,
            hydro.max_discharge_m3s,
            hydro.max_strahler,
        );
        self.hydrology = Some(hydro);
        // Auto-refresh Geology's downstream alluvial river placers now that real rivers exist!
        if self.geology.is_some() {
            let _ = self.run_geology_solver();
        }
        let clim = self.annual_climate.as_ref().expect("checked");
        self.biome_map = Some(classify_biomes_with_smoothing(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim,
            self.hydrology.as_ref(),
            self.cryosphere.as_ref(),
            &self.climate_cfg.custom_biomes,
            self.biome_smooth_passes,
        ));
        self.show_rivers_and_lakes = true;
        self.mark_dirty();
        Ok(msg)
    }

    /// Carves high-order river valleys into terrain elevation and refreshes Hydrology.
    #[allow(dead_code)]
    pub fn run_carve_river_valleys(&mut self) -> Result<String, String> {
        if self.annual_climate.is_none() {
            return Err("Simulate a Full-Year Climate first".to_owned());
        }
        if self.hydrology.is_none() {
            return Err("Run 'Simulate Hydrology & Lakes' before carving river valleys".to_owned());
        }
        self.push_undo_snapshot();
        let clim = self.annual_climate.as_ref().expect("checked");
        let hydro = self.hydrology.as_ref().expect("checked");
        let refreshed = carve_river_valleys(
            &self.mesh,
            &self.planet,
            &mut self.terrain,
            clim,
            hydro,
            &self.hydrology_cfg,
        );
        let msg = format!(
            "Carved river valleys (up to {:.0} m) & refreshed {} lakes",
            self.hydrology_cfg.valley_carve_depth_m,
            refreshed.lakes.len()
        );
        self.hydrology = Some(refreshed);
        self.resegment_and_mark_dirty();
        Ok(msg)
    }

    /// Runs Milestone 5 Full Cryosphere: SMB (PDD + ring shadows) + nonlinear Glen (n=3) SIA
    /// continental ice sheets, alpine glaciers, iceberg calving / ice shelves, and sea ice.
    #[allow(dead_code)]
    pub fn run_cryosphere(&mut self) -> Result<String, String> {
        let Some(ref clim) = self.annual_climate else {
            return Err(
                "Simulate a Full-Year Climate first (partial weather sims do not drive SIA Glaciers — use 'Finish Year Simulation' or run a Full Year)."
                    .to_owned(),
            );
        };
        let t0 = std::time::Instant::now();
        let cryo = solve_cryosphere(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim,
            &self.cryosphere_cfg,
        );
        let msg = format!(
            "SIA Cryosphere solved in {:.2}s — Land Ice {:.2e} km³ (peak {:.0} m, {:.1}% land) | Eustatic sea Δ {:+.1} m | Perennial sea ice {:.1}%",
            t0.elapsed().as_secs_f32(),
            cryo.total_land_ice_volume_km3,
            cryo.max_ice_thickness_m,
            cryo.glaciated_land_fraction * 100.0,
            cryo.sea_level_drawdown_m,
            cryo.perennial_sea_ice_fraction * 100.0,
        );
        self.cryosphere = Some(cryo);
        self.biome_map = Some(classify_biomes_with_smoothing(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim,
            self.hydrology.as_ref(),
            self.cryosphere.as_ref(),
            &self.climate_cfg.custom_biomes,
            self.biome_smooth_passes,
        ));
        self.mark_dirty();
        Ok(msg)
    }

    /// Applies the computed SIA glacial eustatic sea-level drawdown to `planet.sea_level_m`
    /// and re-classifies exposed continental shelves & landmasses!
    pub fn apply_glacial_sea_level_drawdown(&mut self) -> Result<String, String> {
        let Some(drawdown_m) = self.cryosphere.as_ref().map(|c| c.sea_level_drawdown_m) else {
            return Err("Simulate SIA Cryosphere first to compute glacial sea-level drawdown".to_owned());
        };
        if drawdown_m.abs() < 0.1 {
            return Ok("Negligible glacial ice volume — sea level unchanged".to_owned());
        }
        self.push_undo_snapshot();
        let delta = drawdown_m as f64;
        self.planet.sea_level_m = (self.planet.sea_level_m + delta).clamp(-2000.0, 2000.0);
        self.planet.clamp_valid();
        if self.planet.has_surface_liquid() {
            self.terrain.classify_ocean_and_dry_depressions(
                &self.mesh,
                self.planet.sea_level_m as f32,
                self.planet.min_dry_land_m as f32,
            );
        }
        self.resegment_and_mark_dirty();
        Ok(format!(
            "Applied glacial sea-level drawdown ({delta:+.1} m) — new sea level {:.1} m",
            self.planet.sea_level_m
        ))
    }

    /// Runs Milestone 5 Climate-Coupled Fluvial & Glacial Erosion Pass driven by simulated
    /// precipitation, river discharge, and SIA glacier ice flux!
    #[allow(dead_code)]
    pub fn run_climate_coupled_erosion(&mut self) -> Result<String, String> {
        if self.annual_climate.is_none() {
            return Err(
                "Simulate a Full-Year Climate first before running Climate-Coupled Erosion".to_owned(),
            );
        }
        self.push_undo_snapshot();
        let n = self.mesh.cell_count();
        let annual_precip_world: Vec<f32> = {
            let clim = self.annual_climate.as_ref().expect("checked");
            if clim.mesh_level == self.mesh.level && clim.annual_precip_mm.len() == n {
                clim.annual_precip_mm.clone()
            } else {
                (0..n)
                    .map(|i| {
                        let sc = clim.sim_mesh.locate_cell(self.mesh.pos_dvec3(i));
                        clim.annual_precip_mm[sc]
                    })
                    .collect()
            }
        };
        let empty_vec = vec![0.0_f32; n];
        let q_slice: &[f32] = self
            .hydrology
            .as_ref()
            .filter(|h| h.discharge_m3s.len() == n)
            .map(|h| h.discharge_m3s.as_slice())
            .unwrap_or(&empty_vec);
        let ice_slice: &[f32] = self
            .cryosphere
            .as_ref()
            .filter(|c| c.ice_flux_m2_yr.len() == n)
            .map(|c| c.ice_flux_m2_yr.as_slice())
            .unwrap_or(&empty_vec);

        apply_climate_coupled_erosion(
            &self.mesh,
            &self.planet,
            &mut self.terrain,
            &annual_precip_world,
            q_slice,
            ice_slice,
            &self.climate_erosion_cfg,
        );

        // Refresh hydrology automatically if it was already solved so rivers match carved valleys!
        if self.hydrology.is_some() {
            let clim = self.annual_climate.as_ref().expect("checked");
            let refreshed = solve_hydrology_with_geology(
                &self.mesh,
                &self.planet,
                &self.terrain,
                clim,
                self.geology.as_ref(),
                &self.hydrology_cfg,
            );
            self.hydrology = Some(refreshed);
        }
        self.resegment_and_mark_dirty();
        Ok(format!(
            "Applied climate-coupled erosion ({} passes: fluvial {:.0}%, glacial {:.0}%, talus {:.0}%)",
            self.climate_erosion_cfg.iterations,
            self.climate_erosion_cfg.fluvial_strength * 100.0,
            self.climate_erosion_cfg.glacial_strength * 100.0,
            self.climate_erosion_cfg.thermal_strength * 100.0,
        ))
    }

    /// Classifies every world cell into ~18 Physical Biomes + Custom User Biomes.
    pub fn run_classify_biomes(&mut self) -> Result<String, String> {
        let Some(ref clim) = self.annual_climate else {
            return Err(
                "Simulate a Full-Year Climate first (partial weather sims do not drive Biomes — use 'Finish Year Simulation' or run a Full Year)."
                    .to_owned(),
            );
        };
        let bmap = classify_biomes_with_smoothing(
            &self.mesh,
            &self.planet,
            &self.terrain,
            clim,
            self.hydrology.as_ref(),
            self.cryosphere.as_ref(),
            &self.climate_cfg.custom_biomes,
            self.biome_smooth_passes,
        );
        let top = bmap
            .coverage_summary
            .first()
            .map(|(_, name, _, pct)| format!("top: {name} ({pct:.1}%)"))
            .unwrap_or_default();
        self.biome_map = Some(bmap);
        self.mark_dirty();
        Ok(format!("Classified planetary biomes ({top})"))
    }
}

/// Top-level application state managing Start Screen, New Project Wizard, active World, and async jobs.
pub struct AppModel {
    pub screen: AppScreen,
    pub draft: NewProjectDraft,
    pub world: Option<WorldState>,
    /// Live full-screen Creator Map Editor (Geodesic Mesh mode).
    pub creator_editor_world: Option<WorldState>,
    /// Live full-screen Creator Non-Mesh 2D Pixel Map Editor (supports up to 16384×8192 / L10!).
    pub creator_pixel_canvas: Option<PixelMapCanvas>,
    pub creator_editor_source: Option<CreationSource>,
    pub creator_editor_import_path: Option<PathBuf>,
    pub creator_editor_is_twotone: bool,
    /// Full-Screen Stellar System Creator UI state.
    pub stellar_selected_body_id: u32,
    pub stellar_return_to_workbench: bool,
    /// Live L5 Tectonic Genesis preview rendered inside Creator Step 6 before creating the world.
    pub tectonic_preview_rgba: Vec<u8>,
    pub tectonic_preview_rev: u64,
    pub tectonic_preview_summary: String,
    pub stellar_orrery_zoom: f32,
    pub stellar_orrery_pan: [f32; 2],
    pub stellar_playing: bool,
    pub stellar_speed_days_per_s: f64,
    pub pending_job: Option<PendingJob>,
    pub pending_climate_job: Option<PendingClimateJob>,
    pub pending_compute_job: Option<PendingComputeJob>,
    pub pending_io_job: Option<PendingIoJob>,
    /// When true, the blocking center progress modal is minimized into the top-bar mini progress bar.
    pub progress_minimized: bool,
    /// Monotonic epoch incremented on world replacement/planet switch/level change so stale
    /// background climate jobs can never overwrite a newly opened or switched world!
    pub world_epoch: u64,
    pub status_message: String,
    pub status_is_error: bool,
    /// Opens the Unsaved Progress confirmation modal when closing the window with unsaved work.
    pub show_unsaved_close_modal: bool,
    /// Set true once the user explicitly chooses Save & Exit or Discard & Exit.
    pub allow_close_confirmed: bool,
    /// Keeps a steady VSync cadence to prevent Windows DWM MPO / VRR black-frame flashes.
    pub steady_refresh: bool,
    pub gpu_adapter_info: String,
}

impl AppModel {
    pub fn new(gpu_adapter_info: String) -> Self {
        let draft = NewProjectDraft::default();
        let init_body = draft.star_system.active_body_id;
        Self {
            screen: AppScreen::Start,
            draft,
            world: None,
            creator_editor_world: None,
            creator_pixel_canvas: None,
            creator_editor_source: None,
            creator_editor_import_path: None,
            creator_editor_is_twotone: false,
            stellar_selected_body_id: init_body,
            stellar_return_to_workbench: false,
            tectonic_preview_rgba: vec![0u8; IMPORT_PREVIEW_W * IMPORT_PREVIEW_H * 4],
            tectonic_preview_rev: 0,
            tectonic_preview_summary: String::new(),
            stellar_orrery_zoom: 1.0,
            stellar_orrery_pan: [0.0, 0.0],
            stellar_playing: false,
            stellar_speed_days_per_s: 14.0,
            pending_job: None,
            pending_climate_job: None,
            pending_compute_job: None,
            pending_io_job: None,
            progress_minimized: false,
            world_epoch: 1,
            status_message: "Welcome to Astride-Terranova — Create or open a world project."
                .to_owned(),
            status_is_error: false,
            show_unsaved_close_modal: false,
            allow_close_confirmed: false,
            steady_refresh: true,
            gpu_adapter_info,
        }
    }

    /// Returns true if the Workbench world, either Creator Map Editor, or active Creator setup holds unsaved progress.
    pub fn has_unsaved_progress(&self) -> bool {
        self.world.as_ref().is_some_and(|w| w.has_unsaved_changes)
            || self
                .creator_editor_world
                .as_ref()
                .is_some_and(|w| w.has_unsaved_changes)
            || self
                .creator_pixel_canvas
                .as_ref()
                .is_some_and(|c| c.has_unsaved_changes)
            || matches!(
                self.screen,
                AppScreen::CreateProject | AppScreen::CreatorMapEditor | AppScreen::StellarCreator
            )
    }

    /// Discards the staged Creator Map Editor canvas (e.g. when starting a fresh project or changing resolution).
    pub fn clear_creator_editor(&mut self) {
        self.creator_editor_world = None;
        self.creator_pixel_canvas = None;
        self.creator_editor_source = None;
        self.creator_editor_import_path = None;
    }

    /// Returns true if the staged Creator Map Editor holds live edits matching the currently chosen Creator source.
    pub fn has_matching_creator_edits(&self) -> bool {
        if self.creator_editor_world.is_none() && self.creator_pixel_canvas.is_none() {
            return false;
        }
        if self.creator_editor_source != Some(self.draft.source) {
            return false;
        }
        if self.draft.source == CreationSource::ImportMap
            && self.creator_editor_import_path != self.draft.import_path
        {
            return false;
        }
        true
    }

    /// Opens the Full-Screen Live 2D Creator Map Editor for Two-Tone, Heightmap, or Imported Maps!
    /// Uses true non-mesh `PixelMapCanvas` (up to 16384×8192 / L10) for Pixel Grid & Imported Maps,
    /// and Geodesic `WorldState` when Geodesic Mesh mode is selected.
    pub fn open_creator_map_editor(&mut self, force_reinit: bool) {
        let src = self.draft.source;
        let use_pixel_mode = src == CreationSource::ImportMap
            || matches!(
                self.draft.creator_res,
                CreatorCanvasResolution::PixelGrid(_, _)
            );

        let mut planet = self.draft.planet.clone();
        planet.clamp_valid();

        if use_pixel_mode {
            let want_dims = match (src, self.draft.creator_res) {
                (CreationSource::ImportMap, CreatorCanvasResolution::PixelGrid(pw, ph)) => {
                    Some((pw, ph))
                }
                (CreationSource::ImportMap, _) => None, // Preserve native image sharpness up to 16384x8192 (L10)!
                (_, CreatorCanvasResolution::PixelGrid(pw, ph)) => Some((pw, ph)),
                _ => Some((2048, 1024)),
            };

            let reuse = !force_reinit
                && self.has_matching_creator_edits()
                && self.creator_pixel_canvas.as_ref().is_some_and(|c| {
                    want_dims.map(|(w, h)| c.width == w && c.height == h).unwrap_or(true)
                });

            if reuse {
                if let Some(ref mut c) = self.creator_pixel_canvas {
                    c.mark_dirty();
                }
                self.screen = AppScreen::CreatorMapEditor;
                return;
            }

            let canvas = match src {
                CreationSource::CreateTwoTone => {
                    let (w, h) = want_dims.unwrap_or((1024, 512));
                    PixelMapCanvas::new_blank(w, h, true, &planet)
                }
                CreationSource::CreateHeightmap => {
                    let (w, h) = want_dims.unwrap_or((1024, 512));
                    PixelMapCanvas::new_blank(w, h, false, &planet)
                }
                CreationSource::ImportMap => {
                    let Some(ref path) = self.draft.import_path else {
                        self.set_status(
                            "Select an image file to import before opening the editor",
                            true,
                        );
                        return;
                    };
                    match PixelMapCanvas::from_imported_file(
                        path,
                        &self.draft.import_opts,
                        &planet,
                        want_dims,
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            self.set_status(e, true);
                            return;
                        }
                    }
                }
                CreationSource::GenerateFromScratch
                | CreationSource::OfficialEarth
                | CreationSource::AstrideSystem => {
                    let (w, h) = want_dims.unwrap_or((1024, 512));
                    let mut c = PixelMapCanvas::new_blank(w, h, false, &planet);
                    c.auto_sketch_continents(
                        self.draft.scratch_cfg.seed,
                        self.draft.scratch_cfg.land_fraction,
                        self.draft.scratch_cfg.continent_freq,
                        self.draft.scratch_cfg.mountain_ruggedness,
                        self.draft.scratch_cfg.two_tone_only,
                        &planet,
                    );
                    c
                }
            };

            let is_tt = canvas.two_tone_mode;
            self.creator_editor_world = None;
            self.creator_pixel_canvas = Some(canvas);
            self.creator_editor_source = Some(src);
            self.creator_editor_import_path = self.draft.import_path.clone();
            self.creator_editor_is_twotone = is_tt;
            self.screen = AppScreen::CreatorMapEditor;
            return;
        }

        // Geodesic Mesh live editor mode
        let want_lvl = match src {
            CreationSource::CreateTwoTone | CreationSource::CreateHeightmap => {
                self.draft.creator_res.live_edit_level()
            }
            CreationSource::ImportMap | CreationSource::OfficialEarth => {
                self.draft.mesh_level.clamp(5, 7)
            }
            CreationSource::GenerateFromScratch | CreationSource::AstrideSystem => 6,
        };

        let reuse = !force_reinit
            && self.has_matching_creator_edits()
            && self
                .creator_editor_world
                .as_ref()
                .is_some_and(|w| w.mesh.level == want_lvl);

        if reuse {
            if let Some(ref mut w) = self.creator_editor_world {
                w.planet = self.draft.planet.clone();
                w.orbit = self.draft.orbit.clone();
                w.relief_synth_cfg = self.draft.relief_synth_cfg.clone();
                w.coastline_opts = self.draft.coastline_opts.clone();
                w.mark_dirty();
            }
            self.screen = AppScreen::CreatorMapEditor;
            return;
        }

        let sea_lvl = planet.sea_level_m as f32;
        let mesh = GeodesicMesh::build(want_lvl);

        let (mut terrain, is_tt) = match src {
            CreationSource::CreateTwoTone => {
                let mut t = PlanetTerrain::new_ocean(&mesh, sea_lvl - 2800.0);
                t.two_tone_mode = true;
                (t, true)
            }
            CreationSource::CreateHeightmap => {
                let t = PlanetTerrain::new_ocean(&mesh, sea_lvl - 2800.0);
                (t, false)
            }
            CreationSource::ImportMap => {
                let Some(ref path) = self.draft.import_path else {
                    self.set_status("Select an image file to import before opening the editor", true);
                    return;
                };
                match import_map_to_terrain(path, &mesh, &planet, &self.draft.import_opts) {
                    Ok((t, _)) => {
                        let tt = t.two_tone_mode;
                        (t, tt)
                    }
                    Err(e) => {
                        self.set_status(e, true);
                        return;
                    }
                }
            }
            CreationSource::OfficialEarth => {
                match import_earth_preset_terrain(&mesh, &planet, Some(&self.draft.import_opts)) {
                    Ok((t, _)) => (t, false),
                    Err(e) => {
                        self.set_status(e, true);
                        return;
                    }
                }
            }
            CreationSource::GenerateFromScratch | CreationSource::AstrideSystem => {
                let t = generate_from_scratch(&mesh, &planet, &self.draft.scratch_cfg);
                let tt = t.two_tone_mode;
                (t, tt)
            }
        };
        if !planet.has_surface_liquid() {
            terrain.apply_dry_surface_mode();
        }
        terrain.ensure_relief_mask_len();
        segment_landmasses(&mesh, &planet, &mut terrain);

        let lut = mesh.build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
        let out = WorldBuildOutput {
            mesh,
            equirect_lut: lut,
            terrain,
            planet: planet.clone(),
            orbit: self.draft.orbit.clone(),
            star_system: None,
            secondary_worlds: Vec::new(),
            loaded_climate: None,
            loaded_climate_cfg: None,
            loaded_stations: None,
            simulation_mode: SimulationMode::FastInteractive,
            scratch_cfg: self.draft.scratch_cfg.clone(),
            coastline_opts: self.draft.coastline_opts.clone(),
            plate_gen_cfg: self.draft.plate_gen_cfg.clone(),
            tectonics: None,
            loaded_project_path: None,
            loaded_pipeline_stages: None,
            loaded_last_stage: None,
            status: String::new(),
        };
        let mut ed_world = WorldState::from_build(out);
        ed_world.relief_synth_cfg = self.draft.relief_synth_cfg.clone();
        ed_world.brush.kind = if is_tt {
            BrushKind::PaintLand
        } else {
            BrushKind::RaiseTerrain
        };
        ed_world.overlay = if is_tt {
            MapOverlay::ReliefMasks
        } else {
            MapOverlay::Elevation
        };
        ed_world.mark_dirty();

        self.creator_pixel_canvas = None;
        self.creator_editor_world = Some(ed_world);
        self.creator_editor_source = Some(src);
        self.creator_editor_import_path = self.draft.import_path.clone();
        self.creator_editor_is_twotone = is_tt;
        self.screen = AppScreen::CreatorMapEditor;
    }

    /// Opens the Full-Screen Stellar System Creator (enabling Star System mode automatically).
    pub fn open_stellar_creator(&mut self) {
        self.stellar_return_to_workbench = false;
        self.draft.use_star_system = true;
        // Ensure active body carries any edits made in Card 1
        let aid = self.draft.star_system.active_body_id;
        if let Some(b) = self.draft.star_system.body_mut(aid) {
            b.planet_params = self.draft.planet.clone();
            b.sync_body_from_planet_params();
        }
        self.stellar_selected_body_id = aid;
        self.screen = AppScreen::StellarCreator;
    }

    /// Opens the Full-Screen Stellar System Overview from the Workbench (`0. Planet & Rings`).
    pub fn open_stellar_from_workbench(&mut self) {
        if let Some(ref w) = self.world {
            let mut sys = w
                .star_system
                .clone()
                .unwrap_or_else(StarSystem::default);
            let aid = sys.active_body_id;
            if let Some(b) = sys.body_mut(aid) {
                b.planet_params = w.planet.clone();
                b.sync_body_from_planet_params();
            }
            self.draft.star_system = sys;
            self.draft.use_star_system = true;
            self.stellar_selected_body_id = aid;
            self.stellar_return_to_workbench = true;
            self.screen = AppScreen::StellarCreator;
        }
    }

    /// Returns from Full-Screen Stellar System Creator to either Workbench (syncing edits) or Project Setup.
    pub fn close_stellar_creator(&mut self) {
        if self.stellar_return_to_workbench {
            let sys = self.draft.star_system.clone();
            if let Some(ref mut w) = self.world {
                let aid = sys.active_body_id;
                let new_orbit = sys.build_orbital_system_for_body(aid);
                if let Some(b) = sys.body(aid) {
                    w.planet = b.planet_params.clone();
                }
                w.orbit = new_orbit;
                w.star_system = Some(sys);
                w.solar_profile_dirty = true;
                w.mark_dirty();
            }
            self.stellar_return_to_workbench = false;
            self.screen = AppScreen::Workbench;
        } else {
            self.screen = AppScreen::CreateProject;
        }
    }

    /// Generates a fast L5 preview of Tectonic Genesis (`SimulateFromScratch`) right inside Creator
    /// Step 6 so the user can iterate seeds, plate count, and drift duration before creating the world!
    pub fn generate_tectonic_creator_preview(&mut self) {
        let t0 = std::time::Instant::now();
        let mesh = GeodesicMesh::build(5);
        let planet = self.draft.planet.clone();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -3200.0);
        let mut tec = TectonicState::init_from_scratch(
            &mesh,
            &planet,
            &mut terrain,
            self.draft.plate_gen_cfg.clone(),
        );
        let target_ma = self.draft.tectonic_spinup_ma.clamp(0.0, 200.0);
        let mut elapsed_ma = 0.0_f32;
        while elapsed_ma + 0.25 < target_ma {
            let dt = (target_ma - elapsed_ma).min(5.0);
            tec.step_ma(&mesh, &planet, &mut terrain, dt);
            elapsed_ma += dt;
        }

        let sea = planet.sea_level_m as f32;
        let min_dry = planet.min_dry_land_m as f32;
        let max_el = planet.max_elevation_m as f32;
        let min_bath = planet.min_bathymetry_m as f32;
        let tint = planet.liquid_cycle.properties.liquid_color;
        let lut = mesh.build_equirect_lut(IMPORT_PREVIEW_W, IMPORT_PREVIEW_H);
        let mut rgba = vec![0u8; IMPORT_PREVIEW_W * IMPORT_PREVIEW_H * 4];
        for (px, entry) in lut.entries.iter().enumerate() {
            let e = lut.sample_f32(&terrain.elevation_m, px);
            let is_l = terrain.land_mask[entry.nearest as usize];
            let rgb = terranova_format::hypsometric_rgb(
                e, is_l, sea, min_dry, min_bath, max_el, tint, false,
            );
            let o = px * 4;
            rgba[o] = rgb[0];
            rgba[o + 1] = rgb[1];
            rgba[o + 2] = rgb[2];
            rgba[o + 3] = 255;
        }
        let land_pct = terrain.land_area_fraction(&mesh) * 100.0;
        self.tectonic_preview_rgba = rgba;
        self.tectonic_preview_rev = next_global_tex_rev();
        self.tectonic_preview_summary = format!(
            "L5 Preview ({:.0} ms) • {:.0} Ma • {} plates • {} landmasses • {:.1}% land",
            t0.elapsed().as_secs_f32() * 1000.0,
            tec.time_ma,
            tec.plates.len(),
            terrain.landmasses.len(),
            land_pct
        );
    }

    /// Launches an async background job to load a saved `.tnpx` Pixel Map Editor draft
    /// from the Start Screen, Creator Card 4, or Pixel Editor and opens it directly in the editor.
    pub fn start_load_pixel_draft(&mut self, path: PathBuf) {
        let planet_c = self.draft.planet.clone();
        self.start_io_job(
            "Loading Pixel Map Draft (.tnpx)...".to_owned(),
            Box::new(move || {
                let loaded = crate::pixel_canvas::PixelMapCanvas::load_draft_file(&path, &planet_c)?;
                Ok(IoJobResult::LoadedPixelDraft {
                    canvas: loaded,
                    status: format!("Loaded pixel draft '{}'", path.display()),
                })
            }),
        );
    }

    pub fn is_busy(&self) -> bool {
        self.pending_job.is_some()
            || self.pending_climate_job.is_some()
            || self.pending_compute_job.is_some()
            || self.pending_io_job.is_some()
    }

    /// Returns a unified live progress snapshot for both the minimizable center modal and the
    /// compact top-bar progress bar next to the Pipeline LED strip.
    pub fn active_progress_summary(&self) -> Option<ActiveProgressSnapshot> {
        if let Some(ref clim) = self.pending_climate_job {
            let active_stage = clim.stage_progress.active_stage();
            let detail_override = clim.stage_progress.detail();
            let elapsed = clim.started_at.elapsed().as_secs_f32();
            let cancelling = clim.progress.is_cancelled();
            let frac = if active_stage == Some(PipelineStage::Climate) || active_stage.is_none() {
                clim.progress.fraction()
            } else {
                clim.stage_progress.fraction()
            };
            let detail = if cancelling {
                "Stopping cleanly...".to_owned()
            } else if !detail_override.is_empty() && active_stage != Some(PipelineStage::Climate) {
                format!("{detail_override}  •  {elapsed:.1}s")
            } else {
                let rec = clim
                    .progress
                    .recording_phase
                    .load(std::sync::atomic::Ordering::Relaxed);
                let cur_day = clim
                    .progress
                    .current_day_x10
                    .load(std::sync::atomic::Ordering::Relaxed)
                    as f32
                    * 0.1;
                let fw = clim
                    .progress
                    .frames_written
                    .load(std::sync::atomic::Ordering::Relaxed);
                let ft = clim
                    .progress
                    .frames_total
                    .load(std::sync::atomic::Ordering::Relaxed);
                let phase_lbl = if rec {
                    "Recording Climate Frames"
                } else {
                    "5-Layer GCM Spin-Up"
                };
                format!("{phase_lbl}  •  Day {cur_day:.1}  •  Frames {fw}/{ft}  •  {elapsed:.1}s")
            };
            return Some(ActiveProgressSnapshot {
                title: clim.label.clone(),
                detail,
                fraction: Some(frac.clamp(0.0, 1.0)),
                active_stage,
                can_cancel: true,
                cancelling,
                elapsed_secs: elapsed,
            });
        }
        if let Some(ref comp) = self.pending_compute_job {
            let elapsed = comp.started_at.elapsed().as_secs_f32();
            let frac = comp.progress.fraction();
            let det = comp.progress.detail();
            let detail = if det.is_empty() {
                format!("Computing...  •  {elapsed:.1}s")
            } else {
                format!("{det}  •  {elapsed:.1}s")
            };
            return Some(ActiveProgressSnapshot {
                title: comp.label.clone(),
                detail,
                fraction: Some(frac.clamp(0.0, 1.0)),
                active_stage: comp.progress.active_stage(),
                can_cancel: false,
                cancelling: false,
                elapsed_secs: elapsed,
            });
        }
        if let Some(ref io) = self.pending_io_job {
            let elapsed = io.started_at.elapsed().as_secs_f32();
            return Some(ActiveProgressSnapshot {
                title: io.label.clone(),
                detail: format!("Working...  ({elapsed:.1}s)"),
                fraction: None,
                active_stage: None,
                can_cancel: false,
                cancelling: false,
                elapsed_secs: elapsed,
            });
        }
        if let Some(ref build) = self.pending_job {
            return Some(ActiveProgressSnapshot {
                title: build.label.clone(),
                detail: "Building world mesh on background threads...".to_owned(),
                fraction: None,
                active_stage: None,
                can_cancel: false,
                cancelling: false,
                elapsed_secs: 0.0,
            });
        }
        None
    }

    pub fn cancel_active_job(&mut self) {
        if let Some(ref clim) = self.pending_climate_job {
            clim.progress.request_cancel();
        }
    }

    /// Launches a non-blocking background computation job with live progress and LED tracking.
    pub fn start_compute_job(
        &mut self,
        label: impl Into<String>,
        initial_stage: Option<PipelineStage>,
        initial_detail: impl Into<String>,
        work: Box<dyn FnOnce(Arc<JobProgress>) -> Result<ComputeJobResult, String> + Send>,
    ) {
        if self.is_busy() {
            self.set_status("Another background task is already running...", true);
            return;
        }
        let expected_cells = self
            .world
            .as_ref()
            .map(|w| w.mesh.cell_count())
            .unwrap_or(0);
        let world_epoch = self.world_epoch;
        let label = label.into();
        let progress = JobProgress::new(initial_stage, initial_detail);
        let worker_prog = progress.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let res = work(worker_prog);
            let _ = tx.send(res);
        });
        self.pending_compute_job = Some(PendingComputeJob {
            label,
            progress,
            started_at: std::time::Instant::now(),
            world_epoch,
            expected_cells,
            rx,
        });
    }

    /// Polls any active background compute job and applies its result cleanly on the UI thread.
    pub fn poll_pending_compute_job(&mut self) -> bool {
        let Some(ref job) = self.pending_compute_job else {
            return false;
        };
        let job_epoch = job.world_epoch;
        let job_expected_cells = job.expected_cells;
        match job.rx.try_recv() {
            Ok(Ok(res)) => {
                self.pending_compute_job = None;
                let world_matches = job_epoch == self.world_epoch
                    && self
                        .world
                        .as_ref()
                        .is_some_and(|w| w.mesh.cell_count() == job_expected_cells);
                if !world_matches {
                    self.set_status(
                        "Discarded finished calculation from previous world/mesh.".to_owned(),
                        false,
                    );
                    return true;
                }
                let mut status_out = String::new();
                if let Some(ref mut w) = self.world {
                    match res {
                        ComputeJobResult::TerrainUpdate {
                            terrain,
                            push_undo,
                            clear_tectonics,
                            clear_m5,
                            invalidate_from,
                            overlay,
                            status,
                        } => {
                            if push_undo {
                                w.push_undo_snapshot();
                            }
                            w.terrain = terrain;
                            if clear_tectonics {
                                w.tectonics = None;
                            }
                            if clear_m5 {
                                w.clear_derived_m5_layers();
                            } else if let Some(stage) = invalidate_from {
                                w.invalidate_downstream_from(stage);
                            }
                            if let Some(ov) = overlay {
                                w.overlay = ov;
                            }
                            w.selected_landmass_id = None;
                            w.resegment_and_mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::Landmasses {
                            landmass_ids,
                            landmasses,
                            status,
                        } => {
                            w.terrain.landmass_id = landmass_ids;
                            w.terrain.landmasses = landmasses;
                            w.mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::TectonicsUpdate {
                            terrain,
                            tectonics,
                            push_undo,
                            invalidate_geology,
                            overlay,
                            status,
                        } => {
                            if push_undo {
                                w.push_undo_snapshot();
                            }
                            if let Some(t) = terrain {
                                w.terrain = t;
                                w.resegment_and_mark_dirty();
                            } else {
                                w.mark_dirty();
                            }
                            w.tectonics = Some(tectonics);
                            if invalidate_geology {
                                w.invalidate_downstream_from(PipelineStage::Geology);
                            }
                            if let Some(ov) = overlay {
                                w.overlay = ov;
                            }
                            status_out = status;
                        }
                        ComputeJobResult::Geology {
                            geology,
                            overlay,
                            status,
                        } => {
                            w.geology = Some(geology);
                            w.mark_stage_completed(PipelineStage::Geology);
                            if let Some(ov) = overlay {
                                w.overlay = ov;
                            }
                            w.mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::Hydrology {
                            hydrology,
                            refreshed_geology,
                            status,
                        } => {
                            w.hydrology = Some(hydrology);
                            w.show_rivers_and_lakes = true;
                            if let Some(geo) = refreshed_geology {
                                w.geology = Some(geo);
                            }
                            w.mark_stage_completed(PipelineStage::Hydrology);
                            w.overlay = MapOverlay::RiversAndLakes;
                            w.mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::Cryosphere { cryosphere, status } => {
                            w.cryosphere = Some(cryosphere);
                            w.mark_stage_completed(PipelineStage::Cryosphere);
                            w.overlay = MapOverlay::GlaciersAndSeaIce;
                            w.mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::Biomes { biome_map, status } => {
                            w.biome_map = Some(biome_map);
                            w.mark_stage_completed(PipelineStage::Biomes);
                            w.overlay = MapOverlay::Biomes;
                            w.mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::Food { food, status } => {
                            let is_water = food.is_water_world;
                            w.food = Some(food);
                            w.mark_stage_completed(PipelineStage::Food);
                            if is_water
                                && !matches!(
                                    w.overlay,
                                    MapOverlay::SoilFertility
                                        | MapOverlay::FarmlandSuitability
                                        | MapOverlay::StapleFoods
                                        | MapOverlay::PrimaryLifestyles
                                        | MapOverlay::PopulationCapacity
                                )
                            {
                                w.overlay = MapOverlay::FarmlandSuitability;
                            }
                            w.mark_dirty();
                            status_out = status;
                        }
                        ComputeJobResult::HydrologyToFoodCascade {
                            hydrology,
                            cryosphere,
                            biome_map,
                            refreshed_geology,
                            food,
                            status,
                        } => {
                            let is_water = food.is_water_world;
                            w.hydrology = Some(hydrology);
                            w.show_rivers_and_lakes = true;
                            w.cryosphere = Some(cryosphere);
                            w.biome_map = Some(biome_map);
                            if let Some(geo) = refreshed_geology {
                                w.geology = Some(geo);
                            }
                            w.food = Some(food);
                            w.mark_stage_completed(PipelineStage::Hydrology);
                            w.mark_stage_completed(PipelineStage::Cryosphere);
                            w.mark_stage_completed(PipelineStage::Biomes);
                            w.mark_stage_completed(PipelineStage::Food);
                            w.overlay = if is_water {
                                MapOverlay::FarmlandSuitability
                            } else {
                                MapOverlay::Biomes
                            };
                            w.mark_dirty();
                            status_out = status;
                        }
                    }
                }
                self.set_status(status_out, false);
                true
            }
            Ok(Err(err)) => {
                self.pending_compute_job = None;
                self.set_status(err, true);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.pending_compute_job = None;
                self.set_status("Background calculation worker exited unexpectedly".to_owned(), true);
                true
            }
        }
    }

    /// Async Surface Geology solver (lights up Geo LED Purple).
    pub fn start_geology_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let terrain = w.terrain.clone();
        let climate = w.annual_climate.clone();
        let hydro = w.hydrology.clone();
        let cryo = w.cryosphere.clone();
        let tec_clone = w.tectonics.clone();
        let cfg = w.geology_cfg.clone();
        let cur_ov = w.overlay;
        self.start_compute_job(
            "Solving Surface Geology & Mineral Districts...",
            Some(PipelineStage::Geology),
            "Classifying 14 bedrock lithologies & 15 mineral deposits...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.18, Some(PipelineStage::Geology), "Extracting tectonic & terrain inputs...");
                let (bk_u8, hs_units): (Vec<u8>, Vec<DVec3>) = if let Some(ref tec) = tec_clone {
                    (
                        tec.boundary_kind.iter().map(|&b| b as u8).collect(),
                        tec.hotspots.iter().filter(|h| h.enabled).map(|h| h.pos_unit).collect(),
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let hints = tec_clone.as_ref().map(|tec| GeologyTectonicHints {
                    boundary_kind_u8: &bk_u8,
                    boundary_stress: &tec.boundary_stress,
                    crust_thickness_km: &tec.crust_thickness_km,
                    crust_age_ma: &tec.crust_age_ma,
                    hotspot_units: &hs_units,
                });
                prog.set(0.45, Some(PipelineStage::Geology), "Solving lithology, hardness & mineral districts...");
                let geo = solve_geology(
                    &mesh,
                    &planet,
                    &terrain,
                    climate.as_ref(),
                    hydro.as_ref(),
                    cryo.as_ref(),
                    hints.as_ref(),
                    &cfg,
                );
                prog.set(1.0, Some(PipelineStage::Geology), "Surface Geology complete");
                let status = format!(
                    "Surface Geology solved in {:.2}s — {} named mineral districts | {} cells classified",
                    t0.elapsed().as_secs_f32(),
                    geo.districts.len(),
                    geo.rock_class.len(),
                );
                let overlay = if !matches!(
                    cur_ov,
                    MapOverlay::SurfaceGeology | MapOverlay::MineralResources
                ) {
                    Some(MapOverlay::SurfaceGeology)
                } else {
                    None
                };
                Ok(ComputeJobResult::Geology {
                    geology: geo,
                    overlay,
                    status,
                })
            }),
        );
    }

    /// Async Lithology Relief Feedback pass.
    pub fn start_lithology_feedback_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(geo) = w.geology.clone() else {
            self.set_status("Run Surface Geology first before applying lithology relief feedback.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let strength = w.geology_cfg.lithology_feedback_strength;
        self.start_compute_job(
            "Applying Lithology Relief Feedback...",
            Some(PipelineStage::Geology),
            "Sculpting differential bedrock erosion & karst relief...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.35, Some(PipelineStage::Geology), "Applying hardness & solubility relief...");
                apply_lithology_relief_feedback(
                    &mesh,
                    &planet,
                    &mut terrain,
                    &geo.hardness,
                    &geo.solubility,
                    strength,
                    true,
                );
                prog.set(1.0, Some(PipelineStage::Geology), "Lithology feedback complete");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: false,
                    clear_m5: false,
                    invalidate_from: Some(PipelineStage::Climate),
                    overlay: None,
                    status: format!(
                        "Lithology relief feedback applied in {:.2}s (strength {strength:.2}; Ctrl+Z to undo)",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Geology-Coupled Hydrology solver (+ automatic Geology river placer refresh).
    pub fn start_hydrology_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(climate) = w.annual_climate.clone() else {
            self.set_status("Simulate a full planetary year of Climate & Weather first.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let terrain = w.terrain.clone();
        let geo = w.geology.clone();
        let hydro_cfg = w.hydrology_cfg.clone();
        let geo_cfg = w.geology_cfg.clone();
        let tec_clone = w.tectonics.clone();
        let cryo = w.cryosphere.clone();
        self.start_compute_job(
            "Solving Geology-Coupled Hydrology (Rivers & Lakes)...",
            Some(PipelineStage::Hydrology),
            "Running priority-flood depression fill & flow routing...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.25, Some(PipelineStage::Hydrology), "Routing drainage basins, rivers & lakes...");
                let hy = solve_hydrology_with_geology(
                    &mesh,
                    &planet,
                    &terrain,
                    &climate,
                    geo.as_ref(),
                    &hydro_cfg,
                );
                let refreshed_geology = if geo.is_some() {
                    prog.set(0.78, Some(PipelineStage::Hydrology), "Refreshing downstream alluvial river placers...");
                    let (bk_u8, hs_units): (Vec<u8>, Vec<DVec3>) = if let Some(ref tec) = tec_clone {
                        (
                            tec.boundary_kind.iter().map(|&b| b as u8).collect(),
                            tec.hotspots.iter().filter(|h| h.enabled).map(|h| h.pos_unit).collect(),
                        )
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let hints = tec_clone.as_ref().map(|tec| GeologyTectonicHints {
                        boundary_kind_u8: &bk_u8,
                        boundary_stress: &tec.boundary_stress,
                        crust_thickness_km: &tec.crust_thickness_km,
                        crust_age_ma: &tec.crust_age_ma,
                        hotspot_units: &hs_units,
                    });
                    Some(solve_geology(
                        &mesh,
                        &planet,
                        &terrain,
                        Some(&climate),
                        Some(&hy),
                        cryo.as_ref(),
                        hints.as_ref(),
                        &geo_cfg,
                    ))
                } else {
                    None
                };
                prog.set(1.0, Some(PipelineStage::Hydrology), "Hydrology complete");
                let status = format!(
                    "Hydrology solved in {:.2}s — {} lakes ({} fresh / {} saline), {} basins, max Strahler order {}, peak {:.0} m³/s",
                    t0.elapsed().as_secs_f32(),
                    hy.lakes.len(),
                    hy.freshwater_lake_count,
                    hy.saline_lake_count,
                    hy.ocean_basin_count + hy.endorheic_basin_count,
                    hy.max_strahler,
                    hy.max_discharge_m3s,
                );
                Ok(ComputeJobResult::Hydrology {
                    hydrology: hy,
                    refreshed_geology,
                    status,
                })
            }),
        );
    }

    /// Async River Valley Carving.
    pub fn start_carve_rivers_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(climate) = w.annual_climate.clone() else {
            self.set_status("Simulate a Full-Year Climate first.", true);
            return;
        };
        let Some(hydro) = w.hydrology.clone() else {
            self.set_status("Solve Hydrology first before carving river valleys.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let hydro_cfg = w.hydrology_cfg.clone();
        self.start_compute_job(
            "Carving River Valleys...",
            Some(PipelineStage::Hydrology),
            "Incising fluvial channels into terrain...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, Some(PipelineStage::Hydrology), "Carving river valleys & refreshing lakes...");
                let refreshed = carve_river_valleys(
                    &mesh,
                    &planet,
                    &mut terrain,
                    &climate,
                    &hydro,
                    &hydro_cfg,
                );
                prog.set(1.0, Some(PipelineStage::Hydrology), "River carving complete");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: false,
                    clear_m5: false,
                    invalidate_from: Some(PipelineStage::Cryosphere),
                    overlay: None,
                    status: format!(
                        "Carved river valleys (up to {:.0} m, {} lakes) in {:.2}s",
                        hydro_cfg.valley_carve_depth_m,
                        refreshed.lakes.len(),
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async SIA Cryosphere solver.
    pub fn start_cryosphere_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(climate) = w.annual_climate.clone() else {
            self.set_status("Simulate a full planetary year of Climate & Weather first.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let terrain = w.terrain.clone();
        let cryo_cfg = w.cryosphere_cfg.clone();
        self.start_compute_job(
            "Solving SIA Cryosphere (Glaciers & Sea Ice)...",
            Some(PipelineStage::Cryosphere),
            "Integrating Shallow Ice Approximation & glacial mass balance...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.35, Some(PipelineStage::Cryosphere), "Solving continental ice sheets & alpine glaciers...");
                let cr = solve_cryosphere(&mesh, &planet, &terrain, &climate, &cryo_cfg);
                prog.set(1.0, Some(PipelineStage::Cryosphere), "Cryosphere complete");
                let status = format!(
                    "Cryosphere solved in {:.2}s — Land Ice {:.2}M km³ (max {:.0} m, {:.1}% land), Sea Ice {:.1}%, Eustatic {:+.1} m",
                    t0.elapsed().as_secs_f32(),
                    cr.total_land_ice_volume_km3 / 1e6,
                    cr.max_ice_thickness_m,
                    cr.glaciated_land_fraction * 100.0,
                    cr.perennial_sea_ice_fraction * 100.0,
                    cr.sea_level_drawdown_m,
                );
                Ok(ComputeJobResult::Cryosphere {
                    cryosphere: cr,
                    status,
                })
            }),
        );
    }

    /// Async Climate-Coupled Fluvial & Glacial Erosion.
    pub fn start_climate_erosion_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(climate) = w.annual_climate.clone() else {
            self.set_status("Simulate a full planetary year of Climate & Weather first.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let hydro = w.hydrology.clone();
        let cryo = w.cryosphere.clone();
        let erosion_cfg = w.climate_erosion_cfg.clone();
        self.start_compute_job(
            "Applying Climate-Coupled Fluvial & Glacial Erosion...",
            Some(PipelineStage::Cryosphere),
            "Integrating rainfall runoff & glacial U-valley incision...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.30, Some(PipelineStage::Cryosphere), "Sampling annual rainfall onto terrain mesh...");
                let n = mesh.cell_count();
                let annual_precip_world: Vec<f32> = if climate.annual_precip_mm.len() == n {
                    climate.annual_precip_mm.clone()
                } else {
                    (0..n)
                        .map(|i| {
                            let sc = climate.sim_mesh.locate_cell(mesh.pos_dvec3(i));
                            climate.annual_precip_mm[sc]
                        })
                        .collect()
                };
                let empty_vec = vec![0.0_f32; n];
                let q_slice: &[f32] = hydro
                    .as_ref()
                    .filter(|h| h.discharge_m3s.len() == n)
                    .map(|h| h.discharge_m3s.as_slice())
                    .unwrap_or(&empty_vec);
                let ice_slice: &[f32] = cryo
                    .as_ref()
                    .filter(|c| c.ice_flux_m2_yr.len() == n)
                    .map(|c| c.ice_flux_m2_yr.as_slice())
                    .unwrap_or(&empty_vec);
                prog.set(0.60, Some(PipelineStage::Cryosphere), "Applying fluvial, glacial & talus erosion...");
                apply_climate_coupled_erosion(
                    &mesh,
                    &planet,
                    &mut terrain,
                    &annual_precip_world,
                    q_slice,
                    ice_slice,
                    &erosion_cfg,
                );
                prog.set(1.0, Some(PipelineStage::Cryosphere), "Climate erosion complete");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: false,
                    clear_m5: false,
                    invalidate_from: Some(PipelineStage::Geology),
                    overlay: None,
                    status: format!(
                        "Applied climate-coupled erosion ({} passes) in {:.2}s",
                        erosion_cfg.iterations,
                        t0.elapsed().as_secs_f32(),
                    ),
                })
            }),
        );
    }

    /// Async Biome Classification.
    pub fn start_classify_biomes_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(climate) = w.annual_climate.clone() else {
            self.set_status("Simulate a full planetary year of Climate & Weather first.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let terrain = w.terrain.clone();
        let hydro = w.hydrology.clone();
        let cryo = w.cryosphere.clone();
        let custom_biomes = w.climate_cfg.custom_biomes.clone();
        let smooth_passes = w.biome_smooth_passes;
        self.start_compute_job(
            "Classifying Physical & Custom Biomes...",
            Some(PipelineStage::Biomes),
            "Evaluating Whittaker/Köppen envelopes & smoothing transitions...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, Some(PipelineStage::Biomes), "Classifying biomes...");
                let bm = classify_biomes_with_smoothing(
                    &mesh,
                    &planet,
                    &terrain,
                    &climate,
                    hydro.as_ref(),
                    cryo.as_ref(),
                    &custom_biomes,
                    smooth_passes,
                );
                prog.set(1.0, Some(PipelineStage::Biomes), "Biomes classified");
                let status = format!(
                    "Classified {} biomes in {:.2}s",
                    bm.coverage_summary.len(),
                    t0.elapsed().as_secs_f32()
                );
                Ok(ComputeJobResult::Biomes {
                    biome_map: bm,
                    status,
                })
            }),
        );
    }

    /// Async Soils, Food & Habitability solver.
    pub fn start_food_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let terrain = w.terrain.clone();
        let climate = w.annual_climate.clone();
        let hydro = w.hydrology.clone();
        let cryo = w.cryosphere.clone();
        let geo = w.geology.clone();
        let cfg = w.food_cfg;
        self.start_compute_job(
            "Solving Soils, Staples & Habitability...",
            Some(PipelineStage::Food),
            "Computing 11 soils, 8 staple crops & carrying capacity...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, Some(PipelineStage::Food), "Solving soils, crops & habitability...");
                let fd = solve_food(
                    &mesh,
                    &planet,
                    &terrain,
                    climate.as_ref(),
                    hydro.as_ref(),
                    cryo.as_ref(),
                    geo.as_ref(),
                    &cfg,
                );
                prog.set(1.0, Some(PipelineStage::Food), "Food & Habitability complete");
                let status = if let Some(ref reason) = fd.unavailable_reason {
                    format!("Food / Agriculture unavailable: {reason}")
                } else {
                    format!(
                        "Food & Habitability solved in {:.2}s — {:.1}% arable | Est. capacity {:.1}M people",
                        t0.elapsed().as_secs_f32(),
                        fd.arable_land_fraction * 100.0,
                        fd.total_people / 1_000_000.0,
                    )
                };
                Ok(ComputeJobResult::Food { food: fd, status })
            }),
        );
    }

    /// Async Forward Cascade starting at **Hydrology → Cryosphere → Biomes → Placer Refresh → Food**
    /// (reusing existing Surface Geology & Annual Climate!).
    pub fn start_pipeline_from_hydrology(&mut self) {
        let Some(ref w) = self.world else { return };
        let Some(climate) = w.annual_climate.clone() else {
            self.set_status("Simulate a full planetary year of Climate & Weather first.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let terrain = w.terrain.clone();
        let geo = w.geology.clone();
        let hydro_cfg = w.hydrology_cfg.clone();
        let cryo_cfg = w.cryosphere_cfg.clone();
        let geo_cfg = w.geology_cfg.clone();
        let food_cfg = w.food_cfg;
        let tec_clone = w.tectonics.clone();
        let custom_biomes = w.climate_cfg.custom_biomes.clone();
        let biome_smooth = w.biome_smooth_passes;
        self.start_compute_job(
            "Cascade Pipeline (Hydrology → Cryo → Biomes → Food)...",
            Some(PipelineStage::Hydrology),
            "Pass 1/4: Solving Geology-Coupled Hydrology...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.15, Some(PipelineStage::Hydrology), "Pass 1/4: Solving Geology-Coupled Hydrology...");
                let hy = solve_hydrology_with_geology(
                    &mesh,
                    &planet,
                    &terrain,
                    &climate,
                    geo.as_ref(),
                    &hydro_cfg,
                );
                prog.set(0.45, Some(PipelineStage::Cryosphere), "Pass 2/4: Solving SIA Cryosphere...");
                let cr = solve_cryosphere(&mesh, &planet, &terrain, &climate, &cryo_cfg);
                prog.set(0.68, Some(PipelineStage::Biomes), "Pass 3/4: Classifying Biomes...");
                let bm = classify_biomes_with_smoothing(
                    &mesh,
                    &planet,
                    &terrain,
                    &climate,
                    Some(&hy),
                    Some(&cr),
                    &custom_biomes,
                    biome_smooth,
                );
                let refreshed_geo = if geo.is_some() {
                    prog.set(0.80, Some(PipelineStage::Geology), "Refreshing Downstream Alluvial River Placers...");
                    let (bk_u8, hs_units): (Vec<u8>, Vec<DVec3>) = if let Some(ref tec) = tec_clone {
                        (
                            tec.boundary_kind.iter().map(|&b| b as u8).collect(),
                            tec.hotspots.iter().filter(|h| h.enabled).map(|h| h.pos_unit).collect(),
                        )
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let hints = tec_clone.as_ref().map(|tec| GeologyTectonicHints {
                        boundary_kind_u8: &bk_u8,
                        boundary_stress: &tec.boundary_stress,
                        crust_thickness_km: &tec.crust_thickness_km,
                        crust_age_ma: &tec.crust_age_ma,
                        hotspot_units: &hs_units,
                    });
                    Some(solve_geology(
                        &mesh,
                        &planet,
                        &terrain,
                        Some(&climate),
                        Some(&hy),
                        Some(&cr),
                        hints.as_ref(),
                        &geo_cfg,
                    ))
                } else {
                    None
                };
                prog.set(0.90, Some(PipelineStage::Food), "Pass 4/4: Solving Soils, Staples & Habitability...");
                let geo_ref = refreshed_geo.as_ref().or(geo.as_ref());
                let fd = solve_food(
                    &mesh,
                    &planet,
                    &terrain,
                    Some(&climate),
                    Some(&hy),
                    Some(&cr),
                    geo_ref,
                    &food_cfg,
                );
                prog.set(1.0, Some(PipelineStage::Food), "Hydrology → Food cascade complete");
                let status = format!(
                    "Hydrology → Food simulated in {:.2}s — {} lakes | Ice {:.1}M km³ | {} biomes | Capacity {:.1}M",
                    t0.elapsed().as_secs_f32(),
                    hy.lakes.len(),
                    cr.total_land_ice_volume_km3 / 1e6,
                    bm.coverage_summary.len(),
                    fd.total_people / 1_000_000.0,
                );
                Ok(ComputeJobResult::HydrologyToFoodCascade {
                    hydrology: hy,
                    cryosphere: cr,
                    biome_map: bm,
                    refreshed_geology: refreshed_geo,
                    food: fd,
                    status,
                })
            }),
        );
    }

    /// Async procedural terrain regeneration (`1. Terrain`).
    pub fn start_regenerate_terrain_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let cfg = w.scratch_cfg.clone();
        let mode_lbl = cfg.mode.label().to_owned();
        let seed = cfg.seed;
        self.start_compute_job(
            format!("Regenerating Planet Terrain ({mode_lbl})..."),
            None,
            "Synthesizing continents, mountain belts & ocean basins...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.35, None, "Generating procedural planet heightmap...");
                let mut terrain = generate_from_scratch(&mesh, &planet, &cfg);
                if !planet.has_surface_liquid() {
                    terrain.apply_dry_surface_mode();
                }
                prog.set(1.0, None, "Terrain generated");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: true,
                    clear_m5: true,
                    invalidate_from: None,
                    overlay: Some(MapOverlay::Elevation),
                    status: format!(
                        "Regenerated planet ({mode_lbl}, seed {seed}) in {:.2}s",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Non-Tectonic Geological Relief Synthesis from Masks (`1. Terrain`).
    pub fn start_relief_synthesis_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let cfg = w.relief_synth_cfg.clone();
        self.start_compute_job(
            "Synthesizing Geological Terrain from Relief Masks...",
            None,
            "Building fold ridges, plateaus & analytical river valleys...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.35, None, "Synthesizing multi-scale geological relief...");
                synthesize_nontectonic_terrain_from_masks(&mesh, &planet, &mut terrain, &cfg);
                prog.set(1.0, None, "Relief synthesis complete");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: false,
                    clear_m5: false,
                    invalidate_from: Some(PipelineStage::Geology),
                    overlay: Some(MapOverlay::Elevation),
                    status: format!(
                        "Synthesized non-tectonic elevation from Two-Tone mask & painted relief bands ({:.2}s)",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Backward Tectonics inference from Relief Masks (`1. Terrain`).
    pub fn start_backward_tectonics_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let plate_cfg = w.plate_gen_cfg.clone();
        self.start_compute_job(
            "Inferring Backward Tectonics from Relief Masks...",
            None,
            "Solving plate boundaries & Euler poles from relief...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, None, "Computing Dijkstra plate sutures & Euler poles...");
                let tec = infer_tectonics_from_relief_masks(
                    &mesh,
                    &planet,
                    &mut terrain,
                    plate_cfg,
                );
                prog.set(1.0, None, "Backward tectonics complete");
                let n_plates = tec.plates.len();
                Ok(ComputeJobResult::TectonicsUpdate {
                    terrain: Some(terrain),
                    tectonics: tec,
                    push_undo: true,
                    invalidate_geology: true,
                    overlay: Some(MapOverlay::TectonicPlates),
                    status: format!(
                        "Inferred {n_plates} tectonic plates from relief masks in {:.2}s",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Coastline Naturalizer & Shoreline Relief (`1. Terrain`).
    pub fn start_coastline_ops_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let opts = w.coastline_opts.clone();
        self.start_compute_job(
            "Applying Coastline Naturalizer & Shoreline Relief...",
            None,
            "Smoothing coastlines, fractal bays & coastal shelves...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, None, "Processing coastline distance field & fractal relief...");
                apply_coastline_processing(&mesh, &planet, &mut terrain, &opts);
                prog.set(1.0, None, "Coastline operations complete");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: false,
                    clear_m5: false,
                    invalidate_from: Some(PipelineStage::Geology),
                    overlay: None,
                    status: format!(
                        "Coastline smoothing/naturalizer & shoreline relief applied in {:.2}s",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Landmass Segmentation (`1. Terrain`).
    #[allow(dead_code)]
    pub fn start_resegment_landmasses_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        self.start_compute_job(
            "Segmenting Continents & Islands...",
            None,
            "Finding connected landmasses...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.45, None, "Running connected-component landmass segmentation...");
                segment_landmasses(&mesh, &planet, &mut terrain);
                let count = terrain.landmasses.len();
                prog.set(1.0, None, "Landmass segmentation complete");
                Ok(ComputeJobResult::Landmasses {
                    landmass_ids: terrain.landmass_id,
                    landmasses: terrain.landmasses,
                    status: format!(
                        "Segmented {count} landmasses in {:.2}s",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Tectonic Plate Partitioning (`2. Tectonics`).
    pub fn start_partition_plates_job(&mut self, from_scratch: bool) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let cfg = w.plate_gen_cfg.clone();
        let label = if from_scratch {
            "Partitioning Plates from Scratch..."
        } else {
            "Fitting Tectonic Plates onto Current Terrain..."
        };
        self.start_compute_job(
            label,
            None,
            "Generating spherical tectonic plates & boundaries...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, None, "Partitioning spherical plates & kinematics...");
                let tec = if from_scratch {
                    TectonicState::init_from_scratch(&mesh, &planet, &mut terrain, cfg)
                } else {
                    TectonicState::init_on_prebased_terrain(&mesh, &planet, &mut terrain, cfg)
                };
                let n = tec.plates.len();
                prog.set(1.0, None, "Plate partitioning complete");
                Ok(ComputeJobResult::TectonicsUpdate {
                    terrain: Some(terrain),
                    tectonics: tec,
                    push_undo: true,
                    invalidate_geology: true,
                    overlay: Some(MapOverlay::TectonicPlates),
                    status: format!(
                        "Partitioned {n} tectonic plates in {:.2}s",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Tectonic Drift stepping (`2. Tectonics`, +1 / +5 steps).
    pub fn start_step_tectonics_job(&mut self, steps: usize) {
        let Some(ref w) = self.world else { return };
        let Some(mut tec) = w.tectonics.clone() else {
            self.set_status("Initialize tectonic plates first.", true);
            return;
        };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let dt = tec.sim_cfg.dt_ma;
        let steps = steps.max(1);
        self.start_compute_job(
            format!("Simulating Tectonic Drift (+{steps} steps)..."),
            None,
            format!("Stepping {steps} geological epochs..."),
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                for i in 0..steps {
                    prog.set(
                        (i as f32) / (steps as f32),
                        None,
                        format!(
                            "Tectonic step {}/{steps} ({:.1} Ma)...",
                            i + 1,
                            tec.time_ma
                        ),
                    );
                    tec.step_ma(&mesh, &planet, &mut terrain, dt);
                }
                prog.set(1.0, None, "Tectonic drift complete");
                let time_ma = tec.time_ma;
                Ok(ComputeJobResult::TectonicsUpdate {
                    terrain: Some(terrain),
                    tectonics: tec,
                    push_undo: true,
                    invalidate_geology: true,
                    overlay: None,
                    status: format!(
                        "Stepped tectonics +{steps} epochs → {time_ma:.1} Ma ({:.2}s)",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Async Geological Fluvial & Thermal Erosion (`2. Tectonics`).
    pub fn start_geological_erosion_job(&mut self) {
        let Some(ref w) = self.world else { return };
        let mesh = w.mesh.clone();
        let planet = w.planet.clone();
        let mut terrain = w.terrain.clone();
        let cfg = w.standalone_erosion_cfg.clone();
        let preserve = w
            .tectonics
            .as_ref()
            .is_some_and(|t| t.sim_cfg.coastline_lock >= 0.85);
        self.start_compute_job(
            "Applying Geological Fluvial & Thermal Erosion...",
            None,
            "Solving steepest-descent stream power & talus diffusion...",
            Box::new(move |prog| {
                let t0 = std::time::Instant::now();
                prog.set(0.4, None, "Running stream-power & thermal erosion...");
                apply_geological_erosion(&mesh, &planet, &mut terrain, &cfg, 2.0, preserve);
                prog.set(1.0, None, "Geological erosion complete");
                Ok(ComputeJobResult::TerrainUpdate {
                    terrain,
                    push_undo: true,
                    clear_tectonics: false,
                    clear_m5: false,
                    invalidate_from: Some(PipelineStage::Geology),
                    overlay: None,
                    status: format!(
                        "Applied geological erosion pass in {:.2}s",
                        t0.elapsed().as_secs_f32()
                    ),
                })
            }),
        );
    }

    /// Runs a heavy import, export, or save operation on a background thread with a live loading bar.
    pub fn start_io_job(
        &mut self,
        label: impl Into<String>,
        work: Box<dyn FnOnce() -> Result<IoJobResult, String> + Send>,
    ) {
        if self.is_busy() {
            self.set_status("Another background task is already running...", true);
            return;
        }
        let label = label.into();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let res = work();
            let _ = tx.send(res);
        });
        self.pending_io_job = Some(PendingIoJob {
            label,
            started_at: std::time::Instant::now(),
            rx,
        });
    }

    /// Polls any active background I/O job and applies its result to `AppModel`.
    pub fn poll_pending_io_job(&mut self) -> bool {
        let Some(ref job) = self.pending_io_job else {
            return false;
        };
        match job.rx.try_recv() {
            Ok(Ok(result)) => {
                self.pending_io_job = None;
                match result {
                    IoJobResult::Message {
                        msg,
                        clear_world_unsaved,
                    } => {
                        if clear_world_unsaved {
                            if let Some(ref mut w) = self.world {
                                w.has_unsaved_changes = false;
                            }
                        }
                        self.set_status(msg, false);
                    }
                    IoJobResult::SavedProject { path, msg } => {
                        if let Some(ref mut w) = self.world {
                            w.has_unsaved_changes = false;
                            w.current_project_path = Some(path);
                        }
                        self.set_status(msg, false);
                    }
                    IoJobResult::ImportedTerrain { terrain, status } => {
                        if let Some(ref mut w) = self.world {
                            if terrain.cell_count() == w.mesh.cell_count() {
                                w.push_undo_snapshot();
                                w.terrain = terrain;
                                w.selected_landmass_id = None;
                                w.tectonics = None;
                                w.resegment_and_mark_dirty();
                                w.clear_derived_m5_layers();
                            }
                        }
                        self.set_status(status, false);
                    }
                    IoJobResult::LoadedWeather {
                        climate,
                        lut,
                        status,
                    } => {
                        if let Some(ref mut w) = self.world {
                            w.install_climate_dataset(climate, lut);
                            w.has_unsaved_changes = true;
                        }
                        self.set_status(status, false);
                    }
                    IoJobResult::LoadedPixelDraft { canvas, status } => {
                        let is_tt = canvas.two_tone_mode;
                        let src = if is_tt {
                            CreationSource::CreateTwoTone
                        } else {
                            CreationSource::CreateHeightmap
                        };
                        self.draft.source = src;
                        self.creator_editor_world = None;
                        self.creator_editor_source = Some(src);
                        self.creator_editor_is_twotone = is_tt;
                        self.creator_pixel_canvas = Some(canvas);
                        self.screen = AppScreen::CreatorMapEditor;
                        self.set_status(status, false);
                    }
                    IoJobResult::LoadedCreatorTerrain { terrain, status } => {
                        let mut applied = false;
                        if let Some(ref mut w) = self.creator_editor_world {
                            if terrain.cell_count() == w.mesh.cell_count() {
                                w.terrain = terrain;
                                w.resegment_and_mark_dirty();
                                w.has_unsaved_changes = false;
                                applied = true;
                            } else {
                                // Resample draft terrain cleanly from its saved mesh level to current editor mesh
                                if let Some(src_lvl) = (4u8..=10u8)
                                    .find(|&l| GeodesicMesh::expected_cell_count(l) == terrain.cell_count())
                                {
                                    let src_mesh = GeodesicMesh::build(src_lvl);
                                    w.terrain = terrain.resample_to_mesh(
                                        &src_mesh,
                                        &w.mesh,
                                        w.planet.sea_level_m as f32,
                                    );
                                    w.resegment_and_mark_dirty();
                                    w.has_unsaved_changes = false;
                                    applied = true;
                                }
                            }
                        }
                        if applied {
                            self.set_status(status, false);
                        } else {
                            self.set_status(
                                "Could not apply geodesic draft: mesh cell count mismatch".to_owned(),
                                true,
                            );
                        }
                    }
                    IoJobResult::SavedCreatorDraft { is_pixel, status } => {
                        if is_pixel {
                            if let Some(ref mut c) = self.creator_pixel_canvas {
                                c.has_unsaved_changes = false;
                            }
                        } else if let Some(ref mut w) = self.creator_editor_world {
                            w.has_unsaved_changes = false;
                        }
                        self.set_status(status, false);
                    }
                }
                true
            }
            Ok(Err(err)) => {
                self.pending_io_job = None;
                self.set_status(err, true);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.pending_io_job = None;
                self.set_status("Background import/export worker exited unexpectedly".to_owned(), true);
                true
            }
        }
    }

    /// Launches async coupled 5-layer atmosphere + ocean climate simulation on background threads.
    /// If `continue_from_existing` is true and a prior weather checkpoint exists, resumes seamlessly.
    /// If `run_full_pipeline` is true, automatically chains Hydrology, SIA Cryosphere, Biomes & Food.
    pub fn start_simulate_climate(&mut self, continue_from_existing: bool, run_full_pipeline: bool) {
        self.start_simulate_climate_ex(continue_from_existing, run_full_pipeline, run_full_pipeline);
    }

    /// Runs the full world pipeline starting from **Surface Geology → Climate → Hydrology → Cryosphere → Biomes → Food**.
    pub fn start_pipeline_from_geology(&mut self) {
        self.start_simulate_climate_ex(false, true, true);
    }

    /// Runs the forward cascade starting from **Climate → Hydrology → Cryosphere → Biomes → Food** (reusing existing Geology).
    pub fn start_pipeline_from_climate(&mut self) {
        self.start_simulate_climate_ex(false, true, false);
    }

    fn start_simulate_climate_ex(
        &mut self,
        continue_from_existing: bool,
        run_full_pipeline: bool,
        run_geology_first: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let Some(ref world) = self.world else {
            return;
        };
        let mesh = world.mesh.clone();
        let terrain = world.terrain.clone();
        let planet = world.planet.clone();
        let orbit = world.orbit.clone();
        let forcing_cfg = world.climate_cfg.clone();
        let mut sim_cfg = world.climate_sim_cfg.clone();
        let hydro_cfg = world.hydrology_cfg.clone();
        let cryo_cfg = world.cryosphere_cfg.clone();
        let geo_cfg = world.geology_cfg.clone();
        let food_cfg = world.food_cfg;
        let existing_geo = if run_geology_first {
            None
        } else {
            world.geology.clone()
        };
        let tec_clone = world.tectonics.clone();
        let biome_smooth = world.biome_smooth_passes;
        // Full World pipeline always requires a complete planetary year!
        if run_full_pipeline && !sim_cfg.interval.is_full_year() {
            sim_cfg.interval = terranova_climate::WeatherTimeInterval::Seasonal;
        }
        let resume_prev = if continue_from_existing {
            world.climate.clone()
        } else {
            None
        };
        if let Some(ref prev) = resume_prev {
            if let Some(ref cp) = prev.checkpoint {
                // Auto-advance start/end window while preserving exact chosen span (including sub-daily +6h!)
                if let Some(step_d) = sim_cfg.interval.step_days() {
                    if sim_cfg.start_day < cp.sim_time_days - 1e-5 {
                        let span = (sim_cfg.end_day - sim_cfg.start_day).max(step_d);
                        sim_cfg.start_day = cp.sim_time_days;
                        sim_cfg.end_day = cp.sim_time_days + span;
                    }
                }
            }
        }

        let target_lvl = sim_cfg.sim_level.clamp(4, 10).min(mesh.level);
        let mode_desc = match sim_cfg.strategy {
            ClimateResolutionStrategy::OrographicDownscale { base_gcm_level }
                if target_lvl > base_gcm_level =>
            {
                format!("L{base_gcm_level} GCM → L{target_lvl} Orographic")
            }
            _ => format!("Native L{target_lvl} GCM"),
        };
        let action_tag = if run_full_pipeline && run_geology_first {
            "Full Pipeline (Geo → Clim → Hydr → Cryo → Bio → Food)"
        } else if run_full_pipeline {
            "Cascade Pipeline (Clim → Hydr → Cryo → Bio → Food)"
        } else if resume_prev.is_some() {
            "Continuing Weather"
        } else {
            "Simulating Weather"
        };
        let disk_tag = if sim_cfg.stream_to_disk_path.is_some() {
            " → Disk .tnwxs"
        } else {
            ""
        };
        let planned_n = sim_cfg.planned_frame_count_for_year(planet.year_length_earth_days);
        let label = format!(
            "{action_tag} [{mode_desc}{disk_tag}] — {} ({} frames)...",
            sim_cfg.interval.label(),
            planned_n
        );

        let expected_cells = mesh.cell_count();
        let job_epoch = self.world_epoch;
        let (tx, rx) = mpsc::channel();
        let progress = ClimateProgressTracker::new();
        let worker_progress = progress.clone();
        let stage_progress = JobProgress::new(
            Some(if run_geology_first {
                PipelineStage::Geology
            } else {
                PipelineStage::Climate
            }),
            if run_geology_first {
                "Solving Surface Geology & Bedrock..."
            } else {
                "Starting 5-Layer GCM..."
            },
        );
        let worker_stage = stage_progress.clone();
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let (bk_u8, hs_units): (Vec<u8>, Vec<DVec3>) = if let Some(ref tec) = tec_clone {
                (
                    tec.boundary_kind.iter().map(|&b| b as u8).collect(),
                    tec.hotspots
                        .iter()
                        .filter(|h| h.enabled)
                        .map(|h| h.pos_unit)
                        .collect(),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let tec_hints = tec_clone.as_ref().map(|tec| GeologyTectonicHints {
                boundary_kind_u8: &bk_u8,
                boundary_stress: &tec.boundary_stress,
                crust_thickness_km: &tec.crust_thickness_km,
                crust_age_ma: &tec.crust_age_ma,
                hotspot_units: &hs_units,
            });

            // Optional Pass 1: Surface Geology before Climate when running from Geology
            let pre_geo_early = if run_geology_first {
                worker_stage.set(
                    0.04,
                    Some(PipelineStage::Geology),
                    "Pass 1/6: Solving Surface Geology & Bedrock...",
                );
                Some(solve_geology(
                    &mesh,
                    &planet,
                    &terrain,
                    None,
                    None,
                    None,
                    tec_hints.as_ref(),
                    &geo_cfg,
                ))
            } else {
                existing_geo
            };

            worker_stage.set(
                0.08,
                Some(PipelineStage::Climate),
                "Running 5-Layer Atmospheric & Ocean GCM...",
            );
            let climate = simulate_climate_with_progress(
                &mesh,
                &terrain,
                &planet,
                &orbit,
                &forcing_cfg,
                &sim_cfg,
                resume_prev.as_ref(),
                Some(worker_progress.clone()),
            );
            let cancelled = worker_progress.is_cancelled();
            let lut = climate
                .sim_mesh
                .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);

            let (geology, hydrology, cryosphere, biome_map, food) = if run_full_pipeline
                && !cancelled
                && climate.covers_full_year(planet.year_length_earth_days)
            {
                let pre_geo = pre_geo_early.unwrap_or_else(|| {
                    worker_stage.set(
                        0.76,
                        Some(PipelineStage::Geology),
                        "Solving Surface Geology & Bedrock...",
                    );
                    solve_geology(
                        &mesh,
                        &planet,
                        &terrain,
                        Some(&climate),
                        None,
                        None,
                        tec_hints.as_ref(),
                        &geo_cfg,
                    )
                });
                worker_stage.set(
                    0.80,
                    Some(PipelineStage::Hydrology),
                    "Solving Geology-Coupled Hydrology (Rivers & Lakes)...",
                );
                let hy = solve_hydrology_with_geology(
                    &mesh,
                    &planet,
                    &terrain,
                    &climate,
                    Some(&pre_geo),
                    &hydro_cfg,
                );
                worker_stage.set(
                    0.86,
                    Some(PipelineStage::Cryosphere),
                    "Solving SIA Cryosphere (Glaciers & Sea Ice)...",
                );
                let cr = solve_cryosphere(&mesh, &planet, &terrain, &climate, &cryo_cfg);
                worker_stage.set(
                    0.91,
                    Some(PipelineStage::Biomes),
                    "Classifying Biomes & Smoothing Borders...",
                );
                let bm = classify_biomes_with_smoothing(
                    &mesh,
                    &planet,
                    &terrain,
                    &climate,
                    Some(&hy),
                    Some(&cr),
                    &forcing_cfg.custom_biomes,
                    biome_smooth,
                );
                worker_stage.set(
                    0.94,
                    Some(PipelineStage::Geology),
                    "Refreshing Downstream Alluvial River Placers...",
                );
                let final_geo = solve_geology(
                    &mesh,
                    &planet,
                    &terrain,
                    Some(&climate),
                    Some(&hy),
                    Some(&cr),
                    tec_hints.as_ref(),
                    &geo_cfg,
                );
                worker_stage.set(
                    0.97,
                    Some(PipelineStage::Food),
                    "Solving Soils, Staples & Habitability...",
                );
                let fd = solve_food(
                    &mesh,
                    &planet,
                    &terrain,
                    Some(&climate),
                    Some(&hy),
                    Some(&cr),
                    Some(&final_geo),
                    &food_cfg,
                );
                worker_stage.set(1.0, Some(PipelineStage::Food), "Pipeline Complete");
                (Some(final_geo), Some(hy), Some(cr), Some(bm), Some(fd))
            } else {
                (pre_geo_early.filter(|_| run_geology_first), None, None, None, None)
            };

            let elapsed = t0.elapsed().as_secs_f32();
            let res_tag = if climate.mesh_level != climate.base_gcm_level {
                format!(
                    "L{} (L{} 5L-GCM + Orographic)",
                    climate.mesh_level, climate.base_gcm_level
                )
            } else {
                format!("Native L{} 5L-GCM", climate.mesh_level)
            };
            let stream_tag = if climate.is_disk_streamed() {
                " • Streamed .tnwxs"
            } else {
                ""
            };
            let status = if cancelled {
                format!("Weather simulation cancelled after {elapsed:.1}s.")
            } else if let (Some(hy), Some(cr)) = (&hydrology, &cryosphere) {
                format!(
                    "Pipeline simulated [{res_tag}] in {elapsed:.1}s — Air {:+.1}°C | Precip {:.0}mm | {} lakes ({} fresh/{} saline) | Ice {:.1}M km³",
                    climate.global_mean_temp_c,
                    climate.global_mean_precip_mm_yr,
                    hy.lakes.len(),
                    hy.freshwater_lake_count,
                    hy.saline_lake_count,
                    cr.total_land_ice_volume_km3 / 1e6,
                )
            } else {
                format!(
                    "Weather simulated [{res_tag}, {} frames, Days {:.1}–{:.1}{stream_tag}] in {:.2}s — Air {:+.1}°C | SST {:+.1}°C",
                    climate.frame_count(),
                    climate.sim_start_day,
                    climate.sim_end_day,
                    elapsed,
                    climate.global_mean_temp_c,
                    climate.global_mean_sst_c,
                )
            };
            let _ = tx.send(ClimateBuildOutput {
                climate,
                equirect_lut: lut,
                geology,
                hydrology,
                cryosphere,
                biome_map,
                food,
                inverse_report: None,
                status,
                cancelled,
                ran_geology_first: run_geology_first,
            });
        });
        self.pending_climate_job = Some(PendingClimateJob {
            label,
            rx,
            progress,
            stage_progress,
            started_at: std::time::Instant::now(),
            world_epoch: job_epoch,
            expected_cells,
        });
    }

    /// Automatically resumes an active partial-span simulation from its end checkpoint and simulates
    /// the exact remaining days needed to complete one full planetary year (then promotes it to Full-Year!).
    pub fn start_finish_year_simulation(&mut self) {
        if self.is_busy() {
            return;
        }
        let Some(ref mut world) = self.world else {
            return;
        };
        let Some(partial) = world.partial_climate.clone() else {
            self.set_status("No partial weather simulation to finish", true);
            return;
        };
        let yr_days = world.planet.year_length_earth_days.max(1.0);
        let rem_days = partial.remaining_days_to_full_year(yr_days);
        if rem_days <= 1e-3 {
            let lut = world.partial_climate_lut.clone().unwrap_or_else(|| {
                partial
                    .sim_mesh
                    .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H)
            });
            let (_, note) = world.install_climate_dataset(partial, lut);
            if let Some(msg) = note {
                self.set_status(msg, false);
            }
            return;
        }
        let iv = if partial.config.interval.step_days().is_some() {
            partial.config.interval
        } else {
            terranova_climate::WeatherTimeInterval::Days1
        };
        world.climate_sim_cfg.interval = iv;
        world.climate_sim_cfg.start_day = partial.sim_end_day;
        world.climate_sim_cfg.end_day = partial.sim_start_day + yr_days;
        world.climate_sim_cfg.append_when_continuing = true;
        world.climate_sim_cfg.sim_level = partial.mesh_level;
        world.switch_weather_view(ActiveWeatherView::PartialWindow);
        self.start_simulate_climate(true, false);
    }

    /// Launches the Milestone 5 **Backward Biome-Constrained Climate Solver** asynchronously,
    /// reusing the live Progress / Cancel modal while converging the 5-layer GCM onto painted biomes!
    pub fn start_solve_backward_biomes(&mut self) {
        if self.is_busy() {
            return;
        }
        let Some(ref world) = self.world else {
            return;
        };
        let painted_count = world
            .terrain
            .biome_override
            .iter()
            .filter(|&&c| c != 0)
            .count();
        if painted_count == 0 {
            self.set_status(
                "Paint one or more target biome regions with the 'Paint Target Biome' brush first!",
                true,
            );
            return;
        }

        let mesh = world.mesh.clone();
        let terrain = world.terrain.clone();
        let planet = world.planet.clone();
        let orbit = world.orbit.clone();
        let forcing_cfg = world.climate_cfg.clone();
        let sim_cfg = world.climate_sim_cfg.clone();
        let existing_climate = world.annual_climate.clone();
        let mode_lbl = forcing_cfg.backward_mode.label();
        let label = format!(
            "Solving Weather Backwards from {painted_count} Painted Biome Cells [{mode_lbl}]..."
        );

        let expected_cells = mesh.cell_count();
        let job_epoch = self.world_epoch;
        let (tx, rx) = mpsc::channel();
        let progress = ClimateProgressTracker::new();
        let worker_progress = progress.clone();

        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let (climate, report) = solve_backward_biome_climate(
                &mesh,
                &terrain,
                &planet,
                &orbit,
                &forcing_cfg,
                &sim_cfg,
                existing_climate.as_ref(),
                Some(worker_progress.clone()),
            );
            let cancelled = worker_progress.is_cancelled();
            let lut = climate
                .sim_mesh
                .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
            let elapsed = t0.elapsed().as_secs_f32();
            let status = if cancelled {
                format!("Backward biome climate solve cancelled after {elapsed:.1}s.")
            } else {
                format!(
                    "Backward Biome Climate solved [{mode_lbl}] in {elapsed:.2}s — {:.0}% target satisfaction across {} patches ({} conflicts)",
                    report.satisfaction_fraction * 100.0,
                    report.painted_patch_count,
                    report.conflicts.len(),
                )
            };
            let _ = tx.send(ClimateBuildOutput {
                climate,
                equirect_lut: lut,
                geology: None,
                hydrology: None,
                cryosphere: None,
                biome_map: None,
                food: None,
                inverse_report: Some(report),
                status,
                cancelled,
                ran_geology_first: false,
            });
        });
        let stage_progress = JobProgress::new(
            Some(PipelineStage::Climate),
            "Solving Backward Biome-Constrained Climate...",
        );
        self.pending_climate_job = Some(PendingClimateJob {
            label,
            rx,
            progress,
            stage_progress,
            started_at: std::time::Instant::now(),
            world_epoch: job_epoch,
            expected_cells,
        });
    }

    pub fn poll_pending_climate_job(&mut self) -> bool {
        let Some(ref job) = self.pending_climate_job else {
            return false;
        };
        let job_epoch = job.world_epoch;
        let job_expected_cells = job.expected_cells;
        match job.rx.try_recv() {
            Ok(out) => {
                let mut final_status = out.status;
                let world_matches = job_epoch == self.world_epoch
                    && self
                        .world
                        .as_ref()
                        .is_some_and(|w| w.mesh.cell_count() == job_expected_cells);
                if world_matches && !out.cancelled && out.climate.frame_count() > 0 {
                    if let Some(ref mut world) = self.world {
                        let was_inverse = out.inverse_report.is_some();
                        let was_full = out.hydrology.is_some() && out.cryosphere.is_some();
                        let (updated_full_year, promo_note) =
                            world.install_climate_dataset(out.climate, out.equirect_lut);
                        if let Some(note) = promo_note {
                            final_status = format!("{final_status} • {note}");
                        }
                        if updated_full_year {
                            if out.ran_geology_first {
                                world.mark_stage_completed(PipelineStage::Geology);
                            }
                            world.mark_stage_completed(PipelineStage::Climate);
                            if let Some(hy) = out.hydrology {
                                world.hydrology = Some(hy);
                                world.show_rivers_and_lakes = true;
                                world.mark_stage_completed(PipelineStage::Hydrology);
                            }
                            if let Some(cr) = out.cryosphere {
                                world.cryosphere = Some(cr);
                                world.mark_stage_completed(PipelineStage::Cryosphere);
                            }
                            if let Some(rep) = out.inverse_report {
                                world.inverse_report = Some(rep);
                            } else {
                                world.inverse_report = None;
                            }
                            if let Some(g) = out.geology {
                                world.geology = Some(g);
                            }
                            if let Some(bm) = out.biome_map {
                                world.biome_map = Some(bm);
                                world.mark_stage_completed(PipelineStage::Biomes);
                            } else if let Some(ref clim) = world.annual_climate {
                                world.biome_map = Some(classify_biomes_with_smoothing(
                                    &world.mesh,
                                    &world.planet,
                                    &world.terrain,
                                    clim,
                                    world.hydrology.as_ref(),
                                    world.cryosphere.as_ref(),
                                    &world.climate_cfg.custom_biomes,
                                    world.biome_smooth_passes,
                                ));
                                world.mark_stage_completed(PipelineStage::Biomes);
                            }
                            if let Some(f) = out.food {
                                world.food = Some(f);
                                world.mark_stage_completed(PipelineStage::Food);
                            }
                            world.climograph_dirty = true;
                        }
                        if was_inverse || was_full {
                            if !matches!(world.overlay, MapOverlay::Biomes | MapOverlay::BiomeAnomaly)
                            {
                                world.overlay = MapOverlay::Biomes;
                            }
                        } else if !world.overlay.is_weather_overlay() {
                            world.overlay = MapOverlay::WeatherComposite;
                        }
                        world.mark_dirty();
                    }
                } else if !world_matches && !out.cancelled {
                    final_status =
                        "Discarded finished climate job from previous world/mesh.".to_owned();
                }
                self.pending_climate_job = None;
                self.set_status(final_status, out.cancelled);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.pending_climate_job = None;
                self.set_status("Climate simulation worker terminated unexpectedly", true);
                true
            }
        }
    }

    pub fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_message = msg.into();
        self.status_is_error = is_error;
    }

    /// Launches async world creation from the New Project Wizard draft (keeps UI smooth even at L8–L10).
    pub fn start_create_world_from_draft(&mut self) {
        if self.pending_job.is_some() {
            return;
        }
        let mut draft = self.draft.clone();
        draft.planet.clamp_valid();
        let staged_edited = if self.has_matching_creator_edits() {
            if let Some(pixel_canvas) = self.creator_pixel_canvas.take() {
                self.creator_editor_source = None;
                Some(StagedCreatorEdit::Pixel(Box::new(pixel_canvas)))
            } else {
                self.creator_editor_world
                    .as_ref()
                    .map(|w| StagedCreatorEdit::Geodesic(w.mesh.clone(), w.terrain.clone()))
            }
        } else {
            None
        };
        let lvl = draft.mesh_level.clamp(5, 10);
        let label = format!(
            "Building '{}' at Geodesic L{} ({} cells)...",
            draft.planet.name,
            lvl,
            format_cell_count(GeodesicMesh::expected_cell_count(lvl))
        );

        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let res = build_world_from_draft(draft, staged_edited);
            let _ = tx.send(res);
        });
        self.pending_job = Some(PendingJob { label, rx });
    }

    /// Saves the active Workbench `.terranova` project:
    /// - If `force_save_as == false` and a current project path is known, saves directly to that file with no dialog.
    /// - Otherwise opens the native Save dialog and remembers the chosen path for future `Save` / `Ctrl+S`.
    pub fn trigger_save_project(&mut self, force_save_as: bool) {
        if self.is_busy() {
            return;
        }
        let Some(ref world) = self.world else {
            return;
        };
        let target_path = if !force_save_as {
            if let Some(ref existing) = world.current_project_path {
                Some(existing.clone())
            } else {
                let default_name = format!("{}.terranova", world.planet.name.replace(' ', "_"));
                rfd::FileDialog::new()
                    .set_file_name(default_name)
                    .add_filter("Terranova Project", &["terranova"])
                    .save_file()
            }
        } else {
            let default_name = world
                .current_project_path
                .as_ref()
                .and_then(|p| p.file_name().and_then(|n| n.to_str()))
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{}.terranova", world.planet.name.replace(' ', "_")));
            let mut dlg = rfd::FileDialog::new()
                .set_file_name(default_name)
                .add_filter("Terranova Project", &["terranova"]);
            if let Some(parent) = world
                .current_project_path
                .as_ref()
                .and_then(|p| p.parent())
            {
                dlg = dlg.set_directory(parent);
            }
            dlg.save_file()
        };
        if let Some(path) = target_path {
            let fname = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("project.terranova")
                .to_owned();
            let task = world.build_async_project_save_task(path, false);
            self.start_io_job(format!("Saving '{fname}'..."), task);
        }
    }

    /// Launches async `.terranova` project load.
    pub fn start_load_project_file(&mut self, path: PathBuf) {
        if self.pending_job.is_some() {
            return;
        }
        let label = format!(
            "Loading project '{}'...",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("project")
        );
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let res = (|| -> Result<WorldBuildOutput, String> {
                let proj = TerranovaProject::load_from_file(&path)?;
                let lvl = proj.terrain.mesh_level.clamp(4, 11);
                let mesh = GeodesicMesh::build(lvl);
                let lut = mesh.build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
                let mut terrain = proj.terrain;
                if terrain.cell_count() != mesh.cell_count() {
                    return Err("Saved terrain cell count does not match mesh level".to_owned());
                }
                terrain.ensure_relief_mask_len();
                if !proj.planet.has_surface_liquid() {
                    terrain.apply_dry_surface_mode();
                }
                segment_landmasses(&mesh, &proj.planet, &mut terrain);
                let mut linked_missing_note = String::new();
                let loaded_climate = if let Some(ref stream_path) = proj.linked_weather_stream_path
                {
                    let sp = Path::new(stream_path);
                    if sp.exists() {
                        AnnualClimate::load_weather_file_auto(sp, &mesh, &terrain, &proj.planet)
                            .ok()
                            .map(|clim| {
                                let clut = clim
                                    .sim_mesh
                                    .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
                                (clim, clut)
                            })
                    } else {
                        linked_missing_note = format!(" (linked stream '{}' not found)", stream_path);
                        None
                    }
                } else {
                    proj.weather_checkpoint_bytes.as_deref().and_then(|bytes| {
                        AnnualClimate::from_archive_bytes(bytes, &mesh, &terrain, &proj.planet)
                            .ok()
                            .map(|clim| {
                                let clut = clim
                                    .sim_mesh
                                    .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
                                (clim, clut)
                            })
                    })
                };
                let wx_tag = if let Some((ref c, _)) = loaded_climate {
                    if c.is_disk_streamed() {
                        " + linked .tnwxs weather stream"
                    } else {
                        " + restored weather state"
                    }
                } else {
                    ""
                };
                let loaded_climate_cfg = proj
                    .climate_forcing_json
                    .as_deref()
                    .and_then(|s| ClimateForcingConfig::from_json_string(s).ok());
                let loaded_stations = if proj.stations.is_empty() {
                    None
                } else {
                    Some(proj.stations)
                };
                Ok(WorldBuildOutput {
                    mesh,
                    equirect_lut: lut,
                    terrain,
                    planet: proj.planet,
                    orbit: proj.orbit,
                    star_system: proj.star_system,
                    secondary_worlds: proj.secondary_worlds,
                    loaded_climate,
                    loaded_climate_cfg,
                    loaded_stations,
                    simulation_mode: proj.simulation_mode,
                    scratch_cfg: ScratchGenConfig::default(),
                    coastline_opts: CoastlineOptions::default(),
                    plate_gen_cfg: PlateGenConfig::default(),
                    tectonics: None,
                    loaded_project_path: Some(path.clone()),
                    loaded_pipeline_stages: proj.pipeline_stage_states,
                    loaded_last_stage: proj.last_simulated_stage,
                    status: format!(
                        "Loaded project '{}' {}{}",
                        path.display(),
                        wx_tag,
                        linked_missing_note
                    ),
                })
            })();
            let _ = tx.send(res);
        });
        self.pending_job = Some(PendingJob { label, rx });
    }

    /// Launches async geodesic level switch (`L5`..`L10`), resampling current terrain in background.
    pub fn start_switch_mesh_level(&mut self, new_level: u8) {
        if self.pending_job.is_some() {
            return;
        }
        let new_level = new_level.clamp(5, 11);
        let Some(ref world) = self.world else {
            return;
        };
        if world.mesh.level == new_level {
            return;
        }

        let preserved_project_path = world.current_project_path.clone();
        let mut preserved_stages = world.encode_pipeline_stages_u8();
        for s in &mut preserved_stages {
            if *s == 2 {
                *s = 1; // Mesh resolution changed -> previously simulated stages become Stale!
            }
        }
        let old_mesh = world.mesh.clone();
        let old_terrain = world.terrain.clone();
        let old_tectonics = world.tectonics.clone();
        let plate_gen_cfg = world.plate_gen_cfg.clone();
        let planet = world.planet.clone();
        let orbit = world.orbit.clone();
        let star_system = world.star_system.clone();
        let secondary_worlds: Vec<SavedSecondaryWorld> =
            world.secondary_worlds.values().cloned().collect();
        let scratch_cfg = world.scratch_cfg.clone();
        let coastline_opts = world.coastline_opts.clone();
        let preserved_climate_cfg = world.climate_cfg.clone();
        let preserved_stations = world.stations.clone();
        let preserved_climate = world
            .annual_climate
            .clone()
            .or_else(|| world.partial_climate.clone());

        let label = format!(
            "Resampling world to Geodesic L{} ({} cells)...",
            new_level,
            format_cell_count(GeodesicMesh::expected_cell_count(new_level))
        );

        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let new_mesh = GeodesicMesh::build(new_level);
            let mut new_terrain =
                old_terrain.resample_to_mesh(&old_mesh, &new_mesh, planet.sea_level_m as f32);
            let new_tectonics = old_tectonics
                .map(|tec| tec.resample_to_mesh(&old_mesh, &new_mesh, &planet, &mut new_terrain));
            segment_landmasses(&new_mesh, &planet, &mut new_terrain);
            let lut = new_mesh.build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
            let loaded_climate = preserved_climate.map(|clim| {
                let clut = clim
                    .sim_mesh
                    .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
                (clim, clut)
            });
            let sim_mode = if new_level >= 7 {
                SimulationMode::HighResBake
            } else {
                SimulationMode::FastInteractive
            };
            let spacing = new_mesh.mean_spacing_km(planet.radius_km());
            let status = format!(
                "Switched to Geodesic L{} ({} cells, ~{:.1} km spacing)",
                new_level,
                format_cell_count(new_mesh.cell_count()),
                spacing
            );
            let _ = tx.send(Ok(WorldBuildOutput {
                mesh: new_mesh,
                equirect_lut: lut,
                terrain: new_terrain,
                planet,
                orbit,
                star_system,
                secondary_worlds,
                loaded_climate,
                loaded_climate_cfg: Some(preserved_climate_cfg),
                loaded_stations: Some(preserved_stations),
                simulation_mode: sim_mode,
                scratch_cfg,
                coastline_opts,
                plate_gen_cfg,
                tectonics: new_tectonics,
                loaded_project_path: preserved_project_path,
                loaded_pipeline_stages: Some(preserved_stages),
                loaded_last_stage: None,
                status,
            }));
        });
        self.pending_job = Some(PendingJob { label, rx });
    }

    /// Polls any running background job and installs the resulting world cleanly.
    pub fn poll_pending_job(&mut self) -> bool {
        let Some(ref job) = self.pending_job else {
            return false;
        };
        match job.rx.try_recv() {
            Ok(Ok(out)) => {
                // Invalidate any stale in-flight climate worker belonging to the outgoing world!
                self.world_epoch = self.world_epoch.wrapping_add(1);
                if let Some(ref cjob) = self.pending_climate_job {
                    cjob.progress.request_cancel();
                }
                let status = out.status.clone();
                // Preserve existing viewport preferences if upgrading an already-open world
                let prev_view = self.world.as_ref().map(|w| {
                    (
                        w.view_mode,
                        w.split_ratio,
                        w.projection_2d,
                        w.overlay,
                        w.show_legend,
                        w.show_hillshade,
                        w.show_contours,
                        w.show_graticule,
                        w.show_day_night,
                        w.show_ring_shadow,
                        w.map2d_pan,
                        w.map2d_zoom,
                        w.globe_yaw,
                        w.globe_pitch,
                        w.globe_distance,
                        w.active_tab,
                    )
                });
                let mut new_world = WorldState::from_build(out);
                if self.screen == AppScreen::Workbench {
                    if let Some((
                        vm,
                        sr,
                        p2d,
                        ov,
                        leg,
                        hs,
                        ct,
                        gr,
                        dn,
                        rs,
                        pan,
                        z,
                        yaw,
                        pit,
                        dist,
                        tab,
                    )) = prev_view
                    {
                        new_world.view_mode = vm;
                        new_world.split_ratio = sr;
                        new_world.projection_2d = p2d;
                        new_world.overlay = ov;
                        new_world.show_legend = leg;
                        new_world.show_hillshade = hs;
                        new_world.show_contours = ct;
                        new_world.show_graticule = gr;
                        new_world.show_day_night = dn;
                        new_world.show_ring_shadow = rs;
                        new_world.map2d_pan = pan;
                        new_world.map2d_zoom = z;
                        new_world.globe_yaw = yaw;
                        new_world.globe_pitch = pit;
                        new_world.globe_distance = dist;
                        new_world.active_tab = tab;
                    }
                }
                self.world = Some(new_world);
                self.screen = AppScreen::Workbench;
                self.pending_job = None;
                self.set_status(status, false);
                true
            }
            Ok(Err(err)) => {
                self.pending_job = None;
                self.set_status(err, true);
                true
            }
            Err(mpsc::TryRecvError::Empty) => false,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.pending_job = None;
                self.set_status("World build worker terminated unexpectedly", true);
                true
            }
        }
    }
}

fn run_tectonic_steps(
    tec: &mut TectonicState,
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &mut PlanetTerrain,
    total_ma: f32,
) {
    let mut rem = total_ma.max(0.0);
    while rem > 0.05 {
        let step = rem.min(2.0);
        tec.step_ma(mesh, params, terrain, step);
        rem -= step;
    }
}

enum StagedCreatorEdit {
    Geodesic(GeodesicMesh, PlanetTerrain),
    Pixel(Box<PixelMapCanvas>),
}

fn build_world_from_draft(
    draft: NewProjectDraft,
    staged_edited: Option<StagedCreatorEdit>,
) -> Result<WorldBuildOutput, String> {
    let lvl = draft.mesh_level.clamp(5, 10);
    let sea_lvl = draft.planet.sea_level_m as f32;
    let use_proxy =
        lvl > 6 && draft.tectonic_res == CreatorTectonicResolution::FastProxyThenUpsample;

    let mesh = GeodesicMesh::build(lvl);
    let mut tectonics: Option<TectonicState> = None;

    let mut terrain = if draft.source == CreationSource::GenerateFromScratch
        && draft.tectonic_mode == CreatorTectonicMode::SimulateFromScratch
    {
        if use_proxy {
            let proxy_mesh = GeodesicMesh::build(6);
            let mut proxy_terrain = PlanetTerrain::new_ocean(&proxy_mesh, sea_lvl - 2800.0);
            let mut proxy_tec = TectonicState::init_from_scratch(
                &proxy_mesh,
                &draft.planet,
                &mut proxy_terrain,
                draft.plate_gen_cfg.clone(),
            );
            run_tectonic_steps(
                &mut proxy_tec,
                &proxy_mesh,
                &draft.planet,
                &mut proxy_terrain,
                draft.tectonic_spinup_ma,
            );
            let mut high_terrain = proxy_terrain.resample_to_mesh(&proxy_mesh, &mesh, sea_lvl);
            let high_tec =
                proxy_tec.resample_to_mesh(&proxy_mesh, &mesh, &draft.planet, &mut high_terrain);
            segment_landmasses(&mesh, &draft.planet, &mut high_terrain);
            tectonics = Some(high_tec);
            high_terrain
        } else {
            let mut t = PlanetTerrain::new_ocean(&mesh, sea_lvl - 2800.0);
            let mut tec = TectonicState::init_from_scratch(
                &mesh,
                &draft.planet,
                &mut t,
                draft.plate_gen_cfg.clone(),
            );
            run_tectonic_steps(&mut tec, &mesh, &draft.planet, &mut t, draft.tectonic_spinup_ma);
            segment_landmasses(&mesh, &draft.planet, &mut t);
            tectonics = Some(tec);
            t
        }
    } else if let Some(staged) = staged_edited {
        // Use the user's Full-Screen Creator Live Editor terrain (Geodesic Mesh OR up-to-L10 2D Pixel Map!)
        let mut t = match staged {
            StagedCreatorEdit::Geodesic(ed_mesh, ed_terrain) => {
                if ed_mesh.level == mesh.level {
                    ed_terrain
                } else {
                    ed_terrain.resample_to_mesh(&ed_mesh, &mesh, sea_lvl)
                }
            }
            StagedCreatorEdit::Pixel(canvas) => {
                canvas.bake_to_geodesic_terrain(&mesh, &draft.planet)
            }
        };
        t.ensure_relief_mask_len();
        if t.two_tone_mode && draft.synthesize_nontectonic_on_create {
            synthesize_nontectonic_terrain_from_masks(
                &mesh,
                &draft.planet,
                &mut t,
                &draft.relief_synth_cfg,
            );
        } else {
            segment_landmasses(&mesh, &draft.planet, &mut t);
        }
        t
    } else {
        match draft.source {
            CreationSource::GenerateFromScratch | CreationSource::AstrideSystem => {
                generate_from_scratch(&mesh, &draft.planet, &draft.scratch_cfg)
            }
            CreationSource::CreateTwoTone => {
                let mut t = PlanetTerrain::new_ocean(&mesh, sea_lvl - 2800.0);
                t.two_tone_mode = true;
                t
            }
            CreationSource::CreateHeightmap => {
                PlanetTerrain::new_ocean(&mesh, sea_lvl - 2800.0)
            }
            CreationSource::OfficialEarth => {
                let (t, _) =
                    import_earth_preset_terrain(&mesh, &draft.planet, Some(&draft.import_opts))?;
                t
            }
            CreationSource::ImportMap => {
                let path = draft.import_path.as_ref().ok_or_else(|| {
                    "Select an image or .r16 map file before creating the world".to_owned()
                })?;
                let (mut t, _) =
                    import_map_to_terrain(path, &mesh, &draft.planet, &draft.import_opts)?;
                if t.two_tone_mode && draft.synthesize_nontectonic_on_create {
                    synthesize_nontectonic_terrain_from_masks(
                        &mesh,
                        &draft.planet,
                        &mut t,
                        &draft.relief_synth_cfg,
                    );
                }
                t
            }
        }
    };

    let has_land = terrain.land_mask.iter().any(|&l| l);

    if draft.apply_coastline_pass_on_create && has_land {
        apply_coastline_processing(&mesh, &draft.planet, &mut terrain, &draft.coastline_opts);
    }

    // Optional Backward Tectonics inferred directly from painted Height-Biome Relief Masks!
    if tectonics.is_none()
        && draft.tectonic_mode == CreatorTectonicMode::BackwardFromReliefMasks
        && has_land
    {
        if use_proxy {
            let proxy_mesh = GeodesicMesh::build(6);
            let mut proxy_terrain = terrain.resample_to_mesh(&mesh, &proxy_mesh, sea_lvl);
            let proxy_tec = infer_tectonics_from_relief_masks(
                &proxy_mesh,
                &draft.planet,
                &mut proxy_terrain,
                draft.plate_gen_cfg.clone(),
            );
            let high_tec =
                proxy_tec.resample_to_mesh(&proxy_mesh, &mesh, &draft.planet, &mut terrain);
            tectonics = Some(high_tec);
        } else {
            let tec = infer_tectonics_from_relief_masks(
                &mesh,
                &draft.planet,
                &mut terrain,
                draft.plate_gen_cfg.clone(),
            );
            tectonics = Some(tec);
        }
    }

    // Optional Pre-Fit / Pre-Slice into Tectonic Plates on generated or imported terrain!
    if tectonics.is_none()
        && draft.tectonic_mode == CreatorTectonicMode::PreFitToTerrain
        && has_land
    {
        if use_proxy {
            let proxy_mesh = GeodesicMesh::build(6);
            let mut proxy_terrain = terrain.resample_to_mesh(&mesh, &proxy_mesh, sea_lvl);
            let proxy_el_before = proxy_terrain.elevation_m.clone();
            let mut proxy_tec = TectonicState::init_on_prebased_terrain(
                &proxy_mesh,
                &draft.planet,
                &mut proxy_terrain,
                draft.plate_gen_cfg.clone(),
            );
            proxy_tec.sim_cfg.coastline_lock = draft.prefit_coastline_lock;
            if draft.prefit_relief_ma > 0.5 {
                run_tectonic_steps(
                    &mut proxy_tec,
                    &proxy_mesh,
                    &draft.planet,
                    &mut proxy_terrain,
                    draft.prefit_relief_ma,
                );
                // Add only the tectonic elevation delta onto the crisp high-res imported/generated terrain!
                let deltas: Vec<f32> = proxy_terrain
                    .elevation_m
                    .iter()
                    .zip(proxy_el_before.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                let max_el = draft.planet.max_elevation_m as f32;
                let min_bath = draft.planet.min_bathymetry_m as f32;
                let min_dry = draft.planet.min_dry_land_m as f32;
                for i in 0..mesh.cell_count() {
                    let (tri, w) = proxy_mesh.locate_barycentric(mesh.pos_dvec3(i));
                    let d = deltas[tri[0] as usize] * w[0] as f32
                        + deltas[tri[1] as usize] * w[1] as f32
                        + deltas[tri[2] as usize] * w[2] as f32;
                    terrain.elevation_m[i] = (terrain.elevation_m[i] + d).clamp(min_bath, max_el);
                }
                terrain.two_tone_mode = false;
                if draft.prefit_coastline_lock < 0.99 {
                    terrain.classify_ocean_and_dry_depressions(&mesh, sea_lvl, min_dry);
                }
            }
            let high_tec =
                proxy_tec.resample_to_mesh(&proxy_mesh, &mesh, &draft.planet, &mut terrain);
            segment_landmasses(&mesh, &draft.planet, &mut terrain);
            tectonics = Some(high_tec);
        } else {
            let mut tec = TectonicState::init_on_prebased_terrain(
                &mesh,
                &draft.planet,
                &mut terrain,
                draft.plate_gen_cfg.clone(),
            );
            tec.sim_cfg.coastline_lock = draft.prefit_coastline_lock;
            if draft.prefit_relief_ma > 0.5 {
                run_tectonic_steps(
                    &mut tec,
                    &mesh,
                    &draft.planet,
                    &mut terrain,
                    draft.prefit_relief_ma,
                );
            }
            segment_landmasses(&mesh, &draft.planet, &mut terrain);
            tectonics = Some(tec);
        }
    }

    if !draft.planet.has_surface_liquid() {
        terrain.apply_dry_surface_mode();
        segment_landmasses(&mesh, &draft.planet, &mut terrain);
    }

    let lut = mesh.build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
    let sim_mode = if lvl >= 7 {
        SimulationMode::HighResBake
    } else {
        SimulationMode::FastInteractive
    };
    let tec_tag = if let Some(ref tec) = tectonics {
        format!(", {} plates @ {:.0} Ma", tec.plates.len(), tec.time_ma)
    } else {
        String::new()
    };
    let status = format!(
        "Created '{}' (L{}, {} cells, {:.1}% land, {} landmasses{})",
        draft.planet.name,
        lvl,
        format_cell_count(mesh.cell_count()),
        terrain.land_area_fraction(&mesh) * 100.0,
        terrain.landmasses.len(),
        tec_tag
    );

    let star_system = if draft.use_star_system {
        let mut s = draft.star_system.clone();
        if let Some(b) = s.body_mut(s.active_body_id) {
            b.planet_params = draft.planet.clone();
        }
        Some(s)
    } else {
        None
    };

    Ok(WorldBuildOutput {
        mesh,
        equirect_lut: lut,
        terrain,
        planet: draft.planet,
        orbit: draft.orbit,
        star_system,
        secondary_worlds: Vec::new(),
        loaded_climate: None,
        loaded_climate_cfg: None,
        loaded_stations: None,
        simulation_mode: sim_mode,
        scratch_cfg: draft.scratch_cfg,
        coastline_opts: draft.coastline_opts,
        plate_gen_cfg: draft.plate_gen_cfg,
        tectonics,
        loaded_project_path: None,
        loaded_pipeline_stages: None,
        loaded_last_stage: None,
        status,
    })
}

pub fn format_cell_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{n}")
    }
}

pub fn mesh_level_description(level: u8, radius_km: f64) -> String {
    let count = GeodesicMesh::expected_cell_count(level);
    // Approximate geodesic edge angle ≈ 1.1 / 2^level rad
    let spacing_km = (1.107 / (1u64 << level) as f64) * radius_km;
    let mem_hint = match level {
        5 => "~2 MB",
        6 => "~6 MB",
        7 => "~24 MB",
        8 => "~90 MB",
        9 => "~360 MB",
        10 => "~1.4 GB",
        11 => "⚠ ~6–10 GB RAM (32 GB+ recommended)",
        _ => "",
    };
    format!(
        "L{level} — {} cells (~{spacing_km:.1} km spacing, {mem_hint})",
        format_cell_count(count)
    )
}
