//! Surface Geology (Bedrock Composition, Lithology & Weathering) and
//! Mineral / Metal / Fuel / Stone / Gem Deposit Systems across 5 Historical Tech Ages.
//!
//! Inspired by World Orogen V2 (`v2/js/geology/*`) & GLiM / USGS mineral systems:
//! - Works BOTH with live `TectonicState` plates/boundaries/crust/hotspots AND closed-form
//!   on static imported or Two-Tone/Relief-Mask worlds without a tectonic simulation.
//! - Computes climate-aware lithology hardness (wet limestone karst softening, hard granite/basalt
//!   ridges, soft shale/salt valleys) for optional Lithology-to-Terrain feedback.
//! - Traces downstream river **placers** (gold, tin, gems/diamonds) along `HydrologyState` flow paths.

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{
    GeodesicMesh, PlanetParams, PlanetTerrain, TerrainRegionKind, lat_lon_from_unit,
};

use crate::cryosphere::CryosphereState;
use crate::hydrology::{HydrologyState, LakeKind};
use crate::state::AnnualClimate;

/// Exposed surface bedrock / surficial geology class (14 classes calibrated to GLiM proportions).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RockClass {
    #[default]
    OceanFloor = 0,
    /// Unconsolidated river alluvium, deltas, loess silt, erg sand seas, and glacial till.
    YoungSediment = 1,
    Sandstone = 2,
    Shale = 3,
    Limestone = 4,
    EvaporiteSalt = 5,
    /// Flood basalt (LIPs), hotspot volcanics, mid-ocean ridges & thin island arcs.
    Basalt = 6,
    /// Continental volcanic arcs (andesite, dacite, rhyolite, ignimbrite tuff).
    AndesiteRhyolite = 7,
    /// Unroofed intrusive batholiths & collision granite plutons.
    Granite = 8,
    /// Low-to-mid grade metamorphic fold-belt rocks.
    SlateSchist = 9,
    /// High-grade deeply exhumed metamorphic roots & migmatite.
    Gneiss = 10,
    /// Ancient Archean/Proterozoic craton granite-gneiss shields.
    CratonShield = 11,
    /// Ancient craton greenstone belts (ultramafic/volcanic gold & iron hosts).
    Greenstone = 12,
    /// Thrust oceanic crust / serpentinite slivers along closed sutures.
    Ophiolite = 13,
}

impl RockClass {
    pub const ALL: [Self; 14] = [
        Self::OceanFloor,
        Self::YoungSediment,
        Self::Sandstone,
        Self::Shale,
        Self::Limestone,
        Self::EvaporiteSalt,
        Self::Basalt,
        Self::AndesiteRhyolite,
        Self::Granite,
        Self::SlateSchist,
        Self::Gneiss,
        Self::CratonShield,
        Self::Greenstone,
        Self::Ophiolite,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OceanFloor => "Oceanic Crust & Marine Sediment",
            Self::YoungSediment => "Young Sediment (Alluvium / Loess / Till / Erg)",
            Self::Sandstone => "Sandstone",
            Self::Shale => "Shale & Mudstone",
            Self::Limestone => "Limestone & Carbonate",
            Self::EvaporiteSalt => "Evaporite & Salt Beds",
            Self::Basalt => "Basalt & Flood Volcanics",
            Self::AndesiteRhyolite => "Andesite, Rhyolite & Tuff (Arc)",
            Self::Granite => "Granite & Plutonic Batholith",
            Self::SlateSchist => "Slate & Schist (Metamorphic)",
            Self::Gneiss => "Gneiss & Migmatite (Deep Roots)",
            Self::CratonShield => "Ancient Craton Shield",
            Self::Greenstone => "Craton Greenstone Belt",
            Self::Ophiolite => "Ophiolite & Suture Mélange",
        }
    }

    /// Desaturated classical geologic-map color families so hillshading remains readable.
    pub fn map_rgb(self) -> [u8; 3] {
        match self {
            Self::OceanFloor => [34, 58, 92],
            Self::YoungSediment => [226, 214, 162],
            Self::Sandstone => [212, 178, 122],
            Self::Shale => [156, 150, 126],
            Self::Limestone => [124, 174, 206],
            Self::EvaporiteSalt => [234, 228, 224],
            Self::Basalt => [94, 78, 108],
            Self::AndesiteRhyolite => [156, 98, 148],
            Self::Granite => [206, 114, 118],
            Self::SlateSchist => [118, 162, 134],
            Self::Gneiss => [158, 122, 136],
            Self::CratonShield => [186, 142, 150],
            Self::Greenstone => [78, 136, 102],
            Self::Ophiolite => [72, 114, 112],
        }
    }

    /// Base mechanical rock-mass hardness (`0..1`, Selby 1980).
    /// Limestone softens in warm wet climates due to karst dissolution.
    #[inline]
    pub fn effective_hardness(self, annual_precip_mm: f32, mean_temp_c: f32) -> f32 {
        let base = match self {
            Self::OceanFloor => 0.50,
            Self::YoungSediment => 0.12,
            Self::Sandstone => 0.72,
            Self::Shale => 0.22,
            Self::Limestone => 0.76,
            Self::EvaporiteSalt => 0.10,
            Self::Basalt => 0.82,
            Self::AndesiteRhyolite => 0.58,
            Self::Granite => 0.86,
            Self::SlateSchist => 0.50,
            Self::Gneiss => 0.82,
            Self::CratonShield => 0.78,
            Self::Greenstone => 0.70,
            Self::Ophiolite => 0.42,
        };
        if self == Self::Limestone {
            let wet = ((annual_precip_mm - 500.0) / 900.0).clamp(0.0, 1.0);
            let warm = ((mean_temp_c + 2.0) / 10.0).clamp(0.0, 1.0);
            let dissolve = wet * warm;
            base * (1.0 - dissolve) + 0.30 * dissolve
        } else {
            base
        }
    }

    /// Karst / chemical solubility (`0..1`).
    #[inline]
    pub fn solubility(self) -> f32 {
        match self {
            Self::Limestone => 1.0,
            Self::EvaporiteSalt => 0.75,
            _ => 0.0,
        }
    }

    /// Base soil parent-material fertility (`0..1`) before surficial sediment & climate pedogenesis.
    #[inline]
    pub fn parent_soil_fertility(self) -> f32 {
        match self {
            Self::OceanFloor => 0.0,
            Self::YoungSediment => 0.82,
            Self::Sandstone => 0.36,
            Self::Shale => 0.66,
            Self::Limestone => 0.72,
            Self::EvaporiteSalt => 0.04,
            Self::Basalt => 0.86,
            Self::AndesiteRhyolite => 0.88,
            Self::Granite => 0.30,
            Self::SlateSchist => 0.46,
            Self::Gneiss => 0.35,
            Self::CratonShield => 0.32,
            Self::Greenstone => 0.56,
            Self::Ophiolite => 0.16,
        }
    }
}

/// Core mineral, metal, fuel, stone & gem commodities tracked across the planet.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ResourceKind {
    #[default]
    Copper = 0,
    Tin = 1,
    Iron = 2,
    Gold = 3,
    SilverLeadZinc = 4,
    NickelChromePGE = 5,
    Bauxite = 6,
    Coal = 7,
    OilGas = 8,
    Peat = 9,
    TimberFuel = 10,
    Salt = 11,
    FlintObsidian = 12,
    BuildingStone = 13,
    GemsDiamonds = 14,
}

impl ResourceKind {
    pub const COUNT: usize = 15;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Copper,
        Self::Tin,
        Self::Iron,
        Self::Gold,
        Self::SilverLeadZinc,
        Self::NickelChromePGE,
        Self::Bauxite,
        Self::Coal,
        Self::OilGas,
        Self::Peat,
        Self::TimberFuel,
        Self::Salt,
        Self::FlintObsidian,
        Self::BuildingStone,
        Self::GemsDiamonds,
    ];

    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Copper => "Copper (Cu)",
            Self::Tin => "Tin & Tungsten (Sn)",
            Self::Iron => "Iron Ore (Fe)",
            Self::Gold => "Gold (Au)",
            Self::SilverLeadZinc => "Silver / Lead / Zinc",
            Self::NickelChromePGE => "Nickel / Chrome / PGE",
            Self::Bauxite => "Bauxite (Aluminum)",
            Self::Coal => "Coal Seams",
            Self::OilGas => "Oil & Natural Gas",
            Self::Peat => "Peat Bogs",
            Self::TimberFuel => "Timber / Charcoal Fuel",
            Self::Salt => "Rock & Pan Salt",
            Self::FlintObsidian => "Flint, Obsidian & Jade",
            Self::BuildingStone => "Building Stone & Clay",
            Self::GemsDiamonds => "Gems & Diamonds",
        }
    }

    pub fn map_rgb(self) -> [u8; 3] {
        match self {
            Self::Copper => [232, 134, 62],
            Self::Tin => [92, 214, 210],
            Self::Iron => [198, 66, 62],
            Self::Gold => [248, 210, 64],
            Self::SilverLeadZinc => [174, 192, 218],
            Self::NickelChromePGE => [118, 212, 128],
            Self::Bauxite => [226, 120, 108],
            Self::Coal => [52, 56, 68],
            Self::OilGas => [116, 84, 168],
            Self::Peat => [124, 96, 62],
            Self::TimberFuel => [64, 152, 76],
            Self::Salt => [236, 240, 248],
            Self::FlintObsidian => [146, 152, 168],
            Self::BuildingStone => [206, 184, 146],
            Self::GemsDiamonds => [236, 98, 196],
        }
    }

    /// Higher priority breaks ties so scarce strategic metals (Tin, Gold, Gems) aren't buried
    /// under common commodities (Iron, Building Stone).
    #[inline]
    pub fn scarcity_priority(self) -> u8 {
        match self {
            Self::Tin => 10,
            Self::GemsDiamonds => 9,
            Self::Gold => 8,
            Self::NickelChromePGE => 7,
            Self::Copper => 6,
            Self::SilverLeadZinc => 6,
            Self::OilGas => 5,
            Self::Bauxite => 5,
            Self::Coal => 4,
            Self::Salt => 4,
            Self::Iron => 3,
            Self::FlintObsidian => 3,
            Self::Peat => 2,
            Self::BuildingStone => 1,
            Self::TimberFuel => 1,
        }
    }
}

/// Historical technological age filtering which resources are reachable & usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TechAge {
    Stone,
    Copper,
    #[default]
    Bronze,
    Iron,
    Industrial,
    AllResources,
}

impl TechAge {
    pub const ALL: [Self; 6] = [
        Self::Stone,
        Self::Copper,
        Self::Bronze,
        Self::Iron,
        Self::Industrial,
        Self::AllResources,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Stone => "Stone Age (Flint / Obsidian / Salt)",
            Self::Copper => "Copper Age (Native Cu / Gold / Salt)",
            Self::Bronze => "Bronze Age (Cu / Sn / Ag-Pb / Au)",
            Self::Iron => "Iron Age (Fe / Cu / Sn / Salt / Coal)",
            Self::Industrial => "Industrial Age (Bulk Metals / Coal / Oil)",
            Self::AllResources => "All Deposits (Combined)",
        }
    }

    pub fn active_resources(self) -> &'static [ResourceKind] {
        match self {
            Self::Stone => &[
                ResourceKind::FlintObsidian,
                ResourceKind::Salt,
                ResourceKind::BuildingStone,
                ResourceKind::GemsDiamonds,
            ],
            Self::Copper => &[
                ResourceKind::Copper,
                ResourceKind::Gold,
                ResourceKind::Salt,
                ResourceKind::FlintObsidian,
            ],
            Self::Bronze => &[
                ResourceKind::Copper,
                ResourceKind::Tin,
                ResourceKind::Gold,
                ResourceKind::SilverLeadZinc,
                ResourceKind::Salt,
                ResourceKind::GemsDiamonds,
            ],
            Self::Iron => &[
                ResourceKind::Iron,
                ResourceKind::Copper,
                ResourceKind::Tin,
                ResourceKind::SilverLeadZinc,
                ResourceKind::Gold,
                ResourceKind::Salt,
                ResourceKind::Coal,
            ],
            Self::Industrial => &[
                ResourceKind::Iron,
                ResourceKind::Copper,
                ResourceKind::Coal,
                ResourceKind::OilGas,
                ResourceKind::Bauxite,
                ResourceKind::NickelChromePGE,
                ResourceKind::Gold,
                ResourceKind::SilverLeadZinc,
                ResourceKind::Tin,
                ResourceKind::GemsDiamonds,
            ],
            Self::AllResources => &ResourceKind::ALL,
        }
    }

    /// Richness cut-off threshold (earlier ages need richer, near-surface deposits!).
    #[inline]
    pub fn min_cutoff(self) -> f32 {
        match self {
            Self::Stone => 0.34,
            Self::Copper => 0.42,
            Self::Bronze => 0.34,
            Self::Iron => 0.28,
            Self::Industrial => 0.20,
            Self::AllResources => 0.25,
        }
    }
}

/// Display filter for the `MineralResources` map overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResourceViewMode {
    ByTechAge(TechAge),
    BronzePotential,
    IronPotential,
    FuelPotential,
    SingleResource(ResourceKind),
}

impl Default for ResourceViewMode {
    fn default() -> Self {
        Self::ByTechAge(TechAge::Bronze)
    }
}

impl ResourceViewMode {
    pub fn label(self) -> String {
        match self {
            Self::ByTechAge(a) => a.label().to_owned(),
            Self::BronzePotential => "Bronze Age Potential (Cu × Sn × Fuel)".to_owned(),
            Self::IronPotential => "Iron Age Potential (Fe × Fuel)".to_owned(),
            Self::FuelPotential => "Fuel Potential (Timber / Peat / Coal)".to_owned(),
            Self::SingleResource(r) => format!("Single: {}", r.label()),
        }
    }
}

/// Optional tectonic boundary & crust slices passed from `TectonicState` without coupling crates.
pub struct GeologyTectonicHints<'a> {
    /// Raw `BoundaryKind as u8` per cell (`0=Interior, 1=CC_Conv, 2=OC_Subd, 3=OO_Subd, 4=OO_Div, 5=CC_Div, 6=Transform`).
    pub boundary_kind_u8: &'a [u8],
    pub boundary_stress: &'a [f32],
    pub crust_thickness_km: &'a [f32],
    pub crust_age_ma: &'a [f32],
    pub hotspot_units: &'a [DVec3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeologyConfig {
    pub seed: u64,
    /// Scales overall mineral deposit abundance (`0.4..=2.0`, default `1.0`).
    pub deposit_richness_scale: f32,
    /// Downstream reach in km for river placer gold/tin/gem transport (`10..=250`, default `75`).
    pub placer_reach_km: f32,
    /// Strength of optional Lithology-to-Terrain differential erosion feedback (`0.0..=1.5`, default `0.7`).
    pub lithology_feedback_strength: f32,
}

impl Default for GeologyConfig {
    fn default() -> Self {
        Self {
            seed: 4242,
            deposit_richness_scale: 1.0,
            placer_reach_km: 75.0,
            lithology_feedback_strength: 0.70,
        }
    }
}

/// Named mineral district summary for UI tables and GeoJSON / CSV worldbuilding exports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceDistrict {
    pub name: String,
    pub resource: ResourceKind,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub peak_richness: f32,
    pub rock_host: RockClass,
    pub origin_story: String,
}

/// Complete planetary surface geology, lithology, and mineral deposit dataset.
#[derive(Debug, Clone)]
pub struct GeologyState {
    pub mesh_level: u8,
    pub rock_class: Vec<RockClass>,
    pub sediment_cover_km: Vec<f32>,
    pub exhumation_km: Vec<f32>,
    /// Surficial sediment sub-flags used by `food.rs` for soil pedogenesis.
    pub is_alluvium: Vec<bool>,
    pub is_loess: Vec<bool>,
    pub is_till: Vec<bool>,
    pub is_erg: Vec<bool>,
    /// Climate-adjusted mechanical hardness (`0.1..0.9`) for Lithology-to-Terrain feedback.
    pub hardness: Vec<f32>,
    /// Chemical/karst solubility (`0..1`) per cell.
    pub solubility: Vec<f32>,
    /// Per-commodity richness (`0..1`) per cell across all 15 `ResourceKind`s.
    pub resource_richness: [Vec<f32>; ResourceKind::COUNT],
    pub bronze_potential: Vec<f32>,
    pub iron_potential: Vec<f32>,
    pub fuel_potential: Vec<f32>,
    /// Land-only rock composition share sorted descending `(RockClass, pct 0..100)`.
    pub rock_coverage: Vec<(RockClass, f32)>,
    /// Notable rich mineral districts for UI & GeoJSON/CSV export.
    pub districts: Vec<ResourceDistrict>,
}

impl GeologyState {
    /// Returns the dominant visible `(ResourceKind, richness)` at `cell` for a `TechAge`.
    pub fn dominant_resource_for_age(&self, cell: usize, age: TechAge) -> Option<(ResourceKind, f32)> {
        let cutoff = age.min_cutoff();
        let mut best: Option<(ResourceKind, f32)> = None;
        for &rk in age.active_resources() {
            let v = self.resource_richness[rk.idx()][cell];
            if v < cutoff {
                continue;
            }
            match best {
                None => best = Some((rk, v)),
                Some((bk, bv)) => {
                    // Higher grade wins; near-ties go to scarcer strategic metal (Tin over Copper, etc.)
                    if v > bv + 0.10
                        || ((v - bv).abs() <= 0.10
                            && rk.scarcity_priority() > bk.scarcity_priority())
                    {
                        best = Some((rk, v));
                    }
                }
            }
        }
        best
    }

    /// Maps a cell to an RGB color for the `MineralResources` overlay.
    pub fn resource_overlay_rgb(&self, cell: usize, is_land: bool, mode: ResourceViewMode) -> [u8; 3] {
        let base_bg = if is_land { [46, 52, 62] } else { [18, 30, 48] };
        let tint_with = |col: [u8; 3], val: f32| -> [u8; 3] {
            let t = val.clamp(0.0, 1.0);
            let boost = if t > 0.70 { 1.15 } else { 1.0 };
            [
                ((base_bg[0] as f32 * (1.0 - t) + col[0] as f32 * t) * boost).clamp(0.0, 255.0) as u8,
                ((base_bg[1] as f32 * (1.0 - t) + col[1] as f32 * t) * boost).clamp(0.0, 255.0) as u8,
                ((base_bg[2] as f32 * (1.0 - t) + col[2] as f32 * t) * boost).clamp(0.0, 255.0) as u8,
            ]
        };

        match mode {
            ResourceViewMode::ByTechAge(age) => {
                if let Some((rk, v)) = self.dominant_resource_for_age(cell, age) {
                    let norm = ((v - age.min_cutoff()) / (1.0 - age.min_cutoff()).max(0.1))
                        .clamp(0.0, 1.0)
                        .powf(0.75);
                    tint_with(rk.map_rgb(), 0.30 + 0.70 * norm)
                } else {
                    base_bg
                }
            }
            ResourceViewMode::BronzePotential => {
                let v = self.bronze_potential[cell];
                if v < 0.08 {
                    base_bg
                } else {
                    tint_with([228, 168, 72], v.powf(0.70))
                }
            }
            ResourceViewMode::IronPotential => {
                let v = self.iron_potential[cell];
                if v < 0.08 {
                    base_bg
                } else {
                    tint_with([216, 84, 72], v.powf(0.70))
                }
            }
            ResourceViewMode::FuelPotential => {
                let v = self.fuel_potential[cell];
                if v < 0.08 {
                    base_bg
                } else {
                    tint_with([96, 198, 112], v.powf(0.75))
                }
            }
            ResourceViewMode::SingleResource(rk) => {
                let v = self.resource_richness[rk.idx()][cell];
                if v < 0.14 {
                    base_bg
                } else {
                    let norm = ((v - 0.14) / 0.86).clamp(0.0, 1.0).powf(0.72);
                    tint_with(rk.map_rgb(), 0.25 + 0.75 * norm)
                }
            }
        }
    }

    /// Lists top resources present at `cell` (`richness >= 0.20`), sorted by richness descending.
    pub fn cell_resources(&self, cell: usize) -> Vec<(ResourceKind, f32)> {
        let mut out: Vec<(ResourceKind, f32)> = ResourceKind::ALL
            .iter()
            .filter_map(|&rk| {
                let v = self.resource_richness[rk.idx()][cell];
                if v >= 0.20 { Some((rk, v)) } else { None }
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes surface bedrock composition, lithology hardness, mineral/fuel/stone/gem deposits,
/// downstream river placers, and top named mineral districts.
pub fn solve_geology(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: Option<&AnnualClimate>,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    tectonics: Option<&GeologyTectonicHints<'_>>,
    cfg: &GeologyConfig,
) -> GeologyState {
    let n = mesh.cell_count();
    let sea = params.sea_level_m as f32;
    let max_el = params.max_elevation_m as f32;
    let land_h = (max_el - sea).max(500.0);
    let step_km = mesh.mean_spacing_km(params.radius_km()).max(5.0) as f32;
    let seed_i = (cfg.seed & 0x7fff_ffff) as i32;

    // Regional mean elevation & local relief (~1-ring / 2-ring neighborhood) for valley/ridge outcrop cutting
    let mut local_mean_el = vec![0.0_f32; n];
    local_mean_el.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let nbrs = mesh.cell_neighbors(i);
        let mut s = terrain.elevation_m[i];
        for &nb in nbrs {
            s += terrain.elevation_m[nb as usize];
        }
        *dst = s / (nbrs.len() + 1) as f32;
    });
    let mut reg_el = local_mean_el.clone();
    let mut tmp_el = vec![0.0_f32; n];
    for _ in 0..3 {
        tmp_el.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let nbrs = mesh.cell_neighbors(i);
            let mut s = reg_el[i] * 1.5;
            for &nb in nbrs {
                s += reg_el[nb as usize];
            }
            *dst = s / (nbrs.len() as f32 + 1.5);
        });
        std::mem::swap(&mut reg_el, &mut tmp_el);
    }

    // Multi-scale coherent noise fields for geological provinces, formations, craton greenstones & districts
    let mut prov_n = FastNoiseLite::with_seed(seed_i.wrapping_add(101));
    prov_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    prov_n.set_fractal_type(Some(FractalType::FBm));
    prov_n.set_fractal_octaves(Some(3));
    prov_n.set_frequency(Some(2.1));

    let mut form_n = FastNoiseLite::with_seed(seed_i.wrapping_add(733));
    form_n.set_noise_type(Some(NoiseType::OpenSimplex2));
    form_n.set_fractal_type(Some(FractalType::FBm));
    form_n.set_fractal_octaves(Some(3));
    form_n.set_frequency(Some(5.2));

    let mut dist_a = FastNoiseLite::with_seed(seed_i.wrapping_add(2029));
    dist_a.set_noise_type(Some(NoiseType::OpenSimplex2));
    dist_a.set_fractal_type(Some(FractalType::FBm));
    dist_a.set_fractal_octaves(Some(3));
    dist_a.set_frequency(Some(7.8));

    let mut dist_b = FastNoiseLite::with_seed(seed_i.wrapping_add(4093));
    dist_b.set_noise_type(Some(NoiseType::OpenSimplex2));
    dist_b.set_fractal_type(Some(FractalType::Ridged));
    dist_b.set_fractal_octaves(Some(3));
    dist_b.set_frequency(Some(9.2));

    let mut dist_c = FastNoiseLite::with_seed(seed_i.wrapping_add(8191));
    dist_c.set_noise_type(Some(NoiseType::OpenSimplex2));
    dist_c.set_fractal_type(Some(FractalType::FBm));
    dist_c.set_fractal_octaves(Some(2));
    dist_c.set_frequency(Some(6.4));

    let mut rock_class = vec![RockClass::OceanFloor; n];
    let mut sediment_cover_km = vec![0.0_f32; n];
    let mut exhumation_km = vec![0.0_f32; n];
    let mut is_alluvium = vec![false; n];
    let mut is_loess = vec![false; n];
    let mut is_till = vec![false; n];
    let mut is_erg = vec![false; n];
    let mut hardness = vec![0.5_f32; n];
    let mut solubility = vec![0.0_f32; n];

    let mut res: [Vec<f32>; ResourceKind::COUNT] = std::array::from_fn(|_| vec![0.0_f32; n]);
    let rich_scale = cfg.deposit_richness_scale.clamp(0.3, 2.5);

    // 1. Classify Surface Rock Class, Cover/Exhumation Column, and Lithology in parallel
    struct CellGeoOut {
        rock: RockClass,
        cover_km: f32,
        exhum_km: f32,
        alluv: bool,
        loess: bool,
        till: bool,
        erg: bool,
        hard: f32,
        sol: f32,
        // Geological setting indicators for resource synthesis
        is_arc: f32,
        is_collision: f32,
        is_rift: f32,
        is_foreland: f32,
        is_craton: f32,
        is_lip: f32,
        precip_mm: f32,
        temp_c: f32,
        aridity: f32,
    }

    let cell_geo: Vec<CellGeoOut> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = mesh.pos_dvec3(i);
            let (lat_rad, _) = lat_lon_from_unit(p);
            let abs_lat = lat_rad.abs().to_degrees() as f32;
            let is_land = terrain.land_mask[i];
            let el = terrain.elevation_m[i];
            let el_above = (el - sea).max(0.0);
            let el_norm = (el_above / land_h).clamp(0.0, 1.0);
            let relief_m = (el - reg_el[i]).abs();
            let slope_m_km = (el - local_mean_el[i]).abs() / step_km.max(1.0);

            // Climate proxies (exact from AnnualClimate when simulated, else latitudinal fallback)
            let (temp_c, precip_mm, aridity) = if let Some(clim) = climate {
                let c_cell = if clim.sim_mesh.level == mesh.level {
                    i
                } else {
                    clim.sim_mesh.locate_cell(p)
                };
                let t: f32 = clim.mean_air_temp_c.get(c_cell).copied().unwrap_or(14.0);
                let pr: f32 = clim.annual_precip_mm.get(c_cell).copied().unwrap_or(750.0);
                let pet: f32 = (350.0_f32 + 38.0 * (t + 5.0).max(0.0)).max(120.0);
                (t, pr, (pr / pet).clamp(0.0, 4.0))
            } else {
                let t = (27.0 - 46.0 * (abs_lat / 90.0).powf(1.4) - (el_above / 1000.0) * 6.0)
                    .clamp(-55.0, 45.0);
                let pr = if abs_lat < 12.0 {
                    1850.0
                } else if abs_lat < 32.0 {
                    320.0
                } else if abs_lat < 62.0 {
                    880.0
                } else {
                    260.0
                };
                let pet = (350.0 + 38.0 * (t + 5.0).max(0.0)).max(120.0);
                (t, pr, (pr / pet).clamp(0.0, 4.0))
            };

            let n_prov = prov_n.get_noise_3d(p.x, p.y, p.z); // -1..1
            let n_form = form_n.get_noise_3d(p.x, p.y, p.z); // -1..1
            let n_belt = dist_b.get_noise_3d(p.x, p.y, p.z) * 0.5 + 0.5; // 0..1

            if !is_land {
                let depth_m = (sea - el).max(0.0);
                let is_shelf = depth_m < 350.0;
                let rock = if terrain
                    .relief_mask
                    .get(i)
                    .copied()
                    .unwrap_or(TerrainRegionKind::Auto)
                    == TerrainRegionKind::OceanRidge
                {
                    RockClass::Basalt
                } else {
                    RockClass::OceanFloor
                };
                return CellGeoOut {
                    rock,
                    cover_km: if is_shelf { 2.5 } else { 0.4 },
                    exhum_km: 0.0,
                    alluv: false,
                    loess: false,
                    till: false,
                    erg: false,
                    hard: 0.5,
                    sol: 0.0,
                    is_arc: 0.0,
                    is_collision: 0.0,
                    is_rift: 0.0,
                    is_foreland: if is_shelf { 0.65 } else { 0.0 },
                    is_craton: 0.0,
                    is_lip: 0.0,
                    precip_mm,
                    temp_c,
                    aridity,
                };
            }

            // Tectonic setting signals (from TectonicState when available, else closed-form from relief + elevation!)
            let rmask = terrain
                .relief_mask
                .get(i)
                .copied()
                .unwrap_or(TerrainRegionKind::Auto);
            let mut is_arc = 0.0_f32;
            let mut is_collision = 0.0_f32;
            let mut is_rift = 0.0_f32;
            let mut is_foreland = 0.0_f32;
            let mut is_craton = 0.0_f32;
            let mut is_lip = 0.0_f32;

            if let Some(tec) = tectonics {
                let bk = tec.boundary_kind_u8.get(i).copied().unwrap_or(0);
                let st = tec.boundary_stress.get(i).copied().unwrap_or(0.0).abs();
                let thick = tec.crust_thickness_km.get(i).copied().unwrap_or(34.0);
                let age = tec.crust_age_ma.get(i).copied().unwrap_or(800.0);
                match bk {
                    1 => is_collision = (0.65 + 0.35 * st).clamp(0.0, 1.0),
                    2 | 3 => is_arc = (0.65 + 0.35 * st).clamp(0.0, 1.0),
                    5 => is_rift = (0.65 + 0.35 * st).clamp(0.0, 1.0),
                    _ => {}
                }
                if thick > 44.0 {
                    is_collision = is_collision.max(((thick - 42.0) / 22.0).clamp(0.0, 1.0));
                }
                if age > 1050.0 && el_norm < 0.22 {
                    is_craton = ((age - 950.0) / 900.0).clamp(0.0, 1.0);
                }
                for &hs in tec.hotspot_units {
                    let d_km = p.dot(hs).clamp(-1.0, 1.0).acos() * params.radius_km();
                    if d_km < 550.0 {
                        is_lip = is_lip.max((1.0 - d_km as f32 / 550.0).powf(1.5));
                    }
                }
            }

            // Supplement from painted relief masks & closed-form geomorphology (works on Earth/imported/two-tone maps!)
            match rmask {
                TerrainRegionKind::ExtremePeaks | TerrainRegionKind::Mountains => {
                    if n_prov > 0.05 {
                        is_collision = is_collision.max(0.85);
                    } else {
                        is_arc = is_arc.max(0.80);
                    }
                }
                TerrainRegionKind::RiftValley => is_rift = is_rift.max(0.95),
                TerrainRegionKind::Highlands | TerrainRegionKind::Cliffs => {
                    is_lip = is_lip.max(smoothstep(0.20, 0.70, n_prov) * 0.80);
                    is_craton = is_craton.max(smoothstep(-0.1, -0.65, n_prov) * 0.70);
                }
                TerrainRegionKind::Flatlands | TerrainRegionKind::Lowlands => {
                    is_foreland = is_foreland.max(0.55);
                }
                _ => {
                    // Infer belts from elevation/slope when unpainted
                    if el_norm > 0.32 || slope_m_km > 18.0 {
                        if n_prov > 0.0 {
                            is_collision = is_collision.max(smoothstep(0.24, 0.60, el_norm));
                        } else {
                            is_arc = is_arc.max(smoothstep(0.22, 0.55, el_norm));
                        }
                    } else if el_norm < 0.14 && relief_m < 280.0 {
                        if n_prov > 0.15 {
                            is_foreland = is_foreland.max(0.70);
                        } else {
                            is_craton = is_craton.max(smoothstep(0.15, -0.45, n_prov));
                        }
                    }
                    if n_prov > 0.62 && el_norm > 0.10 && el_norm < 0.36 {
                        is_lip = is_lip.max(smoothstep(0.62, 0.88, n_prov) * 0.75);
                    }
                    if n_prov < -0.58 && el_norm < 0.12 {
                        is_rift = is_rift.max(smoothstep(-0.58, -0.82, n_prov) * 0.70);
                    }
                }
            }

            // Surficial young sediments from real Hydrology + Cryosphere + Arid climate!
            let q = hydrology
                .and_then(|h| h.discharge_m3s.get(i).copied())
                .unwrap_or(0.0);
            let lake_k = hydrology
                .and_then(|h| h.lake_kind.get(i).copied())
                .unwrap_or(LakeKind::None);
            let is_endo = hydrology
                .and_then(|h| h.basin_is_endorheic.get(i).copied())
                .unwrap_or(false);
            let ice_m = cryosphere
                .and_then(|c| c.ice_thickness_m.get(i).copied())
                .unwrap_or(0.0);

            let alluv = (q >= 320.0 && slope_m_km < 12.0 && el_norm < 0.18)
                || (el_norm < 0.045 && slope_m_km < 5.0 && precip_mm > 350.0);
            let till = ice_m > 15.0
                || (abs_lat > 46.0 && temp_c < 5.0 && el_norm < 0.20 && n_form > 0.25);
            let erg = aridity < 0.22 && slope_m_km < 8.0 && el_norm < 0.20 && !alluv;
            // Loess downwind of cold mid-latitude margins (30°–58°, never tropics!)
            let loess = (30.0..=58.0).contains(&abs_lat)
                && aridity >= 0.25
                && aridity <= 1.05
                && slope_m_km < 9.0
                && !alluv
                && n_form > 0.32;

            // Rock column: sediment cover thickness vs basement exhumation depth (km)
            let mut cover_km = (1.8 * is_foreland + 2.2 * is_rift + 1.4 * (1.0 - el_norm))
                * (0.55 + 0.45 * (n_form * 0.5 + 0.5))
                - (el_above / 1000.0 - 1.2).max(0.0) * 0.95
                - if till { 0.4 } else { 0.0 };
            if is_craton > 0.55 && n_form < 0.05 {
                cover_km -= 1.2; // exposed crystalline shield (Canadian/Baltic/Pilbara style)
            }
            cover_km = cover_km.max(0.0);

            let exhum_km = (12.0 * is_craton
                + 9.5 * is_collision * (0.4 + 0.6 * n_belt)
                + 5.5 * is_arc * (0.3 + 0.7 * n_belt)
                + (el_above / 1000.0) * 1.4
                - cover_km * 0.8)
                .clamp(0.0, 28.0);

            // Pick exposed surface rock class from top of column down (matching GLiM calibration)
            let rock = if alluv || erg || loess || (till && cover_km < 0.45 && n_form > 0.42) {
                RockClass::YoungSediment
            } else if is_lip > 0.48 {
                RockClass::Basalt
            } else if is_arc > 0.52 && exhum_km < 4.5 {
                if el_norm > 0.25 {
                    RockClass::AndesiteRhyolite
                } else {
                    RockClass::Basalt
                }
            } else if cover_km > 0.35 && is_collision < 0.70 {
                // Exposed sedimentary strata cut by local relief
                let strata = (n_form + (el - reg_el[i]) / 1200.0).clamp(-1.5, 1.5);
                if (lake_k == LakeKind::SaltFlatPlaya
                    || lake_k == LakeKind::SalineEndorheic
                    || (is_endo && aridity < 0.28))
                    && n_form > 0.25
                {
                    RockClass::EvaporiteSalt
                } else if abs_lat < 36.0 && strata > 0.28 && is_foreland > 0.25 {
                    RockClass::Limestone
                } else if strata > -0.10 {
                    RockClass::Sandstone
                } else {
                    RockClass::Shale
                }
            } else if is_collision > 0.48 {
                if n_belt > 0.82 && n_form < -0.25 {
                    RockClass::Ophiolite
                } else if exhum_km > 15.0 {
                    if n_form > 0.25 {
                        RockClass::Granite
                    } else {
                        RockClass::Gneiss
                    }
                } else if exhum_km > 6.0 {
                    if n_form > 0.42 {
                        RockClass::Granite
                    } else {
                        RockClass::SlateSchist
                    }
                } else {
                    RockClass::Sandstone
                }
            } else if is_arc > 0.45 {
                if exhum_km >= 4.5 {
                    RockClass::Granite
                } else {
                    RockClass::AndesiteRhyolite
                }
            } else if is_craton > 0.35 {
                if n_belt > 0.68 {
                    RockClass::Greenstone
                } else {
                    RockClass::CratonShield
                }
            } else if exhum_km > 14.0 {
                RockClass::Gneiss
            } else if exhum_km > 6.5 {
                RockClass::SlateSchist
            } else if n_form > 0.15 {
                RockClass::Sandstone
            } else {
                RockClass::Shale
            };

            let hard = rock.effective_hardness(precip_mm, temp_c);
            let sol = rock.solubility();

            CellGeoOut {
                rock,
                cover_km,
                exhum_km,
                alluv,
                loess,
                till,
                erg,
                hard,
                sol,
                is_arc,
                is_collision,
                is_rift,
                is_foreland,
                is_craton,
                is_lip,
                precip_mm,
                temp_c,
                aridity,
            }
        })
        .collect();

    for (i, g) in cell_geo.iter().enumerate() {
        rock_class[i] = g.rock;
        sediment_cover_km[i] = g.cover_km;
        exhumation_km[i] = g.exhum_km;
        is_alluvium[i] = g.alluv;
        is_loess[i] = g.loess;
        is_till[i] = g.till;
        is_erg[i] = g.erg;
        hardness[i] = g.hard;
        solubility[i] = g.sol;
    }

    // 2. Synthesize 15 Mineral, Metal, Fuel, Stone & Gem Deposit Systems in parallel
    //    (decoupled by association noise so deposits cluster into distinct, realistic districts!)
    let cell_res: Vec<[f32; ResourceKind::COUNT]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut out = [0.0_f32; ResourceKind::COUNT];
            let g = &cell_geo[i];
            let p = mesh.pos_dvec3(i);
            let is_land = terrain.land_mask[i];
            let el = terrain.elevation_m[i];
            let depth_m = (sea - el).max(0.0);

            // Decoupled association district masks (each peaked in distinct provinces!)
            let d_cu = smoothstep(0.18, 0.72, dist_a.get_noise_3d(p.x + 1.1, p.y - 2.3, p.z + 0.5));
            let d_sn = smoothstep(0.42, 0.84, dist_a.get_noise_3d(p.x - 4.7, p.y + 3.1, p.z - 2.8));
            let d_au = smoothstep(0.32, 0.78, dist_b.get_noise_3d(p.x + 3.3, p.y + 1.7, p.z - 4.2));
            let d_pb = smoothstep(0.22, 0.74, dist_c.get_noise_3d(p.x - 2.2, p.y - 3.9, p.z + 2.6));
            let d_fe = smoothstep(0.02, 0.65, dist_c.get_noise_3d(p.x + 5.1, p.y + 2.4, p.z + 1.9));
            let d_mafic = smoothstep(0.34, 0.82, dist_a.get_noise_3d(p.x - 1.9, p.y + 5.3, p.z + 3.7));
            let d_pet = smoothstep(0.16, 0.72, dist_c.get_noise_3d(p.x + 2.7, p.y - 5.1, p.z - 1.4));
            let d_gem = smoothstep(0.46, 0.88, dist_b.get_noise_3d(p.x - 5.5, p.y - 1.2, p.z + 4.9));

            // Offshore continental shelf oil & gas
            if !is_land {
                if depth_m < 320.0 && g.cover_km > 1.0 {
                    out[ResourceKind::OilGas.idx()] = (0.72 * d_pet * rich_scale).clamp(0.0, 1.0);
                }
                return out;
            }

            let slope_m_km = (el - local_mean_el[i]).abs() / step_km.max(1.0);
            let lake_k = hydrology
                .and_then(|h| h.lake_kind.get(i).copied())
                .unwrap_or(LakeKind::None);
            let is_endo = hydrology
                .and_then(|h| h.basin_is_endorheic.get(i).copied())
                .unwrap_or(false);

            // Copper: Porphyry arcs + VMS ophiolites + Rift flood basalts + Supergene arid enrichment
            let supergene = if g.temp_c > 12.0 && g.aridity < 0.55 { 1.28 } else { 1.0 };
            let cu_host = (g.is_arc * 0.95)
                .max(if g.rock == RockClass::Ophiolite { 0.88 } else { 0.0 })
                .max(g.is_lip * g.is_rift * 0.95)
                .max(if g.rock == RockClass::Granite { 0.52 } else { 0.0 });
            out[ResourceKind::Copper.idx()] = (cu_host * d_cu * supergene * rich_scale).clamp(0.0, 1.0);

            // Tin & Tungsten: deliberately SCARCE — inboard collision S-type granites & mature arcs only!
            let sn_host = if g.rock == RockClass::Granite || g.is_collision > 0.55 {
                (g.is_collision * 0.85 + g.is_arc * 0.35).min(1.0)
            } else {
                0.0
            };
            out[ResourceKind::Tin.idx()] = (sn_host * d_sn * 0.95 * rich_scale).clamp(0.0, 1.0);

            // Iron: common — BIF on cratons/greenstones, skarn/veins in belts, tropical laterite, cool bog iron
            let fe_bif: f32 = if matches!(g.rock, RockClass::Greenstone | RockClass::CratonShield) { 0.78 } else { 0.0 };
            let fe_belt = (g.is_collision * 0.55).max(g.is_arc * 0.50);
            let fe_laterite: f32 = if g.temp_c > 20.0 && g.precip_mm > 1100.0 && slope_m_km < 9.0 { 0.65 } else { 0.0 };
            let fe_bog: f32 = if g.temp_c > -2.0 && g.temp_c < 14.0 && g.aridity > 1.0 && slope_m_km < 6.0 { 0.55 } else { 0.0 };
            let fe_host = fe_bif.max(fe_belt).max(fe_laterite).max(fe_bog);
            out[ResourceKind::Iron.idx()] = (fe_host * (0.35 + 0.65 * d_fe) * rich_scale).clamp(0.0, 1.0);

            // Gold: Orogenic collision sutures, Greenstone belts, Epithermal arcs
            let au_base: f32 = if g.rock == RockClass::Greenstone { 0.95 } else { 0.0 };
            let au_host = au_base
                .max(g.is_collision * 0.80)
                .max(g.is_arc * 0.78);
            out[ResourceKind::Gold.idx()] = (au_host * d_au * rich_scale).clamp(0.0, 1.0);

            // Silver / Lead / Zinc: MVT in foreland limestones, SEDEX in rift basins, arc veins
            let pb_base: f32 = if g.rock == RockClass::Limestone { 0.85 } else { 0.0 };
            let pb_host = pb_base
                .max(g.is_rift * 0.85)
                .max(g.is_arc * 0.65);
            out[ResourceKind::SilverLeadZinc.idx()] = (pb_host * d_pb * rich_scale).clamp(0.0, 1.0);

            // Nickel / Chrome / PGE: Mafic LIPs at craton edges, Ophiolites, Tropical Ni-laterite
            let ni_host = (g.is_lip * (0.45 + 0.55 * g.is_craton))
                .max(if g.rock == RockClass::Ophiolite { 0.85 } else { 0.0 })
                .max(if g.rock == RockClass::Basalt && g.temp_c > 20.0 && g.precip_mm > 1200.0 { 0.72 } else { 0.0 });
            out[ResourceKind::NickelChromePGE.idx()] = (ni_host * d_mafic * rich_scale).clamp(0.0, 1.0);

            // Bauxite (Aluminum): Hot, wet, flat tropical weathering over basalt/granite/shale
            if g.temp_c > 21.0 && g.precip_mm > 1200.0 && slope_m_km < 8.0 {
                let bx_rock = match g.rock {
                    RockClass::Basalt | RockClass::AndesiteRhyolite => 0.95,
                    RockClass::Granite | RockClass::Shale | RockClass::Gneiss => 0.72,
                    _ => 0.35,
                };
                out[ResourceKind::Bauxite.idx()] = (bx_rock * (0.4 + 0.6 * d_fe) * rich_scale).clamp(0.0, 1.0);
            }

            // Coal: Sedimentary foreland / rift basins in wet belts (or historical wet belts via cover)
            if matches!(g.rock, RockClass::Shale | RockClass::Sandstone) && g.cover_km > 0.6 {
                let wet_belt = if g.precip_mm > 650.0 || g.is_foreland > 0.45 { 0.88 } else { 0.35 };
                out[ResourceKind::Coal.idx()] = (wet_belt * d_pet * rich_scale).clamp(0.0, 1.0);
            }

            // Oil & Gas: Foreland fold-belt traps, rift basins, carbonate platforms with thick cover
            if g.cover_km > 1.2 && matches!(g.rock, RockClass::Shale | RockClass::Sandstone | RockClass::Limestone | RockClass::YoungSediment) {
                let trap = (g.is_foreland * 0.90).max(g.is_rift * 0.85);
                out[ResourceKind::OilGas.idx()] = (trap * d_pet * rich_scale).clamp(0.0, 1.0);
            }

            // Peat: Cool, wet, flat poorly drained lowlands
            if g.temp_c > -3.0 && g.temp_c < 15.0 && g.aridity > 0.95 && slope_m_km < 5.5 {
                let peat_v = smoothstep(0.95, 1.75, g.aridity) * (1.0 - slope_m_km / 6.0).clamp(0.0, 1.0);
                out[ResourceKind::Peat.idx()] = (peat_v * (0.5 + 0.5 * d_pb)).clamp(0.0, 1.0);
            }

            // Timber / Charcoal Fuel: driven by forest climate (wet & warm enough for trees)
            if params.has_surface_liquid() && g.temp_c > -2.0 && g.precip_mm > 380.0 {
                let forest = smoothstep(380.0, 1150.0, g.precip_mm)
                    * smoothstep(-2.0, 9.0, g.temp_c)
                    * (1.0 - smoothstep(0.55, 0.85, (el - sea).max(0.0) / land_h));
                out[ResourceKind::TimberFuel.idx()] = forest.clamp(0.0, 1.0);
            }

            // Salt: Evaporite beds, saline lakes, dry playas, arid endorheic pans
            let salt_host = if g.rock == RockClass::EvaporiteSalt
                || lake_k == LakeKind::SalineEndorheic
                || lake_k == LakeKind::SaltFlatPlaya
            {
                0.95
            } else if is_endo && g.aridity < 0.32 && slope_m_km < 6.0 {
                0.78
            } else {
                0.0
            };
            out[ResourceKind::Salt.idx()] = (salt_host * (0.55 + 0.45 * d_pb) * rich_scale).clamp(0.0, 1.0);

            // Flint, Obsidian & Jade (Stone Age prime materials)
            let flint: f32 = if g.rock == RockClass::Limestone { 0.82 } else { 0.0 };
            let obs: f32 = if g.rock == RockClass::AndesiteRhyolite { 0.88 } else { 0.0 };
            let jade: f32 = if g.rock == RockClass::Ophiolite { 0.76 } else { 0.0 };
            let stone_age_host = flint.max(obs).max(jade);
            out[ResourceKind::FlintObsidian.idx()] = (stone_age_host * (0.45 + 0.55 * d_cu)).clamp(0.0, 1.0);

            // Building Stone & Clay: accessible hard stone in hills/uplands or clay on floodplains
            let quarry = if matches!(
                g.rock,
                RockClass::Limestone | RockClass::Sandstone | RockClass::Granite | RockClass::Basalt
            ) {
                0.55 + 0.45 * smoothstep(3.0, 16.0, slope_m_km)
            } else if g.alluv {
                0.62 // brick clay on river plains
            } else {
                0.25
            };
            out[ResourceKind::BuildingStone.idx()] = (quarry * (0.5 + 0.5 * d_fe)).clamp(0.0, 1.0);

            // Gems & Diamonds: Kimberlites on ancient cratons + pegmatites/corundum in collision belts
            let gem_a: f32 = if g.rock == RockClass::CratonShield { 0.85 } else { 0.0 };
            let gem_b: f32 = if g.rock == RockClass::Granite && g.is_collision > 0.5 { 0.88 } else { 0.0 };
            let gem_c: f32 = if g.rock == RockClass::Basalt && g.is_lip > 0.5 { 0.65 } else { 0.0 };
            let gem_host = gem_a.max(gem_b).max(gem_c);
            out[ResourceKind::GemsDiamonds.idx()] = (gem_host * d_gem * rich_scale).clamp(0.0, 1.0);

            out
        })
        .collect();

    for (i, r_arr) in cell_res.into_iter().enumerate() {
        for k in 0..ResourceKind::COUNT {
            res[k][i] = r_arr[k];
        }
    }

    // 3. Downstream River Placer Transport (Gold, Tin, Gems/Diamonds carried down Hydrology flow!)
    if let Some(hydro) = hydrology {
        let max_hops = ((cfg.placer_reach_km.clamp(10.0, 300.0) / step_km).round() as usize).clamp(1, 20);
        let placer_kinds = [
            (ResourceKind::Gold.idx(), 0.74_f32),
            (ResourceKind::Tin.idx(), 0.70_f32),
            (ResourceKind::GemsDiamonds.idx(), 0.80_f32),
        ];
        for &(rk_i, decay) in &placer_kinds {
            let mut placer = res[rk_i].clone();
            for _ in 0..max_hops {
                let prev = placer.clone();
                for c in 0..n {
                    if !terrain.land_mask[c] || prev[c] < 0.25 {
                        continue;
                    }
                    let recv = hydro.flow_receiver.get(c).copied().unwrap_or(u32::MAX);
                    if (recv as usize) < n && terrain.land_mask[recv as usize] {
                        let carried = prev[c] * decay;
                        if carried > placer[recv as usize] {
                            placer[recv as usize] = carried;
                        }
                    }
                }
            }
            for c in 0..n {
                if placer[c] > res[rk_i][c] {
                    res[rk_i][c] = placer[c].clamp(0.0, 1.0);
                }
            }
        }
    }

    // 4. Strategic Potentials (Fuel, Bronze Age = Cu × nearby Sn × Fuel, Iron Age = Fe × Fuel)
    let fuel_potential: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !terrain.land_mask[i] {
                return 0.0;
            }
            res[ResourceKind::TimberFuel.idx()][i]
                .max(res[ResourceKind::Peat.idx()][i] * 0.85)
                .max(res[ResourceKind::Coal.idx()][i] * 1.0)
        })
        .collect();

    // Diffuse Tin gently over ~250 km regional trade reach for Bronze Potential
    let mut tin_trade = res[ResourceKind::Tin.idx()].clone();
    let trade_passes = ((220.0 / step_km).round() as usize).clamp(2, 6);
    let mut t_tmp = vec![0.0_f32; n];
    for _ in 0..trade_passes {
        t_tmp.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let mut mx = tin_trade[i];
            for &nb in mesh.cell_neighbors(i) {
                mx = mx.max(tin_trade[nb as usize] * 0.88);
            }
            *dst = mx;
        });
        std::mem::swap(&mut tin_trade, &mut t_tmp);
    }

    let bronze_potential: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !terrain.land_mask[i] {
                return 0.0;
            }
            let cu = res[ResourceKind::Copper.idx()][i];
            let sn = tin_trade[i];
            let fuel = fuel_potential[i];
            (cu * (0.25 + 0.75 * sn) * (0.30 + 0.70 * fuel)).powf(0.55).clamp(0.0, 1.0)
        })
        .collect();

    let iron_potential: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !terrain.land_mask[i] {
                return 0.0;
            }
            let fe = res[ResourceKind::Iron.idx()][i];
            let fuel = fuel_potential[i];
            (fe * (0.25 + 0.75 * fuel)).powf(0.65).clamp(0.0, 1.0)
        })
        .collect();

    // 5. Land rock coverage summary
    let mut rock_counts = [0usize; 14];
    let mut land_total = 0usize;
    for i in 0..n {
        if terrain.land_mask[i] {
            rock_counts[rock_class[i] as usize] += 1;
            land_total += 1;
        }
    }
    let mut rock_coverage: Vec<(RockClass, f32)> = RockClass::ALL
        .iter()
        .skip(1) // skip OceanFloor for land percentages
        .filter_map(|&rc| {
            let cnt = rock_counts[rc as usize];
            if cnt > 0 && land_total > 0 {
                Some((rc, (cnt as f32 / land_total as f32) * 100.0))
            } else {
                None
            }
        })
        .collect();
    rock_coverage.sort_by(|a, b| b.1.total_cmp(&a.1));

    // 6. Extract Top Named Mineral Districts (well-spaced across the globe for UI & GeoJSON/CSV)
    let mut districts = Vec::new();
    let featured = [
        ResourceKind::Copper,
        ResourceKind::Tin,
        ResourceKind::Iron,
        ResourceKind::Gold,
        ResourceKind::Coal,
        ResourceKind::OilGas,
        ResourceKind::GemsDiamonds,
        ResourceKind::Bauxite,
    ];
    for &rk in &featured {
        let mut peaks: Vec<(usize, f32)> = (0..n)
            .filter(|&i| res[rk.idx()][i] >= 0.62)
            .map(|i| (i, res[rk.idx()][i]))
            .collect();
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut picked_units: Vec<DVec3> = Vec::new();
        for (cell, val) in peaks {
            let u = mesh.pos_dvec3(cell);
            if picked_units
                .iter()
                .any(|&o| u.dot(o).clamp(-1.0, 1.0).acos() < 0.24)
            {
                continue;
            }
            picked_units.push(u);
            let (lat, lon) = lat_lon_from_unit(u);
            let host = rock_class[cell];
            let num = picked_units.len();
            districts.push(ResourceDistrict {
                name: format!("{} District #{num}", rk.label().split(' ').next().unwrap_or("Ore")),
                resource: rk,
                lat_deg: lat.to_degrees(),
                lon_deg: lon.to_degrees(),
                peak_richness: val,
                rock_host: host,
                origin_story: format!(
                    "Hosted in {} (cover {:.1} km, worn {:.1} km)",
                    host.label(),
                    sediment_cover_km[cell],
                    exhumation_km[cell]
                ),
            });
            if picked_units.len() >= 3 {
                break;
            }
        }
    }

    GeologyState {
        mesh_level: mesh.level,
        rock_class,
        sediment_cover_km,
        exhumation_km,
        is_alluvium,
        is_loess,
        is_till,
        is_erg,
        hardness,
        solubility,
        resource_richness: res,
        bronze_potential,
        iron_potential,
        fuel_potential,
        rock_coverage,
        districts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geology_classifies_rocks_and_keeps_tin_scarcer_than_iron() {
        let mesh = GeodesicMesh::build(4);
        let params = PlanetParams::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);
        for i in 0..mesh.cell_count() {
            let p = mesh.pos_dvec3(i);
            if p.x > 0.1 {
                terrain.land_mask[i] = true;
                terrain.elevation_m[i] = if p.z > 0.45 { 3800.0 } else { 320.0 };
            }
        }
        let geo = solve_geology(&mesh, &params, &terrain, None, None, None, None, &GeologyConfig::default());
        assert!(!geo.rock_coverage.is_empty());
        let tin_rich = geo.resource_richness[ResourceKind::Tin.idx()]
            .iter()
            .filter(|&&v| v > 0.35)
            .count();
        let iron_rich = geo.resource_richness[ResourceKind::Iron.idx()]
            .iter()
            .filter(|&&v| v > 0.35)
            .count();
        assert!(
            iron_rich >= tin_rich,
            "Iron ({iron_rich}) should be at least as common as scarce Tin ({tin_rich})"
        );
    }
}
