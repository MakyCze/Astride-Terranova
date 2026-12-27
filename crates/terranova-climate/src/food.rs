//! Soils, Growing Season, Multi-Harvest Staple Crops, Lifestyles & Pre-Industrial
//! Population Carrying Capacity (Milestone 7 — Food & Habitability Engine).
//!
//! Inspired by World Orogen V2 (`v2/js/farming/*`), FAO ECOCROP, Ramankutty et al. 2002,
//! Ruthenberg fallow cultivation intensity, and Binford/Kelly forager densities:
//! - Automatically scales crop harvest cycles & growing seasons to custom planetary year lengths
//!   (e.g., Decillon's 675-day year naturally yields more harvests per planetary year).
//! - Gracefully flags & disables Earth-like agriculture on non-water or dry/airless planets.

use std::collections::VecDeque;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use terranova_core::{GeodesicMesh, LiquidKind, PlanetParams, PlanetTerrain, lat_lon_from_unit};

use crate::cryosphere::CryosphereState;
use crate::geology::{GeologyState, RockClass};
use crate::hydrology::{HydrologyState, LakeKind};
use crate::state::AnnualClimate;

/// Independent agricultural engineering techniques (toggled live without re-running climate!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FarmingTech {
    /// Seasonal flood-recession farming on major river floodplains (renews soil annually).
    pub flood_farming: bool,
    /// Gravity-fed irrigation canals tapping rivers and freshwater lakes.
    pub canals: bool,
    /// Hillslope terracing unlocking steep mountain valleys (e.g. Andes, East Asia).
    pub terraces: bool,
    /// Raised fields & wetland drainage (e.g. chinampas, drained marshes).
    pub raised_fields: bool,
}

impl Default for FarmingTech {
    fn default() -> Self {
        Self {
            flood_farming: true,
            canals: true,
            terraces: false,
            raised_fields: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FoodConfig {
    pub tech: FarmingTech,
    /// Include coastal shallow-shelf marine fishing & freshwater fishing in Gathering lifestyle.
    pub include_fishing: bool,
    /// Apply Ruthenberg fallow cycles on leached/poor soils (prevents unrealistic rainforest densities).
    pub fallow_cycles: bool,
}

impl FoodConfig {
    pub fn default_realistic() -> Self {
        Self {
            tech: FarmingTech::default(),
            include_fishing: true,
            fallow_cycles: true,
        }
    }
}

/// Descriptive soil pedogenesis category per cell.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SoilKind {
    #[default]
    OceanOrBarren = 0,
    RiverAlluvium = 1,
    LoessSilt = 2,
    VolcanicAsh = 3,
    BlackEarthChernozem = 4,
    TemperateLoam = 5,
    LeachedRedLaterite = 6,
    BorealPodzol = 7,
    ThinMountainSoil = 8,
    AridSandOrSalt = 9,
    IceOrPermafrost = 10,
}

impl SoilKind {
    pub const ALL: [Self; 11] = [
        Self::OceanOrBarren,
        Self::RiverAlluvium,
        Self::LoessSilt,
        Self::VolcanicAsh,
        Self::BlackEarthChernozem,
        Self::TemperateLoam,
        Self::LeachedRedLaterite,
        Self::BorealPodzol,
        Self::ThinMountainSoil,
        Self::AridSandOrSalt,
        Self::IceOrPermafrost,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OceanOrBarren => "Ocean / Barren",
            Self::RiverAlluvium => "River Alluvium (Silt)",
            Self::LoessSilt => "Loess Wind-Silt",
            Self::VolcanicAsh => "Volcanic Ash / Basalt Soil",
            Self::BlackEarthChernozem => "Black Earth (Chernozem)",
            Self::TemperateLoam => "Temperate Loam",
            Self::LeachedRedLaterite => "Leached Tropical Laterite",
            Self::BorealPodzol => "Acid Boreal Podzol",
            Self::ThinMountainSoil => "Thin Mountain / Rocky Soil",
            Self::AridSandOrSalt => "Arid Sand / Salt Crust",
            Self::IceOrPermafrost => "Glacial Ice / Permafrost",
        }
    }
}

/// Archetypal dominant food source supported by climate, soil, water & coastline.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StapleKind {
    #[default]
    None = 0,
    Rice = 1,
    WheatBarley = 2,
    MaizeMillet = 3,
    RootsTubers = 4,
    Herding = 5,
    MarineFishing = 6,
    WildForaging = 7,
}

impl StapleKind {
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::Rice,
        Self::WheatBarley,
        Self::MaizeMillet,
        Self::RootsTubers,
        Self::Herding,
        Self::MarineFishing,
        Self::WildForaging,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Uninhabited / Barren",
            Self::Rice => "Paddy Rice",
            Self::WheatBarley => "Wheat & Barley",
            Self::MaizeMillet => "Maize, Millet & Sorghum",
            Self::RootsTubers => "Roots & Tubers",
            Self::Herding => "Pastoral Herding",
            Self::MarineFishing => "Coastal / River Fishing",
            Self::WildForaging => "Wild Plants & Game",
        }
    }

    pub fn map_rgb(self) -> [u8; 3] {
        match self {
            Self::None => [46, 50, 58],
            Self::Rice => [62, 186, 132],
            Self::WheatBarley => [226, 194, 88],
            Self::MaizeMillet => [232, 138, 66],
            Self::RootsTubers => [164, 114, 206],
            Self::Herding => [188, 166, 124],
            Self::MarineFishing => [68, 162, 224],
            Self::WildForaging => [102, 146, 98],
        }
    }
}

/// Primary pre-industrial human/sapient subsistence lifestyle supported at a cell.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LifestyleKind {
    #[default]
    Uninhabited = 0,
    Farming = 1,
    Herding = 2,
    Gathering = 3,
}

impl LifestyleKind {
    pub const ALL: [Self; 4] = [
        Self::Uninhabited,
        Self::Farming,
        Self::Herding,
        Self::Gathering,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Uninhabited => "Uninhabited",
            Self::Farming => "Sedentary Farming",
            Self::Herding => "Pastoral Herding",
            Self::Gathering => "Fishing & Foraging",
        }
    }

    pub fn map_rgb(self) -> [u8; 3] {
        match self {
            Self::Uninhabited => [44, 48, 56],
            Self::Farming => [88, 186, 98],
            Self::Herding => [216, 178, 96],
            Self::Gathering => [78, 164, 212],
        }
    }
}

/// Complete planetary Soils, Farmland, Staples, Lifestyles & Carrying Capacity dataset.
#[derive(Debug, Clone)]
pub struct FoodState {
    pub mesh_level: u8,
    pub is_water_world: bool,
    /// Explanatory message when Earth-like food synthesis is unavailable (e.g., dry/airless/methane world).
    pub unavailable_reason: Option<String>,
    /// Ratio of planet's year length to Earth's (`year_length_earth_days / 365.25`).
    pub year_length_scale: f32,
    pub config: FoodConfig,

    pub soil_fertility: Vec<f32>,
    pub soil_kind: Vec<SoilKind>,
    pub growing_months_rain: Vec<f32>,
    pub growing_months_watered: Vec<f32>,
    pub farmland_score: Vec<f32>,
    /// True when farming here depends on brought river/lake water (e.g. Nile, Mesopotamia).
    pub irrigated_only: Vec<bool>,
    pub best_staple: Vec<StapleKind>,
    pub harvests_per_year: Vec<f32>,
    pub primary_lifestyle: Vec<LifestyleKind>,
    pub people_per_km2: Vec<f32>,

    /// Summary planetary totals (pre-industrial carrying capacity).
    pub total_people: f64,
    pub people_by_lifestyle: [f64; 4],
    pub arable_land_fraction: f32,
    pub mean_soil_fertility: f32,
}

impl FoodState {
    pub fn soil_overlay_rgb(&self, cell: usize, is_land: bool) -> [u8; 3] {
        if !is_land {
            return [22, 38, 62];
        }
        let f = self.soil_fertility[cell].clamp(0.0, 1.0);
        // Barren grey-sand -> olive ochre -> deep rich humus dark-brown/emerald
        if f < 0.25 {
            let t = f / 0.25;
            lerp_rgb([126, 118, 108], [186, 152, 98], t)
        } else if f < 0.60 {
            let t = (f - 0.25) / 0.35;
            lerp_rgb([186, 152, 98], [134, 174, 84], t)
        } else {
            let t = (f - 0.60) / 0.40;
            lerp_rgb([134, 174, 84], [52, 134, 72], t)
        }
    }

    pub fn farmland_overlay_rgb(&self, cell: usize, is_land: bool) -> [u8; 3] {
        if !is_land {
            return [20, 36, 58];
        }
        let v = self.farmland_score[cell].clamp(0.0, 1.0);
        if v < 0.08 {
            return [54, 58, 64];
        }
        if self.irrigated_only[cell] {
            // Teal highlights river-fed oasis/floodplain valleys (Nile, Euphrates, Indus!)
            lerp_rgb([46, 106, 118], [72, 232, 214], v)
        } else {
            lerp_rgb([108, 126, 76], [74, 214, 96], v)
        }
    }

    pub fn population_overlay_rgb(&self, cell: usize, is_land: bool) -> [u8; 3] {
        if !is_land {
            return [18, 30, 48];
        }
        let p = self.people_per_km2[cell].max(0.0);
        if p < 0.01 {
            return [38, 42, 50];
        }
        // Log ramp: 0.05 (foragers) -> 2 (herders) -> 30 (farming) -> 150+ (multi-harvest river heartlands)
        let t = ((p + 0.1).ln() - (0.11_f32).ln()) / ((180.0_f32).ln() - (0.11_f32).ln());
        let t = t.clamp(0.0, 1.0);
        if t < 0.35 {
            lerp_rgb([48, 68, 98], [86, 158, 138], t / 0.35)
        } else if t < 0.70 {
            lerp_rgb([86, 158, 138], [234, 198, 78], (t - 0.35) / 0.35)
        } else {
            lerp_rgb([234, 198, 78], [244, 78, 62], (t - 0.70) / 0.30)
        }
    }
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
    ]
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes multi-harvest crop count over `n_slices` seasonal steps across a custom planet year.
/// Each slice lasts `slice_months` Earth-equivalent 30-day months.
#[inline]
fn eval_crop_harvests(
    temps_c: &[f32],
    wets: &[f32],
    surplus_mm: &[f32],
    slice_months: f32,
    base_c: f32,
    opt_c: f32,
    hot_lo: f32,
    hot_hi: f32,
    wet_lo: f32,
    wet_hi: f32,
    soggy_lo: f32,
    soggy_hi: f32,
    cycle_months: f32,
    dormant_winter: bool,
    max_harvests: f32,
) -> f32 {
    let n = temps_c.len();
    if n == 0 {
        return 0.0;
    }
    // Check across 2 wrapped cycles so winter-sown or cross-year crops never get split at Dec/Jan!
    let mut best_run_harvests = 0.0_f32;
    let mut gdd_months = 0.0_f32;
    let mut total_harvests = 0.0_f32;
    let mut turnaround_rem = 0.0_f32;
    let turnaround = 0.70_f32;

    for pass in 0..2 {
        if pass == 1 {
            // Reset harvest counter on second year pass while keeping active crop momentum from winter!
            total_harvests = 0.0;
        }
        for i in 0..n {
            let t = temps_c[i];
            let w = wets[i];
            let s = surplus_mm[i];

            let warm = ((t - base_c) / (opt_c - base_c).max(1.0)).clamp(0.0, 1.0)
                * (1.0 - smoothstep(hot_lo, hot_hi, t));
            let moist = smoothstep(wet_lo, wet_hi, w)
                * (1.0 - smoothstep(soggy_lo, soggy_hi, s));
            let g = warm * moist;

            if turnaround_rem > 0.0 {
                turnaround_rem = (turnaround_rem - slice_months).max(0.0);
                continue;
            }

            if g < 0.14 {
                if dormant_winter && t > -15.0 && t < base_c + 4.0 && w > wet_lo * 0.5 {
                    // Winter wheat/barley sleeps safely through cool winter!
                    continue;
                }
                // Partial late-stage yield if cut short near maturity
                if gdd_months >= cycle_months * 0.68 {
                    let frac = ((gdd_months - cycle_months * 0.68) / (cycle_months * 0.32)).clamp(0.0, 1.0);
                    total_harvests += 0.55 * frac * frac;
                }
                gdd_months = 0.0;
            } else {
                gdd_months += g * slice_months;
                while gdd_months >= cycle_months {
                    total_harvests += 1.0;
                    gdd_months -= cycle_months;
                    turnaround_rem = turnaround;
                }
            }
        }
        if pass == 1 {
            if gdd_months >= cycle_months * 0.70 && total_harvests < max_harvests {
                let frac = ((gdd_months - cycle_months * 0.70) / (cycle_months * 0.30)).clamp(0.0, 1.0);
                total_harvests += 0.50 * frac;
            }
            best_run_harvests = total_harvests.min(max_harvests);
        }
    }
    best_run_harvests
}

/// Computes planetary Soils, Growing Season, Farmland Suitability, Archetypal Staples,
/// Primary Lifestyles, and Pre-Industrial Carrying Capacity.
pub fn solve_food(
    mesh: &GeodesicMesh,
    params: &PlanetParams,
    terrain: &PlanetTerrain,
    climate: Option<&AnnualClimate>,
    hydrology: Option<&HydrologyState>,
    cryosphere: Option<&CryosphereState>,
    geology: Option<&GeologyState>,
    cfg: &FoodConfig,
) -> FoodState {
    let n = mesh.cell_count();
    let year_days = params.year_length_earth_days.max(10.0) as f32;
    let year_scale = (year_days / 365.25).clamp(0.15, 6.0);

    // Gracefully disable Earth-like food synthesis on dry, airless, or exotic non-water worlds!
    let unavailable_reason = if !params.has_atmosphere() {
        Some("Atmosphere is required for terrestrial agriculture and habitability.".to_owned())
    } else if !params.has_surface_liquid() {
        Some("Surface liquid hydrosphere is required for agriculture and fishing.".to_owned())
    } else if params.liquid_cycle.kind != LiquidKind::Water {
        Some(format!(
            "Earth-like crops & soils require a Water hydrosphere (current liquid: {}).",
            params.liquid_cycle.kind.label()
        ))
    } else {
        None
    };

    if unavailable_reason.is_some() {
        return FoodState {
            mesh_level: mesh.level,
            is_water_world: false,
            unavailable_reason,
            year_length_scale: year_scale,
            config: *cfg,
            soil_fertility: vec![0.0; n],
            soil_kind: vec![SoilKind::OceanOrBarren; n],
            growing_months_rain: vec![0.0; n],
            growing_months_watered: vec![0.0; n],
            farmland_score: vec![0.0; n],
            irrigated_only: vec![false; n],
            best_staple: vec![StapleKind::None; n],
            harvests_per_year: vec![0.0; n],
            primary_lifestyle: vec![LifestyleKind::Uninhabited; n],
            people_per_km2: vec![0.0; n],
            total_people: 0.0,
            people_by_lifestyle: [0.0; 4],
            arable_land_fraction: 0.0,
            mean_soil_fertility: 0.0,
        };
    }

    let sea = params.sea_level_m as f32;
    let r_km = params.radius_km().max(250.0);
    let step_km = mesh.mean_spacing_km(r_km).max(5.0) as f32;
    let cell_area_km2 = (4.0 * std::f64::consts::PI * r_km * r_km) / (n as f64);

    // 1. Pre-compute local slope (m/km), flood/canal irrigation reach, and coastal marine-fishing richness!
    let local_slope_m_km: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let ei = terrain.elevation_m[i];
            let nbrs = mesh.cell_neighbors(i);
            let mut max_diff = 0.0_f32;
            for &nb in nbrs {
                max_diff = max_diff.max((ei - terrain.elevation_m[nb as usize]).abs());
            }
            max_diff / step_km.max(1.0)
        })
        .collect();

    // Floodplain & Canal reach from Hydrology (multi-hop diffusion from rivers & fresh lakes)
    let mut flood_avail = vec![0.0_f32; n];
    let mut canal_avail = vec![0.0_f32; n];
    if let Some(hydro) = hydrology {
        for i in 0..n {
            if !terrain.land_mask[i] {
                continue;
            }
            let q = hydro.discharge_m3s.get(i).copied().unwrap_or(0.0);
            let lk = hydro.lake_kind.get(i).copied().unwrap_or(LakeKind::None);
            if q >= 80.0 {
                flood_avail[i] = smoothstep(80.0, 450.0, q);
            }
            if q >= 8.0 || lk == LakeKind::FreshwaterExorheic {
                canal_avail[i] = if lk == LakeKind::FreshwaterExorheic {
                    0.90
                } else {
                    smoothstep(8.0, 120.0, q)
                };
            }
        }
        // Spread irrigation outward up to ~60 km onto neighboring low-elevation cells
        let irr_hops = ((55.0 / step_km).round() as usize).clamp(1, 4);
        let mut f_tmp = vec![0.0_f32; n];
        let mut c_tmp = vec![0.0_f32; n];
        for _ in 0..irr_hops {
            f_tmp
                .par_iter_mut()
                .zip(c_tmp.par_iter_mut())
                .enumerate()
                .for_each(|(i, (df, dc))| {
                    if !terrain.land_mask[i] {
                        return;
                    }
                    let mut mf = flood_avail[i];
                    let mut mc = canal_avail[i];
                    let ei = terrain.elevation_m[i];
                    for &nb in mesh.cell_neighbors(i) {
                        let nbi = nb as usize;
                        let dh = (ei - terrain.elevation_m[nbi]).max(0.0);
                        if dh < 45.0 {
                            mf = mf.max(flood_avail[nbi] * 0.65);
                        }
                        if dh < 130.0 {
                            mc = mc.max(canal_avail[nbi] * 0.72);
                        }
                    }
                    *df = mf;
                    *dc = mc;
                });
            std::mem::swap(&mut flood_avail, &mut f_tmp);
            std::mem::swap(&mut canal_avail, &mut c_tmp);
        }
    }

    // Coastal Marine Fishing Richness (shallow <220m shelf within ~45 km of coast, richer in cold/upwelling seas!)
    let mut coast_fish = vec![0.0_f32; n];
    if cfg.include_fishing {
        let mut shelf_rich = vec![0.0_f32; n];
        shelf_rich.par_iter_mut().enumerate().for_each(|(i, dst)| {
            if terrain.land_mask[i] {
                return;
            }
            let depth = (sea - terrain.elevation_m[i]).max(0.0);
            if depth > 260.0 {
                return;
            }
            let p = mesh.pos_dvec3(i);
            let (sst_c, sea_ice) = if let Some(clim) = climate {
                let cc = if clim.sim_mesh.level == mesh.level {
                    i
                } else {
                    clim.sim_mesh.locate_cell(p)
                };
                let s0 = clim.sample_unit(p, 0.25);
                let s1 = clim.sample_unit(p, 0.75);
                let _ = cc;
                (0.5 * (s0.sea_temp_c + s1.sea_temp_c), 0.5 * (s0.sea_ice_m + s1.sea_ice_m))
            } else {
                let (lat, _) = lat_lon_from_unit(p);
                let t = 28.0 - 30.0 * (lat.abs().to_degrees() as f32 / 90.0).powf(1.3);
                (t, if lat.abs().to_degrees() > 74.0 { 1.2 } else { 0.0 })
            };
            // Cold/temperate nutrient-rich waters & shallow shelves beat warm oligotrophic tropics
            let cold_bonus = 0.30 + 0.70 * smoothstep(24.0, 10.0, sst_c);
            let ice_pen = 1.0 - 0.85 * smoothstep(0.05, 1.0, sea_ice);
            *dst = (cold_bonus * ice_pen).clamp(0.0, 1.0);
        });

        // Spread shelf fishing richness onto coastal land cells within ~1-2 hops (~40-80 km)
        let mut q_cells = VecDeque::new();
        for i in 0..n {
            if !terrain.land_mask[i] && shelf_rich[i] > 0.05 {
                for &nb in mesh.cell_neighbors(i) {
                    let nbi = nb as usize;
                    if terrain.land_mask[nbi] && shelf_rich[i] > coast_fish[nbi] {
                        coast_fish[nbi] = shelf_rich[i];
                        q_cells.push_back(nbi);
                    }
                }
            }
        }
        let mut next_f = coast_fish.clone();
        for i in 0..n {
            if terrain.land_mask[i] && coast_fish[i] < 0.05 {
                let mut mx = 0.0_f32;
                for &nb in mesh.cell_neighbors(i) {
                    mx = mx.max(coast_fish[nb as usize] * 0.45);
                }
                next_f[i] = mx;
            }
        }
        coast_fish = next_f;
    }

    // Determine seasonal slices (12 for Earth-like years, up to 24 for long years like Decillon 675d!)
    let n_slices: usize = ((12.0 * year_scale).round() as usize).clamp(8, 24);
    let slice_days = year_days / n_slices as f32;
    let slice_months = slice_days / 30.4375;

    // 2. Evaluate Soils, Growing Season, Crop Harvests, Lifestyles & Carrying Capacity per cell in parallel!
    struct CellFoodOut {
        soil_fert: f32,
        soil_kind: SoilKind,
        grow_rain: f32,
        grow_watered: f32,
        farmland: f32,
        irr_only: bool,
        staple: StapleKind,
        harvests: f32,
        lifestyle: LifestyleKind,
        people_km2: f32,
    }

    let cell_food: Vec<CellFoodOut> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !terrain.land_mask[i] {
                return CellFoodOut {
                    soil_fert: 0.0,
                    soil_kind: SoilKind::OceanOrBarren,
                    grow_rain: 0.0,
                    grow_watered: 0.0,
                    farmland: 0.0,
                    irr_only: false,
                    staple: StapleKind::None,
                    harvests: 0.0,
                    lifestyle: LifestyleKind::Uninhabited,
                    people_km2: 0.0,
                };
            }

            let p = mesh.pos_dvec3(i);
            let (lat_rad, _) = lat_lon_from_unit(p);
            let lat_deg = lat_rad.to_degrees() as f32;
            let abs_lat = lat_deg.abs();
            let el_above = (terrain.elevation_m[i] - sea).max(0.0);
            let slope = local_slope_m_km[i];

            let ice_m = cryosphere
                .and_then(|c| c.ice_thickness_m.get(i).copied())
                .unwrap_or(0.0);
            if ice_m > 12.0 {
                return CellFoodOut {
                    soil_fert: 0.0,
                    soil_kind: SoilKind::IceOrPermafrost,
                    grow_rain: 0.0,
                    grow_watered: 0.0,
                    farmland: 0.0,
                    irr_only: false,
                    staple: StapleKind::None,
                    harvests: 0.0,
                    lifestyle: LifestyleKind::Uninhabited,
                    people_km2: 0.0,
                };
            }

            // Sample seasonal temperature (°C), rainfall (mm/slice), PET (mm/slice), and snow
            let mut temps = [0.0_f32; 24];
            let mut wet_rain = [0.0_f32; 24];
            let mut wet_watered = [0.0_f32; 24];
            let mut surplus_rain = [0.0_f32; 24];
            let mut surplus_watered = [0.0_f32; 24];

            let mut mean_t = 0.0_f32;
            let mut min_t = f32::INFINITY;
            let mut max_t = f32::NEG_INFINITY;
            let mut ann_rain_mm = 0.0_f32;
            let mut ann_pet_mm = 0.0_f32;
            let mut soil_store_mm = 50.0_f32;

            let water_brought = (if cfg.tech.flood_farming { flood_avail[i] } else { 0.0 })
                .max(if cfg.tech.canals { canal_avail[i] } else { 0.0 });
            let brought_mm_per_slice = 62.0 * slice_months * water_brought;

            for s in 0..n_slices {
                let yf = (s as f64 + 0.5) / n_slices as f64;
                let (t_c, pr_mm_day) = if let Some(clim) = climate {
                    let smp = clim.sample_unit(p, yf);
                    (smp.air_temp_c, smp.precip_mm_day.max(0.0))
                } else {
                    // Clean seasonal fallback if climate hasn't run yet
                    let tilt = (params.axial_tilt_deg as f32).clamp(0.0, 45.0);
                    let seas = ((yf as f32) * std::f32::consts::TAU).sin()
                        * (lat_deg.signum())
                        * (abs_lat / 45.0).min(1.0)
                        * (tilt * 0.48);
                    let t = 27.0 - 46.0 * (abs_lat / 90.0).powf(1.4) + seas
                        - (el_above / 1000.0) * 6.0;
                    let pr_yr = if abs_lat < 12.0 {
                        1900.0
                    } else if abs_lat < 30.0 {
                        260.0
                    } else if abs_lat < 60.0 {
                        860.0
                    } else {
                        240.0
                    };
                    (t, pr_yr / 365.25)
                };

                let pr_slice = pr_mm_day * slice_days;
                // Monthly Thornthwaite-style PET scaled by slice length
                let pet_slice = ((28.0 + 3.4 * (t_c + 4.0).max(0.0)) * slice_months).max(12.0 * slice_months);

                // Simple 100 mm soil water bucket carried across dry spells (FAO)
                let avail_rain = pr_slice + soil_store_mm * 0.45;
                soil_store_mm = (soil_store_mm + pr_slice - pet_slice * 0.75).clamp(0.0, 100.0);

                temps[s] = t_c;
                wet_rain[s] = (avail_rain / pet_slice).clamp(0.0, 4.0);
                wet_watered[s] = ((avail_rain + brought_mm_per_slice) / pet_slice).clamp(0.0, 4.0);
                surplus_rain[s] = (pr_slice - pet_slice).max(0.0) / slice_months.max(0.2);
                surplus_watered[s] =
                    (pr_slice + brought_mm_per_slice - pet_slice).max(0.0) / slice_months.max(0.2);

                mean_t += t_c;
                min_t = min_t.min(t_c);
                max_t = max_t.max(t_c);
                ann_rain_mm += pr_slice;
                ann_pet_mm += pet_slice;
            }
            mean_t /= n_slices as f32;
            let aridity = (ann_rain_mm / ann_pet_mm.max(60.0)).clamp(0.0, 4.0);

            // Growing season length (in Earth-equivalent 30-day months across the planet's year)
            let mut grow_rain = 0.0_f32;
            let mut grow_watered = 0.0_f32;
            for s in 0..n_slices {
                let warm = smoothstep(5.0, 15.0, temps[s]);
                let wet_r = smoothstep(0.25, 0.60, wet_rain[s]);
                let wet_w = smoothstep(0.25, 0.60, wet_watered[s]);
                grow_rain += warm * wet_r * slice_months;
                grow_watered += warm * wet_w * slice_months;
            }

            // ── SOIL FERTILITY & PEDOGENESIS (parent material × climate work) ──
            let (parent_fert, is_alluv, is_loess, is_volc, is_erg, is_salt, rock) =
                if let Some(geo) = geology {
                    let rc = geo.rock_class[i];
                    let al = geo.is_alluvium[i];
                    let lo = geo.is_loess[i];
                    let er = geo.is_erg[i];
                    let vo = matches!(rc, RockClass::Basalt | RockClass::AndesiteRhyolite);
                    let sa = rc == RockClass::EvaporiteSalt;
                    let pf = if al {
                        1.00
                    } else if lo {
                        0.95
                    } else if er {
                        0.06
                    } else {
                        rc.parent_soil_fertility()
                    };
                    (pf, al, lo, vo, er, sa, rc)
                } else {
                    let al = flood_avail[i] > 0.35;
                    let er = aridity < 0.18 && !al;
                    (
                        if al { 0.96 } else if er { 0.08 } else { 0.56 },
                        al,
                        false,
                        false,
                        er,
                        false,
                        RockClass::Sandstone,
                    )
                };

            // 1) Black Earth (Chernozem): sub-humid temperate grassland with warm summer & cool winter
            let black_earth = smoothstep(0.30, 0.55, aridity)
                * (1.0 - smoothstep(0.90, 1.35, aridity))
                * smoothstep(15.0, 21.0, max_t)
                * (1.0 - smoothstep(5.0, 15.0, min_t));
            // 2) Tropical Laterite Leaching (spared on renewed floodplains & volcanic ash!)
            let renew = if is_alluv || (cfg.tech.flood_farming && flood_avail[i] > 0.4) {
                0.85
            } else if is_volc {
                0.78
            } else {
                0.0
            };
            let leaching = smoothstep(0.65, 1.35, aridity)
                * smoothstep(14.0, 22.0, mean_t)
                * 0.58
                * (1.0 - renew);
            // 3) Boreal Podzol Acidification (cold winter + cool summer + wet)
            let podzol = (1.0 - smoothstep(-8.0, 0.0, min_t))
                * (1.0 - smoothstep(17.0, 21.0, max_t))
                * smoothstep(0.45, 0.90, aridity)
                * 0.38;

            let soil_fert = (parent_fert * (1.0 - leaching) * (1.0 - podzol) + 0.28 * black_earth)
                .clamp(0.02, 1.0);

            let soil_kind = if max_t < 2.0 {
                SoilKind::IceOrPermafrost
            } else if is_alluv {
                SoilKind::RiverAlluvium
            } else if is_loess {
                SoilKind::LoessSilt
            } else if is_volc && !is_erg {
                SoilKind::VolcanicAsh
            } else if is_erg || is_salt || (aridity < 0.16 && !is_alluv) {
                SoilKind::AridSandOrSalt
            } else if slope > 26.0 {
                SoilKind::ThinMountainSoil
            } else if black_earth > 0.45 {
                SoilKind::BlackEarthChernozem
            } else if leaching > 0.22 {
                SoilKind::LeachedRedLaterite
            } else if podzol > 0.16 {
                SoilKind::BorealPodzol
            } else {
                let _ = rock;
                SoilKind::TemperateLoam
            };

            // ── GROUND FACTOR (Slope + Wetlands, unlocked by Terraces & Raised Fields!) ──
            let slope_pen = if cfg.tech.terraces {
                smoothstep(28.0, 85.0, slope) * 0.90
            } else {
                smoothstep(8.0, 38.0, slope) * 0.92
            };
            let wetland_raw = (1.0 - smoothstep(2.0, 6.0, slope)) * smoothstep(1.25, 2.25, aridity);
            let wetland_pen = if cfg.tech.raised_fields {
                wetland_raw * 0.12
            } else {
                wetland_raw * 0.58
            };
            let ground_fac = ((1.0 - slope_pen) * (1.0 - wetland_pen)).clamp(0.02, 1.0);

            // ── CROP HARVESTS (Rain-fed vs Watered, scaled automatically to planet's year!) ──
            let max_h_multi = (3.0 * year_scale).clamp(1.0, 6.0);
            let max_h_single = (1.0 * year_scale).max(1.0);
            let t_sl = &temps[..n_slices];
            let wr_sl = &wet_rain[..n_slices];
            let ww_sl = &wet_watered[..n_slices];
            let sr_sl = &surplus_rain[..n_slices];
            let sw_sl = &surplus_watered[..n_slices];

            // Rain reliability discount in arid zones (water brought via canals/floods never fails!)
            let rain_rel = smoothstep(0.12, 0.30, aridity);

            // 1. Paddy Rice (hot, wet, level fields, high yield on fertile renewed soil)
            let h_rice_r = eval_crop_harvests(t_sl, wr_sl, sr_sl, slice_months, 12.0, 26.0, 35.0, 40.0, 0.80, 1.40, 999.0, 1200.0, 3.8, false, max_h_multi) * rain_rel;
            let h_rice_w = eval_crop_harvests(t_sl, ww_sl, sw_sl, slice_months, 12.0, 26.0, 35.0, 40.0, 0.80, 1.40, 999.0, 1200.0, 3.8, false, max_h_multi);
            // 2. Wheat & Barley (cool-season / winter-dormant grain)
            let h_wheat_r = eval_crop_harvests(t_sl, wr_sl, sr_sl, slice_months, 0.0, 16.0, 19.5, 25.5, 0.16, 0.50, 200.0, 400.0, 4.0, true, max_h_single) * rain_rel;
            let h_wheat_w = eval_crop_harvests(t_sl, ww_sl, sw_sl, slice_months, 0.0, 16.0, 19.5, 25.5, 0.16, 0.50, 200.0, 400.0, 4.0, true, max_h_single);
            // 3. Maize / Millet & Sorghum (warm summer-rain & drought-hardy grains)
            let h_maize_r = eval_crop_harvests(t_sl, wr_sl, sr_sl, slice_months, 10.0, 24.0, 34.0, 40.0, 0.32, 0.78, 130.0, 270.0, 3.8, false, max_h_multi * 0.67)
                .max(0.75 * eval_crop_harvests(t_sl, wr_sl, sr_sl, slice_months, 12.0, 28.0, 38.0, 44.0, 0.15, 0.45, 55.0, 160.0, 2.8, false, max_h_multi * 0.67))
                * rain_rel;
            let h_maize_w = eval_crop_harvests(t_sl, ww_sl, sw_sl, slice_months, 10.0, 24.0, 34.0, 40.0, 0.32, 0.78, 130.0, 270.0, 3.8, false, max_h_multi * 0.67)
                .max(0.75 * eval_crop_harvests(t_sl, ww_sl, sw_sl, slice_months, 12.0, 28.0, 38.0, 44.0, 0.15, 0.45, 55.0, 160.0, 2.8, false, max_h_multi * 0.67));
            // 4. Roots & Tubers (tropical cassava/yams + cool potato — tolerates poor leached soil!)
            let h_roots_r = eval_crop_harvests(t_sl, wr_sl, sr_sl, slice_months, 12.0, 25.0, 36.0, 40.0, 0.30, 0.70, 160.0, 320.0, 5.5, false, max_h_multi * 0.67)
                .max(0.80 * eval_crop_harvests(t_sl, wr_sl, sr_sl, slice_months, 5.0, 16.0, 21.0, 26.0, 0.28, 0.68, 110.0, 230.0, 3.2, false, max_h_single))
                * rain_rel;
            let h_roots_w = eval_crop_harvests(t_sl, ww_sl, sw_sl, slice_months, 12.0, 25.0, 36.0, 40.0, 0.30, 0.70, 160.0, 320.0, 5.5, false, max_h_multi * 0.67)
                .max(0.80 * eval_crop_harvests(t_sl, ww_sl, sw_sl, slice_months, 5.0, 16.0, 21.0, 26.0, 0.28, 0.68, 110.0, 230.0, 3.2, false, max_h_single));

            // Multi-harvest soil gate: harvests beyond the 1st require fertile renewed soil!
            let multi_gate = smoothstep(0.45, 0.90, soil_fert);
            let eff_h = |h: f32| -> f32 {
                if h <= 1.0 {
                    h
                } else {
                    1.0 + (h - 1.0) * multi_gate
                }
            };

            let crop_food = |h: f32, weight: f32, soil_req: f32, level_exp: f32| -> f32 {
                let s_fac = 1.0 - soil_req + soil_req * soil_fert;
                eff_h(h) * weight * s_fac * ground_fac.powf(level_exp)
            };

            let f_rice_r = crop_food(h_rice_r, 1.40, 1.00, 1.5);
            let f_rice_w = crop_food(h_rice_w, 1.40, 1.00, 1.5);
            let f_wheat_r = crop_food(h_wheat_r, 0.92, 0.65, 1.0);
            let f_wheat_w = crop_food(h_wheat_w, 0.92, 0.65, 1.0);
            let f_maize_r = crop_food(h_maize_r, 1.00, 0.65, 1.0);
            let f_maize_w = crop_food(h_maize_w, 1.00, 0.65, 1.0);
            let f_roots_r = crop_food(h_roots_r, 0.85, 0.25, 1.0);
            let f_roots_w = crop_food(h_roots_w, 0.85, 0.25, 1.0);

            let best_rain_food = f_rice_r.max(f_wheat_r).max(f_maize_r).max(f_roots_r);
            let crop_candidates = [
                (StapleKind::Rice, f_rice_w, h_rice_w),
                (StapleKind::WheatBarley, f_wheat_w, h_wheat_w),
                (StapleKind::MaizeMillet, f_maize_w, h_maize_w),
                (StapleKind::RootsTubers, f_roots_w, h_roots_w),
            ];
            let mut best_crop = StapleKind::None;
            let mut best_crop_food = 0.0_f32;
            let mut best_crop_h = 0.0_f32;
            for &(sk, fd, hv) in &crop_candidates {
                if fd > best_crop_food {
                    best_crop_food = fd;
                    best_crop = sk;
                    best_crop_h = hv;
                }
            }

            // Herding suitability (steppes, savannas, mountain pastures; suppressed on irrigated cropland)
            let pasture = smoothstep(0.05, 0.35, aridity)
                * (1.0 - smoothstep(0.95, 1.65, aridity) * 0.65)
                * smoothstep(1.0, 5.0, max_t)
                * (1.0 - water_brought * 0.75);
            let herd_food = pasture * 0.42;

            // Soft farmland score (0..1): `food / (food + 0.67)`
            let farmland = if best_crop_food > 0.05 {
                (best_crop_food / (best_crop_food + 0.67)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let irr_only = best_crop_food > 0.14 && best_rain_food < best_crop_food * 0.42;

            // ── CARRYING CAPACITY (people / km², normalized per Earth-year equivalent) ──
            let fallow_share = if cfg.fallow_cycles {
                let warm_months_yr = grow_watered / year_scale.max(0.2);
                let need = (1.0 - smoothstep(0.30, 0.65, soil_fert))
                    * (0.50 + 0.50 * smoothstep(9.0, 11.5, warm_months_yr));
                let r_base = 1.0 - 0.85 * need;
                let flood_renew = if cfg.tech.flood_farming { flood_avail[i] } else { 0.0 };
                (r_base + (1.0 - r_base) * flood_renew).clamp(0.15, 1.0)
            } else {
                1.0
            };

            let farm_people = (60.0 * (best_crop_food / year_scale.max(0.25)) * fallow_share).max(0.0);
            let herd_people = (2.2 * pasture).max(0.0);

            // Gathering: Marine + Freshwater Fishing & Wild Plants/Game
            let fish_summer = smoothstep(1.0, 4.0, grow_watered / year_scale.max(0.2));
            let fish_people = if cfg.include_fishing {
                (2.5 * smoothstep(0.04, 0.38, coast_fish[i]) * fish_summer)
                    + (0.55 * flood_avail[i].max(canal_avail[i] * 0.5) * fish_summer)
            } else {
                0.0
            };
            let wild_people =
                0.32 * smoothstep(0.5, 9.0, grow_rain / year_scale.max(0.2)) + 0.08 * pasture;
            let gather_people = fish_people + wild_people;

            // Primary Lifestyle & Staple selection (gatherers hold rich coasts like Pacific NW unless farming feeds 10×!)
            let (land_life, land_staple, land_people) = if best_crop_food >= herd_food && best_crop_food > 0.06 {
                (LifestyleKind::Farming, best_crop, farm_people)
            } else if herd_food > 0.05 {
                (LifestyleKind::Herding, StapleKind::Herding, herd_people)
            } else {
                (LifestyleKind::Uninhabited, StapleKind::None, 0.0)
            };

            let (lifestyle, staple, people_km2) = if gather_people * 10.0 > land_people && gather_people >= 0.008 {
                let g_st = if fish_people >= wild_people {
                    StapleKind::MarineFishing
                } else {
                    StapleKind::WildForaging
                };
                (LifestyleKind::Gathering, g_st, gather_people)
            } else if land_people >= 0.008 {
                (land_life, land_staple, land_people)
            } else {
                (LifestyleKind::Uninhabited, StapleKind::None, 0.0)
            };

            CellFoodOut {
                soil_fert,
                soil_kind,
                grow_rain,
                grow_watered,
                farmland,
                irr_only,
                staple,
                harvests: best_crop_h,
                lifestyle,
                people_km2,
            }
        })
        .collect();

    let mut soil_fertility = vec![0.0_f32; n];
    let mut soil_kind = vec![SoilKind::OceanOrBarren; n];
    let mut growing_months_rain = vec![0.0_f32; n];
    let mut growing_months_watered = vec![0.0_f32; n];
    let mut farmland_score = vec![0.0_f32; n];
    let mut irrigated_only = vec![false; n];
    let mut best_staple = vec![StapleKind::None; n];
    let mut harvests_per_year = vec![0.0_f32; n];
    let mut primary_lifestyle = vec![LifestyleKind::Uninhabited; n];
    let mut people_per_km2 = vec![0.0_f32; n];

    let mut total_people = 0.0_f64;
    let mut people_by_lifestyle = [0.0_f64; 4];
    let mut land_cells = 0usize;
    let mut arable_cells = 0usize;
    let mut soil_sum = 0.0_f64;

    for (i, c) in cell_food.into_iter().enumerate() {
        soil_fertility[i] = c.soil_fert;
        soil_kind[i] = c.soil_kind;
        growing_months_rain[i] = c.grow_rain;
        growing_months_watered[i] = c.grow_watered;
        farmland_score[i] = c.farmland;
        irrigated_only[i] = c.irr_only;
        best_staple[i] = c.staple;
        harvests_per_year[i] = c.harvests;
        primary_lifestyle[i] = c.lifestyle;
        people_per_km2[i] = c.people_km2;

        if terrain.land_mask[i] {
            land_cells += 1;
            soil_sum += c.soil_fert as f64;
            if c.farmland >= 0.25 {
                arable_cells += 1;
            }
            let pop = (c.people_km2 as f64) * cell_area_km2;
            total_people += pop;
            people_by_lifestyle[c.lifestyle as usize] += pop;
        }
    }

    FoodState {
        mesh_level: mesh.level,
        is_water_world: true,
        unavailable_reason: None,
        year_length_scale: year_scale,
        config: *cfg,
        soil_fertility,
        soil_kind,
        growing_months_rain,
        growing_months_watered,
        farmland_score,
        irrigated_only,
        best_staple,
        harvests_per_year,
        primary_lifestyle,
        people_per_km2,
        total_people,
        people_by_lifestyle,
        arable_land_fraction: if land_cells > 0 {
            arable_cells as f32 / land_cells as f32
        } else {
            0.0
        },
        mean_soil_fertility: if land_cells > 0 {
            (soil_sum / land_cells as f64) as f32
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use terranova_core::LiquidCycle;

    #[test]
    fn food_scales_with_year_length_and_guards_non_water_worlds() {
        let mesh = GeodesicMesh::build(4);
        let mut params = PlanetParams::default();
        let mut terrain = PlanetTerrain::new_ocean(&mesh, -2800.0);
        for i in 0..mesh.cell_count() {
            if mesh.pos_dvec3(i).x > 0.2 {
                terrain.land_mask[i] = true;
                terrain.elevation_m[i] = 180.0;
            }
        }

        let f_earth = solve_food(
            &mesh,
            &params,
            &terrain,
            None,
            None,
            None,
            None,
            &FoodConfig::default_realistic(),
        );
        assert!(f_earth.is_water_world);
        assert!(f_earth.total_people > 1_000_000.0);

        // Decillon-like 675-day year should scale growing months proportionally!
        let mut params_long = params.clone();
        params_long.year_length_earth_days = 675.0;
        let f_long = solve_food(
            &mesh,
            &params_long,
            &terrain,
            None,
            None,
            None,
            None,
            &FoodConfig::default_realistic(),
        );
        assert!(f_long.year_length_scale > 1.8);
        let m_earth: f32 = f_earth.growing_months_rain.iter().sum();
        let m_long: f32 = f_long.growing_months_rain.iter().sum();
        assert!(
            m_long > m_earth * 1.5,
            "675d year should accumulate proportionally more growing months ({m_long:.1} vs {m_earth:.1})"
        );

        // Methane world gracefully disables Earth-like food without panicking
        params.liquid_cycle = LiquidCycle::from_kind(LiquidKind::Methane);
        let f_meth = solve_food(
            &mesh,
            &params,
            &terrain,
            None,
            None,
            None,
            None,
            &FoodConfig::default_realistic(),
        );
        assert!(!f_meth.is_water_world);
        assert!(f_meth.unavailable_reason.is_some());
        assert_eq!(f_meth.total_people, 0.0);
    }
}
