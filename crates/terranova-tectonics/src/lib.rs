//! `terranova-tectonics` — Terrain synthesis from scratch, interactive canvas editing,
//! connected-component landmass selection, coastline smoothing & scale-aware fractalizer,
//! shoreline modifier relief sculpting, rigid-body spherical plate tectonics (from-scratch &
//! pre-based terrain), Airy isostasy, mantle hotspots, and geological-timescale erosion.

pub mod canvas;
pub mod coastline;
pub mod erosion;
pub mod generator;
pub mod landmass;
pub mod plates;
pub mod relief;
pub mod simulation;

pub use canvas::{
    BrushKind, BrushSettings, BrushShape, ReliefPaintDomain, apply_brush,
    brush_preview_outline_units,
};
pub use coastline::{
    CoastlineOptions, apply_coastline_processing, apply_shoreline_modifiers_to_elevation,
    compute_signed_coast_distance_km,
};
pub use erosion::{
    AnalyticalCarveConfig, ClimateErosionConfig, ErosionConfig, apply_analytical_fluvial_carving,
    apply_climate_coupled_erosion, apply_geological_erosion, apply_lithology_relief_feedback,
};
pub use generator::{ScratchGenConfig, ScratchGenMode, generate_from_scratch};
pub use landmass::{
    apply_shoreline_to_landmass, erase_landmass, keep_only_landmass, segment_landmasses,
    shift_landmass_elevation,
};
pub use plates::{
    BoundaryKind, MantleHotspot, PlateGenConfig, PlateKind, TectonicPlate,
    classify_plate_boundaries, partition_plates_from_scratch, partition_plates_on_prebased_terrain,
    recount_plate_cells,
};
pub use relief::{
    ReliefSynthConfig, ReliefSynthStyle, infer_tectonics_from_relief_masks,
    synthesize_nontectonic_terrain_from_masks,
};
pub use simulation::{TectonicSimConfig, TectonicSnapshot, TectonicState, rodrigues_rotate};
