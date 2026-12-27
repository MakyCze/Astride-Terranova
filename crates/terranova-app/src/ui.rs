//! Studio workbench UI panels with resizable right inspector (zero squishing),
//! side-by-side & vertically stacked 2D/3D viewports with draggable splitter,
//! inline Star/Moon editors (km / miles / AU), and direct Heightmap import with grayscale alert.

use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, CursorIcon, Pos2, Rect, RichText, Sense, Stroke, TextureHandle,
    Vec2,
};
use glam::DVec3;
use terranova_climate::{
    AnnualClimate, BackwardBiomeMode, BiomeKind, BiomePalette, ClimateResolutionStrategy,
    ComputeBackend, CustomBiomeDef, ForcedJetStream, ForcedSwirlVortex, ForcedTemperatureSource,
    ForcedVerticalAirZone, LakeKind, LifestyleKind, OceanForcingCoupling, ResourceKind,
    ResourceViewMode, StationClimograph, TechAge, TempSourceLayer, TempSourceMode,
    VerticalForcingDir, WeatherTimeInterval, WindForcingLayer, WindForcingMode,
    biome_color_and_name, biome_color_and_name_with_palette, estimate_climate_resources,
    evaluate_temp_source_c, gpu_device_summary, resolve_biome_override, sample_temp_source_curve,
};
use terranova_core::{
    AnnualSolarProfile, CompanionOccluder, DistanceUnit, LightSource, Occluder, OrbitalSystem,
    PlanetParams, PlanetWeatherMode, RingBandProfile, RingPreset, RingReferenceFrame,
    ShorelineModifier, SolarCondition, StarSystem, StarSystemPreset, TerrainRegionKind,
    compute_day_solar_summary, evaluate_instant_solar, lat_lon_from_unit, season_label,
};
use terranova_format::{
    AspectFitMode, AwxEquirectResolution, AwxGridSpec, AwxStormKind, AwxWeatherRuntime,
    CoastSmoothCurve, CoastSmoothTarget, ExportResolution, FoodExportLayer, FoodMaskLayer,
    GeologyMaskLayer, GrayscaleConversion,
    HeightmapAdjustments, HeightmapFormat, ImageInspectInfo, MapExportStyle, MapImportKind,
    MapImportOptions, SunsetGifMode, SunsetGifProjection, WeatherGifLayer, export_awx_equirect,
    export_awxm_geodesic, export_biomes_png, export_cryosphere_png, export_food_map_png,
    export_food_mask_png, export_full_world_pack, export_geology_food_pack,
    export_geology_mask_png, export_geology_png, export_heightmap, export_landmask_png,
    export_mineral_districts_csv, export_mineral_districts_geojson, export_normal_map_png,
    export_planetary_almanac_json, export_rainfall_basins_png, export_resources_png,
    export_rivers_and_lakes_png, export_shaded_color_png, export_shoreline_mask_png,
    export_sunset_gif, export_tectonic_drift_gif, export_vectors_geojson, export_vectors_svg,
    export_weather_gif, export_weather_stations_csv, import_map_to_terrain, inspect_image_info,
};
use terranova_tectonics::{
    BrushKind, BrushShape, MantleHotspot, PlateKind, ScratchGenMode, apply_brush,
    apply_shoreline_modifiers_to_elevation, apply_shoreline_to_landmass, erase_landmass,
    keep_only_landmass, shift_landmass_elevation,
};

use crate::creator_screens::{
    draw_altitude_bounds_editor, draw_planet_physics_editor, draw_relief_synth_controls,
};
use crate::render_2d::show_2d_viewport;
use crate::render_3d::show_3d_viewport;
use crate::state::{
    ActiveProgressSnapshot, ActiveWeatherView, AppModel, AppScreen, InspectorTab, IoJobResult,
    JetDrawMode, LiveAwxMapMode, MapOverlay, OrbitPlayMode, PREVIEW_TEX_H, PREVIEW_TEX_W,
    PipelinePrereqDialog, PipelinePrereqItem, PipelineStage, Projection2D, StageRunState,
    ViewMode, WorldState, mesh_level_description,
};
use crate::system_ui::draw_star_system_editor;

/// Actions requested from the workbench UI that mutate top-level `AppModel`.
pub enum WorkbenchAction {
    None,
    OpenCreateNewProject,
    OpenSystemOverview,
    OpenProjectFile(PathBuf),
    SaveProject(bool),
    SwitchMeshLevel(u8),
    SimulateClimate(bool),
    FinishYearClimate,
    SimulateFullWorld,
    SimulatePipelineFromGeology,
    SimulatePipelineFromClimate,
    SimulatePipelineFromHydrology,
    SolveBackwardBiomes,
    RunGeology,
    RunLithologyFeedback,
    RunHydrology,
    RunCarveRivers,
    RunCryosphere,
    RunClimateErosion,
    RunClassifyBiomes,
    RunFood,
    RunRegenerateTerrain,
    RunReliefSynthesis,
    RunBackwardTectonics,
    RunCoastlineOps,
    RunPartitionPlates(bool),
    RunStepTectonics(usize),
    RunGeologicalErosion,
    RestoreProgressModal,
    CancelActiveJob,
    RunIoJob(String, Box<dyn FnOnce() -> Result<IoJobResult, String> + Send>),
    SetStatus(String, bool),
}

/// Opens a native file dialog for Heightmap / Two-Tone map import and inspects the chosen image.
pub fn pick_and_inspect_map_file() -> Result<Option<(PathBuf, ImageInspectInfo)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .add_filter(
            "Map Images & Heightmaps",
            &["png", "jpg", "jpeg", "tif", "tiff", "bmp", "r16", "raw"],
        )
        .pick_file()
    else {
        return Ok(None);
    };
    let info = inspect_image_info(&path)?;
    Ok(Some((path, info)))
}

/// Shared reusable inline editor for Stars (`LightSource`) and Companion Moons/Bodies
/// (`CompanionOccluder`) with distance input in `km`, `miles`, or `AU`.
pub fn draw_lights_and_occluders_editor(
    ui: &mut egui::Ui,
    orbit: &mut OrbitalSystem,
    id_prefix: &str,
) -> bool {
    let mut changed = false;

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Stars & Companion Moons").strong());
        if ui.small_button("+ Add Star").clicked() {
            let idx = orbit.lights.len() + 1;
            orbit.lights.push(LightSource {
                name: format!("Star {idx}"),
                luminosity_solar: 0.45,
                color_temp_k: 4_600.0,
                distance_au: 1.2,
                distance_unit: DistanceUnit::Au,
                phase_offset_deg: 120.0,
                ..Default::default()
            });
            changed = true;
        }
        if ui.small_button("+ Add Moon / Body").clicked() {
            let moon_num = orbit
                .occluders
                .iter()
                .filter(|o| matches!(o, Occluder::Companion(_)))
                .count()
                + 1;
            orbit
                .occluders
                .push(Occluder::Companion(CompanionOccluder {
                    name: format!("Moon {moon_num}"),
                    enabled: true,
                    distance_unit: DistanceUnit::Km,
                    ..Default::default()
                }));
            changed = true;
        }
    });

    // Stars list
    let mut remove_star_idx = None;
    let star_count = orbit.lights.len();
    for (idx, light) in orbit.lights.iter_mut().enumerate() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(21, 28, 43))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, Color32::from_rgb(42, 56, 80)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut light.enabled, "").changed();
                    ui.label(RichText::new("★").color(Color32::from_rgb(255, 224, 130)));
                    ui.add(
                        egui::TextEdit::singleline(&mut light.name)
                            .desired_width((ui.available_width() - 36.0).max(80.0)),
                    );
                    if star_count > 1 && ui.small_button("×").clicked() {
                        remove_star_idx = Some(idx);
                    }
                });

                // Distance from planet in km / miles / AU
                ui.horizontal(|ui| {
                    ui.label("Distance:");
                    let mut dist_val = light.distance_unit.from_au(light.distance_au);
                    let speed = match light.distance_unit {
                        DistanceUnit::Au => 0.02,
                        DistanceUnit::Km => 500_000.0,
                        DistanceUnit::Miles => 300_000.0,
                    };
                    let min_val = light.distance_unit.from_au(0.01);
                    let max_val = light.distance_unit.from_au(500.0);
                    if ui
                        .add(
                            egui::DragValue::new(&mut dist_val)
                                .speed(speed)
                                .range(min_val..=max_val)
                                .max_decimals(match light.distance_unit {
                                    DistanceUnit::Au => 3,
                                    _ => 0,
                                }),
                        )
                        .changed()
                    {
                        light.distance_au = light.distance_unit.to_au(dist_val).clamp(0.01, 500.0);
                        changed = true;
                    }
                    egui::ComboBox::from_id_salt(format!("{id_prefix}_star_unit_{idx}"))
                        .width(62.0)
                        .selected_text(light.distance_unit.label())
                        .show_ui(ui, |ui| {
                            for u in DistanceUnit::ALL {
                                ui.selectable_value(&mut light.distance_unit, u, u.label());
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Lum (L☉):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut light.luminosity_solar)
                                .speed(0.05)
                                .range(0.001..=1000.0),
                        )
                        .changed();
                    ui.label("Temp (K):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut light.color_temp_k)
                                .speed(50.0)
                                .range(1800.0..=30000.0),
                        )
                        .changed();
                    ui.label("Tilt (°):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut light.inclination_deg)
                                .speed(0.5)
                                .range(-89.0..=89.0),
                        )
                        .changed();
                });
            });
        ui.add_space(4.0);
    }
    if let Some(i) = remove_star_idx {
        orbit.lights.remove(i);
        changed = true;
    }

    // Companion Moons / Planets list
    let mut remove_occ_idx = None;
    for (idx, occ) in orbit.occluders.iter_mut().enumerate() {
        let Occluder::Companion(comp) = occ else {
            continue;
        };
        egui::Frame::NONE
            .fill(Color32::from_rgb(20, 27, 42))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, Color32::from_rgb(42, 56, 80)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut comp.enabled, "").changed();
                    ui.label(RichText::new("☾").color(Color32::from_rgb(175, 208, 245)));
                    ui.add(
                        egui::TextEdit::singleline(&mut comp.name)
                            .desired_width((ui.available_width() - 36.0).max(80.0)),
                    );
                    if ui.small_button("×").clicked() {
                        remove_occ_idx = Some(idx);
                    }
                });

                // Orbital distance from planet in km / miles / AU
                ui.horizontal(|ui| {
                    ui.label("Distance:");
                    let mut dist_val = comp.distance_unit.from_km(comp.orbital_distance_km);
                    let speed = match comp.distance_unit {
                        DistanceUnit::Km => 1_000.0,
                        DistanceUnit::Miles => 600.0,
                        DistanceUnit::Au => 0.0005,
                    };
                    let min_val = comp.distance_unit.from_km(1_000.0);
                    let max_val = comp.distance_unit.from_km(50_000_000.0);
                    if ui
                        .add(
                            egui::DragValue::new(&mut dist_val)
                                .speed(speed)
                                .range(min_val..=max_val)
                                .max_decimals(match comp.distance_unit {
                                    DistanceUnit::Au => 5,
                                    _ => 0,
                                }),
                        )
                        .changed()
                    {
                        comp.orbital_distance_km =
                            comp.distance_unit.to_km(dist_val).clamp(1_000.0, 50_000_000.0);
                        changed = true;
                    }
                    egui::ComboBox::from_id_salt(format!("{id_prefix}_moon_unit_{idx}"))
                        .width(62.0)
                        .selected_text(comp.distance_unit.label())
                        .show_ui(ui, |ui| {
                            for u in DistanceUnit::ALL {
                                ui.selectable_value(&mut comp.distance_unit, u, u.label());
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("R (km):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut comp.radius_km)
                                .speed(25.0)
                                .range(10.0..=50_000.0),
                        )
                        .changed();
                    ui.label("Orbit (d):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut comp.orbital_period_days)
                                .speed(0.5)
                                .range(0.2..=10_000.0),
                        )
                        .changed();
                    ui.label("Tilt (°):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut comp.inclination_deg)
                                .speed(0.5)
                                .range(-90.0..=90.0),
                        )
                        .changed();
                });
            });
        ui.add_space(4.0);
    }
    if let Some(i) = remove_occ_idx {
        orbit.occluders.remove(i);
        changed = true;
    }

    changed
}

/// Shared reusable Map Import UI with direct file pickers ("Import Heightmap...", "Import Two-Tone..."),
/// non-grayscale palette detection, color balancing (R/G/B weights, brightness, contrast, gamma),
/// and levels stretch options. Returns `true` whenever any import option or selected file changed.
#[allow(clippy::too_many_arguments)]
pub fn draw_map_import_controls(
    ui: &mut egui::Ui,
    planet: &PlanetParams,
    import_path: &mut Option<PathBuf>,
    import_info: &mut Option<ImageInspectInfo>,
    grayscale_confirmed: &mut bool,
    import_opts: &mut MapImportOptions,
    id_prefix: &str,
    on_error: &mut dyn FnMut(String),
) -> bool {
    let mut changed = false;

    // Direct file-picking action buttons so clicking "Import Heightmap" ALWAYS opens the file picker!
    ui.horizontal_wrapped(|ui| {
        let hm_btn = egui::Button::new(RichText::new("📂 Import Heightmap...").strong())
            .fill(Color32::from_rgb(36, 72, 118));
        if ui.add(hm_btn).clicked() {
            match pick_and_inspect_map_file() {
                Ok(Some((path, info))) => {
                    *import_path = Some(path);
                    *import_info = Some(info);
                    *grayscale_confirmed = info.is_grayscale;
                    import_opts.adjustments = HeightmapAdjustments::default();
                    if !matches!(import_opts.kind, MapImportKind::Heightmap { .. }) {
                        import_opts.kind = MapImportKind::Heightmap {
                            min_elevation_m: planet.min_bathymetry_m as f32,
                            max_elevation_m: planet.max_elevation_m as f32,
                            invert: false,
                            grayscale_mode: GrayscaleConversion::LuminanceRec709,
                        };
                    }
                    changed = true;
                }
                Ok(None) => {}
                Err(e) => on_error(e),
            }
        }

        let tt_btn = egui::Button::new(RichText::new("📂 Import Two-Tone Map...").strong())
            .fill(Color32::from_rgb(34, 82, 74));
        if ui.add(tt_btn).clicked() {
            match pick_and_inspect_map_file() {
                Ok(Some((path, info))) => {
                    *import_path = Some(path);
                    *import_info = Some(info);
                    *grayscale_confirmed = true;
                    import_opts.adjustments = HeightmapAdjustments::default();
                    import_opts.kind = MapImportKind::TwoToneLandmask {
                        threshold: 0.45,
                        invert_land: false,
                        detect_ocean_blue: !info.is_grayscale,
                    };
                    changed = true;
                }
                Ok(None) => {}
                Err(e) => on_error(e),
            }
        }
    });

    // Show currently selected file info
    if let (Some(path), Some(info)) = (import_path.as_ref(), import_info.as_ref()) {
        ui.add_space(4.0);
        let palette_lbl = if info.is_grayscale {
            "Grayscale / B&W"
        } else {
            "Color Palette"
        };
        let col = if info.is_grayscale {
            Color32::from_rgb(148, 222, 178)
        } else {
            Color32::from_rgb(248, 198, 108)
        };
        ui.label(
            RichText::new(format!(
                "File: {}  [{}×{}, {:.2}:1, {}]",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("map"),
                info.width,
                info.height,
                info.width as f32 / info.height.max(1) as f32,
                palette_lbl
            ))
            .size(11.5)
            .color(col),
        );
    }

    // Mode switcher (still lets user switch mode on an already-selected file)
    ui.add_space(4.0);
    let is_tt = matches!(import_opts.kind, MapImportKind::TwoToneLandmask { .. });
    ui.horizontal(|ui| {
        ui.label("Mode:");
        if ui.selectable_label(!is_tt, "Heightmap").clicked() && is_tt {
            import_opts.kind = MapImportKind::Heightmap {
                min_elevation_m: planet.min_bathymetry_m as f32,
                max_elevation_m: planet.max_elevation_m as f32,
                invert: false,
                grayscale_mode: GrayscaleConversion::LuminanceRec709,
            };
            if let Some(info) = import_info.as_ref() {
                *grayscale_confirmed = info.is_grayscale;
            }
            changed = true;
        }
        if ui.selectable_label(is_tt, "Two-Tone Landmask").clicked() && !is_tt {
            import_opts.kind = MapImportKind::TwoToneLandmask {
                threshold: 0.45,
                invert_land: false,
                detect_ocean_blue: import_info.map(|i| !i.is_grayscale).unwrap_or(true),
            };
            *grayscale_confirmed = true;
            changed = true;
        }
    });

    // Non-grayscale warning & conversion prompt for Heightmap mode!
    let mut clear_file = false;
    let mut switch_to_twotone = false;
    if let (Some(info), MapImportKind::Heightmap { grayscale_mode, .. }) =
        (import_info.as_ref(), &mut import_opts.kind)
    {
        if !info.is_grayscale {
            ui.add_space(4.0);
            let border = if *grayscale_confirmed {
                Color32::from_rgb(76, 172, 126)
            } else {
                Color32::from_rgb(235, 165, 65)
            };
            let fill = if *grayscale_confirmed {
                Color32::from_rgb(20, 42, 34)
            } else {
                Color32::from_rgb(52, 34, 16)
            };
            egui::Frame::NONE
                .fill(fill)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .stroke(Stroke::new(1.3, border))
                .show(ui, |ui| {
                    if *grayscale_confirmed {
                        ui.label(
                            RichText::new(format!(
                                "✓ Color image will be converted to grayscale ({})",
                                grayscale_mode.label()
                            ))
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(148, 232, 182)),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "⚠ Non-Grayscale Image Detected ({:.0}% colored pixels)",
                                info.colored_fraction * 100.0
                            ))
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(255, 208, 112)),
                        );
                        ui.label(
                            RichText::new(
                                "Heightmaps expect a black, white, and gray palette. Convert this image to grayscale before importing?",
                            )
                            .size(11.5)
                            .color(Color32::from_rgb(240, 224, 195)),
                        );
                    }

                    egui::ComboBox::from_id_salt(format!("{id_prefix}_gray_conv"))
                        .selected_text(grayscale_mode.label())
                        .show_ui(ui, |ui| {
                            for g in GrayscaleConversion::ALL {
                                if ui.selectable_value(grayscale_mode, g, g.label()).changed() {
                                    changed = true;
                                }
                            }
                        });

                    if !*grayscale_confirmed {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(RichText::new("✓ Convert to Grayscale").strong())
                                        .fill(Color32::from_rgb(44, 108, 76)),
                                )
                                .clicked()
                            {
                                *grayscale_confirmed = true;
                                changed = true;
                            }
                            if ui.button("Use as Two-Tone Map").clicked() {
                                switch_to_twotone = true;
                            }
                            if ui.button("Cancel File").clicked() {
                                clear_file = true;
                            }
                        });
                    }
                });
        }
    }
    if switch_to_twotone {
        import_opts.kind = MapImportKind::TwoToneLandmask {
            threshold: 0.45,
            invert_land: false,
            detect_ocean_blue: true,
        };
        *grayscale_confirmed = true;
        changed = true;
    }
    if clear_file {
        *import_path = None;
        *import_info = None;
        *grayscale_confirmed = true;
        changed = true;
    }

    // Mode-specific numeric options
    ui.add_space(4.0);
    let mut show_rgb_weights = false;
    match &mut import_opts.kind {
        MapImportKind::Heightmap {
            min_elevation_m,
            max_elevation_m,
            invert,
            grayscale_mode,
        } => {
            ui.horizontal_wrapped(|ui| {
                ui.label("Min m:");
                changed |= ui.add(egui::DragValue::new(min_elevation_m).speed(100.0)).changed();
                ui.label("Max m:");
                changed |= ui.add(egui::DragValue::new(max_elevation_m).speed(100.0)).changed();
            });
            changed |= ui.checkbox(invert, "Invert Heightmap Luminance").changed();
            if *grayscale_mode == GrayscaleConversion::CustomRgbWeights
                || import_info.is_some_and(|i| !i.is_grayscale)
            {
                show_rgb_weights = true;
            }
        }
        MapImportKind::TwoToneLandmask {
            threshold,
            invert_land,
            detect_ocean_blue,
        } => {
            changed |= ui
                .add(egui::Slider::new(threshold, 0.05..=0.95).text("Land Threshold"))
                .changed();
            changed |= ui
                .checkbox(detect_ocean_blue, "Auto-detect Blue/Cyan Ocean")
                .changed();
            changed |= ui.checkbox(invert_land, "Invert Land / Ocean").changed();
        }
    }

    egui::ComboBox::from_id_salt(format!("{id_prefix}_src_proj"))
        .selected_text(format!(
            "Source Projection: {}",
            import_opts.source_projection.label()
        ))
        .show_ui(ui, |ui| {
            for proj in terranova_format::SourceProjection::ALL {
                if ui
                    .selectable_value(&mut import_opts.source_projection, proj, proj.label())
                    .changed()
                {
                    changed = true;
                }
            }
        });

    ui.horizontal(|ui| {
        if ui
            .add(
                egui::Slider::new(&mut import_opts.lat_span_deg, 30.0..=90.0)
                    .fixed_decimals(0)
                    .suffix("°")
                    .text("Latitude Span (±)"),
            )
            .on_hover_text(
                "Maps the image vertically to ±Latitude Span and pads polar caps beyond it with ocean — prevents polar pinching on hand-drawn or clipped maps!",
            )
            .changed()
        {
            changed = true;
        }
        if (import_opts.lat_span_deg - 90.0).abs() > 0.1
            && ui.small_button("Reset 90°").clicked()
        {
            import_opts.lat_span_deg = 90.0;
            changed = true;
        }
    });

    if matches!(import_opts.kind, MapImportKind::Heightmap { .. }) {
        ui.horizontal(|ui| {
            if ui
                .add(
                    egui::Slider::new(&mut import_opts.coast_smooth_km, 0.0..=1500.0)
                        .clamping(egui::SliderClamping::Never)
                        .fixed_decimals(0)
                        .suffix(" km")
                        .text("Land–Ocean Smooth"),
                )
                .on_hover_text(
                    "Uncapped distance from shoreline to feather abrupt coastal cliffs & sheer shelf drop-offs toward sea level (type any value, 0 = off).",
                )
                .changed()
            {
                if import_opts.coast_smooth_km < 0.0 {
                    import_opts.coast_smooth_km = 0.0;
                }
                changed = true;
            }
            if import_opts.coast_smooth_km > 0.5 && ui.small_button("Off").clicked() {
                import_opts.coast_smooth_km = 0.0;
                changed = true;
            }
        });
        if import_opts.coast_smooth_km > 0.5 {
            egui::Frame::NONE
                .fill(Color32::from_rgb(16, 23, 36))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::same(6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(42, 62, 90)))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Apply:").size(10.5));
                        for t in CoastSmoothTarget::ALL {
                            if ui
                                .selectable_value(&mut import_opts.coast_smooth_target, t, t.label())
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                    if ui
                        .add(
                            egui::Slider::new(&mut import_opts.coast_smooth_strength, 0.0..=1.0)
                                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                .text("Strength"),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Curve:").size(10.5));
                        for c in CoastSmoothCurve::ALL {
                            if ui
                                .selectable_value(&mut import_opts.coast_smooth_curve, c, c.label())
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Slider::new(&mut import_opts.coast_smooth_shape, 0.25..=4.0)
                                    .logarithmic(true)
                                    .fixed_decimals(2)
                                    .text("Shape"),
                            )
                            .on_hover_text(
                                "< 1.0 = steep coastal rise/drop, 1.0 = preset default, > 1.0 = wide flat shelf/beach",
                            )
                            .changed()
                        {
                            changed = true;
                        }
                        // Live mini curve profile plot (0 km shore -> coast_smooth_km)
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::new(104.0, 30.0), Sense::hover());
                        let p = ui.painter_at(rect);
                        p.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(10, 15, 24));
                        p.rect_stroke(
                            rect,
                            CornerRadius::same(3),
                            Stroke::new(1.0, Color32::from_rgb(46, 68, 98)),
                            egui::StrokeKind::Inside,
                        );
                        let mut pts = Vec::with_capacity(25);
                        let s = import_opts.coast_smooth_strength;
                        for k in 0..=24 {
                            let u = k as f32 / 24.0;
                            let r = import_opts
                                .coast_smooth_curve
                                .eval(u, import_opts.coast_smooth_shape);
                            let eff = (1.0 - s) + s * r;
                            let px = rect.left() + 3.0 + u * (rect.width() - 6.0);
                            let py = rect.bottom() - 3.0 - eff * (rect.height() - 6.0);
                            pts.push(Pos2::new(px, py));
                        }
                        p.add(egui::Shape::line(
                            pts,
                            Stroke::new(1.8, Color32::from_rgb(112, 224, 188)),
                        ));
                    });
                });
        }
    }

    egui::ComboBox::from_id_salt(format!("{id_prefix}_aspect_fit"))
        .selected_text(format!("Aspect / Stretch: {}", import_opts.aspect_fit.label()))
        .show_ui(ui, |ui| {
            for mode in AspectFitMode::ALL {
                if ui
                    .selectable_value(&mut import_opts.aspect_fit, mode, mode.label())
                    .changed()
                {
                    changed = true;
                }
            }
        });

    // Color Balancing, Levels Stretch & Tone Curve Controls
    if import_path.is_some() {
        ui.add_space(6.0);
        egui::CollapsingHeader::new(
            RichText::new("Color Balance, Levels & Stretch Adjustments")
                .strong()
                .size(12.0),
        )
        .id_salt(format!("{id_prefix}_adj_hdr"))
        .default_open(true)
        .show(ui, |ui| {
            let adj = &mut import_opts.adjustments;
            changed |= ui
                .add(egui::Slider::new(&mut adj.black_level, 0.0..=0.95).text("Black Clip (Low)"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut adj.white_level, 0.05..=1.0).text("White Clip (High)"))
                .changed();
            if adj.white_level <= adj.black_level + 0.02 {
                adj.white_level = (adj.black_level + 0.02).min(1.0);
            }
            changed |= ui
                .add(egui::Slider::new(&mut adj.brightness, -0.5..=0.5).text("Brightness"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut adj.contrast, 0.2..=3.0).text("Contrast"))
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut adj.gamma, 0.25..=4.0)
                        .logarithmic(true)
                        .text("Gamma Curve"),
                )
                .changed();

            if show_rgb_weights {
                ui.add_space(4.0);
                ui.label(
                    RichText::new("RGB Channel Balance (auto-enables Custom RGB):")
                        .size(11.0)
                        .color(Color32::from_rgb(168, 198, 232)),
                );
                let mut rgb_touched = false;
                rgb_touched |= ui
                    .add(egui::Slider::new(&mut adj.rgb_weights[0], 0.0..=2.0).text("Red Weight"))
                    .changed();
                rgb_touched |= ui
                    .add(egui::Slider::new(&mut adj.rgb_weights[1], 0.0..=2.0).text("Green Weight"))
                    .changed();
                rgb_touched |= ui
                    .add(egui::Slider::new(&mut adj.rgb_weights[2], 0.0..=2.0).text("Blue Weight"))
                    .changed();
                if rgb_touched {
                    if let MapImportKind::Heightmap { grayscale_mode, .. } = &mut import_opts.kind {
                        *grayscale_mode = GrayscaleConversion::CustomRgbWeights;
                    }
                    changed = true;
                }
            }

            if ui.small_button("Reset Balance & Levels").clicked() {
                *adj = HeightmapAdjustments::default();
                changed = true;
            }
        });
    }

    changed
}

pub fn draw_workbench(
    ui: &mut egui::Ui,
    app: &mut AppModel,
    tex_2d: &TextureHandle,
    tex_detail: Option<&TextureHandle>,
) -> Option<Rect> {
    let mut action = WorkbenchAction::None;
    let mut active_2d_rect = None;
    let busy = app.is_busy();
    let active_progress = app.active_progress_summary();
    let progress_minimized = app.progress_minimized;
    let status_msg = app.status_message.clone();
    let status_err = app.status_is_error;
    let mut steady_refresh = app.steady_refresh;

    if let Some(ref mut world) = app.world {
        world.hover_unit = None;
        world.hover_cell = None;

        // 1. Fixed-height 2-row top studio toolbar
        egui::Panel::top("top_toolbar")
            .exact_size(62.0)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(16, 21, 32))
                    .inner_margin(egui::Margin::symmetric(10, 5))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(36, 48, 70))),
            )
            .show(ui, |ui| {
                draw_top_toolbar(
                    ui,
                    world,
                    busy,
                    active_progress.as_ref(),
                    progress_minimized,
                    &mut steady_refresh,
                    &mut action,
                );
            });

        // 2. Fixed-height single-line bottom status + orbital preview bar
        egui::Panel::bottom("bottom_status_bar")
            .exact_size(30.0)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(14, 18, 28))
                    .inner_margin(egui::Margin::symmetric(10, 4))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
            )
            .show(ui, |ui| {
                draw_bottom_bar(ui, world, &status_msg, status_err);
            });

        // 3. Left compact tool palette
        egui::Panel::left("left_tool_palette")
            .exact_size(196.0)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(17, 22, 34))
                    .inner_margin(egui::Margin::same(8))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    draw_left_palette(ui, world);
                });
            });

        // 4. Resizable Right Tabbed Inspector (fixes squished/clipped left edge!)
        egui::Panel::right("right_inspector")
            .resizable(true)
            .default_size(400.0)
            .min_size(280.0)
            .max_size(720.0)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(17, 22, 34))
                    .inner_margin(egui::Margin::same(10))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
            )
            .show(ui, |ui| {
                draw_right_inspector(ui, world, &mut action);
            });

        // 5. Central 2D / 3D / Side-by-Side / Stacked Resizable Viewport
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(9, 13, 21)))
            .show(ui, |ui| {
                let full_rect = ui.available_rect_before_wrap();
                let mut stroke_status: Option<String> = None;

                let mut handle_stroke = |st: &mut WorldState, unit: DVec3, is_start: bool| {
                    if st.brush.kind == BrushKind::InspectPoint {
                        st.inspected_unit = Some(unit.normalize());
                        st.active_tab = InspectorTab::PointInfo;
                        let (lat, lon) = lat_lon_from_unit(unit);
                        stroke_status = Some(format!(
                            "Inspecting point Lat {:+.2}°, Lon {:+.2}°",
                            lat.to_degrees(),
                            lon.to_degrees()
                        ));
                    } else if st.brush.kind == BrushKind::SelectLandmass {
                        let cell = st.mesh.locate_cell(unit);
                        let lid = st.terrain.landmass_id[cell];
                        st.selected_landmass_id = if lid == 0 { None } else { Some(lid) };
                        if let Some(info) = st.terrain.landmasses.iter().find(|l| l.id == lid) {
                            stroke_status = Some(format!(
                                "Selected {} ({}, {:.0} km²)",
                                info.name,
                                info.class.label(),
                                info.area_km2
                            ));
                        }
                        st.mark_dirty();
                    } else if st.brush.kind == BrushKind::SelectPlate {
                        let cell = st.mesh.locate_cell(unit);
                        let pid = st.terrain.plate_id[cell];
                        st.selected_plate_id = if pid == 0 { None } else { Some(pid) };
                        if let Some(ref tec) = st.tectonics {
                            if let Some(pl) = tec.plates.iter().find(|p| p.id == pid) {
                                stroke_status = Some(format!(
                                    "Selected {} ({}, {:.1} cm/yr)",
                                    pl.name,
                                    pl.kind.label(),
                                    pl.speed_cm_per_yr(pl.seed_unit, st.planet.radius_km())
                                ));
                            }
                        }
                        st.mark_dirty();
                    } else if st.brush.kind == BrushKind::PlaceStation {
                        if is_start {
                            // If clicking near an existing station (< 4°), select it; otherwise place a new station pin!
                            let near = st.stations.iter().find(|s| {
                                s.pos_unit.dot(unit).clamp(-1.0, 1.0).acos() < 4.0_f64.to_radians()
                            });
                            if let Some(existing) = near {
                                st.selected_station_id = Some(existing.id);
                                st.solar_profile_dirty = true;
                                st.climograph_dirty = true;
                                stroke_status = Some(format!("Selected station '{}'", existing.name));
                            } else {
                                let new_id = st.add_station_at(unit);
                                let name = st
                                    .stations
                                    .iter()
                                    .find(|s| s.id == new_id)
                                    .map(|s| s.name.clone())
                                    .unwrap_or_default();
                                stroke_status = Some(format!("Pinned weather station: {name}"));
                            }
                            if !matches!(
                                st.active_tab,
                                InspectorTab::WeatherStations
                                    | InspectorTab::Climate
                                    | InspectorTab::Insolation
                            ) {
                                st.active_tab = InspectorTab::WeatherStations;
                            }
                        }
                    } else if st.brush.kind == BrushKind::PlaceVerticalZone {
                        if is_start {
                            let idx = st.climate_cfg.vertical_zones.len() + 1;
                            let dir = st.place_vertical_dir;
                            let lbl = match dir {
                                VerticalForcingDir::Updraft => format!("Updraft {idx}"),
                                VerticalForcingDir::Downdraft => format!("Downdraft {idx}"),
                            };
                            let default_r = (st.planet.diameter_km * 0.11).clamp(180.0, 3200.0);
                            st.climate_cfg.vertical_zones.push(ForcedVerticalAirZone {
                                name: lbl.clone(),
                                enabled: true,
                                direction: dir,
                                center_unit: unit.normalize(),
                                radius_km: default_r,
                                strength: 1.5,
                                swirl_override_rad_s: None,
                            });
                            st.show_forcing_markers = true;
                            st.active_tab = InspectorTab::Climate;
                            stroke_status = Some(format!(
                                "Placed forced {lbl} — click 'Simulate Annual Climate' to apply"
                            ));
                        }
                    } else if st.brush.kind == BrushKind::PlaceJetStream {
                        let u_n = unit.normalize();
                        match st.jet_draw_mode {
                            JetDrawMode::ClickWaypoints => {
                                if is_start {
                                    st.jet_draft_points.push(u_n);
                                    st.show_forcing_markers = true;
                                    stroke_status = Some(format!(
                                        "Jet waypoint #{} placed — click more points, then press Enter or 'Finish Jet'",
                                        st.jet_draft_points.len()
                                    ));
                                }
                            }
                            JetDrawMode::FreehandRibbon => {
                                if is_start {
                                    st.jet_draft_points.clear();
                                    st.jet_draft_points.push(u_n);
                                    st.show_forcing_markers = true;
                                } else if let Some(&last) = st.jet_draft_points.last() {
                                    if last.dot(u_n).clamp(-1.0, 1.0).acos() > 0.015 {
                                        st.jet_draft_points.push(u_n);
                                    }
                                }
                            }
                        }
                    } else if st.brush.kind == BrushKind::PlaceSwirlVortex {
                        if is_start {
                            let idx = st.climate_cfg.swirl_vortices.len() + 1;
                            let layer = st.place_wind_layer;
                            let default_r = (st.planet.diameter_km * 0.12).clamp(250.0, 3400.0);
                            let spd = match layer {
                                WindForcingLayer::OceanCurrent => 1.3,
                                WindForcingLayer::UpperJet => 45.0,
                                _ => 32.0,
                            };
                            let lbl = format!("Swirl {idx}");
                            st.climate_cfg.swirl_vortices.push(ForcedSwirlVortex {
                                name: lbl.clone(),
                                enabled: true,
                                center_unit: unit.normalize(),
                                radius_km: default_r,
                                eyewall_ratio: 0.35,
                                peak_speed_ms: spd,
                                spiral_angle_deg: if layer == WindForcingLayer::OceanCurrent { 10.0 } else { 18.0 },
                                vertical_core: if layer == WindForcingLayer::OceanCurrent { 0.0 } else { 0.8 },
                                layer,
                                mode: st.place_wind_mode,
                                ocean_coupling: st.place_ocean_coupling,
                            });
                            st.show_forcing_markers = true;
                            st.active_tab = InspectorTab::Climate;
                            stroke_status = Some(format!(
                                "Placed forced vortex '{lbl}' — simulate climate to apply"
                            ));
                        }
                    } else if st.brush.kind == BrushKind::PlaceTempSource {
                        if is_start {
                            let idx = st.climate_cfg.temp_sources.len() + 1;
                            let layer = st.place_temp_layer;
                            let lbl = format!("Temp Source {idx}");
                            let default_r = (st.planet.diameter_km * 0.10).clamp(150.0, 2800.0);
                            st.climate_cfg.temp_sources.push(ForcedTemperatureSource {
                                name: lbl.clone(),
                                enabled: true,
                                layer,
                                center_unit: unit.normalize(),
                                radius_km: default_r,
                                mode: TempSourceMode::Static {
                                    target_temp_c: 36.0,
                                },
                            });
                            st.show_forcing_markers = true;
                            st.active_tab = InspectorTab::Climate;
                            stroke_status = Some(format!(
                                "Placed {lbl} — edit Static/Dynamic mode and click 'Simulate Annual Climate'"
                            ));
                        }
                    } else {
                        if is_start {
                            st.push_undo_snapshot();
                        }
                        if apply_brush(&st.mesh, &st.planet, &mut st.terrain, unit, &st.brush) {
                            st.invalidate_downstream_from(PipelineStage::Geology);
                            st.mark_dirty();
                        }
                    }
                };

                let splitter_thick = 6.0;
                match world.view_mode {
                    ViewMode::Map2D => {
                        active_2d_rect = Some(full_rect);
                        show_2d_viewport(
                            ui,
                            world,
                            tex_2d,
                            tex_detail,
                            full_rect,
                            &mut handle_stroke,
                        );
                    }
                    ViewMode::Globe3D => {
                        show_3d_viewport(ui, world, full_rect, &mut handle_stroke);
                    }
                    ViewMode::SplitHorizontal => {
                        let ratio = world.split_ratio.clamp(0.15, 0.85);
                        let split_x = full_rect.left() + full_rect.width() * ratio;
                        let rect_2d = Rect::from_min_max(
                            full_rect.left_top(),
                            Pos2::new(split_x - splitter_thick * 0.5, full_rect.bottom()),
                        );
                        let splitter_rect = Rect::from_min_max(
                            Pos2::new(split_x - splitter_thick * 0.5, full_rect.top()),
                            Pos2::new(split_x + splitter_thick * 0.5, full_rect.bottom()),
                        );
                        let rect_3d = Rect::from_min_max(
                            Pos2::new(split_x + splitter_thick * 0.5, full_rect.top()),
                            full_rect.right_bottom(),
                        );

                        active_2d_rect = Some(rect_2d);
                        ui.scope_builder(egui::UiBuilder::new().max_rect(rect_2d), |ui| {
                            show_2d_viewport(
                                ui,
                                world,
                                tex_2d,
                                tex_detail,
                                rect_2d,
                                &mut handle_stroke,
                            );
                        });
                        ui.scope_builder(egui::UiBuilder::new().max_rect(rect_3d), |ui| {
                            show_3d_viewport(ui, world, rect_3d, &mut handle_stroke);
                        });

                        // Interactive draggable vertical splitter
                        let split_resp = ui.interact(
                            splitter_rect,
                            ui.scope_id().with("split_h_handle"),
                            Sense::click_and_drag(),
                        );
                        if split_resp.hovered() || split_resp.dragged() {
                            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                        }
                        if split_resp.double_clicked() {
                            world.split_ratio = 0.50;
                        } else if split_resp.dragged() {
                            if let Some(pos) = split_resp.interact_pointer_pos() {
                                world.split_ratio = ((pos.x - full_rect.left())
                                    / full_rect.width().max(1.0))
                                .clamp(0.15, 0.85);
                            }
                        }
                        let bar_col = if split_resp.hovered() || split_resp.dragged() {
                            Color32::from_rgb(104, 168, 245)
                        } else {
                            Color32::from_rgb(44, 58, 84)
                        };
                        ui.painter().rect_filled(splitter_rect, 0.0, bar_col);
                    }
                    ViewMode::SplitVertical => {
                        let ratio = world.split_ratio.clamp(0.15, 0.85);
                        let split_y = full_rect.top() + full_rect.height() * ratio;
                        let rect_2d = Rect::from_min_max(
                            full_rect.left_top(),
                            Pos2::new(full_rect.right(), split_y - splitter_thick * 0.5),
                        );
                        let splitter_rect = Rect::from_min_max(
                            Pos2::new(full_rect.left(), split_y - splitter_thick * 0.5),
                            Pos2::new(full_rect.right(), split_y + splitter_thick * 0.5),
                        );
                        let rect_3d = Rect::from_min_max(
                            Pos2::new(full_rect.left(), split_y + splitter_thick * 0.5),
                            full_rect.right_bottom(),
                        );

                        active_2d_rect = Some(rect_2d);
                        ui.scope_builder(egui::UiBuilder::new().max_rect(rect_2d), |ui| {
                            show_2d_viewport(
                                ui,
                                world,
                                tex_2d,
                                tex_detail,
                                rect_2d,
                                &mut handle_stroke,
                            );
                        });
                        ui.scope_builder(egui::UiBuilder::new().max_rect(rect_3d), |ui| {
                            show_3d_viewport(ui, world, rect_3d, &mut handle_stroke);
                        });

                        // Interactive draggable horizontal splitter
                        let split_resp = ui.interact(
                            splitter_rect,
                            ui.scope_id().with("split_v_handle"),
                            Sense::click_and_drag(),
                        );
                        if split_resp.hovered() || split_resp.dragged() {
                            ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
                        }
                        if split_resp.double_clicked() {
                            world.split_ratio = 0.50;
                        } else if split_resp.dragged() {
                            if let Some(pos) = split_resp.interact_pointer_pos() {
                                world.split_ratio = ((pos.y - full_rect.top())
                                    / full_rect.height().max(1.0))
                                .clamp(0.15, 0.85);
                            }
                        }
                        let bar_col = if split_resp.hovered() || split_resp.dragged() {
                            Color32::from_rgb(104, 168, 245)
                        } else {
                            Color32::from_rgb(44, 58, 84)
                        };
                        ui.painter().rect_filled(splitter_rect, 0.0, bar_col);
                    }
                }

                if let Some(msg) = stroke_status {
                    action = WorkbenchAction::SetStatus(msg, false);
                }
            });
    }

    app.steady_refresh = steady_refresh;

    if let Some(ref mut world) = app.world {
        draw_pipeline_prereq_dialog(ui.ctx(), world);
    }

    match action {
        WorkbenchAction::None => {}
        WorkbenchAction::OpenCreateNewProject => {
            app.screen = AppScreen::CreateProject;
        }
        WorkbenchAction::OpenSystemOverview => {
            app.open_stellar_from_workbench();
        }
        WorkbenchAction::OpenProjectFile(path) => {
            app.start_load_project_file(path);
        }
        WorkbenchAction::SaveProject(force_save_as) => {
            app.trigger_save_project(force_save_as);
        }
        WorkbenchAction::SwitchMeshLevel(lvl) => {
            app.start_switch_mesh_level(lvl);
        }
        WorkbenchAction::SimulateClimate(continue_from_existing) => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_climate_prereqs(w, "Simulate Climate & Weather"));
            if ok {
                app.start_simulate_climate(continue_from_existing, false);
            }
        }
        WorkbenchAction::FinishYearClimate => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_climate_prereqs(w, "Finish Year Climate Simulation"));
            if ok {
                app.start_finish_year_simulation();
            }
        }
        WorkbenchAction::SimulateFullWorld | WorkbenchAction::SimulatePipelineFromGeology => {
            app.start_pipeline_from_geology();
        }
        WorkbenchAction::SimulatePipelineFromClimate => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_climate_prereqs(w, "Run Climate → Food Pipeline"));
            if ok {
                app.start_pipeline_from_climate();
            }
        }
        WorkbenchAction::SimulatePipelineFromHydrology => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_hydro_cryo_prereqs(w, "Run Hydrology → Food Pipeline"));
            if ok {
                app.start_pipeline_from_hydrology();
            }
        }
        WorkbenchAction::SolveBackwardBiomes => {
            app.start_solve_backward_biomes();
        }
        WorkbenchAction::RunGeology => {
            app.start_geology_job();
        }
        WorkbenchAction::RunLithologyFeedback => {
            app.start_lithology_feedback_job();
        }
        WorkbenchAction::RunHydrology => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_hydro_cryo_prereqs(w, "Simulate Hydrology, Lakes & Basins"));
            if ok {
                app.start_hydrology_job();
            }
        }
        WorkbenchAction::RunCarveRivers => {
            app.start_carve_rivers_job();
        }
        WorkbenchAction::RunCryosphere => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_hydro_cryo_prereqs(w, "Simulate SIA Glaciers & Sea Ice"));
            if ok {
                app.start_cryosphere_job();
            }
        }
        WorkbenchAction::RunClimateErosion => {
            app.start_climate_erosion_job();
        }
        WorkbenchAction::RunClassifyBiomes => {
            app.start_classify_biomes_job();
        }
        WorkbenchAction::RunFood => {
            let ok = app
                .world
                .as_mut()
                .is_some_and(|w| ensure_food_prereqs(w, "Solve Soils, Staples & Population"));
            if ok {
                app.start_food_job();
            }
        }
        WorkbenchAction::RunRegenerateTerrain => {
            app.start_regenerate_terrain_job();
        }
        WorkbenchAction::RunReliefSynthesis => {
            app.start_relief_synthesis_job();
        }
        WorkbenchAction::RunBackwardTectonics => {
            app.start_backward_tectonics_job();
        }
        WorkbenchAction::RunCoastlineOps => {
            app.start_coastline_ops_job();
        }
        WorkbenchAction::RunPartitionPlates(from_scratch) => {
            if let Some(ref mut w) = app.world {
                w.tectonic_playing = false;
            }
            app.start_partition_plates_job(from_scratch);
        }
        WorkbenchAction::RunStepTectonics(steps) => {
            if let Some(ref mut w) = app.world {
                w.tectonic_playing = false;
            }
            app.start_step_tectonics_job(steps);
        }
        WorkbenchAction::RunGeologicalErosion => {
            app.start_geological_erosion_job();
        }
        WorkbenchAction::RestoreProgressModal => {
            app.progress_minimized = false;
        }
        WorkbenchAction::CancelActiveJob => {
            app.cancel_active_job();
        }
        WorkbenchAction::RunIoJob(label, work) => {
            app.start_io_job(label, work);
        }
        WorkbenchAction::SetStatus(msg, is_err) => {
            app.set_status(msg, is_err);
        }
    }

    active_2d_rect
}

fn draw_top_toolbar(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    busy: bool,
    active_progress: Option<&ActiveProgressSnapshot>,
    progress_minimized: bool,
    steady_refresh: &mut bool,
    action: &mut WorkbenchAction,
) {
    // Row 1: Project, Undo/Redo, 2D/3D Split Modes (Side-by-Side / Stacked / 3D Full), Mesh L5-L10
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("ASTRIDE-TERRANOVA")
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(138, 198, 255)),
        );
        ui.separator();

        if ui.add_enabled(!busy, egui::Button::new("✦ New Project")).clicked() {
            *action = WorkbenchAction::OpenCreateNewProject;
        }
        if ui.add_enabled(!busy, egui::Button::new("Open")).clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Terranova Project", &["terranova"])
                .pick_file()
            {
                *action = WorkbenchAction::OpenProjectFile(path);
            }
        }
        let save_tip = if let Some(ref p) = world.current_project_path {
            format!("Save directly to '{}' (Ctrl+S)", p.display())
        } else {
            "Save project (Ctrl+S)".to_owned()
        };
        if ui
            .add_enabled(!busy, egui::Button::new("Save"))
            .on_hover_text(save_tip)
            .clicked()
        {
            *action = WorkbenchAction::SaveProject(false);
        }
        if ui
            .add_enabled(!busy, egui::Button::new("Save As..."))
            .on_hover_text("Save project to a new file (Ctrl+Shift+S)")
            .clicked()
        {
            *action = WorkbenchAction::SaveProject(true);
        }

        ui.separator();
        if ui.add_enabled(world.can_undo(), egui::Button::new("Undo")).clicked() {
            if world.undo() {
                *action = WorkbenchAction::SetStatus("Undid last terrain edit".to_owned(), false);
            }
        }
        if ui.add_enabled(world.can_redo(), egui::Button::new("Redo")).clicked() {
            if world.redo() {
                *action = WorkbenchAction::SetStatus("Redid terrain edit".to_owned(), false);
            }
        }

        ui.separator();
        // Default 2D Map + Toggleable 3D Globe (Side-by-Side, Stacked Top/Bottom, or 3D Full)
        let mut show_3d = world.view_mode.has_3d();
        if ui.toggle_value(&mut show_3d, "3D Globe").changed() {
            world.view_mode = if show_3d {
                ViewMode::SplitHorizontal
            } else {
                ViewMode::Map2D
            };
        }
        if show_3d {
            if ui
                .selectable_label(world.view_mode == ViewMode::SplitHorizontal, "Side-by-Side")
                .clicked()
            {
                world.view_mode = ViewMode::SplitHorizontal;
            }
            if ui
                .selectable_label(world.view_mode == ViewMode::SplitVertical, "Stacked")
                .clicked()
            {
                world.view_mode = ViewMode::SplitVertical;
            }
            if ui
                .selectable_label(world.view_mode == ViewMode::Globe3D, "3D Full")
                .clicked()
            {
                world.view_mode = ViewMode::Globe3D;
            }
            if matches!(
                world.view_mode,
                ViewMode::SplitHorizontal | ViewMode::SplitVertical
            ) {
                ui.add(
                    egui::DragValue::new(&mut world.split_ratio)
                        .speed(0.01)
                        .range(0.15..=0.85)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                )
                .on_hover_text("2D/3D Split Size Ratio (or drag the divider bar directly)");
            }
        }

        ui.separator();
        // Quick Star System World Switcher (when a Star System with simulable worlds is active)
        let mut switch_world_id: Option<u32> = None;
        if let Some(ref sys) = world.star_system {
            let active_id = sys.active_body_id;
            let active_name = sys
                .body(active_id)
                .map(|b| b.name.as_str())
                .unwrap_or(world.planet.name.as_str());
            let sim_bodies: Vec<(u32, String)> = sys
                .simulable_bodies()
                .into_iter()
                .map(|b| (b.id, b.name.clone()))
                .collect();
            if !sim_bodies.is_empty() {
                egui::ComboBox::from_id_salt("top_sys_world_switcher")
                    .width(142.0)
                    .selected_text(format!("🪐 {active_name}"))
                    .show_ui(ui, |ui| {
                        for (bid, bname) in &sim_bodies {
                            if ui.selectable_label(*bid == active_id, bname).clicked()
                                && *bid != active_id
                            {
                                switch_world_id = Some(*bid);
                            }
                        }
                    });
                ui.separator();
            }
        }
        if let Some(tid) = switch_world_id {
            match world.switch_active_system_body(tid) {
                Ok(msg) => *action = WorkbenchAction::SetStatus(msg, false),
                Err(e) => *action = WorkbenchAction::SetStatus(e, true),
            }
        }

        let cur_lvl = world.mesh.level;
        let r_km = world.planet.radius_km();
        let lvl_short = format!(
            "Mesh: L{} ({})",
            cur_lvl,
            crate::state::format_cell_count(world.mesh.cell_count())
        );
        ui.add_enabled_ui(!busy, |ui| {
            egui::ComboBox::from_id_salt("mesh_level_combo")
                .width(142.0)
                .selected_text(lvl_short)
                .show_ui(ui, |ui| {
                    for lvl in 5u8..=11u8 {
                        let label = mesh_level_description(lvl, r_km);
                        let rich = if lvl >= 11 {
                            RichText::new(label).color(Color32::from_rgb(255, 186, 98))
                        } else {
                            RichText::new(label)
                        };
                        if ui.selectable_label(cur_lvl == lvl, rich).clicked() && lvl != cur_lvl {
                            *action = WorkbenchAction::SwitchMeshLevel(lvl);
                        }
                    }
                });
        });

        // Right-aligned Pipeline Pass LED Tracker + Compact Mini Progress Bar
        ui.separator();
        draw_pipeline_led_strip(ui, world, active_progress, progress_minimized, action);
    });

    // Row 2: 2D Projection, Map Overlay, Display & Anti-Flicker Toggles
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("proj_2d_combo")
            .width(154.0)
            .selected_text(world.projection_2d.label())
            .show_ui(ui, |ui| {
                for p in [Projection2D::Equirectangular, Projection2D::Mollweide] {
                    if ui
                        .selectable_value(&mut world.projection_2d, p, p.label())
                        .changed()
                    {
                        world.mark_dirty();
                    }
                }
            });

        egui::ComboBox::from_id_salt("overlay_combo")
            .width(174.0)
            .selected_text(world.overlay.label())
            .show_ui(ui, |ui| {
                for ov in MapOverlay::ALL {
                    if ui
                        .selectable_value(&mut world.overlay, ov, ov.label())
                        .changed()
                    {
                        world.mark_dirty();
                    }
                }
            });

        if world.overlay == MapOverlay::Biomes {
            for pal in [BiomePalette::Natural, BiomePalette::HighContrast] {
                if ui
                    .selectable_value(&mut world.biome_palette, pal, pal.label())
                    .changed()
                {
                    world.mark_dirty();
                }
            }
        } else if world.overlay == MapOverlay::LiveWeatherAwx {
            egui::ComboBox::from_id_salt("top_live_awx_mode")
                .width(126.0)
                .selected_text(world.live_awx_mode.label())
                .show_ui(ui, |ui| {
                    for m in LiveAwxMapMode::ALL {
                        if ui
                            .selectable_value(&mut world.live_awx_mode, m, m.label())
                            .changed()
                        {
                            world.mark_dirty();
                        }
                    }
                });
            let lbl = if world.live_awx_playing { "⏸ Live" } else { "▶ Live" };
            if ui.toggle_value(&mut world.live_awx_playing, lbl).clicked() && world.live_awx_playing {
                world.weather_playing = false;
                world.orbit_playing = false;
                if let Some(ref c) = world.climate {
                    if world.live_awx_runtime.is_none() {
                        world.live_awx_sim_day = c.day_at_phase(world.preview_year_frac);
                    }
                }
                world.mark_dirty();
            }
            if ui.small_button("🎲").on_hover_text("Re-roll Live Weather synoptic seed").clicked() {
                world.live_weather_seed = world.live_weather_seed.wrapping_add(137);
                world.mark_dirty();
            }
            ui.checkbox(&mut world.show_live_storm_markers, "Storms")
                .on_hover_text("Show active cyclone/storm tracks, centers & Fujiwhara merger badges");
            if ui.small_button("Tester").on_hover_text("Open Live AWX Sandbox & .awx/.awxm Loader").clicked() {
                world.active_tab = InspectorTab::ImportExport;
            }
        }

        ui.separator();
        ui.checkbox(&mut world.show_legend, "Legend");
        if ui.checkbox(&mut world.show_hillshade, "Shade").changed()
            | ui.checkbox(&mut world.show_contours, "Contours").changed()
            | ui.checkbox(&mut world.show_graticule, "Grid").changed()
            | ui.checkbox(&mut world.show_day_night, "Day/Night").changed()
            | ui.checkbox(&mut world.show_ring_shadow, "Ring Shadow").changed()
        {
            world.mark_dirty();
        }
        ui.separator();
        ui.checkbox(steady_refresh, "Anti-Flicker")
            .on_hover_text("Keeps a steady VSync frame cadence to prevent Windows DWM/VRR black-frame flashes");
    });
}

/// Draws the Full-Sim Pipeline Pass Tracker with glowing status LEDs in the top bar:
/// - **Green:** Simulated previously & up to date
/// - **Orange:** Last simulated pass
/// - **Red:** Needs to be simulated (never run, or stale because an upstream pass changed)
/// - **Purple:** Currently being simulated
/// Followed immediately by a compact mini progress bar + percentage when a job is active!
fn draw_pipeline_led_strip(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    active_progress: Option<&ActiveProgressSnapshot>,
    progress_minimized: bool,
    action: &mut WorkbenchAction,
) {
    let active_stage = active_progress.and_then(|p| p.active_stage);
    let t_sec = ui.ctx().input(|i| i.time) as f32;
    let pulse = 0.72 + 0.28 * (t_sec * 5.0).sin();

    egui::Frame::NONE
        .fill(Color32::from_rgb(20, 27, 42))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 60, 88)))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for stage in PipelineStage::ALL {
                    let st = world.pipeline_stages[stage as usize];
                    let is_active = active_stage == Some(stage);
                    let is_last =
                        st == StageRunState::UpToDate && world.last_simulated_stage == Some(stage);

                    let (led_col, glow_col, status_desc) = if is_active {
                        let a = (150.0 * pulse) as u8;
                        (
                            Color32::from_rgb(196, 118, 255),
                            Color32::from_rgba_unmultiplied(178, 86, 255, a),
                            "Currently being simulated",
                        )
                    } else if is_last {
                        (
                            Color32::from_rgb(255, 166, 52),
                            Color32::from_rgba_unmultiplied(255, 148, 32, 95),
                            "Last simulated pass (up to date)",
                        )
                    } else if st == StageRunState::UpToDate {
                        (
                            Color32::from_rgb(76, 218, 122),
                            Color32::from_rgba_unmultiplied(56, 200, 102, 80),
                            "Simulated previously (up to date)",
                        )
                    } else if st == StageRunState::Stale {
                        (
                            Color32::from_rgb(242, 76, 76),
                            Color32::from_rgba_unmultiplied(235, 64, 64, 90),
                            "STALE DATA — upstream stage changed; re-simulate to refresh",
                        )
                    } else {
                        (
                            Color32::from_rgb(220, 68, 68),
                            Color32::from_rgba_unmultiplied(200, 52, 52, 65),
                            "Needs to be simulated",
                        )
                    };

                    let (rect, resp) = ui.allocate_exact_size(Vec2::new(42.0, 18.0), Sense::click());
                    let painter = ui.painter();
                    if resp.hovered() {
                        painter.rect_filled(
                            rect,
                            CornerRadius::same(3),
                            Color32::from_rgba_unmultiplied(255, 255, 255, 18),
                        );
                    }
                    let dot_center = Pos2::new(rect.left() + 7.0, rect.center().y);
                    painter.circle_filled(dot_center, 5.5, glow_col);
                    painter.circle_filled(dot_center, 3.6, led_col);
                    painter.text(
                        Pos2::new(rect.left() + 14.0, rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        stage.short_label(),
                        egui::FontId::proportional(10.5),
                        if is_active {
                            Color32::from_rgb(236, 205, 255)
                        } else if st == StageRunState::Stale {
                            Color32::from_rgb(255, 168, 152)
                        } else {
                            Color32::from_rgb(206, 220, 238)
                        },
                    );
                    if resp
                        .on_hover_text(format!(
                            "{}\nStatus: {status_desc}\nClick to open tab.",
                            stage.full_label()
                        ))
                        .clicked()
                    {
                        world.active_tab = stage.inspector_tab();
                    }
                }
            });
        });

    // Compact Mini Progress Bar + Percentage right next to the LEDs when any job is running
    if let Some(prog) = active_progress {
        ui.add_space(4.0);
        let frac = prog.fraction.unwrap_or_else(|| {
            0.18 + 0.72 * (0.5 - 0.5 * (t_sec * 1.55).cos())
        });
        let pct_text = if let Some(f) = prog.fraction {
            format!("{:.0}%", (f * 100.0).clamp(0.0, 100.0))
        } else {
            format!("{:.0}s", prog.elapsed_secs)
        };
        let bar_resp = ui
            .add(
                egui::ProgressBar::new(frac)
                    .desired_width(118.0)
                    .desired_height(16.0)
                    .text(RichText::new(pct_text).size(10.5).strong())
                    .animate(!prog.cancelling),
            )
            .on_hover_text(format!("{}\n{}", prog.title, prog.detail));
        if progress_minimized && bar_resp.clicked() {
            *action = WorkbenchAction::RestoreProgressModal;
        }
        if progress_minimized {
            if ui
                .small_button("↗")
                .on_hover_text("Restore full progress popup")
                .clicked()
            {
                *action = WorkbenchAction::RestoreProgressModal;
            }
        }
        if prog.can_cancel && !prog.cancelling {
            if ui
                .small_button(RichText::new("✕").color(Color32::from_rgb(255, 130, 130)))
                .on_hover_text("Cancel running simulation")
                .clicked()
            {
                *action = WorkbenchAction::CancelActiveJob;
            }
        }
    } else if world.has_any_stale_stage() {
        ui.add_space(4.0);
        ui.label(
            RichText::new("⚠ Stale")
                .size(10.5)
                .strong()
                .color(Color32::from_rgb(255, 168, 86)),
        )
        .on_hover_text(
            "One or more simulated passes are stale because an upstream stage changed. Hover the red LEDs or open their tabs to refresh.",
        );
    }
}

/// Renders an inline amber/red warning banner inside a tab whenever that stage holds stale data
/// from an earlier simulation run prior to an upstream edit.
fn draw_stale_stage_warning(ui: &mut egui::Ui, world: &WorldState, stage: PipelineStage) {
    if !world.is_stage_stale(stage) {
        return;
    }
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(128, 52, 24, 150))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .stroke(Stroke::new(1.0, Color32::from_rgb(245, 148, 72)))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "⚠ Stale Data: An upstream pass changed since {} was last simulated. Re-run this stage (or Run → Food) to refresh.",
                    stage.full_label()
                ))
                .size(11.0)
                .color(Color32::from_rgb(255, 224, 185)),
            );
        });
    ui.add_space(4.0);
}

fn draw_left_palette(ui: &mut egui::Ui, world: &mut WorldState) {
    ui.label(
        RichText::new("CANVAS TOOLS")
            .strong()
            .size(12.5)
            .color(Color32::from_rgb(165, 198, 240)),
    );
    ui.add_space(4.0);

    let full_w = ui.available_width().max(120.0);
    for kind in BrushKind::ALL {
        let selected = world.brush.kind == kind;
        let btn = egui::Button::new(RichText::new(kind.label()).color(if selected {
            Color32::from_rgb(245, 250, 255)
        } else {
            Color32::from_rgb(185, 200, 220)
        }))
        .min_size(Vec2::new(full_w, 25.0))
        .fill(if selected {
            Color32::from_rgb(38, 72, 122)
        } else {
            Color32::from_rgb(24, 31, 46)
        })
        .stroke(Stroke::new(
            1.0,
            if selected {
                Color32::from_rgb(105, 165, 245)
            } else {
                Color32::from_rgb(40, 52, 74)
            },
        ));
        if ui.add(btn).clicked() {
            world.brush.kind = kind;
            if kind == BrushKind::InspectPoint {
                world.active_tab = InspectorTab::PointInfo;
            } else if kind == BrushKind::PaintShoreline {
                world.overlay = MapOverlay::ShorelineModifiers;
                world.mark_dirty();
            } else if kind == BrushKind::PaintReliefMask {
                world.overlay = MapOverlay::ReliefMasks;
                world.mark_dirty();
            } else if kind == BrushKind::PaintBathymetry {
                world.overlay = MapOverlay::BathymetryHints;
                world.mark_dirty();
            } else if kind == BrushKind::PaintBiome {
                world.overlay = MapOverlay::Biomes;
                world.show_painted_biome_targets = true;
                world.active_tab = InspectorTab::HydrologyAndBiomes;
                world.mark_dirty();
            } else if kind == BrushKind::SelectPlate && world.tectonics.is_some() {
                world.overlay = MapOverlay::TectonicPlates;
                world.active_tab = InspectorTab::Tectonics;
                world.mark_dirty();
            } else if kind == BrushKind::PlaceStation {
                world.show_stations = true;
                if world.active_tab != InspectorTab::Climate {
                    world.active_tab = InspectorTab::Insolation;
                }
            } else if matches!(
                kind,
                BrushKind::PlaceVerticalZone
                    | BrushKind::PlaceJetStream
                    | BrushKind::PlaceSwirlVortex
                    | BrushKind::PlaceTempSource
            ) {
                world.show_forcing_markers = true;
                world.active_tab = InspectorTab::Climate;
            }
        }
    }

    // Enter commits an active Click-Waypoints jet draft; Escape cancels it.
    if world.brush.kind == BrushKind::PlaceJetStream && !world.jet_draft_points.is_empty() {
        if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            world.commit_jet_stream_draft();
        } else if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            world.jet_draft_points.clear();
        }
    }

    if world.brush.kind == BrushKind::PlaceVerticalZone {
        ui.add_space(6.0);
        ui.label(RichText::new("Placement Direction:").strong().size(11.5));
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut world.place_vertical_dir,
                VerticalForcingDir::Updraft,
                "↑ Updraft",
            );
            ui.selectable_value(
                &mut world.place_vertical_dir,
                VerticalForcingDir::Downdraft,
                "↓ Downdraft",
            );
        });
    } else if matches!(
        world.brush.kind,
        BrushKind::PlaceJetStream | BrushKind::PlaceSwirlVortex
    ) {
        ui.add_space(6.0);
        if world.brush.kind == BrushKind::PlaceJetStream {
            ui.label(RichText::new("Draw Mode:").strong().size(11.5));
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut world.jet_draw_mode,
                    JetDrawMode::FreehandRibbon,
                    "Freehand",
                );
                ui.selectable_value(
                    &mut world.jet_draw_mode,
                    JetDrawMode::ClickWaypoints,
                    "Waypoints",
                );
            });
            ui.checkbox(&mut world.jet_draft_closed, "Closed Planetary Loop");
            if !world.jet_draft_points.is_empty() {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(world.jet_draft_points.len() >= 2, egui::Button::new("✓ Finish Jet").small())
                        .clicked()
                    {
                        world.commit_jet_stream_draft();
                    }
                    if ui.small_button("Cancel").clicked() {
                        world.jet_draft_points.clear();
                    }
                });
            }
        }
        ui.label(RichText::new("Target Layer:").strong().size(11.5));
        egui::ComboBox::from_id_salt("place_wind_layer_cb")
            .width(full_w)
            .selected_text(world.place_wind_layer.label())
            .show_ui(ui, |ui| {
                for l in WindForcingLayer::ALL {
                    ui.selectable_value(&mut world.place_wind_layer, l, l.label());
                }
            });
        ui.label(RichText::new("Physics Mode:").strong().size(11.5));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut world.place_wind_mode, WindForcingMode::AdditivePush, "Additive");
            ui.selectable_value(&mut world.place_wind_mode, WindForcingMode::HardOverride, "Override");
        });
        ui.label(RichText::new("Air ↔ Ocean Coupling:").strong().size(11.5));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut world.place_ocean_coupling, OceanForcingCoupling::Coupled, "Coupled");
            ui.selectable_value(&mut world.place_ocean_coupling, OceanForcingCoupling::Decoupled, "Decoupled");
        });
    } else if world.brush.kind == BrushKind::PlaceTempSource {
        ui.add_space(6.0);
        ui.label(RichText::new("Target Layer:").strong().size(11.5));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut world.place_temp_layer, TempSourceLayer::Surface, "Surface");
            ui.selectable_value(&mut world.place_temp_layer, TempSourceLayer::Air, "Air");
            ui.selectable_value(&mut world.place_temp_layer, TempSourceLayer::Sea, "Sea");
        });
    }

    if world.brush.kind.modifies_terrain() {
        ui.add_space(10.0);
        ui.separator();
        ui.label(
            RichText::new("BRUSH SETTINGS")
                .strong()
                .size(12.0)
                .color(Color32::from_rgb(165, 198, 240)),
        );

        ui.label("Shape:");
        egui::ComboBox::from_id_salt("brush_shape_combo")
            .width(full_w)
            .selected_text(world.brush.shape.label())
            .show_ui(ui, |ui| {
                for sh in BrushShape::ALL {
                    ui.selectable_value(&mut world.brush.shape, sh, sh.label());
                }
            });

        match world.brush.shape {
            BrushShape::Square | BrushShape::Ellipse => {
                ui.label(format!("Angle: {:.0}°", world.brush.angle_deg));
                ui.add(
                    egui::Slider::new(&mut world.brush.angle_deg, -180.0..=180.0).show_value(false),
                );
                if world.brush.shape == BrushShape::Ellipse {
                    ui.label(format!("Aspect: {:.2}", world.brush.aspect_ratio));
                    ui.add(
                        egui::Slider::new(&mut world.brush.aspect_ratio, 0.15..=1.0)
                            .show_value(false),
                    );
                }
            }
            BrushShape::Organic => {
                ui.label(format!("Roughness: {:.0}%", world.brush.organic_roughness * 100.0));
                ui.add(
                    egui::Slider::new(&mut world.brush.organic_roughness, 0.1..=0.85)
                        .show_value(false),
                );
                ui.horizontal(|ui| {
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut world.brush.shape_seed));
                    if ui.small_button("🎲").clicked() {
                        world.brush.shape_seed = world
                            .brush
                            .shape_seed
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223);
                    }
                });
            }
            BrushShape::Scatter => {
                ui.label(format!("Islands / Dab: {}", world.brush.scatter_count));
                ui.add(
                    egui::Slider::new(&mut world.brush.scatter_count, 3..=16).show_value(false),
                );
                ui.horizontal(|ui| {
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut world.brush.shape_seed));
                    if ui.small_button("🎲").clicked() {
                        world.brush.shape_seed = world
                            .brush
                            .shape_seed
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223);
                    }
                });
            }
            BrushShape::Circle => {}
        }

        let max_r = (world.planet.diameter_km * 0.25).max(150.0);
        let min_r = 1.0_f64;
        if world.brush.radius_km < 20.0 {
            ui.label(format!("Radius: {:.1} km", world.brush.radius_km));
        } else {
            ui.label(format!("Radius: {:.0} km", world.brush.radius_km));
        }
        ui.add(
            egui::Slider::new(&mut world.brush.radius_km, min_r..=max_r)
                .logarithmic(true)
                .show_value(false),
        );
        ui.checkbox(&mut world.brush.planar_2d_brush, "No Polar Stretch")
            .on_hover_text("Checked: Undistorted 2D brush shape at all latitudes (no polar horizontal stretching). Unchecked: 3D spherical geodesic footprint.");

        ui.label(format!("Strength: {:.0}%", world.brush.strength * 100.0));
        ui.add(egui::Slider::new(&mut world.brush.strength, 0.05..=1.0).show_value(false));

        ui.label(format!("Hardness: {:.0}%", world.brush.hardness * 100.0));
        ui.add(egui::Slider::new(&mut world.brush.hardness, 0.0..=0.95).show_value(false));

        match world.brush.kind {
            BrushKind::Flatten => {
                ui.add_space(4.0);
                ui.label(format!("Target Elev: {:.0} m", world.brush.target_elevation_m));
                ui.add(
                    egui::Slider::new(
                        &mut world.brush.target_elevation_m,
                        (world.planet.min_bathymetry_m as f32)
                            ..=(world.planet.max_elevation_m as f32),
                    )
                    .show_value(false),
                );
            }
            BrushKind::PaintBathymetry => {
                ui.add_space(4.0);
                let label = if world.brush.bathymetry_value > 0.2 {
                    "Shallow Shelf"
                } else if world.brush.bathymetry_value < -0.2 {
                    "Deep Trench"
                } else {
                    "Neutral Floor"
                };
                ui.label(format!("Depth Zone: {label}"));
                ui.add(egui::Slider::new(&mut world.brush.bathymetry_value, -1.0..=1.0));
            }
            BrushKind::PaintShoreline => {
                ui.add_space(6.0);
                ui.label(RichText::new("Shoreline Type:").strong().size(11.5));
                for sm in ShorelineModifier::ALL {
                    let rgb = sm.overlay_rgb();
                    let swatch = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
                        ui.painter().rect_filled(r, CornerRadius::same(2), swatch);
                        ui.selectable_value(&mut world.brush.shoreline_mod, sm, sm.label());
                    });
                }
            }
            BrushKind::PaintReliefMask => {
                ui.add_space(6.0);
                ui.label(RichText::new("Paint Restriction (No Spill):").strong().size(11.0));
                ui.horizontal_wrapped(|ui| {
                    for dom in terranova_tectonics::ReliefPaintDomain::ALL {
                        ui.selectable_value(
                            &mut world.brush.relief_paint_domain,
                            dom,
                            dom.short_label(),
                        )
                        .on_hover_text(dom.tooltip());
                    }
                });
                ui.add_space(4.0);
                ui.label(RichText::new("Height-Biome Relief Mask:").strong().size(11.5));
                for reg in TerrainRegionKind::ALL {
                    let rgb = reg.overlay_rgb();
                    let swatch = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                    let short = reg.label().split('/').next().unwrap_or(reg.label()).trim();
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                        ui.painter().rect_filled(r, CornerRadius::same(2), swatch);
                        ui.selectable_value(&mut world.brush.relief_region, reg, short);
                    });
                }
            }
            BrushKind::PaintBiome => {
                ui.add_space(6.0);
                ui.label(RichText::new("Target Biome Override:").strong().size(11.5));
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                    ui.painter().rect_filled(r, CornerRadius::same(2), Color32::from_rgb(76, 86, 102));
                    ui.selectable_value(
                        &mut world.brush.target_biome_override,
                        0,
                        "Auto / Clear Target",
                    );
                });
                for (idx, bk) in BiomeKind::ALL.iter().enumerate() {
                    if matches!(bk, BiomeKind::OpenOcean | BiomeKind::CoastalShelf) {
                        continue;
                    }
                    let code = (idx + 1) as u16;
                    let rgb = bk.color_rgb_with_palette(world.biome_palette);
                    let swatch = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                        ui.painter().rect_filled(r, CornerRadius::same(2), swatch);
                        ui.selectable_value(
                            &mut world.brush.target_biome_override,
                            code,
                            bk.label(),
                        );
                    });
                }
                if !world.climate_cfg.custom_biomes.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("Custom Biomes:")
                            .strong()
                            .size(11.0)
                            .color(Color32::from_rgb(245, 212, 134)),
                    );
                    for cb in &world.climate_cfg.custom_biomes {
                        let rgb = cb.color_rgb;
                        let swatch = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                            ui.painter().rect_filled(r, CornerRadius::same(2), swatch);
                            ui.selectable_value(
                                &mut world.brush.target_biome_override,
                                cb.id,
                                &cb.name,
                            );
                        });
                    }
                }
            }
            _ => {}
        }
    }

    ui.add_space(12.0);
    ui.separator();
    ui.label(
        RichText::new("VIEWPORT RESET")
            .strong()
            .size(11.5)
            .color(Color32::from_rgb(150, 175, 210)),
    );
    ui.horizontal(|ui| {
        if ui.button("Reset 2D").clicked() {
            world.map2d_pan = [0.0, 0.0];
            world.map2d_zoom = 1.0;
            world.detail_tile_active = false;
        }
        if ui.button("Reset 3D").clicked() {
            world.globe_yaw = -0.45;
            world.globe_pitch = 0.32;
            world.globe_distance = 2.9;
        }
    });
}

fn draw_right_inspector(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let panel_w = ui.available_width().max(200.0);
    // Wrapped tab bar constrained strictly to current panel width so it never pushes Panel::right wider
    ui.scope(|ui| {
        ui.set_max_width(panel_w);
        ui.horizontal_wrapped(|ui| {
            for tab in [
                InspectorTab::PointInfo,
                InspectorTab::PlanetAndRings,
                InspectorTab::TerrainAndCoast,
                InspectorTab::Tectonics,
                InspectorTab::Geology,
                InspectorTab::Insolation,
                InspectorTab::Climate,
                InspectorTab::HydrologyAndBiomes,
                InspectorTab::Food,
                InspectorTab::LiveWeather,
                InspectorTab::WeatherStations,
                InspectorTab::ImportExport,
            ] {
                if ui.selectable_label(world.active_tab == tab, tab.label()).clicked() {
                    world.active_tab = tab;
                }
            }
        });
    });
    ui.separator();

    // `ScrollArea::both()` decouples Panel::right's resize width from wide non-wrapping widgets
    // (like CollapsingHeader titles, ComboBoxes & Sliders) so the panel NEVER snaps back when shrunk!
    egui::ScrollArea::both()
        .id_salt("right_inspector_scroll")
        .auto_shrink([false, false])
        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
        .show(ui, |ui| {
            ui.set_max_width((panel_w - 14.0).max(180.0));
            match world.active_tab {
                InspectorTab::PointInfo => draw_point_info_tab(ui, world),
                InspectorTab::PlanetAndRings => draw_planet_and_rings_tab(ui, world, action),
                InspectorTab::TerrainAndCoast => draw_terrain_and_coast_tab(ui, world, action),
                InspectorTab::Tectonics => draw_tectonics_tab(ui, world, action),
                InspectorTab::Geology => draw_geology_tab(ui, world, action),
                InspectorTab::Insolation => draw_insolation_tab(ui, world, action),
                InspectorTab::Climate => draw_climate_tab(ui, world, action),
                InspectorTab::HydrologyAndBiomes => draw_hydrology_biomes_tab(ui, world, action),
                InspectorTab::Food => draw_food_tab(ui, world, action),
                InspectorTab::LiveWeather => draw_live_weather_tab(ui, world, action),
                InspectorTab::WeatherStations => draw_weather_stations_tab(ui, world),
                InspectorTab::ImportExport => draw_import_export_tab(ui, world, action),
            }
        });
}

fn draw_weather_stations_tab(ui: &mut egui::Ui, world: &mut WorldState) {
    let full_w = ui.available_width().max(180.0);

    ui.label(RichText::new("Weather Stations Hub").strong().size(14.0));
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut world.show_stations, "Show Pins");
        if ui
            .small_button("📍 Pin on Map")
            .on_hover_text("Click anywhere on the 2D/3D map to place or select a weather station")
            .clicked()
        {
            world.brush.kind = BrushKind::PlaceStation;
            world.show_stations = true;
        }
        if ui
            .small_button("+ Add Station")
            .on_hover_text("Add a new station at the currently inspected point (or 0°, 0°)")
            .clicked()
        {
            let pos = world
                .inspected_unit
                .unwrap_or_else(|| terranova_core::unit_from_lat_lon(0.0, 0.0));
            world.add_station_at(pos);
            world.show_stations = true;
        }
    });

    ui.add_space(4.0);

    // 1. All Stations List
    let mut click_st = None;
    let mut del_st = None;
    info_section(ui, &format!("STATIONS ({})", world.stations.len()), |ui| {
        if world.stations.is_empty() {
            ui.label(
                RichText::new("No weather stations yet. Click 'Pin on Map' or '+ Add Station'.")
                    .size(11.5)
                    .color(Color32::from_rgb(156, 176, 206)),
            );
        }
        for st in &world.stations {
            let is_sel = world.selected_station_id == Some(st.id);
            let (lat, lon) = st.lat_lon_deg();
            ui.horizontal(|ui| {
                let (sw, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                ui.painter().rect_filled(
                    sw,
                    CornerRadius::same(5),
                    Color32::from_rgb(st.color_rgb[0], st.color_rgb[1], st.color_rgb[2]),
                );
                if ui
                    .selectable_label(is_sel, format!("{} ({:+.1}°, {:+.1}°)", st.name, lat, lon))
                    .clicked()
                {
                    click_st = Some(st.id);
                }
                if world.stations.len() > 1 && ui.small_button("×").clicked() {
                    del_st = Some(st.id);
                }
            });
        }
    });

    if let Some(id) = click_st {
        world.selected_station_id = Some(id);
        world.solar_profile_dirty = true;
        world.climograph_dirty = true;
    }
    if let Some(id) = del_st {
        world.stations.retain(|s| s.id != id);
        if world.selected_station_id == Some(id) {
            world.selected_station_id = world.stations.first().map(|s| s.id);
        }
        world.solar_profile_dirty = true;
        world.climograph_dirty = true;
        world.has_unsaved_changes = true;
    }

    let Some(sel_id) = world.selected_station_id else {
        return;
    };

    // 2. Selected Station Properties (Name, Color, Coordinates)
    let mut edited_station_pos = false;
    let mut edited_station_meta = false;
    let mut station_unit = None;
    let mut station_lat_lon = (0.0_f64, 0.0_f64);
    if let Some(st) = world.stations.iter_mut().find(|s| s.id == sel_id) {
        info_section(ui, "STATION SETTINGS", |ui| {
            ui.horizontal(|ui| {
                ui.label("Name:");
                let te = egui::TextEdit::singleline(&mut st.name)
                    .desired_width((ui.available_width() - 4.0).max(80.0));
                if ui.add(te).changed() {
                    edited_station_meta = true;
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Pin Color:");
                if ui.color_edit_button_srgb(&mut st.color_rgb).changed() {
                    edited_station_meta = true;
                }
                const QUICK_COLORS: [[u8; 3]; 7] = [
                    [255, 210, 82],
                    [98, 224, 245],
                    [245, 118, 148],
                    [132, 238, 148],
                    [202, 152, 255],
                    [255, 158, 92],
                    [240, 246, 255],
                ];
                for c in QUICK_COLORS {
                    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::click());
                    let selected_col = st.color_rgb == c;
                    ui.painter().rect_filled(
                        rect,
                        CornerRadius::same(3),
                        Color32::from_rgb(c[0], c[1], c[2]),
                    );
                    if selected_col {
                        ui.painter().rect_stroke(
                            rect,
                            CornerRadius::same(3),
                            Stroke::new(1.5, Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if resp.clicked() {
                        st.color_rgb = c;
                        edited_station_meta = true;
                    }
                }
            });

            let (mut lat_deg, mut lon_deg) = st.lat_lon_deg();
            ui.horizontal_wrapped(|ui| {
                ui.label("Lat:");
                let c1 = ui
                    .add(
                        egui::DragValue::new(&mut lat_deg)
                            .speed(0.25)
                            .range(-89.9..=89.9)
                            .suffix("°"),
                    )
                    .changed();
                ui.label("Lon:");
                let c2 = ui
                    .add(
                        egui::DragValue::new(&mut lon_deg)
                            .speed(0.25)
                            .range(-180.0..=180.0)
                            .suffix("°"),
                    )
                    .changed();
                if c1 || c2 {
                    st.pos_unit = terranova_core::unit_from_lat_lon(
                        lat_deg.to_radians(),
                        lon_deg.to_radians(),
                    );
                    edited_station_pos = true;
                }
            });
        });
        station_unit = Some(st.pos_unit);
        station_lat_lon = st.lat_lon_deg();
    }
    if edited_station_pos {
        world.solar_profile_dirty = true;
        world.climograph_dirty = true;
        world.has_unsaved_changes = true;
    } else if edited_station_meta {
        world.has_unsaved_changes = true;
    }

    let Some(unit) = station_unit else {
        return;
    };

    // 3. Location, Terrain, Biome, Hydrology & Cryosphere Summary
    let cell = world.mesh.locate_cell(unit);
    let elev_m = world.terrain.elevation_m[cell];
    let sea_m = world.planet.sea_level_m as f32;
    let is_land = world.terrain.land_mask[cell];
    info_section(ui, "TERRAIN, BIOME & HYDROLOGY", |ui| {
        stat_row(
            ui,
            "Coordinates:",
            format!("{:+.2}° Lat, {:+.2}° Lon", station_lat_lon.0, station_lat_lon.1),
        );
        stat_row(
            ui,
            "Elevation:",
            format!(
                "{:+.0} m ({})",
                elev_m,
                if !is_land {
                    "Ocean / Sea"
                } else if elev_m < sea_m {
                    "Dry Below-Sea Basin"
                } else {
                    "Land"
                }
            ),
        );
        if let Some(ref bm) = world.biome_map {
            if cell < bm.biome_id.len() {
                let (_, bname) =
                    biome_color_and_name(bm.biome_id[cell], &world.climate_cfg.custom_biomes);
                stat_row(ui, "Biome:", bname);
            }
        }
        if let Some(ref hydro) = world.hydrology {
            if let Some(&q) = hydro.discharge_m3s.get(cell) {
                if q > 1.0 {
                    stat_row(ui, "River Discharge:", format!("{q:.1} m³/s"));
                }
            }
            if let Some(&lk) = hydro.lake_kind.get(cell) {
                if lk != LakeKind::None {
                    stat_row(
                        ui,
                        "Lake / Basin:",
                        format!("{} ({:.1} m)", lk.label(), hydro.lake_depth_m[cell]),
                    );
                }
            }
        }
        if let Some(ref cryo) = world.cryosphere {
            if cell < cryo.cryo_class.len() {
                stat_row(ui, "Cryosphere Zone:", cryo.cryo_class[cell].label());
            }
            let ice_m = cryo.ice_thickness_m.get(cell).copied().unwrap_or(0.0);
            if ice_m > 0.5 {
                stat_row(ui, "Glacier Ice:", format!("{ice_m:.0} m thick"));
            }
        }
    });

    // 3b. Surrounding Geology, Local Deposits & Nearest Named Mineral District
    if let Some(ref geo) = world.geology {
        info_section(ui, "SURROUNDING GEOLOGY & MINERALS", |ui| {
            if cell < geo.rock_class.len() {
                stat_row(ui, "Bedrock Class:", geo.rock_class[cell].label());
                stat_row(
                    ui,
                    "Hardness / Solubility:",
                    format!(
                        "{:.0}%  /  {:.0}%",
                        geo.hardness[cell] * 100.0,
                        geo.solubility[cell] * 100.0
                    ),
                );
                let local_res = geo.cell_resources(cell);
                if !local_res.is_empty() {
                    let top_str = local_res
                        .iter()
                        .take(3)
                        .map(|(rk, v)| format!("{} ({:.0}%)", rk.label(), v * 100.0))
                        .collect::<Vec<_>>()
                        .join(", ");
                    stat_row(ui, "Local Deposits:", top_str);
                } else {
                    stat_row(ui, "Local Deposits:", "None above threshold");
                }
                // Find nearest named Mineral District on the sphere
                let r_km = world.planet.radius_km();
                let mut nearest: Option<(&terranova_climate::ResourceDistrict, f64)> = None;
                for d in &geo.districts {
                    let du = terranova_core::unit_from_lat_lon(
                        d.lat_deg.to_radians(),
                        d.lon_deg.to_radians(),
                    );
                    let dist_km = unit.dot(du).clamp(-1.0, 1.0).acos() * r_km;
                    if nearest.map_or(true, |(_, best)| dist_km < best) {
                        nearest = Some((d, dist_km));
                    }
                }
                if let Some((d, dist_km)) = nearest {
                    stat_row(
                        ui,
                        "Nearest District:",
                        format!("{} ({}) — {:.0} km", d.name, d.resource.label(), dist_km),
                    );
                }
            }
        });
    }

    // 3c. Food, Soils, Staples & Habitability Status
    if let Some(ref fd) = world.food {
        info_section(ui, "FOOD & HABITABILITY STATUS", |ui| {
            if let Some(ref reason) = fd.unavailable_reason {
                ui.label(
                    RichText::new(format!("⚠ {reason}"))
                        .size(11.0)
                        .color(Color32::from_rgb(248, 198, 108)),
                );
            } else if cell < fd.soil_kind.len() {
                stat_row(
                    ui,
                    "Soil & Fertility:",
                    format!(
                        "{} ({:.0}%)",
                        fd.soil_kind[cell].label(),
                        fd.soil_fertility[cell] * 100.0
                    ),
                );
                let irr_tag = if fd.irrigated_only[cell] {
                    "Irrigated"
                } else {
                    "Rain-Fed"
                };
                stat_row(
                    ui,
                    "Farmland:",
                    format!("{:.0}% ({irr_tag})", fd.farmland_score[cell] * 100.0),
                );
                stat_row(
                    ui,
                    "Growing / Harvests:",
                    format!(
                        "{:.1} mo  •  {:.1}× / planet yr",
                        fd.growing_months_watered[cell], fd.harvests_per_year[cell]
                    ),
                );
                stat_row(ui, "Dominant Staple:", fd.best_staple[cell].label());
                stat_row(
                    ui,
                    "Lifestyle / Capacity:",
                    format!(
                        "{}  •  {:.1} ppl/km²",
                        fd.primary_lifestyle[cell].label(),
                        fd.people_per_km2[cell]
                    ),
                );
            }
        });
    }

    // 4. Climate, Current Weather, Climograph & Wind Rose
    let cur_yf = world.preview_year_frac;
    info_section(ui, "CLIMATE, CLIMOGRAPH & WIND ROSE", |ui| {
        if let Some(ref clim) = world.climate {
            let s = clim.sample_unit(unit, cur_yf);
            let wl_spd = s.wind_speed_lower();
            let wl_to = (s.wind_lower[0].atan2(s.wind_lower[1]).to_degrees()).rem_euclid(360.0);
            let wl_from = (wl_to + 180.0).rem_euclid(360.0);
            stat_row(
                ui,
                "Now (Air / Surface):",
                format!("{:+.1}°C  /  {:+.1}°C", s.air_temp_c, s.sea_temp_c),
            );
            stat_row(
                ui,
                "Now (Press / Wind):",
                format!(
                    "{:.0} hPa  •  {:.1} m/s from {}",
                    s.pressure_hpa,
                    wl_spd,
                    compass_label(wl_from)
                ),
            );
            stat_row(
                ui,
                "Now (Cloud / Rain):",
                format!(
                    "{:.0}% cloud  •  {:.1} mm/d  •  RH {:.0}%",
                    s.total_cloud() * 100.0,
                    s.precip_mm_day,
                    s.humidity * 100.0
                ),
            );
            ui.add_space(4.0);
        }

        if let Some(cg) = world.ensure_selected_station_climograph().cloned() {
            let chart_w = ui.available_width().max(160.0);
            ui.label(
                RichText::new(format!("Köppen-Geiger: {} — {}", cg.koppen_code, cg.koppen_name))
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(138, 226, 178)),
            );
            ui.label(
                RichText::new(format!(
                    "Temp {:+.1}°C ({:+.1}..{:+.1}°C)  |  Precip {:.0} mm/yr (Snow {:.0})  |  Wind {:.1} m/s",
                    cg.mean_temp_c,
                    cg.min_temp_c,
                    cg.max_temp_c,
                    cg.annual_precip_mm,
                    cg.annual_snow_mm,
                    cg.mean_wind_ms
                ))
                .size(11.0)
                .color(Color32::from_rgb(172, 208, 238)),
            );
            draw_station_climograph(ui, chart_w, 120.0, &cg, cur_yf);
            draw_chart_legend_row(
                ui,
                &[
                    (Color32::from_rgb(66, 148, 228), "Rain (mm)"),
                    (Color32::from_rgb(186, 232, 252), "Snow (mm)"),
                    (Color32::from_rgb(246, 98, 82), "Air Temp (°C)"),
                    (Color32::WHITE, "Current Date"),
                ],
            );

            ui.add_space(6.0);
            ui.label(
                RichText::new("Annual Surface Wind Rose (Prevailing Direction Blowing FROM):")
                    .size(11.5)
                    .color(Color32::from_rgb(198, 218, 242)),
            );
            draw_wind_rose(ui, chart_w, 114.0, &cg);
        } else {
            ui.label(
                RichText::new(
                    "Full-year climate simulation needed for Köppen-Geiger, Climograph, and Wind Rose.",
                )
                .size(11.5)
                .color(Color32::from_rgb(164, 184, 212)),
            );
            if ui.small_button("Open Climate & Weather Tab →").clicked() {
                world.active_tab = InspectorTab::Climate;
            }
        }
    });

    // 5. Annual Solar, Sunrise/Sunset, Twilight & Ring-Eclipse Charts
    let day_len_h = world.planet.day_length_hours;
    let year_len_d = world.planet.year_length_earth_days;
    if let Some(profile) = world.ensure_selected_station_profile().cloned() {
        info_section(ui, "ANNUAL SOLAR, DAYLIGHT & RING-ECLIPSE CHARTS", |ui| {
            let chart_w = ui.available_width().min(full_w).max(160.0);
            ui.label(
                RichText::new(format!(
                    "Daylight: {:.1}h – {:.1}h  |  Mean Net: {:.0} W/m² (Clear {:.0})  |  Peak Ring Loss: {:.0}%",
                    profile.min_daylight_hours,
                    profile.max_daylight_hours,
                    profile.annual_mean_net_w_m2,
                    profile.annual_mean_clear_w_m2,
                    profile.max_ring_loss_frac * 100.0
                ))
                .size(11.0)
                .color(Color32::from_rgb(172, 212, 240)),
            );

            ui.add_space(4.0);
            ui.label(
                RichText::new("Annual Sunrise, Sunset, Twilight & Ring-Eclipse Diagram (click to scrub):")
                    .size(11.5)
                    .color(Color32::from_rgb(198, 218, 242)),
            );
            if let Some(new_yf) = draw_annual_sunrise_chart(
                ui,
                chart_w,
                132.0,
                &profile,
                day_len_h,
                year_len_d,
                cur_yf,
            ) {
                world.preview_year_frac = new_yf;
                world.mark_dirty();
            }
            draw_chart_legend_row(
                ui,
                &[
                    (Color32::from_rgb(242, 198, 92), "Daylight"),
                    (Color32::from_rgb(192, 62, 58), "Ring/Eclipse"),
                    (Color32::from_rgb(142, 82, 114), "Civil Twil."),
                    (Color32::from_rgb(48, 66, 118), "Nautical"),
                    (Color32::from_rgb(26, 36, 68), "Astro"),
                    (Color32::from_rgb(14, 18, 32), "Night"),
                    (Color32::WHITE, "Current Day"),
                ],
            );

            ui.add_space(6.0);
            ui.label(
                RichText::new("Annual Daily-Mean Insolation (W/m² — click to scrub):")
                    .size(11.5)
                    .color(Color32::from_rgb(198, 218, 242)),
            );
            if let Some(new_yf) = draw_annual_insolation_chart(
                ui,
                chart_w,
                88.0,
                &profile,
                year_len_d,
                cur_yf,
            ) {
                world.preview_year_frac = new_yf;
                world.mark_dirty();
            }
            draw_chart_legend_row(
                ui,
                &[
                    (Color32::from_rgb(245, 206, 98), "Clear-Sky (W/m²)"),
                    (Color32::from_rgb(86, 212, 245), "Net w/ Rings (W/m²)"),
                    (Color32::from_rgb(215, 76, 66), "Ring-Shadow Loss"),
                    (Color32::WHITE, "Current Day"),
                ],
            );
        });
    }
}

fn compass_label(deg_cw_from_n: f32) -> &'static str {
    const DIRS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    let idx = (((deg_cw_from_n.rem_euclid(360.0) + 22.5) / 45.0).floor() as usize) % 8;
    DIRS[idx]
}

fn collapsible_section(
    ui: &mut egui::Ui,
    id_salt: &str,
    title: &str,
    default_open: bool,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let max_w = ui.available_width().max(120.0);
    egui::Frame::NONE
        .fill(Color32::from_rgb(20, 27, 42))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 62, 88)))
        .show(ui, |ui| {
            // Constrain max width ONLY (never set_min_width(available_width), which locks Panel::right from shrinking!)
            ui.set_max_width((max_w - 16.0).max(120.0));
            egui::CollapsingHeader::new(
                RichText::new(title)
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(154, 212, 248)),
            )
            .id_salt(id_salt)
            .default_open(default_open)
            .show(ui, |ui| {
                ui.add_space(3.0);
                add_contents(ui);
            });
        });
    ui.add_space(6.0);
}

fn info_section(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    collapsible_section(ui, title, title, true, add_contents);
}

fn ensure_climate_prereqs(world: &mut WorldState, action_title: &str) -> bool {
    if world.geology.is_some() {
        return true;
    }
    world.prereq_dialog = Some(PipelinePrereqDialog {
        action_title: action_title.to_owned(),
        items: vec![
            PipelinePrereqItem {
                label: "2. Tectonics (Plates & Drift)".to_owned(),
                met: world.tectonics.is_some(),
                optional: true,
                target_tab: InspectorTab::Tectonics,
                detail: "Optional — can be skipped for imported or hand-painted terrain.".to_owned(),
            },
            PipelinePrereqItem {
                label: "3. Surface Geology (Bedrock & Hardness)".to_owned(),
                met: false,
                optional: false,
                target_tab: InspectorTab::Geology,
                detail: "Solve Surface Geology (+ optional Lithology Relief Feedback) before Climate so terrain & bedrock are finalized.".to_owned(),
            },
        ],
    });
    false
}

fn ensure_hydro_cryo_prereqs(world: &mut WorldState, action_title: &str) -> bool {
    if world.geology.is_some() && world.annual_climate.is_some() {
        return true;
    }
    world.prereq_dialog = Some(PipelinePrereqDialog {
        action_title: action_title.to_owned(),
        items: vec![
            PipelinePrereqItem {
                label: "2. Tectonics (Plates & Drift)".to_owned(),
                met: world.tectonics.is_some(),
                optional: true,
                target_tab: InspectorTab::Tectonics,
                detail: "Optional — can be skipped for imported or hand-painted terrain.".to_owned(),
            },
            PipelinePrereqItem {
                label: "3. Surface Geology (Bedrock & Permeability)".to_owned(),
                met: world.geology.is_some(),
                optional: false,
                target_tab: InspectorTab::Geology,
                detail: "Provides bedrock permeability, karst drainage, and finalized lithology relief.".to_owned(),
            },
            PipelinePrereqItem {
                label: "5. Full-Year Climate & Weather".to_owned(),
                met: world.annual_climate.is_some(),
                optional: false,
                target_tab: InspectorTab::Climate,
                detail: "Provides annual rainfall, evaporation, and temperature needed for rivers, lakes & glaciers.".to_owned(),
            },
        ],
    });
    false
}

fn ensure_food_prereqs(world: &mut WorldState, action_title: &str) -> bool {
    if world.geology.is_some()
        && world.annual_climate.is_some()
        && world.hydrology.is_some()
        && world.cryosphere.is_some()
    {
        return true;
    }
    world.prereq_dialog = Some(PipelinePrereqDialog {
        action_title: action_title.to_owned(),
        items: vec![
            PipelinePrereqItem {
                label: "2. Tectonics (Plates & Drift)".to_owned(),
                met: world.tectonics.is_some(),
                optional: true,
                target_tab: InspectorTab::Tectonics,
                detail: "Optional — can be skipped for imported or hand-painted terrain.".to_owned(),
            },
            PipelinePrereqItem {
                label: "3. Surface Geology (Bedrock & Parent Soil)".to_owned(),
                met: world.geology.is_some(),
                optional: false,
                target_tab: InspectorTab::Geology,
                detail: "Provides bedrock fertility, volcanic ash, alluvium, and loess.".to_owned(),
            },
            PipelinePrereqItem {
                label: "5. Full-Year Climate & Weather".to_owned(),
                met: world.annual_climate.is_some(),
                optional: false,
                target_tab: InspectorTab::Climate,
                detail: "Provides monthly temperatures, growing season, and precipitation.".to_owned(),
            },
            PipelinePrereqItem {
                label: "6. Hydrology (Rivers, Floodplains & Lakes)".to_owned(),
                met: world.hydrology.is_some(),
                optional: false,
                target_tab: InspectorTab::HydrologyAndBiomes,
                detail: "Provides flood-recession valleys and freshwater irrigation canals.".to_owned(),
            },
            PipelinePrereqItem {
                label: "6. Cryosphere (Glaciers & Permafrost)".to_owned(),
                met: world.cryosphere.is_some(),
                optional: false,
                target_tab: InspectorTab::HydrologyAndBiomes,
                detail: "Identifies glaciated & frozen regions uninhabitable for crops.".to_owned(),
            },
        ],
    });
    false
}

fn draw_pipeline_prereq_dialog(ctx: &egui::Context, world: &mut WorldState) {
    let Some(dlg) = world.prereq_dialog.clone() else {
        return;
    };
    let mut close_dialog = false;
    let mut jump_tab: Option<InspectorTab> = None;

    egui::Window::new("⚠ Simulation Prerequisites Required")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .default_width(470.0)
        .show(ctx, |ui| {
            ui.label(
                RichText::new(format!(
                    "Before running \"{}\", complete the required upstream steps in physical order:",
                    dlg.action_title
                ))
                .strong()
                .size(12.5)
                .color(Color32::from_rgb(245, 224, 168)),
            );
            ui.add_space(6.0);

            for item in &dlg.items {
                let (badge, col) = if item.met {
                    ("✓ Done", Color32::from_rgb(122, 232, 164))
                } else if item.optional {
                    ("○ Optional", Color32::from_rgb(164, 188, 214))
                } else {
                    ("✗ Required", Color32::from_rgb(252, 142, 132))
                };
                egui::Frame::NONE
                    .fill(Color32::from_rgb(18, 25, 38))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::same(7))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(44, 62, 88)))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(badge).strong().color(col));
                            ui.label(RichText::new(&item.label).strong().size(12.0));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let btn_lbl = format!("Go to {} →", item.target_tab.label());
                                if ui.small_button(btn_lbl).clicked() {
                                    jump_tab = Some(item.target_tab);
                                    close_dialog = true;
                                }
                            });
                        });
                        ui.label(
                            RichText::new(&item.detail)
                                .size(10.5)
                                .color(Color32::from_rgb(158, 180, 206)),
                        );
                    });
                ui.add_space(4.0);
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Close").clicked() {
                        close_dialog = true;
                    }
                });
            });
        });

    if let Some(tab) = jump_tab {
        world.active_tab = tab;
    }
    if close_dialog {
        world.prereq_dialog = None;
    }
}

fn stat_row(ui: &mut egui::Ui, label: &str, value: impl Into<String>) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(label)
                .size(11.5)
                .color(Color32::from_rgb(158, 178, 206)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(value.into())
                    .monospace()
                    .size(11.5)
                    .color(Color32::from_rgb(228, 240, 255)),
            );
        });
    });
}

/// Comprehensive Point Info tab displaying EVERY geological, tectonic, orbital/solar,
/// atmospheric, wind/jet, ocean-current, cloud/rain, and forced-source stat at the inspected point.
fn draw_point_info_tab(ui: &mut egui::Ui, world: &mut WorldState) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Point Inspector").strong().size(13.5));
        if ui.small_button("Inspect Tool").clicked() {
            world.brush.kind = BrushKind::InspectPoint;
        }
        if world.inspected_unit.is_some() && ui.small_button("Clear Pin").clicked() {
            world.inspected_unit = None;
        }
    });

    let Some(unit) = world.inspected_unit else {
        ui.add_space(8.0);
        ui.label(
            RichText::new("Select 'Inspect Point' in the left Canvas Tools rail and click anywhere on the 2D map or 3D globe to view all physical, tectonic, solar, wind, ocean, cloud, and rain stats for that exact location.")
                .size(12.0)
                .color(Color32::from_rgb(162, 188, 218)),
        );
        return;
    };

    let (lat_r, lon_r) = lat_lon_from_unit(unit);
    let cell = world.mesh.locate_cell(unit);
    let elev_m = world.terrain.elevation_m[cell];
    let sea_m = world.planet.sea_level_m as f32;
    let is_land = world.terrain.land_mask[cell];

    // Estimate local terrain slope (°) and facing aspect compass from geodesic neighbors
    let r_m = world.planet.radius_m().max(1000.0);
    let ref_up = if unit.y.abs() < 0.985 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let east = unit.cross(ref_up).normalize();
    let north = east.cross(unit).normalize();
    let mut gx = 0.0_f64;
    let mut gy = 0.0_f64;
    let nbrs = world.mesh.cell_neighbors(cell);
    for &nb in nbrs {
        let d = world.mesh.pos_dvec3(nb as usize) - unit;
        let lx = d.dot(east) * r_m;
        let ly = d.dot(north) * r_m;
        let dist2 = (lx * lx + ly * ly).max(1.0);
        let de = (world.terrain.elevation_m[nb as usize] - elev_m) as f64;
        gx += (de * lx) / dist2;
        gy += (de * ly) / dist2;
    }
    let norm = (nbrs.len().max(1) as f64 * 0.5).max(1.0);
    gx /= norm;
    gy /= norm;
    let slope_deg = (gx * gx + gy * gy).sqrt().atan().to_degrees();
    let aspect_deg = ((-gx).atan2(-gy).to_degrees()).rem_euclid(360.0) as f32;

    // 1. Location & Terrain Card
    info_section(ui, "LOCATION & TERRAIN", |ui| {
        stat_row(
            ui,
            "Coordinates:",
            format!("{:+.2}° Lat, {:+.2}° Lon", lat_r.to_degrees(), lon_r.to_degrees()),
        );
        stat_row(ui, "Geodesic Cell:", format!("#{cell} (L{})", world.mesh.level));
        let surface_kind = if !is_land {
            "Ocean / Sea"
        } else if elev_m < sea_m {
            "Dry Below-Sea Basin"
        } else {
            "Continental / Land"
        };
        stat_row(ui, "Surface Type:", surface_kind);
        stat_row(
            ui,
            "Elevation:",
            format!("{:+.0} m ({:+.0} m vs Sea)", elev_m, elev_m - sea_m),
        );
        stat_row(
            ui,
            "Local Slope / Aspect:",
            format!("{:.2}°  (faces {})", slope_deg, compass_label(aspect_deg)),
        );
        let lid = world.terrain.landmass_id[cell];
        if let Some(lm) = world.terrain.landmasses.iter().find(|l| l.id == lid) {
            stat_row(
                ui,
                "Landmass:",
                format!("{} ({}, {:.0} km²)", lm.name, lm.class.label(), lm.area_km2),
            );
        }
        stat_row(ui, "Shoreline Modifier:", world.terrain.shoreline_mod[cell].label());
        stat_row(
            ui,
            "Relief Biome Mask:",
            world
                .terrain
                .relief_mask
                .get(cell)
                .copied()
                .unwrap_or(TerrainRegionKind::Auto)
                .label(),
        );
        if !is_land {
            stat_row(
                ui,
                "Bathymetry Hint:",
                format!("{:+.2}", world.terrain.bathymetry_hint[cell]),
            );
        }
        ui.add_space(3.0);
        if ui.small_button("📍 Pin This Point as Weather Station").clicked() {
            world.add_station_at(unit);
            world.show_stations = true;
        }
    });

    // 2. Tectonics Card
    if let Some(ref tec) = world.tectonics {
        info_section(ui, "PLATE TECTONICS", |ui| {
            let pid = world.terrain.plate_id[cell];
            if let Some(pl) = tec.plates.iter().find(|p| p.id == pid) {
                let spd = pl.speed_cm_per_yr(unit, world.planet.radius_km());
                let vel = pl.velocity_km_per_ma(unit, world.planet.radius_km());
                let az = (vel.dot(east).atan2(vel.dot(north)).to_degrees()).rem_euclid(360.0) as f32;
                stat_row(ui, "Plate:", format!("{} ({})", pl.name, pl.kind.label()));
                stat_row(
                    ui,
                    "Plate Drift:",
                    format!("{:.2} cm/yr → {} ({:.0}°)", spd, compass_label(az), az),
                );
            }
            if cell < tec.crust_thickness_km.len() {
                stat_row(
                    ui,
                    "Crust Type / Thick:",
                    format!(
                        "{} • {:.1} km",
                        if tec.is_continental[cell] { "Continental" } else { "Oceanic" },
                        tec.crust_thickness_km[cell]
                    ),
                );
                stat_row(ui, "Crustal Age:", format!("{:.1} Ma", tec.crust_age_ma[cell]));
                stat_row(
                    ui,
                    "Boundary / Stress:",
                    format!(
                        "{} ({:+.2})",
                        tec.boundary_kind[cell].label(),
                        tec.boundary_stress[cell]
                    ),
                );
            }
        });
    }

    // 3. Solar, Twilight & Ring Shadow Card (uses true physical orbital phase even on partial windows!)
    let (sol_yf, sol_df) = world.effective_solar_year_day_frac();
    let inst_sun = evaluate_instant_solar(unit, &world.planet, &world.orbit, sol_yf, sol_df);
    let day_sun = compute_day_solar_summary(unit, &world.planet, &world.orbit, sol_yf, 24);
    info_section(ui, "SOLAR, TWILIGHT & RING SHADOW", |ui| {
        stat_row(
            ui,
            "Date / Season:",
            format!(
                "Day {:.0}/{:.0} ({})",
                sol_yf * world.planet.year_length_earth_days,
                world.planet.year_length_earth_days,
                season_label(sol_yf)
            ),
        );
        stat_row(
            ui,
            "Sun Elevation:",
            format!("{:+.1}°  ({})", inst_sun.primary_elevation_deg, inst_sun.condition.label()),
        );
        stat_row(
            ui,
            "Instant Flux:",
            format!("{:.0} W/m² (Clear {:.0})", inst_sun.net_flux_w_m2, inst_sun.clear_flux_w_m2),
        );
        stat_row(
            ui,
            "Daily Mean Flux:",
            format!(
                "{:.0} W/m² (Clear {:.0})",
                day_sun.daily_mean_net_w_m2, day_sun.daily_mean_clear_w_m2
            ),
        );
        let sr_ss = match (day_sun.sunrise_local_h, day_sun.sunset_local_h) {
            (Some(sr), Some(ss)) => format!("{sr:.1}h – {ss:.1}h ({:.1}h)", day_sun.daylight_hours),
            _ if day_sun.polar_day => "Polar Day (24h Sun)".to_owned(),
            _ => "Polar Night (0h Sun)".to_owned(),
        };
        stat_row(ui, "Sunrise–Sunset:", sr_ss);
        stat_row(
            ui,
            "Ring Shadow:",
            format!(
                "Inst T {:.0}% • Day Loss {:.1}%",
                inst_sun.ring_transmittance * 100.0,
                day_sun.ring_shadow_loss_frac * 100.0
            ),
        );
        if inst_sun.ring_shine_w_m2 > 0.05 || inst_sun.companion_transmittance < 0.999 {
            stat_row(
                ui,
                "Ring-Shine / Moon:",
                format!(
                    "{:.1} W/m² • Moon T {:.0}%",
                    inst_sun.ring_shine_w_m2,
                    inst_sun.companion_transmittance * 100.0
                ),
            );
        }
    });

    // 4. Climate, Winds, Ocean, Clouds & Rain Cards
    if let Some(ref clim) = world.climate {
        let s = clim.sample_unit(unit, world.preview_year_frac);
        let p_base = (world.planet.effective_pressure_bar() * 1000.0) as f32;
        let annual_cg = world
            .annual_climate
            .as_ref()
            .map(|ac| (ac, ac.sim_mesh.locate_cell(unit), StationClimograph::extract(unit, &world.planet, ac)));

        info_section(ui, "TEMPERATURE, PRESSURE & WINDS", |ui| {
            if let Some((_, _, ref cg)) = annual_cg {
                stat_row(ui, "Köppen-Geiger:", format!("{} — {}", cg.koppen_code, cg.koppen_name));
                stat_row(
                    ui,
                    "Air Temp (Now):",
                    format!("{:+.1} °C  (Yr {:+.1}..{:+.1}°C)", s.air_temp_c, cg.min_temp_c, cg.max_temp_c),
                );
            } else {
                stat_row(ui, "Köppen-Geiger:", "Needs Full-Year Sim");
                stat_row(
                    ui,
                    "Air Temp (Now):",
                    format!("{:+.1} °C (Partial Window)", s.air_temp_c),
                );
            }
            stat_row(
                ui,
                if is_land { "Surface Skin Temp:" } else { "Sea Surface Temp:" },
                format!("{:+.1} °C", s.sea_temp_c),
            );
            stat_row(
                ui,
                "Sea-Level Pressure:",
                format!("{:.1} hPa ({:+.1} hPa)", s.pressure_hpa, s.pressure_hpa - p_base),
            );
            let wl_spd = s.wind_speed_lower();
            let wl_to = (s.wind_lower[0].atan2(s.wind_lower[1]).to_degrees()).rem_euclid(360.0);
            let wl_from = (wl_to + 180.0).rem_euclid(360.0);
            stat_row(
                ui,
                "Surface Wind (L1):",
                format!(
                    "{:.1} m/s ({:.0} km/h) from {}",
                    wl_spd,
                    wl_spd * 3.6,
                    compass_label(wl_from)
                ),
            );
            let wu_spd = s.wind_speed_upper();
            let wu_to = (s.wind_upper[0].atan2(s.wind_upper[1]).to_degrees()).rem_euclid(360.0);
            stat_row(
                ui,
                "Upper Jet (L2):",
                format!(
                    "{:.1} m/s ({:.0} km/h) → {}",
                    wu_spd,
                    wu_spd * 3.6,
                    compass_label(wu_to)
                ),
            );
            let vw_lbl = if s.vertical_w > 0.35 {
                "Updraft / Lift"
            } else if s.vertical_w < -0.35 {
                "Downdraft / Subsidence"
            } else {
                "Neutral"
            };
            stat_row(ui, "Vertical Air (w):", format!("{:+.2} ({vw_lbl})", s.vertical_w));
            if !is_land {
                let oc_spd = s.ocean_speed();
                let oc_to = (s.ocean_vel[0].atan2(s.ocean_vel[1]).to_degrees()).rem_euclid(360.0);
                stat_row(
                    ui,
                    "Ocean Current:",
                    format!("{:.2} m/s → {} ({:.0}°)", oc_spd, compass_label(oc_to), oc_to),
                );
            }
        });

        info_section(ui, "CLOUDS, PRECIPITATION & CRYOSPHERE", |ui| {
            stat_row(ui, "Total Cloud Cover:", format!("{:.0}%", s.total_cloud() * 100.0));
            stat_row(
                ui,
                "Cloud Layers (L/M/H):",
                format!(
                    "{:.0}% Stratus / {:.0}% Cumulus / {:.0}% Cirrus",
                    s.cloud_cover[0] * 100.0,
                    s.cloud_cover[1] * 100.0,
                    s.cloud_cover[2] * 100.0
                ),
            );
            stat_row(ui, "Relative Humidity:", format!("{:.0}%", s.humidity * 100.0));
            stat_row(
                ui,
                "Precip Rate (Now):",
                format!(
                    "{:.2} mm/day ({:.0}% Snow)",
                    s.precip_mm_day,
                    s.snow_frac * 100.0
                ),
            );
            if let Some((ac, ac_cell, ref cg)) = annual_cg {
                stat_row(
                    ui,
                    "Annual Precip / Snow:",
                    format!(
                        "{:.0} mm/yr ({:.0} mm snow)",
                        ac.annual_precip_mm[ac_cell], cg.annual_snow_mm
                    ),
                );
            } else {
                stat_row(ui, "Annual Precip / Snow:", "Needs Full-Year Sim");
            }
            if !is_land {
                let ice_lbl = if s.sea_ice_m >= 1.5 {
                    format!("{:.2} m (Perennial Pack Ice)", s.sea_ice_m)
                } else if s.sea_ice_m >= 0.08 {
                    format!("{:.2} m (Seasonal Sea Ice)", s.sea_ice_m)
                } else {
                    "Open Water".to_owned()
                };
                stat_row(ui, "Sea Ice Thickness:", ice_lbl);
            } else {
                let snow_lbl = if s.snow_depth_m >= 1.2 {
                    format!("{:.2} m SWE (Ice Sheet / Polar Cap)", s.snow_depth_m)
                } else if s.snow_depth_m >= 0.04 {
                    format!("{:.2} m SWE (Snowpack)", s.snow_depth_m)
                } else {
                    "Snow-Free".to_owned()
                };
                stat_row(ui, "Snowpack / Ice Cap:", snow_lbl);
            }
        });
    } else {
        info_section(ui, "CLIMATE & WEATHER", |ui| {
            ui.label(
                RichText::new("No climate simulation yet — open the 'Climate & Weather' tab and click 'Simulate Annual Climate'.")
                    .size(11.5)
                    .color(Color32::from_rgb(154, 178, 206)),
            );
        });
    }

    // 5. Milestone 5: Biomes, Hydrology, Lakes, SIA Glaciers & Backward Anomaly Telemetry
    if world.biome_map.is_some()
        || world.hydrology.is_some()
        || world.cryosphere.is_some()
        || world.inverse_report.is_some()
    {
        info_section(ui, "BIOMES, HYDROLOGY & SIA GLACIERS", |ui| {
            if let Some(ref bm) = world.biome_map {
                if cell < bm.biome_id.len() {
                    let (_, bname) =
                        biome_color_and_name(bm.biome_id[cell], &world.climate_cfg.custom_biomes);
                    stat_row(ui, "Classified Biome:", bname);
                    stat_row(ui, "Aridity Index (P/PET):", format!("{:.2}", bm.aridity_index[cell]));
                }
            }
            let ov = world.terrain.biome_override.get(cell).copied().unwrap_or(0);
            if ov != 0 {
                if let Some((_, tname, _)) =
                    resolve_biome_override(ov, &world.climate_cfg.custom_biomes)
                {
                    stat_row(ui, "Painted Target Biome:", tname);
                }
            }
            if let Some(ref hy) = world.hydrology {
                if cell < hy.basin_id.len() {
                    let bid = hy.basin_id[cell];
                    if bid != 0 {
                        let bkind = if hy.basin_is_endorheic[cell] {
                            "Endorheic (Closed)"
                        } else {
                            "Exorheic (Ocean)"
                        };
                        stat_row(ui, "Rainfall Basin:", format!("#{bid} • {bkind}"));
                    }
                    stat_row(
                        ui,
                        "Runoff / PET:",
                        format!(
                            "{:.0} mm/yr  /  {:.0} mm/yr",
                            hy.runoff_mm_yr[cell], hy.pet_mm_yr[cell]
                        ),
                    );
                    let q_now = hy.discharge_at_year_frac(cell, sol_yf);
                    let ord = hy.strahler_order[cell];
                    if ord > 0 || hy.discharge_m3s[cell] > 1.0 {
                        stat_row(
                            ui,
                            "River Discharge:",
                            format!(
                                "{:.0} m³/s now (Yr {:.0} m³/s • Order {ord})",
                                q_now, hy.discharge_m3s[cell]
                            ),
                        );
                    }
                    let lk = hy.lake_kind[cell];
                    if lk != LakeKind::None {
                        stat_row(
                            ui,
                            "Lake:",
                            format!("{} (Depth {:.1} m)", lk.label(), hy.lake_depth_m[cell]),
                        );
                    }
                }
            }
            if let Some(ref cr) = world.cryosphere {
                if cell < cr.cryo_class.len() {
                    stat_row(ui, "Cryosphere Zone:", cr.cryo_class[cell].label());
                    if cr.ice_thickness_m[cell] > 0.5 {
                        let v = cr.ice_vel_m_yr[cell];
                        let spd = v[0].hypot(v[1]);
                        stat_row(
                            ui,
                            "SIA Glacier Thick / Flow:",
                            format!("{:.0} m  •  {:.1} m/yr", cr.ice_thickness_m[cell], spd),
                        );
                    }
                    if is_land {
                        stat_row(ui, "Surface Mass Balance:", format!("{:+.2} m/yr", cr.smb_m_yr[cell]));
                    }
                }
            }
            if let Some(ref rep) = world.inverse_report {
                if cell < rep.anomaly_score.len() {
                    stat_row(
                        ui,
                        "Naturalness Anomaly:",
                        format!(
                            "{:.2}  (ΔT {:+.1}°C, ΔP {:+.0} mm)",
                            rep.anomaly_score[cell],
                            rep.temp_anomaly_c[cell],
                            rep.precip_anomaly_mm[cell]
                        ),
                    );
                }
            }
        });
    }

    // 5b. Milestone 7: Surface Geology, Resource Deposits & Food / Habitability
    if world.geology.is_some() || world.food.is_some() {
        info_section(ui, "SURFACE GEOLOGY, DEPOSITS & FOOD", |ui| {
            if let Some(ref geo) = world.geology {
                if cell < geo.rock_class.len() {
                    let rc = geo.rock_class[cell];
                    stat_row(ui, "Bedrock / Surface:", rc.label());
                    stat_row(
                        ui,
                        "Column / Hardness:",
                        format!(
                            "Cover {:.1} km • Worn {:.1} km • Hard {:.2}",
                            geo.sediment_cover_km[cell],
                            geo.exhumation_km[cell],
                            geo.hardness[cell]
                        ),
                    );
                    let cell_res = geo.cell_resources(cell);
                    if !cell_res.is_empty() {
                        let summary: String = cell_res
                            .iter()
                            .take(3)
                            .map(|(rk, v)| {
                                format!(
                                    "{} ({:.0}%)",
                                    rk.label().split(' ').next().unwrap_or("Ore"),
                                    v * 100.0
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(" • ");
                        stat_row(ui, "Local Deposits:", summary);
                    }
                }
            }
            if let Some(ref fd) = world.food {
                if let Some(ref reason) = fd.unavailable_reason {
                    stat_row(ui, "Agriculture:", reason.clone());
                } else if cell < fd.soil_fertility.len() && is_land {
                    stat_row(
                        ui,
                        "Soil:",
                        format!(
                            "{} ({:.0}% fertility)",
                            fd.soil_kind[cell].label(),
                            fd.soil_fertility[cell] * 100.0
                        ),
                    );
                    stat_row(
                        ui,
                        "Growing Season:",
                        format!(
                            "{:.1} mo rain / {:.1} mo watered (yr {:.2}×)",
                            fd.growing_months_rain[cell],
                            fd.growing_months_watered[cell],
                            fd.year_length_scale
                        ),
                    );
                    stat_row(
                        ui,
                        "Best Staple:",
                        format!(
                            "{} ({:.1} harvests/yr)",
                            fd.best_staple[cell].label(),
                            fd.harvests_per_year[cell]
                        ),
                    );
                    stat_row(
                        ui,
                        "Lifestyle / Capacity:",
                        format!(
                            "{} • {:.1} people/km²",
                            fd.primary_lifestyle[cell].label(),
                            fd.people_per_km2[cell]
                        ),
                    );
                }
            }
        });
    }

    // 6. Active Forced Weather Sources covering this point
    let r_km = world.planet.radius_km().max(1.0);
    let mut hits: Vec<String> = Vec::new();
    for z in &world.climate_cfg.vertical_zones {
        if !z.enabled {
            continue;
        }
        let d_km = z.center_unit.normalize().dot(unit).clamp(-1.0, 1.0).acos() * r_km;
        if d_km <= z.radius_km * 1.1 {
            let dir = match z.direction {
                VerticalForcingDir::Updraft => "Updraft",
                VerticalForcingDir::Downdraft => "Downdraft",
            };
            hits.push(format!("{} ({dir}, str {:.1}, {:.0} km away)", z.name, z.strength, d_km));
        }
    }
    for ts in &world.climate_cfg.temp_sources {
        if !ts.enabled {
            continue;
        }
        let d_km = ts.center_unit.normalize().dot(unit).clamp(-1.0, 1.0).acos() * r_km;
        if d_km <= ts.radius_km * 1.1 {
            let cur_t = evaluate_temp_source_c(
                ts,
                world.preview_year_frac,
                world.planet.year_length_earth_days,
                world.climate_sim_cfg.multi_year_offset,
            );
            hits.push(format!(
                "{} ({:?} {:+.1}°C now, {:.0} km away)",
                ts.name, ts.layer, cur_t, d_km
            ));
        }
    }
    for jet in &world.climate_cfg.jet_streams {
        if !jet.enabled || jet.waypoints.len() < 2 {
            continue;
        }
        let mut min_km = f64::INFINITY;
        let segs = if jet.closed_loop && jet.waypoints.len() >= 3 {
            jet.waypoints.len()
        } else {
            jet.waypoints.len() - 1
        };
        for s in 0..segs {
            let a = jet.waypoints[s].normalize();
            let b = jet.waypoints[(s + 1) % jet.waypoints.len()].normalize();
            let ab = b - a;
            let t = if ab.length_squared() > 1e-12 {
                ((unit - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = (a + ab * t).normalize();
            let d = unit.dot(q).clamp(-1.0, 1.0).acos() * r_km;
            if d < min_km {
                min_km = d;
            }
        }
        if min_km <= jet.width_km * 1.8 {
            hits.push(format!(
                "➤ {} ({}, {:.1} m/s, {}, {:.0} km from core)",
                jet.name,
                jet.layer.short_tag(),
                jet.speed_ms,
                jet.ocean_coupling.label(),
                min_km
            ));
        }
    }
    for sw in &world.climate_cfg.swirl_vortices {
        if !sw.enabled {
            continue;
        }
        let d_km = sw.center_unit.normalize().dot(unit).clamp(-1.0, 1.0).acos() * r_km;
        if d_km <= sw.radius_km * 1.35 {
            hits.push(format!(
                "🌀 {} ({}, {:+.1} m/s, {}, {:.0} km from eye)",
                sw.name,
                sw.layer.short_tag(),
                sw.peak_speed_ms,
                sw.ocean_coupling.label(),
                d_km
            ));
        }
    }
    if !hits.is_empty() {
        info_section(ui, "ACTIVE FORCED SOURCES HERE", |ui| {
            for h in hits {
                ui.label(
                    RichText::new(format!("• {h}"))
                        .size(11.0)
                        .color(Color32::from_rgb(245, 214, 134)),
                );
            }
        });
    }

    // 7. Milestone 6: Live Weather, 24-Hour Diurnal Chart & 7-Day Forecast Preview (`AwxWeatherRuntime`!)
    if world.live_awx_runtime.is_some() || world.climate.is_some() {
        world.refresh_live_storm_snapshot();
        let rt_opt = world.live_awx_runtime.clone();
        let clim_opt = world.climate.clone();
        let storm_snap = world.live_storm_snapshot.clone();
        let day_h = rt_opt
            .as_ref()
            .map(|r| r.manifest.day_length_hours)
            .unwrap_or(world.planet.day_length_hours)
            .max(1.0);
        let cur_day = if world.live_awx_playing || rt_opt.is_some() {
            world.live_awx_sim_day
        } else if let Some(ref c) = clim_opt {
            c.day_at_phase(world.preview_year_frac)
        } else {
            world.live_awx_sim_day
        };
        let lat_deg = lat_r.to_degrees();
        let lon_deg = lon_r.to_degrees();
        let utc_hr = world.preview_day_frac * day_h;
        let is_retro = rt_opt
            .as_ref()
            .map(|r| r.manifest.retrograde)
            .unwrap_or(world.planet.retrograde);
        let spin_dir = if is_retro { -1.0 } else { 1.0 };
        let local_hr = (utc_hr + spin_dir * (lon_deg / 360.0) * day_h).rem_euclid(day_h);

        let (live, forecast, hourly_24) = if let Some(ref rt) = rt_opt {
            let lv = rt.sample_live_weather_with_storms(
                Some(&storm_snap),
                lat_deg,
                lon_deg,
                cur_day,
                local_hr,
                world.live_weather_seed,
            );
            let fc = rt.sample_forecast(lat_deg, lon_deg, cur_day, 7, world.live_weather_seed);
            let day_step = (day_h / 24.0).max(1.0 / 24.0);
            let h24: Vec<(f32, f32)> = (0..24)
                .map(|h| {
                    let hr = (h as f64 / 24.0) * day_h;
                    let w = rt.sample_live_weather_with_storms(
                        Some(&storm_snap),
                        lat_deg,
                        lon_deg,
                        cur_day + ((hr - local_hr) / day_h) * day_step,
                        hr,
                        world.live_weather_seed,
                    );
                    (w.temp_c, w.precip_mm_hr)
                })
                .collect();
            (lv, fc, h24)
        } else {
            let clim = clim_opt.as_ref().unwrap();
            let lv = AwxWeatherRuntime::sample_live_from_annual_with_orbit(
                &world.planet,
                Some(&world.orbit),
                clim,
                &world.climate_cfg,
                &world.awx_export_opts.markov_params,
                Some(&storm_snap),
                lat_deg,
                lon_deg,
                cur_day,
                local_hr,
                world.live_weather_seed,
            );
            let fc = AwxWeatherRuntime::forecast_from_annual(
                &world.planet,
                clim,
                &world.climate_cfg,
                &world.awx_export_opts.markov_params,
                lat_deg,
                lon_deg,
                cur_day,
                7,
                world.live_weather_seed,
            );
            let day_step = (day_h / 24.0).max(1.0 / 24.0);
            let h24: Vec<(f32, f32)> = (0..24)
                .map(|h| {
                    let hr = (h as f64 / 24.0) * day_h;
                    let w = AwxWeatherRuntime::sample_live_from_annual_with_orbit(
                        &world.planet,
                        Some(&world.orbit),
                        clim,
                        &world.climate_cfg,
                        &world.awx_export_opts.markov_params,
                        Some(&storm_snap),
                        lat_deg,
                        lon_deg,
                        cur_day + ((hr - local_hr) / day_h) * day_step,
                        hr,
                        world.live_weather_seed,
                    );
                    (w.temp_c, w.precip_mm_hr)
                })
                .collect();
            (lv, fc, h24)
        };

        let src_tag = if rt_opt.is_some() {
            "LIVE WEATHER & 7-DAY FORECAST (LOADED .AWX)"
        } else {
            "LIVE WEATHER & 7-DAY FORECAST (AWX RUNTIME)"
        };
        info_section(ui, src_tag, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{}  {}", live.icon, live.condition))
                        .strong()
                        .size(13.0)
                        .color(Color32::from_rgb(235, 245, 255)),
                );
                if ui.small_button("👁 Live Radar").clicked() {
                    world.overlay = MapOverlay::LiveWeatherAwx;
                    world.live_awx_sim_day = cur_day;
                    world.mark_dirty();
                }
                if ui.small_button("🎲 Seed").clicked() {
                    world.live_weather_seed = world.live_weather_seed.wrapping_add(137);
                    world.mark_dirty();
                }
                if ui.small_button("Sandbox").clicked() {
                    world.active_tab = InspectorTab::ImportExport;
                }
            });
            if let Some(ref alert) = live.active_storm {
                egui::Frame::NONE
                    .fill(Color32::from_rgb(58, 24, 28))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 4))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(245, 138, 76)))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("⚠ {alert}"))
                                .strong()
                                .size(11.0)
                                .color(Color32::from_rgb(255, 224, 152)),
                        );
                    });
            }
            stat_row(
                ui,
                "Local Time / Day:",
                format!("Day {:.1}  •  {:02}:{:02} local", cur_day, local_hr as u32, ((local_hr.fract() * 60.0) as u32) % 60),
            );
            stat_row(
                ui,
                "Now / Feels Like:",
                format!("{:+.1}°C  (Feels {:+.1}°C)", live.temp_c, live.feels_like_c),
            );
            stat_row(
                ui,
                "Wind / Gusts:",
                format!(
                    "{:.1} m/s (Gust {:.1}) → {}",
                    live.wind_speed_ms,
                    live.wind_gust_ms,
                    compass_label(live.wind_dir_deg)
                ),
            );
            stat_row(
                ui,
                "Pressure / Clouds:",
                format!(
                    "{:.1} hPa  •  {:.0}% cloud  •  RH {:.0}%",
                    live.pressure_hpa, live.cloud_cover_pct, live.humidity_pct
                ),
            );
            stat_row(
                ui,
                "Precip / Visibility:",
                format!("{:.2} mm/hr  •  Vis {:.1} km", live.precip_mm_hr, live.visibility_km),
            );

            // 24-Hour Diurnal Temperature Curve + Rain Bars
            ui.add_space(4.0);
            let t_min = hourly_24.iter().map(|v| v.0).fold(f32::INFINITY, f32::min);
            let t_max = hourly_24.iter().map(|v| v.0).fold(f32::NEG_INFINITY, f32::max);
            let t_span = (t_max - t_min).max(4.0);
            ui.label(
                RichText::new(format!("24h Diurnal Temp ({:+.1}°C .. {:+.1}°C) & Rain:", t_min, t_max))
                    .size(10.5)
                    .color(Color32::from_rgb(154, 188, 224)),
            );
            let (rect, _) = ui.allocate_exact_size(
                Vec2::new((ui.available_width() - 4.0).max(160.0), 46.0),
                Sense::hover(),
            );
            let p = ui.painter_at(rect);
            p.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(12, 18, 30));
            let bar_w = rect.width() / 24.0;
            let mut curve = Vec::with_capacity(24);
            for (h, &(tc, pr)) in hourly_24.iter().enumerate() {
                let x = rect.left() + (h as f32 + 0.5) * bar_w;
                if pr > 0.04 {
                    let bh = ((pr / 3.5).clamp(0.08, 1.0)) * (rect.height() - 6.0);
                    p.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(x - bar_w * 0.38, rect.bottom() - bh),
                            Pos2::new(x + bar_w * 0.38, rect.bottom()),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(64, 188, 255, 130),
                    );
                }
                let ny = ((tc - t_min) / t_span).clamp(0.0, 1.0);
                let y = rect.bottom() - 5.0 - ny * (rect.height() - 10.0);
                curve.push(Pos2::new(x, y));
            }
            p.add(egui::Shape::line(curve, Stroke::new(1.8, Color32::from_rgb(255, 186, 86))));
            // Current local hour cursor line
            let cur_x = rect.left() + ((local_hr / day_h) as f32).clamp(0.0, 1.0) * rect.width();
            p.line_segment(
                [Pos2::new(cur_x, rect.top()), Pos2::new(cur_x, rect.bottom())],
                Stroke::new(1.2, Color32::from_rgb(120, 248, 204)),
            );

            ui.add_space(4.0);
            ui.label(
                RichText::new("7-Day Local Forecast:")
                    .strong()
                    .size(11.0)
                    .color(Color32::from_rgb(154, 188, 224)),
            );
            for d in &forecast {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("D+{:<1}", d.day_offset))
                            .monospace()
                            .size(10.5)
                            .color(Color32::from_rgb(150, 175, 205)),
                    );
                    ui.label(RichText::new(format!("{} {:<14}", d.icon, d.condition)).size(10.5));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{:+.0}/{:+.0}°C  {}%  {:.0}m/s",
                                d.high_temp_c, d.low_temp_c, d.precip_prob_pct, d.wind_max_ms
                            ))
                            .monospace()
                            .size(10.5),
                        );
                    });
                });
            }
        });
    }
}

fn draw_hydrology_biomes_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let full_w = ui.available_width().max(180.0);
    let has_climate = world.annual_climate.is_some();

    // Quick Milestone 5 Overlays & Display Toggles
    ui.label(RichText::new("Milestone 5 Overlays & Layers").strong());
    ui.horizontal_wrapped(|ui| {
        for (ov, short) in [
            (MapOverlay::Biomes, "Biomes"),
            (MapOverlay::RainfallBasins, "Basins"),
            (MapOverlay::RiversAndLakes, "Rivers & Lakes"),
            (MapOverlay::GlaciersAndSeaIce, "Glaciers / SIA"),
            (MapOverlay::BiomeAnomaly, "Anomaly Map"),
        ] {
            if ui.selectable_label(world.overlay == ov, short).clicked() {
                world.overlay = ov;
                world.mark_dirty();
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui
            .checkbox(&mut world.show_rivers_and_lakes, "Rivers & Lakes")
            .changed()
        {
            world.mark_dirty();
        }
        ui.checkbox(&mut world.show_hydro_labels, "River/Lake Labels");
        if ui
            .checkbox(&mut world.show_painted_biome_targets, "Painted Targets")
            .changed()
        {
            world.mark_dirty();
        }
    });

    // QoL: One-Click Full World Simulation Pipeline (Climate -> Hydrology -> SIA Glaciers -> Biomes)
    ui.add_space(5.0);
    if ui
        .add(
            egui::Button::new(
                RichText::new("🌍  Simulate Full World (Geology → Climate → Rivers/Ice → Biomes → Food)")
                    .strong()
                    .color(Color32::from_rgb(244, 252, 255)),
            )
            .min_size(Vec2::new(full_w, 28.0))
            .fill(Color32::from_rgb(28, 102, 92))
            .stroke(Stroke::new(1.2, Color32::from_rgb(92, 224, 198))),
        )
        .on_hover_text(
            "Runs the complete physical pipeline in exact order: Surface Geology → 5-Layer GCM → Geology-Coupled Hydrology & SIA Cryosphere → Biomes → Placer Refresh → Soils & Food!",
        )
        .clicked()
    {
        *action = WorkbenchAction::SimulateFullWorld;
    }

    // QoL: Global Planetary Realism Scorecard (strictly from Full-Year Climate!)
    if let Some(ref clim) = world.annual_climate {
        ui.add_space(6.0);
        egui::CollapsingHeader::new(
            RichText::new("📊 Planetary Realism Scorecard")
                .strong()
                .size(12.0)
                .color(Color32::from_rgb(168, 226, 248)),
        )
        .default_open(true)
        .show(ui, |ui| {
            let land_pct = world.terrain.land_area_fraction(&world.mesh) * 100.0;
            stat_row(
                ui,
                "Land / Ocean:",
                format!("{land_pct:.1}% / {:.1}%", (100.0 - land_pct).max(0.0)),
            );
            stat_row(
                ui,
                "Global Mean Air / SST:",
                format!("{:+.1}°C  /  {:+.1}°C", clim.global_mean_temp_c, clim.global_mean_sst_c),
            );
            stat_row(
                ui,
                "Global Mean Precip:",
                format!("{:.0} mm/yr", clim.global_mean_precip_mm_yr),
            );
            if let Some(ref bm) = world.biome_map {
                let mut desert_pct = 0.0_f32;
                let mut forest_pct = 0.0_f32;
                for &(bid, _, _, pct) in &bm.coverage_summary {
                    if bid == BiomeKind::HotDesert as u16 || bid == BiomeKind::ColdDesert as u16 {
                        desert_pct += pct;
                    } else if bid == BiomeKind::TropicalRainforest as u16
                        || bid == BiomeKind::TropicalMonsoon as u16
                        || bid == BiomeKind::TemperateBroadleaf as u16
                        || bid == BiomeKind::TemperateRainforest as u16
                        || bid == BiomeKind::BorealTaiga as u16
                    {
                        forest_pct += pct;
                    }
                }
                stat_row(
                    ui,
                    "Global Forest / Desert:",
                    format!("{forest_pct:.1}%  /  {desert_pct:.1}%"),
                );
            }
            if let Some(ref cr) = world.cryosphere {
                stat_row(
                    ui,
                    "Glaciated Land / Sea Ice:",
                    format!(
                        "{:.1}% ({:.1}M km³)  /  {:.1}%",
                        cr.glaciated_land_fraction * 100.0,
                        cr.total_land_ice_volume_km3 / 1e6,
                        cr.perennial_sea_ice_fraction * 100.0,
                    ),
                );
                stat_row(
                    ui,
                    "Glacial Sea-Level Δ:",
                    format!("{:+.1} m", cr.sea_level_drawdown_m),
                );
            }
            if let Some(ref hy) = world.hydrology {
                let top_lake = hy
                    .lakes
                    .first()
                    .map(|l| format!("{:.0}k km²", l.surface_area_km2 * 0.001))
                    .unwrap_or_else(|| "None".to_owned());
                stat_row(
                    ui,
                    "Peak River / Largest Lake:",
                    format!("{:.0} m³/s (O{})  /  {top_lake}", hy.max_discharge_m3s, hy.max_strahler),
                );
            }
        });
    }

    if !has_climate {
        ui.add_space(6.0);
        egui::Frame::NONE
            .fill(Color32::from_rgb(44, 34, 18))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0, Color32::from_rgb(206, 152, 68)))
            .show(ui, |ui| {
                let notice = if let Some(ref pc) = world.partial_climate {
                    let rem = pc.remaining_days_to_full_year(world.planet.year_length_earth_days);
                    format!(
                        "Active weather is a Partial Sim ({:.1}–{:.1}d; {:.1}d left to complete 1 year). Partial sims stay isolated from full-year Rivers, Glaciers & Biomes until a full year is completed.",
                        pc.sim_start_day, pc.sim_end_day, rem
                    )
                } else {
                    "Simulate a Full-Year Climate first to drive Rivers, Lakes, SIA Glaciers, and Biomes (or paint Target Biomes below and solve weather backwards!).".to_owned()
                };
                ui.label(
                    RichText::new(notice)
                        .size(11.5)
                        .color(Color32::from_rgb(248, 224, 170)),
                );
                ui.horizontal_wrapped(|ui| {
                    if world.partial_climate.as_ref().and_then(|p| p.checkpoint.as_ref()).is_some()
                        && ui.small_button("✦ Finish Year Simulation").clicked()
                    {
                        *action = WorkbenchAction::FinishYearClimate;
                    }
                    if ui.small_button("Go to Climate & Weather Tab").clicked() {
                        world.active_tab = InspectorTab::Climate;
                    }
                });
            });
    }

    // 1. Rivers, Lakes & Global Rainfall Basins
    ui.add_space(8.0);
    info_section(ui, "1. RIVERS, LAKES & RAINFALL BASINS", |ui| {
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.evap_scale, 0.2..=2.5)
                .text("Evaporation (PET) Scale"),
        );
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.river_threshold_m3s, 15.0..=1500.0)
                .logarithmic(true)
                .text("Stream Threshold (m³/s)"),
        );
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.valley_carve_depth_m, 10.0..=600.0)
                .text("Valley Carve Depth (m)"),
        );
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.lake_likelihood, 0.0..=1.0)
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                .text("Lake Likelihood"),
        )
        .on_hover_text("Controls how readily depressions form lakes vs. breaching into rivers (0% = none, 55% = Earth-like, 100% = lush).");
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.min_lake_depth_m, 0.0..=250.0)
                .text("Min Lake Depth (m)"),
        )
        .on_hover_text("Shallow hollows below this depth breach cleanly into rivers instead of ponding.");
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.min_lake_cells, 1..=12)
                .text("Min Lake Cells"),
        )
        .on_hover_text("Set to 2+ to eliminate single-hex lakes.");
        ui.add(
            egui::Slider::new(&mut world.hydrology_cfg.mountain_lake_suppression, 0.0..=1.0)
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                .text("Mountain Lake Breaching"),
        )
        .on_hover_text("Breaches steep high-relief mountain hollows into rivers while preserving broad tectonic/intermontane basins.");
        ui.checkbox(
            &mut world.hydrology_cfg.preserve_coastline,
            "Preserve Coastlines While Carving",
        );

        ui.add_space(4.0);
        draw_stale_stage_warning(ui, world, PipelineStage::Hydrology);
        ui.horizontal_wrapped(|ui| {
            let btn = egui::Button::new(
                RichText::new("✦ Simulate Hydrology, Lakes & Basins")
                    .strong()
                    .color(Color32::from_rgb(242, 250, 255)),
            )
            .fill(Color32::from_rgb(28, 94, 144));
            if ui.add(btn).clicked() {
                *action = WorkbenchAction::RunHydrology;
            }
            if ui
                .add_enabled(
                    world.hydrology.is_some(),
                    egui::Button::new("Carve River Valleys"),
                )
                .clicked()
            {
                *action = WorkbenchAction::RunCarveRivers;
            }
        });
        ui.add_space(4.0);
        if ui
            .add(
                egui::Button::new(
                    RichText::new("▶  Run Hydrology → Food (Hydrology → Cryo → Biomes → Food)")
                        .strong()
                        .color(Color32::from_rgb(240, 255, 248)),
                )
                .min_size(Vec2::new((full_w - 20.0).max(160.0), 26.0))
                .fill(Color32::from_rgb(26, 98, 86))
                .stroke(Stroke::new(1.0, Color32::from_rgb(86, 212, 188))),
            )
            .on_hover_text("Reuses existing Geology & Climate, then runs Hydrology → Cryosphere → Biomes → Placer Refresh → Food.")
            .clicked()
        {
            *action = WorkbenchAction::SimulatePipelineFromHydrology;
        }

        if let Some(ref hy) = world.hydrology {
            ui.add_space(4.0);
            stat_row(
                ui,
                "Watersheds (Ocean / Endorheic):",
                format!("{} / {}", hy.ocean_basin_count, hy.endorheic_basin_count),
            );
            stat_row(
                ui,
                "Lakes (Fresh / Saline / Playa):",
                format!(
                    "{} / {} / {}",
                    hy.freshwater_lake_count, hy.saline_lake_count, hy.playa_count
                ),
            );
            stat_row(
                ui,
                "Peak River / Max Strahler:",
                format!("{:.0} m³/s  •  Order {}", hy.max_discharge_m3s, hy.max_strahler),
            );
            if !hy.lakes.is_empty() {
                egui::CollapsingHeader::new(format!("Top Lakes ({} total)", hy.lakes.len()))
                    .default_open(false)
                    .show(ui, |ui| {
                        for lk in hy.lakes.iter().take(6) {
                            ui.label(
                                RichText::new(format!(
                                    "• #{} {} — {:.0} km², max {:.0} m deep, in {:.0} / out {:.0} m³/s",
                                    lk.id,
                                    lk.kind.label(),
                                    lk.surface_area_km2,
                                    lk.max_depth_m,
                                    lk.inflow_m3s,
                                    lk.outflow_m3s,
                                ))
                                .size(10.5)
                                .color(Color32::from_rgb(176, 214, 245)),
                            );
                        }
                    });
            }
        }
    });

    // 2. Full Cryosphere (SIA Continental Ice Sheets, Alpine Glaciers & Sea Ice)
    info_section(ui, "2. GLACIERS, ICE SHEETS & SEA ICE (SIA)", |ui| {
        ui.add(
            egui::Slider::new(&mut world.cryosphere_cfg.sia_years, 100.0..=15_000.0)
                .logarithmic(true)
                .text("SIA Integration (yrs)"),
        );
        ui.add(
            egui::Slider::new(&mut world.cryosphere_cfg.glen_creep_scale, 0.2..=4.0)
                .text("Glen n=3 Creep Scale"),
        );
        ui.add(
            egui::Slider::new(&mut world.cryosphere_cfg.max_ice_thickness_m, 500.0..=8000.0)
                .text("Max Ice Cap Thick (m)"),
        );

        ui.add_space(4.0);
        draw_stale_stage_warning(ui, world, PipelineStage::Cryosphere);
        let cryo_btn = egui::Button::new(
            RichText::new("❄ Simulate SIA Glaciers & Sea Ice")
                .strong()
                .color(Color32::from_rgb(242, 252, 255)),
        )
        .min_size(Vec2::new((full_w - 20.0).max(160.0), 26.0))
        .fill(Color32::from_rgb(38, 102, 138));
        if ui.add(cryo_btn).clicked() {
            *action = WorkbenchAction::RunCryosphere;
        }

        let drawdown_m = world
            .cryosphere
            .as_ref()
            .map(|c| c.sea_level_drawdown_m)
            .unwrap_or(0.0);
        if let Some(ref cr) = world.cryosphere {
            ui.add_space(4.0);
            stat_row(
                ui,
                "Land Ice Volume / Peak:",
                format!(
                    "{:.2e} km³  •  {:.0} m",
                    cr.total_land_ice_volume_km3, cr.max_ice_thickness_m
                ),
            );
            stat_row(
                ui,
                "Glaciated Land / Perennial Sea Ice:",
                format!(
                    "{:.1}%  /  {:.1}%",
                    cr.glaciated_land_fraction * 100.0,
                    cr.perennial_sea_ice_fraction * 100.0
                ),
            );
            stat_row(
                ui,
                "Eustatic Sea-Level Drawdown:",
                format!("{:+.1} m", cr.sea_level_drawdown_m),
            );
            if !cr.sea_ice_floats {
                ui.label(
                    RichText::new("Experimental liquid: frozen solid sinks (no floating sea-ice pack!).")
                        .size(10.5)
                        .color(Color32::from_rgb(245, 206, 128)),
                );
            }
        }
        if drawdown_m.abs() >= 0.5 {
            ui.add_space(3.0);
            if ui
                .button(format!("Apply Glacial Sea-Level Drawdown ({drawdown_m:+.1} m)"))
                .clicked()
            {
                match world.apply_glacial_sea_level_drawdown() {
                    Ok(msg) => *action = WorkbenchAction::SetStatus(msg, false),
                    Err(e) => *action = WorkbenchAction::SetStatus(e, true),
                }
            }
        }
    });

    // 3. Climate-Coupled Fluvial & Glacial Erosion Pass
    info_section(ui, "3. CLIMATE-COUPLED EROSION PASS", |ui| {
        ui.add(
            egui::Slider::new(&mut world.climate_erosion_cfg.fluvial_strength, 0.0..=2.0)
                .text("Fluvial Rain/River Cut"),
        );
        ui.add(
            egui::Slider::new(&mut world.climate_erosion_cfg.glacial_strength, 0.0..=2.0)
                .text("Glacial U-Valley / Fjord"),
        );
        ui.add(
            egui::Slider::new(&mut world.climate_erosion_cfg.thermal_strength, 0.0..=1.0)
                .text("Thermal Talus Smooth"),
        );
        ui.horizontal(|ui| {
            ui.label("Iterations:");
            ui.add(egui::DragValue::new(&mut world.climate_erosion_cfg.iterations).range(1..=12));
            ui.checkbox(
                &mut world.climate_erosion_cfg.preserve_coastline,
                "Preserve Coast",
            );
        });
        ui.add_space(4.0);
        if ui
            .add_enabled(
                has_climate,
                egui::Button::new(RichText::new("⛰ Run Climate-Coupled Erosion").strong())
                    .fill(Color32::from_rgb(84, 72, 46)),
            )
            .clicked()
        {
            *action = WorkbenchAction::RunClimateErosion;
        }
    });

    // 4. Planetary Biomes (~18 Physical + Custom User Biomes)
    info_section(ui, "4. BIOMES (~18 PHYSICAL + CUSTOM)", |ui| {
        draw_stale_stage_warning(ui, world, PipelineStage::Biomes);
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(has_climate, egui::Button::new("✦ Classify Biomes"))
                .clicked()
            {
                *action = WorkbenchAction::RunClassifyBiomes;
            }
            if ui.small_button("+ Add Custom Biome").clicked() {
                let next_id = world
                    .climate_cfg
                    .custom_biomes
                    .iter()
                    .map(|c| c.id)
                    .max()
                    .unwrap_or(99)
                    + 1;
                world.climate_cfg.custom_biomes.push(CustomBiomeDef {
                    id: next_id,
                    name: format!("Custom Biome {}", next_id - 99),
                    color_rgb: [192, 92, 224],
                    target_mean_temp_c: 22.0,
                    target_annual_precip_mm: 1600.0,
                });
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Palette:").size(11.0));
            for pal in [BiomePalette::Natural, BiomePalette::HighContrast] {
                if ui
                    .selectable_value(&mut world.biome_palette, pal, pal.label())
                    .changed()
                {
                    world.mark_dirty();
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Biome Smoothing:").size(11.0));
            if ui
                .add(
                    egui::Slider::new(&mut world.biome_smooth_passes, 0..=3)
                        .suffix(" passes"),
                )
                .on_hover_text(
                    "Elevation-aware majority filter that removes isolated 1-cell speckles while preserving mountains, glaciers, rivers & wetlands (0 = raw, 1 = balanced default).",
                )
                .changed()
                && world.annual_climate.is_some()
            {
                let _ = world.run_classify_biomes();
            }
        });

        if let Some(ref bm) = world.biome_map {
            ui.add_space(4.0);
            for (bid, name, _, pct) in bm.coverage_summary.iter().take(10) {
                let (rgb, _) = biome_color_and_name_with_palette(
                    *bid,
                    &world.climate_cfg.custom_biomes,
                    world.biome_palette,
                );
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                    ui.painter().rect_filled(
                        r,
                        CornerRadius::same(2),
                        Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
                    );
                    ui.label(RichText::new(name).size(11.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{pct:.1}%"))
                                .monospace()
                                .size(11.0)
                                .color(Color32::from_rgb(188, 212, 238)),
                        );
                    });
                });
            }
        }

        // Custom Biome Editor List
        let mut del_cb_idx = None;
        let mut pick_paint_code: Option<u16> = None;
        for (idx, cb) in world.climate_cfg.custom_biomes.iter_mut().enumerate() {
            ui.add_space(4.0);
            egui::Frame::NONE
                .fill(Color32::from_rgb(24, 31, 48))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::same(6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(56, 72, 102)))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.color_edit_button_srgb(&mut cb.color_rgb);
                        ui.add(
                            egui::TextEdit::singleline(&mut cb.name)
                                .desired_width((ui.available_width() - 88.0).max(80.0)),
                        );
                        if ui.small_button("Paint").clicked() {
                            pick_paint_code = Some(cb.id);
                        }
                        if ui.small_button("×").clicked() {
                            del_cb_idx = Some(idx);
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Temp (°C):");
                        ui.add(
                            egui::DragValue::new(&mut cb.target_mean_temp_c)
                                .speed(0.5)
                                .range(-60.0..=60.0),
                        );
                        ui.label("Precip (mm/yr):");
                        ui.add(
                            egui::DragValue::new(&mut cb.target_annual_precip_mm)
                                .speed(25.0)
                                .range(0.0..=8000.0),
                        );
                    });
                });
        }
        if let Some(i) = del_cb_idx {
            let removed_id = world.climate_cfg.custom_biomes[i].id;
            world.climate_cfg.custom_biomes.remove(i);
            for ov in &mut world.terrain.biome_override {
                if *ov == removed_id {
                    *ov = 0;
                }
            }
            if world.brush.target_biome_override == removed_id {
                world.brush.target_biome_override = 0;
            }
            world.mark_dirty();
        }
        if let Some(code) = pick_paint_code {
            world.brush.kind = BrushKind::PaintBiome;
            world.brush.target_biome_override = code;
            world.overlay = MapOverlay::Biomes;
            world.show_painted_biome_targets = true;
            world.mark_dirty();
        }
    });

    // 5. Backward Biome-Constrained Climate Solver (Inverse Climate Modeling)
    info_section(ui, "5. BACKWARD BIOME CLIMATE SOLVER", |ui| {
        let painted_cells = world
            .terrain
            .biome_override
            .iter()
            .filter(|&&c| c != 0)
            .count();

        ui.label(
            RichText::new(
                "Paint desired biome areas (Desert, Rainforest, Glacier, Custom…) onto the planet, then solve the 5-layer GCM backwards to sustain them.",
            )
            .size(11.0)
            .color(Color32::from_rgb(168, 196, 224)),
        );
        ui.add_space(4.0);

        // Mode Selector: Strict Physics / Guided Assimilation / Enforced Biomes
        let mode_idx = match world.climate_cfg.backward_mode {
            BackwardBiomeMode::StrictPhysics => 0,
            BackwardBiomeMode::GuidedAssimilation { .. } => 1,
            BackwardBiomeMode::EnforcedBiomes => 2,
        };
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(mode_idx == 0, "Strict Physics")
                .on_hover_text("Adjusts only global/offshore physical boundary levers and reports physical conflicts.")
                .clicked()
            {
                world.climate_cfg.backward_mode = BackwardBiomeMode::StrictPhysics;
            }
            if ui
                .selectable_label(mode_idx == 1, "Guided Assimilation")
                .on_hover_text("Blends real GCM physics with minimal smooth compensating thermal/updraft anomalies.")
                .clicked()
            {
                world.climate_cfg.backward_mode = BackwardBiomeMode::GuidedAssimilation {
                    enforcement: 0.72,
                };
            }
            if ui
                .selectable_label(mode_idx == 2, "Enforced Biomes")
                .on_hover_text("Guarantees painted biomes converge while mapping naturalness anomalies.")
                .clicked()
            {
                world.climate_cfg.backward_mode = BackwardBiomeMode::EnforcedBiomes;
            }
        });
        if let BackwardBiomeMode::GuidedAssimilation { ref mut enforcement } =
            world.climate_cfg.backward_mode
        {
            ui.add(
                egui::Slider::new(enforcement, 0.1..=1.0).text("Enforcement Strength"),
            );
        }

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui.button("🖌 Paint Target Biome Tool").clicked() {
                world.brush.kind = BrushKind::PaintBiome;
                if world.brush.target_biome_override == 0 {
                    world.brush.target_biome_override = 7; // Hot Desert default quick-start
                }
                world.overlay = MapOverlay::Biomes;
                world.show_painted_biome_targets = true;
                world.mark_dirty();
            }
            if ui
                .add_enabled(painted_cells > 0, egui::Button::new("Clear Painted Targets"))
                .clicked()
            {
                world.push_undo_snapshot();
                world.terrain.biome_override.fill(0);
                world.inverse_report = None;
                world.mark_dirty();
            }
        });

        ui.label(
            RichText::new(format!("Painted Target Biome Cells: {painted_cells}"))
                .size(11.0)
                .color(if painted_cells > 0 {
                    Color32::from_rgb(148, 232, 184)
                } else {
                    Color32::from_rgb(162, 180, 206)
                }),
        );

        ui.add_space(4.0);
        let solve_btn = egui::Button::new(
            RichText::new("✦ Solve Weather Backwards from Biomes")
                .strong()
                .color(Color32::from_rgb(245, 252, 255)),
        )
        .min_size(Vec2::new((full_w - 20.0).max(160.0), 28.0))
        .fill(Color32::from_rgb(92, 54, 134))
        .stroke(Stroke::new(1.2, Color32::from_rgb(176, 132, 245)));
        if ui.add_enabled(painted_cells > 0, solve_btn).clicked() {
            *action = WorkbenchAction::SolveBackwardBiomes;
        }

        // Report & Physical Conflict Diagnostics
        let mut view_anomaly_map = false;
        if let Some(ref rep) = world.inverse_report {
            ui.add_space(6.0);
            stat_row(
                ui,
                "Target Satisfaction:",
                format!(
                    "{:.0}% ({} patches)",
                    rep.satisfaction_fraction * 100.0,
                    rep.painted_patch_count
                ),
            );
            stat_row(
                ui,
                "Synthesized GCM Forcings:",
                format!(
                    "{} Thermal • {} Vertical",
                    rep.synthesized_temp_sources, rep.synthesized_vertical_zones
                ),
            );
            stat_row(
                ui,
                "Suggested Planetary Tuning:",
                format!(
                    "ΔT {:+.1}°C • GH {:.2}x • Moist {:.2}x",
                    rep.recommended_temp_offset_c,
                    rep.recommended_greenhouse_boost,
                    rep.recommended_moisture_scale,
                ),
            );
            if ui.small_button("🔥 View Naturalness / Anomaly Heat Map").clicked() {
                view_anomaly_map = true;
            }

            if !rep.conflicts.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "⚠ Physical Conflict Diagnostics ({}):",
                        rep.conflicts.len()
                    ))
                    .strong()
                    .size(11.5)
                    .color(Color32::from_rgb(255, 194, 102)),
                );
                for c in &rep.conflicts {
                    ui.label(
                        RichText::new(format!("• {}", c.message))
                            .size(10.5)
                            .color(Color32::from_rgb(242, 212, 168)),
                    );
                }
            }
        }
        if view_anomaly_map {
            world.overlay = MapOverlay::BiomeAnomaly;
            world.mark_dirty();
        }
    });
}

fn draw_climate_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let full_w = (ui.available_width() - 6.0).max(180.0);
    let card_inner_w = (full_w - 16.0).max(164.0);

    // 1. Coupled Atmosphere & Ocean Simulation Setup (L5–L10 Native & Orographic Downscale + Disk Streaming!)
    ui.label(RichText::new("Coupled Atmosphere & Ocean Climate Engine").strong());

    // Quick Planet Weather Mode selector (No Atmosphere / Dry Wind-Only / Full)
    ui.horizontal_wrapped(|ui| {
        ui.label("Planet Mode:");
        let prev_liq = world.planet.has_surface_liquid();
        let mut wm = world.planet.weather_mode;
        egui::ComboBox::from_id_salt("climate_tab_wmode_cb")
            .width((full_w - 92.0).clamp(120.0, 260.0))
            .selected_text(wm.label())
            .show_ui(ui, |ui| {
                for m in PlanetWeatherMode::ALL {
                    if ui.selectable_value(&mut wm, m, m.label()).changed() {
                        world.planet.set_weather_mode(m);
                        if prev_liq && !world.planet.has_surface_liquid() {
                            world.terrain.apply_dry_surface_mode();
                            world.resegment_and_mark_dirty();
                        } else if !prev_liq && world.planet.has_surface_liquid() {
                            world.terrain.classify_ocean_and_dry_depressions(
                                &world.mesh,
                                world.planet.sea_level_m as f32,
                                world.planet.min_dry_land_m as f32,
                            );
                            world.resegment_and_mark_dirty();
                        }
                    }
                }
            });
    });

    let world_lvl = world.mesh.level;
    world.climate_sim_cfg.sim_level = world.climate_sim_cfg.sim_level.clamp(4, world_lvl.max(4));

    ui.horizontal_wrapped(|ui| {
        ui.label("Target Level:");
        for lvl in 4u8..=10u8 {
            let enabled = lvl <= world_lvl.max(4);
            ui.add_enabled_ui(enabled, |ui| {
                ui.selectable_value(&mut world.climate_sim_cfg.sim_level, lvl, format!("L{lvl}"));
            });
        }
    });
    if world_lvl < 10 {
        ui.label(
            RichText::new(format!(
                "World mesh is L{world_lvl}. Switch mesh level in the top bar up to L10 to precalculate higher-resolution weather."
            ))
            .size(10.5)
            .color(Color32::from_rgb(142, 168, 198)),
        );
    }

    if world.climate_sim_cfg.sim_level >= 5 {
        let is_native = matches!(
            world.climate_sim_cfg.strategy,
            ClimateResolutionStrategy::FullNativeGcm
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Solver Mode:");
            if ui
                .selectable_label(!is_native, "Orographic Downscale (Fast)")
                .clicked()
                && is_native
            {
                world.climate_sim_cfg.strategy =
                    ClimateResolutionStrategy::OrographicDownscale { base_gcm_level: 4 };
            }
            if ui
                .selectable_label(is_native, "Full Native GCM")
                .clicked()
                && !is_native
            {
                world.climate_sim_cfg.strategy = ClimateResolutionStrategy::FullNativeGcm;
            }
        });
        if let ClimateResolutionStrategy::OrographicDownscale { ref mut base_gcm_level } =
            world.climate_sim_cfg.strategy
        {
            *base_gcm_level = (*base_gcm_level)
                .clamp(4, world.climate_sim_cfg.sim_level.saturating_sub(1).max(4));
            ui.horizontal(|ui| {
                ui.label("Base Global GCM:");
                for bl in 4u8..=7u8 {
                    if bl < world.climate_sim_cfg.sim_level {
                        ui.selectable_value(base_gcm_level, bl, format!("L{bl}"));
                    }
                }
            });
        }
    }

    // Compute Backend Selector (GPU Compute vs CPU Rayon) + Live Detected Hardware Badge
    ui.add_space(4.0);
    let gpu_name = gpu_device_summary();
    ui.horizontal_wrapped(|ui| {
        ui.label("Compute:");
        for bk in [ComputeBackend::Auto, ComputeBackend::Gpu, ComputeBackend::Cpu] {
            ui.selectable_value(&mut world.climate_sim_cfg.compute_backend, bk, bk.label());
        }
    });
    match (&gpu_name, world.climate_sim_cfg.compute_backend) {
        (Some(name), ComputeBackend::Auto | ComputeBackend::Gpu) => {
            ui.label(
                RichText::new(format!("⚡ GPU Compute Ready: {name}"))
                    .size(11.0)
                    .color(Color32::from_rgb(122, 232, 168)),
            );
            ui.checkbox(
                &mut world.climate_sim_cfg.low_vram_mode,
                "Low-VRAM Compute Mode (2-bin solar streaming)",
            )
            .on_hover_text(
                "Streams only the 2 active seasonal solar bins into VRAM (~12× less solar VRAM for L9 or 8 GB GPUs). Off by default so L4–L8 (and L9 on 16 GB+ GPUs) keep all 24 bins resident in VRAM.",
            );
        }
        (Some(name), ComputeBackend::Cpu) => {
            ui.label(
                RichText::new(format!("CPU Rayon forced (available GPU: {name})"))
                    .size(10.5)
                    .color(Color32::from_rgb(165, 178, 198)),
            );
        }
        (None, _) => {
            ui.label(
                RichText::new("No hardware compute GPU detected — using multi-core CPU Rayon.")
                    .size(10.5)
                    .color(Color32::from_rgb(225, 185, 112)),
            );
        }
    }

    // Time Step Interval (Seasonal 6/12/24/48/96/Days/3h/Custom + Partial-Year Sub-Daily Span)
    ui.add_space(4.0);
    let yr_d = world.planet.year_length_earth_days.max(1.0);
    egui::ComboBox::from_id_salt("climate_time_interval_cb")
        .width(full_w)
        .selected_text(format!("Interval: {}", world.climate_sim_cfg.interval.label()))
        .show_ui(ui, |ui| {
            for iv in WeatherTimeInterval::ALL {
                ui.selectable_value(&mut world.climate_sim_cfg.interval, iv, iv.label());
            }
        });

    if world.climate_sim_cfg.interval == WeatherTimeInterval::Seasonal {
        ui.horizontal_wrapped(|ui| {
            ui.label("Samples/Yr:");
            for n in [6usize, 12, 24, 48, 96] {
                ui.selectable_value(&mut world.climate_sim_cfg.keyframe_count, n, format!("{n}"));
            }
            if ui
                .small_button(format!("Days ({:.0})", yr_d.round()))
                .on_hover_text("1 sample per day across the full planetary year")
                .clicked()
            {
                world.climate_sim_cfg.interval = WeatherTimeInterval::FullYearDays;
            }
            if ui
                .small_button("Every 3h")
                .on_hover_text("Sample every 3 hours across the full planetary year (pair with Disk Streaming for L7+!)")
                .clicked()
            {
                world.climate_sim_cfg.interval = WeatherTimeInterval::FullYear3Hours;
            }
            if ui
                .small_button("Every 15m")
                .on_hover_text("Sample every 15 minutes across the full planetary year (~35,064 frames on Earth — enable Disk Streaming .tnwxs!)")
                .clicked()
            {
                world.climate_sim_cfg.interval = WeatherTimeInterval::FullYear15Minutes;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Custom Samples/Yr:");
            ui.add(
                egui::DragValue::new(&mut world.climate_sim_cfg.keyframe_count)
                    .speed(4.0)
                    .range(4..=10_000_000),
            );
        });
    } else if matches!(
        world.climate_sim_cfg.interval,
        WeatherTimeInterval::FullYearDays
            | WeatherTimeInterval::FullYear3Hours
            | WeatherTimeInterval::FullYear15Minutes
    ) {
        let planned = world
            .climate_sim_cfg
            .planned_frame_count_for_year(yr_d);
        ui.label(
            RichText::new(format!(
                "Full planetary year ({yr_d:.1} Earth days) → {planned} samples"
            ))
            .size(11.0)
            .color(Color32::from_rgb(154, 210, 245)),
        );
    } else {
        let min_step_d = world
            .climate_sim_cfg
            .interval
            .step_days()
            .unwrap_or(15.0 / 1440.0);
        let drag_spd = if min_step_d < 0.1 { 0.05 } else { 0.5 };
        ui.horizontal_wrapped(|ui| {
            ui.label("Start Day:");
            ui.add(
                egui::DragValue::new(&mut world.climate_sim_cfg.start_day)
                    .speed(drag_spd)
                    .range(0.0..=100_000.0),
            );
            ui.label("Stop Day:");
            ui.add(
                egui::DragValue::new(&mut world.climate_sim_cfg.end_day)
                    .speed(drag_spd)
                    .range((15.0 / 1440.0)..=100_000.0),
            );
        });
        if world.climate_sim_cfg.end_day <= world.climate_sim_cfg.start_day + min_step_d * 0.9 {
            world.climate_sim_cfg.end_day = world.climate_sim_cfg.start_day + min_step_d;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Span:");
            for (lbl, span) in [
                ("+6h", 0.25),
                ("+1d", 1.0),
                ("+7d", 7.0),
                ("+30d", 30.0),
                ("Full Yr", yr_d),
            ] {
                if ui.small_button(lbl).clicked() {
                    world.climate_sim_cfg.end_day = world.climate_sim_cfg.start_day + span;
                }
            }
        });
    }

    // Direct-to-Disk Indexed Chunked Streaming (.tnwxs) so huge high-sample / L8–L10 runs fit effortlessly in RAM!
    ui.add_space(4.0);
    let mut stream_on = world.climate_sim_cfg.stream_to_disk_path.is_some();
    if ui
        .checkbox(
            &mut stream_on,
            "💾 Stream Directly to Disk (.tnwxs — Low RAM)",
        )
        .on_hover_text(
            "Writes every simulated weather frame directly to an indexed compressed .tnwxs file on disk and streams chunks on demand via a bounded LRU cache. Saving the project stores only a lightweight link!",
        )
        .changed()
    {
        if stream_on {
            let safe_name = world
                .planet
                .name
                .chars()
                .map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect::<String>();
            let def_name = if safe_name.is_empty() {
                "weather_stream.tnwxs".to_owned()
            } else {
                format!("{safe_name}_weather.tnwxs")
            };
            world.climate_sim_cfg.stream_to_disk_path = Some(def_name);
        } else {
            world.climate_sim_cfg.stream_to_disk_path = None;
        }
    }
    if let Some(ref mut spath) = world.climate_sim_cfg.stream_to_disk_path {
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(spath)
                    .desired_width((full_w - 86.0).max(110.0)),
            );
            if ui.small_button("Browse...").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("weather_stream.tnwxs")
                    .add_filter("Terranova Streamed Weather", &["tnwxs"])
                    .save_file()
                {
                    *spath = p.to_string_lossy().into_owned();
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("RAM LRU Cache (frames):");
            ui.add(
                egui::DragValue::new(&mut world.climate_sim_cfg.stream_cache_frames)
                    .range(4..=128),
            );
        });
    }

    let (est_ram_mb, est_disk_mb, est_frames, est_eta) =
        estimate_climate_resources(&world.climate_sim_cfg, world_lvl, yr_d);
    let ram_col = if est_ram_mb > 2500.0 {
        Color32::from_rgb(255, 178, 96)
    } else {
        Color32::from_rgb(144, 212, 184)
    };
    let res_line = if world.climate_sim_cfg.stream_to_disk_path.is_some() {
        format!(
            "Est: {est_frames} frames • Peak RAM ~{est_ram_mb:.0} MB • Disk ~{est_disk_mb:.0} MB • ~{est_eta}"
        )
    } else {
        format!(
            "Est: {est_frames} frames • In-RAM ~{est_ram_mb:.0} MB • ~{est_eta} (31 B/cell)"
        )
    };
    ui.label(RichText::new(res_line).size(11.0).color(ram_col));
    if world.climate_sim_cfg.stream_to_disk_path.is_none() && est_ram_mb > 1500.0 {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("⚠ Large RAM footprint:")
                    .size(10.5)
                    .color(Color32::from_rgb(255, 188, 102)),
            );
            if ui.small_button("Enable Disk Streaming (.tnwxs)").clicked() {
                world.climate_sim_cfg.stream_to_disk_path =
                    Some("weather_stream.tnwxs".to_owned());
            }
        });
    }
    ui.add(
        egui::Slider::new(&mut world.climate_sim_cfg.global_temp_offset_c, -35.0..=35.0)
            .text("Planet Temp Offset (°C)"),
    );
    ui.add(
        egui::Slider::new(&mut world.climate_sim_cfg.greenhouse_boost, 0.2..=2.5)
            .text("Greenhouse Mult"),
    );
    ui.add(
        egui::Slider::new(&mut world.climate_sim_cfg.ocean_heat_transport, 0.0..=2.0)
            .text("Ocean Current Heat"),
    );
    ui.add(
        egui::Slider::new(&mut world.climate_sim_cfg.moisture_scale, 0.1..=2.5)
            .text("Moisture / Evap"),
    );
    ui.add(
        egui::Slider::new(&mut world.climate_sim_cfg.orographic_strength, 0.0..=2.5)
            .text("Orographic Rain Shadow"),
    );
    ui.add(
        egui::Slider::new(&mut world.climate_sim_cfg.synoptic_activity, 0.0..=2.0)
            .text("Storm / Eddy Activity"),
    )
    .on_hover_text(
        "0.0 = Calm climate-mean bands • 1.0 = Earth-like deep cyclones, WISHE warm-ocean storms & fronts • 2.0 = Intense superstorm tracks",
    );
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Storm Preset:").size(10.5).color(Color32::from_rgb(154, 180, 212)));
        for (lbl, val) in [
            ("Calm", 0.20_f32),
            ("Earth", 1.00_f32),
            ("Stormy", 1.50_f32),
            ("Superstorms", 2.00_f32),
        ] {
            if ui
                .selectable_label((world.climate_sim_cfg.synoptic_activity - val).abs() < 0.06, lbl)
                .clicked()
            {
                world.climate_sim_cfg.synoptic_activity = val;
            }
        }
    });
    // Configurable Settling / Spin-Up Buffer (honored on BOTH Full-Year & Partial-Span cold starts + optional Continue settle!)
    let mut use_custom_settle = world.climate_sim_cfg.spinup_days_override.is_some();
    ui.horizontal_wrapped(|ui| {
        ui.label("Settling Buffer:");
        if !use_custom_settle {
            ui.add(
                egui::DragValue::new(&mut world.climate_sim_cfg.spinup_years)
                    .range(0..=6)
                    .suffix(" yr"),
            );
        } else if let Some(ref mut d) = world.climate_sim_cfg.spinup_days_override {
            ui.add(
                egui::DragValue::new(d)
                    .speed(5.0)
                    .range(0.0..=10_000.0)
                    .suffix(" d"),
            );
        }
        if ui
            .checkbox(&mut use_custom_settle, "Custom Days")
            .on_hover_text(
                "Pre-simulation settling buffer run before Frame 0 so atmosphere, ocean mixed layer, and polar ice stabilize before recording.",
            )
            .changed()
        {
            world.climate_sim_cfg.spinup_days_override = if use_custom_settle {
                Some((world.climate_sim_cfg.spinup_years as f64 * yr_d).round())
            } else {
                None
            };
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Continue Settle:");
        ui.add(
            egui::DragValue::new(&mut world.climate_sim_cfg.continue_settle_days)
                .speed(1.0)
                .range(0.0..=365.0)
                .suffix(" d"),
        )
        .on_hover_text(
            "Optional pre-record settling buffer when resuming from a checkpoint (useful after changing greenhouse/moisture or adding forced zones).",
        );
        ui.label("Multi-Yr Offset:");
        ui.add(
            egui::DragValue::new(&mut world.climate_sim_cfg.multi_year_offset)
                .speed(0.25)
                .range(0.0..=100.0),
        );
    });

    ui.add_space(4.0);
    if ui
        .add(
            egui::Button::new(
                RichText::new("✦  Simulate Fresh Weather (Air + Sea Currents)")
                    .strong()
                    .color(Color32::from_rgb(245, 252, 255)),
            )
            .min_size(Vec2::new(full_w, 30.0))
            .fill(Color32::from_rgb(30, 96, 134))
            .stroke(Stroke::new(1.2, Color32::from_rgb(92, 198, 245))),
        )
        .clicked()
    {
        *action = WorkbenchAction::SimulateClimate(false);
    }
    ui.add_space(4.0);
    draw_stale_stage_warning(ui, world, PipelineStage::Climate);
    if ui
        .add(
            egui::Button::new(
                RichText::new("▶  Run Climate → Food (Reuses Geology)")
                    .strong()
                    .color(Color32::from_rgb(242, 252, 248)),
            )
            .min_size(Vec2::new(full_w, 27.0))
            .fill(Color32::from_rgb(28, 102, 92))
            .stroke(Stroke::new(1.1, Color32::from_rgb(92, 224, 198))),
        )
        .on_hover_text("Keeps your existing Surface Geology, then runs Climate → Hydrology → Cryosphere → Biomes → Placer Refresh → Food.")
        .clicked()
    {
        *action = WorkbenchAction::SimulatePipelineFromClimate;
    }
    ui.add_space(3.0);
    if ui
        .add(
            egui::Button::new(
                RichText::new("🌍  Simulate Full World (Geology → Food)")
                    .strong()
                    .color(Color32::from_rgb(232, 245, 255)),
            )
            .min_size(Vec2::new(full_w, 24.0))
            .fill(Color32::from_rgb(36, 76, 114)),
        )
        .clicked()
    {
        *action = WorkbenchAction::SimulateFullWorld;
    }

    if let Some(cp_day) = world
        .climate
        .as_ref()
        .and_then(|c| c.checkpoint.as_ref().map(|cp| cp.sim_time_days))
    {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let cont_btn = egui::Button::new(
                RichText::new(format!("▶ Continue from Day {cp_day:.1}"))
                    .strong()
                    .color(Color32::from_rgb(240, 255, 244)),
            )
            .fill(Color32::from_rgb(34, 106, 74))
            .stroke(Stroke::new(1.1, Color32::from_rgb(98, 214, 158)));
            if ui.add(cont_btn).clicked() {
                *action = WorkbenchAction::SimulateClimate(true);
            }
            ui.checkbox(
                &mut world.climate_sim_cfg.append_when_continuing,
                "Append to Timeline",
            );
        });
    }

    // One-click "Finish Year Simulation" whenever an in-progress Partial Sim exists!
    if let Some(ref pc) = world.partial_climate {
        if pc.checkpoint.is_some() {
            let rem_d = pc.remaining_days_to_full_year(yr_d);
            let done_pct = ((1.0 - rem_d / yr_d).clamp(0.0, 1.0)) * 100.0;
            ui.add_space(4.0);
            let fin_btn = egui::Button::new(
                RichText::new(format!(
                    "✦  Finish Year Simulation (+{rem_d:.1}d left • {done_pct:.0}% done)"
                ))
                .strong()
                .color(Color32::from_rgb(255, 250, 232)),
            )
            .min_size(Vec2::new(full_w, 26.0))
            .fill(Color32::from_rgb(112, 82, 26))
            .stroke(Stroke::new(1.1, Color32::from_rgb(245, 198, 92)));
            if ui
                .add(fin_btn)
                .on_hover_text(
                    "Continues from the partial simulation's end checkpoint to fill the exact remaining days of the year, then automatically promotes the completed year into Full-Year Climate (unlocking Biomes, Rivers & Glaciers)!",
                )
                .clicked()
            {
                *action = WorkbenchAction::FinishYearClimate;
            }
        }
    }

    // Standalone Weather Archive Save / Load (.tnwx) — resumes prognostic checkpoint + frames!
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(world.climate.is_some(), egui::Button::new("💾 Save Weather (.tnwx)"))
            .clicked()
        {
            if let Some(ref clim) = world.climate {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("weather_state.tnwx")
                    .add_filter("Terranova Weather Archive", &["tnwx"])
                    .save_file()
                {
                    let clim_c = clim.clone();
                    *action = WorkbenchAction::RunIoJob(
                        "Saving Weather Archive (.tnwx)...".to_owned(),
                        Box::new(move || {
                            clim_c.save_tnwx_file(&path)?;
                            Ok(IoJobResult::Message {
                                msg: format!(
                                    "Saved weather checkpoint & frames to '{}'",
                                    path.display()
                                ),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
        if ui.button("📂 Load Weather (.tnwx / .tnwxs)").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Terranova Weather Archive / Stream", &["tnwx", "tnwxs"])
                .pick_file()
            {
                let mesh_c = world.mesh.clone();
                let terrain_c = world.terrain.clone();
                let planet_c = world.planet.clone();
                *action = WorkbenchAction::RunIoJob(
                    "Loading Weather Archive...".to_owned(),
                    Box::new(move || {
                        let loaded = AnnualClimate::load_weather_file_auto(
                            &path, &mesh_c, &terrain_c, &planet_c,
                        )?;
                        let lut = loaded
                            .sim_mesh
                            .build_equirect_lut(PREVIEW_TEX_W, PREVIEW_TEX_H);
                        let n_kf = loaded.frame_count();
                        let s0 = loaded.sim_start_day;
                        let s1 = loaded.sim_end_day;
                        let stream_tag = if loaded.is_disk_streamed() {
                            " [Disk-Streamed LRU]"
                        } else {
                            ""
                        };
                        Ok(IoJobResult::LoadedWeather {
                            climate: loaded,
                            lut,
                            status: format!(
                                "Loaded weather{stream_tag} ({n_kf} frames, Days {s0:.1}–{s1:.1})"
                            ),
                        })
                    }),
                );
            }
        }
    });

    // 2. Live Climate Diagnostics + Full-Year / Partial View Switcher + Annual Playback
    if world.annual_climate.is_some() || world.partial_climate.is_some() {
        let has_full = world.annual_climate.is_some();
        let has_part = world.partial_climate.is_some();
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Timeline View:").size(11.0).strong());
            let mut desired = world.active_weather_view;
            if ui
                .add_enabled(
                    has_full,
                    egui::Button::selectable(
                        world.active_weather_view == ActiveWeatherView::FullYear,
                        "🌍 Full Year",
                    ),
                )
                .clicked()
            {
                desired = ActiveWeatherView::FullYear;
            }
            let part_lbl = if let Some(ref pc) = world.partial_climate {
                format!("⏱ Partial ({:.1}–{:.1}d)", pc.sim_start_day, pc.sim_end_day)
            } else {
                "⏱ Partial Sim".to_owned()
            };
            if ui
                .add_enabled(
                    has_part,
                    egui::Button::selectable(
                        world.active_weather_view == ActiveWeatherView::PartialWindow,
                        part_lbl,
                    ),
                )
                .clicked()
            {
                desired = ActiveWeatherView::PartialWindow;
            }
            if desired != world.active_weather_view {
                world.switch_weather_view(desired);
            }
        });
        if world.active_weather_view == ActiveWeatherView::PartialWindow {
            ui.label(
                RichText::new(
                    "ℹ Viewing isolated Partial Window (does not overwrite Full-Year Climate, Biomes, Rivers, or Glaciers until 1 full year is completed).",
                )
                .size(10.5)
                .color(Color32::from_rgb(245, 208, 128)),
            );
        }
    }

    if let Some(clim) = world.climate.clone() {
        ui.add_space(4.0);
        egui::Frame::NONE
            .fill(Color32::from_rgb(19, 28, 44))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0, Color32::from_rgb(48, 72, 106)))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "Mean Air {:+.1}°C  |  Mean SST {:+.1}°C  |  Precip {:.0} mm/yr",
                        clim.global_mean_temp_c,
                        clim.global_mean_sst_c,
                        clim.global_mean_precip_mm_yr
                    ))
                    .strong()
                    .size(11.5)
                    .color(Color32::from_rgb(148, 224, 245)),
                );
                ui.label(
                    RichText::new(format!(
                        "Overturning: {} cells/hem  •  Peak Wind {:.1} m/s  •  Peak Ocean {:.2} m/s (L{})",
                        clim.hadley_cells_per_hemisphere,
                        clim.max_wind_ms,
                        clim.max_ocean_ms,
                        clim.mesh_level
                    ))
                    .size(11.0)
                    .color(Color32::from_rgb(168, 196, 224)),
                );
                if clim.sublimation_warning {
                    ui.label(
                        RichText::new(
                            "⚠ Surface pressure is below liquid triple point (sublimation-only regime; no rainfall).",
                        )
                        .size(11.0)
                        .color(Color32::from_rgb(255, 194, 96)),
                    );
                }

                if clim.is_disk_streamed() {
                    let sp = clim
                        .stream_file_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .unwrap_or("stream.tnwxs");
                    ui.label(
                        RichText::new(format!(
                            "💾 Disk-Streamed Archive: {} ({} indexed frames — linked in project)",
                            sp,
                            clim.frame_count()
                        ))
                        .size(10.5)
                        .color(Color32::from_rgb(126, 224, 184)),
                    );
                }

                ui.add_space(4.0);
                let mut time_changed = false;
                let n_frames = clim.frame_count();
                let (i0, i1, frac_t) = clim.keyframe_blend(world.preview_year_frac);
                let cur_sim_day = if n_frames > 0 {
                    let d0 = clim.frame_timestamp(i0).1;
                    let d1 = clim.frame_timestamp(i1).1;
                    d0 + (d1 - d0) * frac_t as f64
                } else {
                    world.preview_year_frac * world.planet.year_length_earth_days
                };
                let day_len_earth = (world.planet.day_length_hours / 24.0).max(0.01);
                let cur_clock_h = (cur_sim_day / day_len_earth).rem_euclid(1.0)
                    * world.planet.day_length_hours;

                ui.horizontal_wrapped(|ui| {
                    let play_lbl = if world.weather_playing {
                        "⏸ Pause Weather"
                    } else {
                        "▶ Play Weather"
                    };
                    if ui.button(play_lbl).clicked() {
                        world.weather_playing = !world.weather_playing;
                        if world.weather_playing && !world.overlay.is_weather_overlay() {
                            world.overlay = MapOverlay::WeatherComposite;
                            world.mark_dirty();
                        }
                    }
                    if n_frames > 1 {
                        if ui.small_button("◀ Step").clicked() {
                            world.weather_playing = false;
                            let prev_idx = if frac_t > 0.02 {
                                i0
                            } else if clim.is_periodic_full_year {
                                (i0 + n_frames - 1) % n_frames
                            } else {
                                i0.saturating_sub(1)
                            };
                            world.preview_year_frac = clim.frame_phase_01(prev_idx);
                            time_changed = true;
                        }
                        if ui.small_button("Step ▶").clicked() {
                            world.weather_playing = false;
                            let next_idx = if clim.is_periodic_full_year {
                                (i0 + 1) % n_frames
                            } else {
                                (i0 + 1).min(n_frames - 1)
                            };
                            world.preview_year_frac = clim.frame_phase_01(next_idx);
                            time_changed = true;
                        }
                    }
                });

                let time_readout = if clim.is_periodic_full_year {
                    format!(
                        "{} (Day {:.1}/{:.0}, {} fr)  •  {}",
                        season_label(world.preview_year_frac),
                        world.preview_year_frac * world.planet.year_length_earth_days,
                        world.planet.year_length_earth_days,
                        n_frames,
                        if world.weather_playing || world.orbit_playing { "Running" } else { "Paused (Flow Live)" }
                    )
                } else {
                    let clk_total_min = (cur_clock_h * 60.0).round() as u32;
                    let clk_hh = clk_total_min / 60;
                    let clk_mm = clk_total_min % 60;
                    format!(
                        "Day {:.2} ({clk_hh:02}:{clk_mm:02})  [Window {:.2}–{:.2}d, {} fr]  •  {}",
                        cur_sim_day,
                        clim.sim_start_day,
                        clim.sim_end_day,
                        n_frames,
                        if world.weather_playing || world.orbit_playing { "Running" } else { "Paused (Flow Live)" }
                    )
                };
                ui.label(
                    RichText::new(time_readout)
                        .size(11.0)
                        .color(Color32::from_rgb(248, 214, 134)),
                );

                let slider_lbl = if clim.is_periodic_full_year {
                    "Year Phase"
                } else {
                    "Timeline Phase"
                };
                time_changed |= ui
                    .add(egui::Slider::new(&mut world.preview_year_frac, 0.0..=1.0).text(slider_lbl))
                    .changed();
                ui.add(
                    egui::Slider::new(&mut world.weather_speed_yr_per_min, 0.5..=20.0)
                        .text("Play Speed"),
                );
                if clim.is_periodic_full_year {
                    ui.horizontal_wrapped(|ui| {
                        for (lbl, yf) in [
                            ("Eq 0%", 0.0),
                            ("N.Sol 25%", 0.25),
                            ("Eq 50%", 0.50),
                            ("S.Sol 75%", 0.75),
                        ] {
                            if ui.small_button(lbl).clicked() {
                                world.preview_year_frac = yf;
                                time_changed = true;
                            }
                        }
                    });
                }
                if time_changed {
                    if !clim.is_periodic_full_year && n_frames > 0 {
                        let (j0, j1, jt) = clim.keyframe_blend(world.preview_year_frac);
                        let d0 = clim.frame_timestamp(j0).1;
                        let d1 = clim.frame_timestamp(j1).1;
                        let cur_d = d0 + (d1 - d0) * jt as f64;
                        world.preview_day_frac = (cur_d / day_len_earth).rem_euclid(1.0);
                    }
                    world.mark_dirty();
                }
            });

        ui.add_space(6.0);
        ui.label(RichText::new("Weather Map Overlays, Cryosphere & Streamlines").strong());
        ui.horizontal_wrapped(|ui| {
            for (ov, short) in [
                (MapOverlay::WeatherComposite, "Composite"),
                (MapOverlay::CloudCover, "Clouds"),
                (MapOverlay::SnowAndSeaIce, "Snow & Ice"),
                (MapOverlay::AirTemperature, "Air Temp"),
                (MapOverlay::SeaTemperatureAndCurrents, "Sea & Currents"),
                (MapOverlay::Precipitation, "Precip"),
                (MapOverlay::SurfacePressureAndWinds, "Pressure/Wind"),
                (MapOverlay::UpperJetStreams, "Upper Jets"),
                (MapOverlay::VerticalAirMotion, "Up/Down Air"),
            ] {
                if ui.selectable_label(world.overlay == ov, short).clicked() {
                    world.overlay = ov;
                    world.mark_dirty();
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(&mut world.show_snow_and_ice, "Snow & Sea Ice")
                .changed()
            {
                world.mark_dirty();
            }
            if ui
                .checkbox(&mut world.show_animated_clouds, "Live Clouds/Rain")
                .changed()
            {
                world.mark_dirty();
            }
            ui.checkbox(&mut world.show_wind_streamlines, "Wind Flow");
            ui.checkbox(&mut world.show_ocean_currents, "Sea Currents");
            ui.checkbox(&mut world.show_upper_jets, "Upper Jets");
            ui.checkbox(&mut world.show_forcing_markers, "Forcing Pins");
        });
    } else {
        ui.add_space(4.0);
        ui.label(
            RichText::new("Click 'Simulate Fresh Weather' to run the 5-layer primitive-equation atmosphere, shallow-water ocean gyres, prognostic sea ice & snowpack, clouds, and rainfall.")
                .size(11.5)
                .color(Color32::from_rgb(154, 182, 212)),
        );
    }

    // 3. Forced Vertical Air Zones (Updrafts & Downdrafts + Optional Swirl)
    ui.add_space(8.0);
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Forced Vertical Air Zones").strong());
        if ui.small_button("+ Updraft").clicked() {
            let idx = world.climate_cfg.vertical_zones.len() + 1;
            let r_def = (world.planet.diameter_km * 0.11).clamp(180.0, 3200.0);
            world.climate_cfg.vertical_zones.push(ForcedVerticalAirZone {
                name: format!("Updraft {idx}"),
                enabled: true,
                direction: VerticalForcingDir::Updraft,
                center_unit: terranova_core::unit_from_lat_lon(
                    18.0_f64.to_radians(),
                    0.0,
                ),
                radius_km: r_def,
                strength: 1.6,
                swirl_override_rad_s: None,
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("+ Downdraft").clicked() {
            let idx = world.climate_cfg.vertical_zones.len() + 1;
            let r_def = (world.planet.diameter_km * 0.11).clamp(180.0, 3200.0);
            world.climate_cfg.vertical_zones.push(ForcedVerticalAirZone {
                name: format!("Downdraft {idx}"),
                enabled: true,
                direction: VerticalForcingDir::Downdraft,
                center_unit: terranova_core::unit_from_lat_lon(
                    28.0_f64.to_radians(),
                    20.0_f64.to_radians(),
                ),
                radius_km: r_def,
                strength: 1.6,
                swirl_override_rad_s: None,
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("Place on Map").clicked() {
            world.brush.kind = BrushKind::PlaceVerticalZone;
            world.show_forcing_markers = true;
        }
    });

    let max_zone_r = (world.planet.diameter_km * 0.45).max(500.0);
    let mut del_vz = None;
    for (zi, zone) in world.climate_cfg.vertical_zones.iter_mut().enumerate() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(20, 27, 42))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, Color32::from_rgb(44, 62, 88)))
            .show(ui, |ui| {
                ui.set_max_width(card_inner_w);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut zone.enabled, "");
                    ui.add(
                        egui::TextEdit::singleline(&mut zone.name)
                            .desired_width((card_inner_w - 64.0).max(80.0)),
                    );
                    if ui.small_button("×").clicked() {
                        del_vz = Some(zi);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut zone.direction, VerticalForcingDir::Updraft, "↑ Updraft (L1→L2)");
                    ui.selectable_value(&mut zone.direction, VerticalForcingDir::Downdraft, "↓ Downdraft (L2→L1)");
                });
                ui.add(
                    egui::Slider::new(&mut zone.radius_km, 80.0..=max_zone_r)
                        .logarithmic(true)
                        .text("Radius (km)"),
                );
                ui.add(egui::Slider::new(&mut zone.strength, 0.1..=4.0).text("Strength"));

                let (lat, lon) = lat_lon_from_unit(zone.center_unit);
                let mut lat_d = lat.to_degrees() as f32;
                let mut lon_d = lon.to_degrees() as f32;
                ui.horizontal(|ui| {
                    ui.label("Lat:");
                    let c1 = ui.add(egui::DragValue::new(&mut lat_d).range(-89.0..=89.0).speed(0.5)).changed();
                    ui.label("Lon:");
                    let c2 = ui.add(egui::DragValue::new(&mut lon_d).range(-180.0..=180.0).speed(0.5)).changed();
                    if c1 || c2 {
                        zone.center_unit = terranova_core::unit_from_lat_lon(
                            (lat_d as f64).to_radians(),
                            (lon_d as f64).to_radians(),
                        );
                    }
                });

                let mut custom_swirl = zone.swirl_override_rad_s.is_some();
                if ui
                    .checkbox(
                        &mut custom_swirl,
                        "Custom Swirl / Vortex (unchecked = natural Coriolis)",
                    )
                    .changed()
                {
                    zone.swirl_override_rad_s = if custom_swirl { Some(1.5e-4) } else { None };
                }
                if let Some(ref mut omega) = zone.swirl_override_rad_s {
                    let mut swirl_scaled = *omega * 1e4;
                    if ui
                        .add(
                            egui::Slider::new(&mut swirl_scaled, -6.0..=6.0)
                                .text("Swirl (-CW / +CCW)"),
                        )
                        .changed()
                    {
                        *omega = swirl_scaled * 1e-4;
                    }
                }
            });
        ui.add_space(4.0);
    }
    if let Some(i) = del_vz {
        world.climate_cfg.vertical_zones.remove(i);
    }

    // 3b. Forced Jet Streams & Swirl Vortices ("Abandon Reality" Air & Ocean Streams!)
    ui.add_space(8.0);
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Forced Jet Streams & Swirls").strong());
        if ui.small_button("✎ Draw Jet").clicked() {
            world.brush.kind = BrushKind::PlaceJetStream;
            world.show_forcing_markers = true;
        }
        if ui.small_button("🌀 Place Swirl").clicked() {
            world.brush.kind = BrushKind::PlaceSwirlVortex;
            world.show_forcing_markers = true;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Presets:").size(11.0).color(Color32::from_rgb(154, 182, 212)));
        if ui.small_button("+ Super-Jet").clicked() {
            let idx = world.climate_cfg.jet_streams.len() + 1;
            let pts: Vec<DVec3> = (0..12)
                .map(|k| {
                    let lon = -180.0 + (k as f64 / 12.0) * 360.0;
                    let lat = 12.0 * (k as f64 * 0.52).sin();
                    terranova_core::unit_from_lat_lon(lat.to_radians(), lon.to_radians())
                })
                .collect();
            world.climate_cfg.jet_streams.push(ForcedJetStream {
                name: format!("Equatorial Super-Jet {idx}"),
                enabled: true,
                waypoints: pts,
                closed_loop: true,
                width_km: (world.planet.diameter_km * 0.08).clamp(350.0, 2200.0),
                speed_ms: 62.0,
                layer: WindForcingLayer::UpperJet,
                mode: WindForcingMode::HardOverride,
                ocean_coupling: OceanForcingCoupling::Coupled,
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("+ Eternal Hypercane").clicked() {
            let idx = world.climate_cfg.swirl_vortices.len() + 1;
            world.climate_cfg.swirl_vortices.push(ForcedSwirlVortex {
                name: format!("Eternal Hypercane {idx}"),
                enabled: true,
                center_unit: terranova_core::unit_from_lat_lon(20.0_f64.to_radians(), -55.0_f64.to_radians()),
                radius_km: (world.planet.diameter_km * 0.11).clamp(300.0, 2600.0),
                eyewall_ratio: 0.30,
                peak_speed_ms: 48.0,
                spiral_angle_deg: 24.0,
                vertical_core: 1.8,
                layer: WindForcingLayer::FullColumn,
                mode: WindForcingMode::HardOverride,
                ocean_coupling: OceanForcingCoupling::Coupled,
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("+ Great Red Spot").clicked() {
            let idx = world.climate_cfg.swirl_vortices.len() + 1;
            world.climate_cfg.swirl_vortices.push(ForcedSwirlVortex {
                name: format!("Great Red Spot {idx}"),
                enabled: true,
                center_unit: terranova_core::unit_from_lat_lon(-22.0_f64.to_radians(), 15.0_f64.to_radians()),
                radius_km: (world.planet.diameter_km * 0.16).clamp(400.0, 3800.0),
                eyewall_ratio: 0.55,
                peak_speed_ms: 56.0,
                spiral_angle_deg: 0.0,
                vertical_core: -0.4,
                layer: WindForcingLayer::UpperJet,
                mode: WindForcingMode::HardOverride,
                ocean_coupling: OceanForcingCoupling::Decoupled,
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("+ Ocean Maelstrom").clicked() {
            let idx = world.climate_cfg.swirl_vortices.len() + 1;
            world.climate_cfg.swirl_vortices.push(ForcedSwirlVortex {
                name: format!("Ocean Maelstrom {idx}"),
                enabled: true,
                center_unit: terranova_core::unit_from_lat_lon(30.0_f64.to_radians(), -40.0_f64.to_radians()),
                radius_km: (world.planet.diameter_km * 0.11).clamp(250.0, 2200.0),
                eyewall_ratio: 0.38,
                peak_speed_ms: -1.6,
                spiral_angle_deg: 12.0,
                vertical_core: 0.0,
                layer: WindForcingLayer::OceanCurrent,
                mode: WindForcingMode::HardOverride,
                ocean_coupling: OceanForcingCoupling::Decoupled,
            });
            world.show_forcing_markers = true;
        }
    });

    let max_jet_w = (world.planet.diameter_km * 0.35).max(600.0);
    let mut del_jet = None;
    for (ji, jet) in world.climate_cfg.jet_streams.iter_mut().enumerate() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(22, 24, 42))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, Color32::from_rgb(66, 52, 98)))
            .show(ui, |ui| {
                ui.set_max_width(card_inner_w);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut jet.enabled, "");
                    ui.add(
                        egui::TextEdit::singleline(&mut jet.name)
                            .desired_width((card_inner_w - 92.0).max(80.0)),
                    );
                    if ui.small_button("⇄").on_hover_text("Reverse stream direction").clicked() {
                        jet.waypoints.reverse();
                    }
                    if ui.small_button("×").clicked() {
                        del_jet = Some(ji);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    egui::ComboBox::from_id_salt(format!("jet_layer_{ji}"))
                        .width((card_inner_w - 115.0).clamp(110.0, 175.0))
                        .selected_text(jet.layer.label())
                        .show_ui(ui, |ui| {
                            for l in WindForcingLayer::ALL {
                                ui.selectable_value(&mut jet.layer, l, l.label());
                            }
                        });
                    ui.checkbox(&mut jet.closed_loop, "Loop");
                    ui.label(
                        RichText::new(format!("{} pts", jet.waypoints.len()))
                            .size(10.5)
                            .color(Color32::from_rgb(150, 175, 205)),
                    );
                });
                let (min_s, max_s) = if jet.layer == WindForcingLayer::OceanCurrent {
                    (0.1_f32, 2.2_f32)
                } else {
                    (2.0_f32, 90.0_f32)
                };
                jet.speed_ms = jet.speed_ms.clamp(min_s, max_s);
                ui.add(egui::Slider::new(&mut jet.speed_ms, min_s..=max_s).text("Speed (m/s)"));
                ui.add(
                    egui::Slider::new(&mut jet.width_km, 100.0..=max_jet_w)
                        .logarithmic(true)
                        .text("Width (km)"),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut jet.mode, WindForcingMode::AdditivePush, "Additive");
                    ui.selectable_value(&mut jet.mode, WindForcingMode::HardOverride, "Hard Override");
                    ui.separator();
                    ui.selectable_value(&mut jet.ocean_coupling, OceanForcingCoupling::Coupled, "Coupled");
                    ui.selectable_value(&mut jet.ocean_coupling, OceanForcingCoupling::Decoupled, "Decoupled");
                });
            });
        ui.add_space(4.0);
    }
    if let Some(i) = del_jet {
        world.climate_cfg.jet_streams.remove(i);
    }

    let mut del_sw = None;
    for (si, sw) in world.climate_cfg.swirl_vortices.iter_mut().enumerate() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(18, 28, 42))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, Color32::from_rgb(44, 78, 102)))
            .show(ui, |ui| {
                ui.set_max_width(card_inner_w);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut sw.enabled, "");
                    ui.add(
                        egui::TextEdit::singleline(&mut sw.name)
                            .desired_width((card_inner_w - 64.0).max(80.0)),
                    );
                    if ui.small_button("×").clicked() {
                        del_sw = Some(si);
                    }
                });
                egui::ComboBox::from_id_salt(format!("sw_layer_{si}"))
                    .width((card_inner_w - 16.0).clamp(120.0, 240.0))
                    .selected_text(sw.layer.label())
                    .show_ui(ui, |ui| {
                        for l in WindForcingLayer::ALL {
                            ui.selectable_value(&mut sw.layer, l, l.label());
                        }
                    });
                let max_s = if sw.layer == WindForcingLayer::OceanCurrent { 2.2_f32 } else { 85.0_f32 };
                sw.peak_speed_ms = sw.peak_speed_ms.clamp(-max_s, max_s);
                ui.add(
                    egui::Slider::new(&mut sw.peak_speed_ms, -max_s..=max_s)
                        .text("Spin (-CW / +CCW m/s)"),
                );
                ui.add(
                    egui::Slider::new(&mut sw.radius_km, 100.0..=max_zone_r)
                        .logarithmic(true)
                        .text("Radius (km)"),
                );
                ui.add(egui::Slider::new(&mut sw.eyewall_ratio, 0.12..=0.75).text("Eyewall Ratio"));
                ui.add(
                    egui::Slider::new(&mut sw.spiral_angle_deg, -45.0..=45.0)
                        .text("Spiral (-Out / +In °)"),
                );
                if sw.layer != WindForcingLayer::OceanCurrent {
                    ui.add(
                        egui::Slider::new(&mut sw.vertical_core, -2.5..=2.5)
                            .text("Core Draft (-Dry / +Storm)"),
                    );
                }
                let (lat, lon) = lat_lon_from_unit(sw.center_unit);
                let mut lat_d = lat.to_degrees() as f32;
                let mut lon_d = lon.to_degrees() as f32;
                ui.horizontal(|ui| {
                    ui.label("Lat:");
                    let c1 = ui.add(egui::DragValue::new(&mut lat_d).range(-89.0..=89.0).speed(0.5)).changed();
                    ui.label("Lon:");
                    let c2 = ui.add(egui::DragValue::new(&mut lon_d).range(-180.0..=180.0).speed(0.5)).changed();
                    if c1 || c2 {
                        sw.center_unit = terranova_core::unit_from_lat_lon(
                            (lat_d as f64).to_radians(),
                            (lon_d as f64).to_radians(),
                        );
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut sw.mode, WindForcingMode::AdditivePush, "Additive");
                    ui.selectable_value(&mut sw.mode, WindForcingMode::HardOverride, "Hard Override");
                    ui.separator();
                    ui.selectable_value(&mut sw.ocean_coupling, OceanForcingCoupling::Coupled, "Coupled");
                    ui.selectable_value(&mut sw.ocean_coupling, OceanForcingCoupling::Decoupled, "Decoupled");
                });
            });
        ui.add_space(4.0);
    }
    if let Some(i) = del_sw {
        world.climate_cfg.swirl_vortices.remove(i);
    }

    // 4. Forced Temperature Sources (Static & Dynamic Smooth Random)
    ui.add_space(8.0);
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Forced Temperature Sources").strong());
        if ui.small_button("+ Static Heat").clicked() {
            let idx = world.climate_cfg.temp_sources.len() + 1;
            let r_def = (world.planet.diameter_km * 0.10).clamp(150.0, 2800.0);
            world.climate_cfg.temp_sources.push(ForcedTemperatureSource {
                name: format!("Thermal Source {idx}"),
                enabled: true,
                layer: TempSourceLayer::Sea,
                center_unit: terranova_core::unit_from_lat_lon(
                    12.0_f64.to_radians(),
                    -30.0_f64.to_radians(),
                ),
                radius_km: r_def,
                mode: TempSourceMode::Static {
                    target_temp_c: 38.0,
                },
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("+ Dynamic Smooth").clicked() {
            let idx = world.climate_cfg.temp_sources.len() + 1;
            let r_def = (world.planet.diameter_km * 0.10).clamp(150.0, 2800.0);
            world.climate_cfg.temp_sources.push(ForcedTemperatureSource {
                name: format!("Dynamic Pulse {idx}"),
                enabled: true,
                layer: TempSourceLayer::Sea,
                center_unit: terranova_core::unit_from_lat_lon(
                    -5.0_f64.to_radians(),
                    -100.0_f64.to_radians(),
                ),
                radius_km: r_def,
                mode: TempSourceMode::DynamicSmoothRandom {
                    min_temp_c: 14.0,
                    max_temp_c: 34.0,
                    timescale_days: 75.0,
                    seed: (idx as u64) * 97 + 13,
                    loop_with_year: true,
                },
            });
            world.show_forcing_markers = true;
        }
        if ui.small_button("Place on Map").clicked() {
            world.brush.kind = BrushKind::PlaceTempSource;
            world.show_forcing_markers = true;
        }
    });

    let yr_days = world.planet.year_length_earth_days;
    let yr_offset = world.climate_sim_cfg.multi_year_offset;
    let cur_yf = world.preview_year_frac;
    let mut del_ts = None;
    for (ti, src) in world.climate_cfg.temp_sources.iter_mut().enumerate() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(20, 27, 42))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, Color32::from_rgb(44, 62, 88)))
            .show(ui, |ui| {
                ui.set_max_width(card_inner_w);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut src.enabled, "");
                    ui.add(
                        egui::TextEdit::singleline(&mut src.name)
                            .desired_width((card_inner_w - 64.0).max(80.0)),
                    );
                    if ui.small_button("×").clicked() {
                        del_ts = Some(ti);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Layer:");
                    ui.selectable_value(&mut src.layer, TempSourceLayer::Surface, "Surface");
                    ui.selectable_value(&mut src.layer, TempSourceLayer::Air, "Air");
                    ui.selectable_value(&mut src.layer, TempSourceLayer::Sea, "Sea");
                });
                ui.add(
                    egui::Slider::new(&mut src.radius_km, 80.0..=max_zone_r)
                        .logarithmic(true)
                        .text("Radius (km)"),
                );

                let (lat, lon) = lat_lon_from_unit(src.center_unit);
                let mut lat_d = lat.to_degrees() as f32;
                let mut lon_d = lon.to_degrees() as f32;
                ui.horizontal(|ui| {
                    ui.label("Lat:");
                    let c1 = ui.add(egui::DragValue::new(&mut lat_d).range(-89.0..=89.0).speed(0.5)).changed();
                    ui.label("Lon:");
                    let c2 = ui.add(egui::DragValue::new(&mut lon_d).range(-180.0..=180.0).speed(0.5)).changed();
                    if c1 || c2 {
                        src.center_unit = terranova_core::unit_from_lat_lon(
                            (lat_d as f64).to_radians(),
                            (lon_d as f64).to_radians(),
                        );
                    }
                });

                let is_dyn = matches!(src.mode, TempSourceMode::DynamicSmoothRandom { .. });
                ui.horizontal(|ui| {
                    ui.label("Mode:");
                    if ui.selectable_label(!is_dyn, "Static").clicked() && is_dyn {
                        src.mode = TempSourceMode::Static {
                            target_temp_c: 32.0,
                        };
                    }
                    if ui.selectable_label(is_dyn, "Dynamic Smooth Random").clicked() && !is_dyn {
                        src.mode = TempSourceMode::DynamicSmoothRandom {
                            min_temp_c: 10.0,
                            max_temp_c: 38.0,
                            timescale_days: 60.0,
                            seed: 42 + ti as u64,
                            loop_with_year: true,
                        };
                    }
                });

                match &mut src.mode {
                    TempSourceMode::Static { target_temp_c } => {
                        ui.add(
                            egui::Slider::new(target_temp_c, -120.0..=120.0)
                                .text("Target Temp (°C)"),
                        );
                    }
                    TempSourceMode::DynamicSmoothRandom {
                        min_temp_c,
                        max_temp_c,
                        timescale_days,
                        seed,
                        loop_with_year,
                    } => {
                        ui.add(egui::Slider::new(min_temp_c, -120.0..=120.0).text("Min °C"));
                        ui.add(egui::Slider::new(max_temp_c, -120.0..=120.0).text("Max °C"));
                        if *max_temp_c < *min_temp_c + 1.0 {
                            *max_temp_c = *min_temp_c + 1.0;
                        }
                        ui.add(
                            egui::Slider::new(timescale_days, 5.0..=500.0)
                                .logarithmic(true)
                                .text("Timescale (days)"),
                        );
                        ui.horizontal(|ui| {
                            ui.checkbox(loop_with_year, "Loop w/ Year");
                            ui.label("Seed:");
                            ui.add(egui::DragValue::new(seed));
                            if ui.small_button("🎲").clicked() {
                                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1)
                                    & 0xFFFF;
                            }
                        });
                        // Live sparkline curve of the dynamic smooth-random temperature over 1 year!
                        let spark = sample_temp_source_curve(src, yr_days, yr_offset, 48);
                        draw_temp_source_sparkline(ui, (full_w - 20.0).max(140.0), 40.0, &spark, cur_yf);
                    }
                }
            });
        ui.add_space(4.0);
    }
    if let Some(i) = del_ts {
        world.climate_cfg.temp_sources.remove(i);
    }

    // 5. Weather Station Climograph & 8-Sector Wind Rose (strictly Full-Year Climate!)
    if world.annual_climate.is_some() {
        ui.add_space(8.0);
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Weather Station Climograph & Wind Rose").strong());
            if ui.small_button("Pin Station").clicked() {
                world.brush.kind = BrushKind::PlaceStation;
                world.show_stations = true;
            }
        });

        let mut click_st = None;
        for st in &world.stations {
            let is_sel = world.selected_station_id == Some(st.id);
            let (lat, lon) = st.lat_lon_deg();
            if ui
                .selectable_label(is_sel, format!("● {} ({:+.1}°, {:+.1}°)", st.name, lat, lon))
                .clicked()
            {
                click_st = Some(st.id);
            }
        }
        if let Some(id) = click_st {
            world.selected_station_id = Some(id);
            world.solar_profile_dirty = true;
            world.climograph_dirty = true;
        }

        if let Some(cg) = world.ensure_selected_station_climograph().cloned() {
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!("Köppen-Geiger: {} — {}", cg.koppen_code, cg.koppen_name))
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(138, 226, 178)),
            );
            ui.label(
                RichText::new(format!(
                    "Temp {:+.1}°C ({:+.1}..{:+.1}°C)  |  Precip {:.0} mm/yr (Snow {:.0})  |  Wind {:.1} m/s",
                    cg.mean_temp_c,
                    cg.min_temp_c,
                    cg.max_temp_c,
                    cg.annual_precip_mm,
                    cg.annual_snow_mm,
                    cg.mean_wind_ms
                ))
                .size(11.0)
                .color(Color32::from_rgb(172, 208, 238)),
            );
            draw_station_climograph(ui, full_w, 120.0, &cg, cur_yf);
            draw_chart_legend_row(
                ui,
                &[
                    (Color32::from_rgb(66, 148, 228), "Rain (mm)"),
                    (Color32::from_rgb(186, 232, 252), "Snow (mm)"),
                    (Color32::from_rgb(246, 98, 82), "Air Temp (°C)"),
                    (Color32::WHITE, "Current Date"),
                ],
            );

            ui.add_space(6.0);
            ui.label(
                RichText::new("Annual Surface Wind Rose (Prevailing Direction Blowing FROM):")
                    .size(11.5)
                    .color(Color32::from_rgb(198, 218, 242)),
            );
            draw_wind_rose(ui, full_w, 114.0, &cg);
        }

        // 6. Weather over Year — GIF Exporter (2D or 3D Globe + Rings!)
        ui.add_space(10.0);
        ui.separator();
        ui.label(RichText::new("Weather over Year — GIF Export").strong());
        egui::ComboBox::from_id_salt("weather_gif_layer_cb")
            .width(full_w)
            .selected_text(world.weather_gif_cfg.layer.label())
            .show_ui(ui, |ui| {
                for l in WeatherGifLayer::ALL {
                    ui.selectable_value(&mut world.weather_gif_cfg.layer, l, l.label());
                }
            });

        let is_3d_wgif = matches!(
            world.weather_gif_cfg.projection,
            SunsetGifProjection::Globe3D { .. }
        );
        ui.horizontal(|ui| {
            ui.label("GIF View:");
            if ui
                .selectable_label(!is_3d_wgif, "2D Equirectangular")
                .clicked()
                && is_3d_wgif
            {
                world.weather_gif_cfg.projection = SunsetGifProjection::Equirectangular2D;
                world.weather_gif_cfg.gif.width = 640;
                world.weather_gif_cfg.gif.height = 320;
            }
            if ui
                .selectable_label(is_3d_wgif, "3D Globe + Rings")
                .clicked()
                && !is_3d_wgif
            {
                world.weather_gif_cfg.projection = SunsetGifProjection::Globe3D {
                    yaw: world.globe_yaw,
                    pitch: world.globe_pitch,
                    distance: world.globe_distance,
                };
                world.weather_gif_cfg.gif.width = 400;
                world.weather_gif_cfg.gif.height = 400;
            }
        });
        if !is_3d_wgif {
            ui.checkbox(
                &mut world.weather_gif_cfg.draw_flow_arrows,
                "Draw Wind / Ocean Current Arrows on Frames",
            );
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Frames:");
            ui.add(egui::DragValue::new(&mut world.weather_gif_cfg.frame_count).range(12..=96));
            ui.label("FPS:");
            ui.add(egui::DragValue::new(&mut world.weather_gif_cfg.gif.fps).range(4..=24));
            ui.label("Size:");
            ui.add(
                egui::DragValue::new(&mut world.weather_gif_cfg.gif.width)
                    .speed(16.0)
                    .range(240..=1024),
            );
            ui.label("×");
            ui.add(
                egui::DragValue::new(&mut world.weather_gif_cfg.gif.height)
                    .speed(16.0)
                    .range(160..=768),
            );
        });

        ui.add_space(4.0);
        if ui
            .add(
                egui::Button::new(RichText::new("Export Weather over Year GIF...").strong())
                    .min_size(Vec2::new(full_w, 28.0))
                    .fill(Color32::from_rgb(38, 102, 128)),
            )
            .clicked()
        {
            if let SunsetGifProjection::Globe3D {
                yaw,
                pitch,
                distance,
            } = &mut world.weather_gif_cfg.projection
            {
                *yaw = world.globe_yaw;
                *pitch = world.globe_pitch;
                *distance = world.globe_distance;
            }
            if let Some(ref clim) = world.annual_climate {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("weather_year.gif")
                    .add_filter("Animated GIF", &["gif"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let planet_c = world.planet.clone();
                    let orbit_c = world.orbit.clone();
                    let terrain_c = world.terrain.clone();
                    let clim_c = clim.clone();
                    let cfg_c = world.weather_gif_cfg.clone();
                    let frames = cfg_c.frame_count;
                    *action = WorkbenchAction::RunIoJob(
                        format!("Exporting Weather GIF ({frames} frames)..."),
                        Box::new(move || {
                            export_weather_gif(
                                &path, &mesh_c, &planet_c, &orbit_c, &terrain_c, &clim_c, &cfg_c,
                            )?;
                            Ok(IoJobResult::Message {
                                msg: format!(
                                    "Exported {frames} weather frames to '{}'",
                                    path.display()
                                ),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
    }
}

/// Live 1-year sparkline graph for a Dynamic Smooth Random temperature source.
fn draw_temp_source_sparkline(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    pts: &[(f32, f32)],
    cur_yf: f64,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 24));
    if pts.len() < 2 {
        return;
    }
    let min_t = pts.iter().map(|&(_, t)| t).fold(f32::INFINITY, f32::min);
    let max_t = pts.iter().map(|&(_, t)| t).fold(f32::NEG_INFINITY, f32::max);
    let span = (max_t - min_t).max(1.0);
    let plot = rect.shrink2(Vec2::new(4.0, 4.0));
    let line: Vec<Pos2> = pts
        .iter()
        .map(|&(yf, t)| {
            Pos2::new(
                plot.left() + yf * plot.width(),
                plot.bottom() - ((t - min_t) / span) * plot.height(),
            )
        })
        .collect();
    p.add(egui::Shape::line(
        line,
        Stroke::new(1.6, Color32::from_rgb(255, 142, 86)),
    ));
    let px = plot.left() + (cur_yf as f32).clamp(0.0, 1.0) * plot.width();
    p.line_segment(
        [Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())],
        Stroke::new(1.2, Color32::WHITE),
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(0.8, Color32::from_rgb(56, 74, 102)),
        egui::StrokeKind::Inside,
    );
}

/// Publication-grade Weather Station Climograph (Precipitation + Snow bars, Temperature line & hover tooltip).
fn draw_station_climograph(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    cg: &StationClimograph,
    cur_yf: f64,
) {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(10, 14, 24));

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 34.0, rect.top() + 8.0),
        Pos2::new(rect.right() - 34.0, rect.bottom() - 16.0),
    );
    let n = cg.bins.len().max(1);
    let bar_slot = plot.width() / n as f32;
    let max_p = cg
        .bins
        .iter()
        .map(|b| b.precip_mm)
        .fold(40.0_f32, f32::max)
        * 1.15;
    let t_min = (cg.min_temp_c - 6.0).min(-10.0);
    let t_max = (cg.max_temp_c + 6.0).max(30.0);
    let t_span = (t_max - t_min).max(10.0);

    // 0°C freezing reference line
    if t_min < 0.0 && t_max > 0.0 {
        let y0 = plot.bottom() - ((0.0 - t_min) / t_span) * plot.height();
        p.line_segment(
            [Pos2::new(plot.left(), y0), Pos2::new(plot.right(), y0)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 210, 255, 90)),
        );
    }

    let mut t_pts = Vec::with_capacity(n);
    for (i, b) in cg.bins.iter().enumerate() {
        let x0 = plot.left() + i as f32 * bar_slot + 1.5;
        let x1 = (plot.left() + (i + 1) as f32 * bar_slot - 1.5).max(x0 + 2.0);
        let h_tot = (b.precip_mm / max_p).clamp(0.0, 1.0) * plot.height();
        let h_snow = (b.snow_mm / max_p).clamp(0.0, 1.0) * plot.height();

        if h_tot > 0.5 {
            p.rect_filled(
                Rect::from_min_max(
                    Pos2::new(x0, plot.bottom() - h_tot),
                    Pos2::new(x1, plot.bottom()),
                ),
                0.0,
                Color32::from_rgb(66, 148, 228),
            );
            if h_snow > 0.5 {
                p.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(x0, plot.bottom() - h_tot),
                        Pos2::new(x1, plot.bottom() - (h_tot - h_snow).max(0.0)),
                    ),
                    0.0,
                    Color32::from_rgb(186, 232, 252),
                );
            }
        }
        let yt = plot.bottom() - ((b.air_temp_c - t_min) / t_span).clamp(0.0, 1.0) * plot.height();
        t_pts.push(Pos2::new((x0 + x1) * 0.5, yt));
    }
    if t_pts.len() >= 2 {
        p.add(egui::Shape::line(
            t_pts.clone(),
            Stroke::new(2.0, Color32::from_rgb(246, 98, 82)),
        ));
    }
    for &pt in &t_pts {
        p.circle_filled(pt, 2.3, Color32::from_rgb(255, 138, 118));
    }

    // Playhead
    let px = plot.left() + (cur_yf as f32).clamp(0.0, 1.0) * plot.width();
    p.line_segment(
        [Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())],
        Stroke::new(1.3, Color32::WHITE),
    );

    // Axis labels (Left = Temp °C, Right = Precip mm)
    let font = egui::FontId::monospace(9.0);
    p.text(
        Pos2::new(plot.left() - 3.0, plot.top()),
        egui::Align2::RIGHT_TOP,
        format!("{:.0}°", t_max),
        font.clone(),
        Color32::from_rgb(246, 132, 118),
    );
    p.text(
        Pos2::new(plot.left() - 3.0, plot.bottom()),
        egui::Align2::RIGHT_BOTTOM,
        format!("{:.0}°", t_min),
        font.clone(),
        Color32::from_rgb(246, 132, 118),
    );
    p.text(
        Pos2::new(plot.right() + 3.0, plot.top()),
        egui::Align2::LEFT_TOP,
        format!("{:.0}mm", max_p),
        font.clone(),
        Color32::from_rgb(112, 182, 245),
    );
    p.text(
        Pos2::new(plot.right() + 3.0, plot.bottom()),
        egui::Align2::LEFT_BOTTOM,
        "0",
        font.clone(),
        Color32::from_rgb(112, 182, 245),
    );
    for (frac, lbl) in [(0.0, "Eq"), (0.25, "N.Sol"), (0.50, "Eq"), (0.75, "S.Sol")] {
        p.text(
            Pos2::new(plot.left() + frac * plot.width() + 2.0, plot.bottom() + 2.0),
            egui::Align2::LEFT_TOP,
            lbl,
            font.clone(),
            Color32::from_rgb(156, 180, 210),
        );
    }
    p.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_rgb(64, 84, 116)),
        egui::StrokeKind::Outside,
    );

    if let Some(pos) = resp.hover_pos() {
        if plot.contains(pos) && !cg.bins.is_empty() {
            let fx = ((pos.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 0.9999);
            let bi = ((fx * cg.bins.len() as f32) as usize).min(cg.bins.len() - 1);
            let b = &cg.bins[bi];
            p.line_segment(
                [Pos2::new(pos.x, plot.top()), Pos2::new(pos.x, plot.bottom())],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 120)),
            );
            resp.on_hover_text(format!(
                "Period {}/{} ({})\nAir Temp: {:+.1}°C  •  Surface/Sea: {:+.1}°C\nPrecip: {:.1} mm (Snow {:.1} mm)\nRH: {:.0}%  •  Pressure: {:.0} hPa\nWind: {:.1} m/s (from {:.0}°)",
                bi + 1,
                cg.bins.len(),
                season_label(b.year_frac),
                b.air_temp_c,
                b.sea_temp_c,
                b.precip_mm,
                b.snow_mm,
                b.humidity_pct,
                b.pressure_hpa,
                b.wind_speed_ms,
                b.wind_dir_deg,
            ));
        }
    }
}

/// 8-sector meteorological Wind Rose compass diagram (`N, NE, E, SE, S, SW, W, NW`).
fn draw_wind_rose(ui: &mut egui::Ui, width: f32, height: f32, cg: &StationClimograph) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(10, 14, 24));

    let radius = (height * 0.38).min(width * 0.22).max(24.0);
    let center = Pos2::new(rect.left() + radius + 24.0, rect.center().y);

    for frac in [0.33_f32, 0.66, 1.0] {
        p.circle_stroke(
            center,
            radius * frac,
            Stroke::new(0.8, Color32::from_rgb(44, 62, 88)),
        );
    }

    let max_freq = cg
        .wind_rose_from
        .iter()
        .map(|&(f, _)| f)
        .fold(0.15_f32, f32::max);
    const DIRS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

    for (k, &(freq, spd)) in cg.wind_rose_from.iter().enumerate() {
        // 0 = North (-PI/2 in screen coords), clockwise 45° per sector
        let a_mid = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::FRAC_PI_4;
        let a0 = a_mid - 0.28;
        let a1 = a_mid + 0.28;
        if freq > 0.001 {
            let r = (freq / max_freq).clamp(0.1, 1.0) * radius;
            let spd_t = (spd / 16.0).clamp(0.0, 1.0);
            let col = Color32::from_rgba_unmultiplied(
                (76.0 + 170.0 * spd_t) as u8,
                (198.0 - 50.0 * spd_t) as u8,
                (245.0 - 140.0 * spd_t) as u8,
                210,
            );
            let poly = vec![
                center,
                center + Vec2::new(a0.cos() * r, a0.sin() * r),
                center + Vec2::new(a_mid.cos() * r * 1.04, a_mid.sin() * r * 1.04),
                center + Vec2::new(a1.cos() * r, a1.sin() * r),
            ];
            p.add(egui::Shape::convex_polygon(
                poly,
                col,
                Stroke::new(0.8, Color32::from_rgb(220, 240, 255)),
            ));
        }
        if k % 2 == 0 {
            let lp = center + Vec2::new(a_mid.cos() * (radius + 11.0), a_mid.sin() * (radius + 11.0));
            p.text(
                lp,
                egui::Align2::CENTER_CENTER,
                DIRS[k],
                egui::FontId::monospace(9.5),
                Color32::from_rgb(176, 200, 228),
            );
        }
    }

    // Dominant sectors text readout to the right of the compass
    let tx = center.x + radius + 28.0;
    let mut ranked: Vec<(usize, f32, f32)> = cg
        .wind_rose_from
        .iter()
        .enumerate()
        .filter(|&(_, &(f, _))| f > 0.001)
        .map(|(i, &(f, s))| (i, f, s))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    p.text(
        Pos2::new(tx, rect.top() + 10.0),
        egui::Align2::LEFT_TOP,
        "Top Wind Sectors (FROM):",
        egui::FontId::proportional(10.5),
        Color32::from_rgb(172, 206, 240),
    );
    for (row, (idx, freq, spd)) in ranked.into_iter().take(4).enumerate() {
        p.text(
            Pos2::new(tx, rect.top() + 28.0 + row as f32 * 18.0),
            egui::Align2::LEFT_TOP,
            format!("{:<2}  {:>4.0}%  •  {:.1} m/s", DIRS[idx], freq * 100.0, spd),
            egui::FontId::monospace(10.5),
            Color32::from_rgb(216, 232, 248),
        );
    }
    p.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(0.9, Color32::from_rgb(56, 74, 102)),
        egui::StrokeKind::Inside,
    );
}

fn draw_insolation_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let full_w = ui.available_width().max(180.0);

    // 1. Quick Solar Overlays
    ui.label(RichText::new("Solar & Sunset Map Overlays").strong());
    ui.horizontal_wrapped(|ui| {
        for (ov, short) in [
            (MapOverlay::SunsetTerminator, "Terminator"),
            (MapOverlay::DaylightHours, "Daylight Hrs"),
            (MapOverlay::DailyInsolation, "Insolation"),
            (MapOverlay::RingShadowDaily, "Ring Shadow"),
            (MapOverlay::Elevation, "Terrain"),
        ] {
            if ui.selectable_label(world.overlay == ov, short).clicked() {
                world.overlay = ov;
                world.mark_dirty();
            }
        }
    });

    // 2. Dual Diurnal & Seasonal Time Controls
    ui.add_space(6.0);
    let primary_star = world
        .orbit
        .star_illuminations(&world.planet, world.preview_year_frac, world.preview_day_frac)[0];
    egui::Frame::NONE
        .fill(Color32::from_rgb(20, 28, 43))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 68, 98)))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "{}  •  Solar Declination {:+.1}°",
                    season_label(world.preview_year_frac),
                    primary_star.declination_rad.to_degrees()
                ))
                .strong()
                .size(12.5)
                .color(Color32::from_rgb(248, 212, 132)),
            );
            ui.label(
                RichText::new(format!(
                    "TOA Flux: {:.0} W/m²  •  Day {:.1}/{:.0}  •  Clock {:.1}h/{:.0}h",
                    primary_star.flux_w_m2,
                    world.preview_year_frac * world.planet.year_length_earth_days,
                    world.planet.year_length_earth_days,
                    world.preview_day_frac * world.planet.day_length_hours,
                    world.planet.day_length_hours
                ))
                .size(11.0)
                .color(Color32::from_rgb(162, 192, 224)),
            );

            ui.add_space(4.0);
            let mut time_changed = false;
            ui.horizontal_wrapped(|ui| {
                let play_lbl = if world.orbit_playing {
                    "⏸ Pause"
                } else {
                    "▶ Play Sun"
                };
                if ui.button(play_lbl).clicked() {
                    world.orbit_playing = !world.orbit_playing;
                    if world.orbit_playing && world.overlay == MapOverlay::Elevation {
                        world.overlay = MapOverlay::SunsetTerminator;
                        world.mark_dirty();
                    }
                }
                egui::ComboBox::from_id_salt("orbit_play_mode_cb")
                    .selected_text(world.orbit_play_mode.label())
                    .show_ui(ui, |ui| {
                        for m in OrbitPlayMode::ALL {
                            ui.selectable_value(&mut world.orbit_play_mode, m, m.label());
                        }
                    });
            });

            time_changed |= ui
                .add(egui::Slider::new(&mut world.preview_year_frac, 0.0..=1.0).text("Year Phase"))
                .changed();
            time_changed |= ui
                .add(egui::Slider::new(&mut world.preview_day_frac, 0.0..=1.0).text("Local Clock"))
                .changed();
            ui.add(
                egui::Slider::new(&mut world.orbit_speed_days_per_sec, 1.0..=120.0)
                    .logarithmic(true)
                    .text("Play Days/s"),
            );

            ui.horizontal_wrapped(|ui| {
                ui.label("Jump:");
                for (lbl, yf) in [
                    ("Eq 0%", 0.0),
                    ("N.Sol 25%", 0.25),
                    ("Eq 50%", 0.50),
                    ("S.Sol 75%", 0.75),
                ] {
                    if ui.small_button(lbl).clicked() {
                        world.preview_year_frac = yf;
                        time_changed = true;
                    }
                }
            });

            if time_changed {
                world.mark_dirty();
            }
        });

    // 3. Clickable Weather Station Pins & Annual Sunrise / Sunset / Ring-Eclipse Charts
    ui.add_space(8.0);
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Weather Station Solar Charts").strong());
        ui.checkbox(&mut world.show_stations, "Show Pins");
        if ui.small_button("Pin Tool").clicked() {
            world.brush.kind = BrushKind::PlaceStation;
            world.show_stations = true;
        }
    });

    // Selectable station list
    let mut click_st = None;
    let mut del_st = None;
    for st in &world.stations {
        let is_sel = world.selected_station_id == Some(st.id);
        let (lat, lon) = st.lat_lon_deg();
        ui.horizontal(|ui| {
            let (sw, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
            ui.painter().rect_filled(
                sw,
                CornerRadius::same(5),
                Color32::from_rgb(st.color_rgb[0], st.color_rgb[1], st.color_rgb[2]),
            );
            if ui
                .selectable_label(is_sel, format!("{} ({:+.1}°, {:+.1}°)", st.name, lat, lon))
                .clicked()
            {
                click_st = Some(st.id);
            }
            if world.stations.len() > 1 && ui.small_button("×").clicked() {
                del_st = Some(st.id);
            }
        });
    }
    if let Some(id) = click_st {
        world.selected_station_id = Some(id);
        world.solar_profile_dirty = true;
    }
    if let Some(id) = del_st {
        world.stations.retain(|s| s.id != id);
        if world.selected_station_id == Some(id) {
            world.selected_station_id = world.stations.first().map(|s| s.id);
        }
        world.solar_profile_dirty = true;
    }

    // Rename selected station
    if let Some(sel_id) = world.selected_station_id {
        if let Some(st) = world.stations.iter_mut().find(|s| s.id == sel_id) {
            ui.horizontal(|ui| {
                ui.label("Station:");
                ui.text_edit_singleline(&mut st.name);
            });
        }
    }

    let day_len_h = world.planet.day_length_hours;
    let year_len_d = world.planet.year_length_earth_days;
    let cur_year_frac = world.preview_year_frac;
    if let Some(profile) = world.ensure_selected_station_profile().cloned() {
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!(
                "Daylight: {:.1}h – {:.1}h  |  Mean Net: {:.0} W/m² (Clear {:.0})  |  Peak Ring Loss: {:.0}%",
                profile.min_daylight_hours,
                profile.max_daylight_hours,
                profile.annual_mean_net_w_m2,
                profile.annual_mean_clear_w_m2,
                profile.max_ring_loss_frac * 100.0
            ))
            .size(11.0)
            .color(Color32::from_rgb(172, 212, 240)),
        );

        ui.add_space(4.0);
        ui.label(
            RichText::new("Annual Sunrise, Sunset, Twilight & Ring-Eclipse Diagram (hover for values, click to scrub):")
                .size(11.5)
                .color(Color32::from_rgb(198, 218, 242)),
        );
        if let Some(new_yf) = draw_annual_sunrise_chart(
            ui,
            full_w,
            132.0,
            &profile,
            day_len_h,
            year_len_d,
            cur_year_frac,
        ) {
            world.preview_year_frac = new_yf;
            world.mark_dirty();
        }
        draw_chart_legend_row(
            ui,
            &[
                (Color32::from_rgb(242, 198, 92), "Daylight"),
                (Color32::from_rgb(192, 62, 58), "Ring/Eclipse"),
                (Color32::from_rgb(142, 82, 114), "Civil Twil."),
                (Color32::from_rgb(48, 66, 118), "Nautical"),
                (Color32::from_rgb(26, 36, 68), "Astro"),
                (Color32::from_rgb(14, 18, 32), "Night"),
                (Color32::WHITE, "Current Day"),
            ],
        );

        ui.add_space(6.0);
        ui.label(
            RichText::new("Annual Daily-Mean Insolation (W/m² — hover for values, click to scrub):")
                .size(11.5)
                .color(Color32::from_rgb(198, 218, 242)),
        );
        if let Some(new_yf) = draw_annual_insolation_chart(
            ui,
            full_w,
            88.0,
            &profile,
            year_len_d,
            cur_year_frac,
        ) {
            world.preview_year_frac = new_yf;
            world.mark_dirty();
        }
        draw_chart_legend_row(
            ui,
            &[
                (Color32::from_rgb(245, 206, 98), "Clear-Sky (W/m²)"),
                (Color32::from_rgb(86, 212, 245), "Net w/ Rings (W/m²)"),
                (Color32::from_rgb(215, 76, 66), "Ring-Shadow Loss"),
                (Color32::WHITE, "Current Day"),
            ],
        );
    }

    // 4. 3-Mode Sunset / Sundown GIF Exporter (2D or 3D Globe!)
    ui.add_space(10.0);
    ui.separator();
    ui.label(RichText::new("Sunset / Sundown over Year — GIF Export").strong());

    let mode_idx = match world.sunset_gif_cfg.mode {
        SunsetGifMode::SeasonalDaylightAndRingSweep => 0,
        SunsetGifMode::DiurnalDaySweep { .. } => 1,
        SunsetGifMode::FixedClockAnnualSweep { .. } => 2,
    };
    let mut new_mode = mode_idx;
    egui::ComboBox::from_id_salt("sunset_gif_mode_cb")
        .width(full_w)
        .selected_text(world.sunset_gif_cfg.mode.label())
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut new_mode, 0, "Seasonal Daylight + Ring Shadow Sweep (Year)");
            ui.selectable_value(&mut new_mode, 1, "1-Day Diurnal Sunrise/Sunset Terminator Sweep");
            ui.selectable_value(&mut new_mode, 2, "Fixed-Clock Annual Terminator Tilt Sweep");
        });
    if new_mode != mode_idx {
        world.sunset_gif_cfg.mode = match new_mode {
            0 => SunsetGifMode::SeasonalDaylightAndRingSweep,
            1 => SunsetGifMode::DiurnalDaySweep {
                year_frac: world.preview_year_frac,
            },
            _ => SunsetGifMode::FixedClockAnnualSweep {
                day_frac: world.preview_day_frac,
            },
        };
    }

    // Sync active sliders into chosen GIF mode parameters
    match &mut world.sunset_gif_cfg.mode {
        SunsetGifMode::SeasonalDaylightAndRingSweep => {}
        SunsetGifMode::DiurnalDaySweep { year_frac } => {
            ui.add(egui::Slider::new(year_frac, 0.0..=1.0).text("GIF Day of Year"));
        }
        SunsetGifMode::FixedClockAnnualSweep { day_frac } => {
            ui.add(egui::Slider::new(day_frac, 0.0..=1.0).text("GIF Fixed Clock"));
        }
    }

    let is_3d_gif = matches!(
        world.sunset_gif_cfg.projection,
        SunsetGifProjection::Globe3D { .. }
    );
    ui.horizontal(|ui| {
        ui.label("GIF View:");
        if ui
            .selectable_label(!is_3d_gif, "2D Equirectangular")
            .clicked()
            && is_3d_gif
        {
            world.sunset_gif_cfg.projection = SunsetGifProjection::Equirectangular2D;
            world.sunset_gif_cfg.gif.width = 640;
            world.sunset_gif_cfg.gif.height = 320;
        }
        if ui
            .selectable_label(is_3d_gif, "3D Globe + Rings")
            .clicked()
            && !is_3d_gif
        {
            world.sunset_gif_cfg.projection = SunsetGifProjection::Globe3D {
                yaw: world.globe_yaw,
                pitch: world.globe_pitch,
                distance: world.globe_distance,
            };
            world.sunset_gif_cfg.gif.width = 400;
            world.sunset_gif_cfg.gif.height = 400;
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("Frames:");
        ui.add(egui::DragValue::new(&mut world.sunset_gif_cfg.frame_count).range(12..=120));
        ui.label("FPS:");
        ui.add(egui::DragValue::new(&mut world.sunset_gif_cfg.gif.fps).range(4..=24));
        ui.label("Size:");
        ui.add(
            egui::DragValue::new(&mut world.sunset_gif_cfg.gif.width)
                .speed(16.0)
                .range(240..=1024),
        );
        ui.label("×");
        ui.add(
            egui::DragValue::new(&mut world.sunset_gif_cfg.gif.height)
                .speed(16.0)
                .range(160..=768),
        );
    });

    ui.add_space(4.0);
    if ui
        .add(
            egui::Button::new(RichText::new("Export Sunset / Sundown GIF...").strong())
                .min_size(Vec2::new(full_w, 28.0))
                .fill(Color32::from_rgb(122, 74, 34)),
        )
        .clicked()
    {
        if let SunsetGifProjection::Globe3D {
            yaw,
            pitch,
            distance,
        } = &mut world.sunset_gif_cfg.projection
        {
            *yaw = world.globe_yaw;
            *pitch = world.globe_pitch;
            *distance = world.globe_distance;
        }
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("sunset_year.gif")
            .add_filter("Animated GIF", &["gif"])
            .save_file()
        {
            let mesh_c = world.mesh.clone();
            let planet_c = world.planet.clone();
            let orbit_c = world.orbit.clone();
            let terrain_c = world.terrain.clone();
            let cfg_c = world.sunset_gif_cfg.clone();
            let frames = cfg_c.frame_count;
            *action = WorkbenchAction::RunIoJob(
                format!("Exporting Sunset/Sundown GIF ({frames} frames)..."),
                Box::new(move || {
                    export_sunset_gif(&path, &mesh_c, &planet_c, &orbit_c, &terrain_c, &cfg_c)?;
                    Ok(IoJobResult::Message {
                        msg: format!("Exported {frames} frames to '{}'", path.display()),
                        clear_world_unsaved: false,
                    })
                }),
            );
        }
    }
}

/// Compact wrapped color-swatch legend bar used below meteorological & solar charts.
fn draw_chart_legend_row(ui: &mut egui::Ui, items: &[(Color32, &str)]) {
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
        for &(col, label) in items {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let (sw, _) = ui.allocate_exact_size(Vec2::new(9.0, 9.0), Sense::hover());
                ui.painter().rect_filled(sw, CornerRadius::same(2), col);
                ui.painter().rect_stroke(
                    sw,
                    CornerRadius::same(2),
                    Stroke::new(0.7, Color32::from_rgba_unmultiplied(220, 232, 248, 120)),
                    egui::StrokeKind::Inside,
                );
                ui.label(
                    RichText::new(label)
                        .size(10.0)
                        .color(Color32::from_rgb(184, 202, 224)),
                );
            });
        }
    });
}

/// Custom 2D meteorological plot showing Local Solar Hour (Y) vs. Day of Year (X):
/// Night, Twilights, Daylight, crisp Sunrise/Sunset curves, crimson Ring-Eclipse shadow bands,
/// interactive hover crosshair + tooltip, and click-to-scrub date selection.
fn draw_annual_sunrise_chart(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    profile: &AnnualSolarProfile,
    day_len_h: f64,
    year_len_d: f64,
    cur_year_frac: f64,
) -> Option<f64> {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(10, 14, 24));

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 34.0, rect.top() + 8.0),
        Pos2::new(rect.right() - 8.0, rect.bottom() - 18.0),
    );
    let n_days = profile.days.len().max(1);
    let col_w = plot.width() / n_days as f32;

    for (di, day) in profile.days.iter().enumerate() {
        let x0 = plot.left() + di as f32 * col_w;
        let x1 = x0 + col_w + 0.5;
        let n_bins = day.hourly_conditions.len().max(1);
        let bin_h = plot.height() / n_bins as f32;
        for (bi, &cond) in day.hourly_conditions.iter().enumerate() {
            // 0h midnight at bottom, day_len_h at top
            let y1 = plot.bottom() - bi as f32 * bin_h;
            let y0 = y1 - bin_h - 0.5;
            let col = match cond {
                SolarCondition::Daylight => Color32::from_rgb(242, 198, 92),
                SolarCondition::EclipsedDaylight => Color32::from_rgb(192, 62, 58),
                SolarCondition::CivilTwilight => Color32::from_rgb(142, 82, 114),
                SolarCondition::NauticalTwilight => Color32::from_rgb(48, 66, 118),
                SolarCondition::AstronomicalTwilight => Color32::from_rgb(26, 36, 68),
                SolarCondition::Night => Color32::from_rgb(14, 18, 32),
            };
            p.rect_filled(Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1, y1)), 0.0, col);
        }
    }

    // Equinox & Solstice gridlines + live current-date playhead
    for (frac, lbl) in [(0.0, "Eq"), (0.25, "N.Sol"), (0.50, "Eq"), (0.75, "S.Sol")] {
        let x = plot.left() + frac * plot.width();
        p.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 45)),
        );
        p.text(
            Pos2::new(x + 2.0, plot.bottom() + 2.0),
            egui::Align2::LEFT_TOP,
            lbl,
            egui::FontId::monospace(9.5),
            Color32::from_rgb(160, 184, 214),
        );
    }

    // Y-axis local hour labels (0h, Noon, DayLen)
    let y_font = egui::FontId::monospace(9.5);
    let y_col = Color32::from_rgb(160, 184, 214);
    p.text(
        Pos2::new(plot.left() - 4.0, plot.top()),
        egui::Align2::RIGHT_TOP,
        format!("{:.0}h", day_len_h),
        y_font.clone(),
        y_col,
    );
    p.text(
        Pos2::new(plot.left() - 4.0, plot.center().y),
        egui::Align2::RIGHT_CENTER,
        format!("{:.0}h", day_len_h * 0.5),
        y_font.clone(),
        y_col,
    );
    p.text(
        Pos2::new(plot.left() - 4.0, plot.bottom()),
        egui::Align2::RIGHT_BOTTOM,
        "0h",
        y_font,
        y_col,
    );

    // Live playhead vertical line
    let px = plot.left() + (cur_year_frac as f32).clamp(0.0, 1.0) * plot.width();
    p.line_segment(
        [Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())],
        Stroke::new(1.6, Color32::WHITE),
    );
    p.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_rgb(64, 84, 116)),
        egui::StrokeKind::Outside,
    );

    // Interactive hover crosshair + detailed solar tooltip
    let mut scrubbed_yf = None;
    if let Some(pos) = resp.hover_pos() {
        if plot.contains(pos) && !profile.days.is_empty() {
            let fx = ((pos.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 0.9999);
            let fy = ((plot.bottom() - pos.y) / plot.height().max(1.0)).clamp(0.0, 0.9999);
            let di = ((fx * n_days as f32) as usize).min(profile.days.len() - 1);
            let day = &profile.days[di];
            let n_bins = day.hourly_conditions.len().max(1);
            let bi = ((fy * n_bins as f32) as usize).min(n_bins - 1);
            let cond = day.hourly_conditions[bi];
            let local_hr = fy as f64 * day_len_h;

            p.line_segment(
                [Pos2::new(pos.x, plot.top()), Pos2::new(pos.x, plot.bottom())],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 130)),
            );
            p.line_segment(
                [Pos2::new(plot.left(), pos.y), Pos2::new(plot.right(), pos.y)],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
            );

            let sr_ss = match (day.sunrise_local_h, day.sunset_local_h) {
                (Some(sr), Some(ss)) => format!("Sunrise {sr:.1}h  •  Sunset {ss:.1}h"),
                _ if day.daylight_hours >= day_len_h * 0.95 => "Polar Day (24h Sun)".to_owned(),
                _ => "Polar Night (No Sun)".to_owned(),
            };
            resp.clone().on_hover_text(format!(
                "Day {:.0}/{:.0} ({})\nLocal Clock: {:.1}h / {:.0}h — {}\n{}\nDaylight: {:.1}h  •  Ring Loss: {:.0}%\nNet Flux: {:.0} W/m² (Clear {:.0} W/m²)",
                day.year_frac * year_len_d,
                year_len_d,
                season_label(day.year_frac),
                local_hr,
                day_len_h,
                cond.label(),
                sr_ss,
                day.daylight_hours,
                day.ring_shadow_loss_frac * 100.0,
                day.daily_mean_net_w_m2,
                day.daily_mean_clear_w_m2,
            ));
        }
    }
    if (resp.clicked() || resp.dragged()) && resp.interact_pointer_pos().is_some() {
        let pos = resp.interact_pointer_pos().unwrap();
        if plot.contains(pos) {
            scrubbed_yf = Some(((pos.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0) as f64);
        }
    }
    scrubbed_yf
}

/// Annual Daily-Mean Insolation graph comparing Clear-Sky (gold) vs. Net with Ring Shadows (cyan),
/// with interactive hover crosshair, tooltip, and click-to-scrub date selection.
fn draw_annual_insolation_chart(
    ui: &mut egui::Ui,
    width: f32,
    height: f32,
    profile: &AnnualSolarProfile,
    year_len_d: f64,
    cur_year_frac: f64,
) -> Option<f64> {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(5), Color32::from_rgb(10, 14, 24));

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 38.0, rect.top() + 8.0),
        Pos2::new(rect.right() - 8.0, rect.bottom() - 10.0),
    );
    let max_w = profile
        .days
        .iter()
        .map(|d| d.daily_mean_clear_w_m2.max(d.daily_mean_net_w_m2))
        .fold(100.0_f64, f64::max)
        * 1.08;
    let n = profile.days.len().max(2);

    let mut clear_pts = Vec::with_capacity(n);
    let mut net_pts = Vec::with_capacity(n);
    for (i, d) in profile.days.iter().enumerate() {
        let x = plot.left() + (i as f32 / (n - 1) as f32) * plot.width();
        let yc = plot.bottom() - ((d.daily_mean_clear_w_m2 / max_w).clamp(0.0, 1.0) as f32) * plot.height();
        let yn = plot.bottom() - ((d.daily_mean_net_w_m2 / max_w).clamp(0.0, 1.0) as f32) * plot.height();
        clear_pts.push(Pos2::new(x, yc));
        net_pts.push(Pos2::new(x, yn));
    }

    // Highlight ring-shadow energy deficit area between Clear and Net curves
    for i in 0..n {
        if net_pts[i].y > clear_pts[i].y + 1.0 {
            p.line_segment(
                [clear_pts[i], net_pts[i]],
                Stroke::new(2.0, Color32::from_rgba_unmultiplied(220, 75, 65, 110)),
            );
        }
    }
    p.add(egui::Shape::line(
        clear_pts.clone(),
        Stroke::new(1.5, Color32::from_rgb(245, 206, 98)),
    ));
    p.add(egui::Shape::line(
        net_pts.clone(),
        Stroke::new(2.0, Color32::from_rgb(86, 212, 245)),
    ));

    let px = plot.left() + (cur_year_frac as f32).clamp(0.0, 1.0) * plot.width();
    p.line_segment(
        [Pos2::new(px, plot.top()), Pos2::new(px, plot.bottom())],
        Stroke::new(1.4, Color32::WHITE),
    );

    let font = egui::FontId::monospace(9.5);
    let col = Color32::from_rgb(160, 184, 214);
    p.text(
        Pos2::new(plot.left() - 4.0, plot.top()),
        egui::Align2::RIGHT_TOP,
        format!("{:.0}", max_w),
        font.clone(),
        col,
    );
    p.text(
        Pos2::new(plot.left() - 4.0, plot.bottom()),
        egui::Align2::RIGHT_BOTTOM,
        "0",
        font,
        col,
    );
    p.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_rgb(64, 84, 116)),
        egui::StrokeKind::Outside,
    );

    let mut scrubbed_yf = None;
    if let Some(pos) = resp.hover_pos() {
        if plot.contains(pos) && !profile.days.is_empty() {
            let fx = ((pos.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0);
            let idx = ((fx * (profile.days.len() - 1) as f32).round() as usize)
                .min(profile.days.len() - 1);
            let d = &profile.days[idx];
            p.line_segment(
                [Pos2::new(pos.x, plot.top()), Pos2::new(pos.x, plot.bottom())],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 130)),
            );
            p.circle_filled(clear_pts[idx], 3.2, Color32::from_rgb(245, 206, 98));
            p.circle_filled(net_pts[idx], 3.4, Color32::from_rgb(86, 212, 245));

            let loss_w = (d.daily_mean_clear_w_m2 - d.daily_mean_net_w_m2).max(0.0);
            resp.clone().on_hover_text(format!(
                "Day {:.0}/{:.0} ({})\nClear-Sky Mean: {:.1} W/m²\nNet Mean (w/ Rings): {:.1} W/m²\nRing-Shadow Loss: -{:.1} W/m² ({:.1}%)\nDaylight: {:.1}h",
                d.year_frac * year_len_d,
                year_len_d,
                season_label(d.year_frac),
                d.daily_mean_clear_w_m2,
                d.daily_mean_net_w_m2,
                loss_w,
                d.ring_shadow_loss_frac * 100.0,
                d.daylight_hours,
            ));
        }
    }
    if (resp.clicked() || resp.dragged()) && resp.interact_pointer_pos().is_some() {
        let pos = resp.interact_pointer_pos().unwrap();
        if plot.contains(pos) {
            scrubbed_yf = Some(((pos.x - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0) as f64);
        }
    }
    scrubbed_yf
}

fn draw_tectonics_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let full_w = ui.available_width().max(160.0);

    ui.label(RichText::new("Plate Tectonics Setup").strong());
    ui.horizontal(|ui| {
        ui.label("Seed:");
        ui.add(egui::DragValue::new(&mut world.plate_gen_cfg.seed));
        if ui.button("Random").clicked() {
            world.plate_gen_cfg.seed = world
                .plate_gen_cfg
                .seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                & 0xFFFF_FFFF;
        }
    });
    ui.add(egui::Slider::new(&mut world.plate_gen_cfg.plate_count, 4..=32).text("Plates"));
    ui.add(
        egui::Slider::new(&mut world.plate_gen_cfg.continental_plate_fraction, 0.15..=0.75)
            .text("Cont. Plates"),
    );
    ui.add(
        egui::Slider::new(&mut world.plate_gen_cfg.boundary_jaggedness, 0.0..=1.0)
            .text("Jaggedness"),
    );
    ui.add(egui::Slider::new(&mut world.plate_gen_cfg.hotspot_count, 0..=10).text("Hotspots"));
    ui.add(
        egui::Slider::new(&mut world.plate_gen_cfg.drift_speed_scale, 0.2..=2.5)
            .text("Drift Speed"),
    );

    ui.add_space(4.0);
    if ui
        .add(
            egui::Button::new(RichText::new("Generate Tectonic World From Scratch").strong())
                .min_size(Vec2::new(full_w, 26.0))
                .fill(Color32::from_rgb(38, 78, 128)),
        )
        .clicked()
    {
        *action = WorkbenchAction::RunPartitionPlates(true);
    }

    if ui
        .add(
            egui::Button::new(RichText::new("Fit Plates onto Current Terrain (Coast-Locked)").strong())
                .min_size(Vec2::new(full_w, 26.0))
                .fill(Color32::from_rgb(42, 96, 82)),
        )
        .clicked()
    {
        *action = WorkbenchAction::RunPartitionPlates(false);
    }

    // Standalone Geological Erosion Pass (usable even before initializing plates!)
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        if ui.button("Run Standalone Erosion Pass").clicked() {
            *action = WorkbenchAction::RunGeologicalErosion;
        }
        ui.checkbox(&mut world.show_plate_vectors, "Arrows & Plumes");
    });

    let Some(mut tec) = world.tectonics.take() else {
        ui.add_space(8.0);
        ui.label(
            RichText::new("Initialize plates above to unlock Geological Time Controls, Drift Simulation, Coastline-Locked Mountain Synthesis, and Drift GIF Export.")
                .size(11.5)
                .color(Color32::from_rgb(155, 178, 208)),
        );
        return;
    };

    // Quick overlay switcher for tectonic views
    ui.add_space(6.0);
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.label("View:");
        for (ov, short) in [
            (MapOverlay::Elevation, "Height"),
            (MapOverlay::TectonicPlates, "Plates"),
            (MapOverlay::CrustalAge, "Age (Ma)"),
            (MapOverlay::BoundaryStress, "Stress"),
        ] {
            if ui.selectable_label(world.overlay == ov, short).clicked() {
                world.overlay = ov;
                world.mark_dirty();
            }
        }
    });

    // Geological Time Controls Card
    ui.add_space(6.0);
    egui::Frame::NONE
        .fill(Color32::from_rgb(21, 29, 44))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 68, 98)))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("GEOLOGICAL TIME: {:.1} Ma", tec.time_ma))
                        .strong()
                        .size(13.0)
                        .color(Color32::from_rgb(160, 224, 195)),
                );
                ui.label(
                    RichText::new(format!(
                        "(Snap {}/{})",
                        tec.active_snapshot_idx + 1,
                        tec.snapshots.len()
                    ))
                    .size(11.0)
                    .color(Color32::from_rgb(145, 170, 200)),
                );
            });

            ui.horizontal_wrapped(|ui| {
                let play_lbl = if world.tectonic_playing {
                    "⏸ Pause"
                } else {
                    "▶ Play Drift"
                };
                if ui.button(play_lbl).clicked() {
                    world.tectonic_playing = !world.tectonic_playing;
                }
                if ui.button("+1 Step").clicked() {
                    *action = WorkbenchAction::RunStepTectonics(1);
                }
                if ui.button("+5 Steps").clicked() {
                    *action = WorkbenchAction::RunStepTectonics(5);
                }
            });

            ui.add(
                egui::Slider::new(&mut world.tectonic_speed_ma_per_s, 0.5..=25.0)
                    .text("Play Ma/s"),
            );
            ui.add(egui::Slider::new(&mut tec.sim_cfg.dt_ma, 0.5..=10.0).text("Step dt (Ma)"));

            // Timeline Snapshot Scrubber (rollback / scrub history!)
            if tec.snapshots.len() > 1 {
                let max_idx = tec.snapshots.len() - 1;
                let mut idx = tec.active_snapshot_idx.min(max_idx);
                ui.label("History Scrubber:");
                if ui.add(egui::Slider::new(&mut idx, 0..=max_idx)).changed() {
                    world.tectonic_playing = false;
                    if tec.restore_snapshot(idx, &world.mesh, &world.planet, &mut world.terrain) {
                        world.mark_dirty();
                    }
                }
            }

            // Tectonic Drift GIF Export
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("GIF FPS:");
                ui.add(egui::DragValue::new(&mut world.gif_opts.fps).range(2..=24));
                if ui
                    .add_enabled(
                        tec.snapshots.len() >= 2,
                        egui::Button::new("Export Drift GIF..."),
                    )
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name("tectonic_drift.gif")
                        .add_filter("Animated GIF", &["gif"])
                        .save_file()
                    {
                        let mesh_c = world.mesh.clone();
                        let planet_c = world.planet.clone();
                        let snaps_c = tec.snapshots.clone();
                        let gif_c = world.gif_opts.clone();
                        let n_frames = snaps_c.len();
                        *action = WorkbenchAction::RunIoJob(
                            format!("Exporting Tectonic Drift GIF ({n_frames} frames)..."),
                            Box::new(move || {
                                export_tectonic_drift_gif(
                                    &path, &mesh_c, &planet_c, &snaps_c, &gif_c,
                                )?;
                                Ok(IoJobResult::Message {
                                    msg: format!(
                                        "Exported {n_frames} frames to '{}'",
                                        path.display()
                                    ),
                                    clear_world_unsaved: false,
                                })
                            }),
                        );
                    }
                }
            });
        });

    // Coastline Lock & Tectonic Physics Controls
    ui.add_space(6.0);
    ui.separator();
    ui.label(RichText::new("Simulation Physics & Coastline Lock").strong());
    ui.add(
        egui::Slider::new(&mut tec.sim_cfg.coastline_lock, 0.0..=1.0)
            .text("Coastline Lock"),
    );
    let lock_hint = if tec.sim_cfg.coastline_lock >= 0.85 {
        "Locked: synthesizes mountains, trenches & ridges while keeping your exact coastlines."
    } else if tec.sim_cfg.coastline_lock <= 0.05 {
        "Free Drift: continents move, rift apart, collide & build volcanic island trails over Ma!"
    } else {
        "Partial Lock: blended slow continental drift with soft coastline retention."
    };
    ui.label(
        RichText::new(lock_hint)
            .size(11.0)
            .color(Color32::from_rgb(156, 184, 214)),
    );
    ui.checkbox(
        &mut tec.sim_cfg.autonomous_wilson_cycle,
        "Autonomous Wilson-Cycle Torque Balance (Slab Pull, Ridge Push, Back-Arcs)",
    )
    .on_hover_text(
        "Solves physical 3×3 spherical torque balance (basal drag, cold slab pull, ridge push, collision lock), opens back-arc seas behind old slabs, splits oversized ocean plates & captures microplates.",
    );

    ui.add(egui::Slider::new(&mut tec.sim_cfg.uplift_scale, 0.2..=2.5).text("Orogeny Uplift"));
    ui.add(egui::Slider::new(&mut tec.sim_cfg.isostasy_rate, 0.1..=1.0).text("Airy Isostasy"));
    ui.add(egui::Slider::new(&mut tec.sim_cfg.hotspot_scale, 0.0..=2.5).text("Hotspot Plumes"));
    ui.add(
        egui::Slider::new(&mut tec.sim_cfg.erosion.fluvial_strength, 0.0..=2.0)
            .text("Fluvial Erosion"),
    );
    ui.add(
        egui::Slider::new(&mut tec.sim_cfg.erosion.thermal_strength, 0.0..=1.0)
            .text("Thermal Diffusion"),
    );

    // Selected Plate Euler Pole Editor
    ui.add_space(6.0);
    ui.separator();
    ui.label(RichText::new("Plates (Click with 'Select Plate' or below)").strong());
    let mut kin_dirty = false;
    if let Some(sel_pid) = world.selected_plate_id {
        if let Some(pl) = tec.plates.iter_mut().find(|p| p.id == sel_pid) {
            egui::Frame::NONE
                .fill(Color32::from_rgb(24, 34, 52))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(format!("P{}:", pl.id));
                        ui.text_edit_singleline(&mut pl.name);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Crust:");
                        kin_dirty |= ui
                            .selectable_value(&mut pl.kind, PlateKind::Continental, "Continental")
                            .changed();
                        kin_dirty |= ui
                            .selectable_value(&mut pl.kind, PlateKind::Oceanic, "Oceanic")
                            .changed();
                    });
                    let mut az = pl.drift_azimuth_deg();
                    if ui
                        .add(egui::Slider::new(&mut az, 0.0..=360.0).text("Drift Azimuth (°)"))
                        .changed()
                    {
                        pl.set_drift_azimuth_deg(az);
                        kin_dirty = true;
                    }
                    let cm_yr = pl.speed_cm_per_yr(pl.seed_unit, world.planet.radius_km());
                    kin_dirty |= ui
                        .add(
                            egui::Slider::new(&mut pl.angular_speed_deg_per_ma, 0.0..=2.5)
                                .text(format!("°/Ma ({cm_yr:.1} cm/y)")),
                        )
                        .changed();
                    if ui.small_button("Reverse Direction (180°)").clicked() {
                        pl.set_drift_azimuth_deg((az + 180.0) % 360.0);
                        kin_dirty = true;
                    }
                });
        }
    }

    // Compact selectable list of plates
    let mut clicked_pid = None;
    for pl in &tec.plates {
        let is_sel = world.selected_plate_id == Some(pl.id);
        let spd = pl.speed_cm_per_yr(pl.seed_unit, world.planet.radius_km());
        let lbl = format!(
            "P{} {} ({}, {:.1} cm/yr)",
            pl.id,
            pl.name,
            pl.kind.label(),
            spd
        );
        ui.horizontal(|ui| {
            let (sw, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
            ui.painter().rect_filled(
                sw,
                CornerRadius::same(2),
                Color32::from_rgb(pl.color_rgb[0], pl.color_rgb[1], pl.color_rgb[2]),
            );
            if ui.selectable_label(is_sel, lbl).clicked() {
                clicked_pid = Some(pl.id);
            }
        });
    }
    if let Some(pid) = clicked_pid {
        world.selected_plate_id = if world.selected_plate_id == Some(pid) {
            None
        } else {
            Some(pid)
        };
        world.mark_dirty();
    }

    // Mantle Hotspots List
    ui.add_space(6.0);
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Mantle Hotspots").strong());
        if ui.small_button("+ Add Plume").clicked() {
            let idx = tec.hotspots.len() + 1;
            let ang = (idx as f64) * 1.1;
            tec.hotspots.push(MantleHotspot {
                name: format!("Mantle Plume {idx}"),
                enabled: true,
                pos_unit: DVec3::new(ang.cos(), 0.2 * ang.sin(), ang.sin()).normalize(),
                radius_km: (world.planet.diameter_km * 0.02).clamp(60.0, 600.0),
                uplift_m_per_ma: 850.0,
            });
        }
    });
    let mut rem_hs = None;
    for (idx, hs) in tec.hotspots.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.checkbox(&mut hs.enabled, "");
            ui.label(format!("{} (R={:.0} km)", hs.name, hs.radius_km));
            if ui.small_button("×").clicked() {
                rem_hs = Some(idx);
            }
        });
    }
    if let Some(i) = rem_hs {
        tec.hotspots.remove(i);
    }

    if kin_dirty {
        tec.refresh_kinematics(&world.mesh, &world.planet, &world.terrain);
        world.mark_dirty();
    }

    world.tectonics = Some(tec);
}

fn draw_planet_and_rings_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let full_w = ui.available_width().max(180.0);
    if ui
        .add(
            egui::Button::new(
                RichText::new("🌌  Open Full-Screen Star System Overview")
                    .strong()
                    .color(Color32::from_rgb(242, 250, 255)),
            )
            .min_size(Vec2::new(full_w, 28.0))
            .fill(Color32::from_rgb(38, 66, 114)),
        )
        .clicked()
    {
        *action = WorkbenchAction::OpenSystemOverview;
    }
    ui.add_space(6.0);

    // Star System & 2D Top-Down Orrery (Multi-Planet & Co-Orbital Manager)
    egui::CollapsingHeader::new(
        RichText::new("🪐 Star System & 2D Top-Down Orrery")
            .strong()
            .color(Color32::from_rgb(154, 214, 255)),
    )
    .id_salt("wb_star_system_hdr")
    .default_open(world.star_system.is_some())
    .show(ui, |ui| {
        if world.star_system.is_some() {
            let mut switch_body: Option<u32> = None;
            let mut err_msg: Option<String> = None;
            let mut sys_changed = false;
            let prev_sys_name = world
                .star_system
                .as_ref()
                .map(|s| s.name.clone())
                .unwrap_or_default();
            if let Some(ref mut sys) = world.star_system {
                sys_changed = draw_star_system_editor(
                    ui,
                    sys,
                    "wb_sys",
                    &mut switch_body,
                    &mut |e| err_msg = Some(e),
                );
            }
            let preset_swapped = world
                .star_system
                .as_ref()
                .is_some_and(|s| s.name != prev_sys_name);
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Sync Active Planet Orbit & Rings").clicked() || sys_changed {
                    if let Some(ref sys) = world.star_system {
                        let aid = sys.active_body_id;
                        world.orbit = sys.build_orbital_system_for_body(aid);
                        world.ring_dirty = true;
                        world.mark_solar_dirty();
                    }
                }
                if ui.small_button("Detach Star System").clicked() {
                    world.star_system = None;
                }
            });
            if let Some(tid) = switch_body {
                let res = if preset_swapped {
                    world.reload_star_system_active_body(tid)
                } else {
                    world.switch_active_system_body(tid)
                };
                match res {
                    Ok(msg) => *action = WorkbenchAction::SetStatus(msg, false),
                    Err(e) => *action = WorkbenchAction::SetStatus(e, true),
                }
            }
            if let Some(e) = err_msg {
                *action = WorkbenchAction::SetStatus(e, true);
            }
        } else {
            ui.label(
                RichText::new("Standalone planet mode. Attach a Star System to configure multiple stars, co-orbital pairs (like Decillon & Leiner), and switch between simulable worlds.")
                    .size(11.0)
                    .color(Color32::from_rgb(154, 180, 212)),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button("+ Attach Star System (Astride Preset)").clicked() {
                    let mut sys = StarSystem::from_preset(StarSystemPreset::AstrideBinary);
                    if let Some(b) = sys.body_mut(sys.active_body_id) {
                        b.name = world.planet.name.clone();
                        b.planet_params = world.planet.clone();
                    }
                    world.orbit = sys.build_orbital_system_for_body(sys.active_body_id);
                    world.star_system = Some(sys);
                    world.ring_dirty = true;
                    world.mark_solar_dirty();
                }
                if ui.button("+ Attach Sol-Like System").clicked() {
                    let mut sys = StarSystem::from_preset(StarSystemPreset::SolLike);
                    if let Some(b) = sys.body_mut(sys.active_body_id) {
                        b.name = world.planet.name.clone();
                        b.planet_params = world.planet.clone();
                    }
                    world.orbit = sys.build_orbital_system_for_body(sys.active_body_id);
                    world.star_system = Some(sys);
                    world.ring_dirty = true;
                    world.mark_solar_dirty();
                }
            });
        }
    });
    ui.add_space(6.0);
    ui.separator();

    ui.label(RichText::new("Planetary Presets, Composition & Dimensions").strong());
    let prev_diam = world.planet.diameter_km;
    let had_liq = world.planet.has_surface_liquid();
    let (mut dirty, applied_preset) = draw_planet_physics_editor(
        ui,
        &mut world.planet,
        "wb_planet",
        false,
        true,
    );
    if let Some(p) = applied_preset {
        world.apply_planet_preset(p);
        *action = WorkbenchAction::SetStatus(format!("Applied preset: {}", p.label()), false);
        dirty = true;
    }
    if had_liq != world.planet.has_surface_liquid() {
        if !world.planet.has_surface_liquid() {
            world.terrain.apply_dry_surface_mode();
        } else {
            world.terrain.classify_ocean_and_dry_depressions(
                &world.mesh,
                world.planet.sea_level_m as f32,
                world.planet.min_dry_land_m as f32,
            );
        }
        world.resegment_and_mark_dirty();
        dirty = true;
    }
    if (world.planet.diameter_km - prev_diam).abs() > 1e-3 {
        world.resegment_and_mark_dirty();
    }

    ui.add_space(6.0);
    ui.separator();
    ui.label(RichText::new("Altitude Bounds (Peaks, Dry Low & Sea Depth)").strong());
    let prev_sea_lvl = world.planet.sea_level_m;
    let prev_min_dry = world.planet.min_dry_land_m;
    let bounds_changed = draw_altitude_bounds_editor(ui, &mut world.planet);
    dirty |= bounds_changed;
    if bounds_changed
        && ((world.planet.sea_level_m - prev_sea_lvl).abs() > 1e-3
            || (world.planet.min_dry_land_m - prev_min_dry).abs() > 1e-3)
        && world.planet.has_surface_liquid()
        && !world.terrain.two_tone_mode
    {
        world.terrain.classify_ocean_and_dry_depressions(
            &world.mesh,
            world.planet.sea_level_m as f32,
            world.planet.min_dry_land_m as f32,
        );
        world.resegment_and_mark_dirty();
    }
    if dirty {
        if let Some(ref mut sys) = world.star_system {
            let aid = sys.active_body_id;
            if let Some(b) = sys.body_mut(aid) {
                b.planet_params = world.planet.clone();
                b.sync_body_from_planet_params();
            }
        }
    }

    ui.add_space(6.0);
    egui::Frame::NONE
        .fill(Color32::from_rgb(22, 30, 46))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.label(RichText::new("Derived Physics Telemetry").strong().size(12.0));
            ui.label(format!(
                "Scale Height: {:.2} km  |  Lapse: {:.2} °C/km (dry)",
                world.planet.scale_height_km(),
                world.planet.dry_lapse_rate_c_per_km()
            ));
            ui.label(format!(
                "Local Days/Yr: {:.1}  |  Area: {:.1}M km²",
                world.planet.local_days_per_year(),
                world.planet.surface_area_km2() / 1e6
            ));
            ui.label(
                RichText::new(world.planet.circulation_regime_summary())
                    .size(11.5)
                    .color(Color32::from_rgb(142, 220, 178)),
            );
        });

    ui.add_space(8.0);
    ui.separator();
    ui.label(RichText::new("Planetary Ring System").strong());
    let max_alt = world.planet.diameter_km * 3.5;
    let ring = world.ensure_primary_ring();
    let mut ring_changed = false;
    ring_changed |= ui.checkbox(&mut ring.enabled, "Enable Planetary Rings").changed();
    if ring.enabled {
        ring_changed |= ui
            .add(
                egui::Slider::new(&mut ring.inner_altitude_km, 200.0..=max_alt)
                    .logarithmic(true)
                    .text("Inner Alt (km)"),
            )
            .changed();
        ring_changed |= ui
            .add(
                egui::Slider::new(&mut ring.outer_altitude_km, 400.0..=(max_alt * 1.5))
                    .logarithmic(true)
                    .text("Outer Alt (km)"),
            )
            .changed();
        if ring.outer_altitude_km <= ring.inner_altitude_km + 100.0 {
            ring.outer_altitude_km = ring.inner_altitude_km + 100.0;
        }
        ring_changed |= ui
            .add(egui::Slider::new(&mut ring.inclination_deg, -89.0..=89.0).text("Tilt vs Eq. (°)"))
            .changed();
        ring_changed |= ui
            .add(egui::Slider::new(&mut ring.opacity_scale, 0.05..=2.5).text("Opacity"))
            .changed();

        ui.horizontal_wrapped(|ui| {
            ui.label("Frame:");
            for f in [
                RingReferenceFrame::EquatorialLocked,
                RingReferenceFrame::InertialLocked,
            ] {
                ring_changed |= ui.selectable_value(&mut ring.frame, f, f.label()).changed();
            }
        });

        ui.add_space(4.0);
        ui.label(
            RichText::new("Radial Ring Band Profile (drag to paint density/gaps):")
                .size(11.5)
                .color(Color32::from_rgb(175, 200, 232)),
        );
        let prof_w = ui.available_width().max(180.0);
        let (prof_rect, prof_resp) =
            ui.allocate_exact_size(Vec2::new(prof_w, 56.0), Sense::click_and_drag());
        let p = ui.painter_at(prof_rect);
        p.rect_filled(prof_rect, CornerRadius::same(4), Color32::from_rgb(11, 15, 24));

        let bins = ring.profile.optical_depth.len();
        if (prof_resp.dragged() || prof_resp.clicked())
            && prof_resp.interact_pointer_pos().is_some()
        {
            let pos = prof_resp.interact_pointer_pos().unwrap();
            let tx = ((pos.x - prof_rect.left()) / prof_rect.width()).clamp(0.0, 1.0);
            let ty = (1.0 - (pos.y - prof_rect.top()) / prof_rect.height()).clamp(0.0, 1.0);
            let center_bin =
                ((tx * (bins - 1) as f32).round() as isize).clamp(0, bins as isize - 1);
            let new_tau = ty * 3.0;
            for d in -2..=2 {
                let bi = center_bin + d;
                if bi >= 0 && bi < bins as isize {
                    let w = 1.0 - (d.abs() as f32) * 0.25;
                    let cur = ring.profile.optical_depth[bi as usize];
                    ring.profile.optical_depth[bi as usize] = cur * (1.0 - w) + new_tau * w;
                }
            }
            ring_changed = true;
        }

        let bar_w = prof_rect.width() / bins.max(1) as f32;
        for (i, &tau) in ring.profile.optical_depth.iter().enumerate() {
            let h_frac = (tau / 3.0).clamp(0.0, 1.0);
            let x0 = prof_rect.left() + i as f32 * bar_w;
            let bar = Rect::from_min_max(
                Pos2::new(x0, prof_rect.bottom() - h_frac * prof_rect.height()),
                Pos2::new(x0 + bar_w.max(1.0), prof_rect.bottom()),
            );
            let bright = (95.0 + 150.0 * h_frac) as u8;
            p.rect_filled(
                bar,
                0.0,
                Color32::from_rgb(
                    bright,
                    (bright as f32 * 0.93) as u8,
                    (bright as f32 * 0.80) as u8,
                ),
            );
        }
        p.rect_stroke(
            prof_rect,
            CornerRadius::same(4),
            Stroke::new(1.0, Color32::from_rgb(62, 82, 114)),
            egui::StrokeKind::Inside,
        );
    }

    if world.orbit.primary_ring().is_some_and(|r| r.enabled) {
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("ring_preset_cb")
                .width(150.0)
                .selected_text(world.ring_preset.label())
                .show_ui(ui, |ui| {
                    for rp in RingPreset::ALL {
                        ui.selectable_value(&mut world.ring_preset, rp, rp.label());
                    }
                });
            if ui.button("Auto-Gen Bands").clicked() {
                world.ring_seed = world.ring_seed.wrapping_add(13);
                let preset = world.ring_preset;
                let seed = world.ring_seed;
                world.ensure_primary_ring().profile = RingBandProfile::generate(preset, 128, seed);
                ring_changed = true;
            }
        });
        ring_changed |= ui
            .checkbox(
                &mut world.orbit.enable_ring_shine,
                "Reflected Ring-Shine (Night Side)",
            )
            .changed();
    }

    if ring_changed {
        world.ring_dirty = true;
        dirty = true;
    }

    ui.add_space(8.0);
    ui.separator();
    dirty |= draw_lights_and_occluders_editor(ui, &mut world.orbit, "wb");

    if dirty {
        world.mark_solar_dirty();
    }
}

fn draw_terrain_and_coast_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    // Use 0-min-width justified buttons so the resizable right panel can shrink freely!
    let full_w = 0.0_f32;

    collapsible_section(ui, "terrain_regen_sec", "Regenerate or Clear Canvas", true, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Blank Heightmap Ocean").clicked() {
                world.new_empty_canvas(false);
                *action = WorkbenchAction::SetStatus("Cleared to blank heightmap ocean".to_owned(), false);
            }
            if ui.button("Blank Two-Tone Canvas").clicked() {
                world.new_empty_canvas(true);
                *action = WorkbenchAction::SetStatus("Cleared to blank two-tone ocean".to_owned(), false);
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("Mode:");
            egui::ComboBox::from_id_salt("wb_scratch_mode_cb")
                .selected_text(world.scratch_cfg.mode.label())
                .show_ui(ui, |ui| {
                    for m in ScratchGenMode::ALL {
                        ui.selectable_value(&mut world.scratch_cfg.mode, m, m.label());
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label("Seed:");
            ui.add(egui::DragValue::new(&mut world.scratch_cfg.seed));
            if ui.button("Random").clicked() {
                world.scratch_cfg.seed = world
                    .scratch_cfg
                    .seed
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223);
            }
        });
        ui.add(egui::Slider::new(&mut world.scratch_cfg.land_fraction, 0.08..=0.85).text("Land %"));
        ui.add(egui::Slider::new(&mut world.scratch_cfg.continent_freq, 0.9..=5.0).text("Scale"));
        ui.add(
            egui::Slider::new(&mut world.scratch_cfg.mountain_ruggedness, 0.0..=1.0).text("Ruggedness"),
        );
        ui.add(
            egui::Slider::new(&mut world.scratch_cfg.archipelago_amount, 0.0..=1.0).text("Islands"),
        );
        ui.checkbox(
            &mut world.scratch_cfg.two_tone_only,
            "Generate as Two-Tone (no heightmap)",
        );

        if ui
            .add(
                egui::Button::new(RichText::new("Regenerate Planet").strong())
                    .min_size(Vec2::new(full_w, 28.0))
                    .fill(Color32::from_rgb(35, 76, 126)),
            )
            .clicked()
        {
            *action = WorkbenchAction::RunRegenerateTerrain;
        }

        ui.add_space(6.0);
        let mode_str = if world.terrain.two_tone_mode {
            "Active Mode: Two-Tone Landmask (Flat — No Heightmap)"
        } else {
            "Active Mode: Full 3D Elevation Heightmap"
        };
        ui.label(RichText::new(mode_str).color(Color32::from_rgb(225, 210, 145)));
        if world.terrain.two_tone_mode && ui.button("Convert Two-Tone → Sculptable Heightmap").clicked() {
            world.push_undo_snapshot();
            world.terrain.two_tone_mode = false;
            apply_shoreline_modifiers_to_elevation(
                &world.mesh,
                &world.planet,
                &mut world.terrain,
                world.coastline_opts.shoreline_zone_km,
            );
            world.resegment_and_mark_dirty();
            *action = WorkbenchAction::SetStatus(
                "Converted Two-Tone map into sculptable elevation field".to_owned(),
                false,
            );
        }
    });

    collapsible_section(
        ui,
        "terrain_relief_synth_sec",
        "Non-Tectonic Terrain Synthesis & Relief Biome Masks",
        true,
        |ui| {
            ui.label(
                RichText::new("Generate custom terrain directly on any Two-Tone landmass mask — automatically OR guided by painted height-biome masks (Mountains, Cliffs, Highlands, Lowlands, Hills, Flatlands, Rifts, Ridges, Trenches) — and optionally infer tectonics backwards!")
                    .size(11.0)
                    .color(Color32::from_rgb(154, 180, 210)),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button("🎨 Paint Relief Masks").clicked() {
                    world.brush.kind = BrushKind::PaintReliefMask;
                    world.overlay = MapOverlay::ReliefMasks;
                    world.mark_dirty();
                }
                if ui.button("Clear Relief Masks").clicked() {
                    world.push_undo_snapshot();
                    world.terrain.ensure_relief_mask_len();
                    world.terrain.relief_mask.fill(TerrainRegionKind::Auto);
                    world.mark_dirty();
                }
            });
            draw_relief_synth_controls(ui, &mut world.relief_synth_cfg, "wb_rel");
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("✦  Synthesize Geological Terrain (from Masks)")
                            .strong()
                            .color(Color32::from_rgb(245, 252, 255)),
                    )
                    .min_size(Vec2::new(full_w, 28.0))
                    .fill(Color32::from_rgb(42, 102, 76)),
                )
                .clicked()
            {
                *action = WorkbenchAction::RunReliefSynthesis;
            }
            if ui
                .add(
                    egui::Button::new(RichText::new("↺  Infer Backward Tectonics from Relief Masks").strong())
                        .min_size(Vec2::new(full_w, 26.0))
                        .fill(Color32::from_rgb(76, 56, 114)),
                )
                .clicked()
            {
                *action = WorkbenchAction::RunBackwardTectonics;
            }
        },
    );

    collapsible_section(
        ui,
        "terrain_coastline_sec",
        "Coastline Naturalizer & Shoreline Relief",
        false,
        |ui| {
            ui.checkbox(
                &mut world.coastline_opts.macro_smooth_enabled,
                "Macro Coastline Smoothing (fix blocky strokes)",
            );
            if world.coastline_opts.macro_smooth_enabled {
                ui.add(
                    egui::Slider::new(&mut world.coastline_opts.macro_smooth_iterations, 1..=16)
                        .text("Passes"),
                );
                ui.add(
                    egui::Slider::new(&mut world.coastline_opts.macro_smooth_strength, 0.1..=1.0)
                        .text("Strength"),
                );
            }

            ui.checkbox(
                &mut world.coastline_opts.fractal_detail_enabled,
                "Scale-Aware Fractal Bays & Headlands",
            );
            if world.coastline_opts.fractal_detail_enabled {
                ui.add(
                    egui::Slider::new(&mut world.coastline_opts.fractal_amplitude, 0.05..=1.0)
                        .text("Fractal Detail"),
                );
                ui.horizontal(|ui| {
                    ui.label("Fractal Seed:");
                    ui.add(egui::DragValue::new(&mut world.coastline_opts.fractal_seed));
                });
            }

            ui.checkbox(
                &mut world.coastline_opts.apply_shoreline_relief,
                "Sculpt Painted Shoreline Modifiers",
            );
            if world.coastline_opts.apply_shoreline_relief {
                ui.add(
                    egui::Slider::new(&mut world.coastline_opts.shoreline_zone_km, 40.0..=800.0)
                        .text("Coast Zone km"),
                );
            }

            ui.add_space(4.0);
            if ui
                .add(
                    egui::Button::new(RichText::new("Apply Coastline Processing Pass").strong())
                        .min_size(Vec2::new(full_w, 26.0))
                        .fill(Color32::from_rgb(42, 92, 86)),
                )
                .clicked()
            {
                *action = WorkbenchAction::RunCoastlineOps;
            }
        },
    );

    collapsible_section(
        ui,
        "terrain_landmasses_sec",
        "Landmasses & Continent Segmentation",
        false,
        |ui| {
            draw_landmasses_tab(ui, world);
        },
    );
}

fn draw_landmasses_tab(ui: &mut egui::Ui, world: &mut WorldState) {
    let land_pct = world.terrain.land_area_fraction(&world.mesh) * 100.0;
    ui.label(
        RichText::new(format!(
            "Detected Landmasses: {}  ({:.1}% Land / {:.1}% Ocean)",
            world.terrain.landmasses.len(),
            land_pct,
            100.0 - land_pct
        ))
        .strong(),
    );
    ui.label(
        RichText::new("Tip: Pick 'Select Landmass' in the left rail to click any continent/island directly.")
            .size(11.0)
            .color(Color32::from_rgb(155, 178, 205)),
    );

    if let Some(sel_id) = world.selected_landmass_id {
        if let Some(pos_idx) = world.terrain.landmasses.iter().position(|l| l.id == sel_id) {
            ui.add_space(6.0);
            egui::Frame::NONE
                .fill(Color32::from_rgb(24, 34, 52))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    let info = &mut world.terrain.landmasses[pos_idx];
                    ui.horizontal(|ui| {
                        ui.label("Name:");
                        ui.text_edit_singleline(&mut info.name);
                    });
                    ui.label(format!(
                        "Class: {}  |  Area: {:.0} km²  |  Cells: {}",
                        info.class.label(),
                        info.area_km2,
                        info.cell_count
                    ));
                    ui.label(format!(
                        "Mean Elev: {:.0} m  |  Peak: {:.0} m",
                        info.mean_elevation_m, info.max_elevation_m
                    ));
                });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Raise +400 m").clicked() {
                    world.push_undo_snapshot();
                    shift_landmass_elevation(
                        &mut world.terrain,
                        sel_id,
                        400.0,
                        world.planet.sea_level_m as f32,
                        world.planet.min_bathymetry_m as f32,
                        world.planet.max_elevation_m as f32,
                    );
                    world.resegment_and_mark_dirty();
                }
                if ui.button("Lower -400 m").clicked() {
                    world.push_undo_snapshot();
                    shift_landmass_elevation(
                        &mut world.terrain,
                        sel_id,
                        -400.0,
                        world.planet.sea_level_m as f32,
                        world.planet.min_bathymetry_m as f32,
                        world.planet.max_elevation_m as f32,
                    );
                    world.resegment_and_mark_dirty();
                }
                if ui.button("Keep Only This").clicked() {
                    world.push_undo_snapshot();
                    keep_only_landmass(&mut world.terrain, sel_id, world.planet.sea_level_m as f32);
                    world.resegment_and_mark_dirty();
                }
                if ui.button("Erase Landmass").clicked() {
                    world.push_undo_snapshot();
                    erase_landmass(&mut world.terrain, sel_id, world.planet.sea_level_m as f32);
                    world.selected_landmass_id = None;
                    world.resegment_and_mark_dirty();
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Tag Coast:");
                for sm in ShorelineModifier::ALL {
                    if ui
                        .small_button(sm.label().split(' ').next().unwrap_or(""))
                        .clicked()
                    {
                        world.push_undo_snapshot();
                        apply_shoreline_to_landmass(&world.mesh, &mut world.terrain, sel_id, sm);
                        world.overlay = MapOverlay::ShorelineModifiers;
                        world.mark_dirty();
                    }
                }
            });
        }
    }

    ui.add_space(6.0);
    ui.separator();

    let mut clicked_id = None;
    for lm in world.terrain.landmasses.iter().take(64) {
        let is_sel = world.selected_landmass_id == Some(lm.id);
        let row_label = format!(
            "#{} {} ({}) — {:.0} km²",
            lm.id,
            lm.name,
            lm.class.label(),
            lm.area_km2
        );
        if ui.selectable_label(is_sel, row_label).clicked() {
            clicked_id = Some(lm.id);
        }
    }
    if let Some(id) = clicked_id {
        world.selected_landmass_id = if world.selected_landmass_id == Some(id) {
            None
        } else {
            Some(id)
        };
        world.mark_dirty();
    }
}

fn draw_import_export_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    let full_w = ui.available_width().max(160.0);

    ui.label(RichText::new("Import Map (Heightmap or Two-Tone)").strong());
    let mut err_msg: Option<String> = None;
    draw_map_import_controls(
        ui,
        &world.planet,
        &mut world.import_path,
        &mut world.import_info,
        &mut world.grayscale_confirmed,
        &mut world.import_opts,
        "wb_imp",
        &mut |e| err_msg = Some(e),
    );
    if let Some(e) = err_msg {
        *action = WorkbenchAction::SetStatus(e, true);
    }

    let can_import = world.import_path.is_some()
        && (!matches!(world.import_opts.kind, MapImportKind::Heightmap { .. })
            || world.grayscale_confirmed);
    ui.add_space(4.0);
    if ui
        .add_enabled(
            can_import,
            egui::Button::new(RichText::new("Apply Imported Map onto Planet").strong())
                .min_size(Vec2::new(full_w, 26.0))
                .fill(Color32::from_rgb(42, 82, 130)),
        )
        .clicked()
    {
        if let Some(path) = world.import_path.clone() {
            let mesh_c = world.mesh.clone();
            let planet_c = world.planet.clone();
            let opts_c = world.import_opts.clone();
            *action = WorkbenchAction::RunIoJob(
                "Importing Map onto Planet...".to_owned(),
                Box::new(move || {
                    let (terrain, rep) =
                        import_map_to_terrain(&path, &mesh_c, &planet_c, &opts_c)?;
                    Ok(IoJobResult::ImportedTerrain {
                        terrain,
                        status: format!(
                            "Imported {}×{} ({} mode, {} landmasses, {:.1}% land)",
                            rep.src_width,
                            rep.src_height,
                            if rep.two_tone_mode { "Two-Tone" } else { "Heightmap" },
                            rep.landmass_count,
                            rep.land_fraction * 100.0
                        ),
                    })
                }),
            );
        }
    }

    ui.add_space(12.0);
    ui.separator();
    ui.label(RichText::new("Export Heightmap & Maps").strong());

    egui::ComboBox::from_label("Heightmap Resolution")
        .selected_text(world.export_opts.resolution.label())
        .show_ui(ui, |ui| {
            for r in ExportResolution::ALL {
                ui.selectable_value(&mut world.export_opts.resolution, r, r.label());
            }
        });
    egui::ComboBox::from_label("Heightmap Format")
        .selected_text(world.export_opts.format.label())
        .show_ui(ui, |ui| {
            for f in HeightmapFormat::ALL {
                ui.selectable_value(&mut world.export_opts.format, f, f.label());
            }
        });
    ui.checkbox(
        &mut world.export_opts.include_bathymetry,
        "Include Ocean Bathymetry (uncheck = clamp sea to 0)",
    );

    if ui
        .add(
            egui::Button::new(RichText::new("Export Heightmap").strong())
                .min_size(Vec2::new(full_w, 26.0))
                .fill(Color32::from_rgb(46, 98, 72)),
        )
        .clicked()
    {
        let ext = world.export_opts.format.extension();
        let default_name = format!("heightmap.{ext}");
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("Heightmap", &[ext])
            .save_file()
        {
            let mesh_c = world.mesh.clone();
            let planet_c = world.planet.clone();
            let terrain_c = world.terrain.clone();
            let opts_c = world.export_opts.clone();
            let fmt_lbl = opts_c.format.label();
            *action = WorkbenchAction::RunIoJob(
                format!("Exporting Heightmap ({fmt_lbl})..."),
                Box::new(move || {
                    export_heightmap(&path, &mesh_c, &planet_c, &terrain_c, &opts_c)?;
                    Ok(IoJobResult::Message {
                        msg: format!("Exported heightmap to '{}'", path.display()),
                        clear_world_unsaved: false,
                    })
                }),
            );
        }
    }

    ui.add_space(8.0);
    ui.label(RichText::new("Auxiliary Map Exports").strong().size(12.0));
    egui::ComboBox::from_label("Map Resolution")
        .selected_text(world.aux_export_res.label())
        .show_ui(ui, |ui| {
            for r in ExportResolution::ALL {
                ui.selectable_value(&mut world.aux_export_res, r, r.label());
            }
        });
    ui.add(egui::Slider::new(&mut world.normal_exaggeration, 1.0..=20.0).text("Normal Strength"));

    ui.horizontal_wrapped(|ui| {
        if ui.button("Shaded Color PNG").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planet_shaded.png")
                .add_filter("PNG", &["png"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let planet_c = world.planet.clone();
                let terrain_c = world.terrain.clone();
                let res_c = world.aux_export_res;
                *action = WorkbenchAction::RunIoJob(
                    "Exporting Shaded Color PNG...".to_owned(),
                    Box::new(move || {
                        export_shaded_color_png(&path, &mesh_c, &planet_c, &terrain_c, res_c)?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported shaded map '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui.button("Landmask PNG").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planet_landmask.png")
                .add_filter("PNG", &["png"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let terrain_c = world.terrain.clone();
                let res_c = world.aux_export_res;
                *action = WorkbenchAction::RunIoJob(
                    "Exporting Landmask PNG...".to_owned(),
                    Box::new(move || {
                        export_landmask_png(&path, &mesh_c, &terrain_c, res_c)?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported landmask '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui.button("Normal Map PNG").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planet_normal.png")
                .add_filter("PNG", &["png"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let planet_c = world.planet.clone();
                let terrain_c = world.terrain.clone();
                let res_c = world.aux_export_res;
                let exag = world.normal_exaggeration;
                *action = WorkbenchAction::RunIoJob(
                    "Exporting Normal Map PNG...".to_owned(),
                    Box::new(move || {
                        export_normal_map_png(&path, &mesh_c, &planet_c, &terrain_c, res_c, exag)?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported normal map '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui.button("Shoreline Mask PNG").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planet_shoreline.png")
                .add_filter("PNG", &["png"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let terrain_c = world.terrain.clone();
                let res_c = world.aux_export_res;
                *action = WorkbenchAction::RunIoJob(
                    "Exporting Shoreline Mask PNG...".to_owned(),
                    Box::new(move || {
                        export_shoreline_mask_png(&path, &mesh_c, &terrain_c, res_c)?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported shoreline mask '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui
            .add_enabled(world.biome_map.is_some(), egui::Button::new("Biomes PNG"))
            .clicked()
        {
            if let Some(ref bm) = world.biome_map {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("planet_biomes.png")
                    .add_filter("PNG", &["png"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let bm_c = bm.clone();
                    let custom_b = world.climate_cfg.custom_biomes.clone();
                    let pal = world.biome_palette;
                    let res_c = world.aux_export_res;
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Biomes PNG...".to_owned(),
                        Box::new(move || {
                            export_biomes_png(&path, &mesh_c, &bm_c, &custom_b, pal, res_c)?;
                            Ok(IoJobResult::Message {
                                msg: format!("Exported biome map '{}'", path.display()),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
        if ui
            .add_enabled(world.hydrology.is_some(), egui::Button::new("Rivers & Lakes PNG"))
            .clicked()
        {
            if let Some(ref hy) = world.hydrology {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("planet_rivers_lakes.png")
                    .add_filter("PNG", &["png"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let terrain_c = world.terrain.clone();
                    let hy_c = hy.clone();
                    let res_c = world.aux_export_res;
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Rivers & Lakes PNG...".to_owned(),
                        Box::new(move || {
                            export_rivers_and_lakes_png(&path, &mesh_c, &terrain_c, &hy_c, res_c)?;
                            Ok(IoJobResult::Message {
                                msg: format!("Exported rivers & lakes '{}'", path.display()),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
        if ui
            .add_enabled(world.hydrology.is_some(), egui::Button::new("Rainfall Basins PNG"))
            .clicked()
        {
            if let Some(ref hy) = world.hydrology {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("planet_basins.png")
                    .add_filter("PNG", &["png"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let terrain_c = world.terrain.clone();
                    let hy_c = hy.clone();
                    let res_c = world.aux_export_res;
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Rainfall Basins PNG...".to_owned(),
                        Box::new(move || {
                            export_rainfall_basins_png(&path, &mesh_c, &terrain_c, &hy_c, res_c)?;
                            Ok(IoJobResult::Message {
                                msg: format!("Exported rainfall basins '{}'", path.display()),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
        if ui
            .add_enabled(world.cryosphere.is_some(), egui::Button::new("Cryosphere / Ice PNG"))
            .clicked()
        {
            if let Some(ref cr) = world.cryosphere {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("planet_cryosphere.png")
                    .add_filter("PNG", &["png"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let terrain_c = world.terrain.clone();
                    let cr_c = cr.clone();
                    let res_c = world.aux_export_res;
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Cryosphere / Ice PNG...".to_owned(),
                        Box::new(move || {
                            export_cryosphere_png(&path, &mesh_c, &terrain_c, &cr_c, res_c)?;
                            Ok(IoJobResult::Message {
                                msg: format!("Exported cryosphere map '{}'", path.display()),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
    });

    // Milestone 6: Astride Weather Exchange (`.awx` Equirectangular & `.awxm` Geodesic Mesh)
    ui.add_space(10.0);
    ui.separator();
    ui.label(
        RichText::new("Weather Behavior Export (.awx / .awxm)")
            .strong()
            .size(12.5)
            .color(Color32::from_rgb(138, 224, 255)),
    );
    ui.label(
        RichText::new("Exports compressed f16 climate cubes, static maps, Markov live-weather parameters & forced-source recipes for game engines and Astride.")
            .size(10.5)
            .color(Color32::from_rgb(154, 178, 206)),
    );
    egui::ComboBox::from_id_salt("awx_eq_res_cb")
        .selected_text(world.awx_export_opts.equirect_res.label())
        .show_ui(ui, |ui| {
            for r in AwxEquirectResolution::ALL {
                ui.selectable_value(&mut world.awx_export_opts.equirect_res, r, r.label());
            }
        });
    ui.horizontal(|ui| {
        ui.label("Frame Stride:");
        ui.add(egui::DragValue::new(&mut world.awx_export_opts.frame_stride).range(1..=64));
        ui.label("Storm Persist (d):");
        ui.add(
            egui::DragValue::new(&mut world.awx_export_opts.markov_params.synoptic_persistence_days)
                .range(0.5..=14.0)
                .speed(0.1),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled(
            world.geology.is_some(),
            egui::Checkbox::new(
                &mut world.awx_export_opts.include_geology,
                "Include Geology & Minerals (all 15 + districts)",
            ),
        );
        ui.add_enabled(
            world.food.is_some(),
            egui::Checkbox::new(
                &mut world.awx_export_opts.include_food,
                "Include Soils, Food & Population",
            ),
        );
    });
    let has_clim = world.climate.is_some();
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                has_clim,
                egui::Button::new(RichText::new("Export .awx (Equirectangular)").strong())
                    .fill(Color32::from_rgb(38, 86, 128)),
            )
            .clicked()
        {
            if let Some(ref clim) = world.climate {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name(format!("{}.awx", world.planet.name.to_lowercase().replace(' ', "_")))
                    .add_filter("Astride Weather Exchange (.awx)", &["awx"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let planet_c = world.planet.clone();
                    let orbit_c = world.orbit.clone();
                    let terrain_c = world.terrain.clone();
                    let clim_c = clim.clone();
                    let cfg_c = world.climate_cfg.clone();
                    let hy_c = world.hydrology.clone();
                    let cr_c = world.cryosphere.clone();
                    let bm_c = world.biome_map.clone();
                    let geo_c = world.geology.clone();
                    let food_c = world.food.clone();
                    let opts_c = world.awx_export_opts.clone();
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Equirectangular Weather (.awx)...".to_owned(),
                        Box::new(move || {
                            export_awx_equirect(
                                &path,
                                &mesh_c,
                                &planet_c,
                                &orbit_c,
                                &terrain_c,
                                &clim_c,
                                &cfg_c,
                                hy_c.as_ref(),
                                cr_c.as_ref(),
                                bm_c.as_ref(),
                                geo_c.as_ref(),
                                food_c.as_ref(),
                                &opts_c,
                            )?;
                            Ok(IoJobResult::Message {
                                msg: format!(
                                    "Exported equirectangular .awx to '{}'",
                                    path.display()
                                ),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
        if ui
            .add_enabled(
                has_clim,
                egui::Button::new(RichText::new("Export .awxm (Geodesic Mesh)").strong())
                    .fill(Color32::from_rgb(56, 76, 134)),
            )
            .clicked()
        {
            if let Some(ref clim) = world.climate {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name(format!("{}.awxm", world.planet.name.to_lowercase().replace(' ', "_")))
                    .add_filter("Astride Geodesic Weather (.awxm)", &["awxm"])
                    .save_file()
                {
                    let mesh_c = world.mesh.clone();
                    let planet_c = world.planet.clone();
                    let orbit_c = world.orbit.clone();
                    let terrain_c = world.terrain.clone();
                    let clim_c = clim.clone();
                    let cfg_c = world.climate_cfg.clone();
                    let hy_c = world.hydrology.clone();
                    let cr_c = world.cryosphere.clone();
                    let bm_c = world.biome_map.clone();
                    let geo_c = world.geology.clone();
                    let food_c = world.food.clone();
                    let opts_c = world.awx_export_opts.clone();
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Geodesic Weather (.awxm)...".to_owned(),
                        Box::new(move || {
                            export_awxm_geodesic(
                                &path,
                                &mesh_c,
                                &planet_c,
                                &orbit_c,
                                &terrain_c,
                                &clim_c,
                                &cfg_c,
                                hy_c.as_ref(),
                                cr_c.as_ref(),
                                bm_c.as_ref(),
                                geo_c.as_ref(),
                                food_c.as_ref(),
                                &opts_c,
                            )?;
                            Ok(IoJobResult::Message {
                                msg: format!("Exported geodesic .awxm to '{}'", path.display()),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
    });

    // Live Weather Sandbox moved to standalone Tab `8. Live Weather`
    // Milestone 6: Vector Maps (SVG & GeoJSON) + Planetary Almanac JSON & Weather Stations CSV
    ui.add_space(10.0);
    ui.separator();
    ui.label(
        RichText::new("Vector Maps (SVG / GeoJSON) & Planetary Almanac")
            .strong()
            .size(12.0),
    );
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut world.vector_export_opts.include_coastlines, "Coastlines");
        ui.checkbox(&mut world.vector_export_opts.include_rivers, "Rivers");
        ui.checkbox(&mut world.vector_export_opts.include_basins, "Basins");
        ui.checkbox(&mut world.vector_export_opts.include_plates, "Plates");
    });
    ui.horizontal(|ui| {
        ui.label("Min River Strahler:");
        ui.add(egui::DragValue::new(&mut world.vector_export_opts.min_river_strahler).range(1..=6));
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Export SVG Vectors").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planet_vectors.svg")
                .add_filter("SVG Vector Map", &["svg"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let terrain_c = world.terrain.clone();
                let tec_c = world.tectonics.clone();
                let hy_c = world.hydrology.clone();
                let opts_c = world.vector_export_opts.clone();
                *action = WorkbenchAction::RunIoJob(
                    "Exporting SVG Vector Map...".to_owned(),
                    Box::new(move || {
                        export_vectors_svg(
                            &path,
                            &mesh_c,
                            &terrain_c,
                            tec_c.as_ref(),
                            hy_c.as_ref(),
                            &opts_c,
                        )?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported SVG vectors to '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui.button("Export GeoJSON").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planet_vectors.geojson")
                .add_filter("GeoJSON FeatureCollection", &["geojson", "json"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let terrain_c = world.terrain.clone();
                let tec_c = world.tectonics.clone();
                let hy_c = world.hydrology.clone();
                let opts_c = world.vector_export_opts.clone();
                *action = WorkbenchAction::RunIoJob(
                    "Exporting GeoJSON Vectors...".to_owned(),
                    Box::new(move || {
                        export_vectors_geojson(
                            &path,
                            &mesh_c,
                            &terrain_c,
                            tec_c.as_ref(),
                            hy_c.as_ref(),
                            &opts_c,
                        )?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported GeoJSON to '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui.button("Planetary Almanac JSON").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("planetary_almanac.json")
                .add_filter("JSON Almanac", &["json"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let planet_c = world.planet.clone();
                let orbit_c = world.orbit.clone();
                let terrain_c = world.terrain.clone();
                let tec_c = world.tectonics.clone();
                let clim_c = world.annual_climate.as_ref().or(world.climate.as_ref()).cloned();
                let hy_c = world.hydrology.clone();
                let cr_c = world.cryosphere.clone();
                let bm_c = world.biome_map.clone();
                let cfg_c = world.climate_cfg.clone();
                let st_c = world.stations.clone();
                *action = WorkbenchAction::RunIoJob(
                    "Exporting Planetary Almanac JSON...".to_owned(),
                    Box::new(move || {
                        export_planetary_almanac_json(
                            &path,
                            &mesh_c,
                            &planet_c,
                            &orbit_c,
                            &terrain_c,
                            tec_c.as_ref(),
                            clim_c.as_ref(),
                            hy_c.as_ref(),
                            cr_c.as_ref(),
                            bm_c.as_ref(),
                            &cfg_c,
                            &st_c,
                        )?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported Planetary Almanac to '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
        if ui.button("Weather Stations CSV").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("weather_stations.csv")
                .add_filter("CSV Spreadsheet", &["csv"])
                .save_file()
            {
                let mesh_c = world.mesh.clone();
                let planet_c = world.planet.clone();
                let orbit_c = world.orbit.clone();
                let terrain_c = world.terrain.clone();
                let clim_c = world.annual_climate.as_ref().or(world.climate.as_ref()).cloned();
                let bm_c = world.biome_map.clone();
                let cfg_c = world.climate_cfg.clone();
                let st_c = world.stations.clone();
                *action = WorkbenchAction::RunIoJob(
                    "Exporting Weather Stations CSV...".to_owned(),
                    Box::new(move || {
                        export_weather_stations_csv(
                            &path,
                            &mesh_c,
                            &planet_c,
                            &orbit_c,
                            &terrain_c,
                            clim_c.as_ref(),
                            bm_c.as_ref(),
                            &cfg_c,
                            &st_c,
                        )?;
                        Ok(IoJobResult::Message {
                            msg: format!("Exported Weather Stations CSV to '{}'", path.display()),
                            clear_world_unsaved: false,
                        })
                    }),
                );
            }
        }
    });

    // Milestone 7: Surface Geology, Deposits & Food / Habitability Exports + Folder Packs
    ui.add_space(10.0);
    ui.separator();
    ui.label(
        RichText::new("Geology, Minerals & Food Exports (Single Asset & Folder Packs)")
            .strong()
            .size(12.5)
            .color(Color32::from_rgb(174, 232, 198)),
    );
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Single-Map Style:").size(11.0));
        ui.selectable_value(
            &mut world.export_map_style,
            MapExportStyle::ColoredVisual,
            "Colored Visual (RGB)",
        );
        ui.selectable_value(
            &mut world.export_map_style,
            MapExportStyle::RawDataMask,
            "Raw Data Mask (8-bit)",
        );
    });

    let has_geo = world.geology.is_some();
    let has_food = world.food.as_ref().is_some_and(|f| f.is_water_world);

    match world.export_map_style {
        MapExportStyle::ColoredVisual => {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(has_geo, egui::Button::new("Geology Rocks PNG"))
                    .clicked()
                {
                    if let Some(ref geo) = world.geology {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name("planet_geology.png")
                            .add_filter("PNG", &["png"])
                            .save_file()
                        {
                            let mesh_c = world.mesh.clone();
                            let terrain_c = world.terrain.clone();
                            let geo_c = geo.clone();
                            let res_c = world.aux_export_res;
                            *action = WorkbenchAction::RunIoJob(
                                "Exporting Surface Geology PNG...".to_owned(),
                                Box::new(move || {
                                    export_geology_png(&path, &mesh_c, &terrain_c, &geo_c, res_c)?;
                                    Ok(IoJobResult::Message {
                                        msg: format!("Exported surface geology to '{}'", path.display()),
                                        clear_world_unsaved: false,
                                    })
                                }),
                            );
                        }
                    }
                }
                if ui
                    .add_enabled(has_geo, egui::Button::new("Resources PNG (Active View)"))
                    .clicked()
                {
                    if let Some(ref geo) = world.geology {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name("planet_resources.png")
                            .add_filter("PNG", &["png"])
                            .save_file()
                        {
                            let mesh_c = world.mesh.clone();
                            let terrain_c = world.terrain.clone();
                            let geo_c = geo.clone();
                            let mode_c = world.resource_view_mode;
                            let res_c = world.aux_export_res;
                            *action = WorkbenchAction::RunIoJob(
                                "Exporting Mineral Resources PNG...".to_owned(),
                                Box::new(move || {
                                    export_resources_png(
                                        &path, &mesh_c, &terrain_c, &geo_c, mode_c, res_c,
                                    )?;
                                    Ok(IoJobResult::Message {
                                        msg: format!("Exported mineral resources to '{}'", path.display()),
                                        clear_world_unsaved: false,
                                    })
                                }),
                            );
                        }
                    }
                }
                for (btn_lbl, fname, layer) in [
                    ("Soil PNG", "planet_soil.png", FoodExportLayer::SoilFertility),
                    ("Farmland PNG", "planet_farmland.png", FoodExportLayer::Farmland),
                    ("Staples PNG", "planet_staples.png", FoodExportLayer::Staples),
                    ("Lifestyles PNG", "planet_lifestyles.png", FoodExportLayer::Lifestyles),
                    ("Population PNG", "planet_population.png", FoodExportLayer::Population),
                ] {
                    if ui.add_enabled(has_food, egui::Button::new(btn_lbl)).clicked() {
                        if let Some(ref fd) = world.food {
                            if let Some(path) = rfd::FileDialog::new()
                                .set_file_name(fname)
                                .add_filter("PNG", &["png"])
                                .save_file()
                            {
                                let mesh_c = world.mesh.clone();
                                let terrain_c = world.terrain.clone();
                                let fd_c = fd.clone();
                                let res_c = world.aux_export_res;
                                *action = WorkbenchAction::RunIoJob(
                                    format!("Exporting {btn_lbl}..."),
                                    Box::new(move || {
                                        export_food_map_png(
                                            &path, &mesh_c, &terrain_c, &fd_c, layer, res_c,
                                        )?;
                                        Ok(IoJobResult::Message {
                                            msg: format!("Exported {btn_lbl} to '{}'", path.display()),
                                            clear_world_unsaved: false,
                                        })
                                    }),
                                );
                            }
                        }
                    }
                }
            });
        }
        MapExportStyle::RawDataMask => {
            ui.label(
                RichText::new("8-bit grayscale maps for shaders & engines (categorical IDs or 0–255 normalized values).")
                    .size(10.0)
                    .color(Color32::from_rgb(154, 178, 206)),
            );
            ui.horizontal_wrapped(|ui| {
                for (lbl, layer) in [
                    ("Rock ID", GeologyMaskLayer::RockClassId),
                    ("Hardness", GeologyMaskLayer::RockHardness),
                    ("Solubility", GeologyMaskLayer::RockSolubility),
                    ("Bronze Pot.", GeologyMaskLayer::BronzePotential),
                    ("Iron Pot.", GeologyMaskLayer::IronPotential),
                    ("Fuel Pot.", GeologyMaskLayer::FuelPotential),
                ] {
                    if ui.add_enabled(has_geo, egui::Button::new(lbl)).clicked() {
                        if let Some(ref geo) = world.geology {
                            let fname = format!("{}.png", layer.file_stem());
                            if let Some(path) = rfd::FileDialog::new()
                                .set_file_name(&fname)
                                .add_filter("8-bit Grayscale PNG", &["png"])
                                .save_file()
                            {
                                let mesh_c = world.mesh.clone();
                                let geo_c = geo.clone();
                                let res_c = world.aux_export_res;
                                *action = WorkbenchAction::RunIoJob(
                                    format!("Exporting {lbl} Mask..."),
                                    Box::new(move || {
                                        export_geology_mask_png(&path, &mesh_c, &geo_c, layer, res_c)?;
                                        Ok(IoJobResult::Message {
                                            msg: format!("Exported {lbl} mask to '{}'", path.display()),
                                            clear_world_unsaved: false,
                                        })
                                    }),
                                );
                            }
                        }
                    }
                }
            });
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("export_single_res_mask_cb")
                    .selected_text(world.export_single_resource.label())
                    .show_ui(ui, |ui| {
                        for rk in ResourceKind::ALL {
                            ui.selectable_value(&mut world.export_single_resource, rk, rk.label());
                        }
                    });
                if ui
                    .add_enabled(has_geo, egui::Button::new("Export Resource Mask"))
                    .clicked()
                {
                    if let Some(ref geo) = world.geology {
                        let layer = GeologyMaskLayer::SingleResource(world.export_single_resource);
                        let fname = format!("{}.png", layer.file_stem());
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name(&fname)
                            .add_filter("8-bit Grayscale PNG", &["png"])
                            .save_file()
                        {
                            let mesh_c = world.mesh.clone();
                            let geo_c = geo.clone();
                            let res_c = world.aux_export_res;
                            *action = WorkbenchAction::RunIoJob(
                                format!("Exporting {} Mask...", world.export_single_resource.label()),
                                Box::new(move || {
                                    export_geology_mask_png(&path, &mesh_c, &geo_c, layer, res_c)?;
                                    Ok(IoJobResult::Message {
                                        msg: format!("Exported resource mask to '{}'", path.display()),
                                        clear_world_unsaved: false,
                                    })
                                }),
                            );
                        }
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                for (lbl, layer) in [
                    ("Soil ID", FoodMaskLayer::SoilKindId),
                    ("Soil Fert.", FoodMaskLayer::SoilFertility),
                    ("Farmland", FoodMaskLayer::FarmlandSuitability),
                    ("Grow Mo.", FoodMaskLayer::GrowingMonths),
                    ("Harvests", FoodMaskLayer::HarvestsPerYear),
                    ("Staple ID", FoodMaskLayer::StapleKindId),
                    ("Lifestyle ID", FoodMaskLayer::LifestyleKindId),
                    ("Pop. (Log)", FoodMaskLayer::PopulationDensityLog),
                ] {
                    if ui.add_enabled(has_food, egui::Button::new(lbl)).clicked() {
                        if let Some(ref fd) = world.food {
                            let fname = format!("{}.png", layer.file_stem());
                            if let Some(path) = rfd::FileDialog::new()
                                .set_file_name(&fname)
                                .add_filter("8-bit Grayscale PNG", &["png"])
                                .save_file()
                            {
                                let mesh_c = world.mesh.clone();
                                let terrain_c = world.terrain.clone();
                                let fd_c = fd.clone();
                                let res_c = world.aux_export_res;
                                *action = WorkbenchAction::RunIoJob(
                                    format!("Exporting {lbl} Mask..."),
                                    Box::new(move || {
                                        export_food_mask_png(
                                            &path, &mesh_c, &terrain_c, &fd_c, layer, res_c,
                                        )?;
                                        Ok(IoJobResult::Message {
                                            msg: format!("Exported {lbl} mask to '{}'", path.display()),
                                            clear_world_unsaved: false,
                                        })
                                    }),
                                );
                            }
                        }
                    }
                }
            });
        }
    }

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(has_geo, egui::Button::new("Districts CSV"))
            .clicked()
        {
            if let Some(ref geo) = world.geology {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("mineral_districts.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file()
                {
                    let geo_c = geo.clone();
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Mineral Districts CSV...".to_owned(),
                        Box::new(move || {
                            export_mineral_districts_csv(&path, &geo_c)?;
                            Ok(IoJobResult::Message {
                                msg: format!(
                                    "Exported mineral districts CSV to '{}'",
                                    path.display()
                                ),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
        if ui
            .add_enabled(has_geo, egui::Button::new("Districts GeoJSON"))
            .clicked()
        {
            if let Some(ref geo) = world.geology {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("mineral_districts.geojson")
                    .add_filter("GeoJSON", &["geojson", "json"])
                    .save_file()
                {
                    let geo_c = geo.clone();
                    *action = WorkbenchAction::RunIoJob(
                        "Exporting Mineral Districts GeoJSON...".to_owned(),
                        Box::new(move || {
                            export_mineral_districts_geojson(&path, &geo_c)?;
                            Ok(IoJobResult::Message {
                                msg: format!(
                                    "Exported mineral districts GeoJSON to '{}'",
                                    path.display()
                                ),
                                clear_world_unsaved: false,
                            })
                        }),
                    );
                }
            }
        }
    });

    ui.add_space(6.0);
    egui::Frame::NONE
        .fill(Color32::from_rgb(18, 28, 34))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(7))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 92, 86)))
        .show(ui, |ui| {
            ui.label(
                RichText::new("📦 One-Click Folder Pack Exports")
                    .strong()
                    .size(11.5)
                    .color(Color32::from_rgb(154, 242, 206)),
            );
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut world.pack_include_colored, "Colored Visual PNGs");
                ui.checkbox(
                    &mut world.pack_include_masks,
                    "Raw 8-bit Masks (incl. all 15 resources)",
                );
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        (has_geo || has_food)
                            && (world.pack_include_colored || world.pack_include_masks),
                        egui::Button::new(RichText::new("Export Geology & Food Pack...").strong())
                            .fill(Color32::from_rgb(38, 102, 78)),
                    )
                    .clicked()
                {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let mesh_c = world.mesh.clone();
                        let terrain_c = world.terrain.clone();
                        let geo_c = world.geology.clone();
                        let fd_c = world.food.clone();
                        let res_c = world.aux_export_res;
                        let inc_col = world.pack_include_colored;
                        let inc_msk = world.pack_include_masks;
                        *action = WorkbenchAction::RunIoJob(
                            "Exporting Geology & Food Folder Pack...".to_owned(),
                            Box::new(move || {
                                let count = export_geology_food_pack(
                                    &dir,
                                    &mesh_c,
                                    &terrain_c,
                                    geo_c.as_ref(),
                                    fd_c.as_ref(),
                                    res_c,
                                    inc_col,
                                    inc_msk,
                                )?;
                                Ok(IoJobResult::Message {
                                    msg: format!(
                                        "Exported Geology & Food Pack ({count} files) to '{}'",
                                        dir.display()
                                    ),
                                    clear_world_unsaved: false,
                                })
                            }),
                        );
                    }
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("🌍 Export Full World Pack...").strong())
                            .fill(Color32::from_rgb(44, 84, 126)),
                    )
                    .clicked()
                {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let mesh_c = world.mesh.clone();
                        let planet_c = world.planet.clone();
                        let terrain_c = world.terrain.clone();
                        let hy_c = world.hydrology.clone();
                        let cr_c = world.cryosphere.clone();
                        let bm_c = world.biome_map.clone();
                        let custom_b = world.climate_cfg.custom_biomes.clone();
                        let pal_c = world.biome_palette;
                        let geo_c = world.geology.clone();
                        let fd_c = world.food.clone();
                        let res_c = world.aux_export_res;
                        let inc_col = world.pack_include_colored;
                        let inc_msk = world.pack_include_masks;
                        *action = WorkbenchAction::RunIoJob(
                            "Exporting Full World Map Pack...".to_owned(),
                            Box::new(move || {
                                let count = export_full_world_pack(
                                    &dir,
                                    &mesh_c,
                                    &planet_c,
                                    &terrain_c,
                                    hy_c.as_ref(),
                                    cr_c.as_ref(),
                                    bm_c.as_ref(),
                                    &custom_b,
                                    pal_c,
                                    geo_c.as_ref(),
                                    fd_c.as_ref(),
                                    res_c,
                                    inc_col,
                                    inc_msk,
                                )?;
                                Ok(IoJobResult::Message {
                                    msg: format!(
                                        "Exported Full World Pack ({count} files) to '{}'",
                                        dir.display()
                                    ),
                                    clear_world_unsaved: false,
                                })
                            }),
                        );
                    }
                }
            });
        });
}

fn draw_live_weather_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    info_section(ui, "LIVE WEATHER SANDBOX & .AWX / .AWXM ARCHIVE TESTER", |ui| {
        ui.label(
            RichText::new("Load any exported .awx or .awxm file (or use your active climate sim) to preview real-time AWX radar fronts, diurnal heat waves, merging cyclones, gusts, and station forecasts.")
                .size(10.5)
                .color(Color32::from_rgb(154, 178, 206)),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .add(
                    egui::Button::new(RichText::new("📂 Load & Test .awx / .awxm").strong())
                        .fill(Color32::from_rgb(34, 96, 86)),
                )
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Astride Weather Exchange (.awx, .awxm)", &["awx", "awxm"])
                    .pick_file()
                {
                    match AwxWeatherRuntime::load(&path) {
                        Ok(rt) => {
                            let start_d = rt.manifest.sim_start_day;
                            let name = rt.manifest.planet_name.clone();
                            let frames = rt.manifest.keyframe_sim_days.len();
                            world.live_awx_runtime = Some(Arc::new(rt));
                            world.live_awx_path = Some(path.clone());
                            world.live_awx_sim_day = start_d;
                            world.reset_live_storm_cache();
                            world.overlay = MapOverlay::LiveWeatherAwx;
                            world.mark_dirty();
                            *action = WorkbenchAction::SetStatus(
                                format!("Loaded AWX archive '{name}' ({frames} frames) into Live Weather Sandbox"),
                                false,
                            );
                        }
                        Err(e) => *action = WorkbenchAction::SetStatus(e, true),
                    }
                }
            }
            if world.live_awx_runtime.is_some() && ui.button("Unload File").clicked() {
                world.live_awx_runtime = None;
                world.live_awx_path = None;
                world.reset_live_storm_cache();
                world.mark_dirty();
                *action = WorkbenchAction::SetStatus(
                    "Switched Live Weather Sandbox back to active simulation".to_owned(),
                    false,
                );
            }
        });

        if let Some(ref rt) = world.live_awx_runtime {
            let m = &rt.manifest;
            let grid_str = match m.grid {
                AwxGridSpec::Equirectangular { width, height } => {
                    format!("AWX1 Equirect {width}×{height}")
                }
                AwxGridSpec::GeodesicMesh { level, cell_count } => {
                    format!("AWXM Geodesic L{level} ({cell_count} cells)")
                }
            };
            ui.add_space(4.0);
            egui::Frame::NONE
                .fill(Color32::from_rgb(16, 28, 36))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::same(6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(46, 98, 92)))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!("📦 {}  •  {grid_str}", m.planet_name))
                            .strong()
                            .size(11.5)
                            .color(Color32::from_rgb(154, 246, 214)),
                    );
                    if let Some(ref p) = world.live_awx_path {
                        if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                            ui.label(
                                RichText::new(fname)
                                    .monospace()
                                    .size(10.0)
                                    .color(Color32::from_rgb(142, 174, 198)),
                            );
                        }
                    }
                    ui.label(
                        RichText::new(format!(
                            "D={:.0} km • g={:.2} m/s² • Day {:.1}h • Yr {:.1}d • {} frames\nMean Air {:+.1}°C • SST {:+.1}°C • Precip {:.0} mm/yr\nForcings: {} drafts, {} jets, {} swirls, {} thermal\nOptional Layers: Geology={} ({} districts) • Food={}",
                            m.diameter_km,
                            m.gravity_ms2,
                            m.day_length_hours,
                            m.year_length_earth_days,
                            m.keyframe_sim_days.len(),
                            m.global_mean_temp_c,
                            m.global_mean_sst_c,
                            m.global_mean_precip_mm_yr,
                            m.forcing_recipes.vertical_zones.len(),
                            m.forcing_recipes.jet_streams.len(),
                            m.forcing_recipes.swirl_vortices.len(),
                            m.forcing_recipes.temp_sources.len(),
                            if rt.has_geology() { "Yes" } else { "No" },
                            m.mineral_districts.len(),
                            if rt.has_food() { "Yes" } else { "No" },
                        ))
                        .size(10.5)
                        .color(Color32::from_rgb(198, 224, 238)),
                    );
                });
        }
    });

    let can_live = world.live_awx_runtime.is_some() || world.climate.is_some();
    if !can_live {
        info_section(ui, "LIVE WEATHER CONTROLS", |ui| {
            ui.label(
                RichText::new("Simulate Climate & Weather (Tab 5) or load an exported .awx / .awxm file above to drive Live Weather.")
                    .size(11.0)
                    .color(Color32::from_rgb(192, 208, 228)),
            );
            if ui.small_button("Go to 5. Climate & Weather →").clicked() {
                world.active_tab = InspectorTab::Climate;
            }
        });
        return;
    }

    let day_h = world
        .live_awx_runtime
        .as_ref()
        .map(|r| r.manifest.day_length_hours)
        .unwrap_or(world.planet.day_length_hours)
        .max(1.0);
    let yr_days = world
        .live_awx_runtime
        .as_ref()
        .map(|r| r.manifest.year_length_earth_days)
        .unwrap_or(world.planet.year_length_earth_days)
        .max(1.0);

    info_section(ui, "LIVE WEATHER CLOCK & RADAR MODES", |ui| {
        ui.horizontal_wrapped(|ui| {
            let play_lbl = if world.live_awx_playing {
                "⏸ Pause Live Clock"
            } else {
                "▶ Play Live Clock"
            };
            if ui.toggle_value(&mut world.live_awx_playing, play_lbl).clicked()
                && world.live_awx_playing
            {
                world.weather_playing = false;
                world.orbit_playing = false;
                world.overlay = MapOverlay::LiveWeatherAwx;
                world.mark_dirty();
            }
            if ui.button("👁 View Live Map").clicked() {
                world.overlay = MapOverlay::LiveWeatherAwx;
                world.mark_dirty();
            }
            if ui.button("🎲 Re-Roll Seed").clicked() {
                world.live_weather_seed = world.live_weather_seed.wrapping_add(137);
                world.mark_dirty();
            }
        });

        ui.horizontal_wrapped(|ui| {
            for m in LiveAwxMapMode::ALL {
                if ui
                    .selectable_value(&mut world.live_awx_mode, m, m.label())
                    .changed()
                {
                    world.overlay = MapOverlay::LiveWeatherAwx;
                    world.mark_dirty();
                }
            }
        });

        ui.add(
            egui::Slider::new(&mut world.live_awx_speed_hrs_per_sec, 0.5..=48.0)
                .logarithmic(true)
                .text("Clock Speed (hr/s)"),
        );
        if ui
            .add(egui::Slider::new(&mut world.live_awx_sim_day, 0.0..=yr_days).text("Live Day"))
            .changed()
        {
            world.preview_year_frac = (world.live_awx_sim_day / yr_days).rem_euclid(1.0);
            world.mark_dirty();
        }
        let mut utc_hr = world.preview_day_frac * day_h;
        if ui
            .add(egui::Slider::new(&mut utc_hr, 0.0..=day_h).text("UTC Hour"))
            .changed()
        {
            world.preview_day_frac = (utc_hr / day_h).rem_euclid(1.0);
            world.mark_dirty();
        }
        if world.live_awx_runtime.is_none() {
            if ui
                .add(
                    egui::Slider::new(
                        &mut world.awx_export_opts.markov_params.storm_activity,
                        0.0..=2.0,
                    )
                    .text("Storm & Merger Activity"),
                )
                .on_hover_text(
                    "Controls dynamic Tropical Cyclone, Frontal Cyclone & Fujiwhara storm merger intensity",
                )
                .changed()
            {
                world.mark_dirty();
            }
        }
        ui.checkbox(
            &mut world.show_live_storm_markers,
            "Show Storm Tracks & Merger Badges on Map",
        );
    });

    // Active Storms & Fujiwhara Mergers Tracker
    world.refresh_live_storm_snapshot();
    let storm_snap = world.live_storm_snapshot.clone();
    if !storm_snap.storms.is_empty() {
        info_section(ui, "ACTIVE CYCLONES & MERGING STORMS", |ui| {
            let n_trop = storm_snap
                .storms
                .iter()
                .filter(|s| s.kind == AwxStormKind::TropicalCyclone)
                .count();
            let n_ext = storm_snap
                .storms
                .iter()
                .filter(|s| s.kind == AwxStormKind::ExtratropicalCyclone)
                .count();
            let n_merged = storm_snap.storms.iter().filter(|s| s.merge_count > 0).count();
            ui.label(
                RichText::new(format!(
                    "{} total • {} Trop • {} Frontal • {} Merged (click to inspect):",
                    storm_snap.storms.len(),
                    n_trop,
                    n_ext,
                    n_merged
                ))
                .size(10.5)
                .color(Color32::from_rgb(252, 206, 128)),
            );
            let mut jump_storm: Option<DVec3> = None;
            for st in storm_snap.storms.iter().take(12) {
                let m_tag = if st.merge_count > 0 {
                    format!(" [×{}]", st.merge_count + 1)
                } else {
                    String::new()
                };
                let row = format!(
                    "{} {:<14} {:4.0}hPa {:4.0}m/s {:+4.0}°,{:+5.0}°{}",
                    st.kind.short_icon(),
                    st.name,
                    st.central_pressure_hpa,
                    st.max_wind_ms,
                    st.lat_deg,
                    st.lon_deg,
                    m_tag
                );
                let col = if st.merge_count > 0 {
                    Color32::from_rgb(255, 224, 130)
                } else if st.kind == AwxStormKind::TropicalCyclone {
                    Color32::from_rgb(255, 162, 132)
                } else {
                    Color32::from_rgb(172, 220, 255)
                };
                if ui
                    .selectable_label(false, RichText::new(row).monospace().size(10.0).color(col))
                    .on_hover_text(format!(
                        "{} • Radius {:.0} km • Age {:.1}d • Click to inspect",
                        st.category_label(),
                        st.radius_km,
                        st.age_days
                    ))
                    .clicked()
                {
                    jump_storm = Some(st.unit);
                }
            }
            if let Some(u) = jump_storm {
                world.inspected_unit = Some(u);
                world.overlay = MapOverlay::LiveWeatherAwx;
                world.active_tab = InspectorTab::PointInfo;
                world.mark_dirty();
            }
        });
    }

    if !world.stations.is_empty() {
        info_section(ui, "LIVE STATION WEATHER BOARD", |ui| {
            let rt_opt = world.live_awx_runtime.clone();
            let clim_opt = world.climate.clone();
            let cur_day = world.live_awx_sim_day;
            let utc_now = world.preview_day_frac * day_h;
            let seed = world.live_weather_seed;
            let mut jump_to: Option<DVec3> = None;

            for st in &world.stations {
                let (lat_deg, lon_deg) = st.lat_lon_deg();
                let local_hr = (utc_now + (lon_deg / 360.0) * day_h).rem_euclid(day_h);
                let w = if let Some(ref rt) = rt_opt {
                    rt.sample_live_weather_with_storms(
                        Some(&storm_snap),
                        lat_deg,
                        lon_deg,
                        cur_day,
                        local_hr,
                        seed,
                    )
                } else if let Some(ref c) = clim_opt {
                    AwxWeatherRuntime::sample_live_from_annual_with_storms(
                        &world.planet,
                        c,
                        &world.climate_cfg,
                        &world.awx_export_opts.markov_params,
                        Some(&storm_snap),
                        lat_deg,
                        lon_deg,
                        cur_day,
                        local_hr,
                        seed,
                    )
                } else {
                    continue;
                };
                let short_name = st.name.split(" (").next().unwrap_or(&st.name);
                let row_txt = format!(
                    "{} {:<12} {:+5.1}°C  {:4.1}m/s  {:.1}mm/h  {}",
                    w.icon, short_name, w.temp_c, w.wind_speed_ms, w.precip_mm_hr, w.condition
                );
                if ui
                    .selectable_label(false, RichText::new(row_txt).monospace().size(10.0))
                    .clicked()
                {
                    jump_to = Some(st.pos_unit);
                }
            }
            if let Some(u) = jump_to {
                world.inspected_unit = Some(u);
                world.active_tab = InspectorTab::PointInfo;
            }
        });
    }
}

fn draw_geology_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    // ── 1. SURFACE GEOLOGY, COMPOSITION & RESOURCE DEPOSITS ──
    info_section(ui, "SURFACE GEOLOGY & MINERAL DEPOSITS", |ui| {
        let full_w = 0.0_f32;
        ui.horizontal(|ui| {
            ui.label("Seed:");
            ui.add(egui::DragValue::new(&mut world.geology_cfg.seed));
            if ui.small_button("🎲").clicked() {
                world.geology_cfg.seed = world
                    .geology_cfg
                    .seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
            }
        });
        ui.add(
            egui::Slider::new(&mut world.geology_cfg.deposit_richness_scale, 0.4..=2.0)
                .text("Deposit Richness"),
        );
        ui.add(
            egui::Slider::new(&mut world.geology_cfg.placer_reach_km, 15.0..=250.0)
                .text("River Placer Reach (km)"),
        );
        ui.add_space(4.0);
        draw_stale_stage_warning(ui, world, PipelineStage::Geology);
        if ui
            .add(
                egui::Button::new(
                    RichText::new("⛰  Solve Surface Geology & Deposits")
                        .strong()
                        .color(Color32::from_rgb(245, 252, 255)),
                )
                .min_size(Vec2::new(full_w, 28.0))
                .fill(Color32::from_rgb(56, 86, 128)),
            )
            .clicked()
        {
            *action = WorkbenchAction::RunGeology;
        }
        ui.add_space(4.0);
        if ui
            .add(
                egui::Button::new(
                    RichText::new("▶  Run Geology → Food (Full Pipeline)")
                        .strong()
                        .color(Color32::from_rgb(240, 255, 248)),
                )
                .min_size(Vec2::new(full_w, 26.0))
                .fill(Color32::from_rgb(26, 98, 86))
                .stroke(Stroke::new(1.0, Color32::from_rgb(86, 212, 188))),
            )
            .on_hover_text("Runs the entire physical chain from here forward: Surface Geology → Climate → Hydrology → Cryosphere → Biomes → Placer Refresh → Food.")
            .clicked()
        {
            *action = WorkbenchAction::SimulatePipelineFromGeology;
        }

        ui.add_space(6.0);
        ui.add(
            egui::Slider::new(&mut world.geology_cfg.lithology_feedback_strength, 0.0..=1.5)
                .text("Lithology Relief Strength"),
        )
        .on_hover_text(
            "Hard rock (granite/basalt/sandstone) stands proud as ridges; soft shale & wet karst limestone erode deeper.",
        );
        if ui
            .add(
                egui::Button::new("⚡ Apply Lithology-to-Terrain Feedback (Undoable)")
                    .min_size(Vec2::new(full_w, 24.0)),
            )
            .clicked()
        {
            *action = WorkbenchAction::RunLithologyFeedback;
        }

        if world.geology.is_some() {
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_label(world.overlay == MapOverlay::SurfaceGeology, "Bedrock Rocks")
                    .clicked()
                {
                    world.overlay = MapOverlay::SurfaceGeology;
                    world.mark_dirty();
                }
                if ui
                    .selectable_label(
                        world.overlay == MapOverlay::MineralResources,
                        "Mineral Deposits",
                    )
                    .clicked()
                {
                    world.overlay = MapOverlay::MineralResources;
                    world.mark_dirty();
                }
            });

            ui.add_space(4.0);
            let cur_lbl = world.resource_view_mode.label();
            let mut changed_mode = false;
            egui::ComboBox::from_id_salt("geo_res_mode_cb")
                .width((full_w - 8.0).max(150.0))
                .selected_text(cur_lbl)
                .show_ui(ui, |ui| {
                    for age in TechAge::ALL {
                        if ui
                            .selectable_value(
                                &mut world.resource_view_mode,
                                ResourceViewMode::ByTechAge(age),
                                age.label(),
                            )
                            .changed()
                        {
                            changed_mode = true;
                        }
                    }
                    ui.separator();
                    for pot in [
                        ResourceViewMode::BronzePotential,
                        ResourceViewMode::IronPotential,
                        ResourceViewMode::FuelPotential,
                    ] {
                        if ui
                            .selectable_value(&mut world.resource_view_mode, pot, pot.label())
                            .changed()
                        {
                            changed_mode = true;
                        }
                    }
                    ui.separator();
                    for rk in ResourceKind::ALL {
                        let m = ResourceViewMode::SingleResource(rk);
                        if ui
                            .selectable_value(&mut world.resource_view_mode, m, m.label())
                            .changed()
                        {
                            changed_mode = true;
                        }
                    }
                });
            if changed_mode {
                world.overlay = MapOverlay::MineralResources;
                world.mark_dirty();
            }
        }

        if let Some(ref geo) = world.geology {
            ui.add_space(6.0);
            ui.label(
                RichText::new("Exposed Land Rock Composition:")
                    .size(11.5)
                    .color(Color32::from_rgb(174, 206, 238)),
            );
            for &(rc, pct) in geo.rock_coverage.iter().take(6) {
                let c = rc.map_rgb();
                ui.horizontal(|ui| {
                    let (sw, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().rect_filled(
                        sw,
                        CornerRadius::same(2),
                        Color32::from_rgb(c[0], c[1], c[2]),
                    );
                    ui.label(RichText::new(format!("{:.1}%  {}", pct, rc.label())).size(11.0));
                });
            }

            if !geo.districts.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("Notable Mineral Districts ({}):", geo.districts.len()))
                        .size(11.5)
                        .color(Color32::from_rgb(248, 212, 128)),
                );
                for d in geo.districts.iter().take(8) {
                    let c = d.resource.map_rgb();
                    ui.horizontal_wrapped(|ui| {
                        let (sw, _) = ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover());
                        ui.painter().rect_filled(
                            sw,
                            CornerRadius::same(4),
                            Color32::from_rgb(c[0], c[1], c[2]),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{} ({:+.0}°, {:+.0}°) — {:.0}%",
                                d.name,
                                d.lat_deg,
                                d.lon_deg,
                                d.peak_richness * 100.0
                            ))
                            .size(10.5),
                        );
                    });
                }
            }
        }
    });
}

fn draw_food_tab(
    ui: &mut egui::Ui,
    world: &mut WorldState,
    action: &mut WorkbenchAction,
) {
    // ── SOILS, FARMLAND, STAPLES, LIFESTYLES & CARRYING CAPACITY ──
    info_section(ui, "SOILS, FOOD, LIFESTYLES & POPULATION", |ui| {
        let full_w = 0.0_f32;
        let yr_days = world.planet.year_length_earth_days;
        let yr_scale = (yr_days / 365.25) as f32;
        ui.label(
            RichText::new(format!(
                "Planet Year: {:.1} Earth days ({:.2}× Earth yr — harvest cycles auto-scaled)",
                yr_days, yr_scale
            ))
            .size(11.0)
            .color(Color32::from_rgb(164, 208, 238)),
        );

        ui.add_space(4.0);
        ui.label(RichText::new("Agricultural Techniques (live toggle):").size(11.5).strong());
        let mut tech_changed = false;
        ui.horizontal_wrapped(|ui| {
            tech_changed |= ui
                .checkbox(&mut world.food_cfg.tech.flood_farming, "Flood Farming")
                .changed();
            tech_changed |= ui
                .checkbox(&mut world.food_cfg.tech.canals, "Irrigation Canals")
                .changed();
            tech_changed |= ui
                .checkbox(&mut world.food_cfg.tech.terraces, "Hill Terraces")
                .changed();
            tech_changed |= ui
                .checkbox(&mut world.food_cfg.tech.raised_fields, "Raised Fields / Drains")
                .changed();
        });
        tech_changed |= ui
            .checkbox(
                &mut world.food_cfg.include_fishing,
                "Include Coastal & River Fishing (Gathering)",
            )
            .changed();
        tech_changed |= ui
            .checkbox(
                &mut world.food_cfg.fallow_cycles,
                "Ruthenberg Fallow Cycles (realistic tropical soils)",
            )
            .changed();

        if tech_changed && world.food.is_some() {
            *action = WorkbenchAction::RunFood;
        }

        ui.add_space(4.0);
        draw_stale_stage_warning(ui, world, PipelineStage::Food);
        if ui
            .add(
                egui::Button::new(
                    RichText::new("🌾  Solve Soils, Staples & Population")
                        .strong()
                        .color(Color32::from_rgb(245, 252, 255)),
                )
                .min_size(Vec2::new(full_w, 28.0))
                .fill(Color32::from_rgb(42, 108, 76)),
            )
            .clicked()
        {
            *action = WorkbenchAction::RunFood;
        }

        let food_ready = world
            .food
            .as_ref()
            .is_some_and(|f| f.unavailable_reason.is_none());
        if food_ready {
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                for (ov, lbl) in [
                    (MapOverlay::SoilFertility, "Soil"),
                    (MapOverlay::FarmlandSuitability, "Farmland"),
                    (MapOverlay::StapleFoods, "Staples"),
                    (MapOverlay::PrimaryLifestyles, "Lifestyles"),
                    (MapOverlay::PopulationCapacity, "Population"),
                ] {
                    if ui.selectable_label(world.overlay == ov, lbl).clicked() {
                        world.overlay = ov;
                        world.mark_dirty();
                    }
                }
            });
        }

        if let Some(ref fd) = world.food {
            if let Some(ref reason) = fd.unavailable_reason {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("⚠ {reason}"))
                        .size(11.5)
                        .color(Color32::from_rgb(248, 198, 108)),
                );
            } else {
                ui.add_space(6.0);
                let pop_fmt = |v: f64| -> String {
                    if v >= 1_000_000_000.0 {
                        format!("{:.2}B", v / 1_000_000_000.0)
                    } else if v >= 1_000_000.0 {
                        format!("{:.1}M", v / 1_000_000.0)
                    } else if v >= 1_000.0 {
                        format!("{:.1}K", v / 1_000.0)
                    } else {
                        format!("{:.0}", v)
                    }
                };
                stat_row(ui, "Pre-Industrial Capacity:", pop_fmt(fd.total_people));
                stat_row(
                    ui,
                    "Arable Land / Mean Soil:",
                    format!(
                        "{:.1}%  •  {:.0}% fertility",
                        fd.arable_land_fraction * 100.0,
                        fd.mean_soil_fertility * 100.0
                    ),
                );
                stat_row(
                    ui,
                    "Farming / Herding / Gather:",
                    format!(
                        "{} / {} / {}",
                        pop_fmt(fd.people_by_lifestyle[LifestyleKind::Farming as usize]),
                        pop_fmt(fd.people_by_lifestyle[LifestyleKind::Herding as usize]),
                        pop_fmt(fd.people_by_lifestyle[LifestyleKind::Gathering as usize]),
                    ),
                );
            }
        }
    });
}

fn draw_bottom_bar(ui: &mut egui::Ui, world: &mut WorldState, status_msg: &str, status_err: bool) {
    ui.horizontal(|ui| {
        let yr_days = world.planet.year_length_earth_days.max(1.0);
        let day_len_h = world.planet.day_length_hours.max(0.5);
        let day_len_earth = (day_len_h / 24.0).max(1.0 / 24.0);
        let clim_opt = world.climate.clone();
        let has_weather = clim_opt.is_some();
        let live_awx_active = world.overlay == MapOverlay::LiveWeatherAwx
            && (world.live_awx_runtime.is_some() || has_weather);
        let is_window_sim = clim_opt.as_ref().is_some_and(|c| !c.is_periodic_full_year);

        // Unified Play/Pause button: drives Live AWX clock on Live Weather overlay, else Weather playback, else Orbital playback!
        let playing_now = if live_awx_active {
            world.live_awx_playing
        } else if has_weather {
            world.weather_playing
        } else {
            world.orbit_playing
        };
        let play_txt = if playing_now {
            if live_awx_active { "⏸ Live" } else { "⏸ Pause" }
        } else if live_awx_active {
            "▶ Live"
        } else if has_weather {
            "▶ Play"
        } else {
            "▶ Orbit"
        };
        if ui.button(play_txt).clicked() {
            if live_awx_active {
                world.live_awx_playing = !world.live_awx_playing;
                if world.live_awx_playing {
                    world.weather_playing = false;
                    world.orbit_playing = false;
                    if let Some(ref c) = clim_opt {
                        if world.live_awx_runtime.is_none() {
                            world.live_awx_sim_day = c.day_at_phase(world.preview_year_frac);
                        }
                    }
                }
            } else if has_weather {
                world.weather_playing = !world.weather_playing;
                if world.weather_playing {
                    world.orbit_playing = false;
                    world.live_awx_playing = false;
                }
            } else {
                world.orbit_playing = !world.orbit_playing;
                if world.orbit_playing {
                    world.weather_playing = false;
                    world.live_awx_playing = false;
                }
            }
        }

        let mut time_changed = false;

        if let Some(ref clim) = clim_opt {
            let n_fr = clim.frame_count();
            if n_fr > 1 {
                let (i0, _, ft) = clim.keyframe_blend(world.preview_year_frac);
                if ui.small_button("◀").on_hover_text("Previous simulated frame").clicked() {
                    world.weather_playing = false;
                    let prev = if ft > 0.02 {
                        i0
                    } else if clim.is_periodic_full_year {
                        (i0 + n_fr - 1) % n_fr
                    } else {
                        i0.saturating_sub(1)
                    };
                    world.preview_year_frac = clim.frame_phase_01(prev);
                    time_changed = true;
                }
                if ui.small_button("▶").on_hover_text("Next simulated frame").clicked() {
                    world.weather_playing = false;
                    let next = if clim.is_periodic_full_year {
                        (i0 + 1) % n_fr
                    } else {
                        (i0 + 1).min(n_fr - 1)
                    };
                    world.preview_year_frac = clim.frame_phase_01(next);
                    time_changed = true;
                }
            }

            if is_window_sim {
                // Unified Partial / Extended Multi-Year / Mixed-Interval Timeline Scrubber!
                let s0 = clim.sim_start_day;
                let s1 = clim.sim_end_day.max(s0 + 1.0 / 96.0);
                let span = s1 - s0;
                let mut cur_day = clim.day_at_phase(world.preview_year_frac);
                ui.label(
                    RichText::new("Sim:")
                        .size(11.5)
                        .color(Color32::from_rgb(245, 208, 128)),
                );
                let resp = ui.add(
                    egui::Slider::new(&mut cur_day, s0..=s1).show_value(false),
                );
                if resp.changed() {
                    world.weather_playing = false;
                    world.preview_year_frac = ((cur_day - s0) / span).clamp(0.0, 1.0);
                    if clim.config.interval.is_subdaily() {
                        world.preview_day_frac = (cur_day / day_len_earth).rem_euclid(1.0);
                    }
                    time_changed = true;
                }
                let yr_num = (cur_day / yr_days).floor() as i64 + 1;
                let doy = cur_day.rem_euclid(yr_days);
                let clk_h = (cur_day / day_len_earth).rem_euclid(1.0) * day_len_h;
                let clk_min = (clk_h * 60.0).round() as u32;
                let hh = clk_min / 60;
                let mm = clk_min % 60;
                let lbl = if clim.config.interval.is_subdaily() {
                    format!("Y{yr_num} D{doy:.1} {hh:02}:{mm:02} [{s0:.1}–{s1:.1}d]")
                } else {
                    format!("Y{yr_num} D{doy:.1} [{s0:.0}–{s1:.0}d]")
                };
                ui.label(RichText::new(lbl).monospace().size(11.0));
                if !clim.config.interval.is_subdaily() {
                    ui.label("Hr:");
                    let mut hr_val = world.preview_day_frac * day_len_h;
                    let hr_resp = ui.add(
                        egui::Slider::new(&mut hr_val, 0.0..=day_len_h).show_value(false),
                    );
                    if hr_resp.changed() {
                        world.preview_day_frac = (hr_val / day_len_h).clamp(0.0, 1.0);
                        time_changed = true;
                    }
                }
            } else {
                // Periodic Full-Year Scrubber (adapts cleanly to ANY custom planet year & day length!)
                let mut cur_d = world.preview_year_frac.rem_euclid(1.0) * yr_days;
                ui.label("Day:");
                let d_resp = ui.add(
                    egui::Slider::new(&mut cur_d, 0.0..=yr_days).show_value(false),
                );
                if d_resp.changed() {
                    world.weather_playing = false;
                    world.preview_year_frac = (cur_d / yr_days).clamp(0.0, 1.0);
                    time_changed = true;
                }
                ui.label(RichText::new(format!("D{cur_d:.0}/{yr_days:.0}")).monospace().size(11.0));
                ui.label("Hr:");
                let mut hr_val = world.preview_day_frac * day_len_h;
                let hr_resp = ui.add(
                    egui::Slider::new(&mut hr_val, 0.0..=day_len_h).show_value(false),
                );
                if hr_resp.changed() {
                    world.preview_day_frac = (hr_val / day_len_h).clamp(0.0, 1.0);
                    time_changed = true;
                }
                let hm = (hr_val * 60.0).round() as u32;
                ui.label(RichText::new(format!("{:02}:{:02}", hm / 60, hm % 60)).monospace().size(11.0));
            }
        } else {
            // No weather simulated yet — clean Orbital Day & Hour Scrubber for ANY custom planet year!
            let mut cur_d = world.preview_year_frac.rem_euclid(1.0) * yr_days;
            ui.label("Day:");
            let d_resp = ui.add(
                egui::Slider::new(&mut cur_d, 0.0..=yr_days).show_value(false),
            );
            if d_resp.changed() {
                world.preview_year_frac = (cur_d / yr_days).clamp(0.0, 1.0);
                time_changed = true;
            }
            ui.label(RichText::new(format!("D{cur_d:.0}/{yr_days:.0}")).monospace().size(11.0));
            ui.label("Hr:");
            let mut hr_val = world.preview_day_frac * day_len_h;
            let hr_resp = ui.add(
                egui::Slider::new(&mut hr_val, 0.0..=day_len_h).show_value(false),
            );
            if hr_resp.changed() {
                world.preview_day_frac = (hr_val / day_len_h).clamp(0.0, 1.0);
                time_changed = true;
            }
            let hm = (hr_val * 60.0).round() as u32;
            ui.label(RichText::new(format!("{:02}:{:02}", hm / 60, hm % 60)).monospace().size(11.0));
        }

        if time_changed {
            if live_awx_active {
                world.live_awx_playing = false;
                world.live_awx_sim_day = if let Some(ref c) = clim_opt {
                    c.day_at_phase(world.preview_year_frac)
                } else {
                    world.preview_year_frac * yr_days
                };
            }
            world.mark_dirty();
        }

        ui.separator();

        if let (Some(u), Some(cell)) = (world.hover_unit, world.hover_cell) {
            let (lat, lon) = lat_lon_from_unit(u);
            let el = world.terrain.elevation_m[cell];
            let is_land = world.terrain.land_mask[cell];
            let lid = world.terrain.landmass_id[cell];
            let lm_name = if !is_land {
                "Ocean"
            } else if el < world.planet.sea_level_m as f32 {
                "Dry Basin"
            } else {
                world
                    .terrain
                    .landmasses
                    .iter()
                    .find(|l| l.id == lid)
                    .map(|l| l.name.as_str())
                    .unwrap_or("Land")
            };
            let (sol_yf, sol_df) = world.effective_solar_year_day_frac();
            let solar = evaluate_instant_solar(u, &world.planet, &world.orbit, sol_yf, sol_df);
            let tec_tag = if let Some(ref tec) = world.tectonics {
                let pid = world.terrain.plate_id[cell];
                let bk = tec.boundary_kind[cell];
                if bk != terranova_tectonics::BoundaryKind::Interior {
                    format!(" | P{pid} {}", bk.label())
                } else {
                    format!(" | P{pid} ({:.0} Ma)", tec.crust_age_ma[cell])
                }
            } else {
                String::new()
            };
            let clim_tag = if live_awx_active {
                let lat_d = lat.to_degrees();
                let lon_d = lon.to_degrees();
                let awx_day_h = world
                    .live_awx_runtime
                    .as_ref()
                    .map(|r| r.manifest.day_length_hours)
                    .unwrap_or(day_len_h)
                    .max(1.0);
                let sim_day = if world.live_awx_playing || world.live_awx_runtime.is_some() {
                    world.live_awx_sim_day
                } else if let Some(ref c) = world.climate {
                    c.day_at_phase(world.preview_year_frac)
                } else {
                    world.live_awx_sim_day
                };
                let is_retro = world
                    .live_awx_runtime
                    .as_ref()
                    .map(|r| r.manifest.retrograde)
                    .unwrap_or(world.planet.retrograde);
                let spin_dir = if is_retro { -1.0 } else { 1.0 };
                let local_hr = (world.preview_day_frac * awx_day_h
                    + spin_dir * (lon_d / 360.0) * awx_day_h)
                    .rem_euclid(awx_day_h);
                let lw = if let Some(ref rt) = world.live_awx_runtime {
                    rt.sample_live_weather_with_storms(
                        Some(&world.live_storm_snapshot),
                        lat_d,
                        lon_d,
                        sim_day,
                        local_hr,
                        world.live_weather_seed,
                    )
                } else {
                    AwxWeatherRuntime::sample_live_from_annual_with_storms(
                        &world.planet,
                        world.climate.as_ref().unwrap(),
                        &world.climate_cfg,
                        &world.awx_export_opts.markov_params,
                        Some(&world.live_storm_snapshot),
                        lat_d,
                        lon_d,
                        sim_day,
                        local_hr,
                        world.live_weather_seed,
                    )
                };
                format!(
                    " | {} {} {:+.1}°C | {:.0} hPa | W {:.1} (G{:.0})m/s | {:.1}mm/h",
                    lw.icon,
                    lw.condition,
                    lw.temp_c,
                    lw.pressure_hpa,
                    lw.wind_speed_ms,
                    lw.wind_gust_ms,
                    lw.precip_mm_hr
                )
            } else if let Some(ref clim) = world.climate {
                let ws = clim.sample_unit(u, world.preview_year_frac);
                if !is_land {
                    format!(
                        " | Air {:+.1}°C SST {:+.1}°C | {:.0} hPa | W {:.1}m/s Sea {:.2}m/s | {:.1}mm/d",
                        ws.air_temp_c,
                        ws.sea_temp_c,
                        ws.pressure_hpa,
                        ws.wind_speed_lower(),
                        ws.ocean_speed(),
                        ws.precip_mm_day
                    )
                } else {
                    format!(
                        " | Air {:+.1}°C | {:.0} hPa | W {:.1}m/s | {:.1}mm/d (RH {:.0}%)",
                        ws.air_temp_c,
                        ws.pressure_hpa,
                        ws.wind_speed_lower(),
                        ws.precip_mm_day,
                        ws.humidity * 100.0
                    )
                }
            } else {
                String::new()
            };
            ui.add(
                egui::Label::new(
                    RichText::new(format!(
                        "Lat {:+.1}° Lon {:+.1}° | {:+.0} m ({}){}{} | Sun {:+.0}° ({:.0} W/m², {})",
                        lat.to_degrees(),
                        lon.to_degrees(),
                        el,
                        lm_name,
                        tec_tag,
                        clim_tag,
                        solar.primary_elevation_deg,
                        solar.net_flux_w_m2,
                        solar.condition.label(),
                    ))
                    .monospace()
                    .size(11.5)
                    .color(Color32::from_rgb(195, 222, 248)),
                )
                .truncate(),
            );
        } else {
            let col = if status_err {
                Color32::from_rgb(255, 130, 120)
            } else {
                Color32::from_rgb(160, 185, 215)
            };
            ui.add(egui::Label::new(RichText::new(status_msg).size(11.5).color(col)).truncate());
        }
    });
}
