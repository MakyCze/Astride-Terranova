//! Full-Screen Creator Studios:
//! 1. Shared `draw_planet_physics_editor` (Card 1 standalone AND embedded in every Stellar body!)
//!    with Composition presets & Bidirectional Sea-Level Gravity <-> Density & Mass solver.
//! 2. `draw_fullscreen_creator_map_editor` — Full-screen live 2D editor for Two-Tone & Heightmap
//!    canvases (new OR imported) with identical live 2D controls, brush shapes, Coast/Shoreline
//!    masks, and Height-Biome Relief masks.
//! 3. `draw_fullscreen_stellar_creator` — Full-screen Star System & Co-Orbital Studio with big
//!    zoomable 2D Orrery, Habitable Zone glow, live orbit playback, and full Card-1 physics per body.

use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2,
};
use glam::DVec3;
use terranova_core::{
    CoOrbitalKind, DistanceUnit, LiquidCycle, LiquidKind, PlanetComposition, PlanetParams,
    PlanetPreset, PlanetWeatherMode, RingPreset, ShorelineModifier, StarSystem, StarSystemPreset,
    SystemBody, SystemBodyKind, TerrainRegionKind, lat_lon_from_unit,
};
use terranova_tectonics::{
    BrushKind, BrushShape, ReliefSynthConfig, ReliefSynthStyle, apply_brush,
    apply_coastline_processing, generate_from_scratch, synthesize_nontectonic_terrain_from_masks,
};

use crate::render_2d::show_2d_viewport;
use crate::state::{AppModel, AppScreen, MapOverlay, Projection2D, WorldState};

/// Shared UI controls for Geological Relief Synthesis on Two-Tone & Relief Masks
/// (used in Creator Card 4, Geodesic Creator Editor, 2D Pixel Creator Editor, and Workbench).
pub fn draw_relief_synth_controls(
    ui: &mut egui::Ui,
    cfg: &mut ReliefSynthConfig,
    id_prefix: &str,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label("Style:");
        egui::ComboBox::from_id_salt(format!("{id_prefix}_style"))
            .selected_text(cfg.style.label())
            .show_ui(ui, |ui| {
                for st in ReliefSynthStyle::ALL {
                    ui.selectable_value(&mut cfg.style, st, st.label());
                }
            });
    });
    ui.horizontal(|ui| {
        ui.label("Seed:");
        ui.add(egui::DragValue::new(&mut cfg.seed));
        if ui.small_button("🎲 Randomize").clicked() {
            cfg.seed = cfg
                .seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
        }
    });
    ui.add(
        egui::Slider::new(&mut cfg.auto_variation, 0.0..=1.0)
            .text("Auto Interior Variation")
            .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
    )
    .on_hover_text(
        "Controls how strongly unpainted Auto land generates randomized mountain belts, craton basins & swells (0% = strict calm interiors respecting painted masks; 100% = full randomized geology).",
    );
    ui.add(
        egui::Slider::new(&mut cfg.fluvial_carving, 0.0..=1.5).text("Analytical River Carving"),
    )
    .on_hover_text(
        "Runs a fast 1-pass Eurographics 2024 analytical stream-power river carving pass to cut realistic dendritic valleys & foothills.",
    );
    ui.add(
        egui::Slider::new(&mut cfg.detail_ruggedness, 0.1..=1.5).text("Ridge & Detail Ruggedness"),
    );
    ui.add(egui::Slider::new(&mut cfg.blend_passes, 0..=12).text("Mask Blend Passes"));
    ui.add(
        egui::Slider::new(&mut cfg.hypsometric_polish, 0.0..=0.40)
            .text("Hypsometric Polish")
            .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
    )
    .on_hover_text(
        "Gentle Earth-like bimodal elevation balance (broad coastal lowlands + crisp peaks).",
    );
    ui.checkbox(
        &mut cfg.preserve_coastlines,
        "Preserve Exact Two-Tone Coastlines",
    );
}

/// Reusable Card-1 Planetary Physics, Composition & Bidirectional Reverse-Gravity Editor.
/// Works standalone (when skipping Star System) AND embedded inside EVERY body in the Stellar Creator!
/// Returns `(changed, optional_applied_planet_preset)`.
pub fn draw_planet_physics_editor(
    ui: &mut egui::Ui,
    p: &mut PlanetParams,
    id_salt: &str,
    allow_giant_range: bool,
    show_presets: bool,
) -> (bool, Option<PlanetPreset>) {
    let mut changed = false;
    let mut applied_preset = None;

    if show_presets {
        ui.horizontal_wrapped(|ui| {
            for preset in PlanetPreset::ALL {
                if ui.button(preset.label()).clicked() {
                    let prev_name = p.name.clone();
                    *p = PlanetParams::from_preset(preset);
                    if !prev_name.is_empty() && prev_name != "Terra Nova" {
                        p.name = prev_name;
                    }
                    applied_preset = Some(preset);
                    changed = true;
                }
            }
        });
        ui.add_space(5.0);
    }

    ui.horizontal(|ui| {
        ui.label("World Name:");
        changed |= ui.text_edit_singleline(&mut p.name).changed();
    });

    // Composition Presets (Rocky, Iron-Rich, Light Silicate, Ocean/Ice, Ice Giant, Gas Giant, Custom)
    ui.horizontal(|ui| {
        ui.label("Composition:");
        let prev_comp = p.composition;
        egui::ComboBox::from_id_salt(format!("{id_salt}_comp_cb"))
            .selected_text(p.composition.label())
            .show_ui(ui, |ui| {
                for comp in PlanetComposition::ALL {
                    ui.selectable_value(&mut p.composition, comp, comp.label());
                }
            });
        if p.composition != prev_comp {
            if p.composition != PlanetComposition::Custom {
                p.bulk_density_kg_m3 = p.composition.reference_density_kg_m3();
                if p.composition.is_giant() && p.diameter_km < 28_000.0 {
                    p.diameter_km = if p.composition == PlanetComposition::GasGiant {
                        133_800.0
                    } else {
                        49_000.0
                    };
                } else if !p.composition.is_giant() && p.diameter_km > 50_000.0 {
                    p.diameter_km = 12_742.0;
                }
                p.gravity_override_ms2 = None;
            }
            changed = true;
        }
    });

    let max_d = if allow_giant_range || p.composition.is_giant() {
        220_000.0
    } else {
        50_000.0
    };
    if ui
        .add(
            egui::Slider::new(&mut p.diameter_km, 500.0..=max_d)
                .logarithmic(true)
                .text("Diameter (km)"),
        )
        .changed()
    {
        changed = true;
    }

    if ui
        .add(
            egui::Slider::new(&mut p.bulk_density_kg_m3, 350.0..=15_000.0)
                .text("Bulk Density (kg/m³)"),
        )
        .changed()
    {
        p.composition = PlanetComposition::Custom;
        changed = true;
    }

    // Bidirectional Mass / Weight & Reverse Sea-Level Gravity Solver Box
    egui::Frame::NONE
        .fill(Color32::from_rgb(15, 22, 36))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 62, 92)))
        .show(ui, |ui| {
            let eff_g = p.effective_gravity_ms2();
            let eff_m = p.mass_earth();
            ui.label(
                RichText::new(format!(
                    "Mass: {:.3} M⊕ ({:.2e} kg)  •  Sea-Level Gravity: {:.2} m/s² ({:.2} g)",
                    eff_m,
                    p.mass_kg(),
                    eff_g,
                    eff_g / 9.80665
                ))
                .strong()
                .size(11.5)
                .color(Color32::from_rgb(152, 218, 248)),
            );
            ui.add_space(3.0);

            // Backwards Sea-Level Gravity -> Self-Compressed Density, Diameter & Mass!
            let mut target_g = eff_g;
            ui.horizontal_wrapped(|ui| {
                ui.label("Sea-Level Gravity (m/s²):");
                let resp = ui.add(
                    egui::DragValue::new(&mut target_g)
                        .speed(0.1)
                        .range(0.15..=65.0)
                        .max_decimals(2),
                );
                if resp.changed() {
                    if p.gravity_override_ms2.is_some() {
                        p.gravity_override_ms2 = Some(target_g);
                    } else if p.composition != PlanetComposition::Custom {
                        p.solve_from_composition_and_gravity(target_g);
                    } else {
                        p.solve_density_from_gravity_keeping_diameter(target_g);
                    }
                    changed = true;
                }
                ui.label(format!("({:.2} g)", target_g / 9.80665));
            });

            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("↺ Solve Size, Density & Weight from Composition + g")
                    .on_hover_text(
                        "Backwards equation-of-state solve: uses Composition + Sea-Level Gravity to compute self-compressed Bulk Density, Diameter, and Mass!",
                    )
                    .clicked()
                {
                    p.solve_from_composition_and_gravity(target_g);
                    changed = true;
                }
                if ui
                    .small_button("↺ Solve Density & Weight (Keep Diameter)")
                    .on_hover_text(
                        "Keeps Diameter fixed and solves exact Bulk Density and Mass backwards from Sea-Level Gravity.",
                    )
                    .clicked()
                {
                    p.solve_density_from_gravity_keeping_diameter(target_g);
                    changed = true;
                }
            });

            // Direct Mass (M⊕) editor (back-calculates Diameter or Density!)
            let mut target_m = eff_m;
            let m_speed = (eff_m * 0.02).max(0.01);
            ui.horizontal_wrapped(|ui| {
                ui.label("Set Weight / Mass (M⊕):");
                if ui
                    .add(
                        egui::DragValue::new(&mut target_m)
                            .speed(m_speed)
                            .range(0.0005..=4_000.0)
                            .max_decimals(3),
                    )
                    .changed()
                {
                    p.solve_diameter_from_mass_keeping_density(target_m);
                    changed = true;
                }
                if ui
                    .small_button("Fit Density to Mass")
                    .on_hover_text("Keeps current Diameter fixed and solves Bulk Density & Gravity for this Mass.")
                    .clicked()
                {
                    p.solve_density_from_mass_keeping_diameter(target_m);
                    changed = true;
                }
            });

            let mut use_g_override = p.gravity_override_ms2.is_some();
            if ui
                .checkbox(
                    &mut use_g_override,
                    "Manual Gravity Override (Decouple from Density/Size)",
                )
                .changed()
            {
                p.gravity_override_ms2 = if use_g_override {
                    Some(p.auto_gravity_ms2())
                } else {
                    None
                };
                changed = true;
            }
        });

    ui.add_space(4.0);
    // Planet Weather Simulation Mode (No Atmosphere / No Liquids Wind-Only / Full)
    ui.horizontal(|ui| {
        ui.label("Weather Mode:");
        let mut cur_wm = p.weather_mode;
        egui::ComboBox::from_id_salt(format!("{id_salt}_wmode_cb"))
            .selected_text(cur_wm.label())
            .show_ui(ui, |ui| {
                for wm in PlanetWeatherMode::ALL {
                    if ui.selectable_value(&mut cur_wm, wm, wm.label()).changed() {
                        p.set_weather_mode(wm);
                        changed = true;
                    }
                }
            });
    });
    match p.weather_mode {
        PlanetWeatherMode::NoAtmosphere => {
            ui.label(
                RichText::new(
                    "Vacuum world: surface liquids blocked (boil off in vacuum), zero winds/rain/currents; terrain elevations preserved dry.",
                )
                .size(10.5)
                .color(Color32::from_rgb(232, 188, 120)),
            );
        }
        PlanetWeatherMode::DryAtmosphere => {
            ui.label(
                RichText::new(
                    "Dry desert planet: full Coriolis wind belts, jets & thermal weather; no surface liquids, rain, or clouds.",
                )
                .size(10.5)
                .color(Color32::from_rgb(232, 206, 138)),
            );
        }
        PlanetWeatherMode::Full => {}
    }

    if p.has_atmosphere() {
        let mut use_p = p.pressure_override_bar.is_some();
        ui.horizontal(|ui| {
            if ui.checkbox(&mut use_p, "Custom Pressure").changed() {
                p.pressure_override_bar = if use_p {
                    Some(p.auto_pressure_bar())
                } else {
                    None
                };
                changed = true;
            }
            ui.label(format!("Effective: {:.2} bar", p.effective_pressure_bar()));
        });
        if let Some(pr) = &mut p.pressure_override_bar {
            changed |= ui
                .add(egui::Slider::new(pr, 0.02..=25.0).logarithmic(true).suffix(" bar"))
                .changed();
        }
    } else {
        ui.label(
            RichText::new("Surface Pressure: 0.00 bar (Airless / Vacuum)")
                .size(11.0)
                .color(Color32::from_rgb(168, 184, 208)),
        );
    }

    ui.add_space(4.0);
    changed |= ui
        .add(
            egui::Slider::new(&mut p.day_length_hours, 2.0..=2000.0)
                .logarithmic(true)
                .text("Day Length (hours)"),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut p.year_length_earth_days, 5.0..=10_000.0)
                .logarithmic(true)
                .text("Year Length (Earth days)"),
        )
        .changed();
    changed |= ui
        .add(egui::Slider::new(&mut p.axial_tilt_deg, 0.0..=90.0).text("Axial Tilt (°)"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(&mut p.orbital_eccentricity, 0.0..=0.65).text("Eccentricity"))
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut p.orbital_inclination_deg, -89.0..=89.0)
                .text("Orbit Tilt / Inc (°)"),
        )
        .changed();
    if p.orbital_inclination_deg.abs() > 0.05 {
        changed |= ui
            .add(
                egui::Slider::new(&mut p.ascending_node_deg, 0.0..=360.0)
                    .text("Orbit Ascending Node (°)"),
            )
            .changed();
    }
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut p.retrograde, "Retrograde Spin").changed();
        changed |= ui.checkbox(&mut p.tidally_locked, "Tidally Locked").changed();
    });

    let mut cur_liq = p.liquid_cycle.kind;
    ui.add_enabled_ui(p.has_atmosphere(), |ui| {
        egui::ComboBox::from_id_salt(format!("{id_salt}_liq_cb"))
            .selected_text(format!("Surface Liquid: {}", cur_liq.label()))
            .show_ui(ui, |ui| {
                for k in LiquidKind::ALL {
                    if ui.selectable_value(&mut cur_liq, k, k.label()).changed() {
                        if k.is_none() {
                            p.set_weather_mode(PlanetWeatherMode::DryAtmosphere);
                        } else {
                            p.weather_mode = PlanetWeatherMode::Full;
                            p.liquid_cycle = LiquidCycle::from_kind(k);
                        }
                        changed = true;
                    }
                }
            });
    })
    .response
    .on_disabled_hover_text(
        "Surface liquids are blocked in No Atmosphere mode (an atmosphere is required to prevent instant boil-off).",
    );

    p.clamp_valid();
    let p_bar = p.effective_pressure_bar();
    let lp = &p.liquid_cycle.properties;
    ui.add_space(4.0);
    let therm_line = if !p.has_atmosphere() {
        "Vacuum Surface (No Atmosphere • Pure Radiative Equilibrium)".to_owned()
    } else if !p.has_surface_liquid() {
        format!(
            "Scale Height: {:.2} km  |  Lapse: {:.2} °C/km  |  Dry Surface (No Liquid)",
            p.scale_height_km(),
            p.dry_lapse_rate_c_per_km(),
        )
    } else {
        format!(
            "Scale Height: {:.2} km  |  Lapse: {:.2} °C/km  |  Freeze/Boil: {:.1}°C / {:.1}°C",
            p.scale_height_km(),
            p.dry_lapse_rate_c_per_km(),
            lp.freezing_point_c(p_bar),
            lp.boiling_point_c(p_bar),
        )
    };
    ui.label(
        RichText::new(therm_line)
            .size(11.0)
            .color(Color32::from_rgb(160, 200, 232)),
    );
    ui.label(
        RichText::new(p.circulation_regime_summary())
            .size(11.0)
            .color(Color32::from_rgb(138, 222, 174)),
    );

    (changed, applied_preset)
}

/// Reusable Card-2 Altitude Bounds editor (Peaks, Sea Level, Lowest Dry Land, Deepest Sea).
pub fn draw_altitude_bounds_editor(ui: &mut egui::Ui, p: &mut PlanetParams) -> bool {
    let mut changed = false;
    changed |= ui
        .add(
            egui::Slider::new(&mut p.max_elevation_m, 500.0..=35_000.0)
                .logarithmic(true)
                .text("Highest Land Peak (m)"),
        )
        .changed();
    let sea_lo = (p.min_bathymetry_m + 100.0).max(-2000.0).min(p.max_elevation_m - 100.0);
    let sea_hi = (p.max_elevation_m - 100.0).min(2000.0).max(sea_lo);
    changed |= ui
        .add(egui::Slider::new(&mut p.sea_level_m, sea_lo..=sea_hi).text("Sea Level Datum (m)"))
        .changed();

    let dry_min_lim = p.min_bathymetry_m.max(-6000.0).min(p.sea_level_m);
    changed |= ui
        .add(
            egui::Slider::new(&mut p.min_dry_land_m, dry_min_lim..=p.sea_level_m)
                .text("Lowest Dry Land (m)"),
        )
        .changed();
    ui.label(
        RichText::new(
            "Below-sea-level dry depressions (e.g. Dead Sea -430 m, Rift Basins). Set equal to Sea Level to disable.",
        )
        .size(10.5)
        .color(Color32::from_rgb(150, 174, 204)),
    );
    changed |= ui
        .add(
            egui::Slider::new(&mut p.min_bathymetry_m, -35_000.0..=-200.0)
                .text("Deepest Sea / Trench (m)"),
        )
        .changed();
    p.clamp_valid();
    changed
}

/// Full-Screen Live 2D Creator Map Editor (for Two-Tone from scratch, Imported Two-Tone,
/// Heightmap from scratch, AND Imported Heightmap!).
/// Provides identical live 2D controls: pan/zoom up to 48x, all 5 Brush Shapes, Undo/Redo,
/// Paintable Coast/Shoreline Modifiers, Height-Biome Relief Masks, Ocean Depth Hints,
/// Auto-Sketch Continents, Non-Tectonic Synthesis Preview, and Coastline Smoothing.
pub fn draw_fullscreen_creator_map_editor(
    ui: &mut egui::Ui,
    app: &mut AppModel,
    tex_2d: &TextureHandle,
    tex_detail: Option<&TextureHandle>,
) -> Option<Rect> {
    if app.creator_pixel_canvas.is_some() {
        return draw_fullscreen_pixel_map_editor(ui, app, tex_2d, tex_detail);
    }

    let mut active_vp_rect = None;
    let is_tt = app.creator_editor_is_twotone;
    let mut go_back = false;
    let mut create_now = false;
    let mut status_update: Option<(String, bool)> = None;
    let mut queued_io: Option<(String, Box<dyn FnOnce() -> Result<crate::state::IoJobResult, String> + Send>)> = None;

    let Some(ref mut world) = app.creator_editor_world else {
        app.screen = AppScreen::CreateProject;
        return None;
    };

    // Keyboard Undo / Redo inside full-screen editor (disabled while typing inside a TextEdit)
    if !ui.ctx().egui_wants_keyboard_input() {
        ui.ctx().input(|i| {
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                world.undo();
            } else if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
                world.redo();
            }
        });
    }

    // 1. Top Studio Header Bar
    egui::Panel::top("creator_ed_top")
        .exact_size(48.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(15, 20, 32))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 52, 76))),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("← Done Editing (Return to Setup)").strong())
                            .fill(Color32::from_rgb(32, 54, 86)),
                    )
                    .clicked()
                {
                    go_back = true;
                }
                ui.separator();
                let title = if is_tt {
                    format!("CREATOR TWO-TONE LIVE EDITOR (L{})", world.mesh.level)
                } else {
                    format!("CREATOR HEIGHTMAP LIVE EDITOR (L{})", world.mesh.level)
                };
                ui.label(
                    RichText::new(title)
                        .strong()
                        .size(14.5)
                        .color(Color32::from_rgb(154, 212, 255)),
                );
                ui.separator();

                if ui.add_enabled(world.can_undo(), egui::Button::new("Undo")).clicked() {
                    world.undo();
                }
                if ui.add_enabled(world.can_redo(), egui::Button::new("Redo")).clicked() {
                    world.redo();
                }
                if ui
                    .button("💾 Save Draft")
                    .on_hover_text("Save your Creator map & painted masks as a .terranova project so you never lose long editing sessions!")
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name(format!("{}_draft.terranova", world.planet.name.replace(' ', "_")))
                        .add_filter("Terranova Project Draft", &["terranova"])
                        .save_file()
                    {
                        let task = world.build_async_project_save_task(path, true);
                        queued_io = Some(("Saving Creator Draft (.terranova)...".to_owned(), task));
                    }
                }
                if ui
                    .button("📂 Load Draft")
                    .on_hover_text("Load a saved .terranova draft back into the Creator Map Editor")
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Terranova Project Draft", &["terranova"])
                        .pick_file()
                    {
                        let target_mesh = world.mesh.clone();
                        let sea_m = world.planet.sea_level_m as f32;
                        queued_io = Some((
                            "Loading Creator Draft (.terranova)...".to_owned(),
                            Box::new(move || {
                                let mut proj = terranova_core::TerranovaProject::load_from_file(&path)?;
                                let lvl = proj.terrain.mesh_level.clamp(4, 10);
                                let m = terranova_core::GeodesicMesh::build(lvl);
                                if proj.terrain.cell_count() != m.cell_count() {
                                    return Err("Draft terrain cell count mismatch".to_owned());
                                }
                                proj.terrain.ensure_relief_mask_len();
                                let resampled = if m.level == target_mesh.level {
                                    proj.terrain
                                } else {
                                    proj.terrain.resample_to_mesh(&m, &target_mesh, sea_m)
                                };
                                Ok(crate::state::IoJobResult::LoadedCreatorTerrain {
                                    terrain: resampled,
                                    status: format!("Loaded Creator draft '{}'", path.display()),
                                })
                            }),
                        ));
                    }
                }

                ui.separator();
                egui::ComboBox::from_id_salt("cred_proj_cb")
                    .width(142.0)
                    .selected_text(world.projection_2d.label())
                    .show_ui(ui, |ui| {
                        for pr in [Projection2D::Equirectangular, Projection2D::Mollweide] {
                            if ui.selectable_value(&mut world.projection_2d, pr, pr.label()).changed()
                            {
                                world.mark_dirty();
                            }
                        }
                    });

                egui::ComboBox::from_id_salt("cred_ov_cb")
                    .width(172.0)
                    .selected_text(world.overlay.label())
                    .show_ui(ui, |ui| {
                        for ov in [
                            MapOverlay::Elevation,
                            MapOverlay::TwoToneMask,
                            MapOverlay::ReliefMasks,
                            MapOverlay::ShorelineModifiers,
                            MapOverlay::BathymetryHints,
                            MapOverlay::Landmasses,
                            MapOverlay::HeightmapGray,
                        ] {
                            if ui.selectable_value(&mut world.overlay, ov, ov.label()).changed() {
                                world.mark_dirty();
                            }
                        }
                    });

                ui.checkbox(&mut world.show_legend, "Legend");
                if ui.checkbox(&mut world.show_hillshade, "Shade").changed()
                    | ui.checkbox(&mut world.show_contours, "Contours").changed()
                    | ui.checkbox(&mut world.show_graticule, "Grid").changed()
                {
                    world.mark_dirty();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn = egui::Button::new(
                        RichText::new("✦ Create World →")
                            .strong()
                            .color(Color32::from_rgb(245, 252, 255)),
                    )
                    .fill(Color32::from_rgb(36, 108, 78))
                    .stroke(Stroke::new(1.2, Color32::from_rgb(94, 212, 158)));
                    if ui.add(btn).clicked() {
                        create_now = true;
                    }
                });
            });
        });

    // 2. Left Full Brush & Mask Palette (same rich live controls as the Workbench!)
    egui::Panel::left("creator_ed_left")
        .exact_size(214.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(17, 22, 34))
                .inner_margin(egui::Margin::same(8))
                .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.label(
                    RichText::new("LIVE EDITING TOOLS")
                        .strong()
                        .size(12.5)
                        .color(Color32::from_rgb(165, 198, 240)),
                );
                ui.add_space(4.0);

                let tools: &[BrushKind] = if is_tt {
                    &[
                        BrushKind::PaintLand,
                        BrushKind::PaintOcean,
                        BrushKind::PaintReliefMask,
                        BrushKind::PaintShoreline,
                        BrushKind::PaintBathymetry,
                        BrushKind::SelectLandmass,
                    ]
                } else {
                    &[
                        BrushKind::RaiseTerrain,
                        BrushKind::LowerTerrain,
                        BrushKind::Flatten,
                        BrushKind::Smooth,
                        BrushKind::PaintLand,
                        BrushKind::PaintOcean,
                        BrushKind::PaintReliefMask,
                        BrushKind::PaintShoreline,
                        BrushKind::PaintBathymetry,
                        BrushKind::SelectLandmass,
                    ]
                };

                let full_w = ui.available_width().max(120.0);
                for &kind in tools {
                    let selected = world.brush.kind == kind;
                    let lbl = match kind {
                        BrushKind::PaintShoreline => "Coast / Shoreline Mask",
                        BrushKind::PaintReliefMask => "Height-Biome Relief Mask",
                        _ => kind.label(),
                    };
                    let btn = egui::Button::new(RichText::new(lbl).color(if selected {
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
                        match kind {
                            BrushKind::PaintShoreline => {
                                world.overlay = MapOverlay::ShorelineModifiers;
                                world.mark_dirty();
                            }
                            BrushKind::PaintReliefMask => {
                                world.overlay = MapOverlay::ReliefMasks;
                                world.mark_dirty();
                            }
                            BrushKind::PaintBathymetry => {
                                world.overlay = MapOverlay::BathymetryHints;
                                world.mark_dirty();
                            }
                            BrushKind::RaiseTerrain
                            | BrushKind::LowerTerrain
                            | BrushKind::Flatten
                            | BrushKind::Smooth => {
                                world.overlay = MapOverlay::Elevation;
                                world.mark_dirty();
                            }
                            _ => {}
                        }
                    }
                }

                if world.brush.kind.modifies_terrain() {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.label(
                        RichText::new("BRUSH SETTINGS")
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(165, 198, 240)),
                    );

                    ui.label("Shape:");
                    egui::ComboBox::from_id_salt("cred_brush_shape")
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
                                egui::Slider::new(&mut world.brush.angle_deg, -180.0..=180.0)
                                    .show_value(false),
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
                            ui.label(format!(
                                "Roughness: {:.0}%",
                                world.brush.organic_roughness * 100.0
                            ));
                            ui.add(
                                egui::Slider::new(&mut world.brush.organic_roughness, 0.1..=0.85)
                                    .show_value(false),
                            );
                        }
                        BrushShape::Scatter => {
                            ui.label(format!("Islands / Dab: {}", world.brush.scatter_count));
                            ui.add(
                                egui::Slider::new(&mut world.brush.scatter_count, 3..=16)
                                    .show_value(false),
                            );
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
                    ui.add(
                        egui::Slider::new(&mut world.brush.strength, 0.05..=1.0).show_value(false),
                    );
                    ui.label(format!("Hardness: {:.0}%", world.brush.hardness * 100.0));
                    ui.add(
                        egui::Slider::new(&mut world.brush.hardness, 0.0..=0.95).show_value(false),
                    );

                    match world.brush.kind {
                        BrushKind::Flatten => {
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
                            ui.label(format!("Depth Hint: {:+.2}", world.brush.bathymetry_value));
                            ui.add(egui::Slider::new(
                                &mut world.brush.bathymetry_value,
                                -1.0..=1.0,
                            ));
                        }
                        BrushKind::PaintShoreline => {
                            ui.add_space(5.0);
                            ui.label(RichText::new("Coast / Shoreline Mask:").strong().size(11.5));
                            for sm in ShorelineModifier::ALL {
                                let rgb = sm.overlay_rgb();
                                let sw = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                                ui.horizontal(|ui| {
                                    let (r, _) =
                                        ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
                                    ui.painter().rect_filled(r, CornerRadius::same(2), sw);
                                    ui.selectable_value(
                                        &mut world.brush.shoreline_mod,
                                        sm,
                                        sm.label(),
                                    );
                                });
                            }
                        }
                        BrushKind::PaintReliefMask => {
                            ui.add_space(5.0);
                            ui.label(
                                RichText::new("Paint Restriction (No Spill):")
                                    .strong()
                                    .size(11.0),
                            );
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
                                let sw = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                                let short =
                                    reg.label().split('/').next().unwrap_or(reg.label()).trim();
                                ui.horizontal(|ui| {
                                    let (r, _) =
                                        ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                                    ui.painter().rect_filled(r, CornerRadius::same(2), sw);
                                    ui.selectable_value(
                                        &mut world.brush.relief_region,
                                        reg,
                                        short,
                                    );
                                });
                            }
                        }
                        _ => {}
                    }
                }

                ui.add_space(10.0);
                ui.separator();
                if ui.button("Reset 2D Pan / Zoom").clicked() {
                    world.map2d_pan = [0.0, 0.0];
                    world.map2d_zoom = 1.0;
                    world.detail_tile_active = false;
                }
            });
        });

    // 3. Right Quick-Actions & Live Synthesis / Coastline Strip
    egui::Panel::right("creator_ed_right")
        .resizable(true)
        .default_size(278.0)
        .min_size(240.0)
        .max_size(400.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(17, 22, 34))
                .inner_margin(egui::Margin::same(10))
                .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let full_w = ui.available_width().max(150.0);

                // Live Canvas Stats
                let land_pct = world.terrain.land_area_fraction(&world.mesh) * 100.0;
                let relief_cnt = world
                    .terrain
                    .relief_mask
                    .iter()
                    .filter(|&&r| r != TerrainRegionKind::Auto)
                    .count();
                let coast_cnt = world
                    .terrain
                    .shoreline_mod
                    .iter()
                    .filter(|&&s| s != ShorelineModifier::NormalBeach)
                    .count();
                egui::Frame::NONE
                    .fill(Color32::from_rgb(20, 28, 44))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("CANVAS TELEMETRY")
                                .strong()
                                .size(11.5)
                                .color(Color32::from_rgb(154, 212, 248)),
                        );
                        ui.label(format!(
                            "Land: {:.1}%  •  {} landmasses",
                            land_pct,
                            world.terrain.landmasses.len()
                        ));
                        ui.label(format!(
                            "Relief Masks: {} cells  •  Coast Masks: {} cells",
                            relief_cnt, coast_cnt
                        ));
                        if let (Some(u), Some(c)) = (world.hover_unit, world.hover_cell) {
                            let (lat, lon) = lat_lon_from_unit(u);
                            ui.label(
                                RichText::new(format!(
                                    "Cursor: {:+.1}°, {:+.1}°  |  {:+.0} m",
                                    lat.to_degrees(),
                                    lon.to_degrees(),
                                    world.terrain.elevation_m[c]
                                ))
                                .monospace()
                                .size(10.5)
                                .color(Color32::from_rgb(200, 224, 245)),
                            );
                        }
                    });

                ui.add_space(8.0);
                ui.label(RichText::new("Quick Canvas Seed & Clear").strong());
                ui.horizontal(|ui| {
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut world.scratch_cfg.seed));
                    if ui.small_button("🎲").clicked() {
                        world.scratch_cfg.seed = world
                            .scratch_cfg
                            .seed
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut world.scratch_cfg.land_fraction, 0.10..=0.80)
                        .text("Land %"),
                );
                if ui
                    .add(
                        egui::Button::new("Auto-Sketch Base Continents")
                            .min_size(Vec2::new(full_w, 25.0)),
                    )
                    .clicked()
                {
                    world.push_undo_snapshot();
                    let mut cfg = world.scratch_cfg.clone();
                    cfg.two_tone_only = is_tt;
                    world.terrain = generate_from_scratch(&world.mesh, &world.planet, &cfg);
                    world.mark_dirty();
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Clear Ocean").clicked() {
                        world.new_empty_canvas(is_tt);
                    }
                    if ui.small_button("Clear Relief Masks").clicked() {
                        world.push_undo_snapshot();
                        world.terrain.ensure_relief_mask_len();
                        world.terrain.relief_mask.fill(TerrainRegionKind::Auto);
                        world.mark_dirty();
                    }
                    if ui.small_button("Clear Coast Masks").clicked() {
                        world.push_undo_snapshot();
                        world.terrain.shoreline_mod.fill(ShorelineModifier::NormalBeach);
                        world.mark_dirty();
                    }
                });

                ui.add_space(8.0);
                ui.separator();
                ui.label(RichText::new("Geological Terrain Synthesis (Two-Tone + Masks)").strong());
                draw_relief_synth_controls(ui, &mut world.relief_synth_cfg, "cred_geo_rel");
                if ui
                    .add(
                        egui::Button::new(RichText::new("✦ Synthesize Terrain Preview").strong())
                            .min_size(Vec2::new(full_w, 26.0))
                            .fill(Color32::from_rgb(38, 96, 72)),
                    )
                    .clicked()
                {
                    world.push_undo_snapshot();
                    synthesize_nontectonic_terrain_from_masks(
                        &world.mesh,
                        &world.planet,
                        &mut world.terrain,
                        &world.relief_synth_cfg,
                    );
                    world.overlay = MapOverlay::Elevation;
                    world.resegment_and_mark_dirty();
                    status_update = Some((
                        "Synthesized geological terrain from masks (Ctrl+Z to undo)".to_owned(),
                        false,
                    ));
                }

                ui.add_space(8.0);
                ui.separator();
                ui.label(RichText::new("Quick Coastline Smoothing").strong());
                ui.checkbox(
                    &mut world.coastline_opts.macro_smooth_enabled,
                    "Macro Smooth Coastlines",
                );
                if world.coastline_opts.macro_smooth_enabled {
                    ui.add(
                        egui::Slider::new(&mut world.coastline_opts.macro_smooth_iterations, 1..=16)
                            .text("Passes"),
                    );
                }
                ui.checkbox(
                    &mut world.coastline_opts.fractal_detail_enabled,
                    "Fractal Bays & Headlands",
                );
                if ui
                    .add(
                        egui::Button::new("Apply Coastline Pass")
                            .min_size(Vec2::new(full_w, 25.0)),
                    )
                    .clicked()
                {
                    world.push_undo_snapshot();
                    apply_coastline_processing(
                        &world.mesh,
                        &world.planet,
                        &mut world.terrain,
                        &world.coastline_opts,
                    );
                    world.resegment_and_mark_dirty();
                }
            });
        });

    // 4. Full-Size Central Interactive 2D Live Viewport!
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_rgb(9, 13, 21)))
        .show(ui, |ui| {
            let vp_rect = ui.available_rect_before_wrap();
            active_vp_rect = Some(vp_rect);
            world.hover_unit = None;
            world.hover_cell = None;

            let mut handle_stroke = |st: &mut WorldState, unit: DVec3, is_start: bool| {
                if st.brush.kind == BrushKind::SelectLandmass {
                    let cell = st.mesh.locate_cell(unit);
                    let lid = st.terrain.landmass_id[cell];
                    st.selected_landmass_id = if lid == 0 { None } else { Some(lid) };
                    st.mark_dirty();
                } else {
                    if is_start {
                        st.push_undo_snapshot();
                    }
                    if apply_brush(&st.mesh, &st.planet, &mut st.terrain, unit, &st.brush) {
                        st.mark_dirty();
                    }
                }
            };

            show_2d_viewport(ui, world, tex_2d, tex_detail, vp_rect, &mut handle_stroke);
        });

    // Sync edited configs back to draft
    app.draft.relief_synth_cfg = world.relief_synth_cfg.clone();
    app.draft.coastline_opts = world.coastline_opts.clone();

    if let Some((msg, err)) = status_update {
        app.set_status(msg, err);
    }
    if let Some((lbl, task)) = queued_io {
        app.start_io_job(lbl, task);
    }

    if create_now {
        if app.stellar_return_to_workbench {
            app.close_stellar_creator();
        } else {
            app.start_create_world_from_draft();
        }
    } else if go_back {
        app.close_stellar_creator();
    }

    active_vp_rect
}

/// Full-Screen True Non-Mesh 2D Pixel Map Editor (supports `512×256` L5 up to `16384×8192` L10!)
/// for both scratch Two-Tone/Heightmap creation AND full-resolution editing of imported maps.
fn draw_fullscreen_pixel_map_editor(
    ui: &mut egui::Ui,
    app: &mut AppModel,
    tex_2d: &TextureHandle,
    tex_detail: Option<&TextureHandle>,
) -> Option<Rect> {
    let mut active_vp_rect = None;
    let is_tt = app.creator_editor_is_twotone;
    let mut go_back = false;
    let mut create_now = false;
    let mut pix_io: Option<(String, Box<dyn FnOnce() -> Result<crate::state::IoJobResult, String> + Send>)> = None;
    let planet = app.draft.planet.clone();

    let Some(ref mut canvas) = app.creator_pixel_canvas else {
        app.screen = AppScreen::CreateProject;
        return None;
    };

    // Keyboard Undo / Redo inside full-screen pixel editor
    ui.ctx().input(|i| {
        if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
            canvas.undo();
        } else if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
            canvas.redo();
        }
    });

    // 1. Top Studio Header Bar
    egui::Panel::top("creator_pix_top")
        .exact_size(48.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(15, 20, 32))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 52, 76))),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("← Done Editing (Return to Setup)").strong())
                            .fill(Color32::from_rgb(32, 54, 86)),
                    )
                    .clicked()
                {
                    canvas.finish_stroke();
                    go_back = true;
                }
                ui.separator();
                let title = format!(
                    "2D PIXEL {} EDITOR  ({}×{} • ~L{})",
                    if is_tt { "TWO-TONE" } else { "HEIGHTMAP" },
                    canvas.width,
                    canvas.height,
                    canvas.equivalent_geodesic_level()
                );
                ui.label(
                    RichText::new(title)
                        .strong()
                        .size(14.5)
                        .color(Color32::from_rgb(154, 212, 255)),
                );
                ui.separator();

                if ui.add_enabled(canvas.can_undo(), egui::Button::new("Undo")).clicked() {
                    canvas.undo();
                }
                if ui.add_enabled(canvas.can_redo(), egui::Button::new("Redo")).clicked() {
                    canvas.redo();
                }
                if ui
                    .button("💾 Save Draft")
                    .on_hover_text("Save this high-res pixel map & all painted relief/coast masks as a .tnpx draft")
                    .clicked()
                {
                    canvas.finish_stroke();
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name(format!("{}_masks.tnpx", planet.name.replace(' ', "_")))
                        .add_filter("Terranova Pixel Draft", &["tnpx"])
                        .save_file()
                    {
                        let save_task = canvas.build_async_draft_save_task(path.clone());
                        pix_io = Some((
                            "Saving Pixel Map Draft (.tnpx)...".to_owned(),
                            Box::new(move || {
                                save_task()?;
                                Ok(crate::state::IoJobResult::SavedCreatorDraft {
                                    is_pixel: true,
                                    status: format!("Saved pixel draft to '{}'", path.display()),
                                })
                            }),
                        ));
                    }
                }
                if ui
                    .button("📂 Load Draft")
                    .on_hover_text("Load a previously saved .tnpx pixel map & mask draft")
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Terranova Pixel Draft", &["tnpx"])
                        .pick_file()
                    {
                        let planet_c = planet.clone();
                        pix_io = Some((
                            "Loading Pixel Map Draft (.tnpx)...".to_owned(),
                            Box::new(move || {
                                let loaded =
                                    crate::pixel_canvas::PixelMapCanvas::load_draft_file(&path, &planet_c)?;
                                Ok(crate::state::IoJobResult::LoadedPixelDraft {
                                    canvas: loaded,
                                    status: format!("Loaded pixel draft '{}'", path.display()),
                                })
                            }),
                        ));
                    }
                }

                ui.separator();
                egui::ComboBox::from_id_salt("cpix_ov_cb")
                    .width(178.0)
                    .selected_text(canvas.overlay.label())
                    .show_ui(ui, |ui| {
                        for ov in [
                            MapOverlay::Elevation,
                            MapOverlay::TwoToneMask,
                            MapOverlay::ReliefMasks,
                            MapOverlay::ShorelineModifiers,
                            MapOverlay::BathymetryHints,
                            MapOverlay::HeightmapGray,
                        ] {
                            if ui.selectable_value(&mut canvas.overlay, ov, ov.label()).changed() {
                                canvas.mark_dirty();
                            }
                        }
                    });

                ui.checkbox(&mut canvas.show_legend, "Legend");
                if ui.checkbox(&mut canvas.show_hillshade, "Shade").changed()
                    | ui.checkbox(&mut canvas.show_contours, "Contours").changed()
                    | ui.checkbox(&mut canvas.show_graticule, "Grid").changed()
                {
                    canvas.mark_dirty();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn = egui::Button::new(
                        RichText::new("✦ Bake & Create World →")
                            .strong()
                            .color(Color32::from_rgb(245, 252, 255)),
                    )
                    .fill(Color32::from_rgb(36, 108, 78))
                    .stroke(Stroke::new(1.2, Color32::from_rgb(94, 212, 158)));
                    if ui.add(btn).clicked() {
                        canvas.finish_stroke();
                        create_now = true;
                    }
                });
            });
        });

    // 2. Left Full Brush & Mask Palette (identical controls to live 2D editing!)
    egui::Panel::left("creator_pix_left")
        .exact_size(214.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(17, 22, 34))
                .inner_margin(egui::Margin::same(8))
                .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.label(
                    RichText::new("2D PIXEL TOOLS")
                        .strong()
                        .size(12.5)
                        .color(Color32::from_rgb(165, 198, 240)),
                );
                ui.add_space(4.0);

                let tools: &[BrushKind] = if is_tt {
                    &[
                        BrushKind::PaintLand,
                        BrushKind::PaintOcean,
                        BrushKind::PaintReliefMask,
                        BrushKind::PaintShoreline,
                        BrushKind::PaintBathymetry,
                    ]
                } else {
                    &[
                        BrushKind::RaiseTerrain,
                        BrushKind::LowerTerrain,
                        BrushKind::Flatten,
                        BrushKind::Smooth,
                        BrushKind::PaintLand,
                        BrushKind::PaintOcean,
                        BrushKind::PaintReliefMask,
                        BrushKind::PaintShoreline,
                        BrushKind::PaintBathymetry,
                    ]
                };

                let full_w = ui.available_width().max(120.0);
                for &kind in tools {
                    let selected = canvas.brush.kind == kind;
                    let lbl = match kind {
                        BrushKind::PaintShoreline => "Coast / Shoreline Mask",
                        BrushKind::PaintReliefMask => "Height-Biome Relief Mask",
                        _ => kind.label(),
                    };
                    let btn = egui::Button::new(RichText::new(lbl).color(if selected {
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
                        canvas.brush.kind = kind;
                        match kind {
                            BrushKind::PaintShoreline => {
                                canvas.overlay = MapOverlay::ShorelineModifiers;
                                canvas.mark_dirty();
                            }
                            BrushKind::PaintReliefMask => {
                                canvas.overlay = MapOverlay::ReliefMasks;
                                canvas.mark_dirty();
                            }
                            BrushKind::PaintBathymetry => {
                                canvas.overlay = MapOverlay::BathymetryHints;
                                canvas.mark_dirty();
                            }
                            BrushKind::RaiseTerrain
                            | BrushKind::LowerTerrain
                            | BrushKind::Flatten
                            | BrushKind::Smooth => {
                                canvas.overlay = MapOverlay::Elevation;
                                canvas.mark_dirty();
                            }
                            _ => {}
                        }
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                ui.label(
                    RichText::new("BRUSH SETTINGS")
                        .strong()
                        .size(12.0)
                        .color(Color32::from_rgb(165, 198, 240)),
                );

                ui.label("Shape:");
                egui::ComboBox::from_id_salt("cpix_brush_shape")
                    .width(full_w)
                    .selected_text(canvas.brush.shape.label())
                    .show_ui(ui, |ui| {
                        for sh in BrushShape::ALL {
                            ui.selectable_value(&mut canvas.brush.shape, sh, sh.label());
                        }
                    });

                match canvas.brush.shape {
                    BrushShape::Square | BrushShape::Ellipse => {
                        ui.label(format!("Angle: {:.0}°", canvas.brush.angle_deg));
                        ui.add(
                            egui::Slider::new(&mut canvas.brush.angle_deg, -180.0..=180.0)
                                .show_value(false),
                        );
                        if canvas.brush.shape == BrushShape::Ellipse {
                            ui.label(format!("Aspect: {:.2}", canvas.brush.aspect_ratio));
                            ui.add(
                                egui::Slider::new(&mut canvas.brush.aspect_ratio, 0.15..=1.0)
                                    .show_value(false),
                            );
                        }
                    }
                    BrushShape::Organic => {
                        ui.label(format!(
                            "Roughness: {:.0}%",
                            canvas.brush.organic_roughness * 100.0
                        ));
                        ui.add(
                            egui::Slider::new(&mut canvas.brush.organic_roughness, 0.1..=0.85)
                                .show_value(false),
                        );
                    }
                    BrushShape::Scatter => {
                        ui.label(format!("Islands / Dab: {}", canvas.brush.scatter_count));
                        ui.add(
                            egui::Slider::new(&mut canvas.brush.scatter_count, 3..=16)
                                .show_value(false),
                        );
                    }
                    BrushShape::Circle => {}
                }

                let max_r = (planet.diameter_km * 0.25).max(150.0);
                let min_r = 1.0_f64;
                ui.label(format!("Radius: {:.1} km", canvas.brush.radius_km));
                ui.add(
                    egui::Slider::new(&mut canvas.brush.radius_km, min_r..=max_r)
                        .logarithmic(true)
                        .show_value(false),
                );
                ui.checkbox(&mut canvas.brush.planar_2d_brush, "No Polar Stretch")
                    .on_hover_text("Checked: Undistorted 2D brush shape at all latitudes (no polar horizontal stretching). Unchecked: 3D spherical geodesic footprint.");
                ui.label(format!("Strength: {:.0}%", canvas.brush.strength * 100.0));
                ui.add(
                    egui::Slider::new(&mut canvas.brush.strength, 0.05..=1.0).show_value(false),
                );
                ui.label(format!("Hardness: {:.0}%", canvas.brush.hardness * 100.0));
                ui.add(
                    egui::Slider::new(&mut canvas.brush.hardness, 0.0..=0.95).show_value(false),
                );

                match canvas.brush.kind {
                    BrushKind::Flatten => {
                        ui.label(format!("Target Elev: {:.0} m", canvas.brush.target_elevation_m));
                        ui.add(
                            egui::Slider::new(
                                &mut canvas.brush.target_elevation_m,
                                (planet.min_bathymetry_m as f32)..=(planet.max_elevation_m as f32),
                            )
                            .show_value(false),
                        );
                    }
                    BrushKind::PaintBathymetry => {
                        ui.label(format!("Depth Hint: {:+.2}", canvas.brush.bathymetry_value));
                        ui.add(egui::Slider::new(
                            &mut canvas.brush.bathymetry_value,
                            -1.0..=1.0,
                        ));
                    }
                    BrushKind::PaintShoreline => {
                        ui.add_space(5.0);
                        ui.label(RichText::new("Coast / Shoreline Mask:").strong().size(11.5));
                        for sm in ShorelineModifier::ALL {
                            let rgb = sm.overlay_rgb();
                            let sw = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                            ui.horizontal(|ui| {
                                let (r, _) =
                                    ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
                                ui.painter().rect_filled(r, CornerRadius::same(2), sw);
                                ui.selectable_value(
                                    &mut canvas.brush.shoreline_mod,
                                    sm,
                                    sm.label(),
                                );
                            });
                        }
                    }
                    BrushKind::PaintReliefMask => {
                        ui.add_space(5.0);
                        ui.label(
                            RichText::new("Paint Restriction (No Spill):")
                                .strong()
                                .size(11.0),
                        );
                        ui.horizontal_wrapped(|ui| {
                            for dom in terranova_tectonics::ReliefPaintDomain::ALL {
                                ui.selectable_value(
                                    &mut canvas.brush.relief_paint_domain,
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
                            let sw = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                            let short =
                                reg.label().split('/').next().unwrap_or(reg.label()).trim();
                            ui.horizontal(|ui| {
                                let (r, _) =
                                    ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                                ui.painter().rect_filled(r, CornerRadius::same(2), sw);
                                ui.selectable_value(
                                    &mut canvas.brush.relief_region,
                                    reg,
                                    short,
                                );
                            });
                        }
                    }
                    _ => {}
                }

                ui.add_space(10.0);
                ui.separator();
                if ui.button("Reset 2D Pan / Zoom").clicked() {
                    canvas.pan = [0.0, 0.0];
                    canvas.zoom = 1.0;
                    canvas.detail_active = false;
                }
            });
        });

    // 3. Right Pixel Canvas Telemetry & Quick-Sketch Strip
    egui::Panel::right("creator_pix_right")
        .resizable(true)
        .default_size(274.0)
        .min_size(235.0)
        .max_size(390.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(17, 22, 34))
                .inner_margin(egui::Margin::same(10))
                .stroke(Stroke::new(1.0, Color32::from_rgb(34, 46, 66))),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let full_w = ui.available_width().max(150.0);

                egui::Frame::NONE
                    .fill(Color32::from_rgb(20, 28, 44))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        let px_km = planet.circumference_km() / canvas.width.max(1) as f64;
                        ui.label(
                            RichText::new("PIXEL CANVAS TELEMETRY")
                                .strong()
                                .size(11.5)
                                .color(Color32::from_rgb(154, 212, 248)),
                        );
                        ui.label(format!(
                            "Grid: {}×{} (~L{}, {:.2} km/px)",
                            canvas.width,
                            canvas.height,
                            canvas.equivalent_geodesic_level(),
                            px_km
                        ));
                        ui.label(format!(
                            "Buffer RAM: ~{:.0} MB  •  Land: {:.1}%",
                            canvas.estimated_ram_mb(),
                            canvas.land_fraction_cached * 100.0
                        ));
                        ui.label(format!(
                            "Relief px: ~{}  •  Coast px: ~{}",
                            canvas.relief_painted_pixels, canvas.coast_painted_pixels
                        ));
                        if let (Some((u, v)), Some(unit)) = (canvas.hover_uv, canvas.hover_unit) {
                            let (lat, lon) = lat_lon_from_unit(unit);
                            let el = canvas.sample_elev_m_at_uv(u, v, &planet);
                            ui.label(
                                RichText::new(format!(
                                    "Cursor: {:+.2}°, {:+.2}°  |  {:+.0} m",
                                    lat.to_degrees(),
                                    lon.to_degrees(),
                                    el
                                ))
                                .monospace()
                                .size(10.5)
                                .color(Color32::from_rgb(200, 224, 245)),
                            );
                        }
                    });

                ui.add_space(8.0);
                ui.label(RichText::new("Quick Seed & Clear").strong());
                ui.horizontal(|ui| {
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut app.draft.scratch_cfg.seed));
                    if ui.small_button("🎲").clicked() {
                        app.draft.scratch_cfg.seed = app
                            .draft
                            .scratch_cfg
                            .seed
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut app.draft.scratch_cfg.land_fraction, 0.10..=0.80)
                        .text("Land %"),
                );
                if ui
                    .add(
                        egui::Button::new("Auto-Sketch Base Continents")
                            .min_size(Vec2::new(full_w, 25.0)),
                    )
                    .clicked()
                {
                    canvas.auto_sketch_continents(
                        app.draft.scratch_cfg.seed,
                        app.draft.scratch_cfg.land_fraction,
                        app.draft.scratch_cfg.continent_freq,
                        app.draft.scratch_cfg.mountain_ruggedness,
                        is_tt,
                        &planet,
                    );
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Clear Ocean").clicked() {
                        canvas.clear_ocean(is_tt, &planet);
                    }
                    if ui.small_button("Clear Relief Masks").clicked() {
                        canvas.clear_relief_masks();
                    }
                    if ui.small_button("Clear Coast Masks").clicked() {
                        canvas.clear_coast_masks();
                    }
                });

                ui.add_space(8.0);
                ui.separator();
                ui.label(
                    RichText::new("Geological Terrain Preview (Prototype)")
                        .strong()
                        .color(Color32::from_rgb(142, 224, 184)),
                );
                draw_relief_synth_controls(ui, &mut app.draft.relief_synth_cfg, "cpix_rel");
                if ui
                    .add(
                        egui::Button::new(RichText::new("✦ Synthesize Terrain Preview").strong())
                            .min_size(Vec2::new(full_w, 26.0))
                            .fill(Color32::from_rgb(38, 96, 72)),
                    )
                    .on_hover_text(
                        "Runs the geological terrain synthesizer directly onto this pixel canvas so you can prototype seeds, styles, and relief masks before creating the world (Ctrl+Z to undo)!",
                    )
                    .clicked()
                {
                    canvas.synthesize_terrain_preview(&planet, &app.draft.relief_synth_cfg);
                }

                ui.add_space(10.0);
                ui.separator();
                ui.label(
                    RichText::new("Baking to Target World Mesh")
                        .strong()
                        .color(Color32::from_rgb(142, 224, 184)),
                );
                ui.label(
                    RichText::new(format!(
                        "Zoom up to 64× to inspect & paint pixel-level details (supports up to 16384×8192 / L10). When you click 'Bake & Create World', your full pixel canvas, Coast/Shoreline masks, and Height-Biome Relief masks bake directly onto Geodesic L{}!",
                        app.draft.mesh_level
                    ))
                    .size(11.0)
                    .color(Color32::from_rgb(162, 190, 218)),
                );
            });
        });

    // 4. Full-Size Central Interactive 2D Pixel Viewport!
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_rgb(9, 13, 21)))
        .show(ui, |ui| {
            let vp_rect = ui.available_rect_before_wrap();
            active_vp_rect = Some(vp_rect);
            canvas.show_viewport(ui, &planet, tex_2d, tex_detail, vp_rect);
        });

    if let Some((lbl, task)) = pix_io {
        app.start_io_job(lbl, task);
    }

    if create_now {
        if app.stellar_return_to_workbench {
            app.close_stellar_creator();
        } else {
            app.start_create_world_from_draft();
        }
    } else if go_back {
        app.close_stellar_creator();
    }

    active_vp_rect
}

/// Full-Screen Interactive Star System & Co-Orbital Studio (`AppScreen::StellarCreator`).
/// Big zoom/pan 2D Orrery + Habitable Zone + Live Orbit Animation + Full Card-1 Physics for EVERY body!
pub fn draw_fullscreen_stellar_creator(ui: &mut egui::Ui, app: &mut AppModel) {
    let mut go_back = false;
    let mut create_now = false;
    let mut err_msg: Option<String> = None;

    // 1. Top Studio Header Bar
    egui::Panel::top("stellar_top")
        .exact_size(50.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(15, 20, 32))
                .inner_margin(egui::Margin::symmetric(14, 8))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 52, 76))),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let back_lbl = if app.stellar_return_to_workbench {
                    "← Back to Workbench (Apply)"
                } else {
                    "← Back to Project Setup"
                };
                if ui
                    .add(
                        egui::Button::new(RichText::new(back_lbl).strong())
                            .fill(Color32::from_rgb(32, 54, 86)),
                    )
                    .clicked()
                {
                    go_back = true;
                }
                ui.separator();
                ui.label(
                    RichText::new("FULL-SCREEN STELLAR SYSTEM & CO-ORBITAL CREATOR")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(154, 212, 255)),
                );
                ui.separator();
                ui.label("System:");
                ui.add(
                    egui::TextEdit::singleline(&mut app.draft.star_system.name)
                        .desired_width(155.0),
                );
                if ui.small_button("Save .tnsys").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name("star_system.tnsys")
                        .add_filter("Terranova Star System", &["tnsys", "json"])
                        .save_file()
                    {
                        if let Err(e) = app.draft.star_system.save_to_file(&path) {
                            err_msg = Some(e);
                        }
                    }
                }
                if ui.small_button("Load .tnsys").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Terranova Star System", &["tnsys", "json"])
                        .pick_file()
                    {
                        match StarSystem::load_from_file(&path) {
                            Ok(loaded) => {
                                app.stellar_selected_body_id = loaded.active_body_id;
                                app.draft.star_system = loaded;
                                app.draft.sync_from_active_system_body();
                            }
                            Err(e) => err_msg = Some(e),
                        }
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn = egui::Button::new(
                        RichText::new("✦ Create World with Active Planet →")
                            .strong()
                            .color(Color32::from_rgb(245, 252, 255)),
                    )
                    .fill(Color32::from_rgb(36, 108, 78))
                    .stroke(Stroke::new(1.2, Color32::from_rgb(94, 212, 158)));
                    if ui.add(btn).clicked() {
                        create_now = true;
                    }
                });
            });
        });

    // 2. Right Resizable Inspector: Presets, Body Roster + FULL Card-1 Settings for Selected Body!
    egui::Panel::right("stellar_right_inspector")
        .resizable(true)
        .default_size(450.0)
        .min_size(370.0)
        .max_size(640.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(17, 22, 34))
                .inner_margin(egui::Margin::same(12))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 52, 76))),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let sys = &mut app.draft.star_system;

                // System Presets
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Presets:").strong().size(11.5));
                    for pr in StarSystemPreset::ALL {
                        let short = match pr {
                            StarSystemPreset::SolarSystem => "🌍 Solar System",
                            StarSystemPreset::AstrideBinary => "Astride (Decillon+Leiner)",
                            StarSystemPreset::SolLike => "Sol-Like",
                            StarSystemPreset::BinaryStars => "Twin Stars",
                            StarSystemPreset::HabitableMoonSystem => "Habitable Moon",
                        };
                        if ui.small_button(short).clicked() {
                            *sys = StarSystem::from_preset(pr);
                            app.stellar_selected_body_id = sys.active_body_id;
                        }
                    }
                });

                ui.add_space(6.0);
                // Add Bodies Toolbar
                ui.horizontal_wrapped(|ui| {
                    let star_id = sys
                        .bodies
                        .iter()
                        .find(|b| b.kind == SystemBodyKind::Star)
                        .map(|b| b.id);
                    if ui.small_button("+ Star").clicked() {
                        let id = sys.next_body_id();
                        sys.bodies.push(SystemBody {
                            id,
                            name: format!("Star {id}"),
                            kind: SystemBodyKind::Star,
                            parent_id: None,
                            simulable: false,
                            radius_km: 600_000.0,
                            mass_ref: 0.85,
                            luminosity_solar: 0.6,
                            color_temp_k: 5_000.0,
                            orbit_distance_au: 0.12,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: 36.0,
                            auto_kepler_period: false,
                            eccentricity: 0.0,
                            inclination_deg: 0.0,
                            initial_phase_deg: 180.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [255, 206, 134],
                            planet_params: PlanetParams::default(),
                        });
                        app.stellar_selected_body_id = id;
                    }
                    if ui.small_button("+ Planet").clicked() {
                        let id = sys.next_body_id();
                        let dist = (sys
                            .bodies
                            .iter()
                            .filter(|b| b.kind != SystemBodyKind::Moon)
                            .map(|b| b.orbit_distance_au)
                            .fold(0.5_f64, f64::max)
                            + 0.45)
                            .min(30.0);
                        let mut pp = PlanetParams::default();
                        pp.name = format!("Planet {id}");
                        let per = StarSystem::kepler_period_days(1.0, dist);
                        pp.year_length_earth_days = per;
                        sys.bodies.push(SystemBody {
                            id,
                            name: format!("Planet {id}"),
                            kind: SystemBodyKind::TerrestrialPlanet,
                            parent_id: star_id,
                            simulable: true,
                            radius_km: 6_371.0,
                            mass_ref: 1.0,
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: dist,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: per,
                            auto_kepler_period: true,
                            eccentricity: 0.02,
                            inclination_deg: 0.0,
                            initial_phase_deg: (id as f64 * 67.0) % 360.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 3_000.0,
                            ring_outer_alt_km: 18_000.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [108, 198, 232],
                            planet_params: pp,
                        });
                        sys.recompute_auto_periods();
                        app.stellar_selected_body_id = id;
                    }
                    if ui.small_button("+ Gas Giant").clicked() {
                        let id = sys.next_body_id();
                        let dist = (sys
                            .bodies
                            .iter()
                            .filter(|b| b.kind != SystemBodyKind::Moon)
                            .map(|b| b.orbit_distance_au)
                            .fold(1.0_f64, f64::max)
                            + 1.0)
                            .min(40.0);
                        let mut pp = PlanetParams::default();
                        pp.name = format!("Giant {id}");
                        pp.composition = PlanetComposition::GasGiant;
                        pp.solve_from_composition_and_gravity(22.0);
                        sys.bodies.push(SystemBody {
                            id,
                            name: pp.name.clone(),
                            kind: SystemBodyKind::GasGiant,
                            parent_id: star_id,
                            simulable: false,
                            radius_km: pp.radius_km(),
                            mass_ref: pp.mass_earth(),
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: dist,
                            distance_unit: DistanceUnit::Au,
                            orbit_period_days: StarSystem::kepler_period_days(1.0, dist),
                            auto_kepler_period: true,
                            eccentricity: 0.03,
                            inclination_deg: 1.0,
                            initial_phase_deg: 140.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: true,
                            ring_inner_alt_km: 14_000.0,
                            ring_outer_alt_km: 68_000.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [222, 184, 132],
                            planet_params: pp,
                        });
                        sys.recompute_auto_periods();
                        app.stellar_selected_body_id = id;
                    }
                    if ui.small_button("+ Moon").clicked() {
                        let id = sys.next_body_id();
                        let host = sys
                            .body(app.stellar_selected_body_id)
                            .filter(|b| {
                                matches!(
                                    b.kind,
                                    SystemBodyKind::TerrestrialPlanet | SystemBodyKind::GasGiant
                                )
                            })
                            .map(|b| b.id)
                            .or_else(|| {
                                sys.bodies
                                    .iter()
                                    .find(|b| {
                                        matches!(
                                            b.kind,
                                            SystemBodyKind::TerrestrialPlanet
                                                | SystemBodyKind::GasGiant
                                        )
                                    })
                                    .map(|b| b.id)
                            });
                        let mut pp = PlanetParams::default();
                        pp.name = format!("Moon {id}");
                        pp.composition = PlanetComposition::LightRocky;
                        pp.diameter_km = 3_474.0;
                        pp.bulk_density_kg_m3 = 3_344.0;
                        sys.bodies.push(SystemBody {
                            id,
                            name: pp.name.clone(),
                            kind: SystemBodyKind::Moon,
                            parent_id: host,
                            simulable: false,
                            radius_km: pp.radius_km(),
                            mass_ref: pp.mass_earth(),
                            luminosity_solar: 0.0,
                            color_temp_k: 0.0,
                            orbit_distance_au: 384_400.0 / terranova_core::orbit::KM_PER_AU,
                            distance_unit: DistanceUnit::Km,
                            orbit_period_days: 27.32,
                            auto_kepler_period: false,
                            eccentricity: 0.02,
                            inclination_deg: 3.0,
                            initial_phase_deg: 40.0,
                            co_orbital: CoOrbitalKind::None,
                            has_rings: false,
                            ring_inner_alt_km: 0.0,
                            ring_outer_alt_km: 0.0,
                            ring_preset: RingPreset::CassiniMultiBand,
                            display_rgb: [194, 200, 212],
                            planet_params: pp,
                        });
                        app.stellar_selected_body_id = id;
                    }
                    if ui
                        .small_button("+ Binary Partner")
                        .on_hover_text("Pairs the selected planet into a Decillon–Leiner co-orbital binary barycenter!")
                        .clicked()
                    {
                        if let Some(host) = sys.body(app.stellar_selected_body_id).cloned() {
                            if host.kind == SystemBodyKind::TerrestrialPlanet {
                                let pid = sys.next_body_id();
                                let mut pp = PlanetParams::default();
                                pp.name = format!("{} Partner", host.name);
                                pp.year_length_earth_days = host.orbit_period_days.max(30.0);
                                if let Some(hm) = sys.body_mut(host.id) {
                                    hm.co_orbital = CoOrbitalKind::BinaryBarycenter {
                                        partner_id: pid,
                                        barycenter_dist_km: 180_000.0,
                                        local_orbit_days: 30.0,
                                        local_inclination_deg: 1.5,
                                        local_phase_deg: 0.0,
                                    };
                                }
                                sys.bodies.push(SystemBody {
                                    id: pid,
                                    name: pp.name.clone(),
                                    kind: SystemBodyKind::TerrestrialPlanet,
                                    parent_id: host.parent_id,
                                    simulable: true,
                                    radius_km: (host.radius_km * 0.55).clamp(1500.0, 20_000.0),
                                    mass_ref: (host.mass_ref * 0.25).max(0.1),
                                    luminosity_solar: 0.0,
                                    color_temp_k: 0.0,
                                    orbit_distance_au: host.orbit_distance_au,
                                    distance_unit: host.distance_unit,
                                    orbit_period_days: host.orbit_period_days,
                                    auto_kepler_period: false,
                                    eccentricity: host.eccentricity,
                                    inclination_deg: host.inclination_deg,
                                    initial_phase_deg: host.initial_phase_deg,
                                    co_orbital: CoOrbitalKind::BinaryBarycenter {
                                        partner_id: host.id,
                                        barycenter_dist_km: 950_000.0,
                                        local_orbit_days: 30.0,
                                        local_inclination_deg: 1.5,
                                        local_phase_deg: 180.0,
                                    },
                                    has_rings: false,
                                    ring_inner_alt_km: 0.0,
                                    ring_outer_alt_km: 0.0,
                                    ring_preset: RingPreset::CassiniMultiBand,
                                    display_rgb: [122, 212, 158],
                                    planet_params: pp,
                                });
                                app.stellar_selected_body_id = pid;
                            }
                        }
                    }
                });

                // Body Roster (click to select & edit!)
                ui.add_space(6.0);
                ui.label(
                    RichText::new("SYSTEM BODIES (Click to Edit Full Settings)")
                        .strong()
                        .size(11.5)
                        .color(Color32::from_rgb(164, 204, 245)),
                );
                let active_id = sys.active_body_id;
                ui.horizontal_wrapped(|ui| {
                    for b in &sys.bodies {
                        let is_sel = app.stellar_selected_body_id == b.id;
                        let is_act = b.id == active_id;
                        let badge = if is_act {
                            "★"
                        } else if b.simulable {
                            "●"
                        } else {
                            "○"
                        };
                        let col = Color32::from_rgb(
                            b.display_rgb[0],
                            b.display_rgb[1],
                            b.display_rgb[2],
                        );
                        let btn = egui::Button::new(
                            RichText::new(format!("{badge} {}", b.name))
                                .size(11.5)
                                .color(if is_sel { Color32::WHITE } else { col }),
                        )
                        .fill(if is_sel {
                            Color32::from_rgb(38, 76, 126)
                        } else {
                            Color32::from_rgb(22, 30, 46)
                        })
                        .stroke(Stroke::new(
                            if is_sel { 1.5 } else { 1.0 },
                            if is_act {
                                Color32::from_rgb(98, 224, 255)
                            } else {
                                Color32::from_rgb(48, 66, 94)
                            },
                        ));
                        if ui.add(btn).clicked() {
                            app.stellar_selected_body_id = b.id;
                        }
                    }
                });

                ui.add_space(8.0);
                ui.separator();

                // Full Settings for the Selected Body (Orbit + Co-Orbital + FULL Card 1 Physics + Rings!)
                let body_choices: Vec<(u32, String)> =
                    sys.bodies.iter().map(|b| (b.id, b.name.clone())).collect();
                let body_count = sys.bodies.len();
                let sel_id = app.stellar_selected_body_id;
                let mut del_body = false;
                let mut set_active = false;

                if let Some(b) = sys.body_mut(sel_id) {
                    let is_act = b.id == active_id;
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!("{} [{}]", b.name, b.kind.label()))
                                .strong()
                                .size(14.0)
                                .color(Color32::from_rgb(154, 218, 255)),
                        );
                        if b.kind.can_be_simulable() {
                            ui.checkbox(&mut b.simulable, "Simulable");
                        }
                        if b.simulable && !is_act && ui.small_button("★ Set Active World").clicked()
                        {
                            set_active = true;
                        }
                        if !is_act && body_count > 2 && ui.small_button("🗑 Delete").clicked() {
                            del_body = true;
                        }
                    });

                    ui.add_space(4.0);
                    if b.kind == SystemBodyKind::Star {
                        ui.horizontal(|ui| {
                            ui.label("Star Name:");
                            ui.text_edit_singleline(&mut b.name);
                        });
                        ui.add(
                            egui::Slider::new(&mut b.mass_ref, 0.08..=40.0)
                                .logarithmic(true)
                                .text("Mass (M☉)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut b.luminosity_solar, 0.001..=500.0)
                                .logarithmic(true)
                                .text("Luminosity (L☉)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut b.color_temp_k, 2_000.0..=30_000.0)
                                .text("Temperature (K)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut b.radius_km, 50_000.0..=5_000_000.0)
                                .logarithmic(true)
                                .text("Radius (km)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut b.orbit_distance_au, 0.0..=2.0)
                                .text("Barycenter Offset (AU)"),
                        );
                        if b.orbit_distance_au > 1e-4 {
                            ui.add(
                                egui::Slider::new(&mut b.orbit_period_days, 1.0..=2000.0)
                                    .logarithmic(true)
                                    .text("Binary Period (d)"),
                            );
                        }
                        ui.add(
                            egui::Slider::new(&mut b.inclination_deg, -89.0..=89.0)
                                .text("Orbit Tilt / Inc (°)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut b.initial_phase_deg, 0.0..=360.0)
                                .text("Start Phase (°)"),
                        );
                    } else {
                        // A. Orbital & Co-Orbital Parameters
                        egui::CollapsingHeader::new(
                            RichText::new("Orbit, Co-Orbital & Rings")
                                .strong()
                                .color(Color32::from_rgb(176, 212, 248)),
                        )
                        .id_salt(format!("st_orb_{sel_id}"))
                        .default_open(true)
                        .show(ui, |ui| {
                            // Parent body selector
                            let parent_name = b
                                .parent_id
                                .and_then(|pid| {
                                    body_choices.iter().find(|(id, _)| *id == pid).map(|x| x.1.as_str())
                                })
                                .unwrap_or("System Center");
                            egui::ComboBox::from_id_salt(format!("st_par_{sel_id}"))
                                .selected_text(format!("Orbits: {parent_name}"))
                                .show_ui(ui, |ui| {
                                    for (cid, cname) in &body_choices {
                                        if *cid != sel_id {
                                            ui.selectable_value(&mut b.parent_id, Some(*cid), cname);
                                        }
                                    }
                                });

                            ui.horizontal(|ui| {
                                ui.label("Orbit Distance:");
                                let mut d_val = b.distance_unit.from_au(b.orbit_distance_au);
                                let speed = match b.distance_unit {
                                    DistanceUnit::Au => 0.02,
                                    DistanceUnit::Km => 5_000.0,
                                    DistanceUnit::Miles => 3_000.0,
                                };
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut d_val)
                                            .speed(speed)
                                            .range(0.0001..=1e10),
                                    )
                                    .changed()
                                {
                                    b.orbit_distance_au =
                                        b.distance_unit.to_au(d_val).clamp(0.00001, 200.0);
                                }
                                egui::ComboBox::from_id_salt(format!("st_du_{sel_id}"))
                                    .width(56.0)
                                    .selected_text(b.distance_unit.label())
                                    .show_ui(ui, |ui| {
                                        for u in DistanceUnit::ALL {
                                            ui.selectable_value(&mut b.distance_unit, u, u.label());
                                        }
                                    });
                            });

                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut b.auto_kepler_period, "Auto Kepler Period");
                                ui.label("Period (d):");
                                ui.add_enabled(
                                    !b.auto_kepler_period,
                                    egui::DragValue::new(&mut b.orbit_period_days)
                                        .speed(1.0)
                                        .range(0.2..=50_000.0),
                                );
                            });

                            ui.horizontal_wrapped(|ui| {
                                ui.label("Orbit Tilt / Inc (°):");
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut b.inclination_deg)
                                            .speed(0.5)
                                            .range(-89.0..=89.0),
                                    )
                                    .changed()
                                {
                                    b.planet_params.orbital_inclination_deg = b.inclination_deg;
                                }
                                ui.label("Start Phase (°):");
                                ui.add(
                                    egui::DragValue::new(&mut b.initial_phase_deg)
                                        .speed(2.0)
                                        .range(0.0..=360.0),
                                );
                            });

                            // Co-Orbital / Binary Planet arrangement
                            if b.kind == SystemBodyKind::TerrestrialPlanet {
                                let cur_co = match b.co_orbital {
                                    CoOrbitalKind::None => 0,
                                    CoOrbitalKind::BinaryBarycenter { .. } => 1,
                                    CoOrbitalKind::TrojanL4 { .. } => 2,
                                    CoOrbitalKind::TrojanL5 { .. } => 3,
                                };
                                let mut new_co = cur_co;
                                egui::ComboBox::from_id_salt(format!("st_co_{sel_id}"))
                                    .selected_text(format!("Co-Orbital: {}", b.co_orbital.short_label()))
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut new_co, 0, "Standard Orbit");
                                        ui.selectable_value(&mut new_co, 1, "Binary Planet Pair (Barycenter)");
                                        ui.selectable_value(&mut new_co, 2, "Trojan L4 (+60°)");
                                        ui.selectable_value(&mut new_co, 3, "Trojan L5 (-60°)");
                                    });
                                if new_co != cur_co {
                                    let other_id = body_choices
                                        .iter()
                                        .find(|(id, _)| *id != sel_id)
                                        .map(|(id, _)| *id)
                                        .unwrap_or(1);
                                    b.co_orbital = match new_co {
                                        1 => CoOrbitalKind::BinaryBarycenter {
                                            partner_id: other_id,
                                            barycenter_dist_km: 250_000.0,
                                            local_orbit_days: 30.0,
                                            local_inclination_deg: 1.5,
                                            local_phase_deg: 0.0,
                                        },
                                        2 => CoOrbitalKind::TrojanL4 { host_id: other_id },
                                        3 => CoOrbitalKind::TrojanL5 { host_id: other_id },
                                        _ => CoOrbitalKind::None,
                                    };
                                }
                                if let CoOrbitalKind::BinaryBarycenter {
                                    partner_id,
                                    barycenter_dist_km,
                                    local_orbit_days,
                                    local_inclination_deg,
                                    local_phase_deg,
                                } = &mut b.co_orbital
                                {
                                    let p_name = body_choices
                                        .iter()
                                        .find(|(id, _)| id == partner_id)
                                        .map(|(_, n)| n.as_str())
                                        .unwrap_or("Partner");
                                    egui::ComboBox::from_id_salt(format!("st_bp_{sel_id}"))
                                        .selected_text(format!("Binary Partner: {p_name}"))
                                        .show_ui(ui, |ui| {
                                            for (cid, cname) in &body_choices {
                                                if *cid != sel_id {
                                                    ui.selectable_value(partner_id, *cid, cname);
                                                }
                                            }
                                        });
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Bary Dist km:");
                                        ui.add(
                                            egui::DragValue::new(barycenter_dist_km)
                                                .speed(2_000.0)
                                                .range(5_000.0..=10_000_000.0),
                                        );
                                        ui.label("Local d:");
                                        ui.add(
                                            egui::DragValue::new(local_orbit_days)
                                                .speed(0.5)
                                                .range(0.5..=2_000.0),
                                        );
                                        ui.label("Local Tilt°:");
                                        ui.add(
                                            egui::DragValue::new(local_inclination_deg)
                                                .speed(0.5)
                                                .range(-89.0..=89.0),
                                        );
                                        ui.label("Phase°:");
                                        ui.add(
                                            egui::DragValue::new(local_phase_deg)
                                                .speed(5.0)
                                                .range(0.0..=360.0),
                                        );
                                    });
                                }
                            }

                            // Rings on this body
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut b.has_rings, "Planetary Rings");
                                if b.has_rings {
                                    ui.label("Inner km:");
                                    ui.add(
                                        egui::DragValue::new(&mut b.ring_inner_alt_km)
                                            .speed(250.0)
                                            .range(200.0..=250_000.0),
                                    );
                                    ui.label("Outer km:");
                                    ui.add(
                                        egui::DragValue::new(&mut b.ring_outer_alt_km)
                                            .speed(500.0)
                                            .range(500.0..=500_000.0),
                                    );
                                }
                            });
                            if b.has_rings {
                                egui::ComboBox::from_id_salt(format!("st_rp_{sel_id}"))
                                    .selected_text(format!("Ring Bands: {}", b.ring_preset.label()))
                                    .show_ui(ui, |ui| {
                                        for rp in RingPreset::ALL {
                                            ui.selectable_value(&mut b.ring_preset, rp, rp.label());
                                        }
                                    });
                            }
                        });

                        ui.add_space(6.0);
                        // B. FULL Card-1 Planetary Physics, Composition & Reverse Gravity Editor FOR EVERY BODY!
                        egui::CollapsingHeader::new(
                            RichText::new("Planetary Physics, Composition & Gravity Solver")
                                .strong()
                                .color(Color32::from_rgb(176, 212, 248)),
                        )
                        .id_salt(format!("st_phys_{sel_id}"))
                        .default_open(true)
                        .show(ui, |ui| {
                            let allow_giant = b.kind == SystemBodyKind::GasGiant;
                            let (phys_changed, _) = draw_planet_physics_editor(
                                ui,
                                &mut b.planet_params,
                                &format!("st_body_{sel_id}"),
                                allow_giant,
                                b.kind != SystemBodyKind::GasGiant,
                            );
                            if phys_changed {
                                b.sync_body_from_planet_params();
                            }
                        });

                        if b.simulable {
                            ui.add_space(6.0);
                            egui::CollapsingHeader::new(
                                RichText::new("Altitude Bounds (Peaks / Dry Low / Sea)")
                                    .strong()
                                    .color(Color32::from_rgb(176, 212, 248)),
                            )
                            .id_salt(format!("st_alt_{sel_id}"))
                            .default_open(false)
                            .show(ui, |ui| {
                                draw_altitude_bounds_editor(ui, &mut b.planet_params);
                            });
                        }
                    }
                }

                if set_active {
                    sys.active_body_id = sel_id;
                }
                if del_body {
                    sys.bodies.retain(|b| b.id != sel_id);
                    app.stellar_selected_body_id = sys.active_body_id;
                }
                sys.recompute_auto_periods();
            });
        });

    // Keep active draft synced with the Star System
    app.draft.sync_from_active_system_body();

    // 3. Bottom Orrery Live Orbital Time Control Bar
    egui::Panel::bottom("stellar_bottom_bar")
        .exact_size(42.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(14, 19, 30))
                .inner_margin(egui::Margin::symmetric(14, 6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(36, 50, 74))),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let lbl = if app.stellar_playing {
                    "⏸ Pause Orbits"
                } else {
                    "▶ Play Orbits"
                };
                if ui.button(lbl).clicked() {
                    app.stellar_playing = !app.stellar_playing;
                }
                ui.label("Speed (d/s):");
                ui.add(
                    egui::Slider::new(&mut app.stellar_speed_days_per_s, 0.5..=200.0)
                        .logarithmic(true),
                );
                ui.separator();
                ui.label("System Clock (Earth days):");
                ui.add(
                    egui::DragValue::new(&mut app.draft.star_system.system_time_earth_days)
                        .speed(1.0)
                        .range(0.0..=1_000_000.0),
                );
                ui.separator();
                if ui.button("Reset Orrery View").clicked() {
                    app.stellar_orrery_zoom = 1.0;
                    app.stellar_orrery_pan = [0.0, 0.0];
                }
                ui.label(
                    RichText::new("Scroll: Zoom  •  RMB/Shift-Drag: Pan  •  Click Body: Select")
                        .size(11.0)
                        .color(Color32::from_rgb(146, 174, 206)),
                );
            });
        });

    // 4. Central Full-Size Interactive 2D Top-Down Star System Orrery!
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_rgb(8, 12, 20)))
        .show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(rect, Sense::click_and_drag());
            let p = ui.painter_at(rect);

            if resp.hovered() {
                let sy = ui.input(|i| i.smooth_scroll_delta.y);
                if sy.abs() > 0.1 {
                    let fac = (1.0 + sy * 0.0022).clamp(0.75, 1.35);
                    app.stellar_orrery_zoom = (app.stellar_orrery_zoom * fac).clamp(0.35, 8.0);
                }
            }
            if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
                || (ui.input(|i| i.modifiers.shift) && resp.dragged_by(egui::PointerButton::Primary))
            {
                let d = resp.drag_delta();
                app.stellar_orrery_pan[0] += d.x;
                app.stellar_orrery_pan[1] += d.y;
            }

            let sys = &app.draft.star_system;
            let center = rect.center() + Vec2::new(app.stellar_orrery_pan[0], app.stellar_orrery_pan[1]);
            let base_r_px = (rect.width().min(rect.height()) * 0.43).max(80.0) * app.stellar_orrery_zoom;
            let t_days = sys.system_time_earth_days;

            let max_au = sys
                .bodies
                .iter()
                .filter(|b| b.kind != SystemBodyKind::Moon)
                .map(|b| b.orbit_distance_au)
                .fold(0.5_f64, f64::max)
                * 1.12;
            let au_to_px = |r_au: f64| -> f32 {
                ((r_au.max(0.0) / max_au).sqrt().clamp(0.0, 2.5) as f32) * base_r_px
            };

            // Subtle Habitable Zone emerald annulus computed from total stellar luminosity!
            let total_lum: f64 = sys
                .bodies
                .iter()
                .filter(|b| b.kind == SystemBodyKind::Star)
                .map(|b| b.luminosity_solar.max(0.0))
                .sum::<f64>()
                .max(0.01);
            let hz_in = au_to_px(0.95 * total_lum.sqrt());
            let hz_out = au_to_px(1.48 * total_lum.sqrt());
            let hz_mid = 0.5 * (hz_in + hz_out);
            let hz_thick = (hz_out - hz_in).max(4.0);
            p.circle_stroke(
                center,
                hz_mid,
                Stroke::new(hz_thick, Color32::from_rgba_unmultiplied(46, 178, 118, 26)),
            );
            p.text(
                center + Vec2::new(hz_mid * 0.707, -hz_mid * 0.707),
                egui::Align2::LEFT_BOTTOM,
                "Habitable Zone",
                egui::FontId::proportional(10.5),
                Color32::from_rgba_unmultiplied(110, 224, 168, 160),
            );

            // Distance reference circles (0.5, 1.0, 2.0, 5.0 AU)
            for &au_tick in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
                if au_tick <= max_au * 1.1 {
                    let r_px = au_to_px(au_tick);
                    p.circle_stroke(
                        center,
                        r_px,
                        Stroke::new(0.7, Color32::from_rgba_unmultiplied(80, 102, 138, 42)),
                    );
                    p.text(
                        center + Vec2::new(r_px + 3.0, 2.0),
                        egui::Align2::LEFT_TOP,
                        format!("{au_tick:.1} AU"),
                        egui::FontId::monospace(9.5),
                        Color32::from_rgba_unmultiplied(128, 154, 192, 120),
                    );
                }
            }

            // Planet orbital rings
            for b in &sys.bodies {
                if matches!(
                    b.kind,
                    SystemBodyKind::TerrestrialPlanet | SystemBodyKind::GasGiant
                ) && b.orbit_distance_au > 1e-4
                {
                    let r_px = au_to_px(b.orbit_distance_au);
                    let is_sel = b.id == app.stellar_selected_body_id;
                    let is_act = b.id == sys.active_body_id;
                    p.circle_stroke(
                        center,
                        r_px,
                        Stroke::new(
                            if is_sel || is_act { 1.4 } else { 0.9 },
                            if is_sel {
                                Color32::from_rgba_unmultiplied(255, 226, 120, 165)
                            } else if is_act {
                                Color32::from_rgba_unmultiplied(108, 206, 255, 145)
                            } else {
                                Color32::from_rgba_unmultiplied(124, 152, 192, 76)
                            },
                        ),
                    );
                }
            }

            // Compute positions & render bodies
            let mut screen_pos: Vec<(u32, Pos2, f32)> = Vec::with_capacity(sys.bodies.len());
            for b in &sys.bodies {
                let pos = match b.kind {
                    SystemBodyKind::Star => {
                        if b.orbit_distance_au > 1e-4 && b.orbit_period_days > 1e-4 {
                            let ang = (b.initial_phase_deg.to_radians()
                                + (t_days / b.orbit_period_days) * std::f64::consts::TAU)
                                as f32;
                            let r = au_to_px(b.orbit_distance_au).clamp(12.0, 34.0);
                            center + Vec2::new(ang.cos() * r, ang.sin() * r)
                        } else {
                            center
                        }
                    }
                    SystemBodyKind::Moon => {
                        let parent_screen = b
                            .parent_id
                            .and_then(|pid| {
                                screen_pos.iter().find(|(id, _, _)| *id == pid).map(|x| x.1)
                            })
                            .unwrap_or(center);
                        let ang = if b.orbit_period_days > 1e-4 {
                            (b.initial_phase_deg.to_radians()
                                + (t_days / b.orbit_period_days) * std::f64::consts::TAU)
                                as f32
                        } else {
                            0.0
                        };
                        let mr = (22.0 * app.stellar_orrery_zoom.sqrt()).clamp(14.0, 42.0);
                        p.circle_stroke(
                            parent_screen,
                            mr,
                            Stroke::new(0.8, Color32::from_rgba_unmultiplied(165, 190, 224, 95)),
                        );
                        parent_screen + Vec2::new(ang.cos() * mr, ang.sin() * mr)
                    }
                    _ => {
                        let raw_au = sys.body_position_au(b.id, t_days);
                        let r_au = (raw_au.x * raw_au.x + raw_au.z * raw_au.z).sqrt();
                        let ang = raw_au.z.atan2(raw_au.x) as f32;
                        let base_r = au_to_px(r_au);
                        let mut pt = center + Vec2::new(ang.cos() * base_r, ang.sin() * base_r);

                        if let CoOrbitalKind::BinaryBarycenter {
                            barycenter_dist_km,
                            local_orbit_days,
                            local_phase_deg,
                            ..
                        } = b.co_orbital
                        {
                            let bary_r = au_to_px(b.orbit_distance_au);
                            let bary_ang = (b.initial_phase_deg.to_radians()
                                + if b.orbit_period_days > 1e-4 {
                                    (t_days / b.orbit_period_days) * std::f64::consts::TAU
                                } else {
                                    0.0
                                }) as f32;
                            let bary_pt =
                                center + Vec2::new(bary_ang.cos() * bary_r, bary_ang.sin() * bary_r);
                            let loc_ang = (local_phase_deg.to_radians()
                                + if local_orbit_days > 1e-4 {
                                    (t_days / local_orbit_days) * std::f64::consts::TAU
                                } else {
                                    0.0
                                }) as f32;
                            let vis_off = (((barycenter_dist_km / 1_400_000.0).sqrt() as f32 * 28.0)
                                * app.stellar_orrery_zoom.sqrt())
                            .clamp(9.0, 44.0);
                            p.circle_stroke(
                                bary_pt,
                                vis_off,
                                Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 232, 214, 115)),
                            );
                            pt = bary_pt + Vec2::new(loc_ang.cos() * vis_off, loc_ang.sin() * vis_off);
                        }
                        pt
                    }
                };
                let dot_r = match b.kind {
                    SystemBodyKind::Star => 13.0,
                    SystemBodyKind::GasGiant => 9.0,
                    SystemBodyKind::TerrestrialPlanet => 6.8,
                    SystemBodyKind::Moon => 4.4,
                };
                screen_pos.push((b.id, pos, dot_r));
            }

            let click_pos = if resp.clicked_by(egui::PointerButton::Primary) {
                resp.interact_pointer_pos()
            } else {
                None
            };
            let mut clicked_id = None;

            for b in &sys.bodies {
                let Some(&(_, pos, dot_r)) = screen_pos.iter().find(|(id, _, _)| *id == b.id)
                else {
                    continue;
                };
                let col = Color32::from_rgb(b.display_rgb[0], b.display_rgb[1], b.display_rgb[2]);
                if b.kind == SystemBodyKind::Star {
                    p.circle_filled(
                        pos,
                        dot_r * 2.2,
                        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36),
                    );
                }
                if b.has_rings {
                    p.circle_stroke(
                        pos,
                        dot_r + 4.5,
                        Stroke::new(1.8, Color32::from_rgba_unmultiplied(232, 214, 178, 210)),
                    );
                }
                p.circle_filled(pos, dot_r, col);

                if b.id == app.stellar_selected_body_id {
                    p.circle_stroke(
                        pos,
                        dot_r + 7.0,
                        Stroke::new(2.0, Color32::from_rgb(255, 224, 108)),
                    );
                }
                if b.id == sys.active_body_id {
                    p.circle_stroke(
                        pos,
                        dot_r + 4.5,
                        Stroke::new(1.8, Color32::from_rgb(98, 226, 255)),
                    );
                } else if b.simulable {
                    p.circle_stroke(
                        pos,
                        dot_r + 3.5,
                        Stroke::new(1.2, Color32::from_rgb(112, 232, 152)),
                    );
                }

                let sub = if b.kind == SystemBodyKind::Star {
                    format!("{:.2} L☉", b.luminosity_solar)
                } else {
                    format!(
                        "{:.2} M⊕ • {:.1} m/s²",
                        b.planet_params.mass_earth(),
                        b.planet_params.effective_gravity_ms2()
                    )
                };
                p.text(
                    pos + Vec2::new(dot_r + 7.0, -7.0),
                    egui::Align2::LEFT_TOP,
                    &b.name,
                    egui::FontId::proportional(11.5),
                    Color32::WHITE,
                );
                p.text(
                    pos + Vec2::new(dot_r + 7.0, 6.0),
                    egui::Align2::LEFT_TOP,
                    sub,
                    egui::FontId::monospace(9.5),
                    Color32::from_rgb(154, 184, 218),
                );

                if let Some(cp) = click_pos {
                    if cp.distance(pos) <= (dot_r + 12.0) {
                        clicked_id = Some(b.id);
                    }
                }
            }

            if let Some(cid) = clicked_id {
                app.stellar_selected_body_id = cid;
            }
        });

    if let Some(e) = err_msg {
        app.set_status(e, true);
    }

    if create_now {
        if app.stellar_return_to_workbench {
            app.close_stellar_creator();
        } else {
            app.start_create_world_from_draft();
        }
    } else if go_back {
        app.close_stellar_creator();
    }
}
