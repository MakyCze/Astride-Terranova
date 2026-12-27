//! Start / Welcome Screen and Full "Create New Project" World Setup Wizard.

use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2,
};
use terranova_core::{
    RingBandProfile, RingPreset, RingReferenceFrame, StarSystem, StarSystemPreset,
};
use terranova_format::{GrayscaleConversion, MapImportKind, PreviewRenderMode};
use terranova_tectonics::ScratchGenMode;

use crate::creator_screens::{
    draw_altitude_bounds_editor, draw_planet_physics_editor, draw_relief_synth_controls,
};
use crate::state::{
    AppModel, AppScreen, CreationSource, CreatorCanvasResolution, CreatorTectonicMode,
    CreatorTectonicResolution, mesh_level_description,
};
use crate::system_ui::draw_topdown_orrery;
use crate::ui::{
    draw_lights_and_occluders_editor, draw_map_import_controls, pick_and_inspect_map_file,
};

/// Clean initial launch screen (no terrain generated until the user creates or opens a project).
pub fn draw_start_screen(ui: &mut egui::Ui, app: &mut AppModel) {
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_rgb(10, 14, 24)))
        .show(ui, |ui| {
            ui.vertical_centered(|ui| {
                let avail_h = ui.available_height();
                ui.add_space((avail_h * 0.18).max(36.0));

                ui.label(
                    RichText::new("ASTRIDE — TERRANOVA")
                        .size(36.0)
                        .strong()
                        .color(Color32::from_rgb(212, 232, 255)),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new("Planetary Geology, Tectonics, Insolation & Climate Studio")
                        .size(15.0)
                        .color(Color32::from_rgb(142, 170, 210)),
                );
                ui.add_space(38.0);

                let create_btn = egui::Button::new(
                    RichText::new("✦  Create New Project")
                        .size(18.0)
                        .strong()
                        .color(Color32::from_rgb(245, 250, 255)),
                )
                .min_size(Vec2::new(320.0, 52.0))
                .fill(Color32::from_rgb(34, 72, 124))
                .stroke(Stroke::new(1.5, Color32::from_rgb(104, 168, 245)));

                if ui.add(create_btn).clicked() {
                    app.draft = Default::default();
                    app.clear_creator_editor();
                    app.screen = AppScreen::CreateProject;
                }

                ui.add_space(12.0);

                // Direct file picker right from Start Screen!
                let import_btn = egui::Button::new(
                    RichText::new("📂  Import Heightmap / Map (.png, .jpg)...")
                        .size(15.5)
                        .strong()
                        .color(Color32::from_rgb(225, 238, 252)),
                )
                .min_size(Vec2::new(320.0, 44.0))
                .fill(Color32::from_rgb(26, 48, 72))
                .stroke(Stroke::new(1.2, Color32::from_rgb(76, 128, 172)));

                if ui.add(import_btn).clicked() {
                    app.draft = Default::default();
                    app.clear_creator_editor();
                    app.draft.source = CreationSource::ImportMap;
                    match pick_and_inspect_map_file() {
                        Ok(Some((path, info))) => {
                            app.draft.import_path = Some(path);
                            app.draft.import_info = Some(info);
                            app.draft.grayscale_confirmed = info.is_grayscale;
                            app.draft.import_preview_dirty = true;
                            app.draft.import_opts.kind = MapImportKind::Heightmap {
                                min_elevation_m: app.draft.planet.min_bathymetry_m as f32,
                                max_elevation_m: app.draft.planet.max_elevation_m as f32,
                                invert: false,
                                grayscale_mode: GrayscaleConversion::LuminanceRec709,
                            };
                            app.screen = AppScreen::CreateProject;
                        }
                        Ok(None) => {
                            // User closed dialog — still open wizard on Import tab if they want to configure
                            app.screen = AppScreen::CreateProject;
                        }
                        Err(e) => app.set_status(e, true),
                    }
                }

                ui.add_space(12.0);

                let open_btn = egui::Button::new(
                    RichText::new("Open Existing Project (.terranova)")
                        .size(15.5)
                        .strong()
                        .color(Color32::from_rgb(215, 228, 245)),
                )
                .min_size(Vec2::new(320.0, 44.0))
                .fill(Color32::from_rgb(20, 29, 46))
                .stroke(Stroke::new(1.2, Color32::from_rgb(66, 94, 138)));

                if ui.add(open_btn).clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Terranova Project", &["terranova"])
                        .pick_file()
                    {
                        app.start_load_project_file(path);
                    }
                }

                ui.add_space(10.0);

                let draft_btn = egui::Button::new(
                    RichText::new("📂  Load Creator Draft (.tnpx)")
                        .size(14.5)
                        .strong()
                        .color(Color32::from_rgb(206, 232, 224)),
                )
                .min_size(Vec2::new(320.0, 38.0))
                .fill(Color32::from_rgb(20, 36, 44))
                .stroke(Stroke::new(1.1, Color32::from_rgb(62, 114, 118)));

                if ui.add(draft_btn).clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Terranova Pixel Draft (.tnpx)", &["tnpx"])
                        .pick_file()
                    {
                        app.start_load_pixel_draft(path);
                    }
                }

                if app.world.is_some() {
                    ui.add_space(16.0);
                    if ui
                        .add(
                            egui::Button::new(RichText::new("← Return to Open World").size(14.0))
                                .min_size(Vec2::new(220.0, 34.0)),
                        )
                        .clicked()
                    {
                        app.screen = AppScreen::Workbench;
                    }
                }

                ui.add_space(28.0);
                let col = if app.status_is_error {
                    Color32::from_rgb(255, 132, 120)
                } else {
                    Color32::from_rgb(130, 152, 185)
                };
                ui.label(RichText::new(&app.status_message).size(12.5).color(col));

                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.add_space((ui.available_width() - 420.0).max(0.0) * 0.5);
                    ui.checkbox(&mut app.steady_refresh, "Anti-Flicker Steady Refresh (VSync)");
                    ui.separator();
                    ui.label(
                        RichText::new(&app.gpu_adapter_info)
                            .size(11.0)
                            .color(Color32::from_rgb(112, 136, 168)),
                    );
                });
            });
        });
}

/// Full New Project Setup Screen allowing every planetary parameter, altitude/dry-basin/sea bound,
/// ring profile, star/moon distances (km/mi/AU), map source + live heightmap visualizer,
/// tectonic pre-generation / pre-slicing, and geodesic resolution (L5–L10).
pub fn draw_create_project_screen(
    ui: &mut egui::Ui,
    app: &mut AppModel,
    import_preview_tex: Option<&TextureHandle>,
    editor_preview_tex: Option<&TextureHandle>,
    tectonic_preview_tex: Option<&TextureHandle>,
) {
    egui::Panel::top("wizard_header")
        .exact_size(48.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(15, 20, 32))
                .inner_margin(egui::Margin::symmetric(16, 10))
                .stroke(Stroke::new(1.0, Color32::from_rgb(36, 48, 70))),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("← Back").clicked() {
                    app.screen = if app.world.is_some() {
                        AppScreen::Workbench
                    } else {
                        AppScreen::Start
                    };
                }
                ui.separator();
                ui.label(
                    RichText::new("NEW PLANET PROJECT SETUP")
                        .strong()
                        .size(17.0)
                        .color(Color32::from_rgb(155, 208, 255)),
                );
                ui.label(
                    RichText::new("Configure planetary physics, altitude bounds, rings, stars/moons, and map source.")
                        .size(12.5)
                        .color(Color32::from_rgb(140, 165, 198)),
                );
            });
        });

    egui::Panel::bottom("wizard_footer")
        .exact_size(54.0)
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(15, 20, 32))
                .inner_margin(egui::Margin::symmetric(16, 10))
                .stroke(Stroke::new(1.0, Color32::from_rgb(36, 48, 70))),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let status_col = if app.status_is_error {
                    Color32::from_rgb(255, 130, 120)
                } else {
                    Color32::from_rgb(155, 185, 215)
                };
                let sys_tag = if app.draft.use_star_system {
                    format!("System: {}  •  ", app.draft.star_system.name)
                } else {
                    String::new()
                };
                ui.label(
                    RichText::new(format!(
                        "{sys_tag}{}  •  D={:.0} km  •  Peaks {:+.0} m / Dry Low {:+.0} m / Sea {:+.0} m  •  L{}",
                        app.draft.planet.name,
                        app.draft.planet.diameter_km,
                        app.draft.planet.max_elevation_m,
                        app.draft.planet.min_dry_land_m,
                        app.draft.planet.min_bathymetry_m,
                        app.draft.mesh_level
                    ))
                    .size(12.5)
                    .color(status_col),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let import_ready = app.draft.source != CreationSource::ImportMap
                        || (app.draft.import_path.is_some()
                            && (!matches!(
                                app.draft.import_opts.kind,
                                MapImportKind::Heightmap { .. }
                            ) || app.draft.grayscale_confirmed));
                    let can_create = app.pending_job.is_none() && import_ready;
                    let create_btn = egui::Button::new(
                        RichText::new("✦  Create World  →")
                            .size(16.0)
                            .strong()
                            .color(Color32::from_rgb(245, 252, 255)),
                    )
                    .min_size(Vec2::new(210.0, 34.0))
                    .fill(Color32::from_rgb(36, 108, 78))
                    .stroke(Stroke::new(1.5, Color32::from_rgb(94, 212, 158)));

                    if ui.add_enabled(can_create, create_btn).clicked() {
                        app.start_create_world_from_draft();
                    }
                    if !import_ready {
                        let hint = if app.draft.import_path.is_none() {
                            "Select a map file to import first"
                        } else {
                            "Confirm grayscale conversion in step 4 first"
                        };
                        ui.label(
                            RichText::new(hint)
                                .size(12.0)
                                .color(Color32::from_rgb(248, 198, 108)),
                        );
                    }
                });
            });
        });

    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(Color32::from_rgb(11, 15, 24))
                .inner_margin(egui::Margin::same(16)),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.columns(2, |cols| {
                    draw_wizard_planet_column(&mut cols[0], app);
                    draw_wizard_map_column(
                        &mut cols[1],
                        app,
                        import_preview_tex,
                        editor_preview_tex,
                        tectonic_preview_tex,
                    );
                });
            });
        });
}

fn wizard_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::NONE
        .fill(Color32::from_rgb(18, 24, 38))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::same(12))
        .stroke(Stroke::new(1.0, Color32::from_rgb(40, 54, 78)))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .strong()
                    .size(14.0)
                    .color(Color32::from_rgb(168, 206, 248)),
            );
            ui.add_space(6.0);
            add_contents(ui);
        });
    ui.add_space(10.0);
}

fn draw_wizard_planet_column(ui: &mut egui::Ui, app: &mut AppModel) {
    // Card 1: Standalone Planetary Physics, Composition Presets & Reverse Gravity Solver
    // (works completely standalone when skipping Star System, and stays synced with the active planet when Star System is enabled!)
    wizard_card(ui, "1. Planetary Presets, Composition & Dimensions", |ui| {
        let (changed, applied_preset) = draw_planet_physics_editor(
            ui,
            &mut app.draft.planet,
            "wiz_c1",
            false,
            true,
        );
        if let Some(preset) = applied_preset {
            app.draft.apply_preset(preset);
        }
        if changed && app.draft.use_star_system {
            let aid = app.draft.star_system.active_body_id;
            if let Some(b) = app.draft.star_system.body_mut(aid) {
                b.planet_params = app.draft.planet.clone();
                b.sync_body_from_planet_params();
            }
            app.draft.star_system.recompute_auto_periods();
        }
    });

    // Card 2: Altitude Bounds
    wizard_card(ui, "2. Altitude Bounds (Peaks, Dry Depressions & Sea Depth)", |ui| {
        if draw_altitude_bounds_editor(ui, &mut app.draft.planet) {
            app.draft.import_preview_dirty = true;
            if app.draft.use_star_system {
                let aid = app.draft.star_system.active_body_id;
                if let Some(b) = app.draft.star_system.body_mut(aid) {
                    b.planet_params = app.draft.planet.clone();
                }
            }
        }
    });

    // Card 3 (Fused Star System + Planetary Rings, Stars & Companion Moons!)
    wizard_card(ui, "3. Star System, Rings & Companion Bodies", |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(
                    &mut app.draft.use_star_system,
                    "Full Star System (Multi-Planet & Co-Orbital)",
                )
                .changed()
                && app.draft.use_star_system
            {
                app.draft.sync_from_active_system_body();
            }

            let open_stellar_btn = egui::Button::new(
                RichText::new("🌌 Open Full-Screen Stellar Creator")
                    .strong()
                    .color(Color32::from_rgb(238, 248, 255)),
            )
            .fill(Color32::from_rgb(44, 68, 124))
            .stroke(Stroke::new(1.1, Color32::from_rgb(104, 168, 245)));
            if ui.add(open_stellar_btn).clicked() {
                app.open_stellar_creator();
            }
        });

        if app.draft.use_star_system {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("System Presets:").size(11.0));
                for pr in StarSystemPreset::ALL {
                    let short = match pr {
                        StarSystemPreset::SolarSystem => "🌍 Solar System",
                        StarSystemPreset::AstrideBinary => "Astride (Decillon+Leiner)",
                        StarSystemPreset::SolLike => "Sol-Like",
                        StarSystemPreset::BinaryStars => "Twin Stars",
                        StarSystemPreset::HabitableMoonSystem => "Habitable Moon",
                    };
                    if ui.small_button(short).clicked() {
                        app.draft.star_system = StarSystem::from_preset(pr);
                        app.stellar_selected_body_id = app.draft.star_system.active_body_id;
                        app.draft.sync_from_active_system_body();
                    }
                }
            });

            let orr_w = ui.available_width().clamp(220.0, 520.0);
            if let Some(clicked_id) = draw_topdown_orrery(ui, &app.draft.star_system, orr_w, 152.0) {
                app.draft.star_system.active_body_id = clicked_id;
                app.stellar_selected_body_id = clicked_id;
                app.draft.sync_from_active_system_body();
            }
            ui.label(
                RichText::new(format!(
                    "Active Starting World: {}  •  {} bodies in '{}' (Open Full-Screen Stellar Creator to edit every body's orbit, co-orbital pair, composition & physics!)",
                    app.draft.planet.name,
                    app.draft.star_system.bodies.len(),
                    app.draft.star_system.name
                ))
                .size(11.0)
                .color(Color32::from_rgb(154, 206, 236)),
            );
            ui.add_space(6.0);
            ui.separator();
        }

        // Planetary Ring System Editor (applies to standalone planet OR active star-system world)
        let max_alt = app.draft.planet.diameter_km * 3.5;
        let ring = app.draft.ensure_primary_ring();
        ui.checkbox(&mut ring.enabled, "Enable Planetary Ring System");
        if ring.enabled {
            ui.add(
                egui::Slider::new(&mut ring.inner_altitude_km, 200.0..=max_alt)
                    .logarithmic(true)
                    .text("Inner Altitude (km)"),
            );
            ui.add(
                egui::Slider::new(&mut ring.outer_altitude_km, 400.0..=(max_alt * 1.5))
                    .logarithmic(true)
                    .text("Outer Altitude (km)"),
            );
            if ring.outer_altitude_km <= ring.inner_altitude_km + 100.0 {
                ring.outer_altitude_km = ring.inner_altitude_km + 100.0;
            }
            ui.add(egui::Slider::new(&mut ring.inclination_deg, -89.0..=89.0).text("Tilt vs Eq. (°)"));
            ui.add(egui::Slider::new(&mut ring.opacity_scale, 0.05..=2.5).text("Opacity"));
            ui.horizontal(|ui| {
                ui.label("Frame:");
                for f in [
                    RingReferenceFrame::EquatorialLocked,
                    RingReferenceFrame::InertialLocked,
                ] {
                    ui.selectable_value(&mut ring.frame, f, f.label());
                }
            });

            ui.label(RichText::new("Paint Ring Density / Gaps:").size(11.5));
            let (prof_rect, prof_resp) = ui.allocate_exact_size(
                Vec2::new(ui.available_width().min(420.0), 46.0),
                Sense::click_and_drag(),
            );
            let painter = ui.painter_at(prof_rect);
            painter.rect_filled(prof_rect, CornerRadius::same(4), Color32::from_rgb(10, 14, 22));
            let bins = ring.profile.optical_depth.len();
            if (prof_resp.dragged() || prof_resp.clicked())
                && prof_resp.interact_pointer_pos().is_some()
            {
                let pos = prof_resp.interact_pointer_pos().unwrap();
                let tx = ((pos.x - prof_rect.left()) / prof_rect.width()).clamp(0.0, 1.0);
                let ty = (1.0 - (pos.y - prof_rect.top()) / prof_rect.height()).clamp(0.0, 1.0);
                let cbin = ((tx * (bins - 1) as f32).round() as isize).clamp(0, bins as isize - 1);
                let new_tau = ty * 3.0;
                for d in -2..=2 {
                    let bi = cbin + d;
                    if bi >= 0 && bi < bins as isize {
                        let w = 1.0 - (d.abs() as f32) * 0.25;
                        let cur = ring.profile.optical_depth[bi as usize];
                        ring.profile.optical_depth[bi as usize] = cur * (1.0 - w) + new_tau * w;
                    }
                }
            }
            let bar_w = prof_rect.width() / bins.max(1) as f32;
            for (i, &tau) in ring.profile.optical_depth.iter().enumerate() {
                let hf = (tau / 3.0).clamp(0.0, 1.0);
                let x0 = prof_rect.left() + i as f32 * bar_w;
                let bar = Rect::from_min_max(
                    Pos2::new(x0, prof_rect.bottom() - hf * prof_rect.height()),
                    Pos2::new(x0 + bar_w.max(1.0), prof_rect.bottom()),
                );
                let b = (95.0 + 150.0 * hf) as u8;
                painter.rect_filled(
                    bar,
                    0.0,
                    Color32::from_rgb(b, (b as f32 * 0.92) as u8, (b as f32 * 0.78) as u8),
                );
            }
            painter.rect_stroke(
                prof_rect,
                CornerRadius::same(4),
                Stroke::new(1.0, Color32::from_rgb(56, 76, 108)),
                egui::StrokeKind::Inside,
            );
        }

        if app.draft.orbit.primary_ring().is_some_and(|r| r.enabled) {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("wiz_ring_preset")
                    .selected_text(app.draft.ring_preset.label())
                    .show_ui(ui, |ui| {
                        for rp in RingPreset::ALL {
                            ui.selectable_value(&mut app.draft.ring_preset, rp, rp.label());
                        }
                    });
                if ui.button("Auto-Gen Bands").clicked() {
                    app.draft.ring_seed = app.draft.ring_seed.wrapping_add(17);
                    let rp = app.draft.ring_preset;
                    let seed = app.draft.ring_seed;
                    app.draft.ensure_primary_ring().profile =
                        RingBandProfile::generate(rp, 128, seed);
                }
                ui.checkbox(&mut app.draft.orbit.enable_ring_shine, "Ring-Shine");
            });
        }

        if app.draft.use_star_system {
            let aid = app.draft.star_system.active_body_id;
            if let Some(r) = app.draft.orbit.primary_ring().cloned() {
                if let Some(b) = app.draft.star_system.body_mut(aid) {
                    b.has_rings = r.enabled;
                    b.ring_inner_alt_km = r.inner_altitude_km;
                    b.ring_outer_alt_km = r.outer_altitude_km;
                    b.ring_preset = app.draft.ring_preset;
                }
            }
        }

        if !app.draft.use_star_system {
            ui.add_space(8.0);
            ui.separator();
            draw_lights_and_occluders_editor(ui, &mut app.draft.orbit, "wiz");
        }
    });
}

fn draw_wizard_map_column(
    ui: &mut egui::Ui,
    app: &mut AppModel,
    import_preview_tex: Option<&TextureHandle>,
    editor_preview_tex: Option<&TextureHandle>,
    tectonic_preview_tex: Option<&TextureHandle>,
) {
    wizard_card(ui, "4. Initial Map Source, Live Full-Screen Editor & Import Visualizer", |ui| {
        ui.horizontal_wrapped(|ui| {
            for src in CreationSource::ALL {
                if ui.selectable_value(&mut app.draft.source, src, src.label()).changed() {
                    if src == CreationSource::OfficialEarth {
                        let lvl = app.draft.mesh_level;
                        app.draft = crate::state::NewProjectDraft::official_earth();
                        app.draft.mesh_level = lvl;
                        app.stellar_selected_body_id = app.draft.star_system.active_body_id;
                        app.clear_creator_editor();
                    } else if src == CreationSource::AstrideSystem {
                        let lvl = app.draft.mesh_level;
                        app.draft = crate::state::NewProjectDraft::astride_system();
                        app.draft.mesh_level = lvl;
                        app.stellar_selected_body_id = app.draft.star_system.active_body_id;
                        app.clear_creator_editor();
                    } else if src == CreationSource::ImportMap
                        && app.draft.tectonic_mode == CreatorTectonicMode::SimulateFromScratch
                    {
                        app.draft.tectonic_mode = CreatorTectonicMode::PreFitToTerrain;
                    } else if matches!(
                        src,
                        CreationSource::CreateTwoTone | CreationSource::CreateHeightmap
                    ) && app.draft.tectonic_mode == CreatorTectonicMode::SimulateFromScratch
                    {
                        app.draft.tectonic_mode = CreatorTectonicMode::BackwardFromReliefMasks;
                    }
                    app.draft.import_preview_dirty = true;
                }
            }
        });
        ui.separator();

        match app.draft.source {
            CreationSource::CreateTwoTone | CreationSource::CreateHeightmap => {
                let is_tt = app.draft.source == CreationSource::CreateTwoTone;
                ui.label(
                    RichText::new(if is_tt {
                        "Draw continents, Coast/Shoreline masks (Beaches, Cliffs, Fjords, Deltas, Reefs), and 14 Height-Biome Relief Masks in the full-screen 2D live editor."
                    } else {
                        "Sculpt custom elevation (Raise/Lower/Flatten/Smooth/Noise), Coast/Shoreline masks, and Height-Biome Relief Masks on a blank Heightmap canvas in the full-screen 2D live editor."
                    })
                    .size(11.5)
                    .color(Color32::from_rgb(172, 198, 226)),
                );
                ui.add_space(6.0);

                // Selectable Canvas Resolution (Geodesic Mesh Level OR 2D Pixel Grid preset!)
                let is_pixel_mode = matches!(
                    app.draft.creator_res,
                    CreatorCanvasResolution::PixelGrid(_, _)
                );
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Canvas Resolution Mode:").strong().size(11.5));
                    if ui.selectable_label(!is_pixel_mode, "Geodesic Mesh (L5–L10)").clicked()
                        && is_pixel_mode
                    {
                        app.draft.creator_res =
                            CreatorCanvasResolution::GeodesicLevel(app.draft.mesh_level.clamp(5, 10));
                    }
                    if ui.selectable_label(is_pixel_mode, "2D Pixel Map (up to L10 / 16K)").clicked()
                        && !is_pixel_mode
                    {
                        app.draft.creator_res = CreatorCanvasResolution::PixelGrid(2048, 1024);
                        app.draft.mesh_level = app.draft.creator_res.suggested_world_level();
                    }
                });

                egui::ComboBox::from_id_salt("wiz_canvas_res_cb")
                    .selected_text(app.draft.creator_res.label())
                    .show_ui(ui, |ui| {
                        if is_pixel_mode {
                            for (pw, ph) in CreatorCanvasResolution::PIXEL_PRESETS {
                                let opt = CreatorCanvasResolution::PixelGrid(pw, ph);
                                if ui
                                    .selectable_value(&mut app.draft.creator_res, opt, opt.label())
                                    .changed()
                                {
                                    app.draft.mesh_level = opt.suggested_world_level();
                                }
                            }
                        } else {
                            for lvl in CreatorCanvasResolution::GEODESIC_OPTIONS {
                                let opt = CreatorCanvasResolution::GeodesicLevel(lvl);
                                if ui
                                    .selectable_value(&mut app.draft.creator_res, opt, opt.label())
                                    .changed()
                                {
                                    app.draft.mesh_level = lvl;
                                }
                            }
                        }
                    });

                ui.add_space(6.0);
                let has_edits = app.has_matching_creator_edits();
                ui.horizontal_wrapped(|ui| {
                    let btn_txt = if has_edits {
                        if is_tt {
                            "🗖 Resume Full-Screen Two-Tone & Mask Editor"
                        } else {
                            "🗖 Resume Full-Screen Heightmap & Mask Editor"
                        }
                    } else if is_tt {
                        "🗖 Open Full-Screen Two-Tone & Mask Editor"
                    } else {
                        "🗖 Open Full-Screen Heightmap & Mask Editor"
                    };
                    let open_btn = egui::Button::new(
                        RichText::new(btn_txt)
                            .strong()
                            .size(13.5)
                            .color(Color32::from_rgb(242, 250, 255)),
                    )
                    .min_size(Vec2::new(310.0, 34.0))
                    .fill(Color32::from_rgb(36, 78, 128))
                    .stroke(Stroke::new(1.3, Color32::from_rgb(104, 174, 248)));
                    if ui.add(open_btn).clicked() {
                        app.open_creator_map_editor(false);
                    }
                    if ui
                        .button("📂 Load Draft (.tnpx)")
                        .on_hover_text("Load a previously saved .tnpx pixel map & mask draft directly into the editor")
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Terranova Pixel Draft (.tnpx)", &["tnpx"])
                            .pick_file()
                        {
                            app.start_load_pixel_draft(path);
                        }
                    }
                    if has_edits && ui.button("Reset Canvas").clicked() {
                        app.clear_creator_editor();
                    }
                });

                if has_edits {
                    if let Some(tex) = editor_preview_tex {
                        ui.add_space(6.0);
                        let avail_w = ui.available_width().clamp(220.0, 520.0);
                        let prev_h = avail_w * 0.5;
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::new(avail_w, prev_h), Sense::click());
                        let p = ui.painter_at(rect);
                        p.image(
                            tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        p.rect_stroke(
                            rect,
                            CornerRadius::same(4),
                            Stroke::new(1.2, Color32::from_rgb(76, 134, 198)),
                            egui::StrokeKind::Inside,
                        );
                        if resp.clicked() {
                            app.open_creator_map_editor(false);
                        }
                    }
                    if let Some(ref c) = app.creator_pixel_canvas {
                        ui.label(
                            RichText::new(format!(
                                "✓ 2D Pixel Map Staged: {}×{} (~L{}, {:.0} MB) • {:.1}% Land • Click preview or button above to keep painting",
                                c.width,
                                c.height,
                                c.equivalent_geodesic_level(),
                                c.estimated_ram_mb(),
                                c.land_fraction_cached * 100.0
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(142, 224, 182)),
                        );
                    } else if let Some(ref w) = app.creator_editor_world {
                        ui.label(
                            RichText::new(format!(
                                "✓ Live Editor Staged: {:.1}% Land • {} landmasses • Click preview or button above to keep painting",
                                w.terrain.land_area_fraction(&w.mesh) * 100.0,
                                w.terrain.landmasses.len()
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(142, 224, 182)),
                        );
                    }
                }

                if is_tt {
                    ui.add_space(6.0);
                    ui.checkbox(
                        &mut app.draft.synthesize_nontectonic_on_create,
                        "Synthesize Non-Tectonic Terrain from Two-Tone & Relief Masks on Creation",
                    );
                    if app.draft.synthesize_nontectonic_on_create {
                        draw_relief_synth_controls(ui, &mut app.draft.relief_synth_cfg, "wiz_tt_rel");
                    }
                }
            }
            CreationSource::OfficialEarth => {
                ui.label(
                    RichText::new(
                        "Official Real-Earth Benchmark Preset — calibrated 1280×640 NASA/ETOPO bathymetry + topography, exact Earth dimensions (12,742 km, 9.807 m/s², 1.013 bar, 23.44° tilt, Jan 3 perihelion), Sun (1.00 L☉ / 1,361 W/m² / 5,772 K @ 1.00 AU), Moon (384,400 km / 27.32 d / 5.15° / 1,737 km), Solar System, and 8 real Earth weather stations.",
                    )
                    .size(11.5)
                    .color(Color32::from_rgb(162, 224, 202)),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for mode in PreviewRenderMode::ALL {
                        if ui
                            .selectable_value(&mut app.draft.import_preview_mode, mode, mode.label())
                            .changed()
                        {
                            app.draft.import_preview_dirty = true;
                        }
                    }
                    if ui.small_button("Reset Earth Calibration").clicked() {
                        app.draft.import_opts = terranova_format::earth_heightmap_import_options();
                        app.draft.import_preview_dirty = true;
                    }
                });
                if let Some(tex) = import_preview_tex {
                    ui.add_space(4.0);
                    let avail_w = ui.available_width().clamp(220.0, 520.0);
                    let prev_h = avail_w * 0.5;
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(avail_w, prev_h), Sense::hover());
                    let p = ui.painter_at(rect);
                    p.image(
                        tex.id(),
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    p.rect_stroke(
                        rect,
                        CornerRadius::same(4),
                        Stroke::new(1.1, Color32::from_rgb(76, 154, 134)),
                        egui::StrokeKind::Inside,
                    );
                }
                ui.label(
                    RichText::new(format!(
                        "Calibrated Coverage: {:.1}% Land / {:.1}% Ocean  •  Real Earth Target: 29.2% Land  •  8 Reference Stations Included",
                        app.draft.import_preview_land_pct,
                        (100.0 - app.draft.import_preview_land_pct).max(0.0),
                    ))
                    .size(11.0)
                    .color(Color32::from_rgb(142, 218, 192)),
                );
            }
            CreationSource::AstrideSystem => {
                ui.label(
                    RichText::new(
                        "Canonical 10-Body Astride System Preset — Astride (8,000 K / 2.56 L☉), Esaron, Xinan (+ Estris & Eros), Decillon (30,614 km, 12.56 m/s², 1.3 bar, 32h day, 675d yr, Resia 3-band rings 2,500–47,500 km) & Leiner (14,030 km, 8.73 m/s², 1.1 bar, 25h day, + Stella) Binary System, Censer, and Solice.",
                    )
                    .size(11.5)
                    .color(Color32::from_rgb(186, 182, 248)),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button("✎ Open Live Map Editor (Paint / Masks)")
                        .clicked()
                    {
                        app.open_creator_map_editor(false);
                    }
                    if ui
                        .button("📂 Switch to Import Decillon / Leiner Heightmap")
                        .clicked()
                    {
                        app.draft.source = CreationSource::ImportMap;
                        app.draft.import_preview_dirty = true;
                    }
                });
                ui.add_space(4.0);
                let cfg = &mut app.draft.scratch_cfg;
                ui.horizontal(|ui| {
                    ui.label("Procedural Seed:");
                    ui.add(egui::DragValue::new(&mut cfg.seed));
                    if ui.button("Randomize").clicked() {
                        cfg.seed = cfg.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    }
                });
                ui.add(egui::Slider::new(&mut cfg.land_fraction, 0.08..=0.85).text("Land Fraction"));
                ui.add(egui::Slider::new(&mut cfg.continent_freq, 0.9..=5.0).text("Continent Scale"));
                ui.add(
                    egui::Slider::new(&mut cfg.mountain_ruggedness, 0.0..=1.0)
                        .text("Mountain Ruggedness"),
                );
            }
            CreationSource::GenerateFromScratch => {
                if app.draft.tectonic_mode == CreatorTectonicMode::SimulateFromScratch {
                    ui.label(
                        RichText::new("Tectonic Genesis mode active (Step 6 below) — continents, mountain belts, ridges, and trenches will be simulated from tectonic plates on creation!")
                            .size(12.0)
                            .color(Color32::from_rgb(142, 224, 184)),
                    );
                } else {
                    let cfg = &mut app.draft.scratch_cfg;
                    ui.horizontal(|ui| {
                        ui.label("Generator:");
                        egui::ComboBox::from_id_salt("wizard_scratch_mode_cb")
                            .selected_text(cfg.mode.label())
                            .show_ui(ui, |ui| {
                                for m in ScratchGenMode::ALL {
                                    ui.selectable_value(&mut cfg.mode, m, m.label());
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Seed:");
                        ui.add(egui::DragValue::new(&mut cfg.seed));
                        if ui.button("Randomize").clicked() {
                            cfg.seed = cfg.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        }
                    });
                    ui.add(egui::Slider::new(&mut cfg.land_fraction, 0.08..=0.85).text("Land Fraction"));
                    ui.add(egui::Slider::new(&mut cfg.continent_freq, 0.9..=5.0).text("Continent Scale"));
                    ui.add(
                        egui::Slider::new(&mut cfg.mountain_ruggedness, 0.0..=1.0)
                            .text("Mountain Ruggedness"),
                    );
                    ui.add(
                        egui::Slider::new(&mut cfg.archipelago_amount, 0.0..=1.0)
                            .text("Islands / Archipelagos"),
                    );
                    ui.checkbox(
                        &mut cfg.two_tone_only,
                        "Generate in Two-Tone Mode (flat landmask, no heightmap)",
                    );
                }
            }
            CreationSource::ImportMap => {
                let mut err_msg: Option<String> = None;
                let changed = draw_map_import_controls(
                    ui,
                    &app.draft.planet,
                    &mut app.draft.import_path,
                    &mut app.draft.import_info,
                    &mut app.draft.grayscale_confirmed,
                    &mut app.draft.import_opts,
                    "wiz_imp",
                    &mut |e| err_msg = Some(e),
                );
                if changed {
                    app.draft.import_preview_dirty = true;
                    app.clear_creator_editor();
                }
                if let Some(e) = err_msg {
                    app.set_status(e, true);
                }

                // Live 2:1 Visualizer + Direct Full-Screen Live Editing of Imported Two-Tone & Heightmaps!
                if app.draft.import_path.is_some() {
                    let imp_ready = !matches!(
                        app.draft.import_opts.kind,
                        MapImportKind::Heightmap { .. }
                    ) || app.draft.grayscale_confirmed;
                    if imp_ready {
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Pixel Editor Resolution:").size(11.5));
                            let cur_lbl = match app.draft.creator_res {
                                CreatorCanvasResolution::PixelGrid(w, h) => {
                                    format!("{w}×{h} (~L{})", app.draft.creator_res.suggested_world_level())
                                }
                                _ => "Native Image Size (up to 16384×8192 / L10)".to_owned(),
                            };
                            egui::ComboBox::from_id_salt("wiz_imp_pix_res")
                                .selected_text(cur_lbl)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            !matches!(
                                                app.draft.creator_res,
                                                CreatorCanvasResolution::PixelGrid(_, _)
                                            ),
                                            "Native Image Size (up to 16384×8192 / L10)",
                                        )
                                        .clicked()
                                    {
                                        app.draft.creator_res =
                                            CreatorCanvasResolution::GeodesicLevel(app.draft.mesh_level);
                                    }
                                    for (pw, ph) in CreatorCanvasResolution::PIXEL_PRESETS {
                                        let opt = CreatorCanvasResolution::PixelGrid(pw, ph);
                                        if ui
                                            .selectable_value(&mut app.draft.creator_res, opt, opt.label())
                                            .changed()
                                        {
                                            app.draft.mesh_level = opt.suggested_world_level();
                                        }
                                    }
                                });
                        });
                        let has_ed = app.has_matching_creator_edits();
                        let edit_lbl = if has_ed {
                            "🗖 Resume Full-Screen 2D Pixel Map & Mask Editor"
                        } else if matches!(
                            app.draft.import_opts.kind,
                            MapImportKind::TwoToneLandmask { .. }
                        ) {
                            "🗖 Edit Imported Two-Tone + Coast/Relief Masks (up to L10)"
                        } else {
                            "🗖 Edit Imported Heightmap + Coast/Relief Masks (up to L10)"
                        };
                        ui.horizontal_wrapped(|ui| {
                            let btn = egui::Button::new(
                                RichText::new(edit_lbl)
                                    .strong()
                                    .color(Color32::from_rgb(242, 250, 255)),
                            )
                            .min_size(Vec2::new(320.0, 30.0))
                            .fill(Color32::from_rgb(36, 78, 128))
                            .stroke(Stroke::new(1.2, Color32::from_rgb(104, 174, 248)));
                            if ui.add(btn).clicked() {
                                app.open_creator_map_editor(false);
                            }
                            if has_ed && ui.button("Discard Edits").clicked() {
                                app.clear_creator_editor();
                            }
                        });
                        if let Some(ref c) = app.creator_pixel_canvas {
                            if has_ed {
                                ui.label(
                                    RichText::new(format!(
                                        "✓ Staged {}×{} (~L{}, {:.0} MB) non-mesh pixel edits + Coast & Relief Masks!",
                                        c.width,
                                        c.height,
                                        c.equivalent_geodesic_level(),
                                        c.estimated_ram_mb()
                                    ))
                                    .size(11.0)
                                    .color(Color32::from_rgb(142, 224, 182)),
                                );
                            }
                        } else if has_ed {
                            ui.label(
                                RichText::new("✓ Using your live full-screen edited version of this imported map (including any painted Coast & Relief Masks)!")
                                    .size(11.0)
                                    .color(Color32::from_rgb(142, 224, 182)),
                            );
                        }
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Live Globe Preview (2:1)")
                                .strong()
                                .size(12.0)
                                .color(Color32::from_rgb(165, 208, 248)),
                        );
                        for mode in PreviewRenderMode::ALL {
                            if ui
                                .selectable_value(&mut app.draft.import_preview_mode, mode, mode.label())
                                .changed()
                            {
                                app.draft.import_preview_dirty = true;
                            }
                        }
                        if ui.small_button("Auto-Stretch Levels").clicked() {
                            if let Some(ref src) = app.draft.import_preview_src {
                                let (lo, hi) = src.compute_auto_levels(&app.draft.import_opts);
                                app.draft.import_opts.adjustments.black_level = lo;
                                app.draft.import_opts.adjustments.white_level = hi;
                                app.draft.import_preview_dirty = true;
                            }
                        }
                    });

                    let show_tex = if app.has_matching_creator_edits() {
                        editor_preview_tex.or(import_preview_tex)
                    } else {
                        import_preview_tex
                    };
                    if let Some(tex) = show_tex {
                        let avail_w = ui.available_width().clamp(220.0, 520.0);
                        let prev_h = avail_w * 0.5;
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, prev_h), Sense::hover());
                        let p = ui.painter_at(rect);
                        p.image(
                            tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        p.rect_stroke(
                            rect,
                            CornerRadius::same(4),
                            Stroke::new(1.0, Color32::from_rgb(64, 92, 130)),
                            egui::StrokeKind::Inside,
                        );
                        p.line_segment(
                            [Pos2::new(rect.left(), rect.center().y), Pos2::new(rect.right(), rect.center().y)],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 45)),
                        );
                        p.line_segment(
                            [Pos2::new(rect.center().x, rect.top()), Pos2::new(rect.center().x, rect.bottom())],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 45)),
                        );
                    }

                    ui.label(
                        RichText::new(format!(
                            "Preview Coverage: {:.1}% Land / {:.1}% Ocean  •  Sea Datum: {:+.0} m  •  Levels [{:.2}..{:.2}]  •  γ {:.2}",
                            app.draft.import_preview_land_pct,
                            (100.0 - app.draft.import_preview_land_pct).max(0.0),
                            app.draft.planet.sea_level_m,
                            app.draft.import_opts.adjustments.black_level,
                            app.draft.import_opts.adjustments.white_level,
                            app.draft.import_opts.adjustments.gamma,
                        ))
                        .size(11.0)
                        .color(Color32::from_rgb(156, 192, 224)),
                    );
                    if matches!(app.draft.import_opts.kind, MapImportKind::TwoToneLandmask { .. }) {
                        ui.add_space(4.0);
                        ui.checkbox(
                            &mut app.draft.synthesize_nontectonic_on_create,
                            "Auto-Synthesize Non-Tectonic Terrain from Two-Tone Mask on Creation",
                        );
                        if app.draft.synthesize_nontectonic_on_create {
                            draw_relief_synth_controls(
                                ui,
                                &mut app.draft.relief_synth_cfg,
                                "wiz_imp_rel",
                            );
                        }
                    }
                }
            }
        }
    });

    wizard_card(ui, "5. Geodesic Mesh Detail Level (L5 – L11)", |ui| {
        let r_km = app.draft.planet.radius_km();
        for lvl in 5u8..=11u8 {
            let desc = mesh_level_description(lvl, r_km);
            let extra = match lvl {
                5 => " [Fastest]",
                6 => " [Recommended Interactive]",
                7 => " [High-Res Bake]",
                8 => " [Very High Detail]",
                9 => " [Ultra — ~2–4s build]",
                10 => " [Extreme 10.5M — ~8–15s build]",
                11 => " [⚠ MASSIVE 41.9M — 32 GB+ RAM required]",
                _ => "",
            };
            let lbl = if lvl >= 11 {
                RichText::new(format!("{desc}{extra}")).color(Color32::from_rgb(255, 186, 98))
            } else {
                RichText::new(format!("{desc}{extra}"))
            };
            ui.radio_value(&mut app.draft.mesh_level, lvl, lbl);
        }
        if app.draft.mesh_level >= 11 {
            ui.label(
                RichText::new("⚠ High-RAM Warning: L11 (41.9M cells) peaks at ~6–10 GB RAM and takes ~30–60s to build/solve Hydrology. Keep Weather GCM at L5–L7 for fast climate runs.")
                    .size(11.0)
                    .color(Color32::from_rgb(255, 186, 98)),
            );
        }
        ui.label(
            RichText::new("You can switch cleanly between L5–L11 at any time in the workbench (L8–L11 build asynchronously in the background).")
                .size(11.0)
                .color(Color32::from_rgb(148, 172, 202)),
        );
    });

    // Step 6: Tectonic Pre-Generation, Pre-Fitting & Pre-Slicing on World Creation!
    let is_import = app.draft.source == CreationSource::ImportMap;
    let is_custom_canvas = matches!(
        app.draft.source,
        CreationSource::CreateTwoTone | CreationSource::CreateHeightmap
    );
    wizard_card(
        ui,
        if is_import {
            "6. Tectonic Pre-Slicing from Imported Map (Optional)"
        } else {
            "6. Tectonic Pre-Generation & Pre-Calculation (Optional)"
        },
        |ui| {
            for mode in CreatorTectonicMode::ALL {
                if (is_import || is_custom_canvas)
                    && mode == CreatorTectonicMode::SimulateFromScratch
                {
                    continue;
                }
                ui.radio_value(
                    &mut app.draft.tectonic_mode,
                    mode,
                    mode.label(is_import),
                );
            }

            if app.draft.tectonic_mode != CreatorTectonicMode::None {
                ui.add_space(6.0);
                ui.separator();

                // Both Proxy L6->Upsample and Native Target Level options!
                if app.draft.mesh_level > 6 {
                    ui.label(RichText::new("Pre-Calculation Resolution Strategy:").strong().size(11.5));
                    ui.radio_value(
                        &mut app.draft.tectonic_res,
                        CreatorTectonicResolution::FastProxyThenUpsample,
                        CreatorTectonicResolution::FastProxyThenUpsample.label(),
                    );
                    ui.radio_value(
                        &mut app.draft.tectonic_res,
                        CreatorTectonicResolution::NativeTargetLevel,
                        CreatorTectonicResolution::NativeTargetLevel.label(),
                    );
                    ui.add_space(4.0);
                }

                let pcfg = &mut app.draft.plate_gen_cfg;
                ui.horizontal(|ui| {
                    ui.label("Plate Seed:");
                    ui.add(egui::DragValue::new(&mut pcfg.seed));
                    if ui.button("Randomize").clicked() {
                        pcfg.seed = pcfg
                            .seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407)
                            & 0xFFFF_FFFF;
                    }
                });
                ui.add(egui::Slider::new(&mut pcfg.plate_count, 4..=32).text("Plate Count"));
                if app.draft.tectonic_mode == CreatorTectonicMode::SimulateFromScratch {
                    ui.add(
                        egui::Slider::new(&mut pcfg.continental_plate_fraction, 0.15..=0.75)
                            .text("Continental Plate %"),
                    );
                }
                ui.add(
                    egui::Slider::new(&mut pcfg.boundary_jaggedness, 0.0..=1.0)
                        .text("Boundary Jaggedness"),
                );
                ui.add(egui::Slider::new(&mut pcfg.hotspot_count, 0..=10).text("Mantle Hotspots"));

                match app.draft.tectonic_mode {
                    CreatorTectonicMode::SimulateFromScratch => {
                        ui.add(
                            egui::Slider::new(&mut app.draft.tectonic_spinup_ma, 0.0..=200.0)
                                .text("Initial Drift Spin-Up (Ma)"),
                        );
                        ui.label(
                            RichText::new("Runs forward plate collision, subduction, rifting, mid-ocean ridges & erosion before opening the workbench.")
                                .size(11.0)
                                .color(Color32::from_rgb(148, 178, 210)),
                        );
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("🌍 Preview Tectonic Genesis (Fast L5)").strong(),
                                    )
                                    .fill(Color32::from_rgb(38, 92, 118)),
                                )
                                .clicked()
                            {
                                app.generate_tectonic_creator_preview();
                            }
                            if ui.button("🎲 Randomize & Preview").clicked() {
                                app.draft.plate_gen_cfg.seed = app
                                    .draft
                                    .plate_gen_cfg
                                    .seed
                                    .wrapping_mul(6364136223846793005)
                                    .wrapping_add(1442695040888963407)
                                    & 0xFFFF_FFFF;
                                app.generate_tectonic_creator_preview();
                            }
                        });
                        if let Some(tex) = tectonic_preview_tex {
                            ui.add_space(4.0);
                            let avail_w = ui.available_width().clamp(220.0, 500.0);
                            let prev_h = avail_w * 0.5;
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::new(avail_w, prev_h), Sense::hover());
                            ui.painter_at(rect).image(
                                tex.id(),
                                rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                            ui.painter_at(rect).rect_stroke(
                                rect,
                                CornerRadius::same(4),
                                Stroke::new(1.0, Color32::from_rgb(64, 96, 134)),
                                egui::StrokeKind::Inside,
                            );
                            if !app.tectonic_preview_summary.is_empty() {
                                ui.label(
                                    RichText::new(&app.tectonic_preview_summary)
                                        .size(10.5)
                                        .color(Color32::from_rgb(154, 224, 194)),
                                );
                            }
                        }
                    }
                    CreatorTectonicMode::PreFitToTerrain => {
                        ui.add(
                            egui::Slider::new(&mut app.draft.prefit_relief_ma, 0.0..=60.0)
                                .text("Optional Relief Synthesis (Ma)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut app.draft.prefit_coastline_lock, 0.0..=1.0)
                                .text("Coastline Lock (1.0 = Exact)"),
                        );
                        ui.label(
                            RichText::new("Set Relief Synthesis to 0 Ma to pre-slice plates & boundaries without altering your map's elevations; raise it to synthesize mountain relief along plate sutures.")
                                .size(11.0)
                                .color(Color32::from_rgb(148, 178, 210)),
                        );
                    }
                    CreatorTectonicMode::BackwardFromReliefMasks => {
                        ui.label(
                            RichText::new("Backwards Tectonic Inference: automatically snaps plate sutures along your painted Mountains, Extreme Peaks, Cliffs, Rift Valleys, Ocean Ridges & Trenches, and solves Euler drift poles so boundaries match your terrain!")
                                .size(11.0)
                                .color(Color32::from_rgb(148, 224, 188)),
                        );
                    }
                    CreatorTectonicMode::None => {}
                }
            }
        },
    );

    wizard_card(ui, "7. Initial Coastline Pre-Processing (Optional)", |ui| {
        ui.checkbox(
            &mut app.draft.apply_coastline_pass_on_create,
            "Apply coastline smoothing / fractal naturalizer on creation",
        );
        if app.draft.apply_coastline_pass_on_create {
            let co = &mut app.draft.coastline_opts;
            ui.checkbox(&mut co.macro_smooth_enabled, "Macro Coastline Smoothing");
            if co.macro_smooth_enabled {
                ui.add(egui::Slider::new(&mut co.macro_smooth_iterations, 1..=16).text("Passes"));
            }
            ui.checkbox(
                &mut co.fractal_detail_enabled,
                "Scale-Aware Fractal Bays & Headlands",
            );
            if co.fractal_detail_enabled {
                ui.add(egui::Slider::new(&mut co.fractal_amplitude, 0.05..=1.0).text("Amplitude"));
            }
        }
    });
}
