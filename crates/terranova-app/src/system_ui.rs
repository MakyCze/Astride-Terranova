//! Reusable Star System Builder & Compact Top-Down 2D System Orrery.

use std::f32::consts::TAU as TAU32;

use eframe::egui::{self, Color32, CornerRadius, Pos2, RichText, Sense, Stroke, Vec2};
use terranova_core::{
    CoOrbitalKind, DistanceUnit, PlanetParams, RingPreset, StarSystem, StarSystemPreset,
    SystemBody, SystemBodyKind,
};

/// Interactive 2D Top-Down Star System Orrery Map.
/// Returns `Some(body_id)` if the user clicks a simulable planet/moon directly on the map!
pub fn draw_topdown_orrery(
    ui: &mut egui::Ui,
    sys: &StarSystem,
    width: f32,
    height: f32,
) -> Option<u32> {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(9, 13, 22));
    p.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, Color32::from_rgb(48, 68, 98)),
        egui::StrokeKind::Inside,
    );

    let center = rect.center();
    let max_r_px = (rect.width().min(rect.height()) * 0.44).max(36.0);
    let t_days = sys.system_time_earth_days;

    // Determine max heliocentric orbital radius (AU) for sqrt-compressed framing
    let max_au = sys
        .bodies
        .iter()
        .filter(|b| b.kind != SystemBodyKind::Moon)
        .map(|b| b.orbit_distance_au)
        .fold(0.5_f64, f64::max)
        * 1.08;

    let au_to_px = |r_au: f64| -> f32 {
        ((r_au.max(0.0) / max_au).sqrt().clamp(0.0, 1.0) as f32) * max_r_px
    };

    // 1. Draw planet orbital rings
    for b in &sys.bodies {
        if matches!(
            b.kind,
            SystemBodyKind::TerrestrialPlanet | SystemBodyKind::GasGiant
        ) && b.orbit_distance_au > 1e-4
        {
            let r_px = au_to_px(b.orbit_distance_au);
            let is_active = b.id == sys.active_body_id;
            p.circle_stroke(
                center,
                r_px,
                Stroke::new(
                    if is_active { 1.2 } else { 0.8 },
                    if is_active {
                        Color32::from_rgba_unmultiplied(108, 198, 255, 135)
                    } else {
                        Color32::from_rgba_unmultiplied(120, 148, 188, 65)
                    },
                ),
            );
        }
    }

    // 2. Compute screen positions in 2 passes (Stars & Planets first, then Moons) so a moon
    //    listed before its parent planet still resolves its parent's exact screen coordinates!
    let mut screen_pos: Vec<(u32, Pos2, f32)> = Vec::with_capacity(sys.bodies.len());
    for pass in 0..2 {
        for b in &sys.bodies {
            let is_moon = b.kind == SystemBodyKind::Moon;
            if (pass == 0 && is_moon) || (pass == 1 && !is_moon) {
                continue;
            }
            let pos = match b.kind {
            SystemBodyKind::Star => {
                if b.orbit_distance_au > 1e-4 && b.orbit_period_days > 1e-4 {
                    let ang = (b.initial_phase_deg.to_radians()
                        + (t_days / b.orbit_period_days) * std::f64::consts::TAU)
                        as f32;
                    let r = (au_to_px(b.orbit_distance_au)).clamp(7.0, 18.0);
                    center + Vec2::new(ang.cos() * r, ang.sin() * r)
                } else {
                    center
                }
            }
            SystemBodyKind::Moon => {
                // Place moon neatly around its parent planet's rendered position
                let parent_screen = b
                    .parent_id
                    .and_then(|pid| screen_pos.iter().find(|(id, _, _)| *id == pid).map(|x| x.1))
                    .unwrap_or(center);
                let ang = if b.orbit_period_days > 1e-4 {
                    (b.initial_phase_deg.to_radians()
                        + (t_days / b.orbit_period_days) * std::f64::consts::TAU)
                        as f32
                } else {
                    0.0
                };
                let mr = 14.0_f32;
                p.circle_stroke(
                    parent_screen,
                    mr,
                    Stroke::new(0.7, Color32::from_rgba_unmultiplied(150, 175, 210, 85)),
                );
                parent_screen + Vec2::new(ang.cos() * mr, ang.sin() * mr)
            }
            _ => {
                let raw_au = sys.body_position_au(b.id, t_days);
                let r_au = (raw_au.x * raw_au.x + raw_au.z * raw_au.z).sqrt();
                let ang = raw_au.z.atan2(raw_au.x) as f32;
                let base_r = au_to_px(r_au);
                let mut pt = center + Vec2::new(ang.cos() * base_r, ang.sin() * base_r);

                // Magnify binary barycenter separation visually so Decillon & Leiner visibly orbit each other!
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
                    let bary_pt = center + Vec2::new(bary_ang.cos() * bary_r, bary_ang.sin() * bary_r);
                    let loc_ang = (local_phase_deg.to_radians()
                        + if local_orbit_days > 1e-4 {
                            (t_days / local_orbit_days) * std::f64::consts::TAU
                        } else {
                            0.0
                        }) as f32;
                    let vis_off = ((barycenter_dist_km / 1_400_000.0).sqrt() as f32 * 16.0).clamp(5.0, 20.0);
                    p.circle_stroke(
                        bary_pt,
                        vis_off,
                        Stroke::new(0.7, Color32::from_rgba_unmultiplied(110, 224, 210, 95)),
                    );
                    pt = bary_pt + Vec2::new(loc_ang.cos() * vis_off, loc_ang.sin() * vis_off);
                }
                pt
            }
        };

        let dot_r = match b.kind {
            SystemBodyKind::Star => 8.5,
            SystemBodyKind::GasGiant => 6.2,
            SystemBodyKind::TerrestrialPlanet => 4.8,
            SystemBodyKind::Moon => 3.2,
        };
            screen_pos.push((b.id, pos, dot_r));
        }
    }

    // 3. Render bodies, rings, simulable badges & labels
    let mut clicked_body = None;
    let click_pos = if resp.clicked() {
        resp.interact_pointer_pos()
    } else {
        None
    };

    for b in &sys.bodies {
        let Some(&(_, pos, dot_r)) = screen_pos.iter().find(|(id, _, _)| *id == b.id) else {
            continue;
        };
        let col = Color32::from_rgb(b.display_rgb[0], b.display_rgb[1], b.display_rgb[2]);
        if b.kind == SystemBodyKind::Star {
            p.circle_filled(
                pos,
                dot_r * 1.9,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 42),
            );
        }
        if b.has_rings {
            p.circle_stroke(
                pos,
                dot_r + 3.4,
                Stroke::new(1.3, Color32::from_rgba_unmultiplied(228, 212, 178, 195)),
            );
        }
        p.circle_filled(pos, dot_r, col);

        if b.id == sys.active_body_id {
            p.circle_stroke(pos, dot_r + 4.5, Stroke::new(1.8, Color32::from_rgb(98, 226, 255)));
        } else if b.simulable {
            p.circle_stroke(pos, dot_r + 3.0, Stroke::new(1.2, Color32::from_rgb(112, 232, 152)));
        }

        let lbl_col = if b.id == sys.active_body_id {
            Color32::WHITE
        } else if b.simulable {
            Color32::from_rgb(154, 236, 184)
        } else {
            Color32::from_rgb(156, 178, 206)
        };
        p.text(
            pos + Vec2::new(dot_r + 4.0, -5.0),
            egui::Align2::LEFT_TOP,
            &b.name,
            egui::FontId::proportional(10.0),
            lbl_col,
        );

        if let Some(cp) = click_pos {
            if b.simulable && cp.distance(pos) <= (dot_r + 9.0) {
                clicked_body = Some(b.id);
            }
        }
    }

    // Header badge inside Orrery
    p.text(
        rect.left_top() + Vec2::new(8.0, 6.0),
        egui::Align2::LEFT_TOP,
        format!(
            "{}  •  t = {:.1} d  (Click green/cyan world to switch)",
            sys.name, sys.system_time_earth_days
        ),
        egui::FontId::monospace(9.5),
        Color32::from_rgb(158, 190, 224),
    );
    let _ = TAU32;
    clicked_body
}

/// Reusable Star System editor used in BOTH the New Project Creator and the Workbench Planet/System tab.
/// Sets `switch_to_body` when the user clicks "Switch" or clicks a simulable planet in the Orrery.
pub fn draw_star_system_editor(
    ui: &mut egui::Ui,
    sys: &mut StarSystem,
    id_prefix: &str,
    switch_to_body: &mut Option<u32>,
    on_error: &mut dyn FnMut(String),
) -> bool {
    let mut changed = false;

    ui.horizontal_wrapped(|ui| {
        ui.label("System:");
        changed |= ui
            .add(egui::TextEdit::singleline(&mut sys.name).desired_width(145.0))
            .changed();
        if ui.small_button("Save .tnsys").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("star_system.tnsys")
                .add_filter("Terranova Star System", &["tnsys", "json"])
                .save_file()
            {
                if let Err(e) = sys.save_to_file(&path) {
                    on_error(e);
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
                        *sys = loaded;
                        changed = true;
                    }
                    Err(e) => on_error(e),
                }
            }
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Presets:").size(11.0));
        for p in StarSystemPreset::ALL {
            let short = match p {
                StarSystemPreset::SolarSystem => "🌍 Solar System",
                StarSystemPreset::AstrideBinary => "Astride (Decillon+Leiner)",
                StarSystemPreset::SolLike => "Sol-Like",
                StarSystemPreset::BinaryStars => "Twin Stars",
                StarSystemPreset::HabitableMoonSystem => "Habitable Moon",
            };
            if ui.small_button(short).clicked() {
                *sys = StarSystem::from_preset(p);
                *switch_to_body = Some(sys.active_body_id);
                changed = true;
            }
        }
    });

    // Live 2D Top-Down System Orrery Map!
    let orr_w = ui.available_width().clamp(220.0, 520.0);
    if let Some(clicked_id) = draw_topdown_orrery(ui, sys, orr_w, 168.0) {
        *switch_to_body = Some(clicked_id);
    }

    // Add bodies toolbar
    ui.add_space(4.0);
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
                mass_ref: 0.8,
                luminosity_solar: 0.55,
                color_temp_k: 4_900.0,
                orbit_distance_au: 0.12,
                distance_unit: DistanceUnit::Au,
                orbit_period_days: 35.0,
                auto_kepler_period: false,
                eccentricity: 0.0,
                inclination_deg: 0.0,
                initial_phase_deg: 180.0,
                co_orbital: CoOrbitalKind::None,
                has_rings: false,
                ring_inner_alt_km: 0.0,
                ring_outer_alt_km: 0.0,
                ring_preset: RingPreset::CassiniMultiBand,
                display_rgb: [255, 198, 128],
                planet_params: PlanetParams::default(),
            });
            changed = true;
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
                .min(25.0);
            let mut pp = PlanetParams::default();
            pp.name = format!("Planet {id}");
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
                orbit_period_days: StarSystem::kepler_period_days(1.0, dist),
                auto_kepler_period: true,
                eccentricity: 0.02,
                inclination_deg: 0.0,
                initial_phase_deg: (id as f64 * 72.0) % 360.0,
                co_orbital: CoOrbitalKind::None,
                has_rings: false,
                ring_inner_alt_km: 3_000.0,
                ring_outer_alt_km: 18_000.0,
                ring_preset: RingPreset::CassiniMultiBand,
                display_rgb: [108, 196, 224],
                planet_params: pp,
            });
            sys.recompute_auto_periods();
            changed = true;
        }
        if ui.small_button("+ Gas Giant").clicked() {
            let id = sys.next_body_id();
            let dist = (sys
                .bodies
                .iter()
                .filter(|b| b.kind != SystemBodyKind::Moon)
                .map(|b| b.orbit_distance_au)
                .fold(1.0_f64, f64::max)
                + 0.9)
                .min(40.0);
            sys.bodies.push(SystemBody {
                id,
                name: format!("Giant {id}"),
                kind: SystemBodyKind::GasGiant,
                parent_id: star_id,
                simulable: false,
                radius_km: 52_000.0,
                mass_ref: 120.0,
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
                display_rgb: [216, 178, 126],
                planet_params: PlanetParams::default(),
            });
            sys.recompute_auto_periods();
            changed = true;
        }
        if ui.small_button("+ Moon").clicked() {
            let id = sys.next_body_id();
            // Never parent a moon to a Star — prefer active body if non-star, else first non-star planet/giant
            let host = sys
                .body(sys.active_body_id)
                .filter(|b| matches!(b.kind, SystemBodyKind::TerrestrialPlanet | SystemBodyKind::GasGiant))
                .map(|b| b.id)
                .or_else(|| {
                    sys.bodies
                        .iter()
                        .find(|b| {
                            matches!(
                                b.kind,
                                SystemBodyKind::TerrestrialPlanet | SystemBodyKind::GasGiant
                            )
                        })
                        .map(|b| b.id)
                });
            let mut pp = PlanetParams::default();
            pp.name = format!("Moon {id}");
            pp.diameter_km = 3_400.0;
            sys.bodies.push(SystemBody {
                id,
                name: format!("Moon {id}"),
                kind: SystemBodyKind::Moon,
                parent_id: host,
                simulable: false,
                radius_km: 1_700.0,
                mass_ref: 0.015,
                luminosity_solar: 0.0,
                color_temp_k: 0.0,
                orbit_distance_au: 320_000.0 / terranova_core::orbit::KM_PER_AU,
                distance_unit: DistanceUnit::Km,
                orbit_period_days: 22.0,
                auto_kepler_period: false,
                eccentricity: 0.02,
                inclination_deg: 3.0,
                initial_phase_deg: 40.0,
                co_orbital: CoOrbitalKind::None,
                has_rings: false,
                ring_inner_alt_km: 0.0,
                ring_outer_alt_km: 0.0,
                ring_preset: RingPreset::CassiniMultiBand,
                display_rgb: [192, 198, 210],
                planet_params: pp,
            });
            changed = true;
        }
        if ui
            .small_button("+ Binary Partner")
            .on_hover_text("Pairs the active planet into a Decillon–Leiner co-orbital binary barycenter!")
            .clicked()
        {
            if let Some(active) = sys.body(sys.active_body_id).cloned() {
                if active.kind == SystemBodyKind::TerrestrialPlanet {
                    let partner_id = sys.next_body_id();
                    let mut pp = PlanetParams::default();
                    pp.name = format!("{} B", active.name);
                    pp.year_length_earth_days = active.orbit_period_days.max(30.0);
                    if let Some(a_mut) = sys.body_mut(active.id) {
                        a_mut.co_orbital = CoOrbitalKind::BinaryBarycenter {
                            partner_id,
                            barycenter_dist_km: 180_000.0,
                            local_orbit_days: 30.0,
                            local_inclination_deg: 1.5,
                            local_phase_deg: 0.0,
                        };
                    }
                    sys.bodies.push(SystemBody {
                        id: partner_id,
                        name: format!("{} Partner", active.name),
                        kind: SystemBodyKind::TerrestrialPlanet,
                        parent_id: active.parent_id,
                        simulable: true,
                        radius_km: (active.radius_km * 0.55).clamp(1500.0, 20_000.0),
                        mass_ref: (active.mass_ref * 0.25).max(0.1),
                        luminosity_solar: 0.0,
                        color_temp_k: 0.0,
                        orbit_distance_au: active.orbit_distance_au,
                        distance_unit: active.distance_unit,
                        orbit_period_days: active.orbit_period_days,
                        auto_kepler_period: false,
                        eccentricity: active.eccentricity,
                        inclination_deg: active.inclination_deg,
                        initial_phase_deg: active.initial_phase_deg,
                        co_orbital: CoOrbitalKind::BinaryBarycenter {
                            partner_id: active.id,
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
                    changed = true;
                }
            }
        }
    });

    // Editable list of system bodies
    ui.add_space(4.0);
    let body_choices: Vec<(u32, String)> = sys
        .bodies
        .iter()
        .map(|b| (b.id, b.name.clone()))
        .collect();
    let active_id = sys.active_body_id;
    let mut del_id = None;

    for idx in 0..sys.bodies.len() {
        let b_id = sys.bodies[idx].id;
        let is_active = b_id == active_id;
        let b_name = sys.bodies[idx].name.clone();
        let b_kind = sys.bodies[idx].kind;
        let b_sim = sys.bodies[idx].simulable;

        let hdr = format!(
            "{} {}  [{}]{}",
            if is_active { "★" } else if b_sim { "●" } else { "○" },
            b_name,
            b_kind.label(),
            if is_active { " — ACTIVE" } else { "" }
        );

        egui::CollapsingHeader::new(RichText::new(hdr).size(11.5).color(if is_active {
            Color32::from_rgb(122, 224, 255)
        } else if b_sim {
            Color32::from_rgb(154, 232, 184)
        } else {
            Color32::from_rgb(184, 198, 218)
        }))
        .id_salt(format!("{id_prefix}_body_{b_id}"))
        .default_open(is_active)
        .show(ui, |ui| {
            let body_count = sys.bodies.len();
            let b = &mut sys.bodies[idx];
            ui.horizontal(|ui| {
                ui.label("Name:");
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut b.name).desired_width(130.0))
                    .changed();
                if b.kind.can_be_simulable() {
                    changed |= ui.checkbox(&mut b.simulable, "Simulable").changed();
                }
                if b.simulable && !is_active && ui.small_button("Switch To").clicked() {
                    *switch_to_body = Some(b_id);
                }
                if b_id != active_id && body_count > 2 && ui.small_button("×").clicked() {
                    del_id = Some(b_id);
                }
            });

            if b.kind == SystemBodyKind::Star {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Mass (M☉):");
                    changed |= ui
                        .add(egui::DragValue::new(&mut b.mass_ref).speed(0.05).range(0.08..=50.0))
                        .changed();
                    ui.label("Lum (L☉):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut b.luminosity_solar)
                                .speed(0.05)
                                .range(0.001..=1000.0),
                        )
                        .changed();
                    ui.label("Temp (K):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut b.color_temp_k)
                                .speed(50.0)
                                .range(2000.0..=30000.0),
                        )
                        .changed();
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Orbit Tilt (°):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut b.inclination_deg)
                                .speed(0.5)
                                .range(-89.0..=89.0),
                        )
                        .changed();
                    ui.label("Phase (°):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut b.initial_phase_deg)
                                .speed(2.0)
                                .range(0.0..=360.0),
                        )
                        .changed();
                });
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Radius (km):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut b.radius_km)
                                .speed(50.0)
                                .range(100.0..=120_000.0),
                        )
                        .changed();
                    ui.label("Mass (M⊕):");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut b.mass_ref)
                                .speed(0.1)
                                .range(0.0001..=5000.0),
                        )
                        .changed();
                });

                // Orbit distance with km / miles / AU selector!
                ui.horizontal(|ui| {
                    ui.label("Orbit Dist:");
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
                        b.orbit_distance_au = b.distance_unit.to_au(d_val).clamp(0.00001, 200.0);
                        changed = true;
                    }
                    egui::ComboBox::from_id_salt(format!("{id_prefix}_du_{b_id}"))
                        .width(56.0)
                        .selected_text(b.distance_unit.label())
                        .show_ui(ui, |ui| {
                            for u in DistanceUnit::ALL {
                                ui.selectable_value(&mut b.distance_unit, u, u.label());
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    changed |= ui.checkbox(&mut b.auto_kepler_period, "Auto Kepler").changed();
                    ui.label("Period (d):");
                    changed |= ui
                        .add_enabled(
                            !b.auto_kepler_period,
                            egui::DragValue::new(&mut b.orbit_period_days)
                                .speed(1.0)
                                .range(0.2..=50_000.0),
                        )
                        .changed();
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Ecc:");
                    changed |= ui
                        .add(egui::DragValue::new(&mut b.eccentricity).speed(0.005).range(0.0..=0.75))
                        .changed();
                    ui.label("Inc (°):");
                    changed |= ui
                        .add(egui::DragValue::new(&mut b.inclination_deg).speed(0.5).range(-89.0..=89.0))
                        .changed();
                    ui.label("Phase (°):");
                    changed |= ui
                        .add(egui::DragValue::new(&mut b.initial_phase_deg).speed(2.0).range(0.0..=360.0))
                        .changed();
                });

                // Co-Orbital / Binary Planet arrangement controls!
                if b.kind == SystemBodyKind::TerrestrialPlanet {
                    let cur_co = match b.co_orbital {
                        CoOrbitalKind::None => 0,
                        CoOrbitalKind::BinaryBarycenter { .. } => 1,
                        CoOrbitalKind::TrojanL4 { .. } => 2,
                        CoOrbitalKind::TrojanL5 { .. } => 3,
                    };
                    let mut new_co = cur_co;
                    egui::ComboBox::from_id_salt(format!("{id_prefix}_coorb_{b_id}"))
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
                            .find(|(id, _)| *id != b_id)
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
                        changed = true;
                    }
                    match &mut b.co_orbital {
                        CoOrbitalKind::BinaryBarycenter {
                            partner_id,
                            barycenter_dist_km,
                            local_orbit_days,
                            local_inclination_deg,
                            local_phase_deg,
                        } => {
                            let partner_name = body_choices
                                .iter()
                                .find(|(id, _)| id == partner_id)
                                .map(|(_, n)| n.as_str())
                                .unwrap_or("Partner");
                            egui::ComboBox::from_id_salt(format!("{id_prefix}_bp_{b_id}"))
                                .selected_text(format!("Partner: {partner_name}"))
                                .show_ui(ui, |ui| {
                                    for (cid, cname) in &body_choices {
                                        if *cid != b_id {
                                            if ui.selectable_value(partner_id, *cid, cname).changed() {
                                                changed = true;
                                            }
                                        }
                                    }
                                });
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Bary Dist (km):");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(barycenter_dist_km)
                                            .speed(2_000.0)
                                            .range(5_000.0..=10_000_000.0),
                                    )
                                    .changed();
                                ui.label("Local Orbit (d):");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(local_orbit_days)
                                            .speed(0.5)
                                            .range(0.5..=2_000.0),
                                    )
                                    .changed();
                                ui.label("Tilt (°):");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(local_inclination_deg)
                                            .speed(0.5)
                                            .range(-89.0..=89.0),
                                    )
                                    .changed();
                                ui.label("Phase (°):");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(local_phase_deg)
                                            .speed(5.0)
                                            .range(0.0..=360.0),
                                    )
                                    .changed();
                            });
                        }
                        CoOrbitalKind::TrojanL4 { host_id }
                        | CoOrbitalKind::TrojanL5 { host_id } => {
                            let host_name = body_choices
                                .iter()
                                .find(|(id, _)| id == host_id)
                                .map(|(_, n)| n.as_str())
                                .unwrap_or("Host");
                            egui::ComboBox::from_id_salt(format!("{id_prefix}_tr_{b_id}"))
                                .selected_text(format!("Co-Orbital Host: {host_name}"))
                                .show_ui(ui, |ui| {
                                    for (cid, cname) in &body_choices {
                                        if *cid != b_id {
                                            if ui.selectable_value(host_id, *cid, cname).changed() {
                                                changed = true;
                                            }
                                        }
                                    }
                                });
                        }
                        CoOrbitalKind::None => {}
                    }
                }

                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut b.has_rings, "Rings").changed();
                    if b.has_rings {
                        ui.label("Alt km:");
                        changed |= ui
                            .add(egui::DragValue::new(&mut b.ring_inner_alt_km).speed(250.0).range(200.0..=200_000.0))
                            .changed();
                        ui.label("–");
                        changed |= ui
                            .add(egui::DragValue::new(&mut b.ring_outer_alt_km).speed(500.0).range(500.0..=500_000.0))
                            .changed();
                    }
                });
            }
            b.sync_planet_params_from_body();
        });
    }

    if let Some(rm_id) = del_id {
        sys.bodies.retain(|b| b.id != rm_id);
        let fallback_star = sys
            .bodies
            .iter()
            .find(|b| b.kind == SystemBodyKind::Star)
            .map(|b| b.id);
        for b in &mut sys.bodies {
            if b.parent_id == Some(rm_id) {
                b.parent_id = if b.kind == SystemBodyKind::Moon {
                    None
                } else {
                    fallback_star
                };
            }
            match b.co_orbital {
                CoOrbitalKind::BinaryBarycenter { partner_id, .. } if partner_id == rm_id => {
                    b.co_orbital = CoOrbitalKind::None;
                }
                CoOrbitalKind::TrojanL4 { host_id } | CoOrbitalKind::TrojanL5 { host_id }
                    if host_id == rm_id =>
                {
                    b.co_orbital = CoOrbitalKind::None;
                }
                _ => {}
            }
        }
        if sys.active_body_id == rm_id {
            if let Some(next_sim) = sys.bodies.iter().find(|b| b.simulable).map(|b| b.id) {
                sys.active_body_id = next_sim;
            }
        }
        changed = true;
    }
    if changed {
        sys.recompute_auto_periods();
    }
    changed
}
