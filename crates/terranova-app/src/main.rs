//! Astride-Terranova — Standalone Planetary Geology, Tectonics & Climate Studio.

mod creator_screens;
mod pixel_canvas;
mod render_2d;
mod render_3d;
mod state;
mod system_ui;
mod ui;
mod wizard;

use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, RichText, Stroke, TextureHandle,
    TextureOptions, Vec2,
};

use crate::creator_screens::{
    draw_fullscreen_creator_map_editor, draw_fullscreen_stellar_creator,
};
use crate::render_2d::{
    compute_map_rect, rebuild_preview_textures, rebuild_zoom_detail_tile, visible_uv_window,
};
use crate::render_3d::init_globe_gpu;
use crate::state::{
    AppModel, AppScreen, IMPORT_PREVIEW_H, IMPORT_PREVIEW_W, OrbitPlayMode, PREVIEW_TEX_H,
    PREVIEW_TEX_W, Projection2D, WorldState,
};
use crate::ui::draw_workbench;
use crate::wizard::{draw_create_project_screen, draw_start_screen};

struct TerranovaApp {
    app: AppModel,
    tex_2d: Option<TextureHandle>,
    tex_detail: Option<TextureHandle>,
    tex_creator_2d: Option<TextureHandle>,
    tex_creator_detail: Option<TextureHandle>,
    tex_import_preview: Option<TextureHandle>,
    tex_tectonic_preview: Option<TextureHandle>,
    uploaded_import_rev: u64,
    uploaded_tectonic_preview_rev: u64,
    uploaded_creator_2d_rev: u64,
    uploaded_2d_rev: u64,
    last_2d_viewport_rect: Option<egui::Rect>,
    last_creator_2d_rect: Option<egui::Rect>,
    last_frame: Instant,
}

impl TerranovaApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_studio_theme(&cc.egui_ctx);
        let gpu_info = if let Some(ref wgpu_state) = cc.wgpu_render_state {
            init_globe_gpu(wgpu_state);
            let info = wgpu_state.adapter.get_info();
            format!("GPU: {} ({:?})", info.name, info.backend)
        } else {
            "GPU: Software / No wgpu".to_owned()
        };

        Self {
            app: AppModel::new(gpu_info),
            tex_2d: None,
            tex_detail: None,
            tex_creator_2d: None,
            tex_creator_detail: None,
            tex_import_preview: None,
            tex_tectonic_preview: None,
            uploaded_import_rev: u64::MAX,
            uploaded_tectonic_preview_rev: 0,
            uploaded_creator_2d_rev: u64::MAX,
            uploaded_2d_rev: u64::MAX,
            last_2d_viewport_rect: None,
            last_creator_2d_rect: None,
            last_frame: Instant::now(),
        }
    }

    fn sync_textures_for_world(
        world: &mut WorldState,
        tex_main: &mut Option<TextureHandle>,
        tex_det: &mut Option<TextureHandle>,
        uploaded_rev: &mut u64,
        last_vp_rect: Option<egui::Rect>,
        tex_prefix: &str,
        ctx: &egui::Context,
    ) {
        if world.texture_dirty {
            rebuild_preview_textures(world);
        }

        if tex_main.is_none() || *uploaded_rev != world.texture_revision {
            let pixels = match world.projection_2d {
                Projection2D::Equirectangular => &world.equirect_rgba,
                Projection2D::Mollweide => &world.mollweide_rgba,
            };
            let img = ColorImage::from_rgba_unmultiplied([PREVIEW_TEX_W, PREVIEW_TEX_H], pixels);
            match tex_main {
                Some(handle) => handle.set(img, TextureOptions::LINEAR),
                None => {
                    *tex_main = Some(ctx.load_texture(
                        format!("{tex_prefix}_2d_map"),
                        img,
                        TextureOptions::LINEAR,
                    ));
                }
            }
            *uploaded_rev = world.texture_revision;
        }

        // Zoom-adaptive crisp L7–L10 detail tile when zoomed in on 2D Equirectangular
        let want_detail = world.view_mode.has_2d()
            && world.projection_2d == Projection2D::Equirectangular
            && world.mesh.level >= 7
            && world.map2d_zoom >= 1.85;

        if want_detail {
            if let Some(vp_rect) = last_vp_rect {
                let map_rect = compute_map_rect(vp_rect, world.map2d_pan, world.map2d_zoom);
                if let Some(uv_win) = visible_uv_window(vp_rect, map_rect) {
                    let uv_moved = (uv_win[0] - world.detail_tile_uv[0]).abs() > 0.002
                        || (uv_win[1] - world.detail_tile_uv[1]).abs() > 0.002
                        || (uv_win[2] - world.detail_tile_uv[2]).abs() > 0.002
                        || (uv_win[3] - world.detail_tile_uv[3]).abs() > 0.002;
                    let needs_rebuild = !world.detail_tile_active
                        || world.detail_tile_rev != world.texture_revision
                        || uv_moved;

                    if needs_rebuild {
                        let (dw, dh) = rebuild_zoom_detail_tile(world, uv_win);
                        let img = ColorImage::from_rgba_unmultiplied(
                            [dw, dh],
                            &world.detail_tile_rgba,
                        );
                        match tex_det {
                            Some(handle) => handle.set(img, TextureOptions::LINEAR),
                            None => {
                                *tex_det = Some(ctx.load_texture(
                                    format!("{tex_prefix}_2d_detail"),
                                    img,
                                    TextureOptions::LINEAR,
                                ));
                            }
                        }
                    }
                }
            }
        } else {
            world.detail_tile_active = false;
        }
    }

    fn sync_world_textures(&mut self, ctx: &egui::Context) {
        if let Some(ref mut world) = self.app.world {
            Self::sync_textures_for_world(
                world,
                &mut self.tex_2d,
                &mut self.tex_detail,
                &mut self.uploaded_2d_rev,
                self.last_2d_viewport_rect,
                "terranova",
                ctx,
            );
        }
    }

    fn sync_creator_editor_textures(&mut self, ctx: &egui::Context) {
        if let Some(ref mut canvas) = self.app.creator_pixel_canvas {
            if canvas.overview_dirty {
                canvas.rebuild_overview(&self.app.draft.planet);
            }
            if self.tex_creator_2d.is_none()
                || self.uploaded_creator_2d_rev != canvas.overview_rev
            {
                let img = ColorImage::from_rgba_unmultiplied(
                    [PREVIEW_TEX_W, PREVIEW_TEX_H],
                    &canvas.overview_rgba,
                );
                match &mut self.tex_creator_2d {
                    Some(h) => h.set(img, TextureOptions::LINEAR),
                    None => {
                        self.tex_creator_2d = Some(ctx.load_texture(
                            "terranova_creator_ed_2d_map",
                            img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
                self.uploaded_creator_2d_rev = canvas.overview_rev;
            }
            if let Some((dw, dh)) =
                canvas.maybe_sync_detail_tile(&self.app.draft.planet, self.last_creator_2d_rect)
            {
                let img = ColorImage::from_rgba_unmultiplied([dw, dh], &canvas.detail_rgba);
                match &mut self.tex_creator_detail {
                    Some(h) => h.set(img, TextureOptions::LINEAR),
                    None => {
                        self.tex_creator_detail = Some(ctx.load_texture(
                            "terranova_creator_ed_2d_detail",
                            img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
            }
            return;
        }
        if let Some(ref mut world) = self.app.creator_editor_world {
            Self::sync_textures_for_world(
                world,
                &mut self.tex_creator_2d,
                &mut self.tex_creator_detail,
                &mut self.uploaded_creator_2d_rev,
                self.last_creator_2d_rect,
                "terranova_creator_ed",
                ctx,
            );
        }
    }
}

impl eframe::App for TerranovaApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        // Match dark studio slate background so swapchain clears never flash pure black
        [10.0 / 255.0, 14.0 / 255.0, 24.0 / 255.0, 1.0]
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Intercept OS window close (X / Alt+F4 / minimized taskbar close) in `logic()` so
        // BOTH normal frames and minimized/occluded `update_logic_only` frames cancel close!
        if ctx.input(|i| i.viewport().close_requested())
            && !self.app.allow_close_confirmed
            && self.app.has_unsaved_progress()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.app.show_unsaved_close_modal = true;
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().clamp(0.0, 0.1);
        self.last_frame = now;

        let ctx = ui.ctx().clone();

        // Poll async background world/mesh builder (L5–L10), climate solver, compute & file I/O jobs
        if self.app.poll_pending_job() {
            self.uploaded_2d_rev = u64::MAX;
            self.app.progress_minimized = false;
        }
        if self.app.poll_pending_climate_job() {
            self.app.progress_minimized = false;
        }
        if self.app.poll_pending_compute_job() {
            self.uploaded_2d_rev = u64::MAX;
            self.app.progress_minimized = false;
        }
        if self.app.poll_pending_io_job() {
            self.uploaded_2d_rev = u64::MAX;
            self.uploaded_creator_2d_rev = u64::MAX;
            self.app.progress_minimized = false;
        }

        // Workbench shortcuts & orbital animation
        let mut animating_orbit = false;
        let mut shortcut_save: Option<bool> = None;
        if self.app.screen == AppScreen::Workbench {
            if let Some(ref mut world) = self.app.world {
                if !ctx.egui_wants_keyboard_input() {
                    ctx.input(|i| {
                        if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                            world.undo();
                        } else if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
                            world.redo();
                        } else if i.modifiers.ctrl && i.key_pressed(egui::Key::S) {
                            shortcut_save = Some(i.modifiers.shift);
                        }
                    });
                }

                if world.orbit_playing {
                    let d_days = world.orbit_speed_days_per_sec * dt;
                    let yr_len = world.planet.year_length_earth_days.max(1.0);
                    match world.orbit_play_mode {
                        OrbitPlayMode::AnnualFixedClock => {
                            world.preview_year_frac =
                                (world.preview_year_frac + d_days / yr_len).rem_euclid(1.0);
                            world.sync_clock_to_system(d_days);
                        }
                        OrbitPlayMode::DiurnalDay => {
                            world.preview_day_frac =
                                (world.preview_day_frac + dt * 0.16).rem_euclid(1.0);
                            world.sync_clock_to_system(dt * 0.16 * (world.planet.day_length_hours / 24.0));
                        }
                        OrbitPlayMode::CombinedOrbit => {
                            world.preview_year_frac =
                                (world.preview_year_frac + d_days / yr_len).rem_euclid(1.0);
                            world.preview_day_frac =
                                (world.preview_day_frac + dt * 0.22).rem_euclid(1.0);
                            world.sync_clock_to_system(d_days);
                        }
                    }
                    world.mark_dirty();
                    animating_orbit = true;
                }

                // Live geological-time tectonic playback (smooth stepped Ma evolution)
                if world.tectonic_playing {
                    if let Some(mut tec) = world.tectonics.take() {
                        let step_interval_s = (tec.sim_cfg.dt_ma
                            / world.tectonic_speed_ma_per_s.max(0.2))
                        .clamp(0.12, 4.0) as f64;
                        world.tectonic_step_accum_s += dt;
                        if world.tectonic_step_accum_s >= step_interval_s {
                            world.tectonic_step_accum_s = 0.0;
                            let dt_ma = tec.sim_cfg.dt_ma;
                            tec.step_ma(&world.mesh, &world.planet, &mut world.terrain, dt_ma);
                            world.mark_dirty();
                        }
                        world.tectonics = Some(tec);
                        animating_orbit = true;
                    } else {
                        world.tectonic_playing = false;
                    }
                }

                // Air & ocean streamlines animate smoothly even while paused (showing instantaneous flow
                // on the frozen snapshot), whereas clouds & calendar time stay strictly frozen when paused!
                if world.climate.is_some() {
                    let time_running = world.weather_playing || world.orbit_playing;
                    let streamlines_visible = world.show_wind_streamlines
                        || world.show_upper_jets
                        || world.show_ocean_currents
                        || matches!(
                            world.overlay,
                            crate::state::MapOverlay::SurfacePressureAndWinds
                                | crate::state::MapOverlay::UpperJetStreams
                                | crate::state::MapOverlay::SeaTemperatureAndCurrents
                                | crate::state::MapOverlay::WeatherComposite
                        );
                    if time_running || streamlines_visible {
                        world.streamline_phase = (world.streamline_phase + dt as f32 * 0.42).fract();
                        animating_orbit = true;
                    }
                    if time_running && world.show_animated_clouds {
                        world.cloud_drift_phase += dt as f32 * 0.14;
                    }
                    if world.weather_playing {
                        let is_periodic = world
                            .climate
                            .as_ref()
                            .map(|c| c.is_periodic_full_year)
                            .unwrap_or(true);
                        let yr_len = world.planet.year_length_earth_days.max(1.0);
                        let d_frac = (world.weather_speed_yr_per_min / 60.0) * dt;
                        world.preview_year_frac = (world.preview_year_frac + d_frac).rem_euclid(1.0);
                        if is_periodic {
                            world.sync_clock_to_system(d_frac * yr_len);
                        } else if let Some(ref clim) = world.climate {
                            let span = (clim.sim_end_day - clim.sim_start_day).max(1.0 / 96.0);
                            let cur_day = clim.day_at_phase(world.preview_year_frac);
                            let day_len_earth = (world.planet.day_length_hours / 24.0).max(1.0 / 24.0);
                            if clim.config.interval.is_subdaily() {
                                world.preview_day_frac = (cur_day / day_len_earth).rem_euclid(1.0);
                            }
                            world.sync_clock_to_system(d_frac * span);
                        }
                        world.mark_dirty();
                        animating_orbit = true;
                    }
                }

                // Live Weather (AWX) real-time day/hour sandbox clock (works with either loaded .awx/.awxm or active sim!)
                if world.live_awx_playing && (world.live_awx_runtime.is_some() || world.climate.is_some()) {
                    let day_h = world
                        .live_awx_runtime
                        .as_ref()
                        .map(|r| r.manifest.day_length_hours)
                        .unwrap_or(world.planet.day_length_hours)
                        .max(1.0);
                    let yr_len = world
                        .live_awx_runtime
                        .as_ref()
                        .map(|r| r.manifest.year_length_earth_days)
                        .unwrap_or(world.planet.year_length_earth_days)
                        .max(1.0);
                    let d_hours = world.live_awx_speed_hrs_per_sec * dt;
                    let d_earth_days = d_hours / 24.0;
                    world.live_awx_sim_day = (world.live_awx_sim_day + d_earth_days).rem_euclid(yr_len * 10.0);
                    world.preview_day_frac = (world.preview_day_frac + d_hours / day_h).rem_euclid(1.0);
                    world.preview_year_frac = (world.live_awx_sim_day / yr_len).rem_euclid(1.0);
                    world.streamline_phase = (world.streamline_phase + dt as f32 * 0.42).fract();
                    world.cloud_drift_phase += (d_hours as f32 * 0.045).max(dt as f32 * 0.14);
                    world.mark_dirty();
                    animating_orbit = true;
                }
            }
            self.sync_world_textures(&ctx);
        }
        if let Some(force_as) = shortcut_save {
            self.app.trigger_save_project(force_as);
        }

        if self.app.screen == AppScreen::StellarCreator && self.app.stellar_playing {
            self.app.draft.star_system.system_time_earth_days +=
                self.app.stellar_speed_days_per_s * dt;
            animating_orbit = true;
        }

        if matches!(
            self.app.screen,
            AppScreen::CreateProject | AppScreen::CreatorMapEditor
        ) {
            self.sync_creator_editor_textures(&ctx);
        }

        if self.app.screen == AppScreen::CreateProject {
            self.app.draft.refresh_import_preview();
            if !self.app.draft.import_preview_rgba.is_empty()
                && (self.tex_import_preview.is_none()
                    || self.uploaded_import_rev != self.app.draft.import_preview_rev)
            {
                let img = ColorImage::from_rgba_unmultiplied(
                    [IMPORT_PREVIEW_W, IMPORT_PREVIEW_H],
                    &self.app.draft.import_preview_rgba,
                );
                match &mut self.tex_import_preview {
                    Some(h) => h.set(img, TextureOptions::LINEAR),
                    None => {
                        self.tex_import_preview = Some(ctx.load_texture(
                            "terranova_import_preview",
                            img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
                self.uploaded_import_rev = self.app.draft.import_preview_rev;
            }
            if self.app.tectonic_preview_rev != 0
                && self.uploaded_tectonic_preview_rev != self.app.tectonic_preview_rev
            {
                let img = ColorImage::from_rgba_unmultiplied(
                    [IMPORT_PREVIEW_W, IMPORT_PREVIEW_H],
                    &self.app.tectonic_preview_rgba,
                );
                match &mut self.tex_tectonic_preview {
                    Some(h) => h.set(img, TextureOptions::LINEAR),
                    None => {
                        self.tex_tectonic_preview = Some(ctx.load_texture(
                            "wizard_tectonic_preview",
                            img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
                self.uploaded_tectonic_preview_rev = self.app.tectonic_preview_rev;
            }
        }

        match self.app.screen {
            AppScreen::Start => draw_start_screen(ui, &mut self.app),
            AppScreen::CreateProject => {
                let prev_tex = if self.app.draft.import_path.is_some()
                    || self.app.draft.source == crate::state::CreationSource::OfficialEarth
                {
                    self.tex_import_preview.as_ref()
                } else {
                    None
                };
                let ed_tex = if self.app.has_matching_creator_edits() {
                    self.tex_creator_2d.as_ref()
                } else {
                    None
                };
                let tec_tex = if self.app.tectonic_preview_rev != 0 {
                    self.tex_tectonic_preview.as_ref()
                } else {
                    None
                };
                draw_create_project_screen(ui, &mut self.app, prev_tex, ed_tex, tec_tex);
            }
            AppScreen::CreatorMapEditor => {
                if let Some(ref tex_ed) = self.tex_creator_2d {
                    let vp = draw_fullscreen_creator_map_editor(
                        ui,
                        &mut self.app,
                        tex_ed,
                        self.tex_creator_detail.as_ref(),
                    );
                    self.last_creator_2d_rect = vp;
                } else {
                    self.app.screen = AppScreen::CreateProject;
                }
            }
            AppScreen::StellarCreator => {
                draw_fullscreen_stellar_creator(ui, &mut self.app);
            }
            AppScreen::Workbench => {
                if let Some(ref tex_2d) = self.tex_2d {
                    let vp_rect =
                        draw_workbench(ui, &mut self.app, tex_2d, self.tex_detail.as_ref());
                    self.last_2d_viewport_rect = vp_rect;
                } else {
                    self.app.screen = AppScreen::Start;
                }
            }
        }

        // Unified minimizable progress modal for ALL background jobs (Climate, Cascades,
        // Terrain/Tectonics/Geology/Hydrology/Cryo/Biomes/Food compute, World Build & File I/O).
        // When minimized, the top-bar mini progress bar + % + Purple LED stays visible!
        if !self.app.progress_minimized {
            if let Some(prog) = self.app.active_progress_summary() {
                let t_sec = ctx.input(|i| i.time) as f32;
                let bar_frac = prog.fraction.unwrap_or_else(|| {
                    0.18 + 0.72 * (0.5 - 0.5 * (t_sec * 1.45).cos())
                });
                let mut want_minimize = false;
                let mut want_cancel = false;

                egui::Area::new(egui::Id::unique("async_unified_progress_overlay"))
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                    .order(egui::Order::Foreground)
                    .show(&ctx, |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(14, 20, 34, 246))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(egui::Margin::symmetric(26, 18))
                            .stroke(Stroke::new(
                                1.5,
                                if prog.active_stage.is_some() {
                                    Color32::from_rgb(172, 108, 242)
                                } else {
                                    Color32::from_rgb(92, 168, 238)
                                },
                            ))
                            .show(ui, |ui| {
                                ui.set_min_width(370.0);
                                ui.vertical_centered(|ui| {
                                    ui.horizontal(|ui| {
                                        if prog.fraction.is_none() {
                                            ui.spinner();
                                            ui.add_space(4.0);
                                        }
                                        ui.label(
                                            RichText::new(&prog.title)
                                                .strong()
                                                .size(14.5)
                                                .color(Color32::from_rgb(225, 240, 255)),
                                        );
                                    });
                                    ui.add_space(8.0);
                                    let bar = if prog.fraction.is_some() {
                                        egui::ProgressBar::new(bar_frac)
                                            .desired_width(350.0)
                                            .show_percentage()
                                            .animate(!prog.cancelling)
                                    } else {
                                        egui::ProgressBar::new(bar_frac)
                                            .desired_width(350.0)
                                            .text(format!("Working... ({:.1}s)", prog.elapsed_secs))
                                            .animate(true)
                                    };
                                    ui.add(bar);
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(&prog.detail)
                                            .size(11.5)
                                            .color(Color32::from_rgb(162, 198, 232)),
                                    );
                                    ui.add_space(10.0);
                                    ui.horizontal(|ui| {
                                        let min_btn = egui::Button::new(
                                            RichText::new("—  Minimize to Top Bar")
                                                .color(Color32::from_rgb(218, 234, 252)),
                                        )
                                        .fill(Color32::from_rgb(36, 52, 78))
                                        .stroke(Stroke::new(1.0, Color32::from_rgb(86, 126, 178)));
                                        if ui
                                            .add(min_btn)
                                            .on_hover_text(
                                                "Hide this popup and track progress in the compact bar next to the top-bar LEDs",
                                            )
                                            .clicked()
                                        {
                                            want_minimize = true;
                                        }
                                        if prog.can_cancel {
                                            ui.add_space(8.0);
                                            let cancel_btn = egui::Button::new(
                                                RichText::new(if prog.cancelling {
                                                    "Cancelling..."
                                                } else {
                                                    "✕  Cancel Simulation"
                                                })
                                                .strong()
                                                .color(Color32::from_rgb(255, 232, 232)),
                                            )
                                            .fill(Color32::from_rgb(126, 40, 46))
                                            .stroke(Stroke::new(
                                                1.0,
                                                Color32::from_rgb(220, 96, 102),
                                            ));
                                            if ui.add_enabled(!prog.cancelling, cancel_btn).clicked()
                                            {
                                                want_cancel = true;
                                            }
                                        }
                                    });
                                });
                            });
                    });

                if want_minimize {
                    self.app.progress_minimized = true;
                }
                if want_cancel {
                    self.app.cancel_active_job();
                }
            }
        }

        // Unsaved progress exit guard modal
        if self.app.show_unsaved_close_modal {
            egui::Area::new(egui::Id::unique("unsaved_close_guard_modal"))
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .order(egui::Order::Foreground)
                .show(&ctx, |ui| {
                    egui::Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(16, 20, 32, 248))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(24, 18))
                        .stroke(Stroke::new(1.5, Color32::from_rgb(232, 162, 68)))
                        .show(ui, |ui| {
                            ui.set_min_width(400.0);
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new("⚠  Unsaved Progress")
                                        .strong()
                                        .size(16.0)
                                        .color(Color32::from_rgb(255, 212, 128)),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(
                                        "You have unsaved map edits or world changes.\nSave before closing to avoid losing your work?",
                                    )
                                    .size(12.5)
                                    .color(Color32::from_rgb(218, 228, 242)),
                                );
                                ui.add_space(14.0);
                                ui.horizontal(|ui| {
                                    let has_saveable = self.app.creator_pixel_canvas.is_some()
                                        || self.app.creator_editor_world.is_some()
                                        || self.app.world.is_some();
                                    let save_btn = egui::Button::new(
                                        RichText::new("💾  Save & Exit")
                                            .strong()
                                            .color(Color32::from_rgb(240, 255, 246)),
                                    )
                                    .fill(Color32::from_rgb(36, 112, 78))
                                    .stroke(Stroke::new(1.0, Color32::from_rgb(92, 212, 154)));
                                    if has_saveable && ui.add(save_btn).clicked() {
                                        let mut save_err: Option<String> = None;
                                        let mut saved_all = true;
                                        if let Some(ref mut canvas) = self.app.creator_pixel_canvas {
                                            if canvas.has_unsaved_changes {
                                                let default_name = format!(
                                                    "{}_pixel_draft.tnpx",
                                                    self.app.draft.planet.name.replace(' ', "_")
                                                );
                                                if let Some(path) = rfd::FileDialog::new()
                                                    .set_file_name(default_name)
                                                    .add_filter(
                                                        "Terranova Pixel Draft",
                                                        &["tnpx"],
                                                    )
                                                    .save_file()
                                                {
                                                    if let Err(e) = canvas.save_draft_file(&path) {
                                                        save_err = Some(e);
                                                        saved_all = false;
                                                    }
                                                } else {
                                                    saved_all = false;
                                                }
                                            }
                                        }
                                        if save_err.is_none() && saved_all {
                                            if let Some(ref mut w) = self.app.creator_editor_world {
                                                if w.has_unsaved_changes {
                                                    let default_name = format!(
                                                        "{}_draft.terranova",
                                                        w.planet.name.replace(' ', "_")
                                                    );
                                                    if let Some(path) = rfd::FileDialog::new()
                                                        .set_file_name(default_name)
                                                        .add_filter(
                                                            "Terranova Project Draft",
                                                            &["terranova"],
                                                        )
                                                        .save_file()
                                                    {
                                                        match w.to_project().save_to_file(&path) {
                                                            Ok(()) => {
                                                                w.has_unsaved_changes = false;
                                                            }
                                                            Err(e) => {
                                                                save_err = Some(e);
                                                                saved_all = false;
                                                            }
                                                        }
                                                    } else {
                                                        saved_all = false;
                                                    }
                                                }
                                            }
                                        }
                                        if save_err.is_none() && saved_all {
                                            if let Some(ref mut w) = self.app.world {
                                                if w.has_unsaved_changes {
                                                    let target = if let Some(ref p) =
                                                        w.current_project_path
                                                    {
                                                        Some(p.clone())
                                                    } else {
                                                        let default_name = format!(
                                                            "{}.terranova",
                                                            w.planet.name.replace(' ', "_")
                                                        );
                                                        rfd::FileDialog::new()
                                                            .set_file_name(default_name)
                                                            .add_filter(
                                                                "Terranova Project",
                                                                &["terranova"],
                                                            )
                                                            .save_file()
                                                    };
                                                    if let Some(path) = target {
                                                        match w.to_project().save_to_file(&path) {
                                                            Ok(()) => {
                                                                w.has_unsaved_changes = false;
                                                                w.current_project_path = Some(path);
                                                            }
                                                            Err(e) => {
                                                                save_err = Some(e);
                                                                saved_all = false;
                                                            }
                                                        }
                                                    } else {
                                                        saved_all = false;
                                                    }
                                                }
                                            }
                                        }
                                        if let Some(e) = save_err {
                                            self.app.set_status(e, true);
                                        } else if saved_all {
                                            self.app.allow_close_confirmed = true;
                                            self.app.show_unsaved_close_modal = false;
                                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                        }
                                    }

                                    let discard_btn = egui::Button::new(
                                        RichText::new("Discard & Exit")
                                            .strong()
                                            .color(Color32::from_rgb(255, 228, 228)),
                                    )
                                    .fill(Color32::from_rgb(126, 40, 46))
                                    .stroke(Stroke::new(1.0, Color32::from_rgb(220, 96, 102)));
                                    if ui.add(discard_btn).clicked() {
                                        self.app.allow_close_confirmed = true;
                                        self.app.show_unsaved_close_modal = false;
                                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                    }

                                    if ui.button("Cancel").clicked() {
                                        self.app.show_unsaved_close_modal = false;
                                    }
                                });
                            });
                        });
                });
        }

        // Steady non-blocking 60 Hz VSync pacing prevents Windows DWM MPO / AMD VRR
        // low-refresh black-frame flicker on idle screens and 2D/3D viewports.
        if animating_orbit {
            ctx.request_repaint();
        } else if self.app.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else if self.app.steady_refresh {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }
}

fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(16, 21, 32);
    visuals.panel_fill = Color32::from_rgb(16, 21, 32);
    visuals.extreme_bg_color = Color32::from_rgb(10, 14, 22);
    visuals.selection.bg_fill = Color32::from_rgb(44, 86, 146);
    ctx.set_visuals(visuals);
}

fn main() -> eframe::Result<()> {
    // Native DX12 on Windows + strict Fifo VSync eliminates AMD Radeon / Windows DWM
    // Vulkan-DXGI interop full-window black-frame flicker (still overridable via WGPU_BACKEND).
    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    #[cfg(target_os = "windows")]
    if std::env::var_os("WGPU_BACKEND").is_none() {
        if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut setup) = wgpu_options.wgpu_setup {
            setup.instance_descriptor.backends = eframe::egui_wgpu::wgpu::Backends::DX12;
        }
    }
    wgpu_options.surface.present_mode = eframe::egui_wgpu::wgpu::PresentMode::Fifo;
    wgpu_options.surface.desired_maximum_frame_latency = Some(2);

    let options = eframe::NativeOptions {
        wgpu_options,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 860.0])
            .with_min_inner_size([1024.0, 660.0])
            .with_title("Astride-Terranova — Planetary Geology & Climate Studio"),
        ..Default::default()
    };

    eframe::run_native(
        "Astride-Terranova",
        options,
        Box::new(|cc| Ok(Box::new(TerranovaApp::new(cc)))),
    )
}
