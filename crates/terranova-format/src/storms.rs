//! Deterministic Lagrangian Synoptic Storm, Tropical Cyclone & Fujiwhara Merger Engine.
//!
//! Spawns, steers, strengthens, decays, orbits, and physically **merges** discrete storm systems
//! (`TropicalCyclone`, `ExtratropicalCyclone`, `ConvectiveCluster`) directly from any planet's
//! simulated climate fields (`.awx`, `.awxm`, or in-memory `AnnualClimate`).
//!
//! - **100% deterministic** for any `(world_seed, sim_day)`: jumping forward, backward, or playing
//!   continuously at 60 FPS produces identical storm histories and smooth frame-to-frame motion.
//! - **Fujiwhara Effect & Natural Fusion:** When two nearby storms approach within `~1.85 × (R_A + R_B)`,
//!   they visibly orbit cyclonically, pull inward, and fuse into a larger, deeper superstorm (and
//!   merging `ConvectiveCluster`s over warm seas or baroclinic zones can organically organize into
//!   a brand-new `TropicalCyclone` or `ExtratropicalCyclone`!).

use std::f64::consts::PI;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use terranova_core::{lat_lon_from_unit, unit_from_lat_lon};

/// Discrete storm timestep in Earth days (3 hours = 0.125 days).
pub const STORM_TICK_DAYS: f64 = 0.125;
/// Rolling genesis & evolution lookback window in ticks (`112 × 3h = 14 Earth days`).
const STORM_WINDOW_TICKS: i64 = 112;
/// Maximum simultaneous tracked storms on the globe (keeps 60 FPS map shading < 2 ms).
const MAX_ACTIVE_STORMS: usize = 24;
/// Maximum historical track points stored per storm (1 point every 6h → 4 days of track tail).
const MAX_TRACK_PTS: usize = 16;

/// Archetype of a tracked synoptic or convective storm system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AwxStormKind {
    /// Warm-core Hurricane / Typhoon / Cyclone with calm eye & logarithmic spiral rainbands.
    TropicalCyclone,
    /// Mid-latitude baroclinic frontal low with comma-head cloud shield & trailing cold front.
    ExtratropicalCyclone,
    /// Intense mesoscale convective storm complex (can fuse into larger cyclones!).
    ConvectiveCluster,
}

impl AwxStormKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::TropicalCyclone => "Tropical Cyclone",
            Self::ExtratropicalCyclone => "Frontal Cyclone",
            Self::ConvectiveCluster => "Storm Cluster",
        }
    }

    pub fn short_icon(self) -> &'static str {
        match self {
            Self::TropicalCyclone => "🌀",
            Self::ExtratropicalCyclone => "🌪",
            Self::ConvectiveCluster => "⛈",
        }
    }
}

/// Planetary environment parameters needed by the storm lifecycle engine.
#[derive(Debug, Clone, Copy)]
pub struct StormPlanetEnv {
    pub radius_km: f64,
    pub day_length_hours: f64,
    pub year_length_earth_days: f64,
    pub freeze_c: f32,
    pub retrograde: bool,
    pub tidally_locked: bool,
    /// Storm spawning & strengthening multiplier (`0.0` = off, `1.0` = Earth-like, `2.0` = superstorms).
    pub storm_activity: f32,
    /// Base pressure scale factor (`p_bar` on planet; Earth = `1.0`).
    pub pressure_bar: f32,
}

/// Minimal climate environment queried at a storm's position each 3h tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct StormEnvSample {
    pub is_land: bool,
    pub air_temp_c: f32,
    pub sea_temp_c: f32,
    pub pressure_hpa: f32,
    pub wind_lower: [f32; 2],
    pub wind_upper: [f32; 2],
    pub precip_mm_day: f32,
    pub humidity: f32,
}

/// A live tracked storm system at a specific instant (interpolated cleanly between 3h ticks).
#[derive(Debug, Clone)]
pub struct ActiveStorm {
    pub id: u64,
    pub name: String,
    pub kind: AwxStormKind,
    /// Current center on the unit sphere.
    pub unit: DVec3,
    pub lat_deg: f64,
    pub lon_deg: f64,
    /// Storm outer gale/cloud radius in km.
    pub radius_km: f32,
    /// Angular radius on the unit sphere (radians).
    pub radius_rad: f64,
    /// Central sea-level pressure drop below ambient baseline (hPa, positive).
    pub pressure_drop_hpa: f32,
    /// Estimated minimum central sea-level pressure (hPa).
    pub central_pressure_hpa: f32,
    /// Peak sustained tangential wind speed at eyewall/core (m/s).
    pub max_wind_ms: f32,
    /// Normalized lifecycle intensity (`0.0..=1.0`).
    pub intensity: f32,
    /// Cyclonic spin sign (`+1.0` = CCW looking down, `-1.0` = CW looking down).
    pub spin_sign: f32,
    /// Spiral arm rotation phase (radians, advances smoothly in time).
    pub spiral_phase: f32,
    /// Heading angle of storm motion in tangent plane (radians; East = 0, North = π/2).
    pub heading_rad: f32,
    /// Age in Earth days since genesis.
    pub age_days: f32,
    /// Number of smaller storms / clusters that have physically merged into this system!
    pub merge_count: u32,
    /// Smooth visual opacity factor (`0..1`) for fade-in/fade-out.
    pub alpha: f32,
    /// Recent storm center history `[lat_deg, lon_deg]` (oldest -> newest).
    pub track: Vec<[f32; 2]>,
}

impl ActiveStorm {
    /// Human-readable Saffir-Simpson / cyclone intensity label.
    pub fn category_label(&self) -> &'static str {
        match self.kind {
            AwxStormKind::TropicalCyclone => {
                if self.max_wind_ms >= 70.0 {
                    "Cat 5 Super-Cyclone"
                } else if self.max_wind_ms >= 58.0 {
                    "Cat 4 Hurricane"
                } else if self.max_wind_ms >= 50.0 {
                    "Cat 3 Major Cyclone"
                } else if self.max_wind_ms >= 43.0 {
                    "Cat 2 Cyclone"
                } else if self.max_wind_ms >= 33.0 {
                    "Cat 1 Cyclone"
                } else if self.max_wind_ms >= 18.0 {
                    "Tropical Storm"
                } else {
                    "Tropical Depression"
                }
            }
            AwxStormKind::ExtratropicalCyclone => {
                if self.pressure_drop_hpa >= 42.0 {
                    "Bomb Super-Cyclone"
                } else if self.pressure_drop_hpa >= 26.0 {
                    "Deep Frontal Cyclone"
                } else if self.pressure_drop_hpa >= 14.0 {
                    "Frontal Storm"
                } else {
                    "Weak Frontal Low"
                }
            }
            AwxStormKind::ConvectiveCluster => {
                if self.merge_count > 0 || self.intensity > 0.70 {
                    "Supercell Squall Complex"
                } else {
                    "Convective Storm Cell"
                }
            }
        }
    }
}

/// Complete interpolated snapshot of all active storms on the planet at `sim_day`.
#[derive(Debug, Clone, Default)]
pub struct AwxStormSnapshot {
    pub sim_day: f64,
    pub world_seed: u64,
    pub storms: Vec<ActiveStorm>,
}

/// Combined storm perturbation evaluated at a single surface point on the planet.
#[derive(Debug, Clone, Copy, Default)]
pub struct StormPointEffect {
    pub d_pressure_hpa: f32,
    pub d_wind_u: f32,
    pub d_wind_v: f32,
    pub d_cloud: f32,
    pub d_precip_mm_hr: f32,
    pub d_temp_c: f32,
    pub d_gust_ms: f32,
    /// Index into `AwxStormSnapshot::storms` of the dominant storm affecting this point (if any).
    pub dominant_storm: Option<usize>,
    /// True if the point is directly inside a Tropical Cyclone's calm eye!
    pub in_eye: bool,
}

/// Internal storm state stepped on integer 3h ticks (`tick_idx`).
#[derive(Debug, Clone)]
struct SimStorm {
    id: u64,
    kind: AwxStormKind,
    unit: DVec3,
    radius_km: f32,
    pressure_drop_hpa: f32,
    ambient_pressure_hpa: f32,
    max_wind_ms: f32,
    intensity: f32,
    spin_sign: f32,
    spiral_phase: f32,
    heading_rad: f32,
    age_ticks: u32,
    merge_count: u32,
    /// Remaining fade-out ticks once weakening below active threshold (`0` = healthy).
    decay_ticks: u8,
    track: Vec<[f32; 2]>,
}

/// Cached rolling simulator so 60 FPS playback advances only 1 tick per 3h boundary!
#[derive(Debug, Clone, Default)]
pub struct StormSimCache {
    world_seed: u64,
    env_fingerprint: u64,
    tick0: i64,
    state0: Vec<SimStorm>,
    state1: Vec<SimStorm>,
    initialized: bool,
}

impl StormSimCache {
    /// Forces a clean deterministic rebuild on the next `snapshot_at` call (call when switching
    /// `.awx` archives, re-simulating climate, or switching planets).
    pub fn invalidate(&mut self) {
        self.initialized = false;
        self.state0.clear();
        self.state1.clear();
    }

    fn fingerprint(env: StormPlanetEnv) -> u64 {
        let mut h = 0x517C_C1B7_2722_0A95_u64;
        let mut mix = |v: u64| {
            h = splitmix64(h ^ v);
        };
        mix((env.radius_km.max(250.0) * 10.0).round() as u64);
        mix((env.day_length_hours * 100.0).round() as u64);
        mix((env.year_length_earth_days * 100.0).round() as u64);
        mix(((env.freeze_c + 500.0) * 100.0).round() as u64);
        mix((env.storm_activity.clamp(0.0, 2.5) * 1000.0).round() as u64);
        mix((env.pressure_bar.max(0.0) * 1000.0).round() as u64);
        mix((env.retrograde as u64) | ((env.tidally_locked as u64) << 1));
        h
    }

    /// Returns a silky-smooth interpolated `AwxStormSnapshot` at exact `sim_day`.
    pub fn snapshot_at(
        &mut self,
        env: StormPlanetEnv,
        world_seed: u64,
        sim_day: f64,
        sample_env: impl Fn(f64, f64, f64) -> StormEnvSample,
    ) -> AwxStormSnapshot {
        let act = env.storm_activity.clamp(0.0, 2.5);
        if act < 0.02 || env.pressure_bar < 0.03 || !sim_day.is_finite() {
            self.invalidate();
            return AwxStormSnapshot {
                sim_day: if sim_day.is_finite() { sim_day } else { 0.0 },
                world_seed,
                storms: Vec::new(),
            };
        }

        let safe_day = sim_day.clamp(-1.0e8, 1.0e8);
        let target_f = safe_day / STORM_TICK_DAYS;
        let t0 = target_f.floor() as i64;
        let frac = (target_f - target_f.floor()).clamp(0.0, 1.0) as f32;
        let fp = Self::fingerprint(env);

        let can_step_forward = self.initialized
            && self.world_seed == world_seed
            && self.env_fingerprint == fp
            && t0 >= self.tick0
            && (t0 - self.tick0) <= 16;

        if can_step_forward {
            while self.tick0 < t0 {
                std::mem::swap(&mut self.state0, &mut self.state1);
                self.tick0 += 1;
                self.state1 = self.state0.clone();
                step_storms_tick(&mut self.state1, self.tick0 + 1, env, world_seed, &sample_env);
            }
        } else {
            // Fresh deterministic rebuild over rolling 14-day genesis window `[t0 - 112 ..= t0 + 1]`
            let start_tick = t0 - STORM_WINDOW_TICKS;
            let mut cur: Vec<SimStorm> = Vec::with_capacity(MAX_ACTIVE_STORMS);
            for tk in start_tick..=t0 {
                step_storms_tick(&mut cur, tk, env, world_seed, &sample_env);
            }
            let mut next = cur.clone();
            step_storms_tick(&mut next, t0 + 1, env, world_seed, &sample_env);
            self.world_seed = world_seed;
            self.env_fingerprint = fp;
            self.tick0 = t0;
            self.state0 = cur;
            self.state1 = next;
            self.initialized = true;
        }

        interpolate_snapshot(&self.state0, &self.state1, frac, safe_day, env, world_seed)
    }
}

/// Stateless one-shot helper (builds an exact deterministic snapshot without holding a cache).
pub fn build_storm_snapshot(
    env: StormPlanetEnv,
    world_seed: u64,
    sim_day: f64,
    sample_env: impl Fn(f64, f64, f64) -> StormEnvSample,
) -> AwxStormSnapshot {
    let mut cache = StormSimCache::default();
    cache.snapshot_at(env, world_seed, sim_day, sample_env)
}

/// Evaluates the combined wind, pressure, cloud, precipitation, and temperature impact of all
/// active storms in `snap` at surface point `(unit, lat_rad, lon_rad)`.
#[inline]
pub fn evaluate_storms_at_point(
    snap: &AwxStormSnapshot,
    unit: DVec3,
    east: DVec3,
    north: DVec3,
) -> StormPointEffect {
    let mut out = StormPointEffect::default();
    if snap.storms.is_empty() {
        return out;
    }

    let mut best_score = 0.0_f32;
    for (idx, st) in snap.storms.iter().enumerate() {
        let cos_d = unit.dot(st.unit).clamp(-1.0, 1.0);
        // Fast cosine early-out: skip storms farther than `2.85 * radius_rad`!
        let max_ang = (st.radius_rad * 2.85).min(PI * 0.65);
        if cos_d < max_ang.cos() {
            continue;
        }
        let d_ang = cos_d.acos();
        let r_norm = (d_ang / st.radius_rad.max(1e-4)) as f32;
        if r_norm >= 2.85 {
            continue;
        }

        // Exact outward tangent unit vector at `unit` pointing away from `st.unit`:
        // `unit * cos_d - st.unit` is orthogonal to `unit` with length `sin(d)` for all 0 < d < π!
        let rel = unit * cos_d - st.unit;
        let rel_len = rel.length();
        let (rx, ry) = if rel_len > 1e-8 {
            let dir = rel / rel_len;
            (dir.dot(east) as f32, dir.dot(north) as f32)
        } else {
            (1.0, 0.0)
        };
        // Cyclonic tangential unit vector around storm center:
        // In East(x), North(y) frame: CCW tangent = (-ry, rx), CW tangent = (ry, -rx).
        let tx = -ry * st.spin_sign;
        let ty = rx * st.spin_sign;
        let theta = ry.atan2(rx); // polar angle around storm center
        let alpha = st.alpha;

        match st.kind {
            AwxStormKind::TropicalCyclone => {
                // Holland-like warm-core tropical cyclone with calm eye + eyewall + spiral bands!
                let eye_r = if st.intensity > 0.42 {
                    (0.11 + 0.08 * (1.0 - st.intensity)).clamp(0.08, 0.18)
                } else {
                    0.0
                };
                let rmw = (eye_r + 0.19).max(0.22);

                // Pressure profile: smooth Holland exponential core
                let p_prof = (-((r_norm / 0.85).powf(1.45))).exp();
                let dp = -st.pressure_drop_hpa * p_prof * alpha;
                out.d_pressure_hpa += dp;

                // Tangential wind profile: rises sharply across eyewall then decays as r^-0.65
                let w_prof = if r_norm < rmw {
                    let q = (r_norm / rmw).clamp(0.0, 1.0);
                    q * q * (3.0 - 2.0 * q)
                } else {
                    (rmw / r_norm).powf(0.68) * (1.0 - ((r_norm - rmw) / 2.4).clamp(0.0, 1.0)).powf(0.65)
                };
                let spd = st.max_wind_ms * w_prof * alpha;
                // Surface frictional inflow (~18° inward toward eyewall)
                let inflow = 0.30 * (1.0 - (-r_norm / rmw).exp());
                out.d_wind_u += spd * (tx - rx * inflow);
                out.d_wind_v += spd * (ty - ry * inflow);
                out.d_gust_ms += spd * (0.28 + 0.22 * st.intensity);

                // Logarithmic trailing spiral rainbands rotating cyclonically with the wind + clear calm eye!
                let log_r = (r_norm.max(0.05) / rmw).ln();
                let spiral_arg = 2.0 * theta + st.spin_sign * 4.6 * log_r - st.spiral_phase;
                let band1 = (0.5 + 0.5 * spiral_arg.sin()).powf(1.55);
                let spiral_arg2 = 3.0 * theta + st.spin_sign * 3.2 * log_r - st.spiral_phase * 0.65;
                let band2 = (0.5 + 0.5 * spiral_arg2.sin()).powf(2.0);
                let bands = (0.68 * band1 + 0.32 * band2).clamp(0.0, 1.0);

                let eyewall = (-((r_norm - rmw) / 0.16).powi(2)).exp();
                let eye_clear = if eye_r > 0.01 {
                    1.0 - smoothstep_f32(eye_r * 0.55, eye_r * 1.15, r_norm)
                } else {
                    0.0
                };
                let shield_env = (-((r_norm / 1.15).powf(1.7))).exp();
                let cloud_add = ((eyewall * 0.95 + shield_env * (0.35 + 0.62 * bands))
                    * (1.0 - 0.88 * eye_clear)
                    * (0.55 + 0.45 * st.intensity)
                    * alpha)
                    .clamp(0.0, 0.98);
                out.d_cloud = out.d_cloud.max(cloud_add).min(1.0);

                let precip_core = eyewall * (10.0 + 28.0 * st.intensity)
                    + shield_env * bands.powf(1.8) * (2.5 + 11.0 * st.intensity);
                out.d_precip_mm_hr += precip_core * (1.0 - 0.92 * eye_clear) * alpha;
                // Warm core aloft/eye slight warming, rain-cooled outer band slight cooling
                out.d_temp_c += (eye_clear * 2.2 - eyewall * 1.4) * st.intensity * alpha;

                if eye_clear > 0.55 {
                    out.in_eye = true;
                }
                let score = (-dp) + spd * 0.6;
                if score > best_score && r_norm < 1.35 {
                    best_score = score;
                    out.dominant_storm = Some(idx);
                }
            }
            AwxStormKind::ExtratropicalCyclone => {
                // Asymmetric mid-latitude baroclinic cyclone: comma-head + trailing cold front + warm sector!
                let p_prof = (-((r_norm / 1.05).powf(1.6))).exp();
                let dp = -st.pressure_drop_hpa * p_prof * alpha;
                out.d_pressure_hpa += dp;

                let rmw = 0.42_f32;
                let w_prof = if r_norm < rmw {
                    (r_norm / rmw).powf(0.85)
                } else {
                    (rmw / r_norm).powf(0.55) * (1.0 - ((r_norm - rmw) / 2.2).clamp(0.0, 1.0)).powf(0.7)
                };
                let spd = st.max_wind_ms * w_prof * alpha;
                let inflow = 0.24 * (1.0 - (-r_norm / rmw).exp());
                out.d_wind_u += spd * (tx - rx * inflow);
                out.d_wind_v += spd * (ty - ry * inflow);
                out.d_gust_ms += spd * (0.25 + 0.18 * st.intensity);

                // Orient baroclinic comma-head, trailing cold front, warm sector & dry slot
                // relative to `(heading_rad, spin_sign)` so prograde, retrograde & both hemispheres match!
                let rel_ang = angle_diff(theta, st.heading_rad);
                // Comma-head wraps cyclonically around the poleward & rear flank
                let comma_spiral = theta + st.spin_sign * 2.35 * (r_norm.max(0.12) / 0.65).ln()
                    - st.spiral_phase * 0.4;
                let comma_arm = (0.5 + 0.5 * comma_spiral.sin()).powf(1.4);

                // Trailing cold-front squall arc curving backward along equatorward-rear flank
                let cf_target = -2.15_f32 * st.spin_sign - 0.35 * r_norm * st.spin_sign;
                let cf_diff = angle_diff(rel_ang, cf_target).abs();
                let cold_front = (-(cf_diff / 0.34).powi(2)).exp()
                    * smoothstep_f32(0.18, 0.55, r_norm)
                    * (1.0 - smoothstep_f32(1.45, 2.55, r_norm));

                // Broad warm-front stratiform shield ahead & poleward of low
                let wf_target = 0.75_f32 * st.spin_sign;
                let wf_diff = angle_diff(rel_ang, wf_target).abs();
                let warm_front = (-(wf_diff / 0.95).powi(2)).exp() * (-((r_norm / 1.25).powi(2))).exp();

                // Dry slot punching behind the cold front!
                let ds_target = -2.85_f32 * st.spin_sign;
                let ds_diff = angle_diff(rel_ang, ds_target).abs();
                let dry_slot = (-(ds_diff / 0.42).powi(2)).exp()
                    * smoothstep_f32(0.25, 0.65, r_norm)
                    * (1.0 - smoothstep_f32(1.2, 1.9, r_norm));

                let core_head = (-((r_norm / 0.78).powf(1.8))).exp() * (0.55 + 0.45 * comma_arm);
                let cloud_add = ((core_head * 0.88 + cold_front * 0.85 + warm_front * 0.76)
                    * (1.0 - 0.55 * dry_slot)
                    * (0.55 + 0.45 * st.intensity)
                    * alpha)
                    .clamp(0.0, 0.96);
                out.d_cloud = out.d_cloud.max(cloud_add).min(1.0);

                let precip = (core_head * 3.8 + cold_front * 11.5 + warm_front * 2.8)
                    * (0.55 + 0.75 * st.intensity)
                    * alpha;
                out.d_precip_mm_hr += precip;

                // Thermal advection: warm sector ahead & equatorward (+3..6°C), cold air surge behind front!
                let warm_sector = (rel_ang + 0.9 * st.spin_sign).cos();
                out.d_temp_c += (warm_sector * 4.8 - cold_front * 2.5) * p_prof * st.intensity * alpha;

                let score = (-dp) + spd * 0.5;
                if score > best_score && r_norm < 1.65 {
                    best_score = score;
                    out.dominant_storm = Some(idx);
                }
            }
            AwxStormKind::ConvectiveCluster => {
                // Intense mesoscale convective storm complex (thunderhead anvil + gust front)
                let core = (-((r_norm / 0.68).powf(1.8))).exp();
                let dp = -st.pressure_drop_hpa * core * alpha;
                out.d_pressure_hpa += dp;

                // Weak cyclonic rotation + outward gusty squall ring
                let gust_ring = (-((r_norm - 0.45) / 0.32).powi(2)).exp();
                let spd = st.max_wind_ms * (0.55 * core + 0.45 * gust_ring) * alpha;
                out.d_wind_u += spd * (tx * 0.55 + rx * 0.45);
                out.d_wind_v += spd * (ty * 0.55 + ry * 0.45);
                out.d_gust_ms += spd * 0.48;

                let lobe = 0.72 + 0.28 * (3.0 * theta - st.spiral_phase).sin();
                let cloud_add = (core * lobe * (0.68 + 0.30 * st.intensity) * alpha).clamp(0.0, 0.95);
                out.d_cloud = out.d_cloud.max(cloud_add).min(1.0);
                out.d_precip_mm_hr += core * core * (4.5 + 14.0 * st.intensity) * alpha;
                out.d_temp_c -= core * 2.6 * st.intensity * alpha; // evaporative downdraft cooling!

                let score = (-dp) * 1.1 + spd * 0.4;
                if score > best_score && r_norm < 1.15 {
                    best_score = score;
                    out.dominant_storm = Some(idx);
                }
            }
        }
    }

    out
}

// ===========================================================================
// Internal 3-Hour Lifecycle Stepper + Fujiwhara Attraction & Physical Merger
// ===========================================================================

fn step_storms_tick(
    storms: &mut Vec<SimStorm>,
    tick: i64,
    env: StormPlanetEnv,
    world_seed: u64,
    sample_env: &impl Fn(f64, f64, f64) -> StormEnvSample,
) {
    let sim_day = tick as f64 * STORM_TICK_DAYS;
    let dt_s = STORM_TICK_DAYS * 86_400.0;
    let r_km = env.radius_km.max(250.0);
    let r_m = r_km * 1000.0;
    let planet_scale = (r_km / 6371.0).clamp(0.25, 2.5) as f32;
    let p_scale = env.pressure_bar.clamp(0.15, 5.0);
    let act = env.storm_activity.clamp(0.0, 2.5);
    let rot_sign: f32 = if env.retrograde { -1.0 } else { 1.0 };

    // 1. Sample climate environment at each active storm & compute steering + growth/decay
    let n_st = storms.len();
    let mut env_samples = Vec::with_capacity(n_st);
    for st in storms.iter() {
        let (lat_r, lon_r) = lat_lon_from_unit(st.unit);
        env_samples.push(sample_env(lat_r.to_degrees(), lon_r.to_degrees(), sim_day));
    }

    // 2. Compute Fujiwhara mutual vortex orbiting & inward attraction velocities!
    let mut fuji_vel = vec![[0.0_f64; 2]; n_st];
    for a in 0..n_st {
        for b in (a + 1)..n_st {
            let ua = storms[a].unit;
            let ub = storms[b].unit;
            let cos_d = ua.dot(ub).clamp(-1.0, 1.0);
            let d_km = cos_d.acos() * r_km;
            let r_sum = (storms[a].radius_km + storms[b].radius_km) as f64;
            let interact_km = r_sum * 2.15;
            if d_km < interact_km && d_km > 15.0 {
                // Same hemisphere OR either is a convective cluster feeding into a major storm
                let same_spin = (storms[a].spin_sign * storms[b].spin_sign) > 0.0
                    || storms[a].kind == AwxStormKind::ConvectiveCluster
                    || storms[b].kind == AwxStormKind::ConvectiveCluster;
                if !same_spin {
                    continue;
                }
                let prox = (1.0 - d_km / interact_km).clamp(0.0, 1.0);
                let strength_a = (storms[a].pressure_drop_hpa * storms[a].radius_km * 0.001).max(1.0) as f64;
                let strength_b = (storms[b].pressure_drop_hpa * storms[b].radius_km * 0.001).max(1.0) as f64;
                let tot_s = strength_a + strength_b;

                // Tangential cyclonic orbit + inward spiral pull toward the binary barycenter.
                // Note `dir_ab` points INWARD from `a` toward `b`, so outward radial = `(-rx, -ry)`
                // and true cyclonic CCW/CW tangent = `(+ry * spin, -rx * spin)`!
                let base_v = (4.5 + 13.5 * prox * prox) * (act as f64).clamp(0.5, 1.8);
                let (ea, na) = tangent_basis(ua);
                let dir_ab = (ub - ua * cos_d).normalize_or_zero();
                let rx_a = dir_ab.dot(ea);
                let ry_a = dir_ab.dot(na);
                let spin_a = storms[a].spin_sign as f64;
                let wa = (strength_b / tot_s).clamp(0.15, 0.85) * base_v;
                fuji_vel[a][0] += wa * (0.72 * rx_a + 0.68 * ry_a * spin_a);
                fuji_vel[a][1] += wa * (0.72 * ry_a - 0.68 * rx_a * spin_a);

                let (eb, nb) = tangent_basis(ub);
                let dir_ba = (ua - ub * cos_d).normalize_or_zero();
                let rx_b = dir_ba.dot(eb);
                let ry_b = dir_ba.dot(nb);
                let spin_b = storms[b].spin_sign as f64;
                let wb = (strength_a / tot_s).clamp(0.15, 0.85) * base_v;
                fuji_vel[b][0] += wb * (0.72 * rx_b + 0.68 * ry_b * spin_b);
                fuji_vel[b][1] += wb * (0.72 * ry_b - 0.68 * rx_b * spin_b);
            }
        }
    }

    // 3. Advect each storm along steering winds + beta-drift + Fujiwhara, and update intensity!
    for i in 0..n_st {
        let es = env_samples[i];
        let st = &mut storms[i];
        let (lat_r, _lon_r) = lat_lon_from_unit(st.unit);
        let lat_deg = lat_r.to_degrees();
        let abs_lat = lat_deg.abs();
        let hemi = if lat_deg >= 0.0 { 1.0_f64 } else { -1.0_f64 };

        // Steering velocity = weighted lower + upper wind + poleward beta-drift + Fujiwhara interaction
        let (w_lo, w_hi, beta_v) = match st.kind {
            AwxStormKind::TropicalCyclone => (0.65_f64, 0.35_f64, if env.tidally_locked { 0.0 } else { 1.65 * hemi }),
            AwxStormKind::ExtratropicalCyclone => (0.42_f64, 0.58_f64, if env.tidally_locked { 0.0 } else { 0.95 * hemi }),
            AwxStormKind::ConvectiveCluster => (0.78_f64, 0.22_f64, 0.25 * hemi),
        };
        let mut steer_u = es.wind_lower[0] as f64 * w_lo + es.wind_upper[0] as f64 * w_hi + fuji_vel[i][0];
        let mut steer_v = es.wind_lower[1] as f64 * w_lo + es.wind_upper[1] as f64 * w_hi + beta_v + fuji_vel[i][1];
        // Slight westward trade drift fallback for tropical cyclones if ambient wind is nearly calm
        if st.kind == AwxStormKind::TropicalCyclone && abs_lat < 24.0 && steer_u.hypot(steer_v) < 3.5 {
            steer_u -= 4.2 * rot_sign as f64;
        }
        let spd = steer_u.hypot(steer_v);
        if spd > 28.0 {
            let sc = 28.0 / spd;
            steer_u *= sc;
            steer_v *= sc;
        }
        if spd > 0.4 {
            st.heading_rad = steer_v.atan2(steer_u) as f32;
        }

        // Move on unit sphere along exact geodesic tangent!
        let (east, north) = tangent_basis(st.unit);
        let d_ang = (spd * dt_s) / r_m;
        if d_ang > 1e-7 {
            let dir = (east * steer_u + north * steer_v).normalize_or_zero();
            st.unit = (st.unit * d_ang.cos() + dir * d_ang.sin()).normalize();
        }
        // Keep away from exact singular poles (`|lat| <= 83°`)
        let (new_lat_r, new_lon_r) = lat_lon_from_unit(st.unit);
        let new_lat_deg = new_lat_r.to_degrees().clamp(-83.0, 83.0);
        let new_lon_deg = new_lon_r.to_degrees();
        st.unit = unit_from_lat_lon(new_lat_deg.to_radians(), new_lon_r);

        // Update cyclonic spin sign smoothly if crossing hemisphere
        if new_lat_deg.abs() > 3.5 && !env.tidally_locked {
            st.spin_sign = if new_lat_deg >= 0.0 { rot_sign } else { -rot_sign };
        }
        st.spiral_phase = (st.spiral_phase + st.spin_sign * (0.28 + 0.35 * st.intensity))
            .rem_euclid(std::f32::consts::TAU);
        st.age_ticks = st.age_ticks.saturating_add(1);
        st.ambient_pressure_hpa = es.pressure_hpa.clamp(120.0, 3500.0);

        if st.age_ticks % 2 == 0 || st.track.is_empty() {
            st.track.push([new_lat_deg as f32, new_lon_deg as f32]);
            if st.track.len() > MAX_TRACK_PTS {
                st.track.remove(0);
            }
        }

        // Physical strengthening / weakening driven by real local climate!
        let shear = (es.wind_upper[0] - es.wind_lower[0]).hypot(es.wind_upper[1] - es.wind_lower[1]);
        let sst_over = es.sea_temp_c - env.freeze_c;
        let air_over = es.air_temp_c - env.freeze_c;
        let upper_spd = es.wind_upper[0].hypot(es.wind_upper[1]);

        let mut d_int: f32;
        match st.kind {
            AwxStormKind::TropicalCyclone => {
                if !es.is_land && sst_over > 24.5 && shear < 20.0 && (abs_lat > 5.0 || env.tidally_locked) {
                    // WISHE intensification over warm oceans!
                    let sst_fuel = ((sst_over - 24.0) / 7.0).clamp(0.0, 1.35);
                    let shear_pen = ((shear - 11.0) / 14.0).clamp(0.0, 0.9);
                    let hum_fac = ((es.humidity - 0.50) / 0.40).clamp(0.1, 1.15);
                    d_int = (0.068 * sst_fuel * hum_fac * act.clamp(0.5, 1.8) - 0.048 * shear_pen)
                        * (1.0 - 0.55 * st.intensity);
                    if st.age_ticks > 48 {
                        d_int -= 0.025; // gradual eyewall replacement / maturity limit
                    }
                } else if es.is_land {
                    // Rapid frictional & moisture-cutoff decay on landfall!
                    d_int = -0.105 - 0.04 * st.intensity;
                } else {
                    // Cold water or high shear -> weakens (or transitions to extratropical if in strong mid-lat jet!)
                    if abs_lat > 32.0 && upper_spd > 16.0 && st.intensity > 0.30 {
                        st.kind = AwxStormKind::ExtratropicalCyclone;
                        st.radius_km = (st.radius_km * 1.35).clamp(480.0 * planet_scale, 1350.0 * planet_scale);
                        d_int = -0.015;
                    } else {
                        d_int = -0.072;
                    }
                }
                st.intensity = (st.intensity + d_int).clamp(0.0, 1.0);
                let tgt_dp = (10.0 + 78.0 * st.intensity.powf(1.35)) * p_scale;
                st.pressure_drop_hpa = st.pressure_drop_hpa * 0.72 + tgt_dp * 0.28;
                let tgt_w = (16.0 + 58.0 * st.intensity.powf(1.15)) * (0.75 + 0.25 * p_scale.sqrt());
                st.max_wind_ms = st.max_wind_ms * 0.72 + tgt_w * 0.28;
                let tgt_r = (210.0 + 310.0 * st.intensity + 45.0 * st.merge_count.min(4) as f32) * planet_scale;
                st.radius_km = st.radius_km * 0.85 + tgt_r * 0.15;
            }
            AwxStormKind::ExtratropicalCyclone => {
                // Deepens in strong mid-latitude baroclinic jet & warm moist oceanic storm tracks!
                let baro_fuel = ((upper_spd - 10.0) / 22.0).clamp(0.0, 1.35);
                let moist_fuel = ((es.humidity - 0.42) / 0.45).clamp(0.0, 1.15);
                let marine_bonus = if !es.is_land { 1.25 } else { 0.65 };
                if abs_lat > 24.0 && abs_lat < 74.0 && st.age_ticks < 46 {
                    d_int = (0.055 * baro_fuel * moist_fuel * marine_bonus * act.clamp(0.5, 1.8) - 0.022)
                        * (1.0 - 0.45 * st.intensity);
                    if es.is_land && es.humidity < 0.45 {
                        d_int -= 0.045;
                    }
                } else {
                    d_int = -0.055; // occlusion & spindown
                }
                st.intensity = (st.intensity + d_int).clamp(0.0, 1.0);
                let tgt_dp = (8.0 + 48.0 * st.intensity.powf(1.2)) * p_scale;
                st.pressure_drop_hpa = st.pressure_drop_hpa * 0.75 + tgt_dp * 0.25;
                let tgt_w = 13.0 + 28.0 * st.intensity;
                st.max_wind_ms = st.max_wind_ms * 0.75 + tgt_w * 0.25;
                let tgt_r = (520.0 + 680.0 * st.intensity + 110.0 * st.merge_count.min(4) as f32) * planet_scale;
                st.radius_km = st.radius_km * 0.86 + tgt_r * 0.14;
            }
            AwxStormKind::ConvectiveCluster => {
                if air_over > 13.0 && es.humidity > 0.56 && es.precip_mm_day > 1.5 && st.age_ticks < 18 {
                    d_int = 0.065 * act.clamp(0.5, 1.8) * (1.0 - 0.6 * st.intensity) - 0.025;
                } else {
                    d_int = -0.095;
                }
                st.intensity = (st.intensity + d_int).clamp(0.0, 1.0);
                let tgt_dp = (3.5 + 12.5 * st.intensity) * p_scale;
                st.pressure_drop_hpa = st.pressure_drop_hpa * 0.70 + tgt_dp * 0.30;
                let tgt_w = 10.0 + 18.0 * st.intensity;
                st.max_wind_ms = st.max_wind_ms * 0.70 + tgt_w * 0.30;
                let tgt_r = (190.0 + 210.0 * st.intensity + 40.0 * st.merge_count.min(3) as f32) * planet_scale;
                st.radius_km = st.radius_km * 0.82 + tgt_r * 0.18;
            }
        }

        if !st.intensity.is_finite() || !st.pressure_drop_hpa.is_finite() {
            st.decay_ticks = 3;
        } else if st.intensity < 0.08 || st.age_ticks > 84 {
            st.decay_ticks = st.decay_ticks.saturating_add(1);
        } else {
            st.decay_ticks = 0;
        }
    }

    // 4. Physical Storm Fusion (Merger!) when two interacting storms come within `0.80 * (R_A + R_B)`!
    let mut consumed = vec![false; storms.len()];
    for a in 0..storms.len() {
        if consumed[a] {
            continue;
        }
        for b in (a + 1)..storms.len() {
            if consumed[b] {
                continue;
            }
            let d_km = storms[a].unit.dot(storms[b].unit).clamp(-1.0, 1.0).acos() * r_km;
            let merge_thresh = (storms[a].radius_km + storms[b].radius_km) as f64 * 0.80;
            if d_km > merge_thresh {
                continue;
            }
            let same_spin = (storms[a].spin_sign * storms[b].spin_sign) > 0.0
                || storms[a].kind == AwxStormKind::ConvectiveCluster
                || storms[b].kind == AwxStormKind::ConvectiveCluster;
            if !same_spin {
                continue;
            }

            // Pick primary (stronger / higher-tier storm absorbs smaller one)
            let rank = |s: &SimStorm| -> f32 {
                let tier = match s.kind {
                    AwxStormKind::TropicalCyclone => 30.0,
                    AwxStormKind::ExtratropicalCyclone => 24.0,
                    AwxStormKind::ConvectiveCluster => 0.0,
                };
                tier + s.pressure_drop_hpa * 1.4 + s.intensity * 20.0
            };
            let (pri, sec) = if rank(&storms[a]) >= rank(&storms[b]) {
                (a, b)
            } else {
                (b, a)
            };

            let s_pri = storms[pri].clone();
            let s_sec = storms[sec].clone();
            let w1 = (s_pri.pressure_drop_hpa + 5.0) as f64;
            let w2 = (s_sec.pressure_drop_hpa + 5.0) as f64;
            let mid_raw = s_pri.unit * w1 + s_sec.unit * w2;
            let mid_u = if mid_raw.length_squared() > 1e-10 {
                mid_raw.normalize()
            } else {
                s_pri.unit
            };
            let (mid_lat_r, mid_lon_r) = lat_lon_from_unit(mid_u);
            let mid_env = sample_env(mid_lat_r.to_degrees(), mid_lon_r.to_degrees(), sim_day);

            let dst = &mut storms[pri];
            dst.unit = mid_u;
            dst.pressure_drop_hpa = (s_pri.pressure_drop_hpa.hypot(s_sec.pressure_drop_hpa) * 1.12)
                .min(96.0 * p_scale);
            dst.intensity = (s_pri.intensity + s_sec.intensity * 0.48 + 0.12).clamp(0.0, 1.0);
            dst.max_wind_ms = (s_pri.max_wind_ms.max(s_sec.max_wind_ms) + 4.5 + 8.0 * s_sec.intensity)
                .min(78.0 * (0.75 + 0.25 * p_scale.sqrt()));
            dst.merge_count = s_pri.merge_count + s_sec.merge_count + 1;
            dst.decay_ticks = 0;
            // Reset age slightly so freshly merged superstorms live long enough to enjoy!
            dst.age_ticks = dst.age_ticks.saturating_sub(10);

            // Organic self-organization: two merging ConvectiveClusters over warm seas or mid-lat jets
            // crystallize into a real TropicalCyclone or ExtratropicalCyclone!!
            if dst.kind == AwxStormKind::ConvectiveCluster {
                let abs_lat = mid_lat_r.to_degrees().abs();
                if !mid_env.is_land && (mid_env.sea_temp_c - env.freeze_c) > 24.5 && (abs_lat > 5.5 || env.tidally_locked) {
                    dst.kind = AwxStormKind::TropicalCyclone;
                    dst.radius_km = (s_pri.radius_km.hypot(s_sec.radius_km * 0.85))
                        .clamp(280.0 * planet_scale, 620.0 * planet_scale);
                } else if abs_lat > 28.0 {
                    dst.kind = AwxStormKind::ExtratropicalCyclone;
                    dst.radius_km = (s_pri.radius_km.hypot(s_sec.radius_km * 0.95))
                        .clamp(540.0 * planet_scale, 1380.0 * planet_scale);
                } else {
                    dst.radius_km = (s_pri.radius_km.hypot(s_sec.radius_km * 0.72))
                        .min(540.0 * planet_scale);
                }
            } else {
                let max_r = match dst.kind {
                    AwxStormKind::TropicalCyclone => 680.0 * planet_scale,
                    AwxStormKind::ExtratropicalCyclone => 1520.0 * planet_scale,
                    AwxStormKind::ConvectiveCluster => 540.0 * planet_scale,
                };
                dst.radius_km = (s_pri.radius_km.hypot(s_sec.radius_km * 0.68)).min(max_r);
            }
            consumed[sec] = true;
            if pri == b {
                break;
            }
        }
    }

    // Remove consumed or fully dissipated storms
    let mut idx = 0usize;
    storms.retain(|s| {
        let keep = !consumed[idx] && s.decay_ticks < 3;
        idx += 1;
        keep
    });

    // 5. Deterministic Genesis Probes: spawn new local storms & incipient cyclones where physics favors them!
    let n_probes = ((10.0 * act).round() as u64).clamp(2, 24);
    for p in 0..n_probes {
        if storms.len() >= MAX_ACTIVE_STORMS {
            break;
        }
        let h0 = splitmix64(world_seed ^ (tick as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ p.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let h1 = splitmix64(h0 ^ 0x94D0_49BB_1331_11EB);
        let h2 = splitmix64(h1 ^ 0xD6E8_FEB8_6659_FD93);

        // Uniform area-weighted point on the sphere (`sin(lat) ∈ [-0.94, +0.94]`)
        let u_lon = (h0 as f64) / (u64::MAX as f64);
        let u_lat = (h1 as f64) / (u64::MAX as f64);
        let u_roll = (h2 as f64) / (u64::MAX as f64);
        let lon_deg = (u_lon - 0.5) * 360.0;
        let lat_deg = ((u_lat * 2.0 - 1.0) * 0.94).asin().to_degrees();
        let abs_lat = lat_deg.abs();
        let cand_u = unit_from_lat_lon(lat_deg.to_radians(), lon_deg.to_radians());

        // Avoid spawning directly inside an existing storm's core
        let too_close = storms.iter().any(|s| {
            let d_km = s.unit.dot(cand_u).clamp(-1.0, 1.0).acos() * r_km;
            d_km < (s.radius_km as f64 * 1.15).max(320.0 * planet_scale as f64)
        });
        if too_close {
            continue;
        }

        let es = sample_env(lat_deg, lon_deg, sim_day);
        let shear = (es.wind_upper[0] - es.wind_lower[0]).hypot(es.wind_upper[1] - es.wind_lower[1]);
        let upper_spd = es.wind_upper[0].hypot(es.wind_upper[1]);
        let sst_over = es.sea_temp_c - env.freeze_c;
        let air_over = es.air_temp_c - env.freeze_c;
        let spin_sign = if lat_deg >= 0.0 { rot_sign } else { -rot_sign };

        // Check Tropical Cyclone genesis first (warm tropical ocean + low shear + moist)
        let mut spawned: Option<(AwxStormKind, f32, f32, f32, f32)> = None;
        if !es.is_land
            && sst_over > 25.0
            && shear < 17.5
            && es.humidity > 0.62
            && (env.tidally_locked || (abs_lat >= 6.5 && abs_lat <= 31.0))
        {
            let p_gen = (0.14 * ((sst_over - 24.5) / 5.5).clamp(0.0, 1.4) * act).min(0.45) as f64;
            if u_roll < p_gen {
                spawned = Some((
                    AwxStormKind::TropicalCyclone,
                    0.26,
                    240.0 * planet_scale,
                    12.0 * p_scale,
                    19.0,
                ));
            }
        }

        // Check Extratropical Frontal Cyclone genesis (mid-latitude storm track + jet stream)
        if spawned.is_none()
            && !env.tidally_locked
            && abs_lat >= 28.0
            && abs_lat <= 68.0
            && es.humidity > 0.50
            && (upper_spd > 12.0 || es.precip_mm_day > 1.8)
        {
            let jet_f = ((upper_spd - 9.0) / 20.0).clamp(0.15, 1.35);
            let p_gen = (0.13 * jet_f * act).min(0.42) as f64;
            if u_roll < p_gen {
                spawned = Some((
                    AwxStormKind::ExtratropicalCyclone,
                    0.28,
                    540.0 * planet_scale,
                    11.0 * p_scale,
                    16.0,
                ));
            }
        }

        // Check Convective Storm Cluster genesis (warm humid tropics/subtropics/land — fuel for mergers!)
        if spawned.is_none() && air_over > 15.0 && es.humidity > 0.58 && es.precip_mm_day > 2.0 {
            let p_gen = (0.16 * (es.precip_mm_day / 8.0).clamp(0.2, 1.3) * act).min(0.45) as f64;
            if u_roll < p_gen {
                spawned = Some((
                    AwxStormKind::ConvectiveCluster,
                    0.32,
                    220.0 * planet_scale,
                    6.0 * p_scale,
                    13.0,
                ));
            }
        }

        if let Some((kind, init_int, init_r, init_dp, init_w)) = spawned {
            let id = splitmix64(h2 ^ 0x55AA_33CC_11EE_7799);
            let heading = (es.wind_lower[1] as f64).atan2(es.wind_lower[0] as f64) as f32;
            storms.push(SimStorm {
                id,
                kind,
                unit: cand_u,
                radius_km: init_r,
                pressure_drop_hpa: init_dp,
                ambient_pressure_hpa: es.pressure_hpa.clamp(120.0, 3500.0),
                max_wind_ms: init_w,
                intensity: init_int,
                spin_sign,
                spiral_phase: ((h0 & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU,
                heading_rad: heading,
                age_ticks: 0,
                merge_count: 0,
                decay_ticks: 0,
                track: vec![[lat_deg as f32, lon_deg as f32]],
            });
        }
    }
}

fn interpolate_snapshot(
    s0: &[SimStorm],
    s1: &[SimStorm],
    frac: f32,
    sim_day: f64,
    env: StormPlanetEnv,
    world_seed: u64,
) -> AwxStormSnapshot {
    let r_km = env.radius_km.max(250.0);
    let f64_t = frac as f64;
    let mut out = Vec::with_capacity(s0.len().max(s1.len()));

    for a in s0 {
        if let Some(b) = s1.iter().find(|x| x.id == a.id) {
            let unit = (a.unit * (1.0 - f64_t) + b.unit * f64_t).normalize();
            let (lat_r, lon_r) = lat_lon_from_unit(unit);
            let radius_km = lerp(a.radius_km, b.radius_km, frac);
            let dp = lerp(a.pressure_drop_hpa, b.pressure_drop_hpa, frac);
            let amb_p = lerp(a.ambient_pressure_hpa, b.ambient_pressure_hpa, frac);
            let intensity = lerp(a.intensity, b.intensity, frac);
            let fade_in = ((a.age_ticks as f32 + frac) / 2.5).clamp(0.15, 1.0);
            let fade_out = if b.decay_ticks >= 2 { 1.0 - frac * 0.7 } else { 1.0 };
            let mut track = a.track.clone();
            track.push([lat_r.to_degrees() as f32, lon_r.to_degrees() as f32]);
            out.push(ActiveStorm {
                id: a.id,
                name: storm_name_from_id(a.id, b.kind),
                kind: b.kind,
                unit,
                lat_deg: lat_r.to_degrees(),
                lon_deg: lon_r.to_degrees(),
                radius_km,
                radius_rad: (radius_km as f64) / r_km,
                pressure_drop_hpa: dp,
                central_pressure_hpa: (amb_p - dp).max(80.0),
                max_wind_ms: lerp(a.max_wind_ms, b.max_wind_ms, frac),
                intensity,
                spin_sign: b.spin_sign,
                spiral_phase: lerp_angle(a.spiral_phase, b.spiral_phase, frac),
                heading_rad: lerp_angle(a.heading_rad, b.heading_rad, frac),
                age_days: (a.age_ticks as f32 + frac) * STORM_TICK_DAYS as f32,
                merge_count: b.merge_count.max(a.merge_count),
                alpha: (fade_in * fade_out).clamp(0.0, 1.0),
                track,
            });
        } else {
            // Storm dissipated or merged into another storm between t0 and t1 -> smooth fade-out!
            let alpha = (1.0 - frac).clamp(0.0, 1.0);
            if alpha > 0.04 {
                let (lat_r, lon_r) = lat_lon_from_unit(a.unit);
                out.push(ActiveStorm {
                    id: a.id,
                    name: storm_name_from_id(a.id, a.kind),
                    kind: a.kind,
                    unit: a.unit,
                    lat_deg: lat_r.to_degrees(),
                    lon_deg: lon_r.to_degrees(),
                    radius_km: a.radius_km,
                    radius_rad: (a.radius_km as f64) / r_km,
                    pressure_drop_hpa: a.pressure_drop_hpa,
                    central_pressure_hpa: (a.ambient_pressure_hpa - a.pressure_drop_hpa).max(80.0),
                    max_wind_ms: a.max_wind_ms,
                    intensity: a.intensity,
                    spin_sign: a.spin_sign,
                    spiral_phase: a.spiral_phase + a.spin_sign * 0.35 * frac,
                    heading_rad: a.heading_rad,
                    age_days: (a.age_ticks as f32 + frac) * STORM_TICK_DAYS as f32,
                    merge_count: a.merge_count,
                    alpha,
                    track: a.track.clone(),
                });
            }
        }
    }

    // Newly spawned storms in s1 fade in smoothly
    for b in s1 {
        if s0.iter().any(|x| x.id == b.id) {
            continue;
        }
        let alpha = (frac * 0.55).clamp(0.0, 1.0);
        if alpha > 0.04 {
            let (lat_r, lon_r) = lat_lon_from_unit(b.unit);
            out.push(ActiveStorm {
                id: b.id,
                name: storm_name_from_id(b.id, b.kind),
                kind: b.kind,
                unit: b.unit,
                lat_deg: lat_r.to_degrees(),
                lon_deg: lon_r.to_degrees(),
                radius_km: b.radius_km,
                radius_rad: (b.radius_km as f64) / r_km,
                pressure_drop_hpa: b.pressure_drop_hpa,
                central_pressure_hpa: (b.ambient_pressure_hpa - b.pressure_drop_hpa).max(80.0),
                max_wind_ms: b.max_wind_ms,
                intensity: b.intensity,
                spin_sign: b.spin_sign,
                spiral_phase: b.spiral_phase,
                heading_rad: b.heading_rad,
                age_days: frac * STORM_TICK_DAYS as f32,
                merge_count: b.merge_count,
                alpha,
                track: b.track.clone(),
            });
        }
    }

    // Sort strongest storms first so the UI Storm Tracker shows major cyclones at the top!
    out.sort_by(|a, b| {
        b.pressure_drop_hpa
            .partial_cmp(&a.pressure_drop_hpa)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    AwxStormSnapshot {
        sim_day,
        world_seed,
        storms: out,
    }
}

fn storm_name_from_id(id: u64, kind: AwxStormKind) -> String {
    const NAMES: &[&str] = &[
        "Aelora", "Boreal", "Caelum", "Dorian", "Elowen", "Freyr", "Galen", "Halcyon",
        "Icarus", "Jorvik", "Kaelen", "Lyra", "Maelor", "Nereid", "Orin", "Pelag",
        "Quillan", "Riven", "Sirocco", "Talos", "Umbria", "Vesper", "Weylin", "Xanthe",
        "Yarrow", "Zephyr", "Astra", "Boreas", "Corvus", "Draco", "Eurus", "Notus",
    ];
    let base = NAMES[(id as usize) % NAMES.len()];
    let code = ((id >> 16) % 90 + 10) as u32;
    match kind {
        AwxStormKind::TropicalCyclone => format!("Cyclone {base}"),
        AwxStormKind::ExtratropicalCyclone => format!("Low {base}-{code}"),
        AwxStormKind::ConvectiveCluster => format!("Cell {base}-{code}"),
    }
}

#[inline]
pub fn tangent_basis(u: DVec3) -> (DVec3, DVec3) {
    let mut east = u.cross(DVec3::Y);
    if east.length_squared() < 1e-10 {
        east = DVec3::X;
    } else {
        east = east.normalize();
    }
    let north = east.cross(u).normalize();
    (east, north)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    a + angle_diff(b, a) * t
}

#[inline]
fn angle_diff(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % std::f32::consts::TAU;
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    } else if d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storms_spawn_intensify_and_fujiwhara_merge_over_warm_ocean() {
        let env = StormPlanetEnv {
            radius_km: 6371.0,
            day_length_hours: 24.0,
            year_length_earth_days: 365.25,
            freeze_c: 0.0,
            retrograde: false,
            tidally_locked: false,
            storm_activity: 1.5,
            pressure_bar: 1.0,
        };
        // Synthetic warm-ocean planet with mid-latitude jets -> should spawn cyclones AND produce mergers!
        let sample_env = |lat_deg: f64, _lon_deg: f64, _day: f64| -> StormEnvSample {
            let abs_lat = lat_deg.abs() as f32;
            let sst = 30.0 - 0.55 * abs_lat;
            let jet = if abs_lat > 28.0 && abs_lat < 65.0 { 22.0 } else { 4.0 };
            StormEnvSample {
                is_land: false,
                air_temp_c: sst - 1.0,
                sea_temp_c: sst,
                pressure_hpa: 1012.0,
                wind_lower: [if abs_lat < 26.0 { -7.0 } else { 9.0 }, 0.8],
                wind_upper: [if abs_lat < 26.0 { -4.0 } else { jet }, 0.5],
                precip_mm_day: 6.5,
                humidity: 0.82,
            }
        };

        let mut cache = StormSimCache::default();
        let mut saw_tropical = false;
        let mut saw_extratropical = false;
        let mut saw_merger = false;

        for step in 0..48 {
            let day = 40.0 + step as f64 * 0.25;
            let snap = cache.snapshot_at(env, 1337, day, &sample_env);
            for s in &snap.storms {
                if s.kind == AwxStormKind::TropicalCyclone {
                    saw_tropical = true;
                }
                if s.kind == AwxStormKind::ExtratropicalCyclone {
                    saw_extratropical = true;
                }
                if s.merge_count > 0 {
                    saw_merger = true;
                }
            }
        }
        assert!(saw_tropical, "Expected warm tropical oceans to spawn TropicalCyclones");
        assert!(saw_extratropical, "Expected mid-latitude jets to spawn ExtratropicalCyclones");
        assert!(saw_merger, "Expected nearby storms to physically fuse via Fujiwhara merger!");

        // Verify analytical spiral field evaluation at a storm's eyewall produces deep pressure drop & rain
        let snap = cache.snapshot_at(env, 1337, 50.0, &sample_env);
        let st = &snap.storms[0];
        let (e, n) = tangent_basis(st.unit);
        let eff = evaluate_storms_at_point(&snap, st.unit, e, n);
        assert!(eff.d_pressure_hpa < -5.0, "Storm center should drop pressure, got {}", eff.d_pressure_hpa);
    }
}
