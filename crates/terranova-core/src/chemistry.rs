//! Planetary liquid & phase-change chemistry.
//!
//! Primary focus is terrestrial water (`H2O`) with pressure-adjusted boiling and freezing
//! points (Clausius-Clapeyron). Also includes experimental exotic liquid cycles
//! (Methane, Ammonia, Carbon Dioxide, or Custom) for speculative worldbuilding.

use serde::{Deserialize, Serialize};

const R_GAS: f64 = 8.314_462_618; // J / (mol * K)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiquidKind {
    None,
    Water,
    Methane,
    Ammonia,
    CarbonDioxide,
    Custom,
}

impl LiquidKind {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Water,
        Self::Methane,
        Self::Ammonia,
        Self::CarbonDioxide,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None (Dry / No Surface Liquid)",
            Self::Water => "Water (H2O)",
            Self::Methane => "Methane (CH4 — Experimental)",
            Self::Ammonia => "Ammonia (NH3 — Experimental)",
            Self::CarbonDioxide => "Carbon Dioxide (CO2 — Experimental)",
            Self::Custom => "Custom Liquid (Experimental)",
        }
    }

    pub fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    pub fn is_experimental(self) -> bool {
        !matches!(self, Self::None | Self::Water)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiquidProperties {
    pub name: String,
    pub experimental: bool,
    /// Freezing point at 1.0 bar (or triple-point reference if >1 bar) in Celsius.
    pub ref_freeze_c: f64,
    /// Boiling point at `ref_pressure_bar` in Celsius.
    pub ref_boil_c: f64,
    /// Reference pressure for `ref_boil_c` in bar.
    pub ref_pressure_bar: f64,
    /// Triple-point pressure in bar (below this, liquid sublimates directly).
    pub triple_pressure_bar: f64,
    /// Latent heat of vaporization (J/kg).
    pub latent_heat_vap_j_kg: f64,
    /// Latent heat of fusion (J/kg).
    pub latent_heat_fusion_j_kg: f64,
    /// Molar mass (kg/mol).
    pub molar_mass_kg_mol: f64,
    /// Liquid density (kg/m^3).
    pub liquid_density_kg_m3: f64,
    /// Whether the solid ice floats on the liquid (true for Water; false for Methane/CO2).
    pub solid_floats: bool,
    /// Visual ocean tint (sRGB 0..1).
    pub liquid_color: [f32; 3],
    /// Visual glacier / sea-ice tint (sRGB 0..1).
    pub ice_color: [f32; 3],
}

impl LiquidProperties {
    pub fn preset(kind: LiquidKind) -> Self {
        match kind {
            LiquidKind::None => Self {
                name: "No Surface Liquid".to_owned(),
                experimental: false,
                ref_freeze_c: -273.15,
                ref_boil_c: -273.15,
                ref_pressure_bar: 1.0,
                triple_pressure_bar: 1e9,
                latent_heat_vap_j_kg: 1.0,
                latent_heat_fusion_j_kg: 1.0,
                molar_mass_kg_mol: 0.018,
                liquid_density_kg_m3: 1000.0,
                solid_floats: false,
                liquid_color: [0.36, 0.30, 0.24],
                ice_color: [0.70, 0.68, 0.66],
            },
            LiquidKind::Water => Self {
                name: "Water (H2O)".to_owned(),
                experimental: false,
                ref_freeze_c: 0.0,
                ref_boil_c: 100.0,
                ref_pressure_bar: 1.01325,
                triple_pressure_bar: 0.0061165,
                latent_heat_vap_j_kg: 2_257_000.0,
                latent_heat_fusion_j_kg: 334_000.0,
                molar_mass_kg_mol: 0.018015,
                liquid_density_kg_m3: 1025.0,
                solid_floats: true,
                liquid_color: [0.09, 0.30, 0.56],
                ice_color: [0.89, 0.94, 0.98],
            },
            LiquidKind::Methane => Self {
                name: "Methane (CH4)".to_owned(),
                experimental: true,
                ref_freeze_c: -182.5,
                ref_boil_c: -161.5,
                ref_pressure_bar: 1.01325,
                triple_pressure_bar: 0.117,
                latent_heat_vap_j_kg: 510_000.0,
                latent_heat_fusion_j_kg: 58_700.0,
                molar_mass_kg_mol: 0.01604,
                liquid_density_kg_m3: 423.0,
                solid_floats: false,
                liquid_color: [0.42, 0.34, 0.19],
                ice_color: [0.78, 0.72, 0.62],
            },
            LiquidKind::Ammonia => Self {
                name: "Ammonia (NH3)".to_owned(),
                experimental: true,
                ref_freeze_c: -77.7,
                ref_boil_c: -33.3,
                ref_pressure_bar: 1.01325,
                triple_pressure_bar: 0.0608,
                latent_heat_vap_j_kg: 1_371_000.0,
                latent_heat_fusion_j_kg: 332_000.0,
                molar_mass_kg_mol: 0.01703,
                liquid_density_kg_m3: 682.0,
                solid_floats: false,
                liquid_color: [0.22, 0.44, 0.48],
                ice_color: [0.82, 0.91, 0.92],
            },
            LiquidKind::CarbonDioxide => Self {
                name: "Liquid CO2".to_owned(),
                experimental: true,
                ref_freeze_c: -56.6,
                ref_boil_c: -10.0,
                ref_pressure_bar: 26.5,
                triple_pressure_bar: 5.185,
                // Low-pressure vaporization enthalpy (~380 kJ/kg) matches CO2's real triple point (-56.6°C @ 5.185 bar)
                latent_heat_vap_j_kg: 380_000.0,
                latent_heat_fusion_j_kg: 196_000.0,
                molar_mass_kg_mol: 0.04401,
                liquid_density_kg_m3: 1101.0,
                solid_floats: false,
                liquid_color: [0.36, 0.41, 0.49],
                ice_color: [0.92, 0.93, 0.95],
            },
            LiquidKind::Custom => Self {
                name: "Custom Liquid".to_owned(),
                experimental: true,
                ..Self::preset(LiquidKind::Water)
            },
        }
    }

    /// Boiling temperature (°C) at surface pressure `pressure_bar` via Clausius-Clapeyron.
    pub fn boiling_point_c(&self, pressure_bar: f64) -> f64 {
        let p = pressure_bar.max(1e-5);
        let t_ref_k = (self.ref_boil_c + 273.15).max(10.0);
        let h_molar = (self.latent_heat_vap_j_kg * self.molar_mass_kg_mol).max(100.0);
        let inv_t = (1.0 / t_ref_k) - (R_GAS / h_molar) * (p / self.ref_pressure_bar.max(1e-5)).ln();
        if inv_t <= 1.0 / 1273.15 {
            1000.0
        } else {
            ((1.0 / inv_t) - 273.15).min(1000.0)
        }
    }

    /// Freezing temperature (°C) with weak pressure dependence anchored to the triple point.
    pub fn freezing_point_c(&self, pressure_bar: f64) -> f64 {
        let slope_c_per_bar = if self.solid_floats { -0.0074 } else { 0.015 };
        self.ref_freeze_c + slope_c_per_bar * (pressure_bar - self.triple_pressure_bar)
    }

    /// True if surface pressure supports a stable liquid phase above the triple point.
    pub fn liquid_phase_possible(&self, pressure_bar: f64) -> bool {
        pressure_bar >= self.triple_pressure_bar
            && self.boiling_point_c(pressure_bar) > self.freezing_point_c(pressure_bar)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiquidCycle {
    pub kind: LiquidKind,
    pub properties: LiquidProperties,
}

impl Default for LiquidCycle {
    fn default() -> Self {
        Self::from_kind(LiquidKind::Water)
    }
}

impl LiquidCycle {
    pub fn from_kind(kind: LiquidKind) -> Self {
        Self {
            kind,
            properties: LiquidProperties::preset(kind),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_boiling_point_at_1_3_bar_matches_decillon() {
        let water = LiquidProperties::preset(LiquidKind::Water);
        let boil_earth = water.boiling_point_c(1.01325);
        assert!((boil_earth - 100.0).abs() < 0.05);

        let boil_decillon = water.boiling_point_c(1.3);
        assert!(
            (boil_decillon - 107.1).abs() < 1.0,
            "expected ~107 C at 1.3 bar, got {boil_decillon}"
        );
    }
}
