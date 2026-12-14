//! Shared by Studio, the persistent lighting worker and the export CLI.
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

pub const RENDER_REVISION: u32 = 4;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum LightingPreset {
    Reference,
    #[value(name = "golden_hour", alias = "golden-hour")]
    GoldenHour,
    Dramatic,
    Overcast,
    #[value(name = "blue_hour", alias = "blue-hour")]
    BlueHour,
    Moonlight,
    Storm,
}

impl LightingPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Reference => "Daylight",
            Self::GoldenHour => "Golden hour",
            Self::Dramatic => "Dramatic",
            Self::Overcast => "Overcast",
            Self::BlueHour => "Blue hour",
            Self::Moonlight => "Moonlight",
            Self::Storm => "Storm clouds",
        }
    }

    pub fn defaults(self) -> (f32, f32, f32, f32) {
        let l = self.light();
        (l.elevation, l.azimuth, l.exposure, l.saturation)
    }

    pub fn light(self) -> Light {
        // Elevation, bearing, exposure, saturation, cloud cover, angular radius, mist.
        let (elevation, azimuth, exposure, saturation, clouds, softness, mist) = match self {
            Self::Reference => (47., 225., 1.82, 1.06, 0., 0.55, 0.),
            Self::GoldenHour => (19., 240., 2.08, 1.12, 0., 0.75, 0.),
            Self::Dramatic => (28., 215., 1.94, 1.08, 0., 0.60, 0.),
            Self::Overcast => (56., 225., 1.98, 0.96, 0.78, 5.5, 0.),
            Self::BlueHour => (9., 170., 1.18, 0.96, 0.26, 1.8, 0.08),
            Self::Moonlight => (32., 315., 0.63, 0.72, 0.05, 0.42, 0.04),
            Self::Storm => (24., 205., 1.08, 0.70, 0.93, 6.4, 0.15),
        };
        Light {
            base: self,
            elevation,
            azimuth,
            exposure,
            saturation,
            clouds,
            softness,
            mist,
            power: 1.,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Light {
    pub base: LightingPreset,
    pub elevation: f32,
    pub azimuth: f32,
    pub exposure: f32,
    pub saturation: f32,
    pub power: f32,
    pub clouds: f32,
    pub softness: f32,
    pub mist: f32,
}

impl Light {
    pub fn radiance(self) -> [f32; 3] {
        let warm = ((30. - self.elevation) / 20.0).clamp(0., 1.);
        let rgb = match self.base {
            LightingPreset::Reference => [9.60 + 2.6 * warm, 8.95 - 1.6 * warm, 7.65 - 3.5 * warm],
            LightingPreset::GoldenHour => [12.40, 7.20, 3.85],
            LightingPreset::Dramatic => [10.80, 8.50, 6.20],
            LightingPreset::Overcast => [4.10, 4.35, 4.65],
            LightingPreset::BlueHour => [7.0, 3.65, 3.95],
            LightingPreset::Moonlight => [2.7, 3.85, 6.15],
            LightingPreset::Storm => [2.85, 3.42, 4.0],
        };
        let transmission = |cover: f32| 1. - 0.68 * cover;
        rgb.map(|v| {
            v * self.power * transmission(self.clouds) / transmission(self.base.light().clouds)
        })
    }

    // Include reflected sky, sea and indirect illumination in the time-of-day tint.
    pub fn sky_tint(self) -> [f32; 3] {
        match self.base {
            LightingPreset::Moonlight => [0.36, 0.59, 1.0],
            LightingPreset::BlueHour => [0.66, 0.72, 1.12],
            LightingPreset::Storm => [0.74, 0.87, 0.94],
            _ => [1.; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum RenderStyle {
    Realistic,
    Topographic,
    Unlit,
    Noir,
    Cyanotype,
    Parchment,
    Poster,
}

impl RenderStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Realistic => "Realistic",
            Self::Topographic => "Topographic",
            Self::Unlit => "Flat color",
            Self::Noir => "Silver noir",
            Self::Cyanotype => "Cyanotype",
            Self::Parchment => "Parchment",
            Self::Poster => "Travel poster",
        }
    }

    pub fn mode(self) -> u32 {
        match self {
            Self::Unlit => 1,
            Self::Topographic => 2,
            _ => 0,
        }
    }

    pub fn grade(self) -> Grade {
        let (contrast, blend, steps, palette) = match self {
            Self::Noir => (1.28, 1., 0, [[9, 10, 14], [123, 127, 131], [255, 253, 243]]),
            Self::Cyanotype => (1.14, 1., 0, [[4, 16, 56], [24, 111, 167], [220, 249, 248]]),
            Self::Parchment => (
                0.96,
                0.93,
                0,
                [[46, 29, 22], [169, 129, 78], [255, 242, 202]],
            ),
            Self::Poster => (
                1.10,
                0.74,
                7,
                [[8, 38, 62], [23, 150, 141], [255, 219, 139]],
            ),
            _ => (1., 0., 0, [[12, 22, 42], [103, 134, 140], [255, 240, 206]]),
        };
        Grade {
            contrast,
            warmth: 0.,
            blend,
            steps,
            palette,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Grade {
    pub contrast: f32,
    pub warmth: f32,
    pub blend: f32,
    pub steps: u8,
    pub palette: [[u8; 3]; 3],
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Appearance {
    pub style: RenderStyle,
    pub grade: Grade,
    pub light: Light,
}

impl Default for Appearance {
    fn default() -> Self {
        Self::new(RenderStyle::Realistic, LightingPreset::Reference)
    }
}

impl Appearance {
    pub fn new(style: RenderStyle, preset: LightingPreset) -> Self {
        Self {
            style,
            grade: style.grade(),
            light: preset.light(),
        }
    }

    pub fn valid(self) -> bool {
        let l = self.light;
        let g = self.grade;
        (4.0..=90.).contains(&l.elevation)
            && (0.0..=360.).contains(&l.azimuth)
            && (0.06..=5.).contains(&l.exposure)
            && (0.0..=2.5).contains(&l.saturation)
            && (0.0..=3.).contains(&l.power)
            && (0.0..=0.95).contains(&l.clouds)
            && (0.1..=8.).contains(&l.softness)
            && (0.0..=0.6).contains(&l.mist)
            && (0.4..=2.).contains(&g.contrast)
            && (-1.0..=1.).contains(&g.warmth)
            && (0.0..=1.).contains(&g.blend)
            && (g.steps == 0 || (2..=16).contains(&g.steps))
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let look: Self = serde_json::from_str(s).map_err(|e| e.to_string())?;
        look.valid()
            .then_some(look)
            .ok_or_else(|| "Style settings are out of range".into())
    }
}

// Saved styles deliberately omit render cost and scene options. Tile reuse
// needs both to prevent visible seams after changing the quality preset.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct TileSettings {
    pub look: Appearance,
    pub rays: Option<[u32; 2]>,
    pub grass: Option<f32>,
}

impl TileSettings {
    pub fn suffix(self) -> String {
        if self.look == Appearance::default()
            && self.rays == Some([8, 16])
            && self.grass == Some(1.)
        {
            return String::new();
        }
        // Stable across Windows and Linux. The manifest compares the full settings.
        let hash = serde_json::to_vec(&self)
            .unwrap()
            .iter()
            .fold(2166136261u32, |h, &b| {
                (h ^ u32::from(b)).wrapping_mul(16777619)
            });
        format!("_{hash:08x}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_round_trip_and_invalid_inputs_fail() {
        for &style in RenderStyle::value_variants() {
            for &preset in LightingPreset::value_variants() {
                let look = Appearance::new(style, preset);
                assert_eq!(
                    Appearance::parse(&serde_json::to_string(&look).unwrap()).unwrap(),
                    look
                );
            }
        }
        let mut invalid = Appearance::default();
        invalid.grade.steps = 1;
        assert!(Appearance::parse(&serde_json::to_string(&invalid).unwrap()).is_err());
    }
}
