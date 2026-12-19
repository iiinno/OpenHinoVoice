use gpui::{hsla, point, px, App, BoxShadow, FontWeight, Global, Hsla, Pixels, SharedString};

use crate::motion::MotionScheme;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeMode {
    Light,
    #[default]
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct M3EColorScheme {
    pub primary: Hsla,
    pub on_primary: Hsla,
    pub primary_container: Hsla,
    pub on_primary_container: Hsla,
    pub secondary: Hsla,
    pub on_secondary: Hsla,
    pub secondary_container: Hsla,
    pub on_secondary_container: Hsla,
    pub tertiary: Hsla,
    pub on_tertiary: Hsla,
    pub tertiary_container: Hsla,
    pub on_tertiary_container: Hsla,
    pub error: Hsla,
    pub on_error: Hsla,
    pub error_container: Hsla,
    pub on_error_container: Hsla,
    pub surface: Hsla,
    pub on_surface: Hsla,
    pub surface_variant: Hsla,
    pub on_surface_variant: Hsla,
    pub surface_container_lowest: Hsla,
    pub surface_container_low: Hsla,
    pub surface_container: Hsla,
    pub surface_container_high: Hsla,
    pub surface_container_highest: Hsla,
    pub outline: Hsla,
    pub outline_variant: Hsla,
    pub inverse_surface: Hsla,
    pub inverse_on_surface: Hsla,
}

impl M3EColorScheme {
    /// OpenHinoVoice brand seed: authentic Hinomaru Red (`#BC002D` / `rgb(188, 0, 45)`).
    pub fn default_seed() -> Hsla {
        rgb_hex(0xBC002D)
    }

    /// Light "Hinomaru" (日の丸) theme: crisp warm-white paper surface with Hinomaru Red accents.
    pub fn light() -> Self {
        Self {
            primary: rgb_hex(0xBC002D),
            on_primary: rgb_hex(0xFFFFFF),
            primary_container: rgb_hex(0xFFDAD9),
            on_primary_container: rgb_hex(0x41000B),
            secondary: rgb_hex(0x6B4C4F),
            on_secondary: rgb_hex(0xFFFFFF),
            secondary_container: rgb_hex(0xF5E3E4),
            on_secondary_container: rgb_hex(0x2B1517),
            tertiary: rgb_hex(0x288C46),
            on_tertiary: rgb_hex(0xFFFFFF),
            tertiary_container: rgb_hex(0xD4F3DC),
            on_tertiary_container: rgb_hex(0x0B3819),
            error: rgb_hex(0xBA1A1A),
            on_error: rgb_hex(0xFFFFFF),
            error_container: rgb_hex(0xFFDAD6),
            on_error_container: rgb_hex(0x410002),
            surface: rgb_hex(0xFCFBFA),
            on_surface: rgb_hex(0x1B1818),
            surface_variant: rgb_hex(0xEFEAEB),
            on_surface_variant: rgb_hex(0x574E4F),
            surface_container_lowest: rgb_hex(0xFFFFFF),
            surface_container_low: rgb_hex(0xF7F4F4),
            surface_container: rgb_hex(0xF1ECEC),
            surface_container_high: rgb_hex(0xEAE4E4),
            surface_container_highest: rgb_hex(0xE3DCDD),
            outline: rgb_hex(0x887C7D),
            outline_variant: rgb_hex(0xD8CECF),
            inverse_surface: rgb_hex(0x2F2B2B),
            inverse_on_surface: rgb_hex(0xF7F1F1),
        }
    }

    /// Dark "Sumi & Hinomaru" (墨・朱) theme: neutral charcoal surface with luminous Hinomaru accents.
    pub fn dark() -> Self {
        Self {
            primary: rgb_hex(0xFF5468),
            on_primary: rgb_hex(0x3D000D),
            primary_container: rgb_hex(0x960024),
            on_primary_container: rgb_hex(0xFFFFFF),
            secondary: rgb_hex(0xE0BFC2),
            on_secondary: rgb_hex(0x3B2528),
            secondary_container: rgb_hex(0x4A3336),
            on_secondary_container: rgb_hex(0xFCE8EA),
            tertiary: rgb_hex(0x6ED68B),
            on_tertiary: rgb_hex(0x093818),
            tertiary_container: rgb_hex(0x164D28),
            on_tertiary_container: rgb_hex(0xCFF5D8),
            error: rgb_hex(0xFFB4AB),
            on_error: rgb_hex(0x690005),
            error_container: rgb_hex(0x93000A),
            on_error_container: rgb_hex(0xFFDAD6),
            surface: rgb_hex(0x141213),
            on_surface: rgb_hex(0xF2ECEC),
            surface_variant: rgb_hex(0x2C2728),
            on_surface_variant: rgb_hex(0xC2B6B7),
            surface_container_lowest: rgb_hex(0x0E0C0D),
            surface_container_low: rgb_hex(0x1C191A),
            surface_container: rgb_hex(0x221E20),
            surface_container_high: rgb_hex(0x2B2628),
            surface_container_highest: rgb_hex(0x352F31),
            outline: rgb_hex(0x948688),
            outline_variant: rgb_hex(0x473F40),
            inverse_surface: rgb_hex(0xF2ECEC),
            inverse_on_surface: rgb_hex(0x221E20),
        }
    }

    pub fn from_seed(seed: Hsla, is_dark: bool) -> Self {
        // When using the default Hinomaru Red seed, return the hand-tuned brand palettes
        // so neutral surfaces stay crisp warm-white / charcoal-sumi without muddy pink tint.
        let def = Self::default_seed();
        if circular_hue_diff(seed.h, def.h) < 0.01 && (seed.s - def.s).abs() < 0.02 {
            return if is_dark { Self::dark() } else { Self::light() };
        }
        let p_h = seed.h.rem_euclid(1.0);
        let p_s = seed.s.clamp(0.55, 0.88);
        let s_h = (p_h + 12.0 / 360.0).rem_euclid(1.0);
        let s_s = (p_s * 0.35).clamp(0.16, 0.38);
        let t_h = (p_h + 60.0 / 360.0).rem_euclid(1.0);
        let t_s = (p_s * 0.78).clamp(0.45, 0.80);
        let n_h = p_h;
        let n_s = 0.06;
        let nv_s = 0.08;

        if !is_dark {
            Self {
                primary: hsla(p_h, p_s, 0.40, 1.0),
                on_primary: hsla(0.0, 0.0, 1.0, 1.0),
                primary_container: hsla(p_h, (p_s * 0.85).min(1.0), 0.93, 1.0),
                on_primary_container: hsla(p_h, p_s, 0.16, 1.0),
                secondary: hsla(s_h, s_s, 0.42, 1.0),
                on_secondary: hsla(0.0, 0.0, 1.0, 1.0),
                secondary_container: hsla(s_h, (s_s * 1.1).min(0.60), 0.92, 1.0),
                on_secondary_container: hsla(s_h, s_s, 0.16, 1.0),
                tertiary: hsla(t_h, t_s, 0.38, 1.0),
                on_tertiary: hsla(0.0, 0.0, 1.0, 1.0),
                tertiary_container: hsla(t_h, (t_s * 0.85).min(1.0), 0.92, 1.0),
                on_tertiary_container: hsla(t_h, t_s, 0.16, 1.0),
                error: rgb_hex(0xBA1A1A),
                on_error: rgb_hex(0xFFFFFF),
                error_container: rgb_hex(0xFFDAD6),
                on_error_container: rgb_hex(0x410002),
                surface: hsla(n_h, 0.05, 0.985, 1.0),
                on_surface: hsla(n_h, n_s, 0.11, 1.0),
                surface_variant: hsla(n_h, nv_s, 0.91, 1.0),
                on_surface_variant: hsla(n_h, nv_s, 0.32, 1.0),
                surface_container_lowest: hsla(0.0, 0.0, 1.0, 1.0),
                surface_container_low: hsla(n_h, 0.05, 0.965, 1.0),
                surface_container: hsla(n_h, 0.05, 0.94, 1.0),
                surface_container_high: hsla(n_h, 0.05, 0.915, 1.0),
                surface_container_highest: hsla(n_h, 0.05, 0.89, 1.0),
                outline: hsla(n_h, nv_s, 0.50, 1.0),
                outline_variant: hsla(n_h, nv_s, 0.82, 1.0),
                inverse_surface: hsla(n_h, n_s, 0.19, 1.0),
                inverse_on_surface: hsla(n_h, 0.08, 0.95, 1.0),
            }
        } else {
            Self {
                primary: hsla(p_h, (p_s * 0.95).min(1.0), 0.72, 1.0),
                on_primary: hsla(p_h, p_s, 0.15, 1.0),
                primary_container: hsla(p_h, (p_s * 0.85).min(1.0), 0.30, 1.0),
                on_primary_container: hsla(0.0, 0.0, 1.0, 1.0),
                secondary: hsla(s_h, (s_s * 1.1).min(0.55), 0.80, 1.0),
                on_secondary: hsla(s_h, s_s, 0.20, 1.0),
                secondary_container: hsla(s_h, s_s, 0.30, 1.0),
                on_secondary_container: hsla(s_h, (s_s * 1.1).min(0.60), 0.92, 1.0),
                tertiary: hsla(t_h, (t_s * 0.90).min(1.0), 0.75, 1.0),
                on_tertiary: hsla(t_h, t_s, 0.18, 1.0),
                tertiary_container: hsla(t_h, (t_s * 0.80).min(1.0), 0.28, 1.0),
                on_tertiary_container: hsla(t_h, (t_s * 0.90).min(1.0), 0.92, 1.0),
                error: rgb_hex(0xFFB4AB),
                on_error: rgb_hex(0x690005),
                error_container: rgb_hex(0x93000A),
                on_error_container: rgb_hex(0xFFDAD6),
                surface: hsla(n_h, 0.06, 0.08, 1.0),
                on_surface: hsla(n_h, 0.06, 0.92, 1.0),
                surface_variant: hsla(n_h, nv_s, 0.22, 1.0),
                on_surface_variant: hsla(n_h, nv_s, 0.76, 1.0),
                surface_container_lowest: hsla(n_h, 0.06, 0.055, 1.0),
                surface_container_low: hsla(n_h, 0.06, 0.105, 1.0),
                surface_container: hsla(n_h, 0.06, 0.13, 1.0),
                surface_container_high: hsla(n_h, 0.06, 0.165, 1.0),
                surface_container_highest: hsla(n_h, 0.06, 0.205, 1.0),
                outline: hsla(n_h, nv_s, 0.56, 1.0),
                outline_variant: hsla(n_h, nv_s, 0.28, 1.0),
                inverse_surface: hsla(n_h, 0.06, 0.92, 1.0),
                inverse_on_surface: hsla(n_h, 0.06, 0.16, 1.0),
            }
        }
    }

    pub fn hover_layer(base: Hsla, on_color: Hsla) -> Hsla {
        base.blend(on_color.opacity(0.08))
    }

    pub fn pressed_layer(base: Hsla, on_color: Hsla) -> Hsla {
        base.blend(on_color.opacity(0.12))
    }
}

pub fn rgb_hex(hex: u32) -> Hsla {
    let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
    let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
    let b = (hex & 0xFF) as f32 / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) * 0.5;
    let d = max - min;
    if d < 1e-6 {
        return hsla(0.0, 0.0, l, 1.0);
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min)
    } else {
        d / (max + min)
    };
    let h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } / 6.0;
    hsla(h, s, l, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct M3EShape {
    pub none: Pixels,
    pub extra_small: Pixels,
    pub small: Pixels,
    pub medium: Pixels,
    pub large: Pixels,
    pub extra_large: Pixels,
    pub full: Pixels,
}

impl Default for M3EShape {
    fn default() -> Self {
        Self {
            none: px(0.0),
            extra_small: px(4.0),
            small: px(8.0),
            medium: px(12.0),
            large: px(16.0),
            extra_large: px(28.0),
            full: px(9999.0),
        }
    }
}

impl M3EShape {
    pub fn morph(&self, from: Pixels, to: Pixels, progress: f32) -> Pixels {
        let t = progress.clamp(0.0, 1.0);
        let a: f32 = from.into();
        let b: f32 = to.into();
        px(a + (b - a) * t)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct M3ETypeStyle {
    pub font_family: SharedString,
    pub font_size: Pixels,
    pub line_height: Pixels,
    pub font_weight: FontWeight,
}

#[derive(Debug, Clone, PartialEq)]
pub struct M3ETypography {
    pub ui_font_family: SharedString,
    pub mono_font_family: SharedString,
    pub headline_medium: M3ETypeStyle,
    pub title_large: M3ETypeStyle,
    pub title_medium: M3ETypeStyle,
    pub body_large: M3ETypeStyle,
    pub body_medium: M3ETypeStyle,
    pub label_large: M3ETypeStyle,
    pub label_medium: M3ETypeStyle,
    pub mono_metric: M3ETypeStyle,
}

impl Default for M3ETypography {
    fn default() -> Self {
        let ui: SharedString = "BIZ UDPGothic".into();
        let mono: SharedString = "JetBrains Mono".into();
        let s = |f: &SharedString, sz: f32, lh: f32, w: FontWeight| M3ETypeStyle {
            font_family: f.clone(),
            font_size: px(sz),
            line_height: px(lh),
            font_weight: w,
        };
        Self {
            ui_font_family: ui.clone(),
            mono_font_family: mono.clone(),
            headline_medium: s(&ui, 28.0, 36.0, FontWeight::SEMIBOLD),
            title_large: s(&ui, 22.0, 28.0, FontWeight::SEMIBOLD),
            title_medium: s(&ui, 16.0, 24.0, FontWeight::SEMIBOLD),
            body_large: s(&ui, 16.0, 24.0, FontWeight::NORMAL),
            body_medium: s(&ui, 14.0, 20.0, FontWeight::NORMAL),
            label_large: s(&ui, 14.0, 20.0, FontWeight::SEMIBOLD),
            label_medium: s(&ui, 12.0, 16.0, FontWeight::SEMIBOLD),
            mono_metric: s(&mono, 13.0, 18.0, FontWeight::SEMIBOLD),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M3EElevation {
    Level0,
    Level1,
    Level2,
    Level3,
}

impl M3EElevation {
    pub fn shadows(self, is_dark: bool) -> Vec<BoxShadow> {
        let scale = if is_dark { 1.45 } else { 1.0 };
        let sh = |y: f32, blur: f32, alpha: f32| BoxShadow {
            color: hsla(0.0, 0.0, 0.0, (alpha * scale).min(0.65)),
            offset: point(px(0.0), px(y)),
            blur_radius: px(blur),
            spread_radius: px(0.0),
            inset: false,
        };
        match self {
            Self::Level0 => Vec::new(),
            Self::Level1 => vec![sh(1.0, 3.0, 0.14)],
            Self::Level2 => vec![sh(2.0, 6.0, 0.18)],
            Self::Level3 => vec![sh(4.0, 12.0, 0.22)],
        }
    }
}

#[derive(Debug, Clone)]
pub struct M3ETheme {
    pub mode: ThemeMode,
    pub seed: Hsla,
    pub colors: M3EColorScheme,
    pub shapes: M3EShape,
    pub typography: M3ETypography,
    pub motion: MotionScheme,
}

impl Global for M3ETheme {}

impl Default for M3ETheme {
    fn default() -> Self {
        Self::dark()
    }
}

impl M3ETheme {
    pub fn light() -> Self {
        Self::from_seed(M3EColorScheme::default_seed(), ThemeMode::Light)
    }

    pub fn dark() -> Self {
        Self::from_seed(M3EColorScheme::default_seed(), ThemeMode::Dark)
    }

    pub fn from_seed(seed: Hsla, mode: ThemeMode) -> Self {
        Self {
            mode,
            seed,
            colors: M3EColorScheme::from_seed(seed, matches!(mode, ThemeMode::Dark)),
            shapes: M3EShape::default(),
            typography: M3ETypography::default(),
            motion: MotionScheme::Expressive,
        }
    }

    pub fn is_dark(&self) -> bool {
        matches!(self.mode, ThemeMode::Dark)
    }

    pub fn current(cx: &App) -> Self {
        cx.try_global::<M3ETheme>().cloned().unwrap_or_default()
    }
}

fn circular_hue_diff(a: f32, b: f32) -> f32 {
    let d = (a.rem_euclid(1.0) - b.rem_euclid(1.0)).abs();
    d.min(1.0 - d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_hue_diff_handles_wrap_around() {
        assert!((circular_hue_diff(0.995, 0.005) - 0.01).abs() < 1e-5);
        assert!((circular_hue_diff(-0.005, 0.005) - 0.01).abs() < 1e-5);
        assert!((circular_hue_diff(1.25, 0.25)).abs() < 1e-5);
    }

    #[test]
    fn from_seed_wraps_out_of_range_hues() {
        let neg = M3ETheme::from_seed(
            Hsla {
                h: -0.25,
                s: 0.7,
                l: 0.5,
                a: 1.0,
            },
            ThemeMode::Dark,
        );
        let pos = M3ETheme::from_seed(
            Hsla {
                h: 0.75,
                s: 0.7,
                l: 0.5,
                a: 1.0,
            },
            ThemeMode::Dark,
        );
        assert!((neg.colors.primary.h - pos.colors.primary.h).abs() < 1e-5);
        assert!(neg.colors.primary.h >= 0.0 && neg.colors.primary.h < 1.0);
        assert!(neg.colors.secondary.h >= 0.0 && neg.colors.secondary.h < 1.0);
        assert!(neg.colors.tertiary.h >= 0.0 && neg.colors.tertiary.h < 1.0);
    }

    #[test]
    fn from_seed_matches_default_hinomaru_across_wrap() {
        let def = M3EColorScheme::default_seed();
        let wrapped = Hsla {
            h: def.h + 1.0,
            s: def.s,
            l: def.l,
            a: 1.0,
        };
        assert_eq!(
            M3EColorScheme::from_seed(wrapped, true),
            M3EColorScheme::dark()
        );
    }
}
