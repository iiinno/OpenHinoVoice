//! Keyboard hotkey normalization and modifier-key filtering helpers for `DesktopAppShell`.

pub(crate) fn is_modifier_only_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "control" | "ctrl" | "shift" | "alt" | "meta" | "super" | "platform" | "command" | "win"
    )
}

pub(crate) fn format_hotkey(key: &str, mods: &gpui::Modifiers) -> String {
    let mut parts: Vec<String> = Vec::new();
    if mods.control {
        parts.push("Ctrl".to_string());
    }
    if mods.alt {
        parts.push("Alt".to_string());
    }
    if mods.shift {
        parts.push("Shift".to_string());
    }
    if mods.platform {
        parts.push("Super".to_string());
    }
    let key_label = match key.to_ascii_lowercase().as_str() {
        "space" | " " => "Space".to_string(),
        "enter" | "return" => "Enter".to_string(),
        "tab" => "Tab".to_string(),
        "backspace" => "Backspace".to_string(),
        "delete" => "Delete".to_string(),
        "insert" => "Insert".to_string(),
        "home" => "Home".to_string(),
        "end" => "End".to_string(),
        "pageup" => "PageUp".to_string(),
        "pagedown" => "PageDown".to_string(),
        "up" => "Up".to_string(),
        "down" => "Down".to_string(),
        "left" => "Left".to_string(),
        "right" => "Right".to_string(),
        "pause" => "Pause".to_string(),
        other
            if other.starts_with('f')
                && !other[1..].is_empty()
                && other[1..].chars().all(|c| c.is_ascii_digit()) =>
        {
            other.to_ascii_uppercase()
        }
        other if other.len() == 1 => other.to_ascii_uppercase(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        }
    };
    if key_label.is_empty() {
        return String::new();
    }
    parts.push(key_label);
    parts.join("+")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_only_keys_are_detected_case_insensitively() {
        for k in [
            "control", "Control", "ctrl", "SHIFT", "alt", "Meta", "super", "platform", "command",
            "win",
        ] {
            assert!(is_modifier_only_key(k), "expected modifier: {k}");
        }
        for k in ["f8", "space", "a", "enter", "escape", ""] {
            assert!(!is_modifier_only_key(k), "expected non-modifier: {k}");
        }
    }

    #[test]
    fn format_hotkey_handles_function_and_special_keys() {
        let none = gpui::Modifiers::default();
        assert_eq!(format_hotkey("f8", &none), "F8");
        assert_eq!(format_hotkey("F12", &none), "F12");
        assert_eq!(format_hotkey("f", &none), "F");
        assert_eq!(format_hotkey("space", &none), "Space");
        assert_eq!(format_hotkey(" ", &none), "Space");
        assert_eq!(format_hotkey("return", &none), "Enter");
        assert_eq!(format_hotkey("pageup", &none), "PageUp");
        assert_eq!(format_hotkey("", &none), "");
    }

    #[test]
    fn format_hotkey_orders_modifiers_consistently() {
        let all = gpui::Modifiers {
            control: true,
            alt: true,
            shift: true,
            platform: true,
            ..Default::default()
        };
        assert_eq!(format_hotkey("k", &all), "Ctrl+Alt+Shift+Super+K");

        let ctrl_shift = gpui::Modifiers {
            control: true,
            shift: true,
            ..Default::default()
        };
        assert_eq!(format_hotkey("space", &ctrl_shift), "Ctrl+Shift+Space");
    }
}
