//! Minimal Sculta-Pipe syntax highlighting for the code editor.

use eframe::egui::text::{LayoutJob, TextFormat};
use eframe::egui::{Color32, FontId};

const PRIMITIVES: &[&str] = &[
    "box", "cyl", "cylinder", "prism", "cone", "frustum", "sphere", "torus", "pipe", "revolve", "loft", "thread",
    "arc_tube", "tube", "extrude2d", "sweep", "text3d", "load", "bezier", "nurbs", "bspline", "gear", "sheet",
    "hollow_cyl", "helix", "load_scene", "load_solid",
];
const SELECTORS: &[&str] = &[
    "vertical", "horizontal", "top_rim", "bottom_rim", "outer_rim", "sharp", "all", "top", "bottom", "sides",
    "front", "back", "left", "right", "x", "y", "z", "min", "center", "max", "true", "false", "pi",
    "def", "for", "in", "range",
];

struct Palette {
    text: Color32,
    comment: Color32,
    string: Color32,
    number: Color32,
    primitive: Color32,
    op: Color32,
    keyword: Color32,
    pipe: Color32,
    kwarg: Color32,
    error_bg: Color32,
}

fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            text: Color32::from_rgb(212, 215, 222),
            comment: Color32::from_rgb(110, 120, 135),
            string: Color32::from_rgb(152, 195, 121),
            number: Color32::from_rgb(209, 154, 102),
            primitive: Color32::from_rgb(97, 175, 239),
            op: Color32::from_rgb(229, 192, 123),
            keyword: Color32::from_rgb(86, 182, 194),
            pipe: Color32::from_rgb(198, 120, 221),
            kwarg: Color32::from_rgb(171, 178, 191),
            error_bg: Color32::from_rgb(92, 32, 36),
        }
    } else {
        Palette {
            text: Color32::from_rgb(40, 44, 52),
            comment: Color32::from_rgb(140, 145, 155),
            string: Color32::from_rgb(60, 130, 50),
            number: Color32::from_rgb(170, 95, 20),
            primitive: Color32::from_rgb(30, 100, 200),
            op: Color32::from_rgb(150, 105, 0),
            keyword: Color32::from_rgb(0, 130, 140),
            pipe: Color32::from_rgb(150, 50, 180),
            kwarg: Color32::from_rgb(90, 95, 105),
            error_bg: Color32::from_rgb(255, 215, 215),
        }
    }
}

/// 1-based line number from a Sculta error such as `line 3: unknown identifier 'foo'`.
pub fn error_line(err: &str) -> Option<usize> {
    let rest = &err[err.find("line ")? + 5..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub fn layout(text: &str, err_line: Option<usize>, dark: bool) -> LayoutJob {
    let pal = palette(dark);
    let font = FontId::monospace(13.5);
    let mut job = LayoutJob::default();

    for (idx, line) in text.split_inclusive('\n').enumerate() {
        let background = if err_line == Some(idx + 1) { pal.error_bg } else { Color32::TRANSPARENT };
        let mut push = |s: &str, color: Color32| {
            job.append(s, 0.0, TextFormat { font_id: font.clone(), color, background, ..Default::default() });
        };
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let c = bytes[i];
            let start = i;
            if c == b'#' {
                let end = line.trim_end_matches('\n').len();
                push(&line[i..end], pal.comment);
                i = end;
            } else if c == b'"' || c == b'\'' {
                i += 1;
                while i < bytes.len() && bytes[i] != c && bytes[i] != b'\n' {
                    i += 1;
                }
                i = (i + 1).min(bytes.len());
                push(&line[start..i], pal.string);
            } else if c.is_ascii_digit() || (c == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.') {
                    i += 1;
                }
                push(&line[start..i], pal.number);
            } else if c.is_ascii_alphabetic() || c == b'_' {
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                let next = line[i..].trim_start_matches(' ').as_bytes().first().copied();
                let color = if next == Some(b'(') {
                    if PRIMITIVES.contains(&word) { pal.primitive } else { pal.op }
                } else if next == Some(b'=') && line[i..].trim_start_matches(' ').as_bytes().get(1) != Some(&b'=') && start > 0 {
                    pal.kwarg
                } else if SELECTORS.contains(&word) {
                    pal.keyword
                } else {
                    pal.text
                };
                push(word, color);
            } else if c == b'|' {
                i += 1;
                push("|", pal.pipe);
            } else {
                // whitespace, punctuation, and any non-ASCII run
                i += 1;
                while i < bytes.len() && !line.is_char_boundary(i) {
                    i += 1;
                }
                push(&line[start..i], pal.text);
            }
        }
    }
    job
}
