//! sculta-studio: live Sculta-Pipe editor with a GPU 3D viewport.
//!
//! Usage: sculta-studio [script.sculta]
//!
//! The script is re-evaluated on a worker thread a moment after every edit (and whenever the
//! file changes on disk, so an external editor or an agent can drive the view too). The last
//! good model stays on screen while the script has an error.

mod geometry;
mod highlight;
mod view;

use eframe::egui::{self, Color32, RichText};
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};
use geometry::{EvalOutput, EvalRequest};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant, SystemTime};
use view::{Camera, GpuPart, Viewport};

const SAMPLE: &str = r#"# Edit me: the model updates as you type.
plate = box(4, 2, 0.4, z0=0)
  | bevel(vertical, 0.25, segs=4)
  | cut(cyl(0.5, 1.0), at=(0, 0, 0.2))
  | cut(cyl(0.2, 1.0), at=[(-1.5,-0.6,0.2), (-1.5,0.6,0.2), (1.5,-0.6,0.2), (1.5,0.6,0.2)])
  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)

boss = pipe(0.75, 0.5, 0.6) | on(plate)
part = plate | add(boss)
"#;

const DEBOUNCE: Duration = Duration::from_millis(120);
const WATCH_INTERVAL: Duration = Duration::from_millis(500);

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

struct Studio {
    path: PathBuf,
    text: String,
    /// Buffer differs from the file on disk.
    unsaved: bool,
    disk_mtime: Option<SystemTime>,
    disk_changed: bool,
    last_watch: Instant,

    strict: bool,
    smooth: bool,
    show_edges: bool,
    show_grid: bool,

    tx: Sender<EvalRequest>,
    rx: Receiver<EvalOutput>,
    next_id: u64,
    /// Set when the text changed and has not been sent for evaluation yet.
    edited_at: Option<Instant>,
    pending: bool,

    report: String,
    error: Option<String>,
    status: String,
    parts: Vec<GpuPart>,
    visible: Vec<bool>,
    scene_bounds: Option<([f32; 3], [f32; 3])>,
    grid: Option<GpuPart>,
    last_cpu: Option<EvalOutput>,

    viewport: Option<Viewport>,
    camera: Camera,
    /// Viewport width / height, for framing the model.
    aspect: f32,
    fitted: bool,

    /// `--screenshot out.png`: save the window once the model is on screen, then exit.
    screenshot: Option<PathBuf>,
    frames_with_model: u32,
}

impl Studio {
    fn new(cc: &eframe::CreationContext<'_>, path: PathBuf, screenshot: Option<PathBuf>) -> Self {
        let (text, on_disk) = match std::fs::read_to_string(&path) {
            Ok(t) => (t, true),
            Err(_) => (SAMPLE.to_string(), false),
        };
        let (tx, req_rx) = mpsc::channel::<EvalRequest>();
        let (res_tx, rx) = mpsc::channel::<EvalOutput>();
        let ctx = cc.egui_ctx.clone();
        std::thread::Builder::new()
            .name("sculta-eval".into())
            .spawn(move || {
                while let Ok(mut req) = req_rx.recv() {
                    // only the newest pending edit matters
                    while let Ok(newer) = req_rx.try_recv() {
                        req = newer;
                    }
                    if res_tx.send(geometry::evaluate(&req)).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
            })
            .expect("spawn eval thread");
        Self {
            disk_mtime: modified(&path),
            path,
            text,
            unsaved: !on_disk,
            disk_changed: false,
            last_watch: Instant::now(),
            strict: true,
            smooth: true,
            show_edges: true,
            show_grid: true,
            tx,
            rx,
            next_id: 0,
            edited_at: Some(Instant::now() - DEBOUNCE),
            pending: false,
            report: String::new(),
            error: None,
            status: String::new(),
            parts: Vec::new(),
            visible: Vec::new(),
            scene_bounds: None,
            grid: None,
            last_cpu: None,
            viewport: None,
            camera: Camera::default(),
            aspect: 1.0,
            fitted: false,
            screenshot,
            frames_with_model: 0,
        }
    }

    fn file_name(&self) -> String {
        self.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    }

    fn request_eval(&mut self) {
        self.next_id += 1;
        self.pending = true;
        self.edited_at = None;
        let _ = self.tx.send(EvalRequest {
            id: self.next_id,
            src: self.text.clone(),
            strict: self.strict,
            smooth: self.smooth,
        });
    }

    fn save(&mut self) {
        match std::fs::write(&self.path, &self.text) {
            Ok(()) => {
                self.unsaved = false;
                self.disk_changed = false;
                self.disk_mtime = modified(&self.path);
                self.status = format!("saved {}", self.path.display());
            }
            Err(e) => self.status = format!("save failed: {e}"),
        }
    }

    fn reload(&mut self) {
        match std::fs::read_to_string(&self.path) {
            Ok(t) => {
                self.text = t;
                self.unsaved = false;
                self.disk_changed = false;
                self.disk_mtime = modified(&self.path);
                self.edited_at = Some(Instant::now() - DEBOUNCE);
                self.status = "reloaded from disk".into();
            }
            Err(e) => self.status = format!("reload failed: {e}"),
        }
    }

    /// Pick up edits made to the file by another program.
    fn watch_file(&mut self) {
        if self.last_watch.elapsed() < WATCH_INTERVAL {
            return;
        }
        self.last_watch = Instant::now();
        let now = modified(&self.path);
        if now.is_some() && now != self.disk_mtime {
            if self.unsaved {
                self.disk_mtime = now;
                self.disk_changed = true;
            } else {
                self.reload();
            }
        }
    }

    fn export(&mut self, ext: &str) {
        let out = self.path.with_extension(ext);
        let mut scene = Scene::new();
        let result = eval_script(&mut scene, Dialect::Pipe, &self.text)
            .and_then(|_| scene.export(&out, None).map(|_| ()).map_err(|e| e.to_string()));
        self.status = match result {
            Ok(()) => format!("exported {}", out.display()),
            Err(e) => format!("export failed: {e}"),
        };
    }

    fn take_results(&mut self, frame: &eframe::Frame) {
        let mut newest = None;
        while let Ok(out) = self.rx.try_recv() {
            newest = Some(out);
        }
        let Some(out) = newest else { return };
        if out.id == self.next_id {
            self.pending = false;
        }
        self.report = out.report.clone();
        self.error = out.error.clone();
        if out.error.is_none() {
            self.last_cpu = Some(out);
            self.upload(frame);
        }
    }

    /// Turn the last good evaluation into GPU buffers, keeping per-part visibility by name.
    fn upload(&mut self, frame: &eframe::Frame) {
        let (Some(rs), Some(out)) = (frame.wgpu_render_state(), self.last_cpu.as_ref()) else { return };
        let was_visible: std::collections::HashMap<String, bool> =
            self.parts.iter().zip(&self.visible).map(|(p, v)| (p.name.clone(), *v)).collect();
        let same_names = out.parts.len() == self.parts.len()
            && out.parts.iter().zip(&self.parts).all(|(a, b)| a.name == b.name);
        self.visible = out
            .parts
            .iter()
            .map(|p| if same_names { was_visible[&p.name] } else { p.name == out.last })
            .collect();
        self.parts = out.parts.iter().map(|p| GpuPart::new(&rs.device, &p.name, &p.tris, &p.lines)).collect();
        self.scene_bounds = out.bounds;
        self.grid = out.bounds.map(|(min, max)| {
            let lines = geometry::grid(min, max);
            GpuPart::new(&rs.device, "grid", &[], &lines)
        });
    }

    fn fit(&mut self) {
        let Some(out) = self.last_cpu.as_ref() else { return };
        let mut bounds: Option<([f32; 3], [f32; 3])> = None;
        for (p, vis) in out.parts.iter().zip(&self.visible) {
            if *vis {
                bounds = Some(match bounds {
                    None => (p.min, p.max),
                    Some((lo, hi)) => (
                        [lo[0].min(p.min[0]), lo[1].min(p.min[1]), lo[2].min(p.min[2])],
                        [hi[0].max(p.max[0]), hi[1].max(p.max[1]), hi[2].max(p.max[2])],
                    ),
                });
            }
        }
        if let Some((min, max)) = bounds.or(self.scene_bounds) {
            self.camera.fit(min, max, self.aspect);
            self.fitted = true;
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let title = format!("{}{}", self.file_name(), if self.unsaved { " •" } else { "" });
            ui.label(RichText::new(title).strong());
            if ui.button("Save").on_hover_text("Ctrl+S").clicked() {
                self.save();
            }
            ui.menu_button("Export", |ui| {
                for (label, ext) in [("GLB mesh", "glb"), ("STL mesh", "stl"), ("3MF mesh", "3mf"), ("STEP (analytic B-Rep)", "step")] {
                    if ui.button(label).clicked() {
                        self.export(ext);
                        ui.close();
                    }
                }
            });
            ui.separator();
            let mut redo = ui
                .checkbox(&mut self.strict, "strict")
                .on_hover_text("Reject non-manifold results, like `sculta eval --strict`")
                .changed();
            redo |= ui.checkbox(&mut self.smooth, "smooth").on_hover_text("Smooth shading across soft edges").changed();
            if redo {
                self.edited_at = Some(Instant::now() - DEBOUNCE);
            }
        });
        if self.disk_changed {
            ui.horizontal(|ui| {
                ui.colored_label(Color32::from_rgb(240, 180, 60), "File changed on disk.");
                if ui.button("Reload").clicked() {
                    self.reload();
                }
                if ui.button("Keep mine").clicked() {
                    self.disk_changed = false;
                }
            });
        }
    }

    fn editor(&mut self, ui: &mut egui::Ui) {
        let err_line = self.error.as_deref().and_then(highlight::error_line);
        let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, _wrap_width: f32| {
            let mut job = highlight::layout(buf.as_str(), err_line, ui.visuals().dark_mode);
            job.wrap.max_width = f32::INFINITY; // code scrolls sideways, it does not wrap
            ui.painter().layout_job(job)
        };
        egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| {
            let resp = ui.add(
                egui::TextEdit::multiline(&mut self.text)
                    .code_editor()
                    .desired_width(f32::INFINITY)
                    .min_size(ui.available_size())
                    .lock_focus(true)
                    .layouter(&mut layouter),
            );
            if resp.changed() {
                self.unsaved = true;
                self.edited_at = Some(Instant::now());
            }
        });
    }

    fn diagnostics(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            if let Some(err) = &self.error {
                ui.colored_label(Color32::from_rgb(255, 110, 100), RichText::new(format!("ERR: {err}")).monospace());
                if !self.parts.is_empty() {
                    ui.weak("Showing the last good model.");
                }
            }
            if !self.report.is_empty() {
                ui.label(RichText::new(&self.report).monospace().size(11.5));
            }
            if !self.status.is_empty() {
                ui.weak(&self.status);
            }
        });
    }

    fn viewport_panel(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let Some(rs) = frame.wgpu_render_state() else {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "wgpu renderer unavailable",
                egui::FontId::proportional(16.0),
                Color32::GRAY,
            );
            return;
        };

        self.aspect = rect.width() / rect.height().max(1.0);
        if !self.fitted {
            self.fit();
        }

        let (shift, scroll, pinch) = ui.input(|i| (i.modifiers.shift, i.smooth_scroll_delta.y, i.zoom_delta()));
        let d = resp.drag_delta();
        if resp.dragged_by(egui::PointerButton::Primary) && !shift {
            self.camera.orbit(d.x, d.y);
        } else if resp.dragged_by(egui::PointerButton::Secondary)
            || resp.dragged_by(egui::PointerButton::Middle)
            || (resp.dragged_by(egui::PointerButton::Primary) && shift)
        {
            self.camera.pan(d.x, d.y, rect.height());
        }
        if resp.contains_pointer() {
            if scroll != 0.0 {
                self.camera.zoom((scroll * 0.004).exp());
            }
            if pinch != 1.0 {
                self.camera.zoom(pinch);
            }
            if ui.input(|i| i.key_pressed(egui::Key::F)) && !ui.ctx().egui_wants_keyboard_input() {
                self.fit();
            }
        }
        if resp.double_clicked() {
            self.fit();
        }

        let ppp = ui.ctx().pixels_per_point();
        let size = [(rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32];
        let viewport = self.viewport.get_or_insert_with(|| Viewport::new(&rs.device));
        let show_edges = self.show_edges;
        let draws = self
            .parts
            .iter()
            .zip(&self.visible)
            .filter(|(_, vis)| **vis)
            .map(|(p, _)| p)
            .chain(self.grid.iter().filter(|_| self.show_grid));
        let texture = viewport.render(rs, size, &self.camera, draws, show_edges);
        ui.painter().image(
            texture,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        // overlay: part visibility and view controls
        let mut refit = false;
        egui::Area::new(egui::Id::unique("viewport-overlay"))
            .fixed_pos(rect.min + egui::vec2(8.0, 8.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.small_button("Fit").on_hover_text("F or double-click").clicked() {
                            refit = true;
                        }
                        for (label, yaw, pitch) in [
                            ("Iso", -0.9, 0.5),
                            ("Front", -std::f32::consts::FRAC_PI_2, 0.0),
                            ("Right", 0.0, 0.0),
                            ("Top", -std::f32::consts::FRAC_PI_2, 1.55),
                        ] {
                            if ui.small_button(label).clicked() {
                                self.camera.yaw = yaw;
                                self.camera.pitch = pitch;
                                refit = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.show_edges, "edges");
                        ui.checkbox(&mut self.show_grid, "grid");
                    });
                    if self.parts.len() > 1 {
                        ui.separator();
                        for (p, vis) in self.parts.iter().zip(self.visible.iter_mut()) {
                            ui.checkbox(vis, &p.name);
                        }
                    }
                });
            });
        if refit {
            self.fit();
        }
        if self.pending {
            ui.painter().text(
                rect.right_top() + egui::vec2(-10.0, 8.0),
                egui::Align2::RIGHT_TOP,
                "evaluating…",
                egui::FontId::proportional(12.0),
                Color32::from_gray(170),
            );
        }
    }
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S)) {
            self.save();
        }
        self.watch_file();
        self.take_results(frame);
        if self.edited_at.is_some_and(|t| t.elapsed() >= DEBOUNCE) {
            self.request_eval();
        }

        egui::Panel::left("editor").resizable(true).default_size(520.0).min_size(260.0).show(ui, |ui| {
            self.toolbar(ui);
            ui.separator();
            egui::Panel::bottom("diagnostics").resizable(true).default_size(150.0).min_size(60.0).show(
                ui,
                |ui| self.diagnostics(ui),
            );
            egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| self.editor(ui));
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| self.viewport_panel(ui, frame));

        if self.screenshot.is_some() && !self.pending && (self.last_cpu.is_some() || self.error.is_some()) {
            self.frames_with_model += 1;
            ui.ctx().request_repaint();
            // a few frames let the layout and the viewport texture settle
            if self.frames_with_model == 6 {
                let out = self.screenshot.take().expect("checked above");
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(
                    move |img: std::sync::Arc<egui::ColorImage>| {
                        let rgb: Vec<u8> = img.pixels().iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
                        let png = sculta_core::render::encode_png_rgb(img.width() as u32, img.height() as u32, &rgb);
                        let code = match std::fs::write(&out, png) {
                            Ok(()) => 0,
                            Err(e) => {
                                eprintln!("ERR: screenshot failed: {e}");
                                1
                            }
                        };
                        std::process::exit(code);
                    },
                )));
            }
        }

        // keep ticking for the debounce timer and the file watcher
        let wait = if self.edited_at.is_some() { DEBOUNCE } else { WATCH_INTERVAL };
        ui.ctx().request_repaint_after(wait);
    }
}

fn main() -> eframe::Result {
    let mut arg = None;
    let mut screenshot = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--screenshot" {
            screenshot = args.next().map(PathBuf::from);
        } else {
            arg = Some(a);
        }
    }
    if matches!(arg.as_deref(), Some("-h" | "--help")) {
        println!(
            "sculta-studio — live Sculta-Pipe editor with a 3D viewport\n\n\
             USAGE:\n  sculta-studio [script.sculta] [--screenshot window.png]\n\n\
             Edits re-evaluate as you type; changes to the file on disk are picked up too.\n\
             Viewport: drag = orbit, right/middle drag or Shift+drag = pan, scroll = zoom, F = fit.\n\
             Ctrl+S saves. Without an argument a sample opens as ./untitled.sculta.\n\
             --screenshot saves the window as a PNG once the model is drawn, then exits."
        );
        return Ok(());
    }
    let path = PathBuf::from(arg.unwrap_or_else(|| "untitled.sculta".into()));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(format!("Sculta Studio — {}", path.display()))
            .with_inner_size([1400.0, 860.0])
            .with_app_id("sculta-studio"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("sculta-studio", options, Box::new(move |cc| Ok(Box::new(Studio::new(cc, path, screenshot)))))
}
