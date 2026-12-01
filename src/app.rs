//! The viewer application: application state and the egui control panel.
//!
//! This module has no rendering code. [`crate::scene`] draws whatever [`App`] has prepared.

use std::collections::VecDeque;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use three_d::egui::{self, Color32, Stroke};

use crate::layout::{Layout, Role};
use crate::sim::{Neighborhood, Rule, World, MAX_DIMS, MAX_SIZE, MIN_DIMS};
use crate::view::{CutMode, Instance, SliceImage, ViewBuilder, ViewSpec, MAX_INSTANCES, SPECIES_COLORS};

/// Width of the control panel in points.
pub const PANEL_WIDTH: f32 = 316.0;
const HISTORY_LEN: usize = 240;
const SPECIES_NAMES: [&str; 3] = ["Rock", "Paper", "Scissors"];

/// Which update rule is selected.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RuleKind {
    RandomNeighbor,
    Threshold,
}

/// What the automatic sweep moves through.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sweep {
    Off,
    /// The cut position inside the cube.
    Cut,
    /// The coordinate of one slice dimension, so the cube moves through the hypergrid.
    Dim(usize),
}

/// Everything the user can see and change.
pub struct App {
    layout: Layout,
    size_edit: [usize; MAX_DIMS],
    world: World,
    builder: ViewBuilder,

    rule_kind: RuleKind,
    win_chance: f32,
    threshold: u32,
    neighborhood: Neighborhood,
    wrap: bool,
    speed: f32,
    playing: bool,
    step_clock_ms: f64,

    show: [bool; 3],
    cut_axis: usize,
    cut_mode: CutMode,
    cut_pos: usize,
    show_inset: bool,
    sweep: Sweep,
    sweep_clock: f64,

    /// Reseed automatically when a species goes extinct.
    pub auto_reseed: bool,
    /// Rotate the camera slowly when it is not being dragged.
    pub auto_rotate: bool,

    history: VecDeque<[u32; 3]>,
    dirty: bool,
    cube_size: [usize; 3],
    slice: Option<SliceImage>,
    slice_caption: String,
    texture: Option<egui::TextureHandle>,
}

fn seed() -> u32 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u32).unwrap_or(1) | 1
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

impl App {
    /// Creates the app with the default 4D world.
    pub fn new() -> Self {
        let layout = Layout::default();
        let neighborhood = Neighborhood::All;
        let world = World::new(layout.sizes(), neighborhood, seed()).expect("the default layout is valid");
        let mut size_edit = [1; MAX_DIMS];
        size_edit[..layout.dims()].copy_from_slice(layout.sizes());
        let mut app = App {
            layout,
            size_edit,
            threshold: (world.neighbor_count() / 2).max(1) as u32,
            world,
            builder: ViewBuilder::new(),
            rule_kind: RuleKind::RandomNeighbor,
            win_chance: 50.0,
            neighborhood,
            wrap: true,
            speed: 10.0,
            playing: true,
            step_clock_ms: 0.0,
            show: [true; 3],
            cut_axis: 1,
            cut_mode: CutMode::CutAbove,
            cut_pos: usize::MAX,
            show_inset: true,
            sweep: Sweep::Off,
            sweep_clock: 0.0,
            auto_reseed: true,
            auto_rotate: true,
            history: VecDeque::new(),
            dirty: true,
            cube_size: [1; 3],
            slice: None,
            slice_caption: String::new(),
            texture: None,
        };
        app.record_counts();
        app
    }

    /// True when the cube needs to be rebuilt, and clears the flag.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    /// Size of the cube currently shown.
    pub fn cube_size(&self) -> [usize; 3] {
        self.cube_size
    }

    /// Which layer of the cube is cut, as `(axis, mode, position counted from 1)`.
    pub fn cut(&self) -> (usize, CutMode, usize) {
        (self.cut_axis, self.cut_mode, self.cut_pos)
    }

    /// Builds the cubes to draw for the current settings and refreshes the 2D cross-section.
    pub fn build_view(&mut self) -> &[Instance] {
        let spec = self.view_spec();
        self.cube_size = self.layout.view_axes().map(|d| self.world.sizes()[d]);
        self.cut_pos = self.cut_pos.clamp(1, self.cube_size[self.cut_axis]);
        let spec = ViewSpec { cut_pos: self.cut_pos, ..spec };

        self.builder.build(&self.world, &spec);
        self.slice = self.show_inset.then(|| self.builder.slice_image(self.cut_axis, self.cut_pos - 1, self.show));
        let axes = self.layout.view_axes();
        let fixed: Vec<String> = self
            .layout
            .slice_dims()
            .iter()
            .map(|&d| format!("dim {} = {}/{}", d + 1, self.layout.fixed_at(d) + 1, self.layout.sizes()[d]))
            .collect();
        self.slice_caption = format!(
            "Cube X, Y, Z = dim {}, {}, {}{}\nSlice cube {} = {}/{}",
            axes[0] + 1,
            axes[1] + 1,
            axes[2] + 1,
            if fixed.is_empty() { String::new() } else { format!("\n{}", fixed.join(", ")) },
            ["X", "Y", "Z"][self.cut_axis],
            self.cut_pos,
            self.cube_size[self.cut_axis]
        );
        if self.builder.truncated() {
            self.slice_caption.push_str(&format!("\nOnly the first {} cubes are drawn", group_digits(MAX_INSTANCES)));
        }
        self.builder.instances()
    }

    fn view_spec(&self) -> ViewSpec {
        ViewSpec {
            axes: self.layout.view_axes(),
            fixed: self.layout.fixed(),
            cut_axis: self.cut_axis,
            cut_mode: self.cut_mode,
            cut_pos: self.cut_pos,
            show: self.show,
        }
    }

    fn rule(&self) -> Rule {
        match self.rule_kind {
            RuleKind::RandomNeighbor => Rule::RandomNeighbor { win_chance: self.win_chance / 100.0 },
            RuleKind::Threshold => Rule::Threshold { min_neighbors: self.threshold },
        }
    }

    fn record_counts(&mut self) {
        self.history.push_back(self.world.counts());
        while self.history.len() > HISTORY_LEN {
            self.history.pop_front();
        }
    }

    fn step_once(&mut self) {
        let extinct = self.world.step(self.rule());
        if extinct && self.auto_reseed {
            self.world.randomize();
            self.history.clear();
        }
        self.record_counts();
        self.dirty = true;
    }

    fn randomize(&mut self) {
        self.world.reseed(seed());
        self.world.randomize();
        self.history.clear();
        self.record_counts();
        self.dirty = true;
    }

    /// Builds a fresh world after the layout or neighborhood changed.
    fn rebuild_world(&mut self) {
        self.world = World::new(self.layout.sizes(), self.neighborhood, seed()).expect("layouts are always valid");
        self.world.set_wrap(self.wrap);
        self.size_edit = [1; MAX_DIMS];
        self.size_edit[..self.layout.dims()].copy_from_slice(self.layout.sizes());
        self.threshold = self.threshold.clamp(1, self.world.neighbor_count() as u32);
        self.history.clear();
        self.record_counts();
        self.cut_pos = usize::MAX;
        self.sweep = Sweep::Off;
        self.dirty = true;
    }

    /// Advances the simulation and the sweep by `elapsed_ms` of wall time.
    pub fn tick(&mut self, elapsed_ms: f64) {
        if self.playing {
            let interval = 1000.0 / self.speed as f64;
            self.step_clock_ms += elapsed_ms;
            // Run the steps that are due, but never keep the window busy for more than a frame or
            // two: a step on a huge world can take a long time, and the interface must stay usable.
            let started = Instant::now();
            while self.step_clock_ms >= interval {
                self.step_once();
                self.step_clock_ms -= interval;
                if started.elapsed().as_millis() >= 16 {
                    break;
                }
            }
            if self.step_clock_ms > interval * 2.0 {
                self.step_clock_ms = 0.0; // fell behind: drop the backlog instead of spiralling
            }
        }
        if self.sweep != Sweep::Off {
            self.sweep_clock += elapsed_ms / 1000.0 * 4.0;
            let layer = self.sweep_clock as usize;
            match self.sweep {
                Sweep::Cut => {
                    let pos = 1 + layer % self.cube_size[self.cut_axis];
                    if pos != self.cut_pos {
                        self.cut_pos = pos;
                        self.dirty = true;
                    }
                }
                Sweep::Dim(d) => {
                    let v = layer % self.layout.sizes()[d];
                    if v != self.layout.fixed_at(d) {
                        self.layout.set_fixed(d, v);
                        self.dirty = true;
                    }
                }
                Sweep::Off => {}
            }
        }
    }

    // ---------- User interface ----------

    /// Draws the control panel and the cross-section inset.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("controls").exact_size(PANEL_WIDTH).resizable(false).show_inside(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| self.controls(ui));
        });
        self.inset(ui);
    }

    fn section(ui: &mut egui::Ui, title: &str) {
        ui.add_space(8.0);
        ui.separator();
        ui.label(egui::RichText::new(title.to_uppercase()).small().weak());
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.spacing_mut().slider_width = 120.0;
        ui.heading("Rock Paper Scissors, 3D to 6D");
        ui.label(
            egui::RichText::new(
                "Paper covers rock, scissors cut paper, rock crushes scissors. Each cell is replaced by whichever \
                 neighbor beats it. The cube is a 3D slice of a higher-dimensional world.",
            )
            .small()
            .weak(),
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button(if self.playing { "Pause" } else { "Play" }).clicked() {
                self.playing = !self.playing;
            }
            if ui.button("Step").clicked() {
                self.playing = false;
                self.step_once();
            }
            if ui.button("Randomize").clicked() {
                self.randomize();
            }
        });
        ui.add_space(4.0);
        self.species_ui(ui);
        self.chart_ui(ui);
        self.rule_ui(ui);
        self.dimensions_ui(ui);
        self.cube_position_ui(ui);
        self.cut_ui(ui);
        Self::section(ui, "Other");
        ui.checkbox(&mut self.auto_reseed, "Reseed if a species dies");
        ui.checkbox(&mut self.auto_rotate, "Auto-rotate");
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "Drag to rotate, scroll to zoom. Edges wrap unless turned off. Only exposed cells are drawn.",
            )
            .small()
            .weak(),
        );
    }

    fn species_ui(&mut self, ui: &mut egui::Ui) {
        let counts = self.world.counts();
        for s in 0..3 {
            let c = SPECIES_COLORS[s];
            let color = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut self.show[s], "").changed() {
                    self.dirty = true;
                }
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().rect_filled(rect, 2.0, color);
                ui.label(SPECIES_NAMES[s]);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.strong(counts[s].to_string());
                });
            });
        }
    }

    fn chart_ui(&self, ui: &mut egui::Ui) {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 64.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, Color32::from_rgb(17, 20, 28));
        let total = self.world.cell_count() as f32;
        let n = self.history.len();
        for s in 0..3 {
            let c = SPECIES_COLORS[s];
            let color = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
            let points: Vec<egui::Pos2> = self
                .history
                .iter()
                .enumerate()
                .map(|(t, counts)| {
                    let x =
                        rect.left() + 2.0 + if n > 1 { t as f32 / (n - 1) as f32 } else { 0.0 } * (rect.width() - 4.0);
                    let y = rect.bottom() - 2.0 - counts[s] as f32 / total * (rect.height() - 4.0) * 1.5;
                    egui::pos2(x, y.clamp(rect.top() + 1.0, rect.bottom() - 1.0))
                })
                .collect();
            if points.len() > 1 {
                painter.add(egui::Shape::line(points, Stroke::new(1.5_f32, color)));
            }
        }
    }

    fn rule_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Rule");
        egui::Grid::new("rule").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label("Type");
            egui::ComboBox::from_id_salt("rule_kind")
                .selected_text(if self.rule_kind == RuleKind::RandomNeighbor { "Random neighbor" } else { "Threshold" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.rule_kind, RuleKind::RandomNeighbor, "Random neighbor");
                    ui.selectable_value(&mut self.rule_kind, RuleKind::Threshold, "Threshold");
                });
            ui.end_row();

            match self.rule_kind {
                RuleKind::RandomNeighbor => {
                    ui.label("Win chance");
                    ui.add(egui::Slider::new(&mut self.win_chance, 5.0..=100.0).suffix("%").integer());
                }
                RuleKind::Threshold => {
                    ui.label("Threshold");
                    let max = self.world.neighbor_count() as u32;
                    ui.add(egui::Slider::new(&mut self.threshold, 1..=max).suffix(" neighbors"));
                }
            }
            ui.end_row();

            ui.label("Neighbors");
            let before = self.neighborhood;
            let dims = self.layout.dims();
            egui::ComboBox::from_id_salt("neighborhood")
                .selected_text(neighborhood_label(self.neighborhood, dims))
                .show_ui(ui, |ui| {
                    for n in [Neighborhood::Faces, Neighborhood::FacesAndEdges, Neighborhood::All] {
                        ui.selectable_value(&mut self.neighborhood, n, neighborhood_label(n, dims));
                    }
                });
            if self.neighborhood != before {
                self.world.set_neighborhood(self.neighborhood);
                self.threshold = self.threshold.clamp(1, self.world.neighbor_count() as u32);
            }
            ui.end_row();

            ui.label("Edges");
            if ui.checkbox(&mut self.wrap, "Wrap around").changed() {
                self.world.set_wrap(self.wrap);
            }
            ui.end_row();

            ui.label("Speed");
            ui.add(egui::Slider::new(&mut self.speed, 1.0..=60.0).suffix(" /s").integer());
            ui.end_row();
        });
    }

    fn dimensions_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Dimensions and thickness");
        ui.horizontal(|ui| {
            ui.label("Dimensions");
            let mut dims = self.layout.dims();
            egui::ComboBox::from_id_salt("dims").selected_text(dims.to_string()).show_ui(ui, |ui| {
                for d in MIN_DIMS..=MAX_DIMS {
                    ui.selectable_value(&mut dims, d, d.to_string());
                }
            });
            if dims != self.layout.dims() {
                self.layout.set_dims(dims);
                self.rebuild_world();
            }
        });
        let mut rebuild = false;
        let mut new_role: Option<(usize, Role)> = None;
        egui::Grid::new("dim_rows").num_columns(3).spacing([8.0, 6.0]).show(ui, |ui| {
            for d in 0..self.layout.dims() {
                ui.label(format!("Dim {}", d + 1));
                let r = ui.add(egui::Slider::new(&mut self.size_edit[d], 1..=MAX_SIZE));
                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                    let applied = self.layout.set_size(d, self.size_edit[d]);
                    self.size_edit[d] = applied;
                    rebuild = true;
                }
                let mut role = self.layout.role(d);
                egui::ComboBox::from_id_salt(("role", d)).width(60.0).selected_text(role.label()).show_ui(ui, |ui| {
                    for r in Role::ALL {
                        ui.selectable_value(&mut role, r, r.label());
                    }
                });
                if role != self.layout.role(d) {
                    new_role = Some((d, role));
                }
                ui.end_row();
            }
        });
        if let Some((d, role)) = new_role {
            if self.layout.set_role(d, role) {
                self.cut_pos = usize::MAX;
                self.dirty = true;
            }
        }
        if rebuild {
            self.rebuild_world();
        }
        let sizes: Vec<String> = self.layout.sizes().iter().map(|s| s.to_string()).collect();
        ui.label(
            egui::RichText::new(format!(
                "{} cells ({}). Sizes apply on release and re-randomize the world.",
                group_digits(self.layout.cell_count()),
                sizes.join(" x ")
            ))
            .small()
            .weak(),
        );
    }

    fn cube_position_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Which cube to view");
        let slice_dims = self.layout.slice_dims();
        if slice_dims.is_empty() {
            ui.label(
                egui::RichText::new(
                    "Every dimension is in the cube. Use 4 or more dimensions to get slice dimensions.",
                )
                .small()
                .weak(),
            );
        }
        egui::Grid::new("positions").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            for &d in &slice_dims {
                ui.label(format!("Dim {}", d + 1));
                let mut v = self.layout.fixed_at(d) + 1;
                if ui.add(egui::Slider::new(&mut v, 1..=self.layout.sizes()[d])).changed() {
                    self.layout.set_fixed(d, v - 1);
                    self.dirty = true;
                }
                ui.end_row();
            }
            ui.label("Sweep");
            let label = |s: Sweep| match s {
                Sweep::Off => "Off".to_string(),
                Sweep::Cut => "Cut position".to_string(),
                Sweep::Dim(d) => format!("Dim {} position", d + 1),
            };
            let mut options = vec![Sweep::Off, Sweep::Cut];
            options.extend(slice_dims.iter().map(|&d| Sweep::Dim(d)));
            egui::ComboBox::from_id_salt("sweep").selected_text(label(self.sweep)).show_ui(ui, |ui| {
                for o in options {
                    ui.selectable_value(&mut self.sweep, o, label(o));
                }
            });
            ui.end_row();
        });
    }

    fn cut_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Slicing the cube");
        egui::Grid::new("cut").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label("Axis");
            let before = self.cut_axis;
            egui::ComboBox::from_id_salt("cut_axis")
                .selected_text(["Cube X", "Cube Y", "Cube Z"][self.cut_axis])
                .show_ui(ui, |ui| {
                    for (i, name) in ["Cube X", "Cube Y", "Cube Z"].into_iter().enumerate() {
                        ui.selectable_value(&mut self.cut_axis, i, name);
                    }
                });
            if self.cut_axis != before {
                self.cut_pos = usize::MAX;
                self.dirty = true;
            }
            ui.end_row();

            ui.label("3D view");
            let before = self.cut_mode;
            egui::ComboBox::from_id_salt("cut_mode")
                .selected_text(match self.cut_mode {
                    CutMode::CutAbove => "Cut away above slice",
                    CutMode::SingleLayer => "Single layer only",
                    CutMode::WholeCube => "Whole cube",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.cut_mode, CutMode::CutAbove, "Cut away above slice");
                    ui.selectable_value(&mut self.cut_mode, CutMode::SingleLayer, "Single layer only");
                    ui.selectable_value(&mut self.cut_mode, CutMode::WholeCube, "Whole cube");
                });
            if self.cut_mode != before {
                self.dirty = true;
            }
            ui.end_row();

            ui.label("Position");
            let max = self.cube_size[self.cut_axis].max(1);
            let mut pos = self.cut_pos.clamp(1, max);
            if ui.add(egui::Slider::new(&mut pos, 1..=max)).changed() {
                self.cut_pos = pos;
                self.dirty = true;
            }
            ui.end_row();
        });
        if ui.checkbox(&mut self.show_inset, "Show 2D cross-section").changed() {
            self.dirty = true;
        }
    }

    fn inset(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if let Some(img) = self.slice.take() {
            let image = egui::ColorImage::from_rgba_unmultiplied([img.width, img.height], &img.rgba);
            match &mut self.texture {
                Some(t) => t.set(image, egui::TextureOptions::NEAREST),
                None => self.texture = Some(ctx.load_texture("cross-section", image, egui::TextureOptions::NEAREST)),
            }
        }
        if !self.show_inset {
            return;
        }
        let Some(tex) = &self.texture else { return };
        let [tw, th] = tex.size();
        let scale = 200.0 / tw.max(th).max(1) as f32;
        let size = egui::vec2(tw as f32 * scale, th as f32 * scale);
        let caption = self.slice_caption.clone();
        egui::Area::new(egui::Id::new("cross_section"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
            .show(&ctx, |ui| {
                egui::Frame::window(ui.style()).show(ui, |ui| {
                    ui.label(egui::RichText::new(caption).small().weak());
                    ui.add(egui::Image::new((tex.id(), size)));
                });
            });
    }
}

fn neighborhood_label(n: Neighborhood, dims: usize) -> String {
    let name = match n {
        Neighborhood::Faces => "Faces",
        Neighborhood::FacesAndEdges => "Faces + edges",
        Neighborhood::All => "All adjacent",
    };
    format!("{name} ({})", n.count(dims))
}

fn group_digits(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_are_grouped() {
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(999), "999");
        assert_eq!(group_digits(32768), "32,768");
        assert_eq!(group_digits(1_234_567), "1,234,567");
    }

    #[test]
    fn app_builds_a_view_and_steps() {
        let mut app = App::new();
        assert!(app.take_dirty());
        let n = app.build_view().len();
        assert_eq!(n, 16 * 16 * 16 - 14 * 14 * 14);
        assert_eq!(app.cube_size(), [16, 16, 16]);
        app.step_once();
        assert!(app.take_dirty());
        assert_eq!(app.world.generation(), 1);
    }

    #[test]
    fn roles_and_cut_stay_consistent() {
        let mut app = App::new();
        app.build_view();
        app.layout.set_role(3, Role::X);
        app.cut_pos = usize::MAX;
        app.build_view();
        assert_eq!(app.cube_size(), [8, 16, 16]);
        assert!(app.slice_caption.contains("dim 4, 2, 3"));
    }

    #[test]
    fn tick_runs_steps_at_the_chosen_speed() {
        let mut app = App::new();
        app.speed = 10.0;
        app.tick(250.0);
        assert_eq!(app.world.generation(), 2);
        app.playing = false;
        app.tick(1000.0);
        assert_eq!(app.world.generation(), 2);
    }
}
