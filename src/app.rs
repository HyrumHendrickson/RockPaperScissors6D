//! The viewer application: application state and the egui control panel.
//!
//! This module has no rendering code. [`crate::scene`] draws whatever [`App`] has prepared.

use std::collections::VecDeque;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use three_d::egui::{self, Color32, Stroke};

use crate::clusters::UNMEASURED;
use crate::frames::{History, Sample};
use crate::layout::{Layout, Role};
use crate::replay::{Op, Params, ReplayLog};
use crate::sim::{
    eats, max_padded_cells, max_reach, padded_cells, Counts, Neighborhood, Rule, World, MAX_DIMS, MAX_SIZE,
    MAX_SPECIES, MIN_DIMS, SPECIES_OPTIONS,
};
use crate::view::{
    species_color, species_name, species_order, CutMode, Instance, SliceImage, ViewBuilder, ViewSpec, MAX_INSTANCES,
};

mod session;

pub use session::FileRequest;
use session::{FillScope, Loading, Playback, DEFAULT_HISTORY_MB, DEFAULT_RECORD_MB};

/// Width of the control panel in points.
pub const PANEL_WIDTH: f32 = 316.0;
const HISTORY_LEN: usize = 240;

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
    /// Number of species (colors) the world has.
    species: usize,
    /// The seed the world was created or last randomized with.
    seed: u32,
    /// What the seed box shows.
    seed_text: String,
    /// True once the seed box was changed by hand, so Randomize uses what it says.
    seed_edited: bool,

    rule_kind: RuleKind,
    win_chance: f32,
    threshold: u32,
    neighborhood: Neighborhood,
    wrap: bool,
    speed: f32,
    playing: bool,
    step_clock_ms: f64,

    show: [bool; MAX_SPECIES],
    cut_axis: usize,
    cut_mode: CutMode,
    cut_pos: usize,
    show_inset: bool,
    sweep: Sweep,
    sweep_clock: f64,

    /// Reseed automatically when a species goes extinct.
    pub auto_reseed: bool,
    /// Side of the random squares Randomize fills the world with (1 = single cells).
    pub block: usize,
    /// Whether several predators of a cell count together (more than three colors only).
    pub team: bool,
    /// How many colors each color eats (the next ones around the cycle).
    pub reach: usize,
    /// Rotate the camera slowly when it is not being dragged.
    pub auto_rotate: bool,

    show_counts_graph: bool,
    show_regions_graph: bool,
    /// Largest regions are measured once every this many steps.
    regions_every: u32,
    regions_wait: u32,
    last_regions: Counts,
    /// What the live graphs draw, newest last.
    samples: VecDeque<Sample>,

    recorder: Option<ReplayLog>,
    /// The latest finished recording, waiting to be saved.
    finished: Option<ReplayLog>,
    record_every: u32,
    record_wait: u32,
    record_limit_mb: u32,
    playback: Option<Playback>,
    /// A saved run that is being rebuilt, a little each frame.
    loading: Option<Loading>,
    history_on: bool,
    history: History,
    history_limit_mb: u32,
    brush: usize,
    fill_scope: FillScope,
    request: Option<FileRequest>,
    status: String,
    /// Scratch space for packed frames.
    packed: Vec<u8>,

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
        let first_seed = seed();
        let world = World::new(layout.sizes(), neighborhood, first_seed).expect("the default layout is valid");
        let mut size_edit = [1; MAX_DIMS];
        size_edit[..layout.dims()].copy_from_slice(layout.sizes());
        let mut app = App {
            layout,
            size_edit,
            threshold: (world.neighbor_count() / 2).max(1) as u32,
            world,
            builder: ViewBuilder::new(),
            species: 3,
            seed: first_seed,
            seed_text: first_seed.to_string(),
            seed_edited: false,
            rule_kind: RuleKind::RandomNeighbor,
            win_chance: 50.0,
            neighborhood,
            wrap: true,
            speed: 10.0,
            playing: true,
            step_clock_ms: 0.0,
            show: [true; MAX_SPECIES],
            cut_axis: 1,
            cut_mode: CutMode::CutAbove,
            cut_pos: usize::MAX,
            show_inset: true,
            sweep: Sweep::Off,
            sweep_clock: 0.0,
            auto_reseed: true,
            block: 1,
            team: true,
            reach: 1,
            auto_rotate: true,
            show_counts_graph: true,
            show_regions_graph: false,
            regions_every: 1,
            regions_wait: 0,
            last_regions: [UNMEASURED; MAX_SPECIES],
            samples: VecDeque::new(),
            recorder: None,
            finished: None,
            record_every: 1,
            record_wait: 0,
            record_limit_mb: DEFAULT_RECORD_MB,
            playback: None,
            loading: None,
            history_on: false,
            history: History::new(DEFAULT_HISTORY_MB as usize * (1 << 20)),
            history_limit_mb: DEFAULT_HISTORY_MB,
            brush: 1,
            fill_scope: FillScope::World,
            request: None,
            status: String::new(),
            packed: Vec::new(),
            dirty: true,
            cube_size: [1; 3],
            slice: None,
            slice_caption: String::new(),
            texture: None,
        };
        app.refresh_sample();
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

    fn step_once(&mut self) {
        if self.viewing() {
            self.playback_step(1);
            return;
        }
        self.world.set_block(self.block);
        self.world.set_team(self.team);
        self.world.set_reach(self.reach);
        let generation = self.world.generation();
        let before = self.history_on.then(|| {
            let mut b = Vec::new();
            self.world.pack(&mut b);
            b
        });
        let params = self.params();
        if let Some(log) = &mut self.recorder {
            log.sync_params(params);
        }
        let extinct = self.world.step(self.rule());
        if extinct && self.auto_reseed {
            self.world.randomize();
            self.samples.clear();
        }
        if let Some(log) = &mut self.recorder {
            log.push_step();
        }
        if let Some(b) = before {
            self.remember(generation, &b);
        }
        if self.wants_samples() {
            let s = self.make_sample(false);
            self.keep_sample(s);
            self.record_frame(s, false);
        }
        self.dirty = true;
    }

    /// Everything about a step that the settings decide.
    fn params(&self) -> Params {
        Params {
            wrap: self.world.wrap(),
            neighborhood: self.neighborhood,
            rule: self.rule(),
            auto_reseed: self.auto_reseed,
            block: self.block,
            team: self.team,
            reach: self.reach,
        }
    }

    /// Shows `seed` in the seed box as the seed of the world.
    fn set_seed(&mut self, seed: u32) {
        self.seed = seed;
        self.seed_text = seed.to_string();
        self.seed_edited = false;
    }

    /// Randomizes the world. It uses the seed from the seed box if the box was edited (a blank box
    /// asks for a random one), otherwise a new random seed. The seed used ends up in the box.
    fn randomize(&mut self) {
        if self.viewing() {
            return;
        }
        let seed = if self.seed_edited && !self.seed_text.trim().is_empty() {
            match self.seed_text.trim().parse::<u32>() {
                Ok(s) => s,
                Err(_) => {
                    self.status = format!("A seed is a whole number from 0 to {}.", u32::MAX);
                    return;
                }
            }
        } else {
            seed()
        };
        self.set_seed(seed);
        self.samples.clear();
        self.world.set_block(self.block);
        self.edit(Op::Randomize(seed));
    }

    /// Builds a fresh world after the layout or neighborhood changed.
    fn rebuild_world(&mut self) {
        self.stop_recording();
        self.fit_layout_to_species();
        let new_seed = seed();
        self.set_seed(new_seed);
        self.world = World::with_blocks(self.layout.sizes(), self.neighborhood, new_seed, self.species, self.block)
            .expect("layouts are always valid");
        self.world.set_block(self.block);
        self.world.set_team(self.team);
        self.world.set_reach(self.reach);
        self.world.set_wrap(self.wrap);
        self.size_edit = [1; MAX_DIMS];
        self.size_edit[..self.layout.dims()].copy_from_slice(self.layout.sizes());
        self.threshold = self.threshold.clamp(1, self.world.neighbor_count() as u32);
        self.history.clear();
        self.samples.clear();
        self.refresh_sample();
        self.cut_pos = usize::MAX;
        self.sweep = Sweep::Off;
        self.dirty = true;
    }

    /// Switches to a different number of colors. The rules change completely, so the world starts
    /// over, with a layout shrunk to what that many colors can hold.
    pub fn set_species(&mut self, species: usize) {
        if !SPECIES_OPTIONS.contains(&species) || species == self.species {
            return;
        }
        self.species = species;
        self.reach = max_reach(species);
        self.rebuild_world();
    }

    /// More species leave room for fewer cells. Makes the largest axes shorter until the layout fits.
    fn fit_layout_to_species(&mut self) {
        let cap = max_padded_cells(self.species);
        while padded_cells(self.layout.sizes()) > cap {
            let (d, &size) =
                self.layout.sizes().iter().enumerate().max_by_key(|&(_, &s)| s).expect("a layout has axes");
            self.layout.set_size(d, (size * 9 / 10).min(size - 1).max(1));
        }
        self.size_edit = [1; MAX_DIMS];
        self.size_edit[..self.layout.dims()].copy_from_slice(self.layout.sizes());
    }

    /// Advances the simulation and the sweep by `elapsed_ms` of wall time.
    pub fn tick(&mut self, elapsed_ms: f64) {
        self.advance_loading();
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
            if (self.viewing() || self.history_on)
                && ui.add_enabled(self.can_go_back(), egui::Button::new("Back")).clicked()
            {
                self.playing = false;
                self.go_back();
            }
            if ui.button("Step").clicked() {
                self.playing = false;
                self.step_once();
            }
            if ui.add_enabled(!self.viewing(), egui::Button::new("Randomize")).clicked() {
                self.randomize();
            }
        });
        self.seed_ui(ui);
        ui.add_space(4.0);
        self.species_ui(ui);
        self.graphs_ui(ui);
        self.recording_ui(ui);
        self.edit_ui(ui);
        self.rule_ui(ui);
        let free = self.playback.is_none();
        ui.add_enabled_ui(free, |ui| self.dimensions_ui(ui));
        self.cube_position_ui(ui);
        self.cut_ui(ui);
        Self::section(ui, "Other");
        ui.checkbox(&mut self.auto_reseed, "Reseed if a species dies");
        ui.checkbox(&mut self.auto_rotate, "Auto-rotate");
        self.history_ui(ui);
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(
                "Drag to rotate, scroll to zoom. Edges wrap unless turned off. Only exposed cells are drawn.",
            )
            .small()
            .weak(),
        );
    }

    /// The seed box. Type a whole number and press Randomize (or Enter) to get that world again.
    fn seed_ui(&mut self, ui: &mut egui::Ui) {
        let viewing = self.viewing();
        let invalid =
            self.seed_edited && !self.seed_text.trim().is_empty() && self.seed_text.trim().parse::<u32>().is_err();
        ui.horizontal(|ui| {
            ui.label("Seed");
            let mut edit = egui::TextEdit::singleline(&mut self.seed_text).desired_width(120.0).hint_text("random");
            if invalid {
                edit = edit.text_color(Color32::from_rgb(255, 110, 110));
            }
            let response = ui.add_enabled(!viewing, edit);
            if response.changed() {
                self.seed_edited = true;
            }
            if response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                self.randomize();
            }
        });
        let hint = if invalid {
            "A seed is a whole number from 0 to 4294967295."
        } else if self.seed_edited {
            "Press Randomize to use this seed. Leave it blank for a random one."
        } else {
            "Randomize shows its seed here. Type one to repeat a world."
        };
        ui.label(egui::RichText::new(hint).small().weak());
        ui.horizontal(|ui| {
            ui.label("Square size");
            let drag = egui::DragValue::new(&mut self.block).range(1..=MAX_SIZE).speed(0.2);
            if ui.add_enabled(!viewing, drag).changed() {
                self.world.set_block(self.block);
            }
        });
        let text = if self.block == 1 {
            "Randomize fills cell by cell. Raise this to fill squares (cubes, hypercubes) of one color.".to_string()
        } else {
            format!(
                "Randomize fills squares of {0} cells per side ({0}^{1} cells each), one random color per square. \
                 Applies to Randomize and to reseeds.",
                self.block,
                self.world.dims()
            )
        };
        ui.label(egui::RichText::new(text).small().weak());
    }

    fn species_ui(&mut self, ui: &mut egui::Ui) {
        let counts = self.world.counts();
        let n = self.species;
        for s in species_order(n) {
            let c = species_color(n, s);
            let color = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut self.show[s], "").changed() {
                    self.dirty = true;
                }
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().rect_filled(rect, 2.0, color);
                ui.label(species_name(n, s));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.strong(counts[s].to_string());
                });
            });
        }
    }

    fn graphs_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Graphs");
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut self.show_counts_graph, "Population").changed();
            changed |= ui.checkbox(&mut self.show_regions_graph, "Largest region").changed();
        });
        if self.show_regions_graph {
            ui.horizontal(|ui| {
                ui.label("Measure every");
                ui.add_enabled(
                    !self.viewing(),
                    egui::Slider::new(&mut self.regions_every, 1..=100).suffix(" steps").logarithmic(true),
                );
            });
        }
        if changed && !self.viewing() {
            if !self.show_counts_graph && !self.show_regions_graph {
                self.samples.clear();
            }
            self.refresh_sample();
        }
        if !self.show_counts_graph && !self.show_regions_graph {
            return;
        }
        let (samples, at) = self.graph_data();
        let total = self.world.cell_count() as f32;
        let n = self.species;
        if self.show_counts_graph {
            ui.label(egui::RichText::new("Cells of each species").small().weak());
            // An even split is 1 / n of the cells for each species; the scale leaves room above that.
            let scale = n as f32 / 2.0;
            draw_chart(ui, &samples, at, false, n, |s, i| Some(s.counts[i]).map(|c| c as f32 / total * scale));
        }
        if self.show_regions_graph {
            ui.label(
                egui::RichText::new("Largest connected region of each species, as a share of all cells").small().weak(),
            );
            // The full height is 0% to 100% of the world, whatever the data does.
            draw_chart(ui, &samples, at, true, n, |s, i| {
                (s.regions[i] != UNMEASURED).then(|| s.regions[i] as f32 / total)
            });
            match samples.iter().rev().find(|s| s.regions[0] != UNMEASURED) {
                Some(s) => {
                    let text: Vec<String> = species_order(n)
                        .into_iter()
                        .map(|i| format!("{} {}", species_name(n, i), group_digits(s.regions[i] as usize)))
                        .collect();
                    ui.label(egui::RichText::new(text.join("   ")).small());
                }
                None if self.viewing() => {
                    ui.label(egui::RichText::new("Not recorded in this file.").small().weak());
                }
                None => {}
            }
        }
    }

    fn history_ui(&mut self, ui: &mut egui::Ui) {
        if ui.checkbox(&mut self.history_on, "Allow stepping back (uses memory)").changed() && !self.history_on {
            self.history.clear();
        }
        if self.history_on {
            ui.horizontal(|ui| {
                ui.label("History limit");
                if ui
                    .add(egui::Slider::new(&mut self.history_limit_mb, 8..=8192).suffix(" MB").logarithmic(true))
                    .changed()
                {
                    self.history.set_limit(self.history_limit_mb as usize * (1 << 20));
                }
            });
            ui.label(
                egui::RichText::new(format!(
                    "{} steps stored, {:.1} MB",
                    self.history.len(),
                    self.history.bytes() as f64 / (1 << 20) as f64
                ))
                .small()
                .weak(),
            );
        }
    }

    fn rule_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Rule");
        let locked = self.viewing();
        let mut chosen = self.species;
        egui::Grid::new("rule").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label("Colors");
            ui.add_enabled_ui(!locked, |ui| {
                egui::ComboBox::from_id_salt("species").selected_text(species_label(chosen)).show_ui(ui, |ui| {
                    for n in SPECIES_OPTIONS {
                        ui.selectable_value(&mut chosen, n, species_label(n));
                    }
                });
            });
            ui.end_row();

            ui.label("Type");
            ui.add_enabled_ui(!locked, |ui| {
                egui::ComboBox::from_id_salt("rule_kind")
                    .selected_text(if self.rule_kind == RuleKind::RandomNeighbor {
                        "Random neighbor"
                    } else {
                        "Threshold"
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.rule_kind, RuleKind::RandomNeighbor, "Random neighbor");
                        ui.selectable_value(&mut self.rule_kind, RuleKind::Threshold, "Threshold");
                    });
            });
            ui.end_row();

            match self.rule_kind {
                RuleKind::RandomNeighbor => {
                    ui.label("Win chance");
                    ui.add_enabled(!locked, egui::Slider::new(&mut self.win_chance, 5.0..=100.0).suffix("%").integer());
                }
                RuleKind::Threshold => {
                    ui.label("Threshold");
                    let max = self.world.neighbor_count() as u32;
                    ui.add_enabled(!locked, egui::Slider::new(&mut self.threshold, 1..=max).suffix(" neighbors"));
                }
            }
            ui.end_row();

            ui.label("Neighbors");
            let before = self.neighborhood;
            let dims = self.layout.dims();
            ui.add_enabled_ui(!locked, |ui| {
                egui::ComboBox::from_id_salt("neighborhood")
                    .selected_text(neighborhood_label(self.neighborhood, dims))
                    .show_ui(ui, |ui| {
                        for n in [Neighborhood::Faces, Neighborhood::FacesAndEdges, Neighborhood::All] {
                            ui.selectable_value(&mut self.neighborhood, n, neighborhood_label(n, dims));
                        }
                    });
            });
            if self.neighborhood != before {
                self.world.set_neighborhood(self.neighborhood);
                self.threshold = self.threshold.clamp(1, self.world.neighbor_count() as u32);
            }
            ui.end_row();

            ui.label("Edges");
            if ui.add_enabled(!locked, egui::Checkbox::new(&mut self.wrap, "Wrap around")).changed() {
                self.world.set_wrap(self.wrap);
            }
            ui.end_row();

            ui.label("Speed");
            ui.add(egui::Slider::new(&mut self.speed, 1.0..=60.0).suffix(" /s").integer());
            ui.end_row();
        });
        if chosen != self.species {
            self.set_species(chosen);
        }
        let n = self.species;
        if n > 3 {
            let k = self.reach;
            let list = |letter: usize| -> String {
                let eaten: Vec<&str> = (0..n)
                    .filter(|&q| eats(n, k, n - 1 - letter, n - 1 - q))
                    .map(|q| species_name(n, n - 1 - q))
                    .collect();
                format!("{} eats {}", species_name(n, n - 1 - letter), eaten.join(" and "))
            };
            let next = if k == 1 { "letter".to_string() } else { format!("{k} letters") };
            let mut text = format!(
                "Each color eats the next {next} around the cycle: {}, {}, ... {}.{} A cell is replaced by \
                 a color that eats it, ",
                list(0),
                list(1),
                list(n - 1),
                if 2 * k + 1 < n {
                    " Colors that neither eat nor are eaten by each other ignore each other."
                } else {
                    ""
                }
            );
            text.push_str(match self.rule_kind {
                RuleKind::RandomNeighbor => "the one its random neighbor has. Changing the colors starts a new world.",
                RuleKind::Threshold => {
                    "the one most of its neighbors have. The threshold counts all neighbors that eat it."
                }
            });
            ui.label(egui::RichText::new(text).small().weak());
            let most = max_reach(n);
            if most > 1 {
                let viewing = self.viewing();
                ui.horizontal(|ui| {
                    ui.label("Each color eats the next");
                    let slider = egui::Slider::new(&mut self.reach, 1..=most).integer();
                    if ui.add_enabled(!viewing, slider).changed() {
                        self.world.set_reach(self.reach);
                    }
                });
            }
            let team = ui.add_enabled(!self.viewing(), egui::Checkbox::new(&mut self.team, "Predators team up"));
            if team.changed() {
                self.world.set_team(self.team);
            }
            ui.label(
                egui::RichText::new(if self.team {
                    "A cell with several kinds of predators around it counts all of them together."
                } else {
                    "Only the strongest predator around a cell (most neighbors, ties to the nearest in the cycle) \
                     counts, alone."
                })
                .small()
                .weak(),
            );
        }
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
        let mut click: Option<(usize, usize, bool)> = None;
        egui::Area::new(egui::Id::new("cross_section"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
            .show(&ctx, |ui| {
                egui::Frame::window(ui.style()).show(ui, |ui| {
                    ui.label(egui::RichText::new(caption).small().weak());
                    let response = ui.add(egui::Image::new((tex.id(), size)).sense(egui::Sense::click()));
                    let forward = response.clicked_by(egui::PointerButton::Primary);
                    if forward || response.clicked_by(egui::PointerButton::Secondary) {
                        if let Some(pos) = response.interact_pointer_pos() {
                            let u = (((pos.x - response.rect.left()) / scale) as usize).min(tw - 1);
                            let v = (((pos.y - response.rect.top()) / scale) as usize).min(th - 1);
                            click = Some((u, v, forward));
                        }
                    }
                });
            });
        if let Some((u, v, forward)) = click {
            self.click_cross_section(u, v, forward);
        }
    }
}

/// Draws one line for each of the `species` species. `value` gives a point's height as a fraction of the chart, or
/// `None` where nothing was measured, which leaves a gap. `at` marks a position from 0 to 1.
/// With `percent_axis`, 0 is the bottom of the chart and 1 the top, and both are labeled 0% and 100%.
fn draw_chart(
    ui: &mut egui::Ui,
    samples: &[Sample],
    at: Option<f32>,
    percent_axis: bool,
    species: usize,
    value: impl Fn(&Sample, usize) -> Option<f32>,
) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 64.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_rgb(17, 20, 28));
    let n = samples.len();
    let x_at = |t: f32| rect.left() + 2.0 + t * (rect.width() - 4.0);
    if percent_axis {
        let grid = Stroke::new(1.0_f32, Color32::from_rgb(40, 46, 62));
        let font = egui::FontId::proportional(9.0);
        let label = Color32::from_rgb(130, 140, 165);
        for (frac, text) in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")] {
            let y = rect.bottom() - 2.0 - frac * (rect.height() - 4.0);
            painter.line_segment([egui::pos2(rect.left() + 2.0, y), egui::pos2(rect.right() - 2.0, y)], grid);
            let (anchor, y) = match text {
                "0%" => (egui::Align2::LEFT_BOTTOM, y - 1.0),
                "100%" => (egui::Align2::LEFT_TOP, y + 1.0),
                _ => (egui::Align2::LEFT_CENTER, y),
            };
            painter.text(egui::pos2(rect.left() + 4.0, y), anchor, text, font.clone(), label);
        }
    }
    for s in 0..species {
        let c = species_color(species, s);
        let color = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
        let mut segment: Vec<egui::Pos2> = Vec::new();
        let flush = |segment: &mut Vec<egui::Pos2>| {
            if segment.len() > 1 {
                painter.add(egui::Shape::line(std::mem::take(segment), Stroke::new(1.5_f32, color)));
            }
            segment.clear();
        };
        for (t, sample) in samples.iter().enumerate() {
            match value(sample, s) {
                Some(v) => {
                    let x = x_at(if n > 1 { t as f32 / (n - 1) as f32 } else { 0.0 });
                    let y = rect.bottom() - 2.0 - v * (rect.height() - 4.0);
                    segment.push(egui::pos2(x, y.clamp(rect.top() + 1.0, rect.bottom() - 1.0)));
                }
                None => flush(&mut segment),
            }
        }
        flush(&mut segment);
    }
    if let Some(t) = at {
        let x = x_at(t);
        painter.line_segment(
            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
            Stroke::new(1.0_f32, Color32::from_rgb(91, 123, 255)),
        );
    }
}

fn species_label(n: usize) -> String {
    if n == 3 {
        "3 (rock, paper, scissors)".to_string()
    } else {
        format!("{n} (A to {})", species_name(n, 0))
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
