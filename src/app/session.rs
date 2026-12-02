//! Recording, playback of saved runs, stepping back, and editing cells.
//!
//! These are more methods of [`App`]; they live here to keep `app.rs` readable.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use super::*;
use crate::clusters::{self, UNMEASURED};
use crate::frames::{Cursor, Header, Recording, Sample, EXTENSION};
use crate::view;

/// A saved run that is open in the viewer.
pub(super) struct Playback {
    pub(super) rec: Recording,
    pub(super) cursor: Cursor,
    /// The frame that is shown (or the frame editing started from).
    pub(super) index: usize,
    /// When true the world runs live from the shown frame and the file is left alone.
    pub(super) edit: bool,
    pub(super) name: String,
}

/// A file dialog to open. Dialogs must run outside the interface code, so the interface only asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileRequest {
    /// Save the finished recording.
    Save,
    /// Open a saved run.
    Open,
}

/// Which cells the fill buttons change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FillScope {
    World,
    Cube,
    Layer,
}

/// Memory used by the go-back history unless the user changes it, in megabytes.
pub(super) const DEFAULT_HISTORY_MB: u32 = 256;
/// Largest recording kept in memory unless the user changes it, in megabytes.
pub(super) const DEFAULT_RECORD_MB: u32 = 512;

const MB: usize = 1 << 20;

impl App {
    /// True while a saved run is shown and not being edited.
    pub fn viewing(&self) -> bool {
        self.playback.as_ref().is_some_and(|p| !p.edit)
    }

    /// True while a run is being recorded.
    pub fn recording(&self) -> bool {
        self.recorder.is_some()
    }

    /// The text shown under the recording controls.
    pub fn status(&self) -> &str {
        &self.status
    }

    fn header(&self) -> Header {
        Header {
            sizes: self.world.sizes().to_vec(),
            wrap: self.world.wrap(),
            neighborhood: self.neighborhood,
            rule: self.rule(),
        }
    }

    /// Makes the controls and the world use the settings of a run.
    fn apply_header(&mut self, h: &Header) {
        self.neighborhood = h.neighborhood;
        self.wrap = h.wrap;
        self.world.set_neighborhood(h.neighborhood);
        self.world.set_wrap(h.wrap);
        match h.rule {
            Rule::RandomNeighbor { win_chance } => {
                self.rule_kind = RuleKind::RandomNeighbor;
                self.win_chance = win_chance * 100.0;
            }
            Rule::Threshold { min_neighbors } => {
                self.rule_kind = RuleKind::Threshold;
                self.threshold = min_neighbors;
            }
        }
        self.threshold = self.threshold.clamp(1, self.world.neighbor_count() as u32);
    }

    // ---------- Measurements ----------

    fn measure_regions(&mut self) -> [u32; 3] {
        let sizes = self.world.sizes().to_vec();
        let wrap = self.world.wrap();
        clusters::largest_regions(self.world.compact_cells(), &sizes, wrap)
    }

    /// True when anything needs a [`Sample`] of every step.
    pub(super) fn wants_samples(&self) -> bool {
        self.show_counts_graph || self.show_regions_graph || self.recorder.is_some()
    }

    /// Measures the world as it is now. The largest regions are only worked out when their graph
    /// is on, and then at most once every `regions_every` steps (`force` overrides that).
    pub(super) fn make_sample(&mut self, force: bool) -> Sample {
        let mut s = Sample::new(self.world.generation(), self.world.counts());
        if self.show_regions_graph {
            if force || self.regions_wait == 0 {
                self.last_regions = self.measure_regions();
                self.regions_wait = self.regions_every.saturating_sub(1);
            } else {
                self.regions_wait -= 1;
            }
            s.regions = self.last_regions;
        } else {
            self.last_regions = [UNMEASURED; 3];
            self.regions_wait = 0;
        }
        s
    }

    /// Adds a sample to the live graphs, if a graph is on.
    pub(super) fn keep_sample(&mut self, s: Sample) {
        if self.show_counts_graph || self.show_regions_graph {
            self.samples.push_back(s);
            while self.samples.len() > HISTORY_LEN {
                self.samples.pop_front();
            }
        }
    }

    /// Re-measures the last sample after the world was changed from outside a step.
    pub(super) fn refresh_sample(&mut self) {
        if !self.wants_samples() {
            return;
        }
        let s = self.make_sample(true);
        if self.show_counts_graph || self.show_regions_graph {
            match self.samples.back_mut() {
                Some(last) => *last = s,
                None => self.samples.push_back(s),
            }
        }
    }

    /// What the graphs draw: the samples and, for a saved run, where the shown frame is (0 to 1).
    pub(super) fn graph_data(&self) -> (Vec<Sample>, Option<f32>) {
        match &self.playback {
            Some(p) if !p.edit => {
                let all = p.rec.samples();
                let n = all.len();
                let keep = n.min(600);
                let picks: Vec<Sample> =
                    (0..keep).map(|i| all[if keep > 1 { i * (n - 1) / (keep - 1) } else { 0 }]).collect();
                let at = if n > 1 { p.index as f32 / (n - 1) as f32 } else { 0.0 };
                (picks, Some(at))
            }
            _ => (self.samples.iter().copied().collect(), None),
        }
    }

    // ---------- Recording ----------

    /// Starts recording from the world as it is now.
    pub fn start_recording(&mut self) {
        if self.viewing() || self.recorder.is_some() {
            return;
        }
        let mut rec = Recording::new(self.header());
        let sample = self.make_sample(true);
        self.keep_sample_if_missing(sample);
        self.world.pack(&mut self.packed);
        rec.push(sample, &self.packed);
        self.recorder = Some(rec);
        self.record_wait = 0;
        self.status = "Recording".to_string();
    }

    fn keep_sample_if_missing(&mut self, s: Sample) {
        if (self.show_counts_graph || self.show_regions_graph) && self.samples.is_empty() {
            self.samples.push_back(s);
        }
    }

    /// Adds the current world to the recording. `every_step` is false for ordinary steps, which
    /// only record every `record_every` steps, and true for edits, which always record.
    pub(super) fn record_frame(&mut self, sample: Sample, every_step: bool) {
        if self.recorder.is_none() {
            return;
        }
        if !every_step {
            self.record_wait += 1;
            if self.record_wait < self.record_every {
                return;
            }
        }
        self.record_wait = 0;
        self.world.pack(&mut self.packed);
        let limit = self.record_limit_mb as usize * MB;
        let mut stop = false;
        if let Some(rec) = &mut self.recorder {
            rec.push(sample, &self.packed);
            stop = rec.bytes() > limit;
        }
        if stop {
            self.stop_recording();
            self.status = format!("{} Memory limit reached; save the run to keep it.", self.status);
        }
    }

    /// Ends the recording. It stays in memory until it is saved or another one replaces it.
    pub fn stop_recording(&mut self) {
        if let Some(rec) = self.recorder.take() {
            self.status = format!("Recorded {} frames ({:.1} MB).", rec.len(), rec.bytes() as f64 / MB as f64);
            self.finished = Some(rec);
        }
    }

    /// Writes the finished (or still running) recording to `path`. A missing extension is added.
    pub fn save_recording_to(&mut self, path: &Path) -> Result<PathBuf, String> {
        self.stop_recording();
        let Some(rec) = &self.finished else {
            return Err("There is no recording to save.".to_string());
        };
        let path = if path.extension().is_none() { path.with_extension(EXTENSION) } else { path.to_path_buf() };
        let result = File::create(&path)
            .and_then(|f| rec.write_to(&mut BufWriter::new(f)))
            .map_err(|e| format!("Could not save {}: {e}", path.display()));
        self.status = match &result {
            Ok(()) => format!("Saved {}", path.display()),
            Err(e) => e.clone(),
        };
        result.map(|()| path)
    }

    /// Opens a saved run for viewing. On failure the app is left as it was and the reason is
    /// shown in the status line.
    pub fn open_file(&mut self, path: &Path) -> Result<(), String> {
        let fail = |e: &dyn std::fmt::Display| format!("Could not open {}: {e}", path.display());
        let result = (|| {
            let file = File::open(path).map_err(|e| fail(&e))?;
            let len = file.metadata().map_err(|e| fail(&e))?.len();
            let rec = Recording::read_from(&mut BufReader::new(file), len).map_err(|e| fail(&e))?;
            let name = path.file_name().map_or_else(|| "recording".to_string(), |n| n.to_string_lossy().into_owned());
            self.load_playback(rec, name).map_err(|e| fail(&e))
        })();
        if let Err(e) = &result {
            self.status = e.clone();
        }
        result
    }

    /// Shows `rec` from its first frame.
    pub fn load_playback(&mut self, rec: Recording, name: String) -> Result<(), String> {
        let header = rec.header().clone();
        let mut world = World::new(&header.sizes, header.neighborhood, seed()).map_err(|e| e.to_string())?;
        world.set_wrap(header.wrap);
        if !self.layout.set_shape(&header.sizes) {
            return Err("the world in this file does not fit the limits".to_string());
        }
        self.stop_recording();
        self.world = world;
        self.size_edit = [1; MAX_DIMS];
        self.size_edit[..header.sizes.len()].copy_from_slice(&header.sizes);
        self.apply_header(&header);
        self.history.clear();
        self.samples.clear();
        self.sweep = Sweep::Off;
        self.cut_pos = usize::MAX;
        let frames = rec.len();
        self.playback = Some(Playback { rec, cursor: Cursor::default(), index: 0, edit: false, name: name.clone() });
        self.show_frame(0)?;
        self.playing = true;
        self.step_clock_ms = 0.0;
        self.status = format!("Opened {name}: {frames} frames.");
        Ok(())
    }

    /// Puts frame `index` of the open run into the world.
    pub(super) fn show_frame(&mut self, index: usize) -> Result<(), String> {
        let Some(p) = &mut self.playback else { return Ok(()) };
        let index = index.min(p.rec.len() - 1);
        p.rec.seek(&mut p.cursor, index).map_err(|e| e.to_string())?;
        p.index = index;
        let generation = p.rec.samples()[index].generation;
        if !self.world.unpack(p.cursor.frame()) {
            return Err("a frame does not fit the world".to_string());
        }
        self.world.set_generation(generation);
        self.dirty = true;
        Ok(())
    }

    /// Moves a saved run by `delta` frames. Stops at the ends.
    pub(super) fn playback_step(&mut self, delta: i64) {
        let Some(p) = &self.playback else { return };
        let last = p.rec.len() - 1;
        let target = (p.index as i64 + delta).clamp(0, last as i64) as usize;
        if let Err(e) = self.show_frame(target) {
            self.status = e;
            self.playing = false;
        }
        if target == last && delta > 0 || target == 0 && delta < 0 {
            self.playing = false;
        }
    }

    /// Starts or ends running a saved run live. The file itself is never changed.
    pub fn set_edit_mode(&mut self, on: bool) {
        let Some(p) = &mut self.playback else { return };
        if p.edit == on {
            return;
        }
        p.edit = on;
        let header = p.rec.header().clone();
        let index = p.index;
        self.history.clear();
        self.samples.clear();
        if on {
            self.playing = false;
            self.refresh_sample();
            self.status = "Edit mode: the world runs from this frame. The file is not changed.".to_string();
        } else {
            self.stop_recording();
            self.apply_header(&header);
            if let Err(e) = self.show_frame(index) {
                self.status = e;
            }
            self.status = "Viewing the saved run again.".to_string();
        }
    }

    /// Closes the saved run and keeps the world as it is, so it can be run normally.
    pub fn close_playback(&mut self) {
        if self.playback.take().is_some() {
            self.samples.clear();
            self.history.clear();
            self.refresh_sample();
            self.status = "Closed the file. The world keeps the frame that was shown.".to_string();
        }
    }

    // ---------- Stepping back ----------

    /// True when [`App::go_back`] would do something.
    pub fn can_go_back(&self) -> bool {
        match &self.playback {
            Some(p) if !p.edit => p.index > 0,
            _ => self.history_on && !self.history.is_empty() && self.recorder.is_none(),
        }
    }

    /// Goes back one step: one frame of a saved run, or one step of the live history.
    pub fn go_back(&mut self) {
        if !self.can_go_back() {
            return;
        }
        if self.viewing() {
            self.playback_step(-1);
            return;
        }
        self.world.pack(&mut self.packed);
        let Some(generation) = self.history.pop(&mut self.packed) else { return };
        if self.world.unpack(&self.packed) {
            self.world.set_generation(generation);
            self.samples.pop_back();
            self.dirty = true;
        }
    }

    /// Remembers a change for [`App::go_back`]. `before` is the world as packed before the change.
    pub(super) fn remember(&mut self, generation: u64, before: &[u8]) {
        self.world.pack(&mut self.packed);
        self.history.push(generation, before, &self.packed);
    }

    // ---------- Editing ----------

    /// Runs `change` on the world, then fixes counts, graphs, history and the recording.
    pub(super) fn edit(&mut self, change: impl FnOnce(&mut World)) {
        let generation = self.world.generation();
        let before = self.history_on.then(|| {
            let mut b = Vec::new();
            self.world.pack(&mut b);
            b
        });
        change(&mut self.world);
        self.world.recount();
        if let Some(b) = before {
            self.remember(generation, &b);
        }
        if self.wants_samples() {
            let s = self.make_sample(true);
            if self.show_counts_graph || self.show_regions_graph {
                match self.samples.back_mut() {
                    Some(last) => *last = s,
                    None => self.samples.push_back(s),
                }
            }
            self.record_frame(s, true);
        }
        self.dirty = true;
    }

    /// True when cells may be edited: the world is paused and not a saved run being viewed.
    pub fn can_edit(&self) -> bool {
        !self.playing && !self.viewing()
    }

    /// World coordinates of a cube cell, using the current slice position.
    fn cube_to_world(&self, c: [usize; 3]) -> Vec<usize> {
        let axes = self.layout.view_axes();
        let mut coords: Vec<usize> = (0..self.world.dims()).map(|d| self.layout.fixed_at(d)).collect();
        for a in 0..3 {
            coords[axes[a]] = c[a];
        }
        coords
    }

    /// Inclusive range of cube cells the cut leaves visible, per cube axis, counted from 0.
    fn cut_bounds(&self) -> [(usize, usize); 3] {
        let mut b = [0, 1, 2].map(|a| (0, self.cube_size[a].saturating_sub(1)));
        if self.cut_mode != CutMode::WholeCube {
            let pos = self.cut_pos.clamp(1, self.cube_size[self.cut_axis].max(1)) - 1;
            b[self.cut_axis] = (if self.cut_mode == CutMode::CutAbove { 0 } else { pos }, pos);
        }
        b
    }

    /// Cycles the cell at the cube position `c` and the cells around it, `brush` wide.
    /// `forward` goes rock, paper, scissors; otherwise the other way.
    pub fn click_cube_cell(&mut self, c: [usize; 3], forward: bool) {
        if !self.can_edit() || (0..3).any(|a| c[a] >= self.cube_size[a]) {
            return;
        }
        let species = self.world.get(&self.cube_to_world(c));
        let new = (species + if forward { 1 } else { 2 }) % 3;
        let bounds = self.cut_bounds();
        let (mut lo, mut hi) = ([0; 3], [0; 3]);
        for a in 0..3 {
            // The block is centered on the cell and cut off where the visible cube ends.
            let start = c[a] as i64 - ((self.brush - 1) / 2) as i64;
            lo[a] = start.max(bounds[a].0 as i64) as usize;
            hi[a] = (start + self.brush as i64 - 1).min(bounds[a].1 as i64) as usize;
        }
        let axes = self.layout.view_axes();
        let dims = self.world.dims();
        let (mut lo_w, mut hi_w): (Vec<usize>, Vec<usize>) =
            (0..dims).map(|d| (self.layout.fixed_at(d), self.layout.fixed_at(d))).unzip();
        for a in 0..3 {
            lo_w[axes[a]] = lo[a];
            hi_w[axes[a]] = hi[a];
        }
        self.edit(|w| w.fill_box(&lo_w, &hi_w, new));
    }

    /// A click in the 3D view: the ray from the camera through the cursor, in cube coordinates.
    pub fn click_ray(&mut self, origin: [f32; 3], dir: [f32; 3], forward: bool) {
        if !self.can_edit() {
            return;
        }
        let bounds = self.cut_bounds();
        let show = self.show;
        let hit = view::pick(self.cube_size, origin, dir, |x, y, z| {
            let c = [x, y, z];
            (0..3).all(|a| (bounds[a].0..=bounds[a].1).contains(&c[a]))
                && show[self.world.get(&self.cube_to_world(c)) as usize]
        });
        if let Some(c) = hit {
            self.click_cube_cell(c, forward);
        }
    }

    /// A click in the cross-section, at cell `(u, v)` of the image.
    pub fn click_cross_section(&mut self, u: usize, v: usize, forward: bool) {
        let p = self.cut_pos.clamp(1, self.cube_size[self.cut_axis].max(1)) - 1;
        let c = match self.cut_axis {
            0 => [p, u, v],
            1 => [u, p, v],
            _ => [u, v, p],
        };
        self.click_cube_cell(c, forward);
    }

    /// Sets every cell of `scope` to `species`.
    pub(super) fn fill(&mut self, scope: FillScope, species: u8) {
        if !self.can_edit() {
            return;
        }
        let dims = self.world.dims();
        let axes = self.layout.view_axes();
        let (mut lo, mut hi): (Vec<usize>, Vec<usize>) = (0..dims).map(|d| (0, self.world.sizes()[d] - 1)).unzip();
        if scope != FillScope::World {
            for d in self.layout.slice_dims() {
                (lo[d], hi[d]) = (self.layout.fixed_at(d), self.layout.fixed_at(d));
            }
        }
        if scope == FillScope::Layer {
            let layer = self.cut_pos.clamp(1, self.cube_size[self.cut_axis].max(1)) - 1;
            (lo[axes[self.cut_axis]], hi[axes[self.cut_axis]]) = (layer, layer);
        }
        self.edit(|w| w.fill_box(&lo, &hi, species));
    }

    // ---------- File dialogs ----------

    /// Runs the file dialog the interface asked for. Call it from the main loop, outside the
    /// interface code, because native dialogs must run on the main thread.
    pub fn run_file_requests(&mut self) {
        match self.request.take() {
            Some(FileRequest::Save) => {
                let name = format!("rps6d-{}.{EXTENSION}", timestamp());
                let mut dialog = rfd::FileDialog::new()
                    .set_title("Save recording")
                    .add_filter("Rock Paper Scissors recording", &[EXTENSION])
                    .set_file_name(name);
                if let Some(dir) = dirs::download_dir() {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(path) = dialog.save_file() {
                    let _ = self.save_recording_to(&path);
                }
            }
            Some(FileRequest::Open) => {
                let mut dialog = rfd::FileDialog::new()
                    .set_title("Open recording")
                    .add_filter("Rock Paper Scissors recording", &[EXTENSION]);
                if let Some(dir) = dirs::download_dir() {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(path) = dialog.pick_file() {
                    let _ = self.open_file(&path);
                }
            }
            None => {}
        }
    }

    // ---------- Interface ----------

    pub(super) fn recording_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Recording and files");
        let viewing = self.viewing();
        ui.horizontal(|ui| {
            if self.recorder.is_some() {
                if ui.button("Stop recording").clicked() {
                    self.stop_recording();
                }
                if let Some(r) = &self.recorder {
                    ui.label(format!("{} frames, {:.1} MB", r.len(), r.bytes() as f64 / MB as f64));
                }
            } else if ui.add_enabled(!viewing, egui::Button::new("Record")).clicked() {
                self.start_recording();
            }
        });
        egui::Grid::new("record_settings").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label("Record every");
            ui.add_enabled(
                self.recorder.is_none() && !viewing,
                egui::Slider::new(&mut self.record_every, 1..=100).suffix(" steps"),
            );
            ui.end_row();
            ui.label("Memory limit");
            ui.add(egui::Slider::new(&mut self.record_limit_mb, 16..=8192).suffix(" MB").logarithmic(true));
            ui.end_row();
        });
        ui.horizontal(|ui| {
            let can_save = self.recorder.is_some() || self.finished.is_some();
            if ui.add_enabled(can_save, egui::Button::new("Save...")).clicked() {
                self.request = Some(FileRequest::Save);
            }
            if ui.button("Open...").clicked() {
                self.request = Some(FileRequest::Open);
            }
        });
        if let Some(p) = &self.playback {
            let (name, len, edit) = (p.name.clone(), p.rec.len(), p.edit);
            let mut shown = p.index + 1;
            ui.add_space(4.0);
            ui.label(egui::RichText::new(format!("File: {name}")).strong());
            if !edit {
                ui.horizontal(|ui| {
                    ui.label("Frame");
                    if ui.add(egui::Slider::new(&mut shown, 1..=len)).changed() {
                        if let Err(e) = self.show_frame(shown - 1) {
                            self.status = e;
                        }
                    }
                });
            }
            let mut edit_on = edit;
            if ui.checkbox(&mut edit_on, "Edit mode (run from this frame, file unchanged)").changed() {
                self.set_edit_mode(edit_on);
            }
            if ui.button("Close file").clicked() {
                self.close_playback();
            }
        }
        if !self.status.is_empty() {
            ui.label(egui::RichText::new(self.status.clone()).small().weak());
        }
    }

    pub(super) fn edit_ui(&mut self, ui: &mut egui::Ui) {
        Self::section(ui, "Editing cells");
        let enabled = self.can_edit();
        if !enabled {
            ui.label(
                egui::RichText::new(if self.viewing() {
                    "Turn on edit mode to change a saved run."
                } else {
                    "Pause to edit cells."
                })
                .small()
                .weak(),
            );
        }
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal(|ui| {
                ui.label("Click size");
                ui.add(egui::Slider::new(&mut self.brush, 1..=32).suffix(" cells"));
            });
            ui.horizontal(|ui| {
                ui.label("Fill");
                egui::ComboBox::from_id_salt("fill_scope")
                    .selected_text(match self.fill_scope {
                        FillScope::World => "Whole world",
                        FillScope::Cube => "Current cube",
                        FillScope::Layer => "Current layer",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.fill_scope, FillScope::World, "Whole world");
                        ui.selectable_value(&mut self.fill_scope, FillScope::Cube, "Current cube");
                        ui.selectable_value(&mut self.fill_scope, FillScope::Layer, "Current layer");
                    });
            });
            ui.horizontal(|ui| {
                for (s, name) in SPECIES_NAMES.iter().enumerate() {
                    if ui.button(*name).clicked() {
                        self.fill(self.fill_scope, s as u8);
                    }
                }
            });
        });
        ui.label(
            egui::RichText::new("Click a cell to cycle it: left goes rock, paper, scissors; right goes back. Works in the 3D view and the cross-section.")
                .small()
                .weak(),
        );
    }
}

fn timestamp() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    secs.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cells(app: &mut App) -> Vec<u8> {
        app.world.compact_cells().to_vec()
    }

    fn small_app() -> App {
        let mut app = App::new();
        app.layout.set_shape(&[6, 5, 4, 3]);
        app.rebuild_world();
        app.playing = false;
        app
    }

    fn temp_file(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("rps6d-test-{}-{name}.{EXTENSION}", std::process::id()))
    }

    #[test]
    fn graphs_that_are_off_cost_nothing() {
        let mut app = small_app();
        app.show_counts_graph = false;
        app.show_regions_graph = false;
        app.samples.clear();
        for _ in 0..3 {
            app.step_once();
        }
        assert!(app.samples.is_empty());
        assert_eq!(app.last_regions, [UNMEASURED; 3]);
        // Only the population graph on: still no region measurement.
        app.show_counts_graph = true;
        app.step_once();
        assert_eq!(app.samples.len(), 1);
        assert_eq!(app.samples[0].regions, [UNMEASURED; 3]);
        // With the region graph on, the sample carries real values.
        app.show_regions_graph = true;
        app.step_once();
        let r = app.samples.back().unwrap().regions;
        assert!(r.iter().all(|&v| v != UNMEASURED) && r.iter().sum::<u32>() > 0);
    }

    #[test]
    fn regions_are_measured_only_every_n_steps() {
        let mut app = small_app();
        app.show_regions_graph = true;
        app.regions_every = 3;
        app.regions_wait = 0;
        app.samples.clear();
        let measured_at: Vec<bool> = (0..6)
            .map(|_| {
                let before = app.last_regions;
                app.step_once();
                app.last_regions != before
            })
            .collect();
        // The measurement is taken on steps 1 and 4; in between the last value is held.
        assert!(measured_at[0] && measured_at[3]);
        assert!(!measured_at[1] && !measured_at[2]);
    }

    #[test]
    fn a_recorded_run_saves_opens_and_plays_back_exactly() {
        let mut app = small_app();
        app.show_regions_graph = true;
        app.record_every = 2;
        let mut truth = vec![cells(&mut app)];
        app.start_recording();
        for i in 1..=6 {
            app.step_once();
            if i % 2 == 0 {
                truth.push(cells(&mut app));
            }
        }
        app.stop_recording();
        let path = temp_file("roundtrip");
        app.save_recording_to(&path).unwrap();

        let mut viewer = App::new();
        viewer.open_file(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(viewer.viewing());
        assert_eq!(viewer.layout.sizes(), &[6, 5, 4, 3]);
        for t in [0, 3, 1, 2] {
            viewer.show_frame(t).unwrap();
            assert_eq!(cells(&mut viewer), truth[t], "frame {t}");
        }
        let (samples, at) = viewer.graph_data();
        assert_eq!(samples.len(), 4);
        assert!(samples.iter().all(|s| s.regions[0] != UNMEASURED));
        assert!(at.is_some());
        assert_eq!(viewer.world.generation(), 4);
    }

    #[test]
    fn a_saved_run_plays_at_the_chosen_speed_and_stops_at_the_end() {
        let mut app = small_app();
        app.start_recording();
        for _ in 0..4 {
            app.step_once();
        }
        app.stop_recording();
        let path = temp_file("speed");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        viewer.open_file(&path).unwrap();
        std::fs::remove_file(&path).ok();
        viewer.speed = 10.0;
        viewer.tick(200.0);
        assert_eq!(viewer.playback.as_ref().unwrap().index, 2);
        viewer.tick(1000.0);
        assert_eq!(viewer.playback.as_ref().unwrap().index, 4);
        assert!(!viewer.playing);
        // Back always works while viewing, even though the history setting is off.
        assert!(!viewer.history_on && viewer.can_go_back());
        viewer.go_back();
        assert_eq!(viewer.playback.as_ref().unwrap().index, 3);
    }

    #[test]
    fn the_recording_stops_when_it_reaches_the_memory_limit() {
        let mut app = small_app();
        app.record_limit_mb = 0;
        app.start_recording();
        app.step_once();
        assert!(!app.recording());
        assert!(app.finished.is_some());
        assert!(app.status().contains("Memory limit"));
    }

    #[test]
    fn edit_mode_runs_a_copy_and_leaves_the_file_alone() {
        let mut app = small_app();
        app.start_recording();
        for _ in 0..3 {
            app.step_once();
        }
        app.stop_recording();
        let rec = app.finished.take().unwrap();
        let mut truth = Cursor::default();
        rec.seek(&mut truth, 2).unwrap();
        let frame2 = truth.frame().to_vec();

        let mut viewer = App::new();
        viewer.load_playback(rec, "test".to_string()).unwrap();
        viewer.show_frame(2).unwrap();
        let shown = cells(&mut viewer);
        viewer.set_edit_mode(true);
        assert!(!viewer.viewing() && viewer.playback.is_some());
        viewer.fill(FillScope::World, 1);
        viewer.step_once();
        viewer.step_once();
        assert_ne!(cells(&mut viewer), shown);
        // The file still holds frame 2 exactly, and can be recorded again and saved.
        let p = viewer.playback.as_mut().unwrap();
        p.rec.seek(&mut p.cursor, 2).unwrap();
        assert_eq!(p.cursor.frame(), &frame2[..]);
        viewer.start_recording();
        viewer.step_once();
        viewer.stop_recording();
        assert_eq!(viewer.finished.as_ref().unwrap().len(), 2);
        // Leaving edit mode shows the saved frame again.
        viewer.set_edit_mode(false);
        assert_eq!(cells(&mut viewer), shown);
        assert!(viewer.viewing());
    }

    #[test]
    fn stepping_back_restores_every_earlier_state() {
        let mut app = small_app();
        app.history_on = true;
        let mut states = vec![(cells(&mut app), app.world.generation())];
        for _ in 0..5 {
            app.step_once();
            states.push((cells(&mut app), app.world.generation()));
        }
        for expected in states.iter().rev().skip(1) {
            assert!(app.can_go_back());
            app.go_back();
            assert_eq!((cells(&mut app), app.world.generation()), *expected);
        }
        assert!(!app.can_go_back());
        // With the setting off nothing is stored.
        let mut off = small_app();
        off.step_once();
        assert!(!off.can_go_back() && off.history.is_empty());
    }

    #[test]
    fn edits_can_be_stepped_back_too() {
        let mut app = small_app();
        app.history_on = true;
        let before = cells(&mut app);
        app.fill(FillScope::World, 2);
        assert_eq!(app.world.counts(), [0, 0, 6 * 5 * 4 * 3]);
        app.go_back();
        assert_eq!(cells(&mut app), before);
        assert_eq!(app.world.counts().iter().sum::<u32>(), 360);
    }

    #[test]
    fn fills_cover_the_world_the_cube_or_the_layer() {
        let mut app = small_app();
        app.build_view();
        let axes = app.layout.view_axes();
        app.fill(FillScope::World, 0);
        assert_eq!(app.world.counts(), [360, 0, 0]);
        app.fill(FillScope::Cube, 1);
        let cube = app.cube_size.iter().product::<usize>() as u32;
        assert_eq!(app.world.counts(), [360 - cube, cube, 0]);
        app.cut_axis = 2;
        app.cut_pos = 2;
        app.fill(FillScope::Layer, 2);
        let layer = (app.cube_size[0] * app.cube_size[1]) as u32;
        assert_eq!(app.world.counts(), [360 - cube, cube - layer, layer]);
        let mut coords = vec![0; 4];
        coords[axes[2]] = 1;
        assert_eq!(app.world.get(&coords), 2);
        coords[axes[2]] = 0;
        assert_eq!(app.world.get(&coords), 1);
        // Running fills are refused while the world plays.
        app.playing = true;
        app.fill(FillScope::World, 0);
        assert_eq!(app.world.counts()[0], 360 - cube);
    }

    #[test]
    fn a_click_cycles_one_cell_or_a_block_of_cells() {
        let mut app = small_app();
        app.build_view();
        app.fill(FillScope::World, 0);
        app.click_cube_cell([2, 2, 2], true);
        assert_eq!(app.world.counts()[1], 1);
        app.click_cube_cell([2, 2, 2], true);
        assert_eq!(app.world.counts()[2], 1);
        app.click_cube_cell([2, 2, 2], true);
        assert_eq!(app.world.counts()[0], 360);
        app.click_cube_cell([2, 2, 2], false);
        assert_eq!(app.world.counts()[2], 1);
        app.fill(FillScope::World, 0);
        app.brush = 3;
        app.click_cube_cell([2, 2, 2], true);
        assert_eq!(app.world.counts()[1], 3 * 3 * 3);
        // At a corner the block is cut off by the edge of the cube.
        app.fill(FillScope::World, 0);
        app.click_cube_cell([0, 0, 0], true);
        assert_eq!(app.world.counts()[1], 2 * 2 * 2);
    }

    #[test]
    fn blocks_stay_inside_the_visible_part_of_the_cut() {
        let mut app = small_app();
        app.cut_mode = CutMode::CutAbove;
        app.cut_axis = 2;
        app.cut_pos = 2;
        app.build_view();
        app.fill(FillScope::World, 0);
        app.brush = 5;
        app.click_cube_cell([2, 2, 1], true);
        let changed = app.world.counts()[1] as usize;
        // Five wide in X and Y, but only the two layers the cut leaves visible in Z.
        assert_eq!(changed, 5 * 5 * 2);
    }

    #[test]
    fn a_click_in_the_3d_view_picks_the_first_visible_cell() {
        let mut app = small_app();
        app.build_view();
        app.fill(FillScope::World, 0);
        let [sx, sy, sz] = app.cube_size;
        // A ray from far outside along +x through the middle row hits the first cell of it.
        let o = [-(sx as f32) * 3.0, 0.1 - 0.5 * (sy % 2) as f32 + 0.5, 0.1 - 0.5 * (sz % 2) as f32 + 0.5];
        app.click_ray(o, [1.0, 0.0, 0.0], true);
        assert_eq!(app.world.counts()[1], 1);
        let hit = (0..sx).find(|&x| app.world.get(&app.cube_to_world([x, sy / 2, sz / 2])) == 1);
        assert_eq!(hit, Some(0));
        // Hidden species are skipped.
        app.fill(FillScope::World, 0);
        app.show[0] = false;
        app.click_ray(o, [1.0, 0.0, 0.0], true);
        assert_eq!(app.world.counts()[1], 0);
    }

    #[test]
    fn broken_files_are_reported_and_leave_the_app_alone() {
        let path = temp_file("broken");
        std::fs::write(&path, b"this is not a recording").unwrap();
        let mut app = small_app();
        let before = cells(&mut app);
        assert!(app.open_file(&path).is_err());
        std::fs::remove_file(&path).ok();
        assert!(app.status().contains("Could not open"));
        assert!(app.playback.is_none());
        assert_eq!(cells(&mut app), before);
        assert!(app.open_file(Path::new("/definitely/not/here.rps6d")).is_err());
    }

    #[test]
    fn saving_without_a_recording_is_an_error_and_a_missing_extension_is_added() {
        let mut app = small_app();
        assert!(app.save_recording_to(&temp_file("none")).is_err());
        app.start_recording();
        let bare = std::env::temp_dir().join(format!("rps6d-test-{}-bare", std::process::id()));
        let written = app.save_recording_to(&bare).unwrap();
        assert_eq!(written.extension().unwrap(), EXTENSION);
        std::fs::remove_file(written).ok();
    }
}
