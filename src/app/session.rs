//! Recording, playback of saved runs, stepping back, and editing cells.
//!
//! These are more methods of [`App`]; they live here to keep `app.rs` readable.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::*;
use crate::clusters::{self, UNMEASURED};
use crate::frames::{Cursor, Header, Recording, Sample, EXTENSION};
use crate::replay::{self, Progress, Replayer, Setup};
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
    /// The seed the run was made with, when the file says.
    pub(super) seed: Option<u32>,
    /// The settings the run was made with, as lines to show.
    pub(super) info: Vec<String>,
}

/// A saved run whose frames are being rebuilt.
pub(super) struct Loading {
    replayer: Replayer,
    name: String,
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

    fn measure_regions(&mut self) -> Counts {
        let sizes = self.world.sizes().to_vec();
        let (wrap, species) = (self.world.wrap(), self.species);
        clusters::largest_regions(self.world.compact_cells(), &sizes, wrap, species)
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
            self.last_regions = [UNMEASURED; MAX_SPECIES];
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
        let sample = self.make_sample(true);
        self.keep_sample_if_missing(sample);
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let regions_every = if self.show_regions_graph { self.regions_every } else { 0 };
        self.world.set_block(self.block);
        self.world.set_team(self.team);
        self.world.set_reach(self.reach);
        let params = self.params();
        let setup = Setup::capture(&mut self.world, self.seed, params, self.record_every, regions_every, created);
        self.recorder = Some(ReplayLog::new(setup, &sample));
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
        let limit = self.record_limit_mb as usize * MB;
        let mut stop = false;
        if let Some(log) = &mut self.recorder {
            log.push_frame(&sample);
            stop = log.bytes() > limit;
        }
        if stop {
            self.stop_recording();
            self.status = format!("{} Memory limit reached; save the run to keep it.", self.status);
        }
    }

    /// Ends the recording. It stays in memory until it is saved or another one replaces it.
    pub fn stop_recording(&mut self) {
        if let Some(log) = self.recorder.take() {
            self.status = format!("Recorded {} frames, {} in a file.", log.len(), human_bytes(log.encode().len()));
            self.finished = Some(log);
        }
    }

    /// Writes the finished (or still running) recording to `path`. A missing extension is added.
    pub fn save_recording_to(&mut self, path: &Path) -> Result<PathBuf, String> {
        self.stop_recording();
        let Some(log) = &self.finished else {
            return Err("There is no recording to save.".to_string());
        };
        let path = if path.extension().is_none() { path.with_extension(EXTENSION) } else { path.to_path_buf() };
        let bytes = log.encode();
        let result = std::fs::write(&path, &bytes).map_err(|e| format!("Could not save {}: {e}", path.display()));
        self.status = match &result {
            Ok(()) => format!("Saved {} ({})", path.display(), human_bytes(bytes.len())),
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
            let mut reader = BufReader::new(file);
            let name = path.file_name().map_or_else(|| "recording".to_string(), |n| n.to_string_lossy().into_owned());
            let mut magic = [0u8; 8];
            let newer = reader.read_exact(&mut magic).is_ok() && &magic == replay::MAGIC;
            reader.seek(SeekFrom::Start(0)).map_err(|e| fail(&e))?;
            if newer {
                let log = replay::ReplayLog::read_from(&mut reader, len).map_err(|e| fail(&e))?;
                self.start_loading(log, name).map_err(|e| fail(&e))
            } else {
                let rec = Recording::read_from(&mut reader, len).map_err(|e| fail(&e))?;
                let info = header_lines(rec.header());
                self.load_playback(rec, name).map_err(|e| fail(&e))?;
                if let Some(p) = &mut self.playback {
                    p.info = info;
                }
                Ok(())
            }
        })();
        if let Err(e) = &result {
            self.status = e.clone();
        }
        result
    }

    /// Shows `rec` from its first frame.
    pub fn load_playback(&mut self, rec: Recording, name: String) -> Result<(), String> {
        let header = rec.header().clone();
        let mut world = World::with_species(&header.sizes, header.neighborhood, seed(), header.species)
            .map_err(|e| e.to_string())?;
        world.set_wrap(header.wrap);
        if !self.layout.set_shape(&header.sizes) {
            return Err("the world in this file does not fit the limits".to_string());
        }
        self.stop_recording();
        self.world = world;
        self.species = header.species;
        self.reach = max_reach(header.species);
        self.size_edit = [1; MAX_DIMS];
        self.size_edit[..header.sizes.len()].copy_from_slice(&header.sizes);
        self.apply_header(&header);
        self.history.clear();
        self.samples.clear();
        self.sweep = Sweep::Off;
        self.cut_pos = usize::MAX;
        let frames = rec.len();
        self.playback = Some(Playback {
            rec,
            cursor: Cursor::default(),
            index: 0,
            edit: false,
            name: name.clone(),
            seed: None,
            info: Vec::new(),
        });
        self.show_frame(0)?;
        self.playing = true;
        self.step_clock_ms = 0.0;
        self.status = format!("Opened {name}: {frames} frames.");
        Ok(())
    }

    /// Starts rebuilding the frames of a saved run. `tick` does the work a little at a time.
    fn start_loading(&mut self, log: replay::ReplayLog, name: String) -> Result<(), String> {
        let replayer = Replayer::new(log).map_err(|e| e.to_string())?;
        self.status = format!("Opening {name}...");
        self.loading = Some(Loading { replayer, name });
        Ok(())
    }

    /// Gives the loading of a saved run about a frame's worth of time.
    pub(super) fn advance_loading(&mut self) {
        let Some(loading) = &mut self.loading else { return };
        let limit = self.record_limit_mb as usize * MB;
        match loading.replayer.advance(Duration::from_millis(12), limit) {
            Ok(Progress::Running) => {}
            Ok(progress) => self.finish_loading(progress == Progress::Full),
            Err(e) => {
                let name = std::mem::take(&mut loading.name);
                self.loading = None;
                self.status = format!("Could not open {name}: {e}");
            }
        }
    }

    /// Stops rebuilding a saved run and keeps nothing of it.
    pub fn cancel_loading(&mut self) {
        if let Some(l) = self.loading.take() {
            self.status = format!("Stopped opening {}.", l.name);
        }
    }

    /// True while a saved run is being rebuilt.
    pub fn loading(&self) -> bool {
        self.loading.is_some()
    }

    fn finish_loading(&mut self, truncated: bool) {
        let Some(Loading { replayer, name }) = self.loading.take() else { return };
        let total = replayer.frames_total();
        let setup = replayer.log().setup().clone();
        let changes = replayer.log().setting_changes();
        let rec = replayer.finish();
        let shown = rec.len();
        if let Err(e) = self.load_playback(rec, name.clone()) {
            self.status = format!("Could not open {name}: {e}");
            return;
        }
        self.set_seed(setup.seed);
        self.block = setup.params.block;
        self.team = setup.params.team;
        self.reach = setup.params.reach;
        if let Some(p) = &mut self.playback {
            p.seed = Some(setup.seed);
            p.info = setup_lines(&setup, changes);
        }
        if truncated {
            self.status = format!(
                "Opened {name}: the first {shown} of {total} frames fit in the memory limit. Raise it and open the file again for the rest."
            );
        }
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
    pub(super) fn edit(&mut self, op: Op) {
        let generation = self.world.generation();
        let before = self.history_on.then(|| {
            let mut b = Vec::new();
            self.world.pack(&mut b);
            b
        });
        op.apply_edit(&mut self.world);
        let params = self.params();
        if let Some(log) = &mut self.recorder {
            // A square size changed since the last step must reach the log before the edit uses it.
            log.sync_params(params);
            log.push_edit(op);
        }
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
        let n = self.species;
        let new = (species as usize + if forward { 1 } else { n - 1 }) % n;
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
        self.edit(Op::Fill { lo: lo_w, hi: hi_w, species: new as u8 });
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
        self.edit(Op::Fill { lo, hi, species });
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
                    ui.label(format!("{} frames, {}", r.len(), human_bytes(r.bytes())));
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
            ui.add(egui::Slider::new(&mut self.record_limit_mb, 16..=8192).suffix(" MB").logarithmic(true))
                .on_hover_text(
                    "The most memory the frames of a saved run may use when it is opened. A file is far smaller \
                     than that, because it holds the seed and a log of events, not the frames.",
                );
            ui.end_row();
        });
        ui.horizontal(|ui| {
            let can_save = self.recorder.is_some() || self.finished.is_some();
            if ui.add_enabled(can_save, egui::Button::new("Save...")).clicked() {
                self.request = Some(FileRequest::Save);
            }
            if ui.add_enabled(self.loading.is_none(), egui::Button::new("Open...")).clicked() {
                self.request = Some(FileRequest::Open);
            }
        });
        if let Some(l) = &self.loading {
            let (done, total) = (l.replayer.frames_done(), l.replayer.frames_total());
            ui.add(egui::ProgressBar::new(done as f32 / total.max(1) as f32).text(format!(
                "Opening {} / {} frames",
                group_digits(done),
                group_digits(total)
            )));
            if ui.button("Cancel").clicked() {
                self.cancel_loading();
            }
        }
        if let Some(p) = &self.playback {
            let (name, len, edit) = (p.name.clone(), p.rec.len(), p.edit);
            let (seed, info) = (p.seed, p.info.clone());
            let mut shown = p.index + 1;
            ui.add_space(4.0);
            ui.label(egui::RichText::new(format!("File: {name}")).strong());
            egui::CollapsingHeader::new("Run settings").default_open(true).show(ui, |ui| {
                for line in &info {
                    ui.label(egui::RichText::new(line).small());
                }
                if let Some(seed) = seed {
                    if ui.small_button("Use this seed in the seed box").clicked() {
                        self.seed_text = seed.to_string();
                        self.seed_edited = true;
                    }
                }
            });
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
                let n = self.species;
                for s in species_order(n) {
                    if ui.button(species_name(n, s)).clicked() {
                        self.fill(self.fill_scope, s as u8);
                    }
                }
            });
        });
        ui.label(
            egui::RichText::new("Click a cell to cycle it through the colors in the order listed; right click goes back. Works in the 3D view and the cross-section.")
                .small()
                .weak(),
        );
    }
}

/// A size in bytes as text.
fn human_bytes(n: usize) -> String {
    match n {
        0..=1023 => format!("{n} bytes"),
        1024..=1_048_575 => format!("{:.1} KB", n as f64 / 1024.0),
        _ => format!("{:.1} MB", n as f64 / MB as f64),
    }
}

fn rule_line(rule: Rule) -> String {
    match rule {
        Rule::RandomNeighbor { win_chance } => format!("Rule: random neighbor, win chance {}%", win_chance * 100.0),
        Rule::Threshold { min_neighbors } => format!("Rule: threshold, {min_neighbors} neighbors"),
    }
}

fn sizes_line(sizes: &[usize]) -> String {
    let dims = sizes.len();
    let list: Vec<String> = sizes.iter().map(|s| s.to_string()).collect();
    format!("World: {dims}D, {}", list.join(" x "))
}

/// What the settings of a run look like in the panel.
fn params_lines(sizes: &[usize], wrap: bool, neighborhood: Neighborhood, rule: Rule) -> Vec<String> {
    vec![
        sizes_line(sizes),
        rule_line(rule),
        format!("Neighbors: {}", neighborhood_label(neighborhood, sizes.len())),
        format!("Edges: {}", if wrap { "wrap around" } else { "hard walls" }),
    ]
}

/// The settings of a run read from an older file, which holds no seed.
fn header_lines(h: &Header) -> Vec<String> {
    let mut lines = vec![format!("Colors: {}", h.species)];
    lines.extend(params_lines(&h.sizes, h.wrap, h.neighborhood, h.rule));
    lines.push("Seed: not stored in this older file".to_string());
    lines
}

/// The settings of a run read from a file made by this version.
fn setup_lines(s: &Setup, changes: usize) -> Vec<String> {
    let p = &s.params;
    let mut lines = vec![format!("Seed: {}", s.seed), format!("Colors: {}", s.species)];
    lines.extend(params_lines(&s.sizes, p.wrap, p.neighborhood, p.rule));
    lines.push(format!("Reseed when a species dies: {}", if p.auto_reseed { "on" } else { "off" }));
    if s.species > 3 {
        lines.push(format!("Each color eats the next {}", p.reach));
        lines.push(format!("Predators team up: {}", if p.team { "yes" } else { "no" }));
    }
    lines.push(format!("Random squares: {} cell{} per side", p.block, if p.block == 1 { "" } else { "s" }));
    lines.push(format!("A frame every {} step{}", s.record_every, if s.record_every == 1 { "" } else { "s" }));
    lines.push(match s.regions_every {
        0 => "Largest regions: not measured".to_string(),
        n => format!("Largest regions: measured every {n} step{}", if n == 1 { "" } else { "s" }),
    });
    lines.push(match s.start {
        replay::Start::Seeded => "Started from the seed".to_string(),
        replay::Start::Frame(_) => format!("Started from a saved frame at generation {}", s.generation),
    });
    if changes > 0 {
        lines.push(format!("Settings changed {changes} time{} during the run", if changes == 1 { "" } else { "s" }));
    }
    lines.push(format!("Made with rps6d {}", s.app_version));
    lines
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

    /// Opens a file and waits until its frames are rebuilt.
    fn open_and_wait(app: &mut App, path: &Path) -> Result<(), String> {
        app.open_file(path)?;
        while app.loading() {
            app.advance_loading();
        }
        if app.playback.is_some() {
            Ok(())
        } else {
            Err(app.status().to_string())
        }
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
        assert_eq!(app.last_regions, [UNMEASURED; MAX_SPECIES]);
        // Only the population graph on: still no region measurement.
        app.show_counts_graph = true;
        app.step_once();
        assert_eq!(app.samples.len(), 1);
        assert_eq!(app.samples[0].regions, [UNMEASURED; MAX_SPECIES]);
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
    fn more_colors_start_a_new_world_and_a_recording_plays_back_with_them() {
        for species in [5usize, 11] {
            let mut app = small_app();
            app.set_species(species);
            assert_eq!(app.world.species(), species);
            assert!(app.world.counts()[..species].iter().all(|&c| c > 0));
            app.record_every = 1;
            let mut truth = vec![cells(&mut app)];
            app.start_recording();
            for _ in 0..5 {
                app.step_once();
                truth.push(cells(&mut app));
            }
            app.stop_recording();
            let path = temp_file(&format!("species{species}"));
            app.save_recording_to(&path).unwrap();

            let mut viewer = App::new();
            open_and_wait(&mut viewer, &path).unwrap();
            std::fs::remove_file(&path).ok();
            assert_eq!(viewer.species, species);
            assert_eq!(viewer.world.species(), species);
            for t in [5, 0, 3] {
                viewer.show_frame(t).unwrap();
                assert_eq!(cells(&mut viewer), truth[t], "species {species} frame {t}");
            }
        }
    }

    #[test]
    fn changing_the_colors_shrinks_a_layout_that_is_too_big_and_ignores_bad_counts() {
        let mut app = App::new();
        app.layout.set_shape(&[60, 60, 60, 60]);
        app.set_species(11);
        assert!(padded_cells(app.layout.sizes()) <= max_padded_cells(11));
        app.set_species(12);
        assert_eq!(app.species, 11);
        app.set_species(3);
        assert_eq!(app.world.species(), 3);
    }

    #[test]
    fn the_number_of_colors_eaten_resets_with_the_colors_and_replays_when_changed() {
        let mut app = small_app();
        app.set_species(8);
        assert_eq!(app.reach, 3);
        app.record_every = 1;
        let mut truth = vec![cells(&mut app)];
        app.start_recording();
        for i in 0..8 {
            if i == 2 {
                app.reach = 1;
            }
            if i == 5 {
                app.reach = 2;
            }
            app.step_once();
            truth.push(cells(&mut app));
        }
        app.stop_recording();
        assert_eq!(app.world.reach(), 2);
        let path = temp_file("reach");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        for (t, want) in truth.iter().enumerate() {
            viewer.show_frame(t).unwrap();
            assert_eq!(cells(&mut viewer), *want, "frame {t}");
        }
        app.set_species(5);
        assert_eq!(app.reach, 2);
        app.set_species(4);
        assert_eq!(app.reach, 1);
    }

    #[test]
    fn random_squares_make_a_recording_that_replays_exactly() {
        let mut app = small_app();
        app.block = 2;
        app.randomize();
        assert_eq!(app.world.block(), 2);
        app.record_every = 1;
        let mut truth = vec![cells(&mut app)];
        app.start_recording();
        for i in 0..6 {
            if i == 2 {
                app.block = 3;
                app.randomize();
                truth.push(cells(&mut app));
            }
            app.step_once();
            truth.push(cells(&mut app));
        }
        app.stop_recording();
        let path = temp_file("squares");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(viewer.graph_data().0.len(), truth.len());
        for (t, want) in truth.iter().enumerate() {
            viewer.show_frame(t).unwrap();
            assert_eq!(cells(&mut viewer), *want, "frame {t}");
        }
    }

    #[test]
    fn a_run_with_predators_not_teaming_up_replays_exactly() {
        let mut app = small_app();
        app.set_species(5);
        app.record_every = 1;
        let mut truth = vec![cells(&mut app)];
        app.start_recording();
        for i in 0..8 {
            if i == 3 {
                app.team = false;
            }
            app.step_once();
            truth.push(cells(&mut app));
        }
        app.stop_recording();
        let path = temp_file("noteam");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        for (t, want) in truth.iter().enumerate() {
            viewer.show_frame(t).unwrap();
            assert_eq!(cells(&mut viewer), *want, "frame {t}");
        }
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
        open_and_wait(&mut viewer, &path).unwrap();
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
        open_and_wait(&mut viewer, &path).unwrap();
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

    /// Plays back a finished recording and returns every frame as plain cells.
    fn frames_of(app: &mut App, name: &str) -> Vec<Vec<u8>> {
        let path = temp_file(name);
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        let n = viewer.playback.as_ref().unwrap().rec.len();
        (0..n)
            .map(|t| {
                viewer.show_frame(t).unwrap();
                cells(&mut viewer)
            })
            .collect()
    }

    #[test]
    fn a_typed_seed_gives_the_same_world_every_time() {
        let mut app = small_app();
        app.seed_text = "12345".to_string();
        app.seed_edited = true;
        app.randomize();
        assert_eq!(app.seed, 12345);
        let first = cells(&mut app);
        app.step_once();
        app.step_once();
        // Randomize without typing anything: a new seed, shown in the box.
        app.randomize();
        assert_ne!(app.seed, 12345);
        assert_eq!(app.seed_text, app.seed.to_string());
        assert!(!app.seed_edited);
        assert_ne!(cells(&mut app), first);
        // Typing the first seed again brings the first world back, and it then runs the same way.
        app.seed_text = " 12345 ".to_string();
        app.seed_edited = true;
        app.randomize();
        assert_eq!(cells(&mut app), first);
        assert_eq!(app.world.generation(), 0);
        let stepped = {
            app.step_once();
            cells(&mut app)
        };
        app.seed_text = "12345".to_string();
        app.seed_edited = true;
        app.randomize();
        app.step_once();
        assert_eq!(cells(&mut app), stepped);
    }

    #[test]
    fn a_bad_seed_changes_nothing_and_a_blank_one_means_random() {
        let mut app = small_app();
        let before = cells(&mut app);
        let seed = app.seed;
        for bad in ["abc", "-1", "4294967296", "1.5"] {
            app.seed_text = bad.to_string();
            app.seed_edited = true;
            app.randomize();
            assert_eq!(cells(&mut app), before, "{bad}");
            assert_eq!(app.seed, seed);
            assert!(app.status().contains("whole number"));
        }
        app.seed_text = "   ".to_string();
        app.randomize();
        assert_ne!(app.seed, seed);
        assert_eq!(app.seed_text, app.seed.to_string());
        // The largest seed is a seed like any other.
        app.seed_text = u32::MAX.to_string();
        app.seed_edited = true;
        app.randomize();
        assert_eq!(app.seed, u32::MAX);
    }

    #[test]
    fn a_new_world_gets_a_new_seed_in_the_box() {
        let mut app = small_app();
        assert_eq!(app.seed_text, app.seed.to_string());
        let old = app.seed;
        app.layout.set_shape(&[5, 5, 5, 2]);
        app.rebuild_world();
        assert_ne!(app.seed, old);
        assert_eq!(app.seed_text, app.seed.to_string());
    }

    #[test]
    fn a_saved_run_holds_its_seed_and_settings_and_is_tiny() {
        let mut app = App::new();
        app.playing = false;
        app.show_regions_graph = true;
        app.regions_every = 2;
        app.record_every = 3;
        app.win_chance = 35.0;
        app.seed_text = "271828".to_string();
        app.seed_edited = true;
        app.randomize();
        let first = cells(&mut app);
        app.start_recording();
        let mut truth = vec![first.clone()];
        for i in 1..=60 {
            app.step_once();
            if i % 3 == 0 {
                truth.push(cells(&mut app));
            }
        }
        app.stop_recording();
        let path = temp_file("seed");
        app.save_recording_to(&path).unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        // The default world has 32,768 cells, which is 8 KB for a single frame in the older file type.
        assert!(size < 1500, "{size} bytes");

        let mut viewer = App::new();
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        let p = viewer.playback.as_ref().unwrap();
        assert_eq!(p.seed, Some(271828));
        assert_eq!(viewer.seed, 271828);
        assert_eq!(viewer.seed_text, "271828");
        let text = p.info.join("\n");
        for expected in [
            "Seed: 271828",
            "16 x 16 x 16 x 8",
            "win chance 35%",
            "All adjacent (80)",
            "wrap around",
            "A frame every 3 steps",
            "measured every 2 steps",
            "Started from the seed",
        ] {
            assert!(text.contains(expected), "{expected:?} is missing from:\n{text}");
        }
        assert_eq!(p.rec.len(), truth.len());
        for (t, expected) in truth.iter().enumerate() {
            viewer.show_frame(t).unwrap();
            assert_eq!(&cells(&mut viewer), expected, "frame {t}");
        }
        assert_eq!(viewer.world.generation(), 60);
    }

    #[test]
    fn a_run_started_after_stepping_keeps_its_first_frame() {
        let mut app = small_app();
        for _ in 0..5 {
            app.step_once();
        }
        let mut truth = vec![cells(&mut app)];
        app.start_recording();
        for _ in 0..4 {
            app.step_once();
            truth.push(cells(&mut app));
        }
        app.stop_recording();
        assert!(matches!(app.finished.as_ref().unwrap().setup().start, crate::replay::Start::Frame(_)));
        assert_eq!(frames_of(&mut app, "midrun"), truth);
    }

    #[test]
    fn settings_and_edits_made_while_recording_are_replayed() {
        let mut app = small_app();
        app.build_view();
        app.start_recording();
        let mut truth = vec![cells(&mut app)];
        let mut keep = |app: &mut App| truth.push(cells(app));
        for i in 0..24 {
            match i {
                4 => {
                    app.rule_kind = RuleKind::Threshold;
                    app.threshold = 20;
                }
                8 => {
                    app.neighborhood = Neighborhood::Faces;
                    app.world.set_neighborhood(Neighborhood::Faces);
                }
                12 => {
                    app.wrap = false;
                    app.world.set_wrap(false);
                }
                14 => {
                    app.rule_kind = RuleKind::RandomNeighbor;
                    app.win_chance = 80.0;
                }
                18 => app.auto_reseed = false,
                _ => {}
            }
            if i == 10 || i == 20 {
                // Edits need the world paused.
                app.fill(FillScope::Cube, 2);
                keep(&mut app);
                app.click_cube_cell([1, 1, 1], true);
                keep(&mut app);
                app.seed_text = "99".to_string();
                app.seed_edited = true;
                app.randomize();
                keep(&mut app);
            }
            app.step_once();
            keep(&mut app);
        }
        app.stop_recording();
        let frames = frames_of(&mut app, "settings");
        assert_eq!(frames.len(), truth.len());
        assert_eq!(frames, truth);
    }

    #[test]
    fn a_run_that_dies_out_and_reseeds_replays_exactly() {
        let mut app = small_app();
        app.layout.set_shape(&[3, 3, 3]);
        app.rebuild_world();
        app.playing = false;
        app.win_chance = 100.0;
        app.start_recording();
        let mut truth = vec![cells(&mut app)];
        let mut reseeds = 0;
        for _ in 0..60 {
            let before = app.world.generation();
            app.step_once();
            reseeds += (app.world.generation() <= before) as usize;
            truth.push(cells(&mut app));
        }
        app.stop_recording();
        assert!(reseeds > 0, "the world should have died out at least once");
        assert_eq!(frames_of(&mut app, "reseed"), truth);
    }

    #[test]
    fn a_run_longer_than_the_memory_limit_opens_as_far_as_it_fits() {
        let mut app = small_app();
        app.start_recording();
        for _ in 0..200 {
            app.step_once();
        }
        app.stop_recording();
        let path = temp_file("limit");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        viewer.record_limit_mb = 0;
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        let shown = viewer.playback.as_ref().unwrap().rec.len();
        assert!((1..201).contains(&shown));
        assert!(viewer.status().contains("memory limit"), "{}", viewer.status());
    }

    #[test]
    fn opening_can_be_cancelled_and_a_file_from_a_different_simulation_is_refused() {
        let mut app = small_app();
        app.start_recording();
        for _ in 0..30 {
            app.step_once();
        }
        app.stop_recording();
        let path = temp_file("cancel");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        viewer.open_file(&path).unwrap();
        assert!(viewer.loading());
        viewer.cancel_loading();
        assert!(!viewer.loading() && viewer.playback.is_none());
        std::fs::remove_file(&path).ok();

        // Change one rule number inside a valid file: the frames no longer match the saved counts.
        let mut log = app.finished.clone().unwrap();
        log.sync_params(Params {
            wrap: true,
            neighborhood: Neighborhood::All,
            rule: Rule::Threshold { min_neighbors: 1 },
            auto_reseed: true,
            block: 1,
            team: true,
            reach: 1,
        });
        log.push_step();
        let s = log_sample(&log);
        log.push_frame(&s);
        app.finished = Some(log);
        let path = temp_file("diverge");
        app.save_recording_to(&path).unwrap();
        let mut viewer = App::new();
        assert!(open_and_wait(&mut viewer, &path).is_err());
        std::fs::remove_file(&path).ok();
        assert!(viewer.status().contains("does not match"), "{}", viewer.status());
        assert!(viewer.playback.is_none());
    }

    /// A made-up measurement that cannot match what the replay finds.
    fn log_sample(log: &crate::replay::ReplayLog) -> Sample {
        let cells: u32 = log.setup().sizes.iter().product::<usize>() as u32;
        let mut counts = [0; MAX_SPECIES];
        counts[0] = cells;
        Sample::new(0, counts)
    }

    #[test]
    fn the_older_file_type_still_opens() {
        let mut app = small_app();
        app.start_recording();
        for _ in 0..4 {
            app.step_once();
        }
        app.stop_recording();
        let rec = app.finished.as_ref().unwrap().replay().unwrap();
        let path = temp_file("older");
        rec.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
        let mut viewer = App::new();
        open_and_wait(&mut viewer, &path).unwrap();
        std::fs::remove_file(&path).ok();
        let p = viewer.playback.as_ref().unwrap();
        assert_eq!(p.rec.len(), 5);
        assert!(p.seed.is_none() && p.info.join(" ").contains("older file"));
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
        let rec = app.finished.take().unwrap().replay().unwrap();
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
        assert_eq!(app.world.counts()[..3], [0, 0, 6 * 5 * 4 * 3]);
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
        assert_eq!(app.world.counts()[..3], [360, 0, 0]);
        app.fill(FillScope::Cube, 1);
        let cube = app.cube_size.iter().product::<usize>() as u32;
        assert_eq!(app.world.counts()[..3], [360 - cube, cube, 0]);
        app.cut_axis = 2;
        app.cut_pos = 2;
        app.fill(FillScope::Layer, 2);
        let layer = (app.cube_size[0] * app.cube_size[1]) as u32;
        assert_eq!(app.world.counts()[..3], [360 - cube, cube - layer, layer]);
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
