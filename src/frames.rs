//! Saved runs and step-back history.
//!
//! A world is packed to two bits per cell. A [`Recording`] keeps every recorded frame as the
//! XOR with the frame before it, compressed with LZ4. Neighboring generations differ in few
//! cells, so the deltas are mostly zeros and shrink a lot. XOR is its own inverse, so the same
//! delta moves a frame forward and backward. Every [`KEY_EVERY`] frames a full compressed frame
//! is kept as well, which lets a jump to any frame cost at most [`KEY_EVERY`] deltas.
//!
//! A [`History`] is the same idea without keyframes, used to step a live world back.
//!
//! File layout (all numbers little endian): the magic `RPS6DREC`, version, the world header,
//! the packed frame length, the keyframe interval, the frame count, one fixed-size sample per
//! frame (generation, counts, largest regions), the compressed deltas, and the compressed
//! keyframes.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Read, Write};

use rayon::prelude::*;

use crate::clusters::UNMEASURED;
use crate::sim::{
    max_padded_cells, packed_len, padded_cells, Counts, Neighborhood, Rule, MAX_DIMS, MAX_SIZE, MAX_SPECIES, MIN_DIMS,
};

/// Frames between full keyframes.
pub const KEY_EVERY: usize = 64;
/// File extension used for saved runs, without the dot.
pub const EXTENSION: &str = "rps6d";
const MAGIC: &[u8; 8] = b"RPS6DREC";
const VERSION: u32 = 1;
const SAMPLE_BYTES: u64 = 8 + 12 + 12;

/// Why a recording could not be read or shown.
#[derive(Debug)]
pub enum FrameError {
    /// The file system failed.
    Io(io::Error),
    /// The file is not a recording, or it is damaged.
    Corrupt(&'static str),
    /// Re-running a saved run gave a different frame (0 based) than the one that was saved.
    Diverged(usize),
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameError::Io(e) => write!(f, "{e}"),
            FrameError::Corrupt(why) => write!(f, "not a usable recording: {why}"),
            FrameError::Diverged(frame) => write!(
                f,
                "frame {} does not match what was saved; the run was made by a version or machine that steps differently",
                frame + 1
            ),
        }
    }
}

impl std::error::Error for FrameError {}

impl From<io::Error> for FrameError {
    fn from(e: io::Error) -> Self {
        FrameError::Io(e)
    }
}

/// The settings a run was made with.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    /// Number of species (3 for files of the older format).
    pub species: usize,
    /// Length of every axis.
    pub sizes: Vec<usize>,
    /// Whether the edges wrapped around.
    pub wrap: bool,
    /// Which cells are neighbors.
    pub neighborhood: Neighborhood,
    /// The update rule.
    pub rule: Rule,
}

impl Header {
    /// Bytes in one packed frame.
    pub fn packed_len(&self) -> usize {
        packed_len(self.sizes.iter().product(), self.species)
    }
}

/// What was measured at one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    /// Generation number of the frame.
    pub generation: u64,
    /// Cells of each species.
    pub counts: Counts,
    /// Largest region of each species, or [`UNMEASURED`].
    pub regions: Counts,
}

impl Sample {
    /// A sample with no region measurement.
    pub fn new(generation: u64, counts: Counts) -> Self {
        Sample { generation, counts, regions: [UNMEASURED; MAX_SPECIES] }
    }
}

fn xor(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.par_iter().zip(b.par_iter()).map(|(x, y)| x ^ y).collect()
}

fn xor_into(frame: &mut [u8], delta: &[u8]) {
    frame.par_iter_mut().zip(delta.par_iter()).for_each(|(f, d)| *f ^= d);
}

fn pack_delta(delta: &[u8]) -> Vec<u8> {
    lz4_flex::block::compress(delta)
}

fn unpack_delta(data: &[u8], len: usize) -> Result<Vec<u8>, FrameError> {
    let out = lz4_flex::block::decompress(data, len).map_err(|_| FrameError::Corrupt("a frame does not decompress"))?;
    if out.len() == len {
        Ok(out)
    } else {
        Err(FrameError::Corrupt("a frame has the wrong length"))
    }
}

/// A run: the settings and every recorded frame.
#[derive(Clone, Debug)]
pub struct Recording {
    header: Header,
    samples: Vec<Sample>,
    deltas: Vec<Vec<u8>>,
    keys: Vec<Vec<u8>>,
    tip: Vec<u8>,
    bytes: usize,
}

/// A position inside a [`Recording`] with the frame that goes with it.
#[derive(Clone, Debug, Default)]
pub struct Cursor {
    index: usize,
    frame: Vec<u8>,
    valid: bool,
}

impl Cursor {
    /// The packed frame at the current position.
    pub fn frame(&self) -> &[u8] {
        &self.frame
    }

    /// The frame number.
    pub fn index(&self) -> usize {
        self.index
    }
}

impl Recording {
    /// Starts an empty recording.
    pub fn new(header: Header) -> Self {
        let tip = vec![0; header.packed_len()];
        Recording { header, samples: Vec::new(), deltas: Vec::new(), keys: Vec::new(), tip, bytes: 0 }
    }

    /// The settings of the run.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Number of frames.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// True when no frame has been added.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// The measurements of every frame.
    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }

    /// Compressed size of the frames in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Adds a frame. `packed` must be [`Header::packed_len`] bytes.
    pub fn push(&mut self, sample: Sample, packed: &[u8]) {
        assert_eq!(packed.len(), self.tip.len(), "frame length does not match the header");
        let delta = pack_delta(&xor(&self.tip, packed));
        self.bytes += delta.len() + SAMPLE_BYTES as usize;
        if self.samples.len().is_multiple_of(KEY_EVERY) {
            let key = pack_delta(packed);
            self.bytes += key.len();
            self.keys.push(key);
        }
        self.deltas.push(delta);
        self.samples.push(sample);
        self.tip.copy_from_slice(packed);
    }

    /// Fills in the region measurement of the last frame.
    pub fn set_last_regions(&mut self, regions: Counts) {
        if let Some(s) = self.samples.last_mut() {
            s.regions = regions;
        }
    }

    /// Moves `cursor` to frame `target`, decoding as little as possible.
    pub fn seek(&self, cursor: &mut Cursor, target: usize) -> Result<(), FrameError> {
        if target >= self.len() {
            return Err(FrameError::Corrupt("frame number out of range"));
        }
        let len = self.header.packed_len();
        let near = cursor.valid && cursor.index.abs_diff(target) <= KEY_EVERY / 2 && cursor.frame.len() == len;
        if !near {
            let key = target / KEY_EVERY;
            cursor.frame = unpack_delta(&self.keys[key], len)?;
            cursor.index = key * KEY_EVERY;
            cursor.valid = false;
        }
        while cursor.index < target {
            cursor.index += 1;
            xor_into(&mut cursor.frame, &unpack_delta(&self.deltas[cursor.index], len)?);
        }
        while cursor.index > target {
            xor_into(&mut cursor.frame, &unpack_delta(&self.deltas[cursor.index], len)?);
            cursor.index -= 1;
        }
        cursor.valid = true;
        Ok(())
    }

    /// Writes the recording with every frame in it. The viewer saves with [`crate::replay::ReplayLog`]
    /// instead, which is far smaller; this older layout is still read by the viewer.
    pub fn write_to(&self, w: &mut impl Write) -> io::Result<()> {
        if self.header.species != 3 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the older format holds three species only"));
        }
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&[self.header.sizes.len() as u8])?;
        for &s in &self.header.sizes {
            w.write_all(&(s as u32).to_le_bytes())?;
        }
        w.write_all(&[self.header.wrap as u8])?;
        w.write_all(&[match self.header.neighborhood {
            Neighborhood::Faces => 0,
            Neighborhood::FacesAndEdges => 1,
            Neighborhood::All => 2,
        }])?;
        let (kind, win, threshold) = match self.header.rule {
            Rule::RandomNeighbor { win_chance } => (0u8, win_chance, 0u32),
            Rule::Threshold { min_neighbors } => (1u8, 0.0, min_neighbors),
        };
        w.write_all(&[kind])?;
        w.write_all(&win.to_le_bytes())?;
        w.write_all(&threshold.to_le_bytes())?;
        w.write_all(&(KEY_EVERY as u32).to_le_bytes())?;
        w.write_all(&(self.len() as u64).to_le_bytes())?;
        for s in &self.samples {
            w.write_all(&s.generation.to_le_bytes())?;
            for v in s.counts[..3].iter().chain(&s.regions[..3]) {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        for d in self.deltas.iter().chain(&self.keys) {
            w.write_all(&(d.len() as u32).to_le_bytes())?;
            w.write_all(d)?;
        }
        w.flush()
    }

    /// Reads a recording. `file_len` bounds every length in the file so a damaged file cannot
    /// make this allocate more than the file holds.
    pub fn read_from(r: &mut impl Read, file_len: u64) -> Result<Self, FrameError> {
        let left = std::cell::Cell::new(file_len);
        let take = |r: &mut dyn Read, n: u64| -> Result<Vec<u8>, FrameError> {
            if n > left.get() {
                return Err(FrameError::Corrupt("the file is shorter than it says"));
            }
            left.set(left.get() - n);
            let mut buf = vec![0u8; n as usize];
            r.read_exact(&mut buf)?;
            Ok(buf)
        };
        if take(r, 8)? != MAGIC {
            return Err(FrameError::Corrupt("wrong file type"));
        }
        let num = |b: &[u8]| -> u64 { b.iter().rev().fold(0, |a, &x| a << 8 | x as u64) };
        if num(&take(r, 4)?) != VERSION as u64 {
            return Err(FrameError::Corrupt("unknown version"));
        }
        let dims = take(r, 1)?[0] as usize;
        if !(MIN_DIMS..=MAX_DIMS).contains(&dims) {
            return Err(FrameError::Corrupt("bad dimension count"));
        }
        let mut sizes = Vec::new();
        for _ in 0..dims {
            let s = num(&take(r, 4)?) as usize;
            if s == 0 || s > MAX_SIZE {
                return Err(FrameError::Corrupt("bad size"));
            }
            sizes.push(s);
        }
        if sizes.iter().try_fold(1usize, |a, &s| a.checked_mul(s)).is_none()
            || padded_cells(&sizes) > max_padded_cells(3)
        {
            return Err(FrameError::Corrupt("the world is too large"));
        }
        let wrap = take(r, 1)?[0] != 0;
        let neighborhood = match take(r, 1)?[0] {
            0 => Neighborhood::Faces,
            1 => Neighborhood::FacesAndEdges,
            2 => Neighborhood::All,
            _ => return Err(FrameError::Corrupt("bad neighborhood")),
        };
        let kind = take(r, 1)?[0];
        let win = f32::from_bits(num(&take(r, 4)?) as u32);
        let threshold = num(&take(r, 4)?) as u32;
        let rule = match kind {
            0 if (0.0..=1.0).contains(&win) => Rule::RandomNeighbor { win_chance: win },
            1 if threshold >= 1 => Rule::Threshold { min_neighbors: threshold },
            _ => return Err(FrameError::Corrupt("bad rule")),
        };
        if num(&take(r, 4)?) != KEY_EVERY as u64 {
            return Err(FrameError::Corrupt("unsupported keyframe interval"));
        }
        let frames = num(&take(r, 8)?);
        if frames == 0 || frames.saturating_mul(SAMPLE_BYTES + 4) > left.get() {
            return Err(FrameError::Corrupt("bad frame count"));
        }
        let frames = frames as usize;
        let header = Header { species: 3, sizes, wrap, neighborhood, rule };
        let mut samples = Vec::with_capacity(frames);
        for _ in 0..frames {
            let b = take(r, SAMPLE_BYTES)?;
            let v = |i: usize| num(&b[8 + 4 * i..12 + 4 * i]) as u32;
            let mut sample = Sample::new(num(&b[..8]), [0; MAX_SPECIES]);
            sample.counts[..3].copy_from_slice(&[v(0), v(1), v(2)]);
            sample.regions[..3].copy_from_slice(&[v(3), v(4), v(5)]);
            samples.push(sample);
        }
        let chunk = |r: &mut dyn Read| -> Result<Vec<u8>, FrameError> {
            let n = num(&take(r, 4)?);
            take(r, n)
        };
        let mut deltas = Vec::with_capacity(frames);
        for _ in 0..frames {
            deltas.push(chunk(r)?);
        }
        let mut keys = Vec::new();
        for _ in 0..frames.div_ceil(KEY_EVERY) {
            keys.push(chunk(r)?);
        }
        let bytes = deltas.iter().chain(&keys).map(Vec::len).sum::<usize>() + frames * SAMPLE_BYTES as usize;
        let mut rec = Recording { tip: vec![0; header.packed_len()], header, samples, deltas, keys, bytes };
        let mut cursor = Cursor::default();
        rec.seek(&mut cursor, frames - 1)?;
        rec.tip.copy_from_slice(cursor.frame());
        Ok(rec)
    }
}

/// Past steps of a live world, newest last, so it can be stepped back.
#[derive(Clone, Debug)]
pub struct History {
    entries: VecDeque<(u64, Vec<u8>)>,
    bytes: usize,
    limit: usize,
}

impl History {
    /// An empty history that keeps at most `limit` compressed bytes.
    pub fn new(limit: usize) -> Self {
        History { entries: VecDeque::new(), bytes: 0, limit }
    }

    /// Changes the memory limit, dropping the oldest entries if needed.
    pub fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
        self.trim();
    }

    /// Number of steps that can be undone.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when there is nothing to undo.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Compressed size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    /// Remembers a change from `before` (generation `generation`) to `after`.
    pub fn push(&mut self, generation: u64, before: &[u8], after: &[u8]) {
        let delta = pack_delta(&xor(before, after));
        self.bytes += delta.len();
        self.entries.push_back((generation, delta));
        self.trim();
    }

    fn trim(&mut self) {
        while self.bytes > self.limit && self.entries.len() > 1 {
            if let Some((_, d)) = self.entries.pop_front() {
                self.bytes -= d.len();
            }
        }
    }

    /// Turns `current` into the frame before the latest change and returns that frame's
    /// generation. Returns `None` when there is nothing to undo.
    pub fn pop(&mut self, current: &mut [u8]) -> Option<u64> {
        let (generation, delta) = self.entries.pop_back()?;
        self.bytes -= delta.len();
        match unpack_delta(&delta, current.len()) {
            Ok(d) => {
                xor_into(current, &d);
                Some(generation)
            }
            Err(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> Header {
        Header {
            species: 3,
            sizes: vec![5, 4, 3],
            wrap: true,
            neighborhood: Neighborhood::All,
            rule: Rule::Threshold { min_neighbors: 4 },
        }
    }

    fn frame(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_mul(seed).wrapping_add(seed >> 1)).collect()
    }

    fn recording(n: usize) -> (Recording, Vec<Vec<u8>>) {
        let h = header();
        let len = h.packed_len();
        let mut rec = Recording::new(h);
        let frames: Vec<Vec<u8>> = (0..n).map(|i| frame(i as u8 + 1, len)).collect();
        for (i, f) in frames.iter().enumerate() {
            let mut s = Sample::new(i as u64 * 2, [0; MAX_SPECIES]);
            s.counts[..3].copy_from_slice(&[i as u32, 1, 2]);
            s.regions[..3].copy_from_slice(&[i as u32, 0, 7]);
            rec.push(s, f);
        }
        (rec, frames)
    }

    #[test]
    fn every_frame_can_be_reached_in_any_order() {
        let (rec, frames) = recording(150);
        let mut c = Cursor::default();
        for &t in &[0, 1, 2, 149, 70, 69, 71, 3, 140, 64, 63, 65, 0, 100] {
            rec.seek(&mut c, t).unwrap();
            assert_eq!(c.frame(), &frames[t][..], "frame {t}");
            assert_eq!(c.index(), t);
        }
        assert!(rec.seek(&mut c, 150).is_err());
    }

    #[test]
    fn save_and_open_gives_the_same_recording() {
        let (rec, frames) = recording(130);
        let mut bytes = Vec::new();
        rec.write_to(&mut bytes).unwrap();
        let back = Recording::read_from(&mut &bytes[..], bytes.len() as u64).unwrap();
        assert_eq!(back.header(), rec.header());
        assert_eq!(back.samples(), rec.samples());
        let mut c = Cursor::default();
        for t in [129, 0, 64, 100] {
            back.seek(&mut c, t).unwrap();
            assert_eq!(c.frame(), &frames[t][..]);
        }
    }

    #[test]
    fn damaged_files_are_rejected_not_trusted() {
        let (rec, _) = recording(70);
        let mut bytes = Vec::new();
        rec.write_to(&mut bytes).unwrap();
        for cut in [0, 5, 20, 60, bytes.len() / 2, bytes.len() - 1] {
            let part = &bytes[..cut];
            assert!(Recording::read_from(&mut &part[..], part.len() as u64).is_err(), "cut at {cut}");
        }
        let mut wrong = bytes.clone();
        wrong[0] = b'X';
        assert!(Recording::read_from(&mut &wrong[..], wrong.len() as u64).is_err());
        let mut huge = bytes.clone();
        huge[13..17].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Recording::read_from(&mut &huge[..], huge.len() as u64).is_err());
    }

    #[test]
    fn similar_frames_compress() {
        let mut rec = Recording::new(Header { sizes: vec![32, 32, 32], ..header() });
        let mut f = vec![0u8; 32 * 32 * 32 / 4];
        for i in 0..50 {
            f[i * 7] ^= 1;
            rec.push(Sample::new(i as u64, [0; MAX_SPECIES]), &f);
        }
        assert!(rec.bytes() < 50 * f.len() / 10, "{} bytes", rec.bytes());
    }

    #[test]
    fn history_steps_back_to_every_earlier_frame() {
        let mut h = History::new(1 << 20);
        let frames: Vec<Vec<u8>> = (1..=6).map(|i| frame(i, 40)).collect();
        for (i, w) in frames.windows(2).enumerate() {
            h.push(i as u64, &w[0], &w[1]);
        }
        let mut cur = frames[5].clone();
        for i in (0..5).rev() {
            assert_eq!(h.pop(&mut cur), Some(i as u64));
            assert_eq!(cur, frames[i]);
        }
        assert_eq!(h.pop(&mut cur), None);
        assert_eq!(h.bytes(), 0);
    }

    #[test]
    fn history_drops_the_oldest_when_over_its_limit() {
        let mut h = History::new(60);
        for i in 0..20u8 {
            h.push(i as u64, &frame(i + 1, 64), &frame(i + 2, 64));
        }
        assert!(h.len() < 20 && !h.is_empty());
        assert!(h.bytes() <= 60 || h.len() == 1);
    }
}
