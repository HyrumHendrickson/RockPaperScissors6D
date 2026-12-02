//! Compact saved runs.
//!
//! The simulation is deterministic: the cells, the generator state, the rule settings and the
//! sequence of things the user did fix every later frame, whatever the number of threads. So a
//! run is saved as that recipe instead of as frames:
//!
//! * the [`Setup`]: seed, world shape, rule, neighborhood, wrap, how often frames were taken, and
//!   the starting cells (omitted when the world is just the result of the seed);
//! * a list of [`Op`]s: runs of steps, edits, changes of settings, and a marker for every frame;
//! * per frame, the species counts and region sizes that the graphs show.
//!
//! A frame costs a few bytes whatever the size of the world. Opening a file re-runs the
//! simulation with a [`Replayer`] and checks the species counts of every frame against the saved
//! ones, so a file made by a version that steps differently is reported instead of shown wrongly.
//!
//! File layout (little endian): the magic `RPS6DRPL`, the version, the length of the payload
//! before compression, and the payload compressed with LZ4. The payload is made of variable
//! length integers: setup, optional start frame, ops, then the measurements, each stored as a
//! difference from the frame before. Version 1 files have three species and no species field.

use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

use crate::clusters::UNMEASURED;
use crate::frames::{FrameError, Header, Recording, Sample};
use crate::sim::{
    max_padded_cells, max_reach, packed_len, padded_cells, Counts, Neighborhood, Rule, World, MAX_DIMS, MAX_SIZE,
    MAX_SPECIES, MIN_DIMS, SPECIES_OPTIONS,
};

/// The first eight bytes of a file made by this module.
pub const MAGIC: &[u8; 8] = b"RPS6DRPL";
const VERSION: u32 = 5;
const FIXED_BYTES: u64 = 8 + 4 + 8;
/// Largest payload accepted, before compression.
const MAX_PAYLOAD: u64 = 1 << 30;
/// The most LZ4 can shrink data is about 255 to 1.
const MAX_RATIO: u64 = 255;
const MAX_VERSION_TEXT: u64 = 64;

/// Settings that change how a step works.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Whether the edges wrap around.
    pub wrap: bool,
    /// Which cells are neighbors.
    pub neighborhood: Neighborhood,
    /// The update rule.
    pub rule: Rule,
    /// Whether a world with an extinct species is randomized again.
    pub auto_reseed: bool,
    /// Side of the random squares used by Randomize and by automatic reseeds; 1 is single cells.
    pub block: usize,
    /// Whether several predators of a cell count together (only matters above three species).
    pub team: bool,
    /// How many species each species eats, `1..=max_reach(species)`.
    pub reach: usize,
}

/// What the cells were when the run began.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Start {
    /// The world is what `World::new` makes from the seed, so nothing needs to be stored.
    Seeded,
    /// The packed cells (2 bits each), for a world that had already been stepped or edited.
    Frame(Vec<u8>),
}

/// Everything needed to start a run again.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    /// Version of the program that made the file.
    pub app_version: String,
    /// When the recording started, in seconds since 1970.
    pub created: u64,
    /// Number of species.
    pub species: usize,
    /// Length of every axis.
    pub sizes: Vec<usize>,
    /// The seed the world was created or last randomized with.
    pub seed: u32,
    /// Generation of the first frame.
    pub generation: u64,
    /// State of the random generator at the first frame.
    pub rng: u32,
    /// Settings at the first frame.
    pub params: Params,
    /// A frame is kept every this many steps.
    pub record_every: u32,
    /// The largest regions were measured every this many steps, or 0 when they were not.
    pub regions_every: u32,
    /// The first frame.
    pub start: Start,
}

impl Setup {
    /// Describes the start of a run from `world`, which was created or randomized with `seed`.
    pub fn capture(
        world: &mut World,
        seed: u32,
        params: Params,
        record_every: u32,
        regions_every: u32,
        created: u64,
    ) -> Setup {
        let start = if is_fresh(world, seed) {
            Start::Seeded
        } else {
            let mut packed = Vec::new();
            world.pack(&mut packed);
            Start::Frame(packed)
        };
        Setup {
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            created,
            species: world.species(),
            sizes: world.sizes().to_vec(),
            seed,
            generation: world.generation(),
            rng: world.rng_state(),
            params,
            record_every,
            regions_every,
            start,
        }
    }

    /// The settings in the form a [`Recording`] keeps them.
    pub fn header(&self) -> Header {
        Header {
            species: self.species,
            sizes: self.sizes.clone(),
            wrap: self.params.wrap,
            neighborhood: self.params.neighborhood,
            rule: self.params.rule,
        }
    }

    fn cells(&self) -> usize {
        self.sizes.iter().product()
    }
}

/// True when `world` is exactly what `seed` produces, so the cells need not be saved.
fn is_fresh(world: &mut World, seed: u32) -> bool {
    if world.generation() != 0 {
        return false;
    }
    let Ok(mut probe) = World::with_blocks(world.sizes(), world.neighborhood(), seed, world.species(), world.block())
    else {
        return false;
    };
    if probe.rng_state() != world.rng_state() {
        return false;
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    probe.pack(&mut a);
    world.pack(&mut b);
    a == b
}

/// One thing that happened during a run.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// This many steps, each followed by the automatic reseed when a species died out.
    Steps(u32),
    /// A frame was kept here.
    Frame,
    /// Every cell of the box from `lo` to `hi` (inclusive) was set to `species`.
    Fill { lo: Vec<usize>, hi: Vec<usize>, species: u8 },
    /// The generator was seeded and the world randomized.
    Randomize(u32),
    /// The rule changed.
    Rule(Rule),
    /// The neighborhood changed.
    Neighborhood(Neighborhood),
    /// Wrap-around was switched.
    Wrap(bool),
    /// Automatic reseed was switched.
    AutoReseed(bool),
    /// The side of the random squares was changed.
    Block(usize),
    /// Predators were set to team up or not.
    Team(bool),
    /// The number of species each species eats was changed.
    Reach(usize),
}

impl Op {
    /// Does an edit ([`Op::Fill`] or [`Op::Randomize`]) to `world` and recounts it. Other ops do nothing.
    pub fn apply_edit(&self, world: &mut World) {
        match self {
            Op::Fill { lo, hi, species } => world.fill_box(lo, hi, *species),
            Op::Randomize(seed) => {
                world.reseed(*seed);
                world.randomize();
            }
            _ => return,
        }
        world.recount();
    }
}

/// What was measured at a frame, apart from the generation, which a replay works out itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Measured {
    counts: Counts,
    regions: Counts,
}

/// A run being recorded, or one that was read from a file.
#[derive(Clone, Debug)]
pub struct ReplayLog {
    setup: Setup,
    ops: Vec<Op>,
    measured: Vec<Measured>,
    params: Params,
    /// Rough size of what is held, for the memory limit.
    bytes: usize,
}

impl ReplayLog {
    /// Starts a log whose first frame is `first`.
    pub fn new(setup: Setup, first: &Sample) -> Self {
        let bytes = 64
            + match &setup.start {
                Start::Seeded => 0,
                Start::Frame(f) => f.len(),
            };
        let mut log = ReplayLog { params: setup.params, setup, ops: Vec::new(), measured: Vec::new(), bytes };
        log.push_frame(first);
        log
    }

    /// The start of the run.
    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// Number of frames.
    pub fn len(&self) -> usize {
        self.measured.len()
    }

    /// True when there is no frame, which cannot happen for a log made with [`ReplayLog::new`].
    pub fn is_empty(&self) -> bool {
        self.measured.is_empty()
    }

    /// Rough size in bytes, before compression.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// How many times the settings changed during the run.
    pub fn setting_changes(&self) -> usize {
        self.ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Op::Rule(_)
                        | Op::Neighborhood(_)
                        | Op::Wrap(_)
                        | Op::AutoReseed(_)
                        | Op::Block(_)
                        | Op::Team(_)
                        | Op::Reach(_)
                )
            })
            .count()
    }

    /// Notes one step of the world.
    pub fn push_step(&mut self) {
        match self.ops.last_mut() {
            Some(Op::Steps(n)) if *n < u32::MAX => *n += 1,
            _ => {
                self.ops.push(Op::Steps(1));
                self.bytes += 2;
            }
        }
    }

    /// Notes a frame. Call it after the step or edit that produced it.
    pub fn push_frame(&mut self, s: &Sample) {
        let n = self.setup.species;
        debug_assert_eq!(s.counts[..n].iter().map(|&c| c as usize).sum::<usize>(), self.setup.cells());
        // Entries past the species count mean nothing; keep them the same as after a round trip.
        let (mut counts, mut regions) = ([0; MAX_SPECIES], [UNMEASURED; MAX_SPECIES]);
        counts[..n].copy_from_slice(&s.counts[..n]);
        regions[..n].copy_from_slice(&s.regions[..n]);
        self.ops.push(Op::Frame);
        self.measured.push(Measured { counts, regions });
        self.bytes += 12;
    }

    /// Notes an edit. Only [`Op::Fill`] and [`Op::Randomize`] are edits. A fill that lies outside
    /// the world, or paints a species the world does not have, changed nothing, so it is not noted.
    pub fn push_edit(&mut self, op: Op) {
        debug_assert!(matches!(op, Op::Fill { .. } | Op::Randomize(_)));
        if let Op::Fill { lo, hi, species } = &op {
            let sizes = &self.setup.sizes;
            if *species as usize >= self.setup.species
                || lo.len() != sizes.len()
                || hi.len() != sizes.len()
                || (0..sizes.len()).any(|a| lo[a] > hi[a] || hi[a] >= sizes[a])
            {
                return;
            }
        }
        self.bytes += 8 + 2 * self.setup.sizes.len();
        self.ops.push(op);
    }

    /// Notes whichever settings differ from the last time. Call it before a step.
    pub fn sync_params(&mut self, now: Params) {
        let was = self.params;
        let mut changes = Vec::new();
        if now.rule != was.rule {
            changes.push(Op::Rule(now.rule));
        }
        if now.neighborhood != was.neighborhood {
            changes.push(Op::Neighborhood(now.neighborhood));
        }
        if now.wrap != was.wrap {
            changes.push(Op::Wrap(now.wrap));
        }
        if now.auto_reseed != was.auto_reseed {
            changes.push(Op::AutoReseed(now.auto_reseed));
        }
        if now.reach != was.reach {
            changes.push(Op::Reach(now.reach));
        }
        if now.team != was.team {
            changes.push(Op::Team(now.team));
        }
        if now.block != was.block {
            changes.push(Op::Block(now.block));
        }
        self.bytes += 6 * changes.len();
        self.ops.extend(changes);
        self.params = now;
    }

    /// Re-runs the whole log. Meant for tests and tools; the viewer uses a [`Replayer`] so that
    /// the window stays responsive.
    pub fn replay(&self) -> Result<Recording, FrameError> {
        let mut replayer = Replayer::new(self.clone())?;
        while replayer.advance(Duration::from_secs(3600), usize::MAX)? == Progress::Running {}
        Ok(replayer.finish())
    }

    // ---------- Writing ----------

    /// The whole file as bytes.
    pub fn encode(&self) -> Vec<u8> {
        let payload = self.payload();
        let packed = lz4_flex::block::compress(&payload);
        let mut out = Vec::with_capacity(packed.len() + FIXED_BYTES as usize);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&packed);
        out
    }

    /// Writes the file.
    pub fn write_to(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(&self.encode())?;
        w.flush()
    }

    fn payload(&self) -> Vec<u8> {
        let s = &self.setup;
        let mut o = Vec::new();
        put(&mut o, s.app_version.len() as u64);
        o.extend_from_slice(s.app_version.as_bytes());
        put(&mut o, s.created);
        o.push(s.sizes.len() as u8);
        for &n in &s.sizes {
            put(&mut o, n as u64);
        }
        o.push(s.species as u8);
        put(&mut o, s.seed as u64);
        put(&mut o, s.generation);
        put(&mut o, s.rng as u64);
        o.push(s.params.wrap as u8);
        o.push(match s.params.neighborhood {
            Neighborhood::Faces => 0,
            Neighborhood::FacesAndEdges => 1,
            Neighborhood::All => 2,
        });
        put_rule(&mut o, s.params.rule);
        o.push(s.params.auto_reseed as u8);
        put(&mut o, s.params.block as u64);
        o.push(s.params.team as u8);
        put(&mut o, s.params.reach as u64);
        put(&mut o, s.record_every as u64);
        put(&mut o, s.regions_every as u64);
        put(&mut o, self.len() as u64);
        match &s.start {
            Start::Seeded => o.push(0),
            Start::Frame(f) => {
                o.push(1);
                put(&mut o, f.len() as u64);
                o.extend_from_slice(f);
            }
        }

        let mut ops = Vec::new();
        for op in &self.ops {
            match op {
                Op::Steps(n) => {
                    ops.push(0);
                    put(&mut ops, *n as u64);
                }
                Op::Frame => ops.push(1),
                Op::Fill { lo, hi, species } => {
                    ops.push(2);
                    ops.push(*species);
                    for (&a, &b) in lo.iter().zip(hi) {
                        put(&mut ops, a as u64);
                        put(&mut ops, b as u64);
                    }
                }
                Op::Randomize(seed) => {
                    ops.push(3);
                    put(&mut ops, *seed as u64);
                }
                Op::Rule(rule) => {
                    ops.push(4);
                    put_rule(&mut ops, *rule);
                }
                Op::Neighborhood(n) => {
                    ops.push(5);
                    ops.push(match n {
                        Neighborhood::Faces => 0,
                        Neighborhood::FacesAndEdges => 1,
                        Neighborhood::All => 2,
                    });
                }
                Op::Wrap(w) => {
                    ops.push(6);
                    ops.push(*w as u8);
                }
                Op::AutoReseed(a) => {
                    ops.push(7);
                    ops.push(*a as u8);
                }
                Op::Reach(r) => {
                    ops.push(10);
                    put(&mut ops, *r as u64);
                }
                Op::Team(t) => {
                    ops.push(9);
                    ops.push(*t as u8);
                }
                Op::Block(b) => {
                    ops.push(8);
                    put(&mut ops, *b as u64);
                }
            }
        }
        put(&mut o, ops.len() as u64);
        o.extend_from_slice(&ops);

        // The last count follows from the others. Everything is a difference from the frame before.
        let n = s.species;
        let (mut counts, mut regions) = (vec![0i64; n - 1], vec![0u64; n]);
        for m in &self.measured {
            for (last, &now) in counts.iter_mut().zip(&m.counts) {
                put(&mut o, zigzag(now as i64 - *last));
                *last = now as i64;
            }
            for (last, &now) in regions.iter_mut().zip(&m.regions) {
                let e = if now == UNMEASURED { 0 } else { now as u64 + 1 };
                put(&mut o, zigzag(e as i64 - *last as i64));
                *last = e;
            }
        }
        o
    }

    // ---------- Reading ----------

    /// Reads a file. `file_len` bounds every length in it, so a damaged file cannot make this
    /// allocate more than the file can account for.
    pub fn read_from(r: &mut impl Read, file_len: u64) -> Result<Self, FrameError> {
        if file_len < FIXED_BYTES {
            return Err(FrameError::Corrupt("the file is too short"));
        }
        let mut bytes = Vec::new();
        r.take(file_len).read_to_end(&mut bytes)?;
        Self::decode(&bytes)
    }

    /// Reads a file that is already in memory.
    pub fn decode(bytes: &[u8]) -> Result<Self, FrameError> {
        if bytes.len() < FIXED_BYTES as usize || &bytes[..8] != MAGIC {
            return Err(FrameError::Corrupt("wrong file type"));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes"));
        if !(1..=VERSION).contains(&version) {
            return Err(FrameError::Corrupt("unknown version"));
        }
        let raw = u64::from_le_bytes(bytes[12..20].try_into().expect("eight bytes"));
        let packed = &bytes[FIXED_BYTES as usize..];
        if raw > MAX_PAYLOAD || raw > (packed.len() as u64).saturating_mul(MAX_RATIO).saturating_add(64) {
            return Err(FrameError::Corrupt("the file claims more data than it holds"));
        }
        let payload = lz4_flex::block::decompress(packed, raw as usize)
            .map_err(|_| FrameError::Corrupt("the data does not decompress"))?;
        if payload.len() as u64 != raw {
            return Err(FrameError::Corrupt("the data has the wrong length"));
        }
        Self::parse(&payload, version)
    }

    fn parse(payload: &[u8], version: u32) -> Result<Self, FrameError> {
        let mut c = Cursor { bytes: payload, at: 0 };
        let text = c.varint()?;
        if text > MAX_VERSION_TEXT {
            return Err(FrameError::Corrupt("bad version text"));
        }
        let app_version = String::from_utf8_lossy(c.take(text as usize)?).into_owned();
        let created = c.varint()?;
        let dims = c.byte()? as usize;
        if !(MIN_DIMS..=MAX_DIMS).contains(&dims) {
            return Err(FrameError::Corrupt("bad dimension count"));
        }
        let mut sizes = Vec::new();
        for _ in 0..dims {
            let n = c.varint()?;
            if n == 0 || n > MAX_SIZE as u64 {
                return Err(FrameError::Corrupt("bad size"));
            }
            sizes.push(n as usize);
        }
        let species = if version >= 2 { c.byte()? as usize } else { 3 };
        if !SPECIES_OPTIONS.contains(&species) {
            return Err(FrameError::Corrupt("bad species count"));
        }
        if sizes.iter().try_fold(1usize, |a, &s| a.checked_mul(s)).is_none()
            || padded_cells(&sizes) > max_padded_cells(species)
        {
            return Err(FrameError::Corrupt("the world is too large"));
        }
        let seed = c.u32()?;
        let generation = c.varint()?;
        let rng = c.u32()?;
        let wrap = c.flag()?;
        let neighborhood = c.neighborhood()?;
        let rule = c.rule()?;
        let auto_reseed = c.flag()?;
        let block = if version >= 3 { c.varint()? } else { 1 };
        if !(1..=MAX_SIZE as u64).contains(&block) {
            return Err(FrameError::Corrupt("the random square size is out of range"));
        }
        let block = block as usize;
        let team = if version >= 4 { c.flag()? } else { true };
        let reach = if version >= 5 { c.varint()? } else { max_reach(species) as u64 };
        if !(1..=max_reach(species) as u64).contains(&reach) {
            return Err(FrameError::Corrupt("the number of species eaten is out of range"));
        }
        let reach = reach as usize;
        let record_every = c.u32()?;
        let regions_every = c.u32()?;
        let frames = c.varint()?;
        let cells: usize = sizes.iter().product();
        let start = match c.byte()? {
            0 => Start::Seeded,
            1 => {
                let n = c.varint()?;
                if n != packed_len(cells, species) as u64 {
                    return Err(FrameError::Corrupt("the start frame has the wrong length"));
                }
                Start::Frame(c.take(n as usize)?.to_vec())
            }
            _ => return Err(FrameError::Corrupt("bad start")),
        };
        let setup = Setup {
            app_version,
            created,
            species,
            sizes,
            seed,
            generation,
            rng,
            params: Params { wrap, neighborhood, rule, auto_reseed, block, team, reach },
            record_every,
            regions_every,
            start,
        };

        let ops_len = c.varint()?;
        let mut o =
            Cursor { bytes: c.take(usize::try_from(ops_len).map_err(|_| FrameError::Corrupt("bad length"))?)?, at: 0 };
        let mut ops = Vec::new();
        let mut seen_frames = 0u64;
        while o.at < o.bytes.len() {
            let op = match o.byte()? {
                0 => Op::Steps(o.u32()?),
                1 => {
                    seen_frames += 1;
                    Op::Frame
                }
                2 => {
                    let species = o.byte()?;
                    if species as usize >= setup.species {
                        return Err(FrameError::Corrupt("bad species"));
                    }
                    let (mut lo, mut hi) = (Vec::new(), Vec::new());
                    for &n in &setup.sizes {
                        let (a, b) = (o.varint()?, o.varint()?);
                        if a > b || b >= n as u64 {
                            return Err(FrameError::Corrupt("a fill is outside the world"));
                        }
                        lo.push(a as usize);
                        hi.push(b as usize);
                    }
                    Op::Fill { lo, hi, species }
                }
                3 => Op::Randomize(o.u32()?),
                4 => Op::Rule(o.rule()?),
                5 => Op::Neighborhood(o.neighborhood()?),
                6 => Op::Wrap(o.flag()?),
                7 => Op::AutoReseed(o.flag()?),
                9 => Op::Team(o.flag()?),
                10 => {
                    let r = o.varint()?;
                    if !(1..=max_reach(setup.species) as u64).contains(&r) {
                        return Err(FrameError::Corrupt("the number of species eaten is out of range"));
                    }
                    Op::Reach(r as usize)
                }
                8 => {
                    let b = o.varint()?;
                    if !(1..=MAX_SIZE as u64).contains(&b) {
                        return Err(FrameError::Corrupt("the random square size is out of range"));
                    }
                    Op::Block(b as usize)
                }
                _ => return Err(FrameError::Corrupt("unknown step in the log")),
            };
            ops.push(op);
        }
        if frames == 0 || seen_frames != frames {
            return Err(FrameError::Corrupt("the frame count does not match"));
        }

        let mut measured = Vec::with_capacity(frames as usize);
        let n = species;
        let (mut counts, mut regions) = (vec![0i64; n - 1], vec![0u64; n]);
        for _ in 0..frames {
            for v in &mut counts {
                *v = v.checked_add(unzigzag(c.varint()?)).ok_or(FrameError::Corrupt("a count is out of range"))?;
            }
            let last = cells as i64 - counts.iter().sum::<i64>();
            if counts.iter().any(|&v| v < 0) || last < 0 {
                return Err(FrameError::Corrupt("the counts do not add up"));
            }
            let mut m = Measured { counts: [0; MAX_SPECIES], regions: [UNMEASURED; MAX_SPECIES] };
            for (i, &v) in counts.iter().chain(&[last]).enumerate() {
                m.counts[i] = v as u32;
            }
            for (i, region) in regions.iter_mut().enumerate().take(n) {
                let e = (*region as i64).checked_add(unzigzag(c.varint()?)).unwrap_or(-1);
                if !(0..=u32::MAX as i64).contains(&e) {
                    return Err(FrameError::Corrupt("a region size is out of range"));
                }
                *region = e as u64;
                if e != 0 {
                    m.regions[i] = (e - 1) as u32;
                }
            }
            measured.push(m);
        }
        let bytes = payload.len();
        Ok(ReplayLog { params: setup.params, setup, ops, measured, bytes })
    }
}

fn put(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_rule(out: &mut Vec<u8>, rule: Rule) {
    match rule {
        Rule::RandomNeighbor { win_chance } => {
            out.push(0);
            put(out, win_chance.to_bits() as u64);
        }
        Rule::Threshold { min_neighbors } => {
            out.push(1);
            put(out, min_neighbors as u64);
        }
    }
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzigzag(v: u64) -> i64 {
    (v >> 1) as i64 ^ -((v & 1) as i64)
}

/// Reads the numbers back, refusing to go past the end.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn byte(&mut self) -> Result<u8, FrameError> {
        let b = *self.bytes.get(self.at).ok_or(FrameError::Corrupt("the file ends too soon"))?;
        self.at += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], FrameError> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or(FrameError::Corrupt("the file ends too soon"))?;
        let part = &self.bytes[self.at..end];
        self.at = end;
        Ok(part)
    }

    fn varint(&mut self) -> Result<u64, FrameError> {
        let (mut v, mut shift) = (0u64, 0u32);
        loop {
            let b = self.byte()?;
            if shift >= 64 || (shift == 63 && b > 1) {
                return Err(FrameError::Corrupt("a number is too large"));
            }
            v |= ((b & 0x7F) as u64) << shift;
            if b < 0x80 {
                return Ok(v);
            }
            shift += 7;
        }
    }

    fn u32(&mut self) -> Result<u32, FrameError> {
        u32::try_from(self.varint()?).map_err(|_| FrameError::Corrupt("a number is too large"))
    }

    fn flag(&mut self) -> Result<bool, FrameError> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(FrameError::Corrupt("bad flag")),
        }
    }

    fn neighborhood(&mut self) -> Result<Neighborhood, FrameError> {
        match self.byte()? {
            0 => Ok(Neighborhood::Faces),
            1 => Ok(Neighborhood::FacesAndEdges),
            2 => Ok(Neighborhood::All),
            _ => Err(FrameError::Corrupt("bad neighborhood")),
        }
    }

    fn rule(&mut self) -> Result<Rule, FrameError> {
        match self.byte()? {
            0 => {
                let win = f32::from_bits(self.u32()?);
                if !(0.0..=1.0).contains(&win) {
                    return Err(FrameError::Corrupt("bad rule"));
                }
                Ok(Rule::RandomNeighbor { win_chance: win })
            }
            1 => match self.u32()? {
                0 => Err(FrameError::Corrupt("bad rule")),
                n => Ok(Rule::Threshold { min_neighbors: n }),
            },
            _ => Err(FrameError::Corrupt("bad rule")),
        }
    }
}

/// How far a [`Replayer`] got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// There is more to do; call [`Replayer::advance`] again.
    Running,
    /// Every frame has been rebuilt.
    Done,
    /// The frames rebuilt so far reached the byte limit, and the rest was left out.
    Full,
}

/// Rebuilds the frames of a [`ReplayLog`] a little at a time.
pub struct Replayer {
    log: ReplayLog,
    world: World,
    params: Params,
    at: usize,
    steps_left: u32,
    frame: usize,
    out: Recording,
    packed: Vec<u8>,
}

impl Replayer {
    /// Sets up the starting world of `log`.
    pub fn new(log: ReplayLog) -> Result<Self, FrameError> {
        let s = &log.setup;
        let mut world = World::with_blocks(&s.sizes, s.params.neighborhood, s.seed, s.species, s.params.block)
            .map_err(|_| FrameError::Corrupt("the world in this file cannot be created"))?;
        world.set_wrap(s.params.wrap);
        world.set_block(s.params.block);
        world.set_team(s.params.team);
        world.set_reach(s.params.reach);
        match &s.start {
            Start::Seeded => {
                if s.generation != 0 {
                    return Err(FrameError::Corrupt("a seeded start must be at generation 0"));
                }
            }
            Start::Frame(cells) => {
                if !world.unpack(cells) {
                    return Err(FrameError::Corrupt("the start frame does not fit the world"));
                }
                world.set_generation(s.generation);
                world.set_rng_state(s.rng);
            }
        }
        let out = Recording::new(s.header());
        let params = s.params;
        Ok(Replayer { log, world, params, at: 0, steps_left: 0, frame: 0, out, packed: Vec::new() })
    }

    /// Frames rebuilt so far.
    pub fn frames_done(&self) -> usize {
        self.frame
    }

    /// Frames in the log.
    pub fn frames_total(&self) -> usize {
        self.log.len()
    }

    /// The log being replayed.
    pub fn log(&self) -> &ReplayLog {
        &self.log
    }

    /// Works for about `budget`, then reports how far it got. Stops with [`Progress::Full`] once the
    /// rebuilt frames take more than `byte_limit` bytes. An error means the file is damaged or was
    /// made by a version that steps differently.
    pub fn advance(&mut self, budget: Duration, byte_limit: usize) -> Result<Progress, FrameError> {
        let deadline = Instant::now() + budget;
        let Replayer { log, world, params, at, steps_left, frame, out, packed } = self;
        loop {
            if *steps_left > 0 {
                let extinct = world.step(params.rule);
                if extinct && params.auto_reseed {
                    world.randomize();
                }
                *steps_left -= 1;
            } else {
                let Some(op) = log.ops.get(*at) else { return Ok(Progress::Done) };
                *at += 1;
                match op {
                    Op::Steps(n) => *steps_left = *n,
                    Op::Frame => {
                        let saved = log.measured[*frame];
                        let counts = world.counts();
                        if counts != saved.counts {
                            return Err(FrameError::Diverged(*frame));
                        }
                        world.pack(packed);
                        out.push(Sample { generation: world.generation(), counts, regions: saved.regions }, packed);
                        *frame += 1;
                        if out.bytes() > byte_limit {
                            return Ok(Progress::Full);
                        }
                    }
                    Op::Fill { .. } | Op::Randomize(_) => op.apply_edit(world),
                    Op::Rule(rule) => params.rule = *rule,
                    Op::Neighborhood(n) => {
                        params.neighborhood = *n;
                        world.set_neighborhood(*n);
                    }
                    Op::Wrap(w) => {
                        params.wrap = *w;
                        world.set_wrap(*w);
                    }
                    Op::AutoReseed(a) => params.auto_reseed = *a,
                    Op::Reach(r) => {
                        params.reach = *r;
                        world.set_reach(*r);
                    }
                    Op::Team(t) => {
                        params.team = *t;
                        world.set_team(*t);
                    }
                    Op::Block(b) => {
                        params.block = *b;
                        world.set_block(*b);
                    }
                }
            }
            if Instant::now() >= deadline {
                return Ok(Progress::Running);
            }
        }
    }

    /// The frames rebuilt so far.
    pub fn finish(self) -> Recording {
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Cursor as FrameCursor;

    fn sample(world: &World) -> Sample {
        Sample::new(world.generation(), world.counts())
    }

    fn params(rule: Rule) -> Params {
        Params { wrap: true, neighborhood: Neighborhood::All, rule, auto_reseed: true, block: 1, team: true, reach: 1 }
    }

    /// A live world and its log, driven the way the viewer drives them.
    struct Live {
        world: World,
        log: ReplayLog,
        truth: Vec<(Vec<u8>, u64)>,
        params: Params,
        reseeds: usize,
    }

    impl Live {
        fn new(sizes: &[usize], seed: u32, params: Params, warm_up: usize) -> Self {
            Self::with_species(sizes, seed, params, warm_up, 3)
        }

        fn with_species(sizes: &[usize], seed: u32, params: Params, warm_up: usize, species: usize) -> Self {
            let mut world = World::with_blocks(sizes, params.neighborhood, seed, species, params.block).unwrap();
            world.set_wrap(params.wrap);
            world.set_block(params.block);
            world.set_team(params.team);
            world.set_reach(params.reach);
            for _ in 0..warm_up {
                world.step(params.rule);
            }
            let setup = Setup::capture(&mut world, seed, params, 1, 0, 1_700_000_000);
            let log = ReplayLog::new(setup, &sample(&world));
            let mut live = Live { world, log, truth: Vec::new(), params, reseeds: 0 };
            live.keep();
            live
        }

        fn keep(&mut self) {
            let mut packed = Vec::new();
            self.world.pack(&mut packed);
            self.truth.push((packed, self.world.generation()));
        }

        fn step(&mut self, frame: bool) {
            self.log.sync_params(self.params);
            self.world.set_neighborhood(self.params.neighborhood);
            self.world.set_wrap(self.params.wrap);
            self.world.set_block(self.params.block);
            self.world.set_team(self.params.team);
            self.world.set_reach(self.params.reach);
            if self.world.step(self.params.rule) && self.params.auto_reseed {
                self.world.randomize();
                self.reseeds += 1;
            }
            self.log.push_step();
            if frame {
                self.log.push_frame(&sample(&self.world));
                self.keep();
            }
        }

        fn edit(&mut self, op: Op) {
            op.apply_edit(&mut self.world);
            self.log.push_edit(op);
            self.log.push_frame(&sample(&self.world));
            self.keep();
        }

        fn check(&self, rec: &Recording) {
            assert_eq!(rec.len(), self.truth.len());
            let mut c = FrameCursor::default();
            for (i, (cells, generation)) in self.truth.iter().enumerate() {
                rec.seek(&mut c, i).unwrap();
                assert_eq!(c.frame(), &cells[..], "frame {i}");
                assert_eq!(rec.samples()[i].generation, *generation, "generation {i}");
            }
        }
    }

    #[test]
    fn a_fresh_world_needs_no_stored_cells() {
        let live = Live::new(&[6, 5, 4, 3], 99, params(Rule::Threshold { min_neighbors: 40 }), 0);
        assert_eq!(live.log.setup().start, Start::Seeded);
        let stepped = Live::new(&[6, 5, 4, 3], 99, params(Rule::Threshold { min_neighbors: 40 }), 3);
        assert!(matches!(stepped.log.setup().start, Start::Frame(_)));
        assert_eq!(stepped.log.setup().generation, 3);
    }

    #[test]
    fn a_replay_gives_back_every_frame_through_edits_and_changed_settings() {
        for warm_up in [0, 4] {
            let mut live = Live::new(&[7, 6, 5, 4], 4242, params(Rule::RandomNeighbor { win_chance: 0.5 }), warm_up);
            for i in 0..40 {
                match i {
                    8 => live.params.rule = Rule::Threshold { min_neighbors: 30 },
                    14 => live.edit(Op::Fill { lo: vec![1, 1, 0, 0], hi: vec![4, 3, 2, 3], species: 2 }),
                    18 => live.params.neighborhood = Neighborhood::FacesAndEdges,
                    22 => live.edit(Op::Randomize(777)),
                    26 => live.params.wrap = false,
                    30 => live.params.rule = Rule::RandomNeighbor { win_chance: 0.9 },
                    _ => {}
                }
                live.step(i % 3 == 0);
            }
            assert!(live.log.setting_changes() >= 4);
            live.check(&live.log.replay().unwrap());
        }
    }

    #[test]
    fn more_colors_replay_through_edits_and_a_file() {
        for species in [4usize, 5, 8, 11] {
            for warm_up in [0, 3] {
                let mut live = Live::with_species(
                    &[6, 5, 4, 3],
                    808,
                    params(Rule::RandomNeighbor { win_chance: 0.6 }),
                    warm_up,
                    species,
                );
                assert_eq!(live.log.setup().species, species);
                for i in 0..30 {
                    match i {
                        6 => live.params.rule = Rule::Threshold { min_neighbors: 25 },
                        10 => live.edit(Op::Fill {
                            lo: vec![0, 0, 0, 0],
                            hi: vec![2, 2, 1, 1],
                            species: species as u8 - 1,
                        }),
                        14 => live.edit(Op::Randomize(31)),
                        18 => live.params.team = false,
                        20 => live.params.reach = max_reach(species).min(2),
                        27 => live.params.reach = 1,
                        24 => live.params.team = true,
                        _ => {}
                    }
                    live.step(i % 2 == 0);
                }
                live.check(&live.log.replay().unwrap());

                let mut bytes = Vec::new();
                live.log.write_to(&mut bytes).unwrap();
                let back = ReplayLog::read_from(&mut &bytes[..], bytes.len() as u64).unwrap();
                assert_eq!(back.setup().species, species);
                live.check(&back.replay().unwrap());
            }
        }
    }

    #[test]
    fn a_fill_with_a_species_beyond_the_count_is_ignored() {
        let mut live = Live::with_species(&[5, 4, 3], 1, params(Rule::Threshold { min_neighbors: 9 }), 0, 5);
        let ops = live.log.bytes();
        live.log.push_edit(Op::Fill { lo: vec![0, 0, 0], hi: vec![1, 1, 1], species: 5 });
        assert_eq!(live.log.bytes(), ops);
    }

    #[test]
    fn random_squares_replay_through_a_changed_size_edits_reseeds_and_a_file() {
        for species in [3usize, 5] {
            let mut p = params(Rule::RandomNeighbor { win_chance: 1.0 });
            p.block = 2;
            let mut live = Live::with_species(&[5, 4, 4], 21, p, 0, species);
            assert_eq!(live.log.setup().start, Start::Seeded);
            for i in 0..60 {
                match i {
                    10 => live.params.block = 3,
                    20 => {
                        live.params.block = 4;
                        live.world.set_block(4);
                        live.log.sync_params(live.params);
                        live.edit(Op::Randomize(5));
                    }
                    40 => live.params.block = 1,
                    _ => {}
                }
                live.step(true);
            }
            assert!(live.reseeds > 0, "the test needs at least one reseed");
            live.check(&live.log.replay().unwrap());
            let mut bytes = Vec::new();
            live.log.write_to(&mut bytes).unwrap();
            let back = ReplayLog::read_from(&mut &bytes[..], bytes.len() as u64).unwrap();
            assert_eq!(back.setup().params.block, 2);
            live.check(&back.replay().unwrap());
        }
    }

    #[test]
    fn a_world_made_of_squares_is_not_called_fresh_with_the_wrong_size() {
        let mut p = params(Rule::Threshold { min_neighbors: 9 });
        p.block = 3;
        let live = Live::new(&[6, 6, 6], 4, p, 0);
        assert_eq!(live.log.setup().start, Start::Seeded);
        // The same world seen as single cells is not what this seed makes.
        let mut world = World::with_blocks(&[6, 6, 6], Neighborhood::All, 4, 3, 3).unwrap();
        world.set_block(1);
        let setup = Setup::capture(&mut world, 4, params(Rule::Threshold { min_neighbors: 9 }), 1, 0, 0);
        assert!(matches!(setup.start, Start::Frame(_)));
    }

    #[test]
    fn automatic_reseeds_replay_exactly() {
        // A tiny world with a fast rule dies out over and over.
        let mut live = Live::new(&[3, 3, 3], 5, params(Rule::RandomNeighbor { win_chance: 1.0 }), 0);
        for _ in 0..80 {
            live.step(true);
        }
        assert!(live.reseeds > 0, "the test needs at least one reseed");
        live.check(&live.log.replay().unwrap());

        // The same run with reseeding switched off part way.
        let mut live = Live::new(&[3, 3, 3], 5, params(Rule::RandomNeighbor { win_chance: 1.0 }), 0);
        for i in 0..80 {
            live.params.auto_reseed = i < 20;
            live.step(true);
        }
        live.check(&live.log.replay().unwrap());
    }

    #[test]
    fn a_saved_file_reads_back_the_same_log() {
        let mut live = Live::new(&[7, 6, 5, 4], 31337, params(Rule::RandomNeighbor { win_chance: 0.25 }), 2);
        for i in 0..30 {
            if i == 10 {
                live.edit(Op::Fill { lo: vec![0; 4], hi: vec![6, 5, 4, 3], species: 1 });
            }
            live.step(i % 2 == 0);
        }
        let bytes = live.log.encode();
        let back = ReplayLog::read_from(&mut &bytes[..], bytes.len() as u64).unwrap();
        assert_eq!(back.setup(), live.log.setup());
        assert_eq!(back.ops, live.log.ops);
        assert_eq!(back.measured, live.log.measured);
        live.check(&back.replay().unwrap());
    }

    #[test]
    fn measured_regions_survive_the_file() {
        let mut live = Live::new(&[4, 4, 4], 8, params(Rule::Threshold { min_neighbors: 9 }), 0);
        for i in 0..6u32 {
            live.log.sync_params(live.params);
            live.world.step(live.params.rule);
            live.log.push_step();
            let mut s = sample(&live.world);
            s.regions = [UNMEASURED; MAX_SPECIES];
            if i % 2 == 0 {
                s.regions[..3].copy_from_slice(&[i, 1 + i, u32::MAX - 1]);
            }
            live.log.push_frame(&s);
        }
        let back = ReplayLog::decode(&live.log.encode()).unwrap();
        assert_eq!(back.measured, live.log.measured);
        assert_eq!(back.measured[1].regions[..3], [0, 1, u32::MAX - 1]);
        assert_eq!(back.measured[2].regions, [UNMEASURED; MAX_SPECIES]);
    }

    #[test]
    fn a_long_run_is_tiny() {
        // The default 4D world, 300 frames: the older format took about 1.5 MB for this.
        let mut live = Live::new(&[16, 16, 16, 8], 1234567, params(Rule::RandomNeighbor { win_chance: 0.5 }), 0);
        for _ in 0..300 {
            live.step(true);
        }
        let bytes = live.log.encode();
        assert!(bytes.len() < 4000, "{} bytes", bytes.len());
    }

    #[test]
    fn a_different_simulation_is_noticed() {
        let mut live = Live::new(&[5, 5, 5], 11, params(Rule::Threshold { min_neighbors: 9 }), 0);
        for _ in 0..5 {
            live.step(true);
        }
        let mut log = live.log.clone();
        // Pretend the run used another rule than the one it recorded.
        log.setup.params.rule = Rule::Threshold { min_neighbors: 2 };
        assert!(matches!(log.replay(), Err(FrameError::Diverged(_))));
    }

    #[test]
    fn replay_stops_at_the_byte_limit_and_keeps_what_it_has() {
        let mut live = Live::new(&[8, 8, 8], 3, params(Rule::RandomNeighbor { win_chance: 0.5 }), 0);
        for _ in 0..50 {
            live.step(true);
        }
        let mut r = Replayer::new(live.log.clone()).unwrap();
        let end = loop {
            match r.advance(Duration::from_secs(10), 300).unwrap() {
                Progress::Running => {}
                other => break other,
            }
        };
        assert_eq!(end, Progress::Full);
        assert!(r.frames_done() >= 1 && r.frames_done() < 51);
        let done = r.frames_done();
        assert_eq!(r.finish().len(), done);
    }

    #[test]
    fn damaged_files_are_rejected_not_trusted() {
        let mut live = Live::new(&[5, 4, 3], 21, params(Rule::Threshold { min_neighbors: 4 }), 3);
        for _ in 0..20 {
            live.step(true);
        }
        let bytes = live.log.encode();
        for cut in [0, 5, 19, 20, 25, bytes.len() / 2, bytes.len() - 1] {
            assert!(ReplayLog::decode(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        let mut wrong = bytes.clone();
        wrong[0] = b'X';
        assert!(ReplayLog::decode(&wrong).is_err());
        let mut version = bytes.clone();
        version[8] = 9;
        assert!(ReplayLog::decode(&version).is_err());
        // A claimed payload far bigger than the file could hold must not be allocated.
        let mut huge = bytes.clone();
        huge[12..20].copy_from_slice(&(1u64 << 29).to_le_bytes());
        assert!(ReplayLog::decode(&huge).is_err());
        // Flipping bytes anywhere must give an error or a log, never a panic.
        for i in 20..bytes.len() {
            let mut b = bytes.clone();
            b[i] ^= 0x55;
            if let Ok(log) = ReplayLog::decode(&b) {
                let _ = log.replay();
            }
        }
    }

    #[test]
    fn the_older_file_type_is_not_mistaken_for_this_one() {
        let mut old = b"RPS6DREC".to_vec();
        old.extend_from_slice(&[0; 40]);
        assert!(ReplayLog::decode(&old).is_err());
    }
}
