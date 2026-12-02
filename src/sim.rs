//! The N-dimensional rock-paper-scissors cellular automaton.
//!
//! The world is a box of `d` dimensions (3 to 6), each with its own size, and every axis wraps
//! around. With three species each cell is rock (0), paper (1) or scissors (2); paper covers rock,
//! scissors cut paper and rock crushes scissors, so the predator of species `s` is `(s + 1) % 3`.
//!
//! A world can have 3 to 11 species. Species `s` is beaten by each of the next `reach` species,
//! `s + 1` up to `s + reach`, counting around the cycle, and beats the same number of species before
//! it; the others ignore it. The reach is at most `(n - 1) / 2`, since more would make two species
//! beat each other. Three species is the special case with one predator.
//!
//! # Storage
//!
//! Every axis is stored with a one-cell border that mirrors the opposite face. A neighbor lookup
//! is then a plain index offset, and the wrap-around is paid for once per step in
//! [`World::step`] instead of once per neighbor. With wrap-around off the border holds a wall value instead.

use std::fmt;
use std::sync::Arc;

mod kernel;

/// Smallest number of dimensions a world can have.
pub const MIN_DIMS: usize = 3;
/// Largest number of dimensions a world can have.
pub const MAX_DIMS: usize = 6;
/// Largest size of any single dimension.
pub const MAX_SIZE: usize = 512;
/// Upper bound on the padded cell count, which keeps memory use and step time sane.
pub const MAX_PADDED_CELLS: usize = 128_000_000;
/// Largest number of species a world can have.
pub const MAX_SPECIES: usize = 11;
/// The numbers of species a world can have.
pub const SPECIES_OPTIONS: [usize; 9] = [3, 4, 5, 6, 7, 8, 9, 10, 11];
/// How many cells hold each species. Entries from the species count on are 0.
pub type Counts = [u32; MAX_SPECIES];
/// Border value used when wrap-around is off. It is not a species, so it never beats anything.
const WALL: u8 = 255;

/// The most species each species can eat in a world of `species` species, which is also the most
/// that eat it. With more, two species would eat each other: 1 for 3 and 4 species, 2 for 5 and 6,
/// 3 for 7 and 8, up to 5 for 11.
pub fn max_reach(species: usize) -> usize {
    species.saturating_sub(1) / 2
}

/// True when species `a` eats species `b` in a world of `species` species where every species eats
/// the `reach` species before it in the cycle (`1..=max_reach(species)`). The other species ignore
/// each other.
pub fn eats(species: usize, reach: usize, a: usize, b: usize) -> bool {
    let gap = (a + species - b) % species;
    (1..=reach).contains(&gap)
}

/// The largest padded cell count a world of `species` species may have. The all-adjacent step keeps
/// a few byte arrays per species, so more species leave room for fewer cells.
pub fn max_padded_cells(species: usize) -> usize {
    MAX_PADDED_CELLS * 4 / (species + 1)
}

fn bits_per_cell(species: usize) -> usize {
    if species <= 4 {
        2
    } else {
        4
    }
}

/// Bytes of a packed frame of `cells` cells of a world with `species` species.
pub fn packed_len(cells: usize, species: usize) -> usize {
    cells.div_ceil(8 / bits_per_cell(species))
}

/// Which cells count as neighbors of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Neighborhood {
    /// Cells that differ by one step along a single axis (`2d` neighbors).
    Faces,
    /// Cells that differ by at most two axes, each by one step.
    FacesAndEdges,
    /// Every adjacent cell, including all diagonals (`3^d - 1` neighbors).
    All,
}

impl Neighborhood {
    /// Number of neighbors a cell has in `dims` dimensions.
    pub fn count(self, dims: usize) -> usize {
        match self {
            Neighborhood::Faces => 2 * dims,
            Neighborhood::FacesAndEdges => 2 * dims + 2 * dims * (dims - 1),
            Neighborhood::All => 3usize.pow(dims as u32) - 1,
        }
    }
}

/// How a cell decides whether to be replaced by its predator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// Look at one random neighbor. If it is the cell's predator, convert with this probability.
    RandomNeighbor {
        /// Probability from 0 to 1.
        win_chance: f32,
    },
    /// Fully deterministic: convert when at least this many neighbors are the predator.
    Threshold {
        /// Minimum number of predator neighbors.
        min_neighbors: u32,
    },
}

/// Why a world could not be created.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldError {
    /// The number of dimensions is outside `MIN_DIMS..=MAX_DIMS`.
    BadDimensionCount(usize),
    /// A dimension has size 0 or is larger than [`MAX_SIZE`].
    BadSize(usize),
    /// The padded cell count exceeds [`MAX_PADDED_CELLS`] (fewer for more species).
    TooLarge(usize),
    /// The number of species is not one of [`SPECIES_OPTIONS`].
    BadSpecies(usize),
}

impl fmt::Display for WorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorldError::BadDimensionCount(d) => {
                write!(f, "{d} dimensions requested, expected {MIN_DIMS} to {MAX_DIMS}")
            }
            WorldError::BadSize(s) => write!(f, "dimension size {s} is not in 1..={MAX_SIZE}"),
            WorldError::TooLarge(n) => write!(f, "{n} padded cells is more than this many species allow"),
            WorldError::BadSpecies(n) => write!(f, "{n} species requested, expected one of {SPECIES_OPTIONS:?}"),
        }
    }
}

impl std::error::Error for WorldError {}

/// Number of cells including the mirrored border, for a set of dimension sizes.
pub fn padded_cells(sizes: &[usize]) -> usize {
    sizes.iter().map(|s| s + 2).product()
}

/// Small, fast xorshift generator, used to derive the seeds of the parallel work.
#[derive(Clone, Debug)]
pub struct Rng(u32);

impl Rng {
    /// Creates a generator. Any seed works; zero is remapped.
    pub fn new(seed: u32) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9 } else { seed })
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

#[cfg(test)]
use kernel::predator;

/// A world of rock, paper and scissors cells.
#[derive(Clone)]
pub struct World {
    sizes: Vec<usize>,
    strides: Vec<usize>,
    neighborhood: Neighborhood,
    cells: Vec<u8>,
    next: Vec<u8>,
    /// Padded index of the first interior cell of every row along axis 0. Padded indices always
    /// fit in 32 bits ([`MAX_PADDED_CELLS`]), which halves the memory of these lists.
    row_starts: Vec<u32>,
    /// For each axis, the padded indices whose border cell must be refreshed. Built on first use,
    /// because the all-adjacent neighborhood never reads borders.
    slabs: Vec<Vec<u32>>,
    deltas: Vec<isize>,
    rng: Rng,
    wrap: bool,
    species: usize,
    /// Side of the random squares [`World::randomize`] fills with, 1 for single cells.
    block: usize,
    /// Whether different predators of a cell count together (see [`World::set_team`]).
    team: bool,
    /// How many species each species eats, see [`World::set_reach`].
    reach: usize,
    counts: Counts,
    generation: u64,
    /// Worker threads to use. `None` uses every core.
    pool: Option<Arc<rayon::ThreadPool>>,
    /// Intermediate box sums, kept between steps so they are not allocated every time.
    scratch: Vec<u8>,
    /// The interior cells without borders, rebuilt on demand and kept so it is not reallocated.
    compact: Vec<u8>,
}

impl fmt::Debug for World {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("World")
            .field("sizes", &self.sizes)
            .field("neighborhood", &self.neighborhood)
            .field("wrap", &self.wrap)
            .field("species", &self.species)
            .field("counts", &self.counts)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

/// Every combination of coordinates over `axes`, each running over `lo..=hi`, as padded indices.
fn enum_bases(axes: &[usize], lo: &[usize], hi: &[usize], strides: &[usize]) -> Vec<u32> {
    let count: usize = axes.iter().map(|&a| hi[a] - lo[a] + 1).product();
    let mut out = Vec::with_capacity(count);
    let mut c: Vec<usize> = axes.iter().map(|&a| lo[a]).collect();
    for _ in 0..count {
        out.push(axes.iter().zip(&c).map(|(&a, &v)| v * strides[a]).sum::<usize>() as u32);
        for j in 0..axes.len() {
            c[j] += 1;
            if c[j] <= hi[axes[j]] {
                break;
            }
            c[j] = lo[axes[j]];
        }
    }
    out
}

fn build_deltas(dims: usize, strides: &[usize], neighborhood: Neighborhood) -> Vec<isize> {
    let mut deltas = Vec::with_capacity(neighborhood.count(dims));
    for k in 0..3usize.pow(dims as u32) {
        let mut t = k;
        let mut l1 = 0;
        let mut delta = 0isize;
        for &stride in strides.iter().take(dims) {
            let c = (t % 3) as isize - 1;
            t /= 3;
            l1 += c.abs();
            delta += c * stride as isize;
        }
        let keep = match neighborhood {
            Neighborhood::Faces => l1 == 1,
            Neighborhood::FacesAndEdges => (1..=2).contains(&l1),
            Neighborhood::All => l1 >= 1,
        };
        if keep {
            deltas.push(delta);
        }
    }
    deltas
}

/// The border lists for [`World::sync_borders`].
fn build_slabs(sizes: &[usize], strides: &[usize]) -> Vec<Vec<u32>> {
    let dims = sizes.len();
    let mut slabs = Vec::with_capacity(dims);
    for ax in 0..dims {
        let (mut l, mut h) = (vec![0; dims], vec![0; dims]);
        let mut axes = Vec::with_capacity(dims - 1);
        for e in (0..dims).filter(|&e| e != ax) {
            axes.push(e);
            // Axes already synced include their border, later axes do not, so corners fill in.
            if e < ax {
                (l[e], h[e]) = (0, sizes[e] + 1);
            } else {
                (l[e], h[e]) = (1, sizes[e]);
            }
        }
        slabs.push(enum_bases(&axes, &l, &h, strides));
    }
    slabs
}

impl World {
    /// Creates a randomized three-species world with the given size along every dimension.
    pub fn new(sizes: &[usize], neighborhood: Neighborhood, seed: u32) -> Result<Self, WorldError> {
        Self::with_species(sizes, neighborhood, seed, 3)
    }

    /// Creates a randomized world with `species` species (one of [`SPECIES_OPTIONS`]).
    pub fn with_species(
        sizes: &[usize],
        neighborhood: Neighborhood,
        seed: u32,
        species: usize,
    ) -> Result<Self, WorldError> {
        if !SPECIES_OPTIONS.contains(&species) {
            return Err(WorldError::BadSpecies(species));
        }
        let dims = sizes.len();
        if !(MIN_DIMS..=MAX_DIMS).contains(&dims) {
            return Err(WorldError::BadDimensionCount(dims));
        }
        if let Some(&bad) = sizes.iter().find(|&&s| s == 0 || s > MAX_SIZE) {
            return Err(WorldError::BadSize(bad));
        }
        let padded = padded_cells(sizes);
        if padded > max_padded_cells(species) {
            return Err(WorldError::TooLarge(padded));
        }

        let mut strides = Vec::with_capacity(dims);
        let mut s = 1;
        for &n in sizes {
            strides.push(s);
            s *= n + 2;
        }

        let lo = vec![1; dims];
        let hi = sizes.to_vec();
        let rest: Vec<usize> = (1..dims).collect();
        let row_starts: Vec<u32> = enum_bases(&rest, &lo, &hi, &strides).into_iter().map(|b| b + 1).collect();

        let deltas = build_deltas(dims, &strides, neighborhood);
        let mut world = World {
            sizes: sizes.to_vec(),
            strides,
            neighborhood,
            cells: vec![0; padded],
            next: vec![0; padded],
            row_starts,
            slabs: Vec::new(),
            deltas,
            rng: Rng::new(seed),
            wrap: true,
            species,
            block: 1,
            team: true,
            reach: max_reach(species),
            counts: [0; MAX_SPECIES],
            generation: 0,
            pool: None,
            scratch: Vec::new(),
            compact: Vec::new(),
        };
        world.randomize();
        Ok(world)
    }

    /// Creates a world randomized in squares of side `block` (see [`World::set_block`]).
    pub fn with_blocks(
        sizes: &[usize],
        neighborhood: Neighborhood,
        seed: u32,
        species: usize,
        block: usize,
    ) -> Result<Self, WorldError> {
        let mut world = Self::with_species(sizes, neighborhood, seed, species)?;
        if block > 1 {
            world.set_block(block);
            world.reseed(seed);
            world.randomize();
        }
        Ok(world)
    }

    /// Side of the random squares, 1 for single cells.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Sets the side of the squares [`World::randomize`] fills with, limited to `1..=MAX_SIZE`. With
    /// 3 the world is filled with 3 by 3 (by 3 ...) squares of one random species each.
    pub fn set_block(&mut self, block: usize) {
        self.block = block.clamp(1, MAX_SIZE);
    }

    /// Whether predators team up (the default). With five or more species a cell can have several
    /// predators around it. When they team up, their neighbors are added together: the threshold
    /// rule counts all of them against the limit, and the random rule gives each its share of the
    /// chance. When they do not, only the strongest predator (the one with the most neighbors,
    /// ties to the nearest in the cycle) counts, alone. Three species have a single predator, so
    /// this changes nothing there.
    pub fn team(&self) -> bool {
        self.team
    }

    /// Sets whether predators team up, see [`World::team`].
    pub fn set_team(&mut self, team: bool) {
        self.team = team;
    }

    /// How many species each species eats (and is eaten by), `1..=max_reach(species)`. Each species
    /// eats the next `reach` species around the cycle and ignores the others.
    pub fn reach(&self) -> usize {
        self.reach
    }

    /// Sets how many species each species eats, limited to `1..=max_reach(species)`.
    pub fn set_reach(&mut self, reach: usize) {
        self.reach = reach.clamp(1, max_reach(self.species));
    }

    /// Number of dimensions.
    pub fn dims(&self) -> usize {
        self.sizes.len()
    }

    /// Size of every dimension.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Total number of cells, not counting the border.
    pub fn cell_count(&self) -> usize {
        self.sizes.iter().product()
    }

    /// The neighborhood in use.
    pub fn neighborhood(&self) -> Neighborhood {
        self.neighborhood
    }

    /// Number of neighbors each cell has.
    pub fn neighbor_count(&self) -> usize {
        self.deltas.len()
    }

    /// Whether opposite faces of the world are connected (the default).
    pub fn wrap(&self) -> bool {
        self.wrap
    }

    /// Turns wrap-around on or off without touching any cell. Without it, the world is a box with
    /// hard walls: cells at the edge simply have fewer neighbors.
    pub fn set_wrap(&mut self, wrap: bool) {
        self.wrap = wrap;
    }

    /// Switches neighborhood without touching any cell.
    pub fn set_neighborhood(&mut self, neighborhood: Neighborhood) {
        self.neighborhood = neighborhood;
        self.deltas = build_deltas(self.dims(), &self.strides, neighborhood);
    }

    /// Number of species.
    pub fn species(&self) -> usize {
        self.species
    }

    /// Number of cells of each species (rock, paper, scissors with three species).
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Bytes of a packed frame of this world.
    pub fn packed_len(&self) -> usize {
        packed_len(self.cell_count(), self.species)
    }

    /// Steps taken since the last [`World::randomize`].
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Limits the number of threads used by [`World::step`]. The result does not depend on it.
    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.max(1);
        self.pool = if threads >= std::thread::available_parallelism().map_or(1, |n| n.get()) {
            None
        } else {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok().map(Arc::new)
        };
    }

    /// Seeds the generator, so the next [`World::randomize`] is reproducible.
    pub fn reseed(&mut self, seed: u32) {
        self.rng = Rng::new(seed);
    }

    /// The state of the generator. Together with the cells and the generation it fixes every later step.
    pub fn rng_state(&self) -> u32 {
        self.rng.0
    }

    /// Restores a state taken with [`World::rng_state`].
    pub fn set_rng_state(&mut self, state: u32) {
        self.rng = Rng::new(state);
    }

    /// Fills the world with uniformly random species and resets the generation counter.
    pub fn randomize(&mut self) {
        let seed = self.rng.next_u32();
        let n0 = self.sizes[0];
        let (cells, row_starts) = (&mut self.cells, &self.row_starts);
        let species = self.species;
        let (sizes, strides, block) = (&self.sizes, &self.strides, self.block);
        let mut run = || {
            if block > 1 {
                kernel::randomize_blocks(cells, row_starts, sizes, strides, seed, species, block)
            } else {
                kernel::randomize(cells, row_starts, n0, seed, species)
            }
        };
        self.counts = match self.pool.clone() {
            Some(pool) => pool.install(run),
            None => run(),
        };
        self.generation = 0;
    }

    /// The species at `coords`, which must hold one coordinate per dimension.
    pub fn get(&self, coords: &[usize]) -> u8 {
        assert_eq!(coords.len(), self.dims(), "one coordinate per dimension");
        let mut i = 0;
        for ((&c, &stride), &size) in coords.iter().zip(&self.strides).zip(&self.sizes) {
            assert!(c < size, "coordinate out of range");
            i += (c + 1) * stride;
        }
        self.cells[i]
    }

    /// Overrides the generation counter, for example when a saved frame is shown.
    pub fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }

    /// Recounts the species after cells were changed from outside.
    pub fn recount(&mut self) {
        let counts = kernel::count_species(self.compact_cells());
        self.counts = counts;
    }

    /// The interior cells as one array without borders, in row order with axis 0 fastest.
    pub fn compact_cells(&mut self) -> &[u8] {
        let total = self.cell_count();
        self.compact.resize(total, 0);
        let n0 = self.sizes[0];
        let (cells, row_starts, compact) = (&self.cells, &self.row_starts, &mut self.compact);
        match self.pool.clone() {
            Some(pool) => pool.install(|| kernel::gather_compact(cells, row_starts, n0, compact)),
            None => kernel::gather_compact(cells, row_starts, n0, compact),
        }
        &self.compact
    }

    /// Packs the world into 2 bits per cell (4 bits with more than three species). `out` is
    /// resized to [`World::packed_len`] bytes.
    pub fn pack(&mut self, out: &mut Vec<u8>) {
        self.compact_cells();
        out.resize(self.packed_len(), 0);
        let (compact, out, bits) = (&self.compact, out, bits_per_cell(self.species));
        match self.pool.clone() {
            Some(pool) => pool.install(|| kernel::pack_cells(compact, out, bits)),
            None => kernel::pack_cells(compact, out, bits),
        }
    }

    /// Replaces every cell with the contents of `packed`, which [`World::pack`] produced for a
    /// world of the same shape and species count. Returns `false` and changes nothing if the
    /// length does not fit or a cell holds a species the world does not have.
    pub fn unpack(&mut self, packed: &[u8]) -> bool {
        let total = self.cell_count();
        if packed.len() != self.packed_len() {
            return false;
        }
        let (bits, species) = (bits_per_cell(self.species), self.species);
        let per = 8 / bits;
        let mut compact = std::mem::take(&mut self.compact);
        compact.resize(packed.len() * per, 0);
        kernel::unpack_cells(packed, &mut compact, bits);
        compact.truncate(total);
        let valid = kernel::all_below(&compact, species as u8);
        self.compact = compact;
        if !valid {
            return false;
        }
        let n0 = self.sizes[0];
        let (cells, row_starts, compact) = (&mut self.cells, &self.row_starts, &self.compact);
        match self.pool.clone() {
            Some(pool) => pool.install(|| kernel::scatter_compact(cells, row_starts, n0, compact)),
            None => kernel::scatter_compact(cells, row_starts, n0, compact),
        }
        self.counts = kernel::count_species(&self.compact);
        true
    }

    /// Sets every cell in the box from `lo` to `hi` (inclusive, one coordinate per dimension) to
    /// `species`. Call [`World::recount`] when done editing.
    pub fn fill_box(&mut self, lo: &[usize], hi: &[usize], species: u8) {
        let dims = self.dims();
        assert!(
            lo.len() == dims && hi.len() == dims && (species as usize) < self.species,
            "a box needs one range per dimension and a species the world has"
        );
        if (0..dims).any(|a| lo[a] > hi[a] || hi[a] >= self.sizes[a]) {
            return;
        }
        let mut c: Vec<usize> = lo[1..].to_vec();
        loop {
            let base: usize = (1..dims).map(|a| (c[a - 1] + 1) * self.strides[a]).sum::<usize>();
            let (a, b) = (base + (lo[0] + 1), base + hi[0] + 2);
            self.cells[a..b].fill(species);
            let mut axis = 0;
            loop {
                if axis == dims - 1 {
                    return;
                }
                c[axis] += 1;
                if c[axis] <= hi[axis + 1] {
                    break;
                }
                c[axis] = lo[axis + 1];
                axis += 1;
            }
        }
    }

    /// Raw padded cell storage, and the stride of every axis in it.
    pub(crate) fn padded(&self) -> (&[u8], &[usize]) {
        (&self.cells, &self.strides)
    }

    /// Refreshes the border cells so that every interior neighbor lookup is in range. With wrap-around
    /// they mirror the opposite face; without it they hold [`WALL`], which is nobody's predator.
    fn sync_borders(&mut self) {
        if self.slabs.is_empty() {
            self.slabs = build_slabs(&self.sizes, &self.strides);
        }
        let wrap = self.wrap;
        for (ax, slab) in self.slabs.iter().enumerate() {
            let st = self.strides[ax];
            let hi_off = self.sizes[ax] * st;
            let ghost_hi = (self.sizes[ax] + 1) * st;
            for &i in slab {
                let i = i as usize;
                if wrap {
                    self.cells[i] = self.cells[i + hi_off];
                    self.cells[i + ghost_hi] = self.cells[i + st];
                } else {
                    self.cells[i] = WALL;
                    self.cells[i + ghost_hi] = WALL;
                }
            }
        }
    }

    /// Advances one generation. Returns `true` if any species is now extinct.
    ///
    /// The work is cut into fixed-size tasks that run on all available cores. Every task draws
    /// random numbers from its own generator, seeded from the world's generator, so the outcome is
    /// the same for any number of threads. See the `kernel` module for how the counting is done.
    pub fn step(&mut self, rule: Rule) -> bool {
        let counts = match self.pool.clone() {
            Some(pool) => pool.install(|| self.step_inner(rule)),
            None => self.step_inner(rule),
        };
        std::mem::swap(&mut self.cells, &mut self.next);
        self.counts = counts;
        self.generation += 1;
        counts[..self.species].contains(&0)
    }

    fn step_inner(&mut self, rule: Rule) -> Counts {
        let base_seed = self.rng.next_u32();
        if self.species != 3 {
            return self.step_many(rule, base_seed);
        }
        let three = self.step_three(rule, base_seed);
        let mut counts = [0; MAX_SPECIES];
        counts[..3].copy_from_slice(&three);
        counts
    }

    /// The step for worlds with more than three species.
    fn step_many(&mut self, rule: Rule, base_seed: u32) -> Counts {
        if self.neighborhood == Neighborhood::All {
            let world = kernel::BoxWorld {
                sizes: &self.sizes,
                wrap: self.wrap,
                rule,
                cells: &self.cells,
                row_starts: &self.row_starts,
            };
            if self.dims() <= 5 {
                kernel::box_step_many::<u8>(
                    &world,
                    self.species,
                    &mut self.next,
                    &mut self.scratch,
                    base_seed,
                    self.reach,
                    self.team,
                )
            } else {
                kernel::box_step_many::<u16>(
                    &world,
                    self.species,
                    &mut self.next,
                    &mut self.scratch,
                    base_seed,
                    self.reach,
                    self.team,
                )
            }
        } else {
            self.sync_borders();
            let n0 = self.sizes[0];
            let (cells, rows, deltas) = (&self.cells, &self.row_starts, &self.deltas);
            kernel::rows_step_many(
                cells,
                rows,
                deltas,
                n0,
                &mut self.next,
                rule,
                base_seed,
                self.species,
                self.reach,
                self.team,
            )
        }
    }

    /// The step for the classic three species.
    fn step_three(&mut self, rule: Rule, base_seed: u32) -> [u32; 3] {
        if self.neighborhood == Neighborhood::All {
            // This path works on compact arrays and never reads the borders.
            let world = kernel::BoxWorld {
                sizes: &self.sizes,
                wrap: self.wrap,
                rule,
                cells: &self.cells,
                row_starts: &self.row_starts,
            };
            // Up to 5 dimensions a `3^d` box holds at most 243 cells, which fits in a byte.
            if self.dims() <= 5 {
                kernel::box_step::<u8>(&world, &mut self.next, &mut self.scratch, base_seed)
            } else {
                kernel::box_step::<u16>(&world, &mut self.next, &mut self.scratch, base_seed)
            }
        } else {
            self.sync_borders();
            let n0 = self.sizes[0];
            kernel::rows_step(&self.cells, &self.row_starts, &self.deltas, n0, &mut self.next, rule, base_seed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation using plain coordinates and modulo wrap-around.
    fn naive_threshold_step(world: &World, state: &[u8], min_neighbors: u32) -> Vec<u8> {
        let sizes = world.sizes();
        let dims = sizes.len();
        let total: usize = sizes.iter().product();
        let coords = |mut k: usize| -> Vec<usize> {
            sizes
                .iter()
                .map(|&n| {
                    let c = k % n;
                    k /= n;
                    c
                })
                .collect()
        };
        let index = |c: &[usize]| -> usize {
            let mut i = 0;
            let mut m = 1;
            for d in 0..dims {
                i += c[d] * m;
                m *= sizes[d];
            }
            i
        };
        let mut offsets: Vec<Vec<isize>> = Vec::new();
        for k in 0..3usize.pow(dims as u32) {
            let mut t = k;
            let v: Vec<isize> = (0..dims)
                .map(|_| {
                    let c = (t % 3) as isize - 1;
                    t /= 3;
                    c
                })
                .collect();
            let l1: isize = v.iter().map(|c| c.abs()).sum();
            let keep = match world.neighborhood() {
                Neighborhood::Faces => l1 == 1,
                Neighborhood::FacesAndEdges => l1 == 1 || l1 == 2,
                Neighborhood::All => l1 >= 1,
            };
            if keep {
                offsets.push(v);
            }
        }
        (0..total)
            .map(|k| {
                let c = coords(k);
                let s = state[k];
                let pr = predator(s);
                let cnt = offsets
                    .iter()
                    .filter(|o| {
                        let nc: Vec<usize> = (0..dims)
                            .map(|d| ((c[d] as isize + o[d]).rem_euclid(sizes[d] as isize)) as usize)
                            .collect();
                        state[index(&nc)] == pr
                    })
                    .count() as u32;
                if cnt >= min_neighbors {
                    pr
                } else {
                    s
                }
            })
            .collect()
    }

    fn snapshot(world: &World) -> Vec<u8> {
        let sizes = world.sizes();
        let total: usize = sizes.iter().product();
        (0..total)
            .map(|mut k| {
                let c: Vec<usize> = sizes
                    .iter()
                    .map(|&n| {
                        let v = k % n;
                        k /= n;
                        v
                    })
                    .collect();
                world.get(&c)
            })
            .collect()
    }

    #[test]
    fn threshold_step_matches_naive_reference() {
        let cases: [(&[usize], Neighborhood, u32); 8] = [
            (&[7, 5, 6], Neighborhood::All, 9),
            (&[5, 4, 6, 3], Neighborhood::All, 25),
            (&[6, 3, 5, 4], Neighborhood::Faces, 2),
            (&[3, 4, 2, 3, 4], Neighborhood::FacesAndEdges, 6),
            (&[2, 3, 2, 3, 2, 4], Neighborhood::All, 100),
            (&[1, 4, 3, 5], Neighborhood::Faces, 1),
            (&[9, 3, 4], Neighborhood::All, 9),
            (&[10, 3, 2, 3], Neighborhood::FacesAndEdges, 5),
        ];
        for (sizes, nbr, thr) in cases {
            let mut world = World::new(sizes, nbr, 12345).unwrap();
            let mut reference = snapshot(&world);
            for _ in 0..5 {
                reference = naive_threshold_step(&world, &reference, thr);
                world.step(Rule::Threshold { min_neighbors: thr });
                assert_eq!(snapshot(&world), reference, "sizes {sizes:?} {nbr:?}");
            }
        }
    }

    #[test]
    fn counts_match_the_cells() {
        let mut world = World::new(&[9, 8, 7, 4], Neighborhood::FacesAndEdges, 7).unwrap();
        for step in 0..20 {
            let c = world.counts();
            assert_eq!(c.iter().sum::<u32>() as usize, world.cell_count(), "step {step}");
            let mut tally = [0u32; MAX_SPECIES];
            for v in snapshot(&world) {
                tally[v as usize] += 1;
            }
            assert_eq!(c, tally, "step {step}");
            world.step(Rule::RandomNeighbor { win_chance: 0.5 });
        }
        assert_eq!(world.generation(), 20);
    }

    #[test]
    fn random_rule_is_reproducible_for_a_seed() {
        let run = || {
            let mut w = World::new(&[6, 6, 6, 3], Neighborhood::All, 99).unwrap();
            for _ in 0..10 {
                w.step(Rule::RandomNeighbor { win_chance: 0.7 });
            }
            snapshot(&w)
        };
        assert_eq!(run(), run());
    }

    /// Threshold step done the slow way: count predators over every neighbor offset in the padded storage.
    fn reference_threshold(world: &World, min_neighbors: u32) -> Vec<u8> {
        let mut before = world.clone();
        before.sync_borders();
        let mut out = before.cells.clone();
        let n0 = before.sizes[0];
        for &start in &before.row_starts {
            let start = start as usize;
            for (k, cell) in out[start..start + n0].iter_mut().enumerate() {
                let i = start + k;
                let pr = predator(before.cells[i]);
                let c = before.deltas.iter().filter(|&&d| before.cells[(i as isize + d) as usize] == pr).count() as u32;
                if c >= min_neighbors {
                    *cell = pr;
                }
            }
        }
        out
    }

    #[test]
    fn box_sum_path_matches_the_neighbor_by_neighbor_count() {
        // 3 to 5 dimensions use byte counters, 6 uses 16 bit counters; odd sizes exercise slab edges.
        let cases: [&[usize]; 5] =
            [&[9, 7, 6], &[6, 5, 4, 7], &[5, 4, 3, 4, 6], &[4, 3, 3, 3, 3, 5], &[3, 3, 3, 3, 3, 3]];
        for sizes in cases {
            for wrap in [true, false] {
                for threads in [1, 3] {
                    let mut w = World::new(sizes, Neighborhood::All, 77).unwrap();
                    w.set_wrap(wrap);
                    w.set_threads(threads);
                    let max = w.neighbor_count() as u32;
                    for threshold in [1, max / 6 + 1, max / 3, max / 2] {
                        for _ in 0..2 {
                            let expected = reference_threshold(&w, threshold);
                            w.step(Rule::Threshold { min_neighbors: threshold });
                            let n0 = w.sizes[0];
                            for &start in &w.row_starts {
                                let (a, b) = (start as usize, start as usize + n0);
                                assert_eq!(
                                    &w.cells[a..b],
                                    &expected[a..b],
                                    "{sizes:?} wrap {wrap} threshold {threshold}"
                                );
                            }
                            let mut counts = [0u32; MAX_SPECIES];
                            for &start in &w.row_starts {
                                for &v in &w.cells[start as usize..start as usize + n0] {
                                    counts[v as usize] += 1;
                                }
                            }
                            assert_eq!(w.counts(), counts);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn turning_wrap_off_gives_edge_cells_fewer_neighbors() {
        // Everything is paper except the corner, which is rock. Paper beats rock, and the corner has
        // three face neighbors inside the world and three more through the wrap.
        let build = |wrap: bool| {
            let mut w = World::new(&[3, 3, 3], Neighborhood::Faces, 1).unwrap();
            w.set_wrap(wrap);
            for z in 0..3 {
                for y in 0..3 {
                    for x in 0..3 {
                        let i = (x + 1) * w.strides[0] + (y + 1) * w.strides[1] + (z + 1) * w.strides[2];
                        w.cells[i] = 1;
                    }
                }
            }
            let corner = w.strides[0] + w.strides[1] + w.strides[2];
            w.cells[corner] = 0;
            w.step(Rule::Threshold { min_neighbors: 6 });
            (w.get(&[0, 0, 0]), w.get(&[1, 1, 1]), w.counts())
        };
        assert_eq!(build(true).0, 1, "wrapped corner sees six paper neighbors");
        let (corner, center, counts) = build(false);
        assert_eq!(corner, 0, "walled corner only has three neighbors");
        assert_eq!(center, 1);
        assert_eq!(counts.iter().sum::<u32>(), 27, "walls are never counted as cells");
    }

    #[test]
    fn result_does_not_depend_on_thread_count() {
        // Large enough to be split into several chunks.
        let sizes = [24usize, 20, 18, 6];
        for rule in [Rule::RandomNeighbor { win_chance: 0.6 }, Rule::Threshold { min_neighbors: 30 }] {
            let run = |threads: usize| {
                let mut w = World::new(&sizes, Neighborhood::All, 31337).unwrap();
                w.set_threads(threads);
                for _ in 0..4 {
                    w.step(rule);
                }
                (snapshot(&w), w.counts())
            };
            let one = run(1);
            assert_eq!(one, run(3), "{rule:?}");
            assert_eq!(one, run(8), "{rule:?}");
        }
    }

    #[test]
    fn random_rule_converts_cells_with_the_expected_probability() {
        // A cell with `k` predator neighbors out of `N` converts with probability `k / N * win`.
        for neighborhood in [Neighborhood::All, Neighborhood::Faces, Neighborhood::FacesAndEdges] {
            for wrap in [true, false] {
                let mut base = World::new(&[9, 8, 7, 6], neighborhood, 5).unwrap();
                base.set_wrap(wrap);
                let win = 0.4f64;
                let mut reference = base.clone();
                reference.sync_borders();
                let n = reference.deltas.len() as f64;
                let (mut expected, mut variance) = (0.0, 0.0);
                for &start in &reference.row_starts {
                    for i in start as usize..start as usize + reference.sizes[0] {
                        let pr = predator(reference.cells[i]);
                        let k = reference.deltas.iter().filter(|&&d| reference.cells[(i as isize + d) as usize] == pr);
                        let p = k.count() as f64 / n * win;
                        expected += p;
                        variance += p * (1.0 - p);
                    }
                }
                let before = snapshot(&base);
                let trials = 80;
                let mut changed = 0usize;
                for t in 0..trials {
                    let mut w = base.clone();
                    w.reseed(1000 + t);
                    w.step(Rule::RandomNeighbor { win_chance: win as f32 });
                    changed += snapshot(&w).iter().zip(&before).filter(|(a, b)| a != b).count();
                }
                let mean = changed as f64 / trials as f64;
                let tolerance = 5.0 * (variance / trials as f64).sqrt() + 1.0;
                assert!((mean - expected).abs() < tolerance, "{neighborhood:?} wrap {wrap}: {mean} vs {expected}");
            }
        }
    }

    #[test]
    fn extinction_is_reported() {
        let mut w = World::new(&[3, 3, 3], Neighborhood::Faces, 5).unwrap();
        // Make the whole world rock, so paper and scissors are extinct from the start.
        w.cells.iter_mut().for_each(|c| *c = 0);
        assert!(w.step(Rule::Threshold { min_neighbors: 99 }));
        assert_eq!(w.counts()[..3], [27, 0, 0]);
    }

    #[test]
    fn neighborhood_sizes() {
        for dims in 3..=6 {
            let sizes = vec![3; dims];
            for nbr in [Neighborhood::Faces, Neighborhood::FacesAndEdges, Neighborhood::All] {
                let w = World::new(&sizes, nbr, 1).unwrap();
                assert_eq!(w.neighbor_count(), nbr.count(dims));
            }
        }
        assert_eq!(Neighborhood::All.count(6), 728);
        assert_eq!(Neighborhood::FacesAndEdges.count(4), 8 + 24);
    }

    #[test]
    fn rejects_bad_worlds() {
        assert_eq!(World::new(&[4, 4], Neighborhood::All, 1).unwrap_err(), WorldError::BadDimensionCount(2));
        assert_eq!(World::new(&[4, 0, 4], Neighborhood::All, 1).unwrap_err(), WorldError::BadSize(0));
        assert_eq!(World::new(&[4, 513, 4], Neighborhood::All, 1).unwrap_err(), WorldError::BadSize(513));
        assert!(matches!(World::new(&[128; 5], Neighborhood::All, 1), Err(WorldError::TooLarge(_))));
    }

    #[test]
    fn pack_and_unpack_round_trip_for_any_shape() {
        for (sizes, wrap) in [(vec![5, 3, 4], true), (vec![3, 3, 3, 2], false), (vec![7, 1, 2], true)] {
            let mut a = World::new(&sizes, Neighborhood::All, 3).unwrap();
            a.set_wrap(wrap);
            a.randomize();
            let mut packed = Vec::new();
            a.pack(&mut packed);
            assert_eq!(packed.len(), a.cell_count().div_ceil(4));
            let mut b = World::new(&sizes, Neighborhood::All, 99).unwrap();
            b.set_wrap(wrap);
            assert!(b.unpack(&packed));
            assert_eq!(a.counts(), b.counts());
            assert_eq!(a.compact_cells(), b.compact_cells());
            // A world restored from a frame steps exactly like the original.
            a.reseed(5);
            b.reseed(5);
            let rule = Rule::Threshold { min_neighbors: 3 };
            a.step(rule);
            b.step(rule);
            assert_eq!(a.compact_cells(), b.compact_cells());
        }
    }

    #[test]
    fn unpack_rejects_a_frame_of_the_wrong_size() {
        let mut w = World::new(&[4, 4, 4], Neighborhood::All, 1).unwrap();
        assert!(!w.unpack(&[0; 3]));
    }

    #[test]
    fn fill_box_sets_exactly_the_box_and_recount_agrees() {
        let mut w = World::new(&[5, 4, 3, 2], Neighborhood::All, 1).unwrap();
        w.randomize();
        let before = w.compact_cells().to_vec();
        w.fill_box(&[1, 0, 1, 1], &[3, 2, 2, 1], 2);
        w.recount();
        let sizes = w.sizes().to_vec();
        let mut inside = 0;
        for (i, &v) in w.compact_cells().to_vec().iter().enumerate() {
            let c = [i % 5, i / 5 % 4, i / 20 % 3, i / 60];
            let in_box = (1..=3).contains(&c[0]) && c[1] <= 2 && (1..=2).contains(&c[2]) && c[3] == 1;
            if in_box {
                inside += 1;
                assert_eq!(v, 2);
            } else {
                assert_eq!(v, before[i], "cell {c:?} outside the box changed");
            }
        }
        assert_eq!(inside, 3 * 3 * 2);
        assert_eq!(w.counts().iter().sum::<u32>() as usize, sizes.iter().product::<usize>());
        let mut brute = [0u32; MAX_SPECIES];
        for &v in w.compact_cells() {
            brute[v as usize] += 1;
        }
        assert_eq!(w.counts(), brute);
    }

    /// Reference for any species count: every neighbor offset is tested one by one.
    fn naive_many_step(world: &World, state: &[u8], limit: u32, team: bool) -> Vec<u8> {
        let n = world.species();
        let sizes = world.sizes().to_vec();
        let dims = sizes.len();
        let total: usize = sizes.iter().product();
        let mut offsets: Vec<Vec<isize>> = Vec::new();
        for k in 0..3usize.pow(dims as u32) {
            let mut t = k;
            let v: Vec<isize> = (0..dims)
                .map(|_| {
                    let c = (t % 3) as isize - 1;
                    t /= 3;
                    c
                })
                .collect();
            let l1: isize = v.iter().map(|c| c.abs()).sum();
            let keep = match world.neighborhood() {
                Neighborhood::Faces => l1 == 1,
                Neighborhood::FacesAndEdges => l1 == 1 || l1 == 2,
                Neighborhood::All => l1 >= 1,
            };
            if keep {
                offsets.push(v);
            }
        }
        (0..total)
            .map(|k| {
                let mut r = k;
                let c: Vec<usize> = sizes
                    .iter()
                    .map(|&m| {
                        let v = r % m;
                        r /= m;
                        v
                    })
                    .collect();
                let me = state[k] as usize;
                // Neighbors per predator, nearest predator first.
                let mut per = vec![0u32; n];
                for o in &offsets {
                    let mut idx = 0;
                    let mut mul = 1;
                    let mut inside = true;
                    for d in 0..dims {
                        let x = c[d] as isize + o[d];
                        let x = if world.wrap() {
                            x.rem_euclid(sizes[d] as isize)
                        } else if x < 0 || x >= sizes[d] as isize {
                            inside = false;
                            0
                        } else {
                            x
                        };
                        idx += x as usize * mul;
                        mul *= sizes[d];
                    }
                    if inside {
                        let other = state[idx] as usize;
                        if eats(n, world.reach(), other, me) {
                            per[other] += 1;
                        }
                    }
                }
                let reach: u32 = if team { per.iter().sum() } else { per.iter().copied().max().unwrap_or(0) };
                if reach < limit || reach == 0 {
                    return me as u8;
                }
                let mut best = None;
                for j in 1..=world.reach() {
                    let sp = (me + j) % n;
                    if best.is_none_or(|(_, b)| per[sp] > b) {
                        best = Some((sp, per[sp]));
                    }
                }
                best.map_or(me as u8, |(sp, _)| sp as u8)
            })
            .collect()
    }

    #[test]
    fn predators_team_up_only_when_allowed_and_ties_go_to_the_nearest() {
        // A color-0 cell with three color-1 and three color-2 neighbors (the only ones that eat it).
        let build = |team: bool| {
            let mut w = World::with_species(&[5, 5, 5], Neighborhood::Faces, 1, 5).unwrap();
            w.set_wrap(false);
            w.set_team(team);
            w.fill_box(&[0, 0, 0], &[4, 4, 4], 0);
            for c in [[0, 1, 1], [2, 1, 1], [1, 0, 1]] {
                w.fill_box(&c, &c, 1);
            }
            for c in [[1, 2, 1], [1, 1, 0], [1, 1, 2]] {
                w.fill_box(&c, &c, 2);
            }
            w
        };
        let step = |team: bool, limit: u32| {
            let mut w = build(team);
            w.step(Rule::Threshold { min_neighbors: limit });
            w.get(&[1, 1, 1])
        };
        assert_eq!(step(true, 5), 1, "six predators together reach 5; the tie goes to the nearest");
        assert_eq!(step(false, 5), 0, "neither predator alone reaches 5");
        assert_eq!(step(false, 3), 1, "one predator alone reaches 3");
    }

    #[test]
    fn single_cell_squares_are_the_old_randomize() {
        for n in [3, 7] {
            let a = World::with_species(&[9, 7, 5], Neighborhood::Faces, 77, n).unwrap();
            let b = World::with_blocks(&[9, 7, 5], Neighborhood::Faces, 77, n, 1).unwrap();
            assert_eq!(snapshot(&a), snapshot(&b));
        }
    }

    #[test]
    fn random_squares_are_uniform_aligned_and_reproducible() {
        for (n, sizes, block) in
            [(3usize, vec![11usize, 9, 7], 3usize), (5, vec![8, 7, 6, 5], 2), (11, vec![7, 6, 5, 4, 3, 5], 3)]
        {
            let w = World::with_blocks(&sizes, Neighborhood::Faces, 123, n, block).unwrap();
            assert_eq!(w.block(), block);
            let cells = snapshot(&w);
            // Every square, including the shorter ones at the far edges, holds one species.
            let total: usize = sizes.iter().product();
            let mut first: std::collections::HashMap<Vec<usize>, u8> = Default::default();
            for (k, &v) in cells.iter().enumerate() {
                let mut r = k;
                let key: Vec<usize> = sizes
                    .iter()
                    .map(|&m| {
                        let c = r % m;
                        r /= m;
                        c / block
                    })
                    .collect();
                assert!(*first.entry(key).or_insert(v) == v, "n {n} cell {k}");
                assert!((v as usize) < n);
            }
            assert_eq!(cells.len(), total);
            let mut brute = [0u32; MAX_SPECIES];
            for &v in &cells {
                brute[v as usize] += 1;
            }
            assert_eq!(w.counts(), brute);
            let again = World::with_blocks(&sizes, Neighborhood::Faces, 123, n, block).unwrap();
            assert_eq!(snapshot(&again), cells);
            let other = World::with_blocks(&sizes, Neighborhood::Faces, 124, n, block).unwrap();
            assert_ne!(snapshot(&other), cells);
        }
    }

    #[test]
    fn random_squares_are_spread_evenly_and_ignore_the_thread_count() {
        let sizes = [48usize, 40, 30, 6];
        let build = |threads: usize| {
            let mut w = World::with_species(&sizes, Neighborhood::All, 9, 5).unwrap();
            w.set_threads(threads);
            w.set_block(4);
            w.reseed(9);
            w.randomize();
            (snapshot(&w), w.counts())
        };
        let one = build(1);
        assert_eq!(one, build(3));
        assert_eq!(one, build(8));
        // 12 * 10 * 8 * 2 = 1920 squares over five species: each should hold close to a fifth.
        let total: u32 = one.1.iter().sum();
        for &c in &one.1[..5] {
            let share = c as f64 / total as f64;
            assert!((share - 0.2).abs() < 0.03, "{share}");
        }
        // A step on such a world keeps working.
        let mut w = World::with_blocks(&[10, 9, 8], Neighborhood::All, 2, 7, 5).unwrap();
        w.step(Rule::RandomNeighbor { win_chance: 0.5 });
        assert_eq!(w.counts().iter().sum::<u32>() as usize, 10 * 9 * 8);
    }

    #[test]
    fn species_relations_match_the_specification() {
        // Three species: the original cycle, each species eats the next one in the cycle.
        for a in 0..3 {
            assert!(eats(3, 1, a, (a + 2) % 3));
            assert!(!eats(3, 1, a, (a + 1) % 3));
        }
        // Five species a..e = 0..4 where `x -> y` means x eats y, as specified.
        let given = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (3, 0), (4, 0), (4, 1)];
        // The engine indexes the cycle in the opposite direction: letter p is species n - 1 - p.
        for x in 0..5 {
            for y in 0..5 {
                let expect = given.contains(&(x, y));
                assert_eq!(eats(5, 2, 4 - x, 4 - y), expect, "{x} -> {y}");
            }
        }
        // Four colors: a -> b -> c -> d -> a, while a and c, and b and d, ignore each other.
        let four = [(0, 1), (1, 2), (2, 3), (3, 0)];
        for x in 0..4 {
            for y in 0..4 {
                assert_eq!(eats(4, 1, 3 - x, 3 - y), four.contains(&(x, y)), "{x} -> {y}");
            }
        }
        for n in SPECIES_OPTIONS {
            for reach in 1..=max_reach(n) {
                for a in 0..n {
                    let eaten = (0..n).filter(|&b| eats(n, reach, a, b)).count();
                    assert_eq!(eaten, reach, "n = {n} reach {reach}");
                    assert!(!eats(n, reach, a, a));
                    for b in 0..n {
                        assert!(!(eats(n, reach, a, b) && eats(n, reach, b, a)), "n = {n}: {a} and {b}");
                        if reach == max_reach(n) && n % 2 == 1 && a != b {
                            assert!(eats(n, reach, a, b) || eats(n, reach, b, a), "n = {n}: {a} and {b}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn many_species_threshold_matches_naive_reference() {
        let cases: [(usize, &[usize], Neighborhood, u32, bool); 12] = [
            (4, &[6, 5, 4], Neighborhood::All, 5, true),
            (6, &[5, 4, 4, 3], Neighborhood::FacesAndEdges, 3, false),
            (10, &[6, 5, 4], Neighborhood::All, 9, true),
            (5, &[7, 5, 6], Neighborhood::All, 9, true),
            (5, &[6, 4, 5, 3], Neighborhood::Faces, 2, false),
            (7, &[5, 4, 4, 3], Neighborhood::All, 25, true),
            (7, &[8, 3, 4, 3], Neighborhood::FacesAndEdges, 6, false),
            (9, &[6, 5, 5], Neighborhood::All, 8, true),
            (9, &[4, 3, 4, 3, 3], Neighborhood::Faces, 1, true),
            (11, &[7, 5, 6], Neighborhood::All, 12, false),
            (11, &[5, 4, 3, 3], Neighborhood::FacesAndEdges, 7, true),
            (5, &[9, 3, 2, 3, 2], Neighborhood::All, 30, true),
        ];
        let reaches = |n: usize| [1, max_reach(n)];
        for (n, sizes, nbr, limit, wrap, team, reach) in cases.into_iter().flat_map(|c| {
            let mut all = Vec::new();
            for r in reaches(c.0) {
                for t in [true, false] {
                    all.push((c.0, c.1, c.2, c.3, c.4, t, r));
                }
            }
            all
        }) {
            let mut world = World::with_species(sizes, nbr, 777, n).unwrap();
            world.set_wrap(wrap);
            world.set_team(team);
            world.set_reach(reach);
            for step in 0..4 {
                let before = snapshot(&world);
                let expect = naive_many_step(&world, &before, limit, team);
                world.step(Rule::Threshold { min_neighbors: limit });
                assert_eq!(snapshot(&world), expect, "n {n} {sizes:?} {nbr:?} team {team} reach {reach} step {step}");
            }
            let mut brute = [0u32; MAX_SPECIES];
            for v in snapshot(&world) {
                brute[v as usize] += 1;
            }
            assert_eq!(world.counts(), brute);
        }
    }

    #[test]
    fn many_species_result_does_not_depend_on_thread_count() {
        for n in [5, 9] {
            for rule in [Rule::RandomNeighbor { win_chance: 0.7 }, Rule::Threshold { min_neighbors: 20 }] {
                let run = |threads: usize| {
                    let mut w = World::with_species(&[24, 20, 10, 4], Neighborhood::All, 99, n).unwrap();
                    w.set_threads(threads);
                    for _ in 0..3 {
                        w.step(rule);
                    }
                    (snapshot(&w), w.counts())
                };
                let one = run(1);
                assert_eq!(one, run(3), "{n} {rule:?}");
                assert_eq!(one, run(8), "{n} {rule:?}");
            }
        }
    }

    #[test]
    fn many_species_random_rule_converts_with_the_expected_probability() {
        // A cell converts into predator `p` with probability `(neighbors holding p) / N * win`.
        let combos = [(5, 1), (5, 2), (6, 2), (7, 2), (8, 1), (8, 3), (11, 4), (11, 5)];
        for (n, reach, team) in combos.into_iter().flat_map(|(n, r)| [(n, r, true), (n, r, false)]) {
            for neighborhood in [Neighborhood::All, Neighborhood::Faces] {
                let mut base = World::with_species(&[9, 7, 6, 5], neighborhood, 5, n).unwrap();
                base.set_wrap(true);
                base.set_team(team);
                base.set_reach(reach);
                let win = 0.5f64;
                let before = snapshot(&base);
                let sizes = base.sizes().to_vec();
                // Expected conversions per (cell, new species) from the naive neighbor counts.
                let mut expected = vec![0.0f64; before.len() * n];
                let mut variance = 0.0f64;
                for (k, &me) in before.iter().enumerate() {
                    // Each neighbor is counted through the reference with limit 1 on copies of the cell.
                    let mut counts = vec![0u32; n];
                    let mut total_n = 0u32;
                    let mut r = k;
                    let c: Vec<usize> = sizes
                        .iter()
                        .map(|&m| {
                            let v = r % m;
                            r /= m;
                            v
                        })
                        .collect();
                    let dims = sizes.len();
                    for o in 0..3usize.pow(dims as u32) {
                        let mut t = o;
                        let v: Vec<isize> = (0..dims)
                            .map(|_| {
                                let x = (t % 3) as isize - 1;
                                t /= 3;
                                x
                            })
                            .collect();
                        let l1: isize = v.iter().map(|x| x.abs()).sum();
                        let keep = match neighborhood {
                            Neighborhood::Faces => l1 == 1,
                            Neighborhood::FacesAndEdges => l1 == 1 || l1 == 2,
                            Neighborhood::All => l1 >= 1,
                        };
                        if !keep {
                            continue;
                        }
                        total_n += 1;
                        let (mut idx, mut mul) = (0usize, 1usize);
                        for d in 0..dims {
                            idx += (c[d] as isize + v[d]).rem_euclid(sizes[d] as isize) as usize * mul;
                            mul *= sizes[d];
                        }
                        let other = before[idx] as usize;
                        if eats(n, reach, other, me as usize) {
                            counts[other] += 1;
                        }
                    }
                    if !team {
                        // Only the strongest predator, the nearest one on a tie, keeps its count.
                        let mut best = None;
                        for j in 1..=reach {
                            let sp = (me as usize + j) % n;
                            if best.is_none_or(|b: usize| counts[sp] > counts[b]) {
                                best = Some(sp);
                            }
                        }
                        for (sp, cnt) in counts.iter_mut().enumerate() {
                            if Some(sp) != best {
                                *cnt = 0;
                            }
                        }
                    }
                    for (sp, &cnt) in counts.iter().enumerate() {
                        let p = cnt as f64 / total_n as f64 * win;
                        expected[k * n + sp] = p;
                        variance += p * (1.0 - p);
                    }
                }
                let trials = 60;
                let mut observed = vec![0.0f64; before.len() * n];
                for t in 0..trials {
                    let mut w = base.clone();
                    w.reseed(2000 + t);
                    w.step(Rule::RandomNeighbor { win_chance: win as f32 });
                    for (k, (&a, &b)) in snapshot(&w).iter().zip(&before).enumerate() {
                        if a != b {
                            observed[k * n + a as usize] += 1.0;
                        }
                    }
                }
                let sum_exp: f64 = expected.iter().sum();
                let sum_obs: f64 = observed.iter().sum::<f64>() / trials as f64;
                let tolerance = 5.0 * (variance / trials as f64).sqrt() + 1.0;
                assert!(
                    (sum_obs - sum_exp).abs() < tolerance,
                    "n {n} reach {reach} team {team} {neighborhood:?}: {sum_obs} vs {sum_exp}"
                );
                // Conversions only ever go to a species that eats the old one.
                for (k, &me) in before.iter().enumerate() {
                    for sp in 0..n {
                        if !eats(n, reach, sp, me as usize) {
                            assert_eq!(observed[k * n + sp], 0.0, "cell {k} {me} -> {sp}");
                        }
                    }
                }
                // Per-predator totals agree with the expected distribution.
                for sp in 0..n {
                    let e: f64 = (0..before.len()).map(|k| expected[k * n + sp]).sum();
                    let o: f64 = (0..before.len()).map(|k| observed[k * n + sp]).sum::<f64>() / trials as f64;
                    let tol = 5.0 * (variance / trials as f64).sqrt() + 1.0;
                    assert!((o - e).abs() < tol, "n {n} {neighborhood:?} species {sp}: {o} vs {e}");
                }
            }
        }
    }

    #[test]
    fn many_species_seeding_is_reproducible_and_covers_every_species() {
        for n in SPECIES_OPTIONS {
            let a = World::with_species(&[10, 8, 6], Neighborhood::Faces, 4242, n).unwrap();
            let b = World::with_species(&[10, 8, 6], Neighborhood::Faces, 4242, n).unwrap();
            assert_eq!(snapshot(&a), snapshot(&b));
            assert!(a.counts()[..n].iter().all(|&c| c > 0), "n {n}");
            assert!(a.counts()[n..].iter().all(|&c| c == 0), "n {n}");
        }
    }

    #[test]
    fn many_species_pack_roundtrips_and_validates() {
        for n in SPECIES_OPTIONS {
            let mut w = World::with_species(&[7, 5, 6], Neighborhood::All, 3, n).unwrap();
            w.step(Rule::RandomNeighbor { win_chance: 0.5 });
            let before = snapshot(&w);
            let mut packed = Vec::new();
            w.pack(&mut packed);
            assert_eq!(packed.len(), w.packed_len());
            assert_eq!(packed.len(), packed_len(7 * 5 * 6, n));
            let mut other = World::with_species(&[7, 5, 6], Neighborhood::All, 99, n).unwrap();
            assert!(other.unpack(&packed));
            assert_eq!(snapshot(&other), before);
            assert_eq!(other.counts(), w.counts());
            if n != 4 {
                // A field holding a value of at least `n` is invalid. With 4 colors every 2-bit value is fine.
                let mut bad = packed.clone();
                bad[0] = (bad[0] & 0xF0) | 0x0F;
                assert!(!other.unpack(&bad), "n {n}");
            }
        }
    }

    #[test]
    fn species_count_is_validated_and_limits_the_cell_cap() {
        assert!(matches!(World::with_species(&[3, 3, 3], Neighborhood::Faces, 1, 2), Err(WorldError::BadSpecies(_))));
        assert!(matches!(World::with_species(&[3, 3, 3], Neighborhood::Faces, 1, 12), Err(WorldError::BadSpecies(_))));
        assert!(max_padded_cells(11) < max_padded_cells(5));
        assert!(max_padded_cells(5) < max_padded_cells(3));
    }

    #[test]
    fn reach_is_limited_so_that_no_two_colors_eat_each_other() {
        for n in SPECIES_OPTIONS {
            let mut w = World::with_species(&[3, 3, 3], Neighborhood::Faces, 1, n).unwrap();
            assert_eq!(w.reach(), max_reach(n));
            w.set_reach(0);
            assert_eq!(w.reach(), 1);
            w.set_reach(99);
            assert_eq!(w.reach(), max_reach(n));
        }
        assert_eq!((max_reach(3), max_reach(4), max_reach(8), max_reach(11)), (1, 1, 3, 5));
    }

    #[test]
    fn a_smaller_reach_changes_who_eats_whom() {
        // Eight colors, a cell of color 0 with one color-3 neighbor and nothing else: color 3 eats
        // color 0 only when each color eats the next 3 colors, not the next 2.
        let run = |reach: usize| {
            let mut w = World::with_species(&[5, 5, 5], Neighborhood::Faces, 1, 8).unwrap();
            w.set_wrap(false);
            w.set_reach(reach);
            w.fill_box(&[0, 0, 0], &[4, 4, 4], 0);
            w.fill_box(&[0, 1, 1], &[0, 1, 1], 3);
            w.step(Rule::Threshold { min_neighbors: 1 });
            w.get(&[1, 1, 1])
        };
        assert_eq!(run(3), 3);
        assert_eq!(run(2), 0);
    }
}
