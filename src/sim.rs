//! The N-dimensional rock-paper-scissors cellular automaton.
//!
//! The world is a box of `d` dimensions (3 to 6), each with its own size, and every axis wraps
//! around. Each cell is rock (0), paper (1) or scissors (2); paper covers rock, scissors cut
//! paper and rock crushes scissors, so the predator of species `s` is `(s + 1) % 3`.
//!
//! # Storage
//!
//! Every axis is stored with a one-cell border that mirrors the opposite face. A neighbor lookup
//! is then a plain index offset, and the wrap-around is paid for once per step in
//! [`World::step`] instead of once per neighbor. With wrap-around off the border holds a wall value instead.

use std::fmt;
use std::sync::Mutex;

/// Smallest number of dimensions a world can have.
pub const MIN_DIMS: usize = 3;
/// Largest number of dimensions a world can have.
pub const MAX_DIMS: usize = 6;
/// Largest size of any single dimension.
pub const MAX_SIZE: usize = 512;
/// Upper bound on the padded cell count, which keeps memory use and step time sane.
pub const MAX_PADDED_CELLS: usize = 64_000_000;
/// Cells handled by one unit of parallel work. Fixed, so results never depend on the thread count.
const CHUNK_CELLS: usize = 16_384;
/// Border value used when wrap-around is off. It is not a species, so it never beats anything.
const WALL: u8 = 3;
/// Rows at least this long use the vectorized threshold path.
const VECTOR_MIN_ROW: usize = 8;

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
    /// The padded cell count exceeds [`MAX_PADDED_CELLS`].
    TooLarge(usize),
}

impl fmt::Display for WorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorldError::BadDimensionCount(d) => {
                write!(f, "{d} dimensions requested, expected {MIN_DIMS} to {MAX_DIMS}")
            }
            WorldError::BadSize(s) => write!(f, "dimension size {s} is not in 1..={MAX_SIZE}"),
            WorldError::TooLarge(n) => write!(f, "{n} padded cells exceeds the limit of {MAX_PADDED_CELLS}"),
        }
    }
}

impl std::error::Error for WorldError {}

/// Number of cells including the mirrored border, for a set of dimension sizes.
pub fn padded_cells(sizes: &[usize]) -> usize {
    sizes.iter().map(|s| s + 2).product()
}

/// Small, fast xorshift generator. Quality is plenty for a cellular automaton.
#[derive(Clone, Debug)]
pub struct Rng(u32);

impl Rng {
    /// Creates a generator. Any seed works; zero is remapped.
    pub fn new(seed: u32) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9 } else { seed })
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// A uniform 24 bit value.
    #[inline(always)]
    fn next_24(&mut self) -> u32 {
        self.next_u32() >> 8
    }

    /// A uniform value in `0..n` for `n` up to 2^24.
    #[inline(always)]
    fn below(&mut self, n: usize) -> usize {
        ((self.next_24() as u64 * n as u64) >> 24) as usize
    }
}

#[inline(always)]
fn predator(species: u8) -> u8 {
    if species == 2 {
        0
    } else {
        species + 1
    }
}

/// A world of rock, paper and scissors cells.
#[derive(Clone, Debug)]
pub struct World {
    sizes: Vec<usize>,
    strides: Vec<usize>,
    neighborhood: Neighborhood,
    cells: Vec<u8>,
    next: Vec<u8>,
    /// Padded index of the first interior cell of every row along axis 0. Padded indices always
    /// fit in 32 bits ([`MAX_PADDED_CELLS`]), which halves the memory of these lists.
    row_starts: Vec<u32>,
    /// For each axis, the padded indices whose border cell must be refreshed.
    slabs: Vec<Vec<u32>>,
    deltas: Vec<isize>,
    rng: Rng,
    wrap: bool,
    counts: [u32; 3],
    generation: u64,
    threads: usize,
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

impl World {
    /// Creates a randomized world with the given size along every dimension.
    pub fn new(sizes: &[usize], neighborhood: Neighborhood, seed: u32) -> Result<Self, WorldError> {
        let dims = sizes.len();
        if !(MIN_DIMS..=MAX_DIMS).contains(&dims) {
            return Err(WorldError::BadDimensionCount(dims));
        }
        if let Some(&bad) = sizes.iter().find(|&&s| s == 0 || s > MAX_SIZE) {
            return Err(WorldError::BadSize(bad));
        }
        let padded = padded_cells(sizes);
        if padded > MAX_PADDED_CELLS {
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
            slabs.push(enum_bases(&axes, &l, &h, &strides));
        }

        let deltas = build_deltas(dims, &strides, neighborhood);
        let mut world = World {
            sizes: sizes.to_vec(),
            strides,
            neighborhood,
            cells: vec![0; padded],
            next: vec![0; padded],
            row_starts,
            slabs,
            deltas,
            rng: Rng::new(seed),
            wrap: true,
            counts: [0; 3],
            generation: 0,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        };
        world.randomize();
        Ok(world)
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

    /// Number of rock, paper and scissors cells.
    pub fn counts(&self) -> [u32; 3] {
        self.counts
    }

    /// Steps taken since the last [`World::randomize`].
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Limits the number of threads used by [`World::step`]. The result does not depend on it.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// Seeds the generator, so the next [`World::randomize`] is reproducible.
    pub fn reseed(&mut self, seed: u32) {
        self.rng = Rng::new(seed);
    }

    /// Fills the world with uniformly random species and resets the generation counter.
    pub fn randomize(&mut self) {
        let n0 = self.sizes[0];
        let mut counts = [0u32; 3];
        for &start in &self.row_starts {
            let start = start as usize;
            for cell in &mut self.cells[start..start + n0] {
                let v = (((self.rng.next_24() as u64) * 3) >> 24) as u8;
                *cell = v;
                counts[v as usize] += 1;
            }
        }
        self.counts = counts;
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

    /// Raw padded cell storage, and the stride of every axis in it.
    pub(crate) fn padded(&self) -> (&[u8], &[usize]) {
        (&self.cells, &self.strides)
    }

    /// Refreshes the border cells so that every interior neighbor lookup is in range. With wrap-around
    /// they mirror the opposite face; without it they hold [`WALL`], which is nobody's predator.
    fn sync_borders(&mut self) {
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
    /// The rows of the world are split into fixed-size chunks that are computed on all available
    /// cores. Every chunk draws random numbers from its own generator, which is seeded from the
    /// world's generator in chunk order, so the outcome is the same for any number of threads.
    pub fn step(&mut self, rule: Rule) -> bool {
        self.sync_borders();
        let n0 = self.sizes[0];
        let rows = self.row_starts.len();
        let rows_per_chunk = (CHUNK_CELLS / n0).max(1);
        let chunks = rows.div_ceil(rows_per_chunk);
        let seeds: Vec<u32> = (0..chunks).map(|_| self.rng.next_u32() | 1).collect();
        let threshold = match rule {
            Rule::RandomNeighbor { win_chance } => (win_chance.clamp(0.0, 1.0) * 16_777_216.0) as u32,
            Rule::Threshold { min_neighbors } => min_neighbors,
        };
        let is_threshold = matches!(rule, Rule::Threshold { .. });

        let cells = &self.cells[..];
        let deltas = &self.deltas[..];
        let row_starts = &self.row_starts[..];

        // Cut the output buffer into one disjoint piece per chunk. Each piece starts at the first
        // cell of the chunk's first row and ends at the last cell of its last row, so the workers
        // write results in place and nothing has to be copied afterwards.
        let mut jobs: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(chunks);
        let mut rest: &mut [u8] = &mut self.next[..];
        let mut consumed = 0;
        for chunk in 0..chunks {
            let rows_here = chunk * rows_per_chunk..((chunk + 1) * rows_per_chunk).min(rows);
            let lo = row_starts[rows_here.start] as usize;
            let hi = row_starts[rows_here.end - 1] as usize + n0;
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(lo - consumed);
            let (mine, tail) = tail.split_at_mut(hi - lo);
            rest = tail;
            consumed = hi;
            jobs.push((chunk, lo, mine));
        }

        let work = |(chunk, lo, out): (usize, usize, &mut [u8])| -> [u32; 3] {
            let range = chunk * rows_per_chunk..((chunk + 1) * rows_per_chunk).min(rows);
            let mut counts = [0u32; 3];
            let mut rng = Rng::new(seeds[chunk]);
            // Scratch rows for the vectorized threshold path.
            let (mut pred, mut cnt) = (vec![0u8; n0], vec![0u16; n0]);
            for &start in &row_starts[range] {
                let start = start as usize;
                let dst = &mut out[start - lo..start - lo + n0];
                if is_threshold && n0 >= VECTOR_MIN_ROW {
                    // Compare a whole row against each neighbor offset in turn. Every inner loop
                    // runs over contiguous memory, which the compiler turns into SIMD code.
                    let row = &cells[start..start + n0];
                    for (p, &s) in pred.iter_mut().zip(row) {
                        *p = predator(s);
                    }
                    cnt.fill(0);
                    for &d in deltas {
                        let a = (start as isize + d) as usize;
                        for ((c, &nb), &p) in cnt.iter_mut().zip(&cells[a..a + n0]).zip(&pred) {
                            *c += (nb == p) as u16;
                        }
                    }
                    for (((&c, &p), &s), o) in cnt.iter().zip(&pred).zip(row).zip(dst.iter_mut()) {
                        let v = if c as u32 >= threshold { p } else { s };
                        *o = v;
                        counts[v as usize] += 1;
                    }
                    continue;
                }
                for (k, o) in dst.iter_mut().enumerate() {
                    let i = start + k;
                    let s = cells[i];
                    let pr = predator(s);
                    let v = if is_threshold {
                        let mut c = 0u32;
                        for &d in deltas {
                            c += (cells[(i as isize + d) as usize] == pr) as u32;
                        }
                        if c >= threshold {
                            pr
                        } else {
                            s
                        }
                    } else {
                        let j = (i as isize + deltas[rng.below(deltas.len())]) as usize;
                        if cells[j] == pr && rng.next_24() < threshold {
                            pr
                        } else {
                            s
                        }
                    };
                    *o = v;
                    counts[v as usize] += 1;
                }
            }
            counts
        };

        let workers = self.threads.min(chunks);
        let mut counts = [0u32; 3];
        if workers <= 1 {
            for job in jobs {
                let part = work(job);
                counts.iter_mut().zip(part).for_each(|(t, p)| *t += p);
            }
        } else {
            let queue = Mutex::new(jobs.into_iter());
            let work = &work;
            let totals = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut total = [0u32; 3];
                            loop {
                                let job = queue.lock().expect("a worker panicked").next();
                                let Some(job) = job else { break };
                                let part = work(job);
                                total.iter_mut().zip(part).for_each(|(t, p)| *t += p);
                            }
                            total
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("a worker panicked")).collect::<Vec<_>>()
            });
            for part in totals {
                counts.iter_mut().zip(part).for_each(|(t, p)| *t += p);
            }
        }

        std::mem::swap(&mut self.cells, &mut self.next);
        self.counts = counts;
        self.generation += 1;
        counts.contains(&0)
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
            let mut tally = [0u32; 3];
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
    fn random_rule_reaches_every_neighbor() {
        // With 728 neighbors a 32 bit multiplication would wrap and only reach the first 256.
        let mut rng = Rng::new(1);
        let mut seen = vec![false; 728];
        for _ in 0..200_000 {
            seen[rng.below(728)] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn extinction_is_reported() {
        let mut w = World::new(&[3, 3, 3], Neighborhood::Faces, 5).unwrap();
        // Make the whole world rock, so paper and scissors are extinct from the start.
        w.cells.iter_mut().for_each(|c| *c = 0);
        assert!(w.step(Rule::Threshold { min_neighbors: 99 }));
        assert_eq!(w.counts(), [27, 0, 0]);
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
}
