//! Inner loops of the simulation.
//!
//! Both rules reduce to the same question: how many neighbors of a cell are its predator, `k`?
//!
//! * The threshold rule converts the cell when `k` reaches a limit.
//! * The random-neighbor rule picks one neighbor of `N` uniformly and converts with probability
//!   `win` when it is the predator. Averaged over the pick, a cell converts with probability
//!   `k / N * win`, and cells are independent of each other, so drawing one number per cell and
//!   comparing it with `k / N * win` gives exactly the same process without any random memory
//!   access.
//!
//! The neighborhood of all adjacent cells makes `k` a box sum, which is separable: a cell is never
//! its own predator, so `k` is the number of predator-species cells in the `3^d` box around it,
//! and that box sum is three-cell sums along one axis after another. [`box_step`] does this on
//! compact arrays without padding, fused over the low axes so the data stays in cache. Other
//! neighborhoods count neighbor by neighbor over whole rows in [`rows_step`].
//!
//! Everything here works on plain slices, in parallel with rayon, and in fixed-size tasks, so a
//! result never depends on the number of threads.

use std::ops::{Add, Sub};

use rayon::prelude::*;

use super::{Counts, Rule, MAX_SPECIES};

mod many;
pub(super) use many::{box_step_many, rows_step_many};

/// Cells per unit of parallel work, and the target size of a cache-resident block.
pub(super) const TASK_CELLS: usize = 16_384;
/// Rows at least this long take the vectorized neighbor counting path.
const VECTOR_MIN_ROW: usize = 8;
/// Number of random generators advanced together, so the compiler can use vector instructions.
const LANES: usize = 16;

/// A bundle of independent xorshift32 generators that are stepped together.
pub(super) struct LaneRng {
    state: [u32; LANES],
}

/// Scrambles `x` into a well-mixed 32 bit value (the murmur3 finalizer).
pub(super) fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

/// The seed of task `task` in a step that was given `base`.
pub(super) fn task_seed(base: u32, task: usize) -> u32 {
    mix(base ^ mix((task as u32).wrapping_mul(0x9E37_79B9).wrapping_add(1)))
}

/// Breaks the linear relation between successive xorshift outputs with a multiplication.
#[inline(always)]
fn scramble(x: u32) -> u32 {
    let y = x.wrapping_mul(0x9E37_79B1);
    y ^ (y >> 15)
}

impl LaneRng {
    pub(super) fn new(seed: u32) -> Self {
        let mut state = [0u32; LANES];
        for (lane, s) in state.iter_mut().enumerate() {
            *s = mix(seed.wrapping_add((lane as u32 + 1).wrapping_mul(0x9E37_79B9))) | 1;
        }
        LaneRng { state }
    }

    #[inline(always)]
    fn advance(&mut self) {
        for x in &mut self.state {
            let mut v = *x;
            v ^= v << 13;
            v ^= v >> 17;
            v ^= v << 5;
            *x = v;
        }
    }

    /// Fills `out` with uniform whole numbers in `0..2^24`, stored as floats.
    pub(super) fn fill_unit(&mut self, out: &mut [f32]) {
        for block in out.chunks_mut(LANES) {
            self.advance();
            for (o, &x) in block.iter_mut().zip(&self.state) {
                *o = (scramble(x) >> 8) as f32;
            }
        }
    }

    /// Fills `out` with uniformly random species, `species` of them.
    pub(super) fn fill_species(&mut self, out: &mut [u8], species: usize) {
        for block in out.chunks_mut(LANES) {
            self.advance();
            for (o, &x) in block.iter_mut().zip(&self.state) {
                *o = (((scramble(x) >> 8) * species as u32) >> 24) as u8;
            }
        }
    }
}

/// Integer type that holds a neighbor count.
pub(super) trait Counter:
    Copy + Default + Add<Output = Self> + Sub<Output = Self> + From<u8> + Into<f32> + PartialOrd + Send + Sync
{
    /// `value` in this type, or `None` if it is too large to ever be reached by a count.
    fn from_u32(value: u32) -> Option<Self>;
}

impl Counter for u8 {
    fn from_u32(value: u32) -> Option<Self> {
        u8::try_from(value).ok()
    }
}

impl Counter for u16 {
    fn from_u32(value: u32) -> Option<Self> {
        u16::try_from(value).ok()
    }
}

/// What to do with the number of predator neighbors of a cell.
#[derive(Clone, Copy)]
pub(super) enum Decision<T> {
    /// Convert when the count reaches the limit. `None` means the limit cannot be reached.
    Threshold(Option<T>),
    /// Convert when a uniform number in `0..2^24` is below `count * scale`.
    Random { scale: f32 },
}

impl<T: Counter> Decision<T> {
    /// Builds the decision for `rule` in a world where every cell has `neighbors` neighbors.
    pub(super) fn new(rule: Rule, neighbors: usize) -> Self {
        match rule {
            Rule::Threshold { min_neighbors } => Decision::Threshold(T::from_u32(min_neighbors)),
            Rule::RandomNeighbor { win_chance } => {
                Decision::Random { scale: win_chance.clamp(0.0, 1.0) * 16_777_216.0 / neighbors.max(1) as f32 }
            }
        }
    }
}

/// The species that beats `species`.
#[inline(always)]
pub(super) fn predator(species: u8) -> u8 {
    if species == 2 {
        0
    } else {
        species + 1
    }
}

/// Applies `decision` to one row. `src` holds the current species, `k` the predator neighbor counts.
/// Writes the next species to `dst` and returns how many cells of each species it holds.
pub(super) fn decide_row<T: Counter>(
    src: &[u8],
    k: &[T],
    dst: &mut [u8],
    decision: Decision<T>,
    rng: &mut LaneRng,
    random: &mut Vec<f32>,
) -> [u32; 3] {
    match decision {
        Decision::Threshold(Some(cut)) => {
            for ((d, &c), &n) in dst.iter_mut().zip(src).zip(k) {
                *d = if n >= cut { predator(c) } else { c };
            }
        }
        Decision::Threshold(None) => dst.copy_from_slice(src),
        Decision::Random { scale } => {
            random.resize(src.len(), 0.0);
            rng.fill_unit(random);
            for (((d, &c), &n), &r) in dst.iter_mut().zip(src).zip(k).zip(random.iter()) {
                let n: f32 = n.into();
                *d = if r < n * scale { predator(c) } else { c };
            }
        }
    }
    let rock = dst.iter().filter(|&&v| v == 0).count() as u32;
    let paper = dst.iter().filter(|&&v| v == 1).count() as u32;
    [rock, paper, dst.len() as u32 - rock - paper]
}

/// Like [`decide_row`], for the box-sum path, where the counts of all three species are known for
/// every cell and each cell needs the one of its predator. Written as one branch-free update per
/// species so the compiler can use vector instructions.
pub(super) fn decide_box<T: Counter>(
    src: &[u8],
    sums: [&[T]; 3],
    dst: &mut [u8],
    decision: Decision<T>,
    rng: &mut LaneRng,
    random: &mut Vec<f32>,
) -> [u32; 3] {
    dst.copy_from_slice(src);
    match decision {
        Decision::Threshold(Some(cut)) => {
            for species in 0..3u8 {
                let prey = (species + 2) % 3;
                for ((d, &c), &n) in dst.iter_mut().zip(src).zip(sums[species as usize]) {
                    *d = if (c == prey) & (n >= cut) { species } else { *d };
                }
            }
        }
        Decision::Threshold(None) => {}
        Decision::Random { scale } => {
            random.resize(src.len(), 0.0);
            rng.fill_unit(random);
            for species in 0..3u8 {
                let prey = (species + 2) % 3;
                for (((d, &c), &n), &r) in dst.iter_mut().zip(src).zip(sums[species as usize]).zip(random.iter()) {
                    let n: f32 = n.into();
                    *d = if (c == prey) & (r < n * scale) { species } else { *d };
                }
            }
        }
    }
    let rock = dst.iter().filter(|&&v| v == 0).count() as u32;
    let paper = dst.iter().filter(|&&v| v == 1).count() as u32;
    [rock, paper, dst.len() as u32 - rock - paper]
}

fn add3(out: &mut [u8], a: &[u8], b: &[u8], c: &[u8]) {
    for (((o, &x), &y), &z) in out.iter_mut().zip(a).zip(b).zip(c) {
        *o = x + y + z;
    }
}

fn add2(out: &mut [u8], a: &[u8], b: &[u8]) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = x + y;
    }
}

/// Three-cell sum along one axis of a block of `n` layers of `s` cells each. At the ends of the
/// axis the sum wraps around, or with `wrap` off it simply has fewer terms.
fn pass_one_block(inp: &[u8], out: &mut [u8], n: usize, s: usize, wrap: bool) {
    if n == 1 {
        if wrap {
            add3(out, inp, inp, inp);
        } else {
            out.copy_from_slice(inp);
        }
        return;
    }
    if n >= 3 {
        add3(&mut out[s..(n - 1) * s], &inp[..(n - 2) * s], &inp[s..(n - 1) * s], &inp[2 * s..]);
    }
    let last = (n - 1) * s;
    if wrap {
        add3(&mut out[..s], &inp[last..], &inp[..s], &inp[s..2 * s]);
        add3(&mut out[last..], &inp[last - s..last], &inp[last..], &inp[..s]);
    } else {
        add2(&mut out[..s], &inp[..s], &inp[s..2 * s]);
        add2(&mut out[last..], &inp[last - s..last], &inp[last..]);
    }
}

/// [`pass_one_block`] over every block of an array whose length is a multiple of `n * s`.
fn pass_blocks(inp: &[u8], out: &mut [u8], n: usize, s: usize, wrap: bool) {
    for (i, o) in inp.chunks(n * s).zip(out.chunks_mut(n * s)) {
        pass_one_block(i, o, n, s, wrap);
    }
}

/// Three-cell sum along one axis for the layers `first..` that `out` holds, where the array is
/// made of blocks of `n` layers of `s` cells.
fn pass_layers(inp: &[u8], out: &mut [u8], first: usize, n: usize, s: usize, wrap: bool) {
    for (j, o) in out.chunks_mut(s).enumerate() {
        let g = first + j;
        let (block, l) = (g / n, g % n);
        let layer = |m: usize| &inp[(block * n + m) * s..][..s];
        match (wrap, l > 0, l + 1 < n) {
            (true, _, _) => add3(o, layer((l + n - 1) % n), layer(l), layer((l + 1) % n)),
            (false, true, true) => add3(o, layer(l - 1), layer(l), layer(l + 1)),
            (false, true, false) => add2(o, layer(l - 1), layer(l)),
            (false, false, true) => add2(o, layer(l), layer(l + 1)),
            (false, false, false) => o.copy_from_slice(layer(l)),
        }
    }
}

/// Axis 0 pass over a block made of whole rows of `n0` cells: for every cell, the number of cells of
/// `species` among itself and its two neighbors in the row, with the same end handling as
/// [`pass_one_block`]. The bulk is one flat loop, and the row ends are fixed up afterwards.
fn axis0_sum(src: &[u8], species: u8, wrap: bool, n0: usize, out: &mut [u8]) {
    let len = src.len();
    let ind = |c: u8| (c == species) as u8;
    if n0 == 1 {
        for (o, &c) in out.iter_mut().zip(src) {
            *o = if wrap { 3 * ind(c) } else { ind(c) };
        }
        return;
    }
    for (((o, &p), &m), &q) in out[1..len - 1].iter_mut().zip(&src[..len - 2]).zip(&src[1..len - 1]).zip(&src[2..]) {
        *o = ind(p) + ind(m) + ind(q);
    }
    for b in (0..len).step_by(n0) {
        let (first, last) = (ind(src[b]) + ind(src[b + 1]), ind(src[b + n0 - 2]) + ind(src[b + n0 - 1]));
        if wrap {
            out[b] = first + ind(src[b + n0 - 1]);
            out[b + n0 - 1] = last + ind(src[b]);
        } else {
            out[b] = first;
            out[b + n0 - 1] = last;
        }
    }
}

/// Splits `buf` into disjoint pieces, one per range of rows, each running from the first cell of
/// its first row to the last cell of its last row. The ranges must be increasing and not overlap.
/// Returns `(task, offset, piece)`.
fn split_rows<'a>(
    buf: &'a mut [u8],
    row_starts: &[u32],
    n0: usize,
    ranges: &[std::ops::Range<usize>],
) -> Vec<(usize, usize, &'a mut [u8])> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut rest = buf;
    let mut consumed = 0;
    for (task, range) in ranges.iter().enumerate() {
        let lo = row_starts[range.start] as usize;
        let hi = row_starts[range.end - 1] as usize + n0;
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(lo - consumed);
        let (mine, tail) = tail.split_at_mut(hi - lo);
        rest = tail;
        consumed = hi;
        out.push((task, lo, mine));
    }
    out
}

/// Row ranges of `rows_per_task` rows each, covering `rows` rows.
fn even_ranges(rows: usize, rows_per_task: usize) -> Vec<std::ops::Range<usize>> {
    (0..rows.div_ceil(rows_per_task)).map(|t| t * rows_per_task..((t + 1) * rows_per_task).min(rows)).collect()
}

fn add_counts(a: [u32; 3], b: [u32; 3]) -> [u32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn add_all(mut a: Counts, b: Counts) -> Counts {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

/// Fills every interior cell with a random species and returns the species counts.
pub(super) fn randomize(cells: &mut [u8], row_starts: &[u32], n0: usize, base_seed: u32, species: usize) -> Counts {
    let ranges = even_ranges(row_starts.len(), (TASK_CELLS / n0).max(1));
    split_rows(cells, row_starts, n0, &ranges)
        .into_par_iter()
        .map(|(task, lo, piece)| {
            let mut rng = LaneRng::new(task_seed(base_seed, task));
            let mut counts = [0u32; MAX_SPECIES];
            for &start in &row_starts[ranges[task].clone()] {
                let row = &mut piece[start as usize - lo..][..n0];
                rng.fill_species(row, species);
                for &v in row.iter() {
                    counts[v as usize] += 1;
                }
            }
            counts
        })
        .reduce(|| [0; MAX_SPECIES], add_all)
}

/// Fills the world with random squares of side `block` (the last ones in each direction may be cut
/// short), each holding one random species, and returns the species counts. The species of a square
/// depends only on the seed and the square's place, so the result is independent of the task split.
#[allow(clippy::too_many_arguments)]
pub(super) fn randomize_blocks(
    cells: &mut [u8],
    row_starts: &[u32],
    sizes: &[usize],
    strides: &[usize],
    base_seed: u32,
    species: usize,
    block: usize,
) -> Counts {
    let n0 = sizes[0];
    // Squares along each axis, and the step in the square numbering along each axis.
    let across: Vec<usize> = sizes.iter().map(|&s| s.div_ceil(block)).collect();
    let mut place = vec![1usize; sizes.len()];
    for d in 1..sizes.len() {
        place[d] = place[d - 1] * across[d - 1];
    }
    let ranges = even_ranges(row_starts.len(), (TASK_CELLS / n0).max(1));
    split_rows(cells, row_starts, n0, &ranges)
        .into_par_iter()
        .map(|(task, lo, piece)| {
            let mut counts = [0u32; MAX_SPECIES];
            for &start in &row_starts[ranges[task].clone()] {
                let start = start as usize;
                // The squares this row passes through, found from the row's other coordinates.
                let mut id = 0usize;
                for d in 1..sizes.len() {
                    let c = (start / strides[d]) % (sizes[d] + 2) - 1;
                    id += c / block * place[d];
                }
                let row = &mut piece[start - lo..][..n0];
                for (b, chunk) in row.chunks_mut(block).enumerate() {
                    let h = mix(base_seed ^ mix(((id + b) as u32).wrapping_mul(0x9E37_79B9).wrapping_add(1)));
                    let v = ((u64::from(h) * species as u64) >> 32) as u8;
                    chunk.fill(v);
                    counts[v as usize] += chunk.len() as u32;
                }
            }
            counts
        })
        .reduce(|| [0; MAX_SPECIES], add_all)
}

/// Copies the interior cells, row by row, into the compact array `out` (no borders).
pub(super) fn gather_compact(cells: &[u8], row_starts: &[u32], n0: usize, out: &mut [u8]) {
    let rows_per_task = (TASK_CELLS / n0).max(1);
    out.par_chunks_mut(rows_per_task * n0).enumerate().for_each(|(task, chunk)| {
        for (rr, row) in chunk.chunks_mut(n0).enumerate() {
            let start = row_starts[task * rows_per_task + rr] as usize;
            row.copy_from_slice(&cells[start..start + n0]);
        }
    });
}

/// The reverse of [`gather_compact`]: writes the compact array into the interior rows.
pub(super) fn scatter_compact(cells: &mut [u8], row_starts: &[u32], n0: usize, compact: &[u8]) {
    let ranges = even_ranges(row_starts.len(), (TASK_CELLS / n0).max(1));
    split_rows(cells, row_starts, n0, &ranges).into_par_iter().for_each(|(task, lo, piece)| {
        for r in ranges[task].clone() {
            let start = row_starts[r] as usize;
            piece[start - lo..][..n0].copy_from_slice(&compact[r * n0..(r + 1) * n0]);
        }
    });
}

/// How many cells of each species the compact array holds. Every value must be below `MAX_SPECIES`.
pub(super) fn count_species(compact: &[u8]) -> Counts {
    compact
        .par_chunks(TASK_CELLS * 4)
        .map(|chunk| {
            let mut counts = [0u32; MAX_SPECIES];
            for &v in chunk {
                counts[(v as usize).min(MAX_SPECIES - 1)] += 1;
            }
            counts
        })
        .reduce(|| [0; MAX_SPECIES], add_all)
}

/// True when every cell is below `limit`.
pub(super) fn all_below(compact: &[u8], limit: u8) -> bool {
    compact.par_chunks(TASK_CELLS * 4).all(|chunk| chunk.iter().all(|&v| v < limit))
}

/// Packs a compact array into `bits` bits per cell (2 or 4), lowest bits first.
pub(super) fn pack_cells(compact: &[u8], out: &mut [u8], bits: usize) {
    let per = 8 / bits;
    out.par_chunks_mut(TASK_CELLS).enumerate().for_each(|(i, chunk)| {
        let source = &compact[(i * TASK_CELLS * per).min(compact.len())..];
        for (byte, group) in chunk.iter_mut().zip(source.chunks(per)) {
            let mut b = 0u8;
            for (k, &c) in group.iter().enumerate() {
                b |= c << (bits * k);
            }
            *byte = b;
        }
    });
}

/// The reverse of [`pack_cells`].
pub(super) fn unpack_cells(packed: &[u8], compact: &mut [u8], bits: usize) {
    let per = 8 / bits;
    let mask = (1u8 << bits) - 1;
    compact.par_chunks_mut(TASK_CELLS * per).enumerate().for_each(|(i, chunk)| {
        for (group, &byte) in chunk.chunks_mut(per).zip(&packed[i * TASK_CELLS..]) {
            for (k, c) in group.iter_mut().enumerate() {
                *c = (byte >> (bits * k)) & mask;
            }
        }
    });
}

/// One step for neighborhoods that are counted neighbor by neighbor. `cells` must have valid
/// borders. Results go to `next`, and the new species counts are returned.
pub(super) fn rows_step(
    cells: &[u8],
    row_starts: &[u32],
    deltas: &[isize],
    n0: usize,
    next: &mut [u8],
    rule: Rule,
    base_seed: u32,
) -> [u32; 3] {
    let decision = Decision::<u8>::new(rule, deltas.len());
    let ranges = even_ranges(row_starts.len(), (TASK_CELLS / n0).max(1));
    split_rows(next, row_starts, n0, &ranges)
        .into_par_iter()
        .map(|(task, lo, piece)| {
            let mut rng = LaneRng::new(task_seed(base_seed, task));
            let (mut pred, mut k, mut random) = (vec![0u8; n0], vec![0u8; n0], Vec::new());
            let mut counts = [0u32; 3];
            for &start in &row_starts[ranges[task].clone()] {
                let start = start as usize;
                let row = &cells[start..start + n0];
                if n0 >= VECTOR_MIN_ROW {
                    for (p, &c) in pred.iter_mut().zip(row) {
                        *p = predator(c);
                    }
                    k.fill(0);
                    for &d in deltas {
                        let a = (start as isize + d) as usize;
                        for ((n, &nb), &p) in k.iter_mut().zip(&cells[a..a + n0]).zip(&pred) {
                            *n += (nb == p) as u8;
                        }
                    }
                } else {
                    for (x, (n, &c)) in k.iter_mut().zip(row).enumerate() {
                        let p = predator(c);
                        *n = deltas.iter().filter(|&&d| cells[(start as isize + d) as usize + x] == p).count() as u8;
                    }
                }
                let dst = &mut piece[start - lo..][..n0];
                counts = add_counts(counts, decide_row(row, &k, dst, decision, &mut rng, &mut random));
            }
            counts
        })
        .reduce(|| [0; 3], add_counts)
}

/// Everything [`box_step`] needs to know about the world.
pub(super) struct BoxWorld<'a> {
    pub sizes: &'a [usize],
    pub wrap: bool,
    pub rule: Rule,
    pub cells: &'a [u8],
    pub row_starts: &'a [u32],
}

/// One step for the neighborhood of all adjacent cells, using separable box sums.
///
/// `T` must hold `3^d`. `scratch` is reused between steps. The result is written to the interior
/// rows of `next`, and the new species counts are returned.
pub(super) fn box_step<T: Counter>(w: &BoxWorld, next: &mut [u8], scratch: &mut Vec<u8>, base_seed: u32) -> [u32; 3] {
    let BoxWorld { sizes, wrap, rule, cells, row_starts } = *w;
    let d = sizes.len();
    let (n0, n_last) = (sizes[0], sizes[d - 1]);
    let total: usize = sizes.iter().product();
    // With wrap-around the three species counts add up to 3^d, so two channels are enough.
    let channels: &[u8] = if wrap { &[0, 1] } else { &[0, 1, 2] };
    let ch = channels.len();
    scratch.resize(2 * ch * total, 0);
    let (g, h) = scratch.split_at_mut(ch * total);

    // Stage 1: sum over axes 0 to d-3. A block of `low` cells holds all of those axes for one
    // position of the last two, so blocks are independent and small enough to stay in cache.
    let low: usize = sizes[..d - 2].iter().product();
    let rows_per_block = low / n0;
    let blocks_per_task = (TASK_CELLS / low).max(1);
    let task_len = blocks_per_task * low;
    let tasks = total.div_ceil(task_len);
    let mut per_channel: Vec<_> = g.chunks_mut(total).map(|c| c.chunks_mut(task_len)).collect();
    let stage1: Vec<Vec<&mut [u8]>> =
        (0..tasks).map(|_| per_channel.iter_mut().map(|it| it.next().expect("equal splits")).collect()).collect();
    stage1.into_par_iter().enumerate().for_each_init(
        || vec![0u8; (ch + 1) * task_len],
        |tmp, (task, mut outs)| {
            let blocks_here = outs[0].len() / low;
            for j in 0..blocks_here {
                let block = task * blocks_per_task + j;
                let rows = block * rows_per_block..(block + 1) * rows_per_block;
                let off = j * low;
                let (temps, gathered) = tmp.split_at_mut(ch * task_len);
                let gathered = &mut gathered[..low];
                for (rr, r) in rows.enumerate() {
                    let start = row_starts[r] as usize;
                    gathered[rr * n0..(rr + 1) * n0].copy_from_slice(&cells[start..start + n0]);
                }
                for (c, (out, temp)) in outs.iter_mut().zip(temps.chunks_mut(task_len)).enumerate() {
                    // Alternate between the output and the temporary so the last pass lands in the output.
                    let passes = d - 2;
                    let (mut a, mut b): (&mut [u8], &mut [u8]) = if passes % 2 == 1 {
                        (&mut out[off..off + low], &mut temp[off..off + low])
                    } else {
                        (&mut temp[off..off + low], &mut out[off..off + low])
                    };
                    axis0_sum(gathered, channels[c], wrap, n0, a);
                    let mut stride = n0;
                    for &n in &sizes[1..d - 2] {
                        pass_blocks(a, b, n, stride, wrap);
                        stride *= n;
                        std::mem::swap(&mut a, &mut b);
                    }
                }
            }
        },
    );

    // Stage 2: sum over axis d-2, across blocks.
    let (n_mid, layer_cells) = (sizes[d - 2], low);
    let layers_per_task = (TASK_CELLS / layer_cells).max(1);
    let mut jobs = Vec::new();
    for (gin, hout) in g.chunks(total).zip(h.chunks_mut(total)) {
        for (t, piece) in hout.chunks_mut(layers_per_task * layer_cells).enumerate() {
            jobs.push((gin, t * layers_per_task, piece));
        }
    }
    jobs.into_par_iter().for_each(|(gin, first, piece)| pass_layers(gin, piece, first, n_mid, layer_cells, wrap));

    // Stage 3: sum over the last axis and apply the rule. A task is a run of whole rows inside one
    // layer, so every array it reads is a single contiguous range.
    let h: &[u8] = h;
    let decision = Decision::<T>::new(rule, 3usize.pow(d as u32) - 1);
    let v = T::from_u32(3u32.pow(d as u32)).expect("the counter type holds 3^d");
    let rows_per_layer = total / n_last / n0;
    let layer_size = rows_per_layer * n0;
    let rows_per_task = (TASK_CELLS / n0).max(1);
    let ranges: Vec<_> = (0..n_last)
        .flat_map(|layer| {
            (0..rows_per_layer.div_ceil(rows_per_task)).map(move |part| {
                let first = layer * rows_per_layer + part * rows_per_task;
                first..(first + rows_per_task).min((layer + 1) * rows_per_layer)
            })
        })
        .collect();
    let zeros = vec![0u8; rows_per_task * n0];
    split_rows(next, row_starts, n0, &ranges)
        .into_par_iter()
        .map(|(task, lo, piece)| {
            let rows = ranges[task].clone();
            let mut rng = LaneRng::new(task_seed(base_seed, task));
            let len = rows.len() * n0;
            let layer = rows.start / rows_per_layer;
            let within = (rows.start % rows_per_layer) * n0;
            let (before, after) = if wrap {
                (Some((layer + n_last - 1) % n_last), Some((layer + 1) % n_last))
            } else {
                ((layer > 0).then(|| layer - 1), (layer + 1 < n_last).then_some(layer + 1))
            };
            let mut sums: Vec<Vec<T>> = vec![vec![T::default(); len]; 3];
            for c in 0..ch {
                let get =
                    |m: Option<usize>| m.map_or(&zeros[..len], |m| &h[c * total + m * layer_size + within..][..len]);
                let (a, b, e) = (get(before), get(Some(layer)), get(after));
                for (((o, &x), &y), &z) in sums[c].iter_mut().zip(a).zip(b).zip(e) {
                    *o = T::from(x) + T::from(y) + T::from(z);
                }
            }
            if wrap {
                let (head, tail) = sums.split_at_mut(2);
                for ((o, &x), &y) in tail[0].iter_mut().zip(&head[0]).zip(&head[1]) {
                    *o = v - x - y;
                }
            }
            let mut src = vec![0u8; len];
            for (rr, r) in rows.enumerate() {
                let start = row_starts[r] as usize;
                src[rr * n0..(rr + 1) * n0].copy_from_slice(&cells[start..start + n0]);
            }
            let mut dst = vec![0u8; len];
            let counts =
                decide_box(&src, [&sums[0], &sums[1], &sums[2]], &mut dst, decision, &mut rng, &mut Vec::new());
            for (rr, r) in ranges[task].clone().enumerate() {
                let start = row_starts[r] as usize;
                piece[start - lo..][..n0].copy_from_slice(&dst[rr * n0..(rr + 1) * n0]);
            }
            counts
        })
        .reduce(|| [0; 3], add_counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn correlation(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().map(|&v| v as f64).sum::<f64>() / n, b.iter().map(|&v| v as f64).sum::<f64>() / n);
        let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.iter().zip(b) {
            let (dx, dy) = (x as f64 - ma, y as f64 - mb);
            cov += dx * dy;
            va += dx * dx;
            vb += dy * dy;
        }
        cov / (va * vb).sqrt()
    }

    #[test]
    fn lane_generator_is_uniform_and_uncorrelated() {
        // Rows of 16 numbers, one per lane. Every lane's next number lands one row further on, so
        // correlations along a lane or between neighboring lanes would show up as stripes.
        let rows = 40_000;
        let mut rng = LaneRng::new(12345);
        let mut data = vec![0f32; rows * LANES];
        rng.fill_unit(&mut data);
        let column = |lane: usize, shift: usize| -> Vec<f32> {
            (0..rows - 1).map(|r| data[(r + shift) * LANES + lane]).collect()
        };
        let mean = data.iter().map(|&v| v as f64).sum::<f64>() / data.len() as f64;
        assert!((mean / 16_777_216.0 - 0.5).abs() < 0.002, "mean {mean}");
        for lane in 0..LANES {
            let down = correlation(&column(lane, 0), &column(lane, 1));
            let across = correlation(&column(lane, 0), &column((lane + 1) % LANES, 0));
            assert!(down.abs() < 0.02, "lane {lane} along the lane: {down}");
            assert!(across.abs() < 0.02, "lane {lane} to the next lane: {across}");
        }
    }
}
