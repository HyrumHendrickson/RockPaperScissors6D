//! Steps for worlds with more than three species.
//!
//! With `n` species, species `s` is beaten by `s + 1` up to `s + k` (around the cycle), where
//! `k = (n - 1) / 2`. For every cell the step needs, for each of its `k` predators, how many
//! neighbors hold that species. Call that count `rel[j - 1]` for the predator `s + j`.
//!
//! * The random-neighbor rule picks one neighbor of the `N` a cell has and converts when it is a
//!   predator, into that predator's species. Averaged over the pick, the cell converts into
//!   predator `j` with probability `rel_j / N * win`, and cells are independent, so one uniform
//!   number per cell is compared with the running total `rel_1 + ... + rel_j` to choose.
//! * The threshold rule converts when the predators together reach the limit, into the predator
//!   with the most neighbors (the nearest one when they tie).
//!
//! The all-adjacent neighborhood counts every species with the same separable box sums as the
//! three-species path in the parent module, one channel per species (one fewer with wrap-around,
//! because the counts add up to `3^d`). The other neighborhoods count neighbor by neighbor.

use super::*;
use crate::sim::predator_count;

/// Species `c` moved `j` places along the cycle of `n` species. `j` must be below `n`.
#[inline(always)]
fn ahead(c: u8, j: usize, n: usize) -> u8 {
    let s = c as usize + j;
    (if s >= n { s - n } else { s }) as u8
}

/// Applies `decision` to a run of cells. `src` holds the current species and `rel[j - 1]` the number
/// of neighbors that hold predator `j`. Writes the next species to `dst` and returns the counts.
#[allow(clippy::too_many_arguments)]
fn decide_many<T: Counter>(
    src: &[u8],
    rel: &[Vec<T>],
    dst: &mut [u8],
    n: usize,
    decision: Decision<T>,
    team: bool,
    rng: &mut LaneRng,
    random: &mut Vec<f32>,
) -> Counts {
    match decision {
        Decision::Threshold(Some(cut)) => {
            for (x, (d, &c)) in dst.iter_mut().zip(src).enumerate() {
                let (mut total, mut best, mut best_count) = (T::default(), 0, T::default());
                for (j, r) in rel.iter().enumerate() {
                    let v = r[x];
                    total = total + v;
                    if v > best_count {
                        (best, best_count) = (j + 1, v);
                    }
                }
                // Without teaming up only the strongest predator counts, not all of them together.
                let reach = if team { total } else { best_count };
                *d = if reach >= cut { ahead(c, best, n) } else { c };
            }
        }
        Decision::Threshold(None) => dst.copy_from_slice(src),
        Decision::Random { scale } => {
            random.resize(src.len(), 0.0);
            rng.fill_unit(random);
            for (x, ((d, &c), &u)) in dst.iter_mut().zip(src).zip(random.iter()).enumerate() {
                *d = c;
                if !team {
                    let (mut best, mut best_count) = (0, T::default());
                    for (j, r) in rel.iter().enumerate() {
                        if r[x] > best_count {
                            (best, best_count) = (j + 1, r[x]);
                        }
                    }
                    let v: f32 = best_count.into();
                    if best > 0 && u < v * scale {
                        *d = ahead(c, best, n);
                    }
                    continue;
                }
                let mut running = 0.0f32;
                for (j, r) in rel.iter().enumerate() {
                    let v: f32 = r[x].into();
                    running += v;
                    if u < running * scale {
                        *d = ahead(c, j + 1, n);
                        break;
                    }
                }
            }
        }
    }
    let mut counts = [0u32; MAX_SPECIES];
    for &v in dst.iter() {
        counts[v as usize] += 1;
    }
    counts
}

/// One step for the neighborhoods counted neighbor by neighbor. `cells` must have valid borders.
#[allow(clippy::too_many_arguments)]
pub(in crate::sim) fn rows_step_many(
    cells: &[u8],
    row_starts: &[u32],
    deltas: &[isize],
    n0: usize,
    next: &mut [u8],
    rule: Rule,
    base_seed: u32,
    species: usize,
    team: bool,
) -> Counts {
    let decision = Decision::<u8>::new(rule, deltas.len());
    let k = predator_count(species);
    let ranges = even_ranges(row_starts.len(), (TASK_CELLS / n0).max(1));
    split_rows(next, row_starts, n0, &ranges)
        .into_par_iter()
        .map(|(task, lo, piece)| {
            let mut rng = LaneRng::new(task_seed(base_seed, task));
            let mut rel = vec![vec![0u8; n0]; k];
            let (mut random, mut counts) = (Vec::new(), [0u32; MAX_SPECIES]);
            for &start in &row_starts[ranges[task].clone()] {
                let start = start as usize;
                let row = &cells[start..start + n0];
                for r in &mut rel {
                    r.fill(0);
                }
                for &d in deltas {
                    let a = (start as isize + d) as usize;
                    for (x, (&nb, &c)) in cells[a..a + n0].iter().zip(row).enumerate() {
                        // How far ahead of this cell's species the neighbor is. Walls are not species.
                        if (nb as usize) < species {
                            let gap = if nb >= c { nb - c } else { nb + species as u8 - c } as usize;
                            if (1..=k).contains(&gap) {
                                rel[gap - 1][x] += 1;
                            }
                        }
                    }
                }
                let dst = &mut piece[start - lo..][..n0];
                counts = add_all(counts, decide_many(row, &rel, dst, species, decision, team, &mut rng, &mut random));
            }
            counts
        })
        .reduce(|| [0; MAX_SPECIES], add_all)
}

/// One step for the neighborhood of all adjacent cells, using separable box sums, for a world
/// with `species` species. `T` must hold `3^d`. `scratch` is reused between steps. The result is
/// written to the interior rows of `next`, and the new species counts are returned.
pub(in crate::sim) fn box_step_many<T: Counter>(
    w: &BoxWorld,
    species: usize,
    next: &mut [u8],
    scratch: &mut Vec<u8>,
    base_seed: u32,
    team: bool,
) -> Counts {
    let BoxWorld { sizes, wrap, rule, cells, row_starts } = *w;
    let d = sizes.len();
    let (n0, n_last) = (sizes[0], sizes[d - 1]);
    let total: usize = sizes.iter().product();
    // With wrap-around the species counts add up to 3^d, so one channel can be left out.
    let all: Vec<u8> = (0..species as u8).collect();
    let channels: &[u8] = if wrap { &all[..species - 1] } else { &all };
    let ch = channels.len();
    scratch.resize(2 * ch * total, 0);
    let (g, h) = scratch.split_at_mut(ch * total);

    // Stage 1: sum over axes 0 to d-3, block by block, as in the three-species step.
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

    // Stage 3: sum over the last axis, pick out the predators of every cell and apply the rule.
    let h: &[u8] = h;
    let decision = Decision::<T>::new(rule, 3usize.pow(d as u32) - 1);
    let v = T::from_u32(3u32.pow(d as u32)).expect("the counter type holds 3^d");
    let k = predator_count(species);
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
            let mut sums: Vec<Vec<T>> = vec![vec![T::default(); len]; species];
            for c in 0..ch {
                let get =
                    |m: Option<usize>| m.map_or(&zeros[..len], |m| &h[c * total + m * layer_size + within..][..len]);
                let (a, b, e) = (get(before), get(Some(layer)), get(after));
                for (((o, &x), &y), &z) in sums[c].iter_mut().zip(a).zip(b).zip(e) {
                    *o = T::from(x) + T::from(y) + T::from(z);
                }
            }
            if wrap {
                let (head, tail) = sums.split_at_mut(species - 1);
                for (x, o) in tail[0].iter_mut().enumerate() {
                    let mut seen = T::default();
                    for c in head.iter() {
                        seen = seen + c[x];
                    }
                    *o = v - seen;
                }
            }
            let mut src = vec![0u8; len];
            for (rr, r) in rows.enumerate() {
                let start = row_starts[r] as usize;
                src[rr * n0..(rr + 1) * n0].copy_from_slice(&cells[start..start + n0]);
            }
            let mut rel: Vec<Vec<T>> = vec![vec![T::default(); len]; k];
            for (x, &c) in src.iter().enumerate() {
                for (j, r) in rel.iter_mut().enumerate() {
                    r[x] = sums[ahead(c, j + 1, species) as usize][x];
                }
            }
            let mut dst = vec![0u8; len];
            let counts = decide_many(&src, &rel, &mut dst, species, decision, team, &mut rng, &mut Vec::new());
            for (rr, r) in ranges[task].clone().enumerate() {
                let start = row_starts[r] as usize;
                piece[start - lo..][..n0].copy_from_slice(&dst[rr * n0..(rr + 1) * n0]);
            }
            counts
        })
        .reduce(|| [0; MAX_SPECIES], add_all)
}
