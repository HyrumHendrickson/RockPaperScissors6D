//! The largest connected region of each species.
//!
//! Two cells belong to the same region when they hold the same species and touch face to face
//! (they differ by one step along a single axis). With wrap-around on, a region continues across
//! the edges of the world. A region of the whole world has `cells` members.
//!
//! The measurement is a flood fill per species and takes time proportional to the number of
//! cells, so the viewer only runs it while the graph that needs it is switched on.

use rayon::prelude::*;

use crate::sim::{Counts, MAX_SPECIES};

/// Value in a measurement series that stands for "not measured".
pub const UNMEASURED: u32 = u32::MAX;

/// Size of the largest region of each of the `species` species (entries after them are 0).
/// `compact` holds one species per byte, axis 0 varying fastest, with no border; `sizes` is the
/// length of every axis.
pub fn largest_regions(compact: &[u8], sizes: &[usize], wrap: bool, species: usize) -> Counts {
    assert_eq!(compact.len(), sizes.iter().product::<usize>(), "the array must match the sizes");
    let found: Vec<u32> = (0..species).into_par_iter().map(|s| largest_of(compact, sizes, wrap, s as u8)).collect();
    let mut out = [0; MAX_SPECIES];
    out[..species].copy_from_slice(&found);
    out
}

/// Flood fill over the cells of one species. `seen` is a bit per cell.
fn largest_of(compact: &[u8], sizes: &[usize], wrap: bool, species: u8) -> u32 {
    let dims = sizes.len();
    let mut strides = vec![1usize; dims];
    for a in 1..dims {
        strides[a] = strides[a - 1] * sizes[a - 1];
    }
    let mut seen = vec![0u64; compact.len().div_ceil(64)];
    let mut stack: Vec<u32> = Vec::new();
    let mut coords = vec![0usize; dims];
    let mut best = 0u32;
    for start in 0..compact.len() {
        if compact[start] != species || seen[start >> 6] >> (start & 63) & 1 == 1 {
            continue;
        }
        seen[start >> 6] |= 1 << (start & 63);
        stack.push(start as u32);
        let mut size = 0u32;
        while let Some(i) = stack.pop() {
            size += 1;
            let i = i as usize;
            for a in 0..dims {
                coords[a] = (i / strides[a]) % sizes[a];
            }
            for a in 0..dims {
                let (c, n, s) = (coords[a], sizes[a], strides[a]);
                let lower = if c > 0 {
                    Some(i - s)
                } else if wrap && n > 2 {
                    Some(i + (n - 1) * s)
                } else {
                    None
                };
                let upper = if c + 1 < n {
                    Some(i + s)
                } else if wrap && n > 2 {
                    Some(i - (n - 1) * s)
                } else {
                    None
                };
                for j in [lower, upper].into_iter().flatten() {
                    if compact[j] == species && seen[j >> 6] >> (j & 63) & 1 == 0 {
                        seen[j >> 6] |= 1 << (j & 63);
                        stack.push(j as u32);
                    }
                }
            }
        }
        best = best.max(size);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slow reference: repeatedly merge labels until nothing changes.
    fn reference(compact: &[u8], sizes: &[usize], wrap: bool) -> [u32; 3] {
        let dims = sizes.len();
        let total = compact.len();
        let coords_of = |mut i: usize| -> Vec<usize> {
            sizes
                .iter()
                .map(|&n| {
                    let c = i % n;
                    i /= n;
                    c
                })
                .collect()
        };
        let index_of = |c: &[usize]| -> usize {
            let mut i = 0;
            for a in (0..dims).rev() {
                i = i * sizes[a] + c[a];
            }
            i
        };
        let mut label: Vec<usize> = (0..total).collect();
        loop {
            let mut changed = false;
            for i in 0..total {
                let c = coords_of(i);
                for a in 0..dims {
                    for step in [-1i64, 1] {
                        let v = c[a] as i64 + step;
                        let v = if v < 0 || v >= sizes[a] as i64 {
                            if !wrap {
                                continue;
                            }
                            v.rem_euclid(sizes[a] as i64)
                        } else {
                            v
                        };
                        let mut d = c.clone();
                        d[a] = v as usize;
                        let j = index_of(&d);
                        if j != i && compact[j] == compact[i] && label[j] != label[i] {
                            let m = label[i].min(label[j]);
                            label[i] = m;
                            label[j] = m;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut out = [0u32; 3];
        for s in 0..3u8 {
            let mut sizes_by_label = std::collections::HashMap::new();
            for i in 0..total {
                if compact[i] == s {
                    *sizes_by_label.entry(label[i]).or_insert(0u32) += 1;
                }
            }
            out[s as usize] = sizes_by_label.values().copied().max().unwrap_or(0);
        }
        out
    }

    fn random_world(sizes: &[usize], seed: u32) -> Vec<u8> {
        let mut rng = crate::sim::Rng::new(seed);
        (0..sizes.iter().product::<usize>()).map(|_| (rng.next_u32() % 3) as u8).collect()
    }

    #[test]
    fn matches_the_reference_on_random_worlds() {
        for (sizes, seed) in [
            (vec![5, 4], 1),
            (vec![4, 4, 3], 2),
            (vec![3, 3, 3, 3], 3),
            (vec![6, 2, 3], 4),
            (vec![2, 2, 2, 2, 2], 5),
            (vec![4, 3, 3, 2, 2], 6),
        ] {
            for wrap in [false, true] {
                let w = random_world(&sizes, seed);
                assert_eq!(
                    largest_regions(&w, &sizes, wrap, 3)[..3],
                    reference(&w, &sizes, wrap),
                    "{sizes:?} wrap {wrap}"
                );
            }
        }
    }

    #[test]
    fn a_uniform_world_is_one_region() {
        assert_eq!(largest_regions(&[1; 24], &[4, 3, 2], false, 3)[..3], [0, 24, 0]);
    }

    #[test]
    fn wrapping_joins_regions_across_the_edge() {
        // A row of length 5 with the ends the same species and a different species between.
        let w = [0, 1, 1, 1, 0];
        assert_eq!(largest_regions(&w, &[5], false, 3)[..3], [1, 3, 0]);
        assert_eq!(largest_regions(&w, &[5], true, 3)[..3], [2, 3, 0]);
    }

    #[test]
    fn more_species_are_measured_too() {
        let w = [4, 4, 0, 3, 3, 3, 3, 3, 1, 4];
        let r = largest_regions(&w, &[10], false, 5);
        assert_eq!(r[..5], [1, 1, 0, 5, 2]);
        assert!(r[5..].iter().all(|&v| v == 0));
        // Wrapping joins the two ends of the line.
        assert_eq!(largest_regions(&w, &[10], true, 5)[4], 3);
    }
}
