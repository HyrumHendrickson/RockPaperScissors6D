//! Turns a 3D slice of a [`World`] into something drawable.
//!
//! The world has 3 to 6 dimensions. A [`ViewSpec`] picks three of them to be the cube's X, Y and
//! Z, and holds every other dimension at a fixed coordinate. The cube can then be cut again:
//! everything above a layer can be hidden, or only a single layer shown. Only cells that touch
//! empty space are returned, because the rest of the cube is invisible anyway.

use std::sync::Mutex;

use crate::sim::{World, MAX_DIMS, MAX_SPECIES};

/// Display color of rock, paper and scissors, as linear-ish RGB in 0 to 1.
pub const SPECIES_COLORS: [[f32; 3]; 3] = [[0.56, 0.60, 0.68], [0.94, 0.89, 0.69], [0.90, 0.28, 0.30]];

const LETTERS: [&str; MAX_SPECIES] = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"];

/// The position of species `s` in the order the interface lists it: with three species rock,
/// paper, scissors; with more, the letters A, B, C and so on, where A eats B and the `k - 1`
/// letters after it, and so on around the cycle.
fn listed_at(species: usize, s: usize) -> usize {
    if species == 3 {
        s
    } else {
        species - 1 - s
    }
}

/// The name of species `s` in a world with `species` species.
pub fn species_name(species: usize, s: usize) -> &'static str {
    if species == 3 {
        ["Rock", "Paper", "Scissors"][s]
    } else {
        LETTERS[listed_at(species, s)]
    }
}

/// The species in the order they are listed, as indices into the world.
pub fn species_order(species: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..species).collect();
    order.sort_by_key(|&s| listed_at(species, s));
    order
}

/// Display color of species `s` in a world with `species` species, in 0 to 1. With more than three
/// species the colors go around the hue wheel in listing order, with alternating brightness so that
/// neighbors in the cycle differ.
pub fn species_color(species: usize, s: usize) -> [f32; 3] {
    if species == 3 {
        return SPECIES_COLORS[s];
    }
    let p = listed_at(species, s);
    let hue = (p as f32 + 0.1) / species as f32;
    let (sat, val) = if p.is_multiple_of(2) { (0.62, 0.95) } else { (0.78, 0.74) };
    let h = hue * 6.0;
    let (i, f) = (h.floor() as usize % 6, h - h.floor());
    let (v, p0, q, t) = (val, val * (1.0 - sat), val * (1.0 - sat * f), val * (1.0 - sat * (1.0 - f)));
    match i {
        0 => [v, t, p0],
        1 => [q, v, p0],
        2 => [p0, v, t],
        3 => [p0, q, v],
        4 => [t, p0, v],
        _ => [v, p0, q],
    }
}

/// The colors of every species, indexed by species.
pub fn palette(species: usize) -> [[f32; 3]; MAX_SPECIES] {
    let mut out = [[0.0; 3]; MAX_SPECIES];
    for (s, c) in out.iter_mut().enumerate().take(species) {
        *c = species_color(species, s);
    }
    out
}

/// How the cube is cut along [`ViewSpec::cut_axis`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutMode {
    /// Show every layer up to and including `cut_pos`.
    CutAbove,
    /// Show only layer `cut_pos`.
    SingleLayer,
    /// Show the whole cube.
    WholeCube,
}

/// Which 3D slice of the world to look at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewSpec {
    /// World dimensions shown as the cube's X, Y and Z. They must be distinct.
    pub axes: [usize; 3],
    /// Coordinate (0 based) of every dimension that is not in `axes`. Indexed by world dimension.
    pub fixed: [usize; MAX_DIMS],
    /// Which cube axis (0 = X, 1 = Y, 2 = Z) the cut applies to.
    pub cut_axis: usize,
    /// How the cube is cut.
    pub cut_mode: CutMode,
    /// Layer used by the cut, counted from 1.
    pub cut_pos: usize,
    /// Whether rock, paper and scissors are drawn.
    pub show: [bool; MAX_SPECIES],
}

/// One cube to draw: its center, centered on the middle of the view, and its color.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    /// Center of the cube in world units, with the whole view centered on the origin.
    pub position: [f32; 3],
    /// RGB color in 0 to 1.
    pub color: [f32; 3],
}

/// A 2D cross-section of the cube, as RGBA pixels, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceImage {
    /// Width in pixels (one per cell).
    pub width: usize,
    /// Height in pixels (one per cell).
    pub height: usize,
    /// `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

/// The first visible cell that a ray meets inside a cube of `size` cells.
///
/// The cube is centered on the origin and every cell is one unit wide, as in
/// [`Instance::position`]. `visible(x, y, z)` says whether a cell can be hit (inside the cut and
/// not hidden). Returns the cell's coordinates, counted from 0.
pub fn pick(
    size: [usize; 3],
    origin: [f32; 3],
    dir: [f32; 3],
    visible: impl Fn(usize, usize, usize) -> bool,
) -> Option<[usize; 3]> {
    // Where the ray enters the box, found with the slab method.
    let (mut t0, mut t1) = (0.0f32, f32::INFINITY);
    for a in 0..3 {
        let half = size[a] as f32 / 2.0;
        if dir[a].abs() < 1e-9 {
            if origin[a] < -half || origin[a] > half {
                return None;
            }
        } else {
            let (mut a0, mut a1) = ((-half - origin[a]) / dir[a], (half - origin[a]) / dir[a]);
            if a0 > a1 {
                std::mem::swap(&mut a0, &mut a1);
            }
            t0 = t0.max(a0);
            t1 = t1.min(a1);
        }
    }
    if t0 > t1 {
        return None;
    }
    // Walk the cells along the ray (Amanatides and Woo).
    let start = t0 + 1e-4;
    let mut cell = [0i64; 3];
    let mut step = [0i64; 3];
    let mut t_max = [f32::INFINITY; 3];
    let mut t_delta = [f32::INFINITY; 3];
    for a in 0..3 {
        let half = size[a] as f32 / 2.0;
        let p = origin[a] + dir[a] * start + half;
        cell[a] = (p.floor() as i64).clamp(0, size[a] as i64 - 1);
        if dir[a] > 1e-9 {
            step[a] = 1;
            t_delta[a] = 1.0 / dir[a];
            t_max[a] = start + ((cell[a] + 1) as f32 - p) / dir[a];
        } else if dir[a] < -1e-9 {
            step[a] = -1;
            t_delta[a] = -1.0 / dir[a];
            t_max[a] = start + (cell[a] as f32 - p) / dir[a];
        }
    }
    loop {
        if visible(cell[0] as usize, cell[1] as usize, cell[2] as usize) {
            return Some([cell[0] as usize, cell[1] as usize, cell[2] as usize]);
        }
        let a = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        if step[a] == 0 {
            return None;
        }
        cell[a] += step[a];
        if cell[a] < 0 || cell[a] >= size[a] as i64 {
            return None;
        }
        t_max[a] += t_delta[a];
    }
}

/// Most cubes handed to the renderer. Beyond this the upload and draw cost dominates, so the
/// remaining cubes are dropped and [`ViewBuilder::truncated`] reports it.
pub const MAX_INSTANCES: usize = 1_000_000;

/// Views smaller than this many cells are built on one thread, where spawning would cost more.
const PARALLEL_MIN_CELLS: usize = 40_000;

/// Runs `f` on every item, spread over `threads` scoped threads.
fn for_each_parallel<T: Send>(items: Vec<T>, threads: usize, f: impl Fn(T) + Sync) {
    let workers = threads.min(items.len());
    if workers <= 1 {
        items.into_iter().for_each(f);
        return;
    }
    let queue = Mutex::new(items.into_iter());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let item = queue.lock().expect("a worker panicked").next();
                let Some(item) = item else { break };
                f(item);
            });
        }
    });
}

/// Reusable buffers for building views without allocating every frame.
pub struct ViewBuilder {
    cube: Vec<u8>,
    mask: Vec<u8>,
    size: [usize; 3],
    instances: Vec<Instance>,
    limit: usize,
    truncated: bool,
    /// Species count of the world the cube was gathered from.
    species: usize,
}

impl Default for ViewBuilder {
    fn default() -> Self {
        ViewBuilder {
            cube: Vec::new(),
            mask: Vec::new(),
            size: [0; 3],
            instances: Vec::new(),
            limit: MAX_INSTANCES,
            truncated: false,
            species: 3,
        }
    }
}

impl ViewBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Size of the cube built by the last [`ViewBuilder::build`] call.
    pub fn size(&self) -> [usize; 3] {
        self.size
    }

    /// The cubes found by the last [`ViewBuilder::build`] call.
    pub fn instances(&self) -> &[Instance] {
        &self.instances
    }

    /// Whether the last build hit the instance limit and left some visible cubes out.
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// Changes the instance limit, [`MAX_INSTANCES`] by default.
    pub fn set_instance_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    /// Gathers the cube from `world` and returns the cubes that need drawing.
    ///
    /// Only the part of the cube that the cut leaves visible is read from the world, and the work
    /// is spread over all cores. Cells outside the cut are not refreshed, so
    /// [`ViewBuilder::slice_image`] is only meaningful for the layer the cut selects.
    ///
    /// # Panics
    ///
    /// Panics if `spec.axes` are not three distinct dimensions of `world`.
    pub fn build(&mut self, world: &World, spec: &ViewSpec) -> &[Instance] {
        let [dx, dy, dz] = spec.axes;
        assert!(dx != dy && dy != dz && dx != dz, "view axes must be distinct");
        assert!(dx.max(dy).max(dz) < world.dims(), "view axis out of range");
        let sizes = world.sizes();
        let (sx, sy, sz) = (sizes[dx], sizes[dy], sizes[dz]);
        self.size = [sx, sy, sz];
        let threads = if sx * sy * sz < PARALLEL_MIN_CELLS {
            1
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        };

        // The part of the cube that is shown, with 1 based inclusive bounds.
        let (mut x0, mut x1, mut y0, mut y1, mut z0, mut z1) = (1, sx, 1, sy, 1, sz);
        if spec.cut_mode != CutMode::WholeCube {
            let pos = spec.cut_pos.clamp(1, self.size[spec.cut_axis.min(2)]);
            let lo = if spec.cut_mode == CutMode::CutAbove { 1 } else { pos };
            match spec.cut_axis {
                0 => (x0, x1) = (lo, pos),
                1 => (y0, y1) = (lo, pos),
                _ => (z0, z1) = (lo, pos),
            }
        }

        // Gather the shown cells out of the padded hypergrid and mark the visible ones in a mask,
        // padded by one empty cell so exposure tests never leave the array. Layers of constant Z
        // are independent, so each one is a unit of parallel work.
        let (cells, strides) = world.padded();
        let mut base = strides[dx] + strides[dy] + strides[dz];
        for d in (0..world.dims()).filter(|d| !spec.axes.contains(d)) {
            base += (spec.fixed[d].min(sizes[d] - 1) + 1) * strides[d];
        }
        let (px, py) = (sx + 2, sy + 2);
        let pxy = px * py;
        self.cube.resize(sx * sy * sz, 0);
        self.mask.clear();
        self.mask.resize(pxy * (sz + 2), 0);
        let show = spec.show;
        let colors = palette(world.species());
        self.species = world.species();
        let layers: Vec<(usize, &mut [u8], &mut [u8])> = self
            .cube
            .chunks_mut(sx * sy)
            .zip(self.mask.chunks_mut(pxy).skip(1))
            .enumerate()
            .skip(z0 - 1)
            .take(z1 - z0 + 1)
            .map(|(zi, (cube, mask))| (zi, cube, mask))
            .collect();
        for_each_parallel(layers, threads, |(zi, cube, mask)| {
            let layer = base + zi * strides[dz];
            for y in y0..=y1 {
                let row = layer + (y - 1) * strides[dy];
                for x in x0..=x1 {
                    let species = cells[row + (x - 1) * strides[dx]];
                    cube[(x - 1) + sx * (y - 1)] = species;
                    mask[x + px * y] = show[species as usize] as u8;
                }
            }
        });

        // Keep only cells that touch empty space.
        let (hx, hy, hz) = ((sx as f32 - 1.0) / 2.0, (sy as f32 - 1.0) / 2.0, (sz as f32 - 1.0) / 2.0);
        let (m, cube) = (&self.mask, &self.cube);
        let found: Mutex<Vec<(usize, Vec<Instance>)>> = Mutex::new(Vec::new());
        for_each_parallel((z0..=z1).collect(), threads, |z| {
            let mut out = Vec::new();
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let i = x + px * (y + py * z);
                    if m[i] == 0 {
                        continue;
                    }
                    if m[i - 1] == 0
                        || m[i + 1] == 0
                        || m[i - px] == 0
                        || m[i + px] == 0
                        || m[i - pxy] == 0
                        || m[i + pxy] == 0
                    {
                        let vi = (x - 1) + sx * ((y - 1) + sy * (z - 1));
                        let shade = 0.92 + 0.16 * ((vi as u32).wrapping_mul(2_654_435_761) >> 29) as f32 / 7.0;
                        let base = colors[cube[vi] as usize];
                        out.push(Instance {
                            position: [(x - 1) as f32 - hx, (y - 1) as f32 - hy, (z - 1) as f32 - hz],
                            color: [base[0] * shade, base[1] * shade, base[2] * shade],
                        });
                    }
                }
            }
            found.lock().expect("a worker panicked").push((z, out));
        });
        let mut found = found.into_inner().expect("a worker panicked");
        found.sort_unstable_by_key(|(z, _)| *z);

        self.instances.clear();
        self.truncated = false;
        for (_, layer) in found {
            let room = self.limit - self.instances.len();
            if layer.len() > room {
                self.instances.extend_from_slice(&layer[..room]);
                self.truncated = true;
                break;
            }
            self.instances.extend(layer);
        }
        &self.instances
    }

    /// One layer of the cube from the last [`ViewBuilder::build`] call, as an image.
    ///
    /// `axis` is the cube axis the layer is perpendicular to and `p` is the layer, counted from 0.
    /// Axis 0 gives a Y by Z image, axis 1 an X by Z image and axis 2 an X by Y image. Hidden
    /// species are drawn dark.
    pub fn slice_image(&self, axis: usize, p: usize, show: [bool; MAX_SPECIES]) -> SliceImage {
        let colors = palette(self.species);
        let [sx, sy, sz] = self.size;
        let (w, h) = match axis {
            0 => (sy, sz),
            1 => (sx, sz),
            _ => (sx, sy),
        };
        let p = p.min([sx, sy, sz][axis.min(2)].saturating_sub(1));
        let mut rgba = vec![0u8; w * h * 4];
        for v in 0..h {
            for u in 0..w {
                let (x, y, z) = match axis {
                    0 => (p, u, v),
                    1 => (u, p, v),
                    _ => (u, v, p),
                };
                let s = self.cube[x + sx * (y + sy * z)] as usize;
                let o = (u + w * v) * 4;
                let px = if show[s] {
                    let c = colors[s];
                    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8, 255]
                } else {
                    [22, 26, 36, 255]
                };
                rgba[o..o + 4].copy_from_slice(&px);
            }
        }
        SliceImage { width: w, height: h, rgba }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Neighborhood;

    fn spec(axes: [usize; 3]) -> ViewSpec {
        ViewSpec {
            axes,
            fixed: [0; MAX_DIMS],
            cut_axis: 1,
            cut_mode: CutMode::WholeCube,
            cut_pos: 1,
            show: [true; MAX_SPECIES],
        }
    }

    fn world() -> World {
        World::new(&[5, 6, 7, 3], Neighborhood::All, 42).unwrap()
    }

    #[test]
    fn whole_cube_returns_only_the_shell() {
        let w = World::new(&[5, 5, 5, 3], Neighborhood::All, 1).unwrap();
        let mut b = ViewBuilder::new();
        assert_eq!(b.build(&w, &spec([0, 1, 2])).len(), 5 * 5 * 5 - 3 * 3 * 3);
        assert_eq!(b.size(), [5, 5, 5]);
    }

    #[test]
    fn single_layer_and_first_layer_cut_show_one_layer() {
        let w = world();
        let mut b = ViewBuilder::new();
        let mut s = spec([0, 1, 2]);
        s.cut_mode = CutMode::SingleLayer;
        s.cut_pos = 4;
        assert_eq!(b.build(&w, &s).len(), 5 * 7); // one Y layer is X by Z
        s.cut_mode = CutMode::CutAbove;
        s.cut_pos = 1;
        assert_eq!(b.build(&w, &s).len(), 5 * 7);
        s.cut_pos = 2;
        assert_eq!(b.build(&w, &s).len(), 5 * 7 * 2, "every cell of a two layer slab touches empty space");
        s.cut_pos = 3;
        assert_eq!(b.build(&w, &s).len(), 5 * 7 * 3 - 3 * 5, "three layers hide the middle layer's inner 3 x 5 cells");
    }

    #[test]
    fn instance_limit_truncates_and_reports_it() {
        let w = World::new(&[6, 6, 6], Neighborhood::All, 3).unwrap();
        let mut b = ViewBuilder::new();
        let full = b.build(&w, &spec([0, 1, 2])).len();
        assert!(!b.truncated());
        b.set_instance_limit(10);
        assert_eq!(b.build(&w, &spec([0, 1, 2])).len(), 10);
        assert!(b.truncated());
        b.set_instance_limit(full);
        assert_eq!(b.build(&w, &spec([0, 1, 2])).len(), full);
        assert!(!b.truncated());
    }

    #[test]
    fn parallel_build_matches_the_serial_result() {
        // 40x40x40 is above the parallel threshold; compare against a per-cell reference.
        let w = World::new(&[40, 40, 40], Neighborhood::All, 9).unwrap();
        let mut b = ViewBuilder::new();
        let mut s = spec([0, 1, 2]);
        s.show = [true; MAX_SPECIES];
        s.show[2] = false;
        let n = b.build(&w, &s).len();
        let mut expected = 0;
        let visible = |x: i32, y: i32, z: i32| {
            (0..40).contains(&x)
                && (0..40).contains(&y)
                && (0..40).contains(&z)
                && w.get(&[x as usize, y as usize, z as usize]) != 2
        };
        for z in 0..40 {
            for y in 0..40 {
                for x in 0..40 {
                    if visible(x, y, z)
                        && !(visible(x - 1, y, z)
                            && visible(x + 1, y, z)
                            && visible(x, y - 1, z)
                            && visible(x, y + 1, z)
                            && visible(x, y, z - 1)
                            && visible(x, y, z + 1))
                    {
                        expected += 1;
                    }
                }
            }
        }
        assert_eq!(n, expected);
    }

    #[test]
    fn hiding_species_removes_their_cubes() {
        let w = world();
        let mut b = ViewBuilder::new();
        let mut s = spec([0, 1, 2]);
        s.show = [false; MAX_SPECIES];
        assert!(b.build(&w, &s).is_empty());
        s.show = [false; MAX_SPECIES];
        s.show[0] = true;
        let n = b.build(&w, &s).len();
        s.show = [true; MAX_SPECIES];
        assert!(n < b.build(&w, &s).len());
    }

    #[test]
    fn cube_matches_the_world_for_any_axis_choice() {
        let w = world();
        let mut b = ViewBuilder::new();
        let mut s = spec([3, 1, 0]); // cube X = dim 4, Y = dim 2, Z = dim 1
        s.fixed[2] = 5;
        s.cut_mode = CutMode::SingleLayer;
        s.cut_axis = 0;
        s.cut_pos = 2;
        b.build(&w, &s);
        let img = b.slice_image(0, 1, [true; MAX_SPECIES]); // Y by Z image of cube layer X = 2
        assert_eq!((img.width, img.height), (6, 5));
        for v in 0..5 {
            for u in 0..6 {
                let species = w.get(&[v, u, 5, 1]) as usize;
                let o = (u + 6 * v) * 4;
                let expected = SPECIES_COLORS[species];
                assert_eq!(img.rgba[o], (expected[0] * 255.0) as u8, "pixel {u},{v}");
                assert_eq!(img.rgba[o + 3], 255);
            }
        }
    }

    #[test]
    fn slice_image_dimensions_follow_the_axis() {
        let w = world();
        let mut b = ViewBuilder::new();
        b.build(&w, &spec([0, 1, 2]));
        let dims = |a| {
            let i = b.slice_image(a, 0, [true; MAX_SPECIES]);
            (i.width, i.height, i.rgba.len())
        };
        assert_eq!(dims(0), (6, 7, 6 * 7 * 4));
        assert_eq!(dims(1), (5, 7, 5 * 7 * 4));
        assert_eq!(dims(2), (5, 6, 5 * 6 * 4));
    }

    #[test]
    #[should_panic(expected = "distinct")]
    fn repeated_axes_are_rejected() {
        let w = world();
        ViewBuilder::new().build(&w, &spec([0, 0, 1]));
    }

    #[test]
    fn a_ray_hits_the_first_visible_cell_it_meets() {
        let all = |_: usize, _: usize, _: usize| true;
        // Along +x from the left: the first cell of that row.
        assert_eq!(pick([4, 3, 5], [-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], all), Some([0, 1, 2]));
        // From the right.
        assert_eq!(pick([4, 3, 5], [10.0, 0.4, -1.2], [-1.0, 0.0, 0.0], all), Some([3, 1, 1]));
        // A cell that cannot be hit is skipped.
        assert_eq!(pick([4, 3, 5], [-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], |x, _, _| x >= 2), Some([2, 1, 2]));
        // Missing the box, and pointing away from it.
        assert_eq!(pick([4, 3, 5], [-10.0, 9.0, 0.0], [1.0, 0.0, 0.0], all), None);
        assert_eq!(pick([4, 3, 5], [-10.0, 0.0, 0.0], [-1.0, 0.0, 0.0], all), None);
        // Nothing visible.
        assert_eq!(pick([4, 3, 5], [-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], |_, _, _| false), None);
    }

    #[test]
    fn a_diagonal_ray_agrees_with_stepping_the_ray_in_small_steps() {
        let size = [6, 5, 4];
        let vis = |x: usize, y: usize, z: usize| (x * 7 + y * 3 + z).is_multiple_of(5);
        for (o, d) in [
            ([-9.0f32, -7.0, -6.0], [0.7f32, 0.5, 0.45]),
            ([8.0, 6.0, -5.0], [-0.8, -0.5, 0.4]),
            ([0.3, 9.0, 0.2], [0.05, -1.0, 0.03]),
        ] {
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let d = [d[0] / len, d[1] / len, d[2] / len];
            let mut expect = None;
            let mut t = 0.0f32;
            while t < 40.0 && expect.is_none() {
                let p: Vec<f32> = (0..3).map(|a| o[a] + d[a] * t + size[a] as f32 / 2.0).collect();
                if (0..3).all(|a| p[a] >= 0.0 && p[a] < size[a] as f32) {
                    let c = [p[0] as usize, p[1] as usize, p[2] as usize];
                    if vis(c[0], c[1], c[2]) {
                        expect = Some(c);
                    }
                }
                t += 0.002;
            }
            assert_eq!(pick(size, o, d, vis), expect, "ray from {o:?}");
        }
    }

    #[test]
    fn colors_names_and_order_for_every_species_count() {
        use crate::sim::SPECIES_OPTIONS;
        assert_eq!([species_name(3, 0), species_name(3, 1), species_name(3, 2)], ["Rock", "Paper", "Scissors"]);
        assert_eq!(species_order(3), vec![0, 1, 2]);
        for n in SPECIES_OPTIONS {
            let order = species_order(n);
            let mut seen = order.clone();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>());
            if n > 3 {
                let letters: Vec<&str> = order.iter().map(|&s| species_name(n, s)).collect();
                assert_eq!(letters, ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"][..n].to_vec());
            }
            // Every color is valid and no two are alike.
            let colors = palette(n);
            for a in 0..n {
                assert!(colors[a].iter().all(|v| (0.0..=1.0).contains(v)), "{n} species, color {a}");
                for b in a + 1..n {
                    let gap: f32 = (0..3).map(|i| (colors[a][i] - colors[b][i]).abs()).sum();
                    assert!(gap > 0.12, "{n} species: colors {a} and {b} are too alike ({gap})");
                }
            }
        }
    }
}
