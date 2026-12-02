//! Which dimensions exist, how big each is, and which of them form the visible cube.
//!
//! Keeping this separate from the user interface makes the rules testable: roles can only be
//! assigned in a consistent way, and sizes can never grow past the memory cap.

use crate::sim::{padded_cells, MAX_DIMS, MAX_PADDED_CELLS, MAX_SIZE, MIN_DIMS};

/// What a world dimension is used for in the 3D view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The cube's X axis.
    X,
    /// The cube's Y axis.
    Y,
    /// The cube's Z axis.
    Z,
    /// Not shown. The cube sits at a fixed coordinate along this dimension.
    Slice,
}

impl Role {
    /// All roles, in display order.
    pub const ALL: [Role; 4] = [Role::X, Role::Y, Role::Z, Role::Slice];

    /// Short label for menus.
    pub fn label(self) -> &'static str {
        match self {
            Role::X => "X",
            Role::Y => "Y",
            Role::Z => "Z",
            Role::Slice => "Slice",
        }
    }

    /// Cube axis index for X, Y and Z roles.
    pub fn axis(self) -> Option<usize> {
        match self {
            Role::X => Some(0),
            Role::Y => Some(1),
            Role::Z => Some(2),
            Role::Slice => None,
        }
    }
}

/// Dimension count, sizes, roles and slice coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    dims: usize,
    sizes: [usize; MAX_DIMS],
    roles: [Role; MAX_DIMS],
    fixed: [usize; MAX_DIMS],
}

impl Default for Layout {
    fn default() -> Self {
        Layout {
            dims: 4,
            sizes: [16, 16, 16, 8, 6, 6],
            roles: [Role::X, Role::Y, Role::Z, Role::Slice, Role::Slice, Role::Slice],
            fixed: [0; MAX_DIMS],
        }
    }
}

impl Layout {
    /// Number of dimensions.
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Sizes of the dimensions in use.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes[..self.dims]
    }

    /// Role of dimension `d`.
    pub fn role(&self, d: usize) -> Role {
        self.roles[d]
    }

    /// Coordinate (0 based) of every dimension. Only slice dimensions use it.
    pub fn fixed(&self) -> [usize; MAX_DIMS] {
        self.fixed
    }

    /// Coordinate of dimension `d`, used when it is a slice dimension.
    pub fn fixed_at(&self, d: usize) -> usize {
        self.fixed[d]
    }

    /// Sets the slice coordinate of dimension `d`, clamped to its size.
    pub fn set_fixed(&mut self, d: usize, value: usize) {
        self.fixed[d] = value.min(self.sizes[d] - 1);
    }

    /// World dimensions shown as the cube's X, Y and Z.
    pub fn view_axes(&self) -> [usize; 3] {
        let mut axes = [0, 1, 2];
        for d in 0..self.dims {
            if let Some(a) = self.roles[d].axis() {
                axes[a] = d;
            }
        }
        axes
    }

    /// Dimensions that are held at a fixed coordinate.
    pub fn slice_dims(&self) -> Vec<usize> {
        (0..self.dims).filter(|&d| self.roles[d] == Role::Slice).collect()
    }

    /// Total number of cells.
    pub fn cell_count(&self) -> usize {
        self.sizes().iter().product()
    }

    fn total_padded(&self) -> usize {
        padded_cells(self.sizes())
    }

    /// Changes the number of dimensions. New dimensions start thin, then everything is trimmed to fit.
    pub fn set_dims(&mut self, dims: usize) {
        let old = self.dims;
        self.dims = dims.clamp(MIN_DIMS, MAX_DIMS);
        for d in old..self.dims {
            self.sizes[d] = self.sizes[d].min(8);
            self.shrink_to_fit(d);
        }
        self.fix_roles();
        for d in 0..self.dims {
            self.fixed[d] = self.fixed[d].min(self.sizes[d] - 1);
        }
    }

    /// Takes the dimension count and every size from a world that is known to be valid, for
    /// example one read from a saved file. Returns `false` and changes nothing if the shape does
    /// not fit the limits.
    pub fn set_shape(&mut self, sizes: &[usize]) -> bool {
        let ok = (MIN_DIMS..=MAX_DIMS).contains(&sizes.len())
            && sizes.iter().all(|&s| (1..=MAX_SIZE).contains(&s))
            && padded_cells(sizes) <= MAX_PADDED_CELLS;
        if ok {
            self.set_dims(sizes.len());
            self.sizes[..sizes.len()].copy_from_slice(sizes);
            for d in 0..self.dims {
                self.fixed[d] = self.fixed[d].min(self.sizes[d] - 1);
            }
        }
        ok
    }

    /// Sets the size of dimension `d`, limited by [`MAX_SIZE`] and the memory cap. Returns the size used.
    pub fn set_size(&mut self, d: usize, size: usize) -> usize {
        self.sizes[d] = size.clamp(1, MAX_SIZE);
        self.shrink_to_fit(d);
        self.fixed[d] = self.fixed[d].min(self.sizes[d] - 1);
        self.sizes[d]
    }

    fn shrink_to_fit(&mut self, d: usize) {
        while self.total_padded() > MAX_PADDED_CELLS && self.sizes[d] > 1 {
            self.sizes[d] -= 1;
        }
    }

    /// Gives dimension `d` a new role. If another dimension already has that role, the two swap.
    /// Returns `false` if the change is impossible (there is nothing to take over a freed axis).
    pub fn set_role(&mut self, d: usize, role: Role) -> bool {
        let old = self.roles[d];
        if role == old {
            return true;
        }
        match (0..self.dims).find(|&e| e != d && self.roles[e] == role) {
            Some(other) => {
                self.roles[other] = old;
                self.roles[d] = role;
                true
            }
            None => false,
        }
    }

    /// Restores the invariant: dimensions 0..dims hold X, Y and Z exactly once, the rest are slices.
    fn fix_roles(&mut self) {
        let mut used = [false; 3];
        for d in 0..self.dims {
            match self.roles[d].axis() {
                Some(a) if !used[a] => used[a] = true,
                Some(_) => self.roles[d] = Role::Slice,
                None => {}
            }
        }
        for d in self.dims..MAX_DIMS {
            self.roles[d] = Role::Slice;
        }
        for (a, role) in [Role::X, Role::Y, Role::Z].into_iter().enumerate() {
            if !used[a] {
                if let Some(d) = (0..self.dims).find(|&d| self.roles[d] == Role::Slice) {
                    self.roles[d] = role;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roles_valid(l: &Layout) -> bool {
        let mut seen = [0; 3];
        for d in 0..l.dims() {
            if let Some(a) = l.role(d).axis() {
                seen[a] += 1;
            }
        }
        seen == [1, 1, 1] && (l.dims()..MAX_DIMS).all(|d| l.role(d) == Role::Slice)
    }

    #[test]
    fn default_layout_is_valid() {
        let l = Layout::default();
        assert!(roles_valid(&l));
        assert_eq!(l.view_axes(), [0, 1, 2]);
        assert_eq!(l.slice_dims(), vec![3]);
        assert_eq!(l.cell_count(), 16 * 16 * 16 * 8);
    }

    #[test]
    fn changing_a_role_swaps_with_its_owner() {
        let mut l = Layout::default();
        assert!(l.set_role(3, Role::X)); // dim 4 becomes X, dim 1 becomes a slice
        assert_eq!(l.view_axes(), [3, 1, 2]);
        assert_eq!(l.slice_dims(), vec![0]);
        assert!(l.set_role(1, Role::Z)); // Y and Z trade places
        assert_eq!(l.view_axes(), [3, 2, 1]);
        assert!(roles_valid(&l));
    }

    #[test]
    fn a_slice_role_needs_a_spare_dimension() {
        let mut l = Layout::default();
        l.set_dims(3);
        assert!(!l.set_role(0, Role::Slice));
        assert_eq!(l.view_axes(), [0, 1, 2]);
        l.set_dims(5);
        assert!(l.set_role(0, Role::Slice));
        assert!(roles_valid(&l));
    }

    #[test]
    fn changing_dimension_count_keeps_roles_valid() {
        let mut l = Layout::default();
        l.set_role(3, Role::Y);
        for dims in [6, 3, 5, 4, 3, 6] {
            l.set_dims(dims);
            assert!(roles_valid(&l), "{dims} dims: {l:?}");
            assert_eq!(l.sizes().len(), dims);
        }
    }

    #[test]
    fn sizes_never_exceed_the_memory_cap() {
        let mut l = Layout::default();
        l.set_dims(6);
        for d in 0..6 {
            l.set_size(d, MAX_SIZE);
            assert!(padded_cells(l.sizes()) <= MAX_PADDED_CELLS);
        }
        assert!(l.sizes().iter().all(|&s| s >= 1));
    }

    #[test]
    fn slice_coordinates_follow_size_changes() {
        let mut l = Layout::default();
        l.set_fixed(3, 7);
        assert_eq!(l.fixed_at(3), 7);
        l.set_size(3, 4);
        assert_eq!(l.fixed_at(3), 3);
        l.set_fixed(3, 100);
        assert_eq!(l.fixed_at(3), 3);
    }

    #[test]
    fn a_shape_from_a_file_is_taken_whole() {
        let mut l = Layout::default();
        assert!(l.set_shape(&[20, 20, 20, 20, 20, 20]));
        assert_eq!(l.sizes(), &[20; 6]);
        assert!(!l.set_shape(&[64; 6]));
        assert!(!l.set_shape(&[4, 4]));
        assert_eq!(l.sizes(), &[20; 6]);
        assert!(l.set_shape(&[7, 6, 5]));
        assert_eq!((l.dims(), l.sizes()), (3, &[7, 6, 5][..]));
    }
}
