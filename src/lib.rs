//! Rock Paper Scissors cellular automaton in 3 to 6 dimensions.
//!
//! * [`sim`] is the simulation: an N-dimensional, wrap-around world.
//! * [`replay`] saves a run as its seed, settings and a log of events, which is far smaller than frames.
//! * [`layout`] decides how many dimensions there are, how big each is and which three form the cube.
//! * [`view`] turns a 3D slice of that world into drawable cubes and a 2D cross-section.
//!
//! * [`app`] and [`scene`] are the viewer: the control panel and the OpenGL drawing.
//! * `main.rs` only opens a window and connects the two.

#![forbid(unsafe_code)]

pub mod app;
pub mod clusters;
pub mod frames;
pub mod layout;
pub mod replay;
pub mod scene;
pub mod sim;
pub mod view;
