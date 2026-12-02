# rps6d

A native desktop simulator of the cyclic rock-paper-scissors cellular automaton in **3 to 6 dimensions**, written in Rust. It renders the world with OpenGL and has no web, WebAssembly or JavaScript component.

![Screenshot](docs/screenshot.png)

## Features

- 3 to 6 dimensions, with an independent size (1 to 512) for each axis. The grid need not be a cube.
- Periodic (wrapping) boundaries on every axis, which can be switched off for hard walls.
- Always displays a 3D cube. For worlds above 3D, choose which three axes form the cube and fix the coordinates of the remaining axes, which selects the cube slice.
- Cut the displayed cube with a plane (cut above, single layer, or whole cube), and view the cross-section as a 2D inset.
- Two update rules:
  - **Random neighbor**: each cell picks one random neighbor; if that neighbor beats it, the cell is converted with a configurable probability.
  - **Threshold**: a cell is converted deterministically when at least N neighbors beat it.
- Square size for Randomize: fill the world cell by cell, or in squares of 2, 3, ... cells per side (cubes and hypercubes in higher dimensions), each one random color.
- With 5 or more colors, a toggle decides whether the several predators of a cell team up (their neighbors add together) or only the strongest one counts.
- 3 to 11 colors. Each color eats the next r colors around the cycle and ignores the others, where you choose r from 1 up to (n-1)/2 rounded down (any more and two colors would eat each other). 3 colors is rock, paper, scissors; 4 colors is a simple circle; 5 colors with r = 2 gives A eats B and C, B eats C and D, and so on. Changing the colors starts a new world; more colors allow fewer cells (4 bits per cell and more step buffers).
- Three neighborhoods: faces only (2d), faces and edges, or all adjacent cells (3^d - 1, up to 728 in 6D).
- Multithreaded stepping (rayon) with results independent of thread count for a given seed.
- Graphs of population and of the largest connected region of each species, each switchable; a graph that is off costs nothing.
- A seed box: Randomize shows the seed it used, and typing a seed before Randomize gives that exact world again, and the same run after it.
- Record a run and save it to a `.rps6d` file, open it later from anywhere and play, scrub or step back through it at normal speed, with all the usual views and graphs. A file holds the seed, the settings and a log of what happened rather than frames, so it is a few bytes per frame whatever the size of the world. Edit mode runs a live world from any saved frame without changing the file.
- Pause and edit: fill the world, the current cube or the current layer with a species, or click cells (3D view or cross-section) to cycle them, with an adjustable block size.
- Optional step-back history (off by default to save memory).
- Sweep mode that animates the cut plane or a slice coordinate, auto-rotate, per-species visibility, live population chart, optional automatic reseed on extinction.

## Requirements

- Rust 1.92 or newer (`rustup update stable`).
- A GPU and driver supporting OpenGL 3.3 or newer.
- Linux only: development headers for X11 or Wayland (for example `libx11-dev libxkbcommon-dev libwayland-dev libegl1-mesa-dev` on Debian and Ubuntu).

## Build and run

```sh
git clone <repository-url>
cd rps6d
cargo run --release
```

Always use `--release`; debug builds are far slower for the larger worlds.

## Using the application

- Drag in the 3D view to orbit, scroll to zoom.
- Recording: **Record** starts capturing the world (every N steps; it stops by itself at the memory limit), **Stop recording** ends it, **Save...** writes a `.rps6d` file (the dialog opens in Downloads), **Open...** loads one from anywhere. A saved run holds the seed, the starting settings, every later change of settings or edit, and the species counts and region sizes of each frame, about 6 to 10 bytes per frame (the more graphs are on, the more); 300 frames of the default world take around 2 KB, where storing the cells took 1.5 MB. Opening a file re-runs the simulation (with a progress bar and a Cancel button) and checks the counts of every frame against the saved ones, so a file made by a build that steps differently is refused instead of shown wrongly. If a run needs more memory than the Memory limit when rebuilt, the first frames that fit are opened. Files from the earlier full-frame format still open.
- While a saved run is open its frames play at the speed setting; use the Frame slider, Step and Back to move. Rule, neighborhood and wrap show the saved settings and are locked. Turn on **Edit mode** to run the world live from the shown frame; the file is not changed, and you can record and save the new run. **Close file** returns to ordinary use.
- Editing: pause, then use the Fill buttons (whole world, current cube, current layer) or click a cell. Left click cycles rock, paper, scissors; right click goes the other way. Click size is the side of the block changed, in cube cells, limited to the part of the cube the cut leaves visible.
- The seed box under the buttons shows the seed of the current world. Type a whole number (0 to 4294967295) and press Randomize or Enter to get that world; leave the box as it is or blank and Randomize picks a new seed and shows it. The seed and all settings are saved in recordings and listed under Run settings when a file is open.
- The largest-region graph runs a flood fill over the whole world and is much slower than a step on large worlds; use "Measure every" to thin it out, or leave it off.
- Allow stepping back (Other) stores a compressed change per step so Back works on a live world; it is off by default and limited by the history setting.
- The left panel sets dimension count, per-axis sizes, the role of each axis (X, Y, Z of the cube, or a slice axis), the fixed coordinates of slice axes, the rule, neighborhood, speed, and cut plane.
- Size sliders apply when released, because a resize regenerates the world.
- Worlds are capped at 128,000,000 padded cells, which allows a 6D world up to 20 cells on a side or a 3D world of 500^3. Memory use is about 2 bytes per padded cell plus 4 to 6 bytes per cell for scratch space during all-adjacent steps. A 6D world of 20^6 cells measured 435 MB at peak. The view draws at most 1,000,000 cubes and says so when it has to leave some out.
- Step time grows with cell count. The threshold rule with all adjacent cells stays fast on large worlds in any dimension.

## How it works

Both rules reduce to counting, for every cell, how many of its neighbors are its predator. The threshold rule converts the cell when the count reaches a limit. The random-neighbor rule picks one neighbor at random and converts with the win chance when that neighbor is the predator; averaged over the pick, a cell converts with probability `count / neighbors * win chance`, and cells are independent, so the simulator draws one random number per cell and compares it with that probability. This is the same process without any random memory access.

For the all-adjacent neighborhood the count is a box sum. A cell is never its own predator, so the predator neighbor count equals the predator count in the surrounding `3^d` box, and a box sum is separable: three-cell sums along one axis after another, two additions per axis per species, instead of `3^d - 1` comparisons. With wrap-around the three species counts add up to `3^d`, so only two species are summed. The low axes are processed in cache-sized blocks, the remaining axes in streaming passes over compact one-byte arrays, and the last axis is fused with applying the rule. Other neighborhoods compare whole rows against each neighbor offset with one-byte counters, using a one-cell mirrored border so a neighbor lookup is a plain index offset.

All work is cut into fixed-size tasks that run on a rayon thread pool, each with its own random generator seeded from the world's generator, so a given seed gives the same result on any number of threads.

For display, the chosen three axes are gathered into a cube, culled to cells that expose at least one face, and drawn as instanced meshes.

## Performance

Measured on a 2-core Xeon at 2.1 GHz with AVX-512, built with `target-cpu=native`, using `cargo run --release --example bench` (milliseconds per step):

| World | Rule | 1 thread | 2 threads |
| --- | --- | --- | --- |
| 6D 12^6 (3.0 M cells), all 728 neighbors | threshold 150 | 8.2 | 4.4 |
| 6D 12^6, all 728 neighbors | random | 13.8 | 5.2 |
| 6D 16^6 (16.8 M cells), all 728 neighbors | threshold 200 | 50.7 | 23.7 |
| 6D 16^6, all 728 neighbors | random | 61.9 | 30.2 |
| 6D 16x16x16x8x6x6 (default), all 728 neighbors | threshold 40 | 3.2 | 1.7 |
| 5D 24^5 (8.0 M cells), all 242 neighbors | threshold 70 | 15.6 | 7.4 |
| 4D 64^4 (16.8 M cells), all 80 neighbors | threshold 25 | 32.9 | 12.9 |
| 3D 256^3 (16.8 M cells), all 26 neighbors | threshold 9 | 27.1 | 12.2 |
| 3D 256^3, all 26 neighbors | random | 38.1 | 18.8 |
| 6D 16^6, 12 face neighbors | threshold 4 | 82.2 | 54.4 |
| 6D 12^6, 72 face and edge neighbors | random | 90.6 | 52.9 |

The face and face-and-edge neighborhoods count neighbor by neighbor and are noticeably slower in high dimensions than the all-adjacent neighborhood. Results scale with core count and vary with hardware.

The project builds with `target-cpu=native` (see `.cargo/config.toml`), which lets the compiler use the widest vector instructions of the machine that builds it. On older CPUs, or to share a binary, build with `RUSTFLAGS="-C target-cpu=x86-64-v3"` (AVX2, roughly 2013 and later) or `RUSTFLAGS=""` for the portable baseline.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/sim.rs` | World storage, borders, public simulation API |
| `src/sim/kernel.rs` | Inner loops: box sums, neighbor counting, random generator |
| `kernel::randomize_blocks` | In `kernel.rs`: the square-wise random fill; a square's color is a hash of the seed and its place |
| `src/sim/kernel/many.rs` | The same loops for 4 to 11 colors: one count per predator, decided relative to the cell's own color |
| `src/view.rs` | Slice extraction, culling, instance and 2D image generation |
| `src/frames.rs` | Frames kept in memory for playback, the older full-frame file format, step-back history |
| `src/replay.rs` | The saved-run format: seed, settings, event log, and the replayer that rebuilds frames from it |
| `src/clusters.rs` | Largest connected region of each species |
| `src/app/session.rs` | Recording, playback, edit mode, cell editing, file dialogs |
| `src/layout.rs` | Dimension, size and axis-role bookkeeping |
| `src/app.rs` | Application state and egui control panel |
| `src/scene.rs` | OpenGL scene, camera and rendering |
| `src/main.rs` | Window and render loop |
| `examples/bench.rs` | Step benchmark |

## Development

```sh
cargo fmt --all
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

## License

Released under the [MIT License](LICENSE).
