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
- Three neighborhoods: faces only (2d), faces and edges, or all adjacent cells (3^d - 1, up to 728 in 6D).
- Multithreaded stepping with results independent of thread count for a given seed.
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
- The left panel sets dimension count, per-axis sizes, the role of each axis (X, Y, Z of the cube, or a slice axis), the fixed coordinates of slice axes, the rule, neighborhood, speed, and cut plane.
- Size sliders apply when released, because a resize regenerates the world.
- Worlds are capped at 64,000,000 padded cells (for example 384x384x384). The view draws at most 1,000,000 cubes and says so when it has to leave some out.
- Step time grows with cell count. The threshold rule with all adjacent cells stays fast on large worlds in any dimension.

## How it works

Each axis is stored with a one-cell mirrored border, so a neighbor lookup is a plain index offset with no modular arithmetic in the inner loop. Borders are refreshed after every step. The world is advanced in fixed 16,384-cell chunks, each with its own xorshift32 generator seeded in order from the world generator, which makes results reproducible regardless of how many threads execute the chunks. The threshold rule with all adjacent cells uses a separable box sum over cache-sized slabs: a cell is never its own predator, so the predator neighbor count equals the predator count in the surrounding `3^d` box, which costs two additions per axis. Other neighborhoods compare whole rows against each neighbor offset with small integer counters, which the compiler vectorizes.

For display, the chosen three axes are gathered into a cube, culled to cells that expose at least one face, and drawn as instanced meshes.

## Performance

Measured on a 2-thread machine with `cargo run --release --example bench` (milliseconds per step, 1 thread / 2 threads):

| World | Rule | 1 thread | 2 threads |
| --- | --- | --- | --- |
| 3D 96x96x96, all 26 neighbors | random | 8.3 | 5.6 |
| 3D 256x256x256, all 26 neighbors | random | 154.0 | 81.1 |
| 3D 256x256x256, all 26 neighbors | threshold 9 | 44.8 | 23.3 |
| 4D 64x64x64x64, all 80 neighbors | threshold 25 | 51.1 | 28.1 |
| 5D 24x24x24x24x24, all 242 neighbors | threshold 70 | 44.7 | 28.7 |
| 6D 16x16x16x8x6x6, all 728 neighbors | threshold 40 | 23.8 | 18.2 |
| 6D 14x14x14x14x14x36, all 728 neighbors | threshold 200 | 429.4 | 233.9 |

The threshold rule with all adjacent cells uses a separable box sum, so its cost grows with the number of dimensions rather than with the neighbor count. Faces and faces-and-edges neighborhoods count neighbor by neighbor, which is cheap because they have few neighbors.

Results vary with hardware.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/sim.rs` | Simulation core: world storage, rules, parallel stepping |
| `src/view.rs` | Slice extraction, culling, instance and 2D image generation |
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
