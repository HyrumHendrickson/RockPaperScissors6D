# Changelog

## Unreleased

- Any number of colors from 3 to 11, and a setting for how many colors each color eats. With `n` colors and a reach `r`, each color eats the next `r` colors around the cycle and ignores the rest; `r` can be anything from 1 up to `(n-1)/2` rounded down, because more would make two colors eat each other. So 4 colors give the circle A eats B, B eats C, C eats D, D eats A, with A and C, and B and D, ignoring each other; 8 colors allow reach 1, 2 or 3. Changing the number of colors starts a new world and sets the reach to its largest value (the old behavior for odd counts); the reach itself can be changed at any time without restarting. The reach is saved with runs (format version 5; older files still open with the largest reach).
- "Predators team up" toggle (5 or more colors, on by default, which is the previous behavior). On: all predators around a cell count together, the threshold rule compares their total with the limit and the random rule gives each its share of the chance. Off: only the strongest predator (most neighbors, ties to the nearest in the cycle) counts, alone, so a cell flanked by two weaker predators survives. Saved runs record the setting (format version 4; older versions still open).
- Square size for random worlds: a setting next to the seed box makes Randomize (and automatic reseeds) fill the world with squares of N cells per side (N^d cells in d dimensions, such as 3 by 3 by 3 by 3 by 3 by 3 in 6D), each holding one random color. 1 keeps the old cell-by-cell fill, so existing seeds give the same worlds. Squares are aligned to the world's corner and the last ones in each direction are cut short. The same seed and size always give the same world, whatever the number of threads. The size is part of saved runs (format version 3; versions 1 and 2 still open).
- Colors: the rule set can now have 3, 5, 7, 9 or 11 colors (Rules panel, "Colors"). With n colors each color eats the next (n-1)/2 colors around the cycle; 3 is the usual rock, paper, scissors. For 5 the colors are A to E with A eating B and C, B eating C and D, C eating D and E, D eating E and A, E eating A and B, and the same pattern continues for 7, 9 and 11. The random rule converts a cell into a predator with probability (neighbors of that predator) / (all neighbors) times the win chance; the threshold rule converts a cell once its predator neighbors total the limit, into the predator with most neighbors (ties go to the nearest in the cycle). Changing the colors starts a new world and shrinks a layout that is too big: cells use 4 bits and the cap falls with more colors. Graphs, region sizes, fills, clicks and recordings all handle every color count. 3 colors behaves exactly as before.
- Saved runs are format version 2 and store the number of colors; version 1 files still open.
- Seed box: Randomize now shows the seed it used, and a typed seed reproduces a world (and, with the same settings, the run after it). New worlds get a seed shown in the box too.
- Saved runs are now a recipe instead of frames: seed, settings, a log of steps, edits and setting changes, and the counts and region sizes per frame, LZ4 compressed. 300 frames of the default world went from about 1.5 MB to about 2 KB. Opening rebuilds the frames in the background (progress bar, Cancel) and checks every frame's counts against the file; files from the earlier format still open. The Memory limit now caps what an opened run may use.
- Files and the panel show all initial parameters: seed, world size, rule, neighborhood, wrap, reseed, record and region intervals, start (from seed or from a frame), version.
- The largest-region graph is labeled 0%, 50% and 100%: the full height is 0 to 100% of all cells.
- Scrolling the control panel no longer zooms the cube.
- Graphs can be switched on and off. A new graph shows the largest connected region of each species (face adjacency, wrap-aware), optionally measured every N steps. Nothing is computed for a graph that is off.
- Record a run (every N steps, with a memory limit) and save it to any folder (default: Downloads) as a `.rps6d` file; open a file from anywhere. A saved run holds every frame (2 bits per cell, XOR deltas, LZ4, keyframes every 64 frames) plus the counts and region sizes of each frame, so it plays at the chosen speed whatever the original step time was. Viewing supports the usual toggles, cuts, slices, graphs, scrubbing and stepping back.
- Edit mode for a saved run: run the world live from the shown frame without touching the file; record and save again from there.
- Editing while paused: fill the whole world, the current cube or the current layer with a species; click a cell in the 3D view or the cross-section to cycle it (left forward, right back), with an adjustable block size.
- Optional step-back history (off by default, memory-limited). Always available when viewing a saved run.
- New stepping engine: the random-neighbor rule is computed as a per-cell probability from the neighbor count, which is the same process, so both rules share the separable box-sum path on the all-adjacent neighborhood. 6D worlds of 16^6 cells step about 8 times faster with the threshold rule and 3.6 times faster with the random rule on 2 cores.
- Box sums run on compact one-byte arrays, fused over the low axes in cache-sized blocks, with no border synchronization.
- Parallelism uses rayon; results are still independent of the thread count.
- The vectorized random generator uses 16 lanes with a multiplicative output scramble.
- Builds use `target-cpu=native` through `.cargo/config.toml`; release binaries are built for a portable baseline.
- Larger worlds: up to 128 million padded cells.

- Larger worlds: axis size up to 512, up to 64 million padded cells.
- Option to turn wrap-around off, giving the world hard walls.
- Step results are written in place, without per-chunk copies, and index tables use half the memory.
- The view builder gathers only the cut region, runs on all cores, and no longer builds the view twice per update.
- Threshold rule on the all-adjacent neighborhood uses a separable box sum in cache-sized slabs: up to about 10 times faster in 6D and 5 times in 4D and 5D on large worlds.
- The view draws at most 1,000,000 cubes and reports when it truncates.

## 0.1.0

- Initial release: native 3D to 6D cyclic rock-paper-scissors simulator with per-axis sizes, cube slice selection, cut plane, random-neighbor and threshold rules, and multithreaded stepping.
