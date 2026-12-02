//! Times the simulation step and the view builder without opening a window.
//!
//! ```text
//! cargo run --release --example bench
//! ```

use std::time::Instant;

use rps6d::sim::{Neighborhood, Rule, World};
use rps6d::view::{CutMode, ViewBuilder, ViewSpec};

fn main() {
    let cases: [(&str, &[usize], Neighborhood, Rule); 17] = [
        (
            "3D 96^3, random rule, all 26 neighbors",
            &[96, 96, 96],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "4D 32x32x32x16, random rule, all 80 neighbors",
            &[32, 32, 32, 16],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "4D 24x24x24x12, threshold 40 of 80 neighbors",
            &[24, 24, 24, 12],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 40 },
        ),
        (
            "5D 16x16x16x12x8, threshold 4 of 10 face neighbors",
            &[16, 16, 16, 12, 8],
            Neighborhood::Faces,
            Rule::Threshold { min_neighbors: 4 },
        ),
        (
            "6D 16x16x16x8x6x6, threshold 40 of 728 neighbors",
            &[16, 16, 16, 8, 6, 6],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 40 },
        ),
        (
            "3D 256^3, random rule, all 26 neighbors",
            &[256, 256, 256],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "3D 384^3, random rule, faces only",
            &[384, 384, 384],
            Neighborhood::Faces,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "3D 256^3, threshold 9 of 26 neighbors",
            &[256, 256, 256],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 9 },
        ),
        (
            "4D 64^4, threshold 25 of 80 neighbors",
            &[64, 64, 64, 64],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 25 },
        ),
        (
            "5D 24^5, threshold 70 of 242 neighbors",
            &[24, 24, 24, 24, 24],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 70 },
        ),
        (
            "6D 14^5x36, threshold 200 of 728 neighbors",
            &[14, 14, 14, 14, 14, 36],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 200 },
        ),
        (
            "6D 12^6, threshold 150 of 728 neighbors",
            &[12; 6],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 150 },
        ),
        (
            "6D 16^6, threshold 200 of 728 neighbors",
            &[16; 6],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 200 },
        ),
        (
            "6D 12^6, random rule, all 728 neighbors",
            &[12; 6],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "6D 16^6, random rule, all 728 neighbors",
            &[16; 6],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "6D 16^6, threshold 4 of 12 face neighbors",
            &[16; 6],
            Neighborhood::Faces,
            Rule::Threshold { min_neighbors: 4 },
        ),
        (
            "6D 12^6, random rule, 72 face and edge neighbors",
            &[12; 6],
            Neighborhood::FacesAndEdges,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
    ];
    println!("{} hardware threads", std::thread::available_parallelism().map_or(1, |n| n.get()));
    for (name, sizes, neighborhood, rule) in cases {
        for threads in [1, std::thread::available_parallelism().map_or(1, |n| n.get())] {
            let mut world = World::new(sizes, neighborhood, 1).expect("valid world");
            world.set_threads(threads);
            world.step(rule); // warm up
            let steps = 5;
            let start = Instant::now();
            for _ in 0..steps {
                world.step(rule);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / steps as f64;
            println!("{name:<56} {threads:>2} thread(s): {ms:>8.1} ms/step");
        }
    }

    println!();
    let view_cases: [(&str, &[usize]); 3] = [
        ("3D 128^3", &[128, 128, 128]),
        ("3D 256^3", &[256, 256, 256]),
        ("4D 64x64x64x8, cube of dims 1-3", &[64, 64, 64, 8]),
    ];
    for (name, sizes) in view_cases {
        let world = World::new(sizes, Neighborhood::All, 1).expect("valid world");
        let mut builder = ViewBuilder::new();
        let spec = ViewSpec {
            axes: [0, 1, 2],
            fixed: [0; rps6d::sim::MAX_DIMS],
            cut_axis: 1,
            cut_mode: CutMode::WholeCube,
            cut_pos: 1,
            show: [true; rps6d::sim::MAX_SPECIES],
        };
        builder.build(&world, &spec); // warm up
        let start = Instant::now();
        let mut n = 0;
        for _ in 0..5 {
            n = builder.build(&world, &spec).len();
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / 5.0;
        println!("view build {name:<34} {n:>9} cubes {ms:>8.1} ms");
    }
}
