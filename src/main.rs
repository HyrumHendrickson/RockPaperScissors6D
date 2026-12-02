//! Native viewer for the N-dimensional rock-paper-scissors automaton.

use rps6d::app::App;
use rps6d::scene::Scene;
use three_d::{FrameOutput, Window, WindowSettings, GUI};

fn main() {
    let window = Window::new(WindowSettings {
        title: "Rock Paper Scissors, 3D to 6D".to_string(),
        initial_size: Some((1400, 900)),
        min_size: (800, 500),
        ..Default::default()
    })
    .unwrap_or_else(|err| {
        eprintln!("could not open a window with OpenGL: {err}");
        std::process::exit(1);
    });
    let context = window.gl();
    let mut gui = GUI::new(&context);
    let mut app = App::new();
    let mut scene = Scene::new(&context, window.viewport());

    window.render_loop(move |mut frame_input| {
        gui.update(
            &mut frame_input.events,
            frame_input.accumulated_time,
            frame_input.viewport,
            frame_input.device_pixel_ratio,
            |ui| app.ui(ui),
        );
        app.run_file_requests();
        app.tick(frame_input.elapsed_time);
        if app.take_dirty() {
            let instances = app.build_view().to_vec();
            scene.update(&mut app, &instances);
        }
        scene.render(&mut frame_input, &mut gui, &mut app);
        FrameOutput::default()
    });
}
