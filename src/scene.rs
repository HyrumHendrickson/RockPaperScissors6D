//! Drawing: turns the cubes prepared by [`crate::app::App`] into OpenGL draw calls.

use three_d::*;

use crate::app::{App, PANEL_WIDTH};
use crate::view::{CutMode, Instance};

/// Half the edge length of a cell cube. Cells are one unit apart, so this leaves a thin gap.
const CELL_HALF: f32 = 0.47;
const EDGE_RADIUS: f32 = 0.05;

/// The OpenGL objects needed to draw the cube.
pub struct Scene {
    cubes: Gm<InstancedMesh, PhysicalMaterial>,
    frame: Gm<InstancedMesh, ColorMaterial>,
    plane: Gm<InstancedMesh, ColorMaterial>,
    ambient: AmbientLight,
    sun: DirectionalLight,
    camera: Camera,
    control: OrbitControl,
    dragging: bool,
    press: Option<(MouseButton, PhysicalPoint)>,
    shown_cubes: usize,
    cube_size: [usize; 3],
}

fn to_srgba(c: [f32; 3]) -> Srgba {
    Srgba::new_opaque(
        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

/// Thin boxes along the edges of a rectangle or box, as instance transformations.
fn edge_boxes(half: [f32; 3], center: [f32; 3]) -> Vec<Mat4> {
    let mut out = Vec::new();
    let r = EDGE_RADIUS;
    for axis in 0..3 {
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        for sa in [-1.0f32, 1.0] {
            for sb in [-1.0f32, 1.0] {
                if (half[a] == 0.0 && sa > 0.0) || (half[b] == 0.0 && sb > 0.0) {
                    continue; // a flat rectangle has no edges along its collapsed axis
                }
                let mut pos = center;
                pos[a] += sa * half[a];
                pos[b] += sb * half[b];
                let mut scale = [r; 3];
                scale[axis] = half[axis].max(r);
                if half[axis] == 0.0 {
                    continue;
                }
                out.push(
                    Mat4::from_translation(vec3(pos[0], pos[1], pos[2]))
                        * Mat4::from_nonuniform_scale(scale[0], scale[1], scale[2]),
                );
            }
        }
    }
    out
}

fn line_instances(transformations: Vec<Mat4>, color: Srgba) -> Instances {
    let n = transformations.len();
    Instances { transformations, colors: Some(vec![color; n]), ..Default::default() }
}

impl Scene {
    /// Creates the scene for a window with the given viewport.
    pub fn new(context: &Context, viewport: Viewport) -> Self {
        let cube = CpuMesh::cube();
        let empty = Instances::default();
        let cubes = Gm::new(
            InstancedMesh::new(context, &empty, &cube),
            PhysicalMaterial::new_opaque(
                context,
                &CpuMaterial { albedo: Srgba::WHITE, roughness: 1.0, metallic: 0.0, ..Default::default() },
            ),
        );
        let line_material =
            || ColorMaterial::new_opaque(context, &CpuMaterial { albedo: Srgba::WHITE, ..Default::default() });
        let frame = Gm::new(InstancedMesh::new(context, &empty, &cube), line_material());
        let plane = Gm::new(InstancedMesh::new(context, &empty, &cube), line_material());
        let camera = Camera::new_perspective(
            viewport,
            vec3(30.0, 22.0, 36.0),
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            degrees(50.0),
            0.1,
            3000.0,
        );
        Scene {
            cubes,
            frame,
            plane,
            ambient: AmbientLight::new(context, 0.55, Srgba::WHITE),
            sun: DirectionalLight::new(context, 2.2, Srgba::WHITE, vec3(-0.6, -1.0, -0.8)),
            camera,
            control: OrbitControl::new(vec3(0.0, 0.0, 0.0), 1.0, 1000.0),
            dragging: false,
            press: None,
            shown_cubes: 0,
            cube_size: [0; 3],
        }
    }

    /// Uploads a new set of cubes, and repositions the camera if the cube changed size.
    pub fn update(&mut self, app: &mut App, instances: &[Instance]) {
        let transformations: Vec<Mat4> = instances
            .iter()
            .map(|i| {
                Mat4::from_translation(vec3(i.position[0], i.position[1], i.position[2])) * Mat4::from_scale(CELL_HALF)
            })
            .collect();
        let colors: Vec<Srgba> = instances.iter().map(|i| to_srgba(i.color)).collect();
        self.shown_cubes = transformations.len();
        if self.shown_cubes > 0 {
            self.cubes.geometry.set_instances(&Instances {
                transformations,
                colors: Some(colors),
                ..Default::default()
            });
        }

        let size = app.cube_size();
        let half = [size[0] as f32 / 2.0, size[1] as f32 / 2.0, size[2] as f32 / 2.0];
        self.frame.geometry.set_instances(&line_instances(edge_boxes(half, [0.0; 3]), Srgba::new_opaque(70, 80, 115)));

        // Outline of the layer that is being cut or shown.
        let (axis, mode, pos) = app.cut();
        if mode == CutMode::WholeCube {
            self.plane.geometry.set_instances(&Instances::default());
        } else {
            let mut plane_half = half;
            plane_half[axis] = 0.0;
            let mut center = [0.0; 3];
            center[axis] = (pos as f32 - 1.0) - (size[axis] as f32 - 1.0) / 2.0
                + if mode == CutMode::CutAbove { 0.5 } else { 0.0 };
            self.plane
                .geometry
                .set_instances(&line_instances(edge_boxes(plane_half, center), Srgba::new_opaque(91, 123, 255)));
        }

        if size != self.cube_size {
            self.cube_size = size;
            let largest = size.into_iter().max().unwrap_or(1) as f32;
            let dir = self.camera.position().normalize();
            let dir = if dir.magnitude2() < 0.5 { vec3(0.6, 0.45, 0.75).normalize() } else { dir };
            self.camera.set_view(dir * largest * 2.6, vec3(0.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
            self.control = OrbitControl::new(vec3(0.0, 0.0, 0.0), largest * 0.6, largest * 8.0);
        }
    }

    /// Handles mouse input and draws one frame. Returns once the frame has been submitted.
    pub fn render(&mut self, frame_input: &mut FrameInput, gui: &mut GUI, app: &mut App) {
        // Leave the control panel uncovered: the 3D view uses the area to its right.
        let panel_px = ((PANEL_WIDTH + 12.0) * frame_input.device_pixel_ratio) as u32;
        let panel_px = panel_px.min(frame_input.viewport.width / 2);
        self.camera.set_viewport(Viewport {
            x: panel_px as i32,
            y: 0,
            width: frame_input.viewport.width - panel_px,
            height: frame_input.viewport.height,
        });

        let mut clicks = Vec::new();
        for event in &frame_input.events {
            match event {
                Event::MousePress { button, position, handled: false, .. } => {
                    self.dragging = *button == MouseButton::Left;
                    self.press = Some((*button, *position));
                }
                Event::MouseRelease { button, position, handled, .. } => {
                    self.dragging = false;
                    // A press and release in nearly the same place is a click, not a drag.
                    if let Some((pressed, at)) = self.press.take() {
                        let moved = (position.x - at.x).hypot(position.y - at.y);
                        if pressed == *button && !*handled && moved < 4.0 * frame_input.device_pixel_ratio {
                            clicks.push((*button, *position));
                        }
                    }
                }
                _ => {}
            }
        }
        // The interface only claims a wheel event while it is dragging something, so scrolling the
        // control panel would also zoom the cube. Claim it here whenever the pointer is over the interface.
        if gui.context().egui_wants_pointer_input() {
            for event in frame_input.events.iter_mut() {
                match event {
                    Event::MouseWheel { handled, .. } | Event::PinchGesture { handled, .. } => *handled = true,
                    _ => {}
                }
            }
        }
        self.control.handle_events(&mut self.camera, &mut frame_input.events);
        if app.auto_rotate && !self.dragging {
            self.camera.rotate_around_with_fixed_up(
                vec3(0.0, 0.0, 0.0),
                0.00015 * frame_input.elapsed_time as f32,
                0.0,
            );
        }

        for (button, position) in clicks {
            if matches!(button, MouseButton::Left | MouseButton::Right) {
                let (o, d) = (self.camera.position_at_pixel(position), self.camera.view_direction_at_pixel(position));
                app.click_ray([o.x, o.y, o.z], [d.x, d.y, d.z], button == MouseButton::Left);
            }
        }

        let mut objects: Vec<&dyn Object> = vec![&self.frame, &self.plane];
        if self.shown_cubes > 0 {
            objects.push(&self.cubes);
        }
        frame_input
            .screen()
            .clear(ClearState::color_and_depth(0.043, 0.051, 0.071, 1.0, 1.0))
            .render(&self.camera, objects, &[&self.ambient, &self.sun])
            .write(|| gui.render())
            .expect("failed to draw the interface");
    }
}
