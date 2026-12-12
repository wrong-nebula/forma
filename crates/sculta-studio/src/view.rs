//! Offscreen wgpu renderer for the 3D viewport: MSAA colour + depth, resolved into a texture
//! that egui shows as an image. Triangles and lines share one vertex layout and shader; a zero
//! normal marks a vertex as unlit (feature edges, grid, axes).

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use wgpu::util::DeviceExt;

const SAMPLES: u32 = 4;
// egui shows a native texture's values as-is, so the shader writes display-encoded colour itself
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

impl Vertex {
    /// Unlit helper line (grid, axes).
    pub fn unlit(pos: [f32; 3], color: [f32; 3]) -> Self {
        Self { pos, normal: [0.0; 3], color }
    }

    /// Unlit outline edge of a part; the short normal tells the shader to pull it forward.
    pub fn outline(pos: [f32; 3], color: [f32; 3]) -> Self {
        Self { pos, normal: [0.1, 0.0, 0.0], color }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
}

const SHADER: &str = r#"
struct U { view_proj: mat4x4<f32>, eye: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) color: vec3<f32>) -> VOut {
    var o: VOut;
    o.clip = u.view_proj * vec4<f32>(pos, 1.0);
    if (normal.x > 0.05 && dot(normal, normal) < 0.25) {
        // outline edges sit a hair in front of the surface they belong to (the grid does not,
        // or it would show through walls standing on it)
        o.clip.z -= 0.0002 * o.clip.w;
    }
    o.world = pos;
    o.normal = normal;
    o.color = color;
    return o;
}

@fragment
fn fs(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (dot(i.normal, i.normal) < 0.25) {
        return vec4<f32>(i.color, 1.0);
    }
    var n = normalize(i.normal);
    if (!front) { n = -n; }
    let v = normalize(u.eye.xyz - i.world);
    let l = normalize(v + vec3<f32>(0.25, 0.15, 0.6));
    // wrapped diffuse keeps faces turned away from the camera light readable
    let diff = clamp((dot(n, l) + 0.35) / 1.35, 0.0, 1.0);
    let hemi = 0.5 + 0.5 * n.z;
    let h = normalize(l + v);
    let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.10;
    let c = i.color * (0.22 + 0.18 * hemi + 0.62 * diff) + vec3<f32>(spec);
    return vec4<f32>(pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
"#;

/// Orbit camera around `target`, Z up.
#[derive(Clone, Copy, PartialEq)]
pub struct Camera {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { target: [0.0; 3], yaw: -0.9, pitch: 0.5, dist: 6.0 }
    }
}

const FOV_Y: f32 = 0.6;

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

impl Camera {
    pub fn eye(&self) -> [f32; 3] {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        [
            self.target[0] + self.dist * cp * cy,
            self.target[1] + self.dist * cp * sy,
            self.target[2] + self.dist * sp,
        ]
    }

    /// Screen-space right and up unit vectors in world space.
    fn basis(&self) -> ([f32; 3], [f32; 3]) {
        let fwd = norm(sub(self.target, self.eye()));
        let right = norm(cross(fwd, [0.0, 0.0, 1.0]));
        (right, cross(right, fwd))
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.55, 1.55);
    }

    /// Pan by a pointer delta in points, given the viewport height in points.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_h: f32) {
        let (right, up) = self.basis();
        let k = 2.0 * self.dist * (FOV_Y * 0.5).tan() / viewport_h.max(1.0);
        for i in 0..3 {
            self.target[i] += (-dx * right[i] + dy * up[i]) * k;
        }
    }

    pub fn zoom(&mut self, factor: f32) {
        self.dist = (self.dist / factor.max(1e-3)).clamp(1e-4, 1e6);
    }

    /// Frame a bounding box for a viewport of the given width / height, keeping the orientation.
    pub fn fit(&mut self, min: [f32; 3], max: [f32; 3], aspect: f32) {
        let d = sub(max, min);
        let radius = (0.5 * dot(d, d).sqrt()).max(1e-4);
        self.target = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])];
        // the narrower of the vertical and horizontal half-angles has to contain the bounding sphere
        let half_v = FOV_Y * 0.5;
        let half = half_v.min((half_v.tan() * aspect.max(0.05)).atan());
        self.dist = radius / half.sin() * 1.1;
    }

    fn view_proj(&self, aspect: f32) -> [[f32; 4]; 4] {
        let eye = self.eye();
        let f = norm(sub(self.target, eye));
        let s = norm(cross(f, [0.0, 0.0, 1.0]));
        let u = cross(s, f);
        // right-handed look-at, column-major
        let view = [
            [s[0], u[0], -f[0], 0.0],
            [s[1], u[1], -f[1], 0.0],
            [s[2], u[2], -f[2], 0.0],
            [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
        ];
        let near = self.dist * 0.02;
        let far = self.dist * 60.0;
        let t = 1.0 / (FOV_Y * 0.5).tan();
        // right-handed perspective, depth 0..1
        let proj = [
            [t / aspect, 0.0, 0.0, 0.0],
            [0.0, t, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, near * far / (near - far), 0.0],
        ];
        let mut m = [[0.0f32; 4]; 4];
        for (c, col) in m.iter_mut().enumerate() {
            for (r, cell) in col.iter_mut().enumerate() {
                *cell = (0..4).map(|k| proj[k][r] * view[c][k]).sum();
            }
        }
        m
    }
}

/// One uploaded draw: a triangle list and a line list.
pub struct GpuPart {
    pub name: String,
    tris: Option<(wgpu::Buffer, u32)>,
    lines: Option<(wgpu::Buffer, u32)>,
}

fn upload(device: &wgpu::Device, data: &[Vertex]) -> Option<(wgpu::Buffer, u32)> {
    if data.is_empty() {
        return None;
    }
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sculta-studio vertices"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::VERTEX,
    });
    Some((buf, data.len() as u32))
}

impl GpuPart {
    pub fn new(device: &wgpu::Device, name: &str, tris: &[Vertex], lines: &[Vertex]) -> Self {
        Self { name: name.to_string(), tris: upload(device, tris), lines: upload(device, lines) }
    }
}

struct Targets {
    size: [u32; 2],
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    resolve: wgpu::TextureView,
}

pub struct Viewport {
    tri_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    targets: Option<Targets>,
    texture_id: Option<egui::TextureId>,
}

impl Viewport {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sculta-studio shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sculta-studio uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];
        let make = |topology: wgpu::PrimitiveTopology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sculta-studio pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attrs,
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(COLOR_FORMAT.into())],
                }),
                primitive: wgpu::PrimitiveState { topology, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: SAMPLES, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            tri_pipeline: make(wgpu::PrimitiveTopology::TriangleList),
            line_pipeline: make(wgpu::PrimitiveTopology::LineList),
            uniforms,
            bind_group,
            targets: None,
            texture_id: None,
        }
    }

    fn ensure_targets(&mut self, rs: &egui_wgpu::RenderState, size: [u32; 2]) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let make = |format, samples, usage| {
            rs.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("sculta-studio target"),
                    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let attach = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let targets = Targets {
            size,
            msaa: make(COLOR_FORMAT, SAMPLES, attach),
            depth: make(DEPTH_FORMAT, SAMPLES, attach),
            resolve: make(COLOR_FORMAT, 1, attach | wgpu::TextureUsages::TEXTURE_BINDING),
        };
        let mut renderer = rs.renderer.write();
        match self.texture_id {
            Some(id) => renderer.update_egui_texture_from_wgpu_texture(
                &rs.device,
                &targets.resolve,
                wgpu::FilterMode::Linear,
                id,
            ),
            None => {
                self.texture_id =
                    Some(renderer.register_native_texture(&rs.device, &targets.resolve, wgpu::FilterMode::Linear));
            }
        }
        self.targets = Some(targets);
    }

    /// Draw `parts` and return the egui texture to show.
    pub fn render<'a>(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        camera: &Camera,
        parts: impl Iterator<Item = &'a GpuPart>,
        show_edges: bool,
    ) -> egui::TextureId {
        let size = [size[0].clamp(1, 8192), size[1].clamp(1, 8192)];
        self.ensure_targets(rs, size);
        let targets = self.targets.as_ref().expect("targets were just created");
        let eye = camera.eye();
        let uniforms = Uniforms {
            view_proj: camera.view_proj(size[0] as f32 / size[1] as f32),
            eye: [eye[0], eye[1], eye[2], 1.0],
        };
        rs.queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = rs.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sculta-studio viewport"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.msaa,
                    depth_slice: None,
                    resolve_target: Some(&targets.resolve),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.075, g: 0.082, b: 0.095, a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            let parts: Vec<&GpuPart> = parts.collect();
            pass.set_pipeline(&self.tri_pipeline);
            for p in &parts {
                if let Some((buf, n)) = &p.tris {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
            pass.set_pipeline(&self.line_pipeline);
            // helper draws without triangles (grid, axes) are not part outlines: always shown
            for p in parts.iter().filter(|p| show_edges || p.tris.is_none()) {
                if let Some((buf, n)) = &p.lines {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
        }
        rs.queue.submit([encoder.finish()]);
        self.texture_id.expect("texture registered with the targets")
    }
}
