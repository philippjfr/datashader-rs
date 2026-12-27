//! Spatial selection on resident [`Points`]: the rows inside a box, circle or polygon as a
//! [`Selection`], computed by the `select_*` kernels of [`datashader_wgsl::SELECT`].
//!
//! The shapes are datashader-core's, and so is the rule: inclusive boxes and circles, even-odd
//! polygons with the half-open crossing test. The kernels compare in `f32` with the query split
//! into an `f32` and its residual, and read the points' residuals when they have them, so a
//! point can only disagree with [`datashader_core::GridIndex::select`] when it is within `f32`
//! rounding of the boundary.

use datashader_core::index::{Circle, Polygon, Rect};
use datashader_core::selection::{Predicate, Selection};
use datashader_wgsl::{
    f32_key_range, i32_key_range, key_f32, key_i32, pack_polygon, FLAG_PRECISE, SELECT_MAX_EDGES,
    WHERE_FLAG_INT, WHERE_IN, WHERE_ISNAN, WHERE_MAX_MEMBERS, WHERE_NOTNAN, WHERE_RANGE, WORKGROUP,
};
use wgpu::util::DeviceExt;

use crate::{
    chunk_uniforms, compute_layout, compute_pipeline, dispatch_chunks, ms, now, Context, Error,
    Points, Report,
};

/// A query shape for [`Selector::select`].
#[derive(Clone, Copy, Debug)]
pub enum Shape<'a> {
    Box(Rect),
    Radius(Circle),
    Polygon(&'a Polygon),
}

/// `Params` of select.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SelectParams {
    n: u32,
    offset: u32,
    flags: u32,
    nedges: u32,
    a: [f32; 4],
    a_lo: [f32; 4],
    nstrips: u32,
    sy0: f32,
    sscale: f32,
    /// Always 0: select.wgsl XORs differences with it to keep Metal's fast math from
    /// reassociating them.
    zero: u32,
}

/// A resident column [`Selector::select_where`] can test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhereColumn {
    /// The values, as the `f32` they were uploaded as.
    Values,
    /// The category codes, as `i32`.
    Codes,
}

/// `Params` of where.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct WhereParams {
    n: u32,
    offset: u32,
    mode: u32,
    flags: u32,
    lo: u32,
    hi: u32,
    nmembers: u32,
    _pad: u32,
}

/// What where.wgsl tests: a mode, the key range of `WHERE_RANGE` and the sorted member keys of
/// `WHERE_IN`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhereTest {
    pub mode: u32,
    pub lo: u32,
    pub hi: u32,
    pub members: Vec<u32>,
}

impl WhereTest {
    fn mode(mode: u32) -> Self {
        Self {
            mode,
            lo: 0,
            hi: 0,
            members: Vec::new(),
        }
    }

    fn range((lo, hi): (u32, u32)) -> Self {
        Self {
            lo,
            hi,
            ..Self::mode(WHERE_RANGE)
        }
    }
}

/// The where.wgsl test for `predicate` on an f32 column, or an i32 one with `int`; `None`
/// when no row can pass. datashader-js's `whereTest` is the port.
pub fn where_params(predicate: &Predicate, int: bool) -> Result<Option<WhereTest>, Error> {
    let range = |r: Option<(u32, u32)>| r.map(WhereTest::range);
    Ok(match *predicate {
        Predicate::IsNan if int => None,
        Predicate::NotNan if int => range(i32_key_range(i128::MIN, i128::MAX)),
        Predicate::IsNan => Some(WhereTest::mode(WHERE_ISNAN)),
        Predicate::NotNan => Some(WhereTest::mode(WHERE_NOTNAN)),
        Predicate::In(ref set) => {
            let mut keys: Vec<u32> = if int {
                set.iter()
                    .filter_map(|&m| i32::try_from(m).ok())
                    .map(key_i32)
                    .collect()
            } else {
                // Only members an f32 holds exactly can equal a value.
                set.iter()
                    .filter(|&&m| (m as f32) as i128 == m as i128)
                    .map(|&m| key_f32(m as f32))
                    .collect()
            };
            keys.sort_unstable();
            keys.dedup();
            if keys.len() > WHERE_MAX_MEMBERS as usize {
                return Err(Error::Unsupported(format!(
                    "\"in\" with more than {WHERE_MAX_MEMBERS} members"
                )));
            }
            (!keys.is_empty()).then_some(WhereTest {
                members: keys,
                ..WhereTest::mode(WHERE_IN)
            })
        }
        _ if int => range(
            predicate
                .int_bounds()
                .and_then(|(lo, hi)| i32_key_range(lo, hi)),
        ),
        Predicate::Gt(t) => range(f32_key_range(t, true, f64::INFINITY, false)),
        Predicate::Ge(t) => range(f32_key_range(t, false, f64::INFINITY, false)),
        Predicate::Lt(t) => range(f32_key_range(f64::NEG_INFINITY, false, t, true)),
        Predicate::Le(t) => range(f32_key_range(f64::NEG_INFINITY, false, t, false)),
        Predicate::Between(a, b) => range(f32_key_range(a, false, b, false)),
        Predicate::IntBetween(a, b) => {
            // As in core, the extreme bounds stand for every value past them (the infinities
            // too). Otherwise the f64 nearest a bound, stepped inside when it rounded outside,
            // passes the same f32 values: no f32 lies strictly between two adjacent f64s.
            let lo = if a == i128::MIN {
                f64::NEG_INFINITY
            } else {
                a as f64
            };
            let hi = if b == i128::MAX {
                f64::INFINITY
            } else {
                b as f64
            };
            let lo = if lo.is_finite() && (lo as i128) < a {
                lo.next_up()
            } else {
                lo
            };
            let hi = if hi.is_finite() && (hi as i128) > b {
                hi.next_down()
            } else {
                hi
            };
            range(f32_key_range(lo, false, hi, false))
        }
    })
}

/// The selection pipelines of a [`Context`], compiled once.
pub struct Selector {
    layout: wgpu::BindGroupLayout,
    box_: wgpu::ComputePipeline,
    radius: wgpu::ComputePipeline,
    polygon: wgpu::ComputePipeline,
    where_layout: wgpu::BindGroupLayout,
    where_: wgpu::ComputePipeline,
    /// Bound in place of the polygon buffers for box and radius queries.
    placeholder: wgpu::Buffer,
}

impl std::fmt::Debug for Selector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Selector").finish_non_exhaustive()
    }
}

/// `v` relative to the origin as `(hi, lo)`; infinite bounds keep a zero residual so they stay
/// infinite in the kernels' `(p - hi) + (r - lo)`.
fn split(v: f64) -> (f32, f32) {
    let (hi, lo) = datashader_wgsl::split(v);
    (hi, if lo.is_finite() { lo } else { 0.0 })
}

impl Selector {
    pub fn new(ctx: &Context) -> Self {
        let device = &ctx.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datashader-wgpu select"),
            source: wgpu::ShaderSource::Wgsl(datashader_wgsl::SELECT.into()),
        });
        let layout = compute_layout::<SelectParams>(
            device,
            "datashader-wgpu select",
            true,
            &[true, true, true, true, true, false],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("datashader-wgpu select"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let where_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datashader-wgpu where"),
            source: wgpu::ShaderSource::Wgsl(datashader_wgsl::WHERE.into()),
        });
        let where_layout = compute_layout::<WhereParams>(
            device,
            "datashader-wgpu where",
            true,
            &[true, true, false],
        );
        let where_ = compute_pipeline(
            device,
            "datashader-wgpu where",
            &where_layout,
            &where_module,
            "select_where",
        );
        Self {
            where_layout,
            where_,
            box_: pipeline("select_box"),
            radius: pipeline("select_radius"),
            polygon: pipeline("select_polygon"),
            layout,
            placeholder: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("datashader-wgpu select placeholder"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// The rows of `pts` inside `shape`. Blocks until the mask is read back.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn select(
        &self,
        ctx: &Context,
        pts: &Points,
        shape: &Shape,
    ) -> Result<(Selection, Report), Error> {
        pollster::block_on(self.select_async(ctx, pts, shape))
    }

    pub async fn select_async(
        &self,
        ctx: &Context,
        pts: &Points,
        shape: &Shape<'_>,
    ) -> Result<(Selection, Report), Error> {
        ctx.check()?;
        if pts.quant.is_some() {
            return Err(Error::Unsupported(
                "spatial selection on quantized points".into(),
            ));
        }
        let (ox, oy) = pts.origin;
        let mut params = SelectParams {
            flags: if pts.residuals.is_some() {
                FLAG_PRECISE
            } else {
                0
            },
            ..Default::default()
        };
        let mut packed = None;
        let pipeline = match shape {
            Shape::Box(r) => {
                let q = [
                    split(r.x0 - ox),
                    split(r.y0 - oy),
                    split(r.x1 - ox),
                    split(r.y1 - oy),
                ];
                params.a = q.map(|v| v.0);
                params.a_lo = q.map(|v| v.1);
                &self.box_
            }
            Shape::Radius(c) => {
                let (cx, cx_lo) = split(c.cx - ox);
                let (cy, cy_lo) = split(c.cy - oy);
                params.a = [cx, cy, 0.0, (c.r * c.r) as f32];
                params.a_lo = [cx_lo, cy_lo, 0.0, 0.0];
                &self.radius
            }
            Shape::Polygon(p) => {
                if p.num_edges() > SELECT_MAX_EDGES as usize {
                    return Err(Error::Unsupported(format!(
                        "polygons of more than {SELECT_MAX_EDGES} edges"
                    )));
                }
                let pk = pack_polygon(p.edges(), pts.origin);
                params.nedges = pk.nedges;
                params.nstrips = pk.nstrips;
                params.sy0 = pk.sy0;
                params.sscale = pk.sscale;
                packed = Some(pk);
                &self.polygon
            }
        };

        let (ebytes, sbytes) = packed
            .as_ref()
            .map_or((0, 0), |p| (p.edges.len().max(8) * 4, p.strips.len() * 4));
        let device = &ctx.device;
        run_mask(
            ctx,
            (
                "datashader-wgpu select mask",
                "datashader-wgpu select staging",
            ),
            pts.n,
            &[(ebytes, true), (sbytes, true)],
            pipeline,
            WORKGROUP,
            |mask_buf| {
                let poly_bufs = packed.as_ref().map(|p| {
                    let mut edges = p.edges.clone();
                    edges.resize(edges.len().max(8), 0.0);
                    let init = |label, contents: &[u8]| {
                        ctx.tracked(
                            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some(label),
                                contents,
                                usage: wgpu::BufferUsages::STORAGE,
                            }),
                            contents.len(),
                        )
                    };
                    (
                        init("datashader-wgpu select edges", bytemuck::cast_slice(&edges)),
                        init(
                            "datashader-wgpu select strips",
                            bytemuck::cast_slice(&p.strips),
                        ),
                    )
                });
                // A multiple of the workgroup, so every chunk starts on a mask word.
                let (ubuf, chunk, nchunks) = chunk_uniforms(
                    ctx,
                    "datashader-wgpu select params",
                    pts.n,
                    WORKGROUP,
                    |offset, n| SelectParams {
                        n,
                        offset,
                        ..params
                    },
                );
                let residuals = pts.residuals.as_ref().map_or(&ctx.no_residuals, |r| &r.buf);
                let (edges, strips) = poly_bufs
                    .as_ref()
                    .map_or((&self.placeholder, &self.placeholder), |(e, s)| {
                        (&e.buf, &s.buf)
                    });
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("datashader-wgpu select"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &ubuf,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<SelectParams>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pts.x.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: pts.y.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: residuals.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: edges.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: strips.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: mask_buf.as_entire_binding(),
                        },
                    ],
                });
                ((poly_bufs, ubuf), bind, chunk, nchunks)
            },
        )
        .await
    }

    /// The rows of `pts` whose `column` passes `predicate`, as datashader-core's
    /// [`select`](datashader_core::selection::select) on the `f32` values or `i32` codes the
    /// points hold, exactly. Blocks until the mask is read back.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn select_where(
        &self,
        ctx: &Context,
        pts: &Points,
        column: WhereColumn,
        predicate: &Predicate,
    ) -> Result<(Selection, Report), Error> {
        pollster::block_on(self.select_where_async(ctx, pts, column, predicate))
    }

    pub async fn select_where_async(
        &self,
        ctx: &Context,
        pts: &Points,
        column: WhereColumn,
        predicate: &Predicate,
    ) -> Result<(Selection, Report), Error> {
        ctx.check()?;
        let n = pts.n as usize;
        let int = column == WhereColumn::Codes;
        let col = match column {
            WhereColumn::Values if pts.has_values => &pts.values,
            WhereColumn::Codes if pts.codes.is_some() => pts.codes.as_ref().unwrap(),
            _ => {
                return Err(Error::Unsupported(format!(
                    "a predicate on {column:?}: the points were uploaded without them"
                )))
            }
        };
        let Some(WhereTest {
            mode,
            lo,
            hi,
            members,
        }) = where_params(predicate, int)?
        else {
            return Ok((Selection::new(n), Report::default()));
        };
        let mbytes = members.len().max(1) * 4;
        let device = &ctx.device;
        run_mask(
            ctx,
            (
                "datashader-wgpu where mask",
                "datashader-wgpu where staging",
            ),
            pts.n,
            &[(mbytes, true)],
            &self.where_,
            WORKGROUP * 32,
            |mask_buf| {
                let mut keys = members.clone();
                keys.resize(keys.len().max(1), 0);
                let mbuf = ctx.tracked(
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("datashader-wgpu where members"),
                        contents: bytemuck::cast_slice(&keys),
                        usage: wgpu::BufferUsages::STORAGE,
                    }),
                    mbytes,
                );
                // Each thread covers 32 rows, so a chunk is a multiple of 32 workgroups' rows.
                let (ubuf, chunk, nchunks) = chunk_uniforms(
                    ctx,
                    "datashader-wgpu where params",
                    pts.n,
                    WORKGROUP * 32,
                    |offset, n| WhereParams {
                        n,
                        offset,
                        mode,
                        flags: if int { WHERE_FLAG_INT } else { 0 },
                        lo,
                        hi,
                        nmembers: members.len() as u32,
                        _pad: 0,
                    },
                );
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("datashader-wgpu where"),
                    layout: &self.where_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &ubuf,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<WhereParams>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: col.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: mbuf.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: mask_buf.as_entire_binding(),
                        },
                    ],
                });
                ((mbuf, ubuf), bind, chunk, nchunks)
            },
        )
        .await
    }
}

async fn run_mask<K>(
    ctx: &Context,
    labels: (&str, &str),
    n_points: u32,
    extra_budget: &[(usize, bool)],
    pipeline: &wgpu::ComputePipeline,
    rows_per_group: u32,
    prepare: impl FnOnce(&wgpu::Buffer) -> (K, wgpu::BindGroup, u32, u32),
) -> Result<(Selection, Report), Error> {
    let n = n_points as usize;
    let words = 2 * n.div_ceil(64);
    let bytes = words.max(2) * 4;
    let mut budget = Vec::with_capacity(2 + extra_budget.len());
    budget.push((bytes, true));
    budget.push((bytes, false));
    budget.extend_from_slice(extra_budget);
    ctx.check_budget(&budget)?;
    let device = &ctx.device;
    let mask = ctx.tracked(
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(labels.0),
            size: bytes as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        bytes,
    );
    let staging = ctx.staging(labels.1, bytes);
    let (_keep, bind, chunk, nchunks) = prepare(&mask.buf);
    let t0 = now();
    let mut enc = device.create_command_encoder(&Default::default());
    enc.clear_buffer(&mask.buf, 0, None);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        dispatch_chunks(&mut pass, &bind, n_points, chunk, nchunks, rows_per_group);
    }
    ctx.queue.submit([enc.finish()]);
    ctx.wait().await?;
    let aggregate_ms = ms(t0);
    let t1 = now();
    let mask_words = ctx
        .read(&mask.buf, &staging.buf, bytes, |w| {
            w[..words]
                .chunks_exact(2)
                .map(|p| p[0] as u64 | (p[1] as u64) << 32)
                .collect::<Vec<u64>>()
        })
        .await?;
    let sel = Selection::from_words(n, mask_words)?;
    Ok((
        sel,
        Report {
            aggregate_ms,
            readback_ms: ms(t1),
            kernel_ms: None,
        },
    ))
}
