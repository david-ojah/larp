//! Intermediate `R16G16B16A16_FLOAT` output stand-in for upscalers when the
//! host `OUTPUT` texture is `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` (67).
//!
//! Some AMD drivers report RTV/UAV support for `R9G9B9E5_SHAREDEXP`, so
//! `crate::resource::target_format(67)` leaves the host resource in format 67.
//! External upscaler runtimes such as OpenSR reject `output format 67 not
//! supported`. When `output` is format 67, we let the upscaler write to a
//! matching `DXGI_FORMAT_R16G16B16A16_FLOAT` texture and pack it back into the
//! title's `R9G9B9E5_SHAREDEXP` texture via a small compute (or RTV fallback)
//! pass.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::barriers::{
    ACCESS_COMMON, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, LAYOUT_COMMON, LAYOUT_RENDER_TARGET,
    LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING,
};
use crate::host::HostList;

const BLOCK: u32 = 8;
const VIEWS: u32 = 64;
const FIRST: [u32; 6] = [0; 6];
const CONSTANTS: u32 = 2;

const CS_SOURCE: &str = r#"
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);

cbuffer Size : register(b0) {
    uint width;
    uint height;
};

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < width && id.y < height) {
        dst[id.xy] = src.Load(int3(id.xy, 0));
    }
}
"#;

const VS_SOURCE: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};

VSOut main(uint id : SV_VertexID) {
    VSOut o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

const PS_SOURCE: &str = r#"
Texture2D<float4> src : register(t0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    return src.Load(int3((int2)pos.xy, 0));
}
"#;

#[derive(Clone, Copy, PartialEq, Eq)]
enum WriteMode {
    Uav,
    Rtv,
}

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    #[allow(dead_code)]
    rtvs: ID3D12DescriptorHeap,
    rtv_cpu: usize,
    rtv_step: u32,
    rtv_next: AtomicU32,
    cs_pipeline: OnceLock<Option<ID3D12PipelineState>>,
    ps_pipeline: OnceLock<Option<ID3D12PipelineState>>,
    staging: Mutex<Option<ID3D12Resource>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Sync for Pass {}

static GIVEN_UP: OnceLock<String> = OnceLock::new();

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("upscale_output: R9G9B9E5 conversion disabled for the run: {why}");
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| Pass::new(device).map_err(|e| give_up(format!("init failed ({e})"))).ok())
        .as_ref()
}

fn format_mode(device: &ID3D12Device) -> Option<WriteMode> {
    static MODE: OnceLock<Option<WriteMode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            ..Default::default()
        };
        // SAFETY: plain query into a stack struct of its size.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if ok.is_err() {
            give_up("CheckFeatureSupport(R9G9B9E5_SHAREDEXP) failed".to_owned());
            return None;
        }
        let uav = support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0;
        if uav {
            return Some(WriteMode::Uav);
        }
        if support.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 != 0 {
            return Some(WriteMode::Rtv);
        }
        give_up("R9G9B9E5_SHAREDEXP supports neither UAV typed store nor RenderTarget".to_owned());
        None
    })
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        ];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: `params` and `ranges` live across serialization; plain D3D12 object creation.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let rtvs: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: VIEWS / 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                rtv_cpu: rtvs.GetCPUDescriptorHandleForHeapStart().ptr,
                rtv_step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
                rtvs,
                rtv_next: AtomicU32::new(0),
                cs_pipeline: OnceLock::new(),
                ps_pipeline: OnceLock::new(),
                staging: Mutex::new(None),
            })
        }
    }

    fn cs_pipeline(&self, device: &ID3D12Device) -> Option<&ID3D12PipelineState> {
        self.cs_pipeline
            .get_or_init(|| {
                use windows::core::s;
                let code = crate::host::compile(CS_SOURCE, s!("main"), s!("cs_5_1"))
                    .map_err(|e| give_up(format!("CS compile ({e})")))
                    .ok()?;
                // SAFETY: `self.root` and `code` are valid through pipeline creation.
                unsafe {
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                }
                .map_err(|e| give_up(format!("CS PSO ({e})")))
                .ok()
            })
            .as_ref()
    }

    fn ps_pipeline(&self, device: &ID3D12Device) -> Option<&ID3D12PipelineState> {
        self.ps_pipeline
            .get_or_init(|| {
                use windows::core::s;
                let vs = crate::host::compile(VS_SOURCE, s!("main"), s!("vs_5_1"))
                    .map_err(|e| give_up(format!("VS compile ({e})")))
                    .ok()?;
                let ps = crate::host::compile(PS_SOURCE, s!("main"), s!("ps_5_1"))
                    .map_err(|e| give_up(format!("PS compile ({e})")))
                    .ok()?;
                let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
                rtv_formats[0] = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
                let mut blend = D3D12_BLEND_DESC::default();
                blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
                let raster = D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: false.into(),
                    ..Default::default()
                };
                // SAFETY: `self.root`, `vs`, and `ps` are live through pipeline creation.
                unsafe {
                    device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root),
                        VS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: vs.as_ptr().cast(),
                            BytecodeLength: vs.len(),
                        },
                        PS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: ps.as_ptr().cast(),
                            BytecodeLength: ps.len(),
                        },
                        BlendState: blend,
                        SampleMask: u32::MAX,
                        RasterizerState: raster,
                        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                        NumRenderTargets: 1,
                        RTVFormats: rtv_formats,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    })
                }
                .map_err(|e| give_up(format!("PS PSO ({e})")))
                .ok()
            })
            .as_ref()
    }

    fn staging(&self, device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
        let mut slot = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = slot.as_ref() {
            // SAFETY: live resource.
            let d = unsafe { existing.GetDesc() };
            if (d.Width, d.Height) == (desc.Width, desc.Height) {
                return Some(existing.clone());
            }
        }
        let made_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: desc.Width,
            Height: desc.Height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain committed texture created in COMMON layout.
        let res = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &made_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        };
        let made = match (res, made) {
            (Ok(()), Some(t)) => t,
            (err, _) => {
                give_up(format!("CreateCommittedResource(RGBA16F {}x{}): {err:?}", desc.Width, desc.Height));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            "upscale_output: created R16G16B16A16_FLOAT staging texture for R9G9B9E5_SHAREDEXP output"
        );
        *slot = Some(made.clone());
        Some(made)
    }
}

/// Active `R16G16B16A16_FLOAT` stand-in for an `R9G9B9E5_SHAREDEXP` upscaler
/// output texture during one dispatch.
pub(crate) struct StagedOutput {
    pass: &'static Pass,
    device: ID3D12Device,
    mode: WriteMode,
    staging: ID3D12Resource,
    width: u32,
    height: u32,
}

impl StagedOutput {
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.staging
    }

    /// Transitions `staging` back to `LAYOUT_COMMON` if the upscaler dispatch
    /// failed or was skipped.
    pub(crate) fn abort(self, list: &HostList) {
        let back = crate::barriers::texture_transition(
            &self.staging,
            FIRST,
            [SYNC_ALL, SYNC_ALL],
            [ACCESS_COMMON, ACCESS_COMMON],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_COMMON],
        );
        crate::barriers::record_textures(&list.list, &[back]);
    }

    /// Copies/packs `staging` (`R16G16B16A16_FLOAT`) into `out` (`R9G9B9E5_SHAREDEXP`),
    /// leaving `out` in `LAYOUT_UNORDERED_ACCESS` and `staging` in `LAYOUT_COMMON`.
    pub(crate) fn finish(self, list: &HostList, state: &mut crate::draw::State, out: &ID3D12Resource, upscale: [u32; 2]) {
        let copy_w = if upscale[0] != 0 { upscale[0].min(self.width) } else { self.width };
        let copy_h = if upscale[1] != 0 { upscale[1].min(self.height) } else { self.height };
        let slot = self.pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.pass.cpu + ((slot + at) * self.pass.step) as usize,
        };
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        let l = &list.list;

        match self.mode {
            WriteMode::Uav => {
                let Some(pipeline) = self.pass.cs_pipeline(&self.device) else {
                    self.abort(list);
                    return;
                };
                let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV {
                            MipSlice: 0,
                            PlaneSlice: 0,
                        },
                    },
                };
                let to_srv = crate::barriers::texture_transition(
                    &self.staging,
                    FIRST,
                    [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                    [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                    [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                );
                let to_common = crate::barriers::texture_transition(
                    &self.staging,
                    FIRST,
                    [SYNC_COMPUTE_SHADING, SYNC_ALL],
                    [ACCESS_SHADER_RESOURCE, ACCESS_COMMON],
                    [LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON],
                );
                let out_sync = crate::barriers::texture_transition(
                    out,
                    FIRST,
                    [SYNC_COMPUTE_SHADING, SYNC_ALL],
                    [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                    [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                );
                let constants = [copy_w, copy_h];
                // SAFETY: `list` is open; descriptor slots, root signature, pipeline, and resources are live.
                unsafe {
                    self.device.CreateShaderResourceView(&self.staging, Some(&srv_desc), cpu(0));
                    crate::shows::wrote(cpu(0), Some(&self.staging), "upscale_output RGBA16F SRV");
                    self.device
                        .CreateUnorderedAccessView(out, None::<&ID3D12Resource>, Some(&uav_desc), cpu(1));
                    crate::shows::wrote(cpu(1), Some(out), "upscale_output R9G9B9E5 UAV");
                    crate::barriers::record_textures(l, &[to_srv]);
                    l.SetDescriptorHeaps(&[Some(self.pass.views.clone())]);
                    l.SetComputeRootSignature(&self.pass.root);
                    l.SetPipelineState(pipeline);
                    l.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const constants).cast(), 0);
                    l.SetComputeRootDescriptorTable(
                        1,
                        D3D12_GPU_DESCRIPTOR_HANDLE {
                            ptr: self.pass.gpu + u64::from(slot * self.pass.step),
                        },
                    );
                    l.Dispatch(copy_w.div_ceil(BLOCK), copy_h.div_ceil(BLOCK), 1);
                    crate::barriers::record_textures(l, &[to_common, out_sync]);
                }
            }
            WriteMode::Rtv => {
                let Some(pipeline) = self.pass.ps_pipeline(&self.device) else {
                    self.abort(list);
                    return;
                };
                let rtv_slot = self.pass.rtv_next.fetch_add(1, Relaxed) % (VIEWS / 2);
                let rtv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: self.pass.rtv_cpu + (rtv_slot * self.pass.rtv_step) as usize,
                };
                let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_RTV {
                            MipSlice: 0,
                            PlaneSlice: 0,
                        },
                    },
                };
                let staging_srv = crate::barriers::texture_transition(
                    &self.staging,
                    FIRST,
                    [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                    [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                    [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                );
                let out_rtv = crate::barriers::texture_transition(
                    out,
                    FIRST,
                    [SYNC_ALL, 0x10 /* SYNC_RENDER_TARGET */],
                    [ACCESS_COMMON, 0x4 /* ACCESS_RENDER_TARGET */],
                    [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET],
                );
                let staging_common = crate::barriers::texture_transition(
                    &self.staging,
                    FIRST,
                    [SYNC_ALL_SHADING, SYNC_ALL],
                    [ACCESS_SHADER_RESOURCE, ACCESS_COMMON],
                    [LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON],
                );
                let out_uav = crate::barriers::texture_transition(
                    out,
                    FIRST,
                    [0x10 /* SYNC_RENDER_TARGET */, SYNC_ALL],
                    [0x4 /* ACCESS_RENDER_TARGET */, ACCESS_COMMON],
                    [LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS],
                );
                let viewport = D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: copy_w as f32,
                    Height: copy_h as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                };
                let scissor = windows::Win32::Foundation::RECT {
                    left: 0,
                    top: 0,
                    right: copy_w as i32,
                    bottom: copy_h as i32,
                };
                // SAFETY: `list` is open; descriptor slots, root signature, pipeline, and resources are live.
                unsafe {
                    self.device.CreateShaderResourceView(&self.staging, Some(&srv_desc), cpu(0));
                    crate::shows::wrote(cpu(0), Some(&self.staging), "upscale_output RGBA16F SRV");
                    self.device.CreateRenderTargetView(out, Some(&rtv_desc), rtv_cpu);
                    crate::barriers::record_textures(l, &[staging_srv, out_rtv]);
                    l.SetDescriptorHeaps(&[Some(self.pass.views.clone())]);
                    l.SetGraphicsRootSignature(&self.pass.root);
                    l.SetPipelineState(pipeline);
                    l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    l.RSSetViewports(&[viewport]);
                    l.RSSetScissorRects(&[scissor]);
                    l.OMSetRenderTargets(1, Some(&rtv_cpu), false, None);
                    l.SetGraphicsRootDescriptorTable(
                        1,
                        D3D12_GPU_DESCRIPTOR_HANDLE {
                            ptr: self.pass.gpu + u64::from(slot * self.pass.step),
                        },
                    );
                    l.DrawInstanced(3, 1, 0, 0);
                    crate::barriers::record_textures(l, &[staging_common, out_uav]);
                }
            }
        }
        state.after_foreign(list);
    }
}

/// If `out` is `DXGI_FORMAT_R9G9B9E5_SHAREDEXP`, allocates/reuses an
/// `R16G16B16A16_FLOAT` staging texture, transitions it to `LAYOUT_UNORDERED_ACCESS`,
/// and keeps it alive on `list`.
pub(crate) fn prepare(list: &HostList, out: &ID3D12Resource) -> Option<StagedOutput> {
    if GIVEN_UP.get().is_some() {
        return None;
    }
    // SAFETY: live resource.
    let desc = unsafe { out.GetDesc() };
    if desc.Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
    {
        return None;
    }
    let host = crate::host::host()?;
    let device = host.device.clone();
    let mode = format_mode(&device)?;
    let supported = match mode {
        WriteMode::Uav => desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        WriteMode::Rtv => desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    };
    if !supported {
        return None;
    }
    let pass = pass(&device)?;
    let staging = pass.staging(&device, &desc)?;
    let to_uav = crate::barriers::texture_transition(
        &staging,
        FIRST,
        [SYNC_ALL, SYNC_ALL_SHADING],
        [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
        [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS],
    );
    crate::barriers::record_textures(&list.list, &[to_uav]);
    list.keep(&staging);
    Some(StagedOutput {
        pass,
        device,
        mode,
        staging,
        width: desc.Width as u32,
        height: desc.Height,
    })
}
