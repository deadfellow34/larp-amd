//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`, `exact_norm`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers,
//!   conversions of integers below 2^24 to `f32`).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//! - 16-bit float results round to nearest even (`lower.rs`
//!   `f16_bits_nearest`): the method is checked for every f32 magnitude on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers, one
//!   `f32` addition), and `v_cvt_f16_f32` on the host GPU and WARP.
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// `(Q, r)`: `Q = floor(a * 2^32 / d)` as the translation computes it in
/// 32 bits, `d = 2^w - 1`, and the remainder of `a * (2^32 mod d)` by `d`.
fn quotient(a: u32, w: u32) -> (u32, u32) {
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let mut q = a.wrapping_mul(kk as u32);
    let mut rem = a;
    if r != 1 {
        let t = a.wrapping_mul(r as u32);
        q = q.wrapping_add(t / d as u32);
        rem = t % d as u32;
    }
    (q, rem)
}

/// A model of `Lower::norm_quotient` (widths but 11 and 12).
fn model_quotient(a: u32, w: u32) -> u32 {
    let (q, _) = quotient(a, w);
    let top = ((q >> 8) as f32).to_bits();
    let e = top >> 23;
    let shift = if q < 1 << 24 { 0 } else { e.wrapping_sub(127 + 15) };
    let up = (q << 1) >> shift & 1;
    let m = (q >> shift) + up;
    let scale = f32::from_bits((shift + 127 - 32) << 23);
    (m as f32 * scale).to_bits()
}

/// A model of `Lower::exact_norm`.
fn model_exact(a: u32, w: u32) -> u32 {
    let d = (1u64 << w) - 1;
    let kk = (1u64 << 32) / d;
    let (mut q, mut rem) = quotient(a, w);
    let mut bias = 127 + 23 - 32u32;
    if kk < 1 << 24 && q < 1 << 24 {
        let t = rem << 8;
        q = (q << 8) | (t / d as u32);
        rem = t % d as u32;
        bias = 127 + 23 - 40;
    }
    let shift = 1 + (25..32).filter(|&bit| q >= 1 << bit).count() as u32;
    let mant = q >> shift;
    let half = q >> (shift - 1) & 1;
    let rest = (q & ((1 << (shift - 1)) - 1)) | rem;
    let up = half & if rest != 0 { 1 } else { mant & 1 };
    let mant = mant + up;
    let carry = mant >> 24;
    let mant = mant >> carry;
    let bits = (bias + shift + carry) << 23 | (mant & 0x7F_FFFF);
    if a == 0 { 0 } else { bits }
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Every code of every width from 2 to 16 gives the nearest float by the
/// method `norm_quotient` takes for its width, and by `exact_norm` for any.
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..d {
            let want = nearest(a, d);
            let exact = model_exact(a, w);
            assert_eq!(exact, want, "exact_norm: {w}-bit code {a}: {exact:#010x}, want {want:#010x}");
            if !matches!(w, 11 | 12) {
                let got = model_quotient(a, w);
                assert_eq!(got, want, "norm_quotient: {w}-bit code {a}: {got:#010x}, want {want:#010x}");
            }
        }
    }
}

/// `x` as an f16 to nearest even, from its exact value: an f32 denormal is
/// zero, a NaN the top of its payload, quieted (as RDNA2 converts).
fn f16_nearest(x: u32) -> u16 {
    let sign = (x >> 16 & 0x8000) as u16;
    let a = x & 0x7FFF_FFFF;
    if a > 0x7F80_0000 {
        return sign | 0x7E00 | (a >> 13 & 0x3FF) as u16;
    }
    if a < 0x80_0000 {
        return sign;
    }
    let v = f64::from(f32::from_bits(a));
    if v >= 65520.0 {
        return sign | 0x7C00;
    }
    let bits = if v < 2f64.powi(-14) {
        (v * 2f64.powi(24)).round_ties_even() as u32
    } else {
        let e = (a >> 23) as i32 - 127;
        let q = ((v / 2f64.powi(e) - 1.0) * 1024.0).round_ties_even() as u32;
        // q of 1024 carries into the exponent.
        (((e + 15) as u32) << 10) + q
    };
    sign | bits as u16
}

/// A model of `Lower::f16_bits_nearest`.
fn model_f16_nearest(x: u32) -> u16 {
    let sign = x >> 16 & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let shifted = a >> 13;
    let normal = a.wrapping_add(0xFFFu32.wrapping_sub(0x3800_0000)).wrapping_add(shifted & 1) >> 13;
    let normal = normal.min(0x7C00);
    let den = (f32::from_bits(a) + 0.5).to_bits().wrapping_sub(0x3F00_0000);
    let r = if a < 0x3880_0000 { den } else { normal };
    let r = if a > 0x7F80_0000 { shifted & 0x3FF | 0x7E00 } else { r };
    (r | sign) as u16
}

/// Every f32 magnitude narrows to the half nearest it by the method
/// `f16_bits_nearest` emits (signs on the GPU below). Every one of 2^31: run
/// it with `--release`.
#[test]
fn f16_narrowing_is_nearest_for_every_f32() {
    for x in 0..=0x7FFF_FFFFu32 {
        let (got, want) = (model_f16_nearest(x), f16_nearest(x));
        assert_eq!(got, want, "{x:#010x} ({}): {got:#06x}, want {want:#06x}", f32::from_bits(x));
    }
}

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, None, |_| {})
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(body: &[u32], heap: bool, threads: [u32; 3], wave64: bool, emitted: bool) -> HostShader {
        build_cs_full(body, heap, threads, wave64, emitted, None, |_| {})
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, extra_uav, check)
    }

    fn build_cs_full(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some(table_offset_dwords) = extra_uav {
            native.used.push(UsedResource { table_offset_dwords, ..native.used[0] });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads,
            });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        if emitted {
            let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
            let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        check(&l);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some((4, 480)),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some(480), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (format!("dx.op.bufferStore.{ty}"), [0x100a, format], Some(15)),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// One GPU test at a time (several at once on WARP have hung or
    /// crashed the test process in cool_fox's runs).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` of 4 elements, and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there. An unordered view of the buffer from byte 64 (for
    /// stores; the translation reads a view the program picks from the heap
    /// and does not write as a shader resource), or with `read` a shader
    /// resource view of other memory whose first two dwords are those.
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        read: Option<[u32; 2]>,
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 4 * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = None;
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.read {
                    None => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    Some(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source = Some(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 4 * i as u64, &target, 0, 4);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// `v_cvt_f16_f32` rounds to nearest even as the console does
    /// (`f16_bits_nearest`), on the host's f32 addition: normal, denormal and
    /// overflowing halves and their ties, f32 denormals, infinities and NaNs,
    /// of both signs.
    #[test]
    fn f16_narrowing_rounds_to_nearest_even_on_the_gpu() {
        let shader = build_valu_cs(&[vop1(0x00A, 0, vgpr(1))]);
        let mut mantissas = vec![0x7F_FFFF, 0x40_0000, 0x12_3456, 0x5A_5A5A];
        for k in 0..23 {
            mantissas.extend([1 << k, (1 << k) - 1, (3 << k) & 0x7F_FFFF]);
        }
        let mut cases = Vec::new();
        for sign in [0, 0x8000_0000u32] {
            for e in (0..4).chain(98..=146).chain(253..=255u32) {
                cases.extend(mantissas.iter().map(|m| [sign | e << 23 | m, 0, 0, 0]));
            }
        }
        run_cases(&shader, &cases, |backend, case, got| {
            let (got, want) = (got & 0xFFFF, u32::from(super::f16_nearest(case[0])));
            assert_eq!(got, want, "{backend}: {:#010x} narrowed to {got:#06x}, want {want:#06x}", case[0]);
        });
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some(data)),
                ] {
                    let typed = Typed { slot, format, stride, read };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }

    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    fn translated(body: &[u32], threads: u32, wave64: bool, host_wave32: bool) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE32.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of four waves: each console wave is a
    /// host wave, so the skip is taken wave-wide whatever the group.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide_in_any_group() {
        let (handles, widened) = translated(&per_lane_skip(), 128, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves: the console wave is the host's, the skip
    /// is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 128, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// On an AMD host the skip is not taken wave-wide (AMD's shader compiler crashes on the
    /// widened form, larp-amd #348): in a wave32 program and in a wave64 one on a host of
    /// 64-lane waves, each lane keeps its own descriptor (non-uniform), and the program is
    /// still translated.
    #[test]
    fn a_join_on_an_amd_host_falls_back_to_non_uniform() {
        let was = lower::TEST_HOST_AMD.replace(Some(true));
        let wave32 = handles_of(&per_lane_skip());
        let wave64 = translated(&per_lane_skip64(), 128, true, false);
        lower::TEST_HOST_AMD.set(was);
        for (handles, widened) in [wave32, wave64] {
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![s_mov_b32(12, 128), v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), 0xBF80_0000 | 9 << 16 | 2];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A device as [`device`] makes it, with the debug layer and GPU-based validation on when
    /// `LARP_TEST_GBV` is set.
    fn checked_device(warp: bool) -> Result<Host, String> {
        if std::env::var_os("LARP_TEST_GBV").is_some() {
            // SAFETY: a plain D3D12 call with a valid out pointer, before any device is made.
            unsafe {
                let mut debug: Option<ID3D12Debug1> = None;
                if D3D12GetDebugInterface(&mut debug).is_ok()
                    && let Some(d) = debug
                {
                    d.EnableDebugLayer();
                    d.SetEnableGPUBasedValidation(true);
                }
            }
        }
        device(warp)
    }

    /// The debug layer's stored messages on `host`'s device (none without it).
    fn debug_messages(host: &Host) -> Vec<String> {
        let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // SAFETY: the message is read into a buffer of the length the queue reports.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let b = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push(String::from_utf8_lossy(b).into_owned());
                }
            }
        }
        out
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k as usize * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let Ok(host) = checked_device(warp) else {
                eprintln!("{backend}: no device");
                continue;
            };
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                continue;
            }
            let got = run_two_views(&host, &shader);
            for m in debug_messages(&host) {
                eprintln!("{backend} debug layer: {m}");
            }
            let words = match got {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!("{backend}: a lane that skipped the region stored through another view: {by}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, glc: bool) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 129), vop1(0x001, 0, 135), vop1(0x001, 1, 131)];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops.iter().position(|o| o == handle).unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {ops:?}");
            }
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {ops:?}");
            assert!(ops.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {ops:?}");

            let ops = atomic_ops(op, false);
            assert!(!ops.iter().any(|o| o.starts_with("handle 0x100a")), "no typed handle: {ops:?}");
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    // ---- fast floats (`lower::fast_float`) ----

    /// `f` with [`lower::fast_float`] as `on`, on an AMD host ([`lower::host_is_amd`], where
    /// 16-bit float results are native halves in the fast forms), on this thread.
    fn with_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
        let was = lower::TEST_FAST_FLOAT.replace(Some(on));
        let amd = lower::TEST_HOST_AMD.replace(Some(true));
        let r = f();
        lower::TEST_FAST_FLOAT.set(was);
        lower::TEST_HOST_AMD.set(amd);
        r
    }

    /// VOP2 `op vdst, src0, vsrc1` (`src0`: 0..105 = SGPR, 128.. inline constants, 255 =
    /// literal, 256..511 = VGPR).
    const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// VOP3 `op vdst, src0, src1, src2` with `abs`/`neg` bits per source, `opsel` and clamp.
    const fn vop3(op: u32, vdst: u8, src: [u16; 3], abs: u8, neg: u8, opsel: u8, clamp: bool) -> [u32; 2] {
        [
            0x35 << 26 | op << 16 | (clamp as u32) << 15 | (opsel as u32 & 0xF) << 11 | (abs as u32 & 7) << 8 | vdst as u32,
            (neg as u32 & 7) << 29 | (src[2] as u32) << 18 | (src[1] as u32) << 9 | src[0] as u32,
        ]
    }

    const F_INF: u32 = 0x7F80_0000;
    const F_NAN: u32 = 0x7FC0_0000;

    /// Operands for two-operand float tests: zeros, infinities, NaNs (quiet, signalling,
    /// negative), denormals, ordinary values and extremes, of both signs.
    fn float_operands() -> Vec<u32> {
        let mut v = vec![0, F_INF, F_NAN, 0x7F80_0001, 0x7FFF_FFFF, 1, 0x7F_FFFF, 0x80_0000, 0x3F80_0000, 0x40A0_0000];
        v.extend([0x3EAA_AAAB, 0x7F7F_FFFF, 0x5F80_0000, 0x1F80_0000, 0x4049_0FDB, 0x3380_0000, 0x0080_0001]);
        let neg: Vec<u32> = v.iter().map(|x| x | 0x8000_0000).collect();
        v.extend(neg);
        v
    }

    /// Every pair of [`float_operands`] (both orders), with `c` from `thirds`.
    fn float_cases(thirds: &[u32]) -> Vec<[u32; 4]> {
        let ops = float_operands();
        let mut cases = Vec::new();
        for &a in &ops {
            for &b in &ops {
                for &c in thirds {
                    cases.push([a, b, c, 0]);
                }
            }
        }
        cases
    }

    /// A NaN f32.
    fn f_nan(x: u32) -> bool {
        x & 0x7FFF_FFFF > F_INF
    }

    /// Whether `fast` is `exact` up to the sign of a zero and a NaN's bits.
    fn same_f32(fast: u32, exact: u32) -> bool {
        fast == exact || (fast & 0x7FFF_FFFF == 0 && exact & 0x7FFF_FFFF == 0) || (f_nan(fast) && f_nan(exact))
    }

    /// Runs `body` ([`build_valu_cs`]) in its fast and its console-exact forms over `cases` on
    /// the hardware adapter and WARP, and asserts `allowed(case, fast, exact)` for each; the
    /// two forms are different programs unless `same_program`.
    fn fast_against_exact(body: &[u32], cases: &[[u32; 4]], same_program: bool, allowed: impl Fn([u32; 4], u32, u32) -> bool) {
        let fast = with_fast(true, || build_valu_cs(body));
        let exact = with_fast(false, || build_valu_cs(body));
        assert_eq!(fast.dxil == exact.dxil, same_program, "the fast form and the exact one of {body:#010x?}");
        let mut results = std::collections::HashMap::new();
        run_cases(&exact, cases, |backend, case, got| {
            results.insert((backend.to_owned(), case), got);
        });
        let mut bad = Vec::new();
        run_cases(&fast, cases, |backend, case, got| {
            let want = results[&(backend.to_owned(), case)];
            if !allowed(case, got, want) {
                bad.push(format!("{backend} {case:#010x?}: fast {got:#010x}, exact {want:#010x}"));
            }
        });
        assert!(bad.is_empty(), "{} not allowed: {:?}", bad.len(), &bad[..bad.len().min(12)]);
    }

    /// What a fast legacy multiply (`a × b`) may give where the exact one gives `exact`: its
    /// bits up to the sign of a zero and a NaN's bits, or +0 where a NaN operand makes it NaN.
    fn legacy_allowed(a: u32, b: u32, fast: u32, exact: u32) -> bool {
        same_f32(fast, exact) || (f_nan(exact) && (f_nan(a) || f_nan(b)) && fast == 0)
    }

    /// Fast legacy multiplies (`v_mul_legacy_f32`, `v_mad_legacy_f32`, `v_mac_legacy_f32`) give
    /// the exact form's bits but the sign of a zero, NaN bits, and +0 for a NaN times a
    /// number other than zero (NaN on the console): 0 × ±inf and 0 × NaN stay +0, in either
    /// order, on the hardware adapter and on WARP.
    #[test]
    fn fast_legacy_multiplies_differ_only_where_allowed() {
        let cases = float_cases(&[0]);
        fast_against_exact(&[vop2(0x07, 0, vgpr(1), 2)], &cases, false, |k, f, e| legacy_allowed(k[0], k[1], f, e));
        // a × b + c, and the accumulating form (v0 = c first).
        let cases = float_cases(&[0, 0x8000_0000, 0x3F80_0000, F_INF | 0x8000_0000, F_NAN]);
        let allowed = |k: [u32; 4], f: u32, e: u32| {
            // The sum carries a product NaN made +0 into c (or c's NaN).
            same_f32(f, e) || (f_nan(e) && (f_nan(k[0]) || f_nan(k[1])))
        };
        fast_against_exact(&vop3(0x140, 0, [vgpr(1), vgpr(2), vgpr(3)], 0, 0, 0, false), &cases, false, allowed);
        fast_against_exact(&[vop1(0x001, 0, vgpr(3)), vop2(0x06, 0, vgpr(1), 2)], &cases, false, allowed);
    }

    /// A legacy multiply by a normal constant (a literal, an inline constant, a negated one) is
    /// the plain product in the fast forms, by a zero constant +0; one by an infinity takes the
    /// general fast form.
    #[test]
    fn fast_legacy_multiplies_by_constants() {
        let cases: Vec<[u32; 4]> = float_operands().into_iter().map(|a| [a, 0, 0, 0]).collect();
        let by = |k: u32| move |c: [u32; 4], f: u32, e: u32| legacy_allowed(c[0], k, f, e);
        fast_against_exact(&[vop2(0x07, 0, 255, 1), 0x4020_0000], &cases, false, by(0x4020_0000));
        fast_against_exact(&[vop2(0x07, 0, 255, 1), 0x0080_0000], &cases, false, by(0x0080_0000));
        // -0.5 (inline 0.5 negated) × a.
        fast_against_exact(&vop3(0x107, 0, [240, vgpr(1), 0], 0, 1, 0, false), &cases, false, by(0xBF00_0000));
        fast_against_exact(&[vop2(0x07, 0, 255, 1), F_INF], &cases, false, by(F_INF));
        // By 0 (inline) and -0 (a literal): +0 both forms.
        fast_against_exact(&[vop2(0x07, 0, 128, 1)], &cases, true, |_, f, e| f == 0 && e == 0);
        fast_against_exact(&[vop2(0x07, 0, 255, 1), 0x8000_0000], &cases, true, |_, f, e| f == 0 && e == 0);
    }

    /// Fast maxima and minima (`v_max_f32`, `v_min_f32`, `v_max3_f32`, `v_min3_f32`) differ from
    /// the exact ones only in the sign of a zero result (a NaN operand gives the other operand
    /// in both); the fast median of three (`v_med3_f32`, its NaN tests in other words) is
    /// the exact one bit for bit.
    #[test]
    fn fast_maxima_and_minima_differ_only_in_zero_signs() {
        let cases = float_cases(&[0]);
        for op in [0x10, 0x0F] {
            fast_against_exact(&[vop2(op, 0, vgpr(1), 2)], &cases, false, |_, f, e| same_f32(f, e));
        }
        let some = [0, 0x8000_0000, 0x3F80_0000, 0xBF80_0000, F_INF, F_INF | 0x8000_0000, F_NAN, 0xFFC0_0001, 1, 0x3EAA_AAAB, 0x7F7F_FFFF, 0x8000_0001];
        let mut cases = Vec::new();
        for &a in &some {
            for &b in &some {
                for &c in &some {
                    cases.push([a, b, c, 0]);
                }
            }
        }
        for op in [0x154, 0x151] {
            fast_against_exact(&vop3(op, 0, [vgpr(1), vgpr(2), vgpr(3)], 0, 0, 0, false), &cases, false, |_, f, e| same_f32(f, e));
        }
        fast_against_exact(&vop3(0x157, 0, [vgpr(1), vgpr(2), vgpr(3)], 0, 0, 0, false), &cases, false, |_, f, e| f == e);
    }

    /// Every console program (`*.cdxil`) in `LARP_CHECK_DIR`, translated as on an AMD host with
    /// 64-lane waves in the form `LARP_FAST_FLOAT` picks, makes a pipeline on the hardware
    /// adapter (with stubs for the other stages of a draw); the DXIL validator's verdicts are
    /// counted (it finds signature parts of some draw programs not as it expects, whatever the
    /// form). With `LARP_CHECK_SAME=1` each translation must also be the `.dxil` beside its
    /// program (one the same translator dumped).
    #[test]
    #[ignore = "offline: LARP_CHECK_DIR holds programs of a private pipeline cache"]
    fn translations_validate_and_make_pipelines() {
        use super::super::host::{stub_ps, stub_vs};
        let Some(dir) = std::env::var_os("LARP_CHECK_DIR").map(std::path::PathBuf::from) else { return };
        let same = std::env::var("LARP_CHECK_SAME").is_ok_and(|v| v == "1");
        super::super::set_host_amd(true);
        super::super::set_host_rdna2(false);
        super::super::set_host_max_wave(64);
        let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).expect("the DXIL validator");
        let host = device(false).expect("an SM 6.6 hardware device");
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.sort();
        let [mut made, mut bad, mut invalid] = [0usize; 3];
        let mut slowest = (0.0f64, String::new());
        for path in files.iter().filter(|p| p.extension().is_some_and(|e| e == "cdxil")) {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let container = std::fs::read(path).unwrap();
            let t = match super::super::translate(&container) {
                Ok(t) => t,
                Err(e) => {
                    bad += 1;
                    println!("{name}: not translated ({e:?})");
                    continue;
                }
            };
            if same && std::fs::read(path.with_extension("dxil")).ok().as_deref() != Some(&t.dxil[..]) {
                bad += 1;
                println!("{name}: not the dumped translation");
            }
            let mut copy = t.dxil.clone();
            if let Err(e) = v.validate(&mut copy) {
                invalid += 1;
                println!("{name}: not valid: {e}");
            }
            let start = std::time::Instant::now();
            let r = match t.stage {
                HwStage::Cs => host.compute_pipeline(&t).map(|_| ()),
                HwStage::Ps => stub_vs(&t).and_then(|vs| host.pipeline(&vs, &t)).map(|_| ()),
                HwStage::Ms => host.mesh_pipeline(&t, &stub_ps()).map(|_| ()),
                _ => host.pipeline(&t, &stub_ps()).map(|_| ()),
            };
            let secs = start.elapsed().as_secs_f64();
            if secs > slowest.0 {
                slowest = (secs, name.clone());
            }
            match r {
                Ok(()) => {
                    made += 1;
                    println!("{name}: pipeline in {secs:.2} s");
                }
                Err(e) => {
                    bad += 1;
                    println!("{name}: no pipeline: {e}");
                }
            }
        }
        println!("pipelines {made}, failures {bad}, not valid {invalid}; slowest {:.2} s ({})", slowest.0, slowest.1);
        assert_eq!(bad, 0);
    }

    // ---- many cases a dispatch ----

    /// VOP3P `op vdst, src0, src1, src2`: `opsel` (bit k: source k's low result reads its
    /// high half), `opsel_hi` (likewise for the high result), `neg`, `neg_hi`.
    #[allow(clippy::too_many_arguments)]
    const fn vop3p(op: u32, vdst: u8, src: [u16; 3], opsel: u8, opsel_hi: u8, neg: u8, neg_hi: u8, clamp: bool) -> [u32; 2] {
        [
            0x33 << 26 | op << 16 | (clamp as u32) << 15 | (opsel_hi as u32 >> 2 & 1) << 14 | (opsel as u32 & 7) << 11
                | (neg_hi as u32 & 7) << 8 | vdst as u32,
            (neg as u32 & 7) << 29 | (opsel_hi as u32 & 3) << 27 | (src[2] as u32) << 18 | (src[1] as u32) << 9 | src[0] as u32,
        ]
    }

    /// SOP2 `op sdst, ssrc0, ssrc1`.
    const fn sop2(op: u32, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        0b10 << 30 | op << 23 | (sdst as u32) << 16 | (ssrc1 as u32) << 8 | ssrc0 as u32
    }

    /// An inline integer constant 0..=64 as an operand.
    const fn int_k(n: u8) -> u16 {
        128 + n as u16
    }

    /// The first of 64 threads a group of a console compute program whose operands are made of
    /// its index `i` (group id x times 64 plus the thread's) and the root constants `k`:
    /// `v6 = i & 0xFFFF`, `v8 = (k0 + (i >> 16) * k1) & 0xFFFF`, `v9 = (k2 + (i >> 16) * k3) &
    /// 0xFFFF`; then `body`, then `v0` is stored at dword `i` of the buffer.
    fn build_batch_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(12, 5), s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.push(sop2(0x1E, 13, 12, 134)); // s_lshl_b32 s13, s12, 6
        words.push(vop2(0x25, 5, sgpr(13), 0)); // v_add_nc_u32 v5, s13, v0
        words.extend([vop2(0x1B, 6, 255, 5), 0xFFFF]); // v_and_b32 v6, 0xFFFF, v5
        words.push(vop2(0x16, 7, int_k(16), 5)); // v_lshrrev_b32 v7, 16, v5
        words.extend(vop3(0x143, 8, [vgpr(7), vgpr(2), vgpr(1)], 0, 0, 0, false)); // v_mad_u32_u24 v8, v7, v2, v1
        words.extend([vop2(0x1B, 8, 255, 8), 0xFFFF]);
        words.extend(vop3(0x143, 9, [vgpr(7), vgpr(4), vgpr(3)], 0, 0, 0, false)); // v9 = v3 + v7 * v4
        words.extend([vop2(0x1B, 9, 255, 9), 0xFFFF]);
        words.push(vop2(0x1A, 10, int_k(2), 5)); // v_lshlrev_b32 v10, 2, v5
        words.extend_from_slice(body);
        let mut store = mubuf(0x1C, 0, 10, 8, false, 0);
        store[0] |= 1 << 12; // offen
        words.extend(store);
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 7, threads: [64, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
        };
        let mut v = validator::Validator::load(validator::Validator::default_path().as_deref())
            .expect("the DXIL validator (dxil.dll)");
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
        shader
    }

    /// Runs `shader` ([`build_batch_cs`]) once per set of root constants, `groups` groups of
    /// 64 threads each time, on the hardware adapter (`warp` false) or WARP: the buffer's
    /// dwords after each run. `None` where there is no such SM 6.6 device.
    fn run_batch(warp: bool, shader: &HostShader, sets: &[[u32; 4]], groups: u32) -> Option<Vec<Vec<u32>>> {
        let host = match device(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 device (warp {warp}: {e}); skipped");
                return None;
            }
        };
        let (root, pso) = host.compute_pipeline(shader).expect("compute pipeline");
        let device = &host.device;
        let n = u64::from(groups) * 64;
        let bytes = 4 * n;
        let mut out = Vec::new();
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("queue");
            let target = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).expect("map");
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            strides.Unmap(0, None);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("heap");
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: n as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..16 {
                device.CreateUnorderedAccessView(&target, None, Some(&uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step });
            }
            for set in sets {
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                let mut views: Vec<(u8, u8)> = shader
                    .root_cbvs
                    .iter()
                    .map(|&r| (r, 0))
                    .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                    .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                    .collect();
                views.sort_unstable();
                views.dedup();
                let mut scratch = Vec::new();
                for (k, &(slot, kind)) in views.iter().enumerate() {
                    let param = 1 + k as u32;
                    match kind {
                        0 => list.SetComputeRootConstantBufferView(param, zeros.GetGPUVirtualAddress()),
                        1 if slot == super::super::SLOT_STRIDES => {
                            list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                        }
                        1 => list.SetComputeRootShaderResourceView(param, zeros.GetGPUVirtualAddress()),
                        _ => {
                            let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                            list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                            scratch.push(b);
                        }
                    }
                }
                let dwords = shader.user_data_dwords().max(1) as usize;
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => set[u.dword as usize],
                        (RootType::Table, 1) => 0,
                        (RootType::Other(super::super::shader::USER_GROUP_BASE), _) => 0,
                        other => panic!("unexpected user data {other:?}"),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(groups, 1, 1);
                list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&back, 0, &target, 0, bytes);
                list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                queue.Signal(&fence, 1).expect("signal");
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        panic!("device removed: {e}");
                    }
                    assert!(start.elapsed().as_secs() < 600, "the dispatch did not complete");
                    std::thread::yield_now();
                }
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).expect("map");
                out.push(std::slice::from_raw_parts(p.cast::<u32>(), n as usize).to_vec());
                back.Unmap(0, None);
            }
        }
        Some(out)
    }

    /// The batch harness itself: each thread stores its operands.
    #[test]
    fn batch_operands_reach_every_thread() {
        // v0 = v6 | v8 << 16 (v_lshl_or_b32 v0, v8, 16, v6)
        let shader = build_batch_cs(&vop3(0x36F, 0, [vgpr(8), int_k(16), vgpr(6)], 0, 0, 0, false));
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let sets = [[5, 3, 0, 0], [0xFFF0, 0x101, 0, 0]];
        let groups = 2048; // i < 2^17: two values of `j`
        for warp in [false, true] {
            let Some(out) = run_batch(warp, &shader, &sets, groups) else { continue };
            for (set, words) in sets.iter().zip(&out) {
                for (i, &w) in words.iter().enumerate() {
                    let i = i as u32;
                    let want = (i & 0xFFFF) | ((set[0] + (i >> 16) * set[1]) & 0xFFFF) << 16;
                    assert_eq!(w, want, "warp {warp}: thread {i}");
                }
            }
        }
    }

    // ---- 16-bit float arithmetic, against exact references ----

    /// The value of a half (exact).
    fn h2f(h: u32) -> f64 {
        let (s, e, m) = (h >> 15 & 1, h >> 10 & 31, f64::from(h & 0x3FF));
        let v = match e {
            0 => m * 2f64.powi(-24),
            31 if m == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            _ => (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
        };
        if s == 1 { -v } else { v }
    }

    /// `v` (exactly an f64) as a half to nearest even (a NaN: 0x7E00).
    fn f2h(v: f64) -> u32 {
        if v.is_nan() {
            return 0x7E00;
        }
        let s = if v.is_sign_negative() { 0x8000 } else { 0 };
        let a = v.abs();
        if a >= 65520.0 {
            return s | 0x7C00;
        }
        if a < 2f64.powi(-14) {
            return s | (a * 2f64.powi(24)).round_ties_even() as u32;
        }
        let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023;
        let q = ((a / 2f64.powi(e) - 1.0) * 1024.0).round_ties_even() as u32;
        s | ((((e + 15) as u32) << 10) + q)
    }

    /// `a * b + c` of halves rounded once to nearest even, computed in integers.
    fn fma_ref(a: u32, b: u32, c: u32) -> u32 {
        let (fa, fb, fc) = (h2f(a), h2f(b), h2f(c));
        if !(fa.is_finite() && fb.is_finite() && fc.is_finite()) {
            return f2h(fa.mul_add(fb, fc));
        }
        // In units of 2^-24.
        let units = |h: u32| -> i128 {
            let (e, m) = (h >> 10 & 31, i128::from(h & 0x3FF));
            let mag = if e == 0 { m } else { (m | 0x400) << (e - 1) };
            if h & 0x8000 != 0 { -mag } else { mag }
        };
        // In units of 2^-48.
        let s = units(a) * units(b) + (units(c) << 24);
        if s == 0 {
            return 0;
        }
        let sign = if s < 0 { 0x8000 } else { 0 };
        let m = s.unsigned_abs();
        let len = 128 - m.leading_zeros();
        let mut shift = len.saturating_sub(11).max(24);
        let round = |m: u128, shift: u32| {
            let q = m >> shift;
            let rem = m & ((1u128 << shift) - 1);
            let half = 1u128 << (shift - 1);
            if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
        };
        let mut q = round(m, shift);
        if q >= 2048 {
            q >>= 1;
            shift += 1;
        }
        let q = q as u32;
        if q < 1024 {
            return sign | q;
        }
        let e = shift - 23;
        if e >= 31 {
            return sign | 0x7C00;
        }
        sign | ((e << 10) + (q - 1024))
    }

    /// Whether `got` is `want` up to what fast floats allow: the sign of a zero, a NaN's bits.
    fn same_half(got: u32, want: u32) -> bool {
        let (got, want) = (got & 0xFFFF, want & 0xFFFF);
        let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
        got == want || (got & 0x7FFF == 0 && want & 0x7FFF == 0) || (nan(got) && nan(want))
    }

    /// Root constants for [`build_batch_cs`] runs and their groups: `spread` runs of 65,536
    /// groups, where the first operand takes every half and the second and third 64 values a
    /// run, spread by odd strides; then runs of 1,024 groups with special second and third
    /// operands (zeros, denormals, the normal extremes, infinities, NaNs) against every half.
    fn half_sets(spread: u32) -> Vec<([u32; 4], u32)> {
        let mut sets: Vec<([u32; 4], u32)> =
            (0..spread).map(|k| ([k * 1021 + 7, 0x9E37, k * 4093 + 3, 0x5BD1], 65536)).collect();
        let specials = [0, 0x8000, 1, 0x8001, 0x3FF, 0x400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7D00, 0x3555, 0x0200];
        for (n, &b) in specials.iter().enumerate() {
            sets.push(([b, 0, specials[(n * 7 + 3) % specials.len()], 0], 1024));
        }
        sets
    }

    /// What [`half_differences`] found.
    #[derive(Debug, Default)]
    struct HalfDifferences {
        /// Results of the fast form on the hardware adapter that are not the reference's.
        fast: usize,
        /// Results of the exact form on the hardware adapter that are not the reference's.
        exact: usize,
        /// Results of the fast form on WARP that are not the reference's: all of them, those
        /// that are not the largest finite half for an infinity, and of these, those that are
        /// not a last place off.
        warp: [usize; 3],
        some: Vec<String>,
    }

    /// Runs `body` ([`build_batch_cs`]; fast and console-exact forms on the hardware adapter,
    /// the fast form on WARP) over [`half_sets`] and compares each result's half (`high`: the
    /// high half of `v0`) with `reference(a, b, c)` for the operands `v6`, `v8` and `v9` held.
    fn half_differences(body: &[u32], high: bool, spread: u32, reference: impl Fn(u32, u32, u32) -> u32) -> HalfDifferences {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let fast = with_fast(true, || build_batch_cs(body));
        let exact = with_fast(false, || build_batch_cs(body));
        assert_ne!(fast.dxil, exact.dxil, "the fast form is the exact one");
        let mut d = HalfDifferences::default();
        for (k, (shader, warp)) in [(&fast, false), (&exact, false), (&fast, true)].into_iter().enumerate() {
            let all = half_sets(spread);
            for groups in [65536, 1024] {
                let sets: Vec<[u32; 4]> = all.iter().filter(|s| s.1 == groups).map(|s| s.0).collect();
                let Some(out) = run_batch(warp, shader, &sets, groups) else { continue };
                for (set, words) in sets.iter().zip(&out) {
                    for (i, &w) in words.iter().enumerate() {
                        let i = i as u32;
                        let (a, j) = (i & 0xFFFF, i >> 16);
                        let b = (set[0] + j * set[1]) & 0xFFFF;
                        let c = (set[2] + j * set[3]) & 0xFFFF;
                        let got = if high { w >> 16 } else { w & 0xFFFF };
                        let want = reference(a, b, c);
                        if same_half(got, want) {
                            continue;
                        }
                        let saturated = want & 0x7FFF == 0x7C00 && got == want - 1;
                        let last_place = got.abs_diff(want) == 1 && got & 0x7C00 != 0x7C00;
                        match k {
                            0 => d.fast += 1,
                            1 => d.exact += 1,
                            _ => {
                                d.warp[0] += 1;
                                d.warp[1] += usize::from(!saturated);
                                d.warp[2] += usize::from(!saturated && !last_place);
                            }
                        }
                        if d.some.len() < 8 && k != 1 {
                            let form = if warp { "fast, warp" } else { "fast, hardware" };
                            d.some.push(format!("{form}: ({a:#06x}, {b:#06x}, {c:#06x}) gave {got:#06x}, want {want:#06x}"));
                        }
                    }
                }
            }
        }
        d
    }

    /// Two-operand references: the exact sum, difference, product, maximum and minimum of
    /// halves (a NaN operand: the other one), rounded to nearest even.
    fn half_add(a: u32, b: u32, _: u32) -> u32 {
        f2h(h2f(a) + h2f(b))
    }
    fn half_sub(a: u32, b: u32, _: u32) -> u32 {
        f2h(h2f(a) - h2f(b))
    }
    fn half_mul(a: u32, b: u32, _: u32) -> u32 {
        f2h(h2f(a) * h2f(b))
    }
    fn half_max(a: u32, b: u32, _: u32) -> u32 {
        let (x, y) = (h2f(a), h2f(b));
        if x.is_nan() || (!y.is_nan() && y > x) { b } else { a }
    }
    fn half_min(a: u32, b: u32, _: u32) -> u32 {
        let (x, y) = (h2f(a), h2f(b));
        if x.is_nan() || (!y.is_nan() && y < x) { b } else { a }
    }

    /// Checks `cases` with [`half_differences`]: the fast form gives the reference's bits but
    /// the sign of a zero and a NaN's bits on the hardware adapter (an AMD card: the forms are
    /// AMD's); on WARP, whose halves overflow to the largest finite one and whose fused
    /// multiply-add rounds twice, those differences only. The exact form must match the
    /// reference too, but for fused multiply-adds (`fused`), which it computes in f32.
    fn check_halves(cases: Vec<(&str, Vec<u32>, bool, bool, Box<dyn Fn(u32, u32, u32) -> u32>)>) {
        let mut bad = Vec::new();
        for (name, body, high, fused, reference) in cases {
            let d = half_differences(&body, high, 1, reference);
            println!("{name}: {d:?}");
            if d.fast != 0 || (!fused && d.exact != 0) || d.warp[if fused { 2 } else { 1 }] != 0 {
                bad.push(format!("{name}: {d:?}"));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// v11 = a | c << 16, v12 = b | a << 16, v13 = c | b << 16 (operands of `v6`, `v8`, `v9`),
    /// then packed `op` into v0: the low result of (a, b, c), the high of (c, a, b).
    fn packed_body(op: u32, neg: u8, neg_hi: u8, clamp: bool) -> Vec<u32> {
        let mut w = vop3(0x36F, 11, [vgpr(9), int_k(16), vgpr(6)], 0, 0, 0, false).to_vec();
        w.extend(vop3(0x36F, 12, [vgpr(6), int_k(16), vgpr(8)], 0, 0, 0, false));
        w.extend(vop3(0x36F, 13, [vgpr(8), int_k(16), vgpr(9)], 0, 0, 0, false));
        w.extend(vop3p(op, 0, [vgpr(11), vgpr(12), vgpr(13)], 0, 0b111, neg, neg_hi, clamp));
        w
    }

    /// Fast 16-bit float arithmetic (native halves on AMD) gives the console's bits: sums,
    /// differences, products, fused multiply-adds, maxima and minima, with source modifiers,
    /// clamping and either half, against references rounded exactly (and the console-exact
    /// form, which rounds fused multiply-adds twice).
    #[test]
    fn fast_f16_arithmetic_is_the_consoles() {
        type Case<'a> = (&'a str, Vec<u32>, bool, bool, Box<dyn Fn(u32, u32, u32) -> u32>);
        let clamp = |h: u32| {
            let v = h2f(h);
            f2h(if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) })
        };
        let cases: Vec<Case> = vec![
            ("v_add_f16", vec![vop2(0x32, 0, vgpr(6), 8)], false, false, Box::new(half_add)),
            ("v_sub_f16", vec![vop2(0x33, 0, vgpr(6), 8)], false, false, Box::new(half_sub)),
            ("v_subrev_f16", vec![vop2(0x34, 0, vgpr(6), 8)], false, false, Box::new(|a, b, c| half_sub(b, a, c))),
            ("v_mul_f16", vec![vop2(0x35, 0, vgpr(6), 8)], false, false, Box::new(half_mul)),
            ("v_fma_f16", vop3(0x34B, 0, [vgpr(6), vgpr(8), vgpr(9)], 0, 0, 0, false).to_vec(), false, true, Box::new(fma_ref)),
            ("v_fmac_f16", vec![vop1(0x001, 0, vgpr(9)), vop2(0x36, 0, vgpr(6), 8)], false, true, Box::new(fma_ref)),
            ("v_max_f16", vec![vop2(0x39, 0, vgpr(6), 8)], false, false, Box::new(half_max)),
            ("v_min_f16", vec![vop2(0x3A, 0, vgpr(6), 8)], false, false, Box::new(half_min)),
            (
                "v_max3_f16",
                vop3(0x354, 0, [vgpr(6), vgpr(8), vgpr(9)], 0, 0, 0, false).to_vec(),
                false,
                false,
                Box::new(|a, b, c| half_max(half_max(a, b, 0), c, 0)),
            ),
            (
                "v_min3_f16",
                vop3(0x351, 0, [vgpr(6), vgpr(8), vgpr(9)], 0, 0, 0, false).to_vec(),
                false,
                false,
                Box::new(|a, b, c| half_min(half_min(a, b, 0), c, 0)),
            ),
            (
                "v_add_f16 |a| - b, clamped",
                vop3(0x132, 0, [vgpr(6), vgpr(8), 0], 1, 2, 0, true).to_vec(),
                false,
                false,
                Box::new(move |a, b, c| clamp(half_sub(a & 0x7FFF, b, c))),
            ),
            (
                "v_fma_f16 -a * |b| + c",
                vop3(0x34B, 0, [vgpr(6), vgpr(8), vgpr(9)], 2, 1, 0, false).to_vec(),
                false,
                true,
                Box::new(|a, b, c| fma_ref(a ^ 0x8000, b & 0x7FFF, c)),
            ),
            (
                // v14 = a << 16 | c; v_mul_f16 v0.hi = v14.hi * b (op_sel source 0 and destination);
                // v0's low half is c from v9 first.
                "v_mul_f16 high halves",
                {
                    let mut w = vec![vop1(0x001, 0, vgpr(9))];
                    w.extend(vop3(0x36F, 14, [vgpr(6), int_k(16), vgpr(9)], 0, 0, 0, false));
                    w.extend(vop3(0x135, 0, [vgpr(14), vgpr(8), 0], 0, 0, 0b1001, false));
                    w
                },
                true,
                false,
                Box::new(half_mul),
            ),
            ("v_pk_add_f16 low", packed_body(0x0F, 0, 0, false), false, false, Box::new(half_add)),
            ("v_pk_add_f16 high", packed_body(0x0F, 0, 0, false), true, false, Box::new(|a, b, c| half_add(c, a, b))),
            ("v_pk_mul_f16 low, -b", packed_body(0x10, 2, 0, false), false, false, Box::new(|a, b, c| half_mul(a, b ^ 0x8000, c))),
            ("v_pk_mul_f16 high, -c", packed_body(0x10, 0, 1, false), true, false, Box::new(|a, b, c| half_mul(c ^ 0x8000, a, b))),
            ("v_pk_fma_f16 low", packed_body(0x0E, 0, 0, false), false, true, Box::new(fma_ref)),
            ("v_pk_fma_f16 high, clamped", packed_body(0x0E, 0, 0, true), true, true, Box::new(move |a, b, c| clamp(fma_ref(c, a, b)))),
            ("v_pk_max_f16 low", packed_body(0x12, 0, 0, false), false, false, Box::new(half_max)),
            ("v_pk_min_f16 high", packed_body(0x11, 0, 0, false), true, false, Box::new(|a, b, c| half_min(c, a, b))),
        ];
        check_halves(cases);
    }

    /// Where 16-bit float results round toward zero (MODE written by `s_round_mode`), the fast
    /// forms are the exact ones.
    #[test]
    fn fast_f16_arithmetic_keeps_its_form_rounding_toward_zero() {
        let round_toward_zero = 0x17F << 23 | 0x24 << 16 | 0xC; // s_round_mode 0xc
        for body in [
            vec![round_toward_zero, vop2(0x32, 0, vgpr(1), 2)],
            [vec![round_toward_zero], packed_body(0x0E, 0, 0, false)].concat(),
        ] {
            let fast = with_fast(true, || build_batch_cs(&body));
            let exact = with_fast(false, || build_batch_cs(&body));
            assert_eq!(fast.dxil, exact.dxil);
        }
    }
}
