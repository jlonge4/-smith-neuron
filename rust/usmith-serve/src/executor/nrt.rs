//! `nrt`: run one compiled step NEFF per bucket on NeuronCores through libnrt.
//!
//! FFI declarations follow `libnrt/include/nrt/nrt.h` (Neuron SDK). Tensors
//! bind to NEFF inputs/outputs by name (`nrt_add_tensor_to_tensor_set`).
//!
//! * Weights and KV state are allocated once per rank and stay resident; they
//!   are added to every bucket's input set under their program names.
//! * In-place KV update: a manifest's `state_outputs` maps a NEFF output name to
//!   the state tensor bound under it, so the NEFF writes into the resident
//!   buffer. UNVERIFIED ON HARDWARE: Phase 0 must confirm the output names the
//!   compiled step kernel exposes for its in-place writes.
//! * TP: rank r runs on NeuronCore `start_core + r`, loaded with
//!   `nrt_load_collectives` (device id r of tp) when tp > 1. Every rank executes
//!   each step concurrently; rank 0's `next_tokens` is the result.
//!
//! v0 runtime choices that are optimization directions, not settled design:
//! one scoped thread per rank per step (persistent per-rank threads next),
//! synchronous `nrt_execute` (nrt_async.h next), and host-written inputs every
//! step (device-side token feedback next).

use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use super::{Executor, Phase, StepInputs};
use crate::config::{Layout, ModelInfo};

#[repr(C)]
pub struct NrtModel {
    _p: [u8; 0],
}
#[repr(C)]
pub struct NrtTensor {
    _p: [u8; 0],
}
type NrtTensorSet = c_void;
type NrtStatus = c_int;

const NRT_SUCCESS: NrtStatus = 0;
const NRT_FRAMEWORK_TYPE_NO_FW: c_int = 1;
const NRT_TENSOR_PLACEMENT_DEVICE: c_int = 0;

unsafe extern "C" {
    fn nrt_init(framework: c_int, fw_version: *const c_char, fal_version: *const c_char) -> NrtStatus;
    fn nrt_close();
    fn nrt_load(neff: *const c_void, size: usize, vnc: i32, vnc_count: i32, model: *mut *mut NrtModel) -> NrtStatus;
    fn nrt_load_collectives(
        neff: *const c_void,
        size: usize,
        vnc: i32,
        vnc_count: i32,
        ctx_device_id: u32,
        ctx_device_count: u32,
        model: *mut *mut NrtModel,
    ) -> NrtStatus;
    fn nrt_unload(model: *mut NrtModel) -> NrtStatus;
    fn nrt_allocate_tensor_set(result: *mut *mut NrtTensorSet) -> NrtStatus;
    fn nrt_destroy_tensor_set(set: *mut *mut NrtTensorSet);
    fn nrt_add_tensor_to_tensor_set(set: *mut NrtTensorSet, name: *const c_char, tensor: *mut NrtTensor) -> NrtStatus;
    fn nrt_execute(model: *mut NrtModel, inputs: *const NrtTensorSet, outputs: *mut NrtTensorSet) -> NrtStatus;
    fn nrt_tensor_allocate(
        placement: c_int,
        vnc: c_int,
        size: usize,
        name: *const c_char,
        t: *mut *mut NrtTensor,
    ) -> NrtStatus;
    fn nrt_tensor_free(t: *mut *mut NrtTensor);
    fn nrt_tensor_read(t: *const NrtTensor, buf: *mut c_void, offset: usize, size: usize) -> NrtStatus;
    fn nrt_tensor_write(t: *mut NrtTensor, buf: *const c_void, offset: usize, size: usize) -> NrtStatus;
}

fn ck(st: NrtStatus, what: &str) -> Result<()> {
    if st != NRT_SUCCESS {
        bail!("{what} failed: NRT_STATUS {st}");
    }
    Ok(())
}

#[derive(Deserialize)]
struct TensorSpec {
    name: String,
    shape: Vec<usize>,
    dtype: String,
}

#[derive(Deserialize)]
struct ProgramSpec {
    neff: String,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    #[serde(default)]
    state_outputs: HashMap<String, String>,
}

#[derive(Deserialize)]
struct ResidentSpec {
    name: String,
    kind: String,
    bytes: usize,
    files: Vec<String>,
}

#[derive(Deserialize)]
struct Manifest {
    tp: usize,
    layout: Layout,
    decode_buckets: Vec<usize>,
    prefill_buckets: Vec<usize>,
    vocab: Option<usize>,
    eos_id: Option<i32>,
    tokenizer: Option<String>,
    programs: HashMap<String, ProgramSpec>,
    resident: Vec<ResidentSpec>,
}

fn elem_bytes(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "bf16" | "fp16" => 2,
        "fp32" | "int32" => 4,
        "fp8" | "int8" => 1,
        d => bail!("unknown dtype {d}"),
    })
}

/// A device tensor owned by this executor.
struct DevTensor(*mut NrtTensor);

impl DevTensor {
    fn alloc(vnc: i32, size: usize, name: &str) -> Result<Self> {
        let c = CString::new(name)?;
        let mut t = std::ptr::null_mut();
        ck(
            unsafe { nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_DEVICE, vnc, size, c.as_ptr(), &mut t) },
            &format!("nrt_tensor_allocate({name})"),
        )?;
        Ok(DevTensor(t))
    }
    fn write(&self, bytes: &[u8], offset: usize) -> Result<()> {
        ck(
            unsafe { nrt_tensor_write(self.0, bytes.as_ptr().cast(), offset, bytes.len()) },
            "nrt_tensor_write",
        )
    }
}

impl Drop for DevTensor {
    fn drop(&mut self) {
        unsafe { nrt_tensor_free(&mut self.0) }
    }
}

struct TensorSet(*mut NrtTensorSet);

impl TensorSet {
    fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        ck(unsafe { nrt_allocate_tensor_set(&mut s) }, "nrt_allocate_tensor_set")?;
        Ok(TensorSet(s))
    }
    fn add(&self, name: &str, t: &DevTensor) -> Result<()> {
        let c = CString::new(name)?;
        ck(
            unsafe { nrt_add_tensor_to_tensor_set(self.0, c.as_ptr(), t.0) },
            &format!("add {name} to tensor set"),
        )
    }
}

impl Drop for TensorSet {
    fn drop(&mut self) {
        unsafe { nrt_destroy_tensor_set(&mut self.0) }
    }
}

/// One loaded bucket program on one rank.
struct RankProgram {
    model: *mut NrtModel,
    inputs: HashMap<String, DevTensor>,
    outputs: HashMap<String, DevTensor>,
    in_set: TensorSet,
    out_set: TensorSet,
}

impl Drop for RankProgram {
    fn drop(&mut self) {
        unsafe {
            nrt_unload(self.model);
        }
    }
}

struct SendPtr(*mut RankProgram);
unsafe impl Send for SendPtr {}

pub struct NrtExecutor {
    // field order = drop order: programs (and their sets) before resident tensors
    programs: HashMap<(Phase, usize), Vec<RankProgram>>,
    _resident: Vec<HashMap<String, DevTensor>>,
}

// Raw libnrt handles are used from the engine thread and the scoped rank threads only.
unsafe impl Send for NrtExecutor {}

fn parse_key(k: &str) -> Result<(Phase, usize)> {
    let (p, b) = k.split_once(':').context("program key must be phase:bucket")?;
    let phase = match p {
        "decode" => Phase::Decode,
        "prefill" => Phase::Prefill,
        _ => bail!("unknown phase {p}"),
    };
    Ok((phase, b.parse()?))
}

impl NrtExecutor {
    pub fn load(manifest_path: &Path, start_core: i32) -> Result<(Self, ModelInfo, Option<String>)> {
        let root = manifest_path.parent().unwrap_or(Path::new("."));
        let m: Manifest = serde_json::from_str(&std::fs::read_to_string(manifest_path)?).context("parsing manifest")?;
        let (fw, fal) = (CString::new("usmith")?, CString::new("")?);
        ck(
            unsafe { nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, fw.as_ptr(), fal.as_ptr()) },
            "nrt_init",
        )?;

        let mut resident = Vec::with_capacity(m.tp);
        for r in 0..m.tp {
            let vnc = start_core + r as i32;
            let mut ts = HashMap::new();
            for spec in &m.resident {
                let t = DevTensor::alloc(vnc, spec.bytes, &spec.name)?;
                if spec.kind == "weight" {
                    let f = spec
                        .files
                        .get(r)
                        .with_context(|| format!("{}: no file for rank {r}", spec.name))?;
                    let bytes = std::fs::read(root.join(f)).with_context(|| format!("reading {f}"))?;
                    if bytes.len() != spec.bytes {
                        bail!("{f}: {} bytes, manifest says {}", bytes.len(), spec.bytes);
                    }
                    t.write(&bytes, 0)?;
                } else {
                    let zeros = vec![0u8; spec.bytes.min(64 << 20)];
                    let mut off = 0;
                    while off < spec.bytes {
                        let n = zeros.len().min(spec.bytes - off);
                        t.write(&zeros[..n], off)?;
                        off += n;
                    }
                }
                ts.insert(spec.name.clone(), t);
            }
            resident.push(ts);
        }

        let mut programs = HashMap::new();
        for (key, spec) in &m.programs {
            let k = parse_key(key)?;
            let neff_path = root.join(&spec.neff); // manifest paths are relative to the manifest
            let neff = std::fs::read(&neff_path).with_context(|| format!("reading NEFF {}", neff_path.display()))?;
            let mut ranks = Vec::with_capacity(m.tp);
            for (r, res) in resident.iter().enumerate() {
                let vnc = start_core + r as i32;
                let mut model = std::ptr::null_mut();
                if m.tp > 1 {
                    ck(
                        unsafe {
                            nrt_load_collectives(
                                neff.as_ptr().cast(),
                                neff.len(),
                                vnc,
                                1,
                                r as u32,
                                m.tp as u32,
                                &mut model,
                            )
                        },
                        &format!("nrt_load_collectives({key}, rank {r})"),
                    )?;
                } else {
                    ck(
                        unsafe { nrt_load(neff.as_ptr().cast(), neff.len(), vnc, 1, &mut model) },
                        &format!("nrt_load({key})"),
                    )?;
                }
                let (in_set, out_set) = (TensorSet::new()?, TensorSet::new()?);
                let mut inputs = HashMap::new();
                for t in &spec.inputs {
                    let size = t.shape.iter().product::<usize>() * elem_bytes(&t.dtype)?;
                    let d = DevTensor::alloc(vnc, size, &t.name)?;
                    in_set.add(&t.name, &d)?;
                    inputs.insert(t.name.clone(), d);
                }
                for (name, t) in res {
                    in_set.add(name, t)?;
                }
                let mut outputs = HashMap::new();
                for t in &spec.outputs {
                    let size = t.shape.iter().product::<usize>() * elem_bytes(&t.dtype)?;
                    let d = DevTensor::alloc(vnc, size, &t.name)?;
                    out_set.add(&t.name, &d)?;
                    outputs.insert(t.name.clone(), d);
                }
                for (out_name, state) in &spec.state_outputs {
                    let t = res
                        .get(state)
                        .with_context(|| format!("state_outputs: no resident {state}"))?;
                    out_set.add(out_name, t)?;
                }
                ranks.push(RankProgram {
                    model,
                    inputs,
                    outputs,
                    in_set,
                    out_set,
                });
            }
            programs.insert(k, ranks);
        }
        let info = ModelInfo {
            layout: m.layout,
            decode_buckets: m.decode_buckets,
            prefill_buckets: m.prefill_buckets,
            vocab: m.vocab,
            eos_id: m.eos_id,
        };
        Ok((
            NrtExecutor {
                programs,
                _resident: resident,
            },
            info,
            m.tokenizer,
        ))
    }
}

impl Executor for NrtExecutor {
    fn run(&mut self, phase: Phase, bucket: usize, inputs: &StepInputs) -> Result<Vec<i32>> {
        let ranks = self
            .programs
            .get_mut(&(phase, bucket))
            .with_context(|| format!("no program {}:{bucket}", phase.as_str()))?;
        for rp in ranks.iter() {
            for (name, data) in inputs.named(phase) {
                let t = rp
                    .inputs
                    .get(name)
                    .with_context(|| format!("NEFF has no input {name}"))?;
                let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
                t.write(bytes, 0)?;
            }
        }
        let ptrs: Vec<SendPtr> = ranks.iter_mut().map(|r| SendPtr(r as *mut RankProgram)).collect();
        let results: Vec<NrtStatus> = std::thread::scope(|s| {
            let hs: Vec<_> = ptrs
                .into_iter()
                .map(|p| {
                    s.spawn(move || {
                        let p = p;
                        let rp = unsafe { &*p.0 };
                        unsafe { nrt_execute(rp.model, rp.in_set.0, rp.out_set.0) }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or(-1)).collect()
        });
        for (r, st) in results.into_iter().enumerate() {
            ck(st, &format!("nrt_execute({}:{bucket}, rank {r})", phase.as_str()))?;
        }
        let out = ranks[0]
            .outputs
            .get("next_tokens")
            .context("NEFF has no next_tokens output")?;
        let mut v = vec![0i32; bucket];
        ck(
            unsafe { nrt_tensor_read(out.0, v.as_mut_ptr().cast(), 0, bucket * 4) },
            "nrt_tensor_read(next_tokens)",
        )?;
        Ok(v)
    }
}

impl Drop for NrtExecutor {
    fn drop(&mut self) {
        self.programs.clear();
        self._resident.clear();
        unsafe { nrt_close() }
    }
}
