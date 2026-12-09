//! `nrt`: run one compiled step NEFF per bucket on NeuronCores through libnrt.
//!
//! FFI declarations follow `nrt/nrt.h` and `nrt/nrt_experimental.h` (Neuron
//! SDK 2.34, libnrt 2.36). Tensors bind to NEFF inputs/outputs by name.
//! NKI names fresh (non-aliased) outputs `output_<i>` by return position; the
//! manifest's `neff_name` maps each program output to that name.
//!
//! * Binding comes from the NEFF itself (`nrt_get_model_tensor_info`), not from
//!   the manifest: every NEFF tensor named like a resident tensor binds to it,
//!   every other one gets its own device buffer. A NEFF input that is neither a
//!   resident tensor nor a program input is a load error.
//! * In-place state (the KV cache): an NKI kernel that returns one of its
//!   arguments aliases it, and the NEFF then has an input
//!   `<name>.must_alias_input` and an output `<name>`. Both bind to the one
//!   resident tensor, so the step updates it on the device with no host copy.
//! * Weights and state are allocated once per rank and stay resident, shared by
//!   every bucket's NEFF.
//! * TP: rank r runs on NeuronCore `start_core + r`, loaded with
//!   `nrt_load_collectives` (device id r of tp) when tp > 1. libnrt then needs
//!   `NEURON_RT_ROOT_COMM_ID` (single node: `127.0.0.1:62182`, loopback only). Every rank executes
//!   each step concurrently; rank 0's `next_tokens` is the result.
//!
//! v0 runtime choices that are optimization directions, not settled design:
//! one scoped thread per rank per step (persistent per-rank threads next),
//! synchronous `nrt_execute` (nrt_async.h next), and host-written inputs every
//! step (device-side token feedback next).

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use super::{Executor, Phase, StepInputs};
use crate::config::{Layout, ModelInfo};

/// NKI's suffix for the input half of an aliased (in-place) tensor.
pub const MUST_ALIAS_SUFFIX: &str = ".must_alias_input";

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
const NRT_TENSOR_USAGE_INPUT: c_int = 0;
const NRT_TENSOR_NAME_MAX: usize = 256;

#[repr(C)]
struct NrtTensorInfo {
    name: [c_char; NRT_TENSOR_NAME_MAX],
    usage: c_int,
    size: usize,
    dtype: c_int,
    shape: *mut u32,
    ndim: u32,
}

#[repr(C)]
struct NrtTensorInfoArray {
    tensor_count: u64,
    tensor_array: [NrtTensorInfo; 0],
}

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
    fn nrt_get_model_tensor_info(model: *mut NrtModel, info: *mut *mut NrtTensorInfoArray) -> NrtStatus;
    fn nrt_free_model_tensor_info(info: *mut NrtTensorInfoArray) -> NrtStatus;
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

/// Initialize the runtime (once per process). Pair with [`close`].
pub fn init() -> Result<()> {
    let (fw, fal) = (CString::new("usmith")?, CString::new("")?);
    ck(
        unsafe { nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, fw.as_ptr(), fal.as_ptr()) },
        "nrt_init",
    )
}

pub fn close() {
    unsafe { nrt_close() }
}

/// A device tensor owned by this process.
pub struct DevTensor(*mut NrtTensor);

impl DevTensor {
    pub fn alloc(vnc: i32, size: usize, name: &str) -> Result<Self> {
        let c = CString::new(name)?;
        let mut t = std::ptr::null_mut();
        ck(
            unsafe { nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_DEVICE, vnc, size, c.as_ptr(), &mut t) },
            &format!("nrt_tensor_allocate({name})"),
        )?;
        Ok(DevTensor(t))
    }
    pub fn write(&self, bytes: &[u8], offset: usize) -> Result<()> {
        ck(
            unsafe { nrt_tensor_write(self.0, bytes.as_ptr().cast(), offset, bytes.len()) },
            "nrt_tensor_write",
        )
    }
    pub fn read(&self, buf: &mut [u8], offset: usize) -> Result<()> {
        ck(
            unsafe { nrt_tensor_read(self.0, buf.as_mut_ptr().cast(), offset, buf.len()) },
            "nrt_tensor_read",
        )
    }
    /// Zero `size` bytes in chunks of at most 64 MiB.
    pub fn zero(&self, size: usize) -> Result<()> {
        let zeros = vec![0u8; size.min(64 << 20)];
        let mut off = 0;
        while off < size {
            let n = zeros.len().min(size - off);
            self.write(&zeros[..n], off)?;
            off += n;
        }
        Ok(())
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

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub is_input: bool,
    pub size: usize,
    pub shape: Vec<u32>,
}

/// One NEFF loaded on one NeuronCore, with every tensor bound.
pub struct LoadedNeff {
    model: *mut NrtModel,
    pub tensors: Vec<TensorInfo>,
    /// Device buffers this NEFF owns (inputs it is fed, outputs it writes),
    /// keyed by NEFF tensor name. Resident tensors are not in here.
    pub owned: HashMap<String, DevTensor>,
    in_set: TensorSet,
    out_set: TensorSet,
}

impl LoadedNeff {
    /// Load `neff` on `vnc` (rank `rank` of `tp`) and bind its tensors: names that
    /// match a resident tensor (directly or as `<resident>.must_alias_input`)
    /// bind to it, everything else gets an owned device buffer.
    pub fn load(neff: &[u8], vnc: i32, rank: usize, tp: usize, resident: &HashMap<String, DevTensor>) -> Result<Self> {
        let mut model = std::ptr::null_mut();
        if tp > 1 {
            ck(
                unsafe {
                    nrt_load_collectives(
                        neff.as_ptr().cast(),
                        neff.len(),
                        vnc,
                        1,
                        rank as u32,
                        tp as u32,
                        &mut model,
                    )
                },
                &format!("nrt_load_collectives(rank {rank} of {tp})"),
            )?;
        } else {
            ck(
                unsafe { nrt_load(neff.as_ptr().cast(), neff.len(), vnc, 1, &mut model) },
                "nrt_load",
            )?;
        }
        let tensors = tensor_info(model)?;
        let (in_set, out_set) = (TensorSet::new()?, TensorSet::new()?);
        let mut owned = HashMap::new();
        for t in &tensors {
            let set = if t.is_input { &in_set } else { &out_set };
            let base = t.name.strip_suffix(MUST_ALIAS_SUFFIX).unwrap_or(&t.name);
            if let Some(r) = resident.get(base) {
                set.add(&t.name, r)?;
            } else {
                let d = DevTensor::alloc(vnc, t.size, &t.name)?;
                set.add(&t.name, &d)?;
                owned.insert(t.name.clone(), d);
            }
        }
        Ok(LoadedNeff {
            model,
            tensors,
            owned,
            in_set,
            out_set,
        })
    }

    pub fn execute(&self) -> Result<()> {
        ck(
            unsafe { nrt_execute(self.model, self.in_set.0, self.out_set.0) },
            "nrt_execute",
        )
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

impl Drop for LoadedNeff {
    fn drop(&mut self) {
        unsafe {
            nrt_unload(self.model);
        }
    }
}

fn tensor_info(model: *mut NrtModel) -> Result<Vec<TensorInfo>> {
    let mut arr = std::ptr::null_mut();
    ck(
        unsafe { nrt_get_model_tensor_info(model, &mut arr) },
        "nrt_get_model_tensor_info",
    )?;
    let mut out = Vec::new();
    unsafe {
        let n = (*arr).tensor_count as usize;
        let first = (*arr).tensor_array.as_ptr();
        for i in 0..n {
            let t = &*first.add(i);
            let shape = if t.shape.is_null() {
                vec![]
            } else {
                std::slice::from_raw_parts(t.shape, t.ndim as usize).to_vec()
            };
            out.push(TensorInfo {
                name: CStr::from_ptr(t.name.as_ptr()).to_string_lossy().into_owned(),
                is_input: t.usage == NRT_TENSOR_USAGE_INPUT,
                size: t.size,
                shape,
            });
        }
        nrt_free_model_tensor_info(arr);
    }
    Ok(out)
}

#[derive(Deserialize)]
struct TensorSpec {
    name: String,
}

#[derive(Deserialize)]
struct OutputSpec {
    name: String,
    neff_name: String,
}

#[derive(Deserialize)]
struct ProgramSpec {
    neff: String,
    inputs: Vec<TensorSpec>,
    outputs: Vec<OutputSpec>,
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

struct SendPtr(*const LoadedNeff);
unsafe impl Send for SendPtr {}

pub struct NrtExecutor {
    // field order = drop order: NEFFs (and their sets) before resident tensors
    /// Per bucket: one loaded NEFF per rank, and the NEFF name of `next_tokens`.
    programs: HashMap<(Phase, usize), (Vec<LoadedNeff>, String)>,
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
        if m.tp > 1 && std::env::var_os("NEURON_RT_ROOT_COMM_ID").is_none() {
            // libnrt refuses collective NEFFs without a bootstrap address; single node uses loopback.
            bail!(
                "tp={} needs NEURON_RT_ROOT_COMM_ID (single node: 127.0.0.1:62182)",
                m.tp
            );
        }
        init()?;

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
                    t.zero(spec.bytes)?;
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
            let next = spec
                .outputs
                .iter()
                .find(|o| o.name == "next_tokens")
                .with_context(|| format!("{key}: manifest has no next_tokens output"))?
                .neff_name
                .clone();
            let mut ranks = Vec::with_capacity(m.tp);
            for (r, res) in resident.iter().enumerate() {
                let ln = LoadedNeff::load(&neff, start_core + r as i32, r, m.tp, res).with_context(|| key.clone())?;
                for t in ln
                    .tensors
                    .iter()
                    .filter(|t| t.is_input && ln.owned.contains_key(&t.name))
                {
                    if !spec.inputs.iter().any(|i| i.name == t.name) {
                        bail!(
                            "{key}: NEFF input {} is neither a program input nor a resident tensor",
                            t.name
                        );
                    }
                }
                if !ln.owned.contains_key(&next) {
                    bail!("{key}: NEFF has no output {next} (next_tokens)");
                }
                ranks.push(ln);
            }
            programs.insert(k, (ranks, next));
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
        let (ranks, next) = self
            .programs
            .get(&(phase, bucket))
            .with_context(|| format!("no program {}:{bucket}", phase.as_str()))?;
        for ln in ranks {
            for (name, data) in inputs.named(phase) {
                let t = ln
                    .owned
                    .get(name)
                    .with_context(|| format!("NEFF has no input {name}"))?;
                let bytes =
                    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) };
                t.write(bytes, 0)?;
            }
        }
        let ptrs: Vec<SendPtr> = ranks.iter().map(|r| SendPtr(r as *const LoadedNeff)).collect();
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = ptrs
                .into_iter()
                .map(|p| {
                    s.spawn(move || {
                        let p = p;
                        unsafe { &*p.0 }.execute()
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or_else(|_| bail!("rank thread panicked")))
                .collect()
        });
        for (r, res) in results.into_iter().enumerate() {
            res.with_context(|| format!("{}:{bucket}, rank {r}", phase.as_str()))?;
        }
        let out = &ranks[0].owned[next];
        let mut v = vec![0i32; bucket];
        let buf = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), bucket * 4) };
        out.read(buf, 0)?;
        Ok(v)
    }
}

impl Drop for NrtExecutor {
    fn drop(&mut self) {
        self.programs.clear();
        self._resident.clear();
        close();
    }
}
