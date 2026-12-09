//! Qwen3-8B decode on one NeuronCore. Each decoder layer is two NEFFs (attention, MLP;
//! scripts/probe/qwen3_layer.py), each loaded once per layer and bound to that layer's resident
//! weights and KV cache.
//!
//! Per prompt token: layer 0 gets the (host) embedding; every layer executes, its hidden output
//! feeds the next layer, and its new K/V tokens (the NEFF runs with update_cache=False) are
//! written into the layer's resident head-major cache [blocks, kv_heads, block, d] at the
//! token's slot. The final hidden state per token goes to `<dir>/h_final_<t>.bin`.
//!
//!   cargo run --release --features neuron --example qwen3_decode -- ATTN_NEFF MLP_NEFF DIR [core]

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use usmith_serve::executor::nrt::{DevTensor, LoadedNeff, close, init};

#[derive(Deserialize)]
struct Write {
    page: usize,
    off: usize,
}

#[derive(Deserialize)]
struct Meta {
    tokens: Vec<i64>,
    writes: Vec<Write>,
    layers: usize,
    hkv: usize,
    blk: usize,
    d: usize,
    h: usize,
}

const STEP_INPUTS: [&str; 6] = ["x", "pos_ids", "cos", "sin", "block_tables", "mask"];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: qwen3_decode ATTN_NEFF MLP_NEFF DIR [core]";
    let attn = std::fs::read(args.get(1).context(usage)?)?;
    let mlp = std::fs::read(args.get(2).context(usage)?)?;
    let dir = Path::new(args.get(3).context(usage)?);
    let core: i32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let meta: Meta = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
    init()?;
    let res = run(&attn, &mlp, dir, &meta, core);
    close();
    res
}

fn read_exact(p: &Path, size: usize) -> Result<Vec<u8>> {
    let b = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
    if b.len() != size {
        bail!("{}: {} bytes, NEFF expects {size}", p.display(), b.len());
    }
    Ok(b)
}

fn infos_of(neff: &[u8], core: i32, label: &str) -> Result<Vec<usmith_serve::executor::nrt::TensorInfo>> {
    let infos = LoadedNeff::load(neff, core, 0, 1, &HashMap::new())?.tensors.clone();
    for t in &infos {
        println!(
            "{label:4} {:6} {:14} {:>11} B  shape {:?}",
            if t.is_input { "input" } else { "output" },
            t.name,
            t.size,
            t.shape
        );
    }
    Ok(infos)
}

fn run(attn: &[u8], mlp: &[u8], dir: &Path, m: &Meta, core: i32) -> Result<()> {
    let ia = infos_of(attn, core, "attn")?;
    let im = infos_of(mlp, core, "mlp")?;
    let size = |infos: &[usmith_serve::executor::nrt::TensorInfo], n: &str| {
        infos
            .iter()
            .find(|t| t.name == n)
            .map(|t| t.size)
            .context(n.to_string())
    };
    let step_owned = |n: &str| STEP_INPUTS.contains(&n) || n == "a";

    let t0 = Instant::now();
    let mut residents: Vec<HashMap<String, DevTensor>> = Vec::with_capacity(m.layers);
    let mut wbytes = 0usize;
    for l in 0..m.layers {
        let mut r = HashMap::new();
        for t in ia
            .iter()
            .chain(im.iter())
            .filter(|t| t.is_input && !step_owned(&t.name))
        {
            if r.contains_key(&t.name) {
                continue;
            }
            let d = DevTensor::alloc(core, t.size, &format!("l{l}.{}", t.name))?;
            if t.name == "k_cache" || t.name == "v_cache" {
                d.zero(t.size)?;
            } else {
                d.write(&read_exact(&dir.join(format!("l{l}/{}.bin", t.name)), t.size)?, 0)?;
                wbytes += t.size;
            }
            r.insert(t.name.clone(), d);
        }
        residents.push(r);
    }
    let mut layers = Vec::with_capacity(m.layers);
    for r in &residents {
        layers.push((
            LoadedNeff::load(attn, core, 0, 1, r)?,
            LoadedNeff::load(mlp, core, 0, 1, r)?,
        ));
    }
    println!(
        "loaded {} layers x 2 NEFFs, {:.2} GB resident weights, in {:.1} s",
        m.layers,
        wbytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let outs = |infos: &[usmith_serve::executor::nrt::TensorInfo]| -> Vec<String> {
        infos.iter().filter(|t| !t.is_input).map(|t| t.name.clone()).collect()
    };
    let (oa, om) = (outs(&ia), outs(&im));
    if oa.len() != 3 || om.len() != 1 {
        bail!("expected attn outputs (a, k_new, v_new) and mlp output (h), got {oa:?} {om:?}");
    }
    let (ab, kb, vb, hb) = (
        size(&ia, &oa[0])?,
        size(&ia, &oa[1])?,
        size(&ia, &oa[2])?,
        size(&im, &om[0])?,
    );
    let (hkv, d) = (m.hkv, m.d);
    if ab != m.h * 2 || hb != m.h * 2 || kb != hkv * d * 2 || vb != hkv * d * 2 {
        bail!("unexpected output sizes a {ab} h {hb} k {kb} v {vb}");
    }
    let x_size = size(&ia, "x")?;
    let (mut exec_us, mut step_us) = (Vec::new(), Vec::new());
    let (mut attn_us, mut mlp_us) = (0.0, 0.0);
    for (t, w) in m.writes.iter().enumerate() {
        let sdir = dir.join(format!("step{t}"));
        let step_in: Vec<(String, Vec<u8>)> = STEP_INPUTS[1..]
            .iter()
            .map(|n| {
                Ok((
                    n.to_string(),
                    read_exact(&sdir.join(format!("{n}.bin")), size(&ia, n)?)?,
                ))
            })
            .collect::<Result<_>>()?;
        let mut x = read_exact(&sdir.join("x.bin"), x_size)?;
        let ts = Instant::now();
        let mut ex = 0.0;
        for (l, (la, lm)) in layers.iter().enumerate() {
            la.owned["x"].write(&x, 0)?;
            for (n, b) in &step_in {
                la.owned[n].write(b, 0)?;
            }
            let te = Instant::now();
            la.execute()?;
            let e1 = te.elapsed().as_secs_f64() * 1e6;
            let (mut a, mut kn, mut vn) = (vec![0u8; ab], vec![0u8; kb], vec![0u8; vb]);
            la.owned[&oa[0]].read(&mut a, 0)?;
            la.owned[&oa[1]].read(&mut kn, 0)?;
            la.owned[&oa[2]].read(&mut vn, 0)?;
            // K_new [d, B=1, kv, S=1]; V_new [B=1, kv, S=1, d]; cache [blocks, kv, blk, d] (bf16)
            for g in 0..hkv {
                let off = ((w.page * hkv + g) * m.blk + w.off) * d * 2;
                let kcol: Vec<u8> = (0..d)
                    .flat_map(|i| [kn[(i * hkv + g) * 2], kn[(i * hkv + g) * 2 + 1]])
                    .collect();
                residents[l]["k_cache"].write(&kcol, off)?;
                residents[l]["v_cache"].write(&vn[g * d * 2..(g + 1) * d * 2], off)?;
            }
            lm.owned["a"].write(&a, 0)?;
            lm.owned["x"].write(&x, 0)?;
            let te = Instant::now();
            lm.execute()?;
            let e2 = te.elapsed().as_secs_f64() * 1e6;
            let mut h = vec![0u8; hb];
            lm.owned[&om[0]].read(&mut h, 0)?;
            x = h;
            ex += e1 + e2;
            attn_us += e1;
            mlp_us += e2;
        }
        let st = ts.elapsed().as_secs_f64() * 1e6;
        std::fs::write(dir.join(format!("h_final_{t}.bin")), &x)?;
        println!(
            "step {t} (token {}): device exec {:.0} us over {} layers, step wall {:.0} us",
            m.tokens[t], ex, m.layers, st
        );
        exec_us.push(ex);
        step_us.push(st);
    }
    let n = exec_us.len() as f64;
    let nl = n * m.layers as f64;
    println!(
        "mean over {} steps: device exec {:.0} us/step (attn {:.1} us/layer, mlp {:.1} us/layer), wall {:.0} us/step",
        exec_us.len(),
        exec_us.iter().sum::<f64>() / n,
        attn_us / nl,
        mlp_us / nl,
        step_us.iter().sum::<f64>() / n
    );
    drop(layers);
    Ok(())
}
