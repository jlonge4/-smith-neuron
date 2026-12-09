//! Run any NEFF once through the `nrt` executor's binding code with inputs from raw files.
//!
//! For every NEFF input `<name>` (or aliased `<name>.must_alias_input`) reads `<dir>/<name>.bin`.
//! Aliased inputs become resident device tensors bound to both the input and the output of
//! the same name, so the NEFF updates them in place (as the executor does for the KV cache).
//! Executes `k` times (the last run's outputs are kept; runs > 1 are for timing and repeat the
//! in-place state update), then writes every output to `<dir>/out_<name>.bin` and a
//! `<dir>/outputs.json` with names, sizes and shapes.
//!
//!   cargo run --release --features neuron --example nrt_run -- NEFF DIR [k] [core]

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{DevTensor, LoadedNeff, MUST_ALIAS_SUFFIX, close, init};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let neff_path = args.get(1).context("usage: nrt_run NEFF DIR [k] [core]")?;
    let dir = Path::new(args.get(2).context("usage: nrt_run NEFF DIR [k] [core]")?);
    let k: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(1);
    let core: i32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let neff = std::fs::read(neff_path)?;
    init()?;
    let res = run(&neff, dir, k, core);
    close();
    res
}

fn read_input(dir: &Path, name: &str, size: usize) -> Result<Vec<u8>> {
    let p = dir.join(format!("{name}.bin"));
    let b = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    if b.len() != size {
        bail!("{}: {} bytes, NEFF expects {size}", p.display(), b.len());
    }
    Ok(b)
}

fn run(neff: &[u8], dir: &Path, k: usize, core: i32) -> Result<()> {
    let probe = LoadedNeff::load(neff, core, 0, 1, &HashMap::new())?;
    let infos = probe.tensors.clone();
    drop(probe);
    let mut resident = HashMap::new();
    for t in infos.iter().filter(|t| t.is_input) {
        if let Some(base) = t.name.strip_suffix(MUST_ALIAS_SUFFIX) {
            let d = DevTensor::alloc(core, t.size, base)?;
            d.write(&read_input(dir, base, t.size)?, 0)?;
            resident.insert(base.to_string(), d);
        }
    }
    let ln = LoadedNeff::load(neff, core, 0, 1, &resident)?;
    for t in ln
        .tensors
        .iter()
        .filter(|t| t.is_input && ln.owned.contains_key(&t.name))
    {
        ln.owned[&t.name].write(&read_input(dir, &t.name, t.size)?, 0)?;
    }
    let mut times = Vec::with_capacity(k);
    for _ in 0..k {
        let t0 = Instant::now();
        ln.execute()?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let mut meta = Vec::new();
    for t in ln.tensors.iter().filter(|t| !t.is_input) {
        let mut buf = vec![0u8; t.size];
        match (ln.owned.get(&t.name), resident.get(&t.name)) {
            (Some(d), _) | (None, Some(d)) => d.read(&mut buf, 0)?,
            _ => bail!("output {} is neither owned nor resident", t.name),
        }
        std::fs::write(dir.join(format!("out_{}.bin", t.name)), &buf)?;
        println!("output {:24} {:>10} B  shape {:?}", t.name, t.size, t.shape);
        meta.push(serde_json::json!({"name": t.name, "size": t.size, "shape": t.shape}));
    }
    std::fs::write(dir.join("outputs.json"), serde_json::to_string_pretty(&meta)?)?;
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "nrt_execute: {k} runs, median {:.1} us, min {:.1} us",
        times[k / 2],
        times[0]
    );
    Ok(())
}
