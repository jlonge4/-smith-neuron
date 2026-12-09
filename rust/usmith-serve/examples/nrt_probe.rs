//! Device probe for the `nrt` executor's binding code (scripts/probe/probe_kernel.py).
//!
//! Loads the probe NEFF, prints its tensors, binds the aliased `state` to one
//! resident device tensor (the same `LoadedNeff::load` the executor uses),
//! executes k times and checks: the non-state output == tokens + 1, and
//! state == k everywhere (updated in place on the device, never copied back
//! between executions).
//!
//!   cargo run --release --features neuron --example nrt_probe -- ~/usmith-probe/art/kernel.neff [k] [core]

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{DevTensor, LoadedNeff, MUST_ALIAS_SUFFIX, close, init};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).context("usage: nrt_probe NEFF [k] [core]")?;
    let k: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(5);
    let core: i32 = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let neff = std::fs::read(path)?;
    init()?;
    let res = run(&neff, k, core);
    close();
    res
}

fn run(neff: &[u8], k: usize, core: i32) -> Result<()> {
    // First load: discover the tensors, with nothing resident.
    let first = LoadedNeff::load(neff, core, 0, 1, &HashMap::new())?;
    let infos = first.tensors.clone();
    drop(first);
    for t in &infos {
        println!(
            "{:6} {:40} {:>10} B  shape {:?}",
            if t.is_input { "input" } else { "output" },
            t.name,
            t.size,
            t.shape
        );
    }
    // Every aliased input becomes one resident tensor.
    let mut resident = HashMap::new();
    for t in infos.iter().filter(|t| t.is_input) {
        if let Some(base) = t.name.strip_suffix(MUST_ALIAS_SUFFIX) {
            let d = DevTensor::alloc(core, t.size, base)?;
            d.zero(t.size)?;
            resident.insert(base.to_string(), (d, t.size));
        }
    }
    if resident.is_empty() {
        bail!("NEFF has no aliased input: the kernel must return the state it updates");
    }
    let res_map: HashMap<String, DevTensor> = resident.drain().map(|(n, (d, _))| (n, d)).collect();
    let ln = LoadedNeff::load(neff, core, 0, 1, &res_map)?;
    for name in res_map.keys() {
        let out = ln.info(name).context("aliased input without a matching output")?;
        assert!(
            !ln.owned.contains_key(&out.name),
            "{name} output should bind to the resident tensor"
        );
    }

    let tokens = ln.owned.get("tokens").context("NEFF has no `tokens` input")?;
    let tok_info = ln.info("tokens").unwrap();
    let b = tok_info.size / 4;
    let want_in: Vec<i32> = (0..b as i32).collect();
    tokens.write(as_bytes(&want_in), 0)?;

    let mut times = Vec::with_capacity(k);
    for _ in 0..k {
        let t0 = Instant::now();
        ln.execute()?;
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    // The one owned output is next_tokens (NEFF name output_0: NKI names fresh outputs by position).
    let outs: Vec<_> = ln
        .tensors
        .iter()
        .filter(|t| !t.is_input && ln.owned.contains_key(&t.name))
        .collect();
    if outs.len() != 1 {
        bail!(
            "expected one non-aliased output, got {:?}",
            outs.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
    }
    let mut got = vec![0i32; outs[0].size / 4];
    ln.owned[&outs[0].name].read(as_bytes_mut(&mut got), 0)?;
    let want: Vec<i32> = want_in.iter().map(|x| x + 1).collect();
    println!("next_tokens ({}): {got:?}", outs[0].name);
    if got != want {
        bail!("next_tokens mismatch: want {want:?}");
    }

    for (name, d) in &res_map {
        let size = ln.info(name).unwrap().size;
        let mut st = vec![0f32; size / 4];
        d.read(as_bytes_mut(&mut st), 0)?;
        let bad = st.iter().filter(|&&x| x != k as f32).count();
        println!("{name}: {} values, all == {k}: {}", st.len(), bad == 0);
        if bad > 0 {
            bail!(
                "{name}: {bad} values != {k} (first {:?}): in-place update did not persist",
                &st[..4]
            );
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "nrt_execute: {k} runs, median {:.1} us, min {:.1} us",
        times[k / 2],
        times[0]
    );
    println!("PROBE PASSED");
    Ok(())
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}
