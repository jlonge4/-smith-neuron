//! TP device probe for the `nrt` executor (scripts/probe/probe_allreduce.py).
//!
//! Loads the all-reduce NEFF once per rank with `nrt_load_collectives` (the
//! same `LoadedNeff::load` the executor uses), rank r on NeuronCore
//! `start + r`, fills rank r's input with r, executes all ranks concurrently
//! k times and checks every rank's output == sum of ranks.
//!
//!   NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-1 \
//!   cargo run --release --features neuron --example nrt_probe_tp -- ~/usmith-probe/ar/kernel.neff [tp] [k] [start]

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{LoadedNeff, close, init};

struct SendPtr(*const LoadedNeff);
unsafe impl Send for SendPtr {}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).context("usage: nrt_probe_tp NEFF [tp] [k] [start]")?;
    let tp: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(2);
    let k: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(5);
    let start: i32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let neff = std::fs::read(path)?;
    init()?;
    let res = run(&neff, tp, k, start);
    close();
    res
}

fn run(neff: &[u8], tp: usize, k: usize, start: i32) -> Result<()> {
    let none = HashMap::new();
    let ranks: Vec<LoadedNeff> = (0..tp)
        .map(|r| LoadedNeff::load(neff, start + r as i32, r, tp, &none))
        .collect::<Result<_>>()?;
    for t in &ranks[0].tensors {
        println!(
            "{:6} {:30} {:>10} B  shape {:?}",
            if t.is_input { "input" } else { "output" },
            t.name,
            t.size,
            t.shape
        );
    }
    let input = ranks[0]
        .tensors
        .iter()
        .find(|t| t.is_input)
        .context("NEFF has no input")?
        .clone();
    let output = ranks[0]
        .tensors
        .iter()
        .find(|t| !t.is_input)
        .context("NEFF has no output")?
        .clone();
    for (r, ln) in ranks.iter().enumerate() {
        let x = vec![r as f32; input.size / 4];
        ln.owned[&input.name].write(as_bytes(&x), 0)?;
    }

    let mut times = Vec::with_capacity(k);
    for _ in 0..k {
        let ptrs: Vec<SendPtr> = ranks.iter().map(|r| SendPtr(r as *const LoadedNeff)).collect();
        let t0 = Instant::now();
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
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        for (r, res) in results.into_iter().enumerate() {
            res.with_context(|| format!("rank {r}"))?;
        }
    }

    let want = (0..tp).sum::<usize>() as f32;
    for (r, ln) in ranks.iter().enumerate() {
        let mut got = vec![0f32; output.size / 4];
        ln.owned[&output.name].read(as_bytes_mut(&mut got), 0)?;
        let bad = got.iter().filter(|&&x| x != want).count();
        println!("rank {r}: {} values, all == {want}: {}", got.len(), bad == 0);
        if bad > 0 {
            bail!("rank {r}: {bad} values != {want} (first {:?})", &got[..4]);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "step (all {tp} ranks): {k} runs, median {:.1} us, min {:.1} us",
        times[k / 2],
        times[0]
    );
    println!("TP PROBE PASSED");
    Ok(())
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}
