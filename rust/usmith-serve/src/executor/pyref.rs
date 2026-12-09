//! `pyref`: the NumPy reference executor in a Python child process
//! (`python -m usmith.runtime.stepworker`), one JSON line per step.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;

use super::{Executor, Phase, StepInputs};
use crate::config::ModelInfo;

pub struct PyRefExecutor {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    line: String,
}

#[derive(Deserialize)]
struct Reply {
    next_tokens: Option<Vec<i32>>,
    error: Option<String>,
}

impl PyRefExecutor {
    /// Start the worker. `worker_args` follow the campaign path, e.g. `["--toy", "--seed", "0"]`.
    pub fn spawn(python: &str, repo: &Path, campaign: &str, worker_args: &[String]) -> Result<(Self, ModelInfo)> {
        let mut child = Command::new(python)
            .current_dir(repo)
            .arg("-m")
            .arg("usmith.runtime.stepworker")
            .arg(campaign)
            .args(worker_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("starting step worker with {python}"))?;
        let stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut header = String::new();
        stdout.read_line(&mut header).context("reading step worker header")?;
        if header.trim().is_empty() {
            bail!("step worker exited before its header (see its stderr above)");
        }
        let info: ModelInfo = serde_json::from_str(&header).context("parsing step worker header")?;
        Ok((
            PyRefExecutor {
                child,
                stdin,
                stdout,
                line: String::new(),
            },
            info,
        ))
    }
}

impl Executor for PyRefExecutor {
    fn run(&mut self, phase: Phase, bucket: usize, inputs: &StepInputs) -> Result<Vec<i32>> {
        let named: serde_json::Map<String, serde_json::Value> = inputs
            .named(phase)
            .into_iter()
            .map(|(k, v)| (k.to_string(), serde_json::json!(v)))
            .collect();
        let req = serde_json::json!({"phase": phase.as_str(), "bucket": bucket, "inputs": named});
        serde_json::to_writer(&mut self.stdin, &req)?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        self.line.clear();
        if self.stdout.read_line(&mut self.line)? == 0 {
            bail!("step worker closed its stdout");
        }
        let r: Reply = serde_json::from_str(&self.line).context("parsing step worker reply")?;
        match (r.next_tokens, r.error) {
            (Some(t), None) => Ok(t),
            (_, Some(e)) => Err(anyhow!("step worker: {e}")),
            _ => Err(anyhow!("step worker reply without next_tokens")),
        }
    }
}

impl Drop for PyRefExecutor {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
