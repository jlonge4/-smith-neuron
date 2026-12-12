//! Step executors: run one bucket's step program and return its next tokens.

#[cfg(feature = "neuron")]
pub mod nrt;
pub mod pool;
pub mod pyref;
pub mod staged;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    Prefill,
    Decode,
    /// One prefill chunk plus the decode rows in one step (continuous batching).
    Mixed,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Prefill => "prefill",
            Phase::Decode => "decode",
            Phase::Mixed => "mixed",
        }
    }
}

/// Inputs of one step, named as in `usmith.models.qwen3.build_decode/build_prefill`.
///
/// Prefill: `tokens, positions, slots` have `bucket` rows and `block_tables`
/// is the one sequence's block table (`block_table`, length max_pages_per_seq).
/// Decode: `block_tables` is `bucket x max_pages_per_seq` row-major and
/// `seq_lens` is set.
/// Mixed (`bucket` = decode rows B): `tokens, positions, slots` have chunk + B rows (the back-padded
/// chunk first), `block_tables` is the decode rows' tables (B x max_pages_per_seq), `chunk_table` the
/// chunk sequence's table and `seq_lens` = [chunk start + real chunk rows].
pub struct StepInputs<'a> {
    pub tokens: &'a [i32],
    pub positions: &'a [i32],
    pub slots: &'a [i32],
    pub block_tables: &'a [i32],
    pub seq_lens: Option<&'a [i32]>,
    /// Mixed steps: the chunk sequence's block table.
    pub chunk_table: Option<&'a [i32]>,
}

impl StepInputs<'_> {
    /// (name, data) pairs in the program's input names.
    pub fn named(&self, phase: Phase) -> Vec<(&'static str, &[i32])> {
        let mut v = vec![
            ("tokens", self.tokens),
            ("positions", self.positions),
            ("slots", self.slots),
        ];
        match phase {
            Phase::Prefill => {
                v.push(("block_table", self.block_tables));
                // chunked prefill: [chunk start + real rows] (see staged::DERIVED_INPUTS)
                if let Some(l) = self.seq_lens {
                    v.push(("seq_lens", l));
                }
            }
            Phase::Decode => {
                v.push(("block_tables", self.block_tables));
                v.push(("seq_lens", self.seq_lens.expect("decode step without seq_lens")));
            }
            Phase::Mixed => {
                v.push(("block_tables", self.block_tables));
                v.push(("block_table", self.chunk_table.expect("mixed step without chunk_table")));
                v.push(("seq_lens", self.seq_lens.expect("mixed step without seq_lens")));
            }
        }
        v
    }
}

pub trait Executor: Send {
    /// Run the `(phase, bucket)` program. Returns `next_tokens` (one per row).
    fn run(&mut self, phase: Phase, bucket: usize, inputs: &StepInputs) -> anyhow::Result<Vec<i32>>;
}
