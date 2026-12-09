//! Shapes shared with the Python side (`usmith.models.qwen3.Layout`).

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Layout {
    pub page_size: usize,
    pub num_pages: usize,
    pub max_pages_per_seq: usize,
}

impl Layout {
    pub fn max_model_len(&self) -> usize {
        self.page_size * self.max_pages_per_seq
    }
}

/// What the engine needs to know about a model, from the step worker's header
/// or the export manifest.
#[derive(Clone, Debug, Deserialize)]
pub struct ModelInfo {
    pub layout: Layout,
    pub decode_buckets: Vec<usize>,
    pub prefill_buckets: Vec<usize>,
    pub vocab: Option<usize>,
    pub eos_id: Option<i32>,
}
