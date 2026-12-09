//! OpenAI-compatible completions server, same API as `usmith/runtime/server.py`.
//!
//!   POST /v1/completions  {prompt: str | [int], max_tokens, stream, ignore_eos, temperature}
//!   GET  /health
//!   GET  /stats           per-phase host vs exec time, padding fraction
//!
//! Greedy only: a request with temperature > 0 is rejected rather than
//! silently answered greedily. The listener binds loopback only (see `main`).

use std::convert::Infallible;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use crate::config::Layout;
use crate::engine::{Cmd, Event, StepLog, validate};
use crate::tokenizer::Tokenizer;

#[derive(Clone)]
pub struct AppState {
    pub tx: Arc<Mutex<Sender<Cmd>>>,
    pub layout: Layout,
    pub log: Arc<Mutex<StepLog>>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub model_name: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Ids(Vec<i32>),
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default = "empty_prompt")]
    prompt: Prompt,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default = "yes")]
    ignore_eos: bool,
    #[serde(default)]
    temperature: Option<f64>,
    /// Non-streaming only: also return the generated ids as `choices[0].token_ids`
    /// (the logit gate compares ids, not detokenized text).
    #[serde(default)]
    return_token_ids: bool,
}

fn empty_prompt() -> Prompt {
    Prompt::Text(String::new())
}
fn default_max_tokens() -> usize {
    16
}
fn yes() -> bool {
    true
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/stats", get(stats))
        .route("/v1/completions", post(completions))
        .with_state(state)
}

async fn stats(State(s): State<AppState>) -> Json<Value> {
    Json(s.log.lock().unwrap().stats())
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": msg.into()}))).into_response()
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

async fn completions(
    State(s): State<AppState>,
    body: Result<Json<CompletionReq>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.body_text()),
    };
    if req.temperature.unwrap_or(0.0) > 0.0 {
        return err(StatusCode::BAD_REQUEST, "greedy only: set temperature to 0");
    }
    let ids = match req.prompt {
        Prompt::Ids(v) => v,
        Prompt::Text(t) => match s.tokenizer.encode(&t) {
            Ok(v) => v,
            Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
        },
    };
    if let Err(e) = validate(&s.layout, &ids, req.max_tokens) {
        return err(StatusCode::BAD_REQUEST, e.to_string());
    }
    let (sink, rx) = unbounded_channel();
    let n_prompt = ids.len();
    let cmd = Cmd::Submit {
        prompt: ids,
        max_tokens: req.max_tokens,
        ignore_eos: req.ignore_eos,
        sink,
    };
    if s.tx.lock().unwrap().send(cmd).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let rid = format!("cmpl-{}", NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now_s();
    if req.stream {
        Sse::new(token_stream(rx, s, rid, created, n_prompt)).into_response()
    } else {
        collect(rx, s, rid, created, n_prompt, req.return_token_ids).await
    }
}

async fn collect(
    mut rx: UnboundedReceiver<Event>,
    s: AppState,
    rid: String,
    created: u64,
    n_prompt: usize,
    return_ids: bool,
) -> Response {
    let mut toks = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => toks.push(t),
            Event::Done => break,
            Event::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
    let text = match s.tokenizer.decode(&toks) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut choice = json!({"index": 0, "text": text, "finish_reason": "length"});
    if return_ids {
        choice["token_ids"] = json!(toks);
    }
    Json(json!({
        "id": rid, "object": "text_completion", "created": created, "model": s.model_name,
        "choices": [choice],
        "usage": {"prompt_tokens": n_prompt, "completion_tokens": toks.len(), "total_tokens": n_prompt + toks.len()},
    }))
    .into_response()
}

enum Phase {
    Streaming,
    SendDone,
    End,
}

fn token_stream(
    rx: UnboundedReceiver<Event>,
    s: AppState,
    rid: String,
    created: u64,
    n_prompt: usize,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    stream::unfold((rx, Phase::Streaming, 0usize), move |(mut rx, phase, n)| {
        let (s, rid) = (s.clone(), rid.clone());
        async move {
            match phase {
                Phase::End => None,
                Phase::SendDone => Some((Ok(SseEvent::default().data("[DONE]")), (rx, Phase::End, n))),
                Phase::Streaming => match rx.recv().await {
                    Some(Event::Token(t)) => {
                        let text = s.tokenizer.decode(&[t]).unwrap_or_default();
                        let chunk = json!({"id": rid, "object": "text_completion", "created": created, "model": s.model_name,
                                           "choices": [{"index": 0, "text": text, "finish_reason": null}]});
                        Some((
                            Ok(SseEvent::default().data(chunk.to_string())),
                            (rx, Phase::Streaming, n + 1),
                        ))
                    }
                    Some(Event::Done) | None => {
                        let fin = json!({"id": rid, "object": "text_completion", "created": created, "model": s.model_name,
                                         "choices": [{"index": 0, "text": "", "finish_reason": "length"}],
                                         "usage": {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}});
                        Some((Ok(SseEvent::default().data(fin.to_string())), (rx, Phase::SendDone, n)))
                    }
                    Some(Event::Error(e)) => Some((
                        Ok(SseEvent::default().data(json!({"error": e}).to_string())),
                        (rx, Phase::SendDone, n),
                    )),
                },
            }
        }
    })
}
