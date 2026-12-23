use crate::settings::Settings;
use anyhow::{anyhow, bail, Result};
use llama_cpp_2::{
    context::params::LlamaContextParams,
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, LlamaChatMessage, LlamaModel},
    sampling::LlamaSampler,
};
use std::{
    num::NonZeroU32,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, Receiver, Sender},
        Arc,
    },
    thread,
    time::Instant,
};

pub enum Cmd {
    Load(PathBuf, u32),                      // path, gpu layers
    Chat(Vec<(String, String)>, Settings), // (role, content)
}

pub enum Evt {
    Loaded { name: String, n_layers: u32 },
    Token(String),
    Stats(String),
    Done,
    Error(String),
}

pub struct Engine {
    tx: Sender<Cmd>,
    pub rx: Receiver<Evt>,
    stop: Arc<AtomicBool>,
}

impl Engine {
    /// `ping` is called whenever there's a new event (use it to wake your UI).
    pub fn new(ping: impl Fn() + Send + 'static) -> Self {
        let (tx, wrx) = channel();
        let (wtx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let s2 = stop.clone();
        thread::spawn(move || worker(wrx, wtx, s2, ping));
        Self { tx, rx, stop }
    }
    pub fn load(&self, p: PathBuf, gpu_layers: u32) {
        let _ = self.tx.send(Cmd::Load(p, gpu_layers));
    }
    pub fn chat(&self, history: Vec<(String, String)>, s: Settings) {
        self.stop.store(false, Ordering::Relaxed);
        let _ = self.tx.send(Cmd::Chat(history, s));
    }
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn worker(rx: Receiver<Cmd>, tx: Sender<Evt>, stop: Arc<AtomicBool>, ping: impl Fn()) {
    let emit = |e: Evt| {
        let _ = tx.send(e);
        ping();
    };
    let mut backend = match LlamaBackend::init() {
        Ok(b) => b,
        Err(e) => return emit(Evt::Error(format!("backend: {e}"))),
    };
    backend.void_logs();
    let mut model: Option<LlamaModel> = None;

    for cmd in rx {
        match cmd {
            Cmd::Load(path, gpu) => {
                model = None; // free VRAM before loading the next one
                let params = LlamaModelParams::default().with_n_gpu_layers(gpu);
                match LlamaModel::load_from_file(&backend, &path, &params) {
                    Ok(m) => {
                        let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        emit(Evt::Loaded { name, n_layers: m.n_layer() });
                        model = Some(m);
                    }
                    Err(e) => emit(Evt::Error(format!("load failed: {e}"))),
                }
            }
            Cmd::Chat(hist, s) => {
                match &model {
                    None => emit(Evt::Error("load a model first".into())),
                    Some(m) => match generate(&backend, m, &hist, &s, &stop, &|t| emit(Evt::Token(t))) {
                        Ok(tps) => emit(Evt::Stats(format!("{tps:.1} tok/s"))),
                        Err(e) => emit(Evt::Error(e.to_string())),
                    },
                }
                emit(Evt::Done);
            }
        }
    }
}

fn generate(
    backend: &LlamaBackend,
    model: &LlamaModel,
    hist: &[(String, String)],
    s: &Settings,
    stop: &AtomicBool,
    out: &dyn Fn(String),
) -> Result<f32> {
    let tmpl = model.chat_template(None).map_err(|e| anyhow!("model has no chat template: {e}"))?;
    let mut all: Vec<(String, String)> = Vec::new();
    if !s.system.trim().is_empty() {
        all.push(("system".into(), s.system.clone()));
    }
    all.extend_from_slice(hist);
    let msgs = all
        .iter()
        .map(|(r, c)| LlamaChatMessage::new(r.clone(), c.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let prompt = model.apply_chat_template(&tmpl, &msgs, true)?;

    let vocab = model.vocab();
    let tokens = vocab.tokenize(prompt.as_bytes(), false, true);
    let n_ctx = s.n_ctx.min(model.n_ctx_train().max(512)).max(512);
    if tokens.len() as u32 + 64 > n_ctx {
        bail!("conversation too long for the context size, hit Clear or raise context");
    }

    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(n_ctx)
        .with_n_threads(s.threads)
        .with_n_threads_batch(s.threads);
    let mut ctx = model.new_context(backend, params)?;

    let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
    let last = tokens.len() - 1;
    for (i, t) in tokens.iter().enumerate() {
        batch.add(*t, i as i32, &[0], i == last)?;
    }
    ctx.decode(&mut batch)?;

    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(1234);
    let mut chain = vec![LlamaSampler::penalties(model.n_vocab(), 64, s.repeat_penalty, 0.0, 0.0)];
    if s.temp <= 0.01 {
        chain.push(LlamaSampler::greedy());
    } else {
        if s.top_k > 0 {
            chain.push(LlamaSampler::top_k(s.top_k));
        }
        chain.push(LlamaSampler::top_p(s.top_p, 1));
        chain.push(LlamaSampler::temp(s.temp));
        chain.push(LlamaSampler::dist(seed));
    }
    let mut sampler = LlamaSampler::chain_simple(chain);

    let t0 = Instant::now();
    let mut n_gen = 0u32;
    let mut pos = tokens.len() as i32;
    let mut pending: Vec<u8> = Vec::new();
    while (pos as u32) < n_ctx && n_gen < s.max_tokens && !stop.load(Ordering::Relaxed) {
        let tok = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(tok);
        if vocab.is_eog(tok) {
            break;
        }
        n_gen += 1;
        pending.extend(vocab.token_to_piece(tok, false, None));
        match std::str::from_utf8(&pending) {
            Ok(t) => {
                out(t.to_owned());
                pending.clear();
            }
            Err(e) => {
                let n = e.valid_up_to();
                if n > 0 {
                    out(String::from_utf8_lossy(&pending[..n]).into_owned());
                    pending.drain(..n);
                }
                if e.error_len().is_some() {
                    pending.clear();
                }
            }
        }
        batch.clear();
        batch.add(tok, pos, &[0], true)?;
        pos += 1;
        ctx.decode(&mut batch)?;
    }
    Ok(n_gen as f32 / t0.elapsed().as_secs_f32().max(0.001))
}
