//! Embed this in your own app:
//!   let eng = localai::engine::Engine::new(|| {});
//!   eng.load("/path/model.gguf".into(), 999);           // 999 = offload everything to GPU
//!   eng.chat(vec![("user".into(), "hi".into())], localai::settings::Settings::default());
//!   // then poll eng.rx for Evt::Token / Evt::Done
pub mod engine;
pub mod models;
pub mod settings;
