use eframe::egui::{self, Color32, RichText};
use localai::{
    engine::{Engine, Evt},
    models,
    settings::Settings,
};
use std::path::PathBuf;

struct App {
    eng: Engine,
    models: Vec<PathBuf>,
    sel: Option<usize>,
    copy_mode: bool,
    status: String,
    loaded: bool,
    loading: bool,
    busy: bool,
    chat: Vec<(String, String)>,
    input: String,
    s: Settings,
    max_layers: u32,
    stats: String,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let ctx = cc.egui_ctx.clone();
        let models = models::list();
        let s = Settings::load();
        let sel = models
            .iter()
            .position(|p| models::label(p) == s.last_model)
            .or(if models.is_empty() { None } else { Some(0) });
        Self {
            eng: Engine::new(move || ctx.request_repaint()),
            sel,
            s,
            max_layers: 128,
            stats: String::new(),
            models,
            copy_mode: false,
            status: "pick a model".into(),
            loaded: false,
            loading: false,
            busy: false,
            chat: vec![],
            input: String::new(),
        }
    }

    fn send(&mut self) {
        let text = self.input.trim().to_owned();
        if text.is_empty() || self.busy || !self.loaded {
            return;
        }
        self.input.clear();
        self.chat.push(("user".into(), text));
        let hist = self.chat.clone();
        self.chat.push(("assistant".into(), String::new()));
        self.busy = true;
        self.eng.chat(hist, self.s.clone());
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        while let Ok(ev) = self.eng.rx.try_recv() {
            match ev {
                Evt::Loaded { name, n_layers } => {
                    self.loaded = true;
                    self.loading = false;
                    self.max_layers = n_layers + 1;
                    self.status = format!("ready: {name}");
                }
                Evt::Stats(t) => self.stats = t,
                Evt::Token(t) => {
                    if let Some((_, m)) = self.chat.last_mut() {
                        m.push_str(&t);
                    }
                }
                Evt::Done => self.busy = false,
                Evt::Error(e) => {
                    self.status = e;
                    self.loading = false;
                    self.busy = false;
                }
            }
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let cur = self.sel.and_then(|i| self.models.get(i)).map(|p| models::label(p)).unwrap_or("no models".into());
                egui::ComboBox::from_id_salt("m").width(170.0).selected_text(cur).show_ui(ui, |ui| {
                    for (i, p) in self.models.iter().enumerate() {
                        ui.selectable_value(&mut self.sel, Some(i), models::label(p));
                    }
                });
                if ui.button("Import…").clicked() {
                    if let Some(f) = rfd::FileDialog::new().add_filter("GGUF model", &["gguf"]).pick_file() {
                        match models::import(&f, self.copy_mode) {
                            Ok(p) => {
                                self.models = models::list();
                                self.sel = self.models.iter().position(|x| *x == p);
                                self.status = "imported".into();
                            }
                            Err(e) => self.status = format!("import failed: {e}"),
                        }
                    }
                }
                if ui.button("Scan").on_hover_text("Find Ollama + other .gguf models on this PC").clicked() {
                    let n = models::scan(self.copy_mode);
                    self.models = models::list();
                    if self.sel.is_none() && !self.models.is_empty() {
                        self.sel = Some(0);
                    }
                    self.status = format!("scan: {n} new model(s)");
                }
                if ui.button("✕").on_hover_text("Remove from library (original file is kept)").clicked() {
                    if let Some(p) = self.sel.and_then(|i| self.models.get(i)).cloned() {
                        let _ = models::remove(&p);
                        self.models = models::list();
                        self.sel = if self.models.is_empty() { None } else { Some(0) };
                    }
                }
            });
            ui.horizontal(|ui| {
                let can = self.sel.is_some() && !self.loading && !self.busy;
                if ui.add_enabled(can, egui::Button::new("Load")).clicked() {
                    if let Some(p) = self.sel.and_then(|i| self.models.get(i)).cloned() {
                        self.loaded = false;
                        self.loading = true;
                        self.status = "loading…".into();
                        self.s.last_model = models::label(&p);
                        self.s.save();
                        self.eng.load(p, self.s.layers_to_offload());
                    }
                }
                ui.checkbox(&mut self.copy_mode, "copy on import").on_hover_text("Off = symlink, no extra disk space");
                let col = if self.loaded { Color32::LIGHT_GREEN } else { Color32::GRAY };
                ui.label(RichText::new(&self.status).color(col).small());
                ui.label(RichText::new(&self.stats).weak().small());
            });
            egui::CollapsingHeader::new("⚙ Settings").show(ui, |ui| {
                let mut ch = false;
                ui.spacing_mut().slider_width = 170.0;
                ui.horizontal(|ui| {
                    ch |= ui.checkbox(&mut self.s.gpu_all, "GPU: all layers").changed();
                    if !self.s.gpu_all {
                        ch |= ui.add(egui::Slider::new(&mut self.s.gpu_layers, 0..=self.max_layers).text("layers")).changed();
                    }
                });
                ui.label(RichText::new("GPU layers apply on Load (0 = CPU only)").weak().small());
                ch |= ui.add(egui::Slider::new(&mut self.s.temp, 0.0..=2.0).text("temperature")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.s.top_p, 0.05..=1.0).text("top-p")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.s.top_k, 0..=200).text("top-k")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.s.repeat_penalty, 1.0..=1.5).text("repeat penalty")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.s.max_tokens, 16..=4096).text("max tokens")).changed();
                ch |= ui.add(egui::Slider::new(&mut self.s.n_ctx, 512..=32768).step_by(512.0).text("context")).changed();
                let nproc = std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(8);
                ch |= ui.add(egui::Slider::new(&mut self.s.threads, 1..=nproc).text("cpu threads")).changed();
                ui.label("System prompt");
                ch |= ui
                    .add(egui::TextEdit::multiline(&mut self.s.system).desired_rows(3).desired_width(f32::INFINITY))
                    .changed();
                if ch {
                    self.s.save();
                }
            });
            ui.add_space(4.0);
        });

        egui::TopBottomPanel::bottom("bot").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let w = ui.available_width() - 130.0;
                let r = ui.add_sized([w, 24.0], egui::TextEdit::singleline(&mut self.input).hint_text("say something"));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if self.busy {
                    if ui.button("Stop").clicked() {
                        self.eng.stop();
                    }
                } else if ui.button("Send").clicked() || enter {
                    self.send();
                    r.request_focus();
                }
                if ui.button("Clear").clicked() && !self.busy {
                    self.chat.clear();
                }
            });
            ui.add_space(6.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                for (role, text) in &self.chat {
                    let (who, col) = if role == "user" { ("you", Color32::LIGHT_BLUE) } else { ("ai", Color32::LIGHT_GREEN) };
                    ui.label(RichText::new(who).color(col).small());
                    ui.label(text);
                    ui.add_space(8.0);
                }
            });
        });
    }
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([420.0, 600.0]).with_min_inner_size([340.0, 320.0]),
        ..Default::default()
    };
    eframe::run_native("Local AI", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
