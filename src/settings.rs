use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Settings {
    pub system: String,
    pub temp: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub repeat_penalty: f32,
    pub max_tokens: u32,
    pub n_ctx: u32,
    pub threads: i32,
    pub gpu_all: bool,
    pub gpu_layers: u32,
    pub last_model: String,
}

impl Default for Settings {
    fn default() -> Self {
        let n = std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(4);
        Self {
            system: String::new(),
            temp: 0.7,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            max_tokens: 1024,
            n_ctx: 4096,
            threads: (n / 2).max(1),
            gpu_all: true,
            gpu_layers: 32,
            last_model: String::new(),
        }
    }
}

fn path() -> PathBuf {
    let d = dirs::config_dir().unwrap_or_else(|| PathBuf::from(".")).join("localai");
    let _ = std::fs::create_dir_all(&d);
    d.join("settings.txt")
}

impl Settings {
    pub fn load() -> Self {
        let mut s = Self::default();
        let Ok(txt) = std::fs::read_to_string(path()) else { return s };
        for line in txt.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            match k {
                "system" => s.system = v.replace("\\n", "\n"),
                "temp" => s.temp = v.parse().unwrap_or(s.temp),
                "top_p" => s.top_p = v.parse().unwrap_or(s.top_p),
                "top_k" => s.top_k = v.parse().unwrap_or(s.top_k),
                "repeat_penalty" => s.repeat_penalty = v.parse().unwrap_or(s.repeat_penalty),
                "max_tokens" => s.max_tokens = v.parse().unwrap_or(s.max_tokens),
                "n_ctx" => s.n_ctx = v.parse().unwrap_or(s.n_ctx),
                "threads" => s.threads = v.parse().unwrap_or(s.threads),
                "gpu_all" => s.gpu_all = v == "true",
                "gpu_layers" => s.gpu_layers = v.parse().unwrap_or(s.gpu_layers),
                "last_model" => s.last_model = v.to_string(),
                _ => {}
            }
        }
        s
    }

    pub fn save(&self) {
        let t = format!(
            "system={}\ntemp={}\ntop_p={}\ntop_k={}\nrepeat_penalty={}\nmax_tokens={}\nn_ctx={}\nthreads={}\ngpu_all={}\ngpu_layers={}\nlast_model={}\n",
            self.system.replace('\n', "\\n"),
            self.temp, self.top_p, self.top_k, self.repeat_penalty, self.max_tokens,
            self.n_ctx, self.threads, self.gpu_all, self.gpu_layers, self.last_model
        );
        let _ = std::fs::write(path(), t);
    }

    /// Value passed to llama.cpp; 999 = everything on the GPU.
    pub fn layers_to_offload(&self) -> u32 {
        if self.gpu_all { 999 } else { self.gpu_layers }
    }
}
