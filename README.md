# localai

Fully local: no network code, llama.cpp is built with curl off. Run it with the wifi unplugged if you like.

    # build deps (Vulkan GPU offload needs the headers + glslc; you need a Vulkan driver too)
    sudo pacman -S --needed rust cmake clang base-devel vulkan-headers vulkan-icd-loader shaderc spirv-headers
    #   AMD:    vulkan-radeon     Intel: vulkan-intel     NVIDIA: nvidia-utils

    cargo build --release
    install -Dm755 target/release/localai ~/.local/bin/localai
    install -Dm644 localai.desktop ~/.local/share/applications/localai.desktop

Models:   ~/.local/share/localai/models  (symlinks by default; the Scan button pulls in Ollama models)
Settings: ~/.config/localai/settings.txt

CPU-only build: in Cargo.toml change features to ["openmp"].
