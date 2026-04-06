# IA Video Generator

Ferramenta de geração de vídeos IA para mídia social com suporte a **NVIDIA CUDA** (Windows) e **Metal** (macOS).

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue)
![PyTorch 2.3+](https://img.shields.io/badge/pytorch-2.3+-red)
![CUDA 12.1](https://img.shields.io/badge/cuda-12.1-green)
![License](https://img.shields.io/badge/license-MIT-blue)

## 🎬 Funcionalidades

- ✨ Geração de vídeos a partir de texto com **LTX-2**
- 🖼️ Geração de imagens com **Stable Diffusion 3.5**
- 🎯 Validação de conteúdo NSFW
- ⚙️ Otimizado para NVIDIA RTX 3070 (Windows) e Apple M4 (macOS)
- 📱 Suporte a múltiplos formatos (vertical, horizontal)
- 🖥️ Interface web Gradio
- 📊 Metadata automática dos vídeos

## 🚀 Quick Start

### Windows + NVIDIA CUDA

```bash
# 1. Instalar dependências (veja SETUP_WINDOWS.md)
git clone https://github.com/seu-usuario/ia-video-generator.git
cd ia-video-generator

# 2. Instalar com Poetry
poetry install
poetry shell

# 3. Instalar PyTorch com CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Validar GPU
poetry run python scripts/validate_gpu.py

# 5. Gerar vídeo
poetry run python scripts/generate_video.py "Uma praia ao pôr do sol" --duration 30 --format vertical
```

## 📋 Requisitos

### Hardware

**Windows:**
- GPU: NVIDIA RTX 3070 ou superior (8GB+ VRAM)
- CPU: AMD Ryzen 5 5600 ou superior
- RAM: 16GB+

## 📚 Documentação

- **[SETUP_WINDOWS.md](SETUP_WINDOWS.md)** - Instalação passo a passo Windows
- **[WINDOWS_ADAPTER.md](WINDOWS_ADAPTER.md)** - Documentação das mudanças

## 🎮 Uso

### Geração básica
```bash
poetry run python scripts/generate_video.py "um cavalo galopando"
```

### Com opções
```bash
poetry run python scripts/generate_video.py "sunset beach" \
  --duration 60 \
  --format horizontal
```

## 🧪 Testes

```bash
# Validar GPU
poetry run python scripts/validate_gpu.py

# Rodar testes
poetry run pytest tests/
```

## 📊 Performance

| Plataforma | GPU | Tempo (30s video) | VRAM |
|-----------|-----|------------------|------|
| Windows | RTX 3070 | 3-5 min | 8GB |
| macOS | M4 | 8-10 min | 12GB |

## 📝 License

MIT License - veja [LICENSE](LICENSE) para detalhes.

## 👤 Autor

**Gustavo Oliveira**

---

⭐ Se este projeto ajudou, considere dar uma star!
