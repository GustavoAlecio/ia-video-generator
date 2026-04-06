# Adaptação Windows CUDA

## 📋 Resumo das mudanças

Este arquivo documenta as alterações feitas para adaptar o projeto de **macOS M4 (Metal)** para **Windows + NVIDIA CUDA**.

### Arquivos modificados

#### 1. `scripts/generate_video.py`

**Mudanças principais:**

| Antes (Mac M4) | Depois (Windows CUDA) |
|---|---|
| `DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"` | `DEVICE = "cuda" if torch.cuda.is_available() else "cpu"` |
| `check_metal_gpu()` | `check_cuda_gpu()` |
| `torch.mps.empty_cache()` | `torch.cuda.empty_cache()` |
| `memory_allocated() / 1024 / 1024 / 1024` | Mantém igual (ambos em GB) |
| Limite de memória: **12GB** | Limite de memória: **8GB** |

**Linhas modificadas:**
- L48: Device detection
- L77: GPU check function name
- L82-86: VRAM usage function
- L90-102: Memory monitoring (limite 8GB)
- L137-141: GPU initialization
- L331: Cache cleanup
- L412-414: GPU availability warning

#### 2. `pyproject.toml`

**Mudanças:**

```toml
# Antes
description = "AI video and image generation tool for social media (Mac mini M4 optimized)"

# Depois
description = "AI video and image generation tool for social media (Windows NVIDIA CUDA optimized)"
```

```toml
# Antes
# PyTorch 2.3+ with Metal (Apple Silicon) support
# NOTE: Install via: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
torch = "2.3.1"

# Depois
# PyTorch 2.3+ with CUDA 12.1 support for NVIDIA GPUs
# NOTE: Install via: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
torch = "2.3.1"
```

#### 3. `scripts/validate_gpu.py`

**Reescrito completamente** para NVIDIA:

- ✓ Verifica CUDA em vez de Metal
- ✓ Detecta GPUs NVIDIA com `nvidia-smi`
- ✓ Valida CUDA Toolkit 12.1
- ✓ Monitora VRAM com `torch.cuda.memory_allocated()`
- ✓ Aviso para limite de 8GB (RTX 3070)

#### 4. Novo: `SETUP_WINDOWS.md`

Guia completo para instalação em Windows:

- Pré-requisitos (CUDA, cuDNN, Python, Poetry)
- Instruções de instalação passo a passo
- Configuração de variáveis de ambiente
- Troubleshooting
- Recursos úteis

---

## 🔄 Compatibilidade

### Código compartilhado (funciona em ambos)

- ✓ `generate_video.py` - geração de vídeo (device-agnostic)
- ✓ `generate_image.py` - geração de imagem
- ✓ `scripts/nsfw_validator.py` - validação de conteúdo
- ✓ `scripts/reference_image_processor.py` - processamento de imagens
- ✓ `scripts/ui.py` - interface Gradio
- ✓ Testes em `tests/`

### Código específico de GPU

- `scripts/validate_gpu.py` - diferente (Metal vs CUDA)
- `scripts/generate_video.py` - device detection automática

---

## 🚀 Performance esperado

### Mac M4 (Metal)
- GPU: Apple GPU integrada
- VRAM: 12GB (compartilhada com RAM)
- Tempo de geração (30s video): ~8-10 minutos

### Windows RTX 3070 (CUDA)
- GPU: RTX 3070 (8GB dedicada)
- Performance: **~2-3x mais rápido** que M4
- Tempo de geração (30s video): ~3-5 minutos

---

## 🔧 Como fazer o merge

Para sincronizar as versões:

```bash
# Opção 1: Branch Windows
git checkout -b windows-cuda
git merge main
# ... aplicar mudanças

# Opção 2: Manter ambas
# main = Mac M4
# windows-cuda = Windows NVIDIA
```

---

## ⚠️ Pontos de atenção

1. **PyTorch instalação**: Deve usar `--index-url https://download.pytorch.org/whl/cu121` no Windows
2. **CUDA PATH**: Variáveis de ambiente devem estar configuradas
3. **Memória**: RTX 3070 tem 8GB, não 12GB como M4
4. **Driver**: NVIDIA Driver 530+ é obrigatório

---

## 📝 Próximos passos

- [ ] Testar em Windows com RTX 3070
- [ ] Validar performance relativa
- [ ] Documentar tempos de execução
- [ ] Adicionar suporte para multi-GPU (se aplicável)
- [ ] CI/CD para ambas as plataformas

