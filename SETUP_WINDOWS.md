# Setup para Windows + NVIDIA CUDA

Este guia configura o projeto ia-video-generator para rodar em **Windows com NVIDIA GPU (CUDA)**.

**Hardware alvo:**
- NVIDIA RTX 3070 (8GB VRAM)
- AMD Ryzen 5 5600
- 16GB RAM

## ✅ Pré-requisitos

### 1. NVIDIA CUDA Toolkit 12.1
Baixar e instalar:
https://developer.nvidia.com/cuda-12-1-0-download-archive

**Importante:** Durante a instalação, certifique-se de selecionar:
- ✓ CUDA Toolkit
- ✓ NVIDIA Driver
- ✗ (desmarque) Visual Studio Integration

### 2. NVIDIA cuDNN 8.9.x (para CUDA 12.1)
Baixar de: https://developer.nvidia.com/cudnn

Extrair em: `C:\Program Files\NVIDIA\CUDNN`

### 3. Git + Python 3.11+
```bash
# Verificar instalação
python --version  # deve ser 3.11 ou superior
git --version
```

### 4. Poetry (gerenciador de dependências)
```bash
# Instalar poetry
pip install poetry

# Verificar
poetry --version
```

## 🚀 Instalação

### 1. Clonar repositório
```bash
git clone https://github.com/seu-usuario/ia-video-generator.git
cd ia-video-generator
```

### 2. Configurar Poetry
```bash
# Usar Python 3.11
poetry env use python3.11

# Criar venv
poetry install
```

### 3. Instalar PyTorch com CUDA 12.1
```bash
# Ativar venv do poetry
poetry shell

# Instalar PyTorch CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Nota:** O PyTorch deve ser instalado com pip, não via poetry, para garantir a versão correta de CUDA.

### 4. Validar instalação
```bash
poetry run python scripts/validate_gpu.py
```

Saída esperada:
```
✅ NVIDIA CUDA GPU validation PASSED!
```

## 📝 Variáveis de Ambiente

Adicionar ao `PATH` do Windows (se não foi feito automaticamente):

1. Abra **Variáveis de Ambiente**:
   - Win + X → "Variáveis de Ambiente"
   - Ou: Painel de Controle → Sistema → Configurações Avançadas

2. Adicione ao `PATH`:
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\libnvvp
   C:\Program Files\NVIDIA\CUDNN\bin
   ```

3. Crie variáveis:
   ```
   CUDA_PATH = C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
   CUDA_HOME = C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
   ```

## 🎬 Usando o projeto

### Validar GPU
```bash
poetry run python scripts/validate_gpu.py
```

### Gerar vídeo
```bash
poetry run python scripts/generate_video.py "Uma praia ao pôr do sol" --duration 30 --format vertical
```

### Opções disponíveis
```bash
poetry run python scripts/generate_video.py --help
```

## 🔧 Troubleshooting

### Erro: "CUDA device not found"
```bash
# 1. Verificar driver NVIDIA
nvidia-smi

# 2. Se não funcionar, reinstalar driver:
# Download: https://www.nvidia.com/Download/driverDetails.aspx
# Procure por "RTX 3070"
```

### Erro: "PyTorch CUDA not available"
```bash
# Reinstalar PyTorch com CUDA
pip uninstall torch -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Erro: "Memory out of range" (VRAM cheia)
```bash
# Reduzir resolução ou duração:
poetry run python scripts/generate_video.py "prompt" --duration 15 --format vertical
```

### Erro: "transformers library required"
```bash
poetry add transformers
```

## 📊 Diferenças Mac vs Windows

| Aspecto | Mac M4 | Windows NVIDIA |
|---------|--------|-----------------|
| **Device** | `mps` | `cuda` |
| **Memória** | 12GB (compartilhada) | 8GB (dedicada) |
| **Memory cleanup** | `torch.mps.empty_cache()` | `torch.cuda.empty_cache()` |
| **Driver** | Nativo macOS | NVIDIA 530+ |
| **Toolkit** | Metal | CUDA 12.1 |

## 📚 Recursos úteis

- [PyTorch CUDA](https://pytorch.org/get-started/locally/)
- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)
- [NVIDIA Driver Download](https://www.nvidia.com/Download/driverDetails.aspx)
- [cuDNN Documentation](https://docs.nvidia.com/deeplearning/cudnn/install-guide/index.html)

## 🆘 Suporte

Se encontrar problemas:

1. Verifique se todas as dependências estão instaladas:
   ```bash
   poetry show
   ```

2. Limpe o cache do Hugging Face (modelos baixados):
   ```bash
   rm -r %USERPROFILE%\.cache\huggingface\hub
   ```

3. Atualize PyTorch:
   ```bash
   pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
