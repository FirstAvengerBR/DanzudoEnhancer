<p align="center">
  <img src="docs/assets/danzudo-enhancer-logo.png" alt="DanzudoEnhancer Logo" width="128" height="128" />
</p>

<h1 align="center">DanzudoEnhancer</h1>

<p align="center">
  <strong>Estúdio Desktop de Restauração, Ampliação (Upscale), Desembaçamento e Interpolação de Fotos e Vídeos com IA</strong><br/>
  Desenvolvido em C# (.NET 10) + Avalonia UI 12 • Worker PyTorch CUDA + Spandrel • ONNX DirectML • FFmpeg NVENC
</p>

<p align="center">
  <img src="https://img.shields.io/badge/.NET-10.0-512BD4?style=flat-square" alt=".NET 10" />
  <img src="https://img.shields.io/badge/Avalonia%20UI-12.1-0078D7?style=flat-square" alt="Avalonia UI 12" />
  <img src="https://img.shields.io/badge/CUDA-PyTorch%20%2B%20Spandrel-76B900?style=flat-square" alt="CUDA PyTorch Spandrel" />
  <img src="https://img.shields.io/badge/Idioma-PT--BR-009C3B?style=flat-square" alt="PT-BR" />
  <img src="https://img.shields.io/badge/Licen%C3%A7a-MIT-blue?style=flat-square" alt="Licença MIT" />
</p>

---

**DanzudoEnhancer** é um aplicativo desktop local para Windows focado em alta fidelidade visual e desempenho em GPU, otimizado para placas **NVIDIA GeForce RTX (incluindo série RTX 50 Blackwell — `sm_120`, BF16/FP8 e NVENC 9ª geração)** e compatível com GPUs DirectML/Vulkan.

Com interface **100% em Português do Brasil (PT-BR)**, oferece visualização interativa em 5 modos, telemetria NVML ao vivo, fila de lote, timeline de vídeo, pipeline de vídeo **streaming zero-disk**, suporte dedicado a **PNGs transparentes (RGBA Neural com pre-bleed anti-halo)** e **Central de Modelos** com download em 1 clique e extração automática de pacotes `.zip`.

---

## Principais Recursos

### 1. Estúdio Profissional Avalonia 12 (PT-BR)
- **Visualizador interativo com 5 modos de comparação**:
  1. **Divisão Interativa (`1`)**: Linha divisória em escala fixa 1:1 (nunca distorce com zoom).
  2. **Lado a Lado Sincronizado (`2`)**: Original e Aprimorado com zoom e pan sincronizados.
  3. **Único + Espaço (`3`)**: Visualização limpa; segure `Espaço` para comparar com o original.
  4. **Mapa de Diferença 4X (`4`)**: Mapa de calor destacando as diferenças reais aplicadas.
  5. **Mapa de Profundidade (`5`)**: Visualização colorizada (Inferno) do Depth Anything V2.
- **Navegação fluida**: Zoom centrado no cursor, duplo-clique para alternar `Ajustar ↔ 100%` e duplo-clique em qualquer slider para restaurar o valor padrão.
- **Fila de Lote Visível**: Arraste múltiplos arquivos ou pastas inteiras (ou use **Abrir Pasta (Lote)**); cada item mantém seu snapshot de parâmetros, com **Aplicar a Todos**, **Pausar/Retomar**, **Retentar Falhos** e **Abrir no Explorer**.
- **Timeline Interativa de Vídeo**: Navegação quadro a quadro (`<` / `>`), scrubber instantâneo, marcadores **Trim In (`I`) / Trim Out (`O`)** e renderização de **Prévia 2s / 5s**.
- **Produtividade**: Desfazer/Refazer (`Ctrl+Z` / `Ctrl+Y`), Predefinições Personalizadas em JSON com destaque de preset ativo, Configurações persistidas (`settings.json`) com templates de nomeação (`{name}`, `{scale}`, `{model}`, `{codec}`, `{date}`) e **Telemetria NVML ao vivo** (VRAM, temperatura e uso de GPU).

### 2. Arquitetura Multi-Backend de IA
- **Worker Persistente PyTorch CUDA + Spandrel (`spandrel_worker.py`)**:
  - Executa em `.venv` isolada comunicando via **Windows Named Shared Memory (`MemoryMappedFile` ↔ `mmap`)** com zero arquivos temporários em disco.
  - Cache LRU residente na VRAM respeitando orçamento configurável, precisão automática **BF16 / FP16** com verificação `isfinite` e fallback automático para FP32, padding múltiplo de 16 para Transformers (`DAT2`/`FDAT`/`HAT-L`), tiling adaptativo (passe único sem emendas até `1024 px`, `tile 512 + overlap 32` acima de `1024 px` e retry automático em caso de OOM).
  - **Pipeline RGBA Neural (Ilustrações 2D / Sprites PNG)**: pre-bleed RGB para pixels transparentes (elimina halos escuros nas bordas), recorte de bounding box opaca alinhado a `64 px`, upscale neural dedicado do canal alfa (`FDAT-M`) e supersampling `4X → 2X` via Lanczos.
- **ONNX Runtime DirectML (`OnnxDirectMlEngine`)**: Inferência nativa em C# para **Depth Anything V2** e **RMBG 1.4**.
- **NCNN Vulkan Fallback**: Suporte opcional para execução portátil de Real-ESRGAN.

### 3. Pipeline Fotográfico Profissional
- **I/O de Alta Fidelidade (`Magick.NET-Q16`, Apache-2.0)**: Preserva canal **Alpha**, perfis **EXIF / ICC / XMP** e exporta em **PNG 8-bit**, **PNG 16-bit**, **JPEG 4:4:4**, **WebP**, **AVIF 10-bit (SVT-AV1)** e **TIFF 16-bit**.
- **Filtros Fotográficos Vetorizados**:
  - **De-Haze**: Dark Channel Prior + Filtro Guiado `O(N)`.
  - **Bokeh Óptico Real (Disco Circular)**: Desfoque em camadas com proteção de oclusão e **Clique para Focar** (`Ctrl+Clique`).
  - **Foco no Sujeito (RMBG 1.4)**: Nitidez seletiva no sujeito com desfoque e dessaturação de fundo.
  - **Restauração Facial Neural**: **YuNet 5-pontos** + alinhamento afim FFHQ 512×512 + **GFPGAN v1.4 CUDA**.
  - **Acabamento & Cor**: Grão Cinematográfico, Nitidez Anti-Halo em luminância, Clareza contínua, Tone Mapping Drago, Balanço de Branco, Vibração com proteção de neutros e Vinheta Óptica.
- **Prévia IA 1:1 (`F5`)**: Processa a região visível do visualizador na resolução nativa real usando o modelo de IA selecionado.

### 4. Pipeline de Vídeo Streaming Zero-Disk (NVDEC → GPU → NVENC)
- **Zero GB de temporários no SSD**: Decodificação NVDEC → canais limitados com `ArrayPool<byte>` (`< 160 MB` de RAM mesmo em 4K) → codificação direta com mux de áudio original na mesma passagem.
- **RIFE v4.26 PyTorch CUDA (`rife_module.py`)**: Interpolação neural com timesteps fracionários arbitrários (`24→60 FPS`, `30→60 FPS`, `30→120 FPS`) e modo UHD 4K.
- **Proteção Anti-Ghosting e Anti-Flicker**: `SceneCutDetector` evita artefatos em cortes secos e `TemporalFilterState` suaviza variações de iluminação entre quadros.
- **Codificadores suportados**: `hevc_nvenc` (10-bit), `av1_nvenc` (10-bit UHQ), `hevc_nvenc_422` (4:2:2 10-bit Blackwell), `h264_nvenc`, `prores_ks` (Apple ProRes 422 HQ 10-bit `.mov`), `libsvtav1`, `libx265` e `libx264`.

---

## Catálogo de Modelos (19 Modelos — Download em 1 Clique)

Nenhum peso de IA é incluído neste repositório. Todos os modelos são baixados diretamente dos repositórios oficiais de seus autores pela janela **Modelos** do aplicativo (com retomada HTTP 206, extração automática de `.zip` e verificação SHA-256).

> Consulte [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) para links oficiais e detalhes completos de atribuição e licenciamento.

| Modelo | Arquitetura | Categoria | Tamanho | Licença do Autor |
| :--- | :--- | :--- | :---: | :---: |
| **UltraSharp V2** | RealPLKSR | Ampliação 2X / 4X (Fotos) | ~133 MB | CC-BY-NC-SA-4.0 |
| **Nomos8k HAT-L** | HAT-L | Ampliação 2X / 4X (Máx. Fidelidade) | ~158 MB | CC-BY-4.0 |
| **Nomos8k DAT** | DAT | Ampliação 2X / 4X (Microtextura) | ~147 MB | CC-BY-4.0 |
| **Nomos WebPhoto RealPLKSR** | RealPLKSR | Ampliação 2X / 4X (Realismo) | ~64 MB | CC-BY-4.0 |
| **ClearReality SPAN** | SPAN | Ampliação 2X / 4X (Vídeos/Lote) | ~2 MB | CC-BY-NC-SA-4.0 |
| **4x-UltraSharp Clássico** | ESRGAN | Ampliação 2X / 4X | ~67 MB | CC-BY-NC-SA-4.0 |
| **Real-ESRGAN x4+** | ESRGAN | Ampliação 2X / 4X (Geral) | ~67 MB | BSD-3-Clause |
| **IllustrationJaNai V3 DAT2** | DAT2 | Ampliação 2X / 4X (Ilustração 2D HD) | ~133 MB | CC-BY-NC-SA-4.0 *(NC)* |
| **IllustrationJaNai V3 FDAT-M** | FDAT | Alfa Neural / Rápido 4X (Ilustração 2D) | ~15 MB | CC-BY-NC-SA-4.0 *(NC)* |
| **IllustrationJaNai V3 FDAT-XL** | FDAT | Ampliação 2X / 4X Rápido HD (Ilustração) | ~88 MB | CC-BY-NC-SA-4.0 *(NC)* |
| **IllustrationJaNai V3 FDAT-M 2X** | FDAT | Ampliação 2X Ultrarrápida (Ilustração) | ~15 MB | CC-BY-NC-SA-4.0 *(NC)* |
| **Real-ESRGAN x4+ Anime** | ESRGAN | Ampliação 2X / 4X (Anime/Arte) | ~18 MB | BSD-3-Clause |
| **SCUNet Real Denoise** | SCUNet | Restauração 1X (Sem Redimensionar) | ~72 MB | Apache-2.0 |
| **GFPGAN v1.4** | GFPGAN | Restauração Facial IA | ~348 MB | Apache-2.0 |
| **YuNet 5-Pontos** | YuNet ONNX | Detector Facial 5 Marcos | ~0,3 MB | MIT |
| **Depth Anything V2 Small** | DepthAnythingV2 | Mapa de Profundidade / Bokeh | ~99 MB | Apache-2.0 |
| **RMBG 1.4** | RMBG-1.4 ONNX | Segmentação de Sujeito | ~176 MB | BRIA Non-Commercial *(NC)* |
| **RIFE v4.26** | IFNet HDv3 CUDA | Interpolação 60 / 120 FPS | ~24 MB | MIT |
| **SeedVR2 3B FP8** | Diffusion VSR FP8 | Restauração Generativa (12 GB VRAM) | ~3,2 GB | Apache-2.0 |

---

## Atalhos de Teclado

| Atalho | Ação |
| :--- | :--- |
| `Ctrl + O` | Abrir fotos ou vídeos (seleção múltipla) |
| `Espaço` (segurar) | Visualizar imagem original sem filtros |
| `1` / `2` / `3` / `4` / `5` | Alternar modos: Divisão, Lado a Lado, Único, Diferença, Profundidade |
| `F5` | Executar Prévia IA 1:1 na região visível |
| `Ctrl + Z` / `Ctrl + Y` | Desfazer / Refazer alteração de parâmetros |
| `I` / `O` | Marcar Início (Trim In) / Fim (Trim Out) no quadro atual do vídeo |
| `0` ou `F` | Ajustar imagem à janela |
| `Ctrl + 1` | Zoom 100% (escala real 1:1) |
| `Ctrl + Clique` na foto | Definir plano de foco do Bokeh Óptico |
| `Duplo-Clique` em slider | Restaurar o controle para o valor padrão |
| `Esc` | Cancelar processamento ativo ou sair do modo Escolher Foco |

---

## Como Instalar, Compilar e Executar

### Pré-requisitos
- **Windows 10 / 11 (64-bit)**
- **.NET 10 Desktop Runtime (x64)** para usar a Release pronta (ou **.NET 10 SDK** para compilar do código-fonte)
- **Python 3.11 / 3.12** (para o worker CUDA PyTorch + Spandrel)
- **FFmpeg + FFprobe** disponíveis no `PATH` (necessário para vídeo, timeline e exportação AVIF)
- **GPU NVIDIA RTX** (recomendado 8–12 GB+ VRAM) com driver atualizado

### Instalando o FFmpeg (1 comando no Windows)

O FFmpeg não é redistribuído junto ao aplicativo; instale-o facilmente pelo `winget`:

```powershell
winget install Gyan.FFmpeg
```

*(Alternativa manual: baixe um build oficial em https://www.gyan.dev/ffmpeg/builds/, extraia e adicione a pasta `bin\` ao `PATH` do Windows. Feche e reabra o terminal/app após instalar.)*

### Usando a Release Pronta (`.zip` do GitHub Releases)

1. Baixe e extraia `DanzudoEnhancer-win-x64.zip` na pasta de sua preferência (ex.: `C:\DanzudoEnhancer`).
2. Instale o **.NET 10 Desktop Runtime (x64)** e o **FFmpeg** (`winget install Gyan.FFmpeg`), caso ainda não tenha.
3. Execute **`setup_python_venv.bat`** dentro da pasta extraída para configurar o ambiente Python CUDA isolado em `.venv` *(padrão `cu130` para RTX série 50; para RTX 20/30/40 use `setup_python_venv.bat cu126`)*.
4. Abra **`DanzudoEnhancer.exe`**, clique em **Modelos** no topo e baixe com 1 clique os modelos desejados.

### Compilando a partir do Código-Fonte

```powershell
# 1. Configurar ambiente virtual Python CUDA (.venv)
#    Padrao: CUDA 13.0 (RTX serie 50). Para RTX 20/30/40 use: .\setup_python_venv.bat cu126
.\setup_python_venv.bat

# 2. Compilar o executavel Release limpo (sem .pdb) e gerar dist\DanzudoEnhancer-win-x64.zip
.\compilar_release.bat

# 3. Abrir o aplicativo instantaneamente (sem recompilar)
.\executar_app.bat
```

### Comandos .NET (Desenvolvimento e Testes)

```powershell
# Compilar solução (Release)
dotnet build DanzudoEnhancerV2.slnx -c Release

# Executar toda a suíte de testes (50 testes unitários e de integração CUDA/FFmpeg/UI)
dotnet test DanzudoEnhancerV2.slnx --verbosity normal
```

---

## Estrutura do Projeto

```text
├── docs/assets/                    # Logo do projeto para documentação
├── src/
│   ├── DanzudoEnhancer.Core/
│   │   ├── Configuration/          # AssetPaths, AppSettings, SettingsService, OutputPathResolver
│   │   ├── Diagnostics/            # NvmlMonitor, HardwareDetector, LoggerService, ImageQualityMetrics
│   │   ├── Filters/                # DeHazeFilter, DepthDofFilter, SubjectFocusFilter, PhotographicFilters, TemporalFilterState
│   │   ├── Inference/              # SpandrelCudaEngine, OnnxDirectMlEngine, InferenceRouter, ModelCatalog, ModelManagerService
│   │   │   └── SpandrelWorker/     # spandrel_worker.py, rife_module.py, diffusion_vsr_module.py
│   │   ├── Media/                  # FFmpegService, ImageIoService (Magick.NET 16-bit), PooledVideoFrame, SceneCutDetector
│   │   ├── Models/                 # JobItem, ParameterSnapshot, UndoRedoStack, Image/VideoProcessingOptions
│   │   ├── Pipelines/              # ImagePipeline (ROI 1:1 + RGBA Neural) e VideoPipeline (Streaming Zero-Disk)
│   │   └── Presets/                # PresetCatalog (PT-BR) e UserPresetStore (JSON)
│   │
│   └── DanzudoEnhancer.UI/
│       ├── Assets/                 # danzudo-enhancer.ico, danzudo-enhancer.png
│       ├── Controls/               # ComparisonCanvas (5 modos + divisor 1:1)
│       ├── Helpers/                # BitmapConversionHelper, SliderResetHelper, UiThreadHelper
│       ├── Styles/                 # Design System (Tokens.axaml, Icons.axaml, Controls.axaml)
│       ├── ViewModels/             # MainViewModel + 8 ViewModels modulares
│       └── Views/                  # MainWindow, ModelManagerWindow, SettingsWindow
│
├── tests/DanzudoEnhancer.Tests/    # 50 testes automatizados
├── LICENSE                         # Licença MIT (código-fonte do aplicativo)
├── THIRD_PARTY_NOTICES.md          # Créditos e licenças de bibliotecas e modelos de IA
├── requirements.txt                # Dependências Python do worker CUDA
├── setup_python_venv.bat           # Instalador automático do ambiente .venv CUDA
├── compilar_release.bat            # Publica dist\DanzudoEnhancer\DanzudoEnhancer.exe
└── executar_app.bat                # Inicializador instantâneo do aplicativo
```

---

## Licença e Créditos

- O código-fonte do **DanzudoEnhancer** está licenciado sob a **[Licença MIT](LICENSE)**.
- Os modelos de IA baixados pelo aplicativo e as bibliotecas de terceiros permanecem sob as licenças de seus respectivos autores — veja todos os créditos, links e avisos de uso não comercial em **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
- Projeto independente, sem afiliação com NVIDIA, Apple, Topaz Labs ou Blackmagic Design.
