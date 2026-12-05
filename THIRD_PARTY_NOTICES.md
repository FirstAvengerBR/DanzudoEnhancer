# Avisos de Terceiros e Licenças (Third-Party Notices)

O código-fonte do **DanzudoEnhancer** é distribuído sob a licença **MIT** (veja [`LICENSE`](LICENSE)).

> **Aviso Importante sobre Modelos de IA e Ferramentas Externas**
>
> Este repositório **não inclui nem redistribui** pesos de modelos de Inteligência Artificial (`.safetensors`, `.pth`, `.onnx`, `.pkl`) nem binários do FFmpeg. Os modelos listados na **Central de Modelos** do aplicativo são baixados diretamente dos repositórios oficiais de seus respectivos autores sob demanda do usuário e permanecem sujeitos às suas próprias licenças originais — **incluindo restrições de uso não comercial (Non-Commercial)** em alguns modelos.
>
> Antes de utilizar qualquer modelo em contexto comercial, consulte a licença específica do modelo abaixo.

---

## 1. Bibliotecas .NET / C# (NuGet)

| Pacote | Licença | Origem |
| :--- | :---: | :--- |
| **Avalonia UI** (`Avalonia`, `Avalonia.Desktop`, `Avalonia.Themes.Fluent`, `Avalonia.Fonts.Inter`) | MIT | https://github.com/AvaloniaUI/Avalonia |
| **CommunityToolkit.Mvvm** | MIT | https://github.com/CommunityToolkit/dotnet |
| **Microsoft.Extensions.DependencyInjection** | MIT | https://github.com/dotnet/runtime |
| **Magick.NET-Q16-AnyCPU** | Apache-2.0 | https://github.com/dlemstra/Magick.NET |
| **Microsoft.ML.OnnxRuntime.DirectML** | MIT | https://github.com/microsoft/onnxruntime |
| **OpenCvSharp4 / OpenCvSharp4.Windows** | Apache-2.0 | https://github.com/shimat/opencvsharp |
| **xUnit** (somente testes) | Apache-2.0 | https://github.com/xunit/xunit |

---

## 2. Bibliotecas Python (Worker CUDA — instaladas localmente pelo usuário)

| Pacote | Licença | Origem |
| :--- | :---: | :--- |
| **PyTorch** | BSD-3-Clause | https://github.com/pytorch/pytorch |
| **Spandrel** | MIT | https://github.com/chaiNNer-org/spandrel |
| **opencv-python-headless** | Apache-2.0 | https://github.com/opencv/opencv-python |
| **NumPy** | BSD-3-Clause | https://github.com/numpy/numpy |
| **Safetensors** | Apache-2.0 | https://github.com/huggingface/safetensors |
| **Pillow** | MIT-CMU | https://github.com/python-pillow/Pillow |

---

## 3. Ferramentas Externas (Pré-requisito no `PATH`, não distribuídas)

| Ferramenta | Licença | Observação |
| :--- | :---: | :--- |
| **FFmpeg / FFprobe** | LGPL-2.1+ / GPL-2.0+ (conforme build instalado pelo usuário) | Invocado externamente via processo/CLI pelo `PATH` do sistema. Não é empacotado nem redistribuído neste repositório. |

---

## 4. Modelos de IA no Catálogo (Baixados dos Repositórios Oficiais dos Autores)

| Modelo no Catálogo | Autor / Projeto | Licença do Modelo | Link Oficial |
| :--- | :--- | :---: | :--- |
| **IllustrationJaNai V3 DAT2** (`4x_IllustrationJaNai_V3denoise_DAT2_27k_bf16`) | `the-database` (MangaJaNai v3.0.0) | **CC-BY-NC-SA-4.0** *(Não Comercial)* | https://github.com/the-database/MangaJaNai/releases/tag/3.0.0 |
| **IllustrationJaNai V3 FDAT-M** (`4x_IllustrationJaNai_V3denoise_FDAT_M_47k_fp16`) | `the-database` (MangaJaNai v3.0.0) | **CC-BY-NC-SA-4.0** *(Não Comercial)* | https://github.com/the-database/MangaJaNai/releases/tag/3.0.0 |
| **IllustrationJaNai V3 FDAT-XL** (`4x_IllustrationJaNai_V3denoise_FDAT_XL_32k_bf16`) | `the-database` (MangaJaNai v3.0.0) | **CC-BY-NC-SA-4.0** *(Não Comercial)* | https://github.com/the-database/MangaJaNai/releases/tag/3.0.0 |
| **IllustrationJaNai V3 FDAT-M 2X** (`2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16`) | `the-database` (MangaJaNai v3.0.0) | **CC-BY-NC-SA-4.0** *(Não Comercial)* | https://github.com/the-database/MangaJaNai/releases/tag/3.0.0 |
| **UltraSharp V2** (`4x-UltraSharpV2.safetensors`) | `Kim2091` | **CC-BY-NC-SA-4.0** *(verifique o card oficial)* | https://huggingface.co/Kim2091/UltraSharpV2 |
| **4x-UltraSharp Clássico** (`4x-UltraSharp.safetensors`) | `Kim2091` | **CC-BY-NC-SA-4.0** *(verifique o card oficial)* | https://huggingface.co/Kim2091/UltraSharp |
| **ClearReality SPAN** (`4x-ClearRealityV1.pth`) | `Kim2091` | **CC-BY-NC-SA-4.0** *(verifique o card oficial)* | https://huggingface.co/Kim2091/ClearRealityV1 |
| **Nomos8k HAT-L** (`4xNomos8kHAT-L_otf.safetensors`) | `Phips` (OpenModelDB) | **CC-BY-4.0** | https://huggingface.co/Phips/4xNomos8kHAT-L_otf |
| **Nomos8k DAT** (`4xNomos8kDAT.safetensors`) | `Phips` (OpenModelDB) | **CC-BY-4.0** | https://huggingface.co/Phips/4xNomos8kDAT |
| **Nomos WebPhoto RealPLKSR** (`4xNomosWebPhoto_RealPLKSR.safetensors`) | `Phips` (OpenModelDB) | **CC-BY-4.0** | https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR |
| **Real-ESRGAN x4+** (`RealESRGAN_x4plus.pth`) | `xinntao` (Real-ESRGAN) | **BSD-3-Clause** | https://github.com/xinntao/Real-ESRGAN |
| **Real-ESRGAN x4+ Anime** (`RealESRGAN_x4plus_anime_6B.pth`) | `xinntao` (Real-ESRGAN) | **BSD-3-Clause** | https://github.com/xinntao/Real-ESRGAN |
| **SCUNet Real Denoise** (`scunet_color_real_gan.pth`) | `cszn` (KAIR / SCUNet) | **Apache-2.0** | https://github.com/cszn/KAIR |
| **GFPGAN v1.4** (`GFPGANv1.4.pth`) | `TencentARC` (GFPGAN) | **Apache-2.0** *(código; verifique termos dos pesos)* | https://github.com/TencentARC/GFPGAN |
| **YuNet 5-Pontos** (`face_detection_yunet_2023mar.onnx`) | OpenCV Zoo (`opencv/opencv_zoo`) | **MIT** | https://github.com/opencv/opencv_zoo |
| **Depth Anything V2 Small** (`depth_anything_v2_vits.onnx`) | Depth Anything / `onnx-community` | **Apache-2.0** | https://huggingface.co/onnx-community/depth-anything-v2-small |
| **RMBG 1.4** (`rmbg_1_4.onnx`) | `briaai` (BRIA AI) | **BRIA Non-Commercial** *(Não Comercial)* | https://huggingface.co/briaai/RMBG-1.4 |
| **RIFE v4.26** (`flownet_v4.26.pkl`) | Megvii Research / `HolyWu` (`vs-rife`) | **MIT** | https://github.com/HolyWu/vs-rife |
| **SeedVR2 3B FP8** (`seedvr2_ema_3b_fp8_e4m3fn.safetensors`) | ByteDance-Seed / `AEmotionStudio` | **Apache-2.0** | https://huggingface.co/AEmotionStudio/SeedVR2-models |

---

## 5. Marcas Registradas

Todas as marcas mencionadas de forma descritiva na documentação (como NVIDIA, GeForce, RTX, CUDA, Apple ProRes, Topaz, DaVinci Resolve, Windows) pertencem aos seus respectivos proprietários. O **DanzudoEnhancer** é um projeto independente e não possui afiliação ou endosso de nenhuma dessas empresas.
