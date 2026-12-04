# AI Runtime Manager

## Architecture
![Architecture](./docs/assets/architecture.svg)

## My Hardware

### ThinkPad E16 Gen 1

| Specification | Details |
|---|---|
| OS | Kubuntu 26.04 |
| Processor | AMD Ryzen 5 7530U |
| Arch | Zen 3 · Barcelo-R |
| Cores / Threads | 6 / 12 |
| GPU | Radeon Vega 7 |
| RAM | 16GB DDR4 |
| Primary backend | Vulkan / CPU |

### Yoga Pro 7i

| Specification | Details |
|---|---|
| OS | Windows 11 |
| Processor | Intel Core Ultra 7 255H |
| Arch | Arrow Lake-H |
| Cores / Threads | 16 / 16 |
| GPU | Intel Arc 140T |
| RAM | 32GB LPDDR5X |
| Primary backend | Vulkan / SYCL |

## Runtime Compatibility Matrix

| Technology | ThinkPad AMD | Yoga Intel |
|---|---|---|
| llama.cpp CPU | Supported | Supported |
| llama.cpp Vulkan | Supported | Tested |
| llama.cpp SYCL | Not a priority | Supported backend |
| llama.cpp ROCm | Not officially supported on this iGPU | N/A |
| Ollama | CPU / Vulkan to test | CPU / Vulkan |
| OpenVINO CPU | Detect and test | Supported |
| OpenVINO GPU | Not supported on Radeon | Supported |
| OpenVINO NPU | No NPU | Supported with drivers |
| PyTorch CPU | Supported | Supported |
| PyTorch XPU | N/A | Supported with drivers |
| PyTorch ROCm | Not officially supported on this iGPU | N/A |
| Qdrant | Supported | Supported |
| SGLang | Experimental / remote | Experimental / remote |
| vLLM | CPU / remote experiments | XPU / remote experiments |

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React + TypeScript + Vite |
| Styling | Tailwind CSS |
| Backend | Python 3.12 + FastAPI |
| Python management | uv |
| Hardware discovery | psutil + native OS utilities |
| Process management | asyncio subprocess + psutil |
| Configuration | TOML + Pydantic |
| Local database | SQLite |
| Vector database | Qdrant, optional |
| Real-time streaming | SSE / WebSocket |
| Model downloads | Hugging Face Hub |
| Testing | pytest + Vitest |
| CI/CD | GitHub Actions |
| Future native hardware layer | Rust |
| Future desktop application | Tauri |

## Platform Dir Mgmt

| Data | Linux | Windows |
|---|---|---|
| Configuration | ~/.config/ai-runtime/ | %LOCALAPPDATA%\ai-runtime\config\ |
| Installed runtimes | ~/.local/share/ai-runtime/runtimes/ | %LOCALAPPDATA%\ai-runtime\runtimes\ |
| Cache | ~/.cache/ai-runtime/ | %LOCALAPPDATA%\ai-runtime\cache\ |
| Logs and state | ~/.local/state/ai-runtime/ | %LOCALAPPDATA%\ai-runtime\state\ |
| Model storage | User configurable | User configurable |

## Information to collect

| Category | Information |
|---|---|
| Operating system | OS, distribution, version, kernel, architecture |
| CPU | Vendor, model, family, stepping, microarchitecture |
| CPU topology | Physical cores, logical threads, P/E cores when available |
| CPU instructions | AVX, AVX2, AVX-512, FMA, VNNI, AMX |
| CPU cache | L1, L2, L3 |
| RAM | Total, available, memory type and speed when exposed |
| GPU | Vendor, model, architecture, PCI identifier |
| GPU memory | Dedicated, shared, budget, available |
| GPU capabilities | Vulkan, FP16, BF16, cooperative matrix support |
| Compute APIs | CUDA, ROCm, SYCL, OpenCL, Level Zero |
| NPU | Presence, drivers, supported inference plugins |
| Storage | Available capacity, model storage location |
| Power | Battery, plugged-in status, performance profile |
| Thermal | CPU/GPU temperatures when available |
| Software | Installed engines, versions and driver information |

## Hardware discovery tools

| Information | Linux | Windows |
|---|---|---|
| General hardware | psutil | psutil |
| CPU | `lscpu -J` | CIM / CPUID |
| GPU identity | `lspci -nn` | CIM / DXGI |
| CPU instructions | `/proc/cpuinfo` / CPUID | CPUID |
| Vulkan | `vulkaninfo` | `vulkaninfo` |
| GPU memory | Vulkan / sysfs | Vulkan / DXGI |
| NVIDIA | `nvidia-smi` / NVML | `nvidia-smi` / NVML |
| AMD | sysfs / AMD SMI | Supported vendor APIs |
| Intel | Level Zero / runtime probes | Level Zero / runtime probes |
| OpenVINO | `Core().available_devices` | `Core().available_devices` |
| PyTorch | Runtime device checks | Runtime device checks |
| llama.cpp | `--list-devices` | `--list-devices` |

## Optimization Metrics

| Metric | Why it matters |
|---|---|
| Prefill tokens/s | Document processing and RAG |
| Decode tokens/s | Chat responsiveness |
| Time to first token | User experience |
| Peak RAM | Prevent OOM and paging |
| GPU memory pressure | Large-model stability |
| Power consumption | Battery life |
| Temperature | Sustained performance |
| Concurrent throughput | Production serving |
| Output correctness | Quantization and runtime reliability |

## UV Environment Variables

| Environment variable | Value |
|---|---|
| `UV_UNMANAGED_INSTALL` | `.runtime/uv` |
| `UV_PYTHON_INSTALL_DIR` | `.runtime/python` |
| `UV_CACHE_DIR` | `.cache/uv` |
| `UV_PROJECT_ENVIRONMENT` | `.venv` |
| `UV_PYTHON_PREFERENCE` | `only-managed` |
| `UV_PYTHON_INSTALL_BIN` | `0` |
| `UV_NO_MODIFY_PATH` | `1` |


## Getting Started

### Linux

- `chmod +x scripts/bootstrap.sh`
- `bash ./scripts/bootstrap.sh`

### Windows

- `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1`

- Verify: `& $Uv --version`

- `& $Uv run --locked python -c "import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix)"`
- `& $Uv run --locked ai-runtime`


### HuggingFace config

- `source scripts/env.sh`
- Login: `"$UV" run --locked hf auth login`
- Verify: `"$UV" run --locked hf auth whoami`
- Change acc: `"$UV" run --locked hf auth login --force`
- Logout: `"$UV" run --locked hf auth logout`

### Config Mgmt

- View - `"$UV" run --locked ai-runtime-config show`
- Change - `"$UV" run --locked ai-runtime-config set-models-dir /home/sam/my-location/models`
- Restore Defaults - `"$UV" run --locked ai-runtime-config reset`
- Manually Edit - `nano .config/settings.json`