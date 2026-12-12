<a id="desktop-client-and-python-environment"></a>

# 桌面客户端和 Python 环境

[English](../../../desktop.md) · 简体中文 · [日本語](../../ja/docs/desktop.md) · [한국어](../../ko/docs/desktop.md)

ACE Music 的桌面客户端、CLI、服务和推理代码都在同一个仓库中。Tauri 2 客户端打开本地 Rust 服务提供的现有网页。桌面端、浏览器和 CLI 共用网页、HTTP API、队列、歌曲状态和模型参数。

本页介绍安装、Python 环境和客户端构建。应用的使用方法见[应用指南](APP.md)。

<a id="first-launch"></a>

## 首次启动

安装适用于你所用平台的原生桌面应用或 CLI。桌面端会先检查本地是否已有服务在运行。如果有，就直接连接，无需安装环境或再加载一套模型。

首次启动时，桌面端会先显示设置步骤，再开始其他操作：

1. **这台电脑**：显示显卡、显存和系统内存，检测过程无需 Python。
2. **运行方式**：显示为这块显卡选择的配置，包括语言模型精度、流式或分阶段生成，以及节省显存的开关。如果配置尚未在相同显存容量的显卡上运行过，会显示提示。在 Apple 芯片上，只需选择流式或分阶段。点击“自己选择”可展开选项；修改后的选项会保存为自定义配置，点击“恢复推荐配置”可取消自定义。
3. **模型文件**：选择存放 `lm`（或 `lm-int8`、`lm-int4`、`lm-fp8`、`lm-mxfp8`）、`dit` 和 `decoder` 的文件夹；Apple 芯片上则是 `lm`、`drafter`、`dit` 和 `decoder`。页面会显示找到的模型；如果所选精度的模型未安装，还会说明将改为加载哪个版本。同一步骤中的**下载模型**会从 Hugging Face 或 ModelScope 下载所选配置需要加载的模型，存入该文件夹；未选择文件夹时会使用默认文件夹。下载前会显示文件大小，下载可停止，并能从停止处继续。私有仓库需要访问令牌，令牌仅用于本次下载，不会保存。

点击“开始”会将选项保存到 `settings.json`（`models`、`launch`、`onboarded`），并按这些选项启动服务；服务应用选项的方式见[服务指南](../skills/acemusic/references/service.md#launch-configuration-chosen-for-the-gpu)。以后启动时会直接进入服务。第四步**启动**会显示环境准备和服务启动的耗时与日志。

之后，无论使用桌面端还是浏览器，都可以从音乐页面顶部的**设置**修改这些选项：模型运行方式、模型文件夹和音频文件夹会一并保存，服务随后按新设置重启。应用菜单中的**设置…**可重新打开设置步骤；应用选项时会停止正在运行的服务，再按新选项启动。设置步骤和应用菜单默认跟随系统语言；在设置步骤右上角的语言菜单里切换，两者会一起改变，并记住你的选择。音乐页面会以这里选的语言打开；页面自己的语言菜单只改变页面。

需要启动本地服务时，原生程序会准备 Python 运行环境：

1. 在 PATH 或 `~/.local/bin` 中查找 uv 0.13.12 或更新版本。
2. 如果没有兼容的 uv，就使用 Astral 安装程序为应用单独安装 uv 0.13.12。这不会修改 shell 配置文件、PATH 或已有的 uv 安装。
3. 使用 uv 安装由其管理的 Python 3.13，并按 `uv.lock` 安装对应平台的依赖。
4. 验证软件包能否导入，将环境标记为就绪，然后启动服务。

首次准备环境时会下载 Python 和依赖。后续启动会复用已验证的环境。如果准备失败，会显示底层命令的输出，并允许重试。两个客户端同时准备同一运行环境时，会共用一个安装锁。

如果安装已完成，但 `ready` 标记未保存，程序会先检查已有的解释器：执行器及其核心依赖能否导入，后端软件包是否已安装。可用的环境会被标记为就绪并直接复用，无需运行 uv；不完整的环境则会通过正常安装流程修复。

第 3 步安装的是 NVIDIA CUDA 依赖集，因此程序会先检查检测到的 GPU。如果是 AMD Radeon，就会在下载任何内容之前停止：Windows/Linux 的锁定依赖解析结果中既不包含 ROCm PyTorch，也不包含 Python 3.14 构建版本，而且 Windows 上完全没有 vLLM 构建版本。提示会列出 `ACEMUSIC_PYTHON` 和对应平台可用的运行方式：Linux 使用 ROCm vLLM 构建版本，Windows 使用 `--lm-backend nanovllm`（图捕获运行时上的语言模型），两者的 DiT 和解码器均运行在 ROCm 版 PyTorch 上。手动准备好环境后（Windows 步骤见[在 Windows 上使用 AMD GPU](INSTALL.md#amd-gpu-on-windows)；Linux 使用 `uv pip install` 安装 ROCm vLLM wheel），将 `ACEMUSIC_PYTHON` 设为该环境的解释器，两个客户端就会完全跳过环境准备并使用它：`service start` 会将此变量传给模型进程，从设置了该变量的 shell 启动桌面程序时，也会继承相同的选择。`acemusic setup` 本身仍会提示拒绝安装，因为它只负责准备托管环境。

桌面端会持续显示环境准备过程的输出，直到服务可用，再打开正常的音乐页面。该页面显示模型加载、预热和目录设置。环境准备不会下载模型权重；模型权重由设置步骤和 `acemusic download` 下载。仍需安装 GPU 驱动，并具备足够的内存和受支持的操作系统。

| 自动准备环境 | 依赖 |
| --- | --- |
| 搭载 Apple 芯片的 macOS | MLX 可选依赖组 |
| 配备 NVIDIA GPU 的 Windows x64 | vLLM 可选依赖组，Windows Python 3.13/CUDA 13 软件包源 |
| 配备 NVIDIA GPU 的 Linux x64 | PyTorch 和 vLLM 可选依赖组 |
| 配备 AMD GPU 的 Linux x64 | 按设计拒绝自动安装：在你自己的环境中安装 ROCm vLLM wheel，并设置 `ACEMUSIC_PYTHON`；语言模型随后使用 `--lm-backend vllm` 运行 |
| 配备 AMD GPU 的 Windows x64 | 按设计拒绝自动安装：准备 ROCm 环境并设置 `ACEMUSIC_PYTHON`（[在 Windows 上使用 AMD GPU](INSTALL.md#amd-gpu-on-windows)）；语言模型随后使用 `--lm-backend nanovllm` 运行 |

如需在 Linux 上使用 ROCm、混合使用 MLX/PyTorch，或使用 C++，请按[后端指南](../acemusic/backend/README.md)操作，并显式设置 `ACEMUSIC_PYTHON`。自动准备环境会保留现有的依赖版本和默认后端选择，不会转换权重或选择新模型。可选的 MIDI/MusicXML 转换器和 SheetSage2 仍需按各自文档安装。

<a id="terminal-use"></a>

## 在终端中使用

桌面安装包包含 `acemusic` 可执行文件，与桌面程序放在同一目录。你也可以通过 `install.sh` 或 `install.ps1` 单独安装它。桌面安装不会修改 shell 的 PATH；你可以用完整路径调用随附的可执行文件，将其目录加入 PATH，或安装独立的 CLI 压缩包。

```sh
acemusic setup                         # prepare dependencies; no models are loaded
acemusic setup --json                  # {"ready": true, "python": "..."}
acemusic service start --models /path/to/models
acemusic run "Warm jazz piano" -o piano.flac
acemusic service stop
```

`src/tools/setup_runtime.sh` 和 `src/tools/setup_runtime.ps1` 调用的也是同一条环境准备命令。如果可执行文件不在 PATH 中，请设置 `ACEMUSIC_BIN`。`ps`、内置示例、停止服务以及连接已运行的服务，都不会触发环境准备。

GUI 和 CLI 共用一个服务，默认端口为 23765。如果该端口被其他程序占用，就依次选用下一个空闲端口，最高到 23784。服务会将地址写入与 `settings.json` 同目录的 `service.json`，两个客户端都通过该地址找到服务。`ACEMUSIC_HOST` 可指定其他服务地址；桌面端只接受回环地址的 HTTP 源。CLI 连接远程服务的行为保持不变。无论由哪个客户端启动，服务都会在请求之间保留已加载的模型；生成每首歌时，无需重新安装依赖或重新加载已就绪的模型。

<a id="desktop-controls"></a>

## 桌面端操作

- 关闭窗口时，如果服务由当前客户端启动，客户端会停止服务并释放模型占用的内存；如果客户端连接时服务就已在运行（例如由 CLI 启动），则会保留该服务。如果无法停止服务，会显示提示，服务继续运行。
- 启用**关闭时最小化到托盘**后，关闭窗口只会隐藏窗口，客户端和服务继续运行。该选项位于音乐页面的设置中，仅桌面端显示，并以 `close_to_tray` 保存在 `settings.json` 中。
- 托盘图标始终显示。点击图标可显示窗口；菜单包含**显示 ACE Music**、**退出**（规则与未启用托盘选项时关闭窗口相同）、**退出（保持服务运行）**和**停止服务并退出**。
- **关闭客户端（保持服务运行）**会关闭应用，独立运行的服务仍可供 CLI 或浏览器使用。
- **停止服务并退出**会调用现有的正常关闭命令。如果关闭失败，客户端会保持打开并显示错误。
- **重新连接服务**会返回设置界面，重新连接或启动服务。
- 下载音频和乐谱时会使用系统原生的“另存为”对话框。**显示上次保存的文件**可在文件管理器中显示最近一次下载完成的文件。下载失败时会保留已有文件。
- 外部网页链接会在系统浏览器中打开。服务提供的音乐页面不会获得任何原生环境设置权限。

<a id="environment-locations-and-upgrades"></a>

## 更新

客户端启动几秒后会检查是否有新版本；也可以随时手动检查：应用菜单和托盘菜单里的**检查更新…**，或音乐页面“设置 → 更新”中的**立即检查**。它读取最新 GitHub Release 中的 `latest.json`。有新版本时会弹出对话框，提供**安装并重启**、**跳过这个版本**和**以后再说**。安装时会下载本平台的安装包，用 `tauri.conf.json` 中的公钥校验签名，停止由这个客户端启动的服务（别处启动的服务继续运行），然后安装并打开新版本；新版本会像其他升级一样准备自己的 Python 环境。

- **启动时检查新版本**（设置 → 更新，`settings.json` 中的 `check_updates`）可以关闭启动时的检查；菜单项仍然可用。
- 跳过的版本（`skipped_update`）启动时不再提示；从菜单手动检查时仍会提示。
- 请求只是对清单的匿名 GET，不发送这台电脑的任何信息。
- 在浏览器中，音乐页面在服务每次启动后询问一次（`/api/update`），并链接到 Release 页面。终端里的 `acemusic update` 做同样的检查并打印安装命令；命令行不会替换自己。
- Linux 上 AppImage 可以自行更新；`.deb` 和 `.rpm` 通过系统包管理工具更新，需要管理员密码。

### 在本机测试更新

先构建较旧的客户端（调试版 .app），再把版本号改高（`tauri.conf.json`、桌面端 `Cargo.toml` 和 `src/crates/acemusic/Cargo.toml`），用签名私钥构建新版本，在本地提供安装包和清单，然后让旧客户端读取它：

```sh
export TAURI_SIGNING_PRIVATE_KEY="$(cat ~/.tauri/acemusic-updater.key)" TAURI_SIGNING_PRIVATE_KEY_PASSWORD=""
python src/tools/build_desktop.py --bundles app,dmg           # the newer version
mkdir -p /tmp/update && cp src/desktop/src-tauri/target/release/bundle/*/*.sig /tmp/update/
cp src/desktop/src-tauri/target/release/bundle/macos/*.app.tar.gz /tmp/update/
python src/tools/write_update_manifest.py --packages /tmp/update --tag v0.2.0 --repository local/test
# write_update_manifest.py points at GitHub; point the URLs at the local server instead:
sed -i '' 's#https://github.com/local/test/releases/download/v0.2.0/#http://127.0.0.1:8765/#' /tmp/update/latest.json
(cd /tmp/update && for f in *.app.tar.gz; do mv "$f" "${f// /.}"; done; python3 -m http.server 8765) &
# The older client, as a debug .app bundle (built before raising the version):
#   python src/tools/build_desktop.py --debug --bundles app
ACEMUSIC_UPDATE_URL=http://127.0.0.1:8765/latest.json \
  "src/desktop/src-tauri/target/debug/bundle/macos/ACE Music.app/Contents/MacOS/acemusic-desktop"
```

调试版接受 `http://` 清单；正式版要求 HTTPS。

## 环境位置与升级

| 平台 | 运行环境根目录 |
| --- | --- |
| macOS | `~/Library/Application Support/acemusic/runtime` |
| Windows | `%LOCALAPPDATA%/acemusic/runtime` |
| Linux | `$XDG_DATA_HOME/acemusic/runtime`，默认为 `~/.local/share/acemusic/runtime` |

`ACEMUSIC_RUNTIME_DIR` 可覆盖两个客户端使用的上述位置。`ACEMUSIC_UV` 可显式指定已有的 uv 可执行文件；指定的版本不兼容时会报错。

每个原生构建都嵌入与其对应的 Python 源代码和锁定文件，并用这些内容的哈希值命名环境目录。升级客户端时会准备新环境，现有模型进程使用的软件包保持不变。旧环境会保留在磁盘上；停止使用这些环境的服务后，开发者可以删除不再使用的版本目录。歌曲、模型和服务设置仍保留在原有位置。

开发者可以用 `ACEMUSIC_PYTHON` 显式覆盖托管环境的自动准备流程。未设置时，已验证的托管环境优先于 shell 中激活的其他环境。对于将 Python 放在原生可执行文件旁的早期安装，以及使用 `.venv` 或已激活环境的源码工作副本，仍保留原有的解释器查找方式。

<a id="build-from-source"></a>

## 从源码构建

安装 Python 包不需要 Rust 工具链，也不会安装 CLI。进行 Python 开发时，请使用现有的对应平台可选依赖组，例如：

```sh
uv sync --locked --extra mlx
cargo build --locked
ACEMUSIC_PYTHON="$PWD/.venv/bin/python" ./target/debug/acemusic serve
```

桌面端开发者还需要安装 [Tauri 前置要求](https://v2.tauri.app/start/prerequisites/)中列出的平台依赖。无需进行 Node 前端构建：音乐页面和小型安装界面均使用普通的 HTML/CSS/JavaScript。

```sh
cargo install tauri-cli --version '^2' --locked
python src/tools/build_desktop.py --debug --no-bundle   # compile a local development build
python src/tools/build_desktop.py                     # build native installers
```

脚本会构建 `acemusic`，将对应目标平台的 Tauri sidecar 辅助程序放入待打包位置，再从同一份源码工作副本构建桌面应用。`--target` 用于选择 Rust 目标平台。安装包应在其目标操作系统上构建；macOS 构建成功不能验证 Windows 或 Linux 构建。桌面端有独立的 Cargo 工作区、锁定文件和目标目录，可防止 Tauri sidecar 的准备过程覆盖独立 CLI 的构建产物。在仓库根目录运行 `cargo build --locked` 只会构建 CLI，无需桌面端或 WebView 依赖。

本地 Windows 构建包含 WebView2 离线安装程序。macOS 使用系统 WebView；Linux 需要相应的 WebKitGTK 运行环境。公开发布前，仍需完成平台签名、公证和干净系统测试。参见 [Tauri 分发](https://v2.tauri.app/distribute/)。

Python 依赖变更后，请运行 `uv lock` 并提交 `uv.lock`。Windows 的依赖解析仅限于 Python 3.13 x64，因为其 vLLM wheel 支持这一目标。该锁定文件面向 NVIDIA，既不包含 ROCm PyTorch，也不包含 Windows ROCm wheel 所需的 CPython 3.14 构建版本。因此 AMD GPU 不在托管环境的支持范围内，需要通过 `ACEMUSIC_PYTHON` 指定环境，无需另建锁定文件。调整 Windows AMD 的运行方案（更换 ROCm PyTorch 或 Python 版本）时，应修改手动准备的环境，`pyproject.toml` 无需改动。

<a id="download-a-ci-build"></a>

## 下载 CI 构建产物

在 **Actions → Desktop and CLI packages → Run workflow** 中选择分支、平台和产品。每个下载项只包含一个平台上的一种产品。

| 下载项 | 内容 |
| --- | --- |
| `desktop-<target>` | macOS DMG、Windows NSIS 安装 EXE 或 Linux DEB |
| `cli-<target>` | 原生 CLI 压缩包及配套的 SHA-256 文件，供 `install.sh` 或 `install.ps1` 使用 |
| `cli-installer-<target>` | 如果压缩包构建器生成了适用于 macOS 或 Linux 的单文件 shell 安装程序，它会作为独立下载项提供。运行脚本前，请先解压 Actions ZIP 文件。 |

Windows 试用安装包会在系统需要时下载 WebView2。如果目标电脑无法进行该下载，请勾选 **Include the offline WebView2 installer**。对应的桌面端构建产物名称以 `-offline-webview` 结尾。**Full formats** 还会在相应平台上生成单独的 MSI、RPM 和 AppImage 下载项。`v*` 标签会为全部三个平台构建并执行检查，采用完整格式并包含离线 WebView2。工作流会上传供审查的构建产物；签名和发布单独进行。

PR 和推送到 main 的提交会针对变更的组件执行检查。仅修改启动器时，会在 Linux 上检查桌面端集成。修改 CLI 或其嵌入的 Python 和网页资源时，会在全部三个平台上检查两个原生客户端。修改安装脚本时，会使用测试夹具验证压缩包安装流程。修改桌面端打包相关内容时，还会构建试用安装包。**plan** 作业会列出选中的任务。每个平台都会缓存 Rust 依赖；只有构建输入、编译器、运行器镜像、目标平台和构建配置均匹配时，才会复用独立的 CLI。

<a id="checks-before-distribution"></a>

## 分发前检查

运行仓库现有的 Rust、Python 和 HTTP 兼容性测试。运行环境测试使用模拟的 uv 和隔离的临时目录，无需下载依赖或启动模型。桌面端 Rust 测试不会打开窗口。

还应在干净且受支持的系统上验证每个实际安装包：有 uv 和无 uv 时的首次环境准备、失败后重试、模型选择与预热、浏览器/桌面端/CLI 共用服务、流式音频、乐谱/音频导出、关闭，以及升级后保留已有歌曲。GitHub 桌面端工作流会生成构建产物；这些产物并不代表已通过 GPU 或模型验收测试。

<a id="publish-a-version"></a>

### 发布版本

在准备发布的提交上创建版本标签（例如 `v0.1.0`）并推送。标签工作流会构建桌面安装包、CLI 压缩包和 C++ 后端压缩包，再创建一个 GitHub Release，包含这些文件、校验和以及两个安装脚本。工作流会在接收该标签的仓库中运行。分享单行安装命令前，请先检查 Release 附件。
