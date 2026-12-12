<a id="desktop-client-and-python-environment"></a>

# 데스크톱 클라이언트와 Python 환경

[English](../../../desktop.md) · [简体中文](../../zh/docs/desktop.md) · [日本語](../../ja/docs/desktop.md) · 한국어

ACE Music은 데스크톱 클라이언트, CLI, 서비스, 추론 코드를 하나의 저장소에서 관리합니다. Tauri 2 클라이언트는 로컬 Rust 서비스가 제공하는 기존 웹 페이지를 엽니다. 웹 페이지, HTTP API, 대기열, 곡 상태, 모델 파라미터는 브라우저 및 CLI 사용자와 공유합니다.

이 페이지에서는 설치, Python 환경, 클라이언트 빌드를 설명합니다. 앱 사용법은 [앱 가이드](APP.md)를 참고합니다.

<a id="first-launch"></a>

## 처음 실행하기

사용하는 플랫폼용으로 빌드된 네이티브 데스크톱 애플리케이션이나 CLI를 설치합니다. 데스크톱 클라이언트는 먼저 실행 중인 로컬 서비스가 있는지 확인합니다. 서비스가 있으면 환경을 설치하거나 모델을 추가로 로드하지 않고 해당 서비스에 연결합니다.

처음 실행할 때는 다른 작업을 시작하기 전에 설정 단계를 보여줍니다.

1. **이 컴퓨터**: Python을 사용하지 않고 확인한 그래픽 카드, 그래픽 카드 메모리, 시스템 메모리를 보여줍니다.
2. **모델 실행 방식**: 그래픽 카드에 맞춰 선택한 구성(언어 모델 정밀도, 스트리밍 또는 단계별 생성, 메모리 관련 옵션)을 보여줍니다. 해당 메모리 용량의 카드에서 실행해 본 적이 없는 구성에는 안내가 표시됩니다. Apple silicon에서는 스트리밍과 단계별 생성 중에서만 선택할 수 있습니다. "직접 선택"을 누르면 선택 항목이 열립니다. 변경한 설정은 사용자 지정 구성으로 저장되며, "권장 구성으로 돌아가기"를 누르면 사용자 지정 구성이 해제됩니다.
3. **모델 파일**: `lm`(또는 `lm-int8`, `lm-int4`, `lm-fp8`, `lm-mxfp8`), `dit`, `decoder`가 들어 있는 폴더입니다. Apple silicon에서는 `lm`, `drafter`, `dit`, `decoder`가 들어 있어야 합니다. 이 화면은 폴더에서 찾은 파일을 보여주며, 선택한 정밀도의 모델이 설치되어 있지 않으면 대신 로드할 모델을 알려줍니다. 같은 단계의 **모델 다운로드**는 선택한 구성에서 로드할 모델을 Hugging Face 또는 ModelScope에서 해당 폴더로 다운로드합니다. 폴더를 선택하지 않았다면 기본 폴더를 사용합니다. 먼저 다운로드 크기를 보여주며, 중지하거나 중지한 지점부터 이어받을 수 있습니다. 비공개 저장소의 경우 액세스 토큰을 요청합니다. 토큰은 다운로드에만 사용하고 저장하지 않습니다.

"시작"을 누르면 선택한 설정을 `settings.json`의 `models`, `launch`, `onboarded`에 저장하고 그 설정으로 서비스를 시작합니다. 서비스가 설정을 적용하는 방식은 [서비스 가이드](../skills/acemusic/references/service.md#launch-configuration-chosen-for-the-gpu)에 설명되어 있습니다. 이후 실행부터는 서비스로 바로 연결합니다. 네 번째 단계인 **시작**에서는 환경 설정과 서비스 시작 과정, 소요 시간, 로그를 보여줍니다.

이후에는 데스크톱과 브라우저 모두 음악 페이지 상단의 **설정**에서 같은 항목을 변경할 수 있습니다. 모델 실행 방식과 모델 및 오디오 폴더를 함께 저장하면 서비스가 해당 설정으로 다시 시작됩니다. 애플리케이션 메뉴의 **설정…**을 누르면 설정 단계가 다시 열립니다. 설정을 적용하면 실행 중인 서비스를 중지하고 새 설정으로 시작합니다. 설정 단계와 애플리케이션 메뉴는 시스템 언어를 따릅니다. 설정 단계 오른쪽 위의 언어 메뉴에서 바꾸면 둘 다 바뀌고 선택이 저장됩니다. 음악 페이지는 여기서 고른 언어로 열리며, 페이지 자체의 언어 메뉴는 페이지만 바꿉니다.

로컬 서비스를 시작해야 할 때 네이티브 프로그램은 다음과 같이 Python 런타임을 준비합니다.

1. PATH 또는 `~/.local/bin`에서 uv 0.13.12 이상을 찾습니다.
2. 호환되는 uv가 없으면 Astral의 설치 프로그램으로 uv 0.13.12를 전용 위치에 설치합니다. 셸 프로필, PATH, 기존 uv 설치는 변경하지 않습니다.
3. uv를 사용해 관리형 Python 3.13과 `uv.lock`에 지정된 플랫폼별 의존성을 설치합니다.
4. 패키지를 가져올 수 있는지 확인하고 환경을 준비 완료 상태로 표시한 다음 서비스를 시작합니다.

최초 설정에서는 Python과 의존성을 다운로드합니다. 이후 실행에서는 검증된 환경을 재사용합니다. 설정에 실패하면 실행한 명령의 출력을 보여주며, 다시 시도할 수 있습니다. 두 클라이언트가 같은 런타임을 준비할 때는 설치 잠금을 공유합니다.

설치는 끝났지만 `ready` 표시가 저장되지 않은 경우, 먼저 기존 인터프리터를 점검합니다. 실행기와 핵심 의존성을 가져올 수 있는지, 백엔드 패키지가 설치되어 있는지 확인합니다. 정상 환경은 준비 완료로 표시하고 uv를 실행하지 않은 채 재사용합니다. 불완전한 환경은 일반 설치 절차로 복구합니다.

3단계에서는 NVIDIA CUDA용 의존성 묶음을 설치하므로, 설정 과정에서 먼저 감지된 GPU를 확인합니다. AMD Radeon이면 다운로드를 시작하기 전에 중단합니다. Windows/Linux용으로 버전이 고정된 의존성 구성에는 ROCm PyTorch와 Python 3.14 빌드가 포함되어 있지 않으며, Windows에는 vLLM 빌드도 없기 때문입니다. 안내 메시지에는 `ACEMUSIC_PYTHON`과 해당 플랫폼에서 작동하는 런타임이 표시됩니다. Linux에서는 ROCm vLLM 빌드, Windows에서는 `--lm-backend nanovllm`(캡처한 그래프를 사용하는 언어 모델)을 사용하며, 두 경우 모두 DiT와 디코더는 ROCm용 PyTorch 빌드에서 실행합니다. 이 환경을 한 번 수동으로 준비합니다. Windows 절차는 [Windows에서 AMD GPU 사용](INSTALL.md#amd-gpu-on-windows)에 있으며, Linux에서는 `uv pip install`로 ROCm vLLM 휠을 설치합니다. `ACEMUSIC_PYTHON`을 해당 환경의 인터프리터로 지정하면 두 클라이언트 모두 환경 설정을 완전히 건너뛰고 이를 사용합니다. `service start`는 이 변수를 모델 프로세스에 전달하며, 해당 변수를 설정한 셸에서 데스크톱 프로그램을 실행하면 같은 설정을 상속합니다. `acemusic setup` 자체는 관리형 환경만 준비하는 명령이므로 계속 설정 거부 메시지를 표시합니다.

데스크톱 클라이언트는 서비스를 사용할 수 있을 때까지 설정 출력을 보여준 다음 일반 음악 페이지를 엽니다. 음악 페이지에는 모델 로딩, 예열, 디렉터리 설정이 표시됩니다. 환경 설정 과정에서는 모델 가중치를 다운로드하지 않습니다. 모델 가중치는 설정 단계와 `acemusic download`로 받습니다. GPU 드라이버, 충분한 메모리, 지원되는 OS는 여전히 필요합니다.

| 자동 설정 | 의존성 |
| --- | --- |
| Apple silicon macOS | MLX 선택적 의존성 그룹 |
| NVIDIA GPU가 있는 Windows x64 | vLLM 선택적 의존성 그룹, Windows Python 3.13/CUDA 13 패키지 소스 |
| NVIDIA GPU가 있는 Linux x64 | PyTorch 및 vLLM 선택적 의존성 그룹 |
| AMD GPU가 있는 Linux x64 | 자동 설정을 의도적으로 차단합니다. 직접 준비한 환경에 ROCm vLLM 휠을 설치하고 `ACEMUSIC_PYTHON`을 지정합니다. 그러면 언어 모델은 `--lm-backend vllm`으로 실행됩니다. |
| AMD GPU가 있는 Windows x64 | 자동 설정을 의도적으로 차단합니다. ROCm 환경을 준비하고 `ACEMUSIC_PYTHON`을 지정합니다([Windows에서 AMD GPU 사용](INSTALL.md#amd-gpu-on-windows)). 그러면 언어 모델은 `--lm-backend nanovllm`으로 실행됩니다. |

Linux에서 ROCm을 사용하거나, MLX와 PyTorch를 함께 사용하거나, C++을 사용하는 경우에는 [백엔드 가이드](../acemusic/backend/README.md)를 따라 `ACEMUSIC_PYTHON`을 명시적으로 지정합니다. 자동 설정은 기존 의존성 버전과 기본 백엔드 선택을 유지합니다. 가중치를 변환하거나 새 모델을 선택하지 않습니다. 선택 기능인 MIDI/MusicXML 변환기와 SheetSage2는 각 문서의 설치 절차를 별도로 따라야 합니다.

<a id="terminal-use"></a>

## 터미널에서 사용하기

데스크톱 설치 프로그램은 데스크톱 프로그램과 같은 디렉터리에 `acemusic` 실행 파일을 설치합니다. `install.sh` 또는 `install.ps1`로 CLI만 별도로 설치할 수도 있습니다. 데스크톱 설치는 셸의 PATH를 변경하지 않습니다. 함께 설치된 실행 파일의 전체 경로로 실행하거나, 해당 디렉터리를 PATH에 추가하거나, 독립형 CLI 아카이브를 설치합니다.

```sh
acemusic setup                         # prepare dependencies; no models are loaded
acemusic setup --json                  # {"ready": true, "python": "..."}
acemusic service start --models /path/to/models
acemusic run "Warm jazz piano" -o piano.flac
acemusic service stop
```

`src/tools/setup_runtime.sh`와 `src/tools/setup_runtime.ps1`도 같은 설정 명령을 호출합니다. 실행 파일이 PATH에 없으면 `ACEMUSIC_BIN`을 지정합니다. `ps`, 내장 예시, 서비스 종료, 이미 실행 중인 서비스에 연결하는 작업은 환경 설정을 실행하지 않습니다.

GUI와 CLI는 하나의 서비스를 공유하며, 기본 포트는 23765입니다. 다른 프로그램이 이 포트를 사용 중이면 23784까지의 범위에서 다음으로 사용 가능한 포트를 사용합니다. 서비스는 `settings.json`과 같은 디렉터리에 있는 `service.json`에 주소를 기록하며, 두 클라이언트 모두 이 주소로 서비스를 찾습니다. `ACEMUSIC_HOST`로 다른 서비스 주소를 지정할 수 있습니다. 데스크톱 클라이언트는 루프백 HTTP 오리진만 허용합니다. 원격 서비스에 대한 CLI 연결은 기존과 동일하게 동작합니다. 어느 클라이언트에서 시작했든 서비스는 요청 사이에도 모델을 메모리에 유지합니다. 곡을 생성할 때마다 의존성을 다시 설치하거나 준비된 모델을 다시 로드하지 않습니다.

<a id="desktop-controls"></a>

## 데스크톱 조작

- 창을 닫으면 이 클라이언트가 시작한 서비스를 중지하고 모델이 사용하던 메모리를 해제합니다. 클라이언트가 연결할 때 이미 실행 중이던 서비스(예: CLI에서 시작한 서비스)는 계속 실행됩니다. 서비스를 중지할 수 없으면 안내 메시지가 표시되고 서비스는 계속 실행됩니다.
- **닫을 때 트레이로 최소화**를 켜면 창을 닫아도 창만 숨겨지고 클라이언트와 서비스는 계속 실행됩니다. 이 옵션은 음악 페이지의 설정에 있으며 데스크톱에서만 표시됩니다. `settings.json`의 `close_to_tray`에 저장됩니다.
- 트레이 아이콘은 항상 표시됩니다. 아이콘을 클릭하면 창이 열립니다. 메뉴에는 **ACE Music 열기**, **종료**(트레이 옵션을 끈 상태에서 창을 닫는 것과 동일하게 동작), **종료 (서비스 계속 실행)**, **서비스 중지 후 종료**가 있습니다.
- **클라이언트 닫기 (서비스 계속 실행)**는 앱을 닫습니다. 별도 프로세스로 실행 중인 서비스는 CLI나 브라우저에서 계속 사용할 수 있습니다.
- **서비스 중지 후 종료**는 기존의 정상 종료 명령을 호출합니다. 종료에 실패하면 클라이언트가 열린 상태로 오류를 보여줍니다.
- **서비스에 다시 연결**은 설정 화면으로 돌아가 서비스에 연결하거나 다시 시작합니다.
- 오디오와 악보를 다운로드할 때는 운영체제의 다른 이름으로 저장 대화 상자를 사용합니다. **마지막으로 저장한 파일 보기**는 가장 최근에 다운로드가 완료된 파일의 위치를 엽니다. 다운로드가 실패해도 기존 파일은 보존됩니다.
- 외부 웹 링크는 시스템 브라우저에서 열립니다. 서비스가 제공하는 음악 페이지에는 네이티브 설정 권한이 부여되지 않습니다.

<a id="environment-locations-and-upgrades"></a>

## 업데이트

클라이언트는 시작하고 몇 초 뒤에 새 버전을 확인합니다. 애플리케이션 메뉴와 트레이 메뉴의 **업데이트 확인…**, 또는 음악 페이지의 "설정 → 업데이트"에 있는 **지금 확인**으로도 확인할 수 있습니다. 최신 GitHub Release의 `latest.json`을 읽습니다. 새 버전이 있으면 **설치 후 다시 시작**, **이 버전 건너뛰기**, **나중에**를 고르는 대화 상자가 열립니다. 설치하면 이 플랫폼용 설치 프로그램을 내려받아 `tauri.conf.json`의 공개 키로 서명을 확인하고, 이 클라이언트가 시작한 서비스를 멈춘 뒤(다른 곳에서 시작한 서비스는 계속 실행됩니다) 새 버전을 설치하고 엽니다. 새 버전은 다른 업그레이드와 마찬가지로 자신의 Python 환경을 준비합니다.

- **시작할 때 새 버전 확인**(설정 → 업데이트, `settings.json`의 `check_updates`)을 끄면 시작할 때의 확인이 멈춥니다. 메뉴 항목은 계속 동작합니다.
- 건너뛴 버전(`skipped_update`)은 시작할 때 다시 알리지 않습니다. 메뉴에서 확인하면 알립니다.
- 요청은 매니페스트에 대한 익명 GET뿐이며, 이 컴퓨터에 관한 정보는 보내지 않습니다.
- 브라우저에서는 음악 페이지가 서비스가 시작될 때마다 한 번 묻고(`/api/update`) Release 페이지로 연결합니다. 터미널에서는 `acemusic update`가 같은 확인을 하고 설치 명령을 출력합니다. 명령줄 프로그램은 스스로를 바꾸지 않습니다.
- Linux에서는 AppImage가 스스로 업데이트됩니다. `.deb`와 `.rpm`은 시스템 패키지 도구로 업데이트되며 관리자 암호를 묻습니다.

### 로컬에서 업데이트 시험하기

먼저 이전 클라이언트(디버그 .app)를 빌드한 다음, 버전(`tauri.conf.json`, 데스크톱 `Cargo.toml`, `src/crates/acemusic/Cargo.toml`)을 올리고 서명 키로 새 버전을 빌드합니다. 설치 프로그램과 매니페스트를 로컬에서 제공하고 이전 클라이언트가 그것을 읽게 합니다.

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

디버그 빌드는 `http://` 매니페스트를 받아들입니다. 릴리스 빌드는 HTTPS가 필요합니다.

## 환경 위치와 업그레이드

| 플랫폼 | 런타임 루트 |
| --- | --- |
| macOS | `~/Library/Application Support/acemusic/runtime` |
| Windows | `%LOCALAPPDATA%/acemusic/runtime` |
| Linux | `$XDG_DATA_HOME/acemusic/runtime`, 기본값은 `~/.local/share/acemusic/runtime` |

`ACEMUSIC_RUNTIME_DIR`로 두 클라이언트의 런타임 위치를 변경할 수 있습니다. `ACEMUSIC_UV`로 기존 uv 실행 파일을 명시적으로 지정할 수 있으며, 호환되지 않는 실행 파일을 지정하면 오류가 발생합니다.

각 네이티브 빌드에는 그 빌드에 대응하는 Python 소스와 잠금 파일이 내장됩니다. 이 파일들의 콘텐츠 해시를 환경 디렉터리 이름으로 사용합니다. 클라이언트를 업그레이드하면 실행 중인 모델 프로세스가 사용하는 패키지를 변경하지 않고 새 환경을 준비합니다. 이전 환경은 디스크에 남습니다. 개발자는 해당 환경을 사용하는 서비스를 중지한 후 사용하지 않는 리비전 디렉터리를 삭제할 수 있습니다. 곡, 모델, 서비스 설정은 기존 위치에 유지됩니다.

개발자는 `ACEMUSIC_PYTHON`을 명시적으로 지정해 관리형 환경 설정을 건너뛸 수 있습니다. 이 변수가 없으면 검증된 관리형 환경이 별도로 활성화한 셸 환경보다 우선합니다. 네이티브 실행 파일 옆에 Python이 있는 이전 설치와, `.venv` 또는 활성화된 환경을 사용하는 소스 체크아웃에서는 기존 인터프리터 탐색 방식을 유지합니다.

<a id="build-from-source"></a>

## 소스에서 빌드하기

Python 패키지를 설치할 때는 Rust 툴체인이 필요하지 않으며, CLI도 설치되지 않습니다. Python 개발에는 해당 플랫폼의 기존 선택적 의존성 그룹을 사용합니다. 예를 들면 다음과 같습니다.

```sh
uv sync --locked --extra mlx
cargo build --locked
ACEMUSIC_PYTHON="$PWD/.venv/bin/python" ./target/debug/acemusic serve
```

데스크톱 개발에는 [Tauri 사전 요구 사항](https://v2.tauri.app/start/prerequisites/)에 나열된 플랫폼별 의존성도 필요합니다. 음악 페이지와 작은 설치 화면은 일반 HTML/CSS/JavaScript로 작성되어 있으므로 Node 프런트엔드 빌드는 필요하지 않습니다.

```sh
cargo install tauri-cli --version '^2' --locked
python src/tools/build_desktop.py --debug --no-bundle   # compile a local development build
python src/tools/build_desktop.py                     # build native installers
```

이 스크립트는 `acemusic`을 빌드하고, 대상 플랫폼에 맞는 Tauri 사이드카를 배치한 다음, 같은 체크아웃에서 데스크톱 앱을 빌드합니다. `--target`으로 Rust 빌드 대상을 선택합니다. 설치 프로그램은 대상 OS에서 빌드해야 합니다. macOS 빌드에 성공해도 Windows나 Linux에서의 동작이 검증되지는 않습니다. 데스크톱은 별도의 Cargo 워크스페이스, 잠금 파일, 빌드 대상 디렉터리를 사용합니다. 따라서 Tauri 사이드카를 배치할 때 독립형 CLI 빌드 결과물을 덮어쓰지 않습니다. 저장소 루트에서 `cargo build --locked`를 실행하면 CLI만 빌드하며, 데스크톱이나 WebView 의존성은 필요하지 않습니다.

로컬 Windows 빌드에는 WebView2 오프라인 설치 프로그램이 포함됩니다. macOS는 시스템 WebView를 사용하고, Linux는 해당 WebKitGTK 런타임이 필요합니다. 공개 릴리스에는 플랫폼별 서명 및 공증과 깨끗한 환경에서의 테스트가 여전히 필요합니다. [Tauri 배포](https://v2.tauri.app/distribute/)를 참고합니다.

Python 의존성이 변경되면 `uv lock`을 실행하고 `uv.lock`을 커밋합니다. Windows용 의존성 구성은 vLLM 휠이 지원하는 대상인 Python 3.13 x64로 제한됩니다. 이 잠금 파일은 NVIDIA용이며, ROCm PyTorch와 Windows ROCm 휠에 필요한 CPython 3.14 빌드는 포함하지 않습니다. 따라서 AMD GPU는 관리형 환경 밖에서 별도의 잠금 파일 없이 `ACEMUSIC_PYTHON`을 사용합니다. Windows의 AMD 실행 환경을 변경하려면(예: 다른 ROCm PyTorch나 Python 사용) 수동으로 준비한 환경을 변경합니다. `pyproject.toml`을 변경할 필요는 없습니다.

<a id="download-a-ci-build"></a>

## CI 빌드 다운로드하기

**Actions → Desktop and CLI packages → Run workflow**에서 브랜치, 플랫폼, 제품을 선택합니다. 각 다운로드에는 한 플랫폼용 제품 하나가 포함됩니다.

| 다운로드 | 내용 |
| --- | --- |
| `desktop-<target>` | macOS DMG, Windows NSIS 설치 EXE 또는 Linux DEB |
| `cli-<target>` | 네이티브 CLI 아카이브와 `install.sh` 또는 `install.ps1`에서 사용할 해당 SHA-256 파일 |
| `cli-installer-<target>` | 아카이브 빌더가 macOS 또는 Linux용 단일 파일 셸 설치 프로그램을 생성하면 별도 다운로드로 제공됩니다. 스크립트를 실행하기 전에 Actions ZIP의 압축을 풉니다. |

Windows 시험용 설치 프로그램은 컴퓨터에 WebView2가 필요하면 이를 다운로드합니다. 해당 다운로드에 접근할 수 없는 컴퓨터에서는 **Include the offline WebView2 installer**(오프라인 WebView2 설치 프로그램 포함)를 선택합니다. 이 경우 데스크톱 아티팩트 이름은 `-offline-webview`로 끝납니다. **Full formats**(전체 형식)를 선택하면 해당 플랫폼에 맞는 MSI, RPM, AppImage도 별도로 다운로드할 수 있도록 생성합니다. `v*` 태그는 전체 형식과 오프라인 WebView2를 포함해 세 플랫폼 모두를 빌드하고 검사합니다. 워크플로는 검토용 아티팩트를 업로드하며, 서명과 게시는 별도로 진행합니다.

PR과 main 브랜치로의 푸시는 변경된 구성 요소에 대한 검사를 실행합니다. 런처만 변경하면 Linux에서 데스크톱 통합을 검사합니다. CLI나 CLI에 내장된 Python 및 웹 리소스가 변경되면 세 플랫폼 모두에서 이를 사용하는 두 네이티브 프로그램을 검사합니다. 설치 스크립트가 변경되면 테스트 픽스처를 사용해 아카이브 설치를 검증합니다. 데스크톱 패키징이 변경되면 시험용 설치 프로그램도 빌드합니다. **plan** 작업은 선택된 작업 목록을 보여줍니다. 각 플랫폼은 Rust 의존성을 캐시하며, 빌드 입력, 컴파일러, 러너 이미지, 대상, 프로필이 모두 일치할 때만 독립형 CLI를 재사용합니다.

<a id="checks-before-distribution"></a>

## 배포 전 검사

저장소의 기존 Rust, Python, HTTP 호환성 테스트를 실행합니다. 런타임 테스트는 가짜 uv와 격리된 임시 디렉터리를 사용하며, 의존성을 다운로드하거나 모델을 시작하지 않습니다. 데스크톱 Rust 테스트는 창을 열지 않습니다.

또한 지원되는 OS의 깨끗한 컴퓨터에서 실제 설치 프로그램을 각각 검증합니다. uv가 있는 경우와 없는 경우의 최초 설정, 설정 재시도, 모델 선택과 예열, 브라우저·데스크톱·CLI 간 서비스 공유, 오디오 스트리밍, 악보·오디오 내보내기, 종료, 기존 곡을 보존하는 업그레이드를 확인합니다. GitHub 데스크톱 워크플로는 빌드 아티팩트를 생성합니다. 이 아티팩트만으로 GPU나 모델의 인수 테스트에 성공했다고 볼 수는 없습니다.

<a id="publish-a-version"></a>

### 버전 게시하기

릴리스할 커밋에 `v0.1.0` 같은 버전 태그를 붙여 푸시합니다. 태그 워크플로는 데스크톱 설치 프로그램, CLI 아카이브, C++ 백엔드 아카이브를 빌드한 다음, 해당 파일과 체크섬, 두 설치 스크립트를 포함하는 GitHub Release 하나를 만듭니다. 이 워크플로는 태그를 푸시한 저장소에서 동작합니다. 한 줄 설치 명령을 공유하기 전에 Release에 첨부된 파일을 확인합니다.
