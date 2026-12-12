"""Write latest.json, the manifest the desktop client updates from, for a tagged release.

The desktop builds of a release (build_desktop.py with TAURI_SIGNING_PRIVATE_KEY) leave each
installer the updater can use beside a .sig file: the macOS .app.tar.gz, the Windows NSIS and
MSI installers and the Linux AppImage, .deb and .rpm. This lists them under Tauri's platform
keys with their release download URLs. The command line and the music page read only
`version` (src/crates/acemusic/src/update.rs).

    python src/tools/write_update_manifest.py --packages packages --tag v0.2.0 \\
        --repository ACE-Music/ACE-Music-V1-Flash

Without .sig files (a repository without the signing key) nothing is written.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

# File name endings, and the platform keys the updater looks under: first the one naming the
# installer the running client came from, then the plain one, which gets the usual installer.
KINDS = (
    (".app.tar.gz", "darwin-aarch64", "app", True),
    ("-setup.exe", "windows-x86_64", "nsis", True),
    (".msi", "windows-x86_64", "msi", False),
    (".AppImage", "linux-x86_64", "appimage", True),
    (".deb", "linux-x86_64", "deb", False),
    (".rpm", "linux-x86_64", "rpm", False),
)


def asset_name(path):
    """The name GitHub gives a release file: it replaces spaces with dots."""
    return path.name.replace(" ", ".")


def manifest(packages, tag, repository, notes=None, now=None):
    """The manifest for the signed installers in ``packages``; None when there are none."""
    version = tag.removeprefix("v")
    platforms = {}
    for signature in sorted(Path(packages).glob("*.sig")):
        installer = signature.with_suffix("")
        if not installer.is_file():
            raise SystemExit(f"{signature.name} has no installer beside it")
        kind = next((kind for kind in KINDS if installer.name.endswith(kind[0])), None)
        if kind is None:
            continue
        _, platform, name, usual = kind
        entry = {
            "signature": signature.read_text().strip(),
            "url": f"https://github.com/{repository}/releases/download/{tag}/{asset_name(installer)}",
        }
        platforms[f"{platform}-{name}"] = entry
        if usual:
            platforms[platform] = entry
    if not platforms:
        return None
    now = now or datetime.now(timezone.utc)
    return {
        "version": version,
        "notes": notes or f"https://github.com/{repository}/releases/tag/{tag}",
        "pub_date": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platforms": platforms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packages", type=Path, required=True, help="Folder holding the release files")
    parser.add_argument("--tag", required=True, help="Release tag, e.g. v0.2.0")
    parser.add_argument("--repository", required=True, help="owner/name")
    args = parser.parse_args()
    # The client compares this version with its own (tauri.conf.json): a tag that differs
    # from it would offer the same release again after every installation.
    configured = json.loads((ROOT / "src/desktop/src-tauri/tauri.conf.json").read_text())["version"]
    if args.tag.removeprefix("v") != configured:
        sys.exit(f"The tag {args.tag} does not match the desktop version {configured} in tauri.conf.json")
    written = manifest(args.packages, args.tag, args.repository)
    if written is None:
        print("No signed installers; latest.json is not written")
        return
    (args.packages / "latest.json").write_text(json.dumps(written, indent=2) + "\n")
    print("latest.json lists " + ", ".join(sorted(written["platforms"])))


if __name__ == "__main__":
    main()
