"""The release's latest.json, from signed installers (src/tools/write_update_manifest.py)."""

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("write_update_manifest", ROOT / "src/tools/write_update_manifest.py")
writer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writer)


class UpdateManifestTest(unittest.TestCase):
    def test_signed_installers_are_listed_under_their_platforms(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in [
                "ACE Music.app.tar.gz",
                "ACE Music_0.2.0_x64-setup.exe",
                "ACE Music_0.2.0_x64_en-US.msi",
                "ACE Music_0.2.0_amd64.AppImage",
                "ACE Music_0.2.0_amd64.deb",
            ]:
                (folder / name).write_bytes(b"installer")
                (folder / (name + ".sig")).write_text(f"signature of {name}\n")
            # Unsigned files (the .dmg, a checksum) are not update sources.
            (folder / "ACE Music_0.2.0_aarch64.dmg").write_bytes(b"dmg")
            found = writer.manifest(
                folder, "v0.2.0", "owner/repo", now=datetime(2026, 12, 12, tzinfo=timezone.utc)
            )
        self.assertEqual(found["version"], "0.2.0")
        self.assertEqual(found["pub_date"], "2026-12-12T00:00:00Z")
        platforms = found["platforms"]
        self.assertEqual(
            sorted(platforms),
            [
                "darwin-aarch64",
                "darwin-aarch64-app",
                "linux-x86_64",
                "linux-x86_64-appimage",
                "linux-x86_64-deb",
                "windows-x86_64",
                "windows-x86_64-msi",
                "windows-x86_64-nsis",
            ],
        )
        # GitHub names release files with dots for spaces.
        self.assertEqual(
            platforms["darwin-aarch64"]["url"],
            "https://github.com/owner/repo/releases/download/v0.2.0/ACE.Music.app.tar.gz",
        )
        self.assertEqual(platforms["windows-x86_64"], platforms["windows-x86_64-nsis"])
        self.assertEqual(platforms["linux-x86_64"], platforms["linux-x86_64-appimage"])
        self.assertEqual(platforms["linux-x86_64-deb"]["signature"], "signature of ACE Music_0.2.0_amd64.deb")
        json.dumps(found)

    def test_nothing_is_written_without_signatures(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "ACE Music_0.2.0_aarch64.dmg").write_bytes(b"dmg")
            self.assertIsNone(writer.manifest(folder, "v0.2.0", "owner/repo"))


if __name__ == "__main__":
    unittest.main()
