import contextlib
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from web_demo import node_runtime


ROOT = "node-v22.13.0-linux-x64"
FILENAME = ROOT + ".tar.xz"


def make_archive(entries=None):
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w:xz") as archive:
        for name, data, link in entries or [
            (ROOT + "/bin/node", b"#!/bin/sh\nprintf 'v22.13.0\\n'\n", None),
            (ROOT + "/lib/node_modules/npm/bin/npm-cli.js", b"#!/bin/sh\nprintf '10.9.2\\n'\n", None),
            (ROOT + "/bin/npm", None, "../lib/node_modules/npm/bin/npm-cli.js"),
        ]:
            member = tarfile.TarInfo(name)
            member.mode = 0o755
            if link:
                member.type, member.linkname = tarfile.SYMTYPE, link
                archive.addfile(member)
            else:
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    return content.getvalue()


class NodeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name) / "node"

    def test_compatible_system_runtime_is_reused_without_network_or_cache(self):
        with patch.object(node_runtime.shutil, "which", return_value="/existing/bin/node"), \
                patch.object(node_runtime, "usable", return_value=True), \
                patch.object(node_runtime, "urlopen", side_effect=AssertionError("Unexpected download")):
            self.assertEqual(node_runtime.ensure_runtime(self.cache), Path("/existing/bin"))
        self.assertFalse(self.cache.exists())

    def test_download_verifies_extracts_symlinks_and_reuses_cached_runtime(self):
        payload = make_archive()
        manifest = hashlib.sha256(payload).hexdigest() + "  " + FILENAME + "\n"
        urls = []
        def download(url, timeout):
            urls.append(url)
            return io.BytesIO(manifest.encode() if url.endswith("SHASUMS256.txt") else payload)
        with patch.object(node_runtime, "linux_target", return_value="linux-x64"), \
                patch.object(node_runtime, "urlopen", side_effect=download), contextlib.redirect_stderr(io.StringIO()):
            binary = node_runtime.ensure_runtime(self.cache, allow_system=False)
            self.assertEqual(binary, self.cache / ROOT / "bin")
            self.assertTrue((binary / "npm").is_symlink())
            self.assertTrue(node_runtime.usable(binary))
            self.assertEqual(node_runtime.ensure_runtime(self.cache, allow_system=False), binary)
        self.assertEqual(urls, [node_runtime.DISTRIBUTION + "/latest-v22.x/SHASUMS256.txt",
                                node_runtime.DISTRIBUTION + "/v22.13.0/" + FILENAME])

    def test_bad_checksum_does_not_install_runtime_or_leave_staging_files(self):
        payload = make_archive()
        manifest = "0" * 64 + "  " + FILENAME + "\n"
        def download(url, timeout):
            return io.BytesIO(manifest.encode() if url.endswith("SHASUMS256.txt") else payload)
        with patch.object(node_runtime, "linux_target", return_value="linux-x64"), \
                patch.object(node_runtime, "urlopen", side_effect=download), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(node_runtime.SetupError, "checksum"):
                node_runtime.ensure_runtime(self.cache, allow_system=False)
        self.assertEqual([path.name for path in self.cache.iterdir()], [".install.lock"])

    def test_archive_rejects_paths_and_links_outside_runtime(self):
        for entries in ([('../outside', b'bad', None)], [(ROOT + '/bin/link', None, '../../../outside')]):
            with self.subTest(entries=entries):
                archive = Path(self.directory.name) / "node.tar.xz"
                archive.write_bytes(make_archive(entries))
                with self.assertRaises(node_runtime.SetupError):
                    node_runtime.extract_runtime(archive, Path(self.directory.name) / "stage", ROOT)
        self.assertFalse((Path(self.directory.name) / 'outside').exists())

    def test_manifest_matches_target_and_compatible_version(self):
        manifest = "1" * 64 + "  node-v22.13.0-linux-arm64.tar.xz\n" + "2" * 64 + "  " + FILENAME + "\n"
        self.assertEqual(node_runtime.select_archive(manifest, "linux-x64"), (FILENAME, "2" * 64))
        with self.assertRaises(node_runtime.SetupError):
            node_runtime.select_archive(manifest, "linux-unknown")
        for version, expected in (("v18.20.8", False), ("v20.18.0", False), ("v20.19.0", True),
                                  ("v22.11.0", False), ("v22.12.0", True), ("v24.15.0", True)):
            self.assertEqual(node_runtime.compatible(version), expected, version)

    def test_linux_architecture_detection(self):
        with patch.object(node_runtime.platform, "system", return_value="Linux"):
            for machine, target in (("x86_64", "linux-x64"), ("aarch64", "linux-arm64")):
                with patch.object(node_runtime.platform, "machine", return_value=machine):
                    self.assertEqual(node_runtime.linux_target(), target)
        with patch.object(node_runtime.platform, "system", return_value="Unsupported"):
            with self.assertRaises(node_runtime.SetupError):
                node_runtime.linux_target()


if __name__ == "__main__":
    unittest.main()
