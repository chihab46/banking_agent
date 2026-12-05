"""Find a usable Node/npm pair, or cache an official Linux Node 22 runtime.

The launcher only adds the returned bin directory to its own PATH. Nothing is
installed globally and no shell profile is edited.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


DISTRIBUTION = "https://nodejs.org/dist"
MAX_ARCHIVE = 100 * 1024 * 1024


class SetupError(RuntimeError):
    pass


def compatible(version: str) -> bool:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", version.strip())
    if not match:
        return False
    major, minor, _ = map(int, match.groups())
    return major == 20 and minor >= 19 or major == 22 and minor >= 12 or major >= 24


def usable(bin_dir: Path) -> bool:
    node, npm = bin_dir / "node", bin_dir / "npm"
    if not node.is_file() or not npm.is_file():
        return False
    environment = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ.get("PATH", "")}
    try:
        version = subprocess.run([str(node), "--version"], capture_output=True, text=True, timeout=15, check=True)
        if not compatible(version.stdout):
            return False
        subprocess.run([str(npm), "--version"], env=environment, capture_output=True, timeout=15, check=True)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def linux_target() -> str:
    architecture = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    if platform.system() != "Linux" or architecture is None:
        raise SetupError("Automatic Node setup supports Linux x64/arm64. Install Node.js 22.12+ with npm on this system.")
    return "linux-" + architecture


def select_archive(manifest: str, target: str) -> tuple[str, str]:
    pattern = re.compile(r"([a-fA-F0-9]{64})\s+\*?(node-v22\.(\d+)\.(\d+)-" + re.escape(target) + r"\.tar\.xz)")
    matches = [pattern.fullmatch(line.strip()) for line in manifest.splitlines()]
    archives = [match for match in matches if match and int(match[3]) >= 12]
    if len(archives) != 1:
        raise SetupError(f"The official Node 22 checksum list has no unique compatible {target} archive.")
    match = archives[0]
    return match[2], match[1].lower()


def extract_runtime(archive: Path, destination: Path, root_name: str) -> Path:
    with tarfile.open(archive, "r:xz") as bundle:
        members = bundle.getmembers()
        for member in members:
            parts = PurePosixPath(member.name).parts
            if (not parts or parts[0] != root_name or ".." in parts or member.name.startswith("/")
                    or not (member.isfile() or member.isdir() or member.issym() or member.islnk())):
                raise SetupError("The Node archive contains an unexpected path or entry type.")
            if member.issym() or member.islnk():
                link = member.linkname
                target = posixpath.normpath(posixpath.join(posixpath.dirname(member.name), link) if member.issym() else link)
                if link.startswith("/") or not target.startswith(root_name + "/"):
                    raise SetupError("The Node archive contains a link outside its runtime directory.")
            member.mode &= 0o755
        # Paths and links are checked above for Python 3.10 compatibility.
        bundle.extractall(destination, members=members)
    return destination / root_name


def ensure_runtime(cache: Path, *, allow_system: bool = True) -> Path:
    system_node = shutil.which("node") if allow_system else None
    if system_node and usable(Path(system_node).absolute().parent):
        return Path(system_node).absolute().parent

    target = linux_target()
    cache.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (cache / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        candidates = []
        for directory in cache.glob(f"node-v22.*-{target}"):
            match = re.fullmatch(r"node-v22\.(\d+)\.(\d+)-" + re.escape(target), directory.name)
            if match:
                candidates.append((tuple(map(int, match.groups())), directory))
        for _, directory in sorted(candidates, reverse=True):
            if usable(directory / "bin"):
                return (directory / "bin").resolve()

        print("Setting up a project-local Node.js 22 runtime (no sudo required)…", file=sys.stderr, flush=True)
        try:
            with urlopen(DISTRIBUTION + "/latest-v22.x/SHASUMS256.txt", timeout=30) as response:
                manifest = response.read(1024 * 1024 + 1)
            if len(manifest) > 1024 * 1024:
                raise SetupError("The Node checksum list is unexpectedly large.")
            filename, expected = select_archive(manifest.decode("utf-8"), target)
            root_name = filename.removesuffix(".tar.xz")
            version = root_name.removesuffix("-" + target).removeprefix("node-")
            with tempfile.TemporaryDirectory(prefix=".node-setup-", dir=cache) as temporary:
                stage = Path(temporary)
                archive = stage / filename
                digest = hashlib.sha256()
                size = 0
                with urlopen(f"{DISTRIBUTION}/{version}/{filename}", timeout=30) as response, archive.open("wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_ARCHIVE:
                            raise SetupError("The Node archive is unexpectedly large.")
                        digest.update(chunk)
                        stream.write(chunk)
                if digest.hexdigest() != expected:
                    raise SetupError("The Node download does not match its official SHA-256 checksum. Rerun to retry.")
                runtime = extract_runtime(archive, stage, root_name)
                if not usable(runtime / "bin"):
                    raise SetupError("The downloaded Node/npm cannot run. Check the VM OS compatibility with Node.js 22.")
                destination = cache / root_name
                if destination.exists():
                    shutil.rmtree(destination)
                runtime.rename(destination)
                print(f"Node.js {version} is ready in {destination}", file=sys.stderr, flush=True)
                return (destination / "bin").resolve()
        except SetupError:
            raise
        except (OSError, ValueError, tarfile.TarError) as exc:
            raise SetupError(f"Could not set up Node.js from nodejs.org: {exc}. Check network access and rerun.") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent.parent / "cache" / "node")
    arguments = parser.parse_args(argv)
    try:
        print(ensure_runtime(arguments.cache))
        return 0
    except (SetupError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
