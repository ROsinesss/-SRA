#!/usr/bin/env python3
"""Download small paper-evidence files from the experiment server.

The script is dry-run by default. With --execute, it checks remote paths,
creates a filtered tarball on the server, downloads it with scp, verifies its
SHA256, and optionally extracts it. Large checkpoints, sample NPZ files, and
sample-image dumps are excluded by the manifest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = Path(__file__).with_name("paper_evidence_download_manifest.json")
SAFE_ARCHIVE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="SSH target, for example user@cluster")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Download manifest JSON (default: adjacent bundled manifest)",
    )
    parser.add_argument(
        "--profile",
        action="append",
        dest="profiles",
        help="Profile to download; repeat for multiple profiles",
    )
    parser.add_argument("--remote-root", help="Override the manifest remote root")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("results/server_evidence_downloads"),
        help="Local destination directory",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Extra relative remote path to include; repeat as needed",
    )
    parser.add_argument("--archive-name", help="Override generated tar.gz name")
    parser.add_argument("--execute", action="store_true", help="Perform SSH/SCP transfer")
    parser.add_argument("--extract", action="store_true", help="Safely extract after download")
    parser.add_argument(
        "--cleanup-remote",
        action="store_true",
        help="Remove the generated remote tarball after checksum verification",
    )
    parser.add_argument(
        "--allow-missing-required",
        action="store_true",
        help="Continue when a manifest-required path is absent",
    )
    parser.add_argument("--list-profiles", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(data.get("profiles"), dict):
        raise SystemExit("manifest must contain a profiles object")
    return data


def validate_relpath(value: str) -> str:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise SystemExit(f"unsafe relative path in download manifest: {value!r}")
    if any(char in value for char in ("\n", "\r", "\t")):
        raise SystemExit(f"control character in remote path: {value!r}")
    return value.replace("\\", "/")


def resolve_profile(
    name: str,
    profiles: dict[str, Any],
    active: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise SystemExit(f"unknown profile {name!r}; available: {available}")
    active = set() if active is None else set(active)
    if name in active:
        raise SystemExit(f"profile inheritance cycle at {name!r}")
    active.add(name)

    entry = profiles[name]
    if not isinstance(entry, dict):
        raise SystemExit(f"profile {name!r} must be an object")

    required: list[str] = []
    optional: list[str] = []
    for parent in entry.get("extends", []):
        parent_required, parent_optional = resolve_profile(parent, profiles, active)
        required.extend(parent_required)
        optional.extend(parent_optional)
    required.extend(entry.get("required", []))
    optional.extend(entry.get("optional", []))
    return required, optional


def unique_paths(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for value in values:
        value = validate_relpath(value)
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def run_checked(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=capture,
    )


def remote_preflight(host: str, root: str, paths: list[str]) -> dict[str, bool]:
    checks = []
    for path in paths:
        quoted = shlex.quote(path)
        checks.append(
            f"if [ -e {quoted} ]; then printf 'OK\\t%s\\n' {quoted}; "
            f"else printf 'MISSING\\t%s\\n' {quoted}; fi"
        )
    command = f"cd {shlex.quote(root)} && " + "; ".join(checks)
    result = run_checked(["ssh", host, command], capture=True)
    status: dict[str, bool] = {}
    for line in result.stdout.splitlines():
        state, separator, path = line.partition("\t")
        if separator and state in {"OK", "MISSING"}:
            status[path] = state == "OK"
        elif line.strip():
            print(f"[remote] {line}")
    return status


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"refusing archive link: {member.name}")
            target = (destination / member.name).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise RuntimeError(f"unsafe archive member: {member.name}") from exc
        tar.extractall(destination)


def sanitize_archive_name(value: str) -> str:
    value = SAFE_ARCHIVE_RE.sub("-", value).strip("-.")
    if not value:
        raise SystemExit("archive name became empty after sanitization")
    if not value.endswith(".tar.gz"):
        value += ".tar.gz"
    return value


def main() -> int:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    profiles = manifest["profiles"]

    if args.list_profiles:
        for name in sorted(profiles):
            print(name)
        return 0

    selected = args.profiles or ["step3"]
    required: list[str] = []
    optional: list[str] = []
    for name in selected:
        profile_required, profile_optional = resolve_profile(name, profiles)
        required.extend(profile_required)
        optional.extend(profile_optional)
    required = unique_paths(required)
    optional = unique_paths(optional)
    extras = unique_paths(args.extra)
    required = unique_paths(required + extras)

    remote_root = args.remote_root or manifest.get("default_remote_root")
    if not remote_root or "\n" in remote_root or "\r" in remote_root:
        raise SystemExit("a safe --remote-root is required")

    excludes = [str(value) for value in manifest.get("global_excludes", [])]
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    profile_tag = "_".join(selected)
    archive_name = sanitize_archive_name(
        args.archive_name or f"paper_evidence_{profile_tag}_{stamp}.tar.gz"
    )
    remote_archive_rel = f"results/download_bundles/{archive_name}"
    remote_archive = f"{remote_root.rstrip('/')}/{remote_archive_rel}"

    print(f"[plan] host={args.host or '<required for --execute>'}")
    print(f"[plan] remote_root={remote_root}")
    print(f"[plan] profiles={','.join(selected)}")
    print(f"[plan] archive={archive_name}")
    print("[plan] required paths:")
    for path in required:
        print(f"  R  {path}")
    if optional:
        print("[plan] optional paths:")
        for path in optional:
            print(f"  O  {path}")
    print("[plan] excluded patterns:")
    for pattern in excludes:
        print(f"  -  {pattern}")

    if not args.execute:
        print("[dry-run] no network action taken; add --execute to transfer")
        return 0
    if not args.host:
        raise SystemExit("--host is required with --execute")
    for executable in ("ssh", "scp"):
        if shutil.which(executable) is None:
            raise SystemExit(f"required executable not found on PATH: {executable}")

    all_paths = unique_paths(required + optional)
    print("[preflight] checking remote paths")
    status = remote_preflight(args.host, remote_root, all_paths)
    missing_required = [path for path in required if not status.get(path, False)]
    missing_optional = [path for path in optional if not status.get(path, False)]
    for path in missing_optional:
        print(f"[warn] optional remote path missing: {path}")
    if missing_required and not args.allow_missing_required:
        for path in missing_required:
            print(f"[error] required remote path missing: {path}", file=sys.stderr)
        print("use --allow-missing-required only after reviewing the dry run", file=sys.stderr)
        return 2
    for path in missing_required:
        print(f"[warn] required path omitted by override: {path}")

    existing_paths = [path for path in all_paths if status.get(path, False)]
    if not existing_paths:
        print("[error] no requested remote paths exist", file=sys.stderr)
        return 2

    tar_parts = [
        "mkdir -p results/download_bundles",
        "&&",
        "tar",
        "-czf",
        shlex.quote(remote_archive_rel),
    ]
    for pattern in excludes:
        tar_parts.append(f"--exclude={shlex.quote(pattern)}")
    tar_parts.append("--")
    tar_parts.extend(shlex.quote(path) for path in existing_paths)
    tar_command = f"cd {shlex.quote(remote_root)} && " + " ".join(tar_parts)

    print(f"[remote] creating {remote_archive}")
    run_checked(["ssh", args.host, tar_command])

    checksum_command = f"sha256sum {shlex.quote(remote_archive)}"
    checksum_result = run_checked(["ssh", args.host, checksum_command], capture=True)
    remote_sha = checksum_result.stdout.strip().split()[0]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", remote_sha):
        raise RuntimeError(f"unexpected remote checksum output: {checksum_result.stdout!r}")

    args.dest.mkdir(parents=True, exist_ok=True)
    local_archive = args.dest / archive_name
    partial = local_archive.with_suffix(local_archive.suffix + ".partial")
    partial.unlink(missing_ok=True)
    print(f"[download] {args.host}:{remote_archive} -> {local_archive}")
    try:
        run_checked(["scp", f"{args.host}:{remote_archive}", str(partial)])
        local_sha = sha256_file(partial)
        if local_sha.lower() != remote_sha.lower():
            raise RuntimeError(f"SHA256 mismatch: remote={remote_sha} local={local_sha}")
        partial.replace(local_archive)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    print(f"[sha256] {remote_sha}  {local_archive}")
    extract_dir: Path | None = None
    if args.extract:
        extract_dir = args.dest / archive_name.removesuffix(".tar.gz")
        print(f"[extract] {local_archive} -> {extract_dir}")
        safe_extract(local_archive, extract_dir)

    receipt = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "host": args.host,
        "remote_root": remote_root,
        "profiles": selected,
        "required_paths": required,
        "optional_paths": optional,
        "downloaded_paths": existing_paths,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "remote_archive": remote_archive,
        "local_archive": str(local_archive.resolve()),
        "sha256": remote_sha.lower(),
    }
    receipt_path = local_archive.with_suffix(local_archive.suffix + ".receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[receipt] {receipt_path}")

    if args.cleanup_remote:
        print(f"[cleanup] removing remote archive {remote_archive}")
        run_checked(["ssh", args.host, f"rm -f -- {shlex.quote(remote_archive)}"])

    print("[done] evidence download completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
