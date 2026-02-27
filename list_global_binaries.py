#!/usr/bin/env python3
"""Print a table of globally installed binaries from common package managers."""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import os
import pathlib
import re
import shlex
import shutil
import site
import subprocess
import sys
import sysconfig
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata as importlib_metadata
from typing import Callable, Iterable


@dataclass(frozen=True)
class Row:
    tool: str
    name: str
    version: str
    description: str
    location: str
    crate: str = "-"


@dataclass(frozen=True)
class Provider:
    name: str
    status_text: str
    collect: Callable[[], list[Row]]


TOOL_COLORS = {
    "cargo": "33",
    "go": "94",
    "brew": "38;5;214",
    "path-home": "38;5;226",
    "alias": "97",
    "pip": "32",
    "pip-user": "92",
    "pipx": "95",
    "uv": "96",
    "conda": "34",
    "npm": "31",
    "pnpm": "35",
    "yarn": "36",
    "bun": "93",
}

TOOL_ORDER = {
    "cargo": 10,
    "go": 20,
    "brew": 25,
    "pip": 30,
    "pip-user": 40,
    "pipx": 50,
    "uv": 60,
    "conda": 70,
    "npm": 80,
    "pnpm": 90,
    "yarn": 100,
    "bun": 110,
    "alias": 120,
    "path-home": 999,
}

CARGO_DESCRIPTION_LOOKUPS_DISABLED = False

DOTFILES_TO_SCAN = [
    ".zshrc",
    ".zprofile",
    ".zshenv",
    ".bashrc",
    ".bash_profile",
    ".profile",
]

class ProgressLogger:
    def __init__(self, enabled: bool, dynamic: bool) -> None:
        self.enabled = enabled
        self.dynamic = dynamic and enabled
        self.start_time = time.monotonic()
        self.lock = threading.Lock()
        self.provider_order: list[str] = []
        self.provider_states: dict[str, tuple[str, str]] = {}
        self.workers = 0
        self.rendered_lines = 0

    def _elapsed(self) -> str:
        return f"{time.monotonic() - self.start_time:6.1f}s"

    def start(self, providers: list[Provider], workers: int) -> None:
        if not self.enabled:
            return
        with self.lock:
            self.start_time = time.monotonic()
            self.provider_order = [provider.name for provider in providers]
            self.provider_states = {
                provider.name: ("queued", provider.status_text) for provider in providers
            }
            self.workers = workers
            if self.dynamic:
                self._render_dynamic()
            else:
                print(
                    f"[{self._elapsed()}] main      info     starting {len(providers)} providers with {workers} workers",
                    file=sys.stderr,
                    flush=True,
                )

    def update(self, provider: str, status: str, message: str) -> None:
        if not self.enabled:
            return
        with self.lock:
            self.provider_states[provider] = (status, message)
            if self.dynamic:
                self._render_dynamic()
            else:
                print(
                    f"[{self._elapsed()}] {provider:<9} {status:<8} {message}",
                    file=sys.stderr,
                    flush=True,
                )

    def _render_dynamic(self) -> None:
        done_count = sum(
            1 for status, _ in self.provider_states.values() if status in {"done", "failed"}
        )
        total = len(self.provider_order)
        lines = [
            f"[{self._elapsed()}] providers {done_count}/{total} complete | workers={self.workers}"
        ]
        for provider_name in self.provider_order:
            status, message = self.provider_states.get(provider_name, ("queued", "waiting"))
            lines.append(f"{provider_name:<9} {status:<8} {message}")

        if self.rendered_lines:
            sys.stderr.write(f"\033[{self.rendered_lines}F")

        for line in lines:
            sys.stderr.write("\033[2K")
            sys.stderr.write(line)
            sys.stderr.write("\n")

        sys.stderr.flush()
        self.rendered_lines = len(lines)


def run_command(args: list[str], timeout_seconds: int | None = None) -> str | None:
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def path_is_within(path: pathlib.Path, parent: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except (ValueError, OSError):
        return False
    return True


def resolve_binary_path(binary_name: str, candidates: list[str]) -> str:
    for base in candidates:
        if not base:
            continue
        candidate_path = pathlib.Path(base) / binary_name
        if candidate_path.exists():
            return str(candidate_path)

    which = shutil.which(binary_name)
    if which:
        return which

    return str(pathlib.Path(candidates[0]) / binary_name) if candidates else "-"


def unique_paths(paths: Iterable[pathlib.Path]) -> list[pathlib.Path]:
    ordered: list[pathlib.Path] = []
    seen: set[str] = set()
    for path in paths:
        expanded = path.expanduser()
        key = str(expanded)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(expanded)
    return ordered


@lru_cache(maxsize=1)
def get_dotfile_paths() -> list[pathlib.Path]:
    home = pathlib.Path.home()
    return [home / name for name in DOTFILES_TO_SCAN]


def parse_path_entries(raw_path: str) -> list[pathlib.Path]:
    entries: list[pathlib.Path] = []
    for part in raw_path.split(os.pathsep):
        value = part.strip()
        if not value:
            continue
        value = value.replace("\\ ", " ")
        value = value.replace("${HOME}", str(pathlib.Path.home()))
        value = value.replace("$HOME", str(pathlib.Path.home()))
        if value.startswith("~"):
            value = os.path.expanduser(value)
        if "$" in value:
            continue
        entries.append(pathlib.Path(value))
    return entries


def parse_alias_line(line: str) -> tuple[str, str] | None:
    match = re.match(r"^alias(?:\s+--)?\s+([^=\s]+)=(.*)$", line.strip())
    if not match:
        return None
    name = match.group(1).strip()
    value = match.group(2).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return name, value


@lru_cache(maxsize=1)
def extract_path_entries_and_aliases_from_interactive_shell() -> tuple[list[pathlib.Path], dict[str, str]]:
    shell = os.environ.get("SHELL") or "zsh"
    marker = "__CODPATH__"
    output = run_command(
        [
            shell,
            "-lic",
            f'printf "{marker}%s\\n" "$PATH"; alias -L 2>/dev/null || alias 2>/dev/null',
        ]
    )
    if output is None:
        return [], {}

    path_entries: list[pathlib.Path] = []
    aliases: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith(marker):
            path_entries.extend(parse_path_entries(line[len(marker) :]))
            continue
        parsed_alias = parse_alias_line(line)
        if parsed_alias:
            aliases[parsed_alias[0]] = parsed_alias[1]
    return unique_paths(path_entries), aliases


@lru_cache(maxsize=1)
def extract_path_entries_and_aliases_from_dotfiles() -> tuple[list[pathlib.Path], dict[str, str]]:
    path_entries: list[pathlib.Path] = []
    aliases: dict[str, str] = {}

    for file_path in get_dotfile_paths():
        if not file_path.exists():
            continue

        try:
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            alias_match = parse_alias_line(line)
            if alias_match:
                aliases[alias_match[0]] = alias_match[1]

            if "PATH" not in line or "=" not in line:
                continue

            path_assign = re.search(r"(?:^|\s)(?:export\s+)?PATH\s*=\s*(.+)$", line)
            if not path_assign:
                continue

            rhs = path_assign.group(1).strip()
            if len(rhs) >= 2 and rhs[0] == rhs[-1] and rhs[0] in ("'", '"'):
                rhs = rhs[1:-1]
            rhs = rhs.replace("$PATH:", "").replace(":$PATH", "").replace("$PATH", "")
            path_entries.extend(parse_path_entries(rhs))

    return unique_paths(path_entries), aliases


def path_is_in_home(path: pathlib.Path) -> bool:
    home = pathlib.Path.home()
    return path_is_within(path.expanduser(), home)


@lru_cache(maxsize=1)
def collect_home_path_directories() -> list[pathlib.Path]:
    env_paths = parse_path_entries(os.environ.get("PATH", ""))
    shell_paths, _ = extract_path_entries_and_aliases_from_interactive_shell()
    dotfile_paths, _ = extract_path_entries_and_aliases_from_dotfiles()
    combined = unique_paths(env_paths + shell_paths + dotfile_paths)
    return [p for p in combined if path_is_in_home(p)]


def collect_path_home_rows() -> list[Row]:
    rows: list[Row] = []
    for path_dir in collect_home_path_directories():
        if not path_dir.exists() or not path_dir.is_dir():
            continue

        for entry in sorted(path_dir.iterdir()):
            if entry.name.startswith("."):
                continue
            try:
                is_exec = entry.is_file() and os.access(str(entry), os.X_OK)
            except OSError:
                continue
            if not is_exec:
                continue
            rows.append(
                Row(
                    tool="path-home",
                    name=entry.name,
                    version="-",
                    description="Executable found on PATH inside home directory",
                    location=str(entry),
                )
            )
    return rows


def resolve_alias_target(expansion: str) -> str | None:
    try:
        tokens = shlex.split(expansion, posix=True)
    except ValueError:
        tokens = expansion.strip().split()
    if not tokens:
        return None

    wrappers = {"command", "builtin", "noglob", "nocorrect", "env", "time", "sudo"}
    while tokens and tokens[0] in wrappers:
        tokens = tokens[1:]
    if not tokens:
        return None

    command = tokens[0]
    if command.startswith("~") or command.startswith("/"):
        candidate = os.path.expanduser(command)
        return candidate if pathlib.Path(candidate).exists() else None
    if "/" in command:
        return None
    return shutil.which(command)


def collect_alias_rows() -> list[Row]:
    _, shell_aliases = extract_path_entries_and_aliases_from_interactive_shell()
    _, dotfile_aliases = extract_path_entries_and_aliases_from_dotfiles()
    aliases = {**dotfile_aliases, **shell_aliases}

    rows: list[Row] = []
    for alias_name, expansion in aliases.items():
        target = resolve_alias_target(expansion)
        if not target:
            continue
        target_path = pathlib.Path(target).expanduser()
        if not path_is_in_home(target_path):
            continue
        rows.append(
            Row(
                tool="alias",
                name=alias_name,
                version="-",
                description=f"Alias to: {expansion}",
                location=str(target_path),
            )
        )
    return rows


def canonicalize_location(location: str) -> str:
    path = pathlib.Path(location).expanduser()
    try:
        if path.exists():
            return str(path.resolve())
    except OSError:
        return str(path)
    return str(path)


def filter_path_home_rows(path_home_rows: list[Row], existing_rows: list[Row]) -> list[Row]:
    existing_names = {row.name for row in existing_rows}
    existing_locations = {canonicalize_location(row.location) for row in existing_rows}

    filtered: list[Row] = []
    for row in path_home_rows:
        if row.name in existing_names:
            continue
        if canonicalize_location(row.location) in existing_locations:
            continue
        filtered.append(row)

    return filtered


def safe_distributions(paths: list[pathlib.Path] | None = None) -> list[object]:
    try:
        if paths:
            return list(importlib_metadata.distributions(path=[str(p) for p in paths]))
        return list(importlib_metadata.distributions())
    except Exception:
        return []


def find_site_packages(prefix: pathlib.Path) -> list[pathlib.Path]:
    if not prefix.exists():
        return []
    return sorted(p for p in prefix.glob("lib/python*/site-packages") if p.exists())


def collect_python_rows_from_distributions(
    tool: str,
    distributions: Iterable[object],
    script_dirs: list[str],
    allowed_distribution_names: set[str] | None = None,
    description_prefix: str | None = None,
) -> list[Row]:
    rows: list[Row] = []
    for dist in distributions:
        try:
            metadata = dist.metadata
            entry_points = dist.entry_points
            version = dist.version or "-"
        except Exception:
            continue

        package_name = str(metadata.get("Name") or "").strip()
        if allowed_distribution_names is not None:
            if normalize_name(package_name) not in allowed_distribution_names:
                continue

        console_scripts = [ep for ep in entry_points if ep.group == "console_scripts"]
        if not console_scripts:
            continue

        summary = str(metadata.get("Summary") or "").strip() or "-"
        description = summary
        if description_prefix:
            description = (
                f"{description_prefix}; {summary}" if summary != "-" else description_prefix
            )

        for ep in console_scripts:
            rows.append(
                Row(
                    tool=tool,
                    name=ep.name,
                    version=version,
                    description=description,
                    location=resolve_binary_path(ep.name, script_dirs),
                )
            )
    return rows


def is_probably_version_text(text: str) -> bool:
    value = text.strip()
    return bool(re.fullmatch(r"v?\d+(?:\.\d+){1,3}(?:[-+][A-Za-z0-9_.-]+)?", value))


def parse_cargo_info_description(output: str, crate_name: str) -> str | None:
    non_empty_lines = [line.strip() for line in output.splitlines() if line.strip()]

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.lower().startswith("description:"):
            description = line.split(":", 1)[1].strip()
            if description and not is_probably_version_text(description):
                return description

        summary_match = re.match(rf"^{re.escape(crate_name)}\s*#\s*(.+)$", line)
        if summary_match:
            description = summary_match.group(1).strip()
            if description and not is_probably_version_text(description):
                return description

    # Some cargo versions print summary as the second non-empty line.
    if len(non_empty_lines) >= 2:
        candidate = non_empty_lines[1]
        if (
            ":" not in candidate
            and "#" not in candidate
            and not is_probably_version_text(candidate)
        ):
            return candidate

    return None


def parse_cargo_search_description(output: str, crate_name: str) -> str | None:
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        match = re.match(r'^([^\s=]+)\s*=\s*"[^"]+"\s*(?:#\s*(.+))?$', line)
        if not match:
            continue
        if match.group(1) != crate_name:
            continue
        description = (match.group(2) or "").strip()
        if description and not is_probably_version_text(description):
            return description
    return None


@lru_cache(maxsize=512)
def get_cargo_crate_description(crate_name: str) -> str:
    global CARGO_DESCRIPTION_LOOKUPS_DISABLED
    if CARGO_DESCRIPTION_LOOKUPS_DISABLED:
        return f"From crate {crate_name}"

    info_output = run_command(["cargo", "info", crate_name], timeout_seconds=8)
    if info_output:
        info_description = parse_cargo_info_description(info_output, crate_name)
        if info_description:
            return info_description

    search_output = run_command(
        ["cargo", "search", crate_name, "--limit", "1"], timeout_seconds=8
    )
    if search_output:
        search_description = parse_cargo_search_description(search_output, crate_name)
        if search_description:
            return search_description

    CARGO_DESCRIPTION_LOOKUPS_DISABLED = True
    return f"From crate {crate_name}"


def collect_cargo_rows() -> list[Row]:
    output = run_command(["cargo", "install", "--list"])
    if output is None:
        return []

    rows: list[Row] = []
    header_re = re.compile(r"^(\S+)\s+v([^:\s]+)(?:\s+\(.+\))?:$")
    crate_name = ""
    crate_version = ""
    crate_description = "-"
    cargo_bin = os.path.expanduser("~/.cargo/bin")

    for raw_line in output.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue

        header = header_re.match(line.strip())
        if header:
            crate_name = header.group(1)
            crate_version = header.group(2)
            crate_description = get_cargo_crate_description(crate_name)
            continue

        if not raw_line.startswith((" ", "\t")) or not crate_name:
            continue

        for binary_name in [x.strip() for x in line.strip().split(",") if x.strip()]:
            rows.append(
                Row(
                    tool="cargo",
                    name=binary_name,
                    version=crate_version,
                    description=crate_description,
                    location=resolve_binary_path(binary_name, [cargo_bin]),
                    crate=crate_name,
                )
            )

    return rows


def collect_pip_rows() -> list[Row]:
    if shutil.which("python3") is None:
        return []

    script_dirs = [
        sysconfig.get_path("scripts") or "",
        os.path.dirname(sys.executable),
        "/usr/local/bin",
        os.path.expanduser("~/.local/bin"),
    ]

    user_site = pathlib.Path(site.getusersitepackages())
    distributions: list[object] = []
    for dist in safe_distributions():
        try:
            location = pathlib.Path(str(dist.locate_file("")))
        except Exception:
            distributions.append(dist)
            continue
        if not path_is_within(location, user_site):
            distributions.append(dist)

    return collect_python_rows_from_distributions(
        tool="pip",
        distributions=distributions,
        script_dirs=script_dirs,
    )


def collect_pip_user_rows() -> list[Row]:
    if shutil.which("python3") is None:
        return []

    user_site = pathlib.Path(site.getusersitepackages())
    if not user_site.exists():
        return []

    user_names: set[str] | None = None
    pip_user_output = run_command(
        [sys.executable, "-m", "pip", "list", "--user", "--format=json"]
    )
    if pip_user_output:
        try:
            packages = json.loads(pip_user_output)
            user_names = {
                normalize_name(str(item.get("name", "")))
                for item in packages
                if str(item.get("name", "")).strip()
            }
        except json.JSONDecodeError:
            user_names = None

    script_dirs = [
        os.path.join(site.USER_BASE, "bin"),
        os.path.expanduser("~/.local/bin"),
        sysconfig.get_path("scripts") or "",
    ]
    return collect_python_rows_from_distributions(
        tool="pip-user",
        distributions=safe_distributions([user_site]),
        script_dirs=script_dirs,
        allowed_distribution_names=user_names,
    )


def collect_pipx_rows() -> list[Row]:
    rows = collect_pipx_rows_from_json()
    if rows:
        return rows
    return collect_pipx_rows_from_filesystem()


def collect_pipx_rows_from_json() -> list[Row]:
    output = run_command(["pipx", "list", "--json"])
    if output is None:
        return []

    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return []

    bin_dir = os.path.expanduser("~/.local/bin")
    rows: list[Row] = []
    venvs = data.get("venvs", {})
    if not isinstance(venvs, dict):
        return []

    for fallback_name, details in venvs.items():
        if not isinstance(details, dict):
            continue
        metadata = details.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        main_package = metadata.get("main_package", {})
        if not isinstance(main_package, dict):
            main_package = {}

        package_ref = str(main_package.get("package_or_url") or fallback_name)
        version = str(main_package.get("package_version") or "-")
        apps = main_package.get("apps") or []
        if not isinstance(apps, list):
            continue

        for app in apps:
            app_name = str(app).strip()
            if not app_name:
                continue
            rows.append(
                Row(
                    tool="pipx",
                    name=app_name,
                    version=version,
                    description=f"pipx package {package_ref}",
                    location=resolve_binary_path(app_name, [bin_dir]),
                )
            )

    return rows


def collect_pipx_rows_from_filesystem() -> list[Row]:
    venv_root = pathlib.Path("~/.local/pipx/venvs").expanduser()
    if not venv_root.exists():
        return []

    rows: list[Row] = []
    for venv_dir in sorted(p for p in venv_root.iterdir() if p.is_dir()):
        site_packages = find_site_packages(venv_dir)
        if not site_packages:
            continue

        rows.extend(
            collect_python_rows_from_distributions(
                tool="pipx",
                distributions=safe_distributions(site_packages),
                script_dirs=[os.path.expanduser("~/.local/bin"), str(venv_dir / "bin")],
                description_prefix=f"From pipx venv {venv_dir.name}",
            )
        )
    return rows


def collect_uv_rows() -> list[Row]:
    tool_dir_output = run_command(["uv", "tool", "dir"])
    if tool_dir_output is None:
        return []

    tool_dir = pathlib.Path(tool_dir_output.strip()).expanduser()
    if not tool_dir.exists():
        return []

    rows: list[Row] = []
    for env_dir in sorted(p for p in tool_dir.iterdir() if p.is_dir()):
        site_packages = find_site_packages(env_dir)
        if not site_packages:
            continue
        rows.extend(
            collect_python_rows_from_distributions(
                tool="uv",
                distributions=safe_distributions(site_packages),
                script_dirs=[os.path.expanduser("~/.local/bin"), str(env_dir / "bin")],
                description_prefix=f"From uv tool env {env_dir.name}",
            )
        )
    return rows


def collect_conda_rows() -> list[Row]:
    prefixes: list[pathlib.Path] = []
    current_prefix = os.environ.get("CONDA_PREFIX")
    if current_prefix:
        prefixes.append(pathlib.Path(current_prefix).expanduser())

    base_output = run_command(["conda", "info", "--base"])
    if base_output:
        prefixes.append(pathlib.Path(base_output.strip()).expanduser())

    unique_prefixes: list[pathlib.Path] = []
    seen: set[str] = set()
    for prefix in prefixes:
        key = str(prefix.resolve()) if prefix.exists() else str(prefix)
        if key in seen:
            continue
        seen.add(key)
        unique_prefixes.append(prefix)

    rows: list[Row] = []
    for prefix in unique_prefixes:
        site_packages = find_site_packages(prefix)
        if not site_packages:
            continue
        script_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
        rows.extend(
            collect_python_rows_from_distributions(
                tool="conda",
                distributions=safe_distributions(site_packages),
                script_dirs=[str(script_dir)],
                description_prefix=f"From conda env {prefix.name}",
            )
        )

    return rows


def parse_brew_version() -> str:
    output = run_command(["brew", "--version"])
    if not output:
        return "-"
    first_line = output.splitlines()[0].strip() if output.splitlines() else ""
    parts = first_line.split()
    if len(parts) >= 2:
        return parts[1]
    return "-"


@lru_cache(maxsize=1)
def get_brew_installed_maps() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    output = run_command(["brew", "info", "--json=v2", "--installed"], timeout_seconds=20)
    if not output:
        return {}, {}

    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return {}, {}

    formula_map: dict[str, dict[str, str]] = {}
    for formula in data.get("formulae", []):
        if not isinstance(formula, dict):
            continue

        name = str(formula.get("name", "")).strip()
        if not name:
            continue

        description = str(formula.get("desc", "")).strip() or f"Homebrew formula {name}"
        version = "-"

        linked_keg = str(formula.get("linked_keg") or "").strip()
        if linked_keg:
            version = linked_keg
        else:
            installed = formula.get("installed", [])
            if isinstance(installed, list) and installed:
                last_installed = installed[-1]
                if isinstance(last_installed, dict):
                    version = str(last_installed.get("version", "")).strip() or version

            if version == "-":
                versions = formula.get("versions", {})
                if isinstance(versions, dict):
                    version = str(versions.get("stable", "")).strip() or version

        formula_map[name] = {"version": version, "description": description}

    cask_map: dict[str, dict[str, str]] = {}
    for cask in data.get("casks", []):
        if not isinstance(cask, dict):
            continue

        token = str(cask.get("token", "")).strip() or str(cask.get("name", "")).strip()
        if not token:
            continue

        raw_desc = cask.get("desc", "")
        if isinstance(raw_desc, list):
            description = " / ".join(str(x).strip() for x in raw_desc if str(x).strip())
        else:
            description = str(raw_desc).strip()
        if not description:
            description = f"Homebrew cask {token}"

        version = str(cask.get("version", "")).strip() or "-"
        cask_map[token] = {"version": version, "description": description}

    return formula_map, cask_map


def infer_brew_package_from_path(
    resolved_path: pathlib.Path, brew_prefix: pathlib.Path
) -> tuple[str | None, str | None, str | None]:
    try:
        rel_parts = resolved_path.resolve().relative_to(brew_prefix.resolve()).parts
    except (OSError, ValueError):
        return None, None, None

    if len(rel_parts) >= 3 and rel_parts[0] == "Cellar":
        return "formula", rel_parts[1], rel_parts[2]
    if len(rel_parts) >= 3 and rel_parts[0] == "Caskroom":
        return "cask", rel_parts[1], rel_parts[2]
    if len(rel_parts) >= 2 and rel_parts[0] == "opt":
        return "formula", rel_parts[1], None
    return None, None, None


def collect_brew_rows() -> list[Row]:
    if shutil.which("brew") is None:
        return []

    prefix_output = run_command(["brew", "--prefix"])
    if not prefix_output:
        return []
    brew_prefix = pathlib.Path(prefix_output.strip()).expanduser()

    formula_map, cask_map = get_brew_installed_maps()
    brew_version = parse_brew_version()

    rows: list[Row] = []
    for bin_subdir in ("bin", "sbin"):
        bin_dir = brew_prefix / bin_subdir
        if not bin_dir.exists() or not bin_dir.is_dir():
            continue

        for entry in sorted(bin_dir.iterdir()):
            if entry.name.startswith("."):
                continue
            try:
                if not (entry.is_file() or entry.is_symlink()):
                    continue
            except OSError:
                continue
            if not os.access(str(entry), os.X_OK):
                continue

            try:
                resolved = entry.resolve()
            except OSError:
                continue

            package_type, package_name, package_version = infer_brew_package_from_path(
                resolved, brew_prefix
            )

            if entry.name == "brew":
                version = brew_version
                description = "The Missing Package Manager for macOS"
            elif package_type == "formula" and package_name:
                meta = formula_map.get(package_name, {})
                version = package_version or str(meta.get("version", "-")).strip() or "-"
                description = (
                    str(meta.get("description", "")).strip() or f"Homebrew formula {package_name}"
                )
            elif package_type == "cask" and package_name:
                meta = cask_map.get(package_name, {})
                version = package_version or str(meta.get("version", "-")).strip() or "-"
                description = (
                    str(meta.get("description", "")).strip() or f"Homebrew cask {package_name}"
                )
            else:
                version = "-"
                description = "Homebrew-installed executable"

            rows.append(
                Row(
                    tool="brew",
                    name=entry.name,
                    version=version,
                    description=description,
                    location=str(entry),
                )
            )

    return rows


def parse_go_binary_metadata(binary_path: pathlib.Path) -> tuple[str, str] | None:
    output = run_command(["go", "version", "-m", str(binary_path)])
    if output is None:
        return None

    module_path = "-"
    module_version = "-"
    package_path = "-"

    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or "\t" not in stripped:
            continue

        parts = stripped.split("\t")
        key = parts[0]
        if key == "path" and len(parts) >= 2:
            package_path = parts[1]
        elif key == "mod" and len(parts) >= 2:
            module_path = parts[1]
            if len(parts) >= 3:
                module_version = parts[2]

    if module_path != "-":
        return module_version, f"Go module {module_path}"
    if package_path != "-":
        return "-", f"Go package {package_path}"
    return "-", "Go binary"


def list_go_bin_dirs() -> list[pathlib.Path]:
    directories: list[pathlib.Path] = []
    seen: set[str] = set()

    gobin_output = run_command(["go", "env", "GOBIN"])
    if gobin_output:
        gobin = gobin_output.strip()
        if gobin:
            gobin_path = pathlib.Path(gobin).expanduser()
            gobin_key = str(gobin_path)
            if gobin_key not in seen:
                seen.add(gobin_key)
                directories.append(gobin_path)

    gopath_output = run_command(["go", "env", "GOPATH"])
    if gopath_output:
        for path_value in gopath_output.strip().split(os.pathsep):
            candidate = path_value.strip()
            if not candidate:
                continue
            bin_path = pathlib.Path(candidate).expanduser() / "bin"
            key = str(bin_path)
            if key in seen:
                continue
            seen.add(key)
            directories.append(bin_path)

    return directories


def collect_go_rows() -> list[Row]:
    if shutil.which("go") is None:
        return []

    rows: list[Row] = []
    for bin_dir in list_go_bin_dirs():
        if not bin_dir.exists() or not bin_dir.is_dir():
            continue
        for entry in sorted(bin_dir.iterdir()):
            if entry.name.startswith(".") or not entry.is_file():
                continue
            if not os.access(entry, os.X_OK):
                continue

            metadata = parse_go_binary_metadata(entry)
            if metadata is None:
                continue
            version, description = metadata
            rows.append(
                Row(
                    tool="go",
                    name=entry.name,
                    version=version,
                    description=description,
                    location=str(entry),
                )
            )

    return rows


def iter_node_package_dirs(root: pathlib.Path) -> list[pathlib.Path]:
    if not root.exists():
        return []

    package_dirs: list[pathlib.Path] = []
    for item in root.iterdir():
        if item.name.startswith("."):
            continue
        if item.name.startswith("@") and item.is_dir():
            package_dirs.extend(p for p in item.iterdir() if p.is_dir())
            continue
        if item.is_dir():
            package_dirs.append(item)
    return package_dirs


def collect_node_rows(tool: str, node_root: pathlib.Path, node_bin: str) -> list[Row]:
    if not node_root.exists():
        return []

    rows: list[Row] = []
    for pkg_dir in iter_node_package_dirs(node_root):
        package_json = pkg_dir / "package.json"
        if not package_json.exists():
            continue

        try:
            data = json.loads(package_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        bin_field = data.get("bin")
        if not bin_field:
            continue

        package_name = str(data.get("name", pkg_dir.name))
        version = str(data.get("version", "-"))
        description = str(data.get("description", "-")).strip() or "-"

        if isinstance(bin_field, str):
            bins = {package_name.split("/")[-1]: bin_field}
        elif isinstance(bin_field, dict):
            bins = {str(k): str(v) for k, v in bin_field.items()}
        else:
            continue

        for binary_name in bins:
            rows.append(
                Row(
                    tool=tool,
                    name=binary_name,
                    version=version,
                    description=description,
                    location=resolve_binary_path(binary_name, [node_bin]),
                )
            )

    return rows


def collect_npm_rows() -> list[Row]:
    npm_root_output = run_command(["npm", "root", "-g"])
    npm_prefix_output = run_command(["npm", "prefix", "-g"])
    if npm_root_output is None or npm_prefix_output is None:
        return []

    npm_root = pathlib.Path(npm_root_output.strip()).expanduser()
    npm_bin = str(pathlib.Path(npm_prefix_output.strip()).expanduser() / "bin")
    return collect_node_rows("npm", npm_root, npm_bin)


def collect_pnpm_rows() -> list[Row]:
    pnpm_root_output = run_command(["pnpm", "root", "-g"])
    if pnpm_root_output is None:
        return []

    pnpm_bin_output = run_command(["pnpm", "bin", "-g"])
    pnpm_root = pathlib.Path(pnpm_root_output.strip()).expanduser()
    pnpm_bin = (
        pnpm_bin_output.strip()
        if pnpm_bin_output and pnpm_bin_output.strip()
        else str(pathlib.Path.home() / ".local" / "share" / "pnpm")
    )
    return collect_node_rows("pnpm", pnpm_root, pnpm_bin)


def collect_yarn_rows() -> list[Row]:
    yarn_global_output = run_command(["yarn", "global", "dir"])
    if yarn_global_output is None:
        return []

    yarn_global_dir = pathlib.Path(yarn_global_output.strip()).expanduser()
    yarn_root = yarn_global_dir / "node_modules"
    yarn_bin = str(yarn_root / ".bin")
    return collect_node_rows("yarn", yarn_root, yarn_bin)


def collect_bun_rows() -> list[Row]:
    bun_root = pathlib.Path("~/.bun/install/global/node_modules").expanduser()
    bun_bin = str(pathlib.Path("~/.bun/bin").expanduser())
    return collect_node_rows("bun", bun_root, bun_bin)


def should_colorize(color_mode: str) -> bool:
    if color_mode == "always":
        return True
    if color_mode == "never":
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return sys.stdout.isatty()


def colorize_tool(tool_text: str, tool_name: str, use_color: bool) -> str:
    color_code = TOOL_COLORS.get(tool_name)
    if not use_color or not color_code:
        return tool_text
    return f"\033[{color_code}m{tool_text}\033[0m"


def print_table(rows: list[Row], use_color: bool) -> None:
    headers = ["tool", "name", "crate", "version", "description", "location"]
    widths = [len(h) for h in headers]

    for row in rows:
        values = [row.tool, row.name, row.crate, row.version, row.description, row.location]
        for i, cell in enumerate(values):
            widths[i] = max(widths[i], len(str(cell)))

    separator = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(separator)
    print("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print(separator)

    for row in rows:
        rendered_tool = colorize_tool(row.tool.ljust(widths[0]), row.tool, use_color)
        values = [
            rendered_tool,
            row.name.ljust(widths[1]),
            row.crate.ljust(widths[2]),
            row.version.ljust(widths[3]),
            row.description.ljust(widths[4]),
            row.location.ljust(widths[5]),
        ]
        print("| " + " | ".join(values) + " |")

    print(separator)


def dedupe_and_sort(rows: list[Row]) -> list[Row]:
    unique = {(r.tool, r.name, r.crate, r.version, r.description, r.location): r for r in rows}
    unique_rows = list(unique.values())
    tool_occurrences = Counter(row.tool for row in unique_rows)
    path_cli_tools = {"path-home", "path-cli"}

    return sorted(
        unique_rows,
        key=lambda r: (
            r.tool in path_cli_tools,
            -tool_occurrences[r.tool],
            TOOL_ORDER.get(r.tool, 500),
            r.tool.lower(),
            r.name.lower(),
            r.location.lower(),
        ),
    )


def get_providers() -> list[Provider]:
    return [
        Provider("cargo", "collecting cargo binaries", collect_cargo_rows),
        Provider("go", "collecting go binaries", collect_go_rows),
        Provider("brew", "collecting homebrew binaries", collect_brew_rows),
        Provider("alias", "collecting shell aliases", collect_alias_rows),
        Provider("pip", "collecting python global scripts", collect_pip_rows),
        Provider("pip-user", "collecting python user scripts", collect_pip_user_rows),
        Provider("pipx", "collecting pipx binaries", collect_pipx_rows),
        Provider("uv", "collecting uv tool binaries", collect_uv_rows),
        Provider("conda", "collecting conda scripts", collect_conda_rows),
        Provider("npm", "collecting npm binaries", collect_npm_rows),
        Provider("pnpm", "collecting pnpm binaries", collect_pnpm_rows),
        Provider("yarn", "collecting yarn binaries", collect_yarn_rows),
        Provider("bun", "collecting bun binaries", collect_bun_rows),
        Provider("path-home", "collecting executables from home PATH", collect_path_home_rows),
    ]


def should_show_progress(progress_mode: str) -> bool:
    if progress_mode == "always":
        return True
    if progress_mode == "never":
        return False
    return sys.stderr.isatty()


def resolve_worker_count(requested: int | None, provider_count: int) -> int:
    if requested is not None:
        return max(1, min(requested, provider_count))
    return max(1, min(provider_count, max(4, os.cpu_count() or 4)))


def collect_provider_rows(provider: Provider, progress: ProgressLogger) -> list[Row]:
    start = time.monotonic()
    progress.update(provider.name, "running", provider.status_text)
    try:
        rows = provider.collect()
    except Exception as exc:
        progress.update(provider.name, "failed", f"{exc.__class__.__name__}: {exc}")
        return []
    elapsed = time.monotonic() - start
    noun = "row" if len(rows) == 1 else "rows"
    progress.update(provider.name, "done", f"{len(rows)} {noun} in {elapsed:.1f}s")
    return rows


def collect_all_rows(
    providers: list[Provider], progress: ProgressLogger, workers: int
) -> dict[str, list[Row]]:
    progress.start(providers, workers)

    collected: dict[str, list[Row]] = {provider.name: [] for provider in providers}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_provider = {
            executor.submit(collect_provider_rows, provider, progress): provider
            for provider in providers
        }
        for future in concurrent.futures.as_completed(future_to_provider):
            provider = future_to_provider[future]
            try:
                collected[provider.name] = future.result()
            except Exception as exc:
                progress.update(provider.name, "failed", f"{exc.__class__.__name__}: {exc}")
                collected[provider.name] = []
    return collected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List globally installed binaries from common package managers."
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="Color mode for provider names (default: auto).",
    )
    parser.add_argument(
        "--progress",
        choices=["auto", "always", "never"],
        default="auto",
        help="Show provider status updates on stderr (default: auto).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of provider workers (default: auto).",
    )
    args = parser.parse_args()
    if args.workers is not None and args.workers <= 0:
        parser.error("--workers must be a positive integer")
    return args


def main() -> int:
    args = parse_args()
    providers = get_providers()
    progress = ProgressLogger(
        enabled=should_show_progress(args.progress),
        dynamic=sys.stderr.isatty(),
    )
    workers = resolve_worker_count(args.workers, len(providers))

    by_provider = collect_all_rows(providers, progress, workers)

    primary_provider_names = [provider.name for provider in providers if provider.name != "path-home"]
    primary_rows = dedupe_and_sort(
        [row for name in primary_provider_names for row in by_provider.get(name, [])]
    )
    path_home_rows = filter_path_home_rows(by_provider.get("path-home", []), primary_rows)
    rows = dedupe_and_sort(primary_rows + path_home_rows)

    if not rows:
        print(
            "No global binaries found (checked cargo, go, brew, path-home, alias, pip, pip-user, pipx, uv, conda, npm, pnpm, yarn, bun).",
            file=sys.stderr,
        )
        return 1

    print_table(rows, use_color=should_colorize(args.color))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
