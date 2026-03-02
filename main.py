#!/usr/bin/env python3
"""
repo_outline.py — Production-grade CLI tool that generates a structured
directory + code outline view of a local or GitHub repository.

Usage:
    python repo_outline.py <path_or_url>
    python repo_outline.py <path_or_url> --json
    python repo_outline.py <path_or_url> --output my_outline.txt
    python repo_outline.py <path_or_url> --json --output my_outline.json

Supports:
    - Local file path           e.g. ./src/app.py
    - Local directory path      e.g. ./my-project
    - GitHub repo URL           https://github.com/user/repo
    - GitHub subdirectory URL   https://github.com/user/repo/tree/main/src/utils
    - GitHub single file URL    https://github.com/user/repo/blob/main/src/app.py

Output:
    By default writes to  output.txt  (or output.json with --json).
    Use --output <path> to specify a custom file.
    Pass --stdout to print to the terminal instead of a file.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class MethodInfo:
    name: str
    is_async: bool = False

@dataclass
class ClassInfo:
    name: str
    bases: list[str] = field(default_factory=list)
    methods: list[MethodInfo] = field(default_factory=list)

@dataclass
class FunctionInfo:
    name: str
    is_async: bool = False

@dataclass
class FileOutline:
    classes: list[ClassInfo] = field(default_factory=list)
    functions: list[FunctionInfo] = field(default_factory=list)

@dataclass
class TreeNode:
    name: str
    is_dir: bool
    children: list["TreeNode"] = field(default_factory=list)
    outline: Optional[FileOutline] = None  # Only for supported source files

    def to_dict(self) -> dict:
        d: dict = {"name": self.name, "type": "directory" if self.is_dir else "file"}
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        if self.outline:
            d["outline"] = _outline_to_dict(self.outline)
        return d


def _outline_to_dict(outline: FileOutline) -> dict:
    return {
        "classes": [
            {
                "name": cls.name,
                "bases": cls.bases,
                "methods": [
                    {"name": m.name, "is_async": m.is_async}
                    for m in cls.methods
                ],
            }
            for cls in outline.classes
        ],
        "functions": [
            {"name": fn.name, "is_async": fn.is_async}
            for fn in outline.functions
        ],
    }


# ---------------------------------------------------------------------------
# GitHub URL Parsing
# ---------------------------------------------------------------------------

@dataclass
class GitHubRef:
    owner: str
    repo: str
    branch: str
    subdir: str      # Empty string means root; for files this is the full file path
    is_file: bool = False  # True when the URL points to a single file (/blob/ URLs)


def parse_github_url(url: str) -> Optional[GitHubRef]:
    """
    Parse a GitHub URL into its components.

    Handles:
      https://github.com/owner/repo
      https://github.com/owner/repo.git
      https://github.com/owner/repo/tree/branch
      https://github.com/owner/repo/tree/branch/sub/dir
      https://github.com/owner/repo/tree/branch/deep/nested/path

    The segment immediately after /tree/ is always the branch name;
    everything after that is the subdirectory path.
    """
    # Normalise URL: strip trailing slashes before parsing so that
    # https://github.com/user/repo/blob/main/src/utils/
    # is treated identically to the same URL without the trailing slash.
    url = url.rstrip("/")

    parsed = urlparse(url)
    if parsed.netloc not in ("github.com", "www.github.com"):
        return None

    # Strip leading slash; filter empty segments caused by trailing slashes
    parts = [p for p in parsed.path.lstrip("/").split("/") if p]

    if len(parts) < 2:
        return None

    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    branch = "main"   # sensible default when no /tree/ segment
    subdir = ""

    # parts[2] is 'tree' (directory) or 'blob' (single file)
    is_file = False
    if len(parts) >= 4 and parts[2] in ("tree", "blob"):
        is_file = parts[2] == "blob"
        branch = parts[3]
        # Everything after the branch segment forms the subdir/file path
        subdir = "/".join(parts[4:]) if len(parts) > 4 else ""

    return GitHubRef(owner=owner, repo=repo, branch=branch, subdir=subdir, is_file=is_file)


# ---------------------------------------------------------------------------
# Repository Fetching
# ---------------------------------------------------------------------------

def clone_repository(ref: GitHubRef, target_dir: Path) -> Path:
    """
    Clone a GitHub repository into target_dir using a shallow clone.

    - Single file  (/blob/ URL): sparse-checkout the exact file, return its Path.
    - Subdirectory (/tree/ URL with subdir): sparse-checkout that subtree, return dir Path.
    - Full repo    (no subdir): full shallow clone, return repo root Path.
    """
    clone_url = f"https://github.com/{ref.owner}/{ref.repo}.git"
    repo_dir = target_dir / ref.repo

    def _run(cmd: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:  # type: ignore[type-arg]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd) if cwd else None)

    def _sparse_clone(pattern: str, label: str) -> None:
        """Initialise a sparse checkout into repo_dir with the given glob pattern."""
        print(f"[info] Sparse-cloning {clone_url} (branch: {ref.branch}, {label}) …", file=sys.stderr)
        repo_dir.mkdir(parents=True, exist_ok=True)

        for cmd in [
            ["git", "init"],
            ["git", "remote", "add", "origin", clone_url],
            ["git", "config", "core.sparseCheckout", "true"],
        ]:
            r = _run(cmd, cwd=repo_dir)
            if r.returncode != 0:
                raise RuntimeError(f"git command failed ({' '.join(cmd)}):\n{r.stderr.strip()}")

        sparse_info = repo_dir / ".git" / "info" / "sparse-checkout"
        sparse_info.parent.mkdir(parents=True, exist_ok=True)
        sparse_info.write_text(pattern + "\n")

        pull = _run(["git", "pull", "--depth", "1", "origin", ref.branch], cwd=repo_dir)
        if pull.returncode != 0:
            pull2 = _run(["git", "pull", "--depth", "1", "origin"], cwd=repo_dir)
            if pull2.returncode != 0:
                raise RuntimeError(f"Failed to pull repository:\n{pull2.stderr.strip()}")

    if ref.is_file and ref.subdir:
        # ----------------------------------------------------------------
        # GitHub /blob/ URL — usually a single file, but GitHub also accepts
        # /blob/ for directories (e.g. when a trailing slash is appended or
        # the user copies a blob URL for a folder). We sparse-checkout the
        # path, then auto-detect whether it resolved to a file or a directory.
        # ----------------------------------------------------------------
        _sparse_clone(pattern=ref.subdir, label=f"file: {ref.subdir}")
        result_path = repo_dir / ref.subdir

        if result_path.is_file():
            # Normal case: genuinely a single file
            return result_path

        if result_path.is_dir():
            # /blob/ URL actually points to a directory — treat it as subdir
            print(
                f"[info] '{ref.subdir}' resolved to a directory — processing as subdirectory.",
                file=sys.stderr,
            )
            return result_path

        # Neither file nor dir materialised — try again with wildcard pattern
        # (some git versions need `path/*` to populate the directory itself)
        _sparse_clone(pattern=f"{ref.subdir}/*", label=f"subdir fallback: {ref.subdir}")
        result_path = repo_dir / ref.subdir
        if result_path.exists():
            return result_path

        raise FileNotFoundError(
            f"'{ref.subdir}' was not found in repository "
            f"'{ref.owner}/{ref.repo}' on branch '{ref.branch}'.\n"
            f"Verify the URL points to an existing file or directory."
        )

    elif ref.subdir:
        # ----------------------------------------------------------------
        # Subdirectory sparse checkout  (GitHub /tree/ URL with a path)
        # ----------------------------------------------------------------
        _sparse_clone(pattern=f"{ref.subdir}/*", label=f"subdir: {ref.subdir}")

        subdir_path = repo_dir / ref.subdir
        if not subdir_path.is_dir():
            raise FileNotFoundError(
                f"Subdirectory '{ref.subdir}' not found in repository "
                f"'{ref.owner}/{ref.repo}' on branch '{ref.branch}'.\n"
                f"Verify the URL points to an existing directory."
            )
        return subdir_path

    else:
        # ----------------------------------------------------------------
        # Full shallow clone  (no subdir/file restriction)
        # ----------------------------------------------------------------
        print(f"[info] Cloning {clone_url} (branch: {ref.branch}) …", file=sys.stderr)

        result = _run([
            "git", "clone", "--depth", "1",
            "--branch", ref.branch, "--single-branch",
            clone_url, str(repo_dir),
        ])
        if result.returncode != 0:
            result2 = _run(["git", "clone", "--depth", "1", clone_url, str(repo_dir)])
            if result2.returncode != 0:
                raise RuntimeError(f"Failed to clone repository:\n{result2.stderr.strip()}")

        return repo_dir


# ---------------------------------------------------------------------------
# Ignore Rules
# ---------------------------------------------------------------------------

# Directories to skip entirely
_IGNORED_DIRS: frozenset[str] = frozenset({
    ".git", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", ".nox", ".eggs",
    "node_modules", ".venv", "venv", "env", ".env",
    "dist", "build", ".DS_Store",
})

# File extensions considered binary / uninteresting for outline
_BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z",
    ".exe", ".dll", ".so", ".dylib", ".class", ".pyc", ".pyo",
    ".pkl", ".pickle", ".npy", ".npz", ".h5", ".hdf5",
    ".mp3", ".mp4", ".mov", ".avi", ".wav",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".db", ".sqlite", ".sqlite3",
})


def _should_ignore_dir(name: str) -> bool:
    return name.startswith(".") or name in _IGNORED_DIRS


def _is_binary_file(path: Path) -> bool:
    return path.suffix.lower() in _BINARY_EXTENSIONS


# ---------------------------------------------------------------------------
# Python AST Outline Extraction
# ---------------------------------------------------------------------------

def extract_python_outline(path: Path) -> Optional[FileOutline]:
    """
    Parse a Python source file with the built-in `ast` module and extract
    top-level classes (with methods) and top-level functions.
    Returns None if parsing fails.
    """
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return None
    except Exception:
        return None

    outline = FileOutline()

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.ClassDef,)):
            bases = [_unparse_base(b) for b in node.bases]
            cls = ClassInfo(name=node.name, bases=bases)
            for item in ast.iter_child_nodes(node):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    cls.methods.append(
                        MethodInfo(
                            name=item.name,
                            is_async=isinstance(item, ast.AsyncFunctionDef),
                        )
                    )
            outline.classes.append(cls)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            outline.functions.append(
                FunctionInfo(
                    name=node.name,
                    is_async=isinstance(node, ast.AsyncFunctionDef),
                )
            )

    # Return None if nothing interesting was found (keeps tree clean)
    if not outline.classes and not outline.functions:
        return None

    return outline


def _unparse_base(node: ast.expr) -> str:
    """Best-effort stringification of a base class expression."""
    try:
        return ast.unparse(node)
    except Exception:
        return "?"


# ---------------------------------------------------------------------------
# Tree Building
# ---------------------------------------------------------------------------

def build_tree(root: Path, name: Optional[str] = None) -> TreeNode:
    """
    Recursively build a TreeNode from a filesystem path.
    Directories are sorted first, then files (mirrors gitingest style).
    """
    node_name = name or root.name

    if root.is_file():
        outline = None
        if root.suffix == ".py" and not _is_binary_file(root):
            outline = extract_python_outline(root)
        return TreeNode(name=node_name, is_dir=False, outline=outline)

    # It's a directory
    node = TreeNode(name=node_name, is_dir=True)

    try:
        entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except PermissionError:
        return node

    for entry in entries:
        if entry.is_dir():
            if _should_ignore_dir(entry.name):
                continue
            node.children.append(build_tree(entry))
        elif entry.is_file():
            if entry.name.startswith(".") or _is_binary_file(entry):
                continue
            node.children.append(build_tree(entry))

    return node


# ---------------------------------------------------------------------------
# Text Rendering
# ---------------------------------------------------------------------------

_INDENT = "    "  # 4-space indent, clean & readable


def render_tree(node: TreeNode, depth: int = 0) -> list[str]:
    """
    Render a TreeNode into lines of text using a clean hierarchical style.
    Folders appear with a trailing slash; outline items are indented beneath files.
    """
    lines: list[str] = []
    prefix = _INDENT * depth

    if node.is_dir:
        lines.append(f"{prefix}{node.name}/")
        for child in node.children:
            lines.extend(render_tree(child, depth + 1))
    else:
        lines.append(f"{prefix}{node.name}")
        if node.outline:
            lines.extend(_render_outline(node.outline, depth + 1))

    return lines


def _render_outline(outline: FileOutline, depth: int) -> list[str]:
    lines: list[str] = []
    prefix = _INDENT * depth

    for cls in outline.classes:
        bases_str = f"({', '.join(cls.bases)})" if cls.bases else ""
        lines.append(f"{prefix}class {cls.name}{bases_str}")
        for method in cls.methods:
            async_prefix = "async " if method.is_async else ""
            lines.append(f"{prefix}{_INDENT}{async_prefix}def {method.name}")

    for fn in outline.functions:
        async_prefix = "async " if fn.is_async else ""
        lines.append(f"{prefix}{async_prefix}def {fn.name}")

    return lines


# ---------------------------------------------------------------------------
# Input Resolution
# ---------------------------------------------------------------------------

def resolve_input(raw_input: str) -> tuple[Path, Optional[tempfile.TemporaryDirectory]]:  # type: ignore[type-arg]
    """
    Determine whether the input is a local path or a GitHub URL.
    Accepts both files and directories for local paths.
    Returns (path, temp_dir_context_or_None).
    The caller must keep `temp_dir` alive while using `path`.
    """
    # Check if it looks like a GitHub URL
    if re.match(r"https?://github\.com/", raw_input):
        ref = parse_github_url(raw_input)
        if ref is None:
            raise ValueError(f"Could not parse GitHub URL: {raw_input}")

        tmp = tempfile.TemporaryDirectory(prefix="repo_outline_")
        try:
            path = clone_repository(ref, Path(tmp.name))
        except Exception:
            tmp.cleanup()
            raise

        return path, tmp

    # Otherwise treat as a local path (file or directory)
    local = Path(raw_input).expanduser().resolve()
    if not local.exists():
        raise FileNotFoundError(f"Path does not exist: {local}")
    if not local.is_file() and not local.is_dir():
        raise ValueError(f"Path is neither a file nor a directory: {local}")

    return local, None


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str]) -> tuple[str, bool, bool, Optional[str]]:
    """
    Returns (input_path_or_url, output_json, use_stdout, output_file).
    """
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)

    raw_input = argv[0]
    output_json = "--json" in argv
    use_stdout = "--stdout" in argv
    output_file: Optional[str] = None

    if "--output" in argv:
        idx = argv.index("--output")
        if idx + 1 >= len(argv):
            print("[error] --output requires a filename argument.", file=sys.stderr)
            sys.exit(1)
        output_file = argv[idx + 1]

    return raw_input, output_json, use_stdout, output_file


def main() -> None:
    raw_input, output_json, use_stdout, output_file = _parse_args(sys.argv[1:])

    # Determine the output destination
    if not use_stdout and output_file is None:
        output_file = "output.json" if output_json else "output.txt"

    tmp_ctx = None
    try:
        root_path, tmp_ctx = resolve_input(raw_input)
        tree = build_tree(root_path)

        content = (
            json.dumps(tree.to_dict(), indent=2)
            if output_json
            else "\n".join(render_tree(tree))
        )

        if use_stdout:
            print(content)
        else:
            assert output_file is not None
            out_path = Path(output_file)
            out_path.write_text(content, encoding="utf-8")
            print(f"[info] Output written to: {out_path.resolve()}", file=sys.stderr)

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[info] Interrupted.", file=sys.stderr)
        sys.exit(130)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
