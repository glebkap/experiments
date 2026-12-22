#!/usr/bin/env python3
"""Автоинкремент патч-версии в VERSION только при наличии изменений в коде.

Использование:
  python3 tools/bump_version.py --if-changed [project_dir]
  python3 tools/bump_version.py --force [project_dir]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

CODE_PATHS = (
    "firmware",
    "configurator/base_configurator",
    "configurator/object_configurator",
    "tools/docker_build_fw.sh",
    "tools/Dockerfile",
)

IGNORED_DIR_NAMES = {".pio", "__pycache__", ".pytest_cache", ".git", "firmware"}
STAMP_FILE = ".version_stamp"


def _iter_code_files(project_dir):
    files = []
    for rel_root in CODE_PATHS:
        full_root = os.path.join(project_dir, rel_root)
        if not os.path.exists(full_root):
            continue
        if os.path.isfile(full_root):
            files.append((rel_root.replace(os.sep, "/"), full_root))
            continue
        for root, dirs, filenames in os.walk(full_root):
            rel_dir = os.path.relpath(root, project_dir).replace(os.sep, "/")
            # Исключаем служебные каталоги и сгенерированные configurator/*/firmware/
            pruned = []
            for d in sorted(dirs):
                if d in {".pio", "__pycache__", ".pytest_cache", ".git"}:
                    continue
                if d == "firmware" and rel_dir.startswith("configurator/"):
                    continue
                pruned.append(d)
            dirs[:] = pruned
            for fn in sorted(filenames):
                if fn.endswith((".pyc", ".pyo", ".bin", ".zip")):
                    continue
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, project_dir).replace(os.sep, "/")
                files.append((rel, full))
    files.sort(key=lambda item: item[0])
    return files


def compute_code_hash(project_dir):
    h = hashlib.sha256()
    for rel, full in _iter_code_files(project_dir):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        with open(full, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b"\x00")
    return h.hexdigest()


def read_version(project_dir):
    path = os.path.join(project_dir, "VERSION")
    ver = open(path, "r", encoding="utf-8").read().strip()
    parts = ver.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Bad VERSION: {ver!r}")
    return ver


def bump_patch(ver):
    major, minor, patch = (int(p) for p in ver.split("."))
    return f"{major}.{minor}.{patch + 1}"


def write_version(project_dir, ver):
    path = os.path.join(project_dir, "VERSION")
    with open(path, "w", encoding="utf-8") as f:
        f.write(ver + "\n")


def read_stamp(project_dir):
    path = os.path.join(project_dir, STAMP_FILE)
    if not os.path.isfile(path):
        return None
    try:
        data = json.loads(open(path, "r", encoding="utf-8").read())
        if isinstance(data, dict) and isinstance(data.get("hash"), str) and isinstance(data.get("version"), str):
            return data
    except (OSError, ValueError):
        pass
    return None


def write_stamp(project_dir, code_hash, ver):
    path = os.path.join(project_dir, STAMP_FILE)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"hash": code_hash, "version": ver}, f, indent=2)
        f.write("\n")


def _run_git(project_dir, args):
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=project_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _git_has_code_changes(project_dir):
    """Возвращает True, если в git есть незакоммиченные правки кода или коммит кода новее VERSION."""
    if _run_git(project_dir, ["rev-parse", "--is-inside-work-tree"]) != "true":
        return False

    # Если VERSION уже отредактирован вручную в рабочем дереве — не бампаем поверх
    ver_dirty = _run_git(project_dir, ["status", "--porcelain", "--", "VERSION"])
    if ver_dirty:
        return False

    existing = [p for p in CODE_PATHS if os.path.exists(os.path.join(project_dir, p))]
    if not existing:
        return False

    code_dirty = _run_git(project_dir, ["status", "--porcelain", "--untracked-files=all", "--", *existing])
    if code_dirty:
        return True

    ver_commit = _run_git(project_dir, ["log", "-1", "--format=%H", "--", "VERSION"])
    if not ver_commit:
        return False
    ahead = _run_git(project_dir, ["rev-list", "--count", f"{ver_commit}..HEAD", "--", *existing])
    return bool(ahead and ahead.isdigit() and int(ahead) > 0)


def update_version(project_dir, force=False):
    cur_ver = read_version(project_dir)
    cur_hash = compute_code_hash(project_dir)
    stamp = read_stamp(project_dir)

    if force:
        new_ver = bump_patch(cur_ver)
        write_version(project_dir, new_ver)
        write_stamp(project_dir, cur_hash, new_ver)
        return True, new_ver

    if stamp is not None:
        if stamp["hash"] == cur_hash:
            if stamp["version"] != cur_ver:
                write_stamp(project_dir, cur_hash, cur_ver)
            return False, cur_ver
        if stamp["version"] != cur_ver:
            # Пользователь вручную обновил VERSION после прошлой сборки
            write_stamp(project_dir, cur_hash, cur_ver)
            return False, cur_ver
        new_ver = bump_patch(cur_ver)
        write_version(project_dir, new_ver)
        write_stamp(project_dir, cur_hash, new_ver)
        return True, new_ver

    # Первый запуск без .version_stamp: опираемся на git-историю/рабочее дерево
    if _git_has_code_changes(project_dir):
        new_ver = bump_patch(cur_ver)
        write_version(project_dir, new_ver)
        write_stamp(project_dir, cur_hash, new_ver)
        return True, new_ver

    write_stamp(project_dir, cur_hash, cur_ver)
    return False, cur_ver


def main(argv=None):
    ap = argparse.ArgumentParser(description="Инкремент VERSION при изменении кода.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--if-changed", action="store_true", help="Увеличить патч, только если код изменился")
    mode.add_argument("--force", action="store_true", help="Принудительно увеличить патч")
    ap.add_argument("project_dir", nargs="?", default=".", help="Корень security-meshcore")
    args = ap.parse_args(argv)

    bumped, ver = update_version(os.path.abspath(args.project_dir), force=args.force)
    if bumped:
        print(f"Version bumped to {ver}")
    else:
        print(f"Version unchanged ({ver})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
