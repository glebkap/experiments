"""Тесты автоинкремента VERSION только при наличии изменений в коде."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import bump_version


def _git(cwd, *args):
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _init_project(tmp_path, with_git=True, ver="0.1.3"):
    (tmp_path / "VERSION").write_text(ver + "\n", encoding="utf-8")
    (tmp_path / "firmware" / "src").mkdir(parents=True)
    (tmp_path / "firmware" / "src" / "main.cpp").write_text("int main(){return 0;}\n", encoding="utf-8")
    (tmp_path / "configurator" / "base_configurator" / "js").mkdir(parents=True)
    (tmp_path / "configurator" / "base_configurator" / "js" / "app.js").write_text("console.log(1);\n", encoding="utf-8")
    (tmp_path / "configurator" / "object_configurator" / "js").mkdir(parents=True)
    (tmp_path / "configurator" / "object_configurator" / "js" / "app.js").write_text("console.log(2);\n", encoding="utf-8")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "docker_build_fw.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("docs\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".version_stamp\nconfigurator/*/firmware/\n.pio/\n", encoding="utf-8")
    if with_git:
        _git(tmp_path, "init")
        _git(tmp_path, "config", "user.email", "test@example.com")
        _git(tmp_path, "config", "user.name", "Test")
        _git(tmp_path, "add", ".")
        _git(tmp_path, "commit", "-m", "init")
    return str(tmp_path)


def test_clean_git_tree_does_not_bump(tmp_path):
    p = _init_project(tmp_path, with_git=True, ver="0.1.3")
    bumped, ver = bump_version.update_version(p, force=False)
    assert (bumped, ver) == (False, "0.1.3")
    # Повторный запуск тоже не меняет VERSION
    bumped2, ver2 = bump_version.update_version(p, force=False)
    assert (bumped2, ver2) == (False, "0.1.3")


def test_docs_only_change_does_not_bump(tmp_path):
    p = _init_project(tmp_path, with_git=True, ver="0.1.3")
    (tmp_path / "README.md").write_text("updated docs\n", encoding="utf-8")
    bumped, ver = bump_version.update_version(p, force=False)
    assert (bumped, ver) == (False, "0.1.3")


def test_code_change_bumps_once_until_next_change(tmp_path):
    p = _init_project(tmp_path, with_git=True, ver="0.1.3")
    # На чистом дереве — без бампа
    assert bump_version.update_version(p) == (False, "0.1.3")
    # Изменение кода прошивки -> бамп 0.1.4
    (tmp_path / "firmware" / "src" / "main.cpp").write_text("int main(){return 1;}\n", encoding="utf-8")
    assert bump_version.update_version(p) == (True, "0.1.4")
    assert bump_version.read_version(p) == "0.1.4"
    # Повторные запуски (make run-object / make archives) без новых правок -> не бампает
    assert bump_version.update_version(p) == (False, "0.1.4")
    assert bump_version.update_version(p) == (False, "0.1.4")
    # Вторая правка (в конфигураторе) -> бамп 0.1.5
    (tmp_path / "configurator" / "object_configurator" / "js" / "app.js").write_text("console.log(3);\n", encoding="utf-8")
    assert bump_version.update_version(p) == (True, "0.1.5")
    assert bump_version.read_version(p) == "0.1.5"


def test_generated_firmware_artifacts_ignored(tmp_path):
    p = _init_project(tmp_path, with_git=True, ver="0.1.3")
    assert bump_version.update_version(p) == (False, "0.1.3")
    # Появление собранных .bin и .pio не считается изменением исходников
    (tmp_path / "configurator" / "object_configurator" / "firmware").mkdir(parents=True)
    (tmp_path / "configurator" / "object_configurator" / "firmware" / "object.bin").write_bytes(b"\xe9\x00")
    (tmp_path / "firmware" / ".pio" / "build").mkdir(parents=True)
    (tmp_path / "firmware" / ".pio" / "build" / "a.o").write_bytes(b"123")
    assert bump_version.update_version(p) == (False, "0.1.3")


def test_committed_code_newer_than_version_bumps_without_stamp(tmp_path):
    p = _init_project(tmp_path, with_git=True, ver="0.1.3")
    (tmp_path / "firmware" / "src" / "main.cpp").write_text("int main(){return 42;}\n", encoding="utf-8")
    _git(tmp_path, "add", "firmware/src/main.cpp")
    _git(tmp_path, "commit", "-m", "code change without version bump")
    # Без .version_stamp должен увидеть, что коммит кода новее VERSION
    assert bump_version.update_version(p) == (True, "0.1.4")
    assert bump_version.update_version(p) == (False, "0.1.4")


def test_manual_version_edit_respected(tmp_path):
    p = _init_project(tmp_path, with_git=True, ver="0.1.3")
    assert bump_version.update_version(p) == (False, "0.1.3")
    # Пользователь сам поменял VERSION и поправил код
    (tmp_path / "VERSION").write_text("0.2.0\n", encoding="utf-8")
    (tmp_path / "firmware" / "src" / "main.cpp").write_text("int main(){return 9;}\n", encoding="utf-8")
    assert bump_version.update_version(p) == (False, "0.2.0")
    # А следующая правка уже бампнет 0.2.1
    (tmp_path / "firmware" / "src" / "main.cpp").write_text("int main(){return 10;}\n", encoding="utf-8")
    assert bump_version.update_version(p) == (True, "0.2.1")


def test_without_git_and_force(tmp_path):
    p = _init_project(tmp_path, with_git=False, ver="0.1.3")
    assert bump_version.update_version(p) == (False, "0.1.3")
    (tmp_path / "firmware" / "src" / "main.cpp").write_text("int main(){return 7;}\n", encoding="utf-8")
    assert bump_version.update_version(p) == (True, "0.1.4")
    assert bump_version.update_version(p) == (False, "0.1.4")
    # --force всегда бампает
    assert bump_version.update_version(p, force=True) == (True, "0.1.5")
