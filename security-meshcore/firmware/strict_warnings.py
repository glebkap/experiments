# Предупреждения в ESP32-сборке. Флаги MeshCore содержат -w, который глушит
# предупреждения во всей сборке. Наш код (src/ и lib/proto/) собирается без -w,
# с -Wall -Wextra; каталоги заголовков вне проекта (MeshCore, RadioLib, ядро) для него
# подключаются через -isystem, чтобы их предупреждения не смешивались с нашими.
# Сторонние библиотеки остаются с -w.
import os

Import("env")  # noqa: F821  (SCons)

PROJECT = env.subst("$PROJECT_DIR")  # noqa: F821
ROOTS = [os.path.join(PROJECT, d) + os.sep for d in ("src", os.path.join("lib", "proto"))]
OWN_INC = [os.path.join(PROJECT, d) + os.sep for d in ("src", "lib", "include")]


def _abs(env, p):
    return p.abspath if hasattr(p, "abspath") else env.Dir(env.subst(p)).abspath


def strict(env, node):
    path = node.srcnode().get_abspath()
    if not any(path.startswith(r) for r in ROOTS):
        return node
    own, other = [], []
    for p in env.get("CPPPATH", []):
        d = _abs(env, p)
        (own if any((d + os.sep).startswith(r) for r in OWN_INC) else other).append(d)
    # -Wno-cpp: #warning в RadioLib.h (RADIOLIB_GODMODE из флагов MeshCore, USB CDC) печатается
    # и из системных каталогов.
    flags = [f for f in env["CCFLAGS"] if f != "-w"] + ["-Wall", "-Wextra", "-Wno-cpp"]
    for d in other:
        flags += ["-isystem", d]
    return env.Object(node, CPPPATH=own, CCFLAGS=flags)


env.AddBuildMiddleware(strict)  # noqa: F821
