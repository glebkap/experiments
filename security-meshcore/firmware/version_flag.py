# Подставляет версию прошивки SM_FW_VERSION из корневого файла VERSION.
import os

Import("env")  # noqa: F821 (SCons)

project_dir = env.subst("$PROJECT_DIR")  # noqa: F821
ver_path = os.path.normpath(os.path.join(project_dir, "..", "VERSION"))
ver = "0.1.0"
if os.path.isfile(ver_path):
    with open(ver_path, encoding="utf-8") as f:
        s = f.read().strip()
        if s:
            ver = s

env.Append(CPPDEFINES=[("SM_FW_VERSION", '\\"%s\\"' % ver)])  # noqa: F821
