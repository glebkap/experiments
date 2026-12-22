DOCKER_IMAGE ?= security-meshcore-builder:latest
PROJECT_DIR := $(CURDIR)
DIST_DIR := $(PROJECT_DIR)/dist
UV ?= uv
UID := $(shell id -u)
GID := $(shell id -g)

.PHONY: all docker-builder archives run-object run-base test clean bump-patch bump-if-changed

# Сборка Docker-образа для воспроизводимой сборки прошивок ESP32-S3
docker-builder:
	docker build -f tools/Dockerfile -t $(DOCKER_IMAGE) $(PROJECT_DIR)

# Принудительно увеличивает патч-версию в VERSION (X.Y.Z -> X.Y.(Z+1))
bump-patch:
	@python3 tools/bump_version.py --force "$(PROJECT_DIR)"

# Увеличивает патч-версию в VERSION только если есть изменения в коде
bump-if-changed:
	@python3 tools/bump_version.py --if-changed "$(PROJECT_DIR)"

# Инкремент патч-версии (при изменении кода) и сборка прошивок object.bin + base.bin в configurator/firmware
# и в независимые каталоги configurator/object_configurator/firmware и configurator/base_configurator/firmware
all: bump-if-changed
	@docker image inspect $(DOCKER_IMAGE) >/dev/null 2>&1 || $(MAKE) docker-builder
	docker run --rm \
		-e HOST_UID=$(UID) \
		-e HOST_GID=$(GID) \
		-v "$(PROJECT_DIR):/workspace" \
		-w /workspace \
		$(DOCKER_IMAGE) \
		bash tools/docker_build_fw.sh /workspace

# Сборка zip-архивов независимых конфигураторов с прошивками для передачи (зависит от make all)
archives: all
	@VER=$$(tr -d '[:space:]' < VERSION); \
	mkdir -p "$(DIST_DIR)"; \
	rm -f "$(DIST_DIR)/base_configurator-v$${VER}.zip" "$(DIST_DIR)/object_configurator-v$${VER}.zip"; \
	python3 -c 'import os, sys, zipfile; ver, dist = sys.argv[1], sys.argv[2]; \
	[(lambda name: (lambda z: ([z.write(os.path.join(r, fn), os.path.relpath(os.path.join(r, fn), "configurator")) for r, _, fs in os.walk(os.path.join("configurator", name)) for fn in sorted(fs) if "__pycache__" not in r and not fn.endswith(".pyc")], z.close()))(zipfile.ZipFile(os.path.join(dist, f"{name}-v{ver}.zip"), "w", zipfile.ZIP_DEFLATED)))(n) for n in ("base_configurator", "object_configurator")]; \
	print(f"Archives ready:\n  {dist}/base_configurator-v{ver}.zip\n  {dist}/object_configurator-v{ver}.zip")' "$$VER" "$(DIST_DIR)"

# Запуск объектового конфигуратора на Linux/macOS через uv (зависит от make all)
run-object: all
	$(UV) run --no-project python configurator/object_configurator/serve.py $(ARGS)

# Запуск базового конфигуратора на Linux/macOS через uv (зависит от make all)
run-base: all
	$(UV) run --no-project python configurator/base_configurator/serve.py $(ARGS)

# Запуск всех модульных тестов (C++ native, Python tools, JS configurator)
test:
	@docker image inspect $(DOCKER_IMAGE) >/dev/null 2>&1 || $(MAKE) docker-builder
	docker run --rm \
		-v "$(PROJECT_DIR):/workspace" \
		-w /workspace \
		$(DOCKER_IMAGE) \
		bash -lc 'cd /workspace/firmware && pio test -e native && cd /workspace && pytest tools/tests'
	node --test configurator/tests/*.test.mjs

clean:
	rm -rf configurator/firmware \
		configurator/base_configurator/firmware \
		configurator/object_configurator/firmware \
		"$(DIST_DIR)"
