#!/usr/bin/env python3
"""Локальный HTTP-сервер для веб-конфигуратора MeshCore Охрана (macOS / Linux / Windows).

  python3 serve.py [--port 8765] [--no-open]

Слушает только 127.0.0.1 (Chrome и Edge считают 127.0.0.1 защищённым контекстом
и разрешают Web Serial API без HTTPS). Интернет не требуется.
"""
import argparse
import functools
import http.server
import os
import posixpath
import sys
import threading
import urllib.parse
import webbrowser

_ALLOWED_EXACT = {"/", "/index.html", "/base.html", "/styles.css"}
_ALLOWED_PREFIXES = ("/js/", "/vendor/", "/firmware/")


class ConfiguratorHandler(http.server.SimpleHTTPRequestHandler):
    # Явные MIME-типы: на Windows реестр иногда отдаёт .js как text/plain,
    # что блокирует <script type="module">.
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".bin": "application/octet-stream",
    }

    def _path_allowed(self):
        raw = urllib.parse.urlsplit(self.path).path
        norm = posixpath.normpath(urllib.parse.unquote(raw))
        if norm in _ALLOWED_EXACT:
            return True
        if any(norm.startswith(p) for p in _ALLOWED_PREFIXES) and "/." not in norm:
            return True
        return False

    def do_GET(self):
        if not self._path_allowed():
            self.send_error(403, "Forbidden")
            return
        super().do_GET()

    def do_HEAD(self):
        if not self._path_allowed():
            self.send_error(403, "Forbidden")
            return
        super().do_HEAD()

    def list_directory(self, path):
        self.send_error(403, "Directory listing disabled")
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'",
        )
        super().end_headers()


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def main(argv=None):
    p = argparse.ArgumentParser(description="Локальный запуск веб-конфигуратора MeshCore Охрана.")
    p.add_argument("--port", type=int, default=8765, help="порт на 127.0.0.1 (по умолчанию 8765)")
    p.add_argument("--page", choices=["index.html", "base.html"], default="index.html",
                   help="страница для открытия: index.html (объектовый) или base.html (базовый)")
    p.add_argument("--base", action="store_true", help="открыть интерфейс базовой станции (base.html)")
    p.add_argument("--no-open", action="store_true", help="не открывать браузер автоматически")
    args = p.parse_args(argv)

    page = "base.html" if args.base else args.page
    root = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(ConfiguratorHandler, directory=root)

    with ReusableThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/{page if page != 'index.html' else ''}"
        print(f"Веб-конфигуратор доступен по адресу: {url}")
        print(f"  Объектовый: http://127.0.0.1:{args.port}/")
        print(f"  Базовый:    http://127.0.0.1:{args.port}/base.html")
        print("Откройте в Google Chrome или Microsoft Edge. Для остановки нажмите Ctrl-C.")
        if not args.no_open:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nОстановлено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
