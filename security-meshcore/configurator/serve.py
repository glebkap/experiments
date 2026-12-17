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
import socketserver
import sys
import threading
import webbrowser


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

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main(argv=None):
    p = argparse.ArgumentParser(description="Локальный запуск веб-конфигуратора MeshCore Охрана.")
    p.add_argument("--port", type=int, default=8765, help="порт на 127.0.0.1 (по умолчанию 8765)")
    p.add_argument("--no-open", action="store_true", help="не открывать браузер автоматически")
    args = p.parse_args(argv)

    root = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(ConfiguratorHandler, directory=root)
    socketserver.TCPServer.allow_reuse_address = True

    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Веб-конфигуратор доступен по адресу: {url}")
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
