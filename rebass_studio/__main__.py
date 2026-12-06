import argparse
import sys


def main():
    ap = argparse.ArgumentParser(prog="rebass-studio", description="Subwoofer-safe rebassing studio")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--server-only", action="store_true", help="no window: serve on localhost only")
    ap.add_argument("--browser", action="store_true", help="server mode, opening the default browser")
    ap.add_argument("--no-browser", action="store_true", help="alias of --server-only")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args()
    if a.version:
        from . import __version__
        print(__version__); return
    if a.server_only or a.no_browser or a.browser:
        from .server import serve
        serve(a.port, a.browser)
    else:
        from .app import main as app_main
        sys.exit(app_main(a.port))


if __name__ == "__main__":
    main()
