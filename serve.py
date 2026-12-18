"""NOVA FOV Viewer: small local web server.

Serves the viewer (web/), the machine models (models/) and saves camera layouts (cameras/).
On start it imports the newest machine model zips from the shared drive folders in settings.json:
  <machine folder>/model (scan + spec, <date>)/<id>-scan-model.zip   (preferred)
  <machine folder>/model (spec sheet, <date>)/<id>-model.zip         (used when a machine has no scan model)
Each zip is unpacked into models/<id>/ and refreshed when the zip on the drive is newer.

Run:  py serve.py            (or double-click "NOVA FOV Viewer.bat")
      py serve.py --no-import --port 8770 --no-browser
Python 3.9+ standard library only.
"""
import argparse
import json
import re
import shutil
import sys
import threading
import webbrowser
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
MODELS = HERE / "models"
CAMERAS = HERE / "cameras"
SETTINGS = HERE / "settings.json"
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def load_settings():
    s = {"port": 8765, "open_browser": True, "machine_roots": []}
    if SETTINGS.exists():
        s.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
    return s


def model_date(folder_name):
    m = re.search(r"(\d{4}-\d{2}-\d{2})", folder_name)
    return m.group(1) if m else "0000-00-00"


def find_zips(root):
    """Newest model zip per machine folder: scan+spec beats spec-sheet, later dated folder beats earlier."""
    found = {}
    root = Path(root)
    if not root.is_dir():
        return found
    for machine_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        best = None
        for sub in machine_dir.iterdir():
            if not sub.is_dir() or not sub.name.lower().startswith("model ("):
                continue
            is_scan = "scan" in sub.name.lower()
            for z in sub.glob("*.zip"):
                if not z.name.endswith("-model.zip"):
                    continue
                key = (1 if is_scan else 0, model_date(sub.name))
                if best is None or key > best[0]:
                    best = (key, z)
        if best:
            zid = best[1].name[: -len(".zip")]
            zid = zid[: -len("-scan-model")] if zid.endswith("-scan-model") else zid[: -len("-model")]
            found[zid] = {"zip": best[1], "name": machine_dir.name, "kind": "scan + spec" if best[0][0] else "spec sheet",
                          "date": best[0][1]}
    return found


def import_models(roots):
    MODELS.mkdir(exist_ok=True)
    for root in roots:
        found = find_zips(root)
        if not found and not Path(root).is_dir():
            print(f"  (machine folder not reachable: {root})")
        for zid, info in found.items():
            dest = MODELS / zid
            meta_path = dest / "machine.json"
            zmtime = info["zip"].stat().st_mtime
            if meta_path.exists():
                old = json.loads(meta_path.read_text(encoding="utf-8"))
                if old.get("zip_mtime", 0) >= zmtime and old.get("zip") == str(info["zip"]):
                    continue
            tmp = MODELS / (zid + ".importing")
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            with zipfile.ZipFile(info["zip"]) as zf:
                for member in zf.infolist():
                    target = (tmp / member.filename).resolve()
                    if not str(target).startswith(str(tmp.resolve())):
                        continue  # skip unsafe paths
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            meta = {"id": zid, "name": info["name"], "kind": info["kind"], "date": info["date"],
                    "zip": str(info["zip"]), "zip_mtime": zmtime}
            (tmp / "machine.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            if dest.exists():
                shutil.rmtree(dest)
            tmp.rename(dest)
            print(f"  imported {info['name']} ({info['kind']}, {info['date']})")


def list_machines():
    out = []
    if not MODELS.is_dir():
        return out
    for d in sorted(p for p in MODELS.iterdir() if p.is_dir() and not p.name.endswith(".importing")):
        urdfs = sorted(d.glob("*.urdf"))
        if not urdfs:
            continue
        scan = [u for u in urdfs if u.name.endswith("-scan.urdf")]
        urdf = (scan or urdfs)[0]
        meta = {}
        if (d / "machine.json").exists():
            meta = json.loads((d / "machine.json").read_text(encoding="utf-8"))
        out.append({"id": d.name, "name": meta.get("name", d.name), "kind": meta.get("kind", ""),
                    "date": meta.get("date", ""), "urdf": f"models/{d.name}/{urdf.name}",
                    "has_layout": (CAMERAS / f"{d.name}.json").exists()})
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        p = unquote(urlparse(path).path)
        if p.startswith("/models/"):
            target = (MODELS / p[len("/models/"):]).resolve()
            if str(target).startswith(str(MODELS.resolve())):
                return str(target)
            return str(WEB / "__nope__")
        return super().translate_path(path)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/machines":
            return self.send_json(list_machines())
        if p.startswith("/api/cameras/"):
            mid = p.rsplit("/", 1)[-1]
            f = CAMERAS / f"{mid}.json"
            if not ID_RE.match(mid) or not f.exists():
                return self.send_json({"error": "no saved layout"}, 404)
            return self.send_json(json.loads(f.read_text(encoding="utf-8")))
        return super().do_GET()

    def do_POST(self):
        p = urlparse(self.path).path
        if p.startswith("/api/cameras/"):
            mid = p.rsplit("/", 1)[-1]
            if not ID_RE.match(mid):
                return self.send_json({"error": "bad id"}, 400)
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            CAMERAS.mkdir(exist_ok=True)
            (CAMERAS / f"{mid}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
            return self.send_json({"ok": True, "path": str(CAMERAS / f"{mid}.json")})
        if p == "/api/reimport":
            import_models(load_settings().get("machine_roots", []))
            return self.send_json(list_machines())
        return self.send_json({"error": "not found"}, 404)


def main():
    s = load_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=s["port"])
    ap.add_argument("--no-import", action="store_true", help="don't refresh models from the shared drive")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.no_import:
        print("Checking the shared drive for machine models...")
        import_models(s.get("machine_roots", []))
    machines = list_machines()
    print(f"{len(machines)} machine model(s): " + ", ".join(m["name"] for m in machines))
    url = f"http://localhost:{a.port}/"
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError:
        print(f"Port {a.port} is busy; the viewer is probably already running. Opening it.")
        if s.get("open_browser", True) and not a.no_browser:
            webbrowser.open(url)
        return 0
    print(f"NOVA FOV Viewer running at {url}  (close this window to stop)")
    if s.get("open_browser", True) and not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
