"""Check the downloaded game files and serve them to the headless browser on a loopback address."""
from __future__ import annotations

import hashlib
import http.server
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = ROOT / "third_party" / "c2-sans-fight-export"
SOURCE_DIR = ROOT / "third_party" / "c2-sans-fight"
CAPROJ = SOURCE_DIR / "Bad Time Simulator (Sans Fight).caproj"
EXPECTED = {"c2runtime.js": "664b5d93dbd5159976d490663ac64c49c8eb7dc68c9aac92fba940b6fa2a3de9",
            "data.js": "9f70e7179fe4260002321a75e5170e96583439bb39988b92ed93da42a0a402c7"}
SOURCE_HASH = "34616d96138d441584fcade0918c0327c90253970388b95d1976c22eb6989a99"

ATTACKS = ["sans_bluebone", "sans_bonegap1", "sans_bonegap1fast", "sans_bonegap2", "sans_boneslideh",
           "sans_boneslidev", "sans_bonestab1", "sans_bonestab2", "sans_bonestab3", "sans_final", "sans_intro",
           "sans_multi1", "sans_multi2", "sans_multi3", "sans_platformblaster", "sans_platformblasterfast",
           "sans_platforms1", "sans_platforms2", "sans_platforms3", "sans_platforms4", "sans_platforms4hard",
           "sans_randomblaster1", "sans_randomblaster2", "sans_spare"]


class _Handler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # the page aborting its own media downloads resets connections; not interesting


def verify_and_map() -> dict:
    """Check pinned hashes; return {"types": {name: runtimeIndex}, "families": {...}, "vars": {...}}."""
    if hashlib.sha256(CAPROJ.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Source project differs from pinned reference")
    for name, digest in EXPECTED.items():
        if hashlib.sha256((EXPORT_DIR / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Export differs from pinned reference: {name}")
    project = json.loads((EXPORT_DIR / "data.js").read_text(encoding="utf-8-sig"))["project"]
    tree = ET.parse(CAPROJ)
    names = {}
    ivars = {}
    for el in tree.findall(".//object-type"):
        names[float(el.get("sid"))] = el.get("name")
        ivars[el.get("name")] = [v.get("name") for v in el.findall(".//instance-variable")]
    for el in tree.findall(".//family"):
        names[float(el.get("sid"))] = el.get("name")
        ivars[el.get("name")] = [v.get("name") for v in el.findall(".//instance-variable")]
    indices = {names[float(item[11])]: i for i, item in enumerate(project[3]) if float(item[11]) in names}
    families = {el.get("name"): [m.text for m in el.findall(".//member")] for el in tree.findall(".//family")}
    var_sids = {str(int(float(v.get("sid")))): v.get("name") for v in tree.findall(".//instance-variable")}
    return {"types": indices, "families": families, "ivars": ivars, "var_sids": var_sids}
