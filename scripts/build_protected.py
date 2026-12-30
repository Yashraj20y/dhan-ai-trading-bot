"""Build a protected, non-readable production bundle in dist_protected/ to prevent reverse engineering."""

from __future__ import annotations

import base64
import hashlib
import hmac
import marshal
import os
import re
import shutil
import subprocess
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = ROOT / "src" / "dhan_bot"
DIST_DIR = ROOT / "dist_protected"
CORE_MODULES = ("deeepr_ai.py", "scanner.py", "quantbots_api.py", "market_intelligence.py", "security_engine.py")


def _xor_stream(data: bytes, key: bytes) -> bytes:
    out = bytearray(len(data))
    klen = len(key)
    for i, b in enumerate(data):
        out[i] = b ^ key[i % klen]
    return bytes(out)


def _protect_python_file(src_file: Path, dst_file: Path, build_key: bytes) -> None:
    source = src_file.read_text(encoding="utf-8")
    code_obj = compile(source, f"<protected:{src_file.name}>", "exec")
    blob = zlib.compress(marshal.dumps(code_obj), level=9)
    enc = _xor_stream(blob, build_key)
    sig = hmac.new(build_key, enc, hashlib.sha256).hexdigest()
    b64 = base64.b64encode(enc).decode("ascii")
    key_b64 = base64.b64encode(build_key).decode("ascii")
    stub = (
        f"# Protected binary stub — reverse engineering prohibited\n"
        f"import base64, hashlib, hmac, marshal, zlib\n"
        f"_K = base64.b64decode({key_b64!r})\n"
        f"_E = base64.b64decode({b64!r})\n"
        f"if not hmac.compare_digest(hmac.new(_K, _E, hashlib.sha256).hexdigest(), {sig!r}):\n"
        f"    raise RuntimeError('Tampered protected module')\n"
        f"_B = bytes(b ^ _K[i % len(_K)] for i, b in enumerate(_E))\n"
        f"exec(marshal.loads(zlib.decompress(_B)), globals())\n"
    )
    dst_file.write_text(stub, encoding="utf-8")


def _minify_html(src_html: Path, dst_html: Path) -> None:
    text = src_html.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\n\s+", "\n", text)
    dst_html.write_text(text, encoding="utf-8")


def build_protected_bundle() -> Path:
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    pkg_out = DIST_DIR / "dhan_bot"
    shutil.copytree(SRC_PKG, pkg_out)

    # Prefer PyArmor if installed, otherwise emit HMAC-sealed encrypted bytecode stubs
    pyarmor_exe = shutil.which("pyarmor")
    if pyarmor_exe:
        subprocess.run([pyarmor_exe, "gen", "-O", str(DIST_DIR), str(SRC_PKG)], check=True)
        return DIST_DIR

    build_key = hashlib.sha256(os.urandom(32)).digest()
    for mod in CORE_MODULES:
        target = pkg_out / mod
        if target.exists():
            _protect_python_file(SRC_PKG / mod, target, build_key)

    html_out = pkg_out / "static" / "trading_bot_dashboard.html"
    if html_out.exists():
        _minify_html(SRC_PKG / "static" / "trading_bot_dashboard.html", html_out)
    return DIST_DIR


if __name__ == "__main__":
    out = build_protected_bundle()
    print(f"Protected bundle built at: {out}")
