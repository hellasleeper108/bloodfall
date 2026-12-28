"""Puts bloodfall.wasm inside page.html, giving one file that opens anywhere."""
import base64, pathlib
here = pathlib.Path(__file__).parent
wasm = base64.b64encode((here / "bloodfall.wasm").read_bytes()).decode()
page = (here / "page.html").read_text()
assert page.count("@WASM@") == 1
out = here.parent / "bloodfall.html"
out.write_text(page.replace("@WASM@", wasm))
print(f"ok: packed {out.name}, {out.stat().st_size} bytes")
