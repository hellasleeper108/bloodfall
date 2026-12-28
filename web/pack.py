"""Puts bloodfall.wasm, card.js and the kernels inside page.html, giving one file that opens anywhere."""
import base64, pathlib
here = pathlib.Path(__file__).parent
page = (here / "page.html").read_text()
parts = {
    "@WASM@": base64.b64encode((here / "bloodfall.wasm").read_bytes()).decode(),
    "@CARD@": (here / "card.js").read_text(),
    "@KERNELS@": (here.parent / "gpu" / "kernels.json").read_text(),
}
for mark, part in parts.items():
    assert page.count(mark) == 1 and "</script" not in part
    page = page.replace(mark, part)
out = here.parent / "bloodfall.html"
out.write_text(page)
print(f"ok: packed {out.name}, {out.stat().st_size} bytes")
