"""在本文件所在目录依次执行公开 Notebook 中的 Python 单元。"""
import hashlib
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
os.chdir(root)
if not __debug__:
    raise SystemExit("请勿使用 -O，流程需要保留断言")
if sys.version_info < (3, 10):
    raise SystemExit("建议使用 Python 3.12")
book = json.loads((root / "reproduce.ipynb").read_text(encoding="utf-8"))
context = {"__name__": "__main__"}
for i, cell in enumerate(book["cells"], 1):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"reproduce.ipynb cell {i}", "exec"), context)
destination = context["output"]
print(f"输出目录 {destination}")
manifest = root / "SHA256SUMS"
if manifest.is_file():
    for row in manifest.read_text(encoding="utf-8").splitlines():
        digest, filename = row.split("  ", 1)
        if filename in ("results.csv", "checks.csv", "rules.csv", "revisions.csv"):
            if hashlib.sha256((destination / filename).read_bytes()).hexdigest() != digest:
                raise SystemExit("复算文件与发布版不符，请检查输入与环境 " + filename)
            print("SHA256 匹配", filename)
