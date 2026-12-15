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
manifest = root / "SHA256SUMS"
sha = {}
if manifest.is_file():
    for line in manifest.read_text(encoding="utf-8").splitlines():
        h,name=line.split("  ",1)
        sha[name]=h
    for name in ["rawdata.csv","archive.json.gz","reproduce.ipynb","reliability.py","run.py","requirements.txt"]:
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha[name]:
            raise SystemExit("文件已变更，请核实版本及换行格式 "+name)
book = json.loads((root / "reproduce.ipynb").read_text(encoding="utf-8"))
context = {"__name__": "__main__"}
for i, cell in enumerate(book["cells"], 1):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"reproduce.ipynb cell {i}", "exec"), context)
destination = context["output"]
print(f"输出目录 {destination}")
for name in ("results.csv","checks.csv","rules.csv","revisions.csv","Table_S1.csv","Table_S1.md",
             "抽检660.csv","转人工302.csv","样本分布.csv"):
    if sha and hashlib.sha256((destination/name).read_bytes()).hexdigest()!=sha[name]:
        raise SystemExit("重算结果不同，请检查 "+name)
    if sha:print("SHA256 一致",name)
if not sha:print("未提供 SHA256SUMS，已生成结果，未进行发布版比对。")
