"""从公开检索记录和历史判定存档重算上海 11 镇的统计结果。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
INPUTS = ("rawdata.csv", "archive.json.gz", "reproduce.ipynb",
          "run.py", "requirements.txt")
PUBLISHED = ("checks.csv", "Table_S1.csv", "Table_S1.md")
DETAILS = ("results.csv", "rules.csv", "revisions.csv")
# 对压缩前的各工作簿部件计算总摘要，忽略 ZIP 时间和压缩器差异。
BOOKS = {
    "paper.xlsx": "ab6f9222c80bcbd7742b2a9bfd141f140bddb65a37e41c5823eee6ee840707ec",
    "methods.xlsx": "b8825eacd9e81dff457dc03072a50dba86a437e937db5a651202fc9ff7691148",
    "audit.xlsx": "f8ad2db2cd8529cc3d807db7e73957e218e4bcb41ac2c7662f09b670488c2464"
}
DERIVED = {
    "results.csv": "e887318e62d9b44ce81eda936b4bc6606a685a8717c091117b73e935dc9259f9",
    "rules.csv": "f3c5104568d85c725aae6c87f3f82287d46e313c7246ecb638f4717b18ddedb3",
    "revisions.csv": "f79c581f8de6da405341ca765616169f0ca5463ace88c3f017489309c65b9c2a",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workbook_digest(path):
    h = hashlib.sha256()
    with zipfile.ZipFile(path) as book:
        for name in sorted(book.namelist()):
            h.update(name.encode("utf-8") + b"\0")
            h.update(hashlib.sha256(book.read(name)).digest())
    return h.hexdigest()


def manifest():
    records = {}
    for row in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        value, name = row.split("  ", 1)
        records[name] = value
    return records


def check_files(names, expected):
    problems = [name for name in names if not (ROOT / name).is_file()
                or digest(ROOT / name) != expected.get(name)]
    if problems:
        raise SystemExit("文件缺失或版本不同，请核对下载版本、UTF-8 和 LF 换行。涉及文件 " + ", ".join(problems))
    print("校验通过", len(names), "个文件")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="仅核对下载包内 SHA256SUMS 所列文件")
    parser.add_argument("--out", default=os.getenv("TOWN_OUTPUT") or "rebuilt",
                        help="结果目录，默认为程序目录下的 rebuilt")
    args = parser.parse_args()
    os.chdir(ROOT)
    if not (ROOT / "SHA256SUMS").is_file():
        raise SystemExit("请将同版 SHA256SUMS 与 run.py 放在同一目录。")
    expected = manifest()
    if args.check:
        check_files(list(expected), expected)
        return
    if not __debug__ or sys.version_info < (3, 10):
        raise SystemExit("建议使用 Python 3.12，运行时不要使用 -O。")
    check_files(INPUTS, expected)
    destination = Path(args.out).expanduser().resolve()
    if destination == ROOT:
        raise SystemExit("请使用单独的输出目录，以免覆盖发布文件。")
    os.environ["TOWN_OUTPUT"] = str(destination)
    book = json.loads((ROOT / "reproduce.ipynb").read_text(encoding="utf-8"))
    context = {"__name__": "__main__"}
    for i, cell in enumerate(book["cells"], 1):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"reproduce.ipynb cell {i}", "exec"), context)
    print("结果目录", destination)
    # 结果全部写入后才核对摘要。生成过程不读取已发布的结果文件。
    failures = []
    for name in PUBLISHED + DETAILS + tuple(BOOKS):
        path = destination / name
        if name in BOOKS:
            matched = workbook_digest(path) == BOOKS[name]
        else:
            matched = digest(path) == (DERIVED[name] if name in DETAILS else expected[name])
        if not matched:
            failures.append(name)
        print("一致" if matched else "不同", name)
    with (destination / "checks.csv").open(encoding="utf-8-sig", newline="") as source:
        items = list(csv.DictReader(source))
    print("论文核对", len(items), "项")
    for row in items:
        if row["核对状态"] != "一致":
            print(row["论文位置"], row["指标"], row["核对状态"], row["复算值"])
    if failures:
        raise SystemExit("与发布版的复算基准有差异，结果已保留。请检查 " + ", ".join(failures))
    print("复算通过，6 个文本文件及 3 份工作簿已核验。")


if __name__ == "__main__":
    main()
