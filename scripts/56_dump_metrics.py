"""枚举 diagnosis_out 下所有 JSON 里的数值型指标，输出扁平清单（供汇总文档使用）。"""
import json
from pathlib import Path

ROOT = Path(r"E:\hd_st\datamining\final")
OUT = ROOT / "diagnosis_out" / "_metrics_dump.txt"


def walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f"{prefix}{k}.")
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) for x in obj):
            yield prefix.rstrip("."), obj
        elif obj and all(isinstance(x, dict) for x in obj):
            for i, v in enumerate(obj[:6]):
                yield from walk(v, f"{prefix}{i}.")
        else:
            yield prefix.rstrip("."), obj[:6]
    elif isinstance(obj, (int, float)):
        yield prefix.rstrip("."), obj


lines = []
for p in sorted((ROOT / "diagnosis_out").rglob("*.json")):
    if "_metrics_dump" in p.name:
        continue
    try:
        obj = json.load(open(p, encoding="utf-8"))
    except Exception as exc:
        lines.append(f"\n### {p.relative_to(ROOT)}  [读取失败 {exc}]")
        continue
    lines.append(f"\n### {p.relative_to(ROOT)}")
    for k, v in list(walk(obj))[:40]:
        if isinstance(v, float):
            v = round(v, 4)
        lines.append(f"  {k} = {v}")
OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"{len(lines)} 行 -> {OUT}")
