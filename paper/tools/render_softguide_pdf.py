"""把《软件学报》Word 稿渲染为 PDF，并修复 macOS LibreOffice 的中文丢失。

背景：新版 LibreOffice（已验证 26.8.2）在 macOS 下不加载系统字体，且不遵循
fontconfig 的 alias/match 规则。直接转换会出现中文整段丢失，或回退到日文字体
（HiraMaruPro / HiraginoSans / YuGo）导致字形错误与分页漂移。

修复方式（不改动投稿用 docx，仅作用于临时副本）：
1. 设 FONTCONFIG_FILE 指向 Homebrew fontconfig，恢复 macOS 系统字体可见性；
2. 生成临时副本，把中文字体名替换为 macOS 原生家族名
   （宋体→Songti SC，黑体→Heiti SC），使 LibreOffice 精确命中宋/黑体；
3. 用 soffice 无头模式转换后写回目标路径。

用法: python3 paper/tools/render_softguide_pdf.py <in.docx> <out.pdf>
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

FONTCONFIG_FILE = "/opt/homebrew/etc/fonts/fonts.conf"
SOFFICE = "/opt/homebrew/bin/soffice"
FONT_REPLACEMENTS = {
    "宋体": "Songti SC",
    "黑体": "Heiti SC",
}


def make_render_copy(src: Path, dst: Path) -> list[str]:
    """复制 docx，并把中文字体名替换为 macOS 原生家族名，返回被改动的部件。"""
    with zipfile.ZipFile(src) as zin:
        names = zin.namelist()
        data = {name: zin.read(name) for name in names}
    changed: list[str] = []
    for name in names:
        if not (name.startswith("word/") and name.endswith(".xml")):
            continue
        original = data[name]
        text = original.decode("utf-8")
        for old, new in FONT_REPLACEMENTS.items():
            text = text.replace(old, new)
        updated = text.encode("utf-8")
        if updated != original:
            data[name] = updated
            changed.append(name)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for name in names:
            zout.writestr(name, data[name])
    return changed


def convert_to_pdf(src: Path, outdir: Path) -> Path:
    env = dict(os.environ, FONTCONFIG_FILE=FONTCONFIG_FILE)
    subprocess.run(
        [SOFFICE, "--headless", "--convert-to", "pdf",
         "--outdir", str(outdir), str(src)],
        check=True,
        env=env,
    )
    return outdir / f"{src.stem}.pdf"


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("用法: render_softguide_pdf.py <in.docx> <out.pdf>")
    src = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    if not src.exists():
        raise SystemExit(f"输入不存在: {src}")
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        render_docx = tmpdir / "render.docx"
        changed = make_render_copy(src, render_docx)
        pdf = convert_to_pdf(render_docx, tmpdir)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdf, out)
    print(f"saved: {out}")
    print(f"font-substituted parts: {changed}")


if __name__ == "__main__":
    main()
