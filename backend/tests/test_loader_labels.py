"""loader 位置标签回归：MD「标题 · 行号」标签与无标题/TXT 的降级形态。

背景：_build_line_range_label 曾在每个 chunk 里重复 splitlines 全文
（万级 chunk 大库上构成分钟级热点），改为预计算标题数组后，
用本文件锁定标签语义不回归——证据卡片的溯源文案依赖它。
"""

import bisect
import re

from app.rag.loader import MyCustomLoader

_MD_CONTENT = (
    "# 手册总览\n\n"
    + "".join(f"总览段落第{i}行，介绍本手册的适用范围与阅读方法。\n" for i in range(1, 9))
    + "\n## 二、用法说明\n\n"
    + "".join(f"用法段落第{i}行，描述给药途径、剂量调整与疗程安排。\n" for i in range(1, 9))
    + "\n## 三、禁忌与注意事项\n\n"
    + "".join(f"禁忌段落第{i}行，列出禁用人群与配伍禁忌。\n" for i in range(1, 9))
)

_LINE_LABEL = re.compile(r"行 \d+(-\d+)?$")


def _load_chunks(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return MyCustomLoader(str(path), chunk_size=120, chunk_overlap=30).load()


def _expected_labels(content, chunks):
    """独立复算原始算法作为对照：逐 chunk 期望标签（"标题 · 行 a-b" 或 "行 a-b"）。

    这是改动前的逐 chunk 回溯实现——性能优化必须与它逐字一致。
    """
    lines = content.splitlines()
    offsets = [0]
    position = 0
    for line in lines:
        position += len(line) + 1  # +1: 行尾换行符
        offsets.append(position)

    expected = []
    for chunk in chunks:
        start_index = chunk.metadata["start_index"]
        chunk_text = chunk.page_content
        end_index = start_index + max(1, len(chunk_text))
        start_line = bisect.bisect_right(offsets, start_index)
        end_line = bisect.bisect_right(offsets, max(start_index, end_index - 1))
        line_label = f"行 {start_line}" if start_line == end_line else f"行 {start_line}-{end_line}"
        heading = None
        for index in range(min(start_line - 1, len(lines) - 1), -1, -1):
            stripped = lines[index].strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                break
        expected.append(f"{heading} · {line_label}" if heading else line_label)
    return expected


def test_md_chunk_labels_carry_nearest_heading(tmp_path):
    chunks = _load_chunks(tmp_path, "manual.md", _MD_CONTENT)
    assert len(chunks) > 1  # 小 chunk 参数保证切出多块

    labels = [c.metadata["location_label"] for c in chunks]
    assert all(re.search(r" · 行 \d+(-\d+)?$", label) for label in labels)
    assert labels[0].startswith("手册总览 · ")
    assert any(label.startswith("三、禁忌与注意事项 · ") for label in labels)
    # 强断言：每个 chunk 的标签与原始算法独立复算结果逐字一致
    # （覆盖"chunk 起始行恰在标题行/空行/节中"等各形态，防预计算方向或边界错位）
    assert labels == _expected_labels(_MD_CONTENT, chunks)


def test_md_without_headings_falls_back_to_line_only(tmp_path):
    content = "".join(f"普通段落第{i}行，没有 Markdown 标题结构。\n" for i in range(1, 25))
    chunks = _load_chunks(tmp_path, "plain.md", content)
    assert chunks
    assert all(_LINE_LABEL.search(c.metadata["location_label"]) for c in chunks)


def test_txt_labels_are_line_only(tmp_path):
    content = "".join(f"纯文本第{i}行。\n" for i in range(1, 25))
    chunks = _load_chunks(tmp_path, "note.txt", content)
    assert chunks
    assert all(_LINE_LABEL.search(c.metadata["location_label"]) for c in chunks)
