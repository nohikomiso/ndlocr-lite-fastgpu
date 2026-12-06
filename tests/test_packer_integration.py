"""Test packer integration with PageResult and detail layout structures."""

from pathlib import Path
import tempfile
import ujson

from ndlocr_nextgen.types import (
    BBox, TextLine, PageResult, LineDetail, BlockDetail, NextGenPageDetail
)
from ndlocr_nextgen.packer import pack_page_result, export_pages_jsonl, export_page_detail_jsonl

def test_packing():
    b_line = BBox(100, 200, 140, 800)
    b_head = BBox(10, 20, 300, 50)
    b_foot = BBox(10, 900, 50, 930)
    b_fig  = BBox(200, 200, 500, 600)

    detail = NextGenPageDetail(
        page_index=15,
        image_name="test_page.png",
        width=600,
        height=1000,
        lines=[
            LineDetail(
                id=0,
                box=b_line,
                text="これは本文のテストです。",
                confidence=0.98,
                class_index=1,
                class_name="line_main",
                is_vertical=True,
                reading_order=0,
            )
        ],
        headers=[
            LineDetail(
                id=0,
                box=b_head,
                text="第一章 冒険の始まり",
                confidence=0.95,
                class_index=8,
                class_name="block_pillar",
                is_vertical=False,
            )
        ],
        footers=[
            LineDetail(
                id=0,
                box=b_foot,
                text="15",
                confidence=0.99,
                class_index=9,
                class_name="block_folio",
                is_vertical=False,
            )
        ],
        figures=[
            BlockDetail(
                id=0,
                box=b_fig,
                class_index=6,
                class_name="block_fig",
                is_vertical=False,
            )
        ],
    )

    res = PageResult(
        image_name="test_page.png",
        width=600,
        height=1000,
        lines=[
            TextLine(
                id=0,
                box=b_line,
                text="これは本文のテストです。",
                confidence=0.98,
                class_index=1,
                is_vertical=True,
                reading_order=0,
            )
        ],
        inference_time_ms=50.0,
        detail=detail,
    )

    rec = pack_page_result(res, page_index=15)
    print("Packed record:")
    print("  header:", rec["header"])
    print("  footer:", rec["footer"])
    print("  printed_page:", rec["printed_page"])
    print("  assets:", rec["assets"])
    print("  ocr layout:", rec["ocr"]["layout"])

    assert rec["header"] == "第一章 冒険の始まり"
    assert rec["footer"] == "15"
    assert rec["printed_page"] == "15"
    assert len(rec["assets"]) == 1
    assert rec["assets"][0].get("kind") == "figure" or rec["assets"][0].get("bbox")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        p_jsonl = tmp_p / "pages.jsonl"
        d_jsonl = tmp_p / "pages_detail.jsonl"

        export_pages_jsonl([rec], p_jsonl)
        export_page_detail_jsonl([res], d_jsonl)

        assert p_jsonl.exists()
        assert d_jsonl.exists()

        with open(d_jsonl, "r", encoding="utf-8") as f:
            d_read = ujson.loads(f.readline())
            print("Exported detail JSONL lines count:", len(d_read["lines"]))
            assert d_read["lines"][0]["text"] == "これは本文のテストです。"

    print("ALL PACKER TESTS PASSED!")

if __name__ == "__main__":
    test_packing()
