"""Test layout resolver with Recursive XY-Cut."""

import numpy as np
from ndlocr_nextgen.types import BBox, Detection
from ndlocr_nextgen.layout import solve_xy_cut_order, LayoutResolver

def test_single_column_vertical():
    # 3 lines vertical text, right to left:
    # Line 0: x=300..340, y=100..800
    # Line 1: x=240..280, y=100..800
    # Line 2: x=180..220, y=100..800
    boxes = np.array([
        [180, 100, 220, 800], # Line 2 (leftmost)
        [300, 100, 340, 800], # Line 0 (rightmost)
        [240, 100, 280, 800], # Line 1 (middle)
    ], dtype=np.int32)
    order = solve_xy_cut_order(boxes)
    print("Vertical order:", order)
    # Right to left should be index 1 (x=300), then index 2 (x=240), then index 0 (x=180)
    assert order == [1, 2, 0], f"Expected [1, 2, 0], got {order}"

def test_two_columns_vertical():
    # 2-column layout (Upper column and Lower column)
    # Upper column: y=100..400
    #   Upper Right: x=300..340, y=100..400
    #   Upper Left:  x=200..240, y=100..400
    # Lower column: y=500..800
    #   Lower Right: x=300..340, y=500..800
    #   Lower Left:  x=200..240, y=500..800
    boxes = np.array([
        [200, 500, 240, 800], # 0: Lower Left
        [300, 100, 340, 400], # 1: Upper Right
        [300, 500, 340, 800], # 2: Lower Right
        [200, 100, 240, 400], # 3: Upper Left
    ], dtype=np.int32)
    order = solve_xy_cut_order(boxes)
    print("Two column order:", order)
    # Should read: Upper Right (1) -> Upper Left (3) -> Lower Right (2) -> Lower Left (0)
    assert order == [1, 3, 2, 0], f"Expected [1, 3, 2, 0], got {order}"

def test_resolver_with_detections():
    dets = [
        Detection(BBox(100, 100, 140, 800), class_index=1, confidence=0.9, pred_char_count=20),
        Detection(BBox(200, 100, 240, 800), class_index=1, confidence=0.9, pred_char_count=20),
        Detection(BBox(10, 10, 400, 40), class_index=8, confidence=0.95, pred_char_count=10), # Pillar (Header)
        Detection(BBox(10, 950, 60, 980), class_index=9, confidence=0.95, pred_char_count=2),  # Folio (Footer)
    ]
    resolver = LayoutResolver(enable_xy_cut=True)
    res = resolver.resolve(dets, 500, 1000)
    print("Resolved lines count:", len(res.ordered_body_lines))
    print("Headers count:", len(res.headers))
    print("Footers count:", len(res.footers))
    assert len(res.headers) == 1
    assert len(res.footers) == 1
    assert len(res.ordered_body_lines) == 2
    # Right to left: x=200 before x=100
    assert res.ordered_body_lines[0].box.xmin == 200
    assert res.ordered_body_lines[1].box.xmin == 100

if __name__ == "__main__":
    test_single_column_vertical()
    test_two_columns_vertical()
    test_resolver_with_detections()
    print("ALL TESTS PASSED!")
