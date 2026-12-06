"""Recursive XY-Cut and semantic layout resolver for NDLOCR-NextGen.

Pure NumPy in-memory implementation without XML or ElementTree dependencies.
Replaces simple 1D coordinate sorting with hierarchical 2D document decomposition.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import numpy as np

from ndlocr_nextgen.types import BBox, Detection, LineDetail, BlockDetail, NextGenPageDetail


class BlockNode:
    """Document partition tree node for Recursive XY-Cut."""

    def __init__(self, x0: int, y0: int, x1: int, y1: int, parent: Optional[BlockNode] = None) -> None:
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.x1 = int(x1)
        self.y1 = int(y1)
        self.parent = parent
        self.children: List[BlockNode] = []
        self.line_idx: List[int] = []
        self.num_lines: int = 0
        self.num_vertical_lines: int = 0

    def get_coords(self) -> Tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1

    def append(self, child: BlockNode) -> None:
        self.children.append(child)

    def is_x_split(self) -> bool:
        _, y0, _, y1 = self.get_coords()
        for child in self.children:
            _, c0, _, c1 = child.get_coords()
            if (y0, y1) != (c0, c1):
                return False
        return True

    def is_vertical(self) -> bool:
        return self.num_lines < self.num_vertical_lines * 2


def _calc_min_span(hist: np.ndarray) -> Tuple[int, int, float]:
    """Find contiguous region with minimal histogram count (cut gap)."""
    if hist.size <= 1:
        return 0, 1, float(hist[0]) if hist.size == 1 else 0.0
    min_val = hist.min()
    max_val = hist.max()
    diff = np.diff(np.concatenate(([0], hist == min_val, [0])))
    start_idx = np.where(diff == 1)[0]
    end_idx = np.where(diff == -1)[0]
    if len(start_idx) == 0 or len(end_idx) == 0:
        return 0, hist.size, 0.0
    i = int(np.argmax(end_idx - start_idx))
    span_cost = -min_val / max_val if max_val > 0.0 else 0.0
    return int(start_idx[i]), int(end_idx[i]), float(span_cost)


def _calc_hist(table: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Tuple[np.ndarray, np.ndarray]:
    sub = table[y0:y1, x0:x1]
    x_hist = sub.sum(axis=0)
    y_hist = sub.sum(axis=1)
    return x_hist, y_hist


def _split(parent: BlockNode, table: np.ndarray, x0: Optional[int] = None, y0: Optional[int] = None,
           x1: Optional[int] = None, y1: Optional[int] = None) -> None:
    px0, py0, px1, py1 = parent.get_coords()
    cx0 = px0 if x0 is None else x0
    cy0 = py0 if y0 is None else y0
    cx1 = px1 if x1 is None else x1
    cy1 = py1 if y1 is None else y1
    if not (cx0 < cx1 and cy0 < cy1):
        return
    if (cx0, cy0, cx1, cy1) == (px0, py0, px1, py1):
        return
    child = BlockNode(cx0, cy0, cx1, cy1, parent)
    parent.append(child)
    _recursive_xy_cut(table, child)


def _split_x(parent: BlockNode, table: np.ndarray, x0: int, x1: int) -> None:
    _split(parent, table, x1=x0)
    _split(parent, table, x0=x0, x1=x1)
    _split(parent, table, x0=x1)


def _split_y(parent: BlockNode, table: np.ndarray, y0: int, y1: int) -> None:
    _split(parent, table, y1=y0)
    _split(parent, table, y0=y0, y1=y1)
    _split(parent, table, y0=y1)


def _recursive_xy_cut(table: np.ndarray, me_node: BlockNode) -> None:
    x0, y0, x1, y1 = me_node.get_coords()
    x_hist, y_hist = _calc_hist(table, x0, y0, x1, y1)
    x_beg, x_end, x_val = _calc_min_span(x_hist)
    y_beg, y_end, y_val = _calc_min_span(y_hist)
    x_beg += x0
    x_end += x0
    y_beg += y0
    y_end += y0

    if (x0, x1, y0, y1) == (x_beg, x_end, y_beg, y_end):
        return

    if y_val < x_val:
        _split_x(me_node, table, x_beg, x_end)
    elif x_val < y_val:
        _split_y(me_node, table, y_beg, y_end)
    elif (x_end - x_beg) < (y_end - y_beg):
        _split_y(me_node, table, y_beg, y_end)
    else:
        _split_x(me_node, table, x_beg, x_end)


def _get_optimal_grid(num_boxes: int) -> int:
    return max(32, int(round(100.0 * np.sqrt(max(1, num_boxes)))))


def _normalize_bboxes(bboxes: np.ndarray, grid: int) -> Tuple[np.ndarray, int, int]:
    """Normalize pixel bboxes to grid domain for mesh table."""
    bboxes_norm = bboxes.copy()
    x_min = int(bboxes_norm[:, 0].min())
    y_min = int(bboxes_norm[:, 1].min())
    w_page = max(1, int(bboxes_norm[:, 2].max()) - x_min)
    h_page = max(1, int(bboxes_norm[:, 3].max()) - y_min)

    x_grid = grid if w_page < h_page else int(round(grid * (w_page / h_page)))
    y_grid = grid if h_page < w_page else int(round(grid * (h_page / w_page)))
    x_grid = max(8, x_grid)
    y_grid = max(8, y_grid)

    bboxes_norm[:, 0] = (bboxes_norm[:, 0] - x_min) * x_grid // w_page
    bboxes_norm[:, 1] = (bboxes_norm[:, 1] - y_min) * y_grid // h_page
    bboxes_norm[:, 2] = (bboxes_norm[:, 2] - x_min) * x_grid // w_page
    bboxes_norm[:, 3] = (bboxes_norm[:, 3] - y_min) * y_grid // h_page

    bboxes_norm[:, 0] = np.clip(bboxes_norm[:, 0], 0, x_grid - 1)
    bboxes_norm[:, 1] = np.clip(bboxes_norm[:, 1], 0, y_grid - 1)
    bboxes_norm[:, 2] = np.clip(bboxes_norm[:, 2], 1, x_grid)
    bboxes_norm[:, 3] = np.clip(bboxes_norm[:, 3], 1, y_grid)
    return bboxes_norm, x_grid, y_grid


def _make_mesh_table(bboxes_norm: np.ndarray, x_grid: int, y_grid: int) -> np.ndarray:
    table = np.zeros((y_grid, x_grid), dtype=np.int32)
    for b in bboxes_norm:
        x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        if x0 < x1 and y0 < y1:
            table[y0:y1, x0:x1] += 1
    return table


def _calc_box_iou(box: np.ndarray, leaves: np.ndarray) -> np.ndarray:
    """Calculate IoU between 1 box and M leaf boxes."""
    b_xmin, b_ymin, b_xmax, b_ymax = box
    b_area = max(0, b_xmax - b_xmin) * max(0, b_ymax - b_ymin)

    ixmin = np.maximum(b_xmin, leaves[:, 0])
    iymin = np.maximum(b_ymin, leaves[:, 1])
    ixmax = np.minimum(b_xmax, leaves[:, 2])
    iymax = np.minimum(b_ymax, leaves[:, 3])

    iw = np.maximum(0, ixmax - ixmin)
    ih = np.maximum(0, iymax - iymin)
    iarea = iw * ih

    l_area = (leaves[:, 2] - leaves[:, 0]) * (leaves[:, 3] - leaves[:, 1])
    union = b_area + l_area - iarea
    iou = np.zeros_like(iarea, dtype=np.float32)
    valid = union > 0
    iou[valid] = iarea[valid] / union[valid]
    return iou


def _collect_leaves(node: BlockNode) -> List[BlockNode]:
    leaves: List[BlockNode] = []
    def traverse(n: BlockNode):
        if not n.children:
            leaves.append(n)
        else:
            for child in n.children:
                traverse(child)
    traverse(node)
    return leaves


def _sort_leaf_lines_robust(line_indices: List[int], orig_bboxes: np.ndarray, is_vertical: bool) -> List[int]:
    """Sort text lines within a single leaf partition using coordinate margin comparison."""
    if len(line_indices) <= 1:
        return line_indices

    widths = orig_bboxes[line_indices, 2] - orig_bboxes[line_indices, 0]
    heights = orig_bboxes[line_indices, 3] - orig_bboxes[line_indices, 1]
    span_median = float(np.median(widths) if is_vertical else np.median(heights))
    margin = max(4.0, span_median * 0.35)

    # Tuple: (cx, cy, orig_idx)
    items = []
    for idx in line_indices:
        b = orig_bboxes[idx]
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        items.append((cx, cy, idx))

    def cmp_v(a, b):
        # Vertical text: right-to-left columns, top-to-bottom within column
        cx_a, cy_a, _ = a
        cx_b, cy_b, _ = b
        if cx_b - cx_a > margin:
            return 1   # b is further right -> b before a
        elif cx_a - cx_b > margin:
            return -1  # a is further right -> a before b
        else:
            return -1 if cy_a < cy_b else 1

    def cmp_h(a, b):
        # Horizontal text: top-to-bottom rows, left-to-right within row
        cx_a, cy_a, _ = a
        cx_b, cy_b, _ = b
        if cy_b - cy_a > margin:
            return -1  # a is higher -> a before b
        elif cy_a - cy_b > margin:
            return 1   # b is higher -> b before a
        else:
            return -1 if cx_a < cx_b else 1

    sorted_items = sorted(items, key=functools.cmp_to_key(cmp_v if is_vertical else cmp_h))
    return [it[2] for it in sorted_items]


def _sort_tree_nodes(node: BlockNode, orig_bboxes: np.ndarray) -> Tuple[int, int]:
    """Recursively sort nodes and determine reading order."""
    if node.line_idx:
        w = orig_bboxes[node.line_idx, 2] - orig_bboxes[node.line_idx, 0]
        h = orig_bboxes[node.line_idx, 3] - orig_bboxes[node.line_idx, 1]
        node.num_lines = len(node.line_idx)
        node.num_vertical_lines = int((w < h).sum())
        node.line_idx = _sort_leaf_lines_robust(node.line_idx, orig_bboxes, node.is_vertical())
    else:
        for child in node.children:
            num, v_num = _sort_tree_nodes(child, orig_bboxes)
            node.num_lines += num
            node.num_vertical_lines += v_num

        if node.is_x_split() and node.is_vertical():
            # For horizontal split of vertical text, right side comes first
            node.children = node.children[::-1]

    return node.num_lines, node.num_vertical_lines


def _collect_reading_order(node: BlockNode) -> List[int]:
    """Collect final ordered line indices in pre-order traversal."""
    ordered: List[int] = []
    def traverse(n: BlockNode):
        if n.line_idx:
            ordered.extend(n.line_idx)
        for child in n.children:
            traverse(child)
    traverse(node)
    return ordered


def solve_xy_cut_order(bboxes: np.ndarray) -> List[int]:
    """Solve reading order rank for a set of bounding boxes [N, 4].

    Returns:
        List of indices in reading order, e.g. [3, 0, 1, 2, ...]
    """
    n = len(bboxes)
    if n <= 1:
        return list(range(n))

    grid = _get_optimal_grid(n)
    bboxes_norm, x_grid, y_grid = _normalize_bboxes(bboxes, grid)
    table = _make_mesh_table(bboxes_norm, x_grid, y_grid)

    root = BlockNode(0, 0, x_grid, y_grid)
    _recursive_xy_cut(table, root)

    leaves = _collect_leaves(root)
    if not leaves:
        return list(range(n))

    leaf_boxes = np.array([leaf.get_coords() for leaf in leaves], dtype=np.float32)
    for i, b in enumerate(bboxes_norm):
        ious = _calc_box_iou(b, leaf_boxes)
        best_leaf_idx = int(np.argmax(ious))
        leaves[best_leaf_idx].line_idx.append(i)

    _sort_tree_nodes(root, bboxes)
    return _collect_reading_order(root)


def deduplicate_detections(detections: Sequence[Detection], iou_threshold: float = 0.8) -> List[Detection]:
    """Deduplicate overlapping text line boxes (IoU / min_area > 0.8).
    
    IMPORTANT: Only deduplicate among text line candidates (class 1, 2, 3, 4, 5, 16).
    Do NOT deduplicate enclosing blocks (class 0: text_block, 6: block_fig) against lines.
    """
    line_candidates: List[Detection] = []
    other_detections: List[Detection] = []

    for d in detections:
        if d.is_text_line:
            line_candidates.append(d)
        else:
            other_detections.append(d)

    unique_lines: List[Detection] = []
    for d in line_candidates:
        b = d.box
        b_area = b.width * b.height
        is_dup = False
        for prev in unique_lines:
            a = prev.box
            a_area = a.width * a.height
            ixmin = max(a.xmin, b.xmin)
            iymin = max(a.ymin, b.ymin)
            ixmax = min(a.xmax, b.xmax)
            iymax = min(a.ymax, b.ymax)
            iarea = max(0, ixmax - ixmin) * max(0, iymax - iymin)
            min_area = min(a_area, b_area)
            if min_area > 0 and (iarea / min_area) > iou_threshold:
                # Keep the detection with higher confidence
                if d.confidence > prev.confidence:
                    prev.box = d.box
                    prev.class_index = d.class_index
                    prev.confidence = d.confidence
                    prev.pred_char_count = d.pred_char_count
                is_dup = True
                break
        if not is_dup:
            unique_lines.append(d)

    return unique_lines + other_detections


@dataclass
class ResolvedLayout:
    ordered_body_lines: List[Detection]
    headers: List[Detection]      # 8: block_pillar
    footers: List[Detection]      # 9: block_folio
    figures: List[Detection]      # 6: block_fig
    ads: List[Detection]          # 7: block_ad
    tables: List[Detection]       # 15: block_table
    blocks: List[Detection]       # 0: text_block


class LayoutResolver:
    """End-to-End semantic layout and reading-order resolver for NDLOCR-NextGen."""

    def __init__(self, enable_xy_cut: bool = True) -> None:
        self.enable_xy_cut = enable_xy_cut

    def resolve(self, detections: Sequence[Detection], img_w: int, img_h: int) -> ResolvedLayout:
        """Resolve reading order and separate semantic layers (body, headers, footers, figures)."""
        # 1. Deduplicate lines
        cleaned = deduplicate_detections(detections)

        # 2. Partition by semantics
        body_candidates: List[Detection] = []
        headers: List[Detection] = []
        footers: List[Detection] = []
        figures: List[Detection] = []
        ads: List[Detection] = []
        tables: List[Detection] = []
        blocks: List[Detection] = []

        for d in cleaned:
            if d.class_index in (1, 2, 3, 4, 5, 16):
                body_candidates.append(d)
            elif d.class_index == 8:
                headers.append(d)
            elif d.class_index == 9:
                footers.append(d)
            elif d.class_index == 6:
                figures.append(d)
            elif d.class_index == 7:
                ads.append(d)
            elif d.class_index == 15:
                tables.append(d)
            elif d.class_index == 0:
                blocks.append(d)

        # 3. Sort headers and footers simply by position
        headers.sort(key=lambda d: (-d.box.xmin if d.box.is_vertical else d.box.ymin))
        footers.sort(key=lambda d: (-d.box.xmin if d.box.is_vertical else d.box.ymin))

        # 4. Resolve body line reading order
        if not body_candidates:
            return ResolvedLayout(
                ordered_body_lines=[],
                headers=headers,
                footers=footers,
                figures=figures,
                ads=ads,
                tables=tables,
                blocks=blocks,
            )

        if not self.enable_xy_cut or len(body_candidates) <= 2:
            # Fallback 1D sort
            v_count = sum(1 for d in body_candidates if d.box.is_vertical)
            is_vert = v_count >= len(body_candidates) / 2
            if is_vert:
                ordered_lines = sorted(body_candidates, key=lambda d: -d.box.xmin)
            else:
                ordered_lines = sorted(body_candidates, key=lambda d: d.box.ymin)
        else:
            # Recursive XY-Cut
            boxes_np = np.array([d.box.as_tuple() for d in body_candidates], dtype=np.int32)
            ordered_indices = solve_xy_cut_order(boxes_np)
            ordered_lines = [body_candidates[idx] for idx in ordered_indices]

        return ResolvedLayout(
            ordered_body_lines=ordered_lines,
            headers=headers,
            footers=footers,
            figures=figures,
            ads=ads,
            tables=tables,
            blocks=blocks,
        )
