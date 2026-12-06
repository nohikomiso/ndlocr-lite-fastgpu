from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import numpy as np


CLASS_NAMES: Dict[int, str] = {
    0: "text_block",
    1: "line_main",
    2: "line_caption",
    3: "line_ad",
    4: "line_note",
    5: "line_note_tochu",
    6: "block_fig",
    7: "block_ad",
    8: "block_pillar",
    9: "block_folio",
    10: "block_rubi",
    11: "block_chart",
    12: "block_eqn",
    13: "block_cfm",
    14: "block_eng",
    15: "block_table",
    16: "line_title",
}


@dataclass(slots=True)
class BBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(0, self.ymax - self.ymin)

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width * 0.8

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)

    def as_polygon(self) -> List[List[int]]:
        return [
            [self.xmin, self.ymin],
            [self.xmin, self.ymax],
            [self.xmax, self.ymin],
            [self.xmax, self.ymax],
        ]


@dataclass(slots=True)
class Detection:
    box: BBox
    class_index: int
    confidence: float
    pred_char_count: int

    @property
    def class_name(self) -> str:
        return CLASS_NAMES.get(self.class_index, f"class_{self.class_index}")

    @property
    def is_text_line(self) -> bool:
        # 1: line_main, 2: line_caption, 3: line_ad, 4: line_note, 5: line_note_tochu, 16: line_title
        return self.class_index in (1, 2, 3, 4, 5, 16)

    @property
    def is_meta(self) -> bool:
        # 8: block_pillar, 9: block_folio
        return self.class_index in (8, 9)

    @property
    def is_figure(self) -> bool:
        # 6: block_fig
        return self.class_index == 6


@dataclass(slots=True)
class TextLine:
    id: int
    box: BBox
    text: str
    confidence: float
    class_index: int = 1
    is_vertical: bool = True
    reading_order: int = -1

    @property
    def class_name(self) -> str:
        return CLASS_NAMES.get(self.class_index, f"class_{self.class_index}")


@dataclass(slots=True)
class LineDetail:
    id: int
    box: BBox
    text: str
    confidence: float
    class_index: int
    class_name: str
    is_vertical: bool
    reading_order: int = -1
    block_id: Optional[int] = None


@dataclass(slots=True)
class BlockDetail:
    id: int
    box: BBox
    class_index: int
    class_name: str
    is_vertical: bool
    confidence: float = 0.0
    line_ids: List[int] = field(default_factory=list)
    reading_order: int = -1


@dataclass(slots=True)
class NextGenPageDetail:
    page_index: int
    image_name: str
    width: int
    height: int
    lines: List[LineDetail] = field(default_factory=list)
    blocks: List[BlockDetail] = field(default_factory=list)
    headers: List[LineDetail] = field(default_factory=list)      # block_pillar
    footers: List[LineDetail] = field(default_factory=list)      # block_folio
    figures: List[BlockDetail] = field(default_factory=list)     # block_fig
    ads: List[BlockDetail] = field(default_factory=list)         # block_ad
    tables: List[BlockDetail] = field(default_factory=list)      # block_table


@dataclass(slots=True)
class PageResult:
    image_name: str
    width: int
    height: int
    lines: List[TextLine]
    inference_time_ms: float = 0.0
    detail: Optional[NextGenPageDetail] = None
    scan_load_error: Optional[str] = None

    @property
    def full_text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def scan_load_failed(self) -> bool:
        return bool(self.scan_load_error)
