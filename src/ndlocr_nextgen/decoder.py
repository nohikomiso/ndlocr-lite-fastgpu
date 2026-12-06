from __future__ import annotations

from pathlib import Path
from typing import Sequence
import yaml
import numpy as np

from ndlocr_nextgen.paths import charset_path as default_charset_path


class NDLmojiDecoder:
    """Fast character decoder using NDLmoji dictionary."""

    def __init__(
        self,
        charset_path: str | Path | None = None,
        profile: str | None = None,
    ) -> None:
        if charset_path is None:
            charset_path = default_charset_path(profile=profile)
        self.charset_path = Path(charset_path)
        with open(self.charset_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.charlist: tuple[str, ...] = tuple(data["model"]["charset_train"])

    def decode_logits_row(self, logits_row: np.ndarray) -> str:
        """Decode single line logits (seq_len, vocab_size) to string."""
        indices = np.argmax(logits_row, axis=1)
        stop_idx = np.where(indices == 0)[0]
        end_pos = stop_idx[0] if stop_idx.size > 0 else len(indices)
        chars = [self.charlist[i - 1] for i in indices[:end_pos]]
        return "".join(chars)

    def decode_indices_row(self, indices: np.ndarray | Sequence[int]) -> str:
        """Decode indices directly."""
        chars = []
        for idx in indices:
            if idx == 0:
                break
            chars.append(self.charlist[idx - 1])
        return "".join(chars)
