from __future__ import annotations

from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    from ndlocr_nextgen.cli import main as cli_main

    return cli_main(argv)
