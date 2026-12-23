"""The boards FactorFlow knows, looked up by name (``--board alveo-u55c``).

One file per board: the device, its shell and its limits, each number with its source. Users
never pass these numbers themselves. To add a board, write its file (board.py says which fields)
and list it here.
"""
from __future__ import annotations

from boards.alveo_u55c import ALVEO_U55C
from boards.board import Board

BOARDS = {b.name: b for b in (ALVEO_U55C,)}


def get_board(name: str) -> Board:
    """The board called ``name``; raises ``KeyError`` naming the known boards."""
    try:
        return BOARDS[name]
    except KeyError:
        raise KeyError(f"unknown board {name!r}; known boards: {sorted(BOARDS)}") from None
