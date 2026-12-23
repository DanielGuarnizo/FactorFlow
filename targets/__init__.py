"""The hardware families FactorFlow can choose from, one package each (`--target <name>`).

A family's target.py defines the interface design_space.py searches: the parameters, what can be
built, what every point costs on a board, and the full specification of the chosen accelerator.
Every number in it is data with its provenance. The search itself is design_space.py's, the
boards are in boards/.
"""
