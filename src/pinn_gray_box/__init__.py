"""PINN gray-box model for the industrial float glass furnace.

v0.5.0: temporal backbone (causal TCN or GRU) over sliding windows, with the
measured bath temperature -- and its finite difference -- entering the energy
balance.  See ``docs/arquitetura.md`` for the modelling rationale.
"""

__version__ = "0.5.0"
