"""Trace the full 64-CV calibrated GrC without the added tonic leak.
Use the existing exact-state GPU code generator. No PF truncation or extrapolation.
"""
from pathlib import Path
import trace_grc as t
from unittest.mock import patch
import os

def unblocked_cell(n=1):
    gr=t.reduced.PaperGranuleCell(temperature_celsius=32.,fold_pf=True,name=t.GRC,pop_size=(n,)).build().cell
    net=t.bc.Network()
    net.add_population(t.GRC,gr)
    return net,gr

if __name__=='__main__':
    dst=Path(os.environ['W'])/'off.json'
    with patch.object(t,'refnet',unblocked_cell):
        t.capture(dst)
