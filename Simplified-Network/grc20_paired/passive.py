"""Recheck the passive tail fit independently of spiking. No BrainCell import needed."""
import ast
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def literal(path,name):
    return ast.literal_eval(next(node.value for node in ast.parse(path.read_text(encoding='utf8')).body
                                 if isinstance(node,ast.Assign) and getattr(node.targets[0],"id",None)==name))


def admittance(cylinders,frequencies):
    # Two physical arms are represented by a single cable, doubled segment lengths,
    # one quarter of the original resistivity. Input at the last active CV centre.
    diameter=.15e-4
    omega=2*np.pi*np.asarray(frequencies)
    leak=3.5301616e-7
    cm=1.e-6
    r=[ra*(length*1.e-4)/(np.pi*(diameter/2)**2) for length,ra in [(40,25),*cylinders]]
    port=0
    for i in range(len(cylinders),0,-1):
        area=np.pi*diameter*cylinders[i-1][0]*1.e-4
        yc=port+area*(leak+1j*omega*cm)
        port=yc/(1+(r[i]+r[i-1])*.5*yc)
    return port


if __name__=="__main__":
    selected=literal(HERE/"grc20.py","LOAD")
    np.testing.assert_allclose(sum(c[0] for c in selected),48*40)
    for label,freqs in [("fit",[0,1,3,10,30,100,300,1000,3000]),
                        ("held-out",[2,5,20,50,200,500,2000])]:
        full=admittance([(40,25)]*48,freqs)
        rel=np.abs(admittance(selected,freqs)/full-1)
        print(label,"relative RMS",np.mean(rel**2)**.5,"max",np.max(rel))
        assert np.max(rel)<.03
