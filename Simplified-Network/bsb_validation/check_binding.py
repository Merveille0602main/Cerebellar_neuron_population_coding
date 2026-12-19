"""Replay the pinned PythonHocObject attribute setter on a live GABA.0 synapse.

This isolated test does not simulate a historical execution environment.
Running the full nrn-patch package requires MPI. The extracted setter has
no MPI dependencies. Verify source file SHA-256 before compiling that method.
"""
from pathlib import Path
import ast,hashlib,json
import neuron
from neuron import h
HERE=Path(__file__).resolve().parent
source=HERE.parent/'runs/bsb_reference/deps/nrn-patch/3.0.0b1/patch/objects.py'
expected='2eec539bf20b5874ab0e1b53d3f1eb757a92e625895041671e93758ae06b9430'
data=source.read_bytes()
if hashlib.sha256(data).hexdigest()!=expected:
    raise ValueError('Incorrect nrn-patch revision')
tree=ast.parse(data)
node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PythonHocObject')
setter=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__setattr__')
scope={}
exec(compile(ast.Module(body=[setter],type_ignores=[]),str(source),'exec'),scope)
Wrapper=type('IsolatedTest',(),{'__setattr__':scope['__setattr__']})
s=h.Section()
proc=h.glia__dbbs_mod_collection__GABA__0(s(.5))
proxy=Wrapper()
object.__setattr__(proxy,'_neuron_ptr',proc)
output={'neuron':neuron.__version__,'nrn_patch':'3.0.0b1','setter_only':True,
        'objects_py_sha256':expected,'native_before_pS':proc.gmaxA1}
for key,x in dict(gmax=3200.,U=.42,tau_rec=38.7,tau_facil=0.,tau_1=1.,Erev=-65.).items():
    setattr(proxy,key,x)
output.update(wrapper_gmax=proxy.__dict__.get('gmax'),native_after_gmax_pS=proc.gmaxA1,
              native_U=proc.U,native_tau_rec_ms=proc.tau_rec,native_tau_facil_ms=proc.tau_facil,
              native_tau_1_ms=proc.tau_1,native_Erev_mV=proc.Erev)
proxy.gmaxA1=3200.
output['native_after_gmaxA1_pS']=proc.gmaxA1
assert output['native_after_gmax_pS']==output['native_before_pS']
assert output['wrapper_gmax']==output['native_after_gmaxA1_pS']==3200.
assert output['native_U']==.42
(HERE/'binding_check.json').write_text(json.dumps(output,indent=2)+'\n')
print(output)
