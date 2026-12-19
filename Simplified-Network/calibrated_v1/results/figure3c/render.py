"""Make a self-contained Plotly plot with data from compute.py, no package installation."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json,re,hashlib,urllib.request
import numpy as np

D=Path(__file__).resolve().parent
plot=D/'figure3c.html'
uri='https://files.pythonhosted.org/packages/14/dd/997790937cc1f7103df54a2e802dc9020ddcaae0a9e7ac464982760e07fc/plotly-4.14.0-py2.py3-none-any.whl'
wheelsha='d726cfb42618316fadb0cd1505ea6d0c53052d98f484a9ecac9affd9217f99f9'
def runtime():
    if plot.exists():
        m=re.search(r'<script id="plotly-lib">([\s\S]*?)</script><!-- end plotly -->',plot.read_text(encoding='utf-8'))
        if m:return m.group(1)
    raw=urllib.request.urlopen(uri,timeout=35).read()
    assert hashlib.sha256(raw).hexdigest()==wheelsha
    with ZipFile(BytesIO(raw)) as archive:
        src=archive.read('plotly/package_data/plotly.min.js').decode('utf-8')
    assert 'plotly.js v' in src[:110].lower()
    return src.replace('</script>',r'<\/script>')

def render():
    js=runtime()
    info=json.loads((D/'fits.json').read_text())
    payload=[]
    with np.load(D/'observations.npz') as z:
        for tag in ['bsb','calibrated']:
            a=z[tag+'_points']
            payload.append({'fit':info[tag]['fit'],'x':a[:,2].tolist(),'y':a[:,3].tolist(),
                'z':a[:,4].tolist(),'meta':a[:,[0,1,5,6]].round(4).tolist(),
                'gx':z[tag+'_x'].tolist(),'gy':z[tag+'_y'].tolist(),'plane':z[tag+'_plane'].tolist()})
    h=(D/'template.html').read_text(encoding='utf-8')
    h=h.replace('<!-- data -->',json.dumps(payload,separators=(',',':'),allow_nan=False))
    h=h.replace('<!-- plotly.js -->',js)
    plot.write_text(h,encoding='utf-8')
    print(js[:66],plot.stat().st_size)

if __name__=='__main__':render()
