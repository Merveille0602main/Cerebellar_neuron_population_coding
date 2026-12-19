"""Extract reference means and SDs from Figure 5b. These are not raw data."""
from cohort import *
from PIL import Image
import fitz,io,csv

PDF=REF/'s42003-022-04213-y.pdf'
def groups(y):
    return [float(g.mean()) for g in np.split(y,np.where(np.diff(y)>1)[0]+1) if len(g)]
def measure():
    with fitz.open(PDF) as doc:
        assert 365 in [r[0] for r in doc[7].get_images()]
        im=np.asarray(Image.open(io.BytesIO(doc.extract_image(365)['image'])).convert('RGB'),int)
    assert im.shape==(2550,1836,3)
    red=(im[:,:,0]>175)&(im[:,:,1]<120)&(im[:,:,2]<120)
    gray=(im.max(2)-im.min(2)<16)&(im.mean(2)>65)&(im.mean(2)<180)
    xs=[[[153,276,399,522],[178,301,424,547]],[[784,907,1030,1153],[808,931,1054,1177]],
        [[1376,1499,1621,1744],[1400,1523,1646,1769]]]
    units=['spikes_40ms','latency_ms','ca_uM']
    result=[]
    for a,(x,values) in enumerate(zip([122,752,1344],[[6,4,2,0],[10,5],[2,1.5,1,.5]])):
        ticks=groups(np.where((im[780:1199,x-11:x-3].mean(-1)<135).sum(1)>4)[0]+780)
        slope,offset=np.polyfit(ticks,values,1)
        assert max(abs(np.polyval([slope,offset],ticks)-values))<.005
        for j,mask in enumerate((red,gray)):
            for k,xc in enumerate(xs[a][j],1):
                h=mask[785:1188,xc-14:xc+15].sum(1)
                top,bot=groups(np.flatnonzero(h>12)+785)
                mid=(top+bot)/2
                dots=groups(np.flatnonzero(h>5)+785)
                assert abs(dots[len(dots)//2]-mid)<1.
                result.append(dict(source='published_Fig5b_digitized',arm=['control','full'][j],metric=units[a],
                    drive=k,mean=round(offset+slope*mid,5),sd=round(abs(slope)*(bot-top)/2,5),
                    units_per_pixel=round(abs(slope),6),x_pixel=xc,top_pixel=top,bottom_pixel=bot,
                    pdf_sha256=sha(PDF)))
    return result
if __name__=='__main__':
    rows=measure()
    with (OUT/'published_5b.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    for r in rows:print(r['arm'],r['metric'],r['drive'],r['mean'],r['sd'])
