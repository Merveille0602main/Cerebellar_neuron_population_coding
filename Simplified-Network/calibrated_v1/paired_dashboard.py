"""Create a self-contained Chinese research readout. No external scripts or fonts."""
import base64
import csv
import html
import json
import math
from pathlib import Path

OUT=Path(__file__).resolve().parent/'results/paired'
VS=('bsb','baseline','calibrated')
VERSION=dict(zip(VS,['BSB 存档','原始 full-v2','校准版']))
ARMS=('control','no_gap','no_grc_gaba','no_goc_inhibition')
LABEL=dict(zip(ARMS,['标准','关电耦合','关 GrC 突触抑制','关互抑与电耦合']))
PAIR_NAMES=dict(electrical='关电耦合',goc_to_grc='关 GrC 突触抑制',
                mutual_given_no_gap='无电耦合时再关互抑',both='同时关互抑及电耦合')
PAPER='https://www.nature.com/articles/s42003-022-04213-y'
ARCH='https://doi.org/10.5281/zenodo.'
SOURCE='https://github.com/Helveg/deschepper-etal-2022-source/tree/897eb74e942ce64a90b67090cae0da7e467978f8'
STYLE="""
*{box-sizing:border-box}body{margin:0;color:#16314a;background:#f5f8fa;font:15px/1.8 system-ui,"Microsoft YaHei",sans-serif}
main,nav div{width:min(1170px,95%);margin:auto}main{padding:48px 0}
small,h5{color:#08796f;font-size:12px;font-weight:700;letter-spacing:.11em}h1,h2,h3{line-height:1.32;letter-spacing:.01em}
h1{font-size:clamp(25px,4vw,42px);margin:10px 0 13px}h2{font-size:25px;margin:8px 0 15px}
h3{margin:26px 0 10px;font-size:18px}p{max-width:1000px;margin:9px 0 16px}
header{padding:0 2% 20px}section{margin:24px 0;background:#fff;border:1px solid #e3eaee;border-radius:12px;padding:clamp(15px,3vw,34px);scroll-margin-top:70px}
nav{background:#fff;border-bottom:1px solid #e0e9ec;position:sticky;top:0;z-index:5}
nav div{display:flex;gap:23px;padding:12px 0;overflow-x:auto;white-space:nowrap}
a{color:#006b64;text-decoration-thickness:1px;text-underline-offset:4px}nav a{text-decoration:none;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:14px;margin:20px 0 0}
.grid div{padding:18px 20px;border-top:3px solid #08796f;background:white;color:#516779;border-radius:4px;font-size:13px}
b{color:#0a605c}.grid b{font-size:23px;display:block;line-height:1.5}.scroll{overflow-x:auto;margin:12px 0 15px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #e6ecef}th{color:#425f72;background:#f2f6f8}
td:first-child,th:first-child{text-align:left}tr.calibrated{background:#f1faf8}tr.baseline td:nth-child(2){color:#a34525}
tr.calibrated td:nth-child(2){color:#006b64}tr:hover{background:#e8f2fa}
details{margin:14px 0}summary{cursor:pointer;font-weight:600;color:#0a6763}
figure{margin:15px 0;overflow-x:auto}img{display:block;width:100%;min-width:800px}
.muted{color:#546e7f;font-size:13px}.call{background:#f1f8f6;border-left:3px solid #15887d;padding:14px 18px;margin:16px 0}
.files{display:flex;flex-wrap:wrap;gap:10px}.files a{border:1px solid #c9dce2;border-radius:5px;padding:5px 10px;text-decoration:none}
@media print{nav,.files{display:none}body{background:white;font-size:10pt}main{padding:0;width:100%}section{padding:5px;border:0}figure,tr,h3{break-inside:avoid}img{min-width:0}table{font-size:8pt}th,td{padding:3px}.scroll{overflow:visible}details>*{display:block}}
"""


def csvrows(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((OUT/(name+'.json')).read_text())


def number(x,n=2,scale=1,sign=False):
    if x is None or x=='':
        return '—'
    v=float(x)*scale
    assert math.isfinite(v)
    return format(v,('+' if sign else '')+f',.{n}f').replace('-','−')


def box(title,items):
    head=''.join('<th>'+html.escape(s)+'</th>' for s in title)
    body=''
    for cls,cells in items:
        assert len(cells)==len(title),(cells,title)
        body+=f'<tr class="{cls}">'+''.join('<td>'+html.escape(str(s))+'</td>' for s in cells)+'</tr>'
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def tab(rows,spec,sizes=False):
    head=['条件','数据']+(['次数'] if sizes else [])+[z[0] for z in spec]
    listing=[]
    for a in ARMS:
        for v in VS:
            if (v,a) not in rows:
                continue
            row=rows[v,a]
            cells=[LABEL[a],VERSION[v]]+([row['repeats']] if sizes else [])
            for _,k,*fmt in spec:
                cells.append(number(row.get(k),*fmt))
            listing.append((v,cells))
    return box(head,listing)


def url(href,label):
    return f'<a href="{href}">{label}</a>'


def binary(name,kind):
    return 'data:'+kind+';base64,'+base64.b64encode((OUT/name).read_bytes()).decode()


def figure(name,title):
    return '<figure><img alt="'+title+'" src="'+binary(name+'.png','image/png')+'"></figure>'


def section(anchor,idx,name,body):
    return f'<section id="{anchor}"><small>{idx}　/　颗粒层</small><h2>{name}</h2>{body}</section>'


def interval(r,scale=1,places=1):
    return number(r['delta'],places,scale,True)+'　['+number(r['lo95'],places,scale,True)+'，'+number(r['hi95'],places,scale,True)+']'


def build():
    validation=load('validation')
    assert set(validation['arms'])==set(ARMS) and load('paired_study')['paired_complete']
    rest={(r['version'],r['arm']):r for r in csvrows('rest')}
    sens={(r['version'],r['arm']):r for r in csvrows('sensory')}
    differences={(d['comparison'],d['arm_or_contrast'],d['measure']):d for d in csvrows('effects')}
    check=load('fig4_examples')
    assert len(rest)==10 and len(sens)==11
    assert len([t for t in csvrows('trials') if t['version']!='bsb'])==80
    z=rest['calibrated','control']
    burst=sens['calibrated','control']
    targets=sens['bsb','control']
    assert not any(validation['bsb_common_mf_windows'].values())
    anchors=[('setup','实验设计'),('osc','振荡'),('sync','同步性'),('sense','感觉响应'),
             ('effects','配对效应'),('encoding','树突编码'),('audit','核验与下载')]
    doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    doc+='<title>颗粒层全网络配对验证</title><style>'+STYLE+'</style><body><nav><div>'
    doc+=''.join(url('#'+a,t) for a,t in anchors)+'</div></nav><main>'
    doc+='<header><small>FULL-V2　 /　 CALIBRATED V1　 /　 BSB</small><h1>小脑颗粒层全网络配对验证</h1>'
    doc+='<p>一张固定接线图，四种回路状态，两个模型版本。对照 De Schepper 等 2022 年的论文与模拟原始记录。</p>'
    doc+='<div class="grid">'
    for title,value,note in [('完成的成对输入','40 对','另有 4 对连续四秒静息记录'),
        ('标准组 GoC 放电率',number(z['go_Hz'])+' Hz','BSB 四秒记录为 18.42 Hz'),
        ('标准组 GoC 近邻重合率',number(z['near_raw'],2,100)+'%','BSB 四秒记录为 39.00%'),
        ('40 毫秒内活跃 GrC',number(burst['gr_active'],1),'BSB 十次均值为 '+number(targets['gr_active'],1))]:
        doc+=f'<div>{title}<b>{value}</b>{note}</div>'
    doc+='</div></header>'
    body=f"""<p>以 {url(PAPER,'原论文')} 和 {url(ARCH+'7230288','原始接线')} 为参照。保留 117 条 MF、2,336 个小球、28,615 个 GrC 和 70 个 GoC。时间步长 0.025 毫秒，双精度，32 ℃。以胞体向上越过负 20 mV 统计事件。校准中同时改变了几项内在通道、受体动力学、启动位点与电耦合更新时间，版本差不能分解为单个通道的贡献。</p>
    <div class="call"><b>读图结论</b>　校准后标准组放电率、近邻重合率、感觉招募和树突编码接近 BSB 记录。标准组的 theta 局部峰仍偏低，去掉电耦合后的频带功率变化方向与 BSB 原始文件不同。没有预先设定等效界值，无法据此宣布整套网络已复现。</div>"""
    body+=box(['条件','GoC 间电耦合','GoC 化学互抑','GoC 对 GrC 突触抑制','主要用途'],[
        ('',['标准','开','开','开','基准状态']),('',['关电耦合','关','开','开','保留化学互抑']),
        ('',['关 GrC 突触抑制','开','开','关','观察 GrC 去抑制']),
        ('',['关互抑与电耦合','关','关','开','与关电耦合组比较互抑'])])
    body+='<p>两个版本各组共用十个输入种子，编号为 318、319、321 至 328。校准版关 GrC 突触抑制时仍保留持续性抑制，原始 full-v2 没有单独的持续性 GrC GABA。论文中的药理阻断同时解除两者。双关闭组保留了 GoC 对 GrC 抑制。</p>'
    body+='<p>每个版本每组各有一条四秒记录与十个感觉试次。版本内的四组以及版本间的同组都按输入配对。BSB 的外部输入时序不同，独立列出。重复单位是固定网络上的输入实现，所有区间均不包含不同接线或动物的变异。</p>'
    doc+=section('setup','01','哪些比较可以配对',body)
    body=f"""<p>{url(ARCH+'7231187','BSB 振荡存档')} 中两个群体均出现 9.75 Hz 的 theta 局部峰，与论文约 9.7 Hz 对应。关闭电耦合的文件仍有 7 Hz 局部峰。论文所述的峰移出 theta 与此处“带内最强局部峰”的定义不同。两份作者文件用了不同的 MF 实现。</p>"""
    body+=figure('spectra','四组 GrC 与 GoC 平滑频谱')
    body+=tab(rest,[('GrC Hz','gr_Hz',3),('GoC Hz','go_Hz',3),('GrC 局部 Hz','gr_theta_peak'),
                    ('GoC 局部 Hz','go_theta_peak'),('GrC 主峰 Hz','gr_all_peak'),('GoC 主峰 Hz','go_all_peak')])
    body+='<p class="muted">分析第 4 到 8 秒。局部峰只选 5 到 10 Hz 的局部极大值，主峰取 3 到 30 Hz 平滑最高值。作者程序截到最后一个脉冲，丢弃最初五个频点，采用 51 点六阶 Savitzky–Golay 平滑。缺峰用横线标示。</p>'
    body+=tab(rest,[('GrC 占比 %','gr_theta_ratio',2,100),('GoC 占比 %','go_theta_ratio',2,100),
                    ('GrC 移位概率','gr_shift_p',3),('GoC 移位概率','go_shift_p',3),('10 Hz 相干','coh_10Hz',3),
                    ('GrC 静默数','gr_silent',0),('GoC 静默数','go_silent',0)])
    body+='<p>占比按固定 1,600 箱去均值后计算，分母为 3 到 30 Hz 的未平滑功率。独立循环移位每个细胞的脉冲列 199 次，比较 5 到 10 Hz 的最大功率。最小随机化概率为 0.005。相干用七个相邻重叠一半的一秒窗计算。该检验只能识别共同时间结构，不能排除 MF 共同驱动。</p>'
    body+='<details open><summary>峰值对算法有多敏感</summary>'
    body+='<p>在看到峰位差异后加做多窗谱分析。保持连续四秒，采用四个 DPSS 窗，时间带宽积 2.5。下表展示标准组与单关电耦合组的带内最大值，带内最大值可能处在边界。第一列按照作者脚本选局部峰，其他两列在固定时间窗按功率选频点。</p>'
    lines=[]
    for r in csvrows('spectrum_sensitivity'):
        if r['arm'] in ARMS[:2]:
            lines.append((r['version'],[LABEL[r['arm']],VERSION[r['version']],{'go':'GoC','gr':'GrC','mf':'MF'}[r['pop']],
                     *[number(r[k]) for k in ('author_local_Hz','blackman_max_Hz','dpss_max_Hz')],
                     number(r['ratio_dpss'],2,100)]))
    body+=box(['条件','数据','细胞群','平滑局部 Hz','未平滑 Hz','多窗 Hz','多窗占比 %'],lines)
    body+='<p>校准版标准组的 GoC 和 MF 在多窗法中都以 9.5 Hz 为带内最大值，GrC 为 5.5 Hz。同一输入内出现相同频率不能证明网络自主生成该节律。切换估计器后，GoC 关闭电耦合的功率占比变化方向仍与 BSB 相反，GrC 的变化接近零且依赖估计器。</p></details>'
    doc+=section('osc','02','局部峰、频带功率和跨群体相干',body)
    body=figure('synchrony','放电率和扣除局部期望的近邻同步')
    body+=tab(rest,[('命中数','weighted_hits',0),('源脉冲机会','opportunities',0),
                    ('实测 %','near_raw',2,100),('期望 %','near_expected',2,100),
                    ('超额 25','near_excess_25',2,100),('超额 50','near_excess',2,100),('超额 100','near_excess_100',2,100)])
    body+='<p>按真实 ID 配对，共 384 个直接电连接和 842 个间接连接的有向近邻对。每个源脉冲在目标前后 5 毫秒内命中一次或多次都记一次。超额列以百分点表示，列名中的数字为局部随机化时间箱的毫秒数。固定目标活动和每箱源脉冲个数，计算目标覆盖区间并集的期望命中率。</p>'
    body+=figure('lags','原图直接和间接近邻的标准化互相关')
    body+=f"""<p>{url(ARCH+'7231161','图 4 的标准和关电耦合记录')} 涵盖刺激前半秒与第 6.5 秒以后的时段。按真实 ID，重合率分别为 {number(check['control']['fig4']['near']['observed'],2,100)}% 和 {number(check['no_gap']['fig4']['near']['observed'],2,100)}%。将脉冲列按字符串顺序与位置矩阵相配可得到约 27.10%，但会错配细胞。主表使用连续四秒和正确 ID。{url(ARCH+'7231068','图 4b 增强条件')} 的毫秒双峰不作为普通电耦合条件的验收值。</p>"""
    doc+=section('sync','03','GoC 的毫秒同步是否随电耦合而变',body)
    body=f"""<p>同时向四条 MF 添加五个脉冲，相对时刻为 0、4、8、14 和 20 毫秒。{url(ARCH+'7235051','BSB 标准组十次记录')} 中首个文件与 {url(ARCH+'7235095','干预存档')} 的标准示例重复，只计一次。两个干预示例各有一份。关电耦合仅有图 4 的 GoC 示范记录，刺激前状态有别，单列为旁证。</p>"""
    body+=figure('psth','感觉刺激的时间过程')
    body+=tab(sens,[('活跃 GrC','gr_active',1),('试次 SD','gr_active_sd',1),
                    ('背景','gr_background',1),('扣背景','gr_all_excess',1),
                    ('直接输入','gr_driven_excess',1),('无直接输入','gr_undriven_excess',1)],True)
    body+='<p>主读出为刺激后 40 毫秒内至少发放一次的 GrC 数，SD 使用与作者一致的总体分母。背景为刺激前 12 个等长窗口的均值。直接输入与无直接输入均已扣除本组背景。扣背景是描述性校正，同一个细胞在无刺激反事实中的行为仍然未知。</p>'
    body+=figure('recruitment','同一输入的 GrC 招募数与背景校正')
    body+='<h3>GoC 的峰值与恢复</h3>'
    body+=tab(sens,[('刺激前 Hz','go_pre_Hz'),('前 40 ms Hz','go_burst_Hz'),('40 至 100 ms Hz','go_recovery_Hz'),
        ('峰值均值 Hz','go_peak_pooled_Hz'),('峰值样本','go_peak_count',0),
        ('单次最高值均值 Hz','go_peak_max_Hz'),('间隔中位 ms','go_interval_pooled_ms')],True)
    body+=f"""<p>峰值均值对 40 毫秒内至少两发的 GoC 细胞试次等权。单次最高值先在各次内取最大再平均。间隔取末次响应到窗外首次放电，限 500 毫秒内有恢复者。图 4 单关电耦合示例的前 40 毫秒和随后 60 毫秒为 {number(check['no_gap']['go_burst_Hz'])} 和 {number(check['no_gap']['go_recovery_Hz'])} Hz。</p>
    <p>论文图 5c 的标准与双关闭峰值为 213 和 308 Hz。标准组十份文件限于同一 40 毫秒窗，单次最高值均值为 215.49 Hz，合格细胞试次均值为 83.65 Hz。双关闭只公开了一份相应示例，无法验证论文中对应的重复统计。</p>"""
    body+='<h3>标准组相对十份 BSB 记录的偏差</h3><p>对两套模拟的十个背景实现分别独立抽样 10,000 次。下面是均值差的 95% 百分位区间。区间跨零不能证明等效，该分析也没有覆盖接线差异。</p>'
    control_names={'gr_active':'活跃 GrC 数','gr_all_excess':'扣背景 GrC 数','gr_pre_Hz':'GrC 刺激前 Hz',
                   'go_pre_Hz':'GoC 刺激前 Hz','gr_burst_Hz':'GrC 初段 Hz','go_burst_Hz':'GoC 初段 Hz',
                   'gr_recovery_Hz':'GrC 恢复 Hz','go_recovery_Hz':'GoC 恢复 Hz','go_peak_max_Hz':'GoC 试次最高 Hz',
                   'd1_lat20_ms':'单树突首发 ms','go_pause_median_ms':'GoC 各试次间隔中位数均值 ms'}
    compare={(r['version'],r['measure']):r for r in csvrows('control_vs_bsb')}
    body+=box(['指标','BSB 均值','原始减 BSB','校准减 BSB'],
              [('',[label,number(compare['baseline',k]['bsb']),
                *[interval(compare[v,k],1,2) for v in ROOT_NAMES]]) for k,label in control_names.items()])
    doc+=section('sense','04','感觉招募、峰值与恢复时程',body)
    measures=[('gr_active','活跃 GrC 数',1,1),('gr_all_excess','扣背景 GrC 数',1,1),
              ('pre_excess','刺激前超额同步，百分点',100,2),('go_burst_Hz','GoC 初段 Hz',1,2),
              ('go_recovery_Hz','GoC 恢复 Hz',1,2)]
    body='<p>每行给出配对均值差及 95% 区间。在同一张图上对十个输入种子有放回重采样 10,000 次，采用百分位法。各指标未作多重校正，区间用于描述输入不确定性。</p>'
    for key,name,scale,places in measures:
        rows=[]
        for a in ARMS:
            r=differences['version',a,key]
            rows.append(('',[LABEL[a],number(r['first'],places,scale),number(r['second'],places,scale),
                           interval(r,scale,places),r['positive']+' / '+r['negative']+' / '+r['zero']]))
        body+='<h3>'+name+'</h3>'+box(['条件','原始','校准','校准减原始　[95% 区间]','增 / 减 / 平'],rows)
        rows=[('',[label]+[interval(differences[v,k,key],scale,places) for v in ('baseline','calibrated','interaction')])
              for k,label in PAIR_NAMES.items()]
        body+=box(['干预减参照','原始版变化','校准版变化','两版变化之差'],rows)
    body+='<p>单关电耦合、关 GrC 突触抑制与双关闭的参照均为标准组。只在无电耦合的条件下，可以通过双关闭减去单关电耦合估计 GoC 互抑的边际作用。当前设计缺少保留电耦合而单独关闭互抑的条件，无法识别两者的完整交互。</p>'
    body+='<h3>刺激锁定的重合</h3>'+tab(sens,[('刺激前超额','pre_excess',2,100),
                 ('刺激窗实测 %','post_near',2,100),('跨试次期望 %','post_shift',2,100),
                 ('刺激窗超额','post_excess',2,100)],True)
    body+='<p>刺激前 500 毫秒按 50 毫秒局部期望校正。刺激后 40 毫秒改用相同细胞对、同一刺激时刻、其余九次试次中的目标脉冲列估计共同锁定。两种超额量单位均为百分点，基准不同，不能直接相减。跨试次期望依赖整组数据，仅作描述。</p>'
    doc+=section('effects','05','版本差与各条通路的作用',body)
    body=figure('encoding','按受刺激树突数分层的 GrC 编码')
    body+=tab(sens,[('脉冲数 NMI','nmi_spikes',3),('潜伏期 NMI','nmi_latency',3),
                    ('四树突平均钙 NMI','nmi_mean_ca',3),('单树突钙 NMI','nmi_single_ca',3),
                    ('跟随五脉冲','gr_four_all_pulses',0),('四树突样本','gr_four_trials',0)])
    body+=f"""<p>论文标准组的计数、首发、树突钙归一化互信息为 0.71、0.86、0.59，完全阻断 GrC GABA 后为 0.79、0.85、0.61，活跃数均值为 8,348，SD 为 1,724。校准版保留持续抑制。{url(SOURCE,'作者代码与数据说明')} 未提供全部原始钙记录。这里只对本模型计算刺激后 500 毫秒的四树突均值及固定随机抽取一根树突的敏感性结果。</p>
    <p>使用 ennemi 1.0.0 估计归一化互信息。计数加固定种子的微小扰动。首发只对有直接输入且在 20 毫秒内放电的内区细胞计算。四树突组跟随指每个输入后 4 毫秒内都至少一次放电，允许额外脉冲。</p>"""
    doc+=section('encoding','06','从受刺激树突到放电与钙',body)
    body='<p>四个主条件均完成，云端逐组文件指纹、输入哈希、细胞 ID、记录边界、事件计数、探针电压及种子顺序均已在本地复查。原始 full-v2 与校准版的 40 对感觉试次和 4 对静息记录独立核验。</p>'
    body+='<p>标准和关电耦合组使用原实验静息记录。另两组在独立目录补算。原始版从零重算的 200 毫秒检查中，事件完全一致，但两组分别有 1 和 18 个 GoC 电压采样点未逐位一致。保留失败记录，改用原始 200 毫秒检查点中的 1,189 个状态数组分支，不使用重放的近似状态。校准版补充实验的起始记录逐点一致。</p>'
    rows=[]
    for a in ARMS:
        for v in ROOT_NAMES:
            r=validation['arms'][a][v]
            e=r['early']
            rows.append((v,[LABEL[a],VERSION[v],e['events'],e['target_events'],e['same_count'],
                        number(e['first_mae_ms'],4),r['warm']['spikes']]))
    body+=box(['条件','版本','前 200 ms 放电','作者目标','等计数 GoC','首发绝对误差 ms','200 至 2300 ms 放电'],rows)
    body+='<p>双关闭条件中 70 个 GoC 在无 MF 驱动的 5.2 秒内具有相同轨迹，按一条起搏序列评估。原始版发放 53 次，校准版与目标均为 51 次。按序匹配前 51 次的平均绝对误差由 108.385 降至 0.204 毫秒。</p>'
    body+='<h3>下载数据表和核验清单</h3><div class="files">'
    for file in ('rest.csv','rest_contrasts.csv','spectrum_sensitivity.csv','sensory.csv','effects.csv',
                 'control_vs_bsb.csv','paired_cells.csv','trials.csv',
                 'windows.csv','dendrites.csv','regression.csv','validation.json','paired_study.json'):
        data=binary(file,'text/csv' if file.endswith('csv') else 'application/json')
        body+=f'<a download="{file}" href="{data}">{file}</a>'
    body+='</div><p class="muted">本页的图和数据内嵌，可离线阅读。表中横线代表未公开、不可估计或无同口径数据。指标与文件名保持英文以便复算。</p>'
    doc+=section('audit','07','可复核性与实验边界',body)
    (OUT/'index.html').write_text(doc+'</main></body></html>',encoding='utf-8')


ROOT_NAMES=VS[1:]
if __name__=='__main__':
    build()
