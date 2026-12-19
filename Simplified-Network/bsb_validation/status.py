"""Make one dated project snapshot from synchronized, read-only run files."""
import json
import argparse
from datetime import datetime,timedelta,timezone
from pathlib import Path
from campaign import report
from protocol import ARMS,SEEDS,REST_INIT,REST_BG,REST_END,WARM,SENSORY_END
from streams import write_result

HERE=Path(__file__).resolve().parent
LABEL={'control':'标准','no_gap':'关闭电耦合','no_grc_gaba':'关闭 GoC 至 GrC 抑制',
       'no_goc_inhibition':'关闭 GoC 互抑和电耦合'}


def fmt(x):
    return '—' if x is None else f'{x:,.0f}'


def accounting(conditions):
    per_trial=SENSORY_END-WARM
    standard={'control','no_gap'}
    total=elapsed=rest=background=finished=0
    if not set(conditions)<=set(ARMS):raise ValueError('Unknown condition')
    for arm in ARMS:
        goal=WARM+len(SEEDS)*per_trial
        if arm in standard:goal+=REST_END-REST_INIT
        total+=goal
        if arm not in conditions:continue
        row=conditions[arm]
        if goal!=row['planned_ms'] or not 0<=row['integrated_ms']<=goal:raise ValueError('Invalid clock')
        limits={'quiet':REST_INIT,'warm':WARM-REST_INIT,**{'burst_'+str(k):per_trial for k in SEEDS}}
        if arm in standard:limits['rest']=REST_END-REST_INIT
        segments=row['stages']
        if any(k not in limits or t['integrated_ms'] not in range(0,limits[k]+1,100)
               or (t['complete'] and t['integrated_ms']!=limits[k]) for k,t in segments.items()):
            raise ValueError('Unknown segment or length')
        if sum(s['integrated_ms'] for s in segments.values())!=row['integrated_ms']:
            raise ValueError('Duration mismatch')
        elapsed+=row['integrated_ms']
        if arm in standard:
            r=sum(segments[k]['integrated_ms'] for k in ('quiet','rest') if k in segments)
            rest+=r
            background+=max(0,r-REST_BG)
        finished+=int(row['phase']=='complete')
    return dict(total_ms=total,integrated_ms=elapsed,percent=100*elapsed/total,
                rest_ms=rest,rest_total_ms=2*REST_END,background_ms=background,
                background_total_ms=2*(REST_END-REST_BG),finished_arms=finished)


def snapshot(root):
    run=report(root)
    identity=run['identity']['simulator']
    acc=run['progress']=accounting(run['conditions'])
    order=['quiet','rest','warm']+['burst_'+str(i) for i in SEEDS]
    for arm,entry in run['conditions'].items():
        log=json.loads((root/arm/'summary.json').read_text())
        times=[float(t) for k in order for t in log['sessions'].get(k,{}).get('times_s',[])]
        if len(times)*100!=entry['integrated_ms']:raise ValueError('Changed snapshot')
        entry['last_block_s']=times[-1] if len(times)>1 else None
    if identity.get('startup')!='baseline' or 'gate_support' not in identity:raise ValueError('Not the HH campaign')
    lines=['# full-v2 云端实验进度','',
        '本地记录核对时间为北京时间 '+datetime.now(timezone(timedelta(hours=8))).strftime('%Y 年 %m 月 %d 日 %H 时 %M 分')+'。只统计已经同步到本地的完整记录块，队列状态可能随后改变。','',
        f"**主实验已积分 {acc['percent']:.1f}%**，四个条件合计 {acc['integrated_ms']:,} 毫秒，计划 {acc['total_ms']:,} 毫秒。每一条件共用的初始段只计一次。该数值表示积分进度，不能换算为生理吻合程度或剩余墙钟时间。",'',
        f"静息与振荡两组连同准备阶段已积分 {acc['rest_ms']:,} 毫秒，合计计划 {acc['rest_total_ms']:,} 毫秒。其中 4 Hz 统计窗已记录 {acc['background_ms']:,} 毫秒，目标 {acc['background_total_ms']:,} 毫秒。",'',
        '|条件|前 300 毫秒数值校验|本组积分进度|静息协议已积分 ms|已记录 4 Hz 背景 ms|感觉协议已预热 ms|完整感觉试次|百毫秒耗时中位数 s|最近一块耗时 s|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    values=[]
    for arm in ARMS:
        entry=run['conditions'].get(arm)
        standard=arm in ('control','no_gap')
        proof=root/arm/'prelude_check.json'
        check='待核对'
        if proof.is_file():
            s=json.loads(proof.read_text())
            if s['candidate_version']!=identity:raise ValueError('Unexpected proof')
            check='通过' if s['short_prelude_check'] and s['all_events_exact'] else '未通过'
        stages=entry['stages'] if entry else {}
        def elapsed(k):return stages.get(k,{}).get('integrated_ms',0)
        rest=elapsed('quiet')+elapsed('rest') if standard else None
        bg=max(0,rest-REST_BG) if standard else None
        warm=elapsed('quiet')+elapsed('warm')
        if warm>WARM or (standard and (rest>REST_END or bg!=max(0,elapsed('rest')+REST_INIT-REST_BG))):
            raise ValueError('Clock error')
        n=entry['complete_trials'] if entry else 0
        done=[int(s.split('_')[-1]) for s,v in stages.items() if s.startswith('burst_') and v['complete']]
        if sorted(done)!=list(SEEDS[:n]):raise ValueError('Discontiguous seeds')
        speed=entry['median_block_s_excluding_first'] if entry else None
        values.append(n)
        pct=100*entry['integrated_ms']/entry['planned_ms'] if entry else 0.
        recent=entry['last_block_s'] if entry else None
        lines.append(f'|{LABEL[arm]}|{check}|{pct:.1f}%|{fmt(rest)}|{fmt(bg)}|{fmt(warm)}|{n} / {len(SEEDS)}|{fmt(speed)}|{fmt(recent)}|')
    lines+=['',f'当前四组都有完整记录的感觉试次为 {min(values)} 次。每次以同一套 MF 和初始化输入配对。','',
            '- 前 300 毫秒仅比较求解器。标准组及关闭电耦合组包含短暂初始化，其余两组先完成无外源输入预热。数值检查通过不能证明模型与 BSB 的电生理响应一致。',
            '- 静息试验在第 4000 毫秒开始持续背景，至第 8000 毫秒结束。背景列达到 4000 后还需通过事件与电压复核，才进入正式统计。另两组不运行静息协议。',
            '- 感觉预热和静息试验共用前 200 毫秒。感觉预热至第 5200 毫秒。每次从同一状态分支，单次积分 1300 毫秒。不同时间线的积分时长不能直接相加。',
            '- 每个条件独占一张 RTX 5090。耗时中位数剔除首个编译块，未包含排队时间和恢复耗时。','',
            '详细资料见[运行数据](results/performance/gates.json)、[性能和数值核验](PERFORMANCE.md)、[验证方法](PROTOCOL.md)以及[作者记录复算](ARCHIVE.md)。','']
    write_result(HERE/'results/performance/gates.json',run)
    temp=HERE/'STATUS.md.partial'
    temp.write_text('\n'.join(lines),encoding='utf8')
    temp.replace(HERE/'STATUS.md')
    print(lines[4].split('，')[0])
    print('\n'.join(x for x in lines if x.startswith('|') and x.split('|')[1] in LABEL.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    snapshot(p.parse_args().root)
