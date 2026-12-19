"""Machine-readable comparisons. No substitution of published or missing values."""
from pathlib import Path
import json
import csv
from protocol import MF,GRC,GOC,ARMS,SEEDS

HERE=Path(__file__).resolve().parent
PATH=HERE/'results'
NAMES={MF:'MF',GRC:'GrC',GOC:'GoC'}
REFERENCE={MF:(4.2,2.6),GRC:(.81,1.3),GOC:(19.,15.)}


def save_csv(name,fields,rows):
    with (PATH/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def build():
    rows=[]
    freq=[]
    sync=[]
    response=[]
    for p,(mean,sd) in REFERENCE.items():
        rows.append(['published','control','text_rest','',NAMES[p],mean,sd,'','','','','','','',''])
    for kind in ('archive','full-v2'):
        for arm in ARMS:
            rest=PATH/kind/('rest_'+arm+'.json')
            if rest.exists():
                report=json.loads(rest.read_text())
                for key,window in [('rate',4000),('initial500',500)]:
                    for p in NAMES:
                        info=report[key][p]
                        rows.append(rate_row(kind,arm,'oscillations',window,p,info))
                for p,info in report['oscillations'].items():
                    def at(k):
                        return (info[k] or {}).get('Hz')
                    freq.append([kind,arm,NAMES[p],info['author_bins'],at('author_smooth_theta_local'),at('author_smooth_max_3_30'),at('fixed_peak_3_30'),
                        at('fixed_peak_5_10'),info['fixed_ratio_5_10_over_3_30'],info['p_theta_max']])
                for name in ('observed','uniform'):
                    item=report[name]
                    info=item['coincidence5']
                    d=item['direct']
                    sync.append([kind,arm,name,info['ordered_pairs'],info['nonfiring_sources'],info['weighted_numerator'],
                                 info['weighted_denominator'],info['weighted_fraction'],info['mean_fraction'],
                                 item['spearman_electrotonic_vs_central_peak'],d['n_used'],
                                 *(d['negative_ms_z'] or [None,None]),d['zero_z'],*(d['positive_ms_z'] or [None,None])])
            burst=PATH/kind/('burst_'+arm+'.json')
            if not burst.exists():continue
            report=json.loads(burst.read_text())
            for j,baseline in enumerate(report['baseline']):
                identity=report['source_files'][j] if kind=='archive' else SEEDS[j]
                for p in NAMES:
                    rows.append(rate_row(kind,arm,'pre_burst',500,p,baseline[p],identity))
                response.append([kind,arm,identity,*report['activity_by_trial'][j].values()])
    save_csv('rates.csv',['source','arm','protocol','window_ms','population','mean_Hz','SD_cells_Hz','n','spikes',
             'silent','median_Hz','p95_Hz','mean_minus_paper_Hz','SD_minus_paper_Hz','file_or_seed'],rows)
    save_csv('spectra.csv',['source','arm','population','author_bins','smoothed_local_theta_Hz','smoothed_max_3_30_Hz','raw_max_3_30_Hz',
             'raw_max_5_10_Hz','power_fraction_theta','circular_shift_p'],freq)
    save_csv('synchrony.csv',['source','arm','control','ordered_pairs','silent_sources','coincident','opportunities',
              'fraction_pooled','fraction_by_pair','rho_distance','pairs_direct_used','lag_left_ms','z_left','z_zero',
              'lag_right_ms','z_right'],sync)
    if response:
        metrics=list(next(json.loads(f.read_text()) for f in PATH.glob('*/burst_*.json'))['activity_by_trial'][0])
        save_csv('sensory_trials.csv',['source','arm','file_or_seed',*metrics],response)


def rate_row(kind,arm,protocol,window,p,info,identity=''):
    m,s=REFERENCE[p]
    return [kind,arm,protocol,window,NAMES[p],*(info[k] for k in ('mean','SD','n','total','silent','median','p95')),
            info['mean']-m,info['SD']-s,identity]


if __name__=='__main__':build()
