"""Offline point-hold statistics: python3 -m force_sensor_calibration.analyze_hold LOG."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import new_path, write_json, sha256


def analyze(rows):
    samples=[r for r in rows if r['event']=='sample']
    def event(name):
        return next((r for r in rows if r['event']==name),None)
    def rate(records):
        ts=np.array([r['timestamp_ns']/1e9 for r in records]);dt=np.diff(ts)
        return {'count':len(ts),'actual_hz':float(1/np.mean(dt)) if len(dt) and np.all(dt>0) else None,
                'maximum_gap_s':float(max(dt)) if len(dt) else None}
    contact,departure,hold=event('contact'),event('planned_departure'),event('hold_start')
    result={'scope':'experimental_point_hold_only','completed':bool(event('trial_end')),
            'faults':[r for r in rows if r['event'] in ('fault','retreat_failed','return_failed')],
            'force_logging':rate(samples),'joint_observations':rate([r for r in rows if r['event']=='joint']),
            'control_cycles':rate([r for r in rows if r['event']=='control_cycle']),
            'invalid_pairs':sum(r['event']=='invalid_force_pair' for r in rows),
            'unpaired_force':sum(r['event']=='unpaired_force' for r in rows),
            'observed_counter_gaps':sum(r.get('observed_counter_gap') or 0 for r in samples),
            'socket_drops':max([r.get('socket_drop_count') or 0 for r in rows]+[0]),
            'device_frame_loss_count':None,
            'limitations':['SDK feedback cache freshness unverified; host observation timestamps',
                           'Observed counter gaps are not manufacturer-verified frame loss counts',
                           'Adopted rotation/origin; no wipe coverage or three-trial certification'],
            'phases':{}}
    for phase in sorted({r['phase'] for r in samples}):
        f=np.array([r['F_press_N'] for r in samples if r['phase']==phase])
        result['phases'][phase]={'count':len(f),'min_N':float(min(f)),'peak_N':float(max(f)),
                                'rmse_to_6N':float(np.sqrt(np.mean((f-6)**2)))}
    if hold and departure:
        held=[r['F_press_N'] for r in samples if hold['timestamp_ns']<=r['timestamp_ns']<departure['timestamp_ns']]
        if held:
            fhold=np.asarray(held)
            result['hold_only']={'count':len(held),'mean_N':float(np.mean(fhold)),
                'min_N':float(min(fhold)),'max_N':float(max(fhold)),
                'rmse_N':float(np.sqrt(np.mean((fhold-6)**2))),
                'in_band_fraction':float(np.mean((fhold>=4.8)&(fhold<=7.2)))}
    result['full_peak_N']=max([r['F_press_N'] for r in samples],default=None)
    result['full_total_force_peak_N']=max([r['total_force_N'] for r in samples if 'total_force_N' in r],default=None)
    result['pass']=False
    if not (contact and departure and hold):
        result['incomplete_reason']='Missing contact, hold_start or planned_departure; no valid full statistics window'
        return result
    start=contact['timestamp_ns']/1e9+2;end=departure['timestamp_ns']/1e9
    selected=[r for r in samples if start<=r['timestamp_ns']/1e9<end]
    if not selected:return result
    t=np.array([r['timestamp_ns']/1e9 for r in selected]);f=np.array([r['F_press_N'] for r in selected])
    losses=[];low=None
    for ts,value in zip(t,f):
        if value<1.2 and low is None:low=ts
        if value>=1.2 and low is not None:
            if ts-low>.1:losses.append({'start_s_after_contact':low-contact['timestamp_ns']/1e9,'duration_s':ts-low})
            low=None
    if low is not None and end-low>.1:losses.append({'start_s_after_contact':low-contact['timestamp_ns']/1e9,'duration_s':end-low})
    band=[r for r in samples if contact['timestamp_ns']<=r['timestamp_ns']<departure['timestamp_ns'] and 4.8<=r['F_press_N']<=7.2]
    entry=(band[0]['timestamp_ns']-contact['timestamp_ns'])/1e9 if band else None
    duration=(departure['timestamp_ns']-hold['timestamp_ns'])/1e9
    result.update(statistics_window={'start_ns':contact['timestamp_ns']+2_000_000_000,'end_ns':departure['timestamp_ns']},
                  hold_duration_s=duration,band_entry_after_contact_s=entry,
                  rmse_N=float(np.sqrt(np.mean((f-6)**2))),in_band_fraction=float(np.mean((f>=4.8)&(f<=7.2))),
                  contact_losses=losses,statistics_samples=len(f))
    # Missing telemetry cannot count as a demonstrated pass.
    complete_data=t[0]-start<=.02 and end-t[-1]<=.02 and (len(t)>1 and max(np.diff(t))<=.02)
    result['pass']=bool(result['completed'] and not result['faults'] and complete_data and duration>=30
                        and entry is not None and entry<=2 and result['rmse_N']<=.9
                        and result['in_band_fraction']>=.95 and result['full_peak_N']<=9 and not losses
                        and result['force_logging']['actual_hz']>=100 and not result['invalid_pairs']
                        and not result['observed_counter_gaps'] and not result['socket_drops'])
    result['statistics_window_data_complete']=bool(complete_data)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('log',type=Path);a=p.parse_args()
    rows=[json.loads(line) for line in a.log.read_text().splitlines() if line.strip()]
    report=analyze(rows);report['source']={'path':str(a.log.resolve()),'sha256':sha256(a.log)}
    output=new_path('reports','b601_hold_statistics','.json');write_json(output,report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    samples=[r for r in rows if r['event']=='sample']
    if samples:
        t0=samples[0]['timestamp_ns'];fig,ax=plt.subplots(figsize=(12,4))
        ax.plot([(r['timestamp_ns']-t0)/1e9 for r in samples],[r['F_press_N'] for r in samples],lw=.6)
        ax.axhspan(4.8,7.2,alpha=.15,color='green');ax.axhline(6,color='green');ax.axhline(9,color='red')
        for r in rows:
            if r['event'] in ('contact','hold_start','planned_departure','fault','trial_end'):
                ts=(r['timestamp_ns']-t0)/1e9;ax.axvline(ts,alpha=.4);ax.text(ts,1,r['event'],rotation=90,transform=ax.get_xaxis_transform(),va='top')
        ax.set(xlabel='Time (s)',ylabel='Unfiltered compensated normal force (N)');fig.tight_layout()
        fig.savefig(output.with_suffix('.png'));plt.close(fig)
    print(json.dumps(report,indent=2,ensure_ascii=False));print('REPORT:',output)


if __name__=='__main__':main()
