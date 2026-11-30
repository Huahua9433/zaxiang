"""Report compensated normal-force evidence without inferring physical contact labels."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import numpy as np
from .common import HOME, read_json, rows, sha256, write_json
from .core import load_compensation, compensate_sample


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata",type=Path)
    parser.add_argument("--label",required=True)
    a=parser.parse_args()
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in a.label):
        raise ValueError("Invalid label")
    meta=read_json(a.metadata)
    cal=load_compensation()
    if meta['sensor_config']!=cal.config:
        raise ValueError('Capture/preparation configuration differs from selected compensation')
    for key in ('raw','paired'):
        if sha256(meta[key+'_path'])!=meta[key+'_sha256']:raise ValueError('Source changed')
    valid,invalid=[],Counter()
    for row in rows(meta['paired_path']):
        if row.get('event')!='sample':continue
        try:
            result=compensate_sample(cal,row)
            tool_axis=cal.kinematics.link6(result['q_rad'])[:3,2]
            result['F_tool_normal_N']=-float(tool_axis @ np.asarray(result['force_linear_N']))
            valid.append(result)
        except (ValueError,KeyError,TypeError) as exc:
            invalid[row.get('pair_error',str(exc))]+=1
    table=HOME/f'data/reports/{a.label}_samples.csv'
    with table.open('x',newline='') as stream:
        w=csv.writer(stream);w.writerow(['pose_id','timestamp_ns','q_timestamp_ns','Fx_linear_N','Fy_linear_N','Fz_linear_N','F_press_N','F_tool_normal_N'])
        for r in valid:w.writerow([r['pose_id'],r['timestamp_ns'],r['q_timestamp_ns'],*r['force_linear_N'],r['F_press_N'],r['F_tool_normal_N']])
    summaries=[]
    for p in meta['poses']:
        samples=[r for r in valid if r['pose_id']==p['pose_id']]
        force=np.array([r['force_linear_N'] for r in samples]);press=-force[:,1]
        tool_normal=np.array([r['F_tool_normal_N'] for r in samples])
        axis=cal.kinematics.link6(p['q_mean'])[:3,2]
        summaries.append({'pose_1based':p['pose_id']+1,'samples':len(samples),
                          'force_linear_mean_N':force.mean(axis=0).tolist(),
                          'F_press_mean_N':float(press.mean()),'F_press_std_N':float(press.std()),
                          'F_press_min_N':float(press.min()),'F_press_max_N':float(press.max()),
                          'F_press_abs_p95_N':float(np.percentile(abs(press),95)),
                          'F_tool_normal_mean_N':float(tool_normal.mean()),
                          'F_tool_normal_std_N':float(tool_normal.std()),
                          'force_residual_norm_mean_N':float(np.linalg.norm(force,axis=1).mean()),
                          'tool_axis_linear':axis.tolist(),
                          'tool_axis_angle_to_plus_Y_deg':float(np.degrees(np.arccos(np.clip(axis[1],-1,1)))),
                          'preparation_quality_flags':p['rejection_reasons']})
    report={'source_raw':meta['raw_path'],'raw_sha256':meta['raw_sha256'],
            'selected_compensation':read_json(HOME/'config/compensation.json'),
            'recorded_purpose':meta['purpose'],'poses':summaries,'unusable_paired_rows':dict(invalid),
            'samples_csv':str(table),'reaction_sign_verified':False,'glass_normal_verified':False,
            'conclusion':'Descriptive force statistics only. F_press=-Fy applies to the fixed glass +Y normal; F_tool_normal projects each sample onto its current tool Z. Compare sign only at matched contact orientations.',
            'limitations':['Host timestamps/SDK freshness unverified','Protocol pairing observational; quality flags retained','No manual contact/force direction annotation supplied in capture']}
    write_json(HOME/f'data/reports/{a.label}_summary.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(summaries),1,figsize=(10,8),squeeze=False)
    for i,p in enumerate(meta['poses']):
        rr=[r for r in valid if r['pose_id']==p['pose_id']];t=np.array([r['timestamp_ns'] for r in rr]);t=(t-t[0])/1e9
        axes[i,0].plot(t,[r['F_press_N'] for r in rr],linewidth=.6,label='fixed glass -Fy')
        axes[i,0].plot(t,[r['F_tool_normal_N'] for r in rr],linewidth=.6,label='tool Z normal')
        axes[i,0].axhline(0,color='black',linewidth=.7)
        axes[i,0].axhline(.3,color='orange',linestyle='--');axes[i,0].axhline(-.3,color='orange',linestyle='--')
        axes[i,0].set(ylabel=f'Pose {i+1}: F_press (N)',xlabel='Time within sampled pose (s)')
        axes[i,0].legend(loc='best',fontsize=8)
        axes[i,0].grid(alpha=.3)
    fig.suptitle('Compensated F_press = -Fy_linear; capture label: '+meta['purpose'])
    fig.tight_layout();fig.savefig(HOME/f'data/reports/{a.label}_force.png',dpi=150);plt.close(fig)
    for p in summaries:print(p)
    print('Invalid paired rows:',dict(invalid))


if __name__=='__main__':main()
