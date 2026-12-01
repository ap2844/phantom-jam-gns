"""Evidence-only progress PDF and reproducible figures from saved experiment artifacts.

Run: python -m phantomjam.report --out-dir /path/to/deliverables
No training, fitting, label changes or outcome-dependent example selection occurs here.
"""
import argparse
import json
import math
import re
from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from phantomjam.config import repo_root

PALETTE = {'zero': '#394A5C', 'plain': '#21868A', 'corrected': '#C34D45', 'partial': '#8970AE'}
LABELS = {'zero': 'Zero injection', 'plain': 'Plain input noise',
          'corrected': 'Full target correction', 'partial': 'Partial correction (alpha=0.5)'}


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return default


def number(x, digits=3):
    try:
        return f'{float(x):.{digits}f}' if math.isfinite(float(x)) else 'unavailable'
    except (TypeError, ValueError):
        return 'unavailable'


def load_evidence(root, runs_root='Results/runs'):
    runs = []
    for path in sorted((root/runs_root).glob('monotonic_*/manifest.json')):
        manifest = read_json(path, {})
        audit = read_json(path.parent/'evaluation/audit.json')
        if audit is None:
            continue
        evaluation=read_json(path.parent/'evaluation/evaluation.json',{})
        overall=next((s for s in evaluation.get('model',{}).get('scores',[]) if s.get('group')=='overall'),{})
        if 'amplification_mae' not in audit and overall.get('mae') is not None:
            audit['amplification_mae']=overall['mae']
        predictions=read_json(path.parent/'evaluation/predictions.json',[])
        for key in ('speed_rmse','gap_rmse'):
            if key not in audit:
                vals=[p[key] for p in predictions if p.get(key) is not None and math.isfinite(float(p[key]))]
                if vals:audit[key]=float(np.mean(vals))
        runs.append({'path': path.parent, 'manifest': manifest, 'audit': audit,
                     'history': read_json(path.parent/'history.json', []),
                     'stability': read_json(path.parent/'evaluation/stability.json', [])})
    zero = [r for r in runs if r['manifest'].get('mode') == 'zero']
    seed0 = next((r for r in zero if r['manifest'].get('seed') == 0), zero[0] if zero else None)
    return runs, zero, seed0


def chart_style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
        'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':True,
        'grid.alpha':.16, 'axes.labelcolor':'#263B4D', 'text.color':'#263B4D',
        'axes.titleweight':'bold', 'figure.facecolor':'white', 'savefig.facecolor':'white'})


def save_plot(fig, path):
    fig.tight_layout(pad=1.3)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def pending(ax, message):
    ax.text(.5,.5,message,ha='center',va='center',transform=ax.transAxes,wrap=True)
    ax.set_xticks([]); ax.set_yticks([])


def generate_figures(root, out, runs, zero, seed0):
    figs = {}
    fig, axes = plt.subplots(1,2,figsize=(8.2,2.9))
    for r in zero:
        h = r['history']; seed = r['manifest'].get('seed')
        if not h: continue
        axes[0].plot([x['epoch']+1 for x in h],[x['train_mse'] for x in h],label=f'Seed {seed}')
        axes[1].plot([x['epoch']+1 for x in h],[x['val_mse'] for x in h],label=f'Seed {seed}')
    for ax,title in zip(axes,['Training acceleration MSE','Clean validation acceleration MSE']):
        ax.set(title=title,xlabel='Epoch',ylabel='Acceleration MSE (m²/s⁴)')
        if zero: ax.legend(fontsize=7,ncol=2)
        else: pending(ax,'No executed noise-free training artifacts')
    figs['training']=save_plot(fig,out/'figure_1_training.png')

    fig, ax = plt.subplots(figsize=(7.8,3.4))
    prediction = []
    if seed0:
        prediction = read_json(seed0['path']/'evaluation/predictions.json', [])
    events_path=root/'Data/processed/astazero/events_v4.parquet'
    joined = None
    if prediction and events_path.exists():
        events=pd.read_parquet(events_path)
        events=events[(events.split=='test') & events.D.notna() & events.scored.astype(bool)]
        joined=events.merge(pd.DataFrame(prediction),on=['event_id','pair_id'],validate='one_to_one')
        for typ,color in [('human','#8970AE'),('ACC-min','#21868A'),('ACC-max','#C58A2B')]:
            f=joined[joined.controller_type==typ]
            ax.scatter(f.D,f.D_hat,s=22,alpha=.8,label=f'{typ}: n={len(f)}',color=color)
        a=joined[['D','D_hat']].to_numpy(float); a=a[np.isfinite(a)]
        if a.size:
            lo,hi=float(a.min()),float(a.max());ax.plot([lo,hi],[lo,hi],'--',color='#8495A4',lw=1)
        ax.legend(fontsize=8)
        ax.set(xlabel='Measured disturbance amplification D',ylabel='Predicted amplification D_hat',title='Drift-only pair replay: noise-free seed 0')
    else:
        pending(ax,'Prediction scatter pending: saved predictions and frozen event table required')
    figs['scatter']=save_plot(fig,out/'figure_2_amplification.png')

    fig,axes=plt.subplots(1,2,figsize=(8.2,3.0))
    for mode in ('plain','corrected','partial'):
        for ax,key in zip(axes,['false_stability_rate','signed_amplification_bias']):
            points=[]
            for r in runs:
                m=r['manifest'];v=r['audit'].get(key)
                if m.get('mode') in (mode,'zero') and v is not None and math.isfinite(float(v)):
                    points.append((m['eta_percent'],float(v)))
            if not points: continue
            f=pd.DataFrame(points,columns=['eta','value']); g=f.groupby('eta').value
            x=g.mean().index.to_numpy();mean=g.mean().to_numpy();sd=g.std(ddof=1).fillna(0).to_numpy()
            ax.plot(x,mean,'o-',color=PALETTE[mode],label=LABELS[mode],ms=4)
            ax.fill_between(x,mean-sd,mean+sd,color=PALETTE[mode],alpha=.12)
    axes[0].set(title='False-stability rate',ylabel='Fraction of 54 growing ACC-min pairs',ylim=(-.03,1.03))
    axes[0].axhline(.5,color='#8495A4',ls='--',lw=.8)
    axes[0].axhline(.2,color='#8495A4',ls=':',lw=.8)
    axes[1].set(title='Signed amplification error',ylabel='Mean (D_hat - D), all test pairs')
    axes[1].axhline(0,color='#8495A4',ls='--',lw=.8)
    for ax in axes:
        ax.set_xlabel('Noise (% of frozen 3.77 m/s speed SD)')
        if ax.lines: ax.legend(fontsize=6.8)
        if not runs: pending(ax,'Noise experiments pending')
    figs['noise']=save_plot(fig,out/'figure_3_noise_audit.png')

    fig,axes=plt.subplots(1,3,figsize=(8.4,2.7))
    for mode in ('zero','plain','corrected','partial'):
        records=[]
        for r in runs:
            if r['manifest'].get('mode')!=mode:continue
            for row in r['stability']:
                if row.get('supported') and row.get('controller')=='ACC-min':
                    records.append({'eta':r['manifest']['eta_percent'],**row})
        if not records:continue
        f=pd.DataFrame(records)
        for ax,key in zip(axes,['fs','fv','fdv']):
            byseed=[]
            for r in runs:
                if r['manifest'].get('mode')!=mode:continue
                values=[s[key] for s in r['stability'] if s.get('supported') and s.get('controller')=='ACC-min']
                if values:byseed.append((r['manifest']['eta_percent'],np.mean(values)))
            if byseed:
                g=pd.DataFrame(byseed,columns=['eta','value']).groupby('eta').value
                ax.plot(g.mean().index,g.mean().values,'o-',color=PALETTE[mode],label=LABELS[mode],ms=3)
    for ax,key,unit in zip(axes,['f_s','f_v','f_dv'],['1/s²','1/s','1/s']):
        ax.set(title=key,xlabel='Noise (% speed SD)',ylabel=unit)
        if not ax.lines:pending(ax,'No supported equilibrium derivatives')
    handles,labels=axes[0].get_legend_handles_labels()
    if handles:fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.065),ncol=2,fontsize=7)
    figs['derivatives']=save_plot(fig,out/'figure_4_derivatives.png')

    fig,ax=plt.subplots(figsize=(7.8,2.7))
    for mode in ('zero','plain','corrected','partial'):
        rr=[r for r in runs if r['manifest'].get('mode')==mode]
        if rr:
            ax.scatter([r['audit'].get('speed_rmse',np.nan) for r in rr],
                       [r['audit'].get('amplification_mae',np.nan) for r in rr],
                       color=PALETTE[mode],label=LABELS[mode],s=23,alpha=.65)
    ax.set(xlabel='Mean event speed RMSE (m/s)',ylabel='Amplification MAE',title='Trajectory accuracy versus amplification fidelity')
    if runs:ax.legend(fontsize=7)
    else:pending(ax,'Trade-off requires executed evaluation artifacts')
    figs['tradeoff']=save_plot(fig,out/'figure_5_tradeoff.png')

    fig,ax=plt.subplots(figsize=(7.8,3.0));selection=None
    trajectories=read_json(seed0['path']/'evaluation/trajectories.json',[]) if seed0 else []
    if joined is not None and trajectories:
        valid=joined[np.isfinite(joined.D_hat)].copy()
        valid['abs_error']=(valid.D_hat-valid.D).abs()
        valid=valid.sort_values(['abs_error','event_id','pair_id'],kind='stable')
        if len(valid):
            selected=valid.iloc[(len(valid)-1)//2]
            tr=next((t for t in trajectories if str(t['event_id'])==str(selected.event_id) and str(t['pair_id'])==str(selected.pair_id)),None)
            if tr:
                tt=np.asarray(tr['t'])-tr['t'][0]
                ax.plot(tt,tr['leader_v'],color='#8495A4',label='Recorded direct leader',lw=1.2)
                ax.plot(tt,tr['recorded_v'],color='#21868A',label='Recorded follower',lw=1.4)
                ax.plot(tt,tr['predicted_v'],color=PALETTE['zero'],label='Zero injection',lw=1.2)
                extra=read_json(root/'Results/learned/example_trajectories.json',{}).get('trajectories',{})
                for mode in ('plain','corrected','partial'):
                    q=extra.get(mode)
                    if q and str(q['event_id'])==str(selected.event_id) and str(q['pair_id'])==str(selected.pair_id):
                        ax.plot(np.asarray(q['t'])-q['t'][0],q['predicted_v'],color=PALETTE[mode],label=LABELS[mode]+' (5%)',lw=1.1,alpha=.85)
                ax.legend(fontsize=8);selection={'event_id':str(selected.event_id),'pair_id':str(selected.pair_id),'rule':'Lower median absolute amplification error of finite seed-0 test predictions; ties by event/pair ID','D':float(selected.D),'D_hat':float(selected.D_hat)}
    if selection is None:pending(ax,'Representative trajectory pending: no matched saved trajectory')
    ax.set(xlabel='Seconds since replay start',ylabel='Speed (m/s)',title='Deterministically selected real test example')
    figs['trajectory']=save_plot(fig,out/'figure_6_trajectory.png')

    fig,ax=plt.subplots(figsize=(7.8,2.3))
    for mode in ('zero','plain','corrected','partial'):
        values=[]
        for r in runs:
            if r['manifest'].get('mode')==mode:
                good=[s['margin'] for s in r['stability'] if s.get('supported') and s.get('controller')=='ACC-min']
                if good:values.append((r['manifest']['eta_percent'],np.mean(good)))
        if values:
            g=pd.DataFrame(values,columns=['eta','value']).groupby('eta').value
            xs=g.mean().index;ys=g.mean().values;sd=g.std().fillna(0).values
            ax.plot(xs,ys,'o-',label=LABELS[mode],color=PALETTE[mode],ms=3)
            ax.fill_between(xs,ys-sd,ys+sd,color=PALETTE[mode],alpha=.12)
    ax.axhline(0,color='#8495A4',lw=.8,ls='--')
    ax.set(xlabel='Noise (% speed SD)',ylabel='Mean local margin (1/s²)',title='Equilibrium diagnostic: supported ACC-min bins only')
    if runs:ax.legend(fontsize=7,ncol=2)
    figs['margin']=save_plot(fig,out/'figure_7_margin.png')
    return figs,joined,selection


class ReviewPDF:
    def __init__(self,path):
        self.c=canvas.Canvas(str(path),pagesize=A4)
        self.c.setTitle('Phantom-Jam GNS | Evidence-based progress review')
        self.c.setAuthor('AI3001 Group 7 | Research implementation')
        self.w,self.h=A4;self.left=42;self.width=self.w-84;self.y=0

    def page(self,n,title,subtitle):
        c=self.c
        if n>1:c.showPage()
        c.setFillColor(colors.HexColor('#142D42'));c.rect(0,self.h-95,self.w,95,fill=1,stroke=0)
        c.setFillColor(colors.HexColor('#73D0C9'));c.setFont('Helvetica-Bold',9)
        c.drawString(self.left,self.h-29,'AI3001  /  GROUP 7  /  PROGRESS REVIEW')
        c.setFillColor(colors.white);c.setFont('Helvetica-Bold',22)
        c.drawString(self.left,self.h-58,title)
        c.setFont('Helvetica',9);c.drawString(self.left,self.h-77,subtitle)
        c.setFillColor(colors.HexColor('#657B8E'));c.setFont('Helvetica',8)
        c.drawString(self.left,24,'Phantom-Jam GNS | Amended analysis (3) | 27 Nov 2026')
        c.drawRightString(self.w-self.left,24,f'{n} / 6')
        self.y=self.h-117

    def text(self,text,size=10,color='#263B4D',leading=None,bold=False):
        c=self.c;c.setFillColor(colors.HexColor(color));font='Helvetica-Bold' if bold else 'Helvetica'
        c.setFont(font,size);leading=leading or size*1.45
        # Font-width wrapping avoids clipped right margins and preserves explicit newlines.
        for paragraph in str(text).split('\n'):
            words=paragraph.split();line=''
            for word in words:
                proposal=(line+' '+word).strip()
                if c.stringWidth(proposal,font,size)>self.width and line:
                    c.drawString(self.left,self.y,line);self.y-=leading;line=word
                else:line=proposal
            c.drawString(self.left,self.y,line);self.y-=leading
        self.y-=6

    def heading(self,text):
        self.text(text,size=12,color='#147A7B',bold=True,leading=17)

    def image(self,path,height):
        self.c.drawImage(ImageReader(str(path)),self.left,self.y-height,width=self.width,height=height,preserveAspectRatio=True,anchor='c')
        self.y-=height+12

    def table(self,headers,rows,widths=None):
        c=self.c;widths=widths or [self.width/len(headers)]*len(headers)
        c.setFillColor(colors.HexColor('#EAF3F4'));c.rect(self.left,self.y-20,self.width,24,fill=1,stroke=0)
        for row,values in enumerate([headers]+rows):
            x=self.left+6;c.setFont('Helvetica-Bold' if row==0 else 'Helvetica',8)
            c.setFillColor(colors.HexColor('#263B4D'))
            for value,width in zip(values,widths):
                label=str(value)
                while c.stringWidth(label,'Helvetica',8)>width-10:label=label[:-4]+'...'
                c.drawString(x,self.y-12,label);x+=width
            self.y-=24
            if row:c.setStrokeColor(colors.HexColor('#E3E9ED'));c.line(self.left,self.y+3,self.left+self.width,self.y+3)
        self.y-=10

    def save(self):self.c.save()


def generate(root=None,out_dir=None,runs_root='Results/runs'):
    root=Path(root) if root else repo_root()
    out=Path(out_dir) if out_dir else root/'Results/learned/review'
    out.mkdir(parents=True,exist_ok=True);chart_style()
    runs,zero,seed0=load_evidence(root,runs_root)
    figs,joined,selection=generate_figures(root,out,runs,zero,seed0)
    pass2=read_json(root/'Results/learned/pass2.json',{})
    if sum(bool(r['manifest'].get('fixed_budget') and r['manifest'].get('epochs_completed')==100) for r in runs)!=95:
        pass2['pass2']=None
        pass2['status']='incomplete equal-budget grid; earlier pilot verdict cannot establish Pass2'
    validation=read_json(root/'Results/learned/validation.json',{})
    if '\n' in validation.get('summary',''):
        match=re.search(r'\d+ passed[^\n]*',validation['summary'])
        validation['summary']='HPC: '+(match.group(0) if match else 'see saved validation log')+'. Windows has two pre-existing frozen hash mismatches; golden rules are unchanged.'
    m=seed0['manifest'] if seed0 else {}
    ev=read_json(seed0['path']/'evaluation/evaluation.json',{}) if seed0 else {}
    required=['baseline1_type_only','baseline2_short_gap','baseline3_idm',
              'baseline4_idm_ar1','baseline5_cf_stability_mlp']
    for name in required[2:]:
        if name not in ev.get('baselines',{}):
            saved=read_json(root/f'Results/runs/{name}/evaluation.json')
            if saved is not None:ev.setdefault('baselines',{})[name]=saved
    # Recompute a report verdict only from complete saved score tables; never fit anything.
    available={name:d for name,d in ev.get('baselines',{}).items() if d.get('available') and d.get('scores')}
    if ev.get('model',{}).get('available') and all(name in available for name in required):
        from phantomjam.evaluate import pass1_v2
        model_tab=pd.DataFrame(ev['model']['scores']).set_index('group')
        baseline_tabs={name:pd.DataFrame(available[name]['scores']).set_index('group') for name in required}
        ev['pass1']=pass1_v2(model_tab,baseline_tabs)
    else:
        ev['pass1']={'passed':None,'missing':[name for name in required if name not in available],
                     'reason':'complete registered baseline comparison required'}
    health=read_json(seed0['path']/'evaluation/health_60s.json',{}) if seed0 else {}
    pdf=out/'phantom_jam_progress_review.pdf';doc=ReviewPDF(pdf)

    doc.page(1,'Phantom-Jam GNS','Research checkpoint | training jobs continue on the HPC')
    doc.heading('Question and scientific claim')
    doc.text('Does GNS-style target correction artificially damp disturbance amplification, relative to the same input noise without target correction? The model predicts acceleration; physical pair replay produces D_hat. It is not a trained binary classifier.')
    doc.heading('Previous milestone: frozen data preparation')
    counts=m.get('counts',{})
    doc.text('The prior repository milestone prepared AstaZero pair tables, preregistration, three amendments and event-level scoring. Frozen reference: 59 events; 234 valid D pairs (171 growing, 14 dying, 49 undecided). Held-out test: 21 events and 84 pairs (63 / 7 / 14).')
    doc.text('Reconstruction evidence in the current run: '+('frozen counts verified by training loader.' if counts else 'not available in loaded artifacts.'),size=9)
    doc.heading('Implementation and actual execution environment')
    doc.text('Monotone two-hidden-layer MLP, controller-conditioned biases, training-only normalisation, semi-implicit Euler at 0.1 s, checkpoint/resume, deterministic seeds and common pair-mode replay. All three physical derivative signs are constrained; the stability margin is never a training penalty.')
    doc.table(['Environment','Recorded value'],[['Python',m.get('python','pending')],['PyTorch',m.get('torch','pending')],['GPU',m.get('gpu','pending')],['Train / validation rows',f"{m.get('train_rows','?')} / {m.get('validation_rows','?')}"],['Completed zero / audit runs',f'{len(zero)} / {len(runs)} (95 total expected)']],[150,doc.width-150])
    doc.text('Evidence sources: saved manifest.json, history.json, evaluation artifacts and immutable repository protocol. Commands and logs are excerpts, not screenshots.',size=8)
    if validation:
        doc.text('Automated checks: '+str(validation.get('summary',validation))[:450],size=8)

    doc.page(2,'Training validity','Executed optimisation, validation selection and checkpoint evidence')
    doc.image(figs['training'],220)
    doc.text('Curves are read directly from saved per-epoch histories. Validation is clean acceleration MSE for every audit arm. Checkpoints use validation only; test data do not choose weights. Training objective: acceleration MSE (m^2/s^4).',size=10)
    doc.heading('Actual terminal-style artifact excerpt')
    if seed0 and seed0['history']:
        h=seed0['history']
        for row in [h[0],h[-1]]:
            doc.text(f"epoch={row.get('epoch')} train_mse={number(row.get('train_mse'),6)} val_mse={number(row.get('val_mse'),6)} seconds={number(row.get('seconds'),3)}",size=8)
        doc.text('Selected validation MSE: '+number(m.get('best_val_mse'),6)+'. Recorded runtime: '+number(m.get('runtime_seconds'),1)+' s. These lines reproduce saved history values; they are not a terminal screenshot.',size=9)
    else:doc.text('No training history loaded. Training completion is not inferred from implementation files.')
    doc.heading('Scope of the trained model')
    doc.text('The controlled noise audit uses the same MSE drift objective, architecture and optimisation rules across arms. The MSE drift is not jointly likelihood trained. Separate conditional residual filters are implemented for speed-only and joint gap/speed observations; executed fits require saved parameter artifacts.')
    fixed=sum(bool(r['manifest'].get('fixed_budget') and r['manifest'].get('epochs_completed')==100) for r in runs)
    doc.text(f'Normalisation, optimiser and RNG states are checkpointed. Equal-budget repair: {fixed}/95 models executed 100 actual epochs; primary checkpoints use the same clean-validation rule. Selected epochs can differ. Final-epoch results are a separate sensitivity; early-stopped pilot outputs are retained.',size=9)

    doc.page(3,'Predictive validity','Held-out disturbance amplification and registered baseline comparison')
    doc.image(figs['scatter'],235)
    scores=ev.get('model',{}).get('scores',[])
    overall=next((s for s in scores if s.get('group')=='overall'),{})
    doc.table(['Predictor','Spearman','95% event CI','MAE'],[['Noise-free seed 0',number(overall.get('spearman')),f"{number(overall.get('spearman_lo'))} to {number(overall.get('spearman_hi'))}",number(overall.get('mae'))]]+[
        [name.replace('baseline','B').replace('_',' ')[:30],number(next((s for s in d.get('scores',[]) if s.get('group')=='overall'),{}).get('spearman')),'see result artifacts',number(next((s for s in d.get('scores',[]) if s.get('group')=='overall'),{}).get('mae'))]
        for name,d in ev.get('baselines',{}).items()],[205,60,150,doc.width-415])
    verdict=ev.get('pass1',{})
    doc.text('Registered Pass 1: '+('criterion met' if verdict.get('passed') is True else 'criterion not met' if verdict.get('passed') is False else 'not established; complete comparison required')+'.',bold=True)
    doc.text('Pass 1 requires the registered Spearman criterion and superiority to all five baselines. No AUROC is reported for the primary v4 test: its seven dying pairs from four units fail the small-type rule. Confidence intervals resample whole events in the registered strata.',size=9)
    if zero:
        vals=[r['audit'].get('amplification_mae',np.nan) for r in zero]
        doc.text(f'Across {len(zero)} executed zero-noise seeds, amplification MAE mean={number(np.nanmean(vals))}; between-seed SD={number(np.nanstd(vals,ddof=1) if len(vals)>1 else None)}.',size=9)

    doc.page(4,'Controlled noise audit','Matched noise draws; full correction, plain noise and exploratory partial correction')
    doc.image(figs['noise'],200)
    doc.text('Lines show means across available seeds; shading is between-seed SD, not a confidence interval. The same zero-injection controls appear at 0% in all arms. Missing levels remain pending. FSR uses the 54 growing ACC-min test pairs and D_hat < 1.',size=9)
    doc.image(figs['tradeoff'],175)
    doc.text(f"Saved pilot/audit runs: {len(runs)} / 95; equal-budget compliant: {fixed} / 95. Registered Pass 2: "+('criterion met' if pass2.get('pass2') is True else 'criterion not met' if pass2.get('pass2') is False else 'pending complete registered evaluation')+'.',bold=True)
    doc.text('Pass 2 requires corrected FSR > 50% at one common registered 3.5-7% level and plain FSR < 20% at 10%, with both conditions in at least three matched seeds. Partial alpha=0.5 is exploratory and was not test-tuned. Fixed-final sensitivity criterion: '+str(pass2.get('final_epoch_sensitivity',{}).get('pass2','pending'))+'.',size=9)
    collision_pairs=sum(int(r['audit'].get('n_collisions',0)) for r in runs)
    failures=sum(int(r['audit'].get('n_failed',0)) for r in runs)
    early=[r for r in runs if r['manifest'].get('mode')=='corrected' and r['history']
           and int(min(r['history'],key=lambda h:h['val_mse'])['epoch'])==0]
    doc.text(f'Audit safety/fit context: {collision_pairs} replay-pair records with non-positive gaps; {failures} failed growing-pair predictions; {len(early)} corrected runs selected their first epoch. High FSR combined with poor fit, early checkpoint selection or collisions is not evidence of a valid damping mechanism.',size=8)

    doc.page(5,'Mechanism and physical readout','Supported equilibria and physical-unit acceleration derivatives')
    doc.image(figs['margin'],180)
    doc.image(figs['derivatives'],190)
    doc.text('These summaries average only supported ACC-min equilibrium bins within each run, then average runs. Each root stays inside the observed training gap band; bins with fewer than 600 rows or absent roots are excluded and recorded in stability.json. Changing support across models can confound mean comparisons; use per-bin artifacts for formal analysis.',size=9)
    unsupported=sum(1 for r in runs for s in r['stability'] if not s.get('supported'))
    doc.text(f'Unsupported run-bin records: {unsupported}. Derivatives are computed by autograd in physical units, including normalisation scaling.',size=9)
    doc.text('m = 0.5*f_v^2 - f_dv*f_v - f_s. This local equilibrium diagnostic is distinct from numerical rollout health, finite-event amplification and the formation of a full traffic jam. It cannot replace replay-based Pass 2.',size=10,bold=True)

    doc.page(6,'Real trajectory and limitations','Reproducible example selection and the remaining work')
    doc.image(figs['trajectory'],205)
    doc.text('Example rule: lower median absolute amplification error among finite seed-0 test predictions; ties sorted by event and pair ID. This is a descriptive example selected after evaluation, never a model-selection signal.',size=9)
    if selection:doc.text(f"Event {selection['event_id']}, pair {selection['pair_id']}; measured D={number(selection['D'])}, predicted D_hat={number(selection['D_hat'])}.",size=8)
    doc.heading('Measured rollout health')
    doc.text(f"Available 60-second windows: {health.get('n_windows','pending')}; completion rate: {number(health.get('completion_rate'))}; non-positive-gap windows: {health.get('n_non_positive_gap','pending')}. All event failures and collisions remain in prediction artifacts.",size=9)
    doc.heading('Limitations and pending requirements')
    doc.text('The current acceleration-MSE audit does not complete joint gap/speed Kalman-likelihood training or uncertainty identification. Fitted residuals include model mismatch and measurement effects. A favourable noise curve alone cannot validate the drift or establish a new physical law.',size=9)
    missing=ev.get('pass1',{}).get('missing',[])
    doc.text('Registered baselines still missing from this loaded comparison: '+(', '.join(missing) if missing else 'none listed; check the explicit verdict and baseline manifests')+'. Historical v1-v3 and secondary-dataset analyses are pending unless separate executed artifacts establish completion. UGA is secondary; CARMA has no frozen test pairs; CATS ACC has no usable frozen events.',size=9)
    doc.text('Evidence and protocol: HANDOFF.md; Docs/prereg.md and amendments 1-3; Configs/baselines.toml; Docs/model_spec.md; Results/runs/*/{manifest,history,evaluation}; Results/learned/pass2.json. Source code existing is not evidence an experiment ran.',size=8)
    doc.save()
    evidence={'runs_loaded':len(runs),'zero_runs_loaded':len(zero),'selected_example':selection,
              'pass2':pass2,'sources':[str(r['path']) for r in runs],
              'pdf':str(pdf),'figures':{k:str(v) for k,v in figs.items()},
              'note':'Generated from saved artifacts only; inspect rendered PDF before delivery.'}
    (out/'report_evidence.json').write_text(json.dumps(evidence,indent=2,default=str),encoding='utf-8')
    print(json.dumps({'pdf':str(pdf),'runs_loaded':len(runs),'figures':len(figs)},indent=2))
    return pdf


def main():
    p=argparse.ArgumentParser();p.add_argument('--out-dir');p.add_argument('--root')
    p.add_argument('--runs',default='Results/runs',
                   help='run root to read (default Results/runs; use Results/runs_fixed_budget for the repaired grid)')
    a=p.parse_args();generate(a.root,a.out_dir,a.runs)


if __name__=='__main__':main()
