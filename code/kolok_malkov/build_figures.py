"""Regenerate vector illustrations and LaTeX result macros.

Requires numpy and matplotlib; the core model uses only the standard library.
All numerical graphs originate from the synthetic observations and reports.
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter
import numpy as np

from incident_dss.model import CAUSES, NAMES, fuzzy, crisp

ROOT = Path(__file__).resolve().parent
REPORT = ROOT.parents[1] / "latex-report" / ROOT.name
INK = '#243449'
ACCENT = '#38648d'
LIGHT = '#eef3f8'
GREEN = '#426e60'
RED = '#a64c38'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.labelcolor': INK,
                     'text.color': INK, 'xtick.color': INK, 'ytick.color': INK})


def save(fig, path):
    fig.savefig(path, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def diagram_canvas(height):
    # Coordinates are physical inches; fixed margins make the PDF reproducible.
    fig = plt.figure(figsize=(8, height))
    ax = fig.add_axes([.0125, .0125, .975, .975])
    ax.set(xlim=(0, 7.8), ylim=(0, height * .975))
    ax.axis('off')
    return fig, ax


def connector(ax, points, *, dashed=False, two_way=False):
    """One continuous orthogonal path with arrowheads at the actual endpoints."""
    from matplotlib.path import Path as MplPath
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points)-1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle='<|-|>' if two_way else '-|>',
                                mutation_scale=13, linewidth=1.45,
                                linestyle='--' if dashed else '-',
                                color=ACCENT if dashed else INK,
                                capstyle='round', joinstyle='round', zorder=2))


def diagram_box(ax, x, y, w, h, title, sub='', *, final=False, main=False):
    # Use deliberate line breaks and verify every text rectangle against its box.
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.07',
                       linewidth=1.2, edgecolor=GREEN if final else ACCENT,
                       facecolor='#e9f1ed' if final else '#dae6f0' if main else LIGHT,
                       zorder=3)
    ax.add_patch(p)
    texts = [ax.text(x+w/2, y+h*(.68 if sub else .5), title,
                     ha='center', va='center', fontsize=11.5, weight='bold',
                     linespacing=1.05, zorder=4)]
    if sub:
        texts.append(ax.text(x+w/2, y+h*.25, sub, ha='center', va='center',
                             fontsize=10, linespacing=1.05, zorder=4))
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    rect = p.get_window_extent(renderer)
    for t in texts:
        b = t.get_window_extent(renderer)
        if not (rect.x0+3 <= b.x0 and b.x1 <= rect.x1-3 and
                rect.y0+3 <= b.y0 and b.y1 <= rect.y1-3):
            raise ValueError(f'Text outside diagram block: {t.get_text()}')
    if len(texts) == 2:
        a, b = [t.get_window_extent(renderer) for t in texts]
        if a.y0-b.y1 < 3:
            raise ValueError(f'Overlapping diagram labels: {title}')


def architecture(out):
    fig, ax = diagram_canvas(4.65)
    # Four external sources form a single labelled data bus.
    sources = [('Prometheus', 'метрики'), ('Loki / Redash', 'события'),
               ('CI/CD + Git', 'деплои, diff'), ('Каталог связей', 'БД, сеть, узлы')]
    centers = []
    for i, (title, sub) in enumerate(sources):
        x = .10 + 1.94*i
        diagram_box(ax, x, 3.78, 1.78, .65, title, sub)
        centers.append(x+.89)
    bus_y = 3.53
    for x in centers:
        ax.plot([x,x],[3.78,bus_y], color=INK, linewidth=1.35, zorder=1)
    ax.plot([centers[0],centers[-1]],[bus_y,bus_y], color=INK, linewidth=1.35,zorder=1)
    # Both directions: the agent sends read-only queries and receives observations.
    connector(ax, [(3.9,bus_y),(3.9,3.09)], two_way=True)
    ax.text(4.10, 3.31, 'Запросы на чтение и ответы', va='center', fontsize=10)
    diagram_box(ax,.10,2.13,1.90,.96,'Grafana Alerting','webhook, контекст')
    diagram_box(ax,2.46,2.13,2.88,.96,'Оркестратор\nрасследования','LLM-агент и лимиты',main=True)
    diagram_box(ax,5.80,2.13,1.90,.96,'Контекст\nинцидента','журнал фактов')
    connector(ax,[(2.0,2.61),(2.46,2.61)])
    connector(ax,[(5.34,2.61),(5.80,2.61)],two_way=True)
    diagram_box(ax,.10,.55,2.25,.95,'Аналитическое\nядро','признаки и факты')
    diagram_box(ax,2.775,.55,2.25,.95,'Нечёткий вывод','ранжирование гипотез')
    diagram_box(ax,5.45,.55,2.25,.95,'Отчёт\nразработчику','гипотезы и проверки',final=True)
    connector(ax,[(3.9,2.13),(3.9,1.81),(1.225,1.81),(1.225,1.50)])
    connector(ax,[(2.35,1.025),(2.775,1.025)])
    connector(ax,[(5.025,1.025),(5.45,1.025)])
    ax.text(3.9,.20,'Решение принимает разработчик. Изменение инфраструктуры запрещено.',
            ha='center',va='center',fontsize=10)
    save(fig,out/'architecture.pdf')


def pipeline(out):
    fig, ax = diagram_canvas(4.0)
    items = [('1. Алерт','контекст'),('2. Сбор\nданных','запросы'),
             ('3. Анализ','признаки'),('4. Гипотезы','кандидаты')]
    xs=[.10,2.08,4.06,6.04]; w=1.66
    for i,(title,sub) in enumerate(items):
        diagram_box(ax,xs[i],2.92,w,.84,title,sub)
        if i:
            connector(ax,[(xs[i-1]+w,3.34),(xs[i],3.34)])
    diagram_box(ax,5.55,.65,2.15,.84,'5. Проверка','факты и возражения')
    diagram_box(ax,2.82,.65,2.22,.84,'6. Уверенность','нечёткая оценка')
    diagram_box(ax,.10,.65,2.21,.84,'7. Отчёт','рекомендация',final=True)
    connector(ax,[(6.87,2.92),(6.87,1.49)])
    connector(ax,[(5.55,1.07),(5.04,1.07)])
    connector(ax,[(2.82,1.07),(2.31,1.07)])
    # Feedback path uses a separate port on validation, with generous clearance.
    connector(ax,[(6.05,1.49),(6.05,2.04),(2.91,2.04),(2.91,2.92)],dashed=True)
    ax.text(4.48,2.31,'Недостаточно данных:\nдополнительные запросы',ha='center',
            va='center',fontsize=10,color=ACCENT,linespacing=1.15)
    ax.text(3.90,.23,'Остановка: достаточно фактов, исчерпаны источники или лимит.',
            ha='center',va='center',fontsize=10)
    save(fig,out/'pipeline.pdf')


def decimal_tick(x, _position):
    return f'{x:g}'.replace('.', ',')


def fuzzy_plots(out):
    x=np.linspace(0,1,401)
    fig,ax=plt.subplots(figsize=(6.8,2.9))
    ax.plot(x,np.maximum(0,1-2*x),label='LOW',color=ACCENT,lw=2)
    ax.plot(x,1-np.abs(2*x-1),label='MEDIUM',color='#b18b36',lw=2)
    ax.plot(x,np.maximum(0,2*x-1),label='HIGH',color=GREEN,lw=2)
    ax.set(xlim=(0,1),ylim=(-.02,1.05),xlabel='Нормированный вход x',ylabel='Степень принадлежности μ(x)')
    ax.set_xticks(np.arange(0,1.01,.25));ax.xaxis.set_major_formatter(FuncFormatter(decimal_tick));ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick));ax.grid(alpha=.22);ax.legend(loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.15));fig.tight_layout()
    save(fig,out/'membership.pdf')
    fig,ax=plt.subplots(figsize=(6.8,2.95))
    y=[fuzzy(float(s),.2,1)[0] for s in x];z=[crisp(float(s),.2,1) for s in x]
    ax.plot(x,y,label='Нечёткий вывод',color=ACCENT,lw=2.2)
    ax.step(x,z,label='Пороговый вывод',where='post',color=RED,lw=1.6,linestyle='--')
    ax.axvline(.65,color='0.5',linestyle=':',lw=1)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Поддержка гипотезы s (c = 0,2; q = 1)',ylabel='Индекс r')
    ax.xaxis.set_major_formatter(FuncFormatter(decimal_tick));ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick));ax.grid(alpha=.22);ax.legend(frameon=False,loc='upper left');fig.tight_layout()
    save(fig,out/'sensitivity.pdf')


def dtw(a,b):
    # Absolute local distance, standard dynamic programming with 3 steps.
    d=np.full((len(a)+1,len(b)+1),np.inf);d[0,0]=0
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            d[i,j]=abs(a[i-1]-b[j-1])+min(d[i-1,j],d[i,j-1],d[i-1,j-1])
    return float(d[-1,-1])


def exploratory(obs,out):
    o=obs['S07']; keys=('error_pct','p95_ms','rps','cpu_pct')
    times=np.array([r['minute'] for r in o['metrics']]); X=np.array([[r[k] for k in keys] for r in o['metrics']])
    baseline=times<=-11; current=times>=-9
    mu=X[baseline].mean(axis=0);sd=X[baseline].std(axis=0,ddof=1)
    Xz=(X-mu)/sd;_,sv,Vt=np.linalg.svd(Xz[baseline],full_matrices=False)
    W=Vt[:2].T; residual=np.sum((Xz-Xz@W@W.T)**2,axis=1)
    variance=float(np.sum(sv[:2]**2)/np.sum(sv**2))
    threshold=float(np.quantile(residual[baseline],.95));med_base=float(np.median(residual[baseline]));med_current=float(np.median(residual[current]))
    # One-level Haar details. Last unpaired sample is omitted, explicitly.
    p95=X[:,1]; detail=(p95[:-1:2]-p95[1::2])/np.sqrt(2); centers=(times[:-1:2]+times[1::2])/2
    idx=int(np.argmax(np.abs(detail)))
    def p95_scaled(cid):
        z=np.array([r['p95_ms'] for r in obs[cid]['metrics']]);return (z-np.median(z[:20]))/900
    values={'variance2':variance,'baseline_q95':threshold,'median_baseline_residual':med_base,'median_current_residual':med_current,
            'haar_max_abs':float(abs(detail[idx])),'haar_center':float(centers[idx]),
            'dtw_S02_S06':dtw(p95_scaled('S02'),p95_scaled('S06')),'dtw_S02_S07':dtw(p95_scaled('S02'),p95_scaled('S07'))}
    fig,axes=plt.subplots(2,1,figsize=(7.1,4.8),sharex=True,gridspec_kw={'height_ratios':[1.1,1]})
    for ax in axes:
        ax.axvspan(-30,-11,color='#dfe8ef',alpha=.6);ax.axvspan(-9,0,color='#f5e8df',alpha=.65);ax.grid(alpha=.2)
    axes[0].plot(times,p95,color=ACCENT,marker='o',ms=2.5,lw=1.4);axes[0].set_ylabel('p95, мс')
    axes[0].text(-20.5,.80,'Базовое окно',ha='center',va='center',fontsize=9,transform=axes[0].get_xaxis_transform())
    axes[0].text(-4.5,.35,'Окно инцидента',ha='center',va='center',fontsize=9,transform=axes[0].get_xaxis_transform())
    axes[1].stem(centers,detail,linefmt=ACCENT,markerfmt='o',basefmt='k-');axes[1].set_ylabel('Haar, мс');axes[1].set_xlabel('Минуты относительно алерта')
    fig.tight_layout();save(fig,out/'haar_s07.pdf')
    fig,ax=plt.subplots(figsize=(6.8,3.0))
    ax.semilogy(times,np.maximum(residual,1e-8),marker='o',ms=3,color=ACCENT)
    ax.axhline(threshold,color=RED,ls='--',label='95-й процентиль базового окна')
    ax.axvspan(-9,0,color='#f5e8df',alpha=.65);ax.set(xlabel='Минуты относительно алерта',ylabel='Квадрат ошибки восстановления');ax.grid(alpha=.22);ax.legend(frameon=False,fontsize=8.5);fig.tight_layout()
    save(fig,out/'pca_s07.pdf')
    return values


def result_plot(reports,out):
    rows=reports['fuzzy']; scores=np.array([[next(h['score'] for h in r['hypotheses'] if h['cause']==c) for c in CAUSES] for r in rows])
    fig,ax=plt.subplots(figsize=(6.8,4.7))
    im=ax.imshow(scores,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(len(CAUSES)),['Релиз','PostgreSQL','Redis','Инфра.','Нагрузка'])
    ax.set_yticks(range(len(rows)),[r['id']+(' *' if r['abstained'] else '') for r in rows]);ax.tick_params(length=0)
    for i in range(len(rows)):
        for j in range(len(CAUSES)):
            ax.text(j,i,f'{scores[i,j]:.2f}'.replace('.',','),ha='center',va='center',color='white' if scores[i,j]>.57 else INK,fontsize=9.4)
    cb=fig.colorbar(im,ax=ax,shrink=.8,pad=.03);cb.set_label('Индекс (не вероятность)');cb.ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
    ax.set_xlabel('Кандидат в причину');ax.set_ylabel('Сценарий (* отказ от решения)');fig.tight_layout();save(fig,out/'ranking.pdf')


def num(x,n=3):
    return f'{x:.{n}f}'.replace('.',',')


def macro(name,value):
    return '\\newcommand{\\'+name+'}{'+str(value)+'}\n'


def generate_macros(obs,truth,reports,summary,analytics,path):
    short={'release':'Релиз','postgres':'БД','redis':'Redis','infra':'Инфра.','load':'Нагрузка',None:'--'}
    out=['% Сгенерировано build_figures.py; не редактировать вручную.\n']
    out.append(macro('ScenarioCount',len(truth)));out.append(macro('KnownCount',summary['fuzzy']['known']))
    comp=[]
    for m,desc in [('metrics','A: метрики'),('crisp','B: пороги'),('fuzzy','C: нечёткий вывод')]:
        s=summary[m];comp.append(f"{desc} & {s['correct']}/{s['known']} & {s['hit3']}/{s['known']} & {s['accepted']}/{s['known']} & {s['unknown_abstained']}/{s['unknown']} & {s['queries']} \\\\")
    out.append(macro('ComparisonRows','\n'.join(comp)))
    scen=[]
    for t in truth:
        cid=t['id']; ds=[next(r for r in reports[m] if r['id']==cid)['decision'] for m in ['metrics','crisp','fuzzy']]
        f=next(r for r in reports['fuzzy'] if r['id']==cid)
        scen.append(f"{cid} & {short[t['cause']]} & {short[ds[0]]} & {short[ds[1]]} & {short[ds[2]]} & {num(f['hypotheses'][0]['score'])} \\\\")
    out.append(macro('ScenarioRows','\n'.join(scen)))
    for cid in ['S06','S07','S08','S09']:
        r=next(r for r in reports['fuzzy'] if r['id']==cid); rows=[]
        for h in r['hypotheses']:
            rows.append(f"{short[h['cause']]} & {num(h['support'])} & {num(h['contradiction'])} & {num(h['completeness'])} & {num(h['score'])} & {h['level']} \\\\")
        out.append(macro('Rows'+{'S06':'Six','S07':'Seven','S08':'Eight','S09':'Nine'}[cid],'\n'.join(rows)))
    r=next(r for r in reports['fuzzy'] if r['id']=='S07')
    ev=r['evidence'];m=ev['metrics']['facts'];d=ev['dependencies']['facts'];l=ev['logs']['facts']['db_timeout'];h=r['hypotheses'][0]
    for n,val in [('PBefore',m['p95_ms']['before']),('PAfter',m['p95_ms']['during']),('RBefore',m['rps']['before']),('RAfter',m['rps']['during']),('DbBefore',d['pg_wait_ms']['before']),('DbAfter',d['pg_wait_ms']['during']),('ConnBefore',d['pg_conn_pct']['before']),('ConnAfter',d['pg_conn_pct']['during']),('LogBefore',l['before']),('LogAfter',l['during'])]:out.append(macro(n,num(val,1)))
    for n,key,digits in [('PcaVariance','variance2',3),('PcaThreshold','baseline_q95',3),('PcaBase','median_baseline_residual',3),('PcaIncident','median_current_residual',1),('HaarPeak','haar_max_abs',1),('HaarCenter','haar_center',1),('DtwSame','dtw_S02_S06',3),('DtwDifferent','dtw_S02_S07',3)]:out.append(macro(n,num(analytics[key],digits)))
    path.write_text(''.join(out),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--report-dir',type=Path,default=REPORT);args=p.parse_args();root=args.root;report_dir=args.report_dir
    out=report_dir/'figures';out.mkdir(parents=True,exist_ok=True)
    obs={x['id']:x for x in json.loads((root/'data/observations.json').read_text(encoding='utf-8'))}
    truth=json.loads((root/'data/truth.json').read_text(encoding='utf-8'))
    reports=json.loads((root/'results/reports.json').read_text(encoding='utf-8'));summary=json.loads((root/'results/summary.json').read_text(encoding='utf-8'))
    architecture(out);pipeline(out);fuzzy_plots(out);analytics=exploratory(obs,out);result_plot(reports,out)
    (root/'results/analytics.json').write_text(json.dumps(analytics,indent=2)+'\n',encoding='utf-8')
    generate_macros(obs,truth,reports,summary,analytics,report_dir/'generated.tex')
    print('Generated figures and LaTeX tables from synthetic calculations.');print(analytics)


if __name__=='__main__':
    main()
