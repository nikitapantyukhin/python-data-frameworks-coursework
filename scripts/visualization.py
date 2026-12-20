"""Общий стиль и графики исследовательских ноутбуков."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scripts.common import ROOT, read
from scripts.compare import collect, DATASETS

FIG=Path('results/figures/combined')
COLORS=dict(zip('ABCDEF',['#2878b5','#d87924','#299b62','#ad5392','#7665be','#c14641']))

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','figure.figsize':(9,4),'figure.dpi':110,
                         'font.size':11,'axes.titlesize':13,'axes.labelsize':12,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,'axes.prop_cycle':plt.cycler(color=list(COLORS.values())),'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False})
    pd.set_option('display.max_colwidth',140)


def gallery(rows, columns=4, predictions=None, second_boxes=None, third_boxes=None):
    from scripts.hagrid.prepare import open_image
    count=len(rows)
    fig,axes=plt.subplots(int(np.ceil(count/columns)),columns,
                          figsize=(3.3*columns,3.8*np.ceil(count/columns)),squeeze=False,layout='constrained')
    for ax in axes.flat:ax.axis('off')
    for ax,row in zip(axes.flat,rows):
        if row.get('preview_jpeg_base64'):
            import base64
            from io import BytesIO
            from PIL import Image
            image=Image.open(BytesIO(base64.b64decode(row['preview_jpeg_base64']))).convert('RGB')
        else:
            image=open_image(row)
        ax.imshow(image)
        def draw(boxes,labels,color):
            for box,label in zip(boxes,labels):
                x,y,w,h=np.asarray(box)*[image.width,image.height,image.width,image.height]
                ax.add_patch(Rectangle((x,y),w,h,fill=False,color=color,lw=2))
                ax.text(x,y,str(label),color=color,fontsize=8,bbox={'facecolor':'black','alpha':.55,'pad':1})
        draw(row['bboxes'],row['labels'],'lime')
        if second_boxes is not None:
            other=second_boxes[row['source_id']]
            draw([other['bbox']],[other['label']],'orange')
        if third_boxes is not None:
            other=third_boxes[row['source_id']]
            draw(other['bboxes'],other['labels'],'deepskyblue')
        if predictions is not None:
            pred=predictions[row['source_id']]
            boxes=[];labels=[]
            for box,cls,confidence in zip(pred['xyxyn'],pred['class_id'],pred['confidence']):
                if confidence>=.25:
                    x1,y1,x2,y2=box;boxes.append([x1,y1,x2-x1,y2-y1]);labels.append(f'{cls}: {confidence:.2f}')
            draw(boxes,labels,'red')
        ax.set_title(row.get('display_title', ' / '.join(row['labels'])),fontsize=11)
    return fig


def learning_curves(dataset):
    from scripts.common import result_table
    frame=result_table(dataset,'epoch_metrics')
    if dataset=='fastfood':
        cv=frame[frame.split.eq('cv')];final=frame[frame.split.eq('validation')]
        quality='eval_f1_macro';train_loss='train_log_loss';eval_loss='eval_log_loss';label='F1-macro, %'
    else:
        cv=frame[frame.fold.notna()];final=frame[frame.fold.isna()]
        quality='map50_95_full';train_loss='train/cls_loss';eval_loss='val/cls_loss';label='mAP50–95, %'
    fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout='constrained')
    for variant in frame.variant.unique():
        selected=cv[cv.variant.eq(variant)].groupby('epoch')[quality].agg(['mean','std'])
        axes[0].plot(selected.index,100*selected['mean'],color=COLORS[variant],label=variant)
        axes[0].fill_between(selected.index,100*(selected['mean']-selected['std']),100*(selected['mean']+selected['std']),color=COLORS[variant],alpha=.10)
        selected=final[final.variant.eq(variant)]
        axes[1].plot(selected.epoch,100*selected[quality],color=COLORS[variant])
        axes[2].plot(selected.epoch,selected[eval_loss],color=COLORS[variant],label=variant)
        axes[2].plot(selected.epoch,selected[train_loss],color=COLORS[variant],ls='--',alpha=.7)
    for ax in axes:ax.set_xlabel('Эпоха')
    axes[0].set(title='CV: среднее ± SD',ylabel=label)
    axes[1].set(title='Итоговые модели: Validation',ylabel=label)
    axes[2].set(title='Итоговые модели: Train / Validation loss',
                ylabel='Log loss' if dataset=='fastfood' else 'Потеря классификации')
    from matplotlib.lines import Line2D
    axes[2].legend(handles=[Line2D([],[],color='black',ls='--',label='Train'),
                           Line2D([],[],color='black',label='Validation')],fontsize=8)
    axes[0].legend(ncol=5,fontsize=8)
    return fig


def hagrid_epoch_summary(frame):
    """Observed epochs only: five folds, arithmetic mean and sample SD; no filling."""
    from scripts.common import require
    keys=['map50_95_full']+[f'{phase}/{part}_loss' for phase in ('train','val') for part in ('box','cls','l1')]
    require(not frame.duplicated(['run','epoch']).any(), 'Duplicate run/epoch')
    require(not frame.duplicated(['variant','fold','epoch']).any(), 'Duplicate variant/fold/epoch')
    require(np.isfinite(frame[keys].to_numpy(dtype=float)).all(), 'Missing/nonfinite epoch metrics')
    for _, rows in frame.groupby('run'):
        require(rows.variant.nunique()==1 and rows.fold.nunique(dropna=False)==1, 'Mixed run identity')
        epochs=sorted(rows.epoch.tolist())
        require(epochs==list(range(1,len(epochs)+1)), 'Missing/constructed epochs')
    cv=frame[frame.fold.notna()]
    for _, rows in cv.groupby('variant'):
        require(set(rows.fold)==set(range(1,6)), 'Expected five CV folds')
        require(rows.groupby('epoch').fold.nunique().eq(5).all(), 'Incomplete epoch across CV folds')
    return cv.groupby(['variant','epoch'])[keys].agg(['mean','std','count'])


def hagrid_learning_curves(analysis=None, *, frame=None):
    """New-series figures, returned in memory. Individual folds + mean ± sample SD.

    Fixed Validation has one final run per variant, so no artificial SD is drawn.
    On log cls axes, negative mean-minus-SD bounds are naturally outside the axis;
    individual fold curves are also displayed to retain the observed variation.
    """
    from scripts.common import require
    cv_control=False
    if frame is None:
        analysis=Path(analysis)
        identity=read(analysis/'analysis.json')
        cv_control=identity.get('cv_protocol')=='conventional_only_control'
        require(identity.get('data_version') in ('hagrid_v2','hagrid_v2_mixed','hagrid_v2_mixed_pseudo'), 'Use the new HaGRID analysis, not historical metrics')
        frame=pd.read_csv(analysis/'epoch_metrics.csv')
    summary=hagrid_epoch_summary(frame)
    variants=list(frame.variant.unique())
    loss,axes=plt.subplots(3,len(variants),figsize=(3*len(variants),8),squeeze=False,layout='constrained')
    for col,variant in enumerate(variants):
        rows=frame[frame.variant.eq(variant)&frame.fold.notna()]
        values=summary.loc[variant]
        for row,part in enumerate(('box','cls','l1')):
            ax=axes[row,col]
            for phase,color,label in [('train','#184e77','Train'),('val','#b25323','CV validation')]:
                key=f'{phase}/{part}_loss';mean,sd=values[key]['mean'],values[key]['std']
                for _,fold in rows.groupby('fold'):
                    fold=fold.sort_values('epoch');ax.plot(fold.epoch,fold[key],color=color,alpha=.12,lw=.6)
                ax.plot(mean.index,mean.values,color=color,label=label)
                ax.fill_between(mean.index,(mean-sd).values,(mean+sd).values,color=color,alpha=.12)
            if part=='cls':ax.set_yscale('log')
            ax.set(title=f'{variant}: {part} loss',xlabel='Эпоха')
    axes[0,0].legend(fontsize=8)
    loss.suptitle(('HaGRID · CV-контроль классических аугментаций' if cv_control else 'HaGRID v2 · CV') + ': пять фолдов, среднее ± SD; без сглаживания')
    quality,qaxes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for variant in variants:
        values=summary.loc[variant]['map50_95_full'];mean,sd=values['mean'],values['std']
        rows=frame[frame.variant.eq(variant)]
        for _,fold in rows[rows.fold.notna()].groupby('fold'):
            fold=fold.sort_values('epoch');qaxes[0].plot(fold.epoch,100*fold.map50_95_full,color=COLORS[variant],alpha=.12,lw=.6)
        qaxes[0].plot(mean.index,100*mean.values,color=COLORS[variant],label=variant)
        qaxes[0].fill_between(mean.index,100*(mean-sd).values,100*(mean+sd).values,color=COLORS[variant],alpha=.10)
        final=rows[rows.fold.isna()].sort_values('epoch')
        require(final.run.nunique()==1,'Expected one final Validation run')
        qaxes[1].plot(final.epoch,100*final.map50_95_full,color=COLORS[variant],label=variant)
    for ax,title in zip(qaxes,[('CV классических аугментаций: mean ± SD' if cv_control else 'CV: среднее ± SD, отдельные фолды'),'Фиксированная Validation: один финальный запуск']):
        ax.set(title=title,xlabel='Эпоха',ylabel='mAP50–95, %');ax.legend(ncol=5,fontsize=8)
    return {'loss':loss,'quality':quality}


def confusion_matrices(dataset):
    from scripts.common import result_table
    if dataset=='fastfood':
        frame=result_table(dataset,'test_models').set_index('variant')
        matrices={v:np.array([[frame.loc[v,'tn'],frame.loc[v,'fp']],[frame.loc[v,'fn'],frame.loc[v,'tp']]]) for v in frame.index}
        labels=['0','1']
    else:
        matrices=read(ROOT/'results/hagrid/training/confusion_matrices.json');labels=['like','dislike','palm','fist','фон']
    fig,axes=plt.subplots(1,len(matrices),figsize=(3*len(matrices),3.3),layout='constrained')
    for ax,v in zip(axes,matrices):
        values=np.asarray(matrices[v]);ax.imshow(values,cmap='Blues');ax.set_title(v,color=COLORS[v])
        ax.set_xticks(range(len(labels)),labels,rotation=70,fontsize=7);ax.set_yticks(range(len(labels)),labels,fontsize=7)
        for i,j in np.ndindex(values.shape):ax.text(j,i,str(int(values[i,j])),ha='center',va='center',fontsize=7,color='white' if values[i,j]>values.max()/2 else 'black')
        ax.set_xlabel('Предсказание')
    axes[0].set_ylabel('Истина')
    return fig

def plot_comparison(root=ROOT, tables=None, output=None, historical=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'font.size':11,'axes.titlesize':13,'axes.labelsize':12,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,'axes.prop_cycle':plt.cycler(color=list(COLORS.values())),'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':180,'svg.hashsalt':'combined-results'})
    folder=Path(output) if output is not None else root/FIG
    folder.mkdir(parents=True,exist_ok=True)
    tables=collect() if tables is None else tables
    get=lambda name:tables[name]
    datasets=[ds for ds in DATASETS if ds in set(tables['test_results'].dataset)]
    cv,test,ci,cost=get('cv_summary'),get('test_results'),get('confidence_intervals'),get('computational_costs')
    effects={'positive':('o','Положительный ДИ'),'negative':('v','Отрицательный ДИ'),'uncertain':('X','ДИ включает 0')}

    def panels(title):
        import textwrap
        fig,axes=plt.subplots(1,len(datasets),figsize=(6.2*len(datasets),4.8),layout='constrained')
        axes=np.atleast_1d(axes)
        fig.suptitle(textwrap.fill(title,55) if len(datasets)==1 else title,fontsize=14)
        for ax,ds in zip(axes,datasets):
            label,metric,mlabel=DATASETS[ds]
            ax.set_title(f'{label} · {mlabel}')
            ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        return fig,axes

    def footer(fig, handles, note, columns):
        import textwrap
        bottom=.22 if len(datasets)==1 else .17
        fig.get_layout_engine().set(rect=(0,bottom,1,1-bottom))
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.065),
                   ncol=min(columns,2) if len(datasets)==1 else columns,fontsize=9)
        fig.text(.5,.015,textwrap.fill(note,78) if len(datasets)==1 else note,ha='center',va='bottom',fontsize=8)

    def save(fig,name):
        fig.savefig(folder/f'{name}.png')
        plt.close(fig)

    fig,axes=panels('Изменение Test относительно Original')
    for ax,ds in zip(axes,datasets):
        names=list(test.loc[(test.dataset==ds)&(test.variant!='A'),'variant'])
        for i,v in enumerate(names):
            r=test[(test.dataset==ds)&(test.variant==v)].iloc[0]
            interval=ci[(ci.dataset==ds)&(ci.comparison==f'{v}-A')].iloc[0]
            marker=effects[interval.effect][0]
            ax.bar(i,r.gain_vs_A_pp,color=COLORS[v],alpha=.5,hatch='//' if interval.effect=='uncertain' else '')
            ax.scatter(i,r.gain_vs_A_pp,marker=marker,color=COLORS[v],s=80,zorder=3)
            ax.annotate(f'{r.gain_vs_A_pp:+.2f}',(i,r.gain_vs_A_pp),xytext=(0,8 if r.gain_vs_A_pp>=0 else -15),textcoords='offset points',ha='center')
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(len(names)),names);ax.set_ylabel('Δ основной метрики, п.п.')
    note='HaGRID: столбцы — архивный AP; тип эффекта — ДИ по восстановленному AP.' if historical else 'ДИ нового запуска; HaGRID использует сохранённые TP-маски валидатора.'
    footer(fig,[Line2D([],[],marker=m,color='black',ls='',label=l) for m,l in effects.values()],note,3)
    save(fig,'01_test_gain')
    fig,axes=panels('Варианты обогащения: CV и Test')
    for ax,ds in zip(axes,datasets):
        c=cv[cv.dataset==ds].set_index('variant');t=test[test.dataset==ds].set_index('variant')
        for i,v in enumerate(t.index):
            if np.isfinite(c.loc[v,'mean']):
                ax.errorbar(i-.12,c.loc[v,'mean']*100,yerr=c.loc[v,'sample_sd']*100,fmt='o',color=COLORS[v],capsize=4)
            ax.scatter(i+.12,t.loc[v,'score']*100,marker='D',facecolors='none',edgecolors=COLORS[v],s=65)
        ax.set_xticks(range(len(t)),t.index);ax.set_ylabel('Основная метрика, %')
    fig.legend(handles=[Line2D([],[],marker='o',color='black',ls='',label='CV mean ± выборочное SD'),Line2D([],[],marker='D',mfc='none',color='black',ls='',label='Test')],loc='outside lower center',ncol=2)
    save(fig,'02_cv_test')
    fig,axes=panels('Manual и Volume Control: одинаковое число добавленных объектов данных')
    for ax,ds in zip(axes,datasets):
        c=cv[cv.dataset==ds].set_index('variant');t=test[test.dataset==ds].set_index('variant')
        for i,v in enumerate('BE'):
            if np.isfinite(c.loc[v,'mean']):
                ax.errorbar(i-.1,c.loc[v,'mean']*100,yerr=c.loc[v,'sample_sd']*100,fmt='o',color=COLORS[v],capsize=4)
            ax.scatter(i+.1,t.loc[v,'score']*100,marker='D',color=COLORS[v],s=65)
        r=ci[(ci.dataset==ds)&(ci.comparison=='B-E')].iloc[0]
        ax.set_xticks([0,1],['B · Manual +200','E · Synthetic +200'] if historical else ['B · Manual','E · Synthetic']);ax.set_xlim(-.5,1.5)
        ax.set_ylabel('Основная метрика, %')
        ax.text(.5,.03,f'B−E Test: {r.archived_delta_pp:+.3f} п.п.\n95% ДИ: [{r.ci95_low_pp:+.3f}; {r.ci95_high_pp:+.3f}]\n'+(('ДИ по восстановленному AP' if historical else 'ДИ по TP-маскам') if ds=='hagrid' else 'ДИ по сохранённому F1'),transform=ax.transAxes,ha='center',fontsize=9)
    fig.legend(handles=[Line2D([],[],marker='o',color='black',ls='',label='CV ± SD'),Line2D([],[],marker='D',color='black',ls='',label='Test')],loc='outside lower center',ncol=2)
    save(fig,'03_equal_volume')
    fig,axes=panels('Парные сравнения: номинальные 95% bootstrap-интервалы')
    for ax,ds in zip(axes,datasets):
        s=ci[ci.dataset==ds]
        for i,r in enumerate(s.itertuples()):
            color=COLORS[r.comparison[0]];marker=effects[r.effect][0]
            ax.plot([r.ci95_low_pp,r.ci95_high_pp],[i,i],color=color,lw=2)
            ax.scatter(r.bootstrap_delta_pp,i,color=color,marker=marker,s=65,zorder=3)
            if ds=='hagrid':ax.scatter(r.archived_delta_pp,i,color='black',marker='|',s=90,zorder=4)
        ax.axvline(0,color='black',lw=.8);ax.set_yticks(range(len(s)),s.comparison);ax.invert_yaxis();ax.set_xlabel('Δ основной метрики, п.п.')
    fig.legend(handles=[Line2D([],[],marker=m,color='black',ls='',label=l) for m,l in effects.values()]+[Line2D([],[],marker='|',color='black',ls='',label='Архивный AP (HaGRID)' if historical else 'AP валидатора (HaGRID)')],loc='outside lower center',ncol=4 if len(datasets)>1 else 2,fontsize=9)
    save(fig,'04_confidence_intervals')
    fig,axes=panels('Устойчивость: сохранённая доля собственного clean-качества')
    robust=get('robustness')
    for ax,ds in zip(axes,datasets):
        s=robust[(robust.dataset==ds)&(robust.condition!='clean')];conditions=list(dict.fromkeys(s.condition))
        for v in s.variant.unique():
            vals=s[s.variant==v].set_index('condition').loc[conditions,'retained_percent']
            ax.plot(range(len(conditions)),vals,marker='o',ms=4,color=COLORS[v],label=v)
        ax.axhline(100,color='black',lw=.8,ls='--');ax.set_xticks(range(len(conditions)),conditions,rotation=25,ha='right',fontsize=8)
        ax.set_ylabel('100 × качество / clean, %')
    fig.legend(handles=[Line2D([],[],color=COLORS[v],marker='o',label=v) for v in tables['test_results'].variant.unique()],loc='outside lower center',ncol=6)
    save(fig,'05_robustness_retention')
    fig,axes=panels('Прирост Test и дополнительное время train итоговой модели')
    for ax,ds in zip(axes,datasets):
        c=cost[cost.dataset==ds].set_index('variant');t=test[test.dataset==ds].set_index('variant')
        divisor=1 if ds=='fastfood' else 60
        for v in t.index:
            x=c.loc[v,'extra_final_train_seconds']/divisor;y=t.loc[v,'gain_vs_A_pp']
            effect='uncertain' if v=='A' else ci[(ci.dataset==ds)&(ci.comparison==f'{v}-A')].iloc[0].effect
            ax.scatter(x,y,color=COLORS[v],marker='s' if v=='A' else effects[effect][0],s=85);ax.annotate(v,(x,y),xytext=(5,5),textcoords='offset points')
        ax.axhline(0,color='black',lw=.8);ax.set_xlabel('Дополнительное время SGD, с' if ds=='fastfood' else ('Дополнительное время GPU train, мин' if historical else 'Дополнительное время train, мин'));ax.set_ylabel('Test Δ к A, п.п.')
    footer(fig,[Line2D([],[],marker=m,color='black',ls='',label=l) for m,l in effects.values()]+
        [Line2D([],[],marker='s',color='black',ls='',label='База A')],
        'Один замер; подготовка данных исключена. Между панелями стоимость не ранжируется.',4)
    save(fig,'06_gain_cost')

def fastfood_research_figures(output=None):
    """All six epoch panels, per-model diagnostics and resource/noise figures."""
    from scripts.common import result_table
    folder=Path(output or ROOT/'results/figures/fastfood');folder.mkdir(parents=True,exist_ok=True)
    style();frame=result_table('fastfood','epoch_metrics');names=list(frame.variant.unique())
    paths=[]
    def save(fig,name):
        path=folder/(name+'.png');fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig);paths.append(path)
    metrics=[('log_loss','Log Loss',1),('accuracy','Accuracy, %',100),('f1_macro','F1-macro, %',100)]
    for scope,title in [('cv','CV: среднее пяти фолдов ± SD'),('validation','Итоговые модели')]:
        part=frame[frame.split.eq(scope)]
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
        for col,(metric,label,scale) in enumerate(metrics):
            for row,(prefix,split_label) in enumerate([('train_','Train'),('eval_','Evaluation fold' if scope=='cv' else 'Validation')]):
                ax=axes[row,col]
                for v in names:
                    selected=part[part.variant.eq(v)].groupby('epoch')[prefix+metric].agg(['mean','std'])
                    ax.plot(selected.index,scale*selected['mean'],color=COLORS[v],label=v)
                    if scope=='cv':ax.fill_between(selected.index,scale*(selected['mean']-selected['std']),scale*(selected['mean']+selected['std']),color=COLORS[v],alpha=.10)
                ax.set(title=split_label+' · '+label,xlabel='Эпоха',ylabel=label);ax.grid(alpha=.15)
        fig.suptitle(title);axes[0,0].legend(ncol=len(names));save(fig,scope+'_six_metrics')
        for metric,label,scale in [m for m in metrics if m[0] != 'accuracy']:
            fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
            for ax,v in zip(axes.flat,names):
                for prefix,ls,split_label in [('train_','--','Train'),('eval_','-','Evaluation fold' if scope=='cv' else 'Validation')]:
                    selected=part[part.variant.eq(v)].groupby('epoch')[prefix+metric].agg(['mean','std'])
                    ax.plot(selected.index,scale*selected['mean'],ls=ls,color=COLORS[v],label=split_label)
                    if scope=='cv':ax.fill_between(selected.index,scale*(selected['mean']-selected['std']),scale*(selected['mean']+selected['std']),color=COLORS[v],alpha=.12)
                ax.set(title=v,xlabel='Эпоха',ylabel=label);ax.legend(fontsize=8);ax.grid(alpha=.15)
            fig.suptitle(title+' · '+label);save(fig,scope+'_'+metric+'_by_variant')
    noise=result_table('fastfood','robustness');conditions=list(noise.condition.unique())
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for ax,key,label,scale in zip(axes.flat,['f1_macro','absolute_drop_pp','relative_drop_percent','log_loss'],
        ['F1-macro, %','Падение, п.п.','Относительное падение, %','Log Loss'],[100,1,1,1]):
        for v in names:
            s=noise[noise.variant.eq(v)].set_index('condition').loc[conditions]
            ax.plot(range(len(conditions)),scale*s[key],marker='o',label=v,color=COLORS[v])
        ax.set_xticks(range(len(conditions)),conditions,rotation=25,ha='right',fontsize=8);ax.set_ylabel(label);ax.grid(alpha=.15)
    axes[0,0].legend(ncol=6);save(fig,'robustness')
    fig=confusion_matrices('fastfood');save(fig,'test_confusion')
    return paths
