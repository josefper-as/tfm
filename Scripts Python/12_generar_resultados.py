"""Figuras comparativas de la campaña; no vuelve a entrenar modelos."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resultados', type=Path, default=Path(__file__).resolve().parent.parent/'Resultados')
    root = p.parse_args().resultados
    src = root/'analisis'/'detallado'
    dst = root/'graficas'
    dst.mkdir(parents=True, exist_ok=True)
    generated = set()

    def load(name):
        path = src/(name+'.csv')
        if not path.exists():
            print('AVISO: faltan resultados de', name)
            return pd.DataFrame()
        d = pd.read_csv(path)
        for seed in ('seed','semilla'):
            if seed in d:
                d = d[d[seed].between(42,46)]
        return d

    def finish(fig, name):
        fig.tight_layout()
        for ext in ('png','svg'):
            path = dst/(name+'.'+ext)
            fig.savefig(path, dpi=300, bbox_inches='tight')
            generated.add(path.name)
        plt.close(fig)

    def panel(d, name, x, y, series, family='familia', ylabel=None, xlabel=None, kind='line'):
        if d.empty or not set([x,y,family]+series).issubset(d.columns):
            return
        fig, axes = plt.subplots(1,2,figsize=(12,5),sharey=True)
        for ax, fam in zip(axes, ['IPv4','IPv6']):
            q = d[d[family].astype(str).str.lower().isin([fam.lower(),fam[-1]])].dropna(subset=[y])
            for i,(label,g) in enumerate(q.groupby(series,dropna=False)):
                seed = next((s for s in ('semilla','seed') if s in g),None)
                if seed:
                    g = g.groupby([x,seed],dropna=False)[y].mean().reset_index()
                s = g.groupby(x)[y].agg(['mean','std']).sort_index()
                label = ' / '.join(map(str,label if isinstance(label,tuple) else (label,)))
                ax.errorbar(s.index,s['mean'],yerr=s['std'].fillna(0),marker='o',linestyle='-' if kind=='line' else 'none',label=label)
            ax.set(title=fam,xlabel=xlabel or x,ylabel=ylabel or y)
            ax.grid(alpha=.2)
            ax.tick_params(axis='x',rotation=25)
            if ax.has_data():
                ax.legend(fontsize=7)
        if any(ax.has_data() for ax in axes):
            finish(fig,name)
        else:
            plt.close(fig)

    m = load('modelos')
    if not m.empty:
        panel(m[m.profundidad.isin(['plano','ciudad'])],'01_precision_arquitecturas','arquitectura','error_medio_km',['variante'],ylabel='Error medio (km)',kind='points')
        h = m[m.profundidad=='ciudad'].melt(id_vars=['familia','variante','semilla'],value_vars=['accuracy_region','accuracy_pais','accuracy_ciudad_pais'],var_name='nivel',value_name='exactitud')
        panel(h,'02_exactitud_jerarquica','nivel','exactitud',['variante'],ylabel='Exactitud',kind='points')
    d = load('predicciones_modelos')
    if not d.empty:
        d = d[d.profundidad.isin(['plano','ciudad'])]
        panel(d,'03_error_regional','region_real','error_km',['arquitectura','variante'],ylabel='Error medio (km)',kind='points')
    l = load('landmarks')
    if not l.empty:
        panel(l[(l.radio_km==300)&(l.estrategia!='proximidad_a')],'04_numero_landmarks','porcentaje_inicial','error_medio_km',['estrategia','variante'],ylabel='Error medio (km)',xlabel='Porcentaje inicial (radio 300 km)')
        panel(l[(l.porcentaje_inicial==30)&l.estrategia.isin(['proximidad_a','proximidad_b'])],'05_radio_proximidad','radio_km','error_medio_km',['estrategia','variante'],ylabel='Error medio (km)',xlabel='Radio (km), inicial 30%')
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
        for ax,fam in zip(axes,['IPv4','IPv6']):
            q=l[l.familia==fam].drop_duplicates(['semilla','variante','estrategia','ejecuciones_totales','error_medio_km'])
            for label,g in q.groupby(['estrategia','variante']):
                ax.scatter(g.ejecuciones_totales,g.error_medio_km,s=12,alpha=.45,label=' / '.join(label))
            ax.set(title=fam,xlabel='Ejecuciones de ping',ylabel='Error medio (km)'); ax.legend(fontsize=7)
        finish(fig,'06_coste_precision')
    for folder,label in [('robustez_temporal','RIPE'),('robustez_temporal_AWS','AWS')]:
        t=load(folder+'_comparacion_temporal')
        if not t.empty:
            t=t[(t.train_ratio==.8)&(t.min_rtt==1)&(t.bootstrap==2000)&t.level.isin([-1,2])&t.min_cobertura.isin([0,25,50,75] if label=='RIPE' else [25,50,75,100])]
            panel(t,'07_robustez_'+label,'min_cobertura','mean_km_delta',['model','cobertura_emparejada'],family='family',ylabel='Variación error medio (km)',xlabel='Cobertura mínima (%)')
    c=load('incertidumbre_correlaciones')
    if not c.empty:
        q=c[(c.n_modelos==20)&(c.n_arboles==500)]
        fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
        for ax,fam in zip(axes,['IPv4','IPv6']):
            z=q[q.familia==fam].pivot_table(index='indicador',columns=['modelo','variante'],values='spearman_rho')
            if z.empty: continue
            im=ax.imshow(z.values,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
            ax.set_xticks(range(len(z.columns)),[' / '.join(k) for k in z.columns],rotation=35,ha='right'); ax.set_yticks(range(len(z.index)),z.index); ax.set_title(fam)
            for i in range(len(z.index)):
                for j in range(len(z.columns)):
                    if pd.notna(z.iloc[i,j]): ax.text(j,i,f'{z.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
        finish(fig,'08_indicadores_incertidumbre')
        panel(c[(c.indicador=='dispersion_media_km')&(c.n_arboles==500)],'09_tamano_ensemble','n_modelos','spearman_rho',['modelo','variante'],ylabel='Spearman (dispersión media)')
    r=load('incertidumbre_curvas_rechazo')
    if not r.empty:
        r=r[(r.n_modelos==20)&(r.n_arboles==500)&(r.indicador=='dispersion_media_km')]
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
        for ax,(fam,model) in zip(axes.flat,[(f,m) for f in ['IPv4','IPv6'] for m in ['plano','jerarquico']]):
            for variant,g in r[(r.familia==fam)&(r.modelo==model)].groupby('variante'):
                s=g.groupby('rechazo_objetivo_pct')[['error_medio_km','error_medio_aleatorio_km','error_medio_oraculo_km']].mean()
                for col,style,lab in [('error_medio_km','-','incertidumbre'),('error_medio_aleatorio_km','--','aleatorio'),('error_medio_oraculo_km',':','ideal')]:
                    ax.plot(s.index,s[col],style,label=variant+' / '+lab)
            ax.set(title=fam+' / '+model,xlabel='Rechazo objetivo (%)',ylabel='Error medio (km)'); ax.legend(fontsize=7)
        finish(fig,'10_curvas_rechazo')
    o=load('ood_comparaciones')
    if not o.empty:
        o=o[(o.tamano_equivalente==True)&(o.proporcion==.8)]
        panel(o,'11_degradacion_ood','grupo','error_medio_km_delta',['modelo','variante'],ylabel='Variación error medio (km)',kind='points')
    print('Figuras comparativas:',dst, '|',len(generated)//2)


if __name__ == '__main__':
    main()
