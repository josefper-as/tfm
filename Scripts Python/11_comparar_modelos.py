"""Consolida resultados existentes; no entrena modelos."""
from pathlib import Path
import argparse, warnings
import pandas as pd
import numpy as np

METRICS=['error_medio_km','error_mediano_km','error_rmse_km','error_p90_km','error_maximo_km']

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--resultados',type=Path,default=Path(__file__).resolve().parent.parent/'Resultados'); a=p.parse_args(); root=a.resultados; out=root/'analisis'/'detallado'; out.mkdir(parents=True,exist_ok=True)
    audit=[]
    generados = set()
    def save(name,d):
        if not d.empty:
            d.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
            generados.add(name)
    def read(folder,pattern,tag=lambda p:{}):
        frames=[]
        for f in sorted((root/folder).rglob(pattern)):
            try:
                d=pd.read_csv(f); d=d.assign(**tag(f),archivo=str(f.relative_to(root))); frames.append(d)
            except Exception as e: print('AVISO:',f,e); audit.append(dict(modulo=folder,archivo=str(f),estado=str(e)))
        if not frames: print('AVISO: faltan resultados de',folder,pattern)
        audit.append(dict(modulo=folder,archivo=pattern,estado='encontrado' if frames else 'ausente',ficheros=len(frames)))
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    def agg(name,d,keys,metrics):
        if d.empty:return
        keys=[k for k in keys if k in d]; metrics=[k for k in metrics if k in d and pd.api.types.is_numeric_dtype(d[k])]
        if not keys or not metrics:return
        g=d.groupby(keys,dropna=False)[metrics].agg(['count','mean','median','std','min','max']); g.columns=['_'.join(c) for c in g.columns]; save(name,g.reset_index())
    def compare(name,d,keys,axis,left,right,metrics=METRICS):
        if d.empty or axis not in d:return
        keys=[k for k in keys if k in d]; cols=[k for k in metrics if k in d];
        if not cols:return
        x=d[d[axis]==left][keys+cols]; y=d[d[axis]==right][keys+cols]
        if x.duplicated(keys).any() or y.duplicated(keys).any(): print('AVISO: claves duplicadas',name); return
        z=x.merge(y,on=keys,suffixes=('_ref','_alt'),validate='one_to_one'); z['referencia']=left; z['alternativa']=right
        for c in cols:
            z[c+'_delta']=z[c+'_alt']-z[c+'_ref']; z[c+'_delta_pct']=100*z[c+'_delta']/z[c+'_ref'].replace(0,np.nan)
        save(name,z); agg(name+'_resumen',z,[k for k in keys if k not in ('semilla','seed')]+['referencia','alternativa'],[c+'_delta' for c in cols]+[c+'_delta_pct' for c in cols])
    def modeltag(f):
        t=f.relative_to(root/'comparacion_modelos').parts; return dict(arquitectura=t[0].removeprefix('modelo_'),semilla=int(t[1]),variante=t[2],profundidad=t[3] if len(t)==5 else 'plano')
    m=read('comparacion_modelos','resumen_metricas.csv',modeltag); save('modelos',m); agg('precision_geografica',m,['arquitectura','profundidad','familia','variante'],METRICS+['accuracy_region','accuracy_pais','accuracy_ciudad_pais'])
    if not m.empty:
        compare('influencia_aws',m,['arquitectura','profundidad','familia','semilla'],'variante','sin_aws','con_aws'); compare('comparacion_familias',m,['arquitectura','profundidad','variante','semilla'],'familia','IPv4','IPv6')
        for level in ['region','pais','ciudad']:
            compare('arquitecturas_'+level,m[m.profundidad.isin(['plano',level])],['familia','variante','semilla'],'arquitectura','plano','jerarquico')
        for seed in range(42,47):
            for arch,levels in [('plano',['plano']),('jerarquico',['region','pais','ciudad'])]:
                for variant in ['sin_aws','con_aws']:
                    for level in levels:
                        for fam in ['IPv4','IPv6']:
                            n=len(m[(m.semilla==seed)&(m.arquitectura==arch)&(m.variante==variant)&(m.profundidad==level)&(m.familia==fam)])
                            if n!=1: audit.append(dict(modulo=arch,semilla=seed,variante=variant,nivel=level,familia=fam,estado='ausente' if n==0 else 'duplicado'))
    def familytag(f):return modeltag(f)|{'familia':f.stem.split('_')[-1].replace('ipv','IPv')}
    pred=read('comparacion_modelos','predicciones_ipv*.csv',familytag); save('predicciones_modelos',pred)
    if 'region_real' in pred:
        q=pred[pred.region_real.notna()].copy(); q['acierto_region']=q.region_real==q.region_predicha; agg('impacto_clasificacion_regional',q,['familia','variante','profundidad','semilla','acierto_region'],['error_km']); agg('distribucion_geografica_error',q,['familia','variante','profundidad','semilla','region_real'],['error_km'])
    imp=read('comparacion_modelos','importancia_landmarks_ipv*.csv',familytag); save('importancia_landmarks_detalle',imp); agg('importancia_landmarks',imp,['arquitectura','profundidad','familia','variante','region','landmark_id'],['importancia'])
    for name in ['diagnostico_clasificadores','diagnostico_distribucion']:save(name,read('comparacion_modelos',name+'.csv',modeltag))
    l=read('experimentos_landmarks','resumen_experimentos.csv',lambda f:{'semilla':int(f.parent.parent.name.rsplit('_',1)[1]),'variante':f.parent.name,'porcentaje_inicial':int(f.parent.parent.name.split('_')[1]),'radio_km':float(f.parent.parent.name.split('_')[3])}); save('landmarks',l); lk=['familia','variante','estrategia','porcentaje_inicial','radio_km']; agg('landmarks_resumen',l,lk,METRICS+['n_landmarks','landmarks_locales_media','ejecuciones_totales','targets_test_totalmente_imputados','n_targets_sin_prediccion']); compare('landmarks_aws',l,lk[:1]+lk[2:]+['semilla'],'variante','sin_aws','con_aws')
    for folder in ['robustez_temporal','robustez_temporal_AWS']:
        for file in ['metricas','comparacion_temporal','predicciones','ejecuciones','particion_targets']:
            d=read(folder,file+'.csv'); save(folder+'_'+file,d)
            if file=='comparacion_temporal' and not d.empty:
                keys=['family','model','level','min_cobertura','cobertura_emparejada','train_ratio','min_rtt','bootstrap']; cols=[c for c in d if c.endswith(('_delta','_delta_pct'))]; agg(folder+'_resumen_todas',d,keys,cols); agg(folder+'_resumen_42_46',d[d.seed.between(42,46)],keys,cols)
            if file=='predicciones' and not d.empty:
                d['cobertura_pct']=100*d.observed_rtt/d.total_landmarks; d['tramo_cobertura']=pd.cut(d.cobertura_pct,[-1,25,50,75,100],include_lowest=True).astype(str); agg(folder+'_cobertura_error',d,['family','model','level','year','period','seed','min_cobertura','cobertura_emparejada','tramo_cobertura'],['error_km'])
    for file in ['metricas','correlaciones','curvas_rechazo','predicciones']:
        d=read('incertidumbre',file+'.csv'); save('incertidumbre_'+file,d); keys=['familia','modelo','variante','n_modelos','n_arboles'];
        if file=='metricas': compare('ensemble_referencia',d,keys+['semilla'],'metodo','referencia','ensemble'); agg('incertidumbre_metricas_resumen',d,keys+['metodo'],METRICS)
        if file=='correlaciones':agg('incertidumbre_correlaciones_resumen',d,keys+['indicador'],['spearman_rho'])
        if file=='curvas_rechazo':agg('incertidumbre_rechazo_resumen',d,keys+['indicador','rechazo_objetivo_pct'],METRICS+['error_medio_aleatorio_km','error_medio_oraculo_km','rechazo_real_pct'])
        if file=='predicciones' and not d.empty:
            groups=keys+['semilla']; d['error_q75']=d.groupby(groups).error_km.transform(lambda x:x.quantile(.75)); d['dispersion_q25']=d.groupby(groups).dispersion_media_km.transform(lambda x:x.quantile(.25)); save('predicciones_excesivamente_confiadas',d[(d.error_km>=d.error_q75)&(d.dispersion_media_km<=d.dispersion_q25)])
    for file in ['metricas','comparaciones','predicciones','ejecuciones','distribucion']:
        d=read('experimentos_ood',file+'.csv',lambda f:{'proporcion':float(f.parent.name.split('_')[1])}); save('ood_'+file,d); keys=['familia','escenario','grupo','variante','modelo','proporcion'];
        if file=='metricas':agg('ood_metricas_resumen',d,keys+['metodo'],METRICS+['accuracy_region','n_train','n_targets']); compare('ood_aws',d,keys[:3]+keys[4:]+['metodo','semilla'],'variante','sin_aws','con_aws')
        if file=='comparaciones' and not d.empty:agg('ood_degradacion_resumen',d[d.tamano_equivalente==True],keys,[c for c in d if c.endswith(('_delta','_delta_pct'))])
    save('validacion_resultados',pd.DataFrame(audit)); 
    # Eliminar únicamente CSV de análisis obsoletos en el directorio gestionado.
    for f in out.glob('*.csv'):
        if f.stem not in generados:
            f.unlink()
    crear_resumen(out, out.parent/'resumen')
    print('Resultados:',out)

def crear_resumen(detalle, destino):
    """Libros de consulta: una fila por configuración, no por semilla."""
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    destino.mkdir(parents=True, exist_ok=True)
    indice = []
    def leer(nombre):
        ruta = detalle / (nombre + '.csv')
        return pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()
    def tabla(nombre, claves, medidas, filtro=None):
        d = leer(nombre)
        if d.empty:
            return d
        for s in ('semilla', 'seed'):
            if s in d:
                d = d[d[s].between(42, 46)]
        if filtro is not None:
            d = filtro(d)
        claves = [c for c in claves if c in d]
        medidas = [c for c in medidas if c in d]
        if d.empty or not claves or not medidas:
            return pd.DataFrame()
        # Una observación por semilla y configuración; no mezclar réplicas.
        s = next((c for c in ('semilla', 'seed') if c in d), None)
        if s:
            d = d.groupby(claves + [s], dropna=False)[medidas].mean().reset_index()
        g = d.groupby(claves, dropna=False)[medidas].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
        g.columns = [' '.join(c) for c in g.columns]
        return g.reset_index()
    def libro(nombre, hojas):
        with pd.ExcelWriter(destino / (nombre + '.xlsx'), engine='openpyxl') as w:
            notas = pd.DataFrame({'Criterio': ['Semillas 42–46; count indica observaciones válidas por métrica.', 'mean, median, std, min y max resumen las métricas por ejecución; no son estadísticos de todos los targets juntos.', 'Delta = alternativa menos referencia; negativo favorece la alternativa en errores.', 'Las semillas comparten datos: desviación descriptiva, no intervalo de confianza.', 'Las configuraciones incompletas no se rellenan. Consultar validación y CSV detallados.']})
            notas.to_excel(w, sheet_name='Lectura', index=False)
            for titulo, datos, pregunta in hojas:
                if datos.empty:
                    print('AVISO: faltan resultados de', nombre, titulo)
                    datos = pd.DataFrame({'Aviso': ['Sin resultados disponibles']})
                datos.to_excel(w, sheet_name=titulo, index=False)
                indice.append({'Pregunta o tema': pregunta, 'Libro': nombre + '.xlsx', 'Hoja': titulo})
            for ws in w.book.worksheets:
                ws.freeze_panes = 'A2'
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    cell.fill = PatternFill('solid', fgColor='24435A')
                    cell.font = Font(color='FFFFFF', bold=True)
                    cell.alignment = Alignment(wrap_text=True)
                ws.row_dimensions[1].height = 42
                for col in ws.columns:
                    width = min(48, max(14, len(str(col[0].value)) * .65, max((len(str(c.value)) for c in col[1:30] if c.value is not None), default=0) + 2))
                    ws.column_dimensions[get_column_letter(col[0].column)].width = width
                    for c in col[1:]:
                        if isinstance(c.value, float):
                            c.number_format = '0.00'
    mk = ['familia','arquitectura','variante','profundidad']
    geo = lambda d: d[d.profundidad.isin(['plano','ciudad'])]
    delta = ['error_medio_km_delta','error_medio_km_delta_pct','error_mediano_km_delta']
    imp = leer('importancia_landmarks')
    if not imp.empty:
        imp = imp[imp.profundidad.isin(['plano','ciudad'])].sort_values('importancia_mean', ascending=False).groupby(mk+['region'], dropna=False).head(10)
    pred = leer('predicciones_modelos')
    regional = pd.DataFrame()
    impacto = pd.DataFrame()
    if not pred.empty:
        pred = geo(pred[pred.semilla.between(42,46)]).copy()
        pred['acierto_region'] = pred.region_real == pred.region_predicha
        regional = pred.groupby(mk+['region_real','semilla'],dropna=False).error_km.agg(['mean','median','count']).reset_index().groupby(mk+['region_real'],dropna=False).agg(error_medio=('mean','mean'),error_mediano=('median','mean'),semillas=('mean','count'),targets_por_semilla=('count','mean')).reset_index()
        impacto = pred[pred.arquitectura=='jerarquico'].groupby(mk+['acierto_region','semilla']).error_km.agg(['mean','count']).reset_index().groupby(mk+['acierto_region']).agg(error_medio=('mean','mean'),desviacion=('mean','std'),semillas=('mean','count'),targets_por_semilla=('count','mean')).reset_index()
    libro('01_precision_geografica', [('Precision',tabla('modelos',mk,METRICS,geo),'Precisión RTT y diferencias IPv4/IPv6'),('AWS',tabla('influencia_aws',mk,delta,geo),'Influencia AWS'),('Familias',tabla('comparacion_familias',['arquitectura','variante','profundidad'],delta,geo),'Diferencias IPv4 e IPv6 (muestras distintas)'),('Landmarks',imp[imp.arquitectura=='plano'] if not imp.empty else imp,'Importancia global'),('Errores regionales',regional,'Concentración geográfica de errores'),('Validacion',leer('validacion_resultados'),'Disponibilidad de resultados')])
    libro('02_arquitectura_jerarquica',[('Comparacion',tabla('arquitecturas_ciudad',['familia','variante'],delta),'Plano frente a jerárquico'),('Exactitud',tabla('modelos',mk,['accuracy_region','accuracy_pais','accuracy_ciudad_pais'],lambda d:d[d.arquitectura=='jerarquico']),'Exactitud y profundidad'),('Acierto regional',impacto,'Influencia del error regional'),('Landmarks regionales',imp[imp.arquitectura=='jerarquico'] if not imp.empty else imp,'Importancia regional')])
    lk=['familia','variante','estrategia','porcentaje_inicial','radio_km']
    lm=METRICS+['n_landmarks','landmarks_locales_media','ejecuciones_totales','targets_test_totalmente_imputados','n_targets_sin_prediccion']
    # Fijar parámetros irrelevantes para evitar contar configuraciones repetidas.
    def landmarks(d):
        return d[((d.estrategia.isin(['aleatoria','geografica']))&(d.radio_km==300))|((d.estrategia=='completo')&(d.radio_km==300)&(d.porcentaje_inicial==30))|((d.estrategia=='proximidad_a')&(d.porcentaje_inicial==30))|(d.estrategia=='proximidad_b')]
    libro('03_seleccion_landmarks',[('Estrategias',tabla('landmarks',lk,lm,landmarks),'Número, diversidad, proximidad, coste y ausencia RTT'),('AWS',tabla('landmarks_aws',[c for c in lk if c!='variante'],delta,landmarks),'Influencia AWS')])
    hojas=[]
    for origen in ('robustez_temporal','robustez_temporal_AWS'):
        pref='RIPE' if origen=='robustez_temporal' else 'AWS'
        tk=['family','model','level','min_cobertura','cobertura_emparejada','train_ratio','min_rtt','bootstrap']
        def temporal(d):
            return d[(d.train_ratio==.8)&(d.min_rtt==1)&(d.bootstrap==2000)&d.min_cobertura.isin([0,25,50,75] if pref=='RIPE' else [25,50,75,100])]
        d=leer(origen+'_comparacion_temporal')
        medidas=[c for c in d if c.startswith(('mean_km_','median_km_','accuracy_'))]+['n']
        hojas.append((pref+' variacion',tabla(origen+'_comparacion_temporal',tk,medidas,temporal),'Robustez, cobertura, emparejamiento, arquitectura y exactitud'))
        if not d.empty:
            d=temporal(d[d.seed.between(42,46)])
            cols=tk+['seed','n','wilcoxon_p','mean_delta_ci95_low','mean_delta_ci95_high']
            d=d[[c for c in cols if c in d]]
        hojas.append((pref+' estadistica',d,'Wilcoxon e intervalos por ejecución; no combinar p-valores'))
    libro('04_robustez_temporal',hojas)
    ik=['familia','modelo','variante','n_modelos','n_arboles']
    libro('05_incertidumbre',[('Precision',tabla('incertidumbre_metricas',ik+['metodo'],METRICS),'Precisión y tamaño ensemble'),('Comparacion referencia',tabla('ensemble_referencia',ik,delta),'Ensemble frente a referencia'),('Indicadores',tabla('incertidumbre_correlaciones',ik+['indicador'],['spearman_rho']),'Indicadores, arquitectura, IP, AWS y estabilidad'),('Rechazo',tabla('incertidumbre_curvas_rechazo',ik+['indicador','rechazo_objetivo_pct'],['error_medio_km','error_medio_aleatorio_km','error_medio_oraculo_km','rechazo_real_pct']),'Eficacia del rechazo'),('Exceso confianza',leer('predicciones_excesivamente_confiadas'),'Error >= Q75 y dispersión <= Q25 por ejecución')])
    ok=['familia','escenario','grupo','variante','modelo','proporcion']
    libro('06_generalizacion_ood',[('Precision',tabla('ood_metricas',ok+['metodo'],METRICS+['n_train','n_targets','accuracy_region']),'Generalización ASN y región'),('Degradacion',tabla('ood_comparaciones',ok,delta+['n_train_ood','n_train_ref','n_test_ood'],lambda d:d[d.tamano_equivalente==True]),'Degradación frente a referencia de tamaño equivalente'),('AWS',tabla('ood_aws',[c for c in ok if c!='variante']+['metodo'],delta),'Influencia AWS'),('Tamanos',leer('ood_comparaciones')[[c for c in ok+['semilla','n_train_ood','n_train_ref','n_test_ood','n_test_ref','tamano_equivalente','error_medio_km_delta'] if c in leer('ood_comparaciones')]],'Tamaño de entrenamiento y degradación')])
    pd.DataFrame(indice).to_csv(destino/'indice_preguntas.csv',index=False,encoding='utf-8-sig')

if __name__ == '__main__':
    main()

