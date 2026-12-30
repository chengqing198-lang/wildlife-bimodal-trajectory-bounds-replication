"""One prediction per sampled origin; one paired row per animal across intervals."""
from prepare import P,CACHE,np,pd,json,dump,time
from scipy.stats import ttest_1samp
import hashlib
from pathlib import Path
L,H,I,T='M_local_dt','M_cog_3drawer_gate','M_mlp_instant','M_tcn_seq32'
R,C,S,SB,O=[T+'_'+x for x in ('rot','clamp4','past_swap_placebo','past_swap_b','origin_only')]
main=[L,H,I,T];allm=main+[R,C,S,SB,O,'equal_weight']
enc='exante_encamped_satiated';act='exante_active_transit';mid='exante_intermediate'
def readjson(f):return json.loads((P/f).read_text(encoding='utf8'))
def save(df,name):
    df.to_csv(P/(name+'.csv'),index=False)
def lifts(df):
    for key,m in [('mlp',I),('gate',H),('local',L),('rotated',R),('clamp4',C),('past_swap',S),('origin_only',O)]:
        df['aligned_minus_'+key+'_nats']=df[m]-df[T]
        df['lift_vs_'+key+'_pct']=100*(df[m]-df[T])/df[m]
    df['swap_minus_origin_only_nats']=df[O]-df[S]
    df['information_gain_nats']=np.log(11)-df[T]
    return df
def summary(df,keys):
    g=df.groupby(keys,sort=False)
    out=g[allm+['rho','one_minus_rho','encamped_fraction','fraction_rotated','fraction_full32']].mean()
    out['n_animals']=g.size()
    out['n_origins']=g.n_origins.sum()
    out['n_rotated']=g.n_rotated.sum()
    out['origin_weighted_one_minus_rho']=1-g.n_active_all.sum()/g.n_all.sum()
    return lifts(out.reset_index())
def metric_rows(animal):
    pooled=animal[animal.stratum=='pooled']
    conditions={'nll_pooled':pooled,'nll_exante_active_transit':animal[animal.stratum==act],
     'nll_exante_encamped':animal[animal.stratum==enc],'nll_exante_intermediate':animal[animal.stratum==mid],
     'nll_highres_sub5min':pooled[pooled.dt<300],'nll_3_to_5min':pooled[pooled.dt.between(180,300)],
     'nll_subminute':pooled[pooled.dt<60],'nll_native':pooled[pooled.native],
     'nll_thermal_hot':animal[animal.stratum=='exante_thermal_hot_q75'],
     'nll_thermal_cool':animal[animal.stratum=='exante_thermal_cool_q25']}
    result=[]
    for metric,data in conditions.items():
        frame=data.groupby('unit')[main].mean().reset_index().melt(id_vars='unit',var_name='model')
        frame['metric']=metric;frame['higher_is_better']='false'
        result.append(frame[['unit','model','metric','value','higher_is_better']])
    base=pd.concat(result,ignore_index=True)
    save(base,'baseline_scores')
    averages=pooled.groupby('unit')[allm].mean()
    # Single competitive benchmark chosen globally, never a per-animal oracle.
    best=averages[[L,H,I]].mean().idxmin()
    pairs=averages[[T,best,'equal_weight']].reset_index()
    pairs.columns=['unit','candidate','best_fixed','equal_weight']
    save(pairs,'outer_paired')
    return best,averages,base
def test(name,v):
    v=np.asarray(v,dtype=float)
    assert len(v)>=5 and np.isfinite(v).all()
    return dict(name=name,estimate=v.mean(),p_value=1. if not v.any() else float(ttest_1samp(v,0).pvalue))
def report():
    t0=time.perf_counter()
    manifest=readjson('stage/manifest.json')
    normal=readjson('decisions_normal.json');scramble=readjson('decisions_scrambled.json')
    drift=[k for k in set(normal)|set(scramble) if normal.get(k)!=scramble.get(k)]
    out=[];coverage=[];scr_counts=np.zeros(11,'i8');scores_delta=[];strata=[]
    for c in manifest:
        cohort=c['cohort']
        cols={k:c[k] for k in ['source','cohort','guild','dt','native','status','curve','n_raw','n_eligible']}
        if c['status']=='ineligible':
            coverage.append(dict(**cols,n_origins=0))
            continue
        frames=[]
        for key,v in normal.items():
            if key.split('__')[0]!=cohort:continue
            outer=v['outer'];inner=v['inner']
            assert not set(outer['train'])&set(outer['eval'])
            if inner:
                assert set(inner['train']).isdisjoint(inner['eval'])
                assert set(inner['train'])|set(inner['eval'])==set(outer['train'])
            z=pd.read_parquet(P/'folds'/(key+'.parquet'))
            assert set(z.animal_id)==set(outer['eval']) and len(z)==outer['n_eval']
            assert z.history_steps.min()>=4 and z.history_steps.max()<=32
            scr_counts+=np.bincount(z.scrambled,minlength=11)
            scores_delta.append(np.sum((z.scrambled_nll-z[T]).values,dtype='float64'))
            frames.append(z)
        z=pd.concat(frames,ignore_index=True)
        assert z.origin_index.is_unique and z.animal_id.nunique()==c['n_eligible']
        assert z.groupby('animal_id').fold.nunique().max()==1
        assert z.groupby('animal_id').size().min()>=40
        assert (z.state==np.where((z.R4_past<.45)|(z.past_speed<z.fold.map({f:normal[cohort+'__'+str(f)]['q40'] for f in z.fold.unique()})),enc,
              np.where((z.R4_past>=.7)&(z.past_speed>z.fold.map({f:normal[cohort+'__'+str(f)]['q60'] for f in z.fold.unique()})),act,mid))).all()
        z['equal_weight']=-np.logaddexp.reduce(-z[[L,H,I]].to_numpy(dtype=float),axis=1)+np.log(3)
        assert np.isfinite(z[allm]).all().all()
        coverage.append(dict(**cols,n_origins=len(z),n_active=(z.state==act).sum(),n_encamped=(z.state==enc).sum(),
               n_thermal=z.T_collar.notna().sum(),n_rotated=z.rotated.sum(),n_full32=(z.history_steps==32).sum()))
        total=z.groupby('animal_id').size()
        active=(z.state==act).groupby(z.animal_id).sum()
        rest=(z.state==enc).groupby(z.animal_id).mean()
        for label,rows in [('pooled',z),*(list(z.groupby('state'))),('exante_thermal_hot_q75',z[z.hot]),
                           ('exante_thermal_cool_q25',z[z.cool]),('rotation_movable',z[z.rotated])]:
            if rows.empty:continue
            g=rows.groupby('animal_id')
            values=rows[allm].astype(float).groupby(rows.animal_id).mean()
            values['n_origins']=g.size();values['n_all']=total;values['n_active_all']=active
            values['rho']=active/total;values['one_minus_rho']=1-values.rho
            values['encamped_fraction']=rest
            values['fraction_rotated']=g.rotated.mean();values['n_rotated']=g.rotated.sum()
            values['fraction_full32']=(rows.history_steps==32).groupby(rows.animal_id).mean()
            values['fold']=g.fold.first()
            values['unit']=c['source']+'|'+values.index.astype(str)
            out.append(values.reset_index().assign(**cols,stratum=label))
    df=lifts(pd.concat(out,ignore_index=True))
    keys=['guild','source','cohort','dt','native','status','unit','animal_id','fold','stratum','n_origins']
    save(df[keys+[k for k in df if k not in keys]],'outer_animal_all_scores')
    cov=pd.DataFrame(coverage);save(cov,'cohort_summary')
    keys=['guild','source','cohort','dt','native','status']
    s=summary(df,keys+['stratum'])
    save(s,'exp3_satiation_dilution_summary')
    save(s[(s.stratum=='pooled') & s.native & (s.status=='primary')],'exp1_cross_guild_summary')
    primary=df[df.status=='primary']
    pooled=primary[primary.stratum=='pooled']
    matching=[];cid={}
    for source,co in pooled[pooled.curve].groupby('source'):
        common=set.intersection(*(set(x.unit) for _,x in co.groupby('dt')))
        cid[source]=sorted(common)
        assert len(common)>=5
        matching.append(co[co.unit.isin(common)])
    matched=pd.concat(matching)
    cur=summary(matched,keys)
    allcur=summary(pooled[pooled.curve],keys)
    save(cur,'exp2_cadence_decay_curve');save(allcur,'exp2_all_eligible_sensitivity')
    dump('matched_curve_units.json',cid)
    best,av,base=metric_rows(primary)
    deep=pooled[(pooled.source=='GNP_ELEPHANT')&(pooled.dt>=10800)]
    coarse_enc=primary[(primary.stratum==enc)&(primary.dt>=3600)].groupby('unit')[[R,T]].mean()
    nulls=[test('label_flip_decision_hash_mismatch',[int(k in drift) for k in normal]),
           test('past_swap_A_minus_past_swap_B_symmetry_null',av[SB]-av[S]),
           test('coarse_1h_encamped_aligned_minus_rotated_null',coarse_enc[R]-coarse_enc[T]),
           test('GNP_elephant_3h_aligned_minus_rotated_null',deep[R]-deep[T])]
    save(pd.DataFrame(nulls),'placebo_checks')
    # Reconcile the pooled log gain with the 3 mutually exclusive behavioral states.
    parts=primary[primary.stratum.isin([act,enc,mid])].copy()
    parts['contribution_nats']=parts.aligned_minus_mlp_nats*parts.n_origins/parts.n_all
    group=['cohort','unit']
    assert np.allclose(parts.groupby(group).contribution_nats.sum().sort_index(),
                       pooled.set_index(group).aligned_minus_mlp_nats.sort_index(),atol=1e-10)
    save(parts[group+['stratum','n_origins','n_all','aligned_minus_mlp_nats','contribution_nats']],'state_decomposition')
    inventory=readjson('input_inventory.json')
    for v in inventory.values():
        for f in v['files']:
            st=Path(f['path']).stat()
            assert st.st_size==f['bytes'] and st.st_mtime_ns==f['mtime_ns']
    overall=summary(primary,['stratum','unit'])
    overall=overall.groupby('stratum')[allm+['one_minus_rho']].mean()
    # Equal-weight animals, equal-weight available intervals within each animal.
    gain=lifts(overall).to_dict('index')
    diag=[m for m in base.metric.unique() if m!='nll_pooled']
    stat=dict(cpu_threads=8,n_folds=len(normal),n_primary_folds=sum(d['inner']!=None for d in normal.values()),
       n_animal_units=len(av),n_native_units=pooled[pooled.native].unit.nunique(),n_primary_strata=pooled.cohort.nunique(),
       n_native_strata=pooled[pooled.native].cohort.nunique(),n_primary_predictions=int(pooled.n_origins.sum()),
       n_aux_predictions=int(cov[cov.status=='auxiliary'].n_origins.sum()),n_all_predictions=int(scr_counts.sum()),
       n_input_rows=sum(v['n_read'] for v in inventory.values()),n_raw_files=len(set(f['path'] for v in inventory.values() for f in v['files'])),
       input_size_mtime_unchanged=True,n_ineligible=cov[cov.status=='ineligible'].cohort.tolist(),
       label_histogram=scr_counts.tolist(),drifted_keys=drift,scrambled_minus_normal_tcn_nll=sum(scores_delta)/scr_counts.sum(),
       parameters=next(iter(normal.values()))['parameter_counts'],primary_metric='nll_pooled',diagnostic_metrics=diag,
       best_fixed=best,equal_weight='arithmetic mixture of local, gate and instantaneous probabilities',
       mean_nll_and_effects=gain,primary_pooled_non_transit_fraction=1-pooled.n_active_all.sum()/pooled.n_all.sum(),
       coarse_null_n=len(deep),matched_counts={k:len(v) for k,v in cid.items()},
       core_seconds=dict(prepare=readjson('stage/prepare_seconds.json'),evaluate=readjson('stage/eval_seconds.json'),report=time.perf_counter()-t0))
    dump('experiment_digest.json',stat)
    print(json.dumps({k:v for k,v in stat.items() if k!='mean_nll_and_effects'},indent=1))
if __name__=='__main__':report()
