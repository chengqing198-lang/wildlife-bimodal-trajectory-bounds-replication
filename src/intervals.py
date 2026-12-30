"""Supplementary exploratory contrasts. No updates to model fitting or CLI inputs."""
from prepare import np,pd,P,json
a=pd.read_csv(P/'outer_animal_all_scores.csv')
a=a[a.status=='primary']
cols=['aligned_minus_mlp_nats','aligned_minus_gate_nats','aligned_minus_local_nats',
      'aligned_minus_rotated_nats','aligned_minus_clamp4_nats','swap_minus_origin_only_nats']
out=[]
def estimate(target,name,d,reference=None):
    g=d.groupby('unit')[cols].mean().sort_index()
    if reference is not None:
        g=(g-reference.groupby('unit')[cols].mean()).dropna()
    rng=np.random.default_rng(20261206)
    # Equal bootstrap draws across cadences for the same sorted animal panel
    x=g.to_numpy()
    sim=np.vstack([x[rng.integers(0,len(g),(250,len(g)))].mean(1) for _ in range(40)])
    for col,v,(lo,hi) in zip(cols,x.mean(0),np.quantile(sim,[.025,.975],axis=0).T):
        out.append(dict(scope=target,contrast=name,metric=col,n_units=len(x),estimate=v,ci025=lo,ci975=hi))
pool=a[a.stratum=='pooled']
estimate('sensitivity','native_only',pool[pool.native])
for k,d in a.groupby('stratum'):estimate('stratum',k,d)
for k,d in pool.groupby('guild'):estimate('guild',k,d)
for name,mask in [('subminute',pool.dt<60),('sub5min',pool.dt<300),('3_to_5min',pool.dt.between(180,300)),('at_least_1h',pool.dt>=3600)]:
    estimate('interval_group',name,pool[mask])
for name,s1,s0 in [('active_minus_encamped','exante_active_transit','exante_encamped_satiated'),
                    ('hot_minus_cool','exante_thermal_hot_q75','exante_thermal_cool_q25')]:
    d1=a[a.stratum==s1];d0=a[a.stratum==s0]
    common=d1[['unit','dt']].merge(d0[['unit','dt']])
    estimate('same_animal_and_dt',name,d1.merge(common),d0.merge(common))
for src,ids in json.loads((P/'matched_curve_units.json').read_text(encoding='utf8')).items():
    q=pool[pool.unit.isin(ids)]
    for name,d in q.groupby('cohort'):
        estimate('matched_curve',name,d)
        if d.dt.iloc[0]>q.dt.min():estimate('matched_minus_fastest',name,d,q[q.dt==q.dt.min()])
r=pd.DataFrame(out)
r.to_csv(P/'supplementary_animal_intervals.csv',index=False)
print(r[(r.metric==cols[0])&(~r.scope.str.contains('matched'))].to_string(index=False))
