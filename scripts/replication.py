"""Animal-weighted estimates, in nats. African files store losses and aerial files store log scores."""
from pathlib import Path
import csv, hashlib, json, math, random, statistics, zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image

R = Path(__file__).resolve().parents[1]
D = R/'data'
T,I,H,L,X = 'M_tcn_seq32','M_mlp_instant','M_cog_3drawer_gate','M_local_dt','M_transformer_seq32'
pairs = [(T,I),(X,I),(X,T),(T,H),(T,T+'_rot_past31')]
cols = ['TCN_MLP','Transformer_MLP','Transformer_TCN','TCN_gate','aligned_past31']
t1,t2 = 'Table1_CrossTaxon_Summary.csv','Table2_Width128_GPU_Summary.csv'
def check(ok,msg):
    if not ok: raise ValueError(msg)

def close(a,b,tol=1e-12):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=False)

def load(file):
    return json.loads((D/file).read_text('utf8'))

def frame(file):
    return pd.read_csv(D/file,float_precision='round_trip')

def checksum():
    entries = dict()
    for line in (R/'SHA256SUMS.txt').read_text('utf8').splitlines():
        digest,name = line.split('  ',1)
        check(name not in entries and len(digest)==64,name)
        entries[name]=digest
    for name,digest in entries.items():
        p=R/name
        check(R in p.resolve().parents and hashlib.sha256(p.read_bytes()).hexdigest()==digest,name)
    expected={p.relative_to(R).as_posix() for p in R.rglob('*') if p.is_file()
              and p.parts[len(R.parts)] not in ('.git','reproduced','.venv') and p.name!='SHA256SUMS.txt'
              and '__pycache__' not in p.parts}
    check(set(entries)==expected, str(set(entries)^expected))
    return len(entries)

def drift():
    for platform,n in [('cpu',169),('gpu',76)]:
        a,b=[load('african_'+platform+'_decisions_'+s+'.json') for s in ['normal','scrambled']]
        check(len(a)==len(b)==n and a.keys()==b.keys(),platform)
        for key,row in a.items():
            check(row==b[key],key)
            check(set(row['outer']['eval']).isdisjoint(row['outer']['train']),key)
            if platform=='gpu':check(len(row['probability_sha256'])==64,key)
        if platform=='cpu':check(sum(v['inner'] is not None for v in a.values())==166,'primary folds')
    check(load('african_gpu_summary.json')['scrambled_refit_folds']==15,'refits')
    return 0

def artwork(folder=None):
    import pymupdf as pdf
    folder=folder or R/'figures'
    for n,shapes in enumerate((307,326,267),1):
        path,=folder.glob(f'Fig{n}_*.pdf')
        with pdf.open(path) as doc:
            page=doc[0]
            check(len(doc)==1 and not page.get_images() and len(page.get_drawings())>30,path)
            close(page.rect.width*25.4/72,159.2,0.001)
            check(all('TimesNewRoman' in x[3] for x in page.get_fonts()),path)
        with Image.open(path.with_suffix('.png')) as im:
            close(im.info['dpi'],[600,600],.05)
            check(im.width>=3760,path)
        with zipfile.ZipFile(R/'figures'/(path.stem+'_editable.pptx')) as z:
            check(not any(n.startswith('ppt/media/') for n in z.namelist()),path)
            for name in z.namelist():
                e=ET.fromstring(z.read(name))
                check(not e.findall('.//{*}pic') and not e.findall('.//{*}blip'),name)
            e=ET.fromstring(z.read('ppt/slides/slide1.xml'))
            check(len(e.findall('.//{*}sp'))==shapes,path)
            check({x.attrib['typeface'] for x in e.iter() if 'typeface' in x.attrib}=={'Times New Roman'},path)
            close(int(ET.fromstring(z.read('ppt/presentation.xml')).find('{*}sldSz').get('cx'))/36000,159.2,.001)
    return 3

def cpu_boot(values,rng):
    # Original paired resampling stream and order statistics (one-based 251 and 9750).
    v=np.asarray(values)
    # Batch the same MT19937 getrandbits draws and rejection rule as Random.randrange.
    state=rng.getstate()[1]
    mt=np.random.RandomState(0)
    mt.set_state(('MT19937',np.asarray(state[:-1],dtype='uint32'),state[-1],0,0.0))
    n=len(v)
    start=mt.get_state()
    full=mt.randint(0,2**32,size=2**n.bit_length()*11000,dtype='uint32')>>(32-n.bit_length())
    used=np.flatnonzero(full<n)[:10000*n]
    mt.set_state(start)
    mt.randint(0,2**32,size=int(used[-1])+1,dtype='uint32')
    end=mt.get_state()
    rng.setstate((3,tuple(map(int,end[1]))+(int(end[2]),),None))
    sims=np.sort(v[full[used]].reshape(10000,n).mean(axis=1))
    return [sims[250],sims[9749]]

def cpu():
    a=frame('african_cpu_outer_animal_all_scores.csv')
    a=a[a.status=='primary']
    p=a[a.stratum=='pooled']
    n=p[p.native]
    check((len(p.cohort.unique()),p.n_origins.sum(),p.unit.nunique(),len(n),n.unit.nunique())==
          (32,364610,358,343,324),'CPU totals')
    means=p.groupby('unit')[[T,I,H,L,'equal_weight','one_minus_rho']].mean()
    q=frame('african_cpu_outer_paired.csv').set_index('unit').loc[means.index]
    close(means[[T,I,'equal_weight']],q[['candidate','best_fixed','equal_weight']])
    pooled=means.mean()
    gain=pooled[H]-pooled[T]
    check(round(100*gain/(math.log(11)-pooled[H]),2)==36.88 and round(100*gain/pooled[H],2)==2.14,'information')
    check(round(100*pooled.one_minus_rho,2)==74.32 and round(100*(1-p.n_active_all.sum()/p.n_all.sum()),2)==72.14,'states')
    digest=load('african_cpu_effects.json')
    base=frame('african_cpu_baseline_scores.csv')
    for metric,b in base.groupby('metric'):
        matrix=b.pivot(index='unit',columns='model',values='value')
        oracle=matrix.min(axis=1)
        for model in matrix:
            regret=100*((matrix[model]-oracle)/oracle).mean()
            close(round(regret,4),digest['regrets'][model][metric])
    states=a.groupby(['stratum','unit'])[T].mean().groupby(level=0).mean()
    cool,hot=[math.log(11)-states['exante_thermal_'+s] for s in ('cool_q25','hot_q75')]
    close(round((cool/hot-1)*100,2),14.82)
    for name,ratio in [('16S',3.92),('1MIN',9.40)]:
        z=a[a.cohort=='MPALA_BABOON_'+name].groupby('stratum')[[I,T]].mean()
        v=z[I]-z[T]
        close(round(v.exante_active_transit/v.exante_encamped_satiated,2),ratio)
    rng=random.Random(20261206)
    ci=cpu_boot(means[I]-means[T],rng)
    eq=cpu_boot(means.equal_weight-means[T],rng)
    close(np.round([*ci,*eq],6),[.004303,.009697,.025195,.033556])
    result=[]
    ref=frame('african_cpu_exp1_cross_guild_summary.csv').set_index('cohort')
    for guild,g in n.groupby('guild',sort=False):
        u=g.groupby('cohort',sort=False)
        scores=u[[I,T,H]].mean()
        m,h=scores[I]-scores[T],scores[H]-scores[T]
        r=ref.loc[scores.index]
        close(m,r.aligned_minus_mlp_nats)
        close(h,r.aligned_minus_gate_nats)
        close(u.n_origins.sum(),r.n_origins)
        check((h>0).all(),guild)
        result.append([guild.replace('_',' '),len(g),g.unit.nunique(),int(g.n_origins.sum()),
                       len(h),m.min(),m.max(),h.min(),h.max(),'',''])
    check(len(ref)==16 and len(result)==5,'guilds')
    check(sum(x[4] for x in result)==16,'native wins')
    expected=load('published_contrasts.json')['Table1']
    for row in result:
        pub=next(r for r in expected if row[0].split()[0].lower() in r[0].lower())
        check(int(pub[1].split()[0])==row[1] and int(pub[2].replace(',',''))==row[3],pub[0])
        for value in row[5:9]:
            check(f'{value:+.6f}'.replace('-','−') in ' '.join(pub[4:6]),pub[0])
    close(round(ref.loc['KENYA_HYENA_5MIN','aligned_minus_mlp_nats'],6),.013406)
    close(np.round(ref.loc[ref.guild=='Woodland_Browser','one_minus_rho'].agg(['min','max'])*100,1),[73.8,91.5])
    close(round(ref.loc['GNP_BUSHBUCK_3MIN','one_minus_rho']*100,1),91.5)
    close(round(ref.loc['GNP_KUDU_3MIN','one_minus_rho']*100,1),83.6)
    close(round(ref.loc['GNP_BUSHBUCK_3MIN','aligned_minus_mlp_nats'],6),.004083)
    for name,target in [('MPALA_BABOON_1H',.245834),('GNP_ELEPHANT_3H',.021831),('ETOSHA_ELEPHANT_20MIN',.028019)]:
        ids=load('african_cpu_matched_curve_units.json')[name.rsplit('_',1)[0]]
        u=p[(p.cohort==name)&p.unit.isin(ids)]
        close(round((u[I]-u[T]).mean(),6),target)
        if 'ELEPHANT' in name:close(round((u[T+'_clamp4']-u[T]).mean(),4),.0592 if '3H' in name else .0455)
    close(round(gain-load('african_cpu_truncated.json')['mean_nll_and_effects']['pooled']['aligned_minus_gate_nats'],6),.058143)
    close(np.round([pooled[I]-pooled[T],gain],6),[.006975,.048584])
    result.sort(key=lambda r:['Carnivore','Collective Primate','Megaherbivore','Woodland Browser','Migratory Grazer'].index(r[0]))
    result.append(['All primary',len(means),len(means),int(p.n_origins.sum()),len(ref),pooled[I]-pooled[T],'',gain,'',*ci])
    return result

def aerial():
    d=load('aerial_switching_and_hula_summary.json')
    a=frame('aerial_bat_scores.csv').sort_values('unit')
    b=frame('aerial_habit_scores.csv').set_index('unit').loc[a.unit]
    check(a.unit.nunique()==len(a)==132,'bats')
    gate=a.unmatched__M_cog_seq_gate.mean()
    close(gate-b.dense_M_habit.mean(),d['gate_dense'])
    close(gate-b.sparse_M_habit.mean(),d['sparse_gain'])
    screen=d['systems']
    units=sum(r[1] for r in screen)
    steps=sum(r[2] for r in screen)
    check((units,steps)==(281,633974),'switching total')
    contrasts=[float(d['screen_estimates'][r[3]]) for r in screen if r[3]]
    close([min(contrasts),max(contrasts)],[-.006531,.002917])
    counts=np.sum(d['habit_counts'],axis=0)
    close(counts,[0,108966,0])
    close(round(d['wulst_rotated']/max(contrasts)*100,1),96.5)
    close(d['screen_estimates']['added_goal'],-.000152)
    losses=frame('switching_horizon_losses.csv').pivot(index=['metric','unit'],columns='model',values='value')
    check(losses.shape==(494,5),'joint horizon panel')
    oracle=losses.min(axis=1)
    close(round(100*((losses.M_full-oracle)/oracle).mean(),3),.197)
    out=[['Switching (non-Hula)',units,units,steps,0,'','','','','','',min(contrasts),max(contrasts),675]]
    for key in ['all','16s']:
        s=d['strata'][key]
        sub=a.filter(like=key+'__M_')
        idx=np.random.default_rng(20261227).integers(132,size=(5000,132))
        for contrast,ref in s['contrasts'].items():
            l,r=contrast.split(' - ')
            diff=(sub[key+'__'+l]-sub[key+'__'+r]).to_numpy()
            close(diff.mean(),ref['mean'])
            close(np.percentile(diff[idx].mean(1),[2.5,97.5]),ref['ci95'])
        t=sub[key+'__M_tcn_seq'].mean()
        imp=t-sub[key+'__M_mlp_instant'].mean()
        g,other,discrete='','',''
        if key=='all':
            g=a.unmatched__M_tcn_seq.mean()-gate
            other=t-gate
            close([g,other],[d['unmatched_gain'],d['mixed_gain']])
            discrete=gate-b.dense_M_habit.mean()
            close(round(t-sub.all__M_tcn_seq_rot.mean(),6),.321084)
            check((sub.all__M_tcn_seq>sub.all__M_tcn_seq_rot).sum()==132,'rotation')
        else:
            discrete=sub['16s__M_mix_dt'].mean()-sub['16s__M_habit_dt'].mean()
            close(round(discrete,6),.000227)
            close(round(sub['16s__M_transformer_seq'].mean()-t,6),-.000305)
        check(s['choices']==(4623586 if key=='all' else 2514331),key)
        ci=s['contrasts']['M_tcn_seq - M_mlp_instant']['ci95']
        out.append(['Hula '+key,132,132,s['choices'],'',imp,'',g,other,*ci,discrete,'',s['nights']])
    return out

def gpu():
    a=frame('african_gpu_animal_summary.csv')
    ref=frame('african_gpu_cohort_summary.csv').set_index('cohort')
    boot=load('african_gpu_bootstrap_contrasts.json')
    check(boot['draws']==10000 and boot['seed']==20261229,'bootstrap')
    rows=[]
    for key,u in a.groupby('cohort',sort=False):
        b=boot['cohorts'][key]['all_eligible']
        v=u.set_index('animal_id').loc[b['animal_ids']]
        check(len(u)==len(v)==u.animal_id.nunique(),key)
        delta=np.column_stack([v[r]-v[l] for l,r in pairs])
        n=len(v)
        idx=np.random.default_rng(20261229).integers(n,size=(10000,n))
        limits=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
        for i,(l,r) in enumerate(pairs):
            entry,=[x for x in b['contrasts'] if x['left']==l and x['right']==r]
            close([delta[:,i].mean(),*limits[:,i]],[-entry['mean'],-entry['hi95'],-entry['lo95']])
        close(delta.mean(0),[ref.loc[key,r]-ref.loc[key,l] for l,r in pairs])
        close([n,v.n_choices.sum()],ref.loc[key,['n_animals','n_choices']].astype(float))
        rows.append([key,n,int(v.n_choices.sum()),*delta.mean(0)])
    units=len(a[['source','animal_id']].drop_duplicates())
    check((len(rows),units,a.n_choices.sum())==(15,56,514707),'GPU totals')
    rows.append(['Mean / total',units,514707,*np.mean([x[3:] for x in rows],axis=0)])
    check(all(x[6]>0 for x in rows),'gate')
    close(np.round([x[3:] for x in rows],6),load('published_contrasts.json')['Table2'])
    for models in load('african_gpu_fold0_seed_stability.json').values():
        for rec in models.values():
            close(statistics.stdev(rec['mean_nll'].values()),rec['sample_sd'])
    return rows

def tables(dest=None):
    one=aerial()+cpu()
    two=gpu()
    # Retain the manuscript's additional diagnostic contrasts beside the machine-readable ranges.
    published=load('published_contrasts.json')['Table1']
    for r,ref in zip(one,published):
        check(int(ref[1].split()[0])==r[1] and int(ref[2].split()[0].replace(',',''))==r[3],r[0])
        for index,field in [(5,4),(7,5),(8,5),(9,4),(10,4)]:
            if r[index]!='':
                check(f'{r[index]:+.6f}'.replace('-','−') in ref[field],r[0])
    headings=['System','Memberships','Distinct','Choices','Wins','TCN_MLP_min_or_point','TCN_MLP_max',
       'TCN_gate_min_or_point','TCN_gate_max_or_mixed','CI_low','CI_high','Discrete_min_or_point','Discrete_max','Nights',
       'Published_gate_comparison','Published_TCN_MLP','Published_TCN_gate','Diagnostics']
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        for file,fields,rows in [(t1,headings,one),(t2,['Stratum','Animals','Choices',*cols],two)]:
            with (dest/file).open('w',encoding='utf8',newline='') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow(fields)
                for i,r in enumerate(rows):
                    tail=published[i][3:] if file==t1 else []
                    w.writerow(r+['']*(len(fields)-len(r)-len(tail))+tail)
    return one,two

