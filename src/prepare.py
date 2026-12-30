"""Stage GPS into cadence-specific arrays. No writes to any input path."""
import os, sys, time, json, ctypes as ct
from pathlib import Path
import argparse
cli=argparse.ArgumentParser()
cli.add_argument('--out-dir',type=Path,required=True)
cli.add_argument('--raw-dir',type=Path)
cli.add_argument('--gorongosa',type=Path)
cli.add_argument('--engine',type=Path,required=True)
cli.add_argument('--resume',action='store_true')
args=cli.parse_args()
P=args.out_dir.resolve()
P.mkdir(parents=True,exist_ok=True)
RAW=args.raw_dir
GNP=args.gorongosa
import numpy as np
import pandas as pd
CACHE=P/'stage'
lib=ct.CDLL(str(args.engine.resolve()))
p,i,d=ct.c_void_p,ct.c_int,ct.c_double
lib.clean.argtypes=[p,i]
lib.thin.argtypes=[p,i,p,i,i,d]
lib.build.argtypes=[p,i,i,i,p,p,i,d,d,p,p,p,p]
C,B,E,W,G='Carnivore','Collective_Primate','Megaherbivore','Woodland_Browser','Migratory_Grazer'
FAST=(16,60,300,900,1800,3600)
# animal source, guild, source file pattern, exp1 intervals, all intervals
PLAN=[
('MARA_HYENA',C,'cc16_*GPS.csv',[16],FAST),
('MPALA_BABOON',B,'Collective movement*.csv',[16],FAST),
('ETOSHA_ELEPHANT',E,'African elephants*.csv',[20,1200],[20,60,300,1200,3600]),
('KENYA_HYENA',C,'Data.csv',[300],[300]),
('CAPETOWN_CARACAL',C,'Caracal_CapeTown.csv',[1200],[1200]),
('OKAVANGO_WILDDOG',C,'JAEfile_Fig2_DispersalPaths.csv',[300],[300]),
('LAIKIPIA_BABOON',B,'Laikipia_Baboons_2024_gps.csv',[900],[900]),
('KRUGER_ELEPHANT',E,'Kruger_Thermochron_Elephants.csv',[1800],[1800]),
('KENYA_WILDEBEEST',G,'Kenya_Wildebeest_gps.csv',[3600],[3600]),
('KRUGER_BUFFALO',G,'Kruger_Buffalo_gps.csv',[3600],[3600]),
('BOTSWANA_ZEBRA',G,'Botswana_Zebra_gps.csv',[3600],[3600]),
('GNP_ELEPHANT',E,'elephant',[900],[900,1800,3600,10800]),
('GNP_KUDU',W,'kudu',[180,1800],[180,900,1800,3600]),
('GNP_BUSHBUCK',W,'bushbuck',[180,3600],[180,3600]),
('GNP_NYALA',W,'nyala',[1800],[1800])]
def key(name,dt):
    return name+'_'+({16:'16S',20:'20S',60:'1MIN',180:'3MIN',300:'5MIN',900:'15MIN',1200:'20MIN',
                    1800:'30MIN',3600:'60MIN' if name in ('GNP_BUSHBUCK','GNP_KUDU') else '1H',10800:'3H'}[dt])
def dump(f,obj):
    (P/f).write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')
def read(name,pattern):
    groups={}; n=0
    files=[GNP] if name.startswith('GNP') else sorted(RAW.rglob(pattern))
    assert len(files)==(5 if name=='MARA_HYENA' else 1),files
    for f in files:
        mara=name=='MARA_HYENA'
        if f==GNP:
            a,t,x,y='canonical_animal_id','origin_timestamp_utc','longitude','latitude'
            chunks=[pd.read_parquet(f,columns=[a,t,x,y],filters=[('species','=',pattern)])]
        else:
            a,t,x,y='individual-local-identifier','timestamp','location-long','location-lat'
            if mara:a=None
            if name=='KENYA_HYENA':a,t,x,y='record_id','DATETIME','LONGITUDE','LATITUDE'
            if name=='OKAVANGO_WILDDOG':a,t,x,y='id','Timestamp','Longitude..deg.','Latitude..deg.'
            cols=[a,t,x,y,'visible','manually-marked-outlier','external-temperature','eobs:temperature']
            chunks=pd.read_csv(f,usecols=lambda c:c in cols,sep='\t' if mara else ',',encoding_errors='replace',
                 on_bad_lines='skip',quoting=3 if mara else 0,chunksize=250000,low_memory=False)
        for frame in chunks:
            n+=len(frame)
            xx=pd.to_numeric(frame[x],errors='coerce')
            yy=pd.to_numeric(frame[y],errors='coerce')
            ok=(xx.between(34,36.5)&yy.between(-3,0)) if mara else xx.between(-180,180)&yy.between(-90,90)
            for col,flag in [('visible',False),('manually-marked-outlier',True)]:
                if col in frame:
                    v=frame[col]
                    if v.dtype==object or pd.api.types.is_string_dtype(v):v=v.astype('string').str.lower().map({'true':True,'false':False})
                    ok &= ~v.eq(flag).fillna(False)
            if a:ok &= frame[a].notna()
            if not ok.any():continue
            fmt='%d/%m/%Y %H:%M:%S.%f' if mara else '%m/%d/%Y %H:%M' if name=='KENYA_HYENA' else None if f==GNP else 'ISO8601'
            times=pd.to_datetime(frame.loc[ok,t],utc=True,errors='coerce',dayfirst=mara,format=fmt)
            sec=(times-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta('1s')
            temp=next((c for c in ('external-temperature','eobs:temperature') if c in frame),None)
            arr=np.empty((len(times),4))
            arr[:,0]=sec;arr[:,1]=xx[ok];arr[:,2]=yy[ok]
            arr[:,3]=pd.to_numeric(frame.loc[ok,temp],errors='coerce') if temp else np.nan
            good=np.isfinite(arr[:,0]) & (arr[:,0]>0)&(arr[:,0]<2**31)
            if mara:groups.setdefault(f.stem[5:9],[]).append(arr[good])
            else:
                for tag,j in frame.loc[ok].groupby(a,observed=True).indices.items():
                    groups.setdefault(str(tag),[]).append(arr[j[good[j]]])
    total=sum(len(z) for chunks in groups.values() for z in chunks)
    center=sum(z[:,1:3].sum(0) for chunks in groups.values() for z in chunks)/total
    clean={}
    for tag in sorted(groups):
        z=np.concatenate(groups.pop(tag))
        if (np.diff(z[:,0])<0).any():z=z[np.argsort(z[:,0],kind='stable')]
        z[:,1:3]=(z[:,1:3]-center)*[111320*np.cos(np.deg2rad(center[1])),110574]
        m=lib.clean(z.ctypes.data,len(z))
        if m:clean[tag]=z[:m].copy() if m<len(z)*.9 else z[:m]
    return clean,dict(files=[dict(path=str(f),bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f in files],
        n_read=n,n_geotime=total,n_clean=sum(map(len,clean.values())),center=center.tolist())
def prepare():
    t0=time.perf_counter()
    CACHE.mkdir(exist_ok=True)
    manifest=[];inventory={};quality=[]
    for name,guild,pattern,native,intervals in PLAN:
        raw,inventory[name]=read(name,pattern)
        ids=list(raw)
        for dt in intervals:
            cohort=key(name,dt)
            # Dense sources support exact nominal sampling. Jittered collars allow 15% early fixes.
            frac=1. if name in ('MARA_HYENA','MPALA_BABOON') else .85
            tracks=[];counts=[]
            for b,(animal,z) in enumerate(raw.items()):
                buf=np.empty((len(z),12))
                m=lib.thin(z.ctypes.data,len(z),buf.ctypes.data,dt,b,frac)
                q=buf[:m].copy()
                counts.append(int(q[:,7].sum()))
                quality.append(dict(cohort=cohort,animal_id=animal,clean=len(z),thinned=m,valid=counts[-1],
                      full32=int(((np.arange(m)-q[:,6]>=32)&(q[:,7]>0)).sum())))
                q[:,6]+=sum(map(len,tracks))
                tracks.append(q)
                del buf
            a=np.concatenate(tracks)
            ns=sum(v>=40 for v in counts)
            status=('auxiliary' if ns==3 else 'ineligible') if name=='OKAVANGO_WILDDOG' else 'primary' if ns>=5 else 'ineligible'
            item=dict(cohort=cohort,source=name,guild=guild,dt=dt,native=dt in native,curve=len(intervals)>2,
                      n_raw=len(ids),n_eligible=ns,status=status,ids=ids,valid=counts,fixes=len(a))
            manifest.append(item)
            print(round(time.perf_counter()-t0,2),cohort,len(ids),ns,len(a),sum(counts),flush=True)
            np.save(CACHE/(cohort+'.npy'),a)
            del tracks,a
        del raw
    dump('input_inventory.json',inventory)
    dump('stage/manifest.json',manifest)
    pd.DataFrame(quality).to_csv(P/'eligibility.csv',index=False)
    pd.DataFrame(manifest).drop(columns=['ids','valid']).to_csv(P/'cohort_summary.csv',index=False)
    dump('stage/prepare_seconds.json',time.perf_counter()-t0)
if __name__=='__main__':
    if not RAW or not GNP:cli.error('Supply --raw-dir and --gorongosa')
    prepare()
