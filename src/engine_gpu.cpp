#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <unordered_map>
using namespace std;
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
struct Fix {double t,x,y,temp;};
struct Row {Fix r;double d,h,start,valid,r4,v4,id,dt;};
using Key=uint64_t;
Key cell(double x,double y,double L){
    return (Key(uint32_t(int(floor(x/L))))<<32)|uint32_t(int(floor(y/L)));
}
EXPORT int clean(Fix* a,int n) {
    int m=0;
    for(int i=0;i<n;i++) {
        if(m) {
            auto p=a[m-1]; double dt=a[i].t-p.t;
            if(dt<=0 || hypot(a[i].x-p.x,a[i].y-p.y)>25*dt)continue;
        }
        a[m++]=a[i];
    }
    return m;
}
EXPORT int thin(Fix* a,int n,Row* b,int dt,int id,double frac) {
    int m=0, start=0;
    for(int i=0;i<n;i++){
        Fix r=a[i];
        double gap=m?r.t-b[m-1].r.t:0;
        if(m && gap<frac*dt)continue;
        if(gap>2.5*dt)start=m;
        Row &z=b[m]; z={r,0,0,double(start),0,0,0,double(id),gap};
        if(m>start){
            double x=r.x-b[m-1].r.x,y=r.y-b[m-1].r.y;
            z.d=hypot(x,y); z.h=z.d?atan2(y,x):0;
            if(m-start>=4) {
                double path=z.d+b[m-1].d+b[m-2].d+b[m-3].d;
                auto q=b[m-4].r;
                z.r4=path?hypot(r.x-q.x,r.y-q.y)/path:0;
                z.v4=path/(r.t-q.t);
            }
            if(m-start>=5 && gap>=.85*dt && gap<=1.15*dt && z.d<=25*gap)
                b[m-1].valid=1;
        }
        ++m;
    }
    return m;
}
Key draw(Key& s){
    s+=0x9e3779b97f4a7c15ULL;Key v=s;
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;v=(v^(v>>27))*0x94d049bb133111ebULL;
    return v^(v>>31);
}
using Visits=unordered_map<Key,vector<int>>;
EXPORT int build(const Row *a,int n,int N,int dt,const int *fit,const int *idx,int m,double L,double D,
                 float* X,float* Z,float* S, int *trace){
    vector<Visits> visits(N);
    unordered_map<Key,double> pop;
    vector<int> pool;
    int nt=0;
    for(int b=0;b<N;b++)nt+=fit[b];
    if(nt<2)return -1;
    for(int j=0;j<n;j++){
        const Row& z=a[j]; int b=int(z.id);
        visits[b][cell(z.r.x,z.r.y,L)].push_back(int(z.r.t));
        if(fit[b] && z.valid)pool.push_back(j);
    }
    if(pool.empty() || none_of(pool.begin(),pool.end(),[&](int j){
        return a[j].id!=a[pool.front()].id;
    }))return -2;
    for(int b=0;b<N;b++)if(fit[b])
        for(auto &p:visits[b])pop[p.first]+=log1p(double(p.second.size()));
    // Caller supplies zeroed X, Z and S. Each iteration owns its output slice.
    const auto& history=visits;
    const auto& population=pop;
    int invalid=0;
    #pragma omp parallel for schedule(static) reduction(|:invalid)
    for(int k=0;k<m;k++){
        int i=idx[k];
        if(i<0 || i>=n-1){invalid|=1;continue;}
        auto z=a[i]; int b=int(z.id), start=int(z.start);
        if(!z.valid || i-start<4 || a[i+1].id!=b){invalid|=1;continue;}
        double ca=cos(z.h),sa=sin(z.h),phase=fmod(z.r.t,86400.)*6.283185307179586/86400.;
        double cut=min(z.r.t-max(21600,dt*12),a[start].r.t);
        auto density=[&](Key key,float& habit,float& soc){
            auto pos=history[b].find(key); double own=0;habit=0;
            if(pos!=history[b].end()){
                const auto &v=pos->second;
                habit=float(log1p(double(lower_bound(v.begin(),v.end(),cut)-v.begin()))/5.);
                own=log1p(double(v.size()));
            }
            auto p=population.find(key);
            soc=float(max(0.,(p==population.end()?0.:p->second)-fit[b]*own)/(nt-fit[b]));
        };
        for(int u=0;u<32;u++){
            int j=i-31+u;
            if(j<=start)continue;
            auto q=a[j]; float* v=S+(size_t(k)*32+u)*14;
            double dx=q.r.x-z.r.x,dy=q.r.y-z.r.y;
            v[0]=float(min(5.,q.d/D)); v[1]=float(log1p(q.d/D));
            v[2]=float(q.dt/dt);v[3]=float(log1p(q.d/q.dt*dt/D));
            if(q.d && z.d){v[4]=float(cos(q.h-z.h));v[5]=float(sin(q.h-z.h));}
            if(q.d && j>start+1 && a[j-1].d){
                v[6]=float(cos(q.h-a[j-1].h));v[7]=float(sin(q.h-a[j-1].h));
            }
            v[8]=float(asinh((dx*ca+dy*sa)/D)/3.);
            v[9]=float(asinh((dy*ca-dx*sa)/D)/3.);
            density(cell(q.r.x,q.r.y,L),v[10],v[11]);
            v[12]=float(log1p((z.r.t-q.r.t)/dt)/4);v[13]=1;
        }
        float* g=Z+size_t(k)*6;
        g[0]=1;g[1]=float(log1p(z.v4*dt/D));g[2]=float(z.r4);
        g[3]=S[(size_t(k)*32+31)*14+10];g[4]=float(sin(phase));g[5]=float(cos(phase));
        Key seed=Key(z.r.t)*7919ULL+Key(b)*1000000007ULL+dt*37+20261227;
        for(int l=0;l<11;l++){
            int p=i;
            if(l){
                do{p=pool[draw(seed)%pool.size()];}while(a[p].id==b);
                if(!fit[int(a[p].id)] || !a[p].valid){invalid|=2;continue;}
                trace[size_t(k)*10+l-1]=p;
            }
            auto e=a[p+1]; double turn=e.h-a[p].h;
            double x=l?z.r.x+e.d*cos(z.h+turn):e.r.x;
            double y=l?z.r.y+e.d*sin(z.h+turn):e.r.y;
            float* f=X+(size_t(k)*11+l)*8;
            f[0]=float(min(5.,e.d/D)); f[1]=float(log1p(e.d/D));
            f[2]=e.d&&z.d?float(cos(turn)):0;
            f[3]=float(f[1]*log1p(z.d*dt/(D*z.dt)));
            f[4]=f[1]*g[5];f[5]=f[2]*g[5];
            density(cell(x,y,L),f[6],f[7]);
        }
    }
    return invalid & 1 ? -3 : invalid ? -4 : 0;
}
