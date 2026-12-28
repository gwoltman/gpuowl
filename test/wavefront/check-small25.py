#!/usr/bin/env python3
"""Exercise PRPLL's actual small-field tables and arithmetic on the CPU.

Run python3 check-small25.py /path/to/prpll-source in a writable directory.
Requires GCC with __int128 and the undefined-behavior sanitizer.
"""
import subprocess as sp
from pathlib import Path
import sys, os, tempfile
src=Path(sys.argv[1]).resolve()/'src'
def part(file,key,stop):
    text=(src/file).read_text(encoding='utf-8')
    i=text.index(key)
    j=text.index(stop,i)
    return text[i:j]+'\n'
pre=r'''#include <bits/stdc++.h>
using namespace std;
using u32=uint32_t;using i32=int32_t;using u64=uint64_t;using i64=int64_t;using i128=__int128;
#define QR25 1
#define NTT_GF31 1
#define __device__
#define __forceinline__ inline
using GF31=struct Meta {u32 x,y;};
using TrigGF31=const GF31*;
struct int2 { int x,y; };
int2 make_int2(int x,int y){return int2{x,y};}
GF31 U2(u32 a,u32 b){return {a,b};}
int __mulhi(int a,int b){return (i64(a)*b)>>32;}
#define TFLOAD(p) (*(p))
'''
main=r'''using namespace Small25;
int p=145158329;
constexpr int n=3145728;
u32 wordof(int line,int x){int z=1024*x+line%1024;return 2*(z+524288*((line%3+3-z%3)*2%3));}


template<int Q> void wave(int2* a,const GF31* tr,bool post){
 int2 b[512];
 for(int h=1;h<=64;h*=8){
  for(int t=0;t<64;t++){
   int2 u[8];GF31 c[7];
   for(int i=0;i<7;i++)c[i]=tr[64*i+(t&~(h-1))];
   for(int i=0;i<8;i++)u[i]=a[t+64*i];
   qfft8<Q>(u,c,h,post);
   for(int i=0;i<8;i++){
    assert(abs(i64(u[i].x))<(1ll<<31)&&abs(i64(u[i].y))<(1ll<<31));
    b[(t/h)*h*8+t%h+i*h]=u[i];
   }
  }
  memcpy(a,b,sizeof(b));
 }
}
GF31 bcoef(const GF31* t,int j,bool fw){
 int l=j/512,x=j%512,w=wordof(l,x);
 const u64 rem=p%n;

 auto c=[rem](u32 i){return (i*rem+n-1)/n;};
 auto cf=[&](u32 i){return (n-i*rem%n)%n;};
 u32 y=l%1024,g=l%3,x0=x*1024;
 u32 X=2*(x0+524288*((g+3-x0%3)*2%3));
 u32 Y=2*(y+524288*((3-y%3)*2%3));
 assert((X+Y)%n==w);
 bool wrap=(c(X)+c(Y)>c(X+Y)),big=c(w+1)>c(w);
 assert(wrap==(cf(X)+cf(Y)>cf(w)));
 auto b=qrescale(t,x,l,(u32(wrap)<<21)|(u32(big)*0x400400u),fw);
 auto coeff=[&](u32 i){
   u64 wt=power(Small25::g,cf(i));
   u64 f=power(R,3);
   u64 inv=4ull*power(((1ull<<61)-1)%q*(2*n)%q,q-2)%q;
   return int(fw?wt*f%q:power(wt,q-2)*inv%q);
 };
 int2 a={coeff(w),coeff(w+1)},r=qpick<DQ0>(b);
 u64 d=power(Small25::g,cf(Y));int z=int((fw?d:power(d,q-2))*R%q);
 if((a.x-rdq<DQ0>((long long)r.x*z))%DQ0||(a.y-rdq<DQ0>((long long)r.y*z))%DQ0){
  cerr<<"bad axes x="<<x<<" l="<<l<<" "<<w<<" fwd="<<fw<<" wrap="<<wrap<<" big="<<big<<" "<<a.x<<" "<<r.x<<" "<<a.y<<" "<<r.y<<"\n";
  abort();
 }
 return b;
}
int main(int argc,char** argv){
 if(argc==2)p=atoi(argv[1]);
 if(p<144967297||p>146000000)return 2;
 cerr<<"p "<<p<<" mode "<<QR25<<"\n";
 constexpr int L=n/2;
 auto tab=tables(true,p);const GF31* tr=(const GF31*)tab.data();
 vector<i64> d(n); vector<i128> want(n);
 vector<int> entries;
 mt19937_64 rr(p);
 for(int i=0;i<2512;++i){
  u32 w=i<12?i/2+(i%2? n-6:0):rr()%n;
  if(!d[w])entries.push_back(w);
  d[w]=i64(rr()&((1ull<<47)-1))-(1ll<<46);
 }
 auto ce=[](int i){return (i64(i)*p+n-1)/n;};
 for(int j:entries) for(int k:entries){
  int m=ce(j)+ce(k)-ce(j+k);assert(m==0||m==1);
  want[(j+k)%n]+=i128(d[j])*d[k]*(1+m);
 }
 vector<GF31> a(L);
 for(int l=0;l<3072;l++)for(int x=0;x<512;x++){
  int w=wordof(l,x),j=l*512+x;
  const u64 rem=p%n;
  auto ce2=[rem](u32 i){return (i*rem+n-1)/n;};
  u32 x0=x*1024,y=l%1024,g=l%3;
  u32 X=2*(x0+524288*((g+3-x0%3)*2%3));
  u32 Y=2*(y+524288*((3-y%3)*2%3));
  u32 mask=(u32(ce2(X)+ce2(Y)>ce2(X+Y))<<21)|(u32(ce2(w+1)>ce2(w))*0x400400u);
  a[j]=qformFull(tr,x,l,mask,d[w],d[w+1]);
  auto gold=qform(d[w],d[w+1],bcoef(tr,j,true));
  assert(((i64)(int)a[j].x-(int)gold.x)%DQ0==0 && ((i64)(int)a[j].y-(int)gold.y)%DQ0==0);
 }
 auto waves=[&](vector<GF31>& data,bool post=false){
  for(int i=0;i<3072;i++){
   int2 f[512];
   for(int j=0;j<512;j++){f[j]=qpick<DQ0>(data[i*512+j]);}
   wave<DQ0>(f,tr,post);
   for(int j=0;j<512;j++)data[i*512+j]=qpack(f[j]);
  }
 };
 vector<GF31> b(L);
 auto mid=[&](bool inv){
  for(int y=0;y<512;y++)for(int x=0;x<512;x++){
   GF31 u[6];
   int z[6];
   for(int j=0;j<6;j++){int l=y+(j&1)*512;int r=(j/2+3-l%3)%3;
    z[j]=(l+1024*r)*512+x;u[j]=inv?b[(j*512+x)*512+y]:a[z[j]];}
   runQMiddle(u,x,y,tr,inv);
   for(int j=0;j<6;j++)if(inv)a[z[j]]=u[j];else b[(j*512+x)*512+y]=u[j];
  }
 };
 waves(a);mid(false);waves(b);
 cerr<<"forward done\n";
 for(int row=0;row<3;row++)for(int x=0;x<512;x++)for(int side=0;side<2;side++)for(int y=0;y<64;y++){
  int j=(x==0?512*side:side?1024-x:x)+1024*y;
  GF31 w=tr[4096+(row*513+x)*128+side*64+y];
  int2 f[8];int idx[8];
  for(int i=0;i<8;i++){
   int k=j+1024*64*(i%4);
   if(i>=4) k=k?524288-k:262144;
   idx[i]=row*524288+(k%1024)*512+(k>>10);
   f[i]=qpick<DQ0>(b[idx[i]]);
  }

  qtrunk<DQ0>(f,qpick<DQ0>(w),j==0);

  for(int i=0;i<8;i++)b[idx[i]]=qpack(f[i]);
 }
 waves(b,true);mid(true);waves(a);
 size_t bad=0;
 for(int l=0;l<3072;l++)for(int x=0;x<512;x++){
  int w=wordof(l,x),j=l*512+x;
  auto lft=qpick<DQ0>(a[j]),s=qpick<DQ0>(bcoef(tr,j,false));
  constexpr i64 P=(1ll<<61)-1;
  for(int k=0;k<2;k++){
    i128 z=want[w+k];
    i64 r=(i64)((z%P+P)%P);
    if(r<=7&&(rr()&1))r+=P;
    i64 u=qlift(k?lft.x:lft.y,k?s.y:s.x,r);
    if((u-(z-r)/P)%DQ0){
      if(bad++<4)cerr<<w<<" "<<u<<" "<<(i64)(((z-r)/P)%DQ0)<<"\n";
    }
  }
 }
 cerr<<"full-length sparse square bad digits "<<bad<<" of "<<n<<"\n";
 return bad!=0;
}
'''
units = [
    pre,
    part('Gpu.cpp','namespace Small25 {','Gpu::Gpu(GpuCommon'),
    part('cl/math.cl','#define DQ0 39845887','#endif'),
    part('cl/fftbase.cl','template<int Q> DUAL_FN void qfft8','DUAL_FN void qFFT('),
    part('cl/fft-middle.cl','template<int Q> DUAL_FN void qthree','#endif'),
    part('cl/tailsquare.cl','template<int Q> DUAL_FN void qpair','DUAL_FN void qtail'),
    part('cl/carryfused.cl','#define DU_OFF','DUAL_FN H7Parts qcoefficient'),
    main,
]
with tempfile.TemporaryDirectory(dir=Path.cwd()) as path:
    d=Path(path)
    cpp=d/'test.cpp'
    cpp.write_text('\n'.join(units),encoding='utf-8')
    bin=d/'check'
    env=os.environ.copy()
    env.update(TMPDIR=str(d),TMP=str(d),TEMP=str(d))
    sp.run(['g++','-std=c++20','-O2','-fno-strict-aliasing','-fsanitize=undefined',
            '-fno-sanitize-recover=all',str(cpp),'-o',str(bin)],env=env,check=True)
    for p in (144967301,145158329,145999999,146000000):
        sp.run([str(bin),str(p)],env=env,check=True)
print("All four sparse squares and all axis weights passed.")
