#!/usr/bin/env python3
"""Integer range checks for the 512 x 6 x 512 small field.

The floating estimate is still checked at run time. These bounds check
the integer arithmetic, independent of the observed floating error.
"""
from math import isqrt
import random
import itertools

Q=39845887
P=2**61-1
R=2**32
N=3<<20

def check(ok,msg):
    if not ok: raise ArithmeticError(msg)

peaks={}
def narrow(x,where):
    check(0<=x<2**31,(where,x))
    peaks["signed32"]=max(peaks.get("signed32",0),x)
    return x

def wide(x,where):
    check(0<=x<2**63,(where,x))
    peaks["signed64"]=max(peaks.get("signed64",0),x)
    return x

def reduce(x):
    # The signed correction limb has magnitude at most R/2.
    wide(x,"Montgomery input")
    return narrow((x+Q*(R//2))//R,"Montgomery output")

def center(x):
    # Exhaust the linear sections of floor(108*(x+Q//2)/R).
    narrow(x+Q//2,"center add")
    a=(-x+Q//2)*108//R
    b=( x+Q//2)*108//R
    out=0
    for k in range(a,b+1):
        lo=max(-x,(k*R+107)//108-Q//2)
        hi=min(x,((k+1)*R-1)//108-Q//2)
        narrow(abs(k*Q),"center product")
        out=max(out,abs(lo-k*Q),abs(hi-k*Q))
    return narrow(out,"center output")

def mul(a,b):
    return reduce(2*a*b)

def sq(a):
    narrow(2*a,"square add")
    return reduce(2*a*a)

def fft(a,first=True):
    # For every complex butterfly, bound each real component.
    for stage in [1,8,64]:
        v=[a]*8
        for w in [4,2,1]:
            for j in range(8):
                if j&w:continue
                t=narrow(v[j]+v[j+w],"butterfly")
                v[j]=t
                v[j+w]=reduce(narrow(2*t,"eighth-root add")*21549) if w==4 and j%2 else t
        if stage!=64:
            c=center(v[0]) if first or stage==8 else v[0]
            a=max(c,mul(max(v[1:]),Q//2))
        else:
            a=max(v)
    return a

def root():
    # Direct, high/low factorization, DWT factor and adjacent half.
    raw=Q//2
    z=mul(raw,raw)
    y=max(raw,z,reduce(z*raw))
    return max(y,mul(y,raw))

def triple(a):
    t=narrow(2*a,"ternary difference")
    return narrow(max(3*a,t+reduce(t*9938402)),"ternary output")

def mid_in(a):
    t=triple(mul(a,root()))
    return max(center(2*t),mul(narrow(2*t,"row difference"),Q//2))

def mid_out(a):
    t=narrow(a+mul(a,Q//2),"inverse row")
    return mul(triple(t),root())

def tail(a):
    t=max(Q//2,mul(Q//2,Q//2))
    t=max(t,reduce(2*t*21549))
    d=sq(narrow(2*a,"pair difference"))
    z=sq(a)
    e=mul(d,narrow(t+2097125,"tail bias"))
    return narrow(z+e,"pair output")

def arithmetic():
    peaks.clear()
    # The input digit and reconstructed digit are both below 2^48.
    a=reduce(reduce(2**48)*(2*Q))
    x=fft(a,False)
    y=mid_in(x)
    h=fft(y,False)
    t=tail(h)
    k=fft(t,True)
    z=mid_out(k)
    c=fft(z,False)
    r=reduce(c*2*Q+(R-1)*18000834+((P+7)>>32)*17212087)
    # The float correction is sign-extended from 22 bits.
    u=wide(Q*2**21+r,"absolute CRT quotient")
    C=wide((u<<15)+2**20,"absolute carry")
    D=wide(P+7+u+C,"signed pair sum")
    check(((D+2**46)>>46)<2**20,"spill")
    check((D>>32)+2**15<2**31,"high-word rounding")
    check(2**46+2**20<2**48,"next digit")
    print("R2","component bounds",a,x,y,h,t,k,z,c,r,"peaks",peaks)

def roots():
    check(all(Q%k for k in range(2,isqrt(Q)+1)),"composite field")
    check((Q*(-Q-2))%R==1,"bad Montgomery inverse")
    check(Q%4==3 and (Q+1)%(1<<19)==0,"norm-one subgroup")
    z=(31402802,28623562)
    check((z[0]**2+z[1]**2)%Q==1,"unit norm")
    for i in range(17):
        a,b=z
        z=((a*a-b*b)%Q,2*a*b%Q)
    check(z==(0,1),"root order")
    check(pow(1036246,3,Q)==1,"ternary order")
    check(pow(13192195,N,Q)==2,"weight")
    check(pow(2*N*P,-1,Q)==31200381,"inverse")
    check((-R*pow(P,-1,Q))%Q==18000834,"CRT low limb")
    check((-R*R*pow(P,-1,Q))%Q==17212087,"CRT high limb")
    check((R//4+2097125)%Q==0,"tail scaling")
    check(144967297//N==146000000//N==46,"word lengths")
    print("field, roots, CRT constants and digit sizes passed")


L=2**32;M=L-1
def check_limb_products():
 X,H,S,T=L-1,1<<30,(1<<30)-1,(1<<31)-1
 D0=X*S+H*2*T
 C0=X*T+H*4*S
 D=D0+2*(C0>>32)+X*S+H*T
 C=X+X*T+H*2*S
 Z=D+(C>>31)+(T<<30)
 assert max(D0,C0,D,C,Z)<L**2 and (2*P+14)>>32<=H and (P+7)>>32<=H//2
 def part(a,b,d,c):
  h,x=divmod(a,L);t,s=divmod(b,2**30)
  return d+x*s+h*2*t,c+x*t+h*4*s
 def test(x,y,b,g):
  d,c=part(x+y,b,0,0)
  assert d<=D0 and c<=C0
  for a,k,r in [(y,(-b-g)%P,x*b-y*g),(x,(g-b)%P,x*g+y*b)]:
   u,v=part(a,k,d+2*(c>>32),c&M)
   z=u+(v>>31)+((v&T)<<30)
   assert u<=D and v<=C and z<=Z
   w=(z&P)+(z>>61)
   assert w<=P+7 and (w-r)%P==0
 vals=[0,1,P,P+7,P-1,L-1,L,2*L-1,2**60-1,P-L,S]
 for x,y,b,g in itertools.product(vals,repeat=4):test(x,y,b%P,g%P)
 r=random.Random(131)
 for _ in range(80000):test(r.randrange(P+8),r.randrange(P+8),r.randrange(P),r.randrange(P))
 print('Unsigned 32x30 multiplication and exact upper bounds verified',L*L-Z)

def check_pair_carries():
 from itertools import product
 from random import Random
 P=2**61-1; Q=39845887
 T=Q*2**21+2**31
 C=(T<<15)+(1<<20)
 D=P+7+T+C
 assert D<2**63-(1<<48) and ((D+2**46)>>46)<2**20
 assert (D>>32)+2**15<2**31
 # The bound on D uses the signed 22-bit lift range. Test corner values and random samples.
 count=0
 def low(x,n):return (x+2**(n-1))%2**n-2**(n-1)
 def run(n,d,a,b,t,u,c):
  x=a-t
  y=b-u+(t<<(61-n))
  assert abs(y)<=D and abs(x+c)<=D
  def split(z,n):
   b=low(z,n);s=low(z>>32,n-32)
   assert (z%2**32)+(s<<32)==b
   h=(z>>32)+(1<<(n-33))
   assert h in range(-2**31,2**31)
   w=h>>(n-32)
   assert b+(w<<n)==z and w in range(-2**20,2**20)
   return b,w
  m,r=split(y,d)
  k=(u<<(61-d))+r
  j,v=split(x+c,n)
  assert abs(k)<=C and abs(v+m)<2**47
  assert a+t*P+c+((b+u*P)<<n)==j+((m+v+(k<<d))<<n)
 for values in product([46,47],[46,47],[0,1,P,P+7],[0,1,P,P+7],[-T,-1,0,1,T],[-T,-1,0,1,T],[-C,-1,0,1,C]):
  run(*values);count+=1
 rng=Random(149)
 for _ in range(100000):
  run(rng.randrange(46,48),rng.randrange(46,48),rng.randrange(P+8),rng.randrange(P+8),rng.randrange(-T,T+1),rng.randrange(-T,T+1),rng.randrange(-C,C+1));count+=1
 print(count,"signed q25 pair and carry checks",D,C)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    roots()
    arithmetic()
    check_limb_products()
    check_pair_carries()
