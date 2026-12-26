"""Distinct partition entropies: prime power restriction. Python 3.10+, no dependencies.
N=20000. All table entries are exact integers. Decimal displays are not proofs.
"""
from math import isqrt, pi, sqrt, log
from fractions import Fraction as F
from collections import Counter

def check(test):
    if not test:
        raise ArithmeticError("verification failed")

def primes(N):
    return [p for p in range(2,N+1) if all(p%q for q in range(2,isqrt(p)+1))]

def costs(p,N):
    moves=[]
    v=p
    while v<=N:
        moves.append(((len(moves)+1)*(v//p),v))
        v*=p
    L=len(moves)*(N//p)
    best=[0]+[N+1]*L
    for w,c in moves:
        for b in range(w,L+1):
            best[b]=min(best[b],best[b-w]+c)
    hist=Counter()
    for b,opt in enumerate(best):
        r=b
        cost=0
        for w,c in reversed(moves):
            q,r=divmod(r,w)
            cost+=c*q
        check(r==0 and opt==min(cost,N+1))
        if opt<=N:
            hist[opt]+=1
    return hist

def restricted(N):
    P=primes(N)
    a=[1]*(N+1)
    small=[p for p in P if p**3<=N]
    for p in small:
        v=costs(p,N)
        # Digit base larger than every coefficient in this entire convolution.
        upper=max(a)*sum(v.values())
        width=(upper.bit_length()+7)//8
        def encode(u):
            return int.from_bytes(b''.join(i.to_bytes(width,"little") for i in u),"little")
        prod=encode(a)*encode(v.get(i,0) for i in range(N+1))
        b=prod.to_bytes((2*N+1)*width,"little")
        a=[int.from_bytes(b[i:i+width],"little") for i in range(0,(N+1)*width,width)]
    for p in P[len(small):]:
        for i in range(p,N+1):
            a[i]+=a[i-p]
        for i in range(N,p*p-1,-1):
            a[i]+=a[i-p*p]
    return a

def direct(n):
    # No exponent encoding. Actual exact products, padded by ones.
    a=[{1} for _ in range(n+1)]
    for p in primes(n):
        v=p
        while v<=n:
            power=v**v
            for j in range(v,n+1):
                a[j].update(x*power for x in a[j-v])
            v*=p
    return list(map(len,a))

def log_lower(n):
    def series(q):
        y=(q-1)/(q+1)
        return 2*sum(y**j/j for j in range(1,61,2))
    k=n.bit_length()-1
    return k*series(F(2))+series(F(n,1<<k))

def pi_upper():
    # Machin: 16 atan(1/5) - 4 atan(1/239), alternating bounds
    def part(q,n):
        return sum(F((-1)**i,q**(2*i+1)*(2*i+1)) for i in range(n))
    return 16*part(5,11)-4*part(239,4)

if __name__=="__main__":
    a=restricted(20000)
    check(a[:46]==direct(45))
    print("Exact product enumeration through 45 and greedy/knapsack tables agree.")
    for n in [100,154,160,1000,5000,10000,14373,20000]:
        approx=log(a[n])/(2*pi*sqrt(n/(3*log(n))))
        print(n,a[n],format(approx,'.12f'))
    n=14373
    threshold=F(108524642,100000000)
    check(3*log_lower(n)*log_lower(a[n])**2>4*n*pi_upper()**2*threshold**2)
    print("PASS: rigorous lower certificate ratio > 1.08524642 at n=14373")
