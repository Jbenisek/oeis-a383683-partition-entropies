"""Mixed-prime lower certificate. Python 3.10+, standard library only.
Counts signatures, not descriptions. Run without arguments for the full replay.
"""
from fractions import Fraction as F
from math import log, pi, sqrt
from prime_power_floor import primes, check, pi_upper, log_lower

# Center, maximum number of substitutions per leaf, leaves.
G = [(2,1,[113,127,131,137,139,149,151,157,163]),
     (3,1,[67,71,73,79,83,89,97,101,103,107,109]),
     (5,2,[41,43,47,53,59,61]),
     (7,2,[23,29,31,37]),
     (11,1,[13,17,19])]

def pure(p,n):
    # Minimum actual mass for a normalized exponent. No greedy assumption.
    moves=[]
    j=p
    while j<=n:
        moves.append(((len(moves)+1)*(j//p),j))
        j*=p
    d=[0]+[n+1]*(len(moves)*(n//p))
    for w,m in moves:
        for i in range(w,len(d)):
            d[i]=min(d[i],d[i-w]+m)
    return d

def hist(d,n):
    a=[0]*(n+1)
    for v in d:
        if v<=n:
            a[v]+=1
    return a

def mul(a,b):
    # Positive convolution by Kronecker substitution. No digit carries.
    check(len(a)==len(b) and min(a)>=0 and min(b)>=0)
    size=len(a)
    width=max(1,(min(max(a)*sum(b),max(b)*sum(a)).bit_length()+7)//8)
    def enc(x):
        return int.from_bytes(b''.join(i.to_bytes(width,'little') for i in x),'little')
    prod=enc(a)*enc(b)
    s=prod.to_bytes((2*size-1)*width,'little')
    return [int.from_bytes(s[j:j+width],'little') for j in range(0,size*width,width)]

def div(a,m):
    for i in range(m,len(a)):
        a[i]+=a[i-m]

def leaf(q,p,k,n):
    # Level j = how many groups of p loose q's we allow.
    d=pure(q,n)
    bins=[[0]*(n+1) for _ in range(k+1)]
    for u,c in enumerate(d):
        if c>n:
            continue
        j=0
        while j<k and u>=(j+1)*p and d[u-(j+1)*p]==c-(j+1)*p*q:
            j+=1
        bins[j][c]+=1
    return bins

def star(p,k,Q,n):
    check(k in (1,2) and all(q>p and k*p<2*q for q in Q))
    Q=[q for q in Q if q<=n]
    fast={q for q in Q if q**3>n}
    slow={q:leaf(q,p,k,n) for q in Q if q not in fast}
    check(not (fast and slow)) # examples keep the two methods separate
    def solve(i,d):
        if i==len(Q):
            return hist(d,n)
        q=Q[i]
        # Each capacity choice contributes a distinct class of leaf signatures.
        rows=[solve(i+1,d)]
        e=d
        for j in range(1,k+1):
            r=j*q
            # At most j uses, cumulative over j.
            e=e[:r]+[min(x,y) for x,y in zip(e[r:],d)]
            rows.append(solve(i+1,e))
        if q in slow:
            return list(map(sum,zip(*(mul(a,b) for a,b in zip(rows,slow[q])))))
        # Fast numerator: common (1-x^q)(1-x^(q^2)) postponed.
        a=rows[0].copy()
        for j in range(1,k+1):
            shift=j*p*q
            for u in range(n+1-shift):
                a[u+shift]+=rows[j][u]-rows[j-1][u]
        for u in range(n+1-2*q*q):
            a[u+2*q*q]-=rows[-1][u]
        return a
    a=solve(0,pure(p,n))
    for q in sorted(fast):
        div(a,q)
        div(a,q*q)
    check(min(a)>=0)
    return a

def tally(groups,n):
    used=set()
    P=primes(n)
    a=[1]*(n+1)
    for p,k,Q in groups:
        check(len({p,*Q})==1+len(Q) and not used.intersection({p,*Q}))
        used.update({p,*Q})
        if p<=n:
            a=mul(a,star(p,k,Q,n))
    check({p for p in used if p<=n}<=set(P))
    for p in P:
        if p in used:
            continue
        if p**3<=n:
            a=mul(a,hist(pure(p,n),n))
        else:
            div(a,p)
            for i in range(n,p*p-1,-1):
                a[i]+=a[i-p*p]
    return a

def ratio(i,v):
    return log(v)/(2*pi*sqrt(i/(3*log(i))))

def direct(n):
    # Every partition up to n via integer products, allowing ones as padding.
    v=[{1} for _ in range(n+1)]
    for j in range(2,n+1):
        for u in range(j,n+1):
            v[u].update(w*j**j for w in v[u-j])
    return list(map(len,v))

def main():
    from prime_power_floor import restricted
    n=9473
    exact=direct(42)
    # Toy stars cover small primes, comparing against unrestricted products.
    for sample in [[(2,1,[3])],[(2,2,[3])],[(2,1,[5,7])]]:
        for j,t in enumerate(tally(sample,42)):
            check(t<=exact[j])
    a=tally(G,n)
    b=restricted(n)
    check(all(v>=w for v,w in zip(a,b)))
    check(all(v<=w for v,w in zip(a,exact)))
    check(a[160]==182294600)
    check(a[1000]==88938543374520763015)
    check(a[5000]==1008291560174232933008825962456853033466128)
    check(a[n]==91170827849211683833211229411672567306939820810781840424)
    print("Checks through 42 vs all integer products; through 9473 vs prime powers: PASS")
    for t in (160,1000,5000,9473):
        print(t,a[t],format(ratio(t,a[t]),'.12f'))
    print("Prime powers at 9473:",b[n],"factor",format(a[n]/b[n],'.9f'))
    target=F(11042996225,10**10)
    check(3*log_lower(n)*log_lower(a[n])**2 > 4*n*(pi_upper()*target)**2)
    print("PASS: ratio > 1.1042996225 by rational arithmetic at n=9473")
if __name__=="__main__":
    main()
