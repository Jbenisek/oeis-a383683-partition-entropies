// Independent nonnegative-integer replay. Standard C++17 + unsigned __int128.
// g++ -std=c++17 -O3 star_replay.cpp -o star_replay
// ./star_replay
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>
using namespace std;
using U=__uint128_t;
using Poly=vector<U>;
constexpr int N=9473;
void require(bool b){if(!b) throw runtime_error("integer or consistency check failed");}
struct Big {
    // 256 bits as two 128-bit limbs.
    U lo=0,hi=0;
    void add(Big v){
        lo+=v.lo;
        U u=v.hi+(lo<v.lo);
        require(u>=v.hi);
        hi+=u;
        require(hi>=u);
    }
    void madd(Big v,U b){
        if(!b)return;
        // split low part in half and use b in two 64-bit pieces
        const U M=uint64_t(-1);
        U x=v.lo&M,y=v.lo>>64,t=b&M,s=b>>64;
        U A=x*t,B=x*s,C=y*t,D=y*s;
        U mid=(A>>64)+(B&M)+(C&M);
        U h=(mid>>64)+(B>>64)+(C>>64)+D;
        U prod=v.hi*b;
        require(v.hi==0 || prod/b==v.hi);
        require(h+prod>=h);
        add({(mid<<64)|(A&M),h+prod});
    }
    string str()const{
        array<uint64_t,4> a{uint64_t(hi>>64),uint64_t(hi),uint64_t(lo>>64),uint64_t(lo)};
        string s;
        while(a[0]|a[1]|a[2]|a[3]){
            U r=0;
            for(auto &v:a){
                U w=(r<<64)|v;
                v=uint64_t(w/10);
                r=w%10;
            }
            s=char('0'+int(r))+s;
        }
        return s.empty()?"0":s;
    }
};
struct Group{int p,k; vector<int> q;};
const vector<Group> groups{
    {2,1,{163,157,151,149,139,137,131,127,113}},
    {3,1,{109,107,103,101,97,89,83,79,73,71,67}},
    {5,2,{61,59,53,47,43,41}},
    {7,2,{37,31,29,23}},
    {11,1,{19,17,13}}
};
// Use descending denomination choices (no dynamic-programming assumption).
struct Pure{vector<int> cost,loose;};
Pure powers(int p){
    vector<int> w;
    for(int j=p;j<=N;j*=p) w.push_back(j);
    int len=int(w.size())*(N/p)+1;
    Pure out;
    for(int u=0;u<len;u++){
        int r=u,cost=0;
        for(int j=int(w.size())-1;j>=1;--j){
            int v=(j+1)*(w[j]/p);
            cost+=w[j]*(r/v);
            r%=v;
        }
        cost+=r*p;
        out.cost.push_back(cost);
        out.loose.push_back(r);
    }
    return out;
}
struct Counter {
    using Terms=vector<pair<int,int>>;
    vector<vector<Terms>> leaf;
    Group g;
    U bound=1;
    explicit Counter(Group x):g(x){
        for(int q:g.q){
            auto a=powers(q);
            vector<vector<int>> h(g.k+1,vector<int>(N+1));
            for(size_t i=0;i<a.cost.size();i++)
                if(a.cost[i]<=N)
                    h[min(g.k,a.loose[i]/g.p)][a.cost[i]]++;
            vector<Terms> bins(g.k+1);
            for(int t=0;t<=g.k;t++)
                for(int i=0;i<=N;i++) if(h[t][i]) bins[t].emplace_back(i,h[t][i]);
            leaf.push_back(bins);
            require(bound<=~U(0)/a.cost.size());
            bound*=a.cost.size();
        }
        require(bound<=~U(0)/powers(g.p).cost.size());
    }
    Poly count(size_t i,const vector<int>&d,int budget){
        Poly out(budget+1);
        if(i==leaf.size()){
            for(int x:d)if(x<=budget)out[x]++;
            return out;
        }
        auto u=d;
        for(int t=0;t<=g.k;t++){
            if(t){
                size_t step=g.q[i];
                // Include 0,..,t allowed substitutions via t successive 0/1 updates.
                for(size_t j=u.size();j-->step;)u[j]=min(u[j],u[j-step]);
            }
            const auto &terms=leaf[i][t];
            if(terms.empty()||terms.front().first>budget)continue;
            Poly child=count(i+1,u,budget-terms.front().first);
            for(const auto &[shift,ways]:terms){
                if(shift>budget)break;
                for(int j=0;j<=budget-shift;j++)out[shift+j]+=child[j]*ways;
            }
        }
        return out;
    }
};
int main(){
    vector<bool> remaining(N+1,true);
    for(int i=2;i*i<=N;i++)if(remaining[i])
        for(int j=i*i;j<=N;j+=i)remaining[j]=false;
    vector<Big> row(N+1);
    row[0].lo=1;
    for(auto &g:groups){
        require(remaining[g.p]);
        remaining[g.p]=false;
        for(int q:g.q){
            require(remaining[q]);
            remaining[q]=false;
        }
        Counter t(g);
        Poly factor=t.count(0,powers(g.p).cost,N);
        vector<Big> next(N+1);
        for(int i=0;i<=N;i++)if(factor[i])
            for(int j=0;j<=N-i;j++)
                next[i+j].madd(row[j],factor[i]);
        row.swap(next);
        cout<<"Completed center "<<g.p<<endl;
    }
    for(int q=2;q<=N;q++)if(remaining[q]){
        require(q*q>N);
        for(int i=q;i<=N;i++)row[i].add(row[i-q]);
    }
    for(int i=1;i<=N;i++)row[i].add(row[i-1]);
    for(int n:{160,1000,5000,9473})cout<<n<<" "<<row[n].str()<<endl;
    require(row.back().str()=="91170827849211683833211229411672567306939820810781840424");
    cout<<"PASS"<<endl;
}
