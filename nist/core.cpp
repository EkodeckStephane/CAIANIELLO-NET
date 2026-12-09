#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <array>
// Independent implementation of the integer statistics of SP 800-22, fixed n=1,000,000.
extern "C" void stats(const uint8_t* b,int n,int* rankbins,int* longbins,int* lc,int* nonover,int* over,int* seq16,int* excursions,int* visits,int* cycles,double* universal){
 for(int k=0;k<n/1024;k++){
  uint32_t rows[32]={};for(int i=0;i<32;i++)for(int j=0;j<32;j++)rows[i]=(rows[i]<<1)|b[k*1024+i*32+j];
  int r=0;for(int c=31;c>=0;c--){int p=r;while(p<32&&!(rows[p]&(1u<<c)))p++;if(p==32)continue;std::swap(rows[p],rows[r]);for(int i=r+1;i<32;i++)if(rows[i]&(1u<<c))rows[i]^=rows[r];r++;}rankbins[std::min(2,32-r)]++;
 }
 for(int k=0;k<n/10000;k++){int run=0,best=0;for(int i=0;i<10000;i++){run=b[k*10000+i]?run+1:0;best=std::max(run,best);}longbins[std::clamp(best-10,0,6)]++;}
 for(int k=0;k<n/500;k++){
  std::array<uint64_t,8>C{},B{},H{},T{};C[0]=B[0]=1;int L=0,last=-1;
  for(int i=0;i<500;i++){
   for(int j=7;j>0;j--)H[j]=(H[j]<<1)|(H[j-1]>>63);H[0]=(H[0]<<1)|b[k*500+i];
   int d=0;for(int j=0;j<8;j++)d^=__builtin_parityll(C[j]&H[j]);
   if(d){T=C;int shift=i-last,w=shift/64,s=shift%64;for(int j=0;j<8-w;j++){C[j+w]^=B[j]<<s;if(s&&j+w+1<8)C[j+w+1]^=B[j]>>(64-s);}if(2*L<=i){L=i+1-L;last=i;B=T;}}
  }lc[std::clamp(L-247,0,6)]++;
 }
 for(int k=0;k<8;k++){int M=n/8,pat=0;for(int i=0;i<M;i++){pat=((pat<<1)|b[k*M+i])&511;if(i>=8)nonover[k*512+pat]++;}}
 for(int k=0;k<n/1032;k++){int pat=0,count=0;for(int i=0;i<1032;i++){pat=((pat<<1)|b[k*1032+i])&511;if(i>=8&&pat==511)count++;}over[std::min(5,count)]++;}
 int pat=0;for(int i=0;i<15;i++)pat=(pat<<1)|b[i];for(int i=15;i<n+15;i++){pat=((pat<<1)|b[i%n])&65535;seq16[pat]++;}
 int s=0,c[19]={},J=0;for(int i=0;i<n;i++){s+=b[i]?1:-1;if(s>=-9&&s<=9){c[s+9]++;visits[s+9]++;}if(s==0||i==n-1){J++;for(int x=-4;x<=4;x++)if(x!=0)excursions[(x+4)*6+std::min(5,c[x+9])]++;std::memset(c,0,sizeof(c));}}*cycles=J;
 int T[128]={},Q=1280;double sum=0;for(int i=1;i<=n/7;i++){int d=0;for(int j=0;j<7;j++)d=(d<<1)|b[(i-1)*7+j];if(i>Q)sum+=std::log2(i-T[d]);T[d]=i;}*universal=sum/(n/7-Q);
}
