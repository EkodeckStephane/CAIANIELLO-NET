#include <cstdint>
#include <algorithm>
#include <cstring>
using U=uint64_t; using B=uint8_t; using I=__int128;
static constexpr U D=0xffffffffULL;
struct Stream{U x[8]; B s[256]; Stream(const B*k){for(int i=0;i<256;i++)s[i]=i;U a=0x9E3779B97F4A7C15ULL;for(int i=255;i>0;i--){a=6364136223846793005ULL*a+1442695040888963407ULL;std::swap(s[i],s[(a>>33)%(i+1)]);}for(int i=0;i<8;i++){x[i]=0;for(int j=0;j<8;j++)x[i]=(x[i]<<8)|k[8*i+j];}for(int i=0;i<30;i++)next();} U next(){U t=x[1]^x[2]^(x[3]<<7)^(x[4]>>3)^(x[5]+x[6])^x[7];t=(t&~255ULL)|s[t&255];for(int i=7;i>0;i--)x[i]=x[i-1];x[0]=t;U v=0;for(auto a:x)v^=a;return v;}template<class T>void perm(T*p,int n){for(int i=0;i<n;i++)p[i]=i;for(int i=n-1;i>0;i--)std::swap(p[i],p[next()%(i+1)]);}};
struct Schedule { B sb[256], lut[32][128]; uint16_t p[24][512]; };
extern "C" int spn_size(){return sizeof(Schedule);}
extern "C" void spn_schedule(const B*k,Schedule*s){Stream e(k);e.perm(s->sb,256);U w[32][4],theta[32],cs[32],cl[32],cr[32];for(auto &a:w)for(auto &b:a)b=e.next()&D;for(auto *v:{theta,cs,cl,cr})for(int i=0;i<32;i++)v[i]=e.next()&D;
for(int i=0;i<32;i++){I coeff[6];for(int j=0;j<4;j++)coeff[j]=I(5)*2*cs[i]*(I(4)*w[i][j]-I(2)*D);coeff[4]=I(5)*D*(I(4)*cl[i]-I(2)*D);coeff[5]=I(5)*D*(I(4)*cr[i]-I(2)*D);I t=I(D)*(I(24)*theta[i]-I(12)*D);for(int a=0;a<128;a++){I v=-t+I(5)*D*D*((a&64)?1:-1);for(int j=0;j<6;j++)if(a&(1<<j))v+=coeff[j];s->lut[i][a]=v>=0;}}
for(auto &p:s->p)e.perm(p,512);}
extern "C" void spn_eval(const B*k,const Schedule*s,const B*messages,B*out,int n,int full,int R){for(int m=0;m<n;m++){B x[512],v[512],z[512],h[32]={},y[32],w[256];const B*msg=messages+64*m;for(int i=0;i<512;i++)x[i]=((msg[i/8]^k[i/8])>>(7-i%8))&1;for(int r=0;r<R;r++){for(int i=0;i<64;i++){unsigned a=0;for(int j=0;j<8;j++)a=2*a+x[8*i+j];B b=s->sb[(a+37*r)&255];for(int j=0;j<8;j++)v[8*i+j]=(b>>(7-j))&1;}for(int i=0;i<512;i++)z[i]=v[s->p[r][i]];if(full){for(int i=0;i<32;i++)y[i]=s->lut[i][h[i]|((h[(i+31)&31]&1)<<4)|((h[(i+1)&31]&1)<<5)|(z[i]<<6)];for(int i=0;i<32;i++)h[i]=((h[i]<<1)&14)|y[i];for(int i=0;i<256;i++)z[256+i]^=y[i&31];}memcpy(x,z,512);}for(int i=0;i<256;i++)w[i]=x[i]^x[256+i];for(int i=0;i<32;i++){B o=0;for(int j=0;j<8;j++){int a=8*i+j;o=(o<<1)|(w[a]^w[(a-168)&255]^w[(a-248)&255]);}out[m*32+i]=o;}}}
