#include <stdint.h>
#include <stdio.h>
#include <limits.h>
#include <string.h>
#include "model.h"
#include "frontend.h"

#ifndef MODEL_CLASSES
#define MODEL_CLASSES 3
#endif
#if MODEL_DIM != 37 || MODEL_CLASSES != 11
#error "CASAS node requires D=37 and C=11"
#endif

static uint16_t ring_on[31][30], ring_off[31][30];
static uint32_t sum_on[31], sum_off[31];
static uint8_t age_on[31], age_off[31], index30, last_code[31];
static int valid_model(void) { int c,d; for(c=0;c<MODEL_CLASSES;c++){int64_t b=MODEL_BIAS[c]<0?-(int64_t)MODEL_BIAS[c]:MODEL_BIAS[c];for(d=0;d<MODEL_DIM;d++){if(MODEL_WEIGHTS[c][d]==INT8_MIN)return 0;b+=127LL*(MODEL_WEIGHTS[c][d]<0?-(int64_t)MODEL_WEIGHTS[c][d]:MODEL_WEIGHTS[c][d]);}if(b>INT32_MAX)return 0;}return 1; }
static int read16(uint16_t *v) { unsigned char b[2]; size_t n=fread(b,1,2,stdin); if(!n)return 0; if(n!=2)return -1;*v=(uint16_t)(b[0]|((uint16_t)b[1]<<8));return 1; }
static int put8(uint8_t x){return fputc(x,stdout)!=EOF;}
static int put32(uint32_t x){return put8((uint8_t)x)&&put8((uint8_t)(x>>8))&&put8((uint8_t)(x>>16))&&put8((uint8_t)(x>>24));}
static void bits(uint8_t *p,int off,int n,uint32_t v){int i;for(i=0;i<n;i++)if((v>>i)&1)p[(off+i)/8]|=(uint8_t)(1u<<((off+i)%8));}
static int packet(uint8_t *p,uint8_t node,uint32_t tick,uint16_t on,uint16_t off,uint8_t code){int esc=(on>7||off>7),n=esc?10:6;memset(p,0,(size_t)n);bits(p,0,5,node);bits(p,5,32,tick);bits(p,37,1,(uint32_t)esc);bits(p,38,esc?16:3,on);bits(p,esc?54:41,esc?16:3,off);bits(p,esc?70:44,4,code);return n;}
static int emit(uint8_t node,uint32_t tick,int32_t *a,uint8_t code,uint8_t sparse,int n,uint8_t *p){int c;if(!put8(node)||!put32(tick)||!put8(age_on[node])||!put8(age_off[node])||!put32(sum_on[node])||!put32(sum_off[node]))return 0;for(c=0;c<MODEL_CLASSES;c++)if(!put32((uint32_t)a[c]))return 0;return put8(code)&&put8(sparse)&&put8((uint8_t)n)&&fwrite(p,1,(size_t)n,stdout)==(size_t)n;}
int main(void){uint32_t relative=0;uint16_t on[31],off[31];int init;if(!valid_model())return 2;for(init=0;init<31;init++)age_on[init]=age_off[init]=30;for(;;){int n,i,c,d;uint32_t tick;for(i=0;i<31;i++){n=read16(&on[i]);if(!n){if(i==0)return ferror(stdin)?3:0;return 4;}if(n<0)return 4;n=read16(&off[i]);if(n!=1)return 4;}if(UINT32_MAX-SOURCE_TICK_OFFSET<relative)return 5;tick=SOURCE_TICK_OFFSET+relative++;for(i=0;i<31;i++){sum_on[i]-=ring_on[i][index30];sum_off[i]-=ring_off[i][index30];ring_on[i][index30]=on[i];ring_off[i][index30]=off[i];sum_on[i]+=on[i];sum_off[i]+=off[i];age_on[i]=on[i]?0:(age_on[i]<30?age_on[i]+1:30);age_off[i]=off[i]?0:(age_off[i]<30?age_off[i]+1:30);}for(i=0;i<2;i++){uint8_t first=(uint8_t)((2u*(tick%31u))%31u),second=(uint8_t)((2u*(tick%31u)+1u)%31u),node=(uint8_t)(i?(first>second?first:second):(first<second?first:second)),code=0,sparse;int8_t q[37];int32_t a[MODEL_CLASSES];uint8_t p[10];int plen;for(d=0;d<6;d++){uint32_t v=d==0?on[node]:d==1?off[node]:d==2?age_on[node]:d==3?age_off[node]:d==4?sum_on[node]:sum_off[node];if(!FRONTEND_USE_HISTORY&&d>=2)v=0;if(v>FRONTEND_LIMITS[d])v=FRONTEND_LIMITS[d];q[d]=((const int8_t *)INPUT_LUTS[d])[v];}for(d=0;d<31;d++)q[6+d]=((const int8_t *)INPUT_LUTS[6+d])[d==node];for(c=0;c<MODEL_CLASSES;c++){int32_t x=MODEL_BIAS[c];for(d=0;d<37;d++)x+=(int32_t)MODEL_WEIGHTS[c][d]*(int32_t)q[d];a[c]=x;}for(c=1;c<MODEL_CLASSES;c++)if(a[c]>a[code])code=(uint8_t)c;sparse=(uint8_t)(on[node]!=0||off[node]!=0||code!=last_code[node]);if(sparse)last_code[node]=code;plen=packet(p,node,tick,on[node],off[node],code);if(!emit(node,tick,a,code,sparse,plen,p))return 6;}index30=(uint8_t)((index30+1)%30);}}
