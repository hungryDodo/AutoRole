/* Fixed SOURCEFREE 100x4 -> 19 waveform convolution reference CLI. */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "model.h"

#define INPUT_BYTES 400
typedef struct { uint64_t mac, bias, requant; } Counters;

static int put_i32(FILE *f, int32_t v) { uint32_t u=(uint32_t)v; unsigned char b[4]={(unsigned char)u,(unsigned char)(u>>8),(unsigned char)(u>>16),(unsigned char)(u>>24)}; return fwrite(b,1,4,f)==4; }
static int put_u64(FILE *f, uint64_t v) { unsigned char b[8]; int i; for(i=0;i<8;++i) b[i]=(unsigned char)(v>>(8*i)); return fwrite(b,1,8,f)==8; }
static void close_all(FILE *in, FILE *out, FILE *trace) { fclose(in); fclose(out); if(trace) fclose(trace); }

static int requant(int64_t acc, int multiplier, int8_t *out, Counters *cost) {
    int64_t value=acc>0?acc:0, product;
    if(value>(INT64_MAX-(1LL<<29))/multiplier) return 0;
    product=(value*multiplier+(1LL<<29))>>30;
    *out=(int8_t)(product>127?127:product); cost->requant++; return 1;
}
static int valid_model(void) {
    int layer,o,r,c; const int k[3]={5,5,4};
    for(layer=0;layer<3;++layer) for(o=0;o<8;++o) {
        int64_t bound=llabs((long long)(layer==0?MODEL_B1[o]:layer==1?MODEL_B2[o]:MODEL_B3[o]));
        for(r=0;r<k[layer];++r) for(c=0;c<(layer?8:4);++c) {
            int8_t w=layer==0?MODEL_W1[o][r][c]:layer==1?MODEL_W2[o][r][c]:MODEL_W3[o][r][c];
            if(w==INT8_MIN) return 0;
            bound+=127LL*llabs((long long)w);
        }
        if(MODEL_MULTIPLIERS_Q30[layer]<=0 || bound>INT32_MAX || bound>(INT64_MAX-(1LL<<29))/MODEL_MULTIPLIERS_Q30[layer]) return 0;
    }
    for(o=0;o<19;++o) { int64_t bound=llabs((long long)MODEL_B4[o]); for(c=0;c<8;++c) { if(MODEL_W4[o][c]==INT8_MIN) return 0; bound+=127LL*llabs((long long)MODEL_W4[o][c]); } if(bound>INT32_MAX) return 0; }
    return 1;
}
static int infer(const int8_t x[100][4], int32_t y[19], int8_t trace[200], Counters *cost) {
    int8_t h1[20][8],h2[4][8],h3[8]; int p,o,r,c,i;
    for(p=0;p<20;++p) for(o=0;o<8;++o) { int64_t a=MODEL_B1[o]; cost->bias++; for(r=0;r<5;++r) for(c=0;c<4;++c) { a+=(int64_t)x[5*p+r][c]*MODEL_W1[o][r][c]; cost->mac++; } if(!requant(a,MODEL_MULTIPLIERS_Q30[0],&h1[p][o],cost)) return 0; }
    for(p=0;p<4;++p) for(o=0;o<8;++o) { int64_t a=MODEL_B2[o]; cost->bias++; for(r=0;r<5;++r) for(c=0;c<8;++c) { a+=(int64_t)h1[5*p+r][c]*MODEL_W2[o][r][c]; cost->mac++; } if(!requant(a,MODEL_MULTIPLIERS_Q30[1],&h2[p][o],cost)) return 0; }
    for(o=0;o<8;++o) { int64_t a=MODEL_B3[o]; cost->bias++; for(r=0;r<4;++r) for(c=0;c<8;++c) { a+=(int64_t)h2[r][c]*MODEL_W3[o][r][c]; cost->mac++; } if(!requant(a,MODEL_MULTIPLIERS_Q30[2],&h3[o],cost)) return 0; }
    for(o=0;o<19;++o) { int64_t a=MODEL_B4[o]; cost->bias++; for(c=0;c<8;++c) { a+=(int64_t)h3[c]*MODEL_W4[o][c]; cost->mac++; } if(a<INT32_MIN||a>INT32_MAX) return 0; y[o]=(int32_t)a; }
    for(i=0;i<160;++i) { trace[i]=h1[i/8][i%8]; }
    for(i=0;i<32;++i) { trace[160+i]=h2[i/8][i%8]; }
    for(i=0;i<8;++i) { trace[192+i]=h3[i]; }
    return 1;
}
int main(int argc,char **argv) {
    FILE *in,*out,*trace=NULL; int8_t x[100][4],hidden[200]; int32_t y[19]; Counters cost; size_t got; int i;
    if((argc!=3&&argc!=4)||!valid_model()) return 2;
    in=fopen(argv[1],"rb"); out=fopen(argv[2],"wbx"); if(!in||!out) { if(in) fclose(in); if(out) fclose(out); return 3; }
    if(argc==4) { trace=fopen(argv[3],"wbx"); if(!trace) { close_all(in,out,NULL); return 3; } }
    for(;;) {
        got=fread(x,1,INPUT_BYTES,in); if(got==0) { if(ferror(in)) { close_all(in,out,trace); return 4; } break; } if(got!=INPUT_BYTES) { close_all(in,out,trace); return 5; }
        for(i=0;i<100;++i) if(x[i][0]==INT8_MIN||x[i][1]==INT8_MIN||x[i][2]==INT8_MIN||(x[i][3]!=0&&x[i][3]!=127)||(!x[i][3]&&(x[i][0]||x[i][1]||x[i][2]))) { close_all(in,out,trace); return 6; }
        cost.mac=cost.bias=cost.requant=0; if(!infer(x,y,hidden,&cost)) { close_all(in,out,trace); return 7; }
        for(i=0;i<19;++i) if(!put_i32(out,y[i])) { close_all(in,out,trace); return 8; }
        if(trace) { if(fwrite(hidden,1,200,trace)!=200) { close_all(in,out,trace); return 8; } for(i=0;i<19;++i) if(!put_i32(trace,y[i])) { close_all(in,out,trace); return 8; } if(!put_u64(trace,cost.mac)||!put_u64(trace,cost.bias)||!put_u64(trace,cost.requant)) { close_all(in,out,trace); return 8; } }
    }
    if(fclose(in)||fclose(out)||(trace&&fclose(trace))) { return 9; }
    return 0;
}
