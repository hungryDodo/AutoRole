/* Selected current parcel only. No counters, histories, rosters or global input. */
#include <stdint.h>
#include <stdio.h>
#include "model.h"
#include "frontend.h"
#if MODEL_DIM != 37 || MODEL_CLASSES != 11 || FRONTEND_USE_HISTORY != 0
#error "Fixed current-only 37x11 CASAS export required"
#endif
int main(void) {
    unsigned char in[5];
    for (;;) {
        size_t n = fread(in, 1, 5, stdin);
        if (!n) return ferror(stdin) ? 1 : 0;
        if (n != 5 || in[0] >= 31) return 2;
        unsigned node=in[0], on=in[1]+256u*in[2], off=in[3]+256u*in[4];
        int8_t q[37]; int32_t a[11]; unsigned code=0;
        q[0]=INPUT_LUTS[0][on>31?31:on]; q[1]=INPUT_LUTS[1][off>31?31:off];
        for (int d=2; d<6; ++d) q[d]=INPUT_LUTS[d][0];
        for (unsigned j=0; j<31; ++j) q[6+j]=INPUT_LUTS[6+j][j==node];
        for (unsigned c=0; c<11; ++c) {
            int32_t v=MODEL_BIAS[c];
            for (unsigned d=0; d<37; ++d) v+=(int32_t)MODEL_WEIGHTS[c][d]*q[d];
            a[c]=v;
            if (c && a[c]>a[code]) code=c;
            uint32_t u=(uint32_t)v;
            for (unsigned b=0; b<4; ++b) if (fputc((u>>(8*b))&255, stdout)==EOF) return 3;
        }
        if (fputc(code,stdout)==EOF) return 3;
    }
}
