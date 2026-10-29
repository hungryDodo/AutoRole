/* Independent, bit-by-bit Intel CSI Tool first-record decoder. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint16_t be16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }
static uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static unsigned bit(const uint8_t *p, size_t n) { return (p[n / 8] >> (n % 8)) & 1U; }
static int8_t signed8(unsigned value) { return (int8_t)(value >= 128U ? (int)value - 256 : (int)value); }
static unsigned word8(const uint8_t *p, size_t at) {
    unsigned value = 0, b;
    for (b = 0; b < 8; ++b) value |= bit(p, at + b) << b;
    return value;
}
static void fail(const char *s) { fprintf(stderr, "%s\n", s); exit(2); }
static void pair(int8_t v[3][3][30][2], unsigned tx, unsigned rx, unsigned k) {
    printf("[%d,%d]", (int)v[tx][rx][k][0], (int)v[tx][rx][k][1]);
}
static void pairs(int8_t v[3][3][30][2], unsigned ntx, unsigned nrx) {
    unsigned tx, rx, k;
    putchar('[');
    for (k = 0; k < 30; ++k) for (rx = 0; rx < nrx; ++rx) for (tx = 0; tx < ntx; ++tx) {
        if (k || rx || tx) putchar(',');
        pair(v, tx, rx, k);
    }
    putchar(']');
}
int main(int argc, char **argv) {
    FILE *f; long size; uint8_t *raw, *body, *payload; uint16_t length, csi; unsigned nrx, ntx, expected, perm[3]={1,1,1};
    unsigned used[4]={0,0,0,0}, k, rx, tx, pos=0; int8_t wire[3][3][30][2]={{{{0}}}}, canon[3][3][30][2]={{{{0}}}};
    if (argc != 2) fail("usage: widar_csi_replay FRAMEFILE");
    f=fopen(argv[1],"rb"); if (!f) fail("open frame"); if (fseek(f,0,SEEK_END)|| (size=ftell(f))<0 || fseek(f,0,SEEK_SET)) fail("frame seek");
    if (size < 3 || size > 4098) fail("frame size");
    raw=(uint8_t *)malloc((size_t)size);
    if (!raw || fread(raw,1,(size_t)size,f)!=(size_t)size) fail("frame read");
    fclose(f);
    length=be16(raw); if (length < 1 || length > 4096 || (long)(2+length)!=size || raw[2]!=187) fail("exact one code187 frame");
    body=raw+3; if (length-1 < 20) fail("short metadata"); nrx=body[8]; ntx=body[9]; if (nrx<1||nrx>3||ntx<1||ntx>3) fail("dimensions");
    csi=le16(body+16); expected=(30U*(nrx*ntx*16U+3U)+7U)/8U; if (csi!=expected || (unsigned)length-1U!=20U+csi) fail("payload length"); payload=body+20;
    if (nrx>1) for (rx=0;rx<nrx;++rx) { perm[rx]=((body[15]>>(2U*rx))&3U)+1U; if (perm[rx]>nrx || used[perm[rx]]++) fail("antenna permutation"); }
    for (k=0;k<30;++k) { pos+=3;
        for (rx=0;rx<nrx;++rx) for (tx=0;tx<ntx;++tx) { wire[tx][rx][k][0]=signed8(word8(payload,pos)); pos+=8; wire[tx][rx][k][1]=signed8(word8(payload,pos)); pos+=8; }
    }
    if (pos != 30U*(3U+16U*nrx*ntx) || 8U*csi < pos || 8U*csi-pos >= 8U) fail("payload bit accounting");
    for (tx=0;tx<ntx;++tx) for (rx=0;rx<nrx;++rx) for (k=0;k<30;++k) { canon[tx][perm[rx]-1][k][0]=wire[tx][rx][k][0]; canon[tx][perm[rx]-1][k][1]=wire[tx][rx][k][1]; }
    printf("{\"shape\":[%u,%u,30],\"perm_one_based\":[",ntx,nrx); for(rx=0;rx<nrx;++rx){if(rx)putchar(',');printf("%u",perm[rx]);}
    printf("],\"raw_pairs\":");pairs(wire,ntx,nrx);printf(",\"canonical_pairs\":");pairs(canon,ntx,nrx);printf(",\"padding_bits\":%u,\"record_length_bytes\":%u}\n",8U*csi-pos,(unsigned)(2U+length)); free(raw); return 0;
}
