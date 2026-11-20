/* (starfox) driver for simd_diff.py: each case through its inline template and through swr_simd, compared */
#include <stdio.h>
#include <stdlib.h>
#include "cpu.h"
#include "cases.c"
int swr_simd(CPU* c, u8* M, u32 w);
#define MSZ (1u<<16)
static u64 st=0x9E3779B97F4A7C15ull; static u64 rnd(void){ st^=st<<13; st^=st>>7; st^=st<<17; return st; }
static u32 sp32(void){ static const u32 t[]={0,0x80000000u,0x3F800000u,0xBF800000u,0x7F800000u,0xFF800000u,0x7FC00000u,0xFFC00000u,0x7FA00001u,0xFF800123u,
  0x00000001u,0x80000001u,0x007FFFFFu,0x7F7FFFFFu,0xFF7FFFFFu,0x3F000000u,0x3FC00000u,0xBFC00000u,0x40490FDBu,0x4B000001u,0xCB000001u};
  u32 k=(u32)rnd()%40; if(k<21) return t[k]; if(k<30){ float f=(float)((i64)(rnd()%2000001)-1000000)/(float)(1+rnd()%1000); u32 b; memcpy(&b,&f,4); return b; } return (u32)rnd(); }
static u64 sp64(void){ static const u64 t[]={0,0x8000000000000000ull,0x3FF0000000000000ull,0x7FF0000000000000ull,0xFFF0000000000000ull,0x7FF8000000000000ull,0x7FF0000000000001ull,1};
  u32 k=(u32)rnd()%16; if(k<8) return t[k]; return rnd(); }
int main(void){
  CPU *a=calloc(1,sizeof(CPU)), *b=calloc(1,sizeof(CPU)); u8 *M1=malloc(MSZ), *M2=malloc(MSZ); int bad=0, badc=0;
  for(int k=0;k<NG;k++){ int fails=0;
    for(int t=0;t<64;t++){
      memset(a,0,sizeof(CPU));
      for(int r=0;r<32;r++){ if(rnd()&1){ for(int l=0;l<4;l++) a->v[r].s[l]=sp32(); } else { a->v[r].d[0]=sp64(); a->v[r].d[1]=sp64(); }
        a->x[r]=0x100+(rnd()%(MSZ-0x300)&~(u64)15); }
      for(u32 i=0;i<MSZ;i+=8){ u64 v=rnd(); memcpy(M1+i,&v,8); }
      *b=*a; memcpy(M2,M1,MSZ);
      GF[k](a,M1); int ok=swr_simd(b,M2,GW[k]);
      int diff= !ok || memcmp(a->v,b->v,sizeof a->v) || memcmp(a->x,b->x,sizeof a->x) || a->fpsr!=b->fpsr || memcmp(M1,M2,MSZ);
      if(diff){ if(!fails){ printf("FAIL %08x (swr_simd ok=%d)", GW[k], ok);
          for(int r=0;r<32;r++) if(memcmp(&a->v[r],&b->v[r],16)) { printf(" v%d fast %016llx%016llx ref %016llx%016llx",r,(unsigned long long)a->v[r].d[1],(unsigned long long)a->v[r].d[0],(unsigned long long)b->v[r].d[1],(unsigned long long)b->v[r].d[0]); break; }
          if(a->fpsr!=b->fpsr) printf(" fpsr %x/%x",a->fpsr,b->fpsr); printf("\n"); }
        fails++; } }
    if(fails){ bad+=fails; badc++; } }
  printf("%d cases, %d failing cases (%d failing runs)\n",NG,badc,bad); return badc!=0; }
