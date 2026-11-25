/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* Switch 2 (Ampere, SM 8.x) SASS -> Maxwell (GM20B) SASS, so shader.c can turn it into GLSL like any Switch 1
   shader. every 128 bit Ampere instruction becomes one or more 64 bit Maxwell ones; branch targets are fixed up
   at the end. Ampere has no Maxwell form for some things, those go through scratch registers:
     UR0..UR62 (uniform registers)  -> R176..R238
     texture sources/results        -> R239..R250
     immediates that don't fit       -> R253, R254
   a shader that already uses R176+ can't be lowered this way and is reported.
   Ampere field positions come from Mesa's NAK encoder (src/nouveau/compiler/nak/sm70_encode.rs, MIT license,
   Copyright Collabora Ltd. and Red Hat Inc.); the Maxwell side is what shader.c decodes */
#include "sm86.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UBASE  176u
#define TA     239u    /* tex source list A (4) */
#define TB     243u    /* tex source list B (4) */
#define TO     247u    /* tex result (4) */
#define SA     251u    /* operand fix-ups (abs/neg Maxwell can't take there) */
#define SB     252u
#define S1     253u
#define S2     254u
#define RZ     255u

typedef struct { u64 lo, hi; } W128;
static int g_tex_bank=-1;
u32* g_sm86_nmap; u32 g_sm86_nnmap;
static int* g_ret; static u32 g_nret;   /* RET -> instruction after its one CALL, -2: called from several places */
/* the instructions right after every CALL of the last program lowered: a RET from a function with several callers
   jumps on its link register (the byte offset of one of these, set by a MOV before the CALL) */
u32 g_sm86_rets[64]; u32 g_sm86_nrets;
u32 g_sm86_brxb_idx[64], g_sm86_brxb_base[64]; u32 g_sm86_nbrxb;
static u32 g_brxb_at[64], g_brxb_val[64]; static u32 g_nbrxb;   /* while lowering: instruction position, base */
unsigned short g_sm86_untr[256]; int g_sm86_nuntr;   /* every opcode left untranslated so far (the runtime logs them) */
static u32 F(const W128* w, int lo, int n){
  u64 v; if(lo>=64) v=w->hi>>(lo-64); else if(lo+n<=64) v=w->lo>>lo; else v=(w->lo>>lo)|(w->hi<<(64-lo));
  return (u32)(v & ((n>=32)? 0xFFFFFFFFull : ((1ull<<n)-1))); }

/* ---- output */
typedef struct { u64* m; u32 n, cap; u32* amap; u32 namp; struct { u32 at, tgt, kind; } *fx; u32 nfx, cfx;
  int bad; u32 first_bad; u32 bad_op; u64 guard; int maxreg; } Lw;

static void put(Lw* L, u64 v){ if(L->n==L->cap){ L->cap=L->cap? L->cap*2 : 256; L->m=realloc(L->m,L->cap*8); } L->m[L->n++]=v|L->guard; }

/* opcode bits 63..48 from shader.c's pattern ('-' = 0) */
static u64 P(const char* s){ u64 v=0; for(int i=0;i<16 && s[i];i++) if(s[i]=='1') v|=1ull<<(63-i); return v; }
#define FLD(v,lo) ((u64)(v)<<(lo))

static const W128* g_cur;
/* uniform predicates UP0..UP6 live in Maxwell predicates the shader doesn't use (picked per shader in sm86_lower),
   8 = no free one left */
static int g_upmap[8];
static int g_upspill;   /* bit k: UPk lives in register 175-k (no free predicate for it) */
static u32 upm(u32 x){ x&=7; return x==7? 7u : (u32)g_upmap[x]; }   /* the instruction being lowered, for SWR_SM86_TRACE */
static void untr(Lw* L, u32 i, u32 op){ if(!L->bad){ L->first_bad=i; L->bad_op=op; } L->bad++;
  { static int on=-1; static unsigned short cnt[4096]; if(on<0) on=getenv("SWR_SM86_TRACE")!=NULL;
    if(on && g_cur && cnt[op&0xFFF]<6){ cnt[op&0xFFF]++; fprintf(stderr,"sm86 untr %03x #%u lo %016llx hi %016llx\n",op,i,(unsigned long long)g_cur->lo,(unsigned long long)g_cur->hi); } }
  if(op){ int k=0; for(;k<g_sm86_nuntr;k++) if(g_sm86_untr[k]==op) break; if(k==g_sm86_nuntr && g_sm86_nuntr<256) g_sm86_untr[g_sm86_nuntr++]=(unsigned short)op; (void)i; }
  /* an opcode shader.c doesn't know: reported as "unknown" and counted as unsupported */
  put(L,0xFFFF000000000000ull|((u64)op<<32)|i); }

/* ---- registers */
static u32 gr(Lw* L, u32 r){ if(r!=RZ && (int)r>L->maxreg) L->maxreg=(int)r; return r; }
static u32 ur(u32 u){ u&=63; return u==63? RZ : UBASE+u; }

/* ---- operands */
enum { K_R, K_I, K_C };
typedef struct { int k; u32 v; u32 idx, off; int neg, abs; } Op;

/* slot at bit 32 for the given form (1 reg, 4 imm, 5 cbuf, 6 ureg; 2/3/7 = imm/cbuf/ureg too) */
static Op slot32(Lw* L, const W128* w, u32 form){
  Op o={0}; o.abs=F(w,62,1); o.neg=F(w,63,1);
  switch(form){
  case 1: o.k=K_R; o.v=gr(L,F(w,32,8)); break;
  case 2: case 4: o.k=K_I; o.v=F(w,32,32); o.abs=o.neg=0; break;
  case 3: case 5: o.k=K_C; o.off=F(w,38,16); o.idx=F(w,54,5); break;
  default: o.k=K_R; o.v=ur(F(w,32,6)); break; }
  return o; }
static Op slot64(Lw* L, const W128* w){ Op o={0}; o.k=K_R; o.v=gr(L,F(w,64,8)); o.abs=F(w,74,1); o.neg=F(w,75,1); return o; }
static Op src0(Lw* L, const W128* w, int uni){ Op o={0}; o.k=K_R; o.v= uni? ur(F(w,24,6)) : gr(L,F(w,24,8)); o.abs=F(w,73,1); o.neg=F(w,72,1); return o; }

/* B and C of a 3 source ALU op */
static void bc(Lw* L, const W128* w, u32 form, int uni, Op* b, Op* c){
  if(form==2||form==3||form==7){ *b=slot64(L,w); *c=slot32(L,w,form); }
  else { *b=slot32(L,w,form); *c=slot64(L,w); }
  if(uni){ if(b->k==K_R && form==1) b->v=ur(F(w,32,6)); if(c->k==K_R && form!=7) c->v=ur(F(w,64,6)); } }

/* the stage of the next program lowered: 0 vertex/fragment/compute, 1 geometry, 2 tessellation (control or eval).
   set by the caller; Switch 2 geometry and tessellation programs use the stage buffer and OUT differently */
int g_sm86_stage;
static void mov32i(Lw* L, u32 d, u32 v){ put(L,P("000000010000----")|FLD(0xF,12)|FLD(v,20)|d); }
/* (starfox) Ampere float .FTZ (bit 80) -> Maxwell FmzMode 1 (FMZ, bit 76, stays 2). It was dropped, so Eden saw no
   FTZ anywhere and compiled every shader with denormals preserved where the GPU flushes them (agent read of
   Eglantine's lower_to_maxwell, 11-17). SWR_SM86_NO_FTZ=1 = the old lowering */
/* (starfox) the sparse-residency predicate of texture fetches: Ampere bits 81-83 (7 = none), Maxwell bits 51-53 on TEX,
   TLD, TLD4 and TXD (bound and bindless). It was left 0 = P0: Eden then wrote "not resident" into P0 after EVERY fetch,
   clobbering whatever the shader kept in P0 (loop and branch conditions) — and it made every fetch look like a sparse
   residency check (the 11-16 "Star Fox samples sparse textures" finding was this). SWR_SM86_SPARSE_P0=1 = the old P0 */
/* (starfox 11-21) warp-synchronous shared memory: Ampere code hands data between the lanes of a warp through shared memory
   with no BAR in between (Star Fox's upscaler: STS of the network result, then LDS.U16 by other lanes). In Vulkan that is a
   data race and NVIDIA's driver broke it (white/black dashes at fixed spots of every tile). g_ws: insert a subgroup barrier
   marker (MEMBAR with 0x5A at bit 20, Eden: SwrSubgroupBarrier) where a shared load follows a shared store, or a store
   follows a load, with no BAR since. Only in programs with tensor ops (they are warp-synchronous by nature);
   (debug, 11-21: did NOT fix the 4090 dashes) SWR_SM86_WSYNC=1 tensor programs, =2 every compute program; default off */
static int g_ws, g_ws_st, g_ws_ld, g_tens;   /* g_tens: the program has tensor ops */
static void ws_mark(Lw* L){ u64 gd=L->guard; L->guard=FLD(7,16);
  static int bar=-1; if(bar<0) bar= getenv("SWR_SM86_WSYNC_BAR")!=NULL;   /* (test) a full BAR.SYNC instead */
  if(bar) put(L,P("1111000010101---")|FLD(7,39)|FLD(1,43)|FLD(1,44)); else put(L,P("1110111110011---")|FLD(0x5A,20));
  L->guard=gd; g_ws_st=g_ws_ld=0; }
static u32 g_shash; static int g_patch_old; static u32 g_cur_i, g_cur_end, g_trace_h;   /* FNV-1a of the first 512 code bytes after the header: picks shaders for SWR_SM86_SPARSE_SEL */
/* (starfox) Maxwell's bindless TEX (TEX_b, 0xdea) keeps AOFFI at 36 and the LOD mode at 37-39; 54-63 are its opcode. They
   were put at the bound TEX's 54/55-57, so TEX_b.LB/LL decoded as TLD4S (a one-channel gather) and AOFFI as TLD4_b, and
   LZ was lost (implicit LOD). Every uniform-register texture handle in Star Fox goes through TEX_b. With the sparse
   predicate fixed (bits 51-53 = 7) the bogus TLD4S also threw "Unaligned source register" -> no pipeline -> black lit
   objects. SWR_SM86_TEXB_OLD=1 = the old encoding */
static u64 texb_lod(int bl, int aoffi, u32 lodm){ static int old=-1; if(old<0) old= getenv("SWR_SM86_TEXB_OLD")!=NULL;
  if(bl && !old) return FLD(aoffi,36)|FLD(lodm,37);
  return FLD(aoffi,54)|FLD(lodm,55); }
static u64 sparse_pd(const W128* w){ static int old=-1; static u32 smask, sval;
  /* default ON since 11-18. The black lit objects it caused on 11-17 were the TEX_b encoding bug (texb_lod above), which
     the old P0 hid. SWR_SM86_SPARSE_P0=1 forces the old P0; SEL / LIST select shaders that get the fix */
  if(old<0){ const char* e=getenv("SWR_SM86_SPARSE_SEL"); if(e) sscanf(e,"%x:%x",&smask,&sval);
    old= getenv("SWR_SM86_SPARSE_P0")!=NULL; (void)e; }   /* default ON since 11-18 (TEX_b fixed) */
  /* SWR_SM86_SPARSE_SEL=mask:value (hex): the fix only for shaders whose hash & mask == value (bisecting) */
  /* SWR_SM86_SPARSE_LIST=+h,h,... (the fix only for those hashes) or -h,h,... (for all but those) */
  static int lmode=-1; static u32 lh[128]; static int ln;
  if(lmode<0){ lmode=0; const char* e=getenv("SWR_SM86_SPARSE_LIST"); if(e && (*e=='+'||*e=='-')){ lmode= *e=='+'? 1 : 2; e++;
      while(*e && ln<128){ char* q; lh[ln++]=(u32)strtoul(e,&q,16); if(q==e) break; e=q; if(*e==',') e++; } } }
  if(lmode){ int in=0; for(int k=0;k<ln;k++) if(lh[k]==g_shash) in=1; if((lmode==1)!=in) return 0; }
  if(g_trace_h && g_shash==g_trace_h) fprintf(stderr,"sm86 sparse %08x @%x/%x pd %u%s\n",g_shash,g_cur_i*16,g_cur_end*16,(unsigned)((w->hi>>17)&7),(old||g_patch_old)?" old":"");
  if(old || g_patch_old || (smask && (g_shash&smask)!=sval)) return 0;
  return ((u64)((w->hi>>17)&7))<<51; }
static u32 fz_mode(const W128* w){ static int off=-1; if(off<0) off= getenv("SWR_SM86_NO_FTZ")!=NULL;
  return (u32)((w->hi>>12)&1)? 2u : (!off && ((w->hi>>16)&1))? 1u : 0u; }
static void movr(Lw* L, u32 d, u32 s){ put(L,P("0101110010011---")|FLD(0xF,39)|FLD(s,20)|d); }
static void movc(Lw* L, u32 d, u32 idx, u32 off){ put(L,P("0100110010011---")|FLD(0xF,39)|FLD(idx,34)|FLD(off>>2,20)|d); }
/* an operand into a register (scratch if needed) */
static u32 toreg(Lw* L, Op* o, u32 scratch){
  if(o->k==K_R) return o->v;
  if(o->k==K_I) mov32i(L,scratch,o->v); else movc(L,scratch,o->idx,o->off);
  o->k=K_R; o->v=scratch; return scratch; }
static int fits20i(u32 v){ int32_t s=(int32_t)v; return s>=-(1<<19) && s<(1<<19); }
static int fits20f(u32 v){ return (v&0xFFF)==0; }
/* a float operand with |x| or -x applied, for the places the Maxwell form has no modifier bits: FADD into a scratch */
static void fmod_fix(Lw* L, Op* o, u32 scratch){
  if(!o->abs && !o->neg) return;
  if(o->k==K_I){ if(o->abs) o->v&=0x7FFFFFFFu; if(o->neg) o->v^=0x80000000u; o->abs=o->neg=0; return; }
  int ab=o->abs, ng=o->neg; o->abs=o->neg=0; u32 src=toreg(L,o,scratch);
  put(L,P("0101110001011---")|FLD(RZ,20)|FLD(src,8)|scratch|FLD(ng,48)|FLD(ab,46)); o->k=K_R; o->v=scratch; }

/* Maxwell B operand for the R/C/I forms: returns the form index (0 R, 1 C, 2 I) and the field bits */
static int mb(Lw* L, Op* o, int fl, u64* bits, u32 scratch){
  if(o->k==K_I && !(fl? fits20f(o->v) : fits20i(o->v))) toreg(L,o,scratch);
  if(o->k==K_R){ *bits=FLD(o->v,20); return 0; }
  if(o->k==K_C){ *bits=FLD(o->idx,34)|FLD((o->off>>2)&0x3FFF,20); return 1; }
  if(fl) *bits=FLD((o->v>>12)&0x7FFFF,20)|FLD(o->v>>31,56); else *bits=FLD(o->v&0x7FFFF,20)|FLD((o->v>>19)&1,56);
  return 2; }

/* ---- one instruction */
static void lower1(Lw* L, const W128* w, u32 i, u32 n);

/* (starfox 11-21) tensor-core ops, lowered to plain warp code: HMMA.16816/.1688.F16, LDSM.16.(M|MT)88, MOVM.16.MT88 and
   HMNMX2 (register form). Star Fox's handheld upscaler (Nintendo's NDSR network, 240 HMMA) needs all four; untranslated,
   its matrix math was missing and blinking black/white dashes showed through on a 60-pixel grid (the tester 11-21).
   Same approach as Lichii's lower_to_maxwell.h (GPL-3.0, Eden-based; MOVM/LDSM/HMNMX2 follow it), HMMA rewritten with
   4 shuffles per k pair (f32 accumulators, one rounding to f16 at the end). Scratch registers R239..R254 only.
   Maxwell forms used: S2R 0xf0c8, LOP32I.AND 0x0400, SHL/SHR imm 0x3848/0x3828, IADD 0x5c10, IADD32I 0x1c00,
   SHR 0x5c28, SHFL.IDX 0xef10, F2F 0x5ca8, FFMA 0x5980, ISCADD 0x5c18, LDS 0xef48, FMNMX 0x5c60, MOV32I 0x0100.
   SWR_SM86_TENSOR=0: left untranslated as before */
#define MX(op,d,a,b) ((u64)(op)<<48|(u64)(d)|(u64)(a)<<8|(u64)(b)<<20)
static void t_shfl(Lw* L, u32 d, u32 src, u32 lane){ put(L,MX(0xef10,d,src,lane)|1ull<<29|31ull<<34|7ull<<48); }
static void t_h2f(Lw* L, u32 d, u32 src, int high, int neg, int abs){   /* F2F.F32.F16 */
  put(L,MX(0x5ca8,d,0,src)|2ull<<8|1ull<<10|(u64)high<<41|(u64)neg<<45|(u64)abs<<49); }
static void t_f2h(Lw* L, u32 r){ put(L,MX(0x5ca8,r,0,r)|1ull<<8|2ull<<10); }                     /* F2F.F16.F32 (RN) */
static void t_pack(Lw* L, u32 d, u32 hi, u32 lo){ put(L,MX(0x5c18,d,hi,lo)|16ull<<39); }          /* d = hi<<16 + lo */
/* (starfox 11-21, docked mode) packed-half ALU ops of the docked DLSS network, after Lichii's lower_to_maxwell.h (GPL-3.0):
   HFMA2 (all forms, .RELU), HMUL2, HSET2 and IDP.2A. Immediate / cbuf operands go through scratch R253/R254 */
typedef struct { u32 reg, swz; int abs, neg; } HSrc;
static HSrc hsrc(Lw* L, const W128* w, u32 which, u32 scratch){
  HSrc h;
  if(which==0){ h.reg=gr(L,F(w,24,8)); h.swz=F(w,74,2); h.abs=F(w,73,1); h.neg=F(w,72,1); return h; }
  u32 form=F(w,9,3); int wide= which==1? (form==4||form==5) : (form==2||form==3);
  if(wide){ int imm= form==2||form==4;
    if(imm) mov32i(L,scratch,F(w,32,32)); else movc(L,scratch,F(w,54,5),F(w,38,16));
    h.reg=scratch; h.swz= imm? 0 : F(w,60,2); h.abs= !imm && F(w,62,1); h.neg= !imm && F(w,63,1); return h; }
  int up= which==2 || form==2 || form==3;
  h.reg=gr(L,F(w,up?64:32,8)); h.swz=F(w,up?81:60,2); h.abs=F(w,up?83:62,1); h.neg=F(w,up?84:63,1); return h; }
#define MXH(op,d,a,b) ((u64)(op)<<48|(u64)(d)|(u64)(a)<<8|(u64)(b)<<20)
/* per-half max(x, 0) of r into d (F2F each half to f32, FMNMX with RZ, back): R249..R252 */
static void h_relu(Lw* L, u32 d, u32 r){
  for(u32 l=0;l<2;l++){
    put(L,MXH(0x5ca8,249,0,r)|2ull<<8|1ull<<10|(u64)l<<41);
    put(L,MXH(0x5c60,251+l,249,RZ)|7ull<<39|1ull<<42);
    put(L,MXH(0x5ca8,251+l,0,251+l)|1ull<<8|2ull<<10); }
  put(L,MXH(0x5c18,d,252,251)|16ull<<39); }
static int lower_half(Lw* L, const W128* w, u32 i, u32 op12, u32 d){
  static int off=-1; if(off<0) off= getenv("SWR_SM86_HALF_OLD")!=NULL;
  if(off) return 0;
  (void)i;
  switch(op12){
  case 0x231: case 0x431: case 0x631: case 0x831: case 0xa31: { /* HFMA2 */
    int relu=F(w,79,1);
    u32 rp=F(w,87,4);   /* with .RELU: a predicate that enables the clamp (PT = always) */
    if(F(w,78,1) || F(w,85,1) || F(w,91,1) || (relu? (F(w,77,1) || (rp!=7 && ((L->guard>>16)&0xF)!=7)) : rp!=0)) return 0;
    HSrc a=hsrc(L,w,0,0), b=hsrc(L,w,1,253), c=hsrc(L,w,2,254);
    if(F(w,86,1)) return 0;
    if(b.abs || c.abs) return 0;
    if(a.abs){ put(L,MXH(0x0400,250,a.reg,a.swz==1? 0x7fffffffu : 0x7fff7fffu)); a.reg=250; a.abs=0; }
    u32 prec= F(w,76,1)? 2 : F(w,80,1);
    u32 dst= relu? 254 : d;
    put(L,MXH(0x5d00,dst,a.reg,b.reg)|(u64)b.swz<<28|(u64)c.neg<<30|(u64)(a.neg!=b.neg)<<31|(u64)F(w,77,1)<<32|
          (u64)c.swz<<35|(u64)prec<<37|(u64)c.reg<<39|(u64)a.swz<<47);
    if(relu && rp==7) h_relu(L,d,254);
    else if(relu){ movr(L,d,254); u64 gd=L->guard; L->guard=FLD(rp&7,16)|FLD(rp>>3,19); h_relu(L,d,254); L->guard=gd; }
    return 1; }
  case 0x232: case 0x832: case 0xa32: { /* HMUL2 */
    if(F(w,78,2) || F(w,81,10) || F(w,91,1)) return 0;
    HSrc a=hsrc(L,w,0,0), b=hsrc(L,w,1,253); u32 prec= F(w,76,1)? 2 : F(w,80,1);
    put(L,MXH(0x5d08,d,a.reg,b.reg)|(u64)b.swz<<28|(u64)b.abs<<30|(u64)(a.neg!=b.neg)<<31|(u64)F(w,77,1)<<32|
          (u64)prec<<39|(u64)a.abs<<44|(u64)a.swz<<47);
    return 1; }
  case 0x233: case 0x433: case 0x633: { /* HSET2 */
    u32 comb=F(w,69,2);
    if(F(w,64,5) || comb>2 || F(w,81,6) || F(w,91,1) || (op12==0x233 && (F(w,32,32)&0x0fffff00u))) return 0;
    HSrc a=hsrc(L,w,0,0), b=hsrc(L,w,op12==0x233? 1 : 2,253);
    put(L,MXH(0x5d18,d,a.reg,b.reg)|(u64)b.swz<<28|(u64)b.abs<<30|(u64)b.neg<<31|(u64)F(w,76,4)<<35|(u64)F(w,87,4)<<39|
          (u64)a.neg<<43|(u64)a.abs<<44|(u64)comb<<45|(u64)a.swz<<47|(u64)F(w,71,1)<<49|(u64)F(w,80,1)<<50);
    return 1; }
  case 0x226: { /* IDP.2A.LO.U16.U8 d = a.lo16 * b.byte0 + a.hi16 * b.byte1 + c */
    if(((u32)(w->hi&0xFFFFFFFF)&~0xffu)!=0x1000 || F(w,40,24)) return 0;
    u32 a=gr(L,F(w,24,8)), b=gr(L,F(w,32,8)), c=gr(L,F(w,64,8));
    for(u32 k=0;k<2;k++){ put(L,MXH(0x3828,250+k,b,k*8)); put(L,MXH(0x0400,250+k,250+k,0xff)); }
    put(L,MXH(0x5b00,252,a,250)|(u64)c<<39);                    /* XMAD a.lo * b0 + c */
    put(L,MXH(0x5b00,d,a,251)|(u64)252<<39|1ull<<53);           /* XMAD a.hi * b1 + that */
    return 1; }
  }
  return 0; }
#undef MXH

static int lower_tensor(Lw* L, const W128* w, u32 i, u32 op12, u32 d){
  static int on=-1; if(on<0){ const char* e=getenv("SWR_SM86_TENSOR"); on= !e || strcmp(e,"0"); }
  if(!on) return 0;
  const u32 w2=(u32)(w->hi&0xFFFFFFFF), w3=(u32)(w->hi>>32);
  /* the warp must be whole before the shuffles: after a predicated (= if-block) instruction NVIDIA's independent thread
     scheduling doesn't promise reconvergence, and SHFL then read stale lanes (Star Fox's upscaler: dashes at fixed spots of
     every tile, 4090 only). A subgroup barrier (= __syncwarp) first. (debug, 11-21: did NOT fix them) SWR_SM86_TSYNC=1 = on, default off */
  { static int ts=-1; if(ts<0){ const char* e=getenv("SWR_SM86_TSYNC"); ts= e && strcmp(e,"0"); }
    if(ts && op12!=0x240){ u64 gd=L->guard; L->guard=FLD(7,16); put(L,P("1110111110011---")|FLD(0x5A,20)); L->guard=gd; } }
  switch(op12){
  case 0x23c: { /* HMMA.16816.F16 / HMMA.1688.F16 Rd, Ra, Rb, Rc. Lane t = 4g + q holds A rows g / g+8 (k pairs q, q+4),
                   B column g (k pairs q, q+4), C/D rows g / g+8, columns 2q, 2q+1 */
    const u32 a=F(w,24,8), b=F(w,32,8), c=F(w,64,8), mode=w2&~0xFFu, depth= mode==0? 8u : 16u;
    if((mode!=0 && mode!=0x800) || F(w,40,24) || (w3&0xc00001ffu) || d%2 || a%(depth/4) || b%(depth/8) || (c!=RZ && c%2) || d+2>TA || a+depth/4>TA || b+depth/8>TA || (c!=RZ && c+2>TA)) return 0;
    gr(L,d+1); gr(L,a+depth/4-1); gr(L,b+depth/8-1); if(c!=RZ) gr(L,c+1);
    enum { LANE=239, AB=240, BB=241, ACC=242, SA0=246, SB0=248, IX=250, H=251 };
    put(L,MX(0xf0c8,LANE,0,0));                                    /* S2R laneid */
    put(L,MX(0x0400,AB,LANE,~3u&0xFFFFFFFFu));                     /* 4g */
    put(L,MX(0x0400,BB,LANE,3)); put(L,MX(0x3848,BB,BB,3));       /* 8q: lane of column 2q is 4*(2q) */
    for(u32 r=0;r<2;r++) for(u32 k=0;k<2;k++){
      if(c==RZ) put(L,0x0100000000000000ull|(u64)(ACC+r*2+k)|15ull<<12);   /* MOV32I 0 */
      else t_h2f(L,ACC+r*2+k,c+r,(int)k,0,0); }
    for(u32 p=0;p<depth/2;p++){
      const u32 q=p&3, ah= p>=4? 2u : 0u, br= b+p/4;
      put(L,MX(0x1c00,IX,AB,q)); t_shfl(L,SA0,a+ah,IX); t_shfl(L,SA0+1,a+ah+1,IX);
      put(L,MX(0x1c00,IX,BB,q)); t_shfl(L,SB0,br,IX);
      put(L,MX(0x1c00,IX,BB,q+4)); t_shfl(L,SB0+1,br,IX);
      for(u32 h=0;h<2;h++){
        t_h2f(L,H,SA0,(int)h,0,0); t_h2f(L,H+1,SA0+1,(int)h,0,0); t_h2f(L,H+2,SB0,(int)h,0,0); t_h2f(L,H+3,SB0+1,(int)h,0,0);
        for(u32 r=0;r<2;r++) for(u32 k=0;k<2;k++){ const u32 acc=ACC+r*2+k; put(L,MX(0x5980,acc,H+r,H+2+k)|(u64)acc<<39); } }
      { /* (debug) SWR_SM86_HMMA_F16ACC=1: round the sums to f16 after every k pair */
        static int fa=-1; if(fa<0) fa= getenv("SWR_SM86_HMMA_F16ACC")!=NULL;
        if(fa) for(u32 k=0;k<4;k++){ t_f2h(L,ACC+k); t_h2f(L,ACC+k,ACC+k,0,0,0); } } }
    { /* (debug) SWR_SM86_HMMA_CLAMP=1: clamp the results to +-65504 (f16 max) before rounding */
      static int cl=-1; if(cl<0) cl= getenv("SWR_SM86_HMMA_CLAMP")!=NULL;
      if(cl){ put(L,0x0100000000000000ull|(u64)IX|15ull<<12|(u64)0x477fe000u<<20);    /* 65504.0f */
        put(L,0x0100000000000000ull|(u64)H|15ull<<12|(u64)0xc77fe000u<<20);
        for(u32 k=0;k<4;k++){ put(L,MX(0x5c60,ACC+k,ACC+k,IX)|7ull<<39); put(L,MX(0x5c60,ACC+k,ACC+k,H)|7ull<<39|1ull<<42); } } }
    for(u32 k=0;k<4;k++) t_f2h(L,ACC+k);
    for(u32 r=0;r<2;r++) t_pack(L,d+r,ACC+r*2+1,ACC+r*2);
    return 1; }
  case 0x23a: { /* MOVM.16.MT88 Rd, Rs: transpose the warp's 8x8 16-bit matrix (lane t: row t/4, columns 2(t%4), +1) */
    const u32 s=F(w,24,8);
    if(F(w,32,32) || w2 || s>=TA || d>=TA) return 0;
    gr(L,s);
    put(L,MX(0xf0c8,246,0,0));
    put(L,MX(0x0400,249,246,3)); put(L,MX(0x3848,249,249,3));     /* 8(t%4) */
    put(L,MX(0x3828,247,246,3));                                   /* t/8 */
    put(L,MX(0x5c10,249,249,247));
    t_shfl(L,247,s,249);
    put(L,MX(0x1c00,249,249,4));
    t_shfl(L,248,s,249);
    put(L,MX(0x3828,249,246,2)); put(L,MX(0x0400,249,249,1)); put(L,MX(0x3848,249,249,4));   /* 16 * ((t/4)%2) */
    put(L,MX(0x5c28,247,247,249)); put(L,MX(0x0400,247,247,0xffff));
    put(L,MX(0x5c28,248,248,249));
    t_pack(L,d,248,247);
    return 1; }
  case 0x83b: { /* LDSM.16.M88.{1,2,4} / .MT88 Rd, [Ra + imm]: lanes 8m..8m+7 give the row addresses of matrix m */
    if(g_ws){ if(g_ws_st) ws_mark(L); g_ws_ld=1; }
    const u32 cnt=1u<<F(w,72,2), tr=F(w,78,1); u32 ad=F(w,24,8); const u32 off=F(w,40,24);
    if(F(w,72,2)==3 || (w2&~0x08004300u) || (!F(w,91,1) && F(w,32,8)) || d%cnt || d+cnt>TA) return 0;
    gr(L,d+cnt-1); if(ad!=RZ) gr(L,ad);
    if(F(w,91,1)){ put(L,MX(0x5c10,254,ad,ur(F(w,32,8)))); ad=254; }   /* [Ra + URb + imm] */
    else if(ad!=RZ && ad>=d && ad<d+cnt){ put(L,MX(0x5c10,254,ad,RZ)); ad=254; }
    if(tr){ /* lane t gets stored rows 2(t%4), 2(t%4)+1 at column t/4 */
      put(L,MX(0xf0c8,246,0,0));
      put(L,MX(0x0400,247,246,3)); put(L,MX(0x3848,247,247,1));   /* 2(t%4) */
      put(L,MX(0x3828,248,246,2)); put(L,MX(0x3848,248,248,1));   /* byte 2(t/4) */
      for(u32 m=0;m<cnt;m++){
        for(u32 h=0;h<2;h++){
          put(L,MX(0x1c00,249,247,m*8+h));
          t_shfl(L,250,ad,249);
          put(L,MX(0x5c10,250,250,248));
          put(L,MX(0xef48,251+h,250,0)|(u64)off<<20|2ull<<48); }   /* LDS.U16 */
        t_pack(L,d+m,252,251); }
      return 1; }
    put(L,MX(0xf0c8,250,0,0));
    put(L,MX(0x3828,251,250,2));                                   /* row t/4 */
    put(L,MX(0x0400,250,250,3)); put(L,MX(0x3848,250,250,2));     /* column byte 4(t%4) */
    for(u32 m=0;m<cnt;m++){
      u32 lane=251; if(m){ put(L,MX(0x1c00,252,251,m*8)); lane=252; }
      t_shfl(L,253,ad,lane);
      put(L,MX(0x5c10,253,253,250));
      put(L,MX(0xef48,d+m,253,0)|(u64)off<<20|4ull<<48); }         /* LDS.32 */
    return 1; }
  case 0x240: case 0x840: { /* HMNMX2 Rd, Ra, Rb|imm, Pp: per-half min/max through f32 (0x840: b = two immediate halves) */
    if((op12==0x240 && F(w,9,3)!=1) || F(w,76,11) || F(w,91,1)) return 0;
    const u32 ra=F(w,24,8), sa=F(w,74,2); u32 rb=F(w,32,8), sb=F(w,60,2);
    if(op12==0x840){ mov32i(L,253,F(w,32,32)); rb=253; sb=0; }
    if(sa==1 || sb==1) return 0;
    gr(L,ra); if(rb!=253) gr(L,rb);
    for(u32 l=0;l<2;l++){
      t_h2f(L,249,ra, sa==3 || (sa==0 && l==1), (int)F(w,72,1),(int)F(w,73,1));
      t_h2f(L,250,rb, sb==3 || (sb==0 && l==1), op12==0x840? 0 : (int)F(w,63,1), op12==0x840? 0 : (int)F(w,62,1));
      put(L,MX(0x5c60,251+l,249,250)|(u64)F(w,87,3)<<39|(u64)F(w,90,1)<<42);
      t_f2h(L,251+l); }
    t_pack(L,d,252,251);
    return 1; }
  }
  return 0; }
#undef MX

static void lower1i(Lw* L, const W128* w, u32 i, u32 n){
  u32 op12=F(w,0,12), op9=op12&0x1FF, form=F(w,9,3);
  u32 pg=F(w,12,3), pn=F(w,15,1);
  u32 d=F(w,16,8);
  if(!w->lo && !w->hi){ put(L,P("0101000010110---")); return; }   /* zero padding (NVN2 leaves 0x30 bytes after the header) */
  int uni= ((op9&0x180)==0x080 && F(w,91,1)) || op12==0xc82 || op12==0x882;   /* uniform ALU copies (0x08x..0x0bx), UMOV */
  u32 o9= uni? (op9&0x17F) : op9;
  { int uop= uni || op12==0x886 || op12==0x89c || op12==0x883 || op12==0x9c3 || op12==0xab9 || op12==0xabb;
    if(uop && pg!=7){ pg=upm(pg); if(pg>7){ untr(L,i,op12); return; } } }
  L->guard=FLD(pg,16)|FLD(pn,19);
  if(uni || op12==0x9c3 || op12==0xab9 || op12==0xabb) d=ur(d); else gr(L,d);   /* S2UR, ULDC write uniform registers too */
  Op a=src0(L,w,uni), b, c;
  /* ------------------------------------------------ ALU (9 bit opcode + form) */
  if(op12<0x200 || (op12&0xE00)==0x200 || (op12&0xE00)==0x400 || (op12&0xE00)==0x600 || (op12&0xE00)==0x800 || (op12&0xE00)==0xA00 || (op12&0xE00)==0xC00 || (op12&0xE00)==0xE00){
    switch(o9){
    case 0x002: /* MOV */
      b=slot32(L,w,form);
      if(b.k==K_I) mov32i(L,d,b.v); else if(b.k==K_C) movc(L,d,b.idx,b.off); else movr(L,d,b.v);
      return;
    case 0x010: { /* IADD3 (.X at 74, carry out pred at 81) */
      bc(L,w,form,uni,&b,&c); int x=F(w,74,1); u32 cop=F(w,81,3);
      if(c.k==K_R && c.v==RZ && (x || cop!=7)){   /* 2 sources with carry: IADD.CC / IADD.X */
        u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110000010---","0100110000010---","0011100-00010---"};
        put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(a.neg,49)|FLD(b.neg,48)|FLD(x,43)|FLD(cop!=7,47)); return; }
      if(c.k!=K_R) toreg(L,&c,S2);
      u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"010111001100----","010011001100----","0011100-1100----"};
      put(L,P(pt[f])|bb|FLD(c.v,39)|FLD(a.v,8)|d|FLD(a.neg,51)|FLD(b.neg,50)|FLD(c.neg,49)); return; }
    case 0x012: { /* LOP3 */
      bc(L,w,form,uni,&b,&c); u32 lut=F(w,72,8), po=F(w,81,3); if(uni){ po=upm(po); if(po>7){ untr(L,i,op12); return; } }
      if(c.k!=K_R) toreg(L,&c,S2);
      if(po!=7 && b.k!=K_R) toreg(L,&b,S1);
      u64 bb; int f=mb(L,&b,0,&bb,S1);
      if(f==0) put(L,P("0101101111100---")|bb|FLD(c.v,39)|FLD(a.v,8)|d|FLD(lut,28)|FLD(po,48)|FLD(3,36));
      else put(L,P(f==1? "0000001---------" : "001111----------")|bb|FLD(c.v,39)|FLD(a.v,8)|d|FLD(lut,48));
      return; }
    case 0x019: { /* SHF */
      bc(L,w,form,uni,&b,&c); u32 ty=F(w,73,2); int right=F(w,76,1), hi=F(w,80,1), wrap=F(w,75,1);
      if(c.k!=K_R) toreg(L,&c,S2);
      if(b.k==K_C) toreg(L,&b,S1);
      if(!right && !hi){ /* lo << s */
        u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110001001---","0100110001001---","0011100-01001---"};
        put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(wrap,39)); return; }
      if(right && hi){ /* hi >> s */
        u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110000101---","0100110000101---","0011100-00101---"};
        put(L,P(pt[f])|bb|FLD(c.v,8)|d|FLD(wrap,39)|FLD(ty==0||ty==2,48)); return; }
      if(b.k==K_I){ put(L,P(right? "0011100-11111---" : "0011011-11111---")|FLD(b.v&63,20)|FLD(c.v,39)|FLD(a.v,8)|d); return; }
      put(L,P(right? "0101110011111---" : "0101101111111---")|FLD(b.v,20)|FLD(c.v,39)|FLD(a.v,8)|d); return; }
    case 0x025: { /* IMAD.WIDE(.U32) Rd:Rd+1 = a * b + Rc:Rc+1 (signed when bit 73), b a register or an immediate
                     (Ocarina of Time's pointer + offset math). our own pseudo op, shader.c does the 64 bit math */
      bc(L,w,form,uni,&b,&c); int sg=F(w,73,1);
      if(!uni && c.k==K_C && F(w,81,3)==7 && d!=RZ){ movc(L,SB,c.idx,c.off); movc(L,S1,c.idx,c.off+4); c.k=K_R; c.v=SB; }   /* (starfox) c = cbuf pair (0x625) */
      if(uni || F(w,81,3)!=7 || d==RZ || c.k!=K_R || (c.v!=RZ && (c.v&1))){ untr(L,i,op12); return; }
      if(b.k!=K_R) toreg(L,&b,S1);
      gr(L,d+1); put(L,P("1111000000010---")|d|FLD(a.v,8)|FLD(b.v,20)|FLD(c.v,39)|FLD(sg,48)); return; }
    case 0x024: case 0x027: { /* IMAD / IMAD.HI */
      bc(L,w,form,uni,&b,&c); int sg=F(w,73,1), hi= o9==0x027;
      if(!hi && a.v==RZ && b.k==K_R && b.v==RZ){ /* IMAD.MOV */
        if(c.k==K_I) mov32i(L,d,c.v); else if(c.k==K_C) movc(L,d,c.idx,c.off); else movr(L,d,c.v); return; }
      if(c.k==K_I || (c.k==K_C && b.k!=K_R)) toreg(L,&c,S2);
      u64 hb= hi? FLD(1,54)|FLD(sg,48)|FLD(sg,53) : 0;
      if(c.k==K_C){ put(L,P("010100100-------")|FLD(b.v,39)|FLD(c.idx,34)|FLD((c.off>>2)&0x3FFF,20)|FLD(a.v,8)|d|hb); return; }
      u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"010110100-------","010010100-------","0011010-0-------"};
      put(L,P(pt[f])|bb|FLD(c.v,39)|FLD(a.v,8)|d|hb); return; }
    case 0x00c: { /* ISETP */
      if(F(w,72,1)){ untr(L,i,op12); return; }    /* .EX (64 bit compare) */
      b=slot32(L,w,form); if(uni && form==1) b.v=ur(F(w,32,6));
      u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"010110110110----","010010110110----","0011011-0110----"};
      u32 p1=F(w,81,3), p2=F(w,84,3), pc=F(w,87,3), pcn=F(w,90,1);
      if(uni){ p1=upm(p1); p2=upm(p2); pc=upm(pc); if(p1>7||p2>7||pc>7){ untr(L,i,op12); return; } }
      put(L,P(pt[f])|bb|FLD(a.v,8)|FLD(p1,3)|FLD(p2,0)|FLD(pc,39)|FLD(pcn,42)|FLD(F(w,74,2),45)|FLD(F(w,73,1),48)|FLD(F(w,76,3),49)); return; }
    case 0x00b: { /* FSETP */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"010110111011----","010010111011----","0011011-1011----"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|FLD(F(w,81,3),3)|FLD(F(w,84,3),0)|FLD(F(w,87,3),39)|FLD(F(w,90,1),42)|FLD(F(w,74,2),45)|FLD(F(w,76,4),48)|
          FLD(a.neg,43)|FLD(a.abs,7)|FLD(b.neg,6)|FLD(b.abs,44)|FLD(F(w,80,1),47)); return; }
    case 0x01a: { /* SGXT: sign/zero extend from b bits -> BFE with position 0, length b */
      b=slot32(L,w,form); if(uni && form==1) b.v=ur(F(w,32,6)); int sg=F(w,73,1);
      if(b.k==K_I){ put(L,P("0011100-00000---")|FLD(((b.v&0xFF)<<8)&0x7FFFF,20)|FLD(a.v,8)|d|FLD(sg,48)); return; }
      u32 r=toreg(L,&b,S1); put(L,P("0011100-01001---")|FLD(8,20)|FLD(r,8)|S1);   /* S1 = b << 8 */
      put(L,P("0101110000000---")|FLD(S1,20)|FLD(a.v,8)|d|FLD(sg,48)); return; }
    case 0x03e: if(uni){ /* UBREV */
      u32 s=ur(F(w,32,6)); put(L,P("0011100-00101---")|FLD(s,8)|d|FLD(1,39)|FLD(1,40)); return; }
      { /* F2FP.PACK_AB: d = half(a) << 16 | half(b) */
      b=slot32(L,w,form); u32 rb=toreg(L,&b,S1);
      put(L,P("0101110010101---")|FLD(rb,20)|SA|FLD(1,8)|FLD(2,10));            /* SA = f16(b) */
      if(a.v==RZ){ movr(L,d,SA); return; }
      put(L,P("0101110010101---")|FLD(a.v,20)|SB|FLD(1,8)|FLD(2,10));           /* SB = f16(a) */
      put(L,P("0011100-01001---")|FLD(16,20)|FLD(SB,8)|SB);                     /* SB <<= 16 */
      put(L,P("0101101111100---")|FLD(SB,20)|FLD(RZ,39)|FLD(SA,8)|d|FLD(0xFC,28)|FLD(7,48)|FLD(3,36)); return; }
    case 0x00a: { /* FSET (.BF: 1.0 / 0.0) */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"01011000--------","01001000--------","0011000---------"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(F(w,87,3),39)|FLD(F(w,90,1),42)|FLD(F(w,74,2),45)|FLD(F(w,76,4),48)|FLD(1,52)|
          FLD(a.neg,43)|FLD(a.abs,54)|FLD(b.neg,53)|FLD(b.abs,44)|FLD(F(w,80,1),55)); return; }
    case 0x03d: if(uni){ /* UFLO */
      u32 s=ur(F(w,32,6)); put(L,P("0101110000110---")|FLD(s,20)|d|FLD(F(w,63,1),40)|FLD(F(w,73,1),48)|FLD(F(w,74,1),41)); return; } break;
    case 0x03f: if(uni){ /* UPOPC */
      u32 s=ur(F(w,32,6)); put(L,P("0101110000001---")|FLD(s,20)|d|FLD(F(w,63,1),40)); return; } break;
    case 0x021: { /* FADD */
      b=slot32(L,w,form); u32 sat=F(w,77,1);
      if(b.k==K_I && sat) toreg(L,&b,S1);   /* FADD32I has no .SAT */
      u32 ftz= fz_mode(w)!=0;
      if(b.k==K_I){ put(L,P("000010----------")|FLD(b.v,20)|FLD(a.v,8)|d|FLD(a.neg,56)|FLD(a.abs,54)|FLD(ftz,55)); return; }
      u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"0101110001011---","0100110001011---","0011100-01011---"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(a.neg,48)|FLD(a.abs,46)|FLD(b.neg,45)|FLD(b.abs,49)|FLD(sat,50)|FLD(ftz,44)); return; }
    case 0x020: { /* FMUL */
      b=slot32(L,w,form); u32 sat=F(w,77,1), pdiv=F(w,84,3);
      static const u8 scale[8]={0,3,2,1,0,6,5,4};   /* Ampere D8..M8 -> Maxwell's scale order */
      if(a.abs){ fmod_fix(L,&a,SA); } if(b.abs){ fmod_fix(L,&b,SB); }
      int ng=a.neg^b.neg;
      /* FMUL32I has no scale field, a scaled immediate goes through a register */
      if(b.k==K_I && pdiv==4){ u32 v=b.v^(ng? 0x80000000u : 0); put(L,P("00011110--------")|FLD(v,20)|FLD(a.v,8)|d|FLD(sat,55)|FLD(fz_mode(w),53)); return; }   /* (starfox) FMZ/FTZ kept (bit 53), they were dropped here */
      if(b.k==K_I) toreg(L,&b,S1);
      u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"0101110001101---","0100110001101---","0011100-01101---"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(ng,48)|FLD(sat,50)|FLD(scale[pdiv],41)|FLD(fz_mode(w),44)); return; }
    case 0x023: { /* FFMA */
      bc(L,w,form,0,&b,&c); u32 sat=F(w,77,1); u64 fmz=FLD(fz_mode(w),53);
      if(a.abs) fmod_fix(L,&a,SA);
      if(b.abs) fmod_fix(L,&b,SB);
      if(c.abs) fmod_fix(L,&c,S2);
      int ng=a.neg^b.neg;
      if(c.k==K_I) toreg(L,&c,S2);
      if(c.k==K_C){ if(b.k!=K_R) toreg(L,&b,S1);
        put(L,P("010100011-------")|FLD(b.v,39)|FLD(c.idx,34)|FLD((c.off>>2)&0x3FFF,20)|FLD(a.v,8)|d|FLD(ng,48)|FLD(c.neg,49)|FLD(sat,50)|fmz); return; }
      if(b.k==K_I && !fits20f(b.v) && c.v==d && !b.neg){
        put(L,P("000011----------")|FLD(b.v,20)|FLD(a.v,8)|d|FLD(a.neg,56)|FLD(c.neg,57)|FLD(sat,55)|fmz); return; }
      u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"010110011-------","010010011-------","0011001-1-------"};
      put(L,P(pt[f])|bb|FLD(c.v,39)|FLD(a.v,8)|d|FLD(ng,48)|FLD(c.neg,49)|FLD(sat,50)|fmz); return; }
    case 0x009: { /* FMNMX */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"0101110001100---","0100110001100---","0011100-01100---"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(F(w,87,3),39)|FLD(F(w,90,1),42)|FLD(a.neg,48)|FLD(a.abs,46)|FLD(b.neg,45)|FLD(b.abs,49)); return; }
    case 0x007: case 0x008: { /* SEL, FSEL */
      b=slot32(L,w,form); if(uni && form==1) b.v=ur(F(w,32,6));
      if(o9==0x008){ fmod_fix(L,&a,SA); fmod_fix(L,&b,SB); }
      u32 sp=F(w,87,3); if(uni){ sp=upm(sp); if(sp>7){ untr(L,i,op12); return; } }
      u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110010100---","0100110010100---","0011100-10100---"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(sp,39)|FLD(F(w,90,1),42)); return; }
    case 0x017: { /* IMNMX */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110000100---","0100110000100---","0011100-00100---"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(F(w,87,3),39)|FLD(F(w,90,1),42)|FLD(F(w,73,1),48)); return; }
    case 0x016: { /* PRMT (index mode) */
      if(F(w,72,3)){ untr(L,i,op12); return; }
      bc(L,w,form,uni,&b,&c); if(c.k!=K_R) toreg(L,&c,S2);
      /* (starfox) the immediate form stays: Eden's PRMT (edenvk byte_permute.cpp) turns a constant selector into
         masks/shifts/ORs that its bindless texture tracker can follow (through a register it couldn't) */
      u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"010110111100----","010010111100----","0011011-1100----"};
      put(L,P(pt[f])|bb|FLD(c.v,39)|FLD(a.v,8)|d); return; }
    case 0x011: { /* LEA / LEA.HI (the carry of .X is dropped) */
      bc(L,w,form,uni,&b,&c); u32 sh=F(w,75,5); int hi=F(w,80,1);
      if(hi){ if(c.k!=K_R) toreg(L,&c,S2); if(b.k!=K_R && b.k!=K_C) toreg(L,&b,S1);
        /* (starfox) bits 48-50 = PT (7), as in the LEA below: left at 0 they named P0 as a carry predicate and Eden's
           translator refused the program ("LEA.HI Pred is not implemented"), so every pipeline using it was dropped:
           ~45 programs, most of Star Fox's cockpit cutscene draws */
        if(b.k==K_C) put(L,P("000110----------")|FLD(b.idx,34)|FLD((b.off>>2)&0x3FFF,20)|FLD(c.v,39)|FLD(a.v,8)|d|FLD(sh,51)|FLD(F(w,72,1),56)|FLD(7,48));
        else put(L,P("0101101111011---")|FLD(b.v,20)|FLD(c.v,39)|FLD(a.v,8)|d|FLD(sh,28)|FLD(F(w,72,1),37)|FLD(7,48));
        return; }
      if(b.neg && b.k!=K_I){ /* LEA Rd, Ra, -Rb (bit 63): Maxwell's LEA can't negate Rb, ISCADD can (bit 48). MKW's
                                alpha dither computes a*255 as (a << 8) - a and cut the wrong pixels with the sign lost */
        int nb=b.neg; if(b.k!=K_R) toreg(L,&b,S1);
        put(L,P("0101110000011---")|FLD(b.v,20)|FLD(a.v,8)|d|FLD(sh,39)|FLD(nb,48)|FLD(F(w,72,1),49)); return; }
      u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101101111010---","010010111101----","0011011-11010---"};
      put(L,P(pt[f])|bb|FLD(a.v,8)|d|FLD(sh,39)|FLD(F(w,72,1),45)|FLD(7,48)); return; }
    case 0x013: { /* IABS -> I2I.S32.S32 |x| */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110011100---","0100110011100---","0011100-11100---"};
      put(L,P(pt[f])|bb|d|FLD(2,8)|FLD(2,10)|FLD(1,12)|FLD(1,13)|FLD(1,49)); return; }
    case 0x108: { /* MUFU */
      b=slot32(L,w,form); u32 fn=F(w,74,6);
      if(fn==6||fn==7||fn>9||F(w,73,1)){ untr(L,i,op12); return; }   /* 9: TANH (Fire Emblem), shader.c knows it */
      if(fn<=1) fmod_fix(L,&b,S1);   /* -x / |x| applied before the 2pi scale: the Maxwell MUFU below gets no modifiers for SIN/COS */
      u32 s=toreg(L,&b,S1);
      if(fn<=1){ put(L,P("00011110--------")|FLD(0x40C90FDBu,20)|FLD(s,8)|S2); s=S2; } /* Ampere takes x/2pi, shader.c's sin/cos radians */
      put(L,P("0101000010000---")|FLD(fn,20)|FLD(s,8)|d|FLD(fn<=1? 0 : b.neg,48)|FLD(fn<=1? 0 : b.abs,46)); return; }
    case 0x106: { /* I2F */
      b=slot32(L,w,form); u32 sel=b.k==K_I? 0 : F(w,60,2); if(F(w,84,2)==1) sel=(sel&1)<<1; u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110010111---","0100110010111---","0011100-10111---"};
      put(L,P(pt[f])|bb|d|FLD(F(w,75,2),8)|FLD(F(w,84,2),10)|FLD(F(w,74,1),13)|FLD(F(w,78,2),39)|FLD(sel,41)); return; }
    case 0x045: { /* I2FP.F32.S32/U32 (Ampere): I2F with the sizes fixed at 32 bits, signed in bit 74, rounding 78-79.
                    Mario Kart World's last pass builds its texcoords with it (the screen came out one flat colour) */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110010111---","0100110010111---","0011100-10111---"};
      put(L,P(pt[f])|bb|d|FLD(2,8)|FLD(2,10)|FLD(F(w,74,1),13)|FLD(F(w,78,2),39)); return; }
    case 0x105: { /* F2I */
      b=slot32(L,w,form); u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"0101110010110---","0100110010110---","0011100-10110---"};
      put(L,P(pt[f])|bb|d|FLD(F(w,75,2),8)|FLD(F(w,84,2),10)|FLD(F(w,72,1),12)|FLD(F(w,78,2),39)|FLD(b.neg,49)|FLD(b.abs,45)); return; }
    case 0x104: case 0x107: { /* F2F, FRND */
      b=slot32(L,w,form); u32 sel=b.k==K_I? 0 : F(w,60,1); u64 bb; int f=mb(L,&b,1,&bb,S1); static const char* pt[3]={"0101110010101---","0100110010101---","0011100-10101---"};
      put(L,P(pt[f])|bb|d|FLD(F(w,75,2),8)|FLD(F(w,84,2),10)|FLD(F(w,78,2),39)|FLD(o9==0x107,42)|FLD(sel,41)|FLD(b.neg,45)|FLD(b.abs,49)); return; }
    case 0x109: { /* POPC */
      b=slot32(L,w,form); int nt=b.neg; b.neg=0; u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110000001---","0100110000001---","0011100-00001---"};
      put(L,P(pt[f])|bb|d|FLD(nt,40)); return; }
    case 0x100: { /* FLO */
      b=slot32(L,w,form); int nt=b.neg; b.neg=0; u64 bb; int f=mb(L,&b,0,&bb,S1); static const char* pt[3]={"0101110000110---","0100110000110---","0011100-00110---"};
      put(L,P(pt[f])|bb|d|FLD(nt,40)|FLD(F(w,73,1),48)|FLD(F(w,74,1),41)); return; }
    case 0x101: { /* BREV -> SHR.W with the reverse bit, by 0 */
      b=slot32(L,w,form); u32 s=toreg(L,&b,S1); put(L,P("0011100-00101---")|FLD(s,8)|d|FLD(1,39)|FLD(1,40)); return; }
    case 0x032: case 0x033: case 0x026: if(lower_half(L,w,i,op12,d)) return; untr(L,i,op12); return;
    case 0x030: { /* HADD2, register form (the HUD glyph shader turns its coverage into a float with it) */
      if(form!=1){ untr(L,i,op12); return; }
      u32 rb=gr(L,F(w,32,8));
      put(L,P("0101110100010---")|FLD(a.v,8)|FLD(rb,20)|d|FLD(F(w,74,2),47)|FLD(F(w,60,2),28)|
          FLD(F(w,72,1),43)|FLD(F(w,73,1),44)|FLD(F(w,63,1),31)|FLD(F(w,62,1),30)|FLD(F(w,77,1),32)|FLD(F(w,78,1),49)); return; }
    case 0x034: { /* (starfox) HSETP2, register form (nvdisasm bit-mapped): b swizzle 60-61, |b| 62, -b 63, bop 69-70,
                     H_AND 71, -a 72, |a| 73, a swizzle 74-75, compare 76-79 (Maxwell's codes), FTZ 80, Pd 81-83, Pd2 84-86,
                     combine 87-89 (+90 negate). It was untranslated, so its predicate was never written and the lit-material
                     FS read a stale P0 (Star Fox's lit objects went black once the TEX sparse predicate stopped clobbering it).
                     SWR_SM86_HSETP2_OLD=1 = untranslated as before */
      static int ho=-1; if(ho<0) ho= getenv("SWR_SM86_HSETP2_OLD")!=NULL;
      if(form!=1 || uni || ho){ untr(L,i,op12); return; }
      u32 rb=gr(L,F(w,32,8));
      put(L,P("0101110100100---")|FLD(a.v,8)|FLD(rb,20)|FLD(F(w,81,3),3)|FLD(F(w,84,3),0)|FLD(F(w,87,3),39)|FLD(F(w,90,1),42)|
          FLD(F(w,69,2),45)|FLD(F(w,71,1),49)|FLD(F(w,72,1),43)|FLD(F(w,73,1),44)|FLD(F(w,74,2),47)|FLD(F(w,76,4),35)|
          FLD(F(w,80,1),6)|FLD(F(w,60,2),28)|FLD(F(w,62,1),30)|FLD(F(w,63,1),31)); return; }
    case 0x031: case 0x035: { /* HFMA2 used as a move: HFMA2.MMA Rd, -RZ, RZ, imm */
      bc(L,w,form,0,&b,&c);
      if(a.v==RZ && b.k==K_R && b.v==RZ){ if(c.k==K_I) mov32i(L,d,c.v); else if(c.k==K_C) movc(L,d,c.idx,c.off); else movr(L,d,c.v); return; }
      if(a.v==RZ && b.k==K_I && b.v==0 && c.k==K_R){ movr(L,d,c.v); return; }
      if(lower_half(L,w,i,op12,d)) return;
      untr(L,i,op12); return; }
    case 0x148: return;   /* WARPSYNC */
    case 0x022: { /* FSWZADD (immediate lane codes only): the quad add behind derivatives. Ampere's lane codes 1 and 2
                     are Maxwell's 2 and 1 (a-b / b-a), the rest is the same instruction */
      if(op12!=0x822) break; u32 sw=F(w,32,32); if(sw>0xFF || F(w,72,8)){ untr(L,i,op12); return; }
      u32 mx=((sw&0x55)<<1)|((sw&0xAA)>>1);
      put(L,P("0101000011111---")|FLD(gr(L,F(w,24,8)),8)|FLD(gr(L,F(w,64,8)),20)|FLD(mx,28)|d); return; }
    default: break; }
  }
  /* ------------------------------------------------ everything else (12 bit opcodes) */
  { /* (debug) SWR_SM86_ZERO_AT=<hex byte offset>[,...]: in programs with tensor ops, that instruction writes 0 to Rd instead */
    static int nz=-1; static u32 zo[8]; if(nz<0){ nz=0; const char* e=getenv("SWR_SM86_ZERO_AT"); while(e && *e && nz<8){ char* q; zo[nz++]=(u32)strtoul(e,&q,16); e= *q==','? q+1 : q; if(q==e && *q!=',') break; } }
    if(g_tens) for(int k=0;k<nz;k++) if(zo[k]==i*16){ movr(L,d,RZ); if(op12==0x23c) movr(L,d+1,RZ); return; } }
  if((op12==0x23c || op12==0x23a || op12==0x83b || op12==0x240 || op12==0x840) && lower_tensor(L,w,i,op12,d)) return;

  switch(op12){
  case 0x919: case 0x9c3: put(L,P("1111000011001---")|FLD(F(w,72,8),20)|d); return;               /* S2R, S2UR */
  case 0x805: put(L,P("0101000011001---")|FLD(F(w,72,8),20)|d); return;                         /* CS2R */
  case 0xb82: case 0xab9: case 0xabb: { /* LDC, ULDC, ULDC indexed by a uniform register (c[bank][URi + off]) */
    u32 sz=F(w,73,3), ra= op12==0xab9? RZ : op12==0xabb? (F(w,24,6)==63? RZ : ur(F(w,24,6))) : gr(L,F(w,24,8)); i32 off=(int16_t)F(w,38,16); u32 idx=F(w,54,5);
    if(sz==6){ for(int k=0;k<2;k++) put(L,P("1110111110010---")|FLD(ra,8)|(d==RZ? RZ : d+2*k)|FLD(idx,36)|FLD((u32)(off+8*k)&0xFFFF,20)|FLD(5,48)); return; }
    put(L,P("1110111110010---")|FLD(ra,8)|d|FLD(idx,36)|FLD((u32)off&0xFFFF,20)|FLD(sz,48)); return; }
  case 0x326: { /* IPA */
    u32 freq=F(w,78,2); put(L,P("11100000--------")|FLD(F(w,64,8),30)|FLD(RZ,8)|FLD(RZ,20)|FLD(RZ,39)|d|FLD(freq==1? 2 : 0,54)|FLD(F(w,76,2)==1,52)); return; }
  case 0x321: { /* ALD */
    u32 vtx=gr(L,F(w,32,8)), off=gr(L,F(w,24,8));
    put(L,P("1110111111011---")|FLD(F(w,40,10),20)|FLD(F(w,74,2),47)|FLD(F(w,79,1),32)|FLD(vtx!=RZ? vtx : off,8)|FLD(vtx,39)|d|FLD(F(w,77,1),31)); return; }
  case 0x322: { /* AST */
    u32 data=gr(L,F(w,32,8)), vtx=gr(L,F(w,64,8)), off=gr(L,F(w,24,8));
    put(L,P("1110111111110---")|FLD(F(w,40,10),20)|FLD(F(w,74,2),47)|FLD(off,8)|FLD(vtx,39)|data|FLD(F(w,77,1),31)); return; }
  case 0x95b: put(L,P("111000110011----")|0xF); return;                                         /* KILL */
  case 0x94d: put(L,P("111000110000----")|0xF); return;                                         /* EXIT */
  case 0x547: { u32 up=upm(F(w,24,3)); if(up>7){ untr(L,i,op12); return; }   /* BRA.U with a uniform predicate */
    if(pg!=7 || pn){ untr(L,i,op12); return; } L->guard=FLD(up,16)|FLD(F(w,27,1),19); op12=0x947; }
    /* fall through */
  case 0x944: case 0x947: case 0x945: { /* CALL (MKW only calls blocks that never return: a jump), BRA, BSSY */
    /* (starfox) BSSY/BSYNC as SSY/SYNC broke Eden's flow stack: BREAK is a NOP, so a BRA out of a BSSY region left its
       token behind, an outer BSYNC popped the wrong one ("Token could not be found", draws dropped), and SYNC jumps to
       the BSSY target where BSYNC falls through. Now both are NOPs and the flow comes from the BRAs (Eglantine's
       lower_to_maxwell does the same). SWR_SM86_BSSY_SSY=1 = the old SSY/SYNC lowering */
    { static int old=-1; if(old<0) old= getenv("SWR_SM86_BSSY_SSY")!=NULL; if(op12==0x945 && !old){ put(L,P("0101000010110---")); return; } }
    /* BRA's offset low bits: 1 .U, 2 .DIV (taken when the warp has diverged), 3 .CONV (when the active threads are the
       mask in bit 91's uniform register). they guard warp synchronous fast paths; threads run converged here, so
       .DIV is never taken and .CONV always is (as Lichii does) */
    if(op12==0x947 && F(w,0,12)==0x947 && F(w,32,2)==2){ if(F(w,91,1)){ untr(L,i,op12); return; } return; }
    if(op12==0x947 && F(w,0,12)==0x947 && F(w,32,2)<=1 && F(w,91,1)){ untr(L,i,op12); return; }
    if(op12==0x944) op12=0x947;
    int64_t off; if(op12==0x947){ off=(int64_t)((((u64)F(w,34,30))|((u64)F(w,64,18)<<30))<<16)>>16; }
    else off=(int64_t)((u64)F(w,34,30)<<34)>>34;
    int64_t t=(int64_t)i+1+off/4;      /* offsets count 32 bit words from the next instruction (NAK's get_rel_offset) */
    if(op12==0x947){ u32 cp=F(w,87,3), cn=F(w,90,1);
      if(cp!=7 || cn){ /* @Pg BRA Pc: taken when both hold. Maxwell has one predicate: @!Pg BRA over it, then @Pc BRA */
        if(pg!=7 || pn){ if(i+1>n){ untr(L,i,op12); return; }
          if(L->nfx==L->cfx){ L->cfx=L->cfx? L->cfx*2 : 64; L->fx=realloc(L->fx,L->cfx*sizeof *L->fx); }
          L->guard=FLD(pg,16)|FLD(!pn,19); L->fx[L->nfx].at=L->n; L->fx[L->nfx].tgt=i+1; L->fx[L->nfx].kind=0; L->nfx++; put(L,P("111000100100----")|0xF); }
        L->guard=FLD(cp,16)|FLD(cn,19); }
      /* bit 32 is .U (the branch is warp uniform, Bananza / Fast Fusion): only a hint for us. bits 82-86 and 92+ are
         convergence modes we don't model; bit 91 names a convergence mask register (B0..), a plain jump here */
      if(F(w,0,12)==0x947 && (F(w,82,5) || F(w,92,13))){ untr(L,i,op12); return; } }   /* CALL sets bit 86 */
    if(t<0 || t>(int64_t)n){ untr(L,i,op12); return; }
    if(L->nfx==L->cfx){ L->cfx=L->cfx? L->cfx*2 : 64; L->fx=realloc(L->fx,L->cfx*sizeof *L->fx); }
    L->fx[L->nfx].at=L->n; L->fx[L->nfx].tgt=(u32)t; L->fx[L->nfx].kind=op12==0x945; L->nfx++;
    put(L, op12==0x947? P("111000100100----")|0xF : P("111000101001----")); return; }
  case 0x950: { /* RET: CALL is lowered as a jump, so a function called from one place returns with a jump back there */
    int t= (g_ret && i<g_nret)? g_ret[i] : -1;
    if(t==-2 && pg==7){ /* RET Ra with an absolute target (pc + 16 + offset == 0, as the Fire Emblem / Fast Fusion
                           libraries do): a jump on the link register's value over the return points */
      int64_t rel=(int64_t)((((u64)F(w,32,32))|((u64)F(w,64,18)<<32))<<14)>>14;
      if((int64_t)i*16+16+rel==0 && F(w,24,8)!=RZ){ put(L,P("111000100101----")|0xF|FLD(gr(L,F(w,24,8)),8)|FLD(SM86_RET_NATIVE,20)); return; } }
    if(t<0 || pg!=7){ untr(L,i,op12); return; }
    if(L->nfx==L->cfx){ L->cfx=L->cfx? L->cfx*2 : 64; L->fx=realloc(L->fx,L->cfx*sizeof *L->fx); }
    L->fx[L->nfx].at=L->n; L->fx[L->nfx].tgt=(u32)t; L->fx[L->nfx].kind=0; L->nfx++; put(L,P("111000100100----")|0xF); return; }
  case 0x941: { static int old=-1; if(old<0) old= getenv("SWR_SM86_BSSY_SSY")!=NULL;                  /* BSYNC: NOP (see BSSY) */
    if(old) put(L,P("1111000011111---")|0xF); else put(L,P("0101000010110---")); return; }
  case 0x804: { /* R2P PR, Ra, immediate mask, byte select (bits 76-77): predicates from register bits (UI vertex shaders
                   of Mario Kart World pick their texcoord path this way) */
    u32 mask=F(w,32,32); if(F(w,16,8) || mask>0x7F){ untr(L,i,op12); return; }
    put(L,P("0011100011110---")|FLD(gr(L,F(w,24,8)),8)|FLD(mask,20)|FLD(F(w,76,2),41)); return; }
  case 0x98e: case 0x3a8: case 0x9a8: { /* RED / ATOMG: global atomics (types 0 u32, 1 s32, 3 f32 go through; ops ADD MIN MAX INC DEC AND OR XOR as Maxwell) */
    u32 addr=gr(L,F(w,24,8)), data=gr(L,F(w,32,8)), ty=F(w,73,3), aop=F(w,87,4); i32 off=(i32)(F(w,40,24)<<8)>>8;
    if(aop>7 || (ty!=0 && ty!=1 && ty!=3) || off<-(1<<19) || off>=(1<<19)){ untr(L,i,op12); return; }
    /* (starfox) address bits checked with nvdisasm -b SM86 (RED/ATOMG): UR at 64-69, bit 71 = the UR is a memory
       descriptor (1) / a 64-bit base added to Ra (0), bit 91 = Ra.64. Was: a 32-bit add of UR's low word on ATOMG when
       bit 91 was set (the wrong bit), so global atomics lost their high address word like LDG did. Now the 64-bit sum
       goes into SB:S1 (UR first for Eden's tracker). SWR_SM86_LDG_OLD=1 = the old lowering */
    { static int old=-1; if(old<0) old= getenv("SWR_SM86_LDG_OLD")!=NULL;
      if(old){ if(op12==0x9a8 && F(w,91,1) && (F(w,64,6)&63)!=63){ put(L,P("0101110000010---")|FLD(addr,8)|FLD(ur(F(w,64,6)),20)|S2); addr=S2; } }
      else if(op12!=0x3a8){
        u32 ua=F(w,64,6); int a64=F(w,91,1), desc=F(w,71,1);
        if(ua!=63 && !desc){
          put(L,P("0101110000010---")|FLD(ur(ua),8)|FLD(addr,20)|SB|FLD(1,47));
          put(L,P("0101110000010---")|FLD(ur(ua)+1,8)|FLD(a64 && addr!=RZ? addr+1 : RZ,20)|S1|FLD(1,43));
          addr=SB;
        } else if(!a64 && addr!=RZ){
          put(L,P("0101110010011---")|FLD(0xF,39)|FLD(addr,20)|SB); put(L,P("0101110010011---")|FLD(0xF,39)|FLD(RZ,20)|S1); addr=SB; } } }
    if(op12==0x98e) put(L,P("1110101111111---")|FLD(addr,8)|data|FLD(ty,20)|FLD(aop,23)|FLD((u32)off&0xFFFFF,28)|FLD(1,48));
    else put(L,P("11101101--------")|FLD(addr,8)|d|FLD(data,20)|FLD(ty,49)|FLD(aop,52)|FLD((u32)off&0xFFFFF,28)|FLD(1,48));
    return; }
  case 0x243: { /* F2IP.U8.F32 Rd, Ra, Rb, RZ: Rb as a byte in bits 0-7, Ra in 8-15 (RZ: none), NaN 0, clamped to 0..255,
                   rounding from bits 78-79 (Ocarina of Time packs colours this way). pseudo op for shader.c */
    if(F(w,64,8)!=255 || F(w,32,32)>255){ untr(L,i,op12); return; }
    put(L,P("1111000000001---")|d|FLD(gr(L,F(w,24,8)),8)|FLD(gr(L,F(w,32,8)),20)|FLD(F(w,78,2),39)); return; }
  case 0xfae: { /* LDGSTS.128 [Rs + soff], [Rg.64 + goff]: an async global -> shared copy, done at once here (LDG into
                   the tex result registers, STS from them). a disabled copy (predicate at 87-89, negated by 90) stores
                   zeros */
    /* (starfox) the copy goes through R244-247: 4-aligned, Eden refuses a .128 on TO = R247 (Unaligned data registers) */
    if(g_ws){ if(g_ws_ld) ws_mark(L); g_ws_st=1; }
    const u32 LQ=244u; u32 sh=gr(L,d), gl=gr(L,F(w,24,8)); i32 goff=(i32)(F(w,32,12)<<20)>>20, soff=((i32)(F(w,48,16)<<16))>>12;
    /* two encodings: the promoted copy (negate in bit 90) and the one with a cache descriptor in a uniform register
       pair (bits 64-69, negate in bit 70; the descriptor is only a cache policy) */
    u32 w2=(u32)w->hi; int promoted=(w2 & ~0x0780003Fu)==0x08101D40u, desc=(w2 & ~0x0380007Fu)==0x0C101C00u;
    u32 ep=F(w,87,3), en= promoted? F(w,90,1) : F(w,70,1);
    if(F(w,44,4) || (!promoted && !desc) || (gl!=RZ && (gl&1))){ untr(L,i,op12); return; }
    for(u32 q=0;q<4;q++) put(L,P("0101110010011---")|FLD(0xF,39)|FLD(RZ,20)|(LQ+q));
    { u64 g=L->guard; if(ep!=7 || en) L->guard=FLD(ep,16)|FLD(en,19);
      put(L,P("1110111011010---")|FLD(gl,8)|LQ|FLD((u32)goff&0xFFFFFF,20)|FLD(6,48)|FLD(1,45)); L->guard=g; }
    put(L,P("1110111101011---")|FLD(sh,8)|LQ|FLD((u32)soff&0xFFFFFF,20)|FLD(6,48)); return; }
  case 0x949: { /* BRX Ra: jumps to (pc + 16 + offset) + Ra, Ra from a jump table (LDC). the base is usually 0, the
                   program start; MKW's vertex shaders count from 0x30. Maxwell's BRX is relative, so it gets a marker
                   offset and shader.c maps the table's entries through g_sm86_nmap (Ampere instruction -> lowered
                   word), the base from g_sm86_brxb */
    int64_t rel=(int64_t)((((u64)F(w,32,32))|((u64)F(w,64,18)<<32))<<14)>>14, base=(int64_t)i*16+16+rel;
    if(pg!=7 || pn || F(w,82,14)!=(0x03800000u>>18) || base<0 || base>=(int64_t)n*16 || (base&15)){ untr(L,i,op12); return; }
    if(base){ if(g_nbrxb>=64){ untr(L,i,op12); return; } g_brxb_at[g_nbrxb]=L->n; g_brxb_val[g_nbrxb]=(u32)base; g_nbrxb++; }
    put(L,P("111000100101----")|0xF|FLD(gr(L,F(w,24,8)),8)|FLD(SM86_BRX_NATIVE,20)); return; }
  case 0x59f: { /* SURED.D.2D.ADD.STRONG.GPU U32 with a bound handle: MKW's exposure histogram (+1 per pixel into a
                   64x17 R32UI image). same check as Eglantine's lowering: words[2]==0x0010e000, 2D, bank<18 */
    u32 hi32=(u32)(w->hi&0xFFFFFFFFu), dim=F(w,61,3), hoff=F(w,40,14), bank=F(w,54,5);
    /* (starfox) any atomic op (bits 87-90, Eden's AtomicOp order: ADD MIN MAX INC DEC AND OR XOR) and 3D (dim 5 = Eden
       Type::_3D): Star Fox's clustered light grid does SURED.D.3D.ADD/.OR into a 3D R32UI surface (nvdisasm on the dump).
       Refused before, the whole light-grid compute failed to build. SWR_SM86_SURED_OLD=1 = only MKW's 2D ADD */
    static int sold=-1; if(sold<0) sold= getenv("SWR_SM86_SURED_OLD")!=NULL;
    u32 sop= sold? 0 : F(w,87,4);
    if((sold? hi32!=0x0010e000u || dim!=3 : (hi32&~(0xFu<<23))!=0x0010e000u || (dim!=3 && dim!=5) || sop>7 || (g_tex_bank>=0 && g_tex_bank!=(int)bank)) ||
       bank>=18 || hoff>0x1FFF || F(w,59,2)){ untr(L,i,op12); return; }
    if(g_tex_bank<0) g_tex_bank=(int)bank;
    put(L,P("11101011010-----")|FLD(gr(L,F(w,32,8)),0)|FLD(gr(L,F(w,24,8)),8)|FLD(sop,24)|FLD(dim,33)|FLD(hoff&0x1FFF,36)|FLD(1,51)); return; }
  case 0x593: { /* (starfox) SUATOM.D.<dim>.<op>.STRONG.GPU Rd, [Ra], Rb with a bound handle (Star Fox's light grid:
                   SUATOM.D.3D.ADD R8, [R0], R7, c0 handle 0x24). Maxwell SUATOM.D: dest 0, coords 8, operand 20, op 29,
                   type 33, bound offset 36, U32 / IGN. bits 81-83 = PT (no predicate out) */
    u32 hi32=(u32)(w->hi&0xFFFFFFFFu), dim=F(w,61,3), hoff=F(w,40,14), bank=F(w,54,5), sop=F(w,87,4);
    if((hi32&~(0xFu<<23))!=0x001ee000u || (dim!=3 && dim!=5) || sop>8 || bank>=18 || hoff>0x1FFF || F(w,59,2) ||
       (g_tex_bank>=0 && g_tex_bank!=(int)bank)){ untr(L,i,op12); return; }
    if(g_tex_bank<0) g_tex_bank=(int)bank;
    put(L,P("111010100-------")|gr(L,d)|FLD(gr(L,F(w,24,8)),8)|FLD(gr(L,F(w,32,8)),20)|FLD(sop,29)|FLD(dim,33)|FLD(hoff&0x1FFF,36)); return; }
  case 0x998: case 0x99c: { /* SULD.P / SUST.P with the handle in a register (bits 64-71): Maxwell's SULD / SUST with the
                               handle at 39 (bit 51 clear), which shader.c tracks back to its cbuf. dims 3-5 */
    int st= op12==0x99c; u32 data= st? gr(L,F(w,32,8)) : d, crd=gr(L,F(w,24,8)), hd=gr(L,F(w,64,8));
    u32 ch=F(w,72,4), dim=F(w,61,3), w1=F(w,32,32), w2=(u32)(w->hi&0xFFFFFFFFu);
    if((w1 & ~(st? 0xE00000FFu : 0xE0000000u)) || (w2&~0xFFFu)!=(st? 0x00100000u : 0x001E0000u) || dim<3 || dim>5 || !ch ||
       (st && ch!=1 && ch!=3 && ch!=15)){ untr(L,i,op12); return; }
    put(L,P(st? "11101011001-----" : "11101011000-----")|data|FLD(crd,8)|FLD(ch,20)|FLD(dim,33)|FLD(hd,39)); return; }
  case 0xb9d: { /* SUST.D.BA.32 (byte addressed x, 2D) with a bound handle (Fast Fusion's byte stores) */
    u32 hoff=F(w,40,14), bank=F(w,54,5);
    if((u32)(w->hi&0xFFFFFFFFu)!=0x0010a900u || F(w,61,3)!=3 || F(w,16,8) || bank>=18 || hoff>0x1FFF || F(w,59,2)){ untr(L,i,op12); return; }
    if(g_tex_bank<0) g_tex_bank=(int)bank;
    put(L,P("11101011001-----")|FLD(gr(L,F(w,32,8)),0)|FLD(gr(L,F(w,24,8)),8)|FLD(4,20)|FLD(1,23)|FLD(3,33)|FLD(hoff,36)|FLD(1,51)|FLD(1,52)); return; }
  case 0xb97: case 0xb9b: { /* SULD / SUST with a bound handle (c[bank][offset]), formatted with a component mask */
    u32 dim=F(w,61,3), hoff=F(w,40,14), mask=F(w,72,4); if(!mask) mask=1;
    u32 ra=gr(L,F(w,24,8)), rd= op12==0xb9b? gr(L,F(w,32,8)) : d;
    if(dim==1 || dim>5){ untr(L,i,op12); return; }
    put(L,P(op12==0xb97? "11101011000-----" : "11101011001-----")|FLD(1,51)|FLD(dim,33)|FLD(hoff&0x1FFF,36)|FLD(mask,20)|FLD(ra,8)|rd); return; }
  case 0x806: case 0x886: { /* VOTE / VOTEU (into a uniform register): the ballot and the vote */
    u32 pd=F(w,81,3); if(op12==0x886){ d=ur(F(w,16,6)); pd=upm(pd); if(pd>7){ untr(L,i,op12); return; } }
    put(L,P("0101000011011---")|d|FLD(F(w,87,3),39)|FLD(F(w,90,1),42)|FLD(F(w,72,2),48)|FLD(pd,45)); return; }
  case 0x81c: case 0x89c: { /* PLOP3 / UPLOP3: each predicate as a 0/~0 mask, LOP3 with the same table, then != 0 */
    u32 s0=F(w,87,3), n0=F(w,90,1), s1=F(w,77,3), n1=F(w,80,1), s2=F(w,68,3), n2=F(w,71,1);
    u32 lut0=(F(w,72,5)<<3)|F(w,64,3), lut1=F(w,16,8), d0=F(w,81,3), d1=F(w,84,3);
    u32 sp[3]={s0,s1,s2}, sn[3]={n0,n1,n2}, rr[3]={S1,S2,SA};
    for(int k=0;k<3;k++){
      int un=op12==0x89c || (k==2 && F(w,67,1));
      /* a spilled uniform predicate is already a 0/~0 mask in its register */
      if(un && sp[k]!=7 && (g_upspill>>sp[k]&1)){
        movr(L,rr[k],175u-sp[k]); if(sn[k]) put(L,P("0101101111100---")|FLD(RZ,20)|FLD(RZ,39)|FLD(rr[k],8)|rr[k]|FLD(0x0F,28));
      } else {
        u32 pp=un? upm(sp[k]) : sp[k]; if(pp>7){ untr(L,i,op12); return; }
        put(L,P("0101000010001---")|rr[k]|FLD(pp,12)|FLD(sn[k],15)|FLD(7,29)|FLD(7,39));
      }
    }
    for(int k=0;k<2;k++){ u32 pdst=k? d1 : d0, lut=k? lut1 : lut0; if(pdst==7) continue;
      put(L,P("0101101111100---")|FLD(S2,20)|FLD(SA,39)|FLD(S1,8)|SB|FLD(lut,28));
      if(op12==0x89c && (g_upspill>>pdst&1)) movr(L,175u-pdst,SB);
      else { if(op12==0x89c) pdst=upm(pdst); if(pdst>7){ untr(L,i,op12); return; }
        put(L,P("0011011-0110----")|FLD(SB,8)|FLD(pdst,3)|FLD(7,0)|FLD(7,39)|FLD(5,49)); }
    }
    return; }
  case 0x803: { /* P2R Rd, PR, Ra, immediate mask (byte select 76-77) */
    u32 mask=F(w,32,32); if(mask>0x7F){ untr(L,i,op12); return; }
    put(L,P("0011100011101---")|FLD(gr(L,F(w,24,8)),8)|d|FLD(mask,20)|FLD(F(w,76,2),41)); return; }
  case 0xb69: { /* TMML with a bound handle: LOD query (Mario Kart World's terrain shaders pick their virtual texture
                   pages with it). Maxwell TMML takes the same coordinates and handle index */
    u32 dim=F(w,61,3), arr=(dim>>2)&1, type=dim&3, hoff=F(w,40,14), mask=F(w,72,4); if(!mask) mask=3;
    u32 ra=gr(L,F(w,24,8)), d1=gr(L,F(w,64,8));
    if(g_tex_bank<0) g_tex_bank=(int)F(w,54,5);
    /* (starfox) Eden's TMML throws on mask bits 2-3 ("TMML BA results"; its LOD query gives 0 there anyway): ask for
       bits 0-1 only and write 0 to the destinations of components 2-3 */
    u32 qm=mask&3;
    if(qm) put(L,P("1101111101011---")|FLD(ra,8)|FLD(RZ,20)|TO|FLD(type<<1|arr,28)|FLD(qm,31)|FLD(hoff&0x1FFF,36));
    u32 to[4]={d,d==RZ? RZ : d+1,d1,d1==RZ? RZ : d1+1}; u32 k=0, src=0;
    for(u32 q=0;q<4;q++) if(mask>>q&1){ if(to[k]!=RZ){ if(q<2) movr(L,to[k],TO+src); else put(L,P("0101110010011---")|FLD(0xF,39)|FLD(RZ,20)|to[k]); } if(q<2) src++; k++; }
    return; }
  case 0x883: { /* UP2UR URd, URZ, mask: the uniform predicates (in the predicates picked for them) as bits */
    u32 mask=F(w,32,32), dd=ur(F(w,16,6)); if(F(w,24,6)!=63 || mask>0x7F || F(w,76,2)){ untr(L,i,op12); return; }
    mov32i(L,dd,0);
    for(u32 k=0;k<7;k++) if(mask>>k&1){ u32 pp=upm(k);
      if(g_upspill>>k&1) movr(L,S1,175u-k);
      else if(pp>7) continue;
      else put(L,P("0101000010001---")|S1|FLD(pp,12)|FLD(7,29)|FLD(7,39));                              /* S1 = UPk ? ~0 : 0 */
      put(L,P("001111----------")|FLD(1u<<k,20)|FLD(dd,39)|FLD(S1,8)|dd|FLD(0xEA,48)); }         /* dd |= S1 & bit */
    return; }
  case 0x34e: /* LEPC (the program's own address) in a geometry program: only the exit handler setup reads it
                 (LEPC + offset -> the handler, installed by 0x357). The handler's work (closing the output) is
                 implicit in GLSL, so the value doesn't matter */
    if(g_sm86_stage!=1 || F(w,24,8) || F(w,32,32) || (u32)(w->hi&0xFFFFFFFFu) || pg!=7){ untr(L,i,op12); return; }
    if(d!=RZ){ mov32i(L,d,0); if(d+1<RZ) mov32i(L,d+1,0); }
    return;
  case 0x357: case 0x957: /* geometry exit handler install / its return: nothing to do (see LEPC) */
    if(g_sm86_stage!=1 || F(w,32,32) || (u32)(w->hi&0xFFFFFFFFu)){ untr(L,i,op12); return; }
    return;
  case 0x324: case 0x924: { /* OUT in a geometry program: Rd = next vertex handle, Ra handle, stream in Rb (0x324) or an
                               immediate (0x924), 78-79: 1 EMIT, 2 CUT, 3 both, 0 finalize (handler: OUT RZ, R0, RZ).
                               Maxwell's OUT_R / OUT_I take the same fields */
    u32 ty=F(w,78,2), hw2=(u32)(w->hi&0xFFFFFFFFu), w1=F(w,32,32);
    if(g_sm86_stage!=1 || (hw2&~0xC000u)){ untr(L,i,op12); return; }
    if(ty==0 && (op12!=0x324 || d!=RZ || w1!=255)){ untr(L,i,op12); return; }
    if(op12==0x324){ if(w1&~0xFFu){ untr(L,i,op12); return; }
      put(L,P("1111101111100---")|d|FLD(gr(L,F(w,24,8)),8)|FLD(gr(L,w1),20)|FLD(ty,39)); }
    else { if(w1>0x7FFFF){ untr(L,i,op12); return; }
      put(L,P("1111011011100---")|d|FLD(gr(L,F(w,24,8)),8)|FLD(w1,20)|FLD(ty,39)); }
    return; }
  case 0x923: case 0x927: { /* ISBERD / ISBEWR: task and mesh programs talk through the stage buffer. Ampere: Ra 24-31,
                               offset 40-63, ISBEWR data 32-39, .32 bit 75 (else U8), region 76-77 (3 attributes,
                               0 the map), .SKEW 78, .O 79. Maxwell has nothing like it, so it goes on as our own
                               instruction (0xEFC0, free there) that shader.c reads for the task/mesh stages:
                               data/dest 0-7, Ra 8-15, offset 20-43, .32 44, attributes 45, skew 46, .O 47, write 48 */
    /* geometry / tessellation programs: ISBERD Rd, [Ra] maps an input index to its attribute handle, which is the
       index itself for us (ALD / AST take it as the vertex) */
    if(g_sm86_stage && op12==0x923){ if(F(w,32,32) || (u32)(w->hi&0xFFFFFFFFu) || F(w,24,8)==RZ){ untr(L,i,op12); return; }
      if(d!=RZ) movr(L,d,gr(L,F(w,24,8))); return; }
    int wr= op12==0x927; u32 reg=F(w,76,2), out=F(w,79,1);
    if((reg!=0 && reg!=3) || (!wr && reg!=3)){ untr(L,i,op12); return; }
    u32 v= wr? gr(L,F(w,32,8)) : d, ra=gr(L,F(w,24,8));
    put(L,0xEFC0000000000000ull|FLD(v,0)|FLD(ra,8)|FLD(F(w,40,24),20)|FLD(F(w,75,1),44)|FLD(reg==3,45)|FLD(F(w,78,1),46)|FLD(out,47)|FLD(wr,48)); return; }
  case 0x3a1: /* MATCH (.U64 bit 73, .ANY bit 72, all-equal predicate 81-83): our own warp op, shader.c runs it across the
                 32 lanes in compute shaders */
    put(L,P("1110111111001---")|d|FLD(gr(L,F(w,24,8)),8)|FLD(F(w,73,1),20)|FLD(F(w,72,1),21)|FLD(F(w,81,3),48)); return;
  case 0x3c4: /* REDUX into a uniform register, op 78-80 (AND OR XOR SUM MIN MAX), .S32 bit 73: our own warp op too */
    put(L,P("1110111111100---")|FLD(ur(F(w,16,6)),0)|FLD(gr(L,F(w,24,8)),8)|FLD(F(w,78,3),20)|FLD(F(w,73,1),23)); return;
  case 0x3c2: /* R2UR */
    movr(L,ur(F(w,16,6)),gr(L,F(w,24,8))); return;
  case 0x389: case 0x589: case 0x989: case 0xf89: { /* SHFL: lane in Rb (0x389/0x589) or bits 53-57, clamp/segment mask in Rc
                                                       (0x389/0x989) or bits 40-52, mode 58-59, in-range predicate 81-83. Maxwell's
                                                       SHFL takes the same fields (immediates flagged at 28/29) */
    u64 o=P("1110111100010---")|FLD(gr(L,F(w,24,8)),8)|d|FLD(F(w,58,2),30)|FLD(F(w,81,3),48);
    if(op12==0x389 || op12==0x589) o|=FLD(gr(L,F(w,32,8)),20); else o|=FLD(F(w,53,5),20)|FLD(1,28);
    if(op12==0x389 || op12==0x989) o|=FLD(gr(L,F(w,64,8)),39); else o|=FLD(F(w,40,13),34)|FLD(1,29);
    put(L,o); return; }
  case 0x9af:   /* LDGDEPBAR: our LDGSTS copies are already done when they're issued */
  case 0x95c:   /* BPT.TRAP after an assert check: the guard that leads here never holds in a working program */
  case 0x942: case 0x918: case 0x91a: case 0x992: case 0x9ab: case 0x98f: case 0x946: case 0x355: case 0x356: case 0x95d:
    put(L,P("0101000010110---")); return;                                                       /* BREAK, NOP, DEPBAR, MEMBAR, ERRBAR, CCTL, YIELD, BMOV, NANOSLEEP */
  case 0xb1d: g_ws_st=g_ws_ld=0; put(L,P("1111000010101---")|FLD(7,39)|FLD(1,43)|FLD(1,44)); return;              /* BAR.SYNC 0: mode Sync (bit 39) with
                     predicate PT (39-41) and immediate operands A = B = 0 (43, 44). Bare, Eden refused it ("Invalid encoding") */
  case 0x381: case 0x386: case 0x383: case 0x384: case 0x387: case 0x388:   /* the same without a uniform register in the address */
  case 0x981: case 0x984: case 0x983: case 0x986: case 0x988: case 0x987: { /* LDG LDS LDL STG STS STL */
    int nou= op12<0x900; op12=(op12&0xFF)|0x900;
    if(g_ws && op12==0x984){ if(g_ws_st) ws_mark(L); g_ws_ld=1; }
    if(g_ws && op12==0x988){ if(g_ws_ld) ws_mark(L); g_ws_st=1; }
    int st= op12==0x986||op12==0x988||op12==0x987; u32 addr=gr(L,F(w,24,8)); i32 off=(i32)(F(w,40,24)<<8)>>8; u32 sz=F(w,73,3);
    u32 ua= nou? 63 : st? F(w,64,6) : F(w,32,6); u32 data= st? gr(L,F(w,32,8)) : d;
    /* (starfox) LDS (0x984) adds the uniform register only with bit 91 set (nvdisasm -b SM86: with it clear, bits 32-37
       are ignored and print no UR; set, they print [Ra+URn]). 609 LDS in Star Fox's shaders have it clear with 0 there:
       we added UR0, which those shaders never set, to every shared-memory read. The ambient-occlusion blurs (633x356,
       LDS.64 [R.X8+-0x20..0x20]) then smeared one value per workgroup, and the bottom third of the AO stayed unwritten:
       a dark band below row 729 of every 1080p frame (the tester's "rectangles"/"bars"). SWR_SM86_LDS_UR_OLD=1 = old */
    /* SWR_SM86_LDS_UR_OLD=1: old lowering everywhere; =<hash>[,<hash>...]: only in those shaders (g_shash, hex) */
    { static int lo=-1; static u32 lh[32]; static int nlh;
      if(lo<0){ const char* e=getenv("SWR_SM86_LDS_UR_OLD"); lo= e && !strcmp(e,"1");
        if(e && !lo) while(*e && nlh<32){ char* t; u32 v=(u32)strtoul(e,&t,16); if(t==e) break; lh[nlh++]=v; e=t; if(*e==',') e++; } }
      int old=lo; for(int k=0;k<nlh && !old;k++) old= lh[k]==g_shash;
      if(!old && op12==0x984 && !F(w,91,1)) ua=63; }
    /* shared addresses can count vectors instead of bytes (.X4 .X8 .X16, bits 78-79): MKW's cube reduction does
       STS.128 [R.X16] and the channels of neighbouring texels got mixed */
    u32 ash=F(w,78,2); if((op12==0x984 || op12==0x988) && ash){
      put(L,P("0011100-01001---")|FLD(ash+1,20)|FLD(addr,8)|SA); addr=SA; }
    /* (starfox) global addresses (LDG/STG), checked with nvdisasm -b SM86 on nvcc output and on bit flips of it:
       bit 72 = .E (always on), bit 90 = Ra is 64-bit (Ra.64; 0 = Ra.U32, a 32-bit offset), bit 76 = the uniform
       register is a memory descriptor (cache policy, CUDA's c[0][0x118]), 0 = it is a 64-bit base address added to Ra.
       NVN 2 code does LDG [Ra.U32 + UR] with UR = a buffer address from c0 (0x80, 0xa0, 0xd0...). This used to add
       only UR's low word with a 32-bit IADD and take .E from bit 90: every such address was cut to 32 bits, the load
       read 0 (Eden: ConvertU64U32 -> no storage buffer found), the exposure computes measured black and the fleet
       scenes blew out. Now the full 64-bit sum goes into the pair SB:S1 (UR first, so Eden's tracker meets the c0 read
       of the base before anything in Ra), with .E. SWR_SM86_LDG_OLD=1 = the old lowering */
    int glob= op12==0x981||op12==0x986; static int ldg_old=-1; if(ldg_old<0) ldg_old= getenv("SWR_SM86_LDG_OLD")!=NULL;
    if(glob && !ldg_old){
      int a64=F(w,90,1), desc= !nou && F(w,76,1);
      if((ua&63)!=63 && !desc){
        put(L,P("0101110000010---")|FLD(ur(ua),8)|FLD(addr,20)|SB|FLD(1,47));                                   /* IADD.CC lo */
        put(L,P("0101110000010---")|FLD(ur(ua)+1,8)|FLD(a64 && addr!=RZ? addr+1 : RZ,20)|S1|FLD(1,43));          /* IADD.X hi */
        addr=SB;
      } else if(!a64 && addr!=RZ){   /* Ra.U32 alone: zero-extended */
        put(L,P("0101110010011---")|FLD(0xF,39)|FLD(addr,20)|SB); put(L,P("0101110010011---")|FLD(0xF,39)|FLD(RZ,20)|S1); addr=SB; }
    } else if((ua&63)!=63){ /* + uniform address */ put(L,P("0101110000010---")|FLD(addr,8)|FLD(ur(ua),20)|S2); addr=S2; }
    const char* pt= op12==0x981? "1110111011010---" : op12==0x984? "1110111101001---" : op12==0x983? "1110111101000---" :
                    op12==0x986? "1110111011011---" : op12==0x988? "1110111101011---" : "1110111101010---";
    put(L,P(pt)|FLD(addr,8)|data|FLD((u32)off&0xFFFFFF,20)|FLD(sz,48)|FLD(glob? (ldg_old? F(w,90,1) : 1) : 0,45)); return; }
  case 0xb6c: case 0x36c: case 0xf6c: { /* TXD: coordinates in Ra (x, y[, layer]), the four gradients interleaved in Rb
                     (dx.x, dy.x, dx.y, dy.y) as on Maxwell. 0x36c: the handle first in Ra (Maxwell TXD.B the same),
                     0xf6c: the handle in a uniform register (Star Fox), copied in front of the coordinates */
    u32 dim=F(w,61,3), mask=F(w,72,4), ra=gr(L,F(w,24,8)), rb=gr(L,F(w,32,8)), d1=gr(L,F(w,64,8));
    if((dim!=1 && dim!=5 && dim!=0 && dim!=4) || !mask || F(w,59,2) || F(w,76,5) || F(w,81,3)!=7){ untr(L,i,op12); return; }
    u32 nc=(dim&3)+1+(dim>>2&1), mty=((dim&3)<<1)|(dim>>2&1);
    int bl= op12!=0xb6c;
    if(op12==0xf6c){ movr(L,TA,ur(F(w,40,6))); for(u32 q=0;q<nc && q<3;q++) movr(L,TA+1+q,ra+q); ra=TA; }
    put(L,P(bl? "1101111001------" : "1101111000------")|FLD(ra,8)|FLD(rb,20)|TO|FLD(mty,28)|FLD(mask,31)|FLD(bl? 0 : F(w,40,14),36)|FLD(F(w,90,1),49)|sparse_pd(w));
    u32 nr=0; for(int q=0;q<4;q++) if(mask>>q&1) nr++;
    u32 to[4]={d,d==RZ? RZ : d+1,d1,d1==RZ? RZ : d1+1};
    for(u32 q=0;q<nr;q++) if(to[q]!=RZ) movr(L,to[q],TO+q);
    return; }
  case 0xf60: case 0xf66: case 0xf63:   /* TEX / TLD / TLD4 with the handle in a uniform register (bit 91, index at 40) */
  case 0xb60: case 0x361: case 0xb66: case 0x367: case 0xb63: case 0x364: case 0xb6f: case 0x370: { /* TEX TLD TLD4 TXQ */
    int ubl= (op12&0xF00)==0xF00; if(ubl && (!F(w,91,1) || F(w,46,8))){ untr(L,i,op12); return; }
    int bl= (op12&0xF00)==0x300; int kind= (op12&0xFF)==0x60||(op12&0xFF)==0x61? 0 : (op12&0xFF)==0x66||(op12&0xFF)==0x67? 1 : (op12&0xFF)==0x63||(op12&0xFF)==0x64? 2 : 3;
    u32 hoff= bl||ubl? 0 : F(w,40,14), hidx=F(w,54,5);
    u32 ra=gr(L,F(w,24,8)), rb=gr(L,F(w,32,8)), d1=gr(L,F(w,64,8)); u32 mask=F(w,72,4); if(!mask) mask=1;
    if(!bl && !ubl && g_tex_bank<0) g_tex_bank=(int)hidx;   /* the bank of the bound handle (NVN2: 2), Maxwell takes it from tex_cb_index instead */
    if(kind==3){ /* TXQ. (starfox) the components go to d, d+1, d1, d1+1 like TEX's; the Maxwell TXQ writes them packed from
                    its one destination, so a third one (TXQ R1, R4: width R4, height R5, depth R1) landed in R6 and R1 kept
                    the LOD (0). Star Fox's BRDF LUT bake (32x32x8, SUST.P.3D) then saw depth 0, every thread exited, the LUT
                    stayed zero and lit materials sampling it went black. SWR_SM86_TXQ_OLD=1 = the old packed write */
      static int tq=-1; if(tq<0) tq= getenv("SWR_SM86_TXQ_OLD")!=NULL;
      u32 nr=0; for(int q=0;q<4;q++) if(mask>>q&1) nr++;
      int split= !tq && nr>2 && d1!=RZ && d1!=d+2;
      put(L,P(bl? "1101111101010---" : "1101111101001---")|FLD(ra,8)|(split? (u64)TO : d)|FLD(F(w,62,2)==0? 1 : 2,22)|FLD(mask,31)|FLD(hoff,36));
      if(split){ u32 to[4]={d,d==RZ? RZ : d+1,d1,d1+1}; for(u32 q=0;q<nr;q++) if(to[q]!=RZ) movr(L,to[q],TO+q); }
      return; }
    u32 dim=F(w,61,3); int arr=dim>>2&1, type=dim&3; u32 lodm=kind==2? 0 : F(w,87,3); int aoffi= kind==2? F(w,76,2)==1 : F(w,76,1); int dc= kind==1? 0 : F(w,78,1);
    /* TLD4 bits 76-77 = 2: per-tap offsets (PTP), two registers of packed x/y pairs after the coordinates */
    int ptp= kind==2 && F(w,76,2)==2;
    if(lodm>3 || (kind==2 && F(w,76,2)==3)){ untr(L,i,op12); return; }
    if(ubl){ /* the handle goes first in Maxwell's Rb list, the sources stay where the non bindless form has them */
      if(!F(w,60,1)){ untr(L,i,op12); return; }
      u32 nc=(type==3? 3 : type+1)+arr, nb=(lodm>=2)+aoffi+2*ptp+dc; u32 tot=nc+nb, la[8]; u32 k=0;
      if(tot>4){ untr(L,i,op12); return; }
      u32 n0= tot>=3? 2 : 1;
      for(u32 q=0;q<n0;q++) la[k++]=ra+q; for(u32 q=n0;q<tot;q++) la[k++]=rb+(q-n0);
      for(u32 q=0;q<nc;q++) movr(L,TA+q,la[q]);
      for(u32 q=0;q<nb;q++) movr(L,TB+1+q,la[nc+q]);
      movr(L,TB,ur(F(w,40,6))); ra=TA; rb=TB; bl=1; }
    else if(F(w,60,1)){ /* scalar form: the sources are spread over Ra/Rb, gather them into the Maxwell lists */
      u32 nc=(type==3? 3 : type+1)+arr+bl, nb=(lodm>=2)+aoffi+2*ptp+dc; u32 tot=nc+nb, la[8]; u32 k=0;
      if(tot>4){ untr(L,i,op12); return; }
      u32 n0= tot==4? 2 : tot==3? 2 : 1;
      for(u32 q=0;q<n0;q++) la[k++]=ra+q; for(u32 q=n0;q<tot;q++) la[k++]=rb+(q-n0);
      /* bindless: Maxwell has the handle first in Rb. (starfox) On Ampere it is the LAST of the coordinate sources, not the
         first: all 68 scalar bindless TEX in Star Fox's dumped shaders (3D fog/scattering volumes Ra,Ra+1,Rb + handle Rb+1;
         2D screen masks Ra,Ra+1 + handle Rb) build it as `LOP3 Rh = word | c2[0x5c0]` in that last register. Taking the first
         gave Eden a coordinate as the handle: untraceable, so the c2[0] fallback (a 2D null texture, also under 3D fetches)
         = the white-outs when the fleet appears and the missing ambient light. Only cases without extra sources (LOD,
         offsets, depth compare) were seen; those keep the old order. SWR_SM86_TEXB_HANDLE_FIRST=1 = the old order always */
      static int hfirst=-1; if(hfirst<0) hfirst= getenv("SWR_SM86_TEXB_HANDLE_FIRST")!=NULL;
      int hlast= bl && !hfirst && nb==0;
      u32 ia=0; if(bl){ movr(L,TB,la[hlast? nc-1 : 0]); ia= hlast? 0 : 1; }
      for(u32 q=0;q<nc-bl;q++) movr(L,TA+q,la[ia+q]);
      for(u32 q=0;q<nb;q++) movr(L,TB+bl+q,la[nc+q]);
      ra=TA; rb=TB; }
    else if(bl){ /* handle first in Ra on Ampere (src0) vs Maxwell's Rb list: rebuild */
      untr(L,i,op12); return; }
    u32 dst=TO;
    /* bindless TLD / TLD4 are Maxwell's TLD.B (0xdd) and TLD4.B (0xdec, offset type at 36, component at 38) */
    u64 base= kind==1? P(bl? "11011101--------" : "11011100--------")|FLD(lodm==3,55)|FLD(aoffi,35) :
              kind==2? (bl? P("1101111011------")|FLD(dc,50)|FLD(ptp? 2 : aoffi,36)|FLD(F(w,87,2),38)
                          : P("110010----------")|FLD(dc,50)|FLD(ptp? 2 : aoffi,54)|FLD(F(w,87,2),56)) :
                       P(bl? "1101111010------" : "11000-----------")|FLD(dc,50)|texb_lod(bl,aoffi,lodm);
    put(L,base|FLD(ra,8)|FLD(rb,20)|dst|FLD((u32)(type<<1|arr),28)|FLD(mask,31)|(bl && kind==2? 0 : FLD(hoff,36))|sparse_pd(w));
    /* results: packed components go to d, d+1, d1, d1+1 */
    u32 nr=0; for(int q=0;q<4;q++) if(mask>>q&1) nr++;
    u32 to[4]={d,d==RZ? RZ : d+1,d1,d1==RZ? RZ : d1+1};
    if(F(w,79,2)==1){ /* TEX.F16: the components come packed two by two as halves (HADD2 reads them after) */
      for(u32 q=0;q<nr;q+=2){ u32 dd=q? d1 : d; if(dd==RZ) continue;
        put(L,P("0101110010101---")|FLD(TO+q,20)|SA|FLD(1,8)|FLD(2,10));
        if(q+1==nr){ movr(L,dd,SA); continue; }
        put(L,P("0101110010101---")|FLD(TO+q+1,20)|SB|FLD(1,8)|FLD(2,10));
        put(L,P("0011100-01001---")|FLD(16,20)|FLD(SB,8)|SB);
        put(L,P("0101101111100---")|FLD(SB,20)|FLD(RZ,39)|FLD(SA,8)|dd|FLD(0xFC,28)|FLD(7,48)|FLD(3,36)); }
    } else for(u32 q=0;q<nr;q++) if(to[q]!=RZ) movr(L,to[q],TO+q);
    return; }
  default: break; }
  untr(L,i,op12); }

/* lowered Maxwell program (SPH + code with control words), malloc'd. alen = Ampere bytes (header included) */

/* uniform predicates left without a free predicate live in registers (0 / ~0): around the one instruction that reads
   or writes one, a predicate it doesn't touch is saved, used for it, and put back. Mario Kart World's vertex shaders
   pick cbuf values with seven UISETP/ULDC pairs on the same uniform index, seven uniform predicates alive at once */
#define SPILL_SAVE 168u
static u32 spr(u32 k){ return 175u-k; }
static void lower1(Lw* L, const W128* w, u32 i, u32 n){
  if(!g_upspill){ lower1i(L,w,i,n); return; }
  u32 op12=F(w,0,12), op9=op12&0x1FF, pg=F(w,12,3);
  int uni= ((op9&0x180)==0x080 && F(w,91,1)) || op12==0xc82 || op12==0x882;
  int uop= uni || op12==0x886 || op12==0x89c || op12==0x883 || op12==0x9c3 || op12==0xab9 || op12==0xabb;
  u32 o9= uni? (op9&0x17F) : op9;
  int gsp= uop && pg!=7 && (g_upspill>>pg&1);
  int dsp=-1; if(uni && (o9==0x00c || o9==0x012) && (o9==0x012 || F(w,84,3)==7) && F(w,81,3)!=7 && (g_upspill>>F(w,81,3)&1)) dsp=(int)F(w,81,3);
  /* (starfox) VOTEU writes a uniform predicate too (81-83): with that UP spilled it was left untranslated (0x886 in the
     untranslated list, mistaken for a DLSS op), so the vote never happened — Star Fox's lit-material light loop picks
     a texture handle with @!UP0 right after VOTEU.ALL UP0, P0. SWR_SM86_VOTEU_OLD=1 = the old path */
  { static int vo=-1; if(vo<0) vo= getenv("SWR_SM86_VOTEU_OLD")!=NULL;
    if(!vo && op12==0x886 && F(w,81,3)!=7 && (g_upspill>>F(w,81,3)&1)) dsp=(int)F(w,81,3); }
  if(!gsp && dsp<0){ lower1i(L,w,i,n); return; }
  /* guard and output can both be spilled: each borrows a predicate the instruction doesn't name, saved and put back */
  u32 busy=0; if(uop && pg!=7 && !gsp) busy|=1u<<upm(pg); if(!uop && pg!=7) busy|=1u<<pg;
  if(uni && o9==0x00c){ u32 pc=F(w,87,3); if(pc!=7) busy|=1u<<upm(pc); }
  if(op12==0x886 && F(w,87,3)!=7) busy|=1u<<F(w,87,3);   /* VOTEU's source is a regular predicate: don't borrow it */
  u32 keys[2], slots[2], nk=0; if(gsp) keys[nk++]=pg; if(dsp>=0 && (!nk || keys[0]!=(u32)dsp)) keys[nk++]=(u32)dsp;
  u32 mask=0; int old[2];
  for(u32 q=0;q<nk;q++){ int v=6; while(v>=0 && ((busy|mask)>>v&1)) v--; if(v<0){ untr(L,i,op12); return; } slots[q]=(u32)v; mask|=1u<<v; old[q]=g_upmap[keys[q]]; }
  L->guard=FLD(7,16);
  put(L,P("0011100011101---")|FLD(RZ,8)|SPILL_SAVE|FLD(mask,20));
  for(u32 q=0;q<nk;q++){
    put(L,P("010110110110----")|FLD(RZ,20)|FLD(spr(keys[q]),8)|FLD(slots[q],3)|FLD(7,0)|FLD(7,39)|FLD(5,49));
    g_upmap[keys[q]]=(int)slots[q];
  }
  lower1i(L,w,i,n); L->guard=FLD(7,16);
  if(dsp>=0) put(L,P("0101000010001---")|spr((u32)dsp)|FLD(upm((u32)dsp),12)|FLD(7,29)|FLD(7,39));
  for(u32 q=0;q<nk;q++) g_upmap[keys[q]]=old[q];
  put(L,P("0011100011110---")|FLD(SPILL_SAVE,8)|FLD(mask,20));
  if(L->maxreg<(int)SPILL_SAVE) L->maxreg=(int)SPILL_SAVE; }

u8* sm86_lower(const u8* code, u32 max_bytes, int has_sph, u32* out_len, u32* alen, Sm86Info* inf){
  u32 hdr= has_sph? 0x50 : 0; if(max_bytes<hdr+16) return NULL;
  u32 n=(max_bytes-hdr)/16; g_tex_bank=-1;
  { u32 h=2166136261u; u32 lim= max_bytes-hdr<512? max_bytes-hdr : 512; for(u32 k=0;k<lim;k++){ h^=code[hdr+k]; h*=16777619u; } g_shash=h;
    static int lg=-1; if(lg<0) lg= getenv("SWR_SM86_SPARSE_SEL")!=NULL; if(lg) fprintf(stderr,"sm86: shader hash %08x\n",h); }
  /* length: past the last EXIT / self branch that's beyond every forward target */
  u32 end=0, maxt=0;
  for(u32 i=0;i<n;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); u32 op=F(&w,0,12);
    if(op==0x944) op=0x947;
    if(op==0x947||op==0x945){ int64_t off= op==0x947? (int64_t)((((u64)F(&w,34,30))|((u64)F(&w,64,18)<<30))<<16)>>16 : (int64_t)((u64)F(&w,34,30)<<34)>>34;
      int64_t t=(int64_t)i+1+off/4; if(t>(int64_t)maxt && t<(int64_t)n) maxt=(u32)t;
      if(op==0x947 && t==(int64_t)i && i>=maxt && F(&w,12,4)==7){ end=i+1; break; } }
    if(op==0x94d && F(&w,12,4)==7 && i>=maxt){ end=i+1; /* NVIDIA ends with EXIT then BRA to self */ continue; }
    if(end && i>end+2) break;
    if(i>=16383) break; }
  if(!end) end= n<16384? n : 16384;
  { static int wm=-1; if(wm<0){ const char* e=getenv("SWR_SM86_WSYNC"); wm= e? atoi(e) : 0; }
    g_ws=0; g_ws_st=g_ws_ld=0; g_tens=0;
    for(u32 i=0;i<end && !g_tens;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); u32 op=F(&w,0,12); if(op==0x23c||op==0x23a||op==0x83b) g_tens=1; }
    g_ws= (wm==2 && !has_sph) || (wm==1 && g_tens); }
  { /* which predicates the shader uses, and which uniform ones: those get the free ones */
    u32 usedp=0, usedu=0, uall=0; int ufirst[8], ulast[8]; for(int k=0;k<8;k++){ ufirst[k]=-1; ulast[k]=-1; }
    for(u32 i=0;i<end;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); u32 op=F(&w,0,12), o9=op&0x1FF; int un=(o9&0x180)==0x080 && F(&w,91,1);
      uall|=usedu; usedu=0;
      u32 a9= un? (o9&0x17F) : o9;
      int uop= un || op==0x886 || op==0x89c || op==0x883 || op==0x9c3 || op==0xab9 || op==0xabb || op==0xc82 || op==0x882;
      u32* set= uop? &usedu : &usedp;
      *set|=1u<<F(&w,12,3);
      int alu= op<0x200 || (op&0xE00)!=0x000;
      if(alu && (a9==0x00c||a9==0x00b||a9==0x00a||a9==0x02a||a9==0x034||a9==0x010||a9==0x011||a9==0x012||a9==0x024||a9==0x025||a9==0x007||a9==0x008||a9==0x009||a9==0x017)){
        *set|=1u<<F(&w,81,3); *set|=1u<<F(&w,84,3); *set|=1u<<F(&w,87,3); if(a9==0x010) *set|=1u<<F(&w,77,3); }
      if(op==0x81c){ usedp|=1u<<F(&w,81,3)|1u<<F(&w,84,3)|1u<<F(&w,87,3)|1u<<F(&w,77,3); if(F(&w,67,1)) usedu|=1u<<F(&w,68,3); else usedp|=1u<<F(&w,68,3); }
      if(op==0x89c) usedu|=1u<<F(&w,81,3)|1u<<F(&w,84,3)|1u<<F(&w,87,3)|1u<<F(&w,77,3)|1u<<F(&w,68,3);
      if(op==0x886){ usedu|=1u<<F(&w,81,3); usedp|=1u<<F(&w,87,3); }
      if(op==0x806 || op==0x3a1 || (op&0x1FF)==0x189 || op==0xb97) usedp|=1u<<F(&w,81,3)|1u<<F(&w,87,3);
      if(op==0x947 || op==0x944) usedp|=1u<<F(&w,87,3);
      if(op==0x547) usedu|=1u<<F(&w,24,3);
      if(op==0x804 || op==0x803) usedp|=F(&w,32,7);
      /* UP2UR saves all 7 uniform predicates (mask 0x7F) even when the shader uses two: those don't take a predicate */
      for(int k=0;k<7;k++) if(usedu>>k&1){ if(ufirst[k]<0) ufirst[k]=(int)i; ulast[k]=(int)i; } }
    usedu|=uall;
    usedp&=0x7F; usedu&=0x7F;
    { static int on=-1; if(on<0) on=getenv("SWR_SM86_TRACE")!=NULL; if(on) fprintf(stderr,"sm86 preds used %02x uniform %02x\n",usedp,usedu); }
    for(int k=0;k<8;k++) g_upmap[k]=8;
    /* uniform predicates share a free predicate when their ranges (first to last mention) don't overlap. a backward
       branch makes the ranges unreliable, then each needs its own */
    int back=0; for(u32 i=0;i<end;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); u32 op=F(&w,0,12);
      if(op==0x947 || op==0x547){ int64_t off=(int64_t)((((u64)F(&w,34,30))|((u64)F(&w,64,18)<<30))<<16)>>16; if(off<0) back=1; } }
    int qlast[7]; for(int q=0;q<7;q++) qlast[q]=-2;
    for(int it=0;it<7;it++){ int k=-1; for(int j=0;j<7;j++) if((usedu>>j&1) && g_upmap[j]==8 && (k<0 || ufirst[j]<ufirst[k])) k=j; if(k<0) break;
      int pick=-1; for(int q=0;q<7;q++) if(!((usedp>>q)&1) && qlast[q]==-2){ pick=q; break; }
      if(pick<0 && !back) for(int q=0;q<7;q++) if(!((usedp>>q)&1) && qlast[q]>=0 && qlast[q]<ufirst[k]){ pick=q; break; }
      if(pick<0){ g_upmap[k]=9; continue; }
      g_upmap[k]=pick; qlast[pick]=ulast[k]; }
    { static int on=-1; if(on<0) on=getenv("SWR_SM86_TRACE")!=NULL; if(on){ fprintf(stderr,"sm86 back %d",back); for(int k=0;k<7;k++) fprintf(stderr," UP%d[%d..%d]->%d",k,ufirst[k],ulast[k],g_upmap[k]); fprintf(stderr,"\n"); } }
    g_upspill=0; for(int k=0;k<7;k++) if(g_upmap[k]==9) g_upspill|=1<<k;
    for(int k=0;k<8;k++) if(g_upmap[k]==9) g_upmap[k]=8; }
  { /* RET targets: each function's start is a CALL target; one call site -> return right after it */
    free(g_ret); g_ret=malloc(sizeof(int)*(end+1)); g_nret=end; for(u32 i=0;i<end;i++) g_ret[i]=-1;
    u32 tg[64], site[64], cnt[64]; int nt=0;
    for(u32 i=0;i<end;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); if(F(&w,0,12)!=0x944) continue;
      int64_t off=(int64_t)((((u64)F(&w,34,30))|((u64)F(&w,64,18)<<30))<<16)>>16; int64_t t=(int64_t)i+1+off/4; if(t<0 || t>=(int64_t)end) continue;
      int k=0; for(;k<nt;k++) if(tg[k]==(u32)t) break; if(k==nt){ if(nt==64) continue; tg[nt]=(u32)t; cnt[nt]=0; nt++; } cnt[k]++; site[k]=i; }
    for(u32 i=0;i<end;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); if(F(&w,0,12)!=0x950) continue;
      int best=-1; for(int k=0;k<nt;k++) if(tg[k]<=i && (best<0 || tg[k]>tg[best])) best=k;
      if(best>=0 && cnt[best]==1) g_ret[i]=(int)site[best]+1;
      else if(best>=0 && cnt[best]>1) g_ret[i]=-2; }
    g_sm86_nrets=0;
    for(u32 i=0;i<end && g_sm86_nrets<64;i++){ W128 w; memcpy(&w,code+hdr+i*16,16); if(F(&w,0,12)==0x944) g_sm86_rets[g_sm86_nrets++]=i+1; } }
  g_nbrxb=0;
  Lw L={0}; L.maxreg=-1; L.amap=malloc(sizeof(u32)*(end+1)); L.namp=end;
  /* debug: SWR_SM86_PATCH=hash:off:m[:off:m...] patches Ampere instructions of one shader before lowering (off = byte offset
     in the code, as nvdisasm prints it; m = u: guard PT (always), k: guard !PT (never), n: NOP) */
  static u32 pth=0, poff[64]; static char pm[64]; static int np=-1;
  if(np<0){ np=0; const char* e=getenv("SWR_SM86_PATCH"); if(e){ char* q; pth=(u32)strtoul(e,&q,16);
      while(*q==':' && np<64){ poff[np]=(u32)strtoul(q+1,&q,16); if(*q!=':') break; pm[np]=q[1]; q+=2; np++; } } }
  for(u32 i=0;i<end;i++){ W128 w; memcpy(&w,code+hdr+i*16,16);
    if(np && g_shash==pth) for(int k=0;k<np;k++) if(poff[k]==i*16){
      if(pm[k]=='u') w.lo=(w.lo&~0xF000ull)|0x7000ull; else if(pm[k]=='k') w.lo=(w.lo&~0xF000ull)|0xF000ull;
      else if(pm[k]=='n'){ w.lo=0x7918ull; w.hi=0; }
      else if(pm[k]=='o') g_patch_old=1;
      fprintf(stderr,"sm86 patch %08x @%x %c\n",pth,i*16,pm[k]); }
    g_cur_i=i; g_cur_end=end; g_trace_h=pth; L.amap[i]=L.n; g_cur=&w; lower1(&L,&w,i,end); g_cur=NULL; L.guard=0; g_patch_old=0; }
  L.amap[end]=L.n; L.guard=FLD(7,16); put(&L,P("111000110000----")|0xF);   /* EXIT at the end in case the last block falls through */
  /* layout: SPH, then groups of control word + 3 instructions */
  u32 nm=L.n, words=hdr/8 + ((nm+2)/3)*4 + 4;
  u64* o=calloc(words+8,8); if(hdr) memcpy(o,code,hdr);
  u32 base=hdr/8;
#define SLOT(k) (base+((k)/3)*4+1+((k)%3))
  for(u32 k=0;k<nm;k++) o[SLOT(k)]=L.m[k];
  for(u32 g=0; g<(nm+2)/3; g++) o[base+g*4]=0x001F8000FC0007E0ull;   /* control word: no stalls/barriers */
  for(u32 f=0;f<L.nfx;f++){ u32 src=SLOT(L.fx[f].at), dst=SLOT(L.amap[L.fx[f].tgt]); int32_t off=(int32_t)(dst-src-1)*8;
    o[src]=(o[src]&~(0xFFFFFFull<<20))|((u64)((u32)off&0xFFFFFF)<<20); }
  *out_len=(SLOT(nm>0? nm-1 : 0)+1)*8; if(alen) *alen=hdr+end*16;
  if(inf){ inf->insts=end; inf->untranslated=L.bad; inf->first_bad=L.first_bad; inf->bad_op=L.bad_op; inf->maxreg=L.maxreg; inf->reg_clash= L.maxreg>=(int)UBASE; inf->tex_bank=g_tex_bank; }
  free(g_sm86_nmap); g_sm86_nmap=malloc(sizeof(u32)*(end+1)); g_sm86_nnmap=end;
  for(u32 k=0;k<=end;k++) g_sm86_nmap[k]=SLOT(L.amap[k])+(hdr? 0 : 10);   /* compute code goes to shader.c 80 bytes in */
  g_sm86_nbrxb=g_nbrxb; for(u32 k=0;k<g_nbrxb;k++){ g_sm86_brxb_idx[k]=SLOT(g_brxb_at[k])+(hdr? 0 : 10); g_sm86_brxb_base[k]=g_brxb_val[k]; }
  free(L.m); free(L.amap); free(L.fx);
  return (u8*)o; }
