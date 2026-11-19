/* (starfox) Switch 2's hardware Opus decoder (nn::codec::opus::hw), answered on the host's libopus.

   The game's own code drives a "manager" (nn::codec::hwacod over the hwopus service, command 100 and a new
   IHardwareAudioCodecManager protocol nobody has documented). Instead of that protocol, the public functions are
   replaced by name, the way Hookshot's host/nn_codec.c replaces OoT's (GPL-3.0; this file follows its idea, not its code):

     manager:  GetHardwareOpusDecoderManagerWorkBufferSizeImpl, Validate..., Initialize... (creates its SystemEvent with
               the game's own nn::os::CreateSystemEvent), Finalize..., Execute... (decodes what was queued, then signals
               the event), the resource and io-buffer counts
     decoder:  Initialize..., Finalize..., Reset..., GetFrameDuration..., EnqueueOpusData..., DequeuePcmInterleavedData...,
               GetManager..., the waiting / executing / completed request counts
     and the same for the MultiStream variants (opus_multistream_decoder).

   Each HardwareOpusDecoder(Manager)Type gets our handle in its first 8 bytes: 'OPUS' or 'OPMG' and an index.
   Input packets are taken as the hardware decoder's: {u32 big-endian payload size, u32 big-endian final range} then
   the payload; a buffer without a valid header is decoded whole. SWR_NO_HWOPUS_HLE=1 turns all of this off. */
#include "rt.h"
#ifndef SWR_NO_OPUS
#include "opus.h"
#include "opus_multistream.h"
#endif

#define DEC_MAGIC 0x4F505553u   /* 'OPUS' */
#define MGR_MAGIC 0x4F504D47u   /* 'OPMG' */
#define MAX_DEC 256         /* Star Fox: 128 mono + 72 stereo, over two managers */
#define MAX_MGR 16
#define MAX_REQ 256
#define MAX_FRAME 5760          /* 120 ms at 48 kHz, per channel */

typedef struct { int16_t* pcm; int samples; int done; u8* pkt; u32 len; } Req;
typedef struct {
  int used, ms, rate, ch, mgr; i64 frame_ns;
#ifndef SWR_NO_OPUS
  OpusDecoder* d; OpusMSDecoder* m;
#endif
  Req q[MAX_REQ]; int head, n;   /* a ring: n requests from head, decoded ones first */
} Dec;
typedef struct { int used; u64 evt; u64 guest; int total, io; } Mgr;   /* total: the decoders its Initialize asked for */

static Dec g_dec[MAX_DEC]; static Mgr g_mgr[MAX_MGR];
static pthread_mutex_t g_lk = PTHREAD_MUTEX_INITIALIZER;
static u64 g_os_create, g_os_signal, g_os_destroy;   /* nn::os::{Create,Signal,Destroy}SystemEvent */

static int ok(u64 a, u64 n){ return a>=AS_BASE && a+n<=AS_SIZE && a+n>=a; }
static int g_ntr; static u64 g_entry[64];   /* (debug) SWR_HWOPUS_TRACE=1: the first 300 calls, entry and result */
static void ret(CPU* c, u64 v){
  if(g_ntr<300 && getenv("SWR_HWOPUS_TRACE")){ g_ntr++; LOG("hwopus-trace: lr %llx -> %llx\n",(unsigned long long)c->x[30],(unsigned long long)v); }
  c->x[0]=v; c->pc=c->x[30]; }
static u32 be32(const u8* p){ return (u32)p[0]<<24 | (u32)p[1]<<16 | (u32)p[2]<<8 | p[3]; }

/* a guest function on this thread's CPU, as nvn_hook.c's swr_nvn_guest_call */
#define RETURN_TO_HOST 0xFFFFFFFFFFFF0000ull
static u64 guest_call(u64 va, int n, const u64* args){
  KThread* t=kthread_cur(); if(!t || !va) return ~0ull;
  CPU* c=&t->cpu; u64 lr=c->x[30], pc=c->pc, save[8];
  for(int i=0;i<8;i++) save[i]=c->x[i];
  for(int i=0;i<n && i<8;i++) c->x[i]=args[i];
  c->x[30]=RETURN_TO_HOST; c->pc=va;
  while(c->pc!=RETURN_TO_HOST){ GuestFn f=swr_lookup(c,c->pc); f(c,c->pc); }
  u64 r=c->x[0]; for(int i=0;i<8;i++) c->x[i]=save[i]; c->x[30]=lr; c->pc=pc; return r; }

static Dec* dec_of(u64 obj){
  if(!ok(obj,8)) return NULL; u64 h=gr64(obj);
  if((u32)(h>>32)!=DEC_MAGIC || (u32)h>=MAX_DEC || !g_dec[(u32)h].used) return NULL;
  return &g_dec[(u32)h]; }
static int mgr_of(u64 obj){
  if(!ok(obj,8)) return -1; u64 h=gr64(obj);
  if((u32)(h>>32)!=MGR_MAGIC || (u32)h>=MAX_MGR || !g_mgr[(u32)h].used) return -1;
  return (int)(u32)h; }

static void req_free(Req* r){ free(r->pcm); free(r->pkt); memset(r,0,sizeof *r); }
static void dec_drop_all(Dec* d){ for(int i=0;i<d->n;i++) req_free(&d->q[(d->head+i)%MAX_REQ]); d->head=d->n=0; }

/* decode the queued packets of d (all of them) */
static void dec_run(Dec* d){
  for(int i=0;i<d->n;i++){ Req* r=&d->q[(d->head+i)%MAX_REQ]; if(r->done) continue;
    int got=-1;
    r->pcm=malloc((size_t)MAX_FRAME*d->ch*2);
#ifndef SWR_NO_OPUS
    if(r->pcm){ if(d->ms) got=opus_multistream_decode(d->m,r->pkt,(opus_int32)r->len,r->pcm,MAX_FRAME,0);
                else got=opus_decode(d->d,r->pkt,(opus_int32)r->len,r->pcm,MAX_FRAME,0); }
#endif
    if(got<0){ static int nw; if(nw++<8) WARN("hwopus: a packet of %u bytes not decoded (%d)\n",r->len,got); got=0; }
    r->samples=got; r->done=1; free(r->pkt); r->pkt=NULL; } }

static int count(Dec* d, int done){ int k=0; for(int i=0;i<d->n;i++) if(d->q[(d->head+i)%MAX_REQ].done==done) k++; return k; }

/* ---------------------------------------------------------------- manager */
static void h_mgr_size(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); ret(c,0x10000); }   /* our state is on the host */
static void h_mgr_validate(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); ret(c,1); }   /* bool */
static void h_mgr_init(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  u64 obj=c->x[0], evt=c->x[1]; int total=(int)c->x[5], io=(int)c->x[6];   /* (mgr, event, rate, ch, TimeSpan, decoders, io buffers, buffer, size) */
  pthread_mutex_lock(&g_lk); int i=0; while(i<MAX_MGR && g_mgr[i].used) i++;
  if(i==MAX_MGR || !ok(obj,8)){ pthread_mutex_unlock(&g_lk); WARN("hwopus: no manager slot\n"); ret(c,0x1F0); return; }
  g_mgr[i].used=1; g_mgr[i].evt=evt; g_mgr[i].guest=obj; g_mgr[i].total= total>0 && total<=MAX_DEC? total : 16; g_mgr[i].io= io>0? io : MAX_REQ; gw64(obj,(u64)MGR_MAGIC<<32 | (u32)i); pthread_mutex_unlock(&g_lk);
  if(ok(evt,8) && g_os_create){ u64 a[3]={evt,1 /* AutoClear */,0}; guest_call(g_os_create,3,a); }
  LOG("hwopus: manager %d initialized: %d Hz, %d ch, %d decoders, %d io buffers (event %llx%s)\n",i,(int)c->x[2],(int)c->x[3],g_mgr[i].total,g_mgr[i].io,(unsigned long long)evt,g_os_create? "" : ", no CreateSystemEvent");
  ret(c,0); }
static void h_mgr_fini(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  int m=mgr_of(c->x[0]); if(m<0){ ret(c,0); return; }
  u64 evt=g_mgr[m].evt; pthread_mutex_lock(&g_lk); g_mgr[m].used=0; pthread_mutex_unlock(&g_lk);
  if(ok(evt,8) && g_os_destroy){ u64 a[1]={evt}; guest_call(g_os_destroy,1,a); }
  ret(c,0); }
static void h_mgr_exec(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  int m=mgr_of(c->x[0]); if(m<0){ ret(c,0); return; }
  pthread_mutex_lock(&g_lk); for(int i=0;i<MAX_DEC;i++) if(g_dec[i].used && g_dec[i].mgr==m) dec_run(&g_dec[i]); u64 evt=g_mgr[m].evt; pthread_mutex_unlock(&g_lk);
  if(ok(evt,8) && g_os_signal){ u64 a[1]={evt}; guest_call(g_os_signal,1,a); }
  ret(c,0); }
static int mgr_using(int m){ int k=0; for(int i=0;i<MAX_DEC;i++) if(g_dec[i].used && g_dec[i].mgr==m) k++; return k; }
static int mgr_io(int m){ int k=0; for(int i=0;i<MAX_DEC;i++) if(g_dec[i].used && g_dec[i].mgr==m) k+=g_dec[i].n; return k; }
static void h_mgr_total(CPU* RESTRICT c, u64 e){ (void)e; { int m=mgr_of(c->x[0]); if(m>=0){ ret(c,(u64)g_mgr[m].total); return; } } if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); ret(c,MAX_DEC); }
static void h_mgr_free(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); int m=mgr_of(c->x[0]); int f= m<0? 0 : g_mgr[m].total-mgr_using(m); ret(c,(u64)(f<0? 0 : f)); }
static void h_mgr_using(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); int m=mgr_of(c->x[0]); ret(c,(u64)(m<0? 0 : mgr_using(m))); }
static void h_io_total(CPU* RESTRICT c, u64 e){ (void)e; { int m=mgr_of(c->x[0]); if(m>=0){ ret(c,(u64)g_mgr[m].io); return; } } if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); ret(c,MAX_REQ); }
static void h_io_free(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); int m=mgr_of(c->x[0]); int t= m<0? 0 : g_mgr[m].io, u= m<0? 0 : mgr_io(m); ret(c,(u64)(u>t? 0 : t-u)); }
static void h_io_using(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); int m=mgr_of(c->x[0]); ret(c,(u64)(m<0? 0 : mgr_io(m))); }

/* ---------------------------------------------------------------- decoder */
static void dec_init(CPU* c, int ms, u64 obj, int rate, int ch, int streams, int coupled, u64 map, i64 frame_ns, u64 mobj){
  int m=mgr_of(mobj);
  if(!ok(obj,8) || ch<1 || ch>255){ ret(c,0x1F0); return; }
  pthread_mutex_lock(&g_lk); int i=0; while(i<MAX_DEC && g_dec[i].used) i++;
  if(i==MAX_DEC){ pthread_mutex_unlock(&g_lk); WARN("hwopus: no decoder slot\n"); ret(c,0x1F0); return; }
  Dec* d=&g_dec[i]; memset(d,0,sizeof *d); int err=-1;
#ifndef SWR_NO_OPUS
  if(ms){ u8 mp[256]; for(int k=0;k<ch;k++) mp[k]= ok(map,ch)? *(u8*)GP(map+k) : (u8)k;
          d->m=opus_multistream_decoder_create(rate,ch,streams,coupled,mp,&err); }
  else d->d=opus_decoder_create(rate,ch,&err);
#endif
  if(err!=0){ pthread_mutex_unlock(&g_lk); WARN("hwopus: %s decoder %d Hz %d ch not created (%d)%s\n",ms? "multistream" : "",rate,ch,err,
#ifdef SWR_NO_OPUS
      ": the runtime was built without libopus"
#else
      ""
#endif
      ); ret(c,0x1F0); return; }
  d->used=1; d->ms=ms; d->rate=rate; d->ch=ch; d->mgr=m; d->frame_ns=frame_ns;
  gw64(obj,(u64)DEC_MAGIC<<32 | (u32)i); pthread_mutex_unlock(&g_lk);
  { static int nl; if(nl++<16) LOG("hwopus: decoder %d at %llx: %s%d Hz, %d channels, frame %lld us, manager %d\n",i,(unsigned long long)obj,ms? "multistream, " : "",rate,ch,
        (long long)(frame_ns/1000),m); }
  ret(c,0); }
static void h_dec_init(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);   /* (dec, rate, ch, TimeSpan, mgr) */
  dec_init(c,0,c->x[0],(int)c->x[1],(int)c->x[2],1,0,0,(i64)c->x[3],c->x[4]); }
static void h_ms_init(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);    /* (dec, rate, ch, streams, coupled, mapping, TimeSpan, mgr) */
  dec_init(c,1,c->x[0],(int)c->x[1],(int)c->x[2],(int)c->x[3],(int)c->x[4],c->x[5],(i64)c->x[6],c->x[7]); }
static void h_dec_fini(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  pthread_mutex_lock(&g_lk); Dec* d=dec_of(c->x[0]);
  if(d){ dec_drop_all(d);
#ifndef SWR_NO_OPUS
    if(d->d) opus_decoder_destroy(d->d); if(d->m) opus_multistream_decoder_destroy(d->m);
#endif
    memset(d,0,sizeof *d); gw64(c->x[0],0); }
  pthread_mutex_unlock(&g_lk); ret(c,0); }
static void h_dec_reset(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  pthread_mutex_lock(&g_lk); Dec* d=dec_of(c->x[0]);
  if(d){ dec_drop_all(d);
#ifndef SWR_NO_OPUS
    if(d->d) opus_decoder_ctl(d->d,OPUS_RESET_STATE); if(d->m) opus_multistream_decoder_ctl(d->m,OPUS_RESET_STATE);
#endif
  }
  pthread_mutex_unlock(&g_lk); ret(c,0); }
static void h_dec_frame(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); Dec* d=dec_of(c->x[0]); ret(c,(u64)(d? d->frame_ns : 20000000)); }
static void h_dec_mgr(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); Dec* d=dec_of(c->x[0]);
  if(!d){ static int nw; if(nw++<8) WARN("hwopus: GetManager of %llx, not one of ours (first word %llx, from %llx)\n",(unsigned long long)c->x[0],
      ok(c->x[0],8)? (unsigned long long)gr64(c->x[0]) : 0ull,(unsigned long long)c->x[30]); }
  ret(c, d && d->mgr>=0? g_mgr[d->mgr].guest : 0); }
static void h_dec_waiting(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); pthread_mutex_lock(&g_lk); Dec* d=dec_of(c->x[0]); int k=d? count(d,0) : 0; pthread_mutex_unlock(&g_lk); ret(c,(u64)k); }
static void h_dec_exec(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); ret(c,0); }
static void h_dec_completed(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]); pthread_mutex_lock(&g_lk); Dec* d=dec_of(c->x[0]); int k=d? count(d,1) : 0; pthread_mutex_unlock(&g_lk); ret(c,(u64)k); }

/* (dec, size_t* consumed, const void* data, size_t size) -> Result */
static void h_dec_enqueue(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  u64 obj=c->x[0], pcons=c->x[1], data=c->x[2], size=c->x[3];
  pthread_mutex_lock(&g_lk); Dec* d=dec_of(obj);
  if(!d || !ok(data,size) || !size){ pthread_mutex_unlock(&g_lk); if(ok(pcons,8)) gw64(pcons,0); ret(c,d? 0 : 0x1F0); return; }
  if(d->n==MAX_REQ){ pthread_mutex_unlock(&g_lk); static int nf; if(nf++<4) WARN("hwopus: decoder queue full\n"); if(ok(pcons,8)) gw64(pcons,0); ret(c,0); return; }
  const u8* p=(const u8*)GP(data); u32 len=(u32)size, off=0, used=(u32)size;
  if(size>=8){ u32 n=be32(p); if(n && (u64)n+8<=size){ off=8; len=n; used=n+8; } }
  Req* r=&d->q[(d->head+d->n)%MAX_REQ]; memset(r,0,sizeof *r); r->pkt=malloc(len? len : 1); r->len=len;
  if(r->pkt) memcpy(r->pkt,p+off,len); d->n++;
  { static int nl; if(nl++<6) LOG("hwopus: enqueue %llu bytes -> packet of %u (%s), consumed %u\n",(unsigned long long)size,len,off? "with header" : "raw",used); }
  pthread_mutex_unlock(&g_lk); if(ok(pcons,8)) gw64(pcons,used); ret(c,0); }

/* (dec, int* samples per channel, int16* out, size_t out bytes) -> Result */
static void h_dec_dequeue(CPU* RESTRICT c, u64 e){ (void)e; if(getenv("SWR_HWOPUS_TRACE") && g_ntr<300) LOG("hwopus-trace: %llx(%llx, %llx, %llx, %llx)\n",(unsigned long long)e,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(unsigned long long)c->x[3]);
  u64 obj=c->x[0], psam=c->x[1], out=c->x[2], cap=c->x[3];
  pthread_mutex_lock(&g_lk); Dec* d=dec_of(obj); int got=0;
  if(d && d->n){ if(!d->q[d->head].done) dec_run(d);   /* the game didn't call Execute: decode now */
    Req* r=&d->q[d->head]; u64 bytes=(u64)r->samples*d->ch*2; if(bytes>cap){ bytes=cap - cap%(d->ch*2); }
    if(ok(out,bytes) && r->pcm) memcpy(GP(out),r->pcm,bytes);
    got=(int)(bytes/(d->ch*2)); req_free(r); d->head=(d->head+1)%MAX_REQ; d->n--; }
  pthread_mutex_unlock(&g_lk);
  if(ok(psam,4)) gw32(psam,(u32)got);
  ret(c,0); }

/* ---------------------------------------------------------------- the table */
typedef struct { const char* name; GuestFn f; } Hle;
static const Hle k_hle[]={
  {"GetHardwareOpusDecoderManagerWorkBufferSizeImpl",h_mgr_size}, {"GetHardwareOpusMultiStreamDecoderManagerWorkBufferSizeImpl",h_mgr_size},
  {"ValidateHardwareOpusDecoderManagerDecoderResourceImpl",h_mgr_validate}, {"ValidateHardwareOpusMultiStreamDecoderManagerDecoderResourceImpl",h_mgr_validate},
  {"InitializeHardwareOpusDecoderManagerImpl",h_mgr_init}, {"InitializeHardwareOpusMultiStreamDecoderManagerImpl",h_mgr_init},
  {"FinalizeHardwareOpusDecoderManagerImpl",h_mgr_fini}, {"FinalizeHardwareOpusMultiStreamDecoderManagerImpl",h_mgr_fini},
  {"ExecuteHardwareOpusDecoderDecodingImpl",h_mgr_exec}, {"ExecuteHardwareOpusMultiStreamDecoderDecodingImpl",h_mgr_exec},
  {"GetHardwareOpusDecoderManagerTotalDecoderResourceCountImpl",h_mgr_total}, {"GetHardwareOpusMultiStreamDecoderManagerTotalDecoderResourceCountImpl",h_mgr_total},
  {"GetHardwareOpusDecoderManagerFreeDecoderResourceCountImpl",h_mgr_free}, {"GetHardwareOpusMultiStreamDecoderManagerFreeDecoderResourceCountImpl",h_mgr_free},
  {"GetHardwareOpusDecoderManagerUsingDecoderResourceCountImpl",h_mgr_using}, {"GetHardwareOpusMultiStreamDecoderManagerUsingDecoderResourceCountImpl",h_mgr_using},
  {"GetHardwareOpusDecoderManagerTotalIoBufferCountImpl",h_io_total}, {"GetHardwareOpusMultiStreamDecoderManagerTotalIoBufferCountImpl",h_io_total},
  {"GetHardwareOpusDecoderManagerFreeIoBufferCountImpl",h_io_free}, {"GetHardwareOpusMultiStreamDecoderManagerFreeIoBufferCountImpl",h_io_free},
  {"GetHardwareOpusDecoderManagerUsingIoBufferCountImpl",h_io_using}, {"GetHardwareOpusMultiStreamDecoderManagerUsingIoBufferCountImpl",h_io_using},
  {"InitializeHardwareOpusDecoderImpl",h_dec_init}, {"InitializeHardwareOpusMultiStreamDecoderImpl",h_ms_init},
  {"FinalizeHardwareOpusDecoderImpl",h_dec_fini}, {"FinalizeHardwareOpusMultiStreamDecoderImpl",h_dec_fini},
  {"ResetHardwareOpusDecoderImpl",h_dec_reset}, {"ResetHardwareOpusMultiStreamDecoderImpl",h_dec_reset},
  {"GetHardwareOpusDecoderFrameDurationImpl",h_dec_frame}, {"GetHardwareOpusMultiStreamDecoderFrameDurationImpl",h_dec_frame},
  {"EnqueueOpusDataToHardwareOpusDecoderImpl",h_dec_enqueue}, {"EnqueueOpusDataToHardwareOpusMultiStreamDecoderImpl",h_dec_enqueue},
  {"DequeuePcmInterleavedDataFromHardwareOpusDecoderImpl",h_dec_dequeue}, {"DequeuePcmInterleavedDataFromHardwareOpusMultiStreamDecoderImpl",h_dec_dequeue},
  {"GetHardwareOpusDecoderManagerImpl",h_dec_mgr}, {"GetHardwareOpusMultiStreamDecoderManagerImpl",h_dec_mgr},
  {"GetHardwareOpusDecoderWaitingDecodeRequestCountImpl",h_dec_waiting}, {"GetHardwareOpusMultiStreamDecoderWaitingDecodeRequestCountImpl",h_dec_waiting},
  {"GetHardwareOpusDecoderExecutingDecodeRequestCountImpl",h_dec_exec}, {"GetHardwareOpusMultiStreamDecoderExecutingDecodeRequestCountImpl",h_dec_exec},
  {"GetHardwareOpusDecoderCompletedDecodeRequestCountImpl",h_dec_completed}, {"GetHardwareOpusMultiStreamDecoderCompletedDecodeRequestCountImpl",h_dec_completed},
};

/* hle_install asks for every guest symbol: notes the nn::os event functions, gives the replacement for the codec's */
GuestFn hle_hwopus_find(const char* nm, u64 addr){
  if(getenv("SWR_NO_HWOPUS_HLE")) return NULL;
  if(!strncmp(nm,"_ZN2nn2os",9)){
    if(strstr(nm,"17CreateSystemEventEPNS0_15SystemEventTypeE")) g_os_create=addr;
    else if(strstr(nm,"17SignalSystemEventEPNS0_15SystemEventTypeE")) g_os_signal=addr;
    else if(strstr(nm,"18DestroySystemEventEPNS0_15SystemEventTypeE")) g_os_destroy=addr;
    return NULL; }
  if(strncmp(nm,"_ZN2nn5codec4opus2hw",20)) return NULL;
  for(size_t i=0;i<sizeof k_hle/sizeof k_hle[0];i++){
    char key[160]; snprintf(key,sizeof key,"%zu%sE",strlen(k_hle[i].name),k_hle[i].name);
    if(!strncmp(nm+20,key,strlen(key))) return k_hle[i].f; }
  return NULL; }
