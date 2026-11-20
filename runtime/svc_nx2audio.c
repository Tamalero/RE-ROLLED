/* (starfox) Switch 2 audio output: auddmg:u (nn::audio::devmgr, the virtual devices) and audsmx:u (nn::audio::sysmix,
   the system mixer's streams). Written from the protocol as Eglantine and Lichii (GPL-3.0) document it; no code taken.

   A sysmix stream is a ring in the game's own memory. CreateStream hands over its address and size, Open its format and
   length in frames. Cursors are in frames modulo slots (frames + 1): the system's read cursor at buffer+0x44, the game's
   write cursor at buffer+0x1004, PCM from buffer+0x1040. Streams are started either by auddmg's AttachStream or by
   audsmx's EngageStreams. A host thread takes 240-frame blocks every 5 ms from every engaged output stream, mixes them to
   stereo for swr_audio_submit_at, advances the read cursor and signals the data event once enough space is free.
   Input streams (the microphone) get silence.

   Without this the stubs answered GetVirtualOutputDeviceProperties with zeros: Star Fox saw a device with 0 channels,
   retried ~1000 times a second and ran out of handles ("no free handles") 22 s in. SWR_NO_NX2_AUDIO=1 turns it off. */
#include "rt.h"
#include "audio.h"
extern int ipc_warn_once(const char*, u32);

#define R_NOT_SUPPORTED (153u | (513u<<9))
#define R_INVALID_ARG   (153u | (6u<<9))
#define R_NOT_FOUND     (153u | (2u<<9))
#define R_FAILED        (153u | (512u<<9))

#define READ_OFF    0x44
#define WRITE_OFF   0x1004
#define PAYLOAD_OFF 0x1040
#define BLOCK       SWR_AUDIO_FRAMES   /* 240 frames, 5 ms */
#define MAX_STREAMS 32

typedef struct {
  int used, open, engaged, faulted, input;
  u32 id, flags, sample_type, channels, slots, frame_bytes, data_mode; i32 threshold;
  u64 buf, size; float gain;
  KEvent *state_ev, *data_ev;
  u64 frames_out, nonzero;
} Stream;

static Stream g_st[MAX_STREAMS]; static u32 g_next_id=1;
static PMutex g_lk; static int g_lk_init, g_pump_started;

static void lk(void){ if(!g_lk_init){ pm_init(&g_lk); g_lk_init=1; } pm_lock(&g_lk); }
static void ulk(void){ pm_unlock(&g_lk); }
static int gok(u64 a, u64 n){ return a>=AS_BASE && a+n<=AS_SIZE && a+n>=a; }
static Stream* find(u32 id){ for(int i=0;i<MAX_STREAMS;i++) if(g_st[i].used && g_st[i].id==id) return &g_st[i]; return NULL; }
static u32 sample_size(u32 t){ return t==5? 4 : 2; }   /* 2: s16, 5: f32 */
static int format_ok(u32 type, u32 ch, u32 rate, int input){
  if((type!=2 && type!=5) || rate!=48000) return 0;
  return input? (ch==1 || ch==2) : (ch==2 || ch==6); }

static int occupancy(Stream* s, u32* r, u32* w, u32* filled){
  u32 rd=__atomic_load_n((u32*)GP(s->buf+READ_OFF),__ATOMIC_ACQUIRE), wr=__atomic_load_n((u32*)GP(s->buf+WRITE_OFF),__ATOMIC_ACQUIRE);
  if(rd>=s->slots || wr>=s->slots) return 0;
  *r=rd; *w=wr; *filled=(wr+s->slots-rd)%s->slots; return 1; }
static void notify(Stream* s, u32 filled){
  u32 avail= s->input? filled : s->slots-1-filled;
  if(s->data_mode==2 && s->data_ev && avail>=(u32)(s->threshold<0? 0 : s->threshold)) kevent_signal(s->data_ev); }

/* ---------------------------------------------------------------- the 5 ms pump */
static void pump_once(float* mix){
  int any=0; memset(mix,0,sizeof(float)*BLOCK*2);
  lk();
  for(int i=0;i<MAX_STREAMS;i++){ Stream* s=&g_st[i]; if(!s->used || !s->open || !s->engaged || s->faulted) continue;
    u32 rd, wr, filled; if(!occupancy(s,&rd,&wr,&filled)){ s->faulted=1; WARN("sysmix: stream %u: bad cursors, stopped\n",s->id); continue; }
    if(s->input){   /* the microphone: silence */
      u32 space=s->slots-1-filled, n= space<BLOCK? space : BLOCK;
      for(u32 k=0;k<n;k++){ u32 slot=(wr+k)%s->slots; memset(GP(s->buf+PAYLOAD_OFF+(u64)slot*s->frame_bytes),0,s->frame_bytes); }
      __atomic_store_n((u32*)GP(s->buf+WRITE_OFF),(wr+n)%s->slots,__ATOMIC_RELEASE); notify(s,filled+n); continue; }
    u32 take= filled<BLOCK? filled : BLOCK;
    for(u32 k=0;k<take;k++){ u64 a=s->buf+PAYLOAD_OFF+(u64)((rd+k)%s->slots)*s->frame_bytes; float l=0, r=0;
      if(s->sample_type==5){ const float* f=(const float*)GP(a);
        if(s->channels==6){ l=f[0]+0.707f*f[2]+0.707f*f[4]; r=f[1]+0.707f*f[2]+0.707f*f[5]; } else { l=f[0]; r=f[1]; } }
      else { const i16* p=(const i16*)GP(a);
        if(s->channels==6){ l=(p[0]+0.707f*p[2]+0.707f*p[4])/32768.f; r=(p[1]+0.707f*p[2]+0.707f*p[5])/32768.f; } else { l=p[0]/32768.f; r=p[1]/32768.f; } }
      if(l!=0 || r!=0) s->nonzero++;
      mix[k*2]+=l*s->gain; mix[k*2+1]+=r*s->gain; }
    if(take){ __atomic_store_n((u32*)GP(s->buf+READ_OFF),(rd+take)%s->slots,__ATOMIC_RELEASE); s->frames_out+=take; any=1; }
    notify(s,filled-take);
    if(s->frames_out && (s->frames_out/BLOCK)%2000==1 && take) LOG("sysmix: stream %u: %llu frames played (%llu not silent)\n",s->id,(unsigned long long)s->frames_out,(unsigned long long)s->nonzero); }
  ulk();
  (void)any; }

static void pump_thread(void* arg){ (void)arg;
  static float mix[BLOCK*2]; u64 next=plat_ns(), t=0; unsigned long long it=0;
  static int diag=-1; if(diag<0) diag= getenv("SWR_SYSMIX_DIAG")!=NULL;
  for(;;){
    /* (starfox) SWR_SYSMIX_DIAG=1: every 2 s, each engaged stream's cursors, fill and data event (VM runs stall when the
       game's sim_audio job stops and the game's watchdog kills it: "System vgame_sim appears dead") */
    if(diag && ++it%400==0){ lk(); for(int i=0;i<MAX_STREAMS;i++){ Stream* s=&g_st[i]; if(!s->used) continue; u32 rd=0,wr=0,f=0; int ok=s->open? occupancy(s,&rd,&wr,&f) : 0;
        LOG("sysmix diag: stream %u open %d engaged %d faulted %d rd %u wr %u filled %u/%u mode %u thr %d ev %d played %llu\n",s->id,s->open,s->engaged,s->faulted,rd,wr,ok? f : 0,s->slots,s->data_mode,s->threshold,
            s->data_ev? (int)s->data_ev->signaled : -1,(unsigned long long)s->frames_out); } ulk(); }
    pump_once(mix);
    for(int k=0;k<BLOCK*2;k++){ if(mix[k]>1.f) mix[k]=1.f; else if(mix[k]<-1.f) mix[k]=-1.f; }
    t+=5000000ull; swr_audio_submit_at(mix,BLOCK,t);   /* blocks while the output queue is full */
    /* (starfox) SWR_AUDIO_SYNC=1|2: a block of game audio every 5 ms / game speed, so the game's audio engine runs at the
       picture's pace when the frame rate is below the game's step rate (main.c swr_game_speed); the output queue then
       plays the slower stream (=1 slowed down, =2 time-stretched, pitch kept) */
    { static int sync=-1; if(sync<0){ const char* e=getenv("SWR_AUDIO_SYNC"); sync= e? atoi(e) : 0; }
      u64 step=5000000ull; if(sync){ extern double swr_game_speed(void); double sp=swr_game_speed(); step=(u64)(5000000.0/sp); }
      next+=step; }
    u64 now=plat_ns(); if(now<next) plat_sleep_ns((i64)(next-now)); else if(now>next+50000000ull) next=now; } }

static void pump_start(void){ if(g_pump_started) return; g_pump_started=1;
  if(plat_thread(pump_thread,NULL,256*1024)){ g_pump_started=0; WARN("sysmix: the output thread did not start\n"); } else LOG("sysmix: output thread started (240 frames every 5 ms)\n"); }

static int set_engaged(u32 id, int on){
  lk(); Stream* s=find(id); if(!s){ ulk(); return R_NOT_FOUND; }
  if(!s->open || s->faulted){ ulk(); return R_FAILED; }
  if(s->engaged!=on){ s->engaged=on; if(s->state_ev) kevent_signal(s->state_ev); }
  u32 rd, wr, filled; if(on && occupancy(s,&rd,&wr,&filled)) notify(s,filled);
  ulk(); LOG("sysmix: stream %u %s\n",id,on? "engaged" : "disengaged"); if(on) pump_start(); return 0; }

/* ---------------------------------------------------------------- audsmx:u stream object */
static KEvent* new_event(const char* n){ KEvent* e=kevent_new(n,1); kobj_ref(&e->o); return e; }

static int stream_disp(SvcObj* o, IpcCtx* c){
  u32 id=(u32)o->u[0]; lk(); Stream* s=find(id); ulk(); if(!s) return R_NOT_FOUND;
  switch(c->cmd){
    case 0: { u32 type=in32(c,0), ch=in32(c,4), rate=in32(c,8), frames=in32(c,12), prefill=in32(c,16), fl=in32(c,20);
      if(!format_ok(type,ch,rate,s->input) || prefill || fl){ WARN("sysmix: stream %u open: type %u, %u ch, %u Hz, prefill %u, flags %x not supported\n",id,type,ch,rate,prefill,fl); return R_NOT_SUPPORTED; }
      u64 slots=(u64)frames+1, fb=(u64)ch*sample_size(type);
      if(!frames || PAYLOAD_OFF+slots*fb>s->size){ WARN("sysmix: stream %u: %u frames don't fit %llx bytes\n",id,frames,(unsigned long long)s->size); return R_INVALID_ARG; }
      lk(); s->sample_type=type; s->channels=ch; s->slots=(u32)slots; s->frame_bytes=(u32)fb; s->open=1; s->faulted=0; s->engaged=0; s->gain=1.f; ulk();
      kevent_signal(s->state_ev);
      LOG("sysmix: stream %u open: %s, %u ch, %u Hz, %u frames (%s)\n",id,type==5? "f32" : "s16",ch,rate,frames,s->input? "input" : "output");
      return 0; }
    case 1: lk(); s->open=s->engaged=0; ulk(); kevent_signal(s->state_ev); return 0;
    case 2: lk(); out32(c, s->open && !s->faulted? (s->engaged? 2 : 1) : 0); ulk(); return 0;
    case 3: { float g=s->gain; u32 v; memcpy(&v,&g,4); out32(c,v); return 0; }
    case 4: { u32 v=in32(c,0); float g; memcpy(&g,&v,4); if(g<0 || g!=g) return R_INVALID_ARG; s->gain=g; return 0; }
    case 5: out_copy_h(c,h_new(&s->state_ev->o)); return 0;
    case 6: return 0;
    case 7: { u32 mode=in32(c,0); i32 thr=(i32)in32(c,4);
      if(mode!=0 && mode!=2) return R_NOT_SUPPORTED;
      lk(); s->data_mode=mode; s->threshold=thr; u32 rd, wr, filled; if(s->open && occupancy(s,&rd,&wr,&filled)) notify(s,filled); ulk();
      out_copy_h(c,h_new(&s->data_ev->o)); return 0; }
    case 8: lk(); s->data_mode=0; ulk(); return 0;
    case 9: case 10: return R_NOT_SUPPORTED;   /* Clock, Prime */
    case 11: out32(c,0); return 0;              /* Purge: output has nothing to drop */
    case 12: return 0;                          /* Rename */
  }
  if(ipc_warn_once(o->name,c->cmd)) WARN("sysmix: stream cmd %u not handled\n",c->cmd);
  return 0; }

static void stream_destroy(SvcObj* o){ lk(); Stream* s=find((u32)o->u[0]); if(s){ s->used=s->open=s->engaged=0; } ulk(); }

/* audsmx:u user session: 1 CreateStream(u32 device, u32 flags, u64 aruid, u64 buffer, u64 size), 2/3 Engage/Disengage */
static int session_disp(SvcObj* o, IpcCtx* c){
  switch(c->cmd){
    case 1: { u32 dev=in32(c,0), fl=in32(c,4); u64 buf=in64(c,16), size=in64(c,24); int input= dev==2;
      if((dev!=1 && dev!=2) || !buf || (buf&0xFFF) || (size&0xFFF) || size<0x2000 || !gok(buf,size)){
        WARN("sysmix: CreateStream device %u flags %x buffer %llx size %llx refused\n",dev,fl,(unsigned long long)buf,(unsigned long long)size); return R_INVALID_ARG; }
      lk(); int i=0; while(i<MAX_STREAMS && g_st[i].used) i++;
      if(i==MAX_STREAMS){ ulk(); WARN("sysmix: no stream slot\n"); return R_FAILED; }
      Stream* s=&g_st[i]; KEvent* se=s->state_ev? s->state_ev : new_event("sysmix state"); KEvent* de=s->data_ev? s->data_ev : new_event("sysmix data");
      memset(s,0,sizeof *s); s->used=1; s->id=g_next_id++; s->flags=fl; s->buf=buf; s->size=size; s->input=input; s->gain=1.f; s->state_ev=se; s->data_ev=de;
      u32 id=s->id; ulk();
      SvcObj* so=svcobj_new("audsmx:u stream",stream_disp,0); so->u[0]=id; so->destroy=stream_destroy;
      out32(c,id); out_obj(c,so);
      LOG("sysmix: stream %u created: %s, flags %x, ring %llx size %llx\n",id,input? "input" : "output",fl,(unsigned long long)buf,(unsigned long long)size);
      return 0; }
    case 2: case 3: { u64 a, n; buf_in(c,0,&a,&n); int rc=0;
      for(u64 k=0;k+4<=n && gok(a+k,4);k+=4){ rc=set_engaged(gr32(a+k),c->cmd==2); if(rc) break; } return rc; }
  }
  if(ipc_warn_once(o->name,c->cmd)) WARN("sysmix: session cmd %u not handled\n",c->cmd);
  return 0; }

static int audsmx_disp(SvcObj* o, IpcCtx* c){
  if(c->cmd==0){ out_obj(c,svcobj_new("audsmx:u session",session_disp,0)); return 0; }   /* OpenUserSession(process handle) */
  if(ipc_warn_once(o->name,c->cmd)) WARN("sysmix: audsmx:u cmd %u not handled\n",c->cmd);
  return 0; }

/* ---------------------------------------------------------------- auddmg:u */
static const char* k_out_name="AudioVirtualOutput0"; static const char* k_in_name="AudioVirtualInput0";
static KEvent* g_dev_state_ev;

static void write_name(IpcCtx* c, const char* nm){ u64 a, n; if(buf_out(c,0,&a,&n) && n && gok(a,n)){ memset(GP(a),0,n<0x100? n : 0x100); memcpy(GP(a),nm,strlen(nm)<n? strlen(nm) : n-1); } }

static int devmgr_disp(SvcObj* o, IpcCtx* c){
  u32 fn=in32(c,0); int input= fn==2;
  switch(c->cmd){
    case 0: { u64 a, n; u32 cnt=0; if(buf_out(c,0,&a,&n) && n>=0x100 && gok(a,0x100)){ write_name(c,input? k_in_name : k_out_name); cnt=1; } out32(c,cnt); return 0; }
    case 100: write_name(c,input? k_in_name : k_out_name); return 0;
    case 300: { u32 type=in32(c,0), ch=in32(c,4), rate=in32(c,8), f=in32(c,12);
      int ok= (f==1 || f==2) && format_ok(type,ch,rate,f==2);
      { static int nl; if(nl++<4) LOG("sysmix: format type %u, %u ch, %u Hz for %s: %s\n",type,ch,rate,f==2? "input" : "output",ok? "supported" : "not supported"); }
      return ok? 0 : R_NOT_SUPPORTED; }
    case 401: { u64 a, n; if(!buf_out(c,0,&a,&n) || n<0x228 || !gok(a,0x228)){ WARN("sysmix: properties buffer too small (%llx)\n",(unsigned long long)n); return R_INVALID_ARG; }
      u8* b=GP(a); memset(b,0,0x228);
      u64 ia, in; if(buf_in(c,0,&ia,&in) && in && gok(ia,in) && *(const char*)GP(ia)) memcpy(b,GP(ia),in<0xFF? in : 0xFF);
      else memcpy(b,input? k_in_name : k_out_name,strlen(input? k_in_name : k_out_name));
      u32 v; v=3; memcpy(b+0x100,&v,4); v=2; memcpy(b+0x104,&v,4); v=2; memcpy(b+0x108,&v,4); v=48000; memcpy(b+0x10c,&v,4);
      const char* phys= input? "AudioBuiltInMicrophone" : "AudioTvOutput"; memcpy(b+0x110,phys,strlen(phys));
      u64 lat=10000000ull; memcpy(b+0x218,&lat,8); v= input? 2 : 1; memcpy(b+0x220,&v,4);
      { static int nl; if(nl++<2) LOG("sysmix: device properties for %s: 2 ch, 48000 Hz, 10 ms\n",input? "input" : "output"); }
      return 0; }
    case 500: if(!g_dev_state_ev) g_dev_state_ev=new_event("auddmg state"); out_copy_h(c,h_new(&g_dev_state_ev->o)); return 0;
    case 700: return set_engaged(in32(c,0),1);   /* AttachStream(id, functionality, name) */
    case 800: return set_engaged(in32(c,0),0);   /* DetachStream(id) */
  }
  if(ipc_warn_once(o->name,c->cmd)) WARN("sysmix: device manager cmd %u not handled\n",c->cmd);
  return 0; }

static int auddmg_disp(SvcObj* o, IpcCtx* c){
  if(c->cmd==0){ out_obj(c,svcobj_new("auddmg:u manager",devmgr_disp,0)); return 0; }   /* the virtual device manager */
  if(ipc_warn_once(o->name,c->cmd)) WARN("sysmix: auddmg:u cmd %u not handled\n",c->cmd);
  return 0; }

static SvcObj* new_auddmg(void){ return svcobj_new("auddmg:u",auddmg_disp,0); }
static SvcObj* new_audsmx(void){ return svcobj_new("audsmx:u",audsmx_disp,0); }

void svc_nx2audio_init(void){
  if(getenv("SWR_NO_NX2_AUDIO")) return;
  svc_register("auddmg:u",new_auddmg); svc_register("audsmx:u",new_audsmx); }
