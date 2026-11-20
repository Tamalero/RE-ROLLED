/* SwitchRecomp by MZ Labs, Copyright 2026 MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt. */
#ifndef SWR_AUDIO_QUEUE_H
#define SWR_AUDIO_QUEUE_H
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/* one continuous source timeline, interpolation across IPC packets included. frames that don't fit yet stay with
   the producer */
typedef struct {
  float* pcm;
  unsigned capacity,head,count,waiting;
  uint64_t accepted,consumed;
  double phase,rate;
  float previous[2],envelope;
  int primed;
  /* (starfox) WSOLA time-stretch state (SWR_AUDIO_SYNC=2): slowed playback without lowering the pitch */
  float ts_tail[512*2], ts_out[512*2]; unsigned ts_outn, ts_outi; double ts_ana; long ts_prev; int ts_on;
} SwrAudioQueue;

static int swr_aq_init(SwrAudioQueue* q,unsigned capacity){
  memset(q,0,sizeof *q); q->pcm=calloc((size_t)capacity*2,sizeof(float));
  q->capacity=q->pcm?capacity:0; q->rate=1; return q->pcm!=NULL;
}
static void swr_aq_free(SwrAudioQueue* q){ free(q->pcm); memset(q,0,sizeof *q); }
static unsigned swr_aq_push(SwrAudioQueue* q,const float* pcm,unsigned frames){
  unsigned take=q->capacity-q->count; if(take>frames) take=frames;
  for(unsigned i=0;i<take;i++){
    unsigned at=(q->head+q->count+i)%q->capacity;
    for(unsigned ch=0;ch<2;ch++){ float x=pcm[i*2+ch]; q->pcm[at*2+ch]=isfinite(x)?x:0; }
  }
  q->count+=take; q->accepted+=take; return take;
}
static void swr_aq_pop(SwrAudioQueue* q){
  q->previous[0]=q->pcm[q->head*2]; q->previous[1]=q->pcm[q->head*2+1];
  q->head=(q->head+1)%q->capacity; q->count--; q->consumed++;
}
/* (starfox) WSOLA: 1024-frame Hann windows, 512 out per hop, the next window taken where it best continues the last one
   within +-256 frames of the nominal analysis point (which advances 512*rate per hop). Positions are relative to head */
#define TS_N 1024
#define TS_H 512
#define TS_D 256
static float swr_ts_x(const SwrAudioQueue* q,long i,int ch){ return q->pcm[((q->head+(unsigned long)i)%q->capacity)*2+ch]; }
static int swr_ts_hop(SwrAudioQueue* q,double rate){
  long nom=(long)(q->ts_ana+0.5);
  if((long)q->count < nom+TS_D+TS_N) return 0;                         /* not enough input yet */
  long best=nom<0? 0 : nom;
  if(q->ts_on){
    long nat=q->ts_prev+TS_H; double bc=-1e30;
    long lo=nom-TS_D, hi=nom+TS_D; if(lo<0) lo=0;
    for(long k=lo;k<=hi;k+=2){ double c=0; for(long i=0;i<TS_H;i+=2) c+=(double)(swr_ts_x(q,k+i,0)+swr_ts_x(q,k+i,1))*(swr_ts_x(q,nat+i,0)+swr_ts_x(q,nat+i,1)); if(c>bc){ bc=c; best=k; } }
  }
  for(int i=0;i<TS_N;i++){ float w=0.5f-0.5f*cosf(6.2831853f*(float)i/(float)TS_N);
    for(int ch=0;ch<2;ch++){ float v=swr_ts_x(q,best+i,ch)*w;
      if(i<TS_H) q->ts_out[i*2+ch]=(q->ts_on? q->ts_tail[i*2+ch] : 0)+v; else q->ts_tail[(i-TS_H)*2+ch]=v; } }
  q->ts_on=1; q->ts_outn=TS_H; q->ts_outi=0; q->ts_prev=best; q->ts_ana+=TS_H*rate;
  /* drop what no later hop can use */
  long keep=q->ts_prev+TS_H; long a=(long)q->ts_ana-TS_D; if(a<keep) keep=a; if(keep<0) keep=0;
  for(long i=0;i<keep && q->count;i++) swr_aq_pop(q);
  q->ts_prev-=keep; q->ts_ana-=(double)keep; return 1; }
static void swr_aq_render_ts(SwrAudioQueue* q,float* out,unsigned frames){
  double target=(double)q->count/4800.0; if(target>1) target=1; if(target<.2) target=.2;
  for(unsigned i=0;i<frames;i++){
    if(q->ts_outi>=q->ts_outn){
      q->rate+=(target-q->rate)*.05;
      if(!swr_ts_hop(q,q->rate)){ out[i*2]=out[i*2+1]=0; continue; } }
    out[i*2]=q->ts_out[q->ts_outi*2]; out[i*2+1]=q->ts_out[q->ts_outi*2+1]; q->ts_outi++; } }

static void swr_aq_render(SwrAudioQueue* q,float* out,unsigned frames,int smooth){
  { static int ts=-1; if(ts<0){ const char* e=getenv("SWR_AUDIO_SYNC"); ts= e && atoi(e)==2; }
    if(ts && smooth){ swr_aq_render_ts(q,out,frames); return; } }
  /* 100ms is the adaptive reserve. a producer giving half real time ends up around half speed, playback never
     speeds up to throw away backlog */
  double target=smooth?(double)q->count/4800.0:1.0;
  if(target>1) target=1; if(target<.02) target=.02;
  if(!smooth) q->rate=1;
  for(unsigned i=0;i<frames;i++){
    if(!q->primed){
      q->waiting++;
      if(q->count && (q->count>=2400 || q->waiting>=2400)){
        swr_aq_pop(q); q->primed=1; q->envelope=1; q->rate=target;
      } else { out[i*2]=out[i*2+1]=0; continue; }
    }
    if(!q->count){
      /* a real stall can't give future samples, so fade the held end to silence without moving the source cursor
         and pick that cursor back up after */
      out[i*2]=q->previous[0]*q->envelope;
      out[i*2+1]=q->previous[1]*q->envelope;
      q->envelope-=1.f/240.f; if(q->envelope<0) q->envelope=0; continue;
    }
    if(q->envelope<1){
      q->envelope+=1.f/240.f; if(q->envelope>1) q->envelope=1;
      out[i*2]=q->previous[0]*q->envelope; out[i*2+1]=q->previous[1]*q->envelope;
      continue;
    }
    for(unsigned ch=0;ch<2;ch++) out[i*2+ch]=q->previous[ch]+(q->pcm[q->head*2+ch]-q->previous[ch])*(float)q->phase;
    q->rate+=(target-q->rate)*.0005;
    q->phase+=q->rate;
    if(q->phase>=1){ q->phase-=1; swr_aq_pop(q); }
  }
}
#endif
