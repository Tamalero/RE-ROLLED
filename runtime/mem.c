/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* guest address space. one big host reservation, guest address == offset into it. the block list (kept sorted) is
   only there for svcQueryMemory and friends */
#include "rt.h"

u8* g_mem;
u64 g_heap_size, g_heap_max = 0x180000000ull;   /* heap cap: 6 GB */
u64 g_alias_size=0x1000000000ull, g_stack_base=0x1300000000ull, g_kern_base=0x1400000000ull, g_kern_end=0x1800000000ull;
int g_as36;
u64 g_heap_region=0x200000000ull, g_alias_base=0x300000000ull;
void mem_layout_nx2(void){ if(g_as36) return; g_heap_region=0x300000000ull; g_alias_base=0x400000000ull; g_alias_size=0xF00000000ull; }
void mem_layout_36bit(void){ g_as36=1; g_alias_size=0xA00000000ull; g_stack_base=0xD00000000ull; g_kern_base=0xE00000000ull; g_kern_end=0x1000000000ull; }

static MemBlock* blk; static int nblk, capblk;
static PMutex g_memlock;

int guest_range_valid(u64 addr, u64 size){
  return addr<=AS_SIZE && size<=AS_SIZE-addr;
}

int g_identity_mem;   /* guest address == host address (renderer=vulkan, plat_identity_early): g_mem stays 0 */
static void ins_at(int i, MemBlock b);
void mem_init(void){
  pm_init(&g_memlock);
  if(g_identity_mem){   /* Windows keeps the first 64 KB and two fixed pages at 7ffe0000: page 0 can't be mapped, and the game never gets that hole */
    MemBlock h={0x7FFE0000ull,0x10000,MS_INACCESSIBLE,0,0,0,0}; ins_at(0,h); LOG("memory: identity mapped, guest address == host address\n"); return; }
  g_mem = plat_vm_reserve(AS_SIZE);
  if(!g_mem) fatal("Could not reserve %llu GB of virtual memory for the game.", (unsigned long long)(AS_SIZE>>30));
  /* page 0 is mapped and zeroed so a NULL(+off) read gives 0 instead of a crash */
  plat_vm_commit(g_mem,0x10000);
}

static void ins_at(int i, MemBlock b){
  if(nblk==capblk){ capblk=capblk? capblk*2 : 256; blk=realloc(blk,sizeof(MemBlock)*capblk); }
  memmove(blk+i+1,blk+i,sizeof(MemBlock)*(nblk-i)); blk[i]=b; nblk++; }

static void del_at(int i){ memmove(blk+i,blk+i+1,sizeof(MemBlock)*(nblk-i-1)); nblk--; }

/* split so [a,a+s) starts and ends on block edges, returns index of first block */
static void split_at(u64 a){
  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i];
    if(b->addr<a && a<b->addr+b->size){ MemBlock n=*b; n.addr=a; n.size=b->addr+b->size-a; b->size=a-b->addr; ins_at(i+1,n); return; } } }

static void merge(void){
  for(int i=0;i+1<nblk;){ MemBlock* a=&blk[i], *b=&blk[i+1];
    if(a->addr+a->size==b->addr && a->state==b->state && a->perm==b->perm && a->attr==b->attr && a->ipc==b->ipc && a->dev==b->dev){ a->size+=b->size; del_at(i+1); }
    else i++; } }

int mem_is_free(u64 a, u64 s){
  if(a<AS_BASE || a+s>AS_SIZE || a+s<a) return 0;
  /* blocks are sorted and don't overlap: find the first one ending after a, only that one can overlap */
  int first=0,last=nblk;
  while(first<last){ int mid=first+(last-first)/2; if(blk[mid].addr+blk[mid].size<=a) first=mid+1; else last=mid; }
  if(first<nblk && blk[first].addr<a+s) return 0;
  return 1; }

int mem_map(u64 a, u64 s, u32 state, u32 perm){
  if(!s) return 0;
  a&=~0xFFFull; s=(s+0xFFF)&~0xFFFull;
  pm_lock(&g_memlock);
  if(!mem_is_free(a,s)){ pm_unlock(&g_memlock); return -1; }
  if(plat_vm_commit(GP(a),s)){ pm_unlock(&g_memlock); return -2; }
  int i=0; while(i<nblk && blk[i].addr<a) i++;
  MemBlock b={a,s,state,perm,0,0,0}; ins_at(i,b); merge();
  pm_unlock(&g_memlock); return 0; }

/* (starfox) the last 512 unmaps, for the crash report: VM runs died ~40 s in when Eden's buffer cache copied a uniform
   buffer from game memory that was no longer mapped (game address 5e4c00000) */
typedef struct { u64 a, s, ns; } UnmapRec;
static UnmapRec g_unmaps[512]; static u32 g_nunmaps;
void mem_unmap_history(u64 ga, u64 window){
  u32 n= g_nunmaps<512? g_nunmaps : 512; int shown=0; u64 now=plat_ns();
  for(u32 k=0;k<n;k++){ const UnmapRec* r=&g_unmaps[(g_nunmaps-1-k)&511];
    if(r->a+r->s+window<ga || r->a>ga+window) continue;
    LOG("  unmapped %llx-%llx (%llu KB) %.3f s before the crash%s\n",(unsigned long long)r->a,(unsigned long long)(r->a+r->s),
        (unsigned long long)(r->s>>10),(now-r->ns)/1e9, (ga>=r->a && ga<r->a+r->s)? "  <-- contains the address" : "");
    if(++shown>=12) break; }
  if(!shown) LOG("  no unmap within %llu MB of it among the last %u\n",(unsigned long long)(window>>20),n); }

int mem_unmap(u64 a, u64 s){
  a&=~0xFFFull; s=(s+0xFFF)&~0xFFFull;
  { UnmapRec* r=&g_unmaps[g_nunmaps++&511]; r->a=a; r->s=s; r->ns=plat_ns(); }
  pm_lock(&g_memlock);
  split_at(a); split_at(a+s);
  for(int i=0;i<nblk;){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s) del_at(i); else i++; }
  plat_vm_decommit(GP(a),s);
  { extern void (*g_ww_touch)(u64); if(g_ww_touch && s){ for(u64 o=0;o<s;o+=0x10000) g_ww_touch(a+o); g_ww_touch(a+s-1); } }   /* fresh pages read as zero */
  pm_unlock(&g_memlock); return 0; }

/* (starfox) 1 when every byte of [a, a+n) is in a mapped block (backed by host memory), 0 otherwise. For the renderer's
   guest-memory reads (shim ReadBlock): Eden's buffer cache can copy a uniform buffer past the end of a mapping, which reads
   zeros on Eden's own platforms but faulted here (VM runs died at 43 s on game address 5e4c00000, a never-mapped 2 MB hole) */
int swr_mem_readable(u64 a, u64 n){
  u64 e=a+n; if(e<a) return 0;
  while(a<e){ MemBlock b; mem_query(a,&b);
    if(b.state==MS_FREE || b.state==MS_INACCESSIBLE || !b.size) return 0;
    a=b.addr+b.size; }
  return 1; }

int mem_set_state(u64 a, u64 s, u32 state, u32 perm){
  a&=~0xFFFull; s=(s+0xFFF)&~0xFFFull;
  pm_lock(&g_memlock); split_at(a); split_at(a+s);
  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s){ if(state!=0xFFFFFFFFu) b->state=state; if(perm!=0xFFFFFFFFu) b->perm=perm; } }
  merge(); pm_unlock(&g_memlock); return 0; }

int mem_set_attr(u64 a, u64 s, u32 mask, u32 attr){
  pm_lock(&g_memlock); split_at(a); split_at(a+s);
  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s) b->attr=(b->attr&~mask)|(attr&mask); }
  merge(); pm_unlock(&g_memlock); return 0; }

void mem_query(u64 a, MemBlock* o){
  pm_lock(&g_memlock);
  if(a>=AS_SIZE){ o->addr=AS_SIZE; o->size=0-AS_SIZE; o->state=MS_INACCESSIBLE; o->perm=0; o->attr=o->ipc=o->dev=0; pm_unlock(&g_memlock); return; }
  /* blocks are sorted and don't overlap. find the last start <= a, its next block gives the same free gap as a
     full scan. the lock stays, map/unmap and permission changes can split or reallocate this array */
  int first=0,last=nblk;
  while(first<last){ int mid=first+(last-first)/2; if(blk[mid].addr<=a) first=mid+1; else last=mid; }
  u64 lo=0, hi=first<nblk?blk[first].addr:AS_SIZE;
  if(first){ MemBlock* b=&blk[first-1]; lo=b->addr+b->size;
    if(a<lo){ *o=*b; pm_unlock(&g_memlock); return; }}
  if(a<AS_BASE){ hi= hi<AS_BASE? hi : AS_BASE; o->addr=0; o->size=hi; o->state=MS_INACCESSIBLE; o->perm=0; o->attr=o->ipc=o->dev=0; pm_unlock(&g_memlock); return; }
  if(lo<AS_BASE) lo=AS_BASE;
  o->addr=lo; o->size=hi-lo; o->state=MS_FREE; o->perm=0; o->attr=o->ipc=o->dev=0;
  pm_unlock(&g_memlock); }

static int guest_span_has_perm(u64 addr, u64 size, u64 alignment, u32 required_perm){
  if(!alignment) alignment=1;
  if((alignment & (alignment-1)) || (addr & (alignment-1))) return 0;
  if(!guest_range_valid(addr,size)) return 0;
  if(!size) return 1;
  u64 cur=addr, remaining=size;
  while(remaining){
    MemBlock b; mem_query(cur,&b);
    if(b.state==MS_FREE || b.state==MS_INACCESSIBLE || (b.perm&required_perm)!=required_perm) return 0;
    if(cur<b.addr || b.addr>AS_SIZE || b.size>AS_SIZE-b.addr) return 0;
    u64 end=b.addr+b.size;
    if(end<=cur) return 0;
    u64 covered=end-cur;
    if(covered>remaining) covered=remaining;
    cur+=covered;
    remaining-=covered;
  }
  return 1;
}

int guest_span_readable(u64 addr, u64 size, u64 alignment){
  return guest_span_has_perm(addr,size,alignment,PERM_R);
}

int guest_span_writable(u64 addr, u64 size, u64 alignment){
  return guest_span_has_perm(addr,size,alignment,PERM_W);
}

u64 mem_find_free(u64 lo, u64 hi, u64 size, u64 align){
  if(!align) align=0x1000;
  pm_lock(&g_memlock);
  u64 a=(lo+align-1)&~(align-1);
  if(a<lo || a+size<a || a+size>hi){ pm_unlock(&g_memlock); return 0; }
  /* one pass over the sorted blocks. restarting at block 0 after every clash was quadratic with big address spaces */
  for(int i=0;i<nblk;i++){
    MemBlock* b=&blk[i];
    if(b->addr+b->size<=a) continue;
    if(b->addr>=a+size) break;
    u64 end=b->addr+b->size;
    if(end>UINT64_MAX-(align-1)){ pm_unlock(&g_memlock); return 0; }
    a=(end+align-1)&~(align-1);
    if(a<end || a+size<a || a+size>hi){ pm_unlock(&g_memlock); return 0; }
  }
  pm_unlock(&g_memlock); return a; }

u64 kmem_alloc(u64 size, u32 state, u32 perm){
  size=(size+0xFFF)&~0xFFFull;
  for(;;){ u64 a=mem_find_free(KERN_BASE,KERN_END,size+0x1000,0x1000);   /* + guard page */
    if(!a) break;
    int r=mem_map(a,size,state,perm); if(!r) return a;
    if(r!=-1) break;   /* -1: another thread took the range between find and map, look again */ }
  fatal("kmem_alloc: out of memory (%llx)",(unsigned long long)size); return 0; }

u64 mem_heap_set(u64 size){
  /* the cap never goes below what GetInfo tells the game it has. kirby's dream buffet with memory_gb=8 asks for
     total minus used (7.1 GB) and aborts if a lower cap says no */
  { extern u64 kernel_mem_total(void); u64 cap=g_heap_max, t=kernel_mem_total(); if(t>cap) cap=t; if(cap>HEAP_SIZE) cap=HEAP_SIZE;
    if(size>cap) return 0; }
  if(size>g_heap_size){
    u64 add=size-g_heap_size;
    pm_lock(&g_memlock);
    int ok=!plat_vm_commit(GP(HEAP_BASE+g_heap_size),add);
    if(ok){
      int found=0;
      for(int i=0;i<nblk;i++) if(blk[i].addr+blk[i].size==HEAP_BASE+g_heap_size && blk[i].state==MS_NORMAL && g_heap_size){ blk[i].size+=add; found=1; break; }
      if(!found){ int i=0; while(i<nblk && blk[i].addr<HEAP_BASE+g_heap_size) i++; MemBlock b={HEAP_BASE+g_heap_size,add,MS_NORMAL,PERM_RW,0,0,0}; ins_at(i,b); }
      merge();
    }
    pm_unlock(&g_memlock);
    if(!ok) return 0;
  } else if(size<g_heap_size){
    mem_unmap(HEAP_BASE+size,g_heap_size-size);
  }
  g_heap_size=size;
  return HEAP_BASE;
}
