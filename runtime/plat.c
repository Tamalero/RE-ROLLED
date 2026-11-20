/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
#define _GNU_SOURCE

/* platform glue: threads, timers, VM, files. win32 + posix */
#include "rt.h"
#include <time.h>

__thread void* tls_thread;
int g_verbose = 1;
static FILE* g_logf;
static PMutex g_logm; static int g_logm_ok;

__thread FILE* g_log_redirect;   /* redirect for the threads.txt dumps so they don't end up in the log, it's per
                                    thread so the other threads keep logging like normal */
void logf_(int lvl, const char* fmt, ...){
  if(!g_logm_ok){ pm_init(&g_logm); g_logm_ok=1; }
  char buf[2048]; va_list ap; va_start(ap,fmt); vsnprintf(buf,sizeof buf,fmt,ap); va_end(ap);
  { FILE* rf=g_log_redirect; if(rf){ fputs(buf,rf); return; } }
  static u64 t0; u64 now=plat_ns(); if(!t0) t0=now;
  char tb[24]; snprintf(tb,sizeof tb,"[%7.2f] ",(double)(now-t0)/1e9);
  pm_lock(&g_logm);
  if(!g_logf){ char p[1200]; snprintf(p,sizeof p,"%s%s.log",g_exedir,g_exename[0]?g_exename:"switchrecomp"); g_logf=fopen(p,"w"); }
  if(g_logf){ static int bol=1; if(bol) fputs(tb,g_logf); fputs(buf,g_logf); size_t L=strlen(buf); bol= L && buf[L-1]=='\n'; fflush(g_logf); }
  if(lvl<=1 || g_verbose>=2) fputs(buf,stderr);
  pm_unlock(&g_logm);
}

void fatal(const char* fmt, ...){
  char buf[4096]; va_list ap; va_start(ap,fmt); vsnprintf(buf,sizeof buf,fmt,ap); va_end(ap);
  logf_(0,"FATAL: %s\n",buf);
#if defined(_WIN32)
  { extern void win_fatal_box(const char*); win_fatal_box(buf); }
#else
  { char m[4400]; snprintf(m,sizeof m,"%s\n\nDetails are in %s.log",buf,g_exename); plat_message(m,1,1); }
#endif
  fflush(NULL);
  _exit(1);
}

#if defined(_WIN32)
/* ------------------------------------------------------------------ Windows */
#include <process.h>
#include <io.h>        /* _get_osfhandle */
void pm_init(PMutex* m){ InitializeSRWLock(&m->l); }

void pm_lock(PMutex* m){ AcquireSRWLockExclusive(&m->l); }

void pm_unlock(PMutex* m){ ReleaseSRWLockExclusive(&m->l); }

void pc_init(PCond* c){ InitializeConditionVariable(&c->c); }

void pc_signal(PCond* c){ WakeConditionVariable(&c->c); }

void pc_broadcast(PCond* c){ WakeAllConditionVariable(&c->c); }

int pc_wait(PCond* c, PMutex* m, i64 ns){
  DWORD ms= ns<0? INFINITE : (DWORD)((ns+999999)/1000000);
  if(!SleepConditionVariableSRW(&c->c,&m->l,ms,0)) return GetLastError()==ERROR_TIMEOUT? 1 : 0;
  return 0; }

typedef struct { PThreadFn fn; void* arg; } TArg;

static unsigned __stdcall tstart(void* p){ TArg a=*(TArg*)p; free(p); a.fn(a.arg); return 0; }

int plat_thread(PThreadFn fn, void* arg, size_t stack){
  TArg* a=malloc(sizeof *a); a->fn=fn; a->arg=arg;
  uintptr_t h=_beginthreadex(NULL,(unsigned)stack,tstart,a,STACK_SIZE_PARAM_IS_A_RESERVATION,NULL);
  if(!h) return -1;
  { extern void plat_prof_add_thread(HANDLE); plat_prof_add_thread((HANDLE)h); }
  CloseHandle((HANDLE)h); return 0; }

void plat_thread_exit(void){ _endthreadex(0); }

static LONG g_hires;

void plat_sleep_ns(i64 ns){
  if(!g_hires){ typedef UINT (WINAPI*TBP)(UINT); HMODULE w=LoadLibraryA("winmm.dll"); if(w){ TBP f=(TBP)GetProcAddress(w,"timeBeginPeriod"); if(f) f(1);} g_hires=1; }
  if(ns<=0){ SwitchToThread(); return; }
  /* use the high-res waitable timer when the OS has it */
  static __thread HANDLE tmr; if(!tmr){ tmr=CreateWaitableTimerExW(NULL,NULL,0x00000002/*HIGH_RESOLUTION*/,TIMER_ALL_ACCESS); if(!tmr) tmr=CreateWaitableTimerW(NULL,TRUE,NULL); }
  if(tmr){ LARGE_INTEGER due; due.QuadPart=-(ns/100); if(!due.QuadPart) due.QuadPart=-1; SetWaitableTimer(tmr,&due,0,NULL,NULL,FALSE); WaitForSingleObject(tmr,INFINITE); }
  else Sleep((DWORD)(ns/1000000)); }

void plat_yield(void){ SwitchToThread(); }

/* on 2 core CPUs the shader compiler (300-400 ms per shader on a celeron) ate more than a core in busy scenes, at
   the lowest priority it only gets what the game leaves free */
void plat_thread_low_priority(void){ extern int plat_ncpu(void); SetThreadPriority(GetCurrentThread(), plat_ncpu()<=2? THREAD_PRIORITY_LOWEST : THREAD_PRIORITY_BELOW_NORMAL); }

void plat_thread_high_priority(void){ SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_ABOVE_NORMAL); }

u64 plat_thread_cpu_ns(void){ FILETIME c,e,k,u; if(!GetThreadTimes(GetCurrentThread(),&c,&e,&k,&u)) return 0; return ((((u64)k.dwHighDateTime<<32)|k.dwLowDateTime)+(((u64)u.dwHighDateTime<<32)|u.dwLowDateTime))*100; }

u64 plat_process_cpu_ns(void){ FILETIME c,e,k,u; if(!GetProcessTimes(GetCurrentProcess(),&c,&e,&k,&u)) return 0; return ((((u64)k.dwHighDateTime<<32)|k.dwLowDateTime)+(((u64)u.dwHighDateTime<<32)|u.dwLowDateTime))*100; }

u64 plat_ns(void){ static LARGE_INTEGER f; LARGE_INTEGER t; if(!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
  return (u64)((double)t.QuadPart*1e9/(double)f.QuadPart); }

i64 plat_unix_time(void){ return (i64)time(NULL); }

/* UTC offset in seconds, DST included */
i64 plat_tz_offset(void){ TIME_ZONE_INFORMATION z; DWORD r=GetTimeZoneInformation(&z); if(r==TIME_ZONE_ID_INVALID) return 0;
  long b=z.Bias+(r==TIME_ZONE_ID_DAYLIGHT? z.DaylightBias : r==TIME_ZONE_ID_STANDARD? z.StandardBias : 0); return -(i64)b*60; }

int g_ww_ok;   /* MEM_WRITE_WATCH: Windows tracks written pages, so unchanged buffers don't need a reread */
u8* plat_vm_reserve(u64 size){ void* p=!getenv("SWR_WW")? NULL : VirtualAlloc(NULL,size,MEM_RESERVE|MEM_WRITE_WATCH,PAGE_NOACCESS);
  if(p){ g_ww_ok=1; return (u8*)p; } return (u8*)VirtualAlloc(NULL,size,MEM_RESERVE,PAGE_NOACCESS); }

int plat_ww_collect(u8* base, u64 size, void (*cb)(u64)){
  static PVOID a[16384]; if(!g_ww_ok) return -1;
  for(int it=0;it<64;it++){ ULONG_PTR n=16384; ULONG gran=0;
    if(GetWriteWatch(WRITE_WATCH_FLAG_RESET,base,(SIZE_T)size,a,&n,&gran)) return -1;
    for(ULONG_PTR i=0;i<n;i++) cb((u64)((u8*)a[i]-base));
    if(n<16384) break; }
  return 0; }

/* lazy commit: when Windows can't commit a big range up front (commit limit = RAM + page file, e.g. a Switch 2 game
   asking for a 9 GB heap), the range stays reserved and each page is committed the first time it's touched, from
   the vectored handler below. only real use counts against the limit then. */
#define LAZY_MAX 64
static struct { u8* p; u64 n; } g_lazy[LAZY_MAX]; static volatile LONG g_nlazy;
int plat_vm_commit(u8* p, u64 size){ if(VirtualAlloc(p,size,MEM_COMMIT,PAGE_READWRITE)) return 0;
  if(getenv("SWR_NO_LAZY")) return -1;
  LONG i=InterlockedIncrement(&g_nlazy)-1; if(i>=LAZY_MAX){ InterlockedDecrement(&g_nlazy); return -1; }
  g_lazy[i].p=p; g_lazy[i].n=size; MemoryBarrier();
  static int nl; if(nl++<4) fprintf(stderr,"memory: %llu MB can't be committed now, committing it page by page as it's used\n",(unsigned long long)(size>>20));
  return 0; }
void plat_lazy_touch(void* buf, u64 size){ if(!g_nlazy || !size) return;
  LONG n=g_nlazy;
  for(volatile u8* q=(u8*)((uintptr_t)buf&~(uintptr_t)0xFFF); q<(u8*)buf+size; q+=0x1000)
    for(LONG i=0;i<n && i<LAZY_MAX;i++) if((u8*)q>=g_lazy[i].p && (u8*)q<g_lazy[i].p+g_lazy[i].n){ *q=*q; break; } }
static LONG WINAPI veh_lazy(EXCEPTION_POINTERS* e){
  if(e->ExceptionRecord->ExceptionCode!=EXCEPTION_ACCESS_VIOLATION || e->ExceptionRecord->NumberParameters<2) return EXCEPTION_CONTINUE_SEARCH;
  u8* a=(u8*)e->ExceptionRecord->ExceptionInformation[1]; LONG n=g_nlazy;
  for(LONG i=0;i<n && i<LAZY_MAX;i++){ u8* p=g_lazy[i].p; u64 sz=g_lazy[i].n;
    if(a<p || a>=p+sz) continue;
    for(u64 ch=1<<20; ch>=0x1000; ch>>=4){   /* 1 MB, then 64 KB, then 4 KB */
      u8* c=(u8*)((uintptr_t)a&~(uintptr_t)(ch-1)); if(c<p) c=p; u64 len=ch; if(c+len>p+sz) len=(u64)(p+sz-c);
      if(VirtualAlloc(c,len,MEM_COMMIT,PAGE_READWRITE)) return EXCEPTION_CONTINUE_EXECUTION; }
    return EXCEPTION_CONTINUE_SEARCH; }   /* really out of memory: the crash report says so */
  return EXCEPTION_CONTINUE_SEARCH; }
LONG plat_lazy_try(EXCEPTION_POINTERS* e){ return veh_lazy(e); }   /* the NVN layer's handler asks first */

/* renderer=vulkan (the NVN layer): the game's addresses become the host's, since the layer reads the game's pointers
   directly. An exe with high-entropy ASLR has nothing below 128 GB but two fixed Windows pages at 7ffe0000 and, now and
   then, its main stack; when that's in the way this copy starts a new one and passes on its exit code. SWR_IDMEM=0/1 */
int plat_identity_early(void){
  extern int g_identity_mem; const char* gb=getenv("SWR_GPU"); const char* id=getenv("SWR_IDMEM");
  if(id? !atoi(id) : !(gb && !strcmp(gb,"nvn"))) return 0;
  void* a=VirtualAlloc((void*)AS_BASE,0x7FFE0000ull-AS_BASE,MEM_RESERVE,PAGE_NOACCESS);
  void* b=a? VirtualAlloc((void*)0x7FFF0000ull,AS_SIZE-0x7FFF0000ull,MEM_RESERVE,PAGE_NOACCESS) : NULL;
  if(a==(void*)AS_BASE && b==(void*)0x7FFF0000ull){ g_identity_mem=1; return 1; }
  char tries[16]; DWORD n=GetEnvironmentVariableA("SWR_IDMEM_TRY",tries,sizeof tries); int t= n? atoi(tries) : 0;
  if(t>=16) fatal("Could not reserve the game's addresses (below %llu GB) after %d tries.",(unsigned long long)(AS_SIZE>>30),t);
  snprintf(tries,sizeof tries,"%d",t+1); SetEnvironmentVariableA("SWR_IDMEM_TRY",tries);
  STARTUPINFOA si; PROCESS_INFORMATION pi; memset(&si,0,sizeof si); si.cb=sizeof si;
  if(!CreateProcessA(NULL,GetCommandLineA(),NULL,NULL,TRUE,0,NULL,NULL,&si,&pi)) fatal("Could not restart the game (error %lu).",GetLastError());
  WaitForSingleObject(pi.hProcess,INFINITE); DWORD rc=0; GetExitCodeProcess(pi.hProcess,&rc); ExitProcess(rc); return 0; }

void plat_vm_readonly(u8* p, u64 size){ DWORD o; VirtualProtect(p,size,PAGE_READONLY,&o); }
void plat_vm_decommit(u8* p, u64 size){ if(size) VirtualFree(p,size,MEM_DECOMMIT); }   /* size 0 at the base would decommit the whole reservation */

void* plat_dl_open(const char* path){ return (void*)LoadLibraryA(path); }

void* plat_dl_sym(void* h, const char* n){ return (void*)GetProcAddress((HMODULE)h,n); }

int plat_mkdir(const char* p){ return CreateDirectoryA(p,NULL)? 0 : -1; }

int plat_is_dir(const char* p){ DWORD a=GetFileAttributesA(p); return a!=INVALID_FILE_ATTRIBUTES && (a&FILE_ATTRIBUTE_DIRECTORY); }

int plat_dir_open(PDir* d, const char* path){ char p[1100]; snprintf(p,sizeof p,"%s\\*",path); WIN32_FIND_DATAA fd; HANDLE h=FindFirstFileA(p,&fd);
  if(h==INVALID_HANDLE_VALUE) return -1; d->h=h; d->first=1; strncpy(d->name,fd.cFileName,511); d->is_dir=(fd.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY)!=0;
  d->size=((u64)fd.nFileSizeHigh<<32)|fd.nFileSizeLow; return 0; }

int plat_dir_next(PDir* d){
  for(;;){
    if(d->first){ d->first=0; }
    else { WIN32_FIND_DATAA fd; if(!FindNextFileA((HANDLE)d->h,&fd)) return 0; strncpy(d->name,fd.cFileName,511); d->is_dir=(fd.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY)!=0; d->size=((u64)fd.nFileSizeHigh<<32)|fd.nFileSizeLow; }
    if(strcmp(d->name,".") && strcmp(d->name,"..")) return 1; } }

void plat_dir_close(PDir* d){ FindClose((HANDLE)d->h); }

u64 plat_file_size(const char* p){ WIN32_FILE_ATTRIBUTE_DATA a; if(!GetFileAttributesExA(p,GetFileExInfoStandard,&a)) return 0; return ((u64)a.nFileSizeHigh<<32)|a.nFileSizeLow; }

int plat_pread(FILE* f, void* buf, u64 size, u64 off){
  HANDLE h=(HANDLE)_get_osfhandle(_fileno(f)); OVERLAPPED ov; memset(&ov,0,sizeof ov); ov.Offset=(DWORD)off; ov.OffsetHigh=(DWORD)(off>>32);
  plat_lazy_touch(buf,size);   /* the kernel doesn't fault pages in for ReadFile: commit lazy pages first */
  DWORD got=0; if(!ReadFile(h,buf,(DWORD)size,&got,&ov)) return -1; return (int)got; }

int plat_ncpu(void){ SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }

void plat_battery(int* pct, int* chg){ SYSTEM_POWER_STATUS s; *pct=100; *chg=1;
  if(!GetSystemPowerStatus(&s) || (s.BatteryFlag&128) || s.BatteryLifePercent>100) return;
  *pct=s.BatteryLifePercent; *chg= s.ACLineStatus==1; }

/* a crash inside a system DLL (memcpy in msvcrt, the video driver) doesn't say anything by itself, so we log the
   return addresses into the runtime that are on the stack, those tell you what code called it */
static void log_runtime_callers(CONTEXT* c, int max){
  extern char __ImageBase; u64 b=(u64)(size_t)&__ImageBase;
  IMAGE_NT_HEADERS* nt=(IMAGE_NT_HEADERS*)(b+(u64)((IMAGE_DOS_HEADER*)b)->e_lfanew); u64 end=b+nt->OptionalHeader.SizeOfImage;
  if(c->Rip>=b && c->Rip<end) return;
  u64* sp=(u64*)(size_t)c->Rsp; u64* top=(u64*)((NT_TIB*)NtCurrentTeb())->StackBase;
  int n=0; for(; sp<top && n<max; sp++) if(*sp>b+0x1000 && *sp<end){ if(!n) logf_(0,"  called from the runtime at"); logf_(0," +%llx",(unsigned long long)(*sp-b)); n++; }
  if(n) logf_(0," (exe offsets)\n"); }

static DWORD g_guard_tls=TLS_OUT_OF_INDEXES;

void plat_guard_enter(void* rec){ if(g_guard_tls==TLS_OUT_OF_INDEXES) return; TlsSetValue(g_guard_tls,rec); }

void* plat_guard_get(void){ return g_guard_tls==TLS_OUT_OF_INDEXES? NULL : TlsGetValue(g_guard_tls); }

volatile int g_driver_recovered;   /* times we jumped out of a driver crash */

static LONG WINAPI crash_filter(EXCEPTION_POINTERS* e){
  plat_jmpbuf* b=(plat_jmpbuf*)plat_guard_get();
  if(b){ /* the video driver crashed in a guarded call (shader compile): drop that shader, keep playing */
    { extern void gpu_crash_note(void); gpu_crash_note(); }
    plat_guard_enter(NULL); g_driver_recovered++;
    logf_(0,"  (exception %08lx at %p inside the video driver, recovered: only that effect is missing)\n",(unsigned long)e->ExceptionRecord->ExceptionCode,(void*)e->ContextRecord->Rip);
    __builtin_longjmp(*b,1); }
  extern void crash_report(void* host_pc, void* fault_addr, int sig);
  log_runtime_callers(e->ContextRecord,8);
  { extern void gpu_crash_note(void); gpu_crash_note(); }
  crash_report((void*)e->ContextRecord->Rip,(void*)e->ExceptionRecord->ExceptionInformation[1],(int)e->ExceptionRecord->ExceptionCode);
  return EXCEPTION_EXECUTE_HANDLER; }

static LONG WINAPI veh_fatal(EXCEPTION_POINTERS* e){
  DWORD c=e->ExceptionRecord->ExceptionCode;
  if(c==EXCEPTION_STACK_OVERFLOW || c==0xC0000409 /* STACK_BUFFER_OVERRUN / fastfail */ || c==0xC0000374 /* heap corruption */){
    static volatile LONG once; if(!InterlockedExchange(&once,1)){ logf_(0,"\n*** Shutdown: exception %08lx at %p (stack/heap) ***\n",(unsigned long)c,(void*)e->ContextRecord->Rip);
      /* heap corruption is found by a later malloc/free: who made that call, and what a trace was reading */
      log_runtime_callers(e->ContextRecord,16);
      { extern char g_tr_crumb[]; if(g_tr_crumb[0]) logf_(0,"  the trace was reading: %s\n",g_tr_crumb); } } }
  return EXCEPTION_CONTINUE_SEARCH; }

#include <signal.h>

static void on_abort(int s){ logf_(0,"\n*** Shutdown: abort() (signal %d), probably the video driver or out of memory ***\n",s); }

static void on_exit_log(void){ logf_(0,"program shutdown\n"); }

static void inv_param(const wchar_t* e, const wchar_t* f, const wchar_t* fi, unsigned l, uintptr_t r){ (void)e;(void)f;(void)fi;(void)l;(void)r; logf_(0,"warning: invalid parameter in the C library\n"); }

void plat_install_crash_handler(void){ g_guard_tls=TlsAlloc(); SetUnhandledExceptionFilter(crash_filter);
  AddVectoredExceptionHandler(1,veh_lazy); AddVectoredExceptionHandler(0,veh_fatal); signal(SIGABRT,on_abort); atexit(on_exit_log); _set_invalid_parameter_handler(inv_param);
  /* keep the display/system awake while playing */
  SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED); }

/* ------------------------------------------------------------------ sampling profiler (profile=1) ~1 ms tick:
   suspend each thread, grab rip, map it to a game function / exe offset / module. profile.txt gets rewritten every
   10 s */
#include "rt.h"
static HANDLE g_pth[256]; static volatile LONG g_npth;

void plat_prof_add_thread(HANDLE h){ HANDLE d=NULL; if(!DuplicateHandle(GetCurrentProcess(),h,GetCurrentProcess(),&d,0,FALSE,DUPLICATE_SAME_ACCESS)) return;
  LONG i=InterlockedIncrement(&g_npth)-1; if(i<256) g_pth[i]=d; else CloseHandle(d); }

typedef struct { u64 host; u32 idx; } PEnt;

static PEnt* g_pe; static u32 g_npe; static u64 g_plo, g_phi; static u32* g_pcnt;
#define PMOD 32
static struct { u64 base; char name[64]; u32 n; } g_pmod[PMOD]; static int g_npmod;

#define PEXE 4096
static struct { u32 off; u32 n; } g_pexe[PEXE];

static u64 g_ptot, g_pguest, g_pexe_n;

static int pe_cmp(const void* a, const void* b){ u64 x=((const PEnt*)a)->host, y=((const PEnt*)b)->host; return x<y? -1 : x>y; }

static void prof_note(u64 rip){
  g_ptot++;
  if(rip>=g_plo && rip<g_phi+0x4000){ u32 lo=0, hi=g_npe; while(hi-lo>1){ u32 m=(lo+hi)/2; if(g_pe[m].host<=rip) lo=m; else hi=m; } g_pcnt[lo]++; g_pguest++; return; }
  HMODULE hm=NULL; if(!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,(LPCSTR)(uintptr_t)rip,&hm) || !hm){ hm=NULL; }
  u64 base=(u64)(uintptr_t)hm;
  if(hm==GetModuleHandleA(NULL)){ u32 off=(u32)((rip-base)&~0x3Full); u32 k=(off*2654435761u)>>20; for(int t=0;t<PEXE;t++){ u32 s=(k+t)&(PEXE-1); if(!g_pexe[s].n || g_pexe[s].off==off){ g_pexe[s].off=off; g_pexe[s].n++; break; } } g_pexe_n++; }
  int i; for(i=0;i<g_npmod;i++) if(g_pmod[i].base==base) break;
  if(i==g_npmod && g_npmod<PMOD){ g_pmod[i].base=base; g_pmod[i].n=0; if(!hm) strcpy(g_pmod[i].name,"(no module: generated/JIT code)"); else { char pth[MAX_PATH]; GetModuleFileNameA(hm,pth,MAX_PATH); const char* s=strrchr(pth,'\\'); snprintf(g_pmod[i].name,64,"%s",s? s+1 : pth); } g_npmod++; }
  if(i<g_npmod) g_pmod[i].n++; }

static const char* g_pfile="profile.txt"; static int g_pboot;

static void prof_write(void){
  FILE* f=fopen(g_pfile,"w"); if(!f) return;
  /* idle threads sit in ntdll/kernelbase/win32u, so percentages are of non-idle samples */
  u64 idle=0; for(int i=0;i<g_npmod;i++){ const char* n=g_pmod[i].name; if(!_stricmp(n,"ntdll.dll")||!_stricmp(n,"kernelbase.dll")||!_stricmp(n,"win32u.dll")||!_stricmp(n,"kernel32.dll")) idle+=g_pmod[i].n; }
  u64 act= g_ptot>idle? g_ptot-idle : 1;
  fprintf(f,"SwitchRecomp profile: %llu samples, %llu active (excluding waits). %% of active time\n\n",(unsigned long long)g_ptot,(unsigned long long)act);
  fprintf(f,"modules:\n"); for(int i=0;i<g_npmod;i++) { const char* n=g_pmod[i].name; int w=!_stricmp(n,"ntdll.dll")||!_stricmp(n,"kernelbase.dll")||!_stricmp(n,"win32u.dll")||!_stricmp(n,"kernel32.dll"); if(w) fprintf(f,"   (waits) %s: %llu samples\n",n,(unsigned long long)g_pmod[i].n); else fprintf(f,"  %6.2f%%  %s\n",100.0*g_pmod[i].n/act,n); }
  fprintf(f,"  %6.2f%%  game code (functions below)\n",100.0*g_pguest/act); fprintf(f,"\ngame functions (guest address):\n");
  u64 top[6]; int ntop=0;
  for(int r=0;r<60;r++){ u32 best=~0u, bn=0; for(u32 i=0;i<g_npe;i++) if(!(g_pcnt[i]&0x80000000u) && g_pcnt[i]>bn){ bn=g_pcnt[i]; best=i; }
    if(best==~0u || !bn || bn*2000ull<act) break; fprintf(f,"  %6.2f%%  %llx\n",100.0*bn/act,(unsigned long long)g_mod->entry_addr[g_pe[best].idx]);
    if(r<6) top[ntop++]=g_mod->entry_addr[g_pe[best].idx]; g_pcnt[best]|=0x80000000u; }
  for(u32 i=0;i<g_npe;i++) g_pcnt[i]&=0x7FFFFFFFu;
  /* raw A64 words of the top functions, for disassembling later */
  fprintf(f,"\ncode of the hottest game functions (first 96 instructions):\n");
  for(int t=0;t<ntop;t++){ fprintf(f,"  %llx:",(unsigned long long)top[t]); const u32* w=(const u32*)GP(top[t]);
    for(int k=0;k<96;k++){ if(k%16==0) fprintf(f,"\n   "); fprintf(f," %08x",w[k]); } fprintf(f,"\n"); }
  fprintf(f,"\nruntime (offset in the exe):\n");
  for(int r=0;r<40;r++){ int best=-1; u32 bn=0; for(int s=0;s<PEXE;s++) if(g_pexe[s].n>bn && !(g_pexe[s].n&0x80000000u)){ bn=g_pexe[s].n; best=s; }
    if(best<0 || bn*2000ull<act) break; fprintf(f,"  %6.2f%%  +%x\n",100.0*bn/act,g_pexe[best].off); g_pexe[best].n|=0x80000000u; }
  for(int s=0;s<PEXE;s++) g_pexe[s].n&=0x7FFFFFFFu;
  fclose(f); }

static unsigned __stdcall prof_thread(void* a){ (void)a;
  u64 last=GetTickCount64(); DWORD me=GetCurrentThreadId();
  u64 start=last;
  for(;;){ Sleep(g_pboot? 2 : 1);
    LONG n=g_npth; if(n>256) n=256;
    for(LONG i=0;i<n;i++){ HANDLE h=g_pth[i]; if(!h || GetThreadId(h)==me) continue;
      if(SuspendThread(h)==(DWORD)-1) continue; CONTEXT cx; memset(&cx,0,sizeof cx); cx.ContextFlags=CONTEXT_CONTROL;
      if(GetThreadContext(h,&cx)){ ResumeThread(h); prof_note(cx.Rip); } else ResumeThread(h); }
    if(GetTickCount64()-last>=(g_pboot? 5000u : 10000u)){ last=GetTickCount64(); prof_write(); }
    if(g_pboot && GetTickCount64()-start>=90000){ prof_write(); break; } }
  return 0; }

void plat_prof_start(int boot){
  if(!g_mod || !g_mod->nentries) return;
  g_pboot=boot; if(boot) g_pfile="startup.txt";
  g_npe=g_mod->nentries; g_pe=malloc(sizeof(PEnt)*g_npe); g_pcnt=calloc(g_npe,4); g_plo=~0ull; g_phi=0;
  for(u32 i=0;i<g_npe;i++){ g_pe[i].host=(u64)(uintptr_t)g_mod->entry_fn[i]; g_pe[i].idx=i; if(g_pe[i].host<g_plo) g_plo=g_pe[i].host; if(g_pe[i].host>g_phi) g_phi=g_pe[i].host; }
  qsort(g_pe,g_npe,sizeof(PEnt),pe_cmp);
  { HANDLE d=NULL; DuplicateHandle(GetCurrentProcess(),GetCurrentThread(),GetCurrentProcess(),&d,0,FALSE,DUPLICATE_SAME_ACCESS); plat_prof_add_thread(d); CloseHandle(d); }
  uintptr_t h=_beginthreadex(NULL,0,prof_thread,NULL,0,NULL); if(h){ SetThreadPriority((HANDLE)h,THREAD_PRIORITY_TIME_CRITICAL); CloseHandle((HANDLE)h); } }

/* stall dump: where a game thread that runs without SVCs really is. a handle to the calling thread, closed on exit */
void* plat_thread_self(void){ HANDLE d=NULL;
  if(!DuplicateHandle(GetCurrentProcess(),GetCurrentThread(),GetCurrentProcess(),&d,THREAD_SUSPEND_RESUME|THREAD_GET_CONTEXT|THREAD_QUERY_INFORMATION,FALSE,0)) return NULL;
  return d; }

void plat_thread_forget(void* h){ if(h) CloseHandle((HANDLE)h); }

/* its host pc. nothing between suspend and resume (no allocation, no log), it could be holding any lock */
int plat_thread_pc(void* h, u64* pc){ if(!h || SuspendThread((HANDLE)h)==(DWORD)-1) return 0;
  CONTEXT cx; memset(&cx,0,sizeof cx); cx.ContextFlags=CONTEXT_CONTROL; int ok=GetThreadContext((HANDLE)h,&cx)!=0; ResumeThread((HANDLE)h);
  if(ok) *pc=cx.Rip; return ok; }

/* module name + offset from the module's base (gpu_profile.txt): same thing on Windows */
int plat_addr_base(u64 a, char* name, int n, u64* off){ return plat_addr_module(a,name,n,off); }
/* module name + offset of a host address */
int plat_addr_module(u64 a, char* name, int n, u64* off){ HMODULE hm=NULL;
  if(!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,(LPCSTR)(uintptr_t)a,&hm) || !hm) return 0;
  char full[MAX_PATH]; DWORD k=GetModuleFileNameA(hm,full,sizeof full); if(!k) return 0;
  const char* b=full; for(DWORD i=0;i<k;i++) if(full[i]=='\\' || full[i]=='/') b=full+i+1;
  snprintf(name,n,"%s",hm==GetModuleHandleA(NULL)? "runtime" : b); *off=a-(u64)(uintptr_t)hm; return 1; }
/* text input for the on-screen keyboard (swkbd), drawn like the SwitchRecomp tool's dialogs (dark panel over the
   dimmed game, Hind font, cyan buttons). you type with the PC keyboard, any layout. Enter = OK, Esc = keep the
   default text. returns the length in UTF-16 units, -1 = keep the default */
#include "swkbd_font.h"
static struct { wchar_t txt[1024]; int n, max, all, res, hover, tick; float s; HFONT fb, fh; } KB;
#define KB_W 680
#define KB_H 268
#define KB_BAR 84
static COLORREF kb_pulse(void){ float t=(sinf(KB.tick*0.12f)+1)*0.5f;   /* the tool's selection frame: cyan that breathes */
  return RGB((int)(0+t*90),(int)(200+t*40),(int)(225+t*25)); }
static void kb_rrect(HDC d, int x, int y, int w, int h, int r, COLORREF c){
  HBRUSH b=CreateSolidBrush(c); HPEN p=CreatePen(PS_SOLID,1,c); HGDIOBJ ob=SelectObject(d,b), op=SelectObject(d,p);
  RoundRect(d,x,y,x+w,y+h,r*2,r*2); SelectObject(d,ob); SelectObject(d,op); DeleteObject(b); DeleteObject(p); }
static void kb_frame(HDC d, int x, int y, int w, int h, int r, int th, COLORREF c){
  HPEN p=CreatePen(PS_INSIDEFRAME,th,c); HGDIOBJ op=SelectObject(d,p), ob=SelectObject(d,GetStockObject(NULL_BRUSH));
  RoundRect(d,x,y,x+w,y+h,r*2,r*2); SelectObject(d,op); SelectObject(d,ob); DeleteObject(p); }
static void kb_text(HDC d, HFONT f, const wchar_t* s, int n, int cx, int cy, COLORREF c){
  SelectObject(d,f); SIZE z; GetTextExtentPoint32W(d,s,n,&z); SetTextColor(d,c); TextOutW(d,cx-z.cx/2,cy-z.cy/2,s,n); }
static void kb_paint(HWND h){
  PAINTSTRUCT ps; HDC wd=BeginPaint(h,&ps); RECT rc; GetClientRect(h,&rc); int W=rc.right, H=rc.bottom; float s=KB.s;
  HDC d=CreateCompatibleDC(wd); HBITMAP bm=CreateCompatibleBitmap(wd,W,H); HGDIOBJ obm=SelectObject(d,bm);
  SetBkMode(d,TRANSPARENT);
  kb_rrect(d,0,0,W,H,(int)(6*s),RGB(70,70,70));                                   /* panel */
  kb_text(d,KB.fb,L"Enter text",10,W/2,(int)(54*s),RGB(255,255,255));
  /* text field */
  int fx=(int)(40*s), fy=(int)(84*s), fw=W-2*fx, fh=(int)(56*s), pad=(int)(16*s);
  kb_rrect(d,fx,fy,fw,fh,(int)(4*s),RGB(52,52,52));
  kb_frame(d,fx,fy,fw,fh,(int)(4*s),(int)(2*s)<1?1:(int)(2*s),RGB(0,200,225));
  SelectObject(d,KB.fb); int st=0; SIZE z; GetTextExtentPoint32W(d,KB.txt,KB.n,&z);
  while(st<KB.n && z.cx>fw-2*pad-(int)(8*s)){ st++; GetTextExtentPoint32W(d,KB.txt+st,KB.n-st,&z); }   /* keep the end visible */
  int ty=fy+(fh-z.cy)/2+(int)(2*s);
  if(KB.all && KB.n){ RECT sr={fx+pad-2,fy+(int)(10*s),fx+pad+z.cx+2,fy+fh-(int)(10*s)}; HBRUSH b=CreateSolidBrush(RGB(0,120,140)); FillRect(d,&sr,b); DeleteObject(b); }
  SetTextColor(d,RGB(255,255,255)); TextOutW(d,fx+pad,ty,KB.txt+st,KB.n-st);
  if(!KB.all && (KB.tick/16)%2==0){ RECT cr={fx+pad+z.cx+1,fy+(int)(12*s),fx+pad+z.cx+1+(int)(2*s<2?2:2*s),fy+fh-(int)(12*s)};
    HBRUSH b=CreateSolidBrush(RGB(0,200,225)); FillRect(d,&cr,b); DeleteObject(b); }
  { wchar_t c[32]; int k=swprintf(c,32,L"%d / %d",KB.n,KB.max); kb_text(d,KB.fh,c,k,W/2,fy+fh+(int)(20*s),RGB(160,160,160)); }
  /* button bar, like the tool's dialogs: separator, two halves, cyan labels, pulsing frame on the focused one */
  int by=H-(int)(KB_BAR*s), bw=W/2;
  { RECT l={0,by,W,by+1}; HBRUSH b=CreateSolidBrush(RGB(80,80,80)); FillRect(d,&l,b); RECT v={bw,by,bw+1,H}; FillRect(d,&v,b); DeleteObject(b); }
  const wchar_t* lab[2]={L"Cancel  (Esc)",L"OK  (Enter)"};
  for(int i=0;i<2;i++){ int bx=i*bw; int sel= KB.hover>=0? KB.hover==i : i==1;
    if(sel) kb_frame(d,bx+(int)(6*s),by+(int)(6*s),bw-(int)(12*s),(int)((KB_BAR-12)*s),(int)(4*s),(int)(4*s),kb_pulse());
    kb_text(d,KB.fh,lab[i],(int)wcslen(lab[i]),bx+bw/2,by+(int)(KB_BAR*s/2),RGB(0,200,225)); }
  BitBlt(wd,0,0,W,H,d,0,0,SRCCOPY); SelectObject(d,obm); DeleteObject(bm); DeleteDC(d); EndPaint(h,&ps); }
static LRESULT CALLBACK kb_proc(HWND h, UINT m, WPARAM w, LPARAM l){
  switch(m){
    case WM_PAINT: kb_paint(h); return 0;
    case WM_ERASEBKGND: return 1;
    case WM_TIMER: KB.tick++; InvalidateRect(h,NULL,0); return 0;
    case WM_KEYDOWN:
      if(w==VK_RETURN){ KB.res=1; return 0; } if(w==VK_ESCAPE){ KB.res=-1; return 0; }
      if(w==VK_BACK){ if(KB.all) KB.n=0; else if(KB.n) KB.n--; KB.all=0; InvalidateRect(h,NULL,0); return 0; }
      break;
    case WM_CHAR:
      if(w==0x16 && OpenClipboard(h)){ HANDLE c=GetClipboardData(CF_UNICODETEXT); const wchar_t* p= c? (const wchar_t*)GlobalLock(c) : NULL;   /* Ctrl+V */
        if(p){ if(KB.all) KB.n=0; KB.all=0; for(;*p && KB.n<KB.max;p++) if(*p>=0x20) KB.txt[KB.n++]=*p; GlobalUnlock(c); }
        CloseClipboard(); InvalidateRect(h,NULL,0); return 0; }
      if(w>=0x20 && w!=0x7F){ if(KB.all) KB.n=0; KB.all=0; if(KB.n<KB.max) KB.txt[KB.n++]=(wchar_t)w; InvalidateRect(h,NULL,0); }
      return 0;
    case WM_MOUSEMOVE: { RECT rc; GetClientRect(h,&rc); int y=(short)HIWORD(l), x=(short)LOWORD(l);
      KB.hover= y>=rc.bottom-(int)(KB_BAR*KB.s)? (x<rc.right/2? 0 : 1) : -1; return 0; }
    case WM_LBUTTONUP: if(KB.hover>=0) KB.res= KB.hover? 1 : -1; return 0;
    case WM_CLOSE: KB.res=-1; return 0;
  }
  return DefWindowProcW(h,m,w,l); }
int plat_text_input(const u16* def, u16* out, int max){
  static int font_done; if(!font_done){ DWORD nf=0; AddFontMemResourceEx((void*)g_hind_ttf,sizeof g_hind_ttf,NULL,&nf); font_done=1; }
  HINSTANCE hi=GetModuleHandleW(NULL);
  WNDCLASSW wc={0}; wc.lpfnWndProc=kb_proc; wc.hInstance=hi; wc.lpszClassName=L"SwrKeyboard"; wc.hCursor=LoadCursor(NULL,IDC_ARROW); RegisterClassW(&wc);
  WNDCLASSW wd={0}; wd.lpfnWndProc=DefWindowProcW; wd.hInstance=hi; wd.lpszClassName=L"SwrKeyboardDim"; wd.hbrBackground=(HBRUSH)GetStockObject(BLACK_BRUSH); RegisterClassW(&wd);
  /* over the game window (the foreground one), its height sets the scale like the tool's 1280x720 layout */
  RECT gr; HWND game=GetForegroundWindow(); if(!game || !GetWindowRect(game,&gr)) SetRect(&gr,0,0,GetSystemMetrics(SM_CXSCREEN),GetSystemMetrics(SM_CYSCREEN));
  int gw=gr.right-gr.left, gh=gr.bottom-gr.top; float s=gh/720.0f; if(s<0.75f) s=0.75f; if(s>3) s=3;
  memset(&KB,0,sizeof KB); KB.max= max>0 && max<1000? max : 32; KB.s=s; KB.hover=-1; KB.res=0;
  if(def) while(def[KB.n] && KB.n<KB.max){ KB.txt[KB.n]=def[KB.n]; KB.n++; } KB.all=KB.n>0;
  KB.fb=CreateFontW(-(int)(24*s),0,0,0,FW_NORMAL,0,0,0,DEFAULT_CHARSET,0,0,ANTIALIASED_QUALITY,0,L"Hind");
  KB.fh=CreateFontW(-(int)(22*s),0,0,0,FW_NORMAL,0,0,0,DEFAULT_CHARSET,0,0,ANTIALIASED_QUALITY,0,L"Hind");
  HWND dim=CreateWindowExW(WS_EX_TOPMOST|WS_EX_LAYERED|WS_EX_TOOLWINDOW|WS_EX_NOACTIVATE,L"SwrKeyboardDim",L"",WS_POPUP|WS_VISIBLE,gr.left,gr.top,gw,gh,NULL,NULL,hi,NULL);
  if(dim) SetLayeredWindowAttributes(dim,0,140,LWA_ALPHA);                        /* the tool dims to 55% */
  int w=(int)(KB_W*s), h=(int)(KB_H*s);
  HWND win=CreateWindowExW(WS_EX_TOPMOST|WS_EX_TOOLWINDOW,L"SwrKeyboard",L"Keyboard",WS_POPUP,gr.left+(gw-w)/2,gr.top+(gh-h)/2,w,h,NULL,NULL,hi,NULL);
  if(!win){ if(dim) DestroyWindow(dim); DeleteObject(KB.fb); DeleteObject(KB.fh); return -1; }
  SetWindowRgn(win,CreateRoundRectRgn(0,0,w+1,h+1,(int)(12*s),(int)(12*s)),1);
  ShowWindow(win,SW_SHOW); SetForegroundWindow(win); SetFocus(win); SetTimer(win,1,30,NULL);
  MSG m; while(!KB.res && GetMessageW(&m,NULL,0,0)>0){ TranslateMessage(&m); DispatchMessageW(&m); }
  int n=-1; if(KB.res==1){ n=KB.n; memcpy(out,KB.txt,n*2); }
  KillTimer(win,1); DestroyWindow(win); if(dim) DestroyWindow(dim); DeleteObject(KB.fb); DeleteObject(KB.fh);
  /* wait until Enter/Esc are released, if not the game reads it as a button press when it gets the focus back */
  for(int i=0;i<100 && ((GetAsyncKeyState(VK_RETURN)|GetAsyncKeyState(VK_ESCAPE))&0x8000);i++) Sleep(10);
  if(game) SetForegroundWindow(game);
  return n; }
#else
/* ------------------------------------------------------------------ POSIX */
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#include <dlfcn.h>
#include <signal.h>
#include <sched.h>
#include <errno.h>

void pm_init(PMutex* m){ pthread_mutex_init(&m->l,NULL); }

/* (starfox) SWR_LOCK_STATS=1: contended pm_lock waits per (lock, caller), top 20 every 5 s; swr_lock_note() also takes
   other locks' waits (the Eden glue's mutex). Callers as offsets in the runtime binary (addr2line -e StarFox) */
#define LS_N 1024
static struct { const void* lk; void* ra; unsigned long long ns, n; const char* tag; } g_ls[LS_N]; static pthread_mutex_t g_ls_m=PTHREAD_MUTEX_INITIALIZER; static unsigned long long g_ls_t0;
static int ls_on(void){ static int v=-1; if(v<0) v= getenv("SWR_LOCK_STATS")!=NULL; return v; }
static unsigned long long ls_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (unsigned long long)ts.tv_sec*1000000000ull+(unsigned long long)ts.tv_nsec; }
void swr_lock_note(const void* lk, void* ra, unsigned long long ns, const char* tag){
  pthread_mutex_lock(&g_ls_m);
  unsigned i=(unsigned)(((uintptr_t)lk*31u+(uintptr_t)ra)*0x9E3779B1u>>22)&(LS_N-1);
  for(unsigned p=0;p<LS_N;p++,i=(i+1)&(LS_N-1)){ if(!g_ls[i].n){ g_ls[i].lk=lk; g_ls[i].ra=ra; g_ls[i].tag=tag; } if(g_ls[i].lk==lk && g_ls[i].ra==ra){ g_ls[i].ns+=ns; g_ls[i].n++; break; } }
  unsigned long long now=ls_ns(); if(!g_ls_t0) g_ls_t0=now;
  if(now-g_ls_t0>5000000000ull){ g_ls_t0=now; int idx[20], ni=0;
    for(int k=0;k<20;k++){ int b=-1; for(int j=0;j<LS_N;j++){ if(!g_ls[j].n) continue; int u=0; for(int q=0;q<ni;q++) if(idx[q]==j) u=1; if(u) continue; if(b<0 || g_ls[j].ns>g_ls[b].ns) b=j; } if(b<0) break; idx[ni++]=b; }
    fprintf(stderr,"lock stats (5 s, contended waits):\n");
    for(int q=0;q<ni;q++){ int j=idx[q]; Dl_info d; unsigned long long off=0; const char* sn="?"; if(dladdr(g_ls[j].ra,&d)){ off=(unsigned long long)((char*)g_ls[j].ra-(char*)d.dli_fbase); if(d.dli_sname) sn=d.dli_sname; }
      fprintf(stderr,"  %s lock %p from +%llx (%s): %.0f ms, %llu waits\n",g_ls[j].tag? g_ls[j].tag : "pm",g_ls[j].lk,off,sn,g_ls[j].ns/1e6,g_ls[j].n); }
    memset(g_ls,0,sizeof g_ls); }
  pthread_mutex_unlock(&g_ls_m); }
void pm_lock(PMutex* m){
  if(!ls_on()){ pthread_mutex_lock(&m->l); return; }
  if(!pthread_mutex_trylock(&m->l)) return;
  unsigned long long t0=ls_ns(); pthread_mutex_lock(&m->l); swr_lock_note(m,__builtin_return_address(0),ls_ns()-t0,NULL); }

void pm_unlock(PMutex* m){ pthread_mutex_unlock(&m->l); }

void pc_init(PCond* c){ pthread_condattr_t a; pthread_condattr_init(&a); pthread_condattr_setclock(&a,CLOCK_MONOTONIC); pthread_cond_init(&c->c,&a); }

void pc_signal(PCond* c){ pthread_cond_signal(&c->c); }

void pc_broadcast(PCond* c){ pthread_cond_broadcast(&c->c); }

int pc_wait(PCond* c, PMutex* m, i64 ns){
  if(ns<0){ pthread_cond_wait(&c->c,&m->l); return 0; }
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); u64 t=(u64)ts.tv_sec*1000000000ull+ts.tv_nsec+(u64)ns;
  ts.tv_sec=t/1000000000ull; ts.tv_nsec=t%1000000000ull;
  return pthread_cond_timedwait(&c->c,&m->l,&ts)==ETIMEDOUT; }

typedef struct { PThreadFn fn; void* arg; } TArg;

static void* tstart(void* p){ TArg a=*(TArg*)p; free(p); a.fn(a.arg); return NULL; }

int plat_thread(PThreadFn fn, void* arg, size_t stack){
  TArg* a=malloc(sizeof *a); a->fn=fn; a->arg=arg; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at,stack);
  pthread_attr_setdetachstate(&at,PTHREAD_CREATE_DETACHED); pthread_t t; int r=pthread_create(&t,&at,tstart,a); pthread_attr_destroy(&at); return r? -1 : 0; }

void plat_thread_exit(void){ pthread_exit(NULL); }

void plat_sleep_ns(i64 ns){ if(ns<=0){ sched_yield(); return; } struct timespec ts={ns/1000000000,ns%1000000000}; while(nanosleep(&ts,&ts)==-1 && errno==EINTR); }

void plat_yield(void){ sched_yield(); }

void plat_thread_low_priority(void){ }

void plat_thread_high_priority(void){ }

u64 plat_thread_cpu_ns(void){ struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts); return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec; }

u64 plat_process_cpu_ns(void){ struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts); return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec; }

u64 plat_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec; }

i64 plat_unix_time(void){ return (i64)time(NULL); }

i64 plat_tz_offset(void){ time_t t=time(NULL); struct tm lt; localtime_r(&t,&lt); return (i64)lt.tm_gmtoff; }

int g_ww_ok;

int plat_ww_collect(u8* base, u64 size, void (*cb)(u64)){ (void)base; (void)size; (void)cb; return -1; }

u8* plat_vm_reserve(u64 size){ void* p=mmap(NULL,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0); return p==MAP_FAILED? NULL : (u8*)p; }

void plat_vm_readonly(u8* p, u64 size){ mprotect(p,size,PROT_READ); }
int plat_vm_commit(u8* p, u64 size){ return mprotect(p,size,PROT_READ|PROT_WRITE); }
/* renderer=vulkan (the NVN layer): the game's addresses become the host's. Linux keeps the exe and libraries far above
   128 GB, so the range is normally free; MAP_FIXED_NOREPLACE never takes over a mapping that is there */
int plat_identity_early(void){
  extern int g_identity_mem; const char* gb=getenv("SWR_GPU"); const char* id=getenv("SWR_IDMEM");
  if(id? !atoi(id) : !(gb && !strcmp(gb,"nvn"))) return 0;
  void* a=mmap((void*)AS_BASE,AS_SIZE-AS_BASE,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE|MAP_FIXED_NOREPLACE,-1,0);
  if(a!=(void*)AS_BASE){ if(a!=MAP_FAILED) munmap(a,AS_SIZE-AS_BASE); fatal("Could not reserve the game's addresses (%llx-%llx) for renderer=vulkan.",(unsigned long long)AS_BASE,(unsigned long long)AS_SIZE); }
  /* page 0 zeroed, as in the normal mode: games read NULL+offset and expect 0. Linux only allows it when
     vm.mmap_min_addr is 0 (sudo sysctl vm.mmap_min_addr=0); otherwise those reads crash */
  { void* z=mmap((void*)0,0x10000,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED_NOREPLACE,-1,0);
    if(z!=(void*)0){ if(z!=MAP_FAILED) munmap(z,0x10000); WARN("memory: page 0 can't be mapped (vm.mmap_min_addr is not 0): a game that reads through a NULL pointer will crash; run  sudo sysctl vm.mmap_min_addr=0  to allow it\n"); }
    else LOG("memory: page 0 mapped (NULL reads give 0)\n"); }
  g_identity_mem=1; return 1; }

void plat_vm_decommit(u8* p, u64 size){ madvise(p,size,MADV_DONTNEED); mprotect(p,size,PROT_NONE); }

void* plat_dl_open(const char* path){ return dlopen(path,RTLD_NOW|RTLD_LOCAL); }

void* plat_dl_sym(void* h, const char* n){ return dlsym(h,n); }

int plat_mkdir(const char* p){ return mkdir(p,0755); }

int plat_is_dir(const char* p){ struct stat s; return !stat(p,&s) && S_ISDIR(s.st_mode); }

typedef struct { DIR* d; char path[1024]; } PD_;

int plat_dir_open(PDir* d, const char* path){ PD_* p=malloc(sizeof *p); p->d=opendir(path); if(!p->d){ free(p); return -1; } strncpy(p->path,path,1023); p->path[1023]=0; d->h=p; return 0; }

int plat_dir_next(PDir* d){ PD_* p=d->h; struct dirent* e;
  while((e=readdir(p->d))){ if(!strcmp(e->d_name,".")||!strcmp(e->d_name,"..")) continue; strncpy(d->name,e->d_name,511); d->name[511]=0;
    char f[1600]; snprintf(f,sizeof f,"%s/%s",p->path,e->d_name); struct stat s; if(stat(f,&s)) continue; d->is_dir=S_ISDIR(s.st_mode); d->size=(u64)s.st_size; return 1; }
  return 0; }

void plat_dir_close(PDir* d){ PD_* p=d->h; closedir(p->d); free(p); }

u64 plat_file_size(const char* p){ struct stat s; if(stat(p,&s)) return 0; return (u64)s.st_size; }

int plat_pread(FILE* f, void* buf, u64 size, u64 off){ return (int)pread(fileno(f),buf,size,(off_t)off); }

int plat_ncpu(void){ long n=sysconf(_SC_NPROCESSORS_ONLN); return n>0? (int)n : 1; }

void plat_battery(int* pct, int* chg){ *pct=100; *chg=1;
  FILE* f=fopen("/sys/class/power_supply/BAT0/capacity","r"); if(!f) return;
  if(fscanf(f,"%d",pct)!=1 || *pct<0 || *pct>100) *pct=100; fclose(f);
  f=fopen("/sys/class/power_supply/BAT0/status","r"); if(!f) return;
  char s[32]={0}; if(fgets(s,sizeof s,f)) *chg= strncmp(s,"Discharging",11)!=0; fclose(f); }

__thread void* plat_guard_rec;

void plat_guard_enter(void* rec){ plat_guard_rec=rec; }

void* plat_guard_get(void){ return plat_guard_rec; }

volatile int g_driver_recovered;   /* times we jumped out of a driver crash */

/* (starfox, debug) SWR_WATCH_WRITE=<hex guest addr>:<hex size>:<present>: at that present (Switch 2 vi2 present count) the
   range turns read-only; the first write to each 4K page is logged with the writing function and a short host backtrace
   (recompiled guest functions are F_<guest address>), then the page is made writable again and the write retried. Finds
   which game code builds a buffer (the oversized effect ribbons in the fleet scenes) */
static u8* volatile g_ww_lo; static u8* volatile g_ww_hi; static volatile int g_ww_on, g_ww_hits;
/* every write is caught (not only the first per page): the page is unprotected, the store single-stepped (x86 TF) and the
   page protected again in the SIGTRAP handler, which logs the writer and the value stored. Disarmed SWR_WATCH_PRESENTS (120) presents later */
#define WW_NPC 96
static struct { void* pc; unsigned cnt; } g_ww_pcs[WW_NPC]; static volatile int g_ww_npc;
static volatile unsigned long long g_ww_present, g_ww_armed_at;
static __thread u8* t_ww_page; static __thread u8* t_ww_addr; static __thread void* t_ww_pc;
static void ww_disarm(void){
  if(!g_ww_on) return; mprotect(g_ww_lo,(size_t)(g_ww_hi-g_ww_lo),PROT_READ|PROT_WRITE); g_ww_on=0;   /* unprotect FIRST: a writer
     faulting between the two would otherwise be refused by ww_catch and crash the game (run infA) */
  fprintf(stderr,"watch: disarmed, %d writer pcs:\n",g_ww_npc);
  for(int i=0;i<g_ww_npc;i++){ Dl_info di; unsigned long long off=0; if(dladdr(g_ww_pcs[i].pc,&di)) off=(unsigned long long)((u8*)g_ww_pcs[i].pc-(u8*)di.dli_fbase);
    fprintf(stderr,"watch:   pc +%llx  %u writes\n",off,g_ww_pcs[i].cnt); } }
void swr_watch_tick(u64 n){
  g_ww_present=n;
  { static long long win=-1; if(win<0){ const char* e=getenv("SWR_WATCH_PRESENTS"); win= e? atoll(e) : 120; }
    if(g_ww_on && g_ww_armed_at && n>=g_ww_armed_at+(unsigned long long)win) ww_disarm(); }
  static int parsed=0; static unsigned long long a=0, sz=0, at=~0ull;
  if(!parsed){ parsed=1; const char* e=getenv("SWR_WATCH_WRITE"); if(!e || sscanf(e,"%llx:%llx:%llu",&a,&sz,&at)!=3) at=~0ull; }
  if(n!=at || g_ww_on) return;
  extern u8* g_mem; u8* lo=g_mem+(a&~0xFFFull); u8* hi=g_mem+((a+sz+0xFFF)&~0xFFFull);
  g_ww_lo=lo; g_ww_hi=hi; g_ww_armed_at=n; g_ww_on=1;
  if(mprotect(lo,(size_t)(hi-lo),PROT_READ)) fprintf(stderr,"watch: mprotect failed\n");
  else fprintf(stderr,"watch: armed %llx..%llx at present %llu\n",a&~0xFFFull,(a+sz+0xFFF)&~0xFFFull,n); }
/* SWR_WATCH_HOT=1: armed from Eden's hot-draw detector (SWR_EVK_PICK_HOT) around that draw's vertex buffer */
void swr_watch_arm(unsigned long long a, unsigned long long sz){
  if(g_ww_on) return;
  extern u8* g_mem; u8* lo=g_mem+(a&~0xFFFull); u8* hi=g_mem+((a+sz+0xFFF)&~0xFFFull);
  g_ww_lo=lo; g_ww_hi=hi; g_ww_armed_at=g_ww_present; g_ww_on=1;
  if(mprotect(lo,(size_t)(hi-lo),PROT_READ)) fprintf(stderr,"watch: mprotect failed\n");
  else fprintf(stderr,"watch: armed %llx..%llx from a hot draw\n",(unsigned long long)(a&~0xFFFull),(unsigned long long)((a+sz+0xFFF)&~0xFFFull)); }
/* (starfox, debug) SWR_DBG_SOA=<present>:<presents>: called from a hook hand-inserted in the generated F_13F09700 (the effect
   vertex builder, StarFox_build/code_1625.c): logs its arguments, the 10 component-stream pointers of its x0 table and the
   first values of each stream, to see where the oversized effect data comes from */
#include "cpu.h"
void swr_watch_arm(unsigned long long a, unsigned long long sz);
/* (starfox, debug) hand-inserted before the effect graph's add-node fill call (F_13A2D320 -> F_13E78720, StarFox_build/
   code_1585.c): when an operand (s0 from [x22], s1 from [x21]) is NaN, log where it was read from and the node records;
   SWR_DBG_NAN_ARM=1 arms the NaN-only write watch on that operand's page so its next writer shows up */
/* (starfox, debug) SWR_FPE_TRAP=1: unmask the SSE "invalid operation" exception on the effect-graph thread (from the add-node
   hook below), so the instruction that CREATES a NaN (0/0, inf-inf, 0*inf, sqrt(-x)) raises SIGFPE: logged with its offset in
   the game library and a backtrace (once per pc), then single-stepped masked and unmasked again. Copying a NaN doesn't trap,
   but ordered compares (comiss) with a NaN operand do: read the earliest entries */
static __thread int t_fpe_on, t_fpe_step;
/* SWR_FPE_TRAP=1: invalid only; =2: also divide-by-zero and overflow (si_code 3 / 4 in the log) */
static u32 g_fpe_mask(void){ static int m=-1; if(m<0){ const char* e=getenv("SWR_FPE_TRAP"); m= e && atoi(e)>=2 ? (0x80|0x200|0x400) : 0x80; } return (u32)m; }
/* SWR_FPE_ALL=1 (with SWR_FPE_TRAP=1|2): unmask on EVERY guest thread (called from swr_fpcr_apply at thread start and on FPCR
   writes), to find where an inf/NaN is born when it comes from another thread than the effect graph's. Only game-library pcs
   are logged, from SWR_FPE_FROM=<present> on (default 0); traps in host libraries are stepped over silently */
void swr_fpe_thread(void){
#if defined(__x86_64__)
  static int all=-1; if(all<0) all= getenv("SWR_FPE_ALL")!=NULL;
  if(!all || t_fpe_on) return; t_fpe_on=1;
  u32 mx; __asm__ __volatile__("stmxcsr %0":"=m"(mx)); mx&=~0x3fu; mx&=~g_fpe_mask(); __asm__ __volatile__("ldmxcsr %0"::"m"(mx));
#endif
}
void swr_dbg_nan(CPU* c, u64 site){
  static int n;
#if defined(__x86_64__)
  { static int fpe=-1; if(fpe<0) fpe= getenv("SWR_FPE_TRAP")!=NULL;
    if(fpe && !t_fpe_on){ t_fpe_on=1; u32 mx; __asm__ __volatile__("stmxcsr %0":"=m"(mx)); mx&=~0x3fu; mx&=~g_fpe_mask(); __asm__ __volatile__("ldmxcsr %0"::"m"(mx));
      fprintf(stderr,"fpe: invalid-op trap on for this thread\n"); } }
#endif
  float a=c->v[0].f[0], b=c->v[1].f[0];
  if(!(a!=a) && !(b!=b)) return;
  if(n>=40) return; n++;
  extern u8* g_mem;
  u64 r24[2]={0}, r25[2]={0}, r26[2]={0};
  if(c->x[24]>=0x10000 && c->x[24]<(1ull<<40)) memcpy(r24,g_mem+c->x[24],16);
  if(c->x[25]>=0x10000 && c->x[25]<(1ull<<40)) memcpy(r25,g_mem+c->x[25],16);
  if(c->x[26]>=0x10000 && c->x[26]<(1ull<<40)) memcpy(r26,g_mem+c->x[26],16);
  fprintf(stderr,"nan site %llx p%llu: a=%g (x22=%llx) b=%g (x21=%llx) out x20=%llx count=%u graph x19=%llx | rec24 %llx %llx rec25 %llx %llx rec26 %llx %llx\n",
    (unsigned long long)site,(unsigned long long)g_ww_present,a,(unsigned long long)c->x[22],b,(unsigned long long)c->x[21],(unsigned long long)c->x[20],
    (unsigned)c->x[1],(unsigned long long)c->x[19],(unsigned long long)r24[0],(unsigned long long)r24[1],(unsigned long long)r25[0],(unsigned long long)r25[1],
    (unsigned long long)r26[0],(unsigned long long)r26[1]);
  static int armed;
  if(!armed && getenv("SWR_DBG_NAN_ARM")){ armed=1; u64 src= (a!=a)? c->x[22] : c->x[21]; swr_watch_arm(src&~0xFFFull,0x1000ull); }
}

/* (starfox, debug) SWR_DBG_MUL=<present>: hand-inserted at the entry of F_13E7C620 (effect-graph stream multiply out[i]=a[i]*b[i],
   x0=a x1=b x2=out w3=n; StarFox_build/code_1621.c, orig kept as .orig): from that present on, the first calls whose a or b holds
   an inf/NaN are logged (stream addresses, caller, the values around it). SWR_DBG_MUL_ARM=1 arms the write watch on the page of
   the first -inf found (pair with SWR_WATCH_VAL=ff800000) so its writer shows up on the next frame */
void swr_dbg_mul(CPU* c){
  static long long from=-1; static int n;
  if(from<0){ const char* e=getenv("SWR_DBG_MUL"); from= e? atoll(e) : (1ll<<60); }
  if((long long)g_ww_present<from || n>=40) return;
  extern u8* g_mem; u32 cnt=(u32)c->x[3]; if(cnt>65536) cnt=65536;
  if(c->x[0]<0x10000 || c->x[0]+4ull*cnt>=(1ull<<40) || c->x[1]<0x10000 || c->x[1]+4ull*cnt>=(1ull<<40)) return;
  const u32* A=(const u32*)(g_mem+c->x[0]); const u32* B=(const u32*)(g_mem+c->x[1]);
  for(u32 i=0;i<cnt;i++){
    int ia=(A[i]&0x7f800000u)==0x7f800000u, ib=(B[i]&0x7f800000u)==0x7f800000u; if(!ia && !ib) continue;
    n++; float fa,fb; memcpy(&fa,&A[i],4); memcpy(&fb,&B[i],4);
    fprintf(stderr,"mul p%llu: a=%llx b=%llx out=%llx n=%u lr=%llx  i=%u a=%08x(%g) b=%08x(%g) | x19=%llx x20=%llx x21=%llx x22=%llx x23=%llx x24=%llx\n",
      (unsigned long long)g_ww_present,(unsigned long long)c->x[0],(unsigned long long)c->x[1],(unsigned long long)c->x[2],(u32)c->x[3],
      (unsigned long long)c->x[30],i,A[i],fa,B[i],fb,(unsigned long long)c->x[19],(unsigned long long)c->x[20],(unsigned long long)c->x[21],
      (unsigned long long)c->x[22],(unsigned long long)c->x[23],(unsigned long long)c->x[24]);
    fprintf(stderr,"mul   a[0..]:"); for(u32 k=0;k<cnt && k<12;k++){ float f; memcpy(&f,&A[k],4); fprintf(stderr," %g",f); }
    fprintf(stderr,"\nmul   b[0..]:"); for(u32 k=0;k<cnt && k<12;k++){ float f; memcpy(&f,&B[k],4); fprintf(stderr," %g",f); } fprintf(stderr,"\n");
    static int armed; if(!armed && getenv("SWR_DBG_MUL_ARM")){ armed=1; u64 at= ia? c->x[0]+4ull*i : c->x[1]+4ull*i;
      fprintf(stderr,"mul: arming the watch on %llx\n",(unsigned long long)at); swr_watch_arm(at&~0xFFFull,0x1000ull); }
    return; }
}

/* (starfox, debug) SWR_DBG_VM=<present>: hand-inserted at the entry of F_13A15C40 (the effect "vscript" interpreter: one
   instruction per call; ctx=x0, ip=[ctx+64] -> u32 opcode then u32 operand words; a register word w maps to the 24-byte record
   [ctx+72] + (w + (w>=[ctx+260]? [260]-[256]:0) + (w>=[ctx+268]? [268]-[264]:0) - [ctx+248])*24 = {u64 data, u32, u32 width};
   element count [ctx+520]; layout read from the add handler F_13A2D320: ip[0] = shape (its width = components), ip[1] = dst,
   ip[2], ip[3] = sources). Before each instruction the PREVIOUS one is checked, in-count lanes only (padding lanes ignored):
   "vm CREATE" = its dst went finite -> inf/NaN while both sources were finite. StarFox_build/code_1584.c, orig kept as .orig */
static int vm_okp(u64 p, u64 ctx){ return p>=0x10000 && p<(1ull<<40) && p+0x20000000ull>ctx && p<ctx+0x20000000ull; }
static u64 vm_rec(u64 ctx, u32 w){
  u32 b248=gr32(ctx+248), b256=gr32(ctx+256), b260=gr32(ctx+260), b264=gr32(ctx+264), b268=gr32(ctx+268);
  u32 idx= w + (b260>w? 0u : b260-b256) + (b268>w? 0u : b268-b264) - b248;
  if(idx>0x100000u) return 0; return gr64(ctx+72)+(u64)idx*24; }
/* 1 = an in-count lane of that register holds inf/NaN, 0 = all finite, -1 = not a register we can read */
static int vm_bad(u64 ctx, u32 w, u32 comps, u32 n, float* first){
  u64 r=vm_rec(ctx,w); if(!vm_okp(r,ctx)) return -1;
  u64 d=gr64(r); u32 wd=gr32(r+12); if(!vm_okp(d,ctx) || wd==0 || wd>0x10000u) return -1;
  extern u8* g_mem; u32 ne= wd>1? (n<wd? n:wd) : 1;
  { u32 v; memcpy(&v,g_mem+d,4); memcpy(first,&v,4); }
  for(u32 k=0;k<comps;k++) for(u32 i=0;i<ne;i++){ u32 v; memcpy(&v,g_mem+d+4ull*((u64)k*wd+i),4); if((v&0x7f800000u)==0x7f800000u) return 1; }
  return 0; }
static __thread u64 t_vm_ctx, t_vm_ip; static __thread int t_vm_pre;
/* SWR_DBG_VM_TRACE=1: after the first CALL-CREATE, the NEXT evaluation of that context is logged instruction by instruction
   ("vt" lines: ip, opcode, every operand word and, for words that are registers, their first values after it ran) up to the
   failing call, to follow the bad input backwards */
static volatile u64 g_vt_ctx, g_vt_site, g_vt_last; static volatile int g_vt_state, g_vt_n;
/* SWR_DBG_VM_RING=1: every thread keeps its last 512 executed instructions (operand words + first 3 values of each register
   operand, taken after the instruction ran); the first 3 CALL-CREATEs dump the ring of that context ("vr" lines, oldest first,
   ip relative to the failing call) = the dataflow that led to the bad input, in the same evaluation */
#define VR_N 512
typedef struct { u64 ctx, ip; u32 op; u8 nw, reg[9]; u32 w[9]; float v[9][3]; } VRec;
static __thread VRec* t_vr; static __thread u32 t_vrp;
static void vr_fill(u64 ctx, u64 ip){
  if(!t_vr){ t_vr=(VRec*)calloc(VR_N,sizeof(VRec)); if(!t_vr) return; }
  VRec* r=&t_vr[t_vrp++ % VR_N]; r->ctx=ctx; r->ip=ip; r->op=gr32(ip); int nw=(int)(r->op>>16)-1; if(nw<0) nw=0; if(nw>9) nw=9; r->nw=(u8)nw;
  for(int k=0;k<nw;k++){ u32 w=gr32(ip+4+4ull*k); r->w[k]=w; r->reg[k]=0; u64 rc=vm_rec(ctx,w);
    if(w<0x10000 && vm_okp(rc,ctx)){ u64 dd=gr64(rc); u32 wd=gr32(rc+12); if(vm_okp(dd,ctx) && wd && wd<=0x10000){ r->reg[k]=1;
      for(int i=0;i<3;i++){ u32 v=gr32(dd+4ull*i); memcpy(&r->v[k][i],&v,4); } } } } }
static void vr_dump(u64 ctx, u64 site){
  if(!t_vr) return; fprintf(stderr,"vr begin ctx=%llx site=%llx\n",(unsigned long long)ctx,(unsigned long long)site);
  for(u32 q=0;q<VR_N;q++){ VRec* r=&t_vr[(t_vrp+q)%VR_N]; if(r->ctx!=ctx || !r->ip) continue;
    fprintf(stderr,"vr %+lld op=%u |",(long long)(r->ip-site),r->op&0xffff);
    for(int k=0;k<r->nw;k++){ if(r->reg[k]) fprintf(stderr," %x:%g,%g,%g",r->w[k],r->v[k][0],r->v[k][1],r->v[k][2]); else fprintf(stderr," %x",r->w[k]); }
    fprintf(stderr,"\n"); }
  fprintf(stderr,"vr end\n"); }
static void vt_log(u64 ctx, u64 ip){
  u32 op=gr32(ip); int nw=(int)(op>>16)-1; if(nw<0) nw=0; if(nw>9) nw=9; u32 n=gr32(ctx+520);
  fprintf(stderr,"vt %llx op=%u n=%u |",(unsigned long long)(ip-g_vt_site),op&0xffff,n);
  for(int k=0;k<nw;k++){ u32 w=gr32(ip+4+4ull*k); u64 r=vm_rec(ctx,w);
    if(w<0x10000 && vm_okp(r,ctx)){ u64 dd=gr64(r); u32 wd=gr32(r+12);
      if(vm_okp(dd,ctx) && wd && wd<=0x10000){ fprintf(stderr," %x:",w); u32 ne= wd>1? 3 : 3;
        for(u32 i=0;i<ne;i++){ float f; u32 v=gr32(dd+4ull*i); memcpy(&f,&v,4); fprintf(stderr,"%s%g",i?",":"",f); } fprintf(stderr,"/w%u",wd); continue; } }
    fprintf(stderr," %x",w); }
  fprintf(stderr,"\n"); }
void swr_dbg_vm(CPU* c){
  static long long from=-1; static int nlog;
  if(from<0){ const char* e=getenv("SWR_DBG_VM"); from= e? atoll(e) : (1ll<<60); }
  if((long long)g_ww_present<from || (nlog>=400 && g_vt_state!=1 && g_vt_state!=2)) return;
  u64 ctx=c->x[0];
  if(g_vt_state && ctx==g_vt_ctx && g_vt_state<3){
    u64 now=gr64(ctx+64);
    if(g_vt_state==1){ if(now<g_vt_last) g_vt_state=2; g_vt_last=now; }
    else if(t_vm_ctx==ctx && g_vt_n<8000){ g_vt_n++; vt_log(ctx,t_vm_ip); if(t_vm_ip==g_vt_site){ g_vt_state=3; fprintf(stderr,"vt end\n"); } } }
  { static int ring=-1; if(ring<0) ring= getenv("SWR_DBG_VM_RING")!=NULL; if(ring && t_vm_ctx) vr_fill(t_vm_ctx,t_vm_ip); }
  if(t_vm_ctx && t_vm_ctx==ctx){            /* the previous instruction of this context has run: check its dst */
    u64 ip=t_vm_ip; u32 op=gr32(ip), w0=gr32(ip+4), w1=gr32(ip+8), w2=gr32(ip+12), w3=gr32(ip+16);
    u32 n=gr32(ctx+520); u64 r0=vm_rec(ctx,w0); u32 comps= vm_okp(r0,ctx)? gr32(r0+12) : 1; if(comps<1||comps>4) comps=1;
    float f1=0,f2=0,f3=0; int d=vm_bad(ctx,w1,comps,n,&f1), a=vm_bad(ctx,w2,comps,n,&f2), b=vm_bad(ctx,w3,comps,n,&f3);
    if((op&0xffff)==12){   /* math call: w0 shape, w1 dst, w2 type register, w3 method, sources w4..w(hi-2) */
      int ns=(int)(op>>16)-5; if(ns<0) ns=0; if(ns>4) ns=4; int anybad=0; float fs[4]={0}; int bs[4]={0}; u32 ws[4]={0};
      for(int k=0;k<ns;k++){ ws[k]=gr32(ip+20+4ull*k); bs[k]=vm_bad(ctx,ws[k],comps,n,&fs[k]); if(bs[k]==1) anybad=1; }
      if(d==1 && t_vm_pre==0 && !anybad){ nlog++;
        { static int nd; if(nd<3 && getenv("SWR_DBG_VM_RING")){ nd++; vr_dump(ctx,ip); } }
        if(g_vt_state==0 && getenv("SWR_DBG_VM_TRACE")){ g_vt_ctx=ctx; g_vt_site=ip; g_vt_last=~0ull; g_vt_state=1; }
        fprintf(stderr,"vm CALL-CREATE p%llu ctx=%llx ip=%llx method=%u nsrc=%d dst=%x d0=%g n=%u comps=%u |",(unsigned long long)g_ww_present,
          (unsigned long long)ctx,(unsigned long long)ip,w3,ns,w1,f1,n,comps);
        for(int k=0;k<ns;k++){ fprintf(stderr," s%d=%x:%g(%d)",k,ws[k],fs[k],bs[k]);
          /* all in-count values of a bad-making source, to see the input that the function can't take */
          u64 r=vm_rec(ctx,ws[k]); if(bs[k]==0 && vm_okp(r,ctx)){ u64 dd=gr64(r); u32 wd=gr32(r+12); u32 ne= wd>1? (n<wd? n:wd) : 1; if(ne>8) ne=8;
            fprintf(stderr," ["); for(u32 i=0;i<ne*comps && i<12;i++){ float f; u32 v=gr32(dd+4ull*i); memcpy(&f,&v,4); fprintf(stderr,"%s%g",i?" ":"",f); } fprintf(stderr,"]"); } }
        fprintf(stderr,"\n"); }
      a=b=0; d=0; }
    if(d==1 && t_vm_pre==0 && a!=1 && b!=1){ nlog++;
      fprintf(stderr,"vm CREATE p%llu ctx=%llx ip=%llx op=%u hi=%u w=%x,%x,%x,%x n=%u comps=%u d0=%g a0=%g(%d) b0=%g(%d)\n",(unsigned long long)g_ww_present,
        (unsigned long long)ctx,(unsigned long long)ip,op&0xffff,op>>16,w0,w1,w2,w3,n,comps,f1,f2,a,f3,b); } }
  { u64 ip=gr64(ctx+64); t_vm_ctx=ctx; t_vm_ip=ip;
    u32 w0=gr32(ip+4), w1=gr32(ip+8); u32 n=gr32(ctx+520); u64 r0=vm_rec(ctx,w0); u32 comps= vm_okp(r0,ctx)? gr32(r0+12) : 1; if(comps<1||comps>4) comps=1;
    float f; t_vm_pre=vm_bad(ctx,w1,comps,n,&f); }
}

void swr_dbg_soa(CPU* c){
  /* (starfox, experiment) SWR_FX_NANFIX=1: a vertex whose position (streams s0-s2) is inf/NaN gets position 0 and all its other
     streams (s3-s9: normal, colour, UV, size) zeroed = an invisible, zero-size point, i.e. what culling the NaN primitive would
     show. Tests whether the NaN particles (pow(negative dot, 30) in the effect script, NaN on the console as well) explain the
     spikes / white-outs on their own, and whether only our GPU path draws them. Counted in "nanfix:" lines */
  { static int fix=-1; if(fix<0) fix= getenv("SWR_FX_NANFIX")!=NULL;
    if(fix && c->x[0]>=0x10000 && c->x[0]<(1ull<<40)){ extern u8* g_mem; u64 p[10]; memcpy(p,g_mem+c->x[0],80);
      int cnt=(int)(u32)c->x[7]; if(cnt>4096) cnt=4096; static unsigned long long nfix; static u64 lastp;
      int ok=1; for(int i=0;i<10;i++) if(p[i]<0x10000 || p[i]+4ull*(u64)cnt>=(1ull<<40)) ok=0;
      if(ok) for(int k=0;k<cnt;k++){ int bad=0; for(int i=0;i<3;i++){ u32 v; memcpy(&v,g_mem+p[i]+4ull*k,4); if((v&0x7f800000u)==0x7f800000u) bad=1; }
        if(!bad) continue; nfix++; for(int i=0;i<10;i++) memset(g_mem+p[i]+4ull*k,0,4); }
      if(nfix && g_ww_present>=lastp+300){ lastp=g_ww_present; fprintf(stderr,"nanfix: %llu vertices zeroed by present %llu\n",nfix,(unsigned long long)g_ww_present); } } }
  /* SWR_DBG_SOA_LOG=<present>:<presents>: one line per builder call into that file-less stream ("soc"), written with a
     single write() so threads don't interleave: present, destination (x1), vertex count (w7), w2-w6, how many of the
     call's positions are inf/NaN and the first position. Matches effect draws' vertex buffers by address */
  { static long long lf=-1, ll=0; if(lf<0){ const char* e=getenv("SWR_DBG_SOA_LOG"); if(!e || sscanf(e,"%lld:%lld",&lf,&ll)!=2){ lf=1ll<<60; ll=0; } }
    if((long long)g_ww_present>=lf && (long long)g_ww_present<lf+ll && c->x[0]>=0x10000 && c->x[0]<(1ull<<40)){
      extern u8* g_mem; u64 p[3]; memcpy(p,g_mem+c->x[0],24); int cnt=(int)(u32)c->x[7], bad=0; float f0[3]={0};
      if(cnt>0 && cnt<65536 && p[0]>=0x10000 && p[0]+4ull*cnt<(1ull<<40) && p[1]>=0x10000 && p[1]+4ull*cnt<(1ull<<40) && p[2]>=0x10000 && p[2]+4ull*cnt<(1ull<<40)){
        for(int k=0;k<cnt;k++) for(int i=0;i<3;i++){ u32 v; memcpy(&v,g_mem+p[i]+4ull*k,4); if((v&0x7f800000u)==0x7f800000u){ bad++; break; } }
        for(int i=0;i<3;i++) memcpy(&f0[i],g_mem+p[i],4); }
      char b[256]; int m=snprintf(b,sizeof b,"soc p%llu dst=%llx n=%d w2=%d w3=%d w4=%d w5=%d w6=%d nan=%d first=%g,%g,%g\n",(unsigned long long)g_ww_present,
        (unsigned long long)c->x[1],cnt,(int)c->x[2],(int)c->x[3],(int)c->x[4],(int)c->x[5],(int)c->x[6],bad,f0[0],f0[1],f0[2]);
      if(m>0 && write(2,b,(size_t)m)<0){}
      /* SWR_DBG_SOA_BT=1: the first 40 calls with 3 corners per point (the trail glows) also log the guest call chain */
      { static int bt=-1, nb; if(bt<0) bt= getenv("SWR_DBG_SOA_BT")!=NULL;
        if(bt && (int)c->x[3]==3 && nb<40){ nb++; extern int backtrace(void**,int); void* f[24]; int k=backtrace(f,24); char q[512]; int o=snprintf(q,sizeof q,"socbt n=%d dst=%llx:",cnt,(unsigned long long)c->x[1]);
          for(int i=1;i<k && o<(int)sizeof q-24;i++){ Dl_info d; if(dladdr(f[i],&d) && d.dli_fname && strstr(d.dli_fname,"_code.so")) o+=snprintf(q+o,sizeof q-o," %llx",(unsigned long long)((u8*)f[i]-(u8*)d.dli_fbase)); }
          o+=snprintf(q+o,sizeof q-o,"\n"); if(write(2,q,(size_t)o)<0){} } } } }
  static long long from=-1, len=0; static int n;
  if(from<0){ const char* e=getenv("SWR_DBG_SOA"); if(!e || sscanf(e,"%lld:%lld",&from,&len)!=2){ from=1ll<<60; len=0; } }
  if((long long)g_ww_present<from || (long long)g_ww_present>=from+len || n>=600) return;
  extern u8* g_mem;
  { static int nanmode=-1; if(nanmode<0) nanmode= getenv("SWR_DBG_SOA_NAN")!=NULL;   /* only calls whose first position is NaN */
    if(nanmode){ if(c->x[0]<0x10000 || c->x[0]>=(1ull<<40)) return; u64 p0; memcpy(&p0,g_mem+c->x[0],8); if(p0<0x10000 || p0>=(1ull<<40)) return;
      u32 v; memcpy(&v,g_mem+p0,4); if((v&0x7f800000u)!=0x7f800000u || !(v&0x7fffffu)) return;
      static int armed=0; if(!armed && getenv("SWR_WATCH_NANARM")){ armed=1; u64 lo=(p0&~0xFFFFFull)-0x800000ull; swr_watch_arm(lo,0x1000000ull);
        fprintf(stderr,"soa: NaN stream at %llx, watch armed around it\n",(unsigned long long)p0); } } }
  n++;
  fprintf(stderr,"soa p%llu: x0=%llx x1=%llx w2=%d w3=%d w4=%d w5=%d w6=%d w7=%d sp+48=%llx\n",(unsigned long long)g_ww_present,
    (unsigned long long)c->x[0],(unsigned long long)c->x[1],(int)c->x[2],(int)c->x[3],(int)c->x[4],(int)c->x[5],(int)c->x[6],(int)c->x[7],
    (unsigned long long)c->x[29]);
  if(c->x[0]>=0x10000 && c->x[0]<(1ull<<40)){
    u64 p[10]; memcpy(p,g_mem+c->x[0],80);
    int cnt=(int)c->x[7]; if(cnt<4) cnt=4; if(cnt>24) cnt=24;   /* all positions of the call (up to 24 vertices) */
    for(int i=0;i<10;i++){ float f[24]={0}; int nn= i<3? cnt : 4; if(p[i]>=0x10000 && p[i]<(1ull<<40)) memcpy(f,g_mem+p[i],4*nn);
      fprintf(stderr,"soa   s%d @%llx:",i,(unsigned long long)p[i]); for(int k=0;k<nn;k++) fprintf(stderr," %g",f[k]); fprintf(stderr,"\n"); }
    { float sc[4]={0}; u64 a=gr64(c->x[29]+48); if(a>=0x10000 && a<(1ull<<40)) memcpy(sc,g_mem+a,16); fprintf(stderr,"soa   scale/offset %g %g %g %g\n",sc[0],sc[1],sc[2],sc[3]); } }
}

static int ww_catch(int sig, siginfo_t* si, void* pc, void* uc_){
  u8* f=(u8*)si->si_addr;
  if(sig!=SIGSEGV || f<g_ww_lo || f>=g_ww_hi) return 0;
  if(!g_ww_on){ static int late; if(late>=4096) return 0; late++;   /* a fault that raced the disarm: just retry the store */
    mprotect((void*)((uintptr_t)f&~(uintptr_t)0xFFF),4096,PROT_READ|PROT_WRITE); return 1; }
  u8* pg=(u8*)((uintptr_t)f&~(uintptr_t)0xFFF);
  mprotect(pg,4096,PROT_READ|PROT_WRITE);
#if defined(__x86_64__)
  t_ww_page=pg; t_ww_addr=f; t_ww_pc=pc;
  ((ucontext_t*)uc_)->uc_mcontext.gregs[REG_EFL]|=0x100;   /* trap after the store */
#endif
  return 1; }
static void ww_trap(int sig, siginfo_t* si, void* uc_){
  (void)sig; (void)si;
#if defined(__x86_64__)
  if(t_fpe_step){ t_fpe_step=0; ucontext_t* u=(ucontext_t*)uc_; u->uc_mcontext.gregs[REG_EFL]&=~0x100ull;
    if(u->uc_mcontext.fpregs){ u->uc_mcontext.fpregs->mxcsr&=~0x3fu; u->uc_mcontext.fpregs->mxcsr&=~g_fpe_mask(); } return; }
#endif
  if(!t_ww_page) return;
#if defined(__x86_64__)
  ((ucontext_t*)uc_)->uc_mcontext.gregs[REG_EFL]&=~0x100ull;
#endif
  if(g_ww_on) mprotect(t_ww_page,4096,PROT_READ);
  extern u8* g_mem; int k=-1;
  { static int nanonly=-1; if(nanonly<0) nanonly= getenv("SWR_WATCH_NAN")!=NULL;   /* only stores that write a NaN float */
    if(nanonly){ u32 v; memcpy(&v,t_ww_addr,4);   /* the exact word written, FPU default NaN only (not 0xffffffff fills) */
      if(v!=0x7fc00000u && v!=0xffc00000u){ t_ww_page=NULL; return; } }
    /* SWR_WATCH_VAL=<hex>[,<hex>...]: only stores whose exact 32-bit word is one of these (e.g. ff800000 = -inf) */
    static u32 wv[8]; static int nwv=-1;
    if(nwv<0){ nwv=0; const char* e=getenv("SWR_WATCH_VAL"); while(e && *e && nwv<8){ char* q; wv[nwv++]=(u32)strtoul(e,&q,16); if(q==e) break; e=q; if(*e==',') e++; else break; } }
    if(nwv>0){ u32 v; memcpy(&v,t_ww_addr,4); int hit=0; for(int q=0;q<nwv;q++) if(v==wv[q]) hit=1; if(!hit){ t_ww_page=NULL; return; } } }
  for(int i=0;i<g_ww_npc;i++) if(g_ww_pcs[i].pc==t_ww_pc){ k=i; break; }
  if(k<0 && g_ww_npc<WW_NPC){ k=g_ww_npc; g_ww_pcs[k].pc=t_ww_pc; g_ww_pcs[k].cnt=0; g_ww_npc++; }
  if(k>=0 && g_ww_pcs[k].cnt++<6){
    Dl_info di; unsigned long long off=0; if(dladdr(t_ww_pc,&di)) off=(unsigned long long)((u8*)t_ww_pc-(u8*)di.dli_fbase);
    u32 v; memcpy(&v,t_ww_addr,4); float fv; memcpy(&fv,&v,4);
    fprintf(stderr,"watch: pc +%llx wrote %llx = %08x (%g) |",off,(unsigned long long)(t_ww_addr-g_mem),v,fv);
    extern int backtrace(void**,int); void* bt[16]; int nb=backtrace(bt,16);
    for(int q=2;q<nb;q++){ Dl_info d2; if(dladdr(bt[q],&d2) && d2.dli_fname && strstr(d2.dli_fname,"_code.so")) fprintf(stderr," %llx",(unsigned long long)((u8*)bt[q]-(u8*)d2.dli_fbase)); }
    fprintf(stderr,"\n"); }
  t_ww_page=NULL; }

static void sighandler(int sig, siginfo_t* si, void* uc_){
  { void* wpc=NULL;
#if defined(__x86_64__)
    #include <ucontext.h>
    wpc=(void*)((ucontext_t*)uc_)->uc_mcontext.gregs[REG_RIP];
#endif
    if(ww_catch(sig,si,wpc,uc_)) return;
#if defined(__x86_64__)
    if(sig==SIGFPE && t_fpe_on && si->si_code!=FPE_INTDIV && si->si_code!=FPE_INTOVF){
      static struct { void* pc; int n; } seen[4096]; static int ns;
      /* SWR_FPE_SKIP=<hex lo>-<hex hi>[,...]: module offsets not to log (known noisy code, still stepped over) */
      static unsigned long long skl[8], skh[8]; static int nsk=-1;
      if(nsk<0){ nsk=0; const char* e=getenv("SWR_FPE_SKIP"); while(e && *e && nsk<8){ unsigned long long a,b; int u=0; if(sscanf(e,"%llx-%llx%n",&a,&b,&u)<2||!u) break; skl[nsk]=a; skh[nsk]=b; nsk++; e+=u; if(*e==',') e++; else break; } }
      Dl_info di; unsigned long long off=0; const char* mn="?"; if(dladdr(wpc,&di) && di.dli_fname){ mn=strrchr(di.dli_fname,'/')? strrchr(di.dli_fname,'/')+1 : di.dli_fname; off=(unsigned long long)((u8*)wpc-(u8*)di.dli_fbase); }
      int skip=0; for(int q=0;q<nsk;q++) if(off>=skl[q] && off<skh[q]) skip=1;
      if(!strstr(mn,"_code.so")) skip=1;
      { static long long from=-1; if(from<0){ const char* e=getenv("SWR_FPE_FROM"); from= e? atoll(e) : 0; } if((long long)g_ww_present<from) skip=1; }
      int k=-1; if(!skip){ for(int i=0;i<ns;i++) if(seen[i].pc==wpc){ k=i; break; }
      if(k<0 && ns<4096){ k=ns++; seen[k].pc=wpc; seen[k].n=0; } }
      { static int per=-1; if(per<0){ const char* e=getenv("SWR_FPE_PER_PC"); per= e? atoi(e) : 2; }   /* lines per pc */
      if(k>=0 && seen[k].n++<per){
        fprintf(stderr,"fpe: invalid op at %s+%llx code %d (present %llu) tid %ld |",mn,off,si->si_code,(unsigned long long)g_ww_present,(long)gettid());
        { ucontext_t* uu=(ucontext_t*)uc_; if(uu->uc_mcontext.fpregs){ fprintf(stderr," xmm0-7:"); for(int r=0;r<8;r++){ float fv; memcpy(&fv,&uu->uc_mcontext.fpregs->_xmm[r],4); fprintf(stderr," %g",fv); } fprintf(stderr," |"); } }
        extern int backtrace(void**,int); void* bt[16]; int nb=backtrace(bt,16);
        for(int q=2;q<nb;q++){ Dl_info d2; if(dladdr(bt[q],&d2) && d2.dli_fname && strstr(d2.dli_fname,"_code.so")) fprintf(stderr," %llx",(unsigned long long)((u8*)bt[q]-(u8*)d2.dli_fbase)); }
        fprintf(stderr,"\n"); } }
      ucontext_t* u=(ucontext_t*)uc_;
      if(u->uc_mcontext.fpregs){ u->uc_mcontext.fpregs->mxcsr|=g_fpe_mask(); u->uc_mcontext.fpregs->mxcsr&=~0x3fu; }
      u->uc_mcontext.gregs[REG_EFL]|=0x100; t_fpe_step=1; return; }
#endif
  }
  plat_jmpbuf* b=(plat_jmpbuf*)plat_guard_get();
  if(b){
    { extern void gpu_crash_note(void); gpu_crash_note(); }
    plat_guard_enter(NULL); g_driver_recovered++;
    logf_(0,"  (signal %d inside the video driver, recovered: only that effect is missing)\n",sig);
    siglongjmp(*b,1); }
  extern void crash_report(void* host_pc, void* fault_addr, int sig);
  void* pc=NULL;
#if defined(__x86_64__)
  #include <ucontext.h>
  ucontext_t* uc=(ucontext_t*)uc_; pc=(void*)uc->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
  #include <ucontext.h>
  ucontext_t* uc=(ucontext_t*)uc_; pc=(void*)uc->uc_mcontext.pc;
#else
  (void)uc_;
#endif
  { /* host frames to stderr (SWR_HOST_BT=1): for crashes outside the game's code */
    if(getenv("SWR_HOST_BT")){ extern int backtrace(void**,int); extern void backtrace_symbols_fd(void*const*,int,int);
      void* bt[40]; int n=backtrace(bt,40); fprintf(stderr,"host pc %p\n",pc); backtrace_symbols_fd(bt,n,2); } }
  crash_report(pc,si->si_addr,sig); _exit(1); }

/* errors and the F1 help as a desktop dialog: zenity (GNOME and most desktops) or kdialog (KDE, steam deck).
   without either the text only goes to the log. wait=0 leaves the dialog open while the game runs */
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;

static void reap(void* p){ int st; waitpid((pid_t)(size_t)p,&st,0); }

void plat_message(const char* text, int error, int wait){
  if(!getenv("DISPLAY") && !getenv("WAYLAND_DISPLAY")) return;
  char* z[]={"zenity",error? "--error" : "--info","--no-markup","--no-wrap","--title=SwitchRecomp","--text",(char*)text,NULL};
  char* k[]={"kdialog","--title","SwitchRecomp",error? "--error" : "--msgbox",(char*)text,NULL};
  pid_t pid;
  if(posix_spawnp(&pid,z[0],NULL,NULL,z,environ) && posix_spawnp(&pid,k[0],NULL,NULL,k,environ)) return;
  if(wait) reap((void*)(size_t)pid); else plat_thread(reap,(void*)(size_t)pid,1u<<20); }

void plat_install_crash_handler(void){
  struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_sigaction=sighandler; sa.sa_flags=SA_SIGINFO|SA_ONSTACK;
  static char altstack[65536]; stack_t ss; ss.ss_sp=altstack; ss.ss_size=sizeof altstack; ss.ss_flags=0; sigaltstack(&ss,NULL);
  sigaction(SIGSEGV,&sa,NULL); sigaction(SIGBUS,&sa,NULL); sigaction(SIGILL,&sa,NULL); sigaction(SIGFPE,&sa,NULL);
  if(getenv("SWR_WATCH_WRITE") || getenv("SWR_WATCH_HOT") || getenv("SWR_WATCH_NANARM") || getenv("SWR_DBG_NAN_ARM") || getenv("SWR_DBG_MUL_ARM") || getenv("SWR_FPE_TRAP")){ struct sigaction st; memset(&st,0,sizeof st); st.sa_sigaction=ww_trap; st.sa_flags=SA_SIGINFO; sigaction(SIGTRAP,&st,NULL); } }
#endif
#ifndef _WIN32
void plat_prof_start(int boot){ (void)boot; }

/* thread sampling on Linux (the stall report shows where a busy thread runs): the thread gets SIGPROF and its
   handler copies the interrupted pc out of the signal context */
#include <pthread.h>
#include <ucontext.h>
#include <dlfcn.h>
#include <semaphore.h>
typedef struct { pthread_t t; } HostThread;
static volatile u64 g_samp_pc; static sem_t g_samp_sem; static int g_samp_init; static pthread_mutex_t g_samp_lk=PTHREAD_MUTEX_INITIALIZER;
static void samp_handler(int s, siginfo_t* si, void* uc){ (void)s; (void)si;
#if defined(__x86_64__)
  g_samp_pc=(u64)((ucontext_t*)uc)->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
  g_samp_pc=(u64)((ucontext_t*)uc)->uc_mcontext.pc;
#else
  (void)uc; g_samp_pc=0;
#endif
  sem_post(&g_samp_sem); }
void* plat_thread_self(void){ HostThread* h=malloc(sizeof *h); if(h) h->t=pthread_self(); return h; }

void plat_thread_forget(void* h){ free(h); }

int plat_thread_pc(void* hv, u64* pc){ HostThread* h=hv; if(!h) return 0;
  pthread_mutex_lock(&g_samp_lk);
  if(!g_samp_init){ sem_init(&g_samp_sem,0,0); struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_sigaction=samp_handler; sa.sa_flags=SA_SIGINFO|SA_RESTART; sigaction(SIGPROF,&sa,NULL); g_samp_init=1; }
  g_samp_pc=0; int ok=0;
  if(!pthread_kill(h->t,SIGPROF)){ struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts); ts.tv_nsec+=50000000; if(ts.tv_nsec>=1000000000){ ts.tv_sec++; ts.tv_nsec-=1000000000; }
    if(!sem_timedwait(&g_samp_sem,&ts)){ *pc=g_samp_pc; ok= g_samp_pc!=0; } }
  pthread_mutex_unlock(&g_samp_lk); return ok; }

int plat_addr_module(u64 a, char* name, int n, u64* off){ Dl_info di; if(!dladdr((void*)(uintptr_t)a,&di) || !di.dli_fname) return 0;
  const char* b=strrchr(di.dli_fname,'/'); snprintf(name,n,"%s%s%s",b? b+1 : di.dli_fname,di.dli_sname? ":" : "",di.dli_sname? di.dli_sname : "");
  *off= di.dli_saddr? a-(u64)(uintptr_t)di.dli_saddr : a-(u64)(uintptr_t)di.dli_fbase; return 1; }
int plat_addr_base(u64 a, char* name, int n, u64* off){ Dl_info di; if(!dladdr((void*)(uintptr_t)a,&di) || !di.dli_fname) return 0;
  const char* b=strrchr(di.dli_fname,'/'); snprintf(name,n,"%s",b? b+1 : di.dli_fname); *off=a-(u64)(uintptr_t)di.dli_fbase; return 1; }
int plat_text_input(const u16* def, u16* out, int max){ (void)def; (void)out; (void)max; return -1; }
#endif

#if !defined(_WIN32)
/* (starfox, debug) SWR_STACK_SAMPLE=<thread name>,<name>...: a sampler thread signals those threads every 10 ms and the
   handler records the native call stack (a thread blocked in a futex is interrupted, so blocked time shows where it
   blocks); top stacks printed every 15 s. perf/gdb are blocked on the desktop (perf_event_paranoid, ptrace_scope) */
#include <sys/syscall.h>
#define SS_N 4096
#define SS_D 10
static struct { unsigned long long h; void* f[SS_D]; volatile unsigned n; } g_ss[SS_N];
static volatile unsigned long long g_ss_total;
#define SSR_N (1u<<18)
static struct { volatile unsigned long long seq; int tid; void* f[SS_D]; } g_ssr[SSR_N]; static volatile unsigned long long g_ssr_w; static int g_ssr_on;
static void ss_handler(int sig, siginfo_t* si, void* uc){ (void)sig; (void)si; (void)uc;
  extern int backtrace(void**,int); void* f[SS_D+2]; int k=backtrace(f,SS_D+2); unsigned long long h=1469598103934665603ull;
  for(int i=2;i<k;i++){ h^=(unsigned long long)(uintptr_t)f[i]; h*=1099511628211ull; }
  unsigned j=(unsigned)(h>>40)&(SS_N-1);
  for(unsigned p=0;p<SS_N;p++,j=(j+1)&(SS_N-1)){ unsigned long long cur=g_ss[j].h;
    if(cur==h){ __atomic_add_fetch(&g_ss[j].n,1,__ATOMIC_RELAXED); break; }
    if(!cur && __atomic_compare_exchange_n(&g_ss[j].h,&cur,h,0,__ATOMIC_ACQ_REL,__ATOMIC_RELAXED)){ for(int i=2;i<k && i-2<SS_D;i++) g_ss[j].f[i-2]=f[i]; __atomic_add_fetch(&g_ss[j].n,1,__ATOMIC_RELAXED); break; } }
  __atomic_add_fetch(&g_ss_total,1,__ATOMIC_RELAXED);
  if(g_ssr_on){ unsigned long long w=__atomic_fetch_add(&g_ssr_w,1,__ATOMIC_RELAXED); unsigned i=(unsigned)(w&(SSR_N-1));
    g_ssr[i].tid=(int)syscall(SYS_gettid); for(int q=0;q<SS_D;q++) g_ssr[i].f[q]= q+2<k? f[q+2] : 0; __atomic_store_n(&g_ssr[i].seq,w+1,__ATOMIC_RELEASE); } }
/* SWR_STACK_FILE=<path>: every sample as "S <thread name> <module>+<offset> ..." (leaf first), written by the sampler thread;
   the game library's functions are hidden symbols, resolve offline with nm */
static void ssr_flush(FILE* o){ static unsigned long long rd; unsigned long long w=__atomic_load_n(&g_ssr_w,__ATOMIC_ACQUIRE);
  if(w-rd>SSR_N) rd=w-SSR_N;
  for(;rd<w;rd++){ unsigned i=(unsigned)(rd&(SSR_N-1)); if(__atomic_load_n(&g_ssr[i].seq,__ATOMIC_ACQUIRE)!=rd+1) continue;
    char p[64], nm[32]={0}; snprintf(p,sizeof p,"/proc/self/task/%d/comm",g_ssr[i].tid); FILE* f=fopen(p,"r"); if(f){ if(fgets(nm,sizeof nm,f)){} fclose(f); } nm[strcspn(nm,"\n")]=0; for(char* q=nm;*q;q++) if(*q==' ') *q='_';
    fprintf(o,"S %s",nm[0]? nm : "?");
    for(int q=0;q<SS_D && g_ssr[i].f[q];q++){ Dl_info d; if(dladdr(g_ssr[i].f[q],&d) && d.dli_fname){ const char* m=strrchr(d.dli_fname,'/'); m= m? m+1 : d.dli_fname;
        fprintf(o," %s+%llx",m,(unsigned long long)((char*)g_ssr[i].f[q]-(char*)d.dli_fbase)); } else fprintf(o," ?+%llx",(unsigned long long)(uintptr_t)g_ssr[i].f[q]); }
    fputc('\n',o); }
  fflush(o); }
static void ss_report(void){
  unsigned long long tot=g_ss_total; if(!tot) return;
  fprintf(stderr,"stack samples: %llu\n",tot);
  int used[20]; int nu=0;
  for(int r=0;r<20;r++){ int b=-1; for(int j=0;j<SS_N;j++){ if(!g_ss[j].n) continue; int u=0; for(int q=0;q<nu;q++) if(used[q]==j) u=1; if(u) continue; if(b<0 || g_ss[j].n>g_ss[b].n) b=j; } if(b<0) break; used[nu++]=b;
    fprintf(stderr,"  %5.1f%%:",100.0*g_ss[b].n/tot);
    for(int i=0;i<SS_D && g_ss[b].f[i];i++){ Dl_info d; if(dladdr(g_ss[b].f[i],&d) && d.dli_fname){ const char* m=strrchr(d.dli_fname,'/'); m= m? m+1 : d.dli_fname;
        if(d.dli_sname) fprintf(stderr," %s:%s",m,d.dli_sname); else fprintf(stderr," %s+%llx",m,(unsigned long long)((char*)g_ss[b].f[i]-(char*)d.dli_fbase)); } else fprintf(stderr," %p",g_ss[b].f[i]); }
    fprintf(stderr,"\n"); }
  memset((void*)g_ss,0,sizeof g_ss); g_ss_total=0; }
static void ss_thread(void* arg){ (void)arg;
  const char* list=getenv("SWR_STACK_SAMPLE"); { extern int backtrace(void**,int); void* f[4]; backtrace(f,4); }
  struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_sigaction=ss_handler; sa.sa_flags=SA_SIGINFO|SA_RESTART; sigaction(SIGRTMIN+5,&sa,NULL);
  unsigned long long last=0; pid_t pid=getpid(); int self=(int)syscall(SYS_gettid), all= list[0]=='*';
  FILE* raw=NULL; { const char* fp=getenv("SWR_STACK_FILE"); if(fp){ raw=fopen(fp,"w"); g_ssr_on= raw!=NULL; } } unsigned tick=0;
  for(;;){ plat_sleep_ns(10000000); if(raw && ++tick%100==0) ssr_flush(raw);
    DIR* d=opendir("/proc/self/task"); if(!d) continue; struct dirent* e;
    while((e=readdir(d))){ if(e->d_name[0]=='.') continue; char p[64], nm[32]={0}; snprintf(p,sizeof p,"/proc/self/task/%s/comm",e->d_name);
      FILE* f=fopen(p,"r"); if(!f) continue; if(fgets(nm,sizeof nm,f)){} fclose(f); nm[strcspn(nm,"\n")]=0;
      char pat[40]; snprintf(pat,sizeof pat,",%s,",nm); char lst[512]; snprintf(lst,sizeof lst,",%s,",list);
      if(atoi(e->d_name)==self) continue;
      if(all || strstr(lst,pat)) syscall(SYS_tgkill,pid,atoi(e->d_name),SIGRTMIN+5); }
    closedir(d);
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); unsigned long long now=(unsigned long long)ts.tv_sec;
    if(!last) last=now; if(now-last>=15){ last=now; ss_report(); } } }
__attribute__((constructor)) static void ss_start(void){ if(getenv("SWR_STACK_SAMPLE")) plat_thread(ss_thread,NULL,256*1024); }
#endif

#if !defined(_WIN32)
/* (starfox, debug) SWR_TICK_CALLERS=1: which recompiled functions read the system counter (CNTVCT), counted per call site,
   top 25 every 10 s as offsets in the game library (resolve with nm): the game's frame-time step reads it once a frame */
#define TC_N 2048
static struct { void* ra; void* ra2; unsigned long long n; } g_tc[TC_N]; static pthread_mutex_t g_tc_m=PTHREAD_MUTEX_INITIALIZER; static unsigned long long g_tc_t0;
/* (starfox) engine settings read by the hand-patched loader in code_1545.c (Viper cvars: sim.virtual_time_step,
   sim.speed_factor, out.desired_frame_time, sim.desired_frame_time). SWR_CVAR="name=value,name=value" overrides them;
   every read is logged once with the game's value */
u32 swr_cvar_override(const char* name, u32 v, int isfloat){
  const char* e=getenv("SWR_CVAR"); u32 r=v; size_t n=strlen(name);
  if(e) for(const char* q=e; *q; ){ const char* end=strchr(q,','); size_t l= end? (size_t)(end-q) : strlen(q);
    if(l>n && !strncmp(q,name,n) && q[n]=='='){ char b[64]; size_t k=l-n-1; if(k>63) k=63; memcpy(b,q+n+1,k); b[k]=0;
      if(isfloat){ float f=strtof(b,NULL); memcpy(&r,&f,4); } else r=(u32)strtoul(b,NULL,0); }
    q+=l; if(*q==',') q++; }
  { float fv,fr; memcpy(&fv,&v,4); memcpy(&fr,&r,4);
    if(isfloat){ if(r!=v) fprintf(stderr,"cvar %s = %g -> %g\n",name,fv,fr); else fprintf(stderr,"cvar %s = %g\n",name,fv); }
    else { if(r!=v) fprintf(stderr,"cvar %s = %u -> %u\n",name,v,r); else fprintf(stderr,"cvar %s = %u\n",name,v); } }
  return r; }
/* (starfox) the engine's app struct (Viper): +5244 sim.desired_frame_time (s per sim tick), +5252 sim.virtual_time_step (float),
   +5260 sim.speed_factor, +5292 out.desired_frame_time (the frame time the engine wants on screen; cinematics set it from
   their framerate clip). Cutscenes advance a fixed number of ticks per presented frame, so at 18 FPS they ran at 0.6x.
   SWR_RT_STEP=1 scales the tick by (measured frame time / the engine's wanted frame time), like Hookshot's realtime_step,
   so the game keeps real speed (and audio sync) at any FPS. SWR_RT_LOG=1 logs the fields every 60 presents */
static u64 g_rt_app; static double g_rt_ema; static int g_rt_mode; static volatile float g_rt_want;
/* SWR_RT_STEP=1: F_13465960 (code_1537.c, hand patch) passes the frame time it wants to show (out.desired_frame_time, the
   virtual time added each frame) through here before storing it; it becomes the measured frame time, 1x..2.5x the wanted one */
u32 swr_rt_out(u32 v){ float f; memcpy(&f,&v,4); g_rt_want=f;
  if(g_rt_mode!=1 || !(f>0.004f && f<0.2f) || g_rt_ema<=0) return v;
  double sc=g_rt_ema/f; if(sc<1) sc=1; if(sc>2.5) sc=2.5; float r=(float)(f*sc); memcpy(&v,&r,4); return v; }
/* sim worlds (F_13424100 copies desired_frame_time x virtual_time_step to world+24 when it makes one) */
static struct { u64 w; u32 orig, last; } g_rt_w[16]; static int g_rt_nw;
void swr_cvar_app(u64 a){ g_rt_app=a; fprintf(stderr,"cvar: app struct at %llx\n",(unsigned long long)a); }
void swr_rt_world(u64 w){ u32 v=gr32(w+24); int i=g_rt_nw<16? g_rt_nw++ : (int)(w>>6)%16;
  g_rt_w[i].w=w; g_rt_w[i].orig=v; g_rt_w[i].last=v; { float f; memcpy(&f,&v,4); fprintf(stderr,"rt step: world %llx tick %g\n",(unsigned long long)w,f); } }
void swr_realtime_step(void){
  static int mode=-1, lg; static u64 last, n; static double ema;
  if(mode<0){ const char* e=getenv("SWR_RT_STEP"); mode= e? atoi(e) : 0; lg= getenv("SWR_RT_LOG")!=NULL; }
  if(!g_rt_app || (!mode && !lg)) return;
  const float* f=(const float*)GP(g_rt_app+5244); float out= g_rt_want>0? g_rt_want : f[12];   /* the engine's own value, before swr_rt_out */
  u64 now=plat_ns(); n++;
  if(last){ double dt=(double)(now-last)/1e9; if(dt>0.25) dt=0.25; ema= ema>0? ema*0.75+dt*0.25 : dt; }
  last=now;
  /* the frame time the engine wants: out.desired_frame_time (1/60 on menus, the clip rate in cinematics) */
  float want= out>0.004f && out<0.2f ? out : 0.f; double sc=1;
  if(mode && want>0 && ema>0){ sc=ema/want; if(sc<1) sc=1; if(sc>2.5) sc=2.5; }
  g_rt_ema=ema; g_rt_mode=mode;
  if(mode==2) for(int i=0;i<g_rt_nw;i++){ if(!g_rt_w[i].w) continue; u32 cur=gr32(g_rt_w[i].w+24);
    if(cur!=g_rt_w[i].last && cur!=g_rt_w[i].orig){ g_rt_w[i].w=0; continue; }   /* freed or reused: forget it */
    float o; memcpy(&o,&g_rt_w[i].orig,4); float nv=(float)(o*sc); u32 b; memcpy(&b,&nv,4);
    if(mode){ memcpy(GP(g_rt_w[i].w+24),&b,4); g_rt_w[i].last=b; } }
  if(lg && n%60==0) fprintf(stderr,"rt step: present %llu out %.5f frame %.1f ms scale %.2f worlds %d\n",(unsigned long long)n,out,ema*1e3,sc,g_rt_nw); }
/* (starfox, debug) SWR_SIMD_STATS=1 with a stats build of the game library (cpu_helpers.c wrapper): which NEON instruction
   words go through the swr_simd interpreter, top 80 every 10 s ("simd <word> <count>") */
#define SN_N (1u<<17)
static struct { volatile u32 w; volatile unsigned long long n; } g_sn[SN_N]; static volatile unsigned long long g_sn_tot; static pthread_mutex_t g_sn_m=PTHREAD_MUTEX_INITIALIZER;
void swr_simd_note(u32 w){ unsigned i=(w*0x9E3779B1u)>>15;
  for(unsigned p=0;p<SN_N;p++,i=(i+1)&(SN_N-1)){ u32 cur=g_sn[i].w;
    if(cur==w+1){ __atomic_add_fetch(&g_sn[i].n,1,__ATOMIC_RELAXED); break; }
    if(!cur){ u32 z=0; if(__atomic_compare_exchange_n(&g_sn[i].w,&z,w+1,0,__ATOMIC_ACQ_REL,__ATOMIC_RELAXED)){ __atomic_add_fetch(&g_sn[i].n,1,__ATOMIC_RELAXED); break; } if(z==w+1){ __atomic_add_fetch(&g_sn[i].n,1,__ATOMIC_RELAXED); break; } } }
  if((__atomic_add_fetch(&g_sn_tot,1,__ATOMIC_RELAXED)&0xFFFFF)==0 && !pthread_mutex_trylock(&g_sn_m)){
    static u64 t0; u64 now=plat_ns(); if(!t0) t0=now;
    if(now-t0>=10000000000ull){ t0=now; static int idx[80]; int ni=0;
      for(int r=0;r<80;r++){ int b=-1; for(unsigned j=0;j<SN_N;j++){ if(!g_sn[j].w) continue; int u=0; for(int q=0;q<ni;q++) if(idx[q]==(int)j) u=1; if(u) continue; if(b<0 || g_sn[j].n>g_sn[b].n) b=(int)j; } if(b<0) break; idx[ni++]=b; }
      fprintf(stderr,"simd stats: %llu calls in 10 s\n",(unsigned long long)g_sn_tot);
      for(int q=0;q<ni;q++) fprintf(stderr,"simd %08x %llu\n",g_sn[idx[q]].w-1,(unsigned long long)g_sn[idx[q]].n);
      for(unsigned j=0;j<SN_N;j++){ g_sn[j].n=0; } g_sn_tot=0; }
    pthread_mutex_unlock(&g_sn_m); } }
/* (starfox, debug) SWR_TIMELINE=<start s>:<length s>:<file>: every SVC of every guest thread (begin, end, x0, x1, caller),
   the GPU thread's channel pumps and the presents, for that window, written as a Chrome/Perfetto trace (JSON; open it in
   ui.perfetto.dev or read it with a script). To see which thread waits on which in a frame: the frame is paced by a chain */
typedef struct { u64 t0, t1, a0, a1, lr; u32 tid, kind; } TlEv;   /* kind: SVC number, 0x1000 GPU pump, 0x1001 present */
#define TL_N (1u<<21)
static TlEv* g_tl; static volatile u64 g_tl_w; static u64 g_tl_from, g_tl_to, g_tl_base; static int g_tl_on=-1; static char g_tl_path[512];
int swr_tl_on(void){
  if(g_tl_on<0){ g_tl_on=0; const char* e=getenv("SWR_TIMELINE"); double a=0,b=0; char f[512]={0};
    if(e && sscanf(e,"%lf:%lf:%511s",&a,&b,f)==3){ g_tl=calloc(TL_N,sizeof(TlEv)); if(g_tl){ g_tl_base=plat_ns(); g_tl_from=(u64)(a*1e9); g_tl_to=(u64)((a+b)*1e9); snprintf(g_tl_path,sizeof g_tl_path,"%s",f); g_tl_on=1; } } }
  return g_tl_on; }
static void tl_dump(void){
  FILE* o=fopen(g_tl_path,"w"); if(!o) return; u64 n=g_tl_w; if(n>TL_N) n=TL_N;
  fprintf(o,"{\"traceEvents\":[\n"); int first=1;
  /* thread names */
  { DIR* d=opendir("/proc/self/task"); struct dirent* e; if(d){ while((e=readdir(d))){ if(e->d_name[0]=='.') continue; char p[64], nm[32]={0}; snprintf(p,sizeof p,"/proc/self/task/%s/comm",e->d_name);
        FILE* f=fopen(p,"r"); if(!f) continue; if(fgets(nm,sizeof nm,f)){} fclose(f); nm[strcspn(nm,"\n")]=0;
        fprintf(o,"%s{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":1,\"tid\":%s,\"args\":{\"name\":\"%s\"}}",first?"":",\n",e->d_name,nm); first=0; } closedir(d); } }
  for(u64 i=0;i<n;i++){ TlEv* v=&g_tl[i]; if(!v->t0) continue;
    const char* nm= v->kind==0x1000? "gpu pump" : v->kind==0x1001? "present" : NULL; char b[32]; if(!nm){ snprintf(b,sizeof b,"svc %02x",v->kind); nm=b; }
    fprintf(o,"%s{\"ph\":\"X\",\"name\":\"%s\",\"pid\":1,\"tid\":%u,\"ts\":%.3f,\"dur\":%.3f,\"args\":{\"a0\":\"%llx\",\"a1\":\"%llx\",\"lr\":\"%llx\"}}",
      first?"":",\n",nm,v->tid,v->t0/1e3,(v->t1-v->t0)/1e3,(unsigned long long)v->a0,(unsigned long long)v->a1,(unsigned long long)v->lr); first=0; }
  fprintf(o,"\n]}\n"); fclose(o); fprintf(stderr,"timeline: %llu events written to %s\n",(unsigned long long)n,g_tl_path); }
void swr_tl_add(u32 kind, u64 t0, u64 t1, u64 a0, u64 a1, u64 lr){
  static int dumped;
  u64 r0= t0>g_tl_base? t0-g_tl_base : 0; if(r0<g_tl_from) return;
  if(r0>=g_tl_to){ if(!__atomic_exchange_n(&dumped,1,__ATOMIC_ACQ_REL)) tl_dump(); return; }
  u64 i=__atomic_fetch_add(&g_tl_w,1,__ATOMIC_RELAXED); if(i>=TL_N) return;
  TlEv* v=&g_tl[i]; v->t1=t1; v->a0=a0; v->a1=a1; v->lr=lr; v->tid=(u32)syscall(SYS_gettid); v->kind=kind; __atomic_store_n(&v->t0,t0,__ATOMIC_RELEASE); }
/* (starfox, debug) hand-patched probes in generated code: the first 60 calls per tag, then every 200th */
void swr_dbg4(const char* tag, unsigned long long a, unsigned long long b, unsigned long long c2, unsigned long long d){
  static int n[16]; static const char* tg[16]; int k=0; for(;k<16 && tg[k] && tg[k]!=tag;k++); if(k==16) return; tg[k]=tag;
  int i=n[k]++; if(i<60 || i%200==0) fprintf(stderr,"dbg %s #%d: %llx %llx %llx %llx\n",tag,i,a,b,c2,d); }
void swr_tick_caller(void* ra, void* ra2){
  static int on=-1; if(on<0) on= getenv("SWR_TICK_CALLERS")!=NULL; if(!on) return;
  pthread_mutex_lock(&g_tc_m);
  unsigned i=(unsigned)(((uintptr_t)ra^((uintptr_t)ra2<<7))*0x9E3779B1u>>21)&(TC_N-1);
  for(unsigned p=0;p<TC_N;p++,i=(i+1)&(TC_N-1)){ if(!g_tc[i].n){ g_tc[i].ra=ra; g_tc[i].ra2=ra2; } if(g_tc[i].ra==ra && g_tc[i].ra2==ra2){ g_tc[i].n++; break; } }
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); unsigned long long now=(unsigned long long)ts.tv_sec;
  if(!g_tc_t0) g_tc_t0=now;
  if(now-g_tc_t0>=10){ g_tc_t0=now; int idx[150], ni=0;
    for(int k=0;k<150;k++){ int b=-1; for(int j=0;j<TC_N;j++){ if(!g_tc[j].n) continue; int u=0; for(int q=0;q<ni;q++) if(idx[q]==j) u=1; if(u) continue; if(b<0 || g_tc[j].n>g_tc[b].n) b=j; } if(b<0) break; idx[ni++]=b; }
    fprintf(stderr,"tick callers (10 s):");
    for(int q=0;q<ni;q++){ Dl_info d; unsigned long long off=0; if(dladdr(g_tc[idx[q]].ra,&d)) off=(unsigned long long)((char*)g_tc[idx[q]].ra-(char*)d.dli_fbase); unsigned long long off2=0; if(g_tc[idx[q]].ra2 && dladdr(g_tc[idx[q]].ra2,&d)) off2=(unsigned long long)((char*)g_tc[idx[q]].ra2-(char*)d.dli_fbase); fprintf(stderr," %llx<%llx:%llu",off,off2,g_tc[idx[q]].n); }
    fprintf(stderr,"\n"); memset(g_tc,0,sizeof g_tc); }
  pthread_mutex_unlock(&g_tc_m); }
#endif
