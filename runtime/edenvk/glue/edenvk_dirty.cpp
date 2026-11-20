/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* CPU write tracking for renderer=vulkan. The recompiled code stores straight into guest memory, so nothing tells
   Eden's caches that a buffer or texture changed. Eden says which pages it keeps (UpdatePagesCachedCount); before a
   submission, the pages among those the CPU wrote since the last look are handed to the rasterizer to invalidate.
   Windows: GetWriteWatch on guest memory reserved with MEM_WRITE_WATCH (it resets what it reports).
   Linux: the kernel's soft-dirty bits (/proc/self/pagemap bit 55, cleared through /proc/self/clear_refs). */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_set>
#include <map>
#include <iterator>
#include <vector>
#include <algorithm>
#include <ctime>
#include <cerrno>
#include <thread>
#include "common/common_types.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#endif

extern "C" {
extern unsigned char* g_mem;
void logf_(int lvl, const char* fmt, ...);
extern int g_ww_ok;
}

namespace {
constexpr u64 PAGE_BITS = 12;
constexpr u64 AS_PAGES = 0x2000000000ull >> PAGE_BITS;   // AS_SIZE
std::mutex lk;
u8* counts;                         // per page: how many cached objects hold it (calloc'd, untouched pages cost nothing)
std::vector<u64> runs_first, runs_last;   // rebuilt lazily from counts
bool runs_dirty = true;
std::unordered_set<u64> self_pages;  // pages Eden itself wrote since the last scan
std::unordered_set<u64> cached_set;  // pages with a nonzero count (so a scan doesn't walk 32M counters)
// (starfox) the cached pages as runs {first -> last}, kept up to date on every change instead of copying cached_set into a
// vector and sorting it before a scan: with Star Fox streaming, the cache changed before nearly every submit and that sort
// alone was ~20% of all CPU samples (perf, 4090, 11-18), on the thread every submit waits for. SWR_EVK_RUNS_OLD=1 = old way
std::map<u64, u64> run_map;
bool runs_old() { static const int v = getenv("SWR_EVK_RUNS_OLD") != nullptr; return v; }
void run_add(u64 f, u64 l) {
    auto it = run_map.upper_bound(f);
    if (it != run_map.begin()) { auto pv = std::prev(it); if (pv->second + 1 >= f) { f = pv->first; if (pv->second > l) l = pv->second; it = run_map.erase(pv); } }
    while (it != run_map.end() && it->first <= l + 1) { if (it->second > l) l = it->second; it = run_map.erase(it); }
    run_map.emplace(f, l);
}
void run_del(u64 f, u64 l) {
    auto it = run_map.upper_bound(f);
    if (it != run_map.begin()) --it;
    while (it != run_map.end() && it->first <= l) {
        const u64 a = it->first, b = it->second;
        if (b < f) { ++it; continue; }
        it = run_map.erase(it);
        if (a < f) run_map.emplace(a, f - 1);
        if (b > l) { run_map.emplace(l + 1, b); break; }
    }
}
#ifndef _WIN32
int pagemap_fd = -1;
int clear_fd = -1;
// (starfox) Linux 6.7+: userfaultfd asynchronous write-protect + PAGEMAP_SCAN (what Wine uses for write watches).
// The whole guest reservation is registered once; each scan asks only about the cached runs and write-protects again
// just the pages it reports. The soft-dirty way (clear_refs "4") write-protected the whole process on every scan.
// SWR_EVK_SOFTDIRTY=1 goes back to soft-dirty
int uffd = -1;
int wp_mode = -1;   // -1 not decided, 0 soft-dirty, 1 PAGEMAP_SCAN
#endif

void ensure() {
    if (!counts) counts = static_cast<u8*>(calloc(AS_PAGES, 1));
#ifndef _WIN32
    if (pagemap_fd < 0) pagemap_fd = open("/proc/self/pagemap", O_RDONLY);
    if (wp_mode < 0) {
        wp_mode = 0;
        if (!getenv("SWR_EVK_SOFTDIRTY") && pagemap_fd >= 0) {
            uffd = static_cast<int>(syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY));
            uffdio_api api{};
            api.api = UFFD_API;
            api.features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED;
            uffdio_register reg{};
            reg.range.start = reinterpret_cast<u64>(g_mem);
            reg.range.len = AS_PAGES << PAGE_BITS;
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            if (uffd < 0) logf_(0, "edenvk: write tracking: userfaultfd unavailable (%s), using soft-dirty\n", strerror(errno));
            else if (ioctl(uffd, UFFDIO_API, &api)) logf_(0, "edenvk: write tracking: no async write-protect (%s), using soft-dirty\n", strerror(errno));
            else if (ioctl(uffd, UFFDIO_REGISTER, &reg)) logf_(0, "edenvk: write tracking: guest memory can't be registered (%s), using soft-dirty\n", strerror(errno));
            else { wp_mode = 1; logf_(1, "edenvk: write tracking: userfaultfd async write-protect + PAGEMAP_SCAN\n"); }
            if (!wp_mode && uffd >= 0) { close(uffd); uffd = -1; }
        }
    }
    if (!wp_mode && clear_fd < 0) clear_fd = open("/proc/self/clear_refs", O_WRONLY);
#endif
}
} // namespace

void edenvk_dirty_cached(u64 addr, u64 size, int delta) {
    if (!size) return;
    std::scoped_lock l{lk};
    ensure();
    if (!counts) return;
    const u64 first = addr >> PAGE_BITS, last = (addr + size - 1) >> PAGE_BITS;
    u64 nf = ~0ull, nl = 0;   // pages that just became cached
    const bool old = runs_old();
    u64 sf = 0; int sk = 0;   // current segment of pages that changed state: sk 1 = became cached, 2 = left the cache
    auto flush = [&](u64 end) { if (sk == 1) run_add(sf, end); else if (sk == 2) run_del(sf, end); sk = 0; };
    for (u64 p = first; p <= last && p < AS_PAGES; ++p) {
        const int v = counts[p] + delta;
        const u8 nv = static_cast<u8>(v < 0 ? 0 : v > 255 ? 255 : v);
        int k = 0;
        if (!counts[p] && nv) { k = 1; if (old) cached_set.insert(p); if (nf == ~0ull) nf = p; nl = p; }
        else if (counts[p] && !nv) { k = 2; if (old) cached_set.erase(p); }
        if (!old && k != sk) { if (sk) flush(p - 1); if (k) { sk = k; sf = p; } }
        counts[p] = nv;
    }
    if (!old && sk) flush((last < AS_PAGES ? last : AS_PAGES - 1));
    runs_dirty = true;
#ifndef _WIN32
    // (starfox) newly cached pages start write-protected: Eden just read them, so their old "written" state means nothing.
    // Before this, the next scan reported every newly cached page as written, and an image the GPU had produced there
    // in the meantime (Star Fox's 64^3 LUTs, baked by boot computes) was thrown away and re-uploaded from guest memory
    // (zeros). sasantos/starfox-recomp found the same ("GPU-owned after a storage write"). SWR_EVK_NO_CACHE_WP=1 = old
    static const bool off = getenv("SWR_EVK_NO_CACHE_WP") != nullptr;
    if (wp_mode == 1 && !off && nf != ~0ull) {
        static std::vector<page_region> vec(64);
        u64 start = reinterpret_cast<u64>(g_mem) + (nf << PAGE_BITS);
        const u64 end = reinterpret_cast<u64>(g_mem) + ((nl + 1) << PAGE_BITS);
        for (int guard = 0; start < end && guard < 64; ++guard) {
            pm_scan_arg a{};
            a.size = sizeof a; a.flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC; a.start = start; a.end = end;
            a.vec = reinterpret_cast<u64>(vec.data()); a.vec_len = vec.size();
            a.category_mask = PAGE_IS_WRITTEN; a.return_mask = PAGE_IS_WRITTEN;
            if (ioctl(pagemap_fd, PAGEMAP_SCAN, &a) < 0 || a.walk_end <= start || a.walk_end >= end) break;
            start = a.walk_end;
        }
    }
#endif
}

void edenvk_dirty_self(u64 addr, u64 size) {
    if (!size) return;
    std::scoped_lock l{lk};
    for (u64 p = addr >> PAGE_BITS; p <= (addr + size - 1) >> PAGE_BITS; ++p) self_pages.insert(p);
}

static void build_runs() {
    if (!runs_dirty) return;
    runs_dirty = false;
    if (!runs_old()) {
        runs_first.clear(); runs_last.clear();
        for (const auto& [f, l] : run_map) { runs_first.push_back(f); runs_last.push_back(l); }
        return;
    }
    std::vector<u64> pages(cached_set.begin(), cached_set.end());
    std::sort(pages.begin(), pages.end());
    runs_first.clear();
    runs_last.clear();
    for (u64 p : pages) {
        if (!runs_last.empty() && runs_last.back() + 1 == p) runs_last.back() = p;
        else { runs_first.push_back(p); runs_last.push_back(p); }
    }
}

static u64 now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return static_cast<u64>(t.tv_sec) * 1000000000ull + t.tv_nsec; }

void edenvk_dirty_scan(const std::function<void(PAddr, size_t)>& cb) {
    // (starfox) every scan ends with clear_refs "4", which write-protects the whole process: each thread's next write
    // to any page faults, and they all queue on the mmap lock (VM 102: threads in lock_mm_and_find_vma, ~1 FPS).
    // SWR_EVK_DIRTY_MIN_MS=N skips scans closer than N ms to the last one (writes are still caught by the next scan:
    // the soft-dirty bits stay set until cleared). SWR_EVK_DIRTY_STATS=1 logs scans and their cost every 5 s
    static int min_ms = -1, stats = 0; static u64 last = 0, n_scan = 0, n_skip = 0, t_scan = 0, t_log = 0, n_walk = 0, n_hit = 0, n_runs = 0, n_full = 0, n_late = 0;
    if (min_ms < 0) { const char* e = getenv("SWR_EVK_DIRTY_MIN_MS"); min_ms = e ? atoi(e) : 0; stats = getenv("SWR_EVK_DIRTY_STATS") != nullptr; }
    const u64 t0 = now_ns();
    if (stats && t0 - t_log > 5000000000ull) {
        if (t_log) logf_(0, "edenvk: dirty scans %llu (%llu full, skipped %llu), %.1f ms in them, last 5 s; per scan %llu pages walked in %llu runs, %llu written; %llu pages found only by a full scan\n", (unsigned long long)n_scan, (unsigned long long)n_full,
                         (unsigned long long)n_skip, t_scan / 1e6, (unsigned long long)(n_scan ? n_walk / n_scan : 0), (unsigned long long)(n_scan ? n_runs / n_scan : 0), (unsigned long long)(n_scan ? n_hit / n_scan : 0), (unsigned long long)n_late);
        t_log = t0; n_scan = n_skip = t_scan = n_walk = n_hit = n_runs = n_full = n_late = 0;
    }
    if (min_ms > 0 && t0 - last < static_cast<u64>(min_ms) * 1000000ull) { ++n_skip; return; }
    last = t0; ++n_scan;
    struct Tm { u64 t0; ~Tm() { t_scan += now_ns() - t0; } } tm_{t0};
    std::vector<std::pair<u64, u64>> out;   // page ranges written
    {
        std::scoped_lock l{lk};
        ensure();
        build_runs();
        auto emit = [&](u64 p) {
            if (self_pages.count(p)) return;
            if (!out.empty() && out.back().second == p) out.back().second = p + 1;
            else out.emplace_back(p, p + 1);
        };
#ifdef _WIN32
        if (!g_ww_ok) return;
        static std::vector<PVOID> hits(65536);
        for (size_t r = 0; r < runs_first.size(); ++r) {
            u8* base = g_mem + (runs_first[r] << PAGE_BITS);
            const SIZE_T len = (runs_last[r] - runs_first[r] + 1) << PAGE_BITS;
            for (;;) {
                ULONG_PTR n = hits.size();
                ULONG gran = 0;
                if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, base, len, hits.data(), &n, &gran)) break;
                for (ULONG_PTR i = 0; i < n; ++i) emit(static_cast<u64>(static_cast<u8*>(hits[i]) - g_mem) >> PAGE_BITS);
                if (n < hits.size()) break;
            }
        }
#else
        if (wp_mode == 1) {
            // (starfox) SWR_EVK_SCAN_THREADS=N splits the walk over N threads (default 1): each scan walks ~575k cached pages to
            // find ~30 written ones (3.3 ms on VM 102, ~80 scans a second on the GPU thread). Same result, but parallel scans
            // fight in the kernel (write-protect + TLB flushes): on VM 102, 4 threads gave +2.7% FPS for ~2 extra cores, 2 gave nothing
            static int nthr = -1;
            if (nthr < 0) { const char* e = getenv("SWR_EVK_SCAN_THREADS"); nthr = e ? atoi(e) : 1; if (nthr < 1) nthr = 1; if (nthr > 16) nthr = 16; }
            const u64 base = reinterpret_cast<u64>(g_mem);
            struct Seg { u64 start, end; };
            // (starfox) SWR_EVK_HOT_SCAN=<ms>: between full scans (at most one every <ms>), each submit walks only the "hot"
            // 256 KB blocks, where the CPU wrote during the last HOT_GENS full scans: per-frame constants, vertex streams...
            // A write to any other cached page is still found, by the next full scan (at most <ms> late). 0/unset = every
            // scan is a full scan, as before. A full scan walks ~575k pages for ~30 written ones (3.3 ms on VM 102)
            static int hot_ms = -2; static u64 last_full = 0, gen = 0; static std::map<u64, u64> hot;   // block -> gen last written
            constexpr u64 HOT_BITS = 6, HOT_GENS = 8;   // 64 pages per block
            if (hot_ms == -2) { const char* e = getenv("SWR_EVK_HOT_SCAN"); hot_ms = e ? atoi(e) : 0; if (hot_ms < 0) hot_ms = 0;
                if (hot_ms) logf_(0, "edenvk: write tracking: hot-block scans, a full scan every %d ms at most\n", hot_ms); }
            const bool full = !hot_ms || t0 - last_full >= static_cast<u64>(hot_ms) * 1000000ull;
            if (full) { last_full = t0; ++gen; if (stats) ++n_full; }
            u64 total = 0;
            std::vector<Seg> hot_segs;
            if (!full) {
                for (auto it = hot.begin(); it != hot.end();) {
                    if (it->second + HOT_GENS < gen) { it = hot.erase(it); continue; }
                    const u64 f = it->first << HOT_BITS, l = f + (1ull << HOT_BITS);
                    if (!hot_segs.empty() && hot_segs.back().end == base + (f << PAGE_BITS)) hot_segs.back().end = base + (l << PAGE_BITS);
                    else hot_segs.push_back({base + (f << PAGE_BITS), base + (l << PAGE_BITS)});
                    total += 1ull << HOT_BITS; ++it;
                }
            } else for (size_t r = 0; r < runs_first.size(); ++r) total += runs_last[r] - runs_first[r] + 1;
            const int nt = (!full || total < 16384) ? 1 : nthr;   // small walks: not worth a thread
            std::vector<std::vector<Seg>> parts(nt);
            if (!full) parts[0] = hot_segs;
            else {
                const u64 per = (total + nt - 1) / nt; int k = 0; u64 have = 0;
                for (size_t r = 0; r < runs_first.size(); ++r) {
                    u64 p = runs_first[r];
                    const u64 last = runs_last[r];
                    while (p <= last) {
                        u64 take = last - p + 1;
                        if (k < nt - 1 && have + take > per) take = per - have;
                        parts[k].push_back({base + (p << PAGE_BITS), base + ((p + take) << PAGE_BITS)});
                        p += take; have += take;
                        if (k < nt - 1 && have >= per) { ++k; have = 0; }
                    }
                }
            }
            struct Res { std::vector<std::pair<u64, u64>> hits, failed; };
            std::vector<Res> res(nt);
            auto work = [&](int k) {
                std::vector<page_region> vec(4096);
                for (const Seg& sg : parts[k]) {
                    u64 start = sg.start;
                    const u64 end = sg.end;
                    while (start < end) {
                        pm_scan_arg a{};
                        a.size = sizeof a;
                        a.flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC;
                        a.start = start;
                        a.end = end;
                        a.vec = reinterpret_cast<u64>(vec.data());
                        a.vec_len = vec.size();
                        a.category_mask = PAGE_IS_WRITTEN;
                        a.return_mask = PAGE_IS_WRITTEN;
                        const long n = ioctl(pagemap_fd, PAGEMAP_SCAN, &a);
                        if (n < 0) { res[k].failed.emplace_back(start, end); break; }
                        for (long i = 0; i < n; ++i) res[k].hits.emplace_back(vec[i].start, vec[i].end);
                        if (a.walk_end <= start || a.walk_end >= end) break;
                        start = a.walk_end;   // the vector filled up: go on from where it stopped
                    }
                }
            };
            if (stats) { n_walk += total; n_runs += full ? runs_first.size() : hot_segs.size(); }
            std::vector<std::thread> th;
            for (int k = 1; k < nt; ++k) th.emplace_back(work, k);
            work(0);
            for (auto& t : th) t.join();
            for (int k = 0; k < nt; ++k) {   // parts are in address order, so the emits stay sorted
                for (auto& [fs, fe] : res[k].failed) {   // a part that isn't registered (replaced mapping?): register it again, count it all written
                    static int said; if (said < 4) { said++; logf_(0, "edenvk: write tracking: scan of %llx-%llx failed\n", (unsigned long long)(fs - base), (unsigned long long)(fe - base)); }
                    uffdio_register reg{};
                    reg.range.start = fs; reg.range.len = fe - fs; reg.mode = UFFDIO_REGISTER_MODE_WP;
                    if (ioctl(uffd, UFFDIO_REGISTER, &reg)) {}
                }
                // hits and failed ranges of one part, merged in address order
                std::vector<std::pair<u64, u64>> all = res[k].hits;
                all.insert(all.end(), res[k].failed.begin(), res[k].failed.end());
                std::sort(all.begin(), all.end());
                for (auto& [hs, he] : all)
                    for (u64 p = (hs - base) >> PAGE_BITS; p < ((he - base) >> PAGE_BITS); ++p) {
                        if (hot_ms) {
                            if (stats && full && counts[p]) { auto hb = hot.find(p >> HOT_BITS); if (hb == hot.end() || hb->second + HOT_GENS < gen - 1) ++n_late; }
                            hot[p >> HOT_BITS] = gen;
                        }
                        if (counts[p]) emit(p);   // (a hot block can hold pages that aren't cached)
                    }
            }
            self_pages.clear();
        } else {
        if (pagemap_fd < 0 || clear_fd < 0) return;
        std::vector<u64> e;
        for (size_t r = 0; r < runs_first.size(); ++r) {
            const u64 hp0 = (reinterpret_cast<u64>(g_mem) >> PAGE_BITS) + runs_first[r];
            const u64 n = runs_last[r] - runs_first[r] + 1;
            e.resize(n);
            if (pread(pagemap_fd, e.data(), n * 8, static_cast<off_t>(hp0 * 8)) != static_cast<ssize_t>(n * 8)) continue;
            for (u64 i = 0; i < n; ++i)
                if (e[i] & (1ull << 55)) emit(runs_first[r] + i);
        }
        if (write(clear_fd, "4", 1) != 1) {}
        self_pages.clear();
        }
#endif
#ifdef _WIN32
        self_pages.clear();
#endif
    }
    if (stats) for (auto& [a, b] : out) n_hit += b - a;
    for (auto& [a, b] : out) cb(a << PAGE_BITS, (b - a) << PAGE_BITS);
}
