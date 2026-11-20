# (starfox) a64.py's inline AdvSIMD templates (fast_simd / fast_simd2 / fast_ldst1) against swr_simd, the hand-written
# interpreter they replace: the same random state (special floats included) through both, every register, FPSR and
# memory compared. Usage: python3 -I simd_diff.py <repo root> <out dir> [words file: one hex word per line] [fuzz count]
import sys, random, importlib.util, os, subprocess
root, out = sys.argv[1], sys.argv[2]
sp = importlib.util.spec_from_file_location('a64', os.path.join(root, 'a64.py')); a = importlib.util.module_from_spec(sp); sp.loader.exec_module(a)
words = []
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    words = [int(l.split()[0], 16) for l in open(sys.argv[3]) if l.strip()]
nfuzz = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
random.seed(7)
def fast(w):
    c = a.emit_static(w, 0x1000)
    return c if isinstance(c, str) and 'swr_simd' not in c else None
cases = {}
for w in words:
    c = fast(w)
    if c: cases[w] = c
game = len(cases)
tries = 0
while len(cases) < game + nfuzz and tries < 3000000:
    tries += 1
    r_ = random.random()
    if r_ < 0.1: w = (random.getrandbits(32) & 0xFFE0FFFF & ~0x001E0000) | 0x5E000400 | (random.getrandbits(5) << 16)   # scalar DUP
    elif r_ < 0.3: w = (random.getrandbits(32) & 0x21FFFFFF) | 0x5E000000      # 0 1 x 1 111 x ...: scalar SIMD
    elif r_ < 0.7: w = (random.getrandbits(32) & ~0xF1000000) | 0x0E000000    # 0 x x 0 111 x ...: SIMD data processing
    elif r_ < 0.85: w = (random.getrandbits(32) & ~0xBF000000) | 0x0D000000   # single-structure ld/st
    else: w = (random.getrandbits(32) & 0x40DFFFFF) | 0x0C000000               # multiple-structure ld/st
    if w in cases: continue
    c = fast(w)
    if c: cases[w] = c
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'cases.c'), 'w') as f:
    f.write('#include "cpu.h"\n')
    ws = sorted(cases)
    for i, w in enumerate(ws): f.write('static void g%d(CPU* c, u8* M){ (void)M; %s }\n' % (i, cases[w]))
    f.write('typedef void (*G)(CPU*,u8*);\nG GF[]={%s};\nu32 GW[]={%s};\nint NG=%d;\n' % (','.join('g%d' % i for i in range(len(ws))), ','.join('0x%08xu' % w for w in ws), len(ws)))
print('%d game words with a template, %d fuzz cases (%d tries)' % (game, len(cases) - game, tries))
