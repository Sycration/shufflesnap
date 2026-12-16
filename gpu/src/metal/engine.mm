// Host side of the Metal engine: the interface of ../engine.h on Apple GPUs.  Read ../engine.cu
// for the method and engine.metal for the differences.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../engine.h"
#include "types.h"

namespace {

constexpr int EMPTY = -1, MASKED = -2, MAX_PHASES = 65536;
constexpr long long CHUNK_CELLS = 1 << 25;  // cells per command buffer: the system stops long ones, and the display waits for them

struct Int2 { int x, y; };
struct MetalError : std::runtime_error { using std::runtime_error::runtime_error; };
struct OutOfMemory : MetalError { using MetalError::MetalError; };

// f(begin, end) over [0, n) in blocks, on all cores
template <class F> void parallel(long long n, F&& f, long long block = 1 << 15) {
    const long long k = (n + block - 1) / block;
    if (k <= 1) { if (n > 0) f(0LL, n); return; }
    dispatch_apply((size_t)k, DISPATCH_APPLY_AUTO, ^(size_t i) { f((long long)i * block, std::min(n, ((long long)i + 1) * block)); });
}
void copy(void* dst, const void* src, size_t bytes) {
    parallel((long long)bytes, [=](long long a, long long b) { memcpy((char*)dst + a, (const char*)src + a, b - a); }, 1 << 20);
}

Axis make_axis(int L, int s, int o, int w) {
    Axis x{};
    x.s = s, x.w = w, x.shift = (w - o % w) % w, x.q = L / s, x.r = L % s;
    x.n1 = (x.q + 1 + x.shift + w - 1) / w;
    x.n2 = x.q ? (x.q + x.shift + w - 1) / w : 0;
    x.count = x.r * x.n1 + (s - x.r) * x.n2;
    return x;
}

Perm make_perm(uint64_t n, uint64_t seed) {  // same permutation as the CUDA engine
    Perm p{};
    int bits = 2;
    while ((1ull << bits) < n) bits += 2;
    p.n = (uint)n, p.half_ = bits / 2, p.mask = (1u << p.half_) - 1;
    uint64_t z = seed;
    for (auto& k : p.key) {  // splitmix64
        z += 0x9e3779b97f4a7c15ull;
        uint64_t y = z;
        y = (y ^ (y >> 30)) * 0xbf58476d1ce4e5b9ull, y = (y ^ (y >> 27)) * 0x94d049bb133111ebull;
        k = (uint)(y ^ (y >> 31));
    }
    return p;
}

void make_tables(Tables& t) {
    memset(&t, 0, sizeof t);
    for (int n = 1; n <= 16; ++n)
        for (int k = 0; k < n; ++k) {
            t.lam[n][k] = 2 - 2 * std::cos(M_PI * k / n);
            for (int x = 0; x < n; ++x)
                t.fwd[n][k][x] = t.inv[n][x][k] = (k ? std::sqrt(2.0 / n) : std::sqrt(1.0 / n)) * std::cos(M_PI * (x + 0.5) * k / n);
        }
}

int gpu_cores() {
    int n = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) == KERN_SUCCESS) {
        for (io_object_t o; (o = IOIteratorNext(it)); IOObjectRelease(o))
            if (NSNumber* v = CFBridgingRelease(IORegistryEntryCreateCFProperty(o, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0))) n = v.intValue;
        IOObjectRelease(it);
    }
    return n;
}

struct Box { double x0, y0, x1, y1; };

}  // namespace

enum { B_XY, B_ID, B_V, B_STAMP, B_LIST, B_CTR, B_TAB, B_POINTS, B_RANK, B_LAP_P, B_LAP_Q, B_LAP_OUT, B_N };

struct ssgpu_context {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLBuffer> buf[B_N];
    int cores = 0, family = 0;

    id<MTLComputePipelineState> pipe(const std::string& name, bool count = false) {
        const std::string key = name + (count ? "+" : "");
        auto it = pipes.find(key);
        if (it != pipes.end()) return it->second;
        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        [v setConstantValue:&count type:MTLDataTypeBool atIndex:0];
        NSError* e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:@(name.c_str()) constantValues:v error:&e];
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) throw MetalError("metal: " + name + ": " + (e ? e.localizedDescription.UTF8String : "not found"));
        if (p.threadExecutionWidth != 32) throw MetalError("metal: " + name + ": the GPU does not run SIMD-groups of 32 threads");
        return pipes[key] = p;
    }
    template <class T> T* get(int k, size_t n) {
        n = std::max<size_t>(n, 1) * sizeof(T);
        if (!buf[k] || buf[k].length < n) {
            buf[k] = nil;
            if (n <= dev.maxBufferLength && dev.currentAllocatedSize + n <= dev.recommendedMaxWorkingSetSize)
                buf[k] = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            if (!buf[k]) {
                char msg[200];
                snprintf(msg, sizeof msg, "out of GPU memory: %.1f GB more needed, %.1f of %.1f GB in use", n * 1e-9, dev.currentAllocatedSize * 1e-9, dev.recommendedMaxWorkingSetSize * 1e-9);
                throw OutOfMemory(msg);
            }
        }
        return (T*)buf[k].contents;
    }
    void release() { for (auto& b : buf) b = nil; get_tables(); }
    void get_tables() { make_tables(*get<Tables>(B_TAB, 1)); }
};

static void finish(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        const std::string why = cb.error ? cb.error.localizedDescription.UTF8String : "unknown error";
        if (cb.error.code == MTLCommandBufferErrorOutOfMemory) throw OutOfMemory("out of GPU memory: " + why);
        throw MetalError("metal: " + why);
    }
}

template <class T> static Box bounds(const T* P, long long n) {
    const long long BL = 1 << 15;
    std::vector<Box> part((n + BL - 1) / BL);
    Box* out = part.data();
    std::atomic<bool> bad{false}, *pbad = &bad;
    parallel(n, [=](long long a, long long e) {
        T x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY, z = 0;
        for (long long i = a; i < e; ++i) {
            const T x = P[2 * i], y = P[2 * i + 1];
            x0 = x < x0 ? x : x0, x1 = x > x1 ? x : x1, y0 = y < y0 ? y : y0, y1 = y > y1 ? y : y1;
        }
        for (long long i = 2 * a; i < 2 * e; i += 8) {  // NaN if any value is not finite
            T s = 0;
            for (long long j = i; j < std::min(i + 8, 2 * e); ++j) s += P[j] * 0;
            z += s;
        }
        if (z != 0) *pbad = true;
        out[a / BL] = {(double)x0, (double)y0, (double)x1, (double)y1};
    }, BL);
    Box b = part[0];
    for (const Box& k : part) b = {std::min(b.x0, k.x0), std::min(b.y0, k.y0), std::max(b.x1, k.x1), std::max(b.y1, k.y1)};
    if (bad || !std::isfinite(b.x1 - b.x0) || !std::isfinite(b.y1 - b.y0)) throw std::invalid_argument("points contain NaN or infinite values");
    return b;
}

template <class T> static void run(ssgpu_context& g, const ssgpu_problem& pb, ssgpu_result& out) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    auto since = [&] { return std::chrono::duration<double>(clk::now() - t0).count(); };
    const long long N = pb.n, Q = (long long)pb.width * pb.height, M = pb.cells;
    const int w = pb.window, K = pb.n_offsets;
    if (N < 1 || N > M || M > Q || Q > 0x7fffffffll) throw std::invalid_argument("need 1 <= points <= cells <= 2^31 - 1");
    if (w != 5 && w != 8 && w != 12 && w != 16) throw std::invalid_argument("window must be 5, 8, 12 or 16");
    if ((pb.mask == nullptr) != (M == Q)) throw std::invalid_argument("mask and cell count disagree");
    const T* P = (const T*)pb.points;

    // normalization and fixed-point scale, as in ../engine.cu
    const Box b = bounds(P, N);
    const double px = pb.pitch[0], py = pb.pitch[1];
    const double cx0 = pb.cell_box[0] * px, cx1 = pb.cell_box[2] * px, cy0 = pb.cell_box[1] * py, cy1 = pb.cell_box[3] * py;
    const double ex = b.x1 - b.x0, ey = b.y1 - b.y0;
    double ax = 1, bx = 0, ay = 1, by = 0;
    if (pb.normalize == 1) {
        ax = ex > 0 ? (cx1 - cx0) / ex : 0, ay = ey > 0 ? (cy1 - cy0) / ey : 0;
        bx = ex > 0 ? cx0 - b.x0 * ax : 0.5 * (cx0 + cx1), by = ey > 0 ? cy0 - b.y0 * ay : 0.5 * (cy0 + cy1);
    } else if (pb.normalize == 2) {
        double s = INFINITY;
        if (ex > 0) s = std::min(s, (cx1 - cx0) / ex);
        if (ey > 0) s = std::min(s, (cy1 - cy0) / ey);
        if (!std::isfinite(s)) s = 1;
        ax = ay = s, bx = 0.5 * (cx0 + cx1) - 0.5 * (b.x0 + b.x1) * s, by = 0.5 * (cy0 + cy1) - 0.5 * (b.y0 + b.y1) * s;
    }
    double reach = std::max({(pb.width + w) * px * px, (pb.height + w) * py * py, 1e-300});
    for (double v : {b.x0 * ax + bx, b.x1 * ax + bx}) reach = std::max(reach, std::abs(v) * px);
    for (double v : {b.y0 * ay + by, b.y1 * ay + by}) reach = std::max(reach, std::abs(v) * py);
    const double scale = std::exp2(std::floor(std::log2(1073741823.0 / reach)));

    // device data
    Int2* xy = g.get<Int2>(B_XY, Q);
    int* ids = g.get<int>(B_ID, Q);
    float* dual = g.get<float>(B_V, Q);
    const int bw = 2 * (pb.width / w) + 2, bh = 2 * (pb.height / w) + 2;
    int* stamp = g.get<int>(B_STAMP, (size_t)bw * bh);
    g.get<int>(B_LIST, (size_t)(pb.width / w + 2) * (pb.height / w + 2));
    Counters* ctr = g.get<Counters>(B_CTR, MAX_PHASES);
    memset(stamp, 0xff, (size_t)bw * bh * sizeof(int));
    parallel(Q, [=](long long a, long long e) { memset(dual + a, 0, (e - a) * sizeof(float)); }, 1 << 18);
    int* rank = g.get<int>(B_RANK, pb.mask ? Q : 1);
    if (pb.mask) copy(rank, pb.mask, Q * sizeof(int));
    const double kx = ax * px * scale, dx = bx * px * scale, ky = ay * py * scale, dy = by * py * scale;
    Setup u{};
    u.N = (uint)N, u.Q = (uint)Q, u.masked = pb.mask != nullptr;
    if (pb.init) {
        std::vector<int> where(pb.mask ? M : 0);
        int* wh = where.data();
        parallel(Q, [=](long long a, long long e) {
            for (long long q = a; q < e; ++q) {
                const int c = rank && wh ? rank[q] : 0;
                ids[q] = c < 0 ? MASKED : EMPTY;
                if (wh && c >= 0) wh[c] = (int)q;
            }
        });
        const int32_t* init = pb.init;
        parallel(N, [=](long long a, long long e) {
            for (long long i = a; i < e; ++i) {
                const int q = wh ? wh[init[i]] : init[i];
                ids[q] = (int)i, xy[q] = {(int)std::rint(P[2 * i] * kx + dx), (int)std::rint(P[2 * i + 1] * ky + dy)};
            }
        });
    } else {
        Int2* fixed = g.get<Int2>(B_POINTS, N);
        parallel(N, [=](long long a, long long e) {
            for (long long i = a; i < e; ++i) fixed[i] = {(int)std::rint(P[2 * i] * kx + dx), (int)std::rint(P[2 * i + 1] * ky + dy)};
        });
        u.perm = make_perm(M, pb.seed);
    }
    out.setup_s = since();

    // schedule: coarse stages are enqueued blindly, the open end in batches of rounds
    id<MTLComputePipelineState> solve = g.pipe("phase_" + std::to_string(w), pb.count_steps), list = g.pipe("list_dirty"), args = g.pipe("list_args");
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<id<MTLCommandBuffer>> sent;
    long long load = 0;  // cells in the open command buffer
    auto open = [&] {
        if (enc) return;
        cb = [g.queue commandBufferWithUnretainedReferences];
        enc = [cb computeCommandEncoder];  // serial: every dispatch sees the results of those before it
        for (int k = B_XY; k <= B_TAB; ++k) [enc setBuffer:g.buf[k] offset:0 atIndex:k];
        load = 0;
    };
    auto commit = [&] {
        if (!enc) return;
        [enc endEncoding];
        [cb commit];
        sent.push_back(cb);
        enc = nil, cb = nil;
    };
    const MTLSize one = MTLSizeMake(1, 1, 1), lanes = MTLSizeMake(32, 1, 1);
    if (!pb.init) {
        open();
        [enc setComputePipelineState:g.pipe("place_random")];
        [enc setBuffer:g.buf[B_POINTS] offset:0 atIndex:2];
        [enc setBuffer:g.buf[B_RANK] offset:0 atIndex:3];
        [enc setBytes:&u length:sizeof u atIndex:7];
        [enc dispatchThreads:MTLSizeMake(Q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setBuffer:g.buf[B_V] offset:0 atIndex:2];
        [enc setBuffer:g.buf[B_STAMP] offset:0 atIndex:3];
        load += Q;
    }
    int phase = 0, stage_phases = 0;
    bool finished = true;
    auto launch = [&](int s, int r, int k) {
        const int32_t* st = pb.stages + 4 * s;
        Phase ph{};
        ph.x = make_axis(pb.width, st[0], pb.offsets[2 * k], w), ph.y = make_axis(pb.height, st[1], pb.offsets[2 * k + 1], w);
        ph.W = pb.width, ph.H = pb.height, ph.index = phase;
        ph.start = phase == 0 && !pb.init ? QUANTILE : pb.start_kind == 1 ? QUANTILE : POISSON;
        if (pb.start_kind == 2 && stage_phases > 0) ph.start = STITCH;
        ++stage_phases;
        ph.keep = pb.start_kind == 2;
        ph.track = st[0] == 1 && st[1] == 1 && pb.skip_clean, ph.listed = ph.track && r > 0;
        ph.c2x = std::llrint(px * px * scale), ph.c2y = std::llrint(py * py * scale);
        ph.total = ph.x.count * ph.y.count, ph.since = phase - K;
        ctr[phase] = {};
        if (pb.phase_times) commit();
        const size_t before = sent.size();
        if (ph.listed) {
            open();
            [enc setBytes:&ph length:sizeof ph atIndex:7];
            [enc setComputePipelineState:list];
            [enc dispatchThreads:MTLSizeMake(ph.total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:args];
            [enc dispatchThreads:one threadsPerThreadgroup:one];
            [enc setComputePipelineState:solve];
            [enc dispatchThreadgroupsWithIndirectBuffer:g.buf[B_CTR] indirectBufferOffset:phase * sizeof(Counters) + offsetof(Counters, args) threadsPerThreadgroup:lanes];
            load += Q / 16;
        } else {
            const long long step = CHUNK_CELLS / (w * w);
            for (long long a = 0; a < ph.total; a += step) {
                const long long n = std::min<long long>(step, ph.total - a);
                if (load && load + n * w * w > CHUNK_CELLS) commit();
                open();
                ph.first = (int)a;
                [enc setBytes:&ph length:sizeof ph atIndex:7];
                [enc setComputePipelineState:solve];
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:lanes];
                load += n * w * w;
            }
        }
        if (pb.phase_times) {
            commit();
            double sec = 0;
            for (size_t i = before; i < sent.size(); ++i) finish(sent[i]), sec += sent[i].GPUEndTime - sent[i].GPUStartTime;
            if (phase < pb.max_trace) pb.phase_times[phase] = sec;
        }
        if (phase < pb.max_trace && pb.trace) {
            int32_t* tr = pb.trace + 8 * phase;
            tr[0] = s, tr[1] = r, tr[2] = k, tr[3] = st[0], tr[4] = st[1];
        }
        ++phase;
    };
    // the tilings a stage runs in a round of fixed length
    auto runs = [&](int s, int k) {
        const int32_t* st = pb.stages + 4 * s;
        if (const int tilings = st[3] >> 1) return (bool)(tilings >> k & 1);
        return k == 0 || !(pb.width <= w * st[0] && pb.height <= w * st[1] && pb.offsets[0] % w == 0 && pb.offsets[1] % w == 0);
    };
    auto wait_all = [&] { for (id<MTLCommandBuffer> c : sent) finish(c); sent.clear(); };
    try {
        for (int s = 0; s < pb.n_stages; ++s) {
            stage_phases = 0;
            const int maxr = pb.stages[4 * s + 2];
            if (!(pb.stages[4 * s + 3] & 1)) {
                for (int r = 0; r < maxr; ++r) for (int k = 0; k < K; ++k) if (runs(s, k)) launch(s, r, k);
                continue;
            }
            // Rounds after the first one without moves change nothing and, with the dirty list, cost next
            // to nothing: send several at a time, and count phases up to that round.
            const bool cheap = pb.skip_clean && pb.stages[4 * s] == 1 && pb.stages[4 * s + 1] == 1;
            int batch = pb.phase_times || !cheap ? 1 : 4;
            const int first = phase;
            int issued = 0, checked = 0;
            for (bool done = false; !done;) {
                for (int r = 0; r < batch && (maxr < 0 || issued < maxr) && phase + K <= MAX_PHASES; ++r, ++issued)
                    for (int k = 0; k < K; ++k) launch(s, issued, k);
                commit();
                wait_all();
                if (checked == issued) { finished = maxr >= 0 && issued == maxr; break; }
                while (checked < issued && !done) {
                    unsigned long long mv = 0;
                    for (int k = 0; k < K; ++k) mv += ctr[first + checked * K + k].moved;
                    ++checked, done = mv == 0;
                }
                if (maxr >= 0 && issued == maxr) done = true;
                if (cheap && !pb.phase_times) batch = std::min(batch * 2, 64);
            }
            phase = first + checked * K;
        }
        commit();
        wait_all();
    } catch (...) {
        if (enc) [enc endEncoding];
        for (id<MTLCommandBuffer> c : sent) [c waitUntilCompleted];
        throw;
    }
    out.solve_s = since() - out.setup_s;

    // assignment and its cost in double precision from the original coordinates
    const long long BL = 1 << 15;
    std::vector<double> part((Q + BL - 1) / BL);
    double* sums = part.data();
    int32_t* cell = pb.out_cell;
    const int32_t* mask = pb.mask;
    const int W = pb.width;
    parallel(Q, [=](long long a, long long e) {
        double sum = 0;
        long long y = a / W, x = a - y * W;
        for (long long q = a; q < e; ++q) {
            const int i = ids[q];
            if (i >= 0) {
                cell[i] = mask ? mask[q] : (int)q;
                const double ux = P[2ll * i] * ax + bx - px * x, uy = P[2ll * i + 1] * ay + by - py * y;
                sum += ux * ux + uy * uy;
            }
            if (++x == W) x = 0, ++y;
        }
        sums[a / BL] = sum;
    }, BL);
    out.cost = 0;
    for (double s : part) out.cost += s;
    out.phases = phase, out.finished = finished, out.solved = out.moved = 0;
    for (int k = 0; k < phase; ++k) {
        out.solved += ctr[k].solved, out.moved += ctr[k].moved;
        if (pb.trace && k < pb.max_trace) {
            int32_t* tr = pb.trace + 8 * k;
            tr[5] = (int)ctr[k].solved, tr[6] = (int)ctr[k].improved, tr[7] = (int)ctr[k].moved;
            if (pb.steps) pb.steps[k] = ctr[k].steps;
        }
    }
    out.map[0] = ax, out.map[1] = bx, out.map[2] = ay, out.map[3] = by;
    out.total_s = since();
}

static ssgpu_context* the_context = nullptr;  // ssgpu_lap has no context argument

extern "C" {
ssgpu_context* ssgpu_create(char* err, int errlen) {
    @autoreleasepool {
        auto* g = new ssgpu_context;
        try {
            g->dev = MTLCreateSystemDefaultDevice();
            if (!g->dev) throw MetalError("no Metal device");
            for (int f = 1; f <= 20; ++f) if ([g->dev supportsFamily:(MTLGPUFamily)(1000 + f)]) g->family = f;
            if (g->family < 7) throw MetalError(std::string(g->dev.name.UTF8String) + " is not supported: an Apple silicon GPU (M1 or newer) is needed");
            g->queue = [g->dev newCommandQueueWithMaxCommandBufferCount:1024];
            unsigned long size = 0;
            const uint8_t* code = getsectiondata(&_mh_dylib_header, "__DATA", "__ssgpu_metal", &size);
            if (!code) throw MetalError("the library has no kernels");
            NSError* e = nil;
            if (size > 4 && !memcmp(code, "MTLB", 4)) {
                g->lib = [g->dev newLibraryWithData:dispatch_data_create(code, size, nil, ^{}) error:&e];
            } else {  // built without Apple's Metal compiler: the source
                MTLCompileOptions* o = [MTLCompileOptions new];
                o.languageVersion = MTLLanguageVersion3_0;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                o.fastMathEnabled = NO;
#pragma clang diagnostic pop
                g->lib = [g->dev newLibraryWithSource:[[NSString alloc] initWithBytes:code length:size encoding:NSUTF8StringEncoding] options:o error:&e];
            }
            if (!g->lib) throw MetalError(std::string("metal: ") + e.localizedDescription.UTF8String);
            g->cores = gpu_cores();
            g->get_tables();
            return the_context = g;
        } catch (const std::exception& e) {
            snprintf(err, errlen, "%s", e.what());
            delete g;
            return nullptr;
        }
    }
}
void ssgpu_destroy(ssgpu_context* g) { if (the_context == g) the_context = nullptr; delete g; }
void ssgpu_release(ssgpu_context* g) { @autoreleasepool { g->release(); } }
void ssgpu_info(const ssgpu_context* g, char* name, int len, int32_t* major, int32_t* minor, int32_t* arch, int32_t* sms, int64_t* memory) {
    snprintf(name, len, "%s", g->dev.name.UTF8String);
    *major = g->family, *minor = *arch = 0, *sms = g->cores, *memory = (int64_t)g->dev.recommendedMaxWorkingSetSize;
}
int ssgpu_solve(ssgpu_context* g, const ssgpu_problem* pb, ssgpu_result* out, char* err, int errlen) {
    @autoreleasepool {
        auto solve = [&] {
            if (pb->points_on_device || pb->out_on_device) throw std::invalid_argument("device arrays are not supported on Apple GPUs");
            if (pb->is_float32) run<float>(*g, *pb, *out);
            else run<double>(*g, *pb, *out);
        };
        try {
            try {
                solve();
            } catch (const OutOfMemory&) {  // maybe only because of buffers kept from other problem sizes
                g->release();
                try { solve(); } catch (...) { g->release(); throw; }
            }
            return 0;
        } catch (const std::invalid_argument& e) {
            snprintf(err, errlen, "%s", e.what());
            return 2;
        } catch (const std::exception& e) {
            snprintf(err, errlen, "%s", e.what());
            return 1;
        }
    }
}
int ssgpu_lap(const float* P, const float* Q, int64_t batch, int32_t n, int32_t window, int32_t ordered_start, int32_t one_q,
              int32_t p_on_device, int32_t q_on_device, int32_t* out, int32_t out_on_device, double* gpu_seconds, char* err, int errlen) {
    @autoreleasepool {
        try {
            ssgpu_context& g = *the_context;
            if (p_on_device || q_on_device || out_on_device) throw std::invalid_argument("device arrays are not supported on Apple GPUs");
            if (batch > 0xffffffffll) throw std::invalid_argument("too many problems");
            if (window != 0 && window != 5 && window != 8 && window != 12 && window != 16) throw std::invalid_argument("window must be 5, 8, 12 or 16");
            if (n > 256) throw std::invalid_argument("at most 256 points per problem");
            const size_t np = (size_t)batch * n;
            copy(g.get<float>(B_LAP_P, 2 * np), P, 2 * np * sizeof(float));
            if (!window) copy(g.get<float>(B_LAP_Q, 2 * (one_q ? n : np)), Q, 2 * (one_q ? n : np) * sizeof(float));
            int* dO = g.get<int>(B_LAP_OUT, np);
            const std::string name = window ? "grid_" + std::to_string(window) : "points_" + std::to_string(n <= 32 ? 1 : n <= 64 ? 2 : n <= 128 ? 4 : 8);
            id<MTLComputePipelineState> pipe = g.pipe(name);
            Batch u{(uint)batch, (uint)n, (uint)one_q, 0, ordered_start ? POISSON : QUANTILE};
            std::vector<id<MTLCommandBuffer>> sent;
            const int64_t step = std::max<int64_t>(1, (1 << 24) / n);
            for (int64_t a = 0; a < batch; a += step) {
                id<MTLCommandBuffer> cb = [g.queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipe];
                [enc setBuffer:g.buf[B_LAP_P] offset:0 atIndex:0];
                if (!window) [enc setBuffer:g.buf[B_LAP_Q] offset:0 atIndex:1];
                [enc setBuffer:g.buf[B_LAP_OUT] offset:0 atIndex:2];
                if (window) [enc setBuffer:g.buf[B_TAB] offset:0 atIndex:6];
                u.first = (uint)a;
                [enc setBytes:&u length:sizeof u atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(std::min(step, batch - a), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                sent.push_back(cb);
            }
            double sec = 0;
            for (id<MTLCommandBuffer> c : sent) finish(c), sec += c.GPUEndTime - c.GPUStartTime;
            if (gpu_seconds) *gpu_seconds = sec;
            copy(out, dO, np * sizeof(int));
            return 0;
        } catch (const std::invalid_argument& e) {
            snprintf(err, errlen, "%s", e.what());
            return 2;
        } catch (const std::exception& e) {
            snprintf(err, errlen, "%s", e.what());
            return 1;
        }
    }
}
}
