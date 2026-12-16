// Batches of small exact assignments on squared Euclidean cost, outside ShuffleSnap:
// points to the cells of a W x W window (lap_core.cuh) or to arbitrary points (lap_points.cuh).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include "engine.h"
#include "lap_core.cuh"
#include "lap_points.cuh"
#include "lap_tables.hpp"

using namespace sslap;
namespace {
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("cuda: " #x ": ") + cudaGetErrorString(e_)); } while (0)

// min / max of floats through the integer warp reductions
SS_INL int ordered(float f) { const int k = __float_as_int(f); return k ^ ((k >> 31) & 0x7fffffff); }
SS_INL float unordered(int k) { return __int_as_float(k ^ ((k >> 31) & 0x7fffffff)); }
template <int C> SS_INL void range(const float (&v)[C], const bool (&in)[C], float& lo, float& hi) {
    int a = 0x7fffffff, b = 0x80000000;
    unroll<C>([&](auto c) { if (in[c]) a = min(a, ordered(v[c])), b = max(b, ordered(v[c])); });
    lo = unordered(rmin(a)), hi = unordered(rmax(b));
}
SS_INL long long next(unsigned long long* head) {
    unsigned long long i = 0;
    if (laneid() == 0) i = atomicAdd(head, 1ull);
    return (long long)bcast(i, 0);
}

template <int W>
__global__ void grid_kernel(const float2* P, int* out, const Tables* tab, unsigned long long* head, long long batch, Start start) {
    using D = Dim<W>;
    __shared__ Shared<W> sm[4];
    Lap<W, false> L;
    L.init(&sm[threadIdx.x >> 5], tab);
    for (long long i; (i = next(head)) < batch;) {
        float px[D::C], py[D::C];
        bool in[D::C];
        EACH(c)
            in[c] = L.col(c) < D::N, px[c] = py[c] = 0;
            if (in[c]) { const float2 p = P[i * D::N + L.col(c)]; px[c] = p.x, py[c] = p.y; }
        END
        float x0, x1, y0, y1;
        range(px, in, x0, x1), range(py, in, y0, y1);
        const float sc = D::Bmax / fmaxf(fmaxf(x1 - x0, y1 - y0), 1e-30f);
        EACH(c)
            L.gx[c] = in[c] ? -(min(__float2int_rn((px[c] - x0) * sc), D::Bmax) << D::SH) : 0;
            L.gy[c] = in[c] ? -(min(__float2int_rn((py[c] - y0) * sc), D::Bmax) << D::SH) : 0;
            L.act[c] = in[c];
        END
        L.solve(start);
        EACH(c) if (in[c]) out[i * D::N + L.id[c]] = L.col(c); END
    }
}

template <int C>
__global__ void points_kernel(const float2* P, const float2* Q, bool one_q, int* out, unsigned long long* head, long long batch, int n) {
    __shared__ SharedPts<C> sm[4];
    LapPts<C> L;
    L.init(&sm[threadIdx.x >> 5], n);
    for (long long i; (i = next(head)) < batch;) {
        unroll<C>([&](auto c) {
            L.gx[c] = L.gy[c] = L.qx[c] = L.qy[c] = 0;
            if (L.act[c]) {
                const float2 p = P[i * n + L.col(c)], q = Q[(one_q ? 0 : i * n) + L.col(c)];
                L.gx[c] = p.x, L.gy[c] = p.y, L.qx[c] = q.x, L.qy[c] = q.y;
            }
        });
        // center both sets and scale so that |c| <= 2^CB
        float a0, a1, b0, b1, u0, u1, v0, v1;
        range(L.gx, L.act, a0, a1), range(L.gy, L.act, b0, b1), range(L.qx, L.act, u0, u1), range(L.qy, L.act, v0, v1);
        const float pe = fmaxf(fmaxf(a1 - a0, b1 - b0), 1e-30f), qe = fmaxf(fmaxf(u1 - u0, v1 - v0), 1e-30f);
        const float ip = 1.f / pe, iq = 1.f / qe;  // to [-1/2, 1/2]
        const float top = 0.25f * ((a1 - a0) * ip * ((u1 - u0) * iq) + (b1 - b0) * ip * ((v1 - v0) * iq));
        const float sc = -ip * ((1 << LapPts<C>::CB) - 2) / fmaxf(top, 1e-12f);
        const float am = 0.5f * (a0 + a1), bm = 0.5f * (b0 + b1), um = 0.5f * (u0 + u1), vm = 0.5f * (v0 + v1);
        unroll<C>([&](auto c) {
            if (L.act[c]) L.gx[c] = (L.gx[c] - am) * sc, L.gy[c] = (L.gy[c] - bm) * sc, L.qx[c] = (L.qx[c] - um) * iq, L.qy[c] = (L.qy[c] - vm) * iq;
        });
        L.solve();
        unroll<C>([&](auto c) { if (L.act[c]) out[i * n + L.id[c]] = L.col(c); });
    }
}

struct Pool {  // grows, never shrinks
    void* p[4] = {}; size_t size[4] = {};
    void* get(int k, size_t bytes) {
        if (size[k] < bytes) { if (p[k]) cudaFree(p[k]); p[k] = nullptr, size[k] = 0; CK(cudaMalloc(&p[k], bytes)); size[k] = bytes; }
        return p[k];
    }
} pool;
}  // namespace

void lap_release() {
    for (int k = 0; k < 4; ++k) { if (pool.p[k]) cudaFree(pool.p[k]); pool.p[k] = nullptr, pool.size[k] = 0; }
}

extern "C" int ssgpu_lap(const float* P, const float* Q, int64_t batch, int32_t n, int32_t window, int32_t ordered_start, int32_t one_q,
                         int32_t p_on_device, int32_t q_on_device, int32_t* out, int32_t out_on_device, double* gpu_seconds, char* err, int errlen) {
    try {
        cudaGetLastError();  // not this call's
        static int sms = 0;
        static Tables* tab = nullptr;
        if (!tab) {
            const Tables t = make_tables();
            CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
            Tables* p; CK(cudaMalloc(&p, sizeof t)); CK(cudaMemcpy(p, &t, sizeof t, cudaMemcpyHostToDevice));
            tab = p;
        }
        if (p_on_device || q_on_device || out_on_device) CK(cudaDeviceSynchronize());  // the caller may still be writing them
        const size_t np = (size_t)batch * n;
        auto input = [&](const float* a, size_t count, bool dev, int slot) {
            if (dev || !a) return (const float2*)a;
            void* d = pool.get(slot, count * sizeof(float2));
            CK(cudaMemcpy(d, a, count * sizeof(float2), cudaMemcpyHostToDevice));
            return (const float2*)d;
        };
        const float2* dP = input(P, np, p_on_device, 0), * dQ = input(Q, one_q ? n : np, q_on_device, 1);
        int* dO = out_on_device ? out : (int*)pool.get(2, np * sizeof(int));
        auto* head = (unsigned long long*)pool.get(3, 8);
        CK(cudaMemset(head, 0, 8));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int size = window ? window * window : n;
        const int blocks = (int)std::clamp<int64_t>((batch + 3) / 4, 1, (int64_t)sms * (size <= 64 ? 8 : size <= 144 ? 4 : 2));
        CK(cudaEventRecord(e0));
        const Start st = ordered_start ? POISSON : QUANTILE;
        switch (window) {
            case 0:
                if (n <= 32) points_kernel<1><<<blocks, 128>>>(dP, dQ, one_q, dO, head, batch, n);
                else if (n <= 64) points_kernel<2><<<blocks, 128>>>(dP, dQ, one_q, dO, head, batch, n);
                else if (n <= 128) points_kernel<4><<<blocks, 128>>>(dP, dQ, one_q, dO, head, batch, n);
                else if (n <= 256) points_kernel<8><<<blocks, 128>>>(dP, dQ, one_q, dO, head, batch, n);
                else throw std::invalid_argument("at most 256 points per problem");
                break;
            case 5: grid_kernel<5><<<blocks, 128>>>(dP, dO, tab, head, batch, st); break;
            case 8: grid_kernel<8><<<blocks, 128>>>(dP, dO, tab, head, batch, st); break;
            case 12: grid_kernel<12><<<blocks, 128>>>(dP, dO, tab, head, batch, st); break;
            case 16: grid_kernel<16><<<blocks, 128>>>(dP, dO, tab, head, batch, st); break;
            default: throw std::invalid_argument("window must be 5, 8, 12 or 16");
        }
        CK(cudaGetLastError());
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (gpu_seconds) *gpu_seconds = ms * 1e-3;
        cudaEventDestroy(e0), cudaEventDestroy(e1);
        if (!out_on_device) CK(cudaMemcpy(out, dO, np * sizeof(int), cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::invalid_argument& e) {
        snprintf(err, errlen, "%s", e.what());
        return 2;
    } catch (const std::exception& e) {
        snprintf(err, errlen, "%s", e.what());
        return 1;
    }
}
