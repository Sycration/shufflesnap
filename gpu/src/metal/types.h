// Structures shared by the Metal kernels and the host (engine.mm).
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#define SS_LONG int64_t
#else
#define SS_LONG long
#endif

enum Start { POISSON, QUANTILE, STITCH };

// One tiling of the lattice along one axis, see Axis in ../engine.cu
struct Axis { int s, shift, w, r, q, n1, n2, count; };

struct Phase {
    Axis x, y;
    int W, H;            // lattice
    int index;           // global phase number
    int start, keep;     // Start; store duals for the next phase
    int listed, track;   // take windows from the dirty list; record changed blocks
    int first;           // first window of this dispatch
    int total;           // windows of the phase (not listed)
    int since;           // listed: windows with a block that changed after this phase
    SS_LONG c2x, c2y;    // pitch^2 in fixed point
};

struct Counters { uint count, moved, solved, improved, steps; uint args[3]; };

struct Perm { uint n, half_, mask, key[6]; };

struct Setup { Perm perm; uint N, Q, masked; };

struct Tables { float fwd[17][16][16], inv[17][16][16], lam[17][16]; };

struct Batch { uint batch, n, one_q, first; int start; };
