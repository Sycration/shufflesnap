// C interface of the GPU ShuffleSnap engine (see engine.cu).  The int functions return 0, 2 for an
// invalid argument or 1 for any other failure, with the message in err.
#pragma once
#include <stdint.h>
#pragma GCC visibility push(default)
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const void* points;        // (n, 2) float64 or float32
    int32_t is_float32, points_on_device;
    int64_t n, cells;          // points, usable cells
    int32_t width, height;     // lattice
    const int32_t* mask;       // (height, width) host: rank of usable cells in row-major order, -1 = masked; NULL if all usable
    double pitch[2];
    double cell_box[4];        // lattice coordinates x0, y0, x1, y1 of the usable cells' bounding box
    int32_t normalize;         // 0 none, 1 bbox, 2 fit
    const int32_t* init;       // (n) host: starting cell of every point, or NULL for a seeded random start
    uint64_t seed;
    int32_t window;
    int32_t n_stages; const int32_t* stages;    // (n_stages, 4): sx, sy, max rounds (< 0: unlimited), stop when nothing moves
    int32_t n_offsets; const int32_t* offsets;  // (n_offsets, 2)
    int32_t skip_clean, start_kind, count_steps;
    int32_t default_offsets;   // offsets are (0,0), (0,h), (h,0), (h,h) with h = window / 2
    int32_t barriers;          // 0: pick the faster mode, 1: one launch per phase, 2: one dataflow launch (same result)
    int32_t* out_cell; int32_t out_on_device;   // (n)
    int32_t max_trace; int32_t* trace;          // (max_trace, 8): stage, round, offset, sx, sy, solved, improved, moved; or NULL
    double* phase_times; int64_t* steps;        // (max_trace) or NULL; asking for times serializes the phases
} ssgpu_problem;
typedef struct {
    double cost, setup_s, solve_s, total_s, map[4];
    int64_t solved, moved;
    int32_t phases, finished;
} ssgpu_result;
typedef struct ssgpu_context ssgpu_context;
ssgpu_context* ssgpu_create(char* err, int errlen);
void ssgpu_destroy(ssgpu_context*);
void ssgpu_release(ssgpu_context*);  // free the buffers kept between calls
void ssgpu_info(const ssgpu_context*, char* name, int len, int32_t* major, int32_t* minor, int32_t* arch, int32_t* sms, int64_t* memory);
int ssgpu_solve(ssgpu_context*, const ssgpu_problem*, ssgpu_result*, char* err, int errlen);
// Batches of small assignments (lap_batch.cu).  P: (batch, n, 2).  window > 0: targets are the cells of a
// window x window grid; otherwise Q: (batch, n, 2), or (n, 2) if one_q.  out: (batch, n), target of every point.
int ssgpu_lap(const float* P, const float* Q, int64_t batch, int32_t n, int32_t window, int32_t ordered_start, int32_t one_q,
              int32_t p_on_device, int32_t q_on_device, int32_t* out, int32_t out_on_device, double* gpu_seconds, char* err, int errlen);
#ifdef __cplusplus
}
#endif
#pragma GCC visibility pop
