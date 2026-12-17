/* C interface of ShuffleSnap (libshufflesnap): point-to-grid assignment by strided windowed exact
 * reassignment, the certified exact solver, and the GPU engine.
 *
 * Status codes: the int functions return 0 on success, or
 *   -1 invalid argument, -2 internal error, -3 null pointer, -4 no usable GPU or a GPU failure,
 *   -5 out of GPU memory;
 * ss_last_error() then has the message (per thread, valid until the next failure).
 *
 * Arrays are row-major; "(n, 2)" means 2 n values.  Pointers must be valid for the stated lengths
 * during the call.  Pointers returned into a handle stay valid while the handle lives.  Output
 * vectors (SsVecF64, SsVecI32) are read with ss_vec_* and released with ss_vec_*_free.
 *
 * Codes:
 *   preset     0 fast, 1 balanced, 2 quality
 *   normalize  0 bbox, 1 fit, 2 none
 *   init       0 random, 1 bisect, 2 rowsort, 3 explicit
 *   schedule   0 geometric, 1 halving, 2 flat, 3 custom
 *   partial    0 center, 1 start, 2 free
 *   solver     0 Hungarian, 1 Jonker-Volgenant, 2 greedy Hungarian, 3 auction, 4 geometric
 *   device     0 auto, 1 gpu, 2 cpu
 * Optional numbers are NaN (floating point) or negative (integers) when absent. */
#ifndef SHUFFLESNAP_H
#define SHUFFLESNAP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* ss_last_error(void);

/* ---- output vectors ------------------------------------------------------------------- */
typedef struct SsVecF64 SsVecF64;
typedef struct SsVecI32 SsVecI32;
size_t ss_vec_f64_len(const SsVecF64*);
const double* ss_vec_f64_data(const SsVecF64*);
void ss_vec_f64_free(SsVecF64*);
size_t ss_vec_i32_len(const SsVecI32*);
const int32_t* ss_vec_i32_data(const SsVecI32*);
void ss_vec_i32_free(SsVecI32*);

/* ---- grids ----------------------------------------------------------------------------- */
typedef struct SsGrid SsGrid;
int ss_grid_new(const uint8_t* mask, size_t w, size_t h, double pitch_x, double pitch_y, SsGrid** out);
int ss_grid_rectangle(size_t w, size_t h, double pitch_x, double pitch_y, SsGrid** out);
int ss_grid_for_count(size_t n, double aspect, int32_t partial, double pitch_x, double pitch_y, SsGrid** out);
int ss_grid_disk(size_t n, double pitch_x, double pitch_y, SsGrid** out);
/* image (h0, w0, channels), dark = inside; exactly n cells */
int ss_grid_from_image(const double* image, size_t h0, size_t w0, size_t channels, size_t n, double threshold,
                       int32_t invert, double pitch_x, double pitch_y, SsGrid** out);
void ss_grid_free(SsGrid*);
/* any output may be NULL; pitch: 2 values */
int ss_grid_shape(const SsGrid*, size_t* w, size_t* h, size_t* n_cells, double* pitch);
int ss_grid_mask(const SsGrid*, uint8_t* out /* w h */);
const int32_t* ss_grid_index(const SsGrid*);   /* (h, w): cell id, -1 where unusable */
const int32_t* ss_grid_lattice(const SsGrid*); /* (n_cells, 2): column, row */
const double* ss_grid_centers(const SsGrid*);  /* (n_cells, 2) */
int ss_grid_xy(const SsGrid*, const int32_t* cell, size_t k, int32_t* out /* 2 k */);

/* ---- schedule, normalization, start ---------------------------------------------------- */
int ss_preset(int32_t preset, size_t* window, double* ratio);
/* rows of 4: sx, sy, max_rounds, stop_when_no_moves; stages/n_stages for schedule 3 */
int ss_build_schedule(size_t w, size_t h, size_t window, int32_t schedule, const int32_t* stages, size_t n_stages,
                      int64_t start_stride, int32_t rounds_per_stride, int32_t final_rounds, double ratio,
                      SsVecI32** out);
int ss_default_offsets(size_t window, SsVecI32** out); /* rows of 2 */
int ss_normalize_points(const double* p, size_t n, const SsGrid*, int32_t normalize, SsVecF64** out);
/* cells: n starting cells for init 3 */
int ss_initial_assignment(const double* p_normalized, size_t n, const SsGrid*, int32_t init, const int32_t* cells,
                          uint64_t seed, SsVecI32** out);
/* in place on pos; offsets NULL: the default ones; trace: rows of 11 */
int ss_grid_run_schedule(const double* p_normalized, size_t n, const SsGrid*, int32_t* pos, const int32_t* stages,
                         size_t n_stages, size_t window, const int32_t* offsets, size_t n_offsets, double time_budget,
                         size_t threads, double tol_rel, int32_t skip_clean, int32_t solver, SsVecF64** trace,
                         int32_t* finished);

/* ---- assign ---------------------------------------------------------------------------- */
typedef struct {
    int32_t preset;
    int32_t normalize;
    int32_t init;
    const int32_t* init_cells; /* n, for init 3 */
    uint64_t seed;
    int32_t window;            /* 0: the preset's */
    int32_t schedule;
    const int32_t* stages;     /* rows of 4, for schedule 3 */
    size_t n_stages;
    double ratio;              /* NaN: the preset's */
    int32_t start_stride;      /* < 1: none */
    int32_t rounds_per_stride;
    int32_t final_rounds;      /* < 0: until a round moves nothing */
    const int32_t* offsets;    /* rows of 2; NULL: the default tilings */
    size_t n_offsets;
    double time_budget;        /* NaN: none */
    int32_t threads;           /* 0: all cores, or $OMP_NUM_THREADS */
    int32_t skip_clean;
    double tol_rel;
    int32_t snapshots;
    int32_t solver;
    int32_t exact;
    double exact_time_limit;   /* NaN: none */
    int32_t device;
} SsOptions;
void ss_options_default(SsOptions*);

typedef struct SsResult SsResult;
/* grid NULL: a near-square grid of exactly n cells; options NULL: the defaults */
int ss_assign(const double* p, size_t n, const SsGrid* grid, const SsOptions* options, SsResult** out);
void ss_result_free(SsResult*);
const int32_t* ss_result_cell(const SsResult*, size_t* n);
const double* ss_result_points(const SsResult*, size_t* n); /* the normalized points, (n, 2) */
int ss_result_grid(const SsResult*, SsGrid** out);           /* a new handle */
int ss_result_summary(const SsResult*, double* cost, int32_t* finished, size_t* window, int32_t* device);
int ss_result_timings(const SsResult*, double* out /* normalize, init, solve, exact, total */);
const double* ss_result_trace(const SsResult*, size_t* rows); /* rows of 11; empty on the GPU */
const int32_t* ss_result_stages(const SsResult*, size_t* rows); /* rows of 4 */
size_t ss_result_n_snapshots(const SsResult*);
const int32_t* ss_result_snapshot(const SsResult*, size_t i, const char** name, size_t* n);
/* 1 if the exact phase did not run */
int ss_result_bound(const SsResult*, double* lower_bound, double* gap, int32_t* certified);
const char* ss_result_gpu(const SsResult*, int64_t* phases, int64_t* windows_solved); /* "" on the CPU */
const char* ss_result_fallback(const SsResult*); /* why the GPU was not used under device 0, or "" */
/* with exact: cost before the exact phase, its tolerance, its rounds; 1 if it did not run.
   ss_result_exact_round is declared below SsRoundStats. */
int ss_result_exact_info(const SsResult*, double* shufflesnap_cost, double* tolerance, size_t* n_rounds);

/* ---- the certified exact solver -------------------------------------------------------- */
typedef struct {
    size_t k;
    int32_t radius;
    size_t max_viol;
    size_t max_rounds;
    double rel_gap;
    size_t threads;
    size_t block;
    int32_t verbose;
    double time_limit; /* NaN: none */
    int32_t expand;
} SsExactOptions;
void ss_exact_options_default(SsExactOptions*);

typedef struct {
    size_t round;
    const char* step;
    int64_t edges;
    double cost, lower_bound, gap;
    size_t violations;
    int64_t bids, paths, pops;
    size_t priced;
    double eps, t_solve, t_bound, t_round;
} SsRoundStats;

int ss_result_exact_round(const SsResult*, size_t i, SsRoundStats* out);

typedef struct SsExactResult SsExactResult;
int ss_solve_certified(const double* p_normalized, size_t n, const SsGrid*, const int32_t* cell0,
                       const SsExactOptions* options /* NULL: defaults */, SsExactResult** out);
void ss_exact_result_free(SsExactResult*);
/* values: cost, lower_bound, gap, tolerance, seconds */
const int32_t* ss_exact_result(const SsExactResult*, size_t* n, double* values, int32_t* certified, size_t* n_rounds);
int ss_exact_result_round(const SsExactResult*, size_t i, SsRoundStats* out);
int ss_lower_bound(const double* p_normalized, size_t n, const SsGrid*, const double* v, const int32_t* cell, double eps,
                   size_t max_viol, size_t block, size_t threads, double* lb, SsVecF64** u, SsVecI32** arg,
                   SsVecI32** viol_i, SsVecI32** viol_j);
int ss_grid_displacement_potential(const double* p_normalized, size_t n, const SsGrid*, const int32_t* cell,
                                   size_t threads, SsVecF64** out);
int ss_solve_dense(const double* p_normalized, size_t n, const SsGrid*, SsVecI32** out);

/* ---- metrics, reference, generator ----------------------------------------------------- */
int ss_validate_assignment(const int32_t* cell, size_t n, const SsGrid*);
double ss_grid_assignment_cost(const double* p_normalized, size_t n, const SsGrid*, const int32_t* cell);
/* out: mean_sq, rms, mean, median, p95, p99, max */
int ss_displacement_stats(const double* p_normalized, size_t n, const SsGrid*, const int32_t* cell, double* out);
int ss_reference_snap(const double* p, size_t n, const uint8_t* mask, size_t w, size_t h, size_t window, double ratio,
                      const int32_t* start, double tol, SsVecI32** out);

typedef struct SsRng SsRng; /* NumPy's default_rng(seed) */
SsRng* ss_rng_new(uint64_t seed);
void ss_rng_free(SsRng*);
uint64_t ss_rng_next_u64(SsRng*);
uint32_t ss_rng_next_u32(SsRng*);
uint64_t ss_rng_interval(SsRng*, uint64_t max); /* uniform in [0, max] */
int ss_rng_permutation(SsRng*, size_t n, SsVecI32** out);

/* ---- the process-wide GPU -------------------------------------------------------------- */
int ss_device_info(char* name, char* backend, char* driver, size_t len, int32_t* subgroups, uint64_t* max_buffer);
int32_t ss_gpu_available(void);
void ss_release(void);
/* p (batch, n, 2); window > 0: targets are the cells of a window x window grid, else q holds q_sets
   (1 or batch) sets of n targets; out: batch n */
int ss_solve_lap_batch(const float* p, const float* q, size_t q_sets, size_t batch, size_t n, size_t window,
                       int32_t ordered, int32_t* out);

/* ---- the GPU engine (absent from builds without the gpu feature) ----------------------- */
typedef struct SsGpu SsGpu;
int ss_gpu_new(SsGpu** out);
void ss_gpu_free(SsGpu*);
void ss_gpu_release(SsGpu*);
int ss_gpu_info(SsGpu*, char* name, char* backend, char* driver, size_t len, int32_t* subgroups, uint64_t* max_buffer);
typedef struct {
    const void* points; /* (n, 2) double, or float if is_float32 */
    int32_t is_float32;
    size_t n;
    size_t width, height;
    const int32_t* rank; /* (height, width) rank among usable cells, -1 elsewhere; NULL: all usable */
    size_t cells;
    double pitch[2];
    double cell_box[4]; /* lattice x0, y0, x1, y1 of the usable cells */
    int32_t normalize;  /* 0 none, 1 bbox, 2 fit */
    const int32_t* init; /* n starting cells, or NULL for a seeded random start */
    uint64_t seed;
    size_t window;      /* 5, 8, 12 or 16 */
    const int32_t* stages; size_t n_stages;   /* rows of 4 */
    const int32_t* offsets; size_t n_offsets; /* rows of 2 */
    int32_t skip_clean;
    int32_t start_kind; /* 0 Poisson, 1 quantile, 2 previous duals */
    int32_t count_steps;
    int32_t phase_times;
} SsGpuProblem;
typedef struct SsGpuResult SsGpuResult;
int ss_gpu_solve(SsGpu*, const SsGpuProblem*, SsGpuResult** out);
void ss_gpu_result_free(SsGpuResult*);
/* values: cost, ax, bx, ay, by, setup_s, solve_s, total_s; counts: solved, moved, phases, finished */
const int32_t* ss_gpu_result(const SsGpuResult*, size_t* n, double* values, int64_t* counts);
const int32_t* ss_gpu_result_trace(const SsGpuResult*, size_t* rows); /* rows of 8 */
const double* ss_gpu_result_phase_times(const SsGpuResult*, size_t* n);
const int64_t* ss_gpu_result_steps(const SsGpuResult*, size_t* n);
int ss_gpu_lap(SsGpu*, const float* p, const float* q, size_t q_sets, size_t batch, size_t n, size_t window,
               int32_t ordered, SsVecI32** out, double* gpu_seconds);

/* ---- kernels --------------------------------------------------------------------------- */
int32_t ss_max_threads(void);
int ss_run_schedule(const double* p, size_t n, const int32_t* grid, size_t w, size_t h, const double* c, size_t m,
                    int32_t* occ, int32_t* pos, const int32_t* stages, size_t n_stages, const int32_t* offsets,
                    size_t n_offsets, size_t window, double time_budget, size_t threads, double tol_rel,
                    int32_t skip_clean, int32_t solver, SsVecF64** trace, int32_t* finished);
int ss_init_bisect(const double* p, size_t n, const double* c, size_t m, int32_t* pos);
int ss_solve_lap(const double* cost, size_t k, size_t m, int32_t solver, int32_t* row2col, double* total);
int ss_solve_window(const double* p, size_t k, const double* c, size_t m, int32_t solver, int32_t* row2col,
                    double* total);
double ss_assignment_cost(const double* p, size_t n, const double* c, size_t m, const int32_t* pos, size_t threads);
int ss_list_windows(const int32_t* grid, size_t w, size_t h, int32_t sx, int32_t sy, int32_t window, int32_t ox,
                    int32_t oy, SsVecI32** out);
int ss_dual_bound(const double* p, size_t n, const int32_t* grid, size_t w, size_t h, const double* c, size_t m,
                  const double* v, const int32_t* pos, double eps, size_t max_viol, size_t block, size_t threads,
                  double* lb, double* u, int32_t* arg, SsVecI32** viol_i, SsVecI32** viol_j);
int ss_dual_prices(const double* p, size_t n, const int32_t* grid, size_t w, size_t h, const double* c, size_t m,
                   const double* v, const int32_t* pos, const int32_t* subset, size_t k, double eps, size_t max_viol,
                   size_t block, size_t threads, double* u, int32_t* arg, SsVecI32** viol_i, SsVecI32** viol_j);
int ss_neumann_poisson(double* b, size_t h, size_t w, size_t threads);
int ss_displacement_potential(const double* p, size_t n, const int32_t* grid, size_t w, size_t h,
                              const int32_t* lattice, const double* centers, size_t m, double pitch_x, double pitch_y,
                              const int32_t* cell, size_t threads, double* v);

typedef struct SsAuction SsAuction;
int ss_auction_new(const double* p, size_t n, const int32_t* grid, size_t w, size_t h, const double* c, size_t m,
                   const int32_t* cell0, const double* v0, double pitch_x, double pitch_y, size_t k, int32_t radius,
                   size_t threads, SsAuction** out);
void ss_auction_free(SsAuction*);
int ss_auction_run(SsAuction*, double eps0, double eps_final, double alpha, double time_limit, int32_t* complete);
int ss_auction_repair(SsAuction*, double eps, double time_limit, int32_t* complete);
int ss_auction_take_dirty(SsAuction*, SsVecI32** out);
int ss_auction_add_arcs(SsAuction*, const int32_t* vi, const int32_t* vj, size_t n, int64_t* added);
double ss_auction_max_slack(SsAuction*);
int ss_auction_cells(SsAuction*, SsVecI32** out);
int ss_auction_potentials(SsAuction*, SsVecF64** out);
int ss_auction_stats(SsAuction*, int64_t* stats /* bids, paths, pops, n_arcs */);

#ifdef __cplusplus
}
#endif
#endif
