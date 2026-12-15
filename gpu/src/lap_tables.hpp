#pragma once
#include <cmath>
#include "lap_core.cuh"
namespace sslap {
inline Tables make_tables() {
    Tables t{};
    for (int n = 1; n <= 16; ++n)
        for (int k = 0; k < n; ++k) {
            t.lam[n][k] = 2 - 2 * std::cos(M_PI * k / n);
            for (int x = 0; x < n; ++x)
                t.fwd[n][k][x] = t.inv[n][x][k] = (k ? std::sqrt(2.0 / n) : std::sqrt(1.0 / n)) * std::cos(M_PI * (x + 0.5) * k / n);
        }
    return t;
}
}  // namespace sslap
