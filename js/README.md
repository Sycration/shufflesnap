# ShuffleSnap for JavaScript

Assigns 2D points one-to-one to the cells of a grid, minimizing the total squared distance the
points move; the Rust library compiled to WebAssembly (one thread, no GPU).

```js
// Node (CommonJS or ES modules): ready on import
const ss = require("shufflesnap");
// browsers and bundlers: import init, * as ss from "shufflesnap"; await init();

const points = new Float64Array(2 * n);          // x0, y0, x1, y1, ...
const grid = ss.Grid.forCount(n);
const res = ss.assign(points, grid, { preset: "balanced", seed: 0 });
res.cell;                                        // Int32Array: cell of every point
res.xy();                                        // Int32Array: column, row of every point
res.cost;
```

Options of `assign`: `preset` ("fast", "balanced", "quality"), `normalize` ("bbox", "fit",
"none"), `init` ("random", "bisect", "rowsort" or cells), `seed`, `window`, `schedule`, `ratio`,
`startStride`, `roundsPerStride`, `finalRounds`, `offsets`, `timeBudget`, `skipClean`, `tolRel`,
`snapshots`, `solver`, `exact`, `exactTimeLimit`.  Also exported: `normalizePoints`,
`buildSchedule`, `defaultOffsets`, `initialAssignment`, `runSchedule`, `validateAssignment`,
`assignmentCost`, `displacementStats`, `solveCertified`, `lowerBound`, `displacementPotential`,
`solveDense`, `referenceSnap`, `solveLap`, `neumannPoisson` and `Rng` (NumPy's `default_rng`).
Free WebAssembly objects with `.free()` when done (`Grid`, results, `Rng`).
