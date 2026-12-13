# PRIORART

> **Status: archived, December 2026.** This was an experiment in enumerating
> combinations of signal-processing methods as defensive prior art. It is no
> longer developed. The code still works, and no other project depends on it.
> See [Status and limits](#status-and-limits) before relying on anything here.

PRIORART is a small Python framework that takes a pipeline of method stages,
each with a grid of parameter values, enumerates every combination, runs each
one on an input array, and records the results: a generated listing of every
combination, SHA256 checksums of the outputs, and a redundancy analysis showing
which combinations produce the same result.

The original idea is written up in
[PRIOR_ART_FLOOD_CONCEPT.md](PRIOR_ART_FLOOD_CONCEPT.md), kept as a historical
document.

## What is in the repository

```
priorart/
├── core/
│   ├── plugin.py          # Method, MethodCategory, Pipeline, DomainPlugin
│   ├── registry.py        # plugin discovery
│   ├── exhaustive.py      # combination enumeration and runner
│   ├── checksums.py       # SHA256 manifests
│   ├── fingerprinting.py  # statistical fingerprints of outputs
│   ├── analysis.py        # exact and near-duplicate detection, clustering
│   ├── decomposition/     # 25 trend/residual decomposition methods
│   ├── upsampling/        # 17 interpolation methods
│   └── cli.py
└── domains/               # terrain, scalar2d, astronomy, cmb, satellite
experiments/               # generated listings, checksums, run statistics
```

### Domains

| Domain | Pipeline | Combinations |
|--------|----------|-------------:|
| `scalar2d` | `decomp_upsample` | 38,545 |
| `scalar2d` | `decomposition` | 593 |
| `scalar2d` | `upsampling` | 65 |
| `terrain` | `decomp_upsample` (same methods as `scalar2d`) | 38,545 |
| `astronomy` | `morphology` / `profile` / `full_analysis` | 12 / 4 / 48 |
| `cmb` | `spectrum` / `statistics` / `full_analysis` | 4 / 5 / 20 |
| `satellite` | `texture` / `spectral` / `full_analysis` | 9 / 2 / 18 |

The 38,545 figure is 593 decomposition settings (25 methods) times 65
upsampling settings (17 methods). `terrain` and `scalar2d` expose the same
pipeline, so there is one large combination space in this repository, not two.

## Status and limits

**What was run.** Every run lives under `experiments/<run>/` with its generated
listing (`documentation/`), `run_stats.json` where the run finished, and a
`CHECKSUMS.txt` manifest of the outputs (under `results/` for `cmb_results`).

| Run | Input | Pipeline | Completed |
|-----|-------|----------|-----------|
| `cmb_results` | 256×256 test array | cmb `full_analysis` | 20 of 20 |
| `tile_test_cmb` | one 64×64 Planck tile | cmb `full_analysis` | 20 of 20 |
| `tile_decomp` | one 64×64 Planck tile | scalar2d `decomposition` | 593 of 593 |
| `tile_upsample` | one 64×64 Planck tile | scalar2d `upsampling` | 65 of 65 |
| `tile_full` | one 64×64 Planck tile | scalar2d `decomp_upsample` | 38,545 of 38,545 |
| `planck_cmb_full` | 1024×2048 Planck map | cmb `full_analysis` | 20 of 20 |
| `planck_scalar2d_decomp` | 1024×2048 Planck map | scalar2d `decomposition` | 592 of 593 |
| `planck_scalar2d_full` | 1024×2048 Planck map | scalar2d `decomp_upsample` | 760 of 38,545 |

The only complete run of the large pipeline is on a single 64×64 tile.

The full-map run could not have finished on the drive it ran on. Each output
is the 1024×2048 map upsampled 2×, 4× or 8× and saved as float32 (34 MB,
134 MB or 537 MB), so the 38,545 outputs come to about 8.3 TB. The drive filled
after 760 outputs (about 164 GB, 2% of the run). The next 1,084 files were
written as 128-byte stubs holding a NumPy header and no data, and the run was
stopped at combination 2,120. An earlier version of this README counted the
stubs as outputs and reported 1,844; they were removed from the manifest on
2026-12-13.

Two smaller gaps in the Planck runs:

- `rolling_ball_radius200` failed in `planck_scalar2d_decomp` with an empty
  error message.
- The fingerprint and redundancy-analysis steps produced nothing. The runner
  script pointed them at the run folder instead of `results/`, so they found
  no files, and the analysis then crashed on the empty input.

The raw output arrays (about 173 GB) were deleted when the project was
archived. The checksum manifests remain. The input arrays are not in the
repository, so the manifests record what was produced but cannot be reproduced
from a clone alone.

**What was not built.**

- The patent-claim text generator described in the concept document. The
  output is a list of combination identifiers such as
  `gaussian_sigma5___bicubic_scale4`, plus the code that runs them.
- Anything beyond 2D image and field processing. "All math" was the ambition,
  not the result.
- Tests.

**Limits of the premise.** This is not legal advice, and none of it has been
reviewed by a patent attorney.

- Material counts as prior art only once it is publicly accessible. This
  repository was private until December 2026, so nothing in it had that effect
  before then, and git commit dates are self-asserted rather than
  independently witnessed.
- The combinations enumerated here are known methods applied with ordinary
  parameter values. Combinations of that kind are generally treated as obvious
  already, so listing them adds little protection.
- A reference has to be findable by someone looking for it. Tens of thousands
  of machine-generated identifiers are harder to find than one clear
  description of a method.
- The redundancy analysis in DIVERGE points the same way: its 39,731
  combinations reduced to about 20 distinct clusters, so a combination count
  overstates how much is being disclosed.

## Using the code

```bash
pip install -e .            # core
pip install -e ".[full]"    # adds PyWavelets, OpenCV, scikit-learn
```

```bash
python -m priorart domains                  # list domains and pipelines
python -m priorart info scalar2d -v         # methods and parameter grids

# Run a pipeline; outputs go to <out>/results/, the listing to <out>/documentation/
python -m priorart run input.npy -d scalar2d -p decomposition -o out/
python -m priorart run input.npy -d scalar2d -o out/ --doc-only

# Point these at the results/ folder, not the run folder
python -m priorart checksums out/results -o out/CHECKSUMS.txt
python -m priorart fingerprint out/results --workers 4
python -m priorart analyze out/results --checksums out/CHECKSUMS.txt -o out/REDUNDANCY_REPORT.md
```

The input is a 2D NumPy array saved as `.npy`. The full `decomp_upsample`
pipeline writes one array per combination, upsampled by up to 8×, so disk use
grows quickly with input size.

### As a library

```python
from priorart.core.decomposition import run_decomposition, list_decompositions
from priorart.core.upsampling import run_upsampling
from priorart.domains.cmb import CMBPlugin
```

### Writing a domain plugin

```python
from priorart.core import DomainPlugin, Pipeline, MethodCategory, Method

class MyDomainPlugin(DomainPlugin):
    @property
    def name(self) -> str:
        return "mydomain"

    @property
    def description(self) -> str:
        return "My custom domain"

    def get_pipelines(self):
        category = MethodCategory(name='features')
        category.register(Method(
            name='my_feature',
            func=compute_my_feature,
            category='features',
            param_ranges={'sigma': [1, 2, 5, 10]}
        ))
        return [Pipeline(name='main', stages=[category])]

PLUGIN = MyDomainPlugin()   # picked up by auto-discovery
```

## Related projects

- [DIVERGE / RESIDUALS](https://github.com/bshepp/DIVERGE) is where the
  terrain sweep was actually carried out: 39,731 combinations on LiDAR
  elevation data, 4.28 TB of outputs, and the finding that they reduce to about
  20 distinct clusters. Those numbers belong to that project, not this one.
- `cmbvector` was the only project that imported this package
  (`priorart.domains.cmb` and `priorart.core.decomposition`). In December 2026
  that code was copied into `cmbvector` itself, so nothing depends on this
  package now. The wider plan to move every `*vector` project onto it,
  described in [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md), was not carried out.
  `cmbvector` also holds the Planck map the runs above used, and any follow-up
  on the full-map sweep belongs there, not here.

## License

Apache 2.0. See [LICENSE](LICENSE).
