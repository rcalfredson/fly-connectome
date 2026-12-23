# fly-connectome

This repository investigates neural circuitry and computations in the Drosophila
connectome, initially focusing on MaleCNS navigation circuits, including
PFN-associated directional representations and candidate downstream integration
mechanisms. The project begins with anatomical connectivity analysis and aims to
progress toward connectome-constrained neural simulations.

The first milestone extracts and visualizes raw connectivity between PFNd and
hDeltaB neurons in **`male-cns:v1.0`**, using the official
[neuprint-python package](https://github.com/connectome-neuprint/neuprint-python)
against `neuprint.janelia.org`. Simulation infrastructure is outside this milestone.

## Setup

Use a project-specific conda environment, from the repository root:

```bash
conda env create -f environment.yml
conda activate fly-connectome
```

The environment specifies Python 3.11 and installs pinned runtime and test
dependencies with pip. Alternatively, with Python 3.11 installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Authentication

Log in to [neuPrint](https://neuprint.janelia.org/) and copy your authentication
token from the account menu. Create a local dotenv file:

```bash
cp .env.example .env
```

Edit `.env` locally to set `NEUPRINT_TOKEN` to your token. Do not commit or share
this file, paste the token into chat, or put it in a command-line argument.
`.env` and other `.env.*` files are ignored; `.env.example` contains no credential.
Avoid placing credentials in other files or force-adding ignored files.

An exported `NEUPRINT_TOKEN` also works and takes precedence over `.env`, even if
the exported value is empty. Only `.env` in the current working directory is
loaded, and only during extraction. The token is passed explicitly to `Client`;
the workflow does not rely on neuprint-python's differently named default
credential environment variable. Tokens are never written to outputs or printed.

## Extract and validate

Run from the repository root with the environment activated:

```bash
python -m fly_connectome extract --output results/pfnd-hdeltab-v1.0
```

Use a **new output directory** for each run; existing directories are refused to
avoid mixing results. The workflow:

1. Saves a dataset-wide type/count inventory and checks related annotations for
   the exact labels `PFNd` and `hDeltaB`. Related spelling or subtype variants
   cause a stop for review; instance names never determine membership.
2. Fetches the actual type and instance annotations of bodies `26913` and
   `515192`, checking that they are PFNd and hDeltaB respectively.
3. Selects all neurons with those exact `type` annotations. Prints and saves
   matched types, neuron counts, and distributions of available `status`,
   `statusLabel`, and `cropped` fields, including unknown values. No status,
   cropped, hemisphere, or ROI filters are imposed. The web-interface count of
   **40 PFNd neurons** is a sanity check: a difference is explicitly reported
   and saved, but does not itself change membership or halt the run.
4. Checks the directed reference **PFNd 26913 → hDeltaB 515192**, expecting the
   standard connection `weight` to equal **137**. Annotation or weight
   discrepancies stop the run before population connectivity extraction.
5. Queries both PFNd → hDeltaB and hDeltaB → PFNd, preserving standard integer
   synapse counts. The forward population query is checked against the reference
   again. `fetch_adjacencies(omit_rois=True, weight_props=['weight'])` retrieves
   direct totals without summing overlapping ROI counts. Every reported positive
   connection is included (`min_total_weight=1`), without normalization or
   confidence/polarity alternatives such as `weightHP`.
6. Builds matrices over the complete population lists, including disconnected
   neurons and zero-weight pairs, and saves CSVs and heatmaps.

**A zero means no connection was reported in the queried dataset. It does not
establish biological absence.** Failed queries are never converted into zero
matrices. These anatomical counts do not specify physiological efficacy.

Both matrices use presynaptic neurons as rows and postsynaptic neurons as
columns, ordered by ascending numeric body ID. Heatmaps label every body ID,
show a linear synapse-count color scale, and are saved as PNG and PDF. Each
direction has its own color scale.

## Outputs and reproducibility

Each run directory contains:

| File | Contents |
| --- | --- |
| `type_inventory.csv` | Dataset type annotations and counts |
| `PFNd_neurons.csv`, `hDeltaB_neurons.csv` | Complete populations and available reconstruction annotations |
| `population_summary.json` | Printed summary, including the 40-neuron sanity check |
| `reference_neurons.csv`, `reference_connections.csv` | Reference annotations and connection totals |
| `reference_validation.json` | Expected and observed reference weight, with pass/fail |
| `population_reference_validation.json` | Reference check within the full forward query |
| `PFNd_to_hDeltaB_connections.csv`, `hDeltaB_to_PFNd_connections.csv` | Returned positive totals, one row per pair |
| `PFNd_to_hDeltaB_matrix.csv`, `hDeltaB_to_PFNd_matrix.csv` | Full matrices with zero-filled missing pairs |
| `PFNd_to_hDeltaB.{png,pdf}`, `hDeltaB_to_PFNd.{png,pdf}` | Heatmaps |
| `metadata.json` | Run status, UTC times, server/dataset, dataset metadata, selection/query settings, axis semantics, Python/package versions, Git commit and dirty flag |

Inspect `metadata.json`: only `status: complete` denotes a successful run.
Failed runs retain available diagnostic files; later outputs may be absent.
Generated results are ignored by Git. Preserve the run directory together with
the code revision. A dirty flag signals that the commit alone does not capture
the code used; archive those local changes too. Direct dependencies are pinned,
with key installed versions recorded per run; this is not a full cross-platform
environment lock. Dataset metadata is recorded because annotations can change.

Replot saved data without a token or server query:

```bash
python -m fly_connectome plot results/pfnd-hdeltab-v1.0/PFNd_to_hDeltaB_matrix.csv \
  --output-prefix results/replot/PFNd_to_hDeltaB \
  --source-type PFNd --target-type hDeltaB
```

The Python plotting function accepts `row_order` and `column_order` as complete
permutations of integer body IDs. This supports future anatomical orderings
without changing extraction or the saved matrix:

```python
from fly_connectome.plotting import load_matrix, plot_heatmap

matrix = load_matrix("results/pfnd-hdeltab-v1.0/PFNd_to_hDeltaB_matrix.csv")
plot_heatmap(matrix, "results/reordered", "PFNd", "hDeltaB",
             row_order=list(reversed(matrix.index)),
             column_order=list(matrix.columns))
```

## Anatomical ordering from saved annotations

Generate additional artifacts offline from a complete extraction:

```bash
python -m fly_connectome anatomical results/pfnd-hdeltab-v1.0 \
  --output results/pfnd-hdeltab-anatomical-v1.0
```

The output directory must be new. The source extraction, body-ID heatmaps, and
raw matrices are preserved. Population membership still comes from exact type
annotations. Every neuron remains individually represented, including neurons
with identical instances and neurons with no reported connections.

PFNd rows are sorted by numeric FB column, PB side (L before R), then body ID.
hDeltaB columns are sorted by numeric FB column, then body ID. The reverse
heatmap reuses these population orders with axes exchanged. Body ID breaks ties
reproducibly and has no anatomical meaning; the hDeltaB instance number preceding
`_C` is retained for reference but is not a sort key. Unexpected or missing
instances, duplicate bodies, and inconsistent PFNd PB/FB mappings stop processing.
The initial parser explicitly supports the inspected MaleCNS v1.0 conventions:
`PFNd(PB04)_[LR]#_C#` and `hDeltaB_##_C#`.

**PFNd C1–C8 and hDeltaB C1–C12 are within-type annotation indices. They have
not been established as directly comparable spatial coordinates.** The plot
does not imply that matching C numbers align anatomically, assign angular
coordinates, or identify the particular hDeltaB arbor indexed by C. Parenthetical
`PB04` is a historical identifier, not a glomerulus index. See the
[MaleCNS annotator's naming clarification](https://groups.google.com/g/neuprint/c/HrafALsJ13A).

| Additional output | Contents |
| --- | --- |
| `PFNd_anatomical_order.csv`, `hDeltaB_anatomical_order.csv` | One-based order, body ID, original instance, parsed column/PB indices, source and display label |
| `*_anatomical_matrix.csv` | Complete raw-count matrix with only axes permuted |
| `*_anatomical.{png,pdf}` | Instance/body-ID labels and boundaries between anatomical column groups |
| `anatomical_ordering.json` | Completion status, sort conventions, caveat, source metadata and SHA-256 hashes, validation results |

Each heatmap retains the same linear zero-to-maximum color limits as its original
direction. Before writing artifacts, the workflow reconstructs both matrices
from saved connections and population lists, verifies every entry and axis,
checks that anatomical ordering is a complete permutation and reverses without
changing values, and verifies `26913 → 515192 = 137`. Input hashes are checked
again after plotting. Only `status: complete` in the new manifest denotes success.

Ordering uses annotations alone, without connectivity clustering, normalization,
or aggregation. This independence describes the implementation; the original
curation's independence from connectivity evidence remains unverified. Generic
body-ID permutations and body-ID-keyed plot labels/groups can also support future
morphology-derived orders without modifying extraction. The anatomical-ordering
command does not use morphology; the spatial pilot below inspects it separately.

## PFNd → hDeltaB column aggregation

Aggregate the saved forward matrix offline, using the reviewed anatomical tables:

```bash
python -m fly_connectome columns results/pfnd-hdeltab-v1.0 \
  --anatomical results/pfnd-hdeltab-anatomical-v1.0 \
  --output results/pfnd-hdeltab-columns-v1.0
```

The output directory must be new. Rows follow PFNd C1–C8 and columns follow
hDeltaB C1–C12 numerically, with no shifting, reversal, or clustering. These
type-specific annotation indices do not establish shared physical locations;
the summaries alone do not establish a directional transformation. Dynamics,
path integration, morphology, and synapse locations are outside this analysis.

The annotation caveat above the column heatmaps is hidden by default. Add
`--show-column-caveat` to display it. The caveat remains recorded in the manifest
and ranked table regardless of this plot setting.

For each of the 96 column pairs, total weight sums every directed neuron-pair
synapse count. Mean weight divides that total by **all possible pairs**
(`source_neurons × target_neurons`), including zeros. Connected pairs count
weights greater than zero, and connection density is connected / possible pairs.
Zero means no connection was reported in the queried dataset, rather than proof
of biological absence. Counts do not specify physiological efficacy.

| Output | Contents |
| --- | --- |
| `PFNd_to_hDeltaB_column_{total,mean}_matrix.csv` | Two 8 × 12 matrices |
| `PFNd_to_hDeltaB_column_{total,mean}.{png,pdf}` | Heatmaps with linear zero-to-maximum scales and explicit units |
| `PFNd_to_hDeltaB_column_summary.csv` | All 96 pairs, total/mean weight, population/pair counts, density, and both ranks |
| `PFNd_to_hDeltaB_column_rankings.md` | Top three positions for each source column by total and mean, with ties included |
| `column_aggregation.json` | Formulas, input SHA-256 hashes, dataset, caveats, and validation results |

Ranks descend within each PFNd column. Ties share competition rank (1, 1, 3),
and tied entries display in numerical hDeltaB column order. The ranked table
includes all entries at rank ≤ 3; the summary CSV retains every partner.

Before writing, validation requires exactly 40 unique PFNd and 19 unique hDeltaB
neurons, all 8/12 groups, agreement of saved order tables with parsed population
annotations, and equality of the forward matrix with both saved edges and the
anatomically ordered matrix. Aggregation must conserve total weights, possible
pairs, and connected pairs. SHA-256 hashes of CSV/JSON inputs in both source
directories (including both original matrices and ordering tables) are checked
again after output generation. Only a manifest with `status: complete` denotes
success; existing source artifacts are preserved.

## FB spatial pilot

Retrieve a bounded sample of **seven neurons and five directed pairs** from a
complete saved extraction:

```bash
python -m fly_connectome spatial results/pfnd-hdeltab-v1.0 \
  --output results/pfnd-hdeltab-spatial-pilot-v1.0
```

Pairs are `26913 → 515192`, `77360 → 515192`, `26913 → 27109`,
`26913 → 513702`, and `25982 → 11512`. The command checks live type/instance
annotations against saved populations and each full contact count against the
saved forward matrix. It fetches FB-restricted pre/post points with explicit
`FBl1`–`FBl9` flags, all-ROI contacts for each pair, individual unhealed skeletons,
and FB/FBl3/FBl4 visualization meshes. It does not fetch other connectivity or
the full connectome. Use a new output directory; failed runs retain diagnostics.

The reference must have **137 total contacts, 135 FB-post contacts, and 133 with
both endpoints in FB**. These are different scopes, not inconsistent counts.
Standard confidence uses `postHighAccuracyThreshold=0.5` with the pinned client's
strict `>` comparison on both contact endpoints; `weightHP` is not used. Changed
thresholds or reference ROI counts stop the pilot for review. Individual FB/layer
point counts are compared with neuron ROI statistics, and every FB contact
endpoint must be present in the corresponding neuron's point table.

`pre`/`post` denotes a synapse's polarity; `compartment` denotes the dataset's
axon/dendrite/linker assignment. Axonal arbors can receive postsynaptic input.
Labels are provisional anatomical assignments, not functional ground truth.
Explicit layer flags come from a body-restricted custom query to avoid losing
overlapping ROI labels in the installed client's individual-synapse row assembly.

Outputs include:

| File | Contents |
| --- | --- |
| `neurons.csv`, `live_annotations.csv` | Parsed saved column annotations and live reconstruction annotations |
| `neuron_roi_counts.csv` | Live per-neuron ROI counts used for validation |
| `fb_synapses.csv` | Unique FB sites: raw XYZ, polarity, confidence, compartment, split property and nine layer flags |
| `contacts.csv` | All five pairs' contacts, both endpoints, ROI lists encoded as JSON, FB/layer flags and compartment labels |
| `pair_counts.csv` | Total, FB-post and both-FB counts; unique sites counted separately from contacts |
| `arbor_spatial_summary.csv` | Per-body/polarity/compartment/ROI counts, XYZ mean/median, population SD, range and 10th/90th percentiles in µm |
| `skeletons/*.csv`, `meshes/*.obj` | Unhealed centerlines and visualization geometry |
| `pair_*.{png,pdf}` | Common-scale XY/XZ/YZ projections and a 3D view for each pair |
| `spatial_pilot.json` | Completion status, metadata, units, query settings, checks, code/package versions and source/artifact SHA-256 hashes |

Raw coordinates are native MaleCNS EM voxels (8 nm isotropic); summaries and
plots multiply by `0.008` to report micrometers. Axis labels remain native XYZ;
anatomical axis orientation is unverified. The plots show FB points, arbor labels,
pair post endpoints, and skeletons clipped to the view box. A clipped skeleton
segment is not necessarily inside the FB ROI. ROI meshes are visual context only,
never used for quantitative containment or distances. FB/layer summary rows
overlap: do not sum parent and child rows. No shared column coordinate, angular
conversion, or hDeltaB indexing-arbor conclusion is inferred automatically.

Replot a completed pilot offline into a new directory:

```bash
python -m fly_connectome spatial-plot results/pfnd-hdeltab-spatial-pilot-v1.0 \
  --output results/pfnd-hdeltab-spatial-replot-v1.0
```

Only `status: complete` in the spatial manifest denotes a successful extraction,
validation and plotting run. A dirty Git flag means the commit alone does not
capture the implementation; the manifest also records hashes of package source
files. Preserve local code changes along with the run.

## All connected FB column combinations

Expand the spatial pilot to every reported PFNd → hDeltaB connection in the saved
population matrix, including weight-one pairs:

```bash
python -m fly_connectome spatial-all results/pfnd-hdeltab-v1.0 \
  --cache results/pfnd-hdeltab-spatial-pilot-v1.0 \
  --output results/pfnd-hdeltab-spatial-columns-v1.0
```

The current saved matrix has **432 positive neuron pairs, 20,165 contacts and
68 connected column combinations out of 96**. All their contact coordinates are
retrieved; no representative selection limits extraction. This remains restricted
to PFNd and hDeltaB, rather than the complete connectome. A completed pilot can
optionally supply cached FB sites, skeletons and meshes after artifact hashes and
dataset metadata match. Omit `--cache` to fetch everything fresh.

The command validates all positive pairs and exact weights against the saved
matrix, checks FB/layer site counts and FB contact endpoints, and preserves the
reference's 137/135/133 scope checks. New or missing live connections stop the run.
The complete saved populations remain in the queries and coverage tables,
including neurons with no saved positive connection. These neurons contribute to
possible-pair counts, and newly reported connections involving them are checked.
Neurons with no FB synapse sites remain in the population tables and skeleton
outputs but have no FB synapse centroid.
Existing outputs are refused. Input and output hashes and metadata are recorded
in `spatial_population.json`; only `status: complete` means the whole run passed.

Open **`index.html`** in the output directory for an 8 × 12 visual index:

- `columns/C#_C#.{png,pdf}` pools **all contacts** from all connected neuron pairs
  in each positive annotated column combination, with both populations' synapse
  sites for anatomical context.
- `pairs/pair_#_#.{png,pdf}` provides a detailed skeleton/3D view of the strongest
  whole-connection pair per positive column combination. Ties use ascending body
  IDs. These 68 examples are explicitly representatives, not all 432 body pairs.
- `atlas/PFNd_C#.{png,pdf}` shows all twelve target column positions for each
  source column in common-scale XZ panels. Contact points are coloured by their
  receiving hDeltaB compartment; faint points show hDeltaB FB input sites.
- `column_locations.{png,pdf}` shows per-neuron centroids for PFNd output sites,
  hDeltaB dendritic input sites, and hDeltaB axonal output sites. These landmarks
  use sites across all partners, independent of PFNd → hDeltaB contact selection.
  `column_landmarks.csv` stores the plotted centroids; PFNd pools all FB output
  sites into one centroid per neuron, including outputs on dendritic compartments.
- `column_coverage.csv` retains all 96 cells, with neuron/pair counts, contact
  scopes, FB-post compartment counts and representative IDs. Zero cells mean
  no connection was reported in the saved matrix, not biological absence.
- `contact_arbor_summary.csv` reports contact counts and receiving positions by
  neuron pair, annotated column pair, compartment and total/FB-post scope.
- The pilot's point tables, neuron/arbor summaries, ROI counts, individual
  skeletons and visualization meshes are also retained for the full population.

Multiple target column labels do not by themselves establish that annotations are
unrelated to contact locations: spatially displaced arbors from differently labelled
neurons can overlap. These figures help compare contacts with the locations of
each labelled arbor. They do not infer an indexing rule based on a shaft, assign
normalized columns or angles, or independently validate compartment labels.
Synapse centroids summarize sites rather than shafts or anatomical boundaries.

Re-render saved population data without a token or network:

```bash
python -m fly_connectome spatial-all-plot results/pfnd-hdeltab-spatial-columns-v1.0 \
  --output results/pfnd-hdeltab-spatial-columns-replot-v1.0
```

This checks recorded data hashes against files inside the supplied run directory
and writes to a new directory, including copies of the CSV tables linked by the
gallery. New data manifests store paths relative to the run directory; legacy
manifests are mapped to that directory without reading their original paths.
Copied or relocated runs therefore do not require the original run to exist,
and modifications to the supplied copy are rejected. Validated data
are recorded before rendering, so this command can also recover figures after a
rendering failure without repeating server queries. It records a separate
`replot.json`; it does not change the original extraction manifest.

## Direct upstream inputs to PFNd

Extract a one-hop input census into a **new** directory, using the saved PFNd
population as the membership/instance baseline:

```bash
python -m fly_connectome inputs results/pfnd-hdeltab-v1.0 \
  --output results/pfnd-inputs-v1.0
```

This uses the same local `.env` authentication as `extract`. It checks the live
exact-type PFNd membership and instances against the baseline, related type
annotations, and the reference `26913 → 515192 = 137`. The existing results are
read only. No PFNv expansion, coordinates, skeletons or simulation are fetched.

The upstream query starts with the selected PFNd targets and traverses incoming
`ConnectsTo` edges from **all `Segment` nodes**, retaining standard `weight >= 1`.
There are no source-type, reconstruction-status, cropping, ROI or hemisphere
filters. Recurrent connections and any self-connections are included. The custom
query is saved verbatim in the manifest. The existing `fetch_connections` helper
requires explicit IDs; the API's `sources=None` default uses `Neuron` criteria
and would omit non-neuron segments.

**Share** is a population's total weight divided by all incoming segment weights
across the complete selected PFNd population. **Coverage** is the number of PFNd
neurons receiving positive input from that population divided by the complete
target count. **Input fraction** uses each target's own incoming segment weight
as denominator. Per-target weight distributions and coverage retain zeros;
fractions with zero denominators are undefined and saved as blank cells. Counts
are not estimates of physiological efficacy, and missing connections do not
establish biological absence.

Annotation categories and flagged statuses remain explicit. `untyped_weight`
and `flagged_weight` overlap other category totals; do not add them to those
totals. Flagged status/statusLabel values are `Glia`, `Orphan` and `Unimportant`.
All missing reconstruction values are reported as unknown, not as evidence of
complete reconstruction. These flags do not exclude edges from the baseline.

**Receiving-neuron anatomy and contact location are distinct.** Each PFNd retains
its PB side, PB glomerulus and FB column annotation. Grouping input to a neuron
with FB annotation C8 does not place that input in FB C8: the contact can be in
NO, PB or another region. Anatomical groups are joint `(PB side, PB glomerulus,
FB column)` groups. Raw totals, per-target means and input fractions accompany
the unequal group sizes. No physical column boundaries, common spatial coordinate
or functional-angle mapping are inferred.

ROI counts use the **postsynaptic endpoint** count in each edge's `roiInfo`.
Primary ROI rows are additive. Parent/child and other nonprimary ROI rows are
retained for inspection but overlap and must not be added into totals. Positive
weight outside primary ROIs becomes an explicit `NotPrimary` residual. Unknown
or unspecified *named primary* regions retain their dataset names. Malformed ROI
data, overlapping primary counts, duplicate pairs, invalid weights or changed
target annotations stop the run. Completion also requires exact reconciliation
of each PFNd neuron's recorded `post` count with its incoming segment weights;
diagnostic residuals remain saved if that check fails. This reconciles database
counts, not biological completeness.

| Output | Contents |
| --- | --- |
| `raw_connections.csv` | Raw query response, including source annotations, labels and edge ROI JSON |
| `PFNd_neurons.csv`, `PFNd_anatomical_order.csv` | Live targets, recorded post counts, reconstruction annotations and parsed anatomy |
| `upstream_neurons.csv` | One row per connected source body, original/cross-dataset annotations, category and status flag |
| `incoming_connections.csv` | Positive body pairs, standard weight and original ROI JSON |
| `connection_roi_counts.csv` | Positive pair/ROI post counts; `additive` distinguishes primary/residual rows from overlapping rows |
| `input_denominators.csv` | Every target's total input, category totals, untyped/flagged totals and post-minus-edge residual |
| `population_inputs.csv` | All populations, total share, coverage and zero-inclusive per-target distributions |
| `population_by_target.csv` | Complete population × PFNd target table, including zeros, denominators, fractions and target anatomy |
| `anatomical_group_inputs.csv` | Joint anatomical groups, target counts, total/per-target weight and fractions |
| `population_roi_inputs.csv`, `anatomical_roi_inputs.csv` | Sparse positive population/ROI and anatomical-group/ROI counts |
| `reconstruction_summary.csv` | Source-body counts and edge weights by category and reconstruction field |
| `type_inventory.csv`, `reference_*.csv` | Live type inventory and reference validation inputs |
| `population_totals`, `population_fractions`, `input_distributions`, `input_regions` (`.png`, `.pdf`) | Leading 20 populations; selection affects plots only |
| `inputs.json` | Status, UTC times, dataset/baseline metadata, exact query, definitions, reference and conservation checks, code/package versions and hashes |

Only `status: complete` denotes a successful extraction and rendering run. Failed
runs preserve available diagnostics and never turn query errors into zeros.
The manifest includes source-file hashes as well as the Git revision/dirty flag;
preserve local code changes alongside runs made from a dirty checkout.

Replot validated saved data without a token or network:

```bash
python -m fly_connectome inputs-plot results/pfnd-inputs-v1.0 \
  --output results/pfnd-inputs-replot-v1.0
```

This verifies all recorded data hashes before and after plotting, resolves data
paths inside the supplied run directory, and refuses existing output directories.
It can also recover plots after a rendering failure when the manifest already
records `data_validated: true`. It writes only plots and `replot.json` to the new
directory; the source data remains unchanged.

The population fraction heatmap hides the footer beginning "Anatomical counts"
by default. Add `--show-fraction-caveat` to `inputs` or `inputs-plot` to display it.
The caveat remains in the census metadata regardless of this plot setting.

## Initial feedforward rate model

Run the first dynamical experiments entirely offline from the validated baseline:

```bash
python -m fly_connectome simulate results/pfnd-hdeltab-v1.0 \
  --output results/pfnd-hdeltab-rate-v1.0
```

The command expects the reviewed **40 PFNd and 19 hDeltaB neurons**. It checks
the saved population annotations, reconstructs the complete forward matrix from
the saved body-pair edges, and verifies `26913 → 515192 = 137`. It never queries
neuPrint or reads a token. Existing output directories are refused.

Each neuron has one nonnegative activity value. The initial assumptions are:

| Setting | Starting value or rule |
| --- | --- |
| Coupling | PFNd → hDeltaB only; `W[pre, post] = gain × raw contact count` |
| Sign | Every included connection is assumed excitatory |
| Gain | `0.001` per contact, shared globally; no row/column normalization |
| Nonlinearity | Rectified linear, `ReLU(x) = max(0, x)` |
| Time constant | Shared `tau = 0.1 s`, illustrative rather than physiologically fitted |
| Baseline and initial activity | Zero for all neurons |
| Noise | None |
| Activity units | Arbitrary normalized rate units (a.u.), not Hz; values are not bounded at 1 |
| Solver | Simultaneous explicit Euler updates, `dt = 0.001 s` |
| Duration | 3 seconds per experiment |
| Omitted dynamics | PFNd recurrence, hDeltaB feedback/recurrence, and every other population |

The equations are:

```text
tau * d(PFNd)/dt   = -PFNd   + ReLU(external_drive)
tau * d(hDeltaB)/dt = -hDeltaB + ReLU(PFNd @ W)
```

The presynaptic activity at the **old** timestep drives the postsynaptic update;
neurons are not updated sequentially within a timestep. Raw integer counts and
floating effective weights are saved separately, with their axes unchanged.
Proportional coupling, its excitatory sign, and the shared time constant are
modeling assumptions. They do not follow uniquely from anatomy.

Six default experiments use external drive amplitude 1 per stimulated neuron:

| Experiment | Drive schedule |
| --- | --- |
| `unstimulated` | No external drive |
| `reference_pulse` | PFNd 26913, 0.2–0.3 s |
| `group_pulse` | All left-PB L2 PFNd neurons, 0.2–0.3 s |
| `sustained` | The same L2 group, 0.2–1.2 s |
| `sequence_forward` | L2 at 0.2–0.3 s, L5 at 0.3–0.4 s, L8 at 0.4–0.5 s |
| `sequence_reverse` | L8, L5, L2 at the same successive intervals |

These groups identify receiving-PB annotations of the stimulated PFNd neurons,
not contact locations or calibrated heading angles. All matching neurons are
included; actual body IDs are recorded in `stimuli.json`. In the reviewed source,
each selected group contains two neurons, so the forward/reverse sequences have
equal injected drive. Input events are active on `[start, stop)` and overlapping
events add. The final drive row describes the terminal instant, not another
integration interval.

The default groups select only left-PB neurons, whereas the earlier column
connectivity heatmaps pool both PB sides within each PFNd FB column. Their target
rankings can therefore differ (for example, the stimulated L5/C4 subset favors
hDeltaB C11 over C12). Sequential responses also overlap in time; a bright target
at a given instant can reflect an earlier stimulus.

Configure parameters with `--tau`, `--dt`, `--gain` and `--duration`. Times are in
seconds; duration and event boundaries must lie on the timestep grid. The solver
requires `dt <= tau/20`. Custom stimuli can replace the default experiments:

```json
{
  "experiments": [
    {
      "name": "custom_pulse",
      "events": [
        {"body_ids": [26913], "start_s": 0.2, "stop_s": 0.3,
         "amplitude": 1.0, "label": "reference PFNd"}
      ]
    }
  ]
}
```

Pass that file with `--stimuli path/to/stimuli.json`. Body IDs must belong to the
saved PFNd population; amplitudes must be nonnegative. An empty event list gives
an unstimulated control. The complete normalized stimulus specification is saved.

Every experiment is compared against an independent continuous-time solution for
this equal-time-constant feedforward model. A step produces the first-stage
response `1 - exp(-t/tau)` and second-stage response
`1 - (1 + t/tau) exp(-t/tau)`; finite pulses subtract shifted step responses.
Maximum absolute error is divided by the peak activity of the corresponding
population block (using a `1e-12` floor for zero responses). Both analytical and
half-timestep discrepancies must be at most 2%, and half-timestep analytical error
must not increase. Exact deterministic replay is also checked. These validate
the implementation of the stated equations, not a biological computation.

A sensitivity table varies tau by factors of 0.5 and 2 and gain by factors of 0.5
and 2, changing one parameter at a time. All sensitivity runs use half the main
timestep, including their baseline case. They test dependence on illustrative
parameters; they do not fit physiology. In this positive, unsaturated feedforward
model, doubling gain is expected to double hDeltaB activity without changing PFNd
activity or the hDeltaB response shape.

| Output | Contents |
| --- | --- |
| `model_config.json`, `stimuli.json` | Parameters, equations, assumptions, omitted dynamics and exact stimulus events |
| `raw_contact_matrix.csv`, `effective_weight_matrix.csv` | Original counts and scaled weights; source rows, target columns |
| `*_neurons.csv`, `*_anatomical_order.csv` | Population annotations and plotting orders |
| `experiments/*/drive.csv` | Time in seconds and external drive for every PFNd neuron |
| `experiments/*/activity.csv` | Time and activity of all 59 neurons; column names include population and body ID |
| `experiment_summary.csv`, `neuron_summary.csv` | Peak/final activities, timing and per-neuron activity areas |
| `numerical_validation.csv` | Analytical error, timestep comparison and replay checks for each population/experiment |
| `parameter_sensitivity.csv` | Response summaries under one-at-a-time tau/gain changes |
| `*.png`, `*.pdf` | Stimuli, mean traces, anatomical activity heatmaps and per-neuron peak comparisons |
| `rate_model.json` | Completion status, source metadata/hashes, code/package versions, validation and artifact hashes |

Peak times are undefined for zero responses. Activity area is a numerical summary
of a trace, **not** an implemented displacement integrator or stored memory.
Delayed peaks and decaying activity after stimulation are expected from the two
successive response filters. No movement inputs, angle decoder, path integration,
steering or plasticity are implemented in this milestone.

Only `status: complete` denotes a successful simulation, validation and plotting
run. Numerical failures preserve traces and validation diagnostics. Source files
are hashed before/after computation and saved model data is hashed before/after
plotting. A dirty Git revision is accompanied by package source hashes.

Replot saved validated traces without re-running the experiments:

```bash
python -m fly_connectome simulate-plot results/pfnd-hdeltab-rate-v1.0 \
  --output results/pfnd-hdeltab-rate-replot-v1.0
```

The command verifies relative data paths/hashes inside the supplied run directory,
supports moved/copied runs, and writes to a new directory. If rendering failed
after data validation, `data_validated: true` permits recovering the plots.

## Subcritical PFNd recurrence experiments

Repeat the **exact saved feedforward stimulus protocol** with PFNd recurrence:

```bash
python -m fly_connectome simulate-recurrent results/pfnd-hdeltab-rate-v1.0 \
  --census results/pfnd-inputs-v1.0 \
  --output results/pfnd-hdeltab-recurrent-v1.0
```

This is offline and requires complete, hash-validated feedforward and census
runs. Target body IDs, types and instances, dataset UUID and recorded edit/mutation
metadata must agree. The recurrent matrix comes from all census edges whose
source and target belong to the saved PFNd population, including every positive
weight and all receiving regions. In the reviewed data this is **847 pairs and
8,109 contacts**, with zero reported self-contacts. No diagonal connections are
invented and no inputs are excluded based on region or reconstruction status.

The model adds `PFNd @ R` to PFNd input, where
`R[pre, post] = recurrent_gain × recurrent_contact_count`. Both forward and
recurrent coupling are assumed excitatory. Recurrent gain is independent of the
forward gain, and no per-neuron normalization is imposed. The shared time
constant, timestep, duration, external stimuli, baseline, initial activity,
feedforward weights and no-noise setting are taken from the feedforward run.
Each neuron still has one activity value pooling its regional inputs. There is
no added saturation, explicit transmission delay, hDeltaB feedback or recurrence.

The default gain sweep is `0, 0.0005, 0.001, 0.002`; override it with
`--recurrent-gains`, including zero as a required control. The zero-gain traces
must reproduce the saved feedforward traces to CSV round-trip precision
(`rtol=1e-12`, `atol=1e-14`). The solver is separately tested for bitwise equality
between zero recurrent coupling and its original feedforward code path.

All gains are checked **before** the output directory is created. For these
nonnegative couplings, the recurrent feedback spectral radius must be below 1;
the Euler update's spectral radius must also be below 1. The raw matrix's spectral
radius is approximately `219.725`, giving a critical gain of approximately
`0.00455115` per contact. Gains at or above the stability boundary are refused.
The slowest PFNd network mode has predicted time constant
`tau / (1 - recurrent_gain * raw_spectral_radius)`, distinct from the unchanged
intrinsic neuron time constant. These checks constrain this provisional model,
not biological coupling strength.

Every condition is checked against a continuous-time matrix-exponential reference
for the piecewise-constant stimulus. Because inputs, activity and weights are
nonnegative, ReLU is the identity on the trajectories, so this linear reference
applies. It uses a scaling/squaring Taylor calculation implemented with NumPy,
independent of Euler stepping. The zero-gain reference is also checked against
the original closed-form feedforward solution. Analytical and half-timestep
errors must each be at most 2% of the population block's peak, half-timestep
analytical error must not increase, and deterministic replay must match exactly.

Comparison metrics have operational definitions saved in the manifest:

- **Recruitment:** PFNd neurons never externally stimulated during the trial
  whose peak activity exceeds `0.001 a.u.`. This is not a physiological firing
  threshold; individual peak values remain saved for alternative thresholds.
- **Decay:** time after the last stimulus offset until the largest activity in
  a population remains at or below 1% of that population's whole-trial peak.
  Unobserved crossings and zero-response cases are blank, not proof of memory.
- **Amplification:** population maximum single-neuron activity divided by its
  corresponding feedforward maximum; undefined when the reference is zero.
- **Pattern change:** cosine similarity between vectors of per-neuron temporal
  hDeltaB maxima and the feedforward maxima. These peaks need not be simultaneous
  and do not encode a calibrated heading or travel angle.

The new directory contains `raw_recurrent_matrix.csv`, `stability.csv`,
`comparison_summary.csv`, `neuron_comparison.csv`, `numerical_validation.csv`,
`stimuli.json` and `recurrent_model.json`. Each `gain_*` directory contains its
own configuration, raw/effective forward and recurrent matrices, per-experiment
drive/activity CSVs, validation tables, plots and `rate_model.json`. Root-level
`*_comparison.{png,pdf}` plots overlay the gain conditions for each experiment;
`recurrence_summary.{png,pdf}` compares amplification, recruitment and decay.
Only `status: complete` denotes a successful whole sweep. All source artifacts
and manifests are checked again at the end; existing runs are preserved.

Replot the cross-gain comparisons from saved traces:

```bash
python -m fly_connectome simulate-recurrent-plot results/pfnd-hdeltab-recurrent-v1.0 \
  --output results/pfnd-hdeltab-recurrent-replot-v1.0
```

Individual gain conditions support `simulate-plot` as well. Both replot paths
verify data hashes and support relocated runs. Increased transient persistence
in this stable network should not be interpreted as a displacement integrator
or home-vector memory.

For figures containing only the two time-dependent activity heatmaps (PFNd and
hDeltaB), add `--heatmaps-only` to either replot command:

```bash
python -m fly_connectome simulate-plot results/pfnd-hdeltab-rate-v1.0 \
  --heatmaps-only --output results/pfnd-hdeltab-rate-heatmaps-v1.0
python -m fly_connectome simulate-recurrent-plot results/pfnd-hdeltab-recurrent-v1.0 \
  --heatmaps-only --output results/pfnd-hdeltab-recurrent-heatmaps-v1.0
```

This omits the stimulus and population-mean subplots and the separate peak-profile
summary. It retains neuron labels, time axes and the original per-panel activity
scales. The recurrent command produces one set per `gain_*` condition. These
commands read saved traces, create new PNG/PDF copies, and do not rerun or modify
the simulations. The selected format is recorded in `replot.json`.

## PFNv expansion and combined feedforward experiments

Add the exact `PFNv` population to the original extraction:

```bash
python -m fly_connectome expand-pfn results/pfnd-hdeltab-v1.0 \
  --output results/pfn-hdeltab-v1.0
python -m fly_connectome columns-pfnv results/pfn-hdeltab-v1.0 \
  --output results/pfnv-hdeltab-columns-v1.0
python -m fly_connectome simulate-pfn results/pfn-hdeltab-v1.0 \
  --output results/pfn-hdeltab-rate-v1.0
python -m fly_connectome simulate-plot results/pfn-hdeltab-rate-v1.0 \
  --heatmaps-only --output results/pfn-hdeltab-rate-heatmaps-v1.0
```

Only `expand-pfn` uses the server and local credential. It checks dataset UUID
and recorded edit/mutation metadata, exact type inventory, the live PFNd and
hDeltaB annotations, and every PFNd → hDeltaB weight against the original
extraction. It saves a new extraction and preserves the baseline. Every positive
PFNv → hDeltaB connection is included, with no reconstruction, hemisphere, ROI,
or compartment filters. Full axes retain zero-weight pairs. In the reviewed
MaleCNS data:

| Source population | Neurons | hDeltaB targets | Positive pairs | Contacts |
| --- | --- | --- | --- | --- |
| PFNd | 40 | 19 | 432 | 20,165 |
| PFNv | 20 | 19 | 126 | 4,344 |

Each source population reaches all 19 target neurons, and every source neuron
has at least one reported connection. The combined matrix has 60 source rows
and 19 target columns, ordered by numeric body ID. Separate source annotations
and matrices, anatomical heatmaps, `PFNv_annotation_mapping.csv`,
`connectivity_summary.csv`, and data/artifact hashes are saved alongside it.
The offline loader reconstructs both component matrices from edge tables and
checks their combined matrix, annotations, and hashes before simulation.

`columns-pfnv` produces the same total-contact and mean-per-possible-pair heatmaps,
CSV summaries, and partner rankings as the PFNd column analysis, using PFNv
C1–C9 against hDeltaB C1–C12. Unconnected pairs remain in the mean denominator.
The annotation caveat is hidden on plots by default; `--show-column-caveat`
displays it. Each plot uses its own color scale.

PFNv instance annotations have the form `PFNv(PB05)_L2_C1`. The PB side,
glomerulus, and FB column are parsed literally and ordered by FB column, side,
then body ID. **The PFNd PB-to-FB formula is not applied to PFNv.** Examples
include L9/C9 and R2/C9, and different PB glomeruli can share an FB column label.
`PB05` is part of the instance prefix, not the receiving PB glomerulus. These
indices have not been calibrated to heading angles or aligned across types.

The combined model uses the same provisional defaults as the initial
feedforward model: zero baseline and initial activity, no noise, ReLU,
`tau = 0.1 s`, `dt = 0.001 s`, and `gain = 0.001/contact`. Its equations are:

```text
tau * d(PFNd)/dt   = -PFNd   + ReLU(I_d)
tau * d(PFNv)/dt   = -PFNv   + ReLU(I_v)
tau * d(hDeltaB)/dt = -hDeltaB + ReLU(PFNd @ W_d + PFNv @ W_v)
```

Both source populations use the same excitatory gain per anatomical contact,
without population normalization. Counts do not determine their relative
physiological efficacy. All hDeltaB input compartments are pooled into one rate
per neuron. Recurrence, cross-population PFN connections, feedback, and explicit
upstream populations are disabled. The PFNd recurrence command currently accepts
only PFNd-only feedforward runs, so it cannot silently drop PFNv from this model.

The default protocol contains 12 experiments:

- The original six PFNd experiments, with the same names and events; PFNv is
  unstimulated and stays silent.
- PFNv left-PB L2 and right-PB R2 pulses, left-PB L2 sustained stimulation, and
  left-PB L2/L5/L8 sequences in both orders. Pulse and sequence timing matches
  the PFNd protocol. These groups are anatomical labels, not movement angles.
- A simultaneous PFNd L2 + PFNv L2 pulse, which checks summation at hDeltaB.

All events apply amplitude 1 per selected neuron. The inspected PFNd L2/L5/L8
groups each contain two neurons; PFNv L2/L5/L8 and R2 each contain one. Thus these
trials are not matched for total injected drive, and the combined trial has
three stimulated neurons. Group membership and injected drive are saved.
`--stimuli`, `--tau`, `--dt`, `--gain`, and `--duration` support explicit overrides.

PFNd, PFNv, and hDeltaB have separate activity columns, summaries, numerical
checks, and heatmaps. Full plots show the external drive, three population means,
and three heatmaps; `--heatmaps-only` keeps only those three heatmaps. As before,
the solver is checked against an independent continuous-time solution, half-dt
integration, and deterministic replay. These experiments validate propagation
through the expanded feedforward network; movement-dependent input rules and
functional angle assignments remain the next modeling step.

## Movement-driven PFN encoding experiment

```bash
python -m fly_connectome simulate-movement results/pfn-hdeltab-v1.0 \
  --output results/pfn-hdeltab-movement-v1.0
```

This offline experiment prescribes PFN activity from heading and body-relative
velocity, then integrates hDeltaB rate dynamics. It tests the transformation
through the anatomical weights conditional on the supplied encoding. It does
not model upstream signal generation or assign preferred hDeltaB angles.
The input construction follows the walking model in
[Lu et al., 2022](https://doi.org/10.1038/s41586-021-04191-x),
with the assumptions and measured results written to `experiment_notes.md`.

Positive heading angles are clockwise; body velocity is positive forward and
rightward. Head and body are aligned. The PB heading map uses L5/R5 = 0°,
L7/R3 = +90°, and 45° steps, wrapping at ±180°. It is transferred to MaleCNS
using each neuron's receiving PB annotation; FB column numbers do not assign
angles. Preferred body movement directions are PFNd L/R = −31°/+31° and
PFNv L/R = +137°/−137°. These literature-based assignments are fixed before
evaluating any hDeltaB output and saved per body in `PFN_encoding_map.csv`.

```text
H_i = (1 + cos(heading - preferred_heading_i)) / 2
projection_i = forward_velocity*cos(phi_i) + rightward_velocity*sin(phi_i)
PFN_i = H_i * (b + 5*ReLU(projection_i / reference_speed))
tau * d(hDeltaB)/dt = -hDeltaB + ReLU(PFN @ W)
```

Reference speed is 1 mm/s. PFN activity is in arbitrary units, with identical
per-neuron scaling across types. It is prescribed directly, with no PFN rate
filter. The hDeltaB time constant is the previous illustrative 0.1 s, timestep
0.001 s, and coupling `W = 0.001 × raw_contacts`. There is no normalization,
recurrence, feedback, noise, angle decoder, or integration of displacement.
This is an adaptation using our raw weights, not an exact reproduction of the
published code's connectivity preprocessing.

Two PFN baseline offsets (`b=1` and `b=0`) each run 74 independent trials:

- 8 world travel directions × 8 headings at 1 mm/s, giving 64 primary trials.
- Zero translation at all 8 headings. Travel direction is undefined at rest.
- Two additional speed checks, 0.5 and 2 mm/s, at heading/world direction 0°.

Each trial lasts 2 s, with fixed heading and translation on `[0.2, 1.2)` s.
hDeltaB starts at zero. The analysis window is `[1.0, 1.2)` s, after at least
eight hDeltaB time constants of movement. A positive PFN baseline is active from
t=0 and remains after translation stops: stationary controls need not be silent.

Outputs preserve individual neuron identities. Both raw profiles and
movement-evoked profiles are saved; the latter subtract the stationary trial
with the same heading, baseline and time window. Amplitudes are reported
separately. Primary pattern similarity is the cosine after subtracting each
profile's across-neuron mean, so spatially uniform activation does not count as
directional structure. Zero/constant centered profiles (L2 norm ≤1e−12) are
undefined. Uncentered cosines are also saved. Patterns are never shifted to
align, and no output angular mapping is fitted.

The primary score is mean similarity for same-world/different-heading pairs
minus mean similarity for different-world/same-heading pairs, at matched speed.
There are 224 unordered pairs of each kind. All measurements describe this
single connectome and model, not independent flies.

Two null controls each use 199 realizations and seed 20261020:

- **Shuffled connectivity:** permute whole source rows within each PFN type ×
  PB side, preserving group-wise target totals and row profiles as a multiset.
  One permutation is held fixed across the full condition grid.
- **Shuffled movement labels:** independently permute world-direction labels
  within each heading. Simulated inputs and responses remain unchanged, while
  their associations for the comparisons are randomized. This is not temporal
  shuffling of a trajectory.

The same permutations are used for both baseline offsets. Null scores use the
linear steady-window response, checked against the integrated movement-evoked
profiles. Matched-rest subtraction removes the baseline contribution in this
linear model, so identical evoked scores across baseline offsets are expected.
The score is not a test of absolute directional accuracy or homing.

The output includes `movement_config.json`, `conditions.csv`, encoding maps,
raw/effective weights, source provenance, `comparison_summary.csv`,
`null_comparisons.csv`, `null_permutations.npz`, `activity_summary.csv`, and
`numerical_validation.csv`. Each baseline directory contains raw/evoked steady
profiles, pair comparisons, a similarity matrix, compressed individual trial
traces, and PNG/PDF plots. Trial NPZ files contain time, prescribed PFN activity,
hDeltaB activity, heading, forward velocity and rightward velocity, with axes
listed in the configuration. The manifest hashes all data and generated files.
Numerical checks use an independent continuous-time solution, half dt, and
deterministic replay; biological expectations do not gate successful execution.

`--tau`, `--dt`, `--gain`, `--baseline-levels`, `--null-repeats`, and `--seed`
support explicit overrides. Replot a saved or relocated run without a network
connection or the original extraction:

```bash
python -m fly_connectome simulate-movement-plot results/pfn-hdeltab-movement-v1.0 \
  --output results/pfn-hdeltab-movement-replot-v1.0
```

For normalized world-invariance (world travel −90°, 0°, +90°), body-direction
sweep and heading sweep plots showing only matched-rest-subtracted activity:

```bash
python -m fly_connectome simulate-movement-plot results/pfn-hdeltab-movement-v1.0 \
  --normalized-evoked-only --output results/pfn-hdeltab-movement-normalized-v1.0
```

Each condition (row) is divided by its own maximum across the 19 hDeltaB
neurons, giving a common 0–1 color scale for comparing pattern shape. This
removes amplitude differences between conditions. Rows with a peak at or below
1e-12 remain zero. PNG/PDF plots, normalized CSVs and the original row peaks
are saved for each PFN baseline.

### Relative PFNd/PFNv weight experiments

Optional source-type weight multipliers default to 1, preserving the original
model. To isolate a sixfold PFNd multiplier while keeping raw-contact weights,
PFNv gain, prescribed inputs, timing and analysis settings unchanged:

```bash
python -m fly_connectome simulate-movement results/pfn-hdeltab-v1.0 \
  --pfnd-weight-multiplier 6 --pfnv-weight-multiplier 1 \
  --output results/pfn-hdeltab-movement-pfnd6-v1.0
```

Weights are `base_gain * contacts * source_type_multiplier`. The multipliers
do not change prescribed PFN activity. They are saved in the configuration;
the original output directory remains intact. Use the same replot and decoder
commands on this new run for corresponding figures. The Lu released code also
normalizes incoming weights separately within each PFN type/side group before
applying its factor of 6. This experiment isolates relative scaling and does
not reproduce that normalization. `--pfnv-weight-multiplier` also permits
explicit PFNv scaling experiments.

To additionally use the incoming normalization from the Lu released code:

```bash
python -m fly_connectome simulate-movement results/pfn-hdeltab-v1.0 \
  --normalize-incoming-by-group --pfnd-weight-multiplier 6 \
  --output results/pfn-hdeltab-movement-groupnorm-pfnd6-v1.0
```

For every receiving hDeltaB neuron and each of the four PFN type/PB-side
groups, divide each contact count by the group's total incoming contacts to
that target, then multiply by the type multiplier and common gain. Zero-total
groups remain zero. Thus each nonempty PFNd-side group has total effective
weight `6 * gain`, and each PFNv-side group has total `1 * gain`. This matches
the released weight preprocessing up to our retained common gain (0.001);
absolute amplitudes therefore have a different scale. Other model settings,
MaleCNS connectivity and the 19-neuron heatmap display remain our own. The
normalization option defaults off and does not modify prior saved results.

### Continuous trajectory replay (preparatory milestone)

Replay explicit movement inputs through the selected prescribed-PFN model, offline:

```bash
conda activate fly-connectome
python -m fly_connectome replay-trajectory \
  results/pfn-hdeltab-movement-groupnorm-pfnd6-v1.0 \
  --output results/pfn-hdeltab-trajectory-v1.0
```

The output directory must be new. Existing movement commands, results and
presentation exports remain intact. The command verifies the saved reference
run's data hashes and recomputes its effective weights to check agreement.
It requires incoming normalization separately per receiving hDeltaB neuron
within PFNd-L/R and PFNv-L/R, PFNd multiplier 6, PFNv multiplier 1, gain 0.001,
tau 0.1 s, and uses PFN baseline b=1. Default dt is 0.001 s; `--dt` allows
convergence checks. Heading and translation preferences reuse the saved
literature-based encoding map; no decoder is fitted or applied.

The deterministic default sequence runs for 10 s: rest, straight forward
movement, a clockwise right-angle heading turn, rightward sideways movement,
backward movement reversing the earlier world-relative direction, rest,
four forward legs forming a unit square, and final rest. The first four
moving segments return to the origin at 4.5 s; the square closes at 9 s.
hDeltaB starts at zero once, at t=0, and carries state across every boundary.

Supply `--protocol path.csv` for a custom explicit time series with columns
`time_s,heading_deg,forward_mm_s,right_mm_s` and optional `label`.
There must be at least two finite rows, starting at t=0 with strictly
increasing timestamps on the dt grid. Values are held on each half-open
interval `[time_s[k], time_s[k+1])`; there is no interpolation across angles
or velocities. At a boundary the input changes while activity remains the
terminal state of the preceding interval. The last row is a terminal input
sample and contributes no subsequent time interval. No extrapolation occurs.
Instantaneous heading changes are prescribed turns, not simulated mechanics.

Heading is degrees clockwise from arbitrary world +x. Body forward and
rightward velocities are mm/s, with head and body aligned. World +y points
rightward/downward in the trajectory plot. The external geometric conversion is
`vx = vf*cos(theta) - vr*sin(theta)`,
`vy = vf*sin(theta) + vr*cos(theta)` (trigonometry uses radians).
Integrating each held world velocity over its interval gives exact geometric
displacement in mm, up to floating-point roundoff. Return-to-origin is saved
separately as minus displacement from the starting origin; its direction is
undefined at the origin. These external references never drive the network
and are not neural memory.

Exports include `protocol.csv`, sampled inputs and geometry in `trajectory.csv`,
`segment_boundaries.csv`, and all prescribed PFN rates, hDeltaB drive, raw Euler
activity and exact held-drive activity in `activity.npz`. Neuron IDs and
anatomical orders are saved. `trajectory_inputs.png/pdf` shows the path and
inputs; `raw_activity.png/pdf` shows PFNd, PFNv and hDeltaB over time, with one
unmodified amplitude scale per population over the entire sequence.
`trajectory_config.json`, `trajectory_model.json`, `numerical_validation.json`
and `experiment_notes.md` record conventions, parameters, hashes and limitations.

No independently peak-normalized rows enter temporal amplitude analysis.
No stationary subtraction is used: changing heading changes baseline PFN
activity, so the fixed-heading stationary reference from independent trials
does not apply. A future movement-evoked comparison would need continuous
zero-translation replay with the same heading history, timing and initial
conditions, explicitly described as a counterfactual input decomposition.

The run checks Euler versus exact held-drive dynamics, half-dt sensitivity,
deterministic replay, the existing fixed-condition solver, and geometric
segment endpoints. Tests additionally verify coordinate signs, known path
closure, stationary equilibrium and continuation with nonzero initial states:

```bash
python -m pytest -q tests/test_trajectory.py tests/test_movement.py
```

This establishes a numerically checked continuous feedforward replay pipeline.
Numerical correctness is separate from biological validity. Slow hDeltaB
relaxation is a leaky response to recent input, not displacement integration.
Before neural home-vector modeling, the model needs an explicit neural
accumulation mechanism, independently calibrated coordinate/readout mapping,
retention and reset rules, and validation across duration, speed, turns,
closure and perturbations. Upstream PFN generation, biological time constants,
and behavioral homing remain unvalidated; no spatial learning is implemented.

### Published hDeltaB angular decoder

Apply the decoder from the [Lu et al. model notebook](https://github.com/druckmann-lab/Translational-velocity-and-heading-model/blob/main/Translational%20Velocity%20and%20Heading%20Simulation%20Runs.ipynb)
to a saved movement run:

```bash
python -m fly_connectome decode-movement results/pfn-hdeltab-movement-v1.0 \
  --output results/pfn-hdeltab-movement-decoder-v1.0
```

The authors group 19 neurons into 14 named positions, average duplicate names,
and compute an activity-weighted circular average. The anatomical names and
multiplicities in their `NEURON_LABELS.csv` match our MaleCNS inventory exactly;
transferring their functional interpretation remains a modeling assumption.
These positions differ from the 12 FB C labels. The decoder preserves their
fitted angular offset of −10.62784572061546° and also saves the unshifted phase;
it does not fit angles to our results. That offset is not a MaleCNS physiological
calibration. This provides a Fig. 4d model analogue; Fig. 4h instead uses eight
imaging ROIs with per-fly offset correction.

Separate output includes the explicit body-ID mapping, raw and movement-evoked
angles, resultant lengths, primary-grid plots, and provenance with hashes.
Zero/cancelled vectors have undefined angles. Stationary controls have no true
travel direction. The original simulation files are verified and reused.

## Anatomical investigation and next modeling milestone

The two-body [coordinate and visualization walkthrough](docs/vdeltae_coordinate_run_walkthrough.md)
documents the implemented `fly_connectome.vdeltae_spatial_pilot` workflow. It
extracts FB-marked synapse coordinates for the audited vDeltaE/hDeltaG probe,
preserves cached unhealed morphology, checks saved counts and dataset metadata,
and writes descriptive spatial/layer tables. Offline figure exports include
native XYZ projections, site distributions and a separate mesh vertex preview,
with fresh output directories and verifiable manifests. The walkthrough gives
the live authentication block and offline run/export verification commands.
This remains a two-neuron anatomical pilot: it assigns no physical column map,
effective connection signs or new neural dynamics.
For the implemented [FB context overlay](docs/vdeltae_fb_mesh_context_walkthrough.md),
call `export_coordinate_pilot(source, fresh_output, mesh_overlay=True)` to draw
faint projected mesh triangles behind the sites and full unhealed skeletons.
The default remains mesh-free; range diagnostics and transform provenance are
saved with overlays, and the mesh is not used for containment or column mapping.
The [full-population walkthrough](docs/vdeltae_population_walkthrough.md) extends
this pipeline to all 18 audited vDeltaE and eight hDeltaG bodies via
`run_spatial_data_probe(..., full_population=True)`. Coordinate extraction inherits
that verified selection; mesh-context exports add compartment overviews,
per-body spatial profiles and paginated histograms while preserving pilot defaults.

To reproduce the hΔG output-column assignments for the home-vector replay,
run this offline against the saved coordinates and circuit:

```bash
python -m fly_connectome.hdeltag_column_map \
  results/vdeltae-hdeltag-population-coordinates-20261030 \
  --circuit results/cx-sugar-reliable-return-training-seed0-20261113/circuit.json \
  --output results/hdeltag-column-map
```

`landmark_distances.csv` records the site counts, XYZ centers, and distances
from each axonal center to all eight dendritic landmarks. The command filters
to layer-6 presynaptic sites on axons and postsynaptic sites on dendrites,
converts coordinates to micrometers using the archive's scale, then computes
coordinate-wise medians and repeats the calculation with means. Both center
definitions recover the same four-column shift. Distances are between synapse
cloud centers. Physical column boundaries and alignment to world heading are
outside this calculation. `manifest.json` records source and script hashes.

To set up the matched-square replay and calculate its trajectory-only
predictions:

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_replay_setup \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --output results/hdeltag-replay-setup
```

Each of four rotations includes a wait and two traversals of the same
one-millimeter square in opposite directions. All three histories join the
same straight continuation after four seconds. The setup checks equality of
the continuation controls, encoded PFN inputs, and true home vectors.
`design.json` saves the exact protocols. `trajectory_predictions.csv` saves
the exact home vector, leaky outward displacement, and delayed travel angles
every 0.1 seconds during the continuation. The leak times and delays define
the candidate predictions before any neural activity is inspected.

To measure the hΔG bump on those paths with the frozen standard checkpoint:

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_replay \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --setup results/hdeltag-replay-setup \
  --column-audit results/hdeltag-column-map \
  --output results/hdeltag-replay-frozen-standard
```

`replay_traces.csv` contains the eight column activities, population mean,
first-harmonic amplitude and phase, and the existing affine home-vector readout.
`square_pair_comparison.csv` gives the difference between the two bump vectors
and compares their unsigned phase separation with the trajectory-only
predictions. Unsigned separation is independent of the angular origin and
handedness of the anatomical frame. Interpret phase together with amplitude.
The per-heading plots show the phase comparison, amplitudes, and decoded
separation.

To check whether the measured bump difference keeps a fixed direction while
decaying exponentially, run the offline comparison on a completed replay:

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_difference \
  --replay results/hdeltag-replay-frozen-standard \
  --output results/hdeltag-difference
```

The comparison uses each heading's initial difference vector as its reference.
The parallel component starts at one and the perpendicular component starts at
zero. Under ideal leak, the first decays exponentially and the second stays
zero. The command writes both components, their magnitude, and comparisons to
the leak times already specified in the replay design. It uses the saved replay
and its linked design file.

For the matched-pause control, run the setup command with
`--continuation pause --output results/hdeltag-replay-pause-setup`. Replay that
setup with the same checkpoint and column audit, using
`--output results/hdeltag-replay-pause`. Compare the completed replays offline:

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_continuations \
  --straight results/hdeltag-replay-frozen-standard \
  --pause results/hdeltag-replay-pause \
  --output results/hdeltag-continuations
```

The comparison checks that both arms use the same histories, heading, sample
grid, checkpoint, column order, and initial bump difference. The plot puts the
difference length and perpendicular component from both arms on the same axes.
`continuation_summary.csv` records the peak in the first second and the
remaining difference at the end of the continuation.

To vary turning and stopping independently after a 0.5 s common walking
lead-in, run the frozen turn/stop replay:

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_turn_stop \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --column-audit results/hdeltag-column-map \
  --output results/hdeltag-turn-stop
```

At the branch, the body either holds its heading or turns 45° clockwise,
and the fly either continues along the same world path or stops translating.
The run checks that turning preserves the world path within each speed
condition and that the four arms have identical hΔG activity and decoded
vectors through the branch sample. `turn_stop_traces.csv` starts at square
closure. `turn_stop_summary.csv` reports the lead-in peak and the largest
turning, stopping, and interaction contrasts in the first second after
the branch, relative to the initial bump difference.

To repeat the same four conditions without slowing at square closure, add
`--lead-in-speed 1 --reference results/hdeltag-turn-stop` and use a fresh
output directory. The speed stays at 1 mm/s during the lead-in and in the
subsequent walk arms. `lead_in_speed_comparison.png` and its companion CSV
compare the two runs through the 0.5 s lead-in, before either turn/stop
intervention.

To compare squares walked with a turning body against squares walked while
holding the eventual lead-in heading:

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_fixed_heading \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --column-audit results/hdeltag-column-map \
  --output results/hdeltag-fixed-heading
```

Both conditions follow the same world paths at 1 mm/s and receive identical
PFN inputs after square closure. The fixed-heading condition changes the
heading and body-relative motion signals during the square. The traces
include the final second before closure, and the summary reports both the
absolute bump difference at closure and its peak in the first half-second.

To vary only the shared travel direction after the fixed-heading squares,
add `--vary-continuation` and use a fresh output directory. The four
continuations are forward, rightward, backward, and leftward at 1 mm/s.
The protocol holds body heading fixed and reuses the same square histories
for each direction. The run checks that hΔG activity agrees through the
closure sample. The `continuation_direction_*` outputs compare the bump
differences and report both body heading and world travel direction.

Use `--shared-final-edge` in a fresh output directory to replay opposite
loops around adjacent squares. Both flies move forward along the same last
edge from 3 to 4 s and continue at the same heading and speed past square
closure. The code checks that their PFN inputs and true home vectors match
from 3 s onward. The `shared_final_edge_*` outputs mark both the onset of
shared input and square closure, and report the bump difference across both.

To test the complementary case, replay four histories with identical PFN
input after the first four seconds. Forward and rightward walks should each
leave a 4 mm home-vector offset relative to waiting, while a closed square
should leave zero offset.

```bash
python -m fly_connectome.home_vector.analysis.hdeltag_displacement \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --column-audit results/hdeltag-column-map \
  --output results/hdeltag-displacement
```

The script calibrates one rotation or reflection and one amplitude scale
using the two displacement probes at 0° when shared movement begins. It
holds this transform fixed across times and test headings. The network and
its whole-network decoder stay frozen. `displacement_traces.csv` contains
the exact, hΔG, and whole-network vector differences and errors. The plot
shows vector RMSE across the four test headings with individual errors in
faint lines. `calibration.json` records the anchors and fitted transform.

### Survey the anatomical PFL3 steering circuit

```bash
python -m fly_connectome.home_vector.pfl3_anatomy \
  results/cx-home-vector-vdeltai_b-data-20261218 \
  --output results/pfl3-anatomy
```

The survey verifies the prepared circuit's MaleCNS snapshot and retrieves
EPG, EPGt, Delta7, FC2A/B/C and PFL3 annotations, all incoming Segment contacts
onto FC2 and PFL3, and all outgoing PFL3 contacts. It checks incoming contact
totals against the annotated postsynaptic counts. The output tables include
PFL3 bridge and fan-shaped body annotations, LAL output laterality derived
from regional contact counts, FC2 and EPG column annotations, body-level
input matrices, and input counts by projection and region. The home-vector
circuit's body IDs identify its direct projections and two-edge routes
through FC2 to PFL3. Anatomical column labels do not yet assign functional
angles; synaptic counts do not determine physiological strengths.

To regenerate the analysis without querying neuPrint, use
`--contacts-from results/pfl3-anatomy-live-20261218` with a fresh output
directory. The saved survey's body-level contacts are verified first.

### Audit PB heading inputs to PFL3 and PFNs

```bash
python -m fly_connectome.home_vector.pb_heading_audit \
  results/cx-home-vector-vdeltai_b-data-20261218 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --output results/pb-heading-audit
```

The survey retrieves the contacts from EPG, EPGt and Delta7 to Delta7, PFL3,
and the existing PFNd/PFNv cells, checking the previously surveyed PFL3 pairs
and the prepared PFN heading assignments. It extends the Lu et al. PB
convention to EPG annotations as a hypothesis. The contact-weighted first
harmonic of the prescribed EPG cosines gives a static input phase to each
Delta7 neuron, normalized by its total EPG/EPGt PB contacts. The predicted
inhibitory influence reverses that phase by 180 degrees. The analysis sums
these signed Delta7 contributions and direct EPG contributions, weighted by
PB contact counts, to estimate heading input preferences for PFNs and PFL3.
It excludes Delta7 recurrence and other inputs from this phase calculation.
The output is an anatomical prediction under assumed cosine tuning and
equal per-contact efficacy, rather than a simulation of compass dynamics.
`heading_offset_summary.csv` compares these predictions against the literal
PB annotation convention. For offline replay, add
`--contacts-from results/pb-heading-audit-live-20261218`.

### Compare FC2 inputs across anatomical FB columns

```bash
python -m fly_connectome.home_vector.fc2_column_audit \
  results/pfl3-anatomy-survey-20261218 \
  --output results/fc2-column-audit
```

The audit retrieves individual FC2-to-PFL3 contact coordinates and all FC2
presynaptic and PFL3 postsynaptic sites in the FB. Standard-confidence
contact counts must reproduce the earlier body-level matrix. Median native
coordinates describe the FC2 contacts and the independently queried FB input
sites. `pfl3_pair_comparisons.csv` reports their separations and total
variation between contact-fraction profiles (zero for identical profiles,
one for disjoint profiles). A minimum-total-variation one-to-one assignment
matches left- and right-projecting PFL3 bodies using FC2 profiles alone;
`pfl3_profile_matched_pairs.csv` compares the resulting anatomical labels
and positions. Native x ranks are geometric orderings, not angular
assignments. The plot shows individual FB contacts and body-level FC2
profiles. For offline replay, add
`--contacts-from results/fc2-column-audit-live-20261219`.

### Construct and check prescribed FC2 goal-bearing activity

```bash
python -m fly_connectome.home_vector.analysis.fc2_goal_input \
  results/pfl3-anatomy-survey-20261218 \
  --column-audit results/fc2-column-audit-survey-20261219 \
  --pb-audit results/pb-heading-audit-survey-20261218 \
  --output results/fc2-goal-input
```

This offline benchmark compares the forward and reverse annotation and
native-x orderings of the twelve verified PFL3 pairs with the published
heading preferences. It chooses the smallest heading RMSE after applying the
circular mean of the heading differences as a common rotation, and applies
that rotation to the published goal angles.
The spatial prescription assigns FC2 cells to their annotated column's goal
angle, interpolating between the two PFL3 pair centers for subdivided C3,
C5 and C7 using independently measured FC2 output x. The projection
prescription takes the contact-weighted circular mean of the target angles.
Each FC2 cell receives `0.5 * (1 + cos(G - phi))`. Both schemes sweep `G`
through 360 degrees and sum rates weighted by the saved FC2-to-PFL3 contact
matrix. The output includes per-cell preferred angles, prescribed rates,
input curves, peak-angle errors, paired differences and the largest angular
gap between neighboring preferences on each output side. Normalized modulation
is twice the sinusoid amplitude after dividing by total incoming FC2
contacts. The projection prescription uses the same contacts in its
construction and evaluation, so its agreement is an internal consistency
check. These are static input predictions with no fitted firing parameters.

### Run the PFL3 steering circuit in the home-vector firing model

```bash
python -m fly_connectome.home_vector.analysis.pfl3_neural_steering \
  results/pfl3-anatomy-survey-20261218 \
  --pb-audit results/pb-heading-audit-survey-20261218 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --output results/pfl3-neural-steering
```

This open-loop experiment uses `HomeVectorNetwork` with 24 dynamic PFL3 cells
and prescribed EPG/EPGt, Delta7, and FC2 activity. The PFN encoder remains
specific to movement inputs. Heading-dependent compass activity uses the
PB audit's phases and modulation, with negative Delta7 coefficients;
FC2 uses the chosen goal prescription. PB heading contacts and the saved
FC2-to-PFL3 contact matrix supply the feedforward connections. Each type
projection is normalized by its mean contact count per PFL3 cell, as in the
existing home-vector circuit. PFL3 recurrence and other inputs are omitted
in this initial experiment. The default bias and time constant are 0.1 and
0.1 s; the existing ReLU rate equation is integrated with a 2.5 ms timestep
for one second, with a check against the constant-input analytical solution.

The sweep crosses sixteen goal bearings with heading errors every five
degrees. `steering_summary.csv` reports corrective-turn direction agreement
for errors of 15–165 degrees in either direction, correlation with the
published steering imbalance, residual imbalance at alignment, and inactive
cell fraction. `goal_bearing_summary.csv` records the same measures by goal
bearing and the nearest attracting zero crossing if present. Rate units are
arbitrary. To investigate threshold dependence, use `--schemes spatial
--biases -0.5 -1 -1.5 -2`; to test Delta7 influence, use `--schemes spatial
--delta-gains 0 0.5 1.5`. Use distinct output directories. No training or yaw
gain calibration is performed in this open-loop benchmark.

### Test closed-loop returns with dynamical MaleCNS PFL3 steering

```bash
python -m fly_connectome.home_vector.analysis.pfl3_neural_return \
  results/pfl3-neural-bias-review-20261220 \
  --biases 0.1 -1 --output results/pfl3-neural-return
```

This benchmark loads a verified open-loop steering circuit and uses the
same kinematic walker as the published-controller benchmark. It supplies
true heading and goal bearing to the clamped compass and FC2 inputs. A
one-second fixed-input initialization settles PFL3 before movement. Each
10 ms walker step reads the current right-minus-left PFL3 rate imbalance
and advances the neural state by four 2.5 ms steps with the current inputs.
The state is carried across movement steps using the shared recurrent rate
equation, including when the input angles change.

For each preselected configuration, the yaw multiplier matches the RMS
published yaw magnitude to the RMS model imbalance on the frozen open-loop
grid. The open-loop predictions must reproduce the stored sweep before
calibration. No return outcomes are used to choose the gain. The default
configuration uses the spatial goal prescription, bias -1, Delta7 gain 1.
The original 28 and separate 96 comparison starts use the same walk speed,
arrival radius and time limit as the published controller. The output
includes per-start arrival, closest-approach and distance statistics, the
calibration values, trajectories and a matched plot of the original starts.

To connect a frozen home-vector estimate to the same steering circuit:

```bash
python -m fly_connectome.home_vector.analysis.pfl3_neural_return \
  results/pfl3-neural-bias-review-20261220 \
  --training results/vdeltai_b-expanded-seed3-u500 --checkpoint-update 450 \
  --output results/pfl3-neural-decoded-return
```

This crosses exact versus decoded goal bearing with published versus
dynamical PFL3 steering. Each decoded arm starts with the same 4 mm outbound
replay and advances the frozen home-vector network from the actual return
movement. The angle of its decoded vector supplies FC2 goal bearing in the
neural controller. True heading still supplies the compass prescription.
The initial PFL3 settling period holds the outbound home-vector state fixed;
thereafter both neural states advance with every walker step. If the decoded
vector length is below 1e-6 mm, FC2 activity and yaw are zero while the PFL3
state continues to evolve. The steering calibration uses the original
open-loop grid. The training checkpoint and its hash are recorded in the
manifest, and no parameters are updated during the returns.

### Replay frozen home-vector activity through anatomical FC2 inputs

```bash
python -m fly_connectome.home_vector.analysis.fc2_feedforward_replay \
  results/vdeltai_b-expanded-seed3-u500 --checkpoint-update 450 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --output results/fc2-feedforward-replay
```

This benchmark uses the verified incoming FC2 contacts from the frozen
home-vector circuit. It replays the original network once for each path
suite and applies the shared ReLU/exponential-Euler rate update to FC2
with zero recurrent coupling, bias 0.1 and tau 0.1 s. All included source
neurons are annotated as cholinergic; their connections use positive unit
coefficients and the existing per-type projection normalization. Three
conditions use recurrent-population input, direct PFN input, or both.
The frozen parent and its decoder retain their exact parameters.

The rotated straight/curved paths and the four matched-history probes
provide geometric home vectors and current movement bearings. The spatial
FC2 prescription gives a reference cosine pattern for each true goal
bearing. A fixed cosine/sine harmonic with a separate mean level for each
FC2 type estimates the phase of the driven activity; the reference pattern
must recover its supplied angle. Angular errors are measured when the
true home distance is at least 1 mm, and travel error additionally requires
nonzero translation. The matched-history analysis checks identical sampled
inputs after four seconds and reports the forward/rightward goal-bearing
separation. The output includes the measured edges, replay protocols,
sampled activities, phase metrics, and plots. No parameters are trained.

The replay can also compare the frozen learned home-vector coefficients
with their stored initialization prior (`--home-weights initial-prior`) or
positive contact weights (`--home-weights scaled-contacts`, coefficient 1
for PFN edges and 0.1 for recurrent edges). Both retain the learned intrinsic
biases and time constants, isolating the coefficient substitution. For an
unscaled contact-count test, use `--home-weights unit-contacts --stability-only`
to record the one-second straight-walk activity probe. The coefficient audit
also reconstructs the actual starting weights of the last fine-tuning from
its verified parent checkpoint and records per-edge and group differences.
The original decoder is retained as a diagnostic in the reset experiments;
its error after substitution measures the old readout's compatibility with
the changed activity.

### Assay connection strengths from the frozen home-vector circuit to FC2

```bash
python -m fly_connectome.home_vector.analysis.fc2_connection_assay \
  results/vdeltai_b-expanded-seed3-u500 --checkpoint-update 450 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --output results/fc2-connection-assay
```

This assay retains the learned home-vector dynamics and the measured
recurrent-population-to-FC2 edges. FC2 uses the same positive bias, time
constant and feedforward rate update as the preceding replay. It compares
unit coefficients, a fitted common positive gain, individual coefficients
bounded between half and twice that gain, and unrestricted nonnegative
individual coefficients. All fits minimize squared error from the spatial
FC2 prescription on the fit paths at true home distances of at least 1 mm.
The validation, test and matched-history paths are evaluated with those
fixed coefficients. The explicit decoder remains a reference measurement.
The fit uses exponentially filtered presynaptic activities because the
positive inputs and bias keep the ReLU in its linear region. Each condition
is checked against the common neural update on one path per suite.
Outputs include the fitted coefficients, sampled FC2 activity, activity
RMSE, bearing errors and matched-history separation. The unrestricted fit
can assign zero or very large coefficients, so assess activity errors and
coefficient magnitudes alongside angular accuracy.

### Survey all incoming FC2 projections

```bash
python -m fly_connectome.home_vector.fc2_input_audit \
  results/cx-home-vector-vdeltai_b-data-20261218 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --output results/fc2-input-audit
```

This offline survey inventories every archived incoming FC2 contact and
checks the totals against the annotated postsynaptic counts. It distinguishes
the existing recurrent and PFN inputs, FC2-to-FC2 connections, and other
presynaptic populations, retaining their transmitter annotations. Tables
report counts by receiving FC2 type and column, and the number of targets
reached by each source cell. The magnitude of the contact-weighted circular
mean of the target cells' spatial preferred angles quantifies the angular
concentration of each projection. The coefficient of variation of each
source cell's fraction of target input contacts, including zero entries,
also quantifies how evenly it innervates the target population. These
statistics describe anatomical coverage using a provisional angular map.
Transmitter annotations and contact counts alone cannot establish synaptic
sign or physiological efficacy.

### Survey FB5A and its feedback connections with FC2

```bash
python -m fly_connectome.home_vector.fb5a_audit \
  results/cx-home-vector-vdeltai_b-data-20261218 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --output results/fb5a-feedback-audit
```

This query retrieves all incoming and outgoing contacts of the FB5A neurons
from the same MaleCNS snapshot as the circuit and PFL3/FC2 survey. Add
`--contacts-from results/fb5a-audit-20261222` to reproduce the analysis
offline from the archived raw data. Incoming totals are checked against
the FB5A postsynaptic annotations, and overlapping connections are checked
against the earlier FC2/PFL3 queries. The report identifies connections with
the recurrent home-vector network, PFNs, FC2, PFL3, compass and FB5A itself.
It includes partner-type and individual-cell contact counts, regional counts
(which can overlap across nested ROIs), and FC2 column coverage and angular
concentration in both directions. In the outgoing tables, transmitter labels
describe the postsynaptic partner. FB5A's own transmitter annotation is in
the neuron inventory.

### Test FC2-FB5A feedback in the common firing model

```bash
python -m fly_connectome.home_vector.analysis.fb5a_feedback \
  results/vdeltai_b-expanded-seed3-u500 --checkpoint-update 450 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --anatomy results/fb5a-feedback-audit-20261222 \
  --fitted results/fc2-connection-assay-20261222 \
  --output results/fb5a-feedback-replay
```

This assay uses the measured reciprocal FC2-FB5A contacts, normalized by
the mean contact count of each directed cell-type projection per target
cell. FC2-to-FB5A coefficients are positive one and FB5A-to-FC2 coefficients
are negative with magnitudes 0, 0.1, 1, 3 and 10, testing the putative
inhibitory sign. Both populations use the common firing equation with
bias 0.1 and time constant 0.1 s. The initial assay isolates the reciprocal
loop, with direct FC2/FB5A within-population recurrence and connections
between FB5A and other populations excluded.

The stimulation benchmark uses uniform tonic input 0.5 and supplies an
additional unit of drive for one second to FC2 cells within 30 degrees of
each of twelve supplied stimulation centers. It compares pre-stimulation
and late-stimulation activity by angular distance. The frozen movement
replays use the same rotated and matched-history paths as the previous
connection-strength assay, with the unit, common-gain and bounded fits held
fixed across all five feedback gains. Zero-feedback conditions are checked
against the saved previous replay activities. Outputs include anatomical
weights, sampled FC2 and FB5A rates, suppression by distance, bearing error,
activity RMSE, and matched-history separation. No new weight fitting is
performed, so the comparison measures the effect of introducing feedback
into the previously established input conditions.

### Survey omitted hDelta inputs to FC2 and FB5A

```bash
python -m fly_connectome.home_vector.fc2_hdelta_audit \
  results/cx-home-vector-vdeltai_b-data-20261218 \
  --survey results/pfl3-anatomy-survey-20261218 \
  --fb5a results/fb5a-feedback-audit-20261222 \
  --goal-input results/fc2-goal-input-survey-20261219 \
  --output results/fc2-hdelta-audit
```

This survey retrieves all incoming and outgoing contacts of hDeltaL,
hDeltaH and hDeltaE from the same MaleCNS snapshot as the preceding
anatomical surveys. Add `--contacts-from results/fc2-hdelta-audit-20261222`
to reproduce the analysis offline. Incoming totals are reconciled against
the candidate neuron annotations, and overlapping FC2, PFL3, FB5A and
intercandidate connections are cross-checked. The tables identify which
existing circuit populations drive the candidates, their feedback to the
existing circuit, and their routes to FC2, FB5A and PFL3. Two-hop path counts
enumerate distinct presynaptic/relay/postsynaptic triples. They measure
anatomical connectivity, without weighting paths by physiological efficacy.
FC2 output profiles report angular concentration using the previously
established spatial goal-angle mapping. In outgoing tables the transmitter
column describes the receiving partner's annotation.

### PFL3 steering with exact heading and goal bearing

```bash
python -m fly_connectome.home_vector.analysis.pfl3_steering \
  --output results/pfl3-ideal-steering
```

The heading sweep uses the 12 left and 12 right PFL3 model cells from
[Mussells Pires et al.](https://doi.org/10.1038/s41586-023-07006-3), with
the fitted constants and angle convention from their
[Figure 4 code](https://github.com/MaimonLab/Converting_allo_goal_to_ego_steering/blob/main/analysis/model.py).
Heading error is goal bearing minus heading, wrapped to a signed angle with
clockwise positive. Compare the side-specific peaks with the approximate
±70° peaks reported from calcium imaging in Figure 5d.

In the walker benchmark, the simulator supplies the heading and updates the
bearing to a fixed goal at each step. The right-minus-left summed rate
sets yaw through a fixed gain. Walk speed, yaw gain, and the 0.25 mm arrival
radius are simulation settings. The radius defines trial termination.
`heading_sweep.csv` and `sweep_summary.json` record the open-loop response.
`walker_traces.csv`, `walker_summary.csv`, and `ideal_steering.png` record
the closed-loop benchmark.

To compare the same walker with the frozen home-vector decoder supplying
the goal bearing:

```bash
python -m fly_connectome.home_vector.analysis.pfl3_decoded_return \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --output results/pfl3-decoded-return
```

An outbound straight walk from the goal initializes the checkpoint state.
At return onset the walker is assigned one of the benchmark's starting
headings. PFL3 receives the simulator heading in both arms and either
the true goal bearing or the angle of the decoded home vector. In the
decoded arm, each turn and step updates the PFN inputs at the checkpoint
timestep before the next steering decision. The walker speed, yaw gain,
arrival radius, and trial duration match the exact-bearing benchmark.
`return_summary.csv` records initial yaw, closest approach, and arrival
for each paired trial. `return_traces.csv` records the bearings and paths.

### vDeltaE contributions to the frozen home-vector readout

```bash
python -m fly_connectome.home_vector.analysis.vdeltae_readout \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --anatomy results/vdeltae-hdeltag-population-coordinates-20261030 \
  --output results/vdeltae-readout-audit
```

Each straight or curved path is replayed at six evenly spaced rotations.
The true home vectors average to zero across rotations at every replay time.
`cell_contributions.csv` records each vDeltaE body's rate times its original
decoder weight vector, averaged across rotations and over 7–16 s. It also
reports the RMS variation around the rotation mean at matched path times and
both sets of readout coefficients. The column tokens come from the saved
MaleCNS annotations. A coefficient vector describes how a cell's rate enters
the decoder and cannot establish the cell's anatomical angle or preferred heading.
`population_contributions.csv` shows how the cell types and intercept sum to
the mean error.

The refit predicts the original decoder's residual from the vDeltaE rates,
with the intercept, other readout coefficients, and recurrent dynamics fixed.
It chooses the ridge penalty on a separate set of starting rotations and turn
rates. `heldout_scores.csv` reports vector and bearing errors on a third set,
and `heldout_replays.npz` saves the rates, targets and both readouts. The two
readouts also supply goal bearings to the same PFL3 walker for all 28 original
starts. `return_summary.csv` reports arrival and closest approach by start,
and `return_traces.csv` records the original and refitted trajectories.
`return_loop_shifts.csv` records the displacement between consecutive full-turn
centers for trials with at least two full turns after 3 s.

The capped comparison fits two more residual readouts from the same checkpoint.
One can adjust only vDeltaE coefficients and one can adjust every decoded cell.
Both apply the same 0.5 mm cap to the length of each cell's correction at its
maximum fit-set rate. If a rate exceeds that maximum during evaluation, only the
correction uses the clipped rate. The original decoder still receives the actual
rate. The intercept and recurrent dynamics stay fixed.

```bash
python -m fly_connectome.home_vector.analysis.capped_readout \
  --training results/cx-sugar-reliable-return-training-seed0-20261113 \
  --audit results/vdeltae-readout-audit \
  --output results/pfl3-capped-readout-audit
```

The audit bundle supplies the original and uncapped vDeltaE control traces.
For an older audit that predates saved traces, pass its verified control archive
with `--return-archive`.
The capped arms repeat the same 28 starts. The return summary measures arrivals,
closest approach, and steering at least 1 mm from the goal after the first 0.25 s.
A reversal requires opposite yaw signs with magnitudes of at least 20°/s.
The per-cell table records the adjustment, maximum correction, and how often the
held-out rates exceeded the fit range.

### Adding vDeltaF to the home-vector circuit

Use the prepared hDeltaC circuit and its saved incoming census to extract the
18 vDeltaF cells, their modeled inputs, their internal connections, and their
outputs to the original dynamic cells. The extractor checks the live MaleCNS
snapshot and compares the vDeltaF outputs with the saved census.

```bash
python -m fly_connectome.home_vector.vdeltaf \
  --source results/cx-home-vector-hdeltac-long-data-20261104 \
  --outgoing-census results/cx-additional-input-census-20261111 \
  --output results/vdeltaf-anatomy

python -m fly_connectome.home_vector prepare \
  --hdeltac results/cx-home-vector-hdeltac-anatomy-20261101 \
  --output results/vdeltaf-control-data

python -m fly_connectome.home_vector prepare \
  --hdeltac results/cx-home-vector-hdeltac-anatomy-20261101 \
  --vdeltaf results/vdeltaf-anatomy \
  --output results/vdeltaf-expanded-data
```

Use the same preparation seed and split sizes for both circuits. Pass
`--initialize-from-original results/cx-sugar-reliable-return-training-seed0-20261113`
to `python -m fly_connectome.home_vector train` for both arms and match the
training seed, update count, and other training settings. The option copies the
shared parameters from the selected original checkpoint and starts a fresh
optimizer. The expanded arm starts with zero coefficients from vDeltaF into
the original cells and zero vDeltaF decoder weights. Both sets of coefficients
are trainable. The existing PFL3 decoded-return command accepts the resulting
training bundles and evaluates their selected checkpoints.

### Direct PFNd and PFNv inputs to hDeltaG

The commands below use the fine-tuned vDeltaF model as the starting checkpoint.
To test the direct inputs on the rotated paths, run the frozen replay.

```bash
python -m fly_connectome.home_vector.analysis.pfn_hdeltag_replay \
  --training results/vdeltaf-pilot-expanded-u500 \
  --census results/cx-additional-input-census-20261111 \
  --output results/pfn-hdeltag-frozen-expanded
```

The replay uses the body-level connections from the verified MaleCNS census.
Each projection uses the model's usual normalization by mean contacts per
hDeltaG receiver and the standard PFN coefficient of 1. The replay checks
that zeroing the added coefficients reproduces the checkpoint predictions
and rates exactly. The output includes bearing and vector errors, hDeltaG
activity, and the signed northeast error by starting heading.
Pass `--gains .001 .003 .01 .03 .1 .3 1` to test fixed fractions of the
standard coefficient on both projections. Every sweep includes the
zero-gain checkpoint comparison.

To train with the direct inputs, prepare a second bundle from the vDeltaF
training data. It copies the task and trajectories and adds the census edges.
Use the same selected checkpoint and training settings for both arms.

```bash
base=results/cx-home-vector-vdeltaf-data-20261215
parent=results/vdeltaf-pilot-expanded-u500
expanded=results/cx-home-vector-vdeltaf-pfn-hdeltag-data

python -m fly_connectome.home_vector prepare-pfn-hdeltag "$base" \
  --census results/cx-additional-input-census-20261111 --output "$expanded"

python -m fly_connectome.home_vector train "$base" \
  --initialize-from-selected "$parent" --device cpu --threads 1 \
  --seed 0 --updates 500 --batch-size 8 --validate-every 50 \
  --output results/pfn-hdeltag-train-control-u500

python -m fly_connectome.home_vector train "$expanded" \
  --initialize-from-selected "$parent" --device cpu --threads 1 \
  --seed 0 --updates 500 --batch-size 8 --validate-every 50 \
  --output results/pfn-hdeltag-train-direct-u500
```

Both runs start a fresh optimizer and copy the trained weights from the
selected checkpoint. The new edge coefficients in the expanded arm start at
zero and participate in training under the existing objective.

### Test direct PFN input with vDeltaG in the recurrent circuit

Use the vDeltaF prepared bundle as the anatomical base. The extractor queries
inputs to all 18 vDeltaG cells and their outputs to the modeled populations on
the same MaleCNS snapshot. Outputs to the original 65 cells are checked against
the saved incoming census.

```bash
base=results/cx-home-vector-vdeltaf-data-20261215
census=results/cx-additional-input-census-20261111
anatomy=results/vdeltag-anatomy
off=results/vdeltag-pfn-off-data
on=results/vdeltag-pfn-on-data

python -m fly_connectome.home_vector.vdeltag \
  --source "$base" --outgoing-census "$census" --output "$anatomy"
python -m fly_connectome.home_vector prepare-vdeltag "$base" \
  --anatomy "$anatomy" --output "$off"
python -m fly_connectome.home_vector prepare-pfn-hdeltag "$off" \
  --census "$census" --output "$on"
```

For both arms, use the same `--initialize-from-selected` checkpoint and
training settings as in the direct-PFN comparison above. Both contain vDeltaG.
Its inputs and internal edges use standard initialization. Its output weights
to the existing cells and its decoder weights start at zero. In the direct-PFN
arm, the new PFN-to-hDeltaG weights also start at zero. All these weights are
trainable.

To repeat the comparison with a new seed and retain nearby checkpoints, use
`--seed 1 --save-checkpoints 400 425 450 475 500` in both training commands.
The save schedule uses total optimizer updates, including when resuming.
Validation and best-checkpoint selection still use `--validate-every`.
Pass `--checkpoint-update 425` to
`python -m fly_connectome.home_vector.analysis.pfl3_decoded_return` to evaluate
the saved state at update 425.

### Test whether airflow distinguishes matched PFN movements

```bash
python -m fly_connectome.home_vector.analysis.pfn_airflow_sensitivity \
  --source results/cx-home-vector-vdeltaf-data-20261215 \
  --census results/cx-additional-input-census-20261111 \
  --output results/pfn-airflow-sensitivity
```

The analysis checks that the 122° and 132° walking directions and their
leftward mirrors give identical PFNd/PFNv activity at the model's training
precision. It compares the apparent wind and the corresponding bilateral
static airflow terms from the published PFNa and PFNp_c model. Differences
are reported relative to each type's peak bilateral amplitude at 20, 45, or
60 cm/s reference airspeed. Walking-scale airflow extends below the published
calibration range. [May et al. model code](https://github.com/nagellab/Mayetal2026/blob/main/Python/PFN_Model_Predictions/PFN_model.py)

The PFNa projection uses the annotated bridge glomeruli and hemisphere
assignments for 56 of 58 cells. It measures amplitude transfer with the
existing compass phase convention. PFNa phase inversion, temporal responses,
and a PFNp_c body-level projection are outside this calculation.

### Compare vDeltaD/E/F/G projections to hDeltaG

```bash
python -m fly_connectome.vdelta_hdeltag_projection_audit \
  --census results/cx-additional-input-census-20261111 \
  --column-map results/hdeltag-column-map \
  --output results/vdelta-hdeltag-projection-audit
```

The audit queries the MaleCNS snapshot and checks that the standard-confidence
contacts reproduce the census weights for every body pair. It summarizes
contacts by the receiving cell's dendritic column and by the compartment of
the receiving synapse. The source instance tokens are recorded separately
from the nearest hDeltaG landmark to each source's layer-6 axonal output
center. The latter is a distance-based description of output position.

To compare inputs, outputs, and recurrence within the home-vector circuit,
extract vDeltaD connections against the prepared vDeltaG circuit, then run the
comparison offline:

```bash
python -m fly_connectome.home_vector.vdeltad \
  --source results/cx-home-vector-vdeltag-data-20261216 \
  --outgoing-census results/cx-additional-input-census-20261111 \
  --output results/cx-home-vector-vdeltad-anatomy

python -m fly_connectome.home_vector.vdelta_circuit_audit \
  --source results/cx-home-vector-vdeltag-data-20261216 \
  --anatomy results/cx-home-vector-vdeltad-anatomy \
  --output results/vdelta-circuit-connectivity-audit
```

The comparison reports raw contact counts, shares within the circuit boundary,
and counts of directed body pairs with a reverse edge. A within-population
reciprocal pair contributes one directed entry in each direction. The circuit
boundary includes the clamped PFNd/PFNv inputs and dynamic cells in the prepared
circuit, plus the measured connections touching the 21 vDeltaD cells.

### Survey hDeltaF and hDeltaJ recurrent routes

```bash
python -m fly_connectome.home_vector.hdelta_recurrent_audit \
  --source results/cx-home-vector-vdeltad-data-20261216 \
  --census results/cx-additional-input-census-20261111 \
  --output results/hdeltaj-hdeltaf-recurrent-audit
```

The survey retrieves both exact cell types and their directed contacts within
the prepared vDeltaD circuit boundary. That boundary includes clamped PFNd/PFNv
as sources and both candidates as possible partners. Outputs to the original
65 dynamic cells are checked against the saved census by body pair.
`projection_counts.csv` shows input, output, and reciprocal pair counts.
`cell_routes.csv` lists two-edge paths between hDeltaC and vDeltaE in both
directions through the same hDeltaF or hDeltaJ body. The survey flags a
three-edge cycle when the prepared circuit contains an edge from the last
cell back to the first cell. `route_summary.csv` counts those paths, cycles,
and the distinct endpoint pairs they join.

For an offline rerun, add `--contacts-from results/hdeltaj-hdeltaf-recurrent-audit`
and choose a fresh output directory. The survey uses anatomical contact counts
and leaves the prepared circuit untouched.

### Survey vDeltaI_b around hDeltaG

```bash
python -m fly_connectome.home_vector.hdelta_recurrent_audit \
  --source results/cx-home-vector-hdeltaf-hdeltaj-data-20261217 \
  --census results/cx-additional-input-census-20261111 \
  --candidate vDeltaI_b --output results/vdeltai_b-recurrent-audit
```

This uses the combined hDeltaF/hDeltaJ circuit as the boundary and surveys
all exact-type vDeltaI_b neurons. The route table enumerates two-edge paths
through vDeltaI_b with hDeltaG at either endpoint, including paths driven by
the clamped PFNs and paths returning to hDeltaG. The closed-cycle count
requires three distinct cells and a return edge already present in the
prepared circuit. Use the same candidate flag and `--contacts-from` to
reproduce the survey offline.

### Train the circuit with vDeltaD

`prepare-vdeltad` appends the audited population and copies the parent circuit's
training tasks. Pass the resulting bundle to `train` to enable vDeltaD. For a
matched control, train the original vDeltaG bundle from the same selected
checkpoint with the same seed and training settings.

```bash
python -m fly_connectome.home_vector prepare-vdeltad \
  results/cx-home-vector-vdeltag-data-20261216 \
  --anatomy results/cx-home-vector-vdeltad-anatomy \
  --output results/cx-home-vector-vdeltad-data
```

With `--initialize-from-selected` pointing to a checkpoint from the parent
circuit, inputs to vDeltaD and connections within it use the standard
initialization. Its outputs to existing neurons and its decoder columns start
at zero. All coefficients can change during fine-tuning. The audited base
keeps the optional direct PFNd/PFNv inputs to hDeltaG off in both arms.

### Train the circuit with hDeltaF

```bash
python -m fly_connectome.home_vector prepare-hdeltaf \
  results/cx-home-vector-vdeltad-data-20261216 \
  --anatomy results/hdeltaj-hdeltaf-recurrent-audit-20261217 \
  --output results/cx-home-vector-hdeltaf-data
```

The preparation uses the eight hDeltaF bodies and their contacts with the
audited vDeltaD circuit, including contacts within hDeltaF. The parent circuit's
neurons, edges, and training tasks are preserved. For a matched comparison,
pass the expanded bundle and the original vDeltaD bundle to separate training
runs with the same `--initialize-from-selected` parent, seed, and settings.
The expanded arm starts with standard initialization for inputs to hDeltaF and
its internal connections. Its outputs to existing cells and its decoder
columns start at zero, then participate in training.

### Prepare the circuit with hDeltaJ

```bash
python -m fly_connectome.home_vector prepare-hdeltaj \
  results/cx-home-vector-vdeltad-data-20261216 \
  --anatomy results/hdeltaj-hdeltaf-recurrent-audit-20261217 \
  --output results/cx-home-vector-hdeltaj-data
```

This is a separate expansion of the audited vDeltaD circuit using all 31
hDeltaJ cells. It includes their contacts with the parent circuit and
within hDeltaJ. The prepared bundle supports the same selected-checkpoint
warm start, with hDeltaJ outputs to existing cells and decoder columns
initialized at zero.

### Prepare the circuit with hDeltaF and hDeltaJ together

```bash
python -m fly_connectome.home_vector prepare-hdeltaf-hdeltaj \
  results/cx-home-vector-vdeltad-data-20261216 \
  --anatomy results/hdeltaj-hdeltaf-recurrent-audit-20261217 \
  --output results/cx-home-vector-hdeltaf-hdeltaj-data
```

The combined arm uses the same audited vDeltaD parent and includes the
connections between hDeltaF and hDeltaJ. At a given seed, projections shared
with either individual arm have the same initialization and edge prior.
Connections between the two added types get their own reproducible draws.
With `--initialize-from-selected`, outputs to existing cells and decoder
weights from both added populations start at zero.

### Prepare the circuit with vDeltaI_b

```bash
python -m fly_connectome.home_vector prepare-vdeltai_b \
  results/cx-home-vector-hdeltaf-hdeltaj-data-20261217 \
  --anatomy results/vdeltai_b-recurrent-audit-20261218 \
  --output results/cx-home-vector-vdeltai_b-data
```

This appends all 20 audited vDeltaI_b cells and their measured connections
to the combined hDeltaF/hDeltaJ parent. Standard warm-start initialization
lets the new population respond to its inputs and recurrent connections,
with its effects on the existing cells and decoded output initially zero.
To fine-tune both arms from the previously evaluated closed-loop checkpoint,
use `--initialize-from-selected results/hdelta-comparison-both-seed2-u500`
and `--initialization-checkpoint-update 375`. The latter selects a verified
numbered checkpoint and defaults to the training run's `best.pt` when omitted.

### Prepare rewired controls for audited circuit expansions

```bash
python -m fly_connectome.home_vector.extension_rewire \
  results/cx-home-vector-hdeltaf-hdeltaj-data-20261217 \
  --seed 101 --output results/cx-home-vector-hdelta-rewire-101-data
```

This produces a prepared bundle for the same warm start. The vDeltaD parent
edges stay fixed. Within each appended directed projection, the rewire uses
endpoint swaps that preserve every cell's in- and out-degree, then permutes
the contact counts within that projection. Self-connection endpoints stay
fixed. The control preserves each projection's count distribution and
normalization. Cell-specific contact strengths can change.
`extension_rewire_diagnostics.json` reports accepted swaps and the fraction
of original pairs retained for each projection, including small projections
where no swaps were possible.

Pass the prepared bundle to `train` with the same
`--initialize-from-selected`, training seed, and checkpoint schedule as the
anatomical arm. Apply rewiring during preparation only. Use a separate
`extension_rewire --seed` for each wiring replicate.

For the vDeltaI_b expansion, the combined hDeltaF/hDeltaJ circuit is the
fixed parent. Prepare the three randomized arms using the same wiring seed:

```bash
for mode in contacts endpoints both; do
  python -m fly_connectome.home_vector.extension_rewire \
    results/cx-home-vector-vdeltai_b-data-20261218 \
    --seed 101 --mode "$mode" \
    --output "results/cx-home-vector-vdeltai_b-rewire-${mode}-101-data"
done
```

`contacts` permutes contact counts among the original connections in each
appended projection. `endpoints` swaps postsynaptic endpoints while keeping
each source edge's contact count attached to that edge. `both` applies both
operations and is the default used by the earlier combined hDelta controls.
The same seed gives the same endpoint swaps and contact permutation in the
individual and combined modes. All three preserve the parent circuit, cell
identities, per-projection in- and out-degrees, contact-count distributions,
normalization, and self-connection endpoints. Incoming contact totals for
individual cells can change even under endpoint-only randomization.

Train each randomized arm with the same seed and schedule as the corresponding
anatomical and unexpanded controls, using the combined parent checkpoint at
update 375 as described above. Keep the wiring seed fixed across training
seeds to distinguish training variability from wiring variability.

### Compare checkpoint selection rules for PFL3 returns

```bash
python -m fly_connectome.home_vector.analysis.pfl3_checkpoint_validation \
  results/vdeltad-{expanded,control}-seed{1,2}-u500 \
  --workers 8 --output results/vdeltad-closed-loop-validation
```

The comparison evaluates `best.pt` and the numbered checkpoints on 40
closed-loop validation starts. These cross eight off-axis goal bearings
(22.5° through 337.5° in 45° steps) with five initial heading errors
(-120°, -60°, 0°, 60°, and 120°). The `closed_loop` rule ranks by total
arrivals, then by arrivals at the weakest bearing. The `bearing_coverage` rule
ranks by the sum of arrivals at the two weakest bearings, then by total
arrivals. The `closest_approach` rule ranks by total arrivals, then by the
mean closest distance to the goal across failed returns, then by arrivals at
the weakest bearing. These three rules then use the median successful
walked-distance ratio to the exact-bearing walker. The `walked_distance` rule
uses that ratio immediately after total arrivals, followed by arrivals at
the weakest bearing. All rules break remaining ties by the earlier update.

The trajectory-loss pick and the closed-loop picks are evaluated on the
original 28-start benchmark after ranking. `selection_comparison.csv` compares
the picks and their return counts. `validation_checkpoint_scores.csv` includes
per-bearing results for every candidate, and `return_trials.csv` records each
individual return.

When the closest-approach and walked-distance rules disagree on an equal-count
pair, `auxiliary_rule_disagreements.csv` reports both picks and their common
successful starts. A positive paired median difference means the
walked-distance pick had shorter normalized paths on those shared starts.

Add `--validation-grid dense` to repeat the comparison on 80 starts. This keeps
the eight original validation bearings and interleaves eight more, from 5.625°
through 320.625° in 45° steps. The maximum gap between validation bearings falls
from 45° to 28.125°. The heading errors, ranking rules, and 28-start benchmark
are the same for both grids.

### Review selected checkpoints and return trajectories

```bash
python -m fly_connectome.home_vector.analysis.pfl3_checkpoint_review \
  results/vdeltai_b-dense-validation-20261218 \
  --baseline results/hdelta-comparison-both-seed2-u500 --baseline-update 375 \
  --workers 8 --trajectory-plots --output results/vdeltai_b-review
```

The review consumes completed checkpoint-selection bundles and verifies the
identity of each frozen pick. It evaluates the picks on the 96-start
comparison suite and on the 18 prescribed straight/curved paths. An optional
baseline is evaluated on the same starts. The output includes arrivals by
bearing, walked-distance ratios, the counts of successful paths under
1.1 times and at least 1.5 times the exact-bearing distance, and the mean
validation arrivals across scheduled checkpoints. `checkpoint_sweep.png`
shows the saved checkpoints grouped by training seed.

With `--trajectory-plots`, the review also generates matched return PDFs for
the walked-distance selections and the baseline. Their trial rows record
consecutive late laps, median loop-center distance from the goal, and median
center shift between consecutive laps. The optional baseline can be a
numbered saved checkpoint or the training run's `best.pt`.

### Confirm frozen checkpoint picks on new return starts

```bash
python -m fly_connectome.home_vector.analysis.pfl3_checkpoint_confirmation \
  --standard results/vdeltad-bearing-coverage-validation-20261217 \
  --dense results/vdeltad-dense-validation-20261217 \
  --workers 8 --output results/vdeltad-fresh-start-confirmation
```

The command reads the completed selection bundles and checks the original
checkpoint hashes. It evaluates their frozen picks on 96 new starts, crossing
16 bearings (11.25° through 348.75° in 22.5° steps) with six heading errors
(-150°, -90°, -30°, 30°, 90°, and 150°). All confirmation bearings differ
from the validation and original benchmark bearings. The output reports
arrivals, weakest-bearing counts, and distances for each pick. When two
rules select the same checkpoint, the trials run once and both picks use
those results.

The [directed contact-mapping walkthrough](docs/vdeltae_contact_audit_walkthrough.md)
adds a bounded `python -m fly_connectome.vdeltae_contact_audit` workflow. It retains
raw vDeltaE→hDeltaG contacts, reconciles an explicit standard-confidence subset
with the saved census, and exports body-pair/receiving-compartment matrices and
contact-location overlays without assigning signs or a shared column grid.

The current direction combines an [initial common rate framework](docs/common_rate_framework.md)
for controlled numerical comparisons with continued [source-grounded specification
of the vDeltaE–hDeltaG mechanism](docs/vdeltae_hdeltag_next_steps.md).
The [vDeltaE input profiles](docs/vdeltae_input_profiles.md) summarize the
anatomical and functional evidence gathered so far. These census workflows add
no dynamics. A separate [initial common rate framework](docs/common_rate_framework.md)
now supplies numerical pilot comparisons; it does not establish a biological
displacement-memory mechanism.

The [historical circuit-selection report](docs/hdeltab_extension_recommendation.md) and
[primary-source evidence ledger](docs/hdeltab_extension_evidence.md) document the
24 October 2026 anatomical investigation. Its proposed hDeltaB→hDeltaG
input-transfer experiment is superseded as the next milestone; the census and
analysis remain useful. The specific vDeltaE–hDeltaG integration evidence was
assessed from a dissertation abstract, not its full methods or equations.

### Saved data and a fresh checkout

This checkpoint includes the extraction/analysis tools, tests and research
documents together. Thesis-based model specification and new neural dynamics
belong to subsequent work; see the [checkpoint scope](docs/vdeltae_hdeltag_next_steps.md#repository-checkpoint).

`results/` is ignored by Git. The dated directories named below describe local
runs and are **not included in a checkout**. Research documents contain readable
findings; raw body pairs, matrices, annotations and run manifests remain in those
separate result directories. Existing results and presentation exports are
preserved, not regenerated or added to this checkpoint.

After [setup](#setup), either copy complete saved run directories from an
existing installation or regenerate their prerequisites using the earlier
workflows. Keep each manifest with all files it hashes; copying only a summary
or matrix is insufficient.

| Operation | Required saved inputs |
| --- | --- |
| hDeltaB downstream extraction | Original `pfnd-hdeltab-v1.0` run; see [baseline extraction](#extract-and-validate). Requires live neuPrint authentication and matching dataset metadata. |
| vDeltaE input extraction | Complete downstream census plus the saved [PFNd ×6 movement run](#relative-pfndpfnv-weight-experiments), including its PFN identity map. Requires live neuPrint authentication. |
| Downstream report generation | Complete downstream census, the same movement run, and [continuous trajectory run](#continuous-trajectory-replay-preparatory-milestone). Offline. |
| Census verification | Complete corresponding census directory. Offline; no authentication or movement/trajectory runs needed. |
| Tests | Installed development dependencies. Synthetic data and mocked queries; no saved runs or authentication needed. |

To verify existing censuses without extracting data or creating new reports:

```bash
python -c 'from fly_connectome.extension_analysis import validate_saved_census; validate_saved_census("results/hdeltab-extension-census-final-20261024")'
python -m fly_connectome.vdeltae_inputs \
  results/vdeltae-inputs-live-20261024 --verify-only
```

Extraction and report commands below require **new output directories**; use
different names if the dated outputs already exist. New live runs must pass
dataset/identity checks and need not reproduce a historical snapshot if the
server data have changed. Keep original manifests and code hashes as provenance;
do not rewrite them to match a later code revision.

### hDeltaB downstream census and analysis

Extract all direct Segment partners of the saved 19 hDeltaB neurons, plus a
fixed whitelist of 54 directed candidate-population pairs:

```bash
python -m fly_connectome.circuit_extension results/pfnd-hdeltab-v1.0 \
  --output results/hdeltab-extension-census-final-20261024
```

Generate readable summaries and verify saved counts, matrices, denominators,
hashes and model neuron identities offline:

```bash
python -m fly_connectome.extension_analysis \
  results/hdeltab-extension-census-final-20261024 \
  --movement results/pfn-hdeltab-movement-groupnorm-pfnd6-v1.0 \
  --trajectory results/pfn-hdeltab-trajectory-v1.0 \
  --output results/hdeltab-extension-analysis-20261024
```

These dated directories already exist; use new output names for subsequent
runs. Authentication follows the existing local `.env` convention. Raw body
pairs, untyped partners and annotations are retained, without status, cropping,
ROI or hemisphere filters. Output fractions divide by all outgoing Segment
contact weights, never unique presynaptic site counts. Candidate input fractions
use recorded complete-population postsynaptic counts. Exact queries and data
hashes are saved; only a complete manifest denotes success. Existing movement,
trajectory and presentation outputs are preserved.

### vDeltaE upstream survey

The [vDeltaE input survey](docs/vdeltae_input_survey.md) follows the revised
investigation of the vDeltaE–hDeltaG motif. It retains all one-hop Segment inputs
and checks overlap by body ID with the existing PFNd/PFNv/hDeltaB model:

```bash
python -m fly_connectome.vdeltae_inputs \
  results/hdeltab-extension-census-final-20261024 \
  --movement results/pfn-hdeltab-movement-groupnorm-pfnd6-v1.0 \
  --output results/vdeltae-inputs-live-20261024
python -m fly_connectome.vdeltae_inputs results/vdeltae-inputs-live-20261024 --verify-only
```

Use a new output name when repeating extraction. Raw annotations, untyped sources,
per-target denominators, full modeled-source matrices, hashes and readable
summaries are saved. Incoming weights must reconcile with every target's recorded
post count. This identifies anatomical inputs; no neural dynamics are added.

## Initial common rate framework

The [framework guide](docs/common_rate_framework.md) describes a small recurrent
rate engine with signed, ID-aligned coupling, explicit sign evidence and optional
slow excitability states. It preserves the existing PFN encoding and compares a
separate signed Janke fluorescence reference with a hypothetical rate candidate.
Both use arbitrary rate units; no Hz calibration or movement-to-vDeltaE rule is
inferred. Existing commands, saved results and presentation exports are unchanged.

```bash
python -m fly_connectome.framework_experiments pfn-reference \
  --movement results/pfn-hdeltab-movement-groupnorm-pfnd6-v1.0 \
  --trajectory results/pfn-hdeltab-trajectory-v1.0 \
  --output results/common-framework-pfn-pilot-20261026
python -m fly_connectome.framework_experiments janke-comparison \
  --output results/common-framework-janke-pilot-20261026
```

The PFN case requires the complete saved runs. The controlled Janke comparison
requires no saved data or credentials and uses idealized columns, not a mapped
MaleCNS population. Use new output names if these directories already exist.
The guide includes configuration, offline verification, outputs, a custom
recurrent example and the remaining biological assumptions.

## Body-aligned vDeltaE → hDeltaG firing pilot

The [stage-1 walkthrough](docs/vdeltae_stage1_walkthrough.md) describes prescribed
single-body and matched-total population stimulation using audited MaleCNS
contacts, with DC-matched fast and slow negative-effect hypotheses. It includes
commands, configuration, verification, exports and explicit biological limits.
These experiments use the existing rate framework and do not assign movement
tuning or a home-vector decoder.

## CX home-vector capacity proposal

The [home-vector subproject proposal](docs/cx_home_vector_proposal.md) reviews
existing code, saved anatomy and primary modeling precedents, and specifies a
bounded trainable-network experiment with frozen-readout baselines, history
controls and randomized wiring comparisons. The [implementation walkthrough](docs/cx_home_vector_walkthrough.md)
documents the initial offline preparation, ridge baselines, optional PyTorch
training, memory ablation and rewiring commands. Initial engineering checks do
not establish home-vector capacity. This capacity question is separate from
the existing vDeltaE–hDeltaG mechanism investigation.

The [first-pilot home-vector claim assessment](docs/cx_home_vector_claim_assessment.md)
documents which home-vector properties the trained readout supports, its failure
cases, and the movement-history and directional capabilities supported so far.
The [network-change audit](docs/cx_home_vector_network_changes.md) compares
trained coupling with the contact-count initialization, including internal/input
differences, signs, count proportionality and intrinsic dynamics.

The [analysis replay guide](docs/cx_home_vector_analysis_walkthrough.md) provides
versioned prediction, perturbation, direction-statistics and network-change
audits with explicit run/data/output paths. Historical experiment artifacts
remain outside Git; the tools verify bundle hashes and preserve their inputs.

The [frozen activity recorder and atlas](docs/cx_home_vector_activity.md) saves
all neural rates and PFN inputs for the standard challenges, with per-neuron
heatmaps and signed population contributions through the unchanged decoder.
The [follow-up activity checks](docs/cx_home_vector_activity_checks.md) compare
contributions across movement conditions, all-neuron readout removal versus
silencing, and extended pauses with small state perturbations.
The [raw-rate and restart probes](docs/cx_home_vector_raw_activity_and_restart.md)
track highest-rate units across straight, multi-segment and curved paths, and
measure absolute versus pause-referenced state norms when walking resumes.
The [PFN input tuning atlas](docs/cx_home_vector_input_tuning.md) maps every
dynamic unit's direct PFN inputs to zero-state onset tuning, with separate
pattern, raw-rate and matched-stationary-subtracted views.
The [history-dependent tuning probes](docs/cx_home_vector_history_tuning.md)
compare identical movement inputs after stationary, forward and backward
histories, with copied endpoint states and matched heading-only controls.
The [selected-trajectory follow-up](docs/cx_home_vector_trajectory_tuning.md)
tests five mixed/curved-path cases with identical probes, separating activity
offset, movement-response amplitude and tuning-shape differences.
The [incoming-drive audit](docs/cx_home_vector_incoming_drive.md) traces those
states to signed PFN, recurrent-population and individual presynaptic inputs,
with separate accounting for the target neuron's own carried-over activity.
The [paired-state decoder-space analysis](docs/cx_home_vector_state_spaces.md)
starts the analysis reboot by splitting matched curved-path activity differences
into decoder-visible and cancelling components, alongside input checks and
home-vector errors.

The [expansion and learned-input design discussion](docs/cx_home_vector_expansion_and_learned_inputs.md)
outlines a bounded vDeltaE-upstream candidate pool, a memoryless learned PFN
encoder, and comparisons separating anatomy changes from encoding changes.

The [hDeltaC iteration guide](docs/cx_home_vector_hdeltac_iteration.md) documents
the optional 65-neuron dynamic circuit, bounded anatomical extraction, verified
connection counts and commands for training with the unchanged PFN encoding.

The [hDeltaC failure comparison](docs/cx_home_vector_hdeltac_failure_comparison.md)
quantifies short-range improvements and long-path saturation, with paired
figures, CPU state diagnostics and controlled follow-up experiments.

## Tests

```bash
python -m pytest -q
```

Tests use synthetic data and mocked neuPrint responses. They require no token.
Passing these tests does **not** verify the live reference pair: that requires
an authenticated extraction run and its saved validation records.

## Related projects

- [flywire-connectomics](https://github.com/rcalfredson/flywire-connectomics):
  General anatomical connectomics analyses using the FlyWire dataset.
- [drosophila-spatial-learning-modeling](https://github.com/rcalfredson/drosophila-spatial-learning-modeling):
  Virtual spatial-learning environments, movement simulations, and configurable
  reward contingencies. Neural controllers developed here may eventually be
  integrated with that simulation framework.

## Dataset and API references

- [MaleCNS project](https://male-cns.janelia.org/), including publication and attribution information.
- [MaleCNS download page](https://male-cns.janelia.org/download/), documenting the `male-cns:v1.0` database and CC-BY licensing.
- [neuprint-python query API](https://connectome-neuprint.github.io/neuprint-python/docs/queries.html).
- [neuprint-python authentication](https://connectome-neuprint.github.io/neuprint-python/docs/quickstart.html).
