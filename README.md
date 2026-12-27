# AGT Network Security Set

University of Calabria · Algorithmic Game Theory 2026/27

This starter implements KAN-13 through KAN-17. The source of truth is
`src/secset`. The English notebook imports the package and illustrates the
difference between a redundant, minimal and minimum vertex cover.

## Local setup (macOS / Linux, Python 3.10+)
Run in the extracted folder containing pyproject.toml.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
python -m pytest -q
```

For the exact dependency versions used in the Python 3.12 Linux test run,
use `python -m pip install -c requirements-py312-tested.txt -e .` instead.
To work locally with the notebook, install JupyterLab in that environment
and run `python -m jupyterlab notebooks/AGT_project.ipynb`.

## Colab
Extract the archive locally and open notebooks/AGT_project.ipynb in Colab.
Upload the original agt-security-set.zip via the Files panel to /content.
Run all cells in a fresh runtime. The first code cell installs the local package.
Use a fresh runtime when switching archives to avoid reusing an existing folder.
To run tests in a separate Colab cell use
`!cd /content/agt-security-set && python -m pytest -q`.

## Implementation and review
- KAN-13. Editable installation, dependency ranges, source layout and ignore rules.
  The three domain subpackages and experiment directories are scaffolding.
- KAN-14. Import Result from secset. Report durations in seconds. Use is_pne=None
  for unchecked profiles. to_dict() gives a CSV row with JSON text for collections.
  Use string metadata keys. Non-JSON node types are display-only in CSV.
  Use the original in-memory labels for vendor assignment.
- KAN-15. is_cover checks membership and edge coverage. is_minimal requires
  a private incident edge for each selected vertex. prune_to_minimal requires
  a valid cover and returns a fresh set. An explicit order is the removal
  order, so put low-priority nodes first. Otherwise use a local NumPy Generator
  or deterministic graph order. Each retained node keeps its witness edge
  as other nodes are removed. One pass takes O(n+m) with expected constant-time
  set lookup. Self-loops force selection. Directed inputs are rejected.
- KAN-16. generate_graph(kind, n, seed=42, **params) uses total node count n.
  Pass rng instead of seed for repeated draws. Supported kinds and parameters:
  regular(d), er(k, probability k/n), ba(m), ws(k,p), tree, grid(rows),
  star, clique, path and bipartite(left). Use positive n. Grid rows must
  divide n. relabel_to_int returns the graph, index-to-label list and reverse
  dictionary. Restore labels before comparing results on the original graph.
- KAN-17. Run pytest with --hypothesis-show-statistics to inspect generated cases.
  Exhaustive tests cover all 64 simple labeled graphs on four vertices and
  all 16 subsets per graph. Additional cases include isolated nodes, disconnected
  graphs, self-loops, mixed labels, empty graphs and deterministic generation.

## Scope
The example measures pruning only. Its iteration count is the number of
candidate nodes inspected. Test output is not an experimental comparison.
SNAP import, CI, baselines, game solvers, vendor matching and the experiment
runner have separate Jira tickets. Review naming with the team before merging.
