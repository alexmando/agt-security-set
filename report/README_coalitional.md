# Section 4 — integration notes

[Read the four-page PDF](preview.pdf) · [Edit the section](sections/04_coalitional.tex)

The four functions in [charfuncs.py](../src/secset/coalitional/charfuncs.py) score covered edges, net benefit, secure nodes and full coverage. [exact_shapley](../src/secset/coalitional/shapley.py) computes per-node credit for small networks (default limit 18). It preserves original labels. The degree formulas are analytical checks. Monte Carlo and the Shapley-based extraction pipeline are still pending.

```python
import networkx as nx
from secset.coalitional.charfuncs import CHAR_FUNCS
from secset.coalitional.shapley import exact_shapley

G = nx.path_graph(list("ABC"))
for name, score in CHAR_FUNCS.items():
    print(name, exact_shapley(G, score))
```

For v1 the expected scores are A = 0.5, B = 1 and C = 0.5. For comparisons with the strategic model, reuse graph instances and retain the original node labels.

Keep the report/ folder structure. Only preview.tex is a standalone entry point.
In Overleaf select report/preview.tex as the main document for a preview, or
run `latexmk -pdf preview.tex` from report/. Use pdfLaTeX and BibTeX.

## Shared article

1. Load amsmath, amssymb and booktabs in the shared preamble.
2. Insert `\input{sections/04_coalitional}` after the strategic section when building from report/.
3. Use a single `\bibliography{references,coalitional}` in the shared article.
   If a work already exists in references.bib, reuse the team's key in the section and remove its duplicate entry from coalitional.bib.
4. Keep preview.tex separate. It sets the section counter and page breaks only for the preview. Section numbering and pagination follow the shared article automatically.
5. The proofs supersede the earlier KAN-31 draft. Avoid including it twice.

## Reproduction

Baseline: alexmando/agt-security-set, commit e29add3. From the repository root with the package installed in editable mode, run

    python -m pytest -q tests/test_charfuncs.py tests/test_exact_shapley.py
    python report/check_v3.py

The second command is an additional report check and is separate from the 113 tests.
It checks all 1,099 labelled simple graphs with one through five nodes (5,405 scores).
For v3, the local identity uses simple undirected graphs without self-loops.
No solver code is changed by this package.

## Remaining work

After KAN-34 and KAN-35, revise the design subsection to match the tested code and tie rule.
Keep the comparison with the strategic model and measured runtimes in Section 6.
Use the same graph instances and record seeds and budgets. Distinguish approximate
ranking errors from changes in the final cover size. Remove the provisional status sentence only when appropriate.
