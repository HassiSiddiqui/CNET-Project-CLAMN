# CNET Project (CL-ANM) Workspace Rules

## LaTeX Build & Editing in Windows PowerShell + WSL
- Never use `python -c` with LaTeX math strings (`$`) in PowerShell; PowerShell interpolates `$` and subexpressions (`$)`), which corrupts math tokens or hangs the shell. Write a `.py` file and execute it, or use `edit_file`.
- PowerShell 5.1 statement separator is `;` (not `&&`).
- Compile `paper/clanm.tex` inside `paper/` via WSL (`cd '/mnt/h/CNET Project/paper' && pdflatex -interaction=nonstopmode clanm.tex` twice) so `sn-jnl.cls` and relative figure paths resolve, and sync `paper/clanm.pdf` to root `clanm.pdf`.

## Manuscript Invariants (`paper/clanm.tex`)
- Preserve all benchmark numbers and CIs. Run a number-diff check (`grep -oE '[0-9]+(\.[0-9]+)?'`) before and after prose edits.
- Use British spelling (`localised`, `generalisation`, `parameterised`, `stabilise`), $\le 3$ em dashes across the document, abstract $\le 5$ numbers, conclusion $\le 8$ sentences with no new numbers, zero promotional words (*delve, leverage, robust, novel, slashes, eliminates*), and hedged untested causal claims.
- Keep `0` `Overfull \hbox` on tables/figures and verify rendered pages via `pdftoppm -png`.
