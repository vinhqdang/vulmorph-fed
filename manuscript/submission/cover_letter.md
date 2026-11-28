27 November 2026

The Editors-in-Chief
Journal of Systems and Software
Elsevier

Dear Editors-in-Chief,

I am pleased to submit my manuscript, **"What Should a Program Graph Node Carry? Controlled Empirical and Information-Theoretic Analysis for Cross-Project Vulnerability Detection"**, for consideration as an original research article in the *Journal of Systems and Software*.

**Problem and Fit with *Journal of Systems and Software*.** Cross-project software vulnerability detection sits at the intersection of software security, static program analysis, and empirical AI for software engineering — core topics of *JSS*. While recent work has proposed increasingly complex GNN architectures and domain-adaptation schemes to address severe cross-repository degradation, nearly every pipeline initializes graph nodes with project-specific lexical tokens. This manuscript conducts a strictly controlled empirical and information-theoretic study of the node representation itself across 500 trained cross-project models spanning four C/C++ vulnerability benchmarks (BigVul, DiverseVul, PrimeVul, and Devign) and three GNN message-passing backbones (GGNN, GAT, and GIN).

**Principal Empirical and Methodological Findings.**
1. **Free parser grammar kinds consistently beat lexical tokens and narrow architectural spread.** Holding graph topology, GNN backbone, depth, readout, and gradient budget fixed across 10 matched project-disjoint folds, replacing surface tokens with the parser's built-in grammar node-kind alphabet ($\kappa$) significantly improves cross-project ROC-AUC in **all nine out of nine** corpus $\times$ backbone cells (+0.054 to +0.136 pooled $\Delta$AUC, winning 86 of 90 individual folds with 10/10 bootstrap seed stability). Removing lexical tokens cuts inter-backbone spread roughly in half, matches or outperforms Type-2 `VAR`/`FUN` identifier anonymization without lexer heuristics or per-fold vocabularies, and survives a rank-9 linear bottleneck capacity control (+0.086 $\Delta$AUC, $p < 0.001$).
2. **Exact information-theoretic explanation of why hand-crafted semantic taxonomies fail.** A carefully engineered operation taxonomy ($\phi$) built from API allow-lists and whole-component identifier rules is inconclusive alone in five of six GGNN/GAT cells, never improves upon $\kappa$ in any of the nine cells when combined ($\kappa + \phi_8$), and is invariant to refinement from 8 to 16 or 32 classes. Computing exact bidirectional conditional entropy across 3.48 million AST nodes proves why: $\phi_8$ is 97.6%–98.4% predictable from $\kappa$ ($H(\phi_8 \mid \kappa) \le 0.061$ bits) while discarding 67.4%–68.8% of $\kappa$'s syntactic information ($H(\kappa \mid \phi_8) \approx 3.0\text{--}3.1$ bits).
3. **Static-analysis auditing and benchmark hygiene.** Evaluating $\phi$ directly against 212 manually annotated callees (0.976 weighted accuracy) exposed three concrete preprocessing bugs invisible to GNN metrics, and corpus onboarding uncovered and corrected an inverted boolean label field in a widely used public PrimeVul mirror.

**Methodological Rigor and Reproducibility.** Every threat to cross-project validity documented in recent empirical SE replications is controlled: AST near-duplicates are removed prior to splitting, mega-repositories exceeding 30% of a pool are iteratively isolated to training sets, token vocabularies are fitted strictly per training fold, and all confidence intervals use 2,000-resample project-cluster bootstraps over held-out repositories. All code, annotations, JSON artifacts, and reproduction scripts are publicly available at https://github.com/vinhqdang/vulmorph-fed.

**Declarations.** This manuscript is original, has not been published previously, and is not under consideration elsewhere. I declare no competing interests.

Thank you very much for your time and consideration.

Yours sincerely,

Quang-Vinh Dang
British University Vietnam, Hung Yen, Vietnam
vinh.dq4@buv.edu.vn
ORCID: 0000-0002-3877-8024
