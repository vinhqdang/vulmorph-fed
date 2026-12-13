# Literature update (December 2026): what overlaps with this paper

Checked with web search on 13 Dec 2026. Items marked (verified) were read in the primary source; others rest on abstracts or search snippets.

## Direct overlap with our "novel" findings

| Our claim | Prior/concurrent work | Status |
|---|---|---|
| BigVul trailing-whitespace artefact (61% vs 2%) | Bian et al., "Mitigating fix reversal: Counterfactual constraints for function-level vulnerability detection", arXiv 2611.24489, 18 Nov 2026: "in original BigVul, 59% of functions changed by fixing commits had trailing spaces, compared with 2.3% of unchanged functions"; MegaVul 8-9% vs 2% (verified in PDF) | Reported first, as a preprocessing note. We can still be first to measure its effect on detectors (format-only GBM 0.896, LineVul 0.922 -> 0.728), but must cite them. |
| Function-length rule beats graph models | Wang, Hu, Wei, "Evaluating AI-Based Function-Level Vulnerability Ranking: Length Effects and Cross-Project Generalization", CMC 90(1), 2026/2027, doi:10.32604/cmc.2026.091200: length-only has the highest PR-AUC under project-disjoint splits on BigVul and DiverseVul; length matching drives all models to ~0.50 | Already published, same corpora, same protocol idea. |
| Length as a shortcut in PLM detectors | Bian et al. 2611.24489: prevalence rises monotonically with length in PrimeVul; detector probability rises with length at fixed content | Concurrent. |
| Shallow features reach high scores | Risse, Liu, Boehme, "Top Score on the Wrong Exam", ISSTA 2025 (arXiv 2408.12986): word-count GBM F1 0.86 BigVul, 0.62 Devign, 0.11 DiverseVul; >90% of functions undecidable without context | Published, highly cited, not in our ref.bib. |
| Confounding in learning-based vulnerability discovery | Imgrund et al., "Broken Promises", AISec 2023 | Not in our ref.bib. |
| Vocabulary/identifier shortcuts | CausalVul-style counterfactual training (Sci. Reports 2026, s41598-026-69332-6); VISION (arXiv 2508.18933); "Are We Learning the Right Features?" (arXiv 2501.13291) | Renaming as robustness test is established. |

## State of the art to add (2025-2026)

- Datasets and labels: PrimeVul (Ding et al., ICSE 2025, already cited); CleanVul; ReposVul; MegaVul; Mono (arXiv 2506.03651, undecidable patches); VulValidate (arXiv 2610.05103, executable evidence for labels); SecVulEval (arXiv 2505.19828, whitespace normalisation before dedup).
- Cross-project generalisation: calibrated embedding distances (arXiv 2610.14296); VulGate/VulGate+ (Springer IJIS 2026, s10207-026-01282-6); VulGNN unseen-project evaluation (arXiv 2603.29216).
- LLM/agent detectors: project-scale LLM study (arXiv 2601.19239, mean recall 21%); repository-level agent benchmark (arXiv 2503.03586); ChainVul (arXiv 2611.37035); SLR on LLMs for vulnerability detection (arXiv 2507.22659).
- Graph models: SemVul (arXiv 2609.06035).

## Consequence

The planned "shortcut audit" direction is largely covered by Risse et al. (2025), Wang et al. (2026) and Bian et al. (2026). A new contribution has to go beyond length, word counts and whitespace as single shortcuts.
