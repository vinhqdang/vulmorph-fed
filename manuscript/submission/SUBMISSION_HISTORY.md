# Manuscript Submission History

Tracking log of all journal submissions, editorial outcomes, and major revisions for this study.

| # | Venue | Publisher | Manuscript ID | Submitted | Decision Date | Outcome | Notes / Key Feedback |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | *Information and Software Technology* (IST) | Elsevier | `INFSOF-D-26-00805` | May 2026 | May 2026 | Desk Reject | Earlier federated/VulMorph-Fed framing (`v1`). |
| 2 | *Science of Computer Programming* (SCP) | Elsevier | `SCICO-D-26-00310` | Jun 2026 | Aug 2026 | Reject (Peer Review) | Reviewers flagged federated split validity (Devign 2-repo split), bibliography duplicates/attributions, and unvalidated operation taxonomy. Led to pivot (`v2`) isolating centralized node representation and adding 212-callee static-analysis validation + conditional entropy diagnostic. |
| 3 | *Journal of Computer Languages* (COLA) | Elsevier | `COLA-D-26-00245` | Aug 2026 | Oct 2026 | Reject (Peer Review) | Reviewers requested stronger normalization baselines (`VAR`/`FUN`), broader multi-corpus evaluation, complete matched folds across granularities, and explicit embedding-capacity controls. |
| 4 | *Empirical Software Engineering* (EMSE) | Springer | `EMSE-D-26-01463` | Nov 2026 | 27 Nov 2026 | Desk Reject (Capacity) | Returned without review due to editorial/reviewer capacity constraints rather than scientific defects. |
| 5 | ***Journal of Systems and Software* (JSS)** | Elsevier | *Pending assignment* | **28 Nov 2026** | 12 Dec 2026 | **Desk Reject (pre-screening)** | Editor-in-Chief (D. C. Shepherd): not yet ready for a leading journal on scientific quality, novelty and presentation; suggests workshop/conference feedback first. No reviewer comments.<br>**Submitted version: major `v3` scientific & experimental upgrade:**<br>• Retitled: *"What Should a Program Graph Node Carry? Controlled Empirical and Information-Theoretic Analysis for Cross-Project Vulnerability Detection"*<br>• Fixed internal AST `<UNK>` lexical bug & fitted `lexical` / `normalized` vocabularies strictly per training fold.<br>• Added Type-2 `VAR`/`FUN` alpha-renaming baseline and rank-9 linear bottleneck capacity control (`kind_proj9`, +0.086 ΔAUC, *p* < 0.001).<br>• Added `PrimeVul` (fixing upstream HF boolean polarity bug) alongside `BigVul`, `DiverseVul`, and `Devign`; fixed iterative mega-project train-only isolation (max single-project test share ≤26%).<br>• Completed 100% symmetric 10-fold GPU evaluation (500 trained models across 3 corpora × 3 GNN backbones + granularities \|T\| ∈ {8, 16, 32}); `kind` wins 9/9 cells (+0.054 to +0.136 pooled ΔAUC, 86/90 folds).<br>• Added structured Wohlin et al. Threats to Validity, JSS Highlights (≤85 chars), and 27-claim automated consistency checker (`check_manuscript.py`). |
| 6 | *High-Confidence Computing* (HCC) | Elsevier | *Pending assignment* | **13 Dec 2026** (transfer from JSS) | 16 Dec 2026 | **Reject (insufficient novelty)** | Editor-in-Chief (Z. Cai): within aims and scope, declined for lack of sufficient novelty given submission volume; no detailed reviewer comments in the decision email. Submitted 13 Dec 2026 via the Article Transfer Service after the JSS desk rejection; single anonymized review; APC covered by Shandong University for accepted articles. Files as submitted: `manuscript/hcc/upload/` (manuscript PDF, LaTeX source zip, highlights, Figure_2/3, cover letter, Declarations.docx). Manuscript rebuilt in `manuscript/hcc/` from the controlled-study version (size rule, size-binned AUC, formatting artefact, LineVul raw/normalised, blind annotation), updated with 2025–2026 literature (Risse et al. ISSTA 2025; Wang et al. CMC 2026 on length; Bian et al. arXiv 2611.24489 on the BigVul whitespace imbalance; label-quality and LLM-detector studies); novelty claims narrowed accordingly. |
| 7 | *Results in Engineering* (RINENG) | Elsevier | *Pending assignment* | **16 Dec 2026** | — | **Under review (submitted)** | Double-anonymized review. Authors: Quang-Vinh Dang (1st), Dat Le (UEF, corresponding), Minh Ngoc Dinh (Millennia Education). Files as submitted: `manuscript/rineng/upload/` (anonymised manuscript PDF + LaTeX source, Highlights.docx, Title_Page.docx). Same content as the HCC version. Open access, list APC USD 2,320 before geographical pricing. |

---

## Last Submission Metadata (JSS — 28 Nov 2026, rejected 12 Dec 2026)

- **Target Journal:** *Journal of Systems and Software* (Elsevier, Q1, Double-Blind Review)
- **Title:** `What Should a Program Graph Node Carry? Controlled Empirical and Information-Theoretic Analysis for Cross-Project Vulnerability Detection`
- **Corresponding Author:** Quang-Vinh Dang (`vinh.dq4@buv.edu.vn`, ORCID: `0000-0002-3877-8024`, British University Vietnam)
- **Keywords:** `Software Vulnerability Detection; Cross-Project Generalization; Program Representation; Abstract Syntax Trees; Graph Neural Networks; Empirical Software Engineering`
- **Submission Files (`manuscript/`):**
  - Double-blind Manuscript: `manuscript/latex/main.pdf` (and LaTeX sources `manuscript/latex/*.tex`, `ref.bib`, `manuscript/figures/*.pdf`)
  - Title Page: `manuscript/submission/title_page.pdf`
  - Highlights: `manuscript/submission/highlights.pdf` (`highlights.tex`)
  - Cover Letter: `manuscript/submission/cover_letter.pdf` (`cover_letter.md`)
  - Declaration of Competing Interest: `manuscript/submission/declaration_of_competing_interest.md`
