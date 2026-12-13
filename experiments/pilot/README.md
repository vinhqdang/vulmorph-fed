# Pilot: can a GNN-free metric predict the value of a node abstraction?

BigVul sample of the main study (colab_data/bigvul.json.gz, same folds), 16 node-label
views, the main study's GGNN, folds 0-4 (repeat 0), seed 1000+fold.

    python3 experiments/pilot/build_views.py bigvul        # graphs + views (.pt, not committed)
    python3 experiments/pilot/train_view.py bigvul VIEW F   # one GGNN run -> runs/
    python3 experiments/pilot/metrics.py bigvul 0,1,2,3,4   # GNN-free metrics
    python3 experiments/pilot/analyze.py bigvul             # correlations

Result (13 Dec 2026): across all 16 views the pre-declared proxy metric correlates with
GNN AUC (Spearman 0.69), but so does the alphabet size (-0.69): the correlation only
separates text views from vocabulary-free ones. Within the 13 vocabulary-free views no
metric is significant (|rho| <= 0.53, p >= 0.06), and paired fold differences between
views are within fold-to-fold noise. A random 16-way grouping of grammar kinds scores
as well as the grammar kinds themselves (mean difference +0.006 over 5 folds).
