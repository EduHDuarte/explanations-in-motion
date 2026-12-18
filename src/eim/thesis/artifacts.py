"""The 47 artifacts of the thesis: 20 figures and 27 tables.

Paths are relative to the output directory (``EIM_OUTPUT``); they are the same
as the sub-paths of the thesis sources, so ``figures/`` and ``tables/`` of the
thesis match ``outputs/figures`` and ``outputs/tables`` one to one.
"""

FIGURES: tuple[str, ...] = (
    "figures/antecedentes/pilot-tolerance.pdf",
    "figures/introducao/iris-vector.pdf",
    "figures/medidas/iris-dates.pdf",
    "figures/metodo/budget-curves.pdf",
    "figures/metodo/milestones.pdf",
    "figures/metodo/pipeline.pdf",
    "figures/resultados/after-min-angle.pdf",
    "figures/resultados/ground-truth.pdf",
    "figures/resultados/milestone-readings.pdf",
    "figures/resultados/norm-ratios.pdf",
    "figures/resultados/stability-rules.pdf",
    "figures/resultados/tolerance-curve.pdf",
    "figures/resultados/trajectory.pdf",
    "figures/resultados/other-methods-adult.pdf",
    "figures/resultados/other-methods-breast-cancer.pdf",
    "figures/resultados/other-methods-iris.pdf",
    "figures/resultados/other-methods-puma32h.pdf",
    "figures/resultados/other-methods-spambase.pdf",
    "figures/resultados/other-methods-synthetic.pdf",
    "figures/resultados/other-methods-vehicle.pdf",
)

TABLES: tuple[str, ...] = (
    "tables/budget.tex",
    "tables/datasets.tex",
    "tables/iris-dates.tex",
    "tables/measures-toy.tex",
    "tables/results-after-min.tex",
    "tables/results-budget-two-thirds.tex",
    "tables/results-iris.tex",
    "tables/results-milestones.tex",
    "tables/results-models.tex",
    "tables/results-parity.tex",
    "tables/results-readings-final-holdout_min.tex",
    "tables/results-readings-final-patience.tex",
    "tables/results-readings-final-gl2.tex",
    "tables/results-readings-previous-holdout_min.tex",
    "tables/results-repeats-50.tex",
    "tables/results-repeats-50-previous.tex",
    "tables/results-repeats-50-two-thirds.tex",
    "tables/results-sensitivity.tex",
    "tables/software.tex",
    "tables/stability-rules.tex",
    "tables/other-methods-adult.tex",
    "tables/other-methods-breast-cancer.tex",
    "tables/other-methods-iris.tex",
    "tables/other-methods-puma32h.tex",
    "tables/other-methods-spambase.tex",
    "tables/other-methods-synthetic.tex",
    "tables/other-methods-vehicle.tex",
)

ALL: tuple[str, ...] = FIGURES + TABLES
