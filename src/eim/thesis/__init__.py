"""Figures and tables of the thesis, generated from data/.

Every generator draws with the ``agg`` backend, so the PDFs do not depend on the
platform's default backend.
"""

import matplotlib

matplotlib.use("agg")
