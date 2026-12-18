import json

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.image import AxesImage

from eim.thesis import iris_vector, paths, style


@pytest.fixture
def run(tmp_path):
    # four recorded points, the minimum at the third
    (tmp_path / "meta.json").write_text(json.dumps({"min_point": 20}))
    vectors = np.array(
        [
            [0.1, 0.1, 0.1, 0.1],
            [0.2, 0.1, 0.4, 0.5],
            [0.3, 0.1, 0.8, 1.3],
            [0.8, 0.1, 1.8, 3.0],
        ]
    )
    np.savez(tmp_path / "explanations.npz", points=[0, 10, 20, 30], permutation=vectors)
    return tmp_path


def test_the_vector_is_read_at_the_minimum_of_the_validation_loss(run):
    point, vector = iris_vector.vector_at_minimum(run)
    assert point == 20
    assert vector.tolist() == [0.3, 0.1, 0.8, 1.3]


def _figure(vector=(0.3, 0.1, 0.8, 1.3)):
    with style.context("thesis"):
        return iris_vector.figure(np.array(vector))


def test_the_figure_shows_the_photo_beside_one_bar_per_feature():
    fig = _figure()
    photo, bars = fig.axes
    assert any(isinstance(a, AxesImage) for a in photo.get_children())
    assert not photo.axison
    widths = [p.get_width() for p in bars.patches]
    assert widths == pytest.approx([0.3, 0.1, 0.8, 1.3])
    labels = [t.get_text() for t in bars.get_yticklabels()]
    assert labels == ["sepal length", "sepal width", "petal length", "petal width"]
    assert bars.get_xlabel() == "permutation importance"
    assert bars.yaxis_inverted()  # the first feature on top, as in the text
    plt.close(fig)


def test_the_bars_use_the_colour_of_permutation_importance():
    fig = _figure()
    colour = matplotlib.colors.to_rgba(style.method("permutation").color)
    assert all(p.get_facecolor() == pytest.approx(colour) for p in fig.axes[1].patches)
    plt.close(fig)


def test_the_figure_fits_the_text_width():
    fig = _figure()
    assert fig.get_size_inches()[0] == pytest.approx(style.FULL_WIDTH)
    plt.close(fig)


def test_build_writes_the_thesis_pdf(run, tmp_path):
    out = iris_vector.build(run, tmp_path / "iris-vector.pdf")
    assert out.suffix == ".pdf"
    assert out.stat().st_size > 0


@pytest.mark.skipif(
    not (paths.full_runs_dir() / iris_vector.RUN / "explanations.npz").exists(),
    reason="the Iris run is not on this machine",
)
def test_the_iris_run_gives_the_vector_in_the_text():
    point, vector = iris_vector.vector_at_minimum(
        paths.full_runs_dir() / iris_vector.RUN
    )
    assert point == 584
    assert np.round(vector, 3).tolist() == [0.315, 0.082, 0.830, 1.325]
