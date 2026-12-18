import itertools
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from eim.thesis import style

# Colour-vision-deficiency simulation matrices at severity 1.0 (dichromacy),
# Table 1 of Machado, Oliveira and Fernandes (2009). Applied to linear RGB.
CVD = {
    "protan": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deutan": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "tritan": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}
# Smallest OKLab distance (x100) two palette colours may have, under normal
# vision and under each simulated deficiency. Okabe-Ito's closest pair, bluish
# green and reddish purple, is 7.6 apart under deuteranopia.
MIN_DELTA_E = 7.5


def _linear(rgb):
    c = np.asarray(rgb, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab(linear_rgb):
    lms = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    ) @ np.clip(linear_rgb, 0, 1)
    return np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    ) @ np.cbrt(lms)


def _views(color):
    lin = _linear(to_rgb(color))
    yield "normal", _oklab(lin)
    for name, matrix in CVD.items():
        yield name, _oklab(np.array(matrix) @ lin)


def _delta_e(a, b):
    va, vb = dict(_views(a)), dict(_views(b))
    return {k: 100 * float(np.linalg.norm(va[k] - vb[k])) for k in va}


# --- palette and methods ---------------------------------------------------


@pytest.mark.parametrize(
    "a,b", list(itertools.combinations(range(len(style.PALETTE)), 2))
)
def test_every_palette_pair_is_distinct_with_and_without_cvd(a, b):
    deltas = _delta_e(style.PALETTE[a], style.PALETTE[b])
    worst = min(deltas, key=deltas.get)
    assert deltas[worst] >= MIN_DELTA_E, (
        f"{style.PALETTE[a]} vs {style.PALETTE[b]}: {deltas[worst]:.1f} under {worst}"
    )


def test_every_method_has_its_own_colour():
    # no colour repeats, not even across families, so
    # a figure with both families never shows two methods in one colour
    colours = [m.color for m in style.METHODS.values()]
    assert len(set(colours)) == len(colours) == len(style.PALETTE)


def test_occlusion_key_is_labelled_feature_ablation():
    # The computed method is Captum's FeatureAblation, not sliding-window Occlusion.
    assert style.method("occlusion").label == "Feature ablation"
    assert style.method("input_x_gradient").label == r"Input $\times$ Gradient"
    assert style.method("deeplift_shap").label == "DeepLIFT-SHAP"


def test_method_markers_separate_the_families():
    for m in style.METHODS.values():
        face = m.plot_kwargs()["markerfacecolor"]
        expected = m.color if m.family == "perturbation" else "white"
        assert to_rgb(face) == to_rgb(expected), m.label


# --- models, losses and reference lines ------------------------------------


def test_models_differ_by_line_style_and_losses_are_grey():
    dashes = [str(m.linestyle) for m in style.MODELS.values()]
    assert len(set(dashes)) == len(dashes)
    for line in [*style.LOSSES.values(), *style.REFERENCES.values()]:
        r, g, b = to_rgb(line.color)
        assert r == g == b, line.label
    train, holdout = style.LOSSES["train"], style.LOSSES["holdout"]
    assert train.color != holdout.color
    assert str(train.linestyle) != str(holdout.linestyle)


# --- sizes -----------------------------------------------------------------


def test_widths_follow_the_thesis_text_width():
    assert pytest.approx(style.TEXTWIDTH_PT / 72.27) == style.FULL_WIDTH
    assert style.figsize("full")[0] == pytest.approx(style.FULL_WIDTH)
    assert style.figsize("half")[0] == pytest.approx(style.HALF_WIDTH)
    assert style.HALF_WIDTH < style.FULL_WIDTH / 2


# --- saving ----------------------------------------------------------------


def _check_fonts(path):
    """Every font is a Type 3 font, whose glyphs live inside the PDF itself."""
    data = path.read_bytes()
    fonts = re.findall(rb"/Type /Font\b", data)
    subtypes = re.findall(rb"/Subtype /(Type3|Type1|TrueType|Type0)\b", data)
    assert fonts
    assert subtypes == [b"Type3"] * len(fonts)
    if style.latin_modern_dir() is not None:
        assert b"LMRoman10" in data  # the body font of the template
    if shutil.which("pdffonts"):
        run = subprocess.run(
            ["pdffonts", str(path)], capture_output=True, text=True, check=True
        )
        assert run.stderr == "", run.stderr
        rows = run.stdout.splitlines()[2:]
        assert rows
        assert all(row.split()[-5] == "yes" for row in rows)  # the "emb" column


def test_save_writes_vector_pdf_with_embedded_fonts(tmp_path):
    style.apply()
    fig, ax = plt.subplots(figsize=style.figsize("half"))
    ax.plot([0, 1, 2], [0.0, -0.5, 1.0], **style.method("lime").plot_kwargs())
    ax.set_xlabel("epoch")
    ax.legend()
    out = style.save(fig, tmp_path / "sub" / "fig.pdf")
    assert out.read_bytes().startswith(b"%PDF")
    _check_fonts(out)
    assert b"/Subtype /Image" not in out.read_bytes()


# --- epoch axis -------------------------------------------------


def test_epoch_axis_keeps_epoch_zero_and_autoscales_when_set_first():
    fig, ax = plt.subplots()
    style.epoch_axis(ax)
    ax.plot([0, 1, 10, 100, 400], [0, 1, 2, 3, 4])
    fig.canvas.draw()
    assert ax.get_xlim()[0] == 0
    assert ax.get_xlim()[1] >= 400
    plt.close(fig)


def test_save_refuses_other_formats(tmp_path):
    fig = plt.figure()
    with pytest.raises(ValueError, match=r"\.pdf"):
        style.save(fig, tmp_path / "fig.png")
    plt.close(fig)


def test_the_fonts_are_the_vendored_latin_modern():
    directory = style.latin_modern_dir()
    assert directory is not None and directory.name == "fonts"
    for name in ("regular", "italic", "bold", "bolditalic"):
        assert (directory / f"lmroman10-{name}.otf").is_file()


def test_the_pdf_backend_writes_the_vendored_fonts_first():
    from matplotlib.font_manager import FontPath

    lm = style.latin_modern_dir() / "lmroman10-regular.otf"
    other = "/aaa/mpl-data/fonts/ttf/cmmi10.ttf"  # sorts before any real path
    items = [((FontPath(other, 0), 0), 0), ((FontPath(str(lm), 0), 0), 1)]
    assert [name for _, name in style._font_order(items)] == [1, 0]
    assert style._font_order([3, 1, 2]) == [1, 2, 3]


def test_whole_pixels_cuts_the_size_as_the_macos_backend_did():
    # requested inches -> pages of the thesis PDFs, in points
    for size, page in [
        ((5.9055, 2.2441), (424.8, 161.28)),
        ((5.9055, 3.6614), (424.8, 263.52)),
        ((5.9055, 2.9528), (424.8, 212.4)),
    ]:
        fig = plt.figure(figsize=size)
        assert tuple(round(v * 72, 2) for v in style.whole_pixels(fig)) == page
        plt.close(fig)
    fig = plt.figure(figsize=(5.0, 7.2))  # already whole pixels: unchanged
    assert style.whole_pixels(fig) == (5.0, 7.2)
    plt.close(fig)


def test_save_does_not_patch_the_pdf_backend_outside_of_saving(tmp_path):
    from matplotlib.backends import backend_pdf

    fig = plt.figure()
    style.save(fig, tmp_path / "a.pdf")
    assert "sorted" not in vars(backend_pdf)


_COPY_AND_SAVE = """
import shutil, sys
from pathlib import Path
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from eim.thesis import style
src = Path(style.__file__).parent / "fonts"
dst = Path(sys.argv[1]) / "fonts"
shutil.copytree(src, dst)
style._FONTS = dst
with style.context():
    fig, ax = plt.subplots()
    ax.set_title(r"Latin $\\alpha_1 \\times \\int$ text")
    style.save(fig, sys.argv[2])
"""


def test_the_pdf_bytes_do_not_depend_on_where_the_fonts_are_installed(tmp_path):
    import sys

    # copies of the fonts beside matplotlib: one sorts before its mpl-data, one after
    site = Path(matplotlib.__file__).parent.parent
    outs = []
    for i, name in enumerate(("0eim-fonts-test", "zeim-fonts-test")):
        place = site / name
        out = tmp_path / f"out{i}.pdf"
        try:
            place.mkdir()
            run = subprocess.run(
                [sys.executable, "-c", _COPY_AND_SAVE, str(place), str(out)],
                capture_output=True,
                text=True,
            )
        finally:
            shutil.rmtree(place, ignore_errors=True)
        assert run.returncode == 0, run.stderr
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]


def test_the_font_folder_is_resolved_through_symlinks(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(style._FONTS.parent)
    assert (link / "fonts" / "lmroman10-regular.otf").is_file()
    assert style._FONTS.resolve() == style._FONTS
