import eim
import eim.experiments
import eim.thesis


def test_package_imports():
    assert eim.__doc__ and eim.experiments.__doc__ and eim.thesis.__doc__
