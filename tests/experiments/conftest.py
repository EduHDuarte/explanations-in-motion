import pytest


def pytest_collection_modifyitems(config, items):
    # torch and xgboost each load their own libomp, and a process that uses
    # both crashes on macOS (see eim.experiments.boosting).
    dirs = {
        p for item in items for p in ("torch_tests", "xgb_tests") if p in str(item.path)
    }
    if len(dirs) == 2:
        pytest.exit(
            "run tests/torch_tests and tests/xgb_tests in separate pytest "
            "sessions: just test",
            returncode=4,
        )
