import pytest


@pytest.mark.slow
def test_train_smoke(smoke_model):
    assert smoke_model.exists()
    assert smoke_model.name == "best.pt"
