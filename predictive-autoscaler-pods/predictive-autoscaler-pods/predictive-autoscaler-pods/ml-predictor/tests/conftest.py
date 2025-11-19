import pytest

@pytest.fixture
def sample_data():
    return {"input": [1, 2, 3], "expected": 6}