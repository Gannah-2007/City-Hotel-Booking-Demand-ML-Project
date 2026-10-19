from src.data.loader import SOURCE_LABELS, load_h2


def test_schema_and_size():
    df = load_h2()
    assert df.shape == (79330, 31)
    assert list(df.columns) == SOURCE_LABELS
