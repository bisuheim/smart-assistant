from app import load_config


def test_defaults_present():
    cfg = load_config("does-not-exist.yaml")
    assert "db_path" in cfg and "embedding_model" in cfg
