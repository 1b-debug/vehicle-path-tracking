import json

import pytest

from verify_control import verify


def test_incomplete(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"quick": False}))
    (tmp_path / "metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        verify(tmp_path)
