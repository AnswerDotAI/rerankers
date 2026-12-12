import base64

import pytest

from rerankers.utils import prep_image_docs


def test_unicode_image_path_and_base64(tmp_path):
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "café.png"
    image.new("RGB", (2, 2), color="red").save(path)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")

    local, inline = prep_image_docs([str(path), encoded], doc_ids=["file", "inline"])

    assert local.image_path == str(path)
    assert inline.image_path is None
    assert local.base64 == inline.base64 == encoded
    assert [local.doc_id, inline.doc_id] == ["file", "inline"]
