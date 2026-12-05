import tempfile
from pathlib import Path
from visioncheck.generator import generate_dataset

def test_dataset_has_images_and_questions():
    with tempfile.TemporaryDirectory() as tmp:
        records = generate_dataset(3, tmp, seed=10)
        assert len(records) == 3
        for rec in records:
            assert (Path(tmp) / rec["image"]).exists()
            assert len(rec["tasks"]) == 5
            assert rec["answer_source"]
            assert all("question" in t and "answer" in t for t in rec["tasks"])
