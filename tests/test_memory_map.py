import numpy as np

from pythia.server.memory_map import layout


def items(vectors):
    return [
        {"kind": "answer", "label": str(i), "embedding": list(v)} for i, v in enumerate(vectors)
    ]


def test_related_items_end_up_together_and_linked():
    rng = np.random.default_rng(1)
    centres = np.eye(384)[:2]
    vectors = [centres[i % 2] + rng.normal(scale=0.01, size=384) for i in range(20)]
    result = layout(items(vectors))
    at = np.array([(p["x"], p["y"]) for p in result["points"]])
    assert at.min() >= 0 and at.max() <= 1
    distance = np.linalg.norm(at[:, None] - at[None], axis=2)
    same = np.arange(20)[:, None] % 2 == np.arange(20)[None] % 2
    assert distance[same].max() < distance[~same].min()
    assert result["links"] and all(a % 2 == b % 2 for a, b in result["links"])
    assert "embedding" not in result["points"][0]


def test_any_number_of_items_has_a_layout():
    for n in range(7):
        assert len(layout(items(np.eye(384)[:n]))["points"]) == n
