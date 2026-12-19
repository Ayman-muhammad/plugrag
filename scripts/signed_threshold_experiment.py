
import numpy as np
from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")
collection = "signed_threshold_experiment"

client.create_collection(
    collection_name=collection,
    vectors_config=models.VectorParams(
        size=3,
        distance=models.Distance.COSINE,
    ),
)

client.upsert(
    collection_name=collection,
    points=[
        models.PointStruct(
            id=1,
            vector=[1.0, 0.0, 0.0],
            payload={"label": "positive"},
        ),
        models.PointStruct(
            id=2,
            vector=[0.0, 1.0, 0.0],
            payload={"label": "zero"},
        ),
        models.PointStruct(
            id=3,
            vector=[-1.0, 0.0, 0.0],
            payload={"label": "negative"},
        ),
    ],
)

print("\nSIGNED FLOAT32 BOUNDARY EXPERIMENT")
print("=" * 50)

for requested_threshold in [-1.0, 0.0, 1.0]:
    rounded = np.float32(requested_threshold)

    predecessor = np.nextafter(
        rounded,
        np.float32(-np.inf),
    )

    response = client.query_points(
        collection_name=collection,
        query=[1.0, 0.0, 0.0],
        limit=10,
        score_threshold=float(predecessor),
        with_payload=True,
    )

    actual = {
        point.payload["label"]
        for point in response.points
        if point.score >= requested_threshold
    }

    baseline_response = client.query_points(
        collection_name=collection,
        query=[1.0, 0.0, 0.0],
        limit=10,
        with_payload=True,
    )

    expected = {
        point.payload["label"]
        for point in baseline_response.points
        if point.score >= requested_threshold
    }

    print(f"\nRequested threshold: {requested_threshold}")
    print(f"Float32 value      : {float(rounded)}")
    print(f"Predecessor        : {float(predecessor)}")
    print(f"Expected results   : {sorted(expected)}")
    print(f"Actual results     : {sorted(actual)}")
    print(f"PASS               : {actual == expected}")

    assert actual == expected, (
        f"Boundary mismatch for threshold {requested_threshold}"
    )

client.close()

print("\nAll signed boundary checks passed.")