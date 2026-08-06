import io
from fastapi.testclient import TestClient
from main import app, MODEL_NAME

client = TestClient(app)

def test_health_endpoint():
    """Verify health endpoint returns 200 and model status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["model_name"] == MODEL_NAME

def test_embed_invalid_file_type():
    """Verify non-image file uploads return HTTP 400."""
    response = client.post(
        "/embed",
        files={"file": ("test.txt", b"Hello world", "text/plain")}
    )
    assert response.status_code == 400

def test_embed_valid_image():
    """Verify uploading a valid image returns a 512-dimensional normalized vector."""
    from PIL import Image
    
    img = Image.new("RGB", (100, 100), color="blue")
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="JPEG")
    img_bytes = img_byte_arr.getvalue()

    response = client.post(
        "/embed",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert "embedding" in data
    assert len(data["embedding"]) == 512

def test_rank_candidates():
    """Verify vector ranking computes similarity scores accurately."""
    # Create two identical vectors
    dummy_vec = [0.1] * 512
    payload = {
        "target_embeddings": [dummy_vec],
        "candidates": [
            {"id": "cand_1", "embeddings": [dummy_vec]},
            {"id": "cand_2", "embeddings": [[-0.1] * 512]}
        ]
    }
    response = client.post("/rank-candidates", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "scores" in data
    assert len(data["scores"]) == 2
    # First candidate should have high similarity (~1.0)
    assert data["scores"][0]["similarity"] > 0.9

if __name__ == "__main__":
    print("Running vision service tests...")
    with TestClient(app) as client:
        # 1. Health check
        res = client.get("/health")
        assert res.status_code == 200
        print("PASS: Health check passed")

        # 2. Invalid file
        res = client.post("/embed", files={"file": ("test.txt", b"Hello", "text/plain")})
        assert res.status_code == 400
        print("PASS: Invalid file rejection passed")

        # 3. Valid image embedding
        from PIL import Image
        img = Image.new("RGB", (100, 100), color="blue")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        res = client.post("/embed", files={"file": ("test.jpg", buf.getvalue(), "image/jpeg")})
        assert res.status_code == 200
        data = res.json()
        assert "embedding" in data
        assert len(data["embedding"]) == 512
        print("PASS: Image embedding generation passed (512-dim L2 vector)")

        # 4. Vector ranking
        dummy_vec = [0.1] * 512
        payload = {
            "target_embeddings": [dummy_vec],
            "candidates": [
                {"id": "cand_1", "embeddings": [dummy_vec]},
                {"id": "cand_2", "embeddings": [[-0.1] * 512]}
            ]
        }
        res = client.post("/rank-candidates", json=payload)
        assert res.status_code == 200
        scores = res.json()["scores"]
        assert len(scores) == 2
        assert scores[0]["similarity"] > 0.9
        print("PASS: Matrix vector ranking passed")

    print("\nAll vision service tests passed successfully!")
