import io
import math
import os
from fastapi.testclient import TestClient
from PIL import Image
from main import app, MODEL_NAME, model_container


def _make_jpeg_bytes(width=100, height=100, color="blue"):
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def run_all_tests():
    print("Running vision service tests...")
    with TestClient(app) as client:
        # 1. Health check (200 when loaded)
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["model_name"] == MODEL_NAME
        print("PASS: Health check passed (200 ok, model_loaded=True)")

        # 2. Health check returns 503 when model is not loaded
        saved_model = model_container.model
        model_container.model = None
        try:
            res_degraded = client.get("/health")
            assert res_degraded.status_code == 503
            assert res_degraded.json()["model_loaded"] is False
            print("PASS: Health check returns 503 when model is not loaded")
        finally:
            model_container.model = saved_model

        # 3. Invalid content-type rejection
        res = client.post("/embed", files={"file": ("test.txt", b"Hello", "text/plain")})
        assert res.status_code == 400
        print("PASS: Invalid file rejection passed")

        # 4. Corrupted image bytes rejection
        res = client.post("/embed", files={"file": ("bad.jpg", b"not-a-real-jpeg", "image/jpeg")})
        assert res.status_code == 400
        print("PASS: Corrupted image rejection passed")

        # 5. Oversized payload rejection (> MAX_IMAGE_BYTES)
        oversized = b"x" * (10 * 1024 * 1024 + 1)
        res = client.post("/embed", files={"file": ("huge.jpg", oversized, "image/jpeg")})
        assert res.status_code == 413
        print("PASS: Oversized image (>10MB) rejected with 413")

        # 6. Valid image embedding + L2 norm check
        img_bytes = _make_jpeg_bytes(100, 100, "blue")
        res = client.post("/embed", files={"file": ("test.jpg", img_bytes, "image/jpeg")})
        assert res.status_code == 200
        vec1 = res.json()["embedding"]
        assert len(vec1) == 512
        norm1 = math.sqrt(sum(v * v for v in vec1))
        assert abs(norm1 - 1.0) < 1e-4
        print("PASS: Image embedding generation passed (512-dim L2 vector)")

        # 7. Large high-resolution image (2000x1500) embedding
        large_bytes = _make_jpeg_bytes(2000, 1500, "green")
        res_large = client.post("/embed", files={"file": ("large.jpg", large_bytes, "image/jpeg")})
        assert res_large.status_code == 200
        assert len(res_large.json()["embedding"]) == 512
        print("PASS: Large image (2000x1500) embedding passed")

        # 8. Repeated sequential requests produce deterministic identical embeddings
        res_repeat = client.post("/embed", files={"file": ("test.jpg", img_bytes, "image/jpeg")})
        assert res_repeat.status_code == 200
        vec2 = res_repeat.json()["embedding"]
        cosine = sum(a * b for a, b in zip(vec1, vec2))
        assert cosine > 0.9999
        print("PASS: Repeated /embed requests are deterministic")

        # 9. Shared-secret authentication enforcement
        os.environ["VISION_API_SECRET"] = "super-secret-test-key"
        try:
            res_no_hdr = client.post("/embed", files={"file": ("test.jpg", img_bytes, "image/jpeg")})
            assert res_no_hdr.status_code == 401

            res_bad_hdr = client.post(
                "/embed",
                files={"file": ("test.jpg", img_bytes, "image/jpeg")},
                headers={"X-Vision-Secret": "wrong-key"},
            )
            assert res_bad_hdr.status_code == 401

            res_ok_hdr = client.post(
                "/embed",
                files={"file": ("test.jpg", img_bytes, "image/jpeg")},
                headers={"X-Vision-Secret": "super-secret-test-key"},
            )
            assert res_ok_hdr.status_code == 200
            print("PASS: Shared-secret authentication (X-Vision-Secret) passed")
        finally:
            os.environ.pop("VISION_API_SECRET", None)

        # 10. Vector ranking
        dummy_vec = [0.1] * 512
        payload = {
            "target_embeddings": [dummy_vec],
            "candidates": [
                {"id": "cand_1", "embeddings": [dummy_vec]},
                {"id": "cand_2", "embeddings": [[-0.1] * 512]},
            ],
        }
        res = client.post("/rank-candidates", json=payload)
        assert res.status_code == 200
        scores = res.json()["scores"]
        assert len(scores) == 2
        assert scores[0]["similarity"] > 0.9
        print("PASS: Matrix vector ranking passed")

    print("\nAll 10 vision service tests passed successfully!")


if __name__ == "__main__":
    run_all_tests()
