import io
import os
import time
import logging
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageOps
import torch
from transformers import CLIPProcessor, CLIPModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vision-service")

MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
MODEL_VERSION = os.getenv("CLIP_MODEL_VERSION", "v1")

app = FastAPI(
    title="FoundLost Computer Vision AI Service",
    description="Dedicated service for generating CLIP image embeddings for Lost & Found items",
    version="1.0.0"
)

# CORS Middleware setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model container
class ModelContainer:
    model: Optional[CLIPModel] = None
    processor: Optional[CLIPProcessor] = None
    device: str = "cpu"

model_container = ModelContainer()

@app.on_event("startup")
async def load_model():
    """Load CLIP model once at startup into memory."""
    try:
        logger.info(f"Loading CLIP model: {MODEL_NAME}...")
        model_container.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {model_container.device}")
        
        model_container.processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        model_container.model = CLIPModel.from_pretrained(MODEL_NAME).to(model_container.device)
        model_container.model.eval()
        
        logger.info(f"Successfully loaded CLIP model '{MODEL_NAME}' on {model_container.device}")
    except Exception as e:
        logger.error(f"Failed to load CLIP model '{MODEL_NAME}': {e}")
        raise e

class EmbeddingResponse(BaseModel):
    embedding: List[float]
    dim: int
    model_name: str
    model_version: str
    created_at: str

class HealthResponse(BaseModel):
    status: str
    model_name: str
    device: str
    model_loaded: bool

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint to verify service and model status."""
    is_loaded = model_container.model is not None and model_container.processor is not None
    return HealthResponse(
        status="ok" if is_loaded else "degraded",
        model_name=MODEL_NAME,
        device=model_container.device,
        model_loaded=is_loaded
    )

@app.post("/embed", response_model=EmbeddingResponse)
async def generate_embedding(file: UploadFile = File(...)):
    """
    Generate CLIP embedding for an uploaded image file.
    Accepts image multipart file upload.
    Returns normalized 512-dimensional vector.
    """
    if not model_container.model or not model_container.processor:
        raise HTTPException(status_code=503, detail="AI Vision model is not ready")

    # Validate content type
    if file.content_type and not file.content_type.startswith("image/"):
        logger.warning(f"Invalid content-type: {file.content_type}")
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    try:
        # Read image bytes
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image file received")

        # Open image with PIL & resize to max 512x512 for optimization
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image = ImageOps.exif_transpose(image)  # Correct orientation
            image = image.convert("RGB")
            image.thumbnail((512, 512))  # Fast thumbnail resize
        except Exception as img_err:
            logger.error(f"Failed to process image bytes: {img_err}")
            raise HTTPException(status_code=400, detail=f"Invalid or corrupted image format: {str(img_err)}")

        # Preprocess and generate embedding using inference mode
        with torch.inference_mode():
            inputs = model_container.processor(images=image, return_tensors="pt").to(model_container.device)
            image_features = model_container.model.get_image_features(**inputs)
            
            # Extract tensor from output object if transformers returns BaseModelOutputWithPooling
            if not isinstance(image_features, torch.Tensor):
                if hasattr(image_features, "image_embeds"):
                    image_features = image_features.image_embeds
                elif hasattr(image_features, "pooler_output"):
                    image_features = image_features.pooler_output
                else:
                    image_features = image_features[0]

            # Normalize vector to unit length (L2 norm)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            embedding_vector = image_features.squeeze(0).cpu().numpy().tolist()

        return EmbeddingResponse(
            embedding=embedding_vector,
            dim=len(embedding_vector),
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            created_at=datetime.utcnow().isoformat() + "Z"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during embedding generation: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

class CandidateItem(BaseModel):
    id: str
    embeddings: List[List[float]]

class SimilarityRequest(BaseModel):
    target_embeddings: List[List[float]]
    candidates: List[CandidateItem]

class CandidateScore(BaseModel):
    id: str
    similarity: float

class SimilarityResponse(BaseModel):
    scores: List[CandidateScore]

@app.post("/rank-candidates", response_model=SimilarityResponse)
async def rank_candidates(request: SimilarityRequest):
    """
    Calculate maximum cosine similarity between target item embeddings and candidate item embeddings.
    Uses matrix multiplication for fast vector similarity search.
    """
    if not request.target_embeddings or not request.candidates:
        return SimilarityResponse(scores=[])

    try:
        target_tensor = torch.tensor(request.target_embeddings, dtype=torch.float32)
        # Normalize target vectors if not already
        target_norm = torch.nn.functional.normalize(target_tensor, p=2, dim=-1)

        scores = []
        for cand in request.candidates:
            if not cand.embeddings:
                scores.append(CandidateScore(id=cand.id, similarity=0.0))
                continue

            cand_tensor = torch.tensor(cand.embeddings, dtype=torch.float32)
            cand_norm = torch.nn.functional.normalize(cand_tensor, p=2, dim=-1)

            # Cosine similarity matrix between all target images & candidate images
            sim_matrix = torch.mm(target_norm, cand_norm.t())
            max_sim = torch.max(sim_matrix).item()

            # Clamp between 0.0 and 1.0
            similarity_score = max(0.0, min(1.0, float(max_sim)))
            scores.append(CandidateScore(id=cand.id, similarity=similarity_score))

        return SimilarityResponse(scores=scores)
    except Exception as e:
        logger.error(f"Error in vector similarity ranking: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Vector ranking failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
