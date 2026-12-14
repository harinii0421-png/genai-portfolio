import io
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from auditor import MODEL_ID, audit_pil_image

app = FastAPI(
    title="Multimodal Product Listing & Compliance Auditor",
    description="Audits product images against seller text using Google Gemini Structured Outputs and deterministic guardrails.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": MODEL_ID}


@app.post("/audit-listing")
async def audit_listing_endpoint(
    image: UploadFile = File(..., description="Product image file (.png, .jpg, .webp)"),
    seller_title: str = Form(..., description="Seller's proposed product title"),
    seller_description: str = Form(..., description="Seller's proposed product description"),
):
    # 1. Read uploaded bytes and validate image format via Pillow
    try:
        image_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(image_bytes))
        pil_image.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {str(e)}")

    # 2. Run Gemini multimodal audit + deterministic guardrails
    try:
        result = audit_pil_image(
            img=pil_image,
            seller_title=seller_title,
            seller_description=seller_description,
        )
        return {
            "filename": image.filename,
            "model_used": MODEL_ID,
            **result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini audit error: {str(e)}")
