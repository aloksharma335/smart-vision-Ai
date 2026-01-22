"""
FastAPI Application for Smart Vision AI
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import yaml
from typing import List
import tempfile
import shutil

from classification.models import ModelFactory
from inference.inference import Predictor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load config
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize app
app = FastAPI(
    title=config['project']['name'],
    description=config['project']['description'],
    version=config['project']['version']
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models
try:
    classification_model = ModelFactory.create_model(
        config['models']['classification']['name'],
        num_classes=config['models']['classification']['num_classes']
    )
    predictor = Predictor(
        classification_model,
        confidence_threshold=config['inference']['confidence_threshold']
    )
    logger.info("Models loaded successfully")
except Exception as e:
    logger.error(f"Error loading models: {e}")
    predictor = None


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": config['project']['name'],
        "status": "running",
        "version": config['project']['version']
    }


@app.get("/health")
async def health():
    """Health check"""
    return {"status": "healthy"}


@app.get("/models")
async def get_models():
    """Get available models"""
    return {
        "classification_models": list(ModelFactory.MODELS.keys()),
        "current_model": config['models']['classification']['name']
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict on uploaded image
    
    Args:
        file: Image file
        
    Returns:
        Prediction results
    """
    if not predictor:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Save temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        result = predictor.predict_single(tmp_path)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink()


@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Predict on multiple images
    
    Args:
        files: List of image files
        
    Returns:
        List of prediction results
    """
    if not predictor:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    results = []
    temp_files = []
    
    try:
        # Save all files temporarily
        for file in files:
            if not file.content_type.startswith('image/'):
                raise HTTPException(status_code=400, detail="All files must be images")
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                content = await file.read()
                tmp.write(content)
                temp_files.append(tmp.name)
        
        # Predict on all
        results = predictor.predict_batch(temp_files)
        return JSONResponse(content=results)
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Cleanup temp files
        for tmp_path in temp_files:
            Path(tmp_path).unlink()


@app.get("/config")
async def get_config():
    """Get current configuration"""
    return config


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)