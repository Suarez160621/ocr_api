from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ocr import extraer_texto 
from PIL import Image
import io
import cv2
import numpy as np
from fastapi.staticfiles import StaticFiles
app = FastAPI()

@app.post("/Ocr_Img")
async def ocr_image(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read()))
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        texto = extraer_texto(img_cv)

        if not texto:
            return JSONResponse(content={"error": "No se detectó texto"}, status_code=404)

        return JSONResponse(content={"texto": texto})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
    
    
app.mount("/static", StaticFiles(directory="static"), name="static")




