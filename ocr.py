import pytesseract
from PIL import Image
import io
import cv2
import numpy as np

def ordenar_puntos(puntos):
    puntos = puntos.reshape((4, 2))
    suma = puntos.sum(axis=1)
    diff = np.diff(puntos, axis=1)

    return np.array([
        puntos[np.argmin(suma)],   # top-left
        puntos[np.argmin(diff)],   # top-right
        puntos[np.argmax(suma)],   # bottom-right
        puntos[np.argmax(diff)]    # bottom-left
    ], dtype="float32")

def preprocesar_documento(img_cv):
    escala = 800 / img_cv.shape[1]
    img = cv2.resize(img_cv, (800, int(img_cv.shape[0] * escala)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    edged = cv2.Canny(blur, 30, 150)
    cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    doc_cnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break

    if doc_cnt is None:
        print("[INFO] No se detectó contorno, usando toda la imagen")
        return gray  

    # Warp si hay contorno
    puntos = ordenar_puntos(doc_cnt)
    (tl, tr, br, bl) = puntos

    ancho = 1000
    alto = 600
    destino = np.array([
        [0, 0],
        [ancho-1, 0],
        [ancho-1, alto-1],
        [0, alto-1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(puntos, destino)
    warp = cv2.warpPerspective(img, M, (ancho, alto))

    # Preprocesamiento OCR
    gray_warp = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    binario = cv2.adaptiveThreshold(
        gray_warp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 15
    )

    return binario

def extraer_texto(img_cv):
    preprocesada = preprocesar_documento(img_cv)
    config = "--oem 3 --psm 6"
    texto = pytesseract.image_to_string(preprocesada, lang="spa", config=config)
    return texto.strip()