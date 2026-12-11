import numpy as np
from PIL import Image

def pad_wafer_map(wafer_map, target_size=128):
    """Center a wafer map on a square background"""

    #Obtenemos las dimensiones originales
    height, width = wafer_map.shape

    #El padding solo añade fondo: no puede reducir el mapa
    if height > target_size or width > target_size:
        raise ValueError("The map must fit within the target size")

    #Calculamos cuantas columnas y filas faltan
    extra_height = target_size - height
    extra_width = target_size - width

    #Repartimos el fondo entre ambos lados
    #Si sobra un pixel queda abajo o a la derecha
    top = extra_height // 2
    bottom = extra_height - top

    left = extra_width // 2
    right = extra_width - left

    #Añadimos ceros que representan posiciones sin chip
    return np.pad(
        wafer_map,
        pad_width=((top,bottom), (left,right)),
        mode="constant",
        constant_values=0,
    )

def prepare_wafer_map(wafer_map, target_size=128):
    """Reduce oversized map if needed then apply centered padding"""

    height, width = wafer_map.shape

    #Si ya cabe no cambiamos su resolucion
    resized_map = wafer_map

    if height > target_size or width > target_size:
        #Usamos un mismo factor para ambas dimensiones
        scale = min(target_size/ height, target_size / width)

        #Redondeamos porque las dimensiones debe ser enteras
        new_height = max(1, round(height * scale))
        new_width = max(1, round(width * scale))

        #Pillow recibe las dimensiones como altura, ancho
        image = Image.fromarray(wafer_map)

        #Vecino mas cercano conserva los valores 
        resized_map = np.array(
            image.resize(
                (new_width, new_height),
                resample=Image.Resampling.NEAREST,
            )
        )

    #Completamos el tamaño final con fondo
    return pad_wafer_map(resized_map,target_size)