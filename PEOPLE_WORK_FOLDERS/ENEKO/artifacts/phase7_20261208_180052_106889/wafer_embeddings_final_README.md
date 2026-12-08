Final wafer embeddings

Archivo: wafer_embeddings_final.csv.

Contiene 25.411 filas, una por wafer, con las siguientes columnas:
- origIndex: identificador del wafer en el dataset.
- fold: particion original; 1–4 corresponden a desarrollo y 0 a test.
- failureType: etiqueta real del defecto.
- emb_01…`emb_64`: caracteristicas extraidas por el encoder final.
Los mapas se prepararon a 128×128 mediante reducción proporcional con vecino mas proximo cuando era necesaria y padding centrado. La entrada del autoencoder utiliza tres canales one-hot para fondo, chip correcto y chip defectuoso.

El autoencoder final se entreno durante cinco epocas exclusivamente con los mapas de los folds 1–4, sin utilizar las etiquetas de defecto. Despues se extrajeron los embeddings de todos los wafers, incluido fold 0, sin actualizar sus parametros.

Para clasificacion, utilizar unicamente emb_01…`emb_64` como variables de entrada. origIndex, fold y failureType son metadatos y no deben incluirse como caracteristicas.

Esta tabla permite entrenar el clasificador final con folds 1–4 y evaluarlo en fold 0. No debe utilizarse para repetir la validacion cruzada de desarrollo: para eso estan los embeddings generados con el encoder especifico de cada particion en la fase 6.

Para combinar esta tabla con las caracteristicas manuales, unir mediante origIndex, comprobando tambien etiquetas y folds. No asumir que las filas estan en el mismo orden.

Se verificaron la unicidad de los identificadores, la correspondencia con el dataset original y la conservacion exacta de los embeddings float32 tras guardar y cargar el CSV.