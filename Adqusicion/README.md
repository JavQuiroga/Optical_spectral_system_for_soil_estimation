# Monochromator

The monochromator comunicates via serial ports.

### Requeriments:

Pyserial: https://pypi.org/project/pyserial/

## Calibración del pushbroom (`calibracion_pushbroom.py`)

Captura todo el protocolo de calibración con la Daheng y el TLS-300XR. Cada paso dice qué poner, espera Enter y captura solo (exposición automática, darks por bloque con el obturador, bitácora, revisión de saturación).

```
pip install tifffile           # una vez, en el venv
python calibracion_pushbroom.py            # menú: 't' hace todo seguido, o elige un paso
python calibracion_pushbroom.py --paso 5   # un paso suelto
python calibracion_pushbroom.py --sim --auto --carpeta C:\tmp\prueba   # prueba sin hardware
```

Archivos: `E{etapa}_{calib}_{λ:04d}nm_{exp}ms_{n:03d}.tiff` en `CONFIG["CARPETA"]`, más `bitacora.csv`, `estado.json` y `E2_barrido_picos.csv`. Si se corta, vuelve a correr el paso: lo ya guardado se salta.
