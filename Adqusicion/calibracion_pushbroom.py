# -*- coding: utf-8 -*-
"""
Calibración automatizada del pushbroom (Daheng MER3-138-136G3M-P-SWIR + TLS-300XR).

Sigue el "Protocolo de calibración del pushbroom" paso a paso. Tú alineas el
montaje que pide cada paso, das Enter y el script captura, guarda, revisa
saturación y anota la bitácora.

Uso (desde la carpeta Adqusicion, con el venv mono312 activo):
    python calibracion_pushbroom.py               # menú: todo seguido o un paso
    python calibracion_pushbroom.py --paso 5      # un paso directo
    python calibracion_pushbroom.py --sim --auto  # prueba en seco sin hardware

Nombres de archivo (acordados con el script de análisis del simulador):
    E{etapa}_{calib}_{λ:04d}nm_{exp}ms_{n:03d}.tiff   (un TIFF 16 bit por cuadro)
    - λ = 0000nm para luz blanca y darks; exp en ms con "p" decimal (0p5ms).
    - Escaneos (cuadrado, usaf, borde): un TIFF multipágina por escaneo y por
      exposición + json del mismo nombre con fps, velocidad_mm_s y paso_um.
Todo va a una sola carpeta (CONFIG["CARPETA"]). Si un punto ya tiene sus
archivos se salta, así que puedes cortar y volver a correr sin perder nada.
"""

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import msvcrt  # Windows: detectar teclas sin bloquear
except ImportError:  # pragma: no cover
    msvcrt = None

try:
    import tifffile
except ImportError:
    tifffile = None


# =============================================================================
# CONFIGURACIÓN (lo único que normalmente hay que tocar)
# =============================================================================
CONFIG = {
    "CARPETA": r"D:\JavierSTSIVA\Calibracion_pushbroom",
    "CAM_INDEX": 1,
    "PUERTO_MONO": "COM4",

    # Lista de exposiciones de todo el protocolo (ms). Los darks de E1 cubren esta lista.
    "EXPOSICIONES_MS": [1, 2, 5, 10, 20, 50, 100, 200],

    "N_CAPTURAS": 10,     # capturas por punto
    "N_DARK": 20,         # capturas por dark (E1, E3, E4)
    "N_DARK_BLOQUE": 10,  # dark con obturador cerrado al empezar cada bloque de E2
    "N_SNR": 100,

    # Bloques del monocromador (los mismos de scan_tls_daheng.py de la tesis):
    # (λ_inicio, λ_fin, rejilla, filtro). Revisa que el filtro de orden quede
    # puesto por encima de ~800 nm.
    "BLOQUES_MONO": [
        (400, 700, 1, 2),
        (701, 1000, 2, 3),
        (1001, 1700, 2, 4),
    ],
    "ESPERA_LAMBDA_S": 2.0,    # asentamiento tras cada GOWAVE
    "ESPERA_REJILLA_S": 10.0,
    "ESPERA_FILTRO_S": 5.0,
    "USAR_OBTURADOR": True,    # SHUTTER C / SHUTTER O del TLS; si no responde, el script lo pide a mano

    # Barrido 2.1
    "BARRIDO": [(400, 1000, 5), (1010, 1700, 10)],
    # Barrido fino 2.2: centros, ±semiancho, paso
    "FINO_CENTROS": [450, 550, 700, 900, 1100],
    "FINO_SEMIANCHO": 15,
    "FINO_PASO": 1,
    # Cuchilla 2.4
    "CUCHILLA": (400, 1700, 50),
    # Cierre E4
    "CONTROL_LAMBDAS": [450, 600, 700, 900, 1100],

    # Rango de pico aceptado (fracción del máximo DN)
    "PICO_MIN": 0.50,
    "PICO_MAX": 0.80,
    "PICO_OBJETIVO": 0.65,

    # Etapa 3: larga = FACTOR_LARGA × corta
    "FACTOR_LARGA": 40,
    # Linealidad 1.2
    "N_LINEALIDAD": 15,
    "DERIVA_MAX": 0.01,

    "LAMPARA_MIN": 20,  # minutos de calentamiento de la halógena
}


# =============================================================================
# Utilidades
# =============================================================================
def fmt_exp(ms: float) -> str:
    s = f"{ms:.3f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def nombre(etapa, calib, lam_nm, exp_ms, n, ext="tiff"):
    return f"E{etapa}_{calib}_{int(round(lam_nm)):04d}nm_{fmt_exp(exp_ms)}ms_{n:03d}.{ext}"


def guardar_tiff(path: Path, img: np.ndarray):
    img = np.ascontiguousarray(img.astype(np.uint16))
    if tifffile is not None:
        tifffile.imwrite(str(path), img)
    else:
        from PIL import Image
        Image.fromarray(img).save(str(path), format="TIFF")


def tecla_pulsada():
    """Devuelve la tecla pulsada (minúscula) o None, sin bloquear."""
    if msvcrt is not None and msvcrt.kbhit():
        k = msvcrt.getwch()
        return k.lower()
    return None


def centro_gauss(perfil: np.ndarray):
    """Centro sub-píxel (gaussiana de 3 puntos) y FWHM (cruce a media altura)."""
    p = np.asarray(perfil, dtype=np.float64)
    p = p - np.percentile(p, 10)
    i = int(np.argmax(p))
    if p[i] <= 0:
        return float("nan"), float("nan")
    if 0 < i < len(p) - 1 and min(p[i - 1], p[i], p[i + 1]) > 0:
        a, b, c = np.log(p[i - 1]), np.log(p[i]), np.log(p[i + 1])
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        d = 0.0
    centro = i + float(np.clip(d, -1, 1))
    half = p[i] / 2
    l = i
    while l > 0 and p[l] > half:
        l -= 1
    r = i
    while r < len(p) - 1 and p[r] > half:
        r += 1
    xl = l + (half - p[l]) / (p[l + 1] - p[l]) if p[l + 1] != p[l] else l
    xr = r - 1 + (p[r - 1] - half) / (p[r - 1] - p[r]) if p[r - 1] != p[r] else r
    return centro, float(xr - xl)


def filas_iluminadas(img: np.ndarray, frac=0.5):
    """Primera y última fila con señal (rendija) a partir del perfil por filas."""
    perfil = img.astype(np.float64).max(axis=1)
    perfil -= np.percentile(perfil, 5)
    if perfil.max() <= 0:
        return 0, img.shape[0] - 1
    idx = np.where(perfil > frac * perfil.max())[0]
    return int(idx[0]), int(idx[-1])


def analizar_linea(img: np.ndarray, max_dn: int):
    """Para una línea monocromática: columna del pico, FWHM, inclinación, filas."""
    f = img.astype(np.float64)
    r0, r1 = filas_iluminadas(f)
    alto = r1 - r0
    c0, c1 = r0 + alto // 4, r1 - alto // 4
    perfil = f[c0:c1 + 1].sum(axis=0)
    col, fwhm = centro_gauss(perfil)
    n = max(3, alto // 10)
    col_arr, _ = centro_gauss(f[r0:r0 + n].sum(axis=0))
    col_aba, _ = centro_gauss(f[r1 - n:r1 + 1].sum(axis=0))
    return {
        "col": col, "fwhm": fwhm, "fila_ini": r0, "fila_fin": r1,
        "inclinacion_px": col_aba - col_arr,
        "pico": fraccion_pico(img, max_dn),
    }


def fraccion_pico(img: np.ndarray, max_dn: int) -> float:
    a = img.astype(np.float64)
    fondo = np.percentile(a, 1)
    alto = np.percentile(a, 99.95)
    return float((alto - fondo) / max(1.0, (max_dn - fondo)))


def saturado(img, max_dn):
    return float(np.mean(img >= max_dn - 1)) > 1e-4


# =============================================================================
# Cámara Daheng
# =============================================================================
class CamaraDaheng:
    def __init__(self, index):
        import gxipy as gx
        self.gx = gx
        self.index = index
        self.cam = None
        self.remote = None
        self.trigger_sw = False
        self.bits = 8
        self.max_dn = 255
        self.shift = 0
        self.exp_ms = None
        self.info = {}

    # ---- features con tolerancia (no todos los modelos tienen todo) ----
    def _try(self, fn, *a):
        try:
            return fn(*a)
        except Exception:
            return None

    def _impl(self, name):
        try:
            return self.remote.is_implemented(name) and self.remote.is_writable(name)
        except Exception:
            return False

    def _set_enum(self, name, value):
        if self._impl(name):
            if self._try(self.remote.get_enum_feature(name).set, value) is None:
                pass
            v = self._try(lambda: self.remote.get_enum_feature(name).get()[1])
            self.info[name] = v
            return v

    def _set_bool(self, name, value):
        if self._impl(name):
            self._try(self.remote.get_bool_feature(name).set, value)
            self.info[name] = self._try(self.remote.get_bool_feature(name).get)

    def _set_float(self, name, value):
        if self._impl(name):
            self._try(self.remote.get_float_feature(name).set, float(value))
            self.info[name] = self._try(self.remote.get_float_feature(name).get)

    def abrir(self):
        dm = self.gx.DeviceManager()
        num, _ = dm.update_all_device_list()
        if num == 0:
            raise RuntimeError("No se detectó la cámara Daheng (revisa cable, red y Galaxy Viewer cerrado).")
        self.cam = dm.open_device_by_index(self.index)
        self.remote = self.cam.get_remote_device_feature_control()
        self._try(lambda: self.remote.get_enum_feature("UserSetSelector").set("Default"))
        self._try(lambda: self.remote.get_command_feature("UserSetLoad").send_command())
        self.configurar()
        self.cam.stream_on()
        time.sleep(0.3)

    def configurar(self):
        r = self.remote
        # Máxima profundidad de bits
        if self._impl("PixelFormat"):
            disp = [d["symbolic"] for d in r.get_enum_feature("PixelFormat").get_range()]
            for fmt in ["Mono16", "Mono14", "Mono12", "Mono10", "Mono8"]:
                if fmt in disp:
                    self._set_enum("PixelFormat", fmt)
                    break
        fmt = self.info.get("PixelFormat") or "Mono8"
        self.bits = int("".join(c for c in fmt if c.isdigit()) or 8)
        self.max_dn = 2 ** self.bits - 1
        # ROI completo
        for n in ("OffsetX", "OffsetY"):
            if self._impl(n):
                self._try(r.get_int_feature(n).set, 0)
        for n, m in (("Width", "WidthMax"), ("Height", "HeightMax")):
            if self._impl(n):
                mx = self._try(lambda: r.get_int_feature(m).get())
                if mx is None:
                    mx = self._try(lambda: r.get_int_feature(n).get_range()["max"])
                if mx:
                    self._try(r.get_int_feature(n).set, int(mx))
        # Sin automáticos, ganancia 0 dB, sin gamma ni correcciones
        self._set_enum("ExposureAuto", "Off")
        self._set_enum("GainAuto", "Off")
        self._set_enum("BalanceWhiteAuto", "Off")
        self._set_enum("GainSelector", "AnalogAll")
        self._set_float("Gain", 0.0)
        for b in ("GammaEnable", "SharpnessEnable", "NoiseReductionEnable",
                  "LUTEnable", "DefectCorrection", "DefectPixelCorrection",
                  "FlatFieldCorrection", "ColorTransformationEnable"):
            self._set_bool(b, False)
        for e in ("GammaMode", "DefectCorrection", "DefectPixelCorrection",
                  "FlatFieldCorrection", "LUTEnable", "AutoDefectCorrection"):
            self._set_enum(e, "Off")
        self._set_enum("AcquisitionFrameRateMode", "Off")
        # Disparo por software: cada cuadro se toma después de cambiar algo
        self._set_enum("TriggerSelector", "FrameStart")
        ok = self._set_enum("TriggerMode", "On") == "On"
        ok = ok and self._set_enum("TriggerSource", "Software") == "Software"
        self.trigger_sw = bool(ok)
        if not self.trigger_sw:
            self._set_enum("TriggerMode", "Off")
        self.info["trigger_software"] = self.trigger_sw

    def cerrar(self):
        for fn in (lambda: self.cam.stream_off(), lambda: self.cam.close_device()):
            self._try(fn)

    def exposicion(self, ms: float):
        if self.exp_ms is not None and abs(self.exp_ms - ms) < 1e-9:
            return
        self._set_enum("ExposureAuto", "Off")
        self.remote.get_float_feature("ExposureTime").set(float(ms) * 1000.0)
        real = self.remote.get_float_feature("ExposureTime").get() / 1000.0
        self.exp_ms = ms
        if abs(real - ms) > 0.01 * ms + 0.002:
            print(f"   (aviso: la cámara ajustó la exposición a {real:.4f} ms)")

    def rango_exposicion_ms(self):
        rg = self.remote.get_float_feature("ExposureTime").get_range()
        return rg["min"] / 1000.0, rg["max"] / 1000.0

    def temperatura(self):
        for n in ("DeviceTemperature", "SensorTemperature"):
            try:
                if self.remote.is_implemented(n):
                    return float(self.remote.get_float_feature(n).get())
            except Exception:
                pass
        return None

    def _leer(self, timeout_ms):
        ds = self.cam.data_stream[0]
        if self.trigger_sw:
            self.remote.get_command_feature("TriggerSoftware").send_command()
        raw = ds.get_image(timeout=int(timeout_ms))
        if raw is None:
            raise RuntimeError("La cámara no entregó cuadro (timeout).")
        arr = raw.get_numpy_array()
        if arr is None:
            raise RuntimeError("Cuadro incompleto.")
        arr = arr.copy()
        if self.shift:
            arr >>= self.shift
        return arr

    def capturar(self, n: int):
        timeout = int(3 * (self.exp_ms or 100) + 2000)
        ds = self.cam.data_stream[0]
        ds.flush_queue()
        if not self.trigger_sw:  # modo continuo: descarta cuadros viejos
            for _ in range(2):
                self._leer(timeout)
        out = []
        for _ in range(n):
            for intento in range(3):
                try:
                    out.append(self._leer(timeout))
                    break
                except RuntimeError:
                    if intento == 2:
                        raise
        return out

    # ---- modo escaneo: libre a fps fijos ----
    def iniciar_escaneo(self, fps):
        self.cam.stream_off()
        self._set_enum("TriggerMode", "Off")
        self._set_enum("AcquisitionFrameRateMode", "On")
        self._set_float("AcquisitionFrameRate", fps)
        real = self.info.get("AcquisitionFrameRate")
        self.cam.stream_on()
        self.cam.data_stream[0].flush_queue()
        return real

    def cuadro_escaneo(self):
        return self._leer(int(3 * (self.exp_ms or 100) + 2000))

    def terminar_escaneo(self):
        self.cam.stream_off()
        self._set_enum("AcquisitionFrameRateMode", "Off")
        if self.trigger_sw:
            self._set_enum("TriggerMode", "On")
            self._set_enum("TriggerSource", "Software")
        self.cam.stream_on()

    def detectar_desplazamiento(self, img):
        """Mono12 debe quedar en 0–4095. Si viene corrido 4 bits, se divide."""
        if self.bits in (10, 12, 14) and self.shift == 0:
            extra = 16 - self.bits
            if img.max() > self.max_dn or np.all(img % (2 ** extra) == 0):
                self.shift = extra
                return True
        return False


# =============================================================================
# Monocromador (TLS-300XR por serie) con selección de bloque y obturador
# =============================================================================
class Mono:
    def __init__(self, puerto, cfg, sim=False):
        self.cfg = cfg
        self.sim = sim
        self.rejilla = None
        self.filtro = None
        self.lam = None
        self.obturador_ok = cfg["USAR_OBTURADOR"]
        if not sim:
            from monochromator import Monochromator
            self.m = Monochromator(port=puerto)

    def _send(self, s):
        if not self.sim:
            self.m.send_string(s)

    def bloque(self, lam):
        for (a, b, g, f) in self.cfg["BLOQUES_MONO"]:
            if a <= lam <= b:
                return a, b, g, f
        raise ValueError(f"λ={lam} fuera de los bloques del monocromador")

    def ir(self, lam):
        _, _, g, f = self.bloque(lam)
        espera = 0.0
        if g != self.rejilla:
            self._send(f"GRAT {g}\n")
            self.rejilla = g
            espera = max(espera, self.cfg["ESPERA_REJILLA_S"])
        if f != self.filtro:
            self._send(f"FILTER {f}\n")
            self.filtro = f
            espera = max(espera, self.cfg["ESPERA_FILTRO_S"])
        self._send(f"GOWAVE {int(round(lam))}\n")
        salto = abs(lam - self.lam) if self.lam is not None else 300
        self.lam = lam
        espera += self.cfg["ESPERA_LAMBDA_S"] + min(3.0, salto / 200.0)
        if not self.sim:
            time.sleep(espera)

    def obturador(self, abierto: bool):
        self._send("SHUTTER O\n" if abierto else "SHUTTER C\n")
        if not self.sim:
            time.sleep(1.0)

    def cerrar(self):
        if not self.sim:
            try:
                self.obturador(True)
            except Exception:
                pass
            self.m.close()


# =============================================================================
# Simulación (prueba en seco sin hardware)
# =============================================================================
class EscenaSim:
    modo = "tapa"          # tapa | mono | blanco | cuchilla | regla
    obturador = True


class CamaraSim:
    def __init__(self, mono):
        self.mono = mono
        self.bits, self.max_dn, self.shift = 12, 4095, 0
        self.exp_ms = 10
        self.trigger_sw = True
        self.info = {"PixelFormat": "Mono12", "sim": True}
        self.H, self.W = 256, 320
        self.rng = np.random.default_rng(0)

    def abrir(self): pass
    def cerrar(self): pass
    def exposicion(self, ms): self.exp_ms = ms
    def rango_exposicion_ms(self): return 0.02, 1000.0
    def temperatura(self): return 31.5
    def detectar_desplazamiento(self, img): return False

    def _cuadro(self):
        H, W = self.H, self.W
        img = np.full((H, W), 60.0) + 0.5 * self.exp_ms
        yy, xx = np.mgrid[0:H, 0:W]
        rend = (yy > 40) & (yy < 216)
        m = EscenaSim.modo
        if m in ("mono", "cuchilla") and EscenaSim.obturador and self.mono.lam:
            lam = self.mono.lam
            col = 20 + 270 * (1 - (400 / lam) ** 2) / (1 - (400 / 1700) ** 2)
            col += 0.004 * (yy - 128) ** 2 / 10
            amp = 40 * self.exp_ms * np.exp(-((lam - 1100) / 600) ** 2)
            img += rend * amp * np.exp(-0.5 * ((xx - col) / 1.3) ** 2)
            if m == "cuchilla":
                img[yy[:, 0] > 128] = img[yy[:, 0] > 128] * 0 + 60
        elif m in ("blanco", "regla"):
            espectro = 0.02 + np.clip((xx - 20) / 270, 0, 1) ** 2
            s = rend * 30 * self.exp_ms * espectro
            if m == "regla":
                s *= 1 - 0.6 * (np.abs(((yy - 40) % 33) - 16) < 2)
            img += s
        img = self.rng.poisson(np.clip(img, 0, None)).astype(np.float64)
        img += self.rng.normal(0, 3, img.shape)
        return np.clip(img, 0, self.max_dn).astype(np.uint16)

    def capturar(self, n):
        return [self._cuadro() for _ in range(n)]

    def iniciar_escaneo(self, fps): return fps
    def cuadro_escaneo(self):
        time.sleep(0.01)
        return self._cuadro()
    def terminar_escaneo(self): pass


# =============================================================================
# Sesión: carpeta, bitácora, estado y captura con nombres del protocolo
# =============================================================================
class Sesion:
    def __init__(self, cfg, cam, mono, sim=False, auto=False):
        self.cfg = cfg
        self.cam = cam
        self.mono = mono
        self.sim = sim
        self.auto = auto
        self.dir = Path(cfg["CARPETA"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bitacora = self.dir / "bitacora.csv"
        self.f_estado = self.dir / "estado.json"
        self.estado = json.loads(self.f_estado.read_text(encoding="utf-8")) if self.f_estado.exists() else {}
        if not self.bitacora.exists():
            with open(self.bitacora, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "hora", "etapa", "calib", "lambda_nm", "exp_ms", "n_capturas",
                    "primer_archivo", "pico_frac", "saturado", "temp_C",
                    "rejilla", "filtro", "nota"])

    # ---- interacción ----
    def pedir(self, texto, defecto=""):
        print()
        print(">>> " + texto)
        if self.auto:
            print(f"    [auto] {defecto}")
            return defecto
        r = input("    Enter para seguir" + (f" [{defecto}]" if defecto else "") + ": ").strip()
        return r or defecto

    def pedir_float(self, texto, defecto):
        while True:
            r = self.pedir(texto, f"{defecto:g}" if defecto is not None else "")
            try:
                return float(r)
            except ValueError:
                print("    Escribe un número.")

    def escena(self, modo):
        EscenaSim.modo = modo

    def guardar_estado(self, **kw):
        self.estado.update(kw)
        self.f_estado.write_text(json.dumps(self.estado, indent=2, ensure_ascii=False), encoding="utf-8")

    def nota(self, etapa, texto):
        self.log(etapa, "nota", 0, 0, 0, "", None, False, texto)

    def log(self, etapa, calib, lam, exp_ms, n, archivo, pico, sat, nota=""):
        with open(self.bitacora, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                datetime.now().isoformat(timespec="seconds"), etapa, calib, lam, exp_ms, n,
                archivo, "" if pico is None else f"{pico:.3f}", int(bool(sat)),
                self.cam.temperatura(), self.mono.rejilla, self.mono.filtro, nota])

    def pedir_nota(self, etapa, texto):
        r = self.pedir(texto + " (escribe la nota o deja vacío)", "")
        if r:
            self.nota(etapa, r)

    # ---- archivos ----
    def ruta(self, *a, **k):
        return self.dir / nombre(*a, **k)

    def existe_punto(self, etapa, calib, lam, exp_ms, n):
        return all(self.ruta(etapa, calib, lam, exp_ms, i).exists() for i in range(n))

    def siguiente_n(self, etapa, calib, lam, exp_ms):
        i = 0
        while self.ruta(etapa, calib, lam, exp_ms, i).exists():
            i += 1
        return i

    def capturar_punto(self, etapa, calib, lam, exp_ms, n, anexar=False, nota=""):
        """Toma n cuadros y los guarda. Devuelve la media (float32)."""
        if not anexar and self.existe_punto(etapa, calib, lam, exp_ms, n):
            print(f"   ya existe {nombre(etapa, calib, lam, exp_ms, 0)} … (se salta)")
            return None
        n0 = self.siguiente_n(etapa, calib, lam, exp_ms) if anexar else 0
        self.cam.exposicion(exp_ms)
        cuadros = self.cam.capturar(n)
        for i, c in enumerate(cuadros):
            guardar_tiff(self.ruta(etapa, calib, lam, exp_ms, n0 + i), c)
        media = np.mean(np.stack(cuadros).astype(np.float32), axis=0)
        pico = fraccion_pico(cuadros[0], self.cam.max_dn)
        sat = saturado(cuadros[0], self.cam.max_dn)
        self.log(etapa, calib, lam, exp_ms, n, nombre(etapa, calib, lam, exp_ms, n0), pico, sat, nota)
        aviso = "  ¡SATURA!" if (sat and calib not in ("lin", "white", "flat1", "flat2", "flat3", "flat4", "flat5", "snr", "regla1", "regla2")) else ""
        print(f"   {nombre(etapa, calib, lam, exp_ms, n0)}  ×{n}  pico {pico*100:4.0f} %{aviso}")
        return media

    # ---- elegir exposición ----
    def exposicion_lista(self, idx_inicio=None):
        """Elige de la lista la exposición que deja el pico entre 50 y 80 %."""
        lista = self.cfg["EXPOSICIONES_MS"]
        i = idx_inicio if idx_inicio is not None else len(lista) // 2
        vistos = {}
        for _ in range(len(lista) + 2):
            self.cam.exposicion(lista[i])
            img = self.cam.capturar(1)[0]
            p = 1.5 if saturado(img, self.cam.max_dn) else fraccion_pico(img, self.cam.max_dn)
            vistos[i] = p
            if self.cfg["PICO_MIN"] <= p <= self.cfg["PICO_MAX"]:
                return i, p
            if p > self.cfg["PICO_MAX"]:
                if i == 0 or (i - 1) in vistos and vistos[i - 1] < self.cfg["PICO_MIN"]:
                    break
                i -= 1
            else:
                if i == len(lista) - 1 or (i + 1) in vistos and vistos[i + 1] > self.cfg["PICO_MAX"]:
                    break
                # salta directo a la que se acerca más al objetivo
                obj = self.cfg["PICO_OBJETIVO"]
                pred = [(abs(p * lista[j] / lista[i] - obj), j) for j in range(i + 1, len(lista))]
                i = min(pred)[1] if p > 0.02 else i + 1
        # sin exposición ideal: la mayor que no satura
        ok = [j for j, v in vistos.items() if v <= self.cfg["PICO_MAX"]]
        i = max(ok) if ok else 0
        return i, vistos[i]

    def exposicion_libre(self, objetivo=None):
        """Exposición continua (ms) que deja el pico en el objetivo (para la luz blanca)."""
        obj = objetivo or self.cfg["PICO_OBJETIVO"]
        emin, emax = self.cam.rango_exposicion_ms()
        e = 10.0
        for _ in range(12):
            self.cam.exposicion(e)
            img = self.cam.capturar(1)[0]
            if saturado(img, self.cam.max_dn):
                e = max(emin, e / 4)
                continue
            p = fraccion_pico(img, self.cam.max_dn)
            if self.cfg["PICO_MIN"] <= p <= self.cfg["PICO_MAX"]:
                return round(e, 3), p
            e = float(np.clip(e * obj / max(p, 0.005), emin, emax))
        return round(e, 3), p

    def dark_bloque_e2(self, exp_ms, hechos: set, etapa=2):
        """Dark con obturador cerrado al empezar un bloque (una vez por exposición y bloque)."""
        if exp_ms in hechos:
            return
        if self.cfg["USAR_OBTURADOR"] and self.mono.obturador_ok:
            self.mono.obturador(False)
            EscenaSim.obturador = False
            img = self.cam.capturar(1)[0]
            if fraccion_pico(img, self.cam.max_dn) > 0.05:
                print("   El obturador no parece cerrar la luz; lo pido a mano desde ahora.")
                self.mono.obturador_ok = False
                self.mono.obturador(True)
                EscenaSim.obturador = True
        if not (self.cfg["USAR_OBTURADOR"] and self.mono.obturador_ok):
            self.pedir("Cierra el obturador del monocromador (o tapa la salida) para el dark del bloque")
            EscenaSim.obturador = False
        self.capturar_punto(etapa, "dark", 0, exp_ms, self.cfg["N_DARK_BLOQUE"], anexar=True)
        if self.cfg["USAR_OBTURADOR"] and self.mono.obturador_ok:
            self.mono.obturador(True)
        else:
            self.pedir("Abre otra vez el obturador del monocromador")
        EscenaSim.obturador = True
        hechos.add(exp_ms)


# =============================================================================
# PASOS DEL PROTOCOLO
# =============================================================================
def paso_comprobar(s: Sesion):
    """0. Revisa la cámara: formato, ganancia, gamma, temperatura, Mono12 sin correr."""
    s.escena("tapa")
    s.cam.exposicion(s.cfg["EXPOSICIONES_MS"][0])
    img = s.cam.capturar(1)[0]
    if s.cam.detectar_desplazamiento(img):
        print(f"   La cámara entrega los datos corridos {s.cam.shift} bits: se dividen para dejar 0–{s.cam.max_dn}.")
    print("   Configuración leída de la cámara:")
    for k, v in s.cam.info.items():
        print(f"     {k}: {v}")
    print(f"   Profundidad: {s.cam.bits} bits (máx {s.cam.max_dn} DN), tamaño {img.shape[1]}×{img.shape[0]}, "
          f"temperatura {s.cam.temperatura()} °C")
    if s.cam.bits < 12:
        print("   ¡OJO! No se pudo poner Mono12 o más; revisa en Galaxy Viewer.")
    s.guardar_estado(camara=s.cam.info, bits=s.cam.bits, max_dn=s.cam.max_dn, shift=s.cam.shift)
    s.nota(0, f"camara {json.dumps(s.cam.info, ensure_ascii=False)} shift={s.cam.shift}")
    libre = None
    try:
        import shutil
        libre = shutil.disk_usage(s.dir).free / 1e9
        print(f"   Espacio libre en el disco: {libre:.0f} GB (la campaña completa ocupa unos 15–25 GB).")
    except Exception:
        pass


def paso_e1_dark(s: Sesion):
    """1.1 Dark: tapa en el objetivo, 20 capturas por cada exposición de la lista."""
    s.pedir("ETAPA 1 (sin prisma). Pon la TAPA en el objetivo y apaga las luces del cuarto")
    s.escena("tapa")
    for e in s.cfg["EXPOSICIONES_MS"]:
        s.capturar_punto(1, "dark", 0, e, s.cfg["N_DARK"])


def paso_dark_fin_dia(s: Sesion):
    """Dark de fin de día: exposición más corta y más larga de la lista (se anexa)."""
    s.pedir("Dark de fin de día: TAPA en el objetivo, luces apagadas")
    s.escena("tapa")
    for e in (s.cfg["EXPOSICIONES_MS"][0], s.cfg["EXPOSICIONES_MS"][-1]):
        s.capturar_punto(1, "darkfin", 0, e, s.cfg["N_DARK"], anexar=True,
                         nota=datetime.now().strftime("%Y-%m-%d"))


def paso_e1_linealidad(s: Sesion):
    """1.2 Linealidad: halógena sobre Spectralon, ~15 exposiciones log hasta saturar."""
    s.pedir(f"Halógena 3900E iluminando el Spectralon en la banda (encendida hace {s.cfg['LAMPARA_MIN']} min). "
            "Quita la tapa del objetivo")
    s.escena("blanco")
    emin = s.cfg["EXPOSICIONES_MS"][0]
    _, emax_cam = s.cam.rango_exposicion_ms()
    # busca la exposición que satura la franja
    e = emin
    while e < emax_cam:
        s.cam.exposicion(e)
        img = s.cam.capturar(1)[0]
        if saturado(img, s.cam.max_dn) or fraccion_pico(img, s.cam.max_dn) > 0.98:
            break
        e *= 2
    esat = min(e * 1.3, emax_cam)
    print(f"   La franja satura cerca de {e:g} ms. Barrido de {emin:g} a {esat:g} ms.")
    if fraccion_pico(s.cam.capturar(1)[0], s.cam.max_dn) < 0.9 and e >= emax_cam:
        print("   No llega a saturar ni con la exposición máxima: sube la intensidad de la lámpara si puedes.")
    exps = [float(f"{x:.4g}") for x in np.geomspace(emin, esat, s.cfg["N_LINEALIDAD"])]
    s.guardar_estado(linealidad_ms=exps)

    def senal(m):
        if m is None:
            return None
        r0, r1 = filas_iluminadas(m)
        a = r0 + (r1 - r0) // 4
        b = r1 - (r1 - r0) // 4
        return float(np.mean(m[a:b + 1]) - np.percentile(m, 1))

    primero = None
    for e in exps:
        m = s.capturar_punto(1, "lin", 0, e, s.cfg["N_CAPTURAS"])
        if primero is None:
            primero = senal(m)
    # repetir la primera para ver deriva
    if primero is not None:
        rep = senal(s.capturar_punto(1, "linrep", 0, exps[0], s.cfg["N_CAPTURAS"], anexar=True))
        der = abs(rep - primero) / max(1e-9, abs(primero))
        print(f"   Deriva de la lámpara: {der*100:.2f} %")
        s.nota(1, f"deriva lampara linealidad {der*100:.2f} %")
        if der > s.cfg["DERIVA_MAX"]:
            print("   ¡La lámpara derivó más del 1 %! Repite este paso (borra los E1_lin_* primero).")
    # darks de las exposiciones que no están en la lista
    faltan = [e for e in exps if not s.existe_punto(1, "dark", 0, e, s.cfg["N_DARK"])]
    if faltan:
        s.pedir("Pon la TAPA en el objetivo para los darks de linealidad")
        s.escena("tapa")
        for e in faltan:
            s.capturar_punto(1, "dark", 0, e, s.cfg["N_DARK"])


def preparar_mono(s: Sesion, lam, texto=None):
    if texto:
        s.pedir(texto)
    s.escena("mono")
    EscenaSim.obturador = True
    if s.cfg["USAR_OBTURADOR"]:
        s.mono.obturador(True)
    s.mono.ir(lam)


def paso_prisma_inclinacion(s: Sesion):
    """Prisma: captura la inclinación de la rendija a 700 nm ANTES de girar la cámara."""
    preparar_mono(s, 700,
                  "PONER EL PRISMA: mide distancias, coloca el Amici y apunta el monocromador al "
                  "Spectralon en la banda. NO gires la cámara todavía")
    i, p = s.exposicion_lista()
    e = s.cfg["EXPOSICIONES_MS"][i]
    m = s.capturar_punto(2, "inclinacion", 700, e, s.cfg["N_CAPTURAS"])
    img = m if m is not None else s.cam.capturar(1)[0]
    a = analizar_linea(img, s.cam.max_dn)
    print(f"   Inclinación de la rendija: {a['inclinacion_px']:+.2f} px (columna abajo − arriba)")
    s.nota(2, f"inclinacion rendija {a['inclinacion_px']:+.2f} px a 700 nm")
    s.pedir_nota(2, "Anota distancias LB1471–prisma y prisma–LB1471")


def asistente_vivo(s: Sesion, lam, titulo, n_iter=None):
    """Imprime en vivo inclinación, FWHM y pico de la línea. Sal con Enter o q."""
    s.mono.ir(lam)
    i, _ = s.exposicion_lista()
    s.cam.exposicion(s.cfg["EXPOSICIONES_MS"][i])
    print(f"   {titulo}  (Enter o q para terminar)")
    mejor = 1e9
    k = 0
    while True:
        img = s.cam.capturar(1)[0]
        a = analizar_linea(img, s.cam.max_dn)
        mejor = min(mejor, a["fwhm"]) if not math.isnan(a["fwhm"]) else mejor
        sat = " SATURA" if saturado(img, s.cam.max_dn) else ""
        print(f"\r   col {a['col']:7.2f} | inclinación {a['inclinacion_px']:+6.2f} px | FWHM {a['fwhm']:5.2f} px "
              f"(mín {mejor:5.2f}) | filas {a['fila_ini']}–{a['fila_fin']} | pico {a['pico']*100:3.0f} %{sat}   ",
              end="", flush=True)
        k += 1
        t = tecla_pulsada()
        if t in ("\r", "\n", "q") or (s.auto and k >= (n_iter or 3)):
            print()
            return a


def paso_prisma_alinear(s: Sesion):
    """Prisma: girar la cámara, revisar la dispersión y enfocar a 700 nm, con lectura en vivo."""
    preparar_mono(s, 700)
    s.pedir("Gira la cámara hasta que la inclinación quede en menos de ±1 px")
    asistente_vivo(s, 700, "Girando la cámara a 700 nm")
    s.pedir("Revisión de la dispersión: voy a alternar 500 y 900 nm. Las filas deben coincidir")
    while True:
        a5 = analizar_linea(_una(s, 500), s.cam.max_dn)
        a9 = analizar_linea(_una(s, 900), s.cam.max_dn)
        print(f"   500 nm: filas {a5['fila_ini']}–{a5['fila_fin']} col {a5['col']:.1f} | "
              f"900 nm: filas {a9['fila_ini']}–{a9['fila_fin']} col {a9['col']:.1f} | "
              f"desfase vertical {(a9['fila_ini'] + a9['fila_fin'] - a5['fila_ini'] - a5['fila_fin']) / 2:+.1f} px")
        r = s.pedir("¿Repetir la revisión? (s para repetir tras girar el prisma)", "n")
        if r.lower() != "s":
            break
    s.mono.ir(700)
    s.pedir("Enfoca moviendo la cámara a lo largo del eje: busca el FWHM mínimo")
    a = asistente_vivo(s, 700, "Enfocando a 700 nm")
    s.nota(2, f"alineacion final: inclinacion {a['inclinacion_px']:+.2f} px, FWHM {a['fwhm']:.2f} px a 700 nm")
    s.pedir_nota(2, "Aprieta y marca todo. Anota distancias finales rendija–LB1471, LB1471–prisma, prisma–LB1471, LB1471–sensor")


def _una(s, lam):
    s.mono.ir(lam)
    i, _ = s.exposicion_lista()
    s.cam.exposicion(s.cfg["EXPOSICIONES_MS"][i])
    return s.cam.capturar(1)[0]


def lista_barrido(cfg):
    out = []
    for a, b, p in cfg["BARRIDO"]:
        out += list(range(a, b + 1, p))
    return sorted(set(out))


def recorrer_lambdas(s: Sesion, calib, lambdas, exp_fija=None, guardar_picos=None):
    """Recorre λ con el monocromador: dark por bloque, exposición automática, captura."""
    darks_bloque = set()
    bloque_actual = None
    idx = None
    picos = []
    t0 = time.time()
    for k, lam in enumerate(lambdas):
        b = s.mono.bloque(lam)
        if b != bloque_actual:
            bloque_actual = b
            darks_bloque = set()
            print(f"   — bloque {b[0]}–{b[1]} nm (rejilla {b[2]}, filtro {b[3]})")
        # ¿ya está hecho con alguna exposición?
        hecho = [e for e in s.cfg["EXPOSICIONES_MS"] + ([exp_fija] if exp_fija else [])
                 if s.existe_punto(2, calib, lam, e, s.cfg["N_CAPTURAS"])]
        if hecho:
            print(f"   {lam} nm ya capturado (se salta)")
            continue
        s.mono.ir(lam)
        if exp_fija is None:
            idx, p = s.exposicion_lista(idx)
            e = s.cfg["EXPOSICIONES_MS"][idx]
            if p < s.cfg["PICO_MIN"]:
                print(f"   (λ={lam}: señal débil, pico {p*100:.0f} % con la exposición máxima)")
        else:
            e = exp_fija
        s.dark_bloque_e2(e, darks_bloque)
        m = s.capturar_punto(2, calib, lam, e, s.cfg["N_CAPTURAS"])
        if guardar_picos is not None and m is not None:
            a = analizar_linea(m, s.cam.max_dn)
            picos.append((lam, e, a["col"], a["fwhm"], a["pico"]))
        resto = (time.time() - t0) / (k + 1) * (len(lambdas) - k - 1)
        print(f"   [{k + 1}/{len(lambdas)}] faltan ~{resto / 60:.0f} min")
    if guardar_picos is not None and picos:
        nuevo = not guardar_picos.exists()
        with open(guardar_picos, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(["lambda_nm", "exp_ms", "col_px", "fwhm_px", "pico_frac"])
            for r in picos:
                w.writerow([r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[4]:.3f}"])


def paso_e2_barrido(s: Sesion):
    """2.1 Barrido espectral 400–1700 nm (curva px/λ, FWHM y smile salen de aquí)."""
    preparar_mono(s, 400, "ETAPA 2: monocromador sobre el Spectralon en la banda, rendija del monocromador "
                          "≤ 2 nm, luces apagadas. Anota el ancho de banda")
    s.pedir_nota(2, "Ancho de banda / rendija del monocromador")
    recorrer_lambdas(s, "barrido", lista_barrido(s.cfg), guardar_picos=s.dir / "E2_barrido_picos.csv")


def paso_e2_fino(s: Sesion):
    """2.2 Barrido fino ±15 nm cada 1 nm en 450, 550, 700, 900 y 1100 nm (exposición fija por ventana)."""
    preparar_mono(s, s.cfg["FINO_CENTROS"][0])
    for c in s.cfg["FINO_CENTROS"]:
        s.mono.ir(c)
        i, _ = s.exposicion_lista()
        e = s.cfg["EXPOSICIONES_MS"][i]
        print(f"   Ventana {c} nm con exposición fija {e:g} ms")
        lams = list(range(c - s.cfg["FINO_SEMIANCHO"], c + s.cfg["FINO_SEMIANCHO"] + 1, s.cfg["FINO_PASO"]))
        recorrer_lambdas(s, "fino", lams, exp_fija=e)


def paso_e2_cuchilla(s: Sesion):
    """2.4 PSF con cuchilla sobre el Spectralon, 400–1700 cada 50 nm."""
    s.pedir("Pon la CUCHILLA sobre el Spectralon tapando la mitad del campo, filo perpendicular a la "
            "rendija (inclinada ~5°)")
    preparar_mono(s, s.cfg["CUCHILLA"][0])
    s.escena("cuchilla")
    a, b, p = s.cfg["CUCHILLA"]
    recorrer_lambdas(s, "cuchilla", list(range(a, b + 1, p)))
    s.pedir("Quita la cuchilla con cuidado")


# ---------------- Etapa 3 ----------------
def exps_e3(s: Sesion):
    if "e3_corta_ms" not in s.estado:
        raise RuntimeError("Primero corre el paso de exposiciones y dark de la etapa 3.")
    return [s.estado["e3_corta_ms"], s.estado["e3_larga_ms"]]


def paso_e3_dark(s: Sesion):
    """3.1a Fija las dos exposiciones de trabajo (corta y ×40) y toma su dark."""
    s.pedir(f"ETAPA 3: halógena a ~45° sobre la línea que ve la rendija (encendida hace "
            f"{s.cfg['LAMPARA_MIN']} min). Spectralon en la banda detenida. Luces apagadas")
    s.escena("blanco")
    if "e3_corta_ms" in s.estado:
        corta = s.estado["e3_corta_ms"]
        print(f"   Exposición corta ya fijada: {corta} ms")
    else:
        corta, p = s.exposicion_libre()
        corta = float(f"{corta:.3g}")
        print(f"   Corta automática: {corta} ms (pico {p*100:.0f} %)")
        corta = s.pedir_float("Exposición corta en ms (Enter acepta)", corta)
    larga = s.pedir_float(f"Exposición larga en ms (×{s.cfg['FACTOR_LARGA']})",
                          s.estado.get("e3_larga_ms", round(corta * s.cfg["FACTOR_LARGA"], 3)))
    _, emax = s.cam.rango_exposicion_ms()
    if larga > emax:
        print(f"   La cámara no pasa de {emax:g} ms: la larga queda en {emax:g} ms.")
        larga = float(f"{emax:.4g}")
    s.guardar_estado(e3_corta_ms=corta, e3_larga_ms=larga)
    s.nota(3, f"exposiciones de trabajo corta={corta} ms larga={larga} ms")
    s.pedir_nota(3, "Distancia y ángulo de la lámpara")
    s.pedir("Pon la TAPA en el objetivo (dark de la etapa 3)")
    s.escena("tapa")
    for e in (corta, larga):
        s.capturar_punto(3, "dark", 0, e, s.cfg["N_DARK"])
    s.pedir("Quita la tapa")
    s.escena("blanco")


def paso_e3_white(s: Sesion):
    """3.1b White: 20 capturas del Spectralon con cada exposición."""
    s.pedir("Spectralon cubriendo toda la línea que ve la rendija, banda detenida")
    s.escena("blanco")
    for e in exps_e3(s):
        s.capturar_punto(3, "white", 0, e, s.cfg["N_DARK"])


def paso_e3_flat(s: Sesion):
    """3.2 Flat: Spectralon en 5 posiciones, 10 capturas por posición y exposición."""
    s.escena("blanco")
    for k in range(1, 6):
        if all(s.existe_punto(3, f"flat{k}", 0, e, s.cfg["N_CAPTURAS"]) for e in exps_e3(s)):
            continue
        s.pedir(f"Flat posición {k}/5: mueve el Spectralon unos milímetros sobre la banda")
        for e in exps_e3(s):
            s.capturar_punto(3, f"flat{k}", 0, e, s.cfg["N_CAPTURAS"])


def paso_e3_snr(s: Sesion):
    """3.3 SNR: 100 capturas seguidas con cada exposición, sin mover nada."""
    s.pedir("SNR: Spectralon quieto, no toques nada durante la captura")
    s.escena("blanco")
    for e in exps_e3(s):
        s.capturar_punto(3, "snr", 0, e, s.cfg["N_SNR"])


def estimar_escala(s: Sesion):
    """µm/px aproximado con la regla (marcas de 1 mm) en la columna de 700 nm."""
    e = exps_e3(s)[0]
    f = [s.ruta(3, "regla1", 0, e, i) for i in range(s.cfg["N_CAPTURAS"])]
    if not all(p.exists() for p in f):
        return None
    if tifffile is not None:
        m = np.mean([tifffile.imread(str(p)) for p in f], axis=0)
    else:
        from PIL import Image
        m = np.mean([np.array(Image.open(p)) for p in f], axis=0)
    col = None
    picos = s.dir / "E2_barrido_picos.csv"
    if picos.exists():
        with open(picos, encoding="utf-8") as fh:
            filas = list(csv.DictReader(fh))
        mejor = min(filas, key=lambda r: abs(float(r["lambda_nm"]) - 700))
        col = int(round(float(mejor["col_px"])))
    if col is None:
        col = int(np.argmax(m.mean(axis=0)))
    perfil = m[:, max(0, col - 2):col + 3].mean(axis=1)
    r0, r1 = filas_iluminadas(m)
    p = perfil[r0:r1 + 1]
    if len(p) < 20:
        return None
    k = np.ones(3) / 3
    p = np.convolve(p, k, mode="same")
    base = np.convolve(p, np.ones(15) / 15, mode="same")
    minimos = [i for i in range(2, len(p) - 2)
               if p[i] == p[i - 2:i + 3].min() and p[i] < 0.85 * base[i]]
    if len(minimos) < 3:
        return None
    sep = float(np.median(np.diff(minimos)))
    return 1000.0 / sep if sep > 0 else None


def paso_e3_regla(s: Sesion):
    """3.4 Regla: 10 capturas, correr 0.5 mm, otras 10 (con cada exposición)."""
    s.pedir("Pon la REGLA metálica (marcas de 1 mm) sobre la banda detenida, a lo largo de la rendija")
    s.escena("regla")
    for e in exps_e3(s):
        s.capturar_punto(3, "regla1", 0, e, s.cfg["N_CAPTURAS"])
    s.pedir("Corre la regla 0.5 mm")
    for e in exps_e3(s):
        s.capturar_punto(3, "regla2", 0, e, s.cfg["N_CAPTURAS"])
    esc = estimar_escala(s)
    if esc:
        print(f"   Escala estimada a 700 nm: {esc:.1f} µm/px (estimación rápida; el valor final sale del análisis)")
        s.guardar_estado(escala_um_px_estimada=round(esc, 2))


def escanear(s: Sesion, calib, exp_ms, paso_um, texto):
    """Escaneo con la banda: fija fps a partir de la velocidad, graba hasta Enter/q."""
    base = s.ruta(3, calib, 0, exp_ms, 0)
    if base.exists() or base.with_suffix(".npy").exists():
        print(f"   ya existe {base.name} (se salta)")
        return
    fps_max = min(1000.0 / exp_ms * 0.95, 1000.0)
    v_def = s.estado.get(f"vel_{calib}_{fmt_exp(exp_ms)}") or round(paso_um / 1000.0 * fps_max * 0.8, 3)
    v = s.pedir_float(f"{texto}\n    Exposición {exp_ms:g} ms → fps máx {fps_max:.1f}. "
                      f"Paso por cuadro {paso_um:.1f} µm. Velocidad de la banda en mm/s "
                      f"(máx {paso_um / 1000 * fps_max:.3f})", v_def)
    fps = v * 1000.0 / paso_um
    if fps > fps_max:
        print(f"   ¡Con {v} mm/s harían falta {fps:.1f} fps y el máximo es {fps_max:.1f}! "
              f"Baja la banda a {paso_um / 1000 * fps_max:.3f} mm/s o menos.")
        fps = fps_max
        v = paso_um / 1000 * fps
    s.cam.exposicion(exp_ms)
    real = s.cam.iniciar_escaneo(fps) or fps
    print(f"   Cámara a {real:.2f} fps. Pon la banda a {v:.3f} mm/s.")
    s.pedir("Arranca la banda con la muestra antes de la rendija. Enter empieza a grabar; "
            "Enter o q termina cuando la muestra haya pasado")
    cuadros_mem = []
    tiempos = []
    writer = tifffile.TiffWriter(str(base), bigtiff=True) if tifffile is not None else None
    t0 = time.time()
    try:
        while True:
            c = s.cam.cuadro_escaneo()
            tiempos.append(time.time() - t0)
            if writer is not None:
                writer.write(c, contiguous=True)
            else:
                cuadros_mem.append(c)
            if len(tiempos) % 50 == 0:
                print(f"\r   {len(tiempos)} cuadros, {len(tiempos) / tiempos[-1]:.1f} fps   ", end="", flush=True)
            t = tecla_pulsada()
            if t in ("\r", "\n", "q") or (s.auto and len(tiempos) >= 60):
                break
    finally:
        if writer is not None:
            writer.close()
        s.cam.terminar_escaneo()
    print()
    if writer is None:
        np.save(base.with_suffix(".npy"), np.stack(cuadros_mem))  # sin tifffile: cubo (Z, Y, X)
    fps_real = (len(tiempos) - 1) / (tiempos[-1] - tiempos[0]) if len(tiempos) > 1 else fps
    meta = {"fps": round(fps_real, 4), "fps_pedido": round(fps, 4), "velocidad_mm_s": v,
            "paso_um": paso_um, "exp_ms": exp_ms, "n_cuadros": len(tiempos),
            "orden": "paginas = cuadros en orden de captura (Z), cada pagina Y x X",
            "inicio": datetime.now().isoformat(timespec="seconds")}
    base.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    s.guardar_estado(**{f"vel_{calib}_{fmt_exp(exp_ms)}": v})
    s.log(3, calib, 0, exp_ms, len(tiempos), base.name, None, False, f"fps={fps_real:.2f} v={v} mm/s")
    print(f"   {base.name}: {len(tiempos)} cuadros a {fps_real:.2f} fps")


def paso_escala(s: Sesion):
    esc = s.estado.get("escala_um_px")
    if esc:
        return esc
    esc = s.pedir_float("Paso por cuadro = escala a 700 nm de la regla, en µm/px",
                        s.estado.get("escala_um_px_estimada", 30.0))
    s.guardar_estado(escala_um_px=esc)
    return esc


def paso_e3_cuadrado(s: Sesion):
    """3.5 Sincronización: escaneo del cuadrado negro de 3 × 3 mm."""
    paso = paso_escala(s)
    s.escena("regla")
    for e in exps_e3(s):
        escanear(s, "cuadrado", e, paso, "Cuadrado negro de 3 × 3 mm sobre fondo blanco en la banda")


def paso_e3_usaf(s: Sesion):
    """3.6 USAF: un escaneo con cada exposición (con la larga, la banda más lenta)."""
    paso = paso_escala(s)
    s.escena("regla")
    for e in exps_e3(s):
        escanear(s, "usaf", e, paso, "Carta USAF-1951 en la banda, barras alineadas a la rendija y al barrido")


def paso_e3_borde(s: Sesion):
    """3.7 Borde inclinado ~5°, unos 50 mm de borde."""
    paso = paso_escala(s)
    s.escena("regla")
    for e in exps_e3(s):
        escanear(s, "borde", e, paso, "Borde blanco/negro girado ~5° respecto al barrido (unos 50 mm)")


# ---------------- Etapa 4 ----------------
def paso_e4_dark(s: Sesion):
    """4.1 Dark de cierre: más corta, más larga y las de trabajo."""
    s.pedir("ETAPA 4 (cierre): TAPA en el objetivo, luces apagadas")
    s.escena("tapa")
    exps = [s.cfg["EXPOSICIONES_MS"][0], s.cfg["EXPOSICIONES_MS"][-1]]
    for k in ("e3_corta_ms", "e3_larga_ms"):
        if k in s.estado:
            exps.append(s.estado[k])
    for e in sorted(set(exps)):
        s.capturar_punto(4, "dark", 0, e, s.cfg["N_DARK"])


def paso_e4_control(s: Sesion):
    """4.2 Barrido de control en 5 λ y corrimiento contra el barrido 2.1."""
    preparar_mono(s, s.cfg["CONTROL_LAMBDAS"][0], "Monocromador sobre el Spectralon en la banda, como en la etapa 2")
    ref = {}
    f = s.dir / "E2_barrido_picos.csv"
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                ref[int(float(r["lambda_nm"]))] = float(r["col_px"])
    darks = set()
    idx = None
    print("   λ (nm) | columna ahora | columna 2.1 | corrimiento (px)")
    for lam in s.cfg["CONTROL_LAMBDAS"]:
        s.mono.ir(lam)
        idx, _ = s.exposicion_lista(idx)
        e = s.cfg["EXPOSICIONES_MS"][idx]
        s.dark_bloque_e2(e, darks, etapa=4)  # obturador cerrado, se anexa a E4_dark
        m = s.capturar_punto(4, "control", lam, e, s.cfg["N_CAPTURAS"])
        if m is None:
            continue
        col = analizar_linea(m, s.cam.max_dn)["col"]
        if lam in ref:
            d = col - ref[lam]
            alerta = "  ¡SE MOVIÓ ALGO!" if abs(d) > 0.5 else ""
            print(f"   {lam:6d} | {col:13.2f} | {ref[lam]:11.2f} | {d:+.2f}{alerta}")
            s.nota(4, f"corrimiento {lam} nm {d:+.3f} px")
        else:
            print(f"   {lam:6d} | {col:13.2f} | (sin referencia)")
    s.pedir_nota(4, "Fotos y distancias finales del montaje. Después ya puedes sacar y medir el Amici")


PASOS = [
    ("Comprobar cámara (formato, ganancia, gamma, temperatura)", paso_comprobar),
    ("E1 · 1.1 Dark por exposición (tapa)", paso_e1_dark),
    ("E1 · 1.2 Linealidad (halógena, barrido de exposición)", paso_e1_linealidad),
    ("Prisma · inclinación de la rendija (antes de girar)", paso_prisma_inclinacion),
    ("Prisma · asistente en vivo: girar, dispersión y enfoque", paso_prisma_alinear),
    ("E2 · 2.1 Barrido 400–1700 nm (curva, FWHM, smile)", paso_e2_barrido),
    ("E2 · 2.2 Barrido fino ±15 nm cada 1 nm", paso_e2_fino),
    ("E2 · 2.4 Cuchilla (PSF por λ)", paso_e2_cuchilla),
    ("E3 · exposiciones corta/larga + dark", paso_e3_dark),
    ("E3 · 3.1 White", paso_e3_white),
    ("E3 · 3.2 Flat (5 posiciones)", paso_e3_flat),
    ("E3 · 3.3 SNR (100 capturas)", paso_e3_snr),
    ("E3 · 3.4 Regla (mm/px y keystone)", paso_e3_regla),
    ("E3 · 3.5 Cuadrado (sincronización, escaneo)", paso_e3_cuadrado),
    ("E3 · 3.6 USAF (escaneo)", paso_e3_usaf),
    ("E3 · 3.7 Borde inclinado (escaneo)", paso_e3_borde),
    ("E4 · Dark de cierre", paso_e4_dark),
    ("E4 · Barrido de control y corrimiento", paso_e4_control),
]
EXTRA = {"d": ("Dark de fin de día (corta y larga de la lista)", paso_dark_fin_dia)}


def correr(s: Sesion, i):
    titulo, fn = PASOS[i]
    print("\n" + "=" * 78 + f"\n[{i}] {titulo}\n" + "=" * 78)
    s.nota("", f"inicio paso {i}: {titulo}")
    fn(s)
    hechos = set(s.estado.get("pasos_hechos", []))
    hechos.add(i)
    s.guardar_estado(pasos_hechos=sorted(hechos))
    print(f"   ✓ paso {i} terminado")


def menu(s: Sesion):
    while True:
        hechos = set(s.estado.get("pasos_hechos", []))
        print("\n" + "-" * 78)
        print(f"Carpeta: {s.dir}")
        for i, (t, _) in enumerate(PASOS):
            print(f"  {'✓' if i in hechos else ' '} {i:2d}. {t}")
        print("   t. Todo seguido desde el primer paso pendiente")
        print("   d. Dark de fin de día")
        print("   q. Salir")
        r = input("Elige: ").strip().lower()
        if r == "q":
            return
        if r == "d":
            EXTRA["d"][1](s)
        elif r == "t":
            for i in range(len(PASOS)):
                if i not in set(s.estado.get("pasos_hechos", [])) or i == 0:
                    correr(s, i)
        elif r.isdigit() and int(r) < len(PASOS):
            correr(s, int(r))


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paso", type=str, help="número de paso (o 't' para todo, 'd' dark fin de día)")
    ap.add_argument("--sim", action="store_true", help="sin hardware: cámara y monocromador simulados")
    ap.add_argument("--auto", action="store_true", help="responde solo a las preguntas (para pruebas)")
    ap.add_argument("--carpeta", type=str, help="carpeta de salida (sobrescribe CONFIG)")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    if args.carpeta:
        cfg["CARPETA"] = args.carpeta
    if tifffile is None:
        print("Aviso: no está tifffile (pip install tifffile). Los cuadros se guardan con PIL y los escaneos como .npy.")

    mono = Mono(cfg["PUERTO_MONO"], cfg, sim=args.sim)
    cam = CamaraSim(mono) if args.sim else CamaraDaheng(cfg["CAM_INDEX"])
    try:
        cam.abrir()
        s = Sesion(cfg, cam, mono, sim=args.sim, auto=args.auto)
        if "shift" in s.estado:
            cam.shift = s.estado["shift"]
        if args.paso is None:
            correr(s, 0)
            menu(s)
        elif args.paso == "t":
            for i in range(len(PASOS)):
                correr(s, i)
        elif args.paso == "d":
            EXTRA["d"][1](s)
        else:
            correr(s, int(args.paso))
    except KeyboardInterrupt:
        print("\nInterrumpido. Lo capturado quedó guardado; vuelve a correr el paso para seguir.")
    finally:
        cam.cerrar()
        mono.cerrar()


if __name__ == "__main__":
    main()
