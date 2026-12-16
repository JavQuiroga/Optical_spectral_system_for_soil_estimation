# -*- coding: utf-8 -*-
"""
1.2 Linealidad del sensor (Daheng), solo este paso.

Tú le das t_SAT (la exposición en ms con la que la franja ya satura). El script:
  1. Arma N exposiciones espaciadas en escala log desde t_min hasta t_SAT,
     más 2 por encima de t_SAT (1.25× y 1.5×) para ver dónde se aplana (pozo lleno).
  2. Toma 10 capturas con cada exposición (halógena sobre el Spectralon).
  3. Repite la exposición más cercana a t_SAT/2 y revisa la deriva de la lámpara (< 1 %).
  4. Te pide tapar el objetivo y toma 20 darks con cada exposición.
  5. Imprime la señal, la recta (10–80 %) y la desviación máxima en %.

Uso (venv mono312, carpeta Adqusicion):
    python linealidad_daheng.py --tsat 120
    python linealidad_daheng.py --tsat 120 --tmin 0.5 --puntos 15
    python linealidad_daheng.py --tsat 120 --sim --auto      # prueba sin cámara

Archivos (misma convención que el resto de la calibración):
    E1_lin_0000nm_{exp}ms_{n:03d}.tiff    capturas de linealidad
    E1_linrep_0000nm_{exp}ms_{n:03d}.tiff repetición (≈ t_SAT/2) para la deriva
    E1_dark_0000nm_{exp}ms_{n:03d}.tiff   darks (si ya existen se reutilizan)
    linealidad_resumen.csv                señal por exposición
"""

import argparse
import csv
import sys

import numpy as np

from calibracion_pushbroom import (
    CONFIG, CamaraDaheng, CamaraSim, EscenaSim, Mono, Sesion,
    filas_iluminadas, saturado,
)


def leer(ruta):
    try:
        import tifffile
        return tifffile.imread(str(ruta))
    except ImportError:
        from PIL import Image
        return np.array(Image.open(ruta))


def media_punto(s, calib, e, n):
    return np.mean([leer(s.ruta(1, calib, 0, e, i)).astype(np.float64) for i in range(n)], axis=0)


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsat", type=float, help="exposición de saturación en ms (si no, la pregunta)")
    ap.add_argument("--tmin", type=float, default=None, help="exposición mínima en ms (0.1 = 100 µs por defecto)")
    ap.add_argument("--puntos", type=int, default=CONFIG["N_LINEALIDAD"], help="exposiciones entre t_min y t_SAT (15)")
    ap.add_argument("--extra", type=str, default="1.25,1.5", help="factores por encima de t_SAT ('' para ninguno)")
    ap.add_argument("--n", type=int, default=CONFIG["N_CAPTURAS"], help="capturas por exposición (10)")
    ap.add_argument("--ndark", type=int, default=CONFIG["N_DARK"], help="darks por exposición (20)")
    ap.add_argument("--carpeta", type=str, default=CONFIG["CARPETA"])
    ap.add_argument("--sim", action="store_true", help="sin cámara (prueba)")
    ap.add_argument("--auto", action="store_true", help="responde solo a las preguntas (prueba)")
    a = ap.parse_args()

    cfg = dict(CONFIG, CARPETA=a.carpeta)
    mono = Mono(cfg["PUERTO_MONO"], cfg, sim=True)  # aquí no se usa el monocromador
    cam = CamaraSim(mono) if a.sim else CamaraDaheng(cfg["CAM_INDEX"])
    try:
        cam.abrir()
        s = Sesion(cfg, cam, mono, sim=a.sim, auto=a.auto)
        if "shift" in s.estado:
            cam.shift = s.estado["shift"]
        else:  # Mono12 debe quedar 0–4095
            cam.exposicion(cfg["EXPOSICIONES_MS"][0])
            if cam.detectar_desplazamiento(cam.capturar(1)[0]):
                print(f"Datos corridos {cam.shift} bits: se dividen para dejar 0–{cam.max_dn}.")
            s.guardar_estado(shift=cam.shift, bits=cam.bits, max_dn=cam.max_dn)

        emin_cam, emax_cam = cam.rango_exposicion_ms()
        tsat = a.tsat if a.tsat else s.pedir_float("t_SAT en ms (la franja ya satura)", 100.0)
        tmin = a.tmin if a.tmin else 0.1
        tmin = max(tmin, emin_cam)
        extra = [float(x) for x in a.extra.split(",") if x.strip()]
        exps = [float(f"{x:.4g}") for x in np.geomspace(tmin, tsat, a.puntos)]
        exps += [float(f"{tsat * f:.4g}") for f in extra if tsat * f <= emax_cam]
        print(f"\nCámara: {cam.bits} bits (máx {cam.max_dn} DN). Carpeta: {s.dir}")
        print("Exposiciones (ms): " + ", ".join(f"{e:g}" for e in exps))
        s.guardar_estado(linealidad_ms=exps, linealidad_tsat_ms=tsat)
        s.nota(1, f"linealidad t_SAT={tsat} ms, exposiciones {exps}")

        # ---- capturas con luz ----
        s.pedir(f"Halógena 3900E sobre el Spectralon en la banda (encendida hace {cfg['LAMPARA_MIN']} min), "
                "tapa del objetivo QUITADA, luces del cuarto apagadas")
        EscenaSim.modo = "blanco"
        for k, e in enumerate(exps):
            print(f"[{k + 1}/{len(exps)}]", end="")
            s.capturar_punto(1, "lin", 0, e, a.n)
        # deriva: se repite la exposición más cercana a t_SAT/2 (la primera casi no tiene señal)
        e_rep = min(exps, key=lambda e: abs(e - tsat / 2))
        if not s.existe_punto(1, "linrep", 0, e_rep, a.n):
            print(f"[repetición de {e_rep:g} ms]", end="")
            s.capturar_punto(1, "linrep", 0, e_rep, a.n)

        # ---- darks ----
        faltan = [e for e in exps if not s.existe_punto(1, "dark", 0, e, a.ndark)]
        if faltan:
            s.pedir("Pon la TAPA en el objetivo para los darks")
            EscenaSim.modo = "tapa"
            for e in faltan:
                s.capturar_punto(1, "dark", 0, e, a.ndark)

        # ---- resumen rápido ----
        darks = {e: media_punto(s, "dark", e, a.ndark) for e in exps}
        imgs = {e: media_punto(s, "lin", e, a.n) - darks[e] for e in exps}
        ref = imgs[exps[len(exps) // 2]]
        r0, r1 = filas_iluminadas(ref)
        f0, f1 = r0 + (r1 - r0) // 4, r1 - (r1 - r0) // 4
        perfil = ref[f0:f1 + 1].mean(axis=0)
        cols = np.where(perfil > 0.5 * perfil.max())[0]  # ancho de la franja (FWHM)
        region = (slice(f0, f1 + 1), slice(int(cols[0]), int(cols[-1]) + 1))
        sen = np.array([imgs[e][region].mean() for e in exps])
        i_rep = exps.index(e_rep)
        rep = (media_punto(s, "linrep", e_rep, a.n) - darks[e_rep])[region].mean()
        deriva = abs(rep - sen[i_rep]) / max(abs(sen[i_rep]), 1e-9)

        tope = cam.max_dn - np.mean([darks[e][region].mean() for e in exps])
        x = np.array(exps)
        usar = (sen >= 0.10 * tope) & (sen <= 0.80 * tope)
        print(f"\nRegión: filas {f0}–{f1}, columnas {cols[0]}–{cols[-1]}")
        print(" exp (ms) | señal (DN) | % del máx | desviación de la recta")
        if usar.sum() >= 2:
            m, b = np.polyfit(x[usar], sen[usar], 1)
            dev = (sen - (m * x + b)) / (m * x + b) * 100
        else:
            dev = np.full_like(sen, np.nan)
        with open(s.dir / "linealidad_resumen.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["exp_ms", "senal_DN", "frac_max", "en_ajuste", "desviacion_pct"])
            for e, v, u, d in zip(exps, sen, usar, dev):
                sat = " SATURA" if saturado(leer(s.ruta(1, "lin", 0, e, 0)), cam.max_dn) else ""
                print(f" {e:8g} | {v:10.1f} | {v / tope * 100:8.1f} | {d:+7.2f} %{' (ajuste)' if u else ''}{sat}")
                w.writerow([e, f"{v:.3f}", f"{v / tope:.4f}", int(u), f"{d:.3f}"])
        if usar.sum() >= 2:
            dmax = np.nanmax(np.abs(dev[usar]))
            print(f"\nPendiente {m:.3f} DN/ms, desviación máxima (10–80 %): {dmax:.2f} %")
            s.nota(1, f"linealidad pendiente {m:.4f} DN/ms, desviacion max {dmax:.3f} %")
        else:
            print("\nPocos puntos entre el 10 y el 80 %: revisa t_SAT o la intensidad de la lámpara.")
        print(f"Deriva de la lámpara: {deriva * 100:.2f} %")
        s.nota(1, f"deriva lampara linealidad {deriva * 100:.2f} %")
        if deriva > cfg["DERIVA_MAX"]:
            print("¡Derivó más del 1 %! Repite: borra los E1_lin_* y E1_linrep_* y vuelve a correr.")
        print("(Ganancia y pozo lleno salen del script de análisis con los mismos archivos.)")
    except KeyboardInterrupt:
        print("\nInterrumpido. Lo capturado quedó guardado; al volver a correr se salta lo que ya está.")
    finally:
        cam.cerrar()


if __name__ == "__main__":
    main()
