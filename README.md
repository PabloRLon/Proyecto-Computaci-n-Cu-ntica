# Proyecto de computación cuántica: replicación de Baity et al. (arXiv:2602.06202)

**Contenido de esta carpeta (todo lo que se entrega):**

| Qué | Dónde |
|---|---|
| Código (simulador, pruebas, experimentos) | `radqec/`, `tests/`, `scripts/` |
| Notebook que corre de principio a fin (semilla fija 2026) | `notebooks/replicacion.ipynb` |
| Resultados y figuras | `results/`, `figures/` |
| Versión Stim/PyMatching (ejecutada y comparada con NumPy) | `stim_version/` |
| Informe final (PDF) y presentación | `entregables/` |

**Cómo correrlo desde cero:**
```bash
pip install -r requirements.txt jupyter
PYTHONPATH=. pytest -q tests          # 11 pruebas (en Windows: $env:PYTHONPATH='.' y luego pytest -q tests)
jupyter notebook notebooks/replicacion.ipynb      # versión reducida, pocos minutos
PYTHONPATH=. python scripts/run_experiments.py E1  # experimentos completos: E1, E2, E3, E4
PYTHONPATH=. python scripts/make_figures.py
```

---
# Replicación: errores inducidos por radiación en un surface code [[9,1,3]]

Replicación (simplificada) de **Baity et al., arXiv:2602.06202** (*Characterizing Quantum Error
Correction Performance of Radiation-induced Errors*). Proyecto 6 de la lista de replicación.

## Qué contiene
| Ruta | Contenido |
|---|---|
| `radqec/physics.py` | EDP de cuasipartículas (Ec. A1), `T1(x_qp)` (Ec. 1), `Γφ(x_qp)` (Ec. 2), canal PTGAD (Ecs. 3–5) |
| `radqec/code.py` | Layout de 17 qubits, circuito de estabilizadores y simulador de *Pauli frame* en NumPy |
| `radqec/decoder.py` | Decodificador de mínimo peso (pesos unitarios) exacto, por programación dinámica |
| `radqec/strike.py` | **Modelo fenomenológico** del impacto del muón (sustituye a Geant4/G4CMP) |
| `tests/` | Validación: statevector exacto de 17 qubits, fuerza bruta del decodificador, fórmulas del paper |
| `notebooks/replicacion.ipynb` | Versión reducida de los experimentos, de principio a fin, con semilla fija |
| `scripts/` | `run_experiments.py` (E1–E4), `make_figures.py` |
| `results/`, `figures/` | Salidas generadas |
| `stim_version/stim_radiation.py` | Misma simulación con Stim + PyMatching (ejecutada y comparada con NumPy, ver abajo) |

## Cómo correrlo (semilla fija: 2026)
```bash
pip install numpy scipy matplotlib
export PYTHONPATH=.
python tests/test_circuit.py && python tests/test_physics.py && python -c "import tests.test_decoder as t; t.test_matches_bruteforce()"
sh scripts/run_all.sh          # ~40 min en 1 núcleo; escribe results/*.json
python scripts/make_figures.py # escribe figures/*.png
```
Experimentos: **E1** línea base vs. muón (sin corregir/corregida); **E2** espesor de Cu; **E3** brecha
ζ_c vs. espesor y separación de qubits; **E4** aporte propio: error lógico vs. error físico y seudoumbral.

## Limitaciones importantes (leer antes de comparar con el paper)
1. **No hay Geant4/G4CMP.** g_qp(t) se sustituye por una forma paramétrica calibrada a ojo con la Fig. 1(a).
   La atenuación por Cu y la dependencia con la separación son también fenomenológicas. Por eso se replica
   el comportamiento **cualitativo**, no los valores numéricos de las Figs. 3–7.
2. El simulador es propio (Pauli frame en NumPy), no Qiskit ni Stim. Se validó contra un statevector exacto.
3. El decodificador es MWPM con pesos unitarios (como el de matriz de chequeo del paper), no PyMatching con pesos de DEM.
4. `stim_version/` se ejecutó (Stim 1.16, PyMatching 2.4) y se comparó con la versión NumPy.
5. Las unidades de `r` en el Apéndice A (µs⁻²) son ambiguas; se interpretó como µm³ µs⁻¹ con n_qp en µm⁻³.

## Resultados principales (ver informe) y discrepancias con el paper
Valores del paper leídos a ojo de sus figuras (±0.03). T1=100 µs, T2=200 µs, ≈ 300 ciclos, sin muón. "NumPy-DP" es la versión
propia (empates entre clases lógicas resueltos al azar); "Stim-PyMatching" usa el grafo fenomenológico de pesos 1 como el paper;
"Stim-DEM" decodifica con el modelo de errores del circuito completo.

| Magnitud | Paper | NumPy-DP | Stim-PyMatching | Stim-DEM |
|---|---|---|---|---|
| p_L sin corregir | ≈ 0.49 | 0.32 | 0.33 | 0.33 |
| p_L corregida | ≈ 0.22 | 0.14 | **0.23** | 0.008 |
| Con muón, p_L a 20 ciclos | ≈ 0.5 | 0.49 | 0.48 | 0.45 |

Hallazgos (todos reproducibles con `stim_version/`, resultados en `results/stim_e1.json` y `results/stim_e4.json`):
* **El decodificador de pesos unitarios es muy sensible al desempate.** Con los mismos síndromes, NumPy-DP y PyMatching dan el
  mismo resultado en los disparos sin empate; difieren solo en el ≈ 10 % con empate entre clases lógicas (`compare_decoders.py`).
  Con el desempate de PyMatching se reproduce el valor del paper (0.23 vs ≈ 0.22). Con desempate al azar sale 0.14.
* Con ese decodificador el error lógico por ciclo es ≈ 1.2–1.4 veces el físico a cualquier tasa: **nunca hay seudoumbral**.
  Con el decodificador de DEM sí lo hay, cerca de 0.04 por ciclo (T1 base ≈ 2 µs), y el error lógico crece ≈ cuadráticamente
  a error bajo (con DEM, 2× el error físico da ≈ 4× el lógico). Esto es consistente con que los errores de *hook* de las ancillas
  son los que degradan al decodificador fenomenológico.
* **Sigue sin reproducirse**: el p_L sin corregir (0.33 vs ≈ 0.49, en ambas implementaciones), la saturación rápida con Cu fino
  (el paper: 500 nm ≈ 96 % del beneficio) y el "valle de recuperación" con Cu. El efecto del Cu depende de la escala `LAM_CU=1.5 µm`,
  un supuesto propio. Hipótesis **no verificada** para el p_L sin corregir: el paper podría aplicar ruido en tiempos ociosos.
* La dependencia de ζ_c con la separación entre qubits es débil y **viene de un supuesto del modelo** (atenuación con la distancia
  absoluta), no es una verificación independiente.
* Geometría: el texto del paper dice 1 mm entre vecinos, pero el inset de la Fig. 1(a) sugiere ~2 mm; se usó 1 mm y el impacto
  en (1.2, 1.2) mm (el paper: (1.7, 1.7)).
* Las cifras de la versión NumPy-DP en `results/e4.json` (error lógico ≈ 0.6–0.7 veces el físico) dependen del desempate al azar;
  la versión Stim es la referencia para el aporte propio.

## Figuras
| Archivo | Contenido |
|---|---|
| `figures/fig1_xqp.png` | x_qp(t) del modelo propio del impacto |
| `figures/fig2_pL_muon.png`, `fig3_cu.png`, `fig4_zeta.png`, `fig5_umbral.png` | Resultados de la versión NumPy (E1–E4) |
| `figures/fig6_stim_pL.png` | p_L con y sin muón en Stim, frente a los valores del paper |
| `figures/fig7_decoder_eps.png` | Error lógico vs. físico por ciclo con dos decodificadores |

`scripts/make_figures.py` y `scripts/make_figures_stim.py` las regeneran desde `results/`.

## Uso de asistencia de IA
Se usó Claude (Anthropic) para programar el simulador y los experimentos y para redactar borradores del informe y de la
presentación. El contenido fue revisado por el autor, quien es responsable de él. Las pruebas de `tests/` y la comparación con Stim
(`stim_version/compare_decoders.py`) existen precisamente para no depender de la palabra del asistente.
