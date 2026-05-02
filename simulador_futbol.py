"""
=============================================================================
SIMULADOR DE PARTIDO DE FÚTBOL CON MAPAS DE CALOR
=============================================================================
FUNDAMENTO MATEMÁTICO:
  Cada jugador sigue la Ecuación de Langevin (EDO estocástica):

      dv/dt = -γ·v + F_tactica(x, t) + η(t)

  Donde:
    - v         : velocidad del jugador (vector 2D)
    - γ         : coeficiente de fricción (resistencia al movimiento)
    - F_tactica : fuerza determinista (atracción a zona táctica)
    - η(t)      : ruido gaussiano blanco (movimiento espontáneo/errático)

  La posición se integra como:
      dx/dt = v

  Integración numérica: método de Euler-Maruyama (para EDOs estocásticas)

  El mapa de calor se genera con KDE gaussiano, cuya función kernel es
  solución de la ecuación del calor:
      ∂u/∂t = α·∇²u
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import warnings
import os
warnings.filterwarnings('ignore')

# Crear directorio de salida
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── PARÁMETROS DEL CAMPO ────────────────────────────────────────────────────
CAMPO_X = 105.0   # metros
CAMPO_Y = 68.0    # metros

# ─── PARÁMETROS DE SIMULACIÓN ────────────────────────────────────────────────
DT        = 0.2      # paso de tiempo (segundos) - aumentado para velocidad
T_TOTAL   = 2700     # duración simulación (segundos = 45 min)
N_STEPS   = int(T_TOTAL / DT)

# ─── DEFINICIÓN DE ROLES Y SUS PARÁMETROS LANGEVIN ──────────────────────────
# gamma  = fricción (resistencia a alejarse de zona táctica)
# sigma  = ruido (creatividad / movilidad espontánea)
# radio  = radio de acción táctica
# sprint = velocidad máxima (m/s)

ROLES = {
    "Portero":           {"gamma": 3.5, "sigma": 0.3, "radio": 8,  "sprint": 3},
    "Lateral":           {"gamma": 1.2, "sigma": 1.8, "radio": 20, "sprint": 7},
    "Central":           {"gamma": 2.5, "sigma": 0.8, "radio": 12, "sprint": 5},
    "Mediocentro":       {"gamma": 1.0, "sigma": 1.5, "radio": 25, "sprint": 6},
    "Mediapunta":        {"gamma": 0.8, "sigma": 2.0, "radio": 28, "sprint": 7},
    "Extremo":           {"gamma": 0.7, "sigma": 2.5, "radio": 30, "sprint": 9},
    "Delantero Centro":  {"gamma": 1.3, "sigma": 1.8, "radio": 22, "sprint": 8},
    "Volante":           {"gamma": 0.9, "sigma": 2.2, "radio": 35, "sprint": 7},
}

# ─── TÁCTICAS COLECTIVAS ─────────────────────────────────────────────────────
# Cada táctica define la zona de referencia táctica de cada jugador
# como fracción del campo (0=propio arco, 1=arco rival) en eje X

TACTICAS = {
    "4-4-2": {
        "descripcion": "Clásico equilibrado. Dos líneas de cuatro.",
        "alineacion": [
            ("Portero",          0.05, 0.50),
            ("Lateral",          0.25, 0.15),
            ("Central",          0.22, 0.38),
            ("Central",          0.22, 0.62),
            ("Lateral",          0.25, 0.85),
            ("Mediocentro",      0.45, 0.25),
            ("Mediocentro",      0.45, 0.50),
            ("Mediocentro",      0.45, 0.75),
            ("Extremo",          0.65, 0.15),
            ("Delantero Centro", 0.75, 0.40),
            ("Delantero Centro", 0.75, 0.60),
        ]
    },
    "4-3-3": {
        "descripcion": "Ofensivo. Presión alta y extremos desbordantes.",
        "alineacion": [
            ("Portero",          0.05, 0.50),
            ("Lateral",          0.28, 0.12),
            ("Central",          0.22, 0.35),
            ("Central",          0.22, 0.65),
            ("Lateral",          0.28, 0.88),
            ("Mediocentro",      0.42, 0.35),
            ("Mediocentro",      0.50, 0.50),
            ("Mediocentro",      0.42, 0.65),
            ("Extremo",          0.75, 0.10),
            ("Delantero Centro", 0.82, 0.50),
            ("Extremo",          0.75, 0.90),
        ]
    },
    "5-3-2": {
        "descripcion": "Defensivo. Cinco defensas y contraataque.",
        "alineacion": [
            ("Portero",          0.05, 0.50),
            ("Lateral",          0.20, 0.08),
            ("Central",          0.18, 0.28),
            ("Central",          0.18, 0.50),
            ("Central",          0.18, 0.72),
            ("Lateral",          0.20, 0.92),
            ("Volante",          0.40, 0.28),
            ("Mediocentro",      0.42, 0.50),
            ("Volante",          0.40, 0.72),
            ("Delantero Centro", 0.72, 0.38),
            ("Delantero Centro", 0.72, 0.62),
        ]
    },
    "4-2-3-1": {
        "descripcion": "Moderno. Doble pivote, mediapunta y falso 9.",
        "alineacion": [
            ("Portero",          0.05, 0.50),
            ("Lateral",          0.27, 0.12),
            ("Central",          0.22, 0.35),
            ("Central",          0.22, 0.65),
            ("Lateral",          0.27, 0.88),
            ("Mediocentro",      0.40, 0.38),
            ("Mediocentro",      0.40, 0.62),
            ("Extremo",          0.62, 0.15),
            ("Mediapunta",       0.65, 0.50),
            ("Extremo",          0.62, 0.85),
            ("Delantero Centro", 0.80, 0.50),
        ]
    },
}

NOMBRES_JUGADORES = [
    "García", "Martínez", "López", "Sánchez", "González",
    "Pérez", "Rodríguez", "Fernández", "Torres", "Díaz", "Ruiz"
]

# ─── CLASE JUGADOR ────────────────────────────────────────────────────────────

class Jugador:
    """
    Modela el movimiento de un jugador mediante la ecuación de Langevin:
        m·dv/dt = -γ·v + F_tactica + σ·ξ(t)

    Simplificando m=1:
        dv/dt = -γ·v + F_tactica(x,t) + σ·ξ(t)
        dx/dt = v

    Integración: Euler-Maruyama
        v(t+dt) = v(t) + [-γ·v(t) + F(x,t)]·dt + σ·√dt·N(0,1)
        x(t+dt) = x(t) + v(t)·dt
    """

    def __init__(self, nombre, rol, zona_x, zona_y, equipo="local"):
        self.nombre = nombre
        self.rol    = rol
        self.equipo = equipo

        # Zona táctica de referencia (en metros)
        if equipo == "local":
            self.zona_ref = np.array([zona_x * CAMPO_X, zona_y * CAMPO_Y])
        else:
            # Equipo visitante: espeja el campo en X
            self.zona_ref = np.array([(1 - zona_x) * CAMPO_X, zona_y * CAMPO_Y])

        # Parámetros de la ecuación de Langevin
        params = ROLES[rol]
        self.gamma  = params["gamma"]   # coeficiente fricción
        self.sigma  = params["sigma"]   # intensidad del ruido
        self.radio  = params["radio"]   # radio de acción táctica
        self.sprint = params["sprint"]  # velocidad máxima

        # Estado inicial: posición en zona táctica con pequeña perturbación
        self.pos = self.zona_ref + np.random.randn(2) * 2.0
        self.vel = np.zeros(2)

        # Historial de posiciones (para el mapa de calor)
        self.trayectoria_x = []
        self.trayectoria_y = []

    def fuerza_tactica(self, t):
        """
        Fuerza de atracción hacia la zona táctica de referencia.
        Modelo: fuerza proporcional al desplazamiento (resorte táctico)
        con modulación temporal (fases del partido).

        F_tactica = k · (zona_ref - pos_actual)

        k varía con la fase del partido (ataque/defensa simulado con sin(t))
        """
        delta = self.zona_ref - self.pos
        dist  = np.linalg.norm(delta)

        # Constante del "resorte táctico"
        k_base = 0.5

        # Modulación: el jugador se mueve más en fases de ataque
        fase_ataque = 0.3 * np.sin(2 * np.pi * t / 120)  # ciclo de ~2 min
        k = k_base * (1 + fase_ataque)

        # La fuerza solo actúa fuerte cuando está lejos de su zona
        if dist > self.radio:
            k *= 2.5  # mayor fuerza si se aleja demasiado

        return k * delta

    def paso_euler_maruyama(self, t):
        """
        Integración de la EDO estocástica de Langevin por el método
        de Euler-Maruyama:

            v(t+dt) = v(t) + [-γ·v + F_tac]·dt + σ·√(dt)·ξ
            x(t+dt) = x(t) + v(t)·dt

        donde ξ ~ N(0, I) (ruido gaussiano blanco)
        """
        F = self.fuerza_tactica(t)

        # Término determinista: -γ·v + F
        deterministico = (-self.gamma * self.vel + F) * DT

        # Término estocástico: σ·√dt·ξ  (ruido de Wiener)
        estocastico = self.sigma * np.sqrt(DT) * np.random.randn(2)

        # Actualizar velocidad
        self.vel = self.vel + deterministico + estocastico

        # Limitar velocidad al sprint máximo
        speed = np.linalg.norm(self.vel)
        if speed > self.sprint:
            self.vel = self.vel / speed * self.sprint

        # Actualizar posición
        self.pos = self.pos + self.vel * DT

        # Condición de frontera: rebotar en los límites del campo
        if self.pos[0] < 0:
            self.pos[0] = 0; self.vel[0] *= -0.5
        if self.pos[0] > CAMPO_X:
            self.pos[0] = CAMPO_X; self.vel[0] *= -0.5
        if self.pos[1] < 0:
            self.pos[1] = 0; self.vel[1] *= -0.5
        if self.pos[1] > CAMPO_Y:
            self.pos[1] = CAMPO_Y; self.vel[1] *= -0.5

        # Guardar posición (muestra cada 10 pasos para eficiencia)
        self.trayectoria_x.append(self.pos[0])
        self.trayectoria_y.append(self.pos[1])


# ─── SIMULACIÓN PRINCIPAL ─────────────────────────────────────────────────────

def simular_partido(nombre_tactica):
    """Simula el partido completo para todos los jugadores."""
    tactica = TACTICAS[nombre_tactica]
    jugadores = []

    for i, (rol, zx, zy) in enumerate(tactica["alineacion"]):
        nombre = NOMBRES_JUGADORES[i]
        j = Jugador(nombre, rol, zx, zy, equipo="local")
        jugadores.append(j)

    print(f"\n  Simulando {T_TOTAL//60} minutos con táctica {nombre_tactica}...")
    print(f"  Ecuación de Langevin | dt={DT}s | {N_STEPS:,} pasos por jugador")

    # Integración temporal (Euler-Maruyama)
    for step in range(N_STEPS):
        t = step * DT
        for j in jugadores:
            if step % 10 == 0:  # guardar cada 10 pasos
                pass
            j.paso_euler_maruyama(t)

        if step % 100000 == 0 and step > 0:
            print(f"    t = {t/60:.0f} min...")

    return jugadores, tactica


# ─── DIBUJAR CAMPO DE FÚTBOL ─────────────────────────────────────────────────

def dibujar_campo(ax, alpha_lines=0.6):
    """Dibuja el campo de fútbol sobre un eje matplotlib."""
    # Fondo verde oscuro
    ax.set_facecolor('#1a472a')

    lc = 'white'
    lw = 1.5

    # Línea de banda y divisiones
    rect = patches.Rectangle((0,0), CAMPO_X, CAMPO_Y,
                               linewidth=lw, edgecolor=lc, facecolor='none', alpha=alpha_lines)
    ax.add_patch(rect)

    # Línea central
    ax.plot([CAMPO_X/2, CAMPO_X/2], [0, CAMPO_Y], color=lc, lw=lw, alpha=alpha_lines)

    # Círculo central
    circulo = plt.Circle((CAMPO_X/2, CAMPO_Y/2), 9.15,
                          color=lc, fill=False, lw=lw, alpha=alpha_lines)
    ax.add_patch(circulo)
    ax.plot(CAMPO_X/2, CAMPO_Y/2, 'o', color=lc, ms=2, alpha=alpha_lines)

    # Áreas grandes
    for x0 in [0, CAMPO_X - 16.5]:
        rect_a = patches.Rectangle((x0, (CAMPO_Y-40.32)/2), 16.5, 40.32,
                                    lw=lw, edgecolor=lc, facecolor='none', alpha=alpha_lines)
        ax.add_patch(rect_a)

    # Áreas pequeñas
    for x0 in [0, CAMPO_X - 5.5]:
        rect_p = patches.Rectangle((x0, (CAMPO_Y-18.32)/2), 5.5, 18.32,
                                    lw=lw, edgecolor=lc, facecolor='none', alpha=alpha_lines)
        ax.add_patch(rect_p)

    # Puntos de penalti
    ax.plot(11, CAMPO_Y/2, 'o', color=lc, ms=3, alpha=alpha_lines)
    ax.plot(CAMPO_X-11, CAMPO_Y/2, 'o', color=lc, ms=3, alpha=alpha_lines)

    # Arcos de penalti
    from matplotlib.patches import Arc
    for cx, theta1, theta2 in [(11, -53, 53), (CAMPO_X-11, 127, 233)]:
        arco = Arc((cx, CAMPO_Y/2), 18.3, 18.3,
                   angle=0, theta1=theta1, theta2=theta2,
                   color=lc, lw=lw, alpha=alpha_lines)
        ax.add_patch(arco)

    # Porterías
    for x0 in [0 - 2.44, CAMPO_X]:
        porteria = patches.Rectangle((x0, (CAMPO_Y-7.32)/2), 2.44, 7.32,
                                      lw=lw, edgecolor=lc, facecolor='#0d2e1a', alpha=alpha_lines)
        ax.add_patch(porteria)

    ax.set_xlim(-3, CAMPO_X + 3)
    ax.set_ylim(-3, CAMPO_Y + 3)
    ax.set_aspect('equal')
    ax.axis('off')


# ─── MAPA DE CALOR KDE ───────────────────────────────────────────────────────

def generar_heatmap(jugador, ax, titulo=True):
    """
    Genera el mapa de calor usando KDE gaussiano.

    El kernel gaussiano K(x,y) es solución de la ecuación del calor:
        ∂u/∂t = α·∇²u  con condición inicial = delta de Dirac en cada punto

    La densidad se estima como:
        f(x,y) = (1/n) · Σ K_h(x - xᵢ, y - yᵢ)
    """
    dibujar_campo(ax, alpha_lines=0.5)

    xs = np.array(jugador.trayectoria_x)
    ys = np.array(jugador.trayectoria_y)

    # Grilla para evaluar la densidad (reducida para velocidad)
    xi = np.linspace(0, CAMPO_X, 80)  # reducido de 120
    yi = np.linspace(0, CAMPO_Y, 55)  # reducido de 80
    XX, YY = np.meshgrid(xi, yi)

    # KDE gaussiano (scipy)
    if len(xs) > 10:
        posiciones = np.vstack([xs, ys])
        kde = gaussian_kde(posiciones, bw_method=0.15)  # aumentado bw para suavizado
        ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)

        # Suavizado adicional (difusión gaussiana — solución EDP del calor)
        ZZ = gaussian_filter(ZZ, sigma=1.5)

        # Colormap personalizado: transparente → caliente
        colores = [(0,0,0,0), (0,0,0.6,0.3), (0,0.5,0.8,0.6),
                   (0.1,0.9,0.3,0.75), (1,0.9,0,0.85), (1,0.2,0,0.95)]
        cmap = LinearSegmentedColormap.from_list("heatmap_futbol", colores)

        ax.contourf(XX, YY, ZZ, levels=15, cmap=cmap, zorder=2)  # reducido de 25

        # Punto de zona táctica
        zx, zy = jugador.zona_ref
        ax.plot(zx, zy, 'w+', ms=10, mew=2, zorder=5, alpha=0.8)

    if titulo:
        params = ROLES[jugador.rol]
        ax.set_title(
            f"{jugador.nombre} · {jugador.rol}\n"
            f"γ={params['gamma']} · σ={params['sigma']} · radio={params['radio']}m",
            color='white', fontsize=7, pad=4,
            fontfamily='monospace'
        )


# ─── FIGURA PRINCIPAL ─────────────────────────────────────────────────────────

def graficar_resultados(jugadores, tactica, nombre_tactica):
    plt.style.use('dark_background')

    fig = plt.figure(figsize=(22, 18), facecolor='#0a0a0a')
    fig.suptitle(
        f"SIMULADOR DE MAPAS DE CALOR — TÁCTICA {nombre_tactica}\n"
        f"Ecuación de Langevin:  dv/dt = −γv + F_táctica(x,t) + σ·ξ(t)   |   "
        f"Integración: Euler-Maruyama (dt={DT}s, T={T_TOTAL//60} min)",
        color='white', fontsize=11, fontweight='bold', y=0.98,
        fontfamily='monospace'
    )

    # Layout: 3 filas × 4 columnas para 11 jugadores + 1 campo global
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.15,
                           top=0.94, bottom=0.02, left=0.02, right=0.98)

    # ── Campo global con todas las zonas ──
    ax_global = fig.add_subplot(gs[0, :2])
    dibujar_campo(ax_global, alpha_lines=0.7)

    colores_rol = {
        "Portero": "#f5a623", "Lateral": "#7ed321", "Central": "#4a90e2",
        "Mediocentro": "#bd10e0", "Mediapunta": "#ff6b6b",
        "Extremo": "#00e5ff", "Delantero Centro": "#ff4444",
        "Volante": "#c8a96e",
    }

    for j in jugadores:
        xs = np.array(j.trayectoria_x[::50])  # subsample para velocidad
        ys = np.array(j.trayectoria_y[::50])
        color = colores_rol.get(j.rol, 'white')
        ax_global.scatter(xs, ys, s=0.3, alpha=0.08, color=color, zorder=2)
        ax_global.plot(*j.zona_ref, 'o', color=color, ms=8, zorder=5,
                       markeredgecolor='white', markeredgewidth=0.5)
        ax_global.annotate(j.nombre, j.zona_ref, textcoords="offset points",
                           xytext=(4, 3), fontsize=5.5, color='white',
                           fontfamily='monospace')

    ax_global.set_title(f"Vista táctica global — {tactica['descripcion']}",
                        color='white', fontsize=9, fontfamily='monospace')

    # ── Leyenda de roles ──
    ax_ley = fig.add_subplot(gs[0, 2:])
    ax_ley.set_facecolor('#111111')
    ax_ley.axis('off')

    texto_eq = (
        "ECUACIÓN DE LANGEVIN (EDO Estocástica)\n\n"
        "  dv/dt = −γ·v  +  F_táctica(x,t)  +  σ·ξ(t)\n"
        "  dx/dt = v\n\n"
        "  γ  : fricción (resistencia a alejarse de zona)\n"
        "  F  : fuerza táctica = k·(zona_ref − pos)\n"
        "  σ  : ruido (creatividad / movilidad libre)\n"
        "  ξ  : proceso de Wiener (ruido blanco)\n\n"
        "Integración: Euler-Maruyama\n"
        "  v(t+dt) = v + (−γv + F)·dt + σ·√dt·N(0,I)\n\n"
        "KDE (Mapa de Calor): solución de la\n"
        "Ecuación del Calor:  ∂u/∂t = α·∇²u\n\n"
        "PARÁMETROS POR ROL:\n"
    )
    for rol, p in ROLES.items():
        texto_eq += f"  {rol:<20} γ={p['gamma']}  σ={p['sigma']}\n"

    ax_ley.text(0.05, 0.95, texto_eq, transform=ax_ley.transAxes,
                fontsize=7.5, color='#00e5ff', va='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='#0a1a2a', alpha=0.8))

    # ── Mapas de calor individuales ──
    posiciones_grid = [
        gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3],
        gs[2, 0], gs[2, 1], gs[2, 2], gs[2, 3],
    ]

    # Mostrar los 8 jugadores de campo (sin portero primero, luego el portero aparte)
    jugadores_campo = jugadores  # todos, incluyendo portero

    # Elegir 8 más interesantes (excluir portero del grid pequeño si sobran)
    for idx, j in enumerate(jugadores_campo[:8]):
        ax_j = fig.add_subplot(posiciones_grid[idx])
        generar_heatmap(j, ax_j, titulo=True)

    output_path = os.path.join(OUTPUT_DIR, "heatmaps_futbol.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0a')
    print(f"\n  ✓ Figura guardada: {output_path}")
    plt.close()


# ─── ENTRADA PRINCIPAL ───────────────────────────────────────────────────────

def main():
    np.random.seed(42)

    print("=" * 60)
    print("  SIMULADOR DE MAPAS DE CALOR — FÚTBOL")
    print("  Modelo: Ecuación de Langevin (Euler-Maruyama)")
    print("=" * 60)

    # Simular con táctica 4-3-3
    TACTICA_ELEGIDA = "4-3-3"

    jugadores, tactica = simular_partido(TACTICA_ELEGIDA)

    print("\n  Generando mapas de calor (KDE gaussiano)...")
    graficar_resultados(jugadores, tactica, TACTICA_ELEGIDA)

    # ── Segunda figura: comparación de tácticas (campo global) ──
    print("  Generando comparación de tácticas...")
    fig2, axes = plt.subplots(2, 2, figsize=(20, 14), facecolor='#0a0a0a')
    fig2.suptitle(
        "COMPARACIÓN DE TÁCTICAS — Densidad de Presencia Colectiva\n"
        "Superposición de KDE de los 11 jugadores (Ecuación del Calor: ∂u/∂t = α·∇²u)",
        color='white', fontsize=12, fontweight='bold', fontfamily='monospace'
    )

    colores_tac = ["#ff6b6b", "#00e5ff", "#7ed321", "#f5a623"]

    for (nombre_t, tac), ax, color in zip(TACTICAS.items(), axes.flat, colores_tac):
        np.random.seed(123)
        jugs, tac_data = simular_partido(nombre_t)
        dibujar_campo(ax, alpha_lines=0.6)

        # Acumular todas las posiciones del equipo
        all_x = np.concatenate([np.array(j.trayectoria_x) for j in jugs])
        all_y = np.concatenate([np.array(j.trayectoria_y) for j in jugs])

        xi = np.linspace(0, CAMPO_X, 100)
        yi = np.linspace(0, CAMPO_Y, 65)
        XX, YY = np.meshgrid(xi, yi)

        kde = gaussian_kde(np.vstack([all_x, all_y]), bw_method=0.08)
        ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        ZZ = gaussian_filter(ZZ, sigma=2.5)

        idx_color = colores_tac.index(color)
        base_rgb = plt.cm.tab10(idx_color)[:3]
        dim_rgb  = tuple(c * 0.3 for c in base_rgb)
        cmap_t = LinearSegmentedColormap.from_list(
            "t", [
                (0, 0, 0, 0),
                (0, 0, 0, 0.1),
                (*dim_rgb,  0.5),
                (*base_rgb, 0.9),
                (1, 1, 1,   1.0),
            ]
        )
        ax.contourf(XX, YY, ZZ, levels=20, cmap=cmap_t, zorder=2)
        ax.set_title(f"{nombre_t} — {tac_data['descripcion']}",
                     color='white', fontsize=9, fontfamily='monospace')

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path = os.path.join(OUTPUT_DIR, "comparacion_tacticas.png")
    plt.savefig(output_path, dpi=130, bbox_inches='tight', facecolor='#0a0a0a')
    print(f"  ✓ Figura guardada: {output_path}")
    plt.close()

    print("\n  ✓ Simulación completada exitosamente.")
    print("=" * 60)


if __name__ == "__main__":
    main()
