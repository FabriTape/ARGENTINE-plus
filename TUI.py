"""Interfaz TUI interactiva (Textual + Plotext) para el simulador granular."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rich.style import Style
from rich.text import Text
from scipy.spatial.transform import Rotation
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Label, ProgressBar, Static
from textual_plotext import PlotextPlot

import aggregate_builder as ab
import graficos_general as gg

TEMPS = {"btn-t-bajo": ("Bajo", 1e-4), "btn-t-medio": ("Intermedio", 1e-2), "btn-t-alto": ("Alto", 1.0)}
CUBE_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
CUBE_CORNERS = np.array(
    [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
     [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]],
    dtype=np.float64,
)


# =============================================================================
# 1. ESTADO, VALIDACIÓN FÍSICA, GRÁFICOS PLOTEXT Y EXPORTACIÓN LAMMPS
# =============================================================================

@dataclass
class ConfigSimulacion:
    geometria: str = "Esfera"
    M_raw: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    normalizar: bool = False
    periodico: list[bool] = field(default_factory=lambda: [False, False, False])

    rho: float = 2200.0    # kg/m^3 (SI -> 1 kg/m^3 = 1e-3 pg/um^3)
    Y: float = 70e9        # Pa
    nu: float = 0.17       # -
    gamma: float = 0.025   # J/m^2

    phi_obj: float = 0.35
    R_agg: float = 30.0
    L: list[float] = field(default_factory=lambda: [60.0, 60.0, 60.0])
    temp_nivel: str = "Intermedio"
    T: float = 1e-2

    distribucion: str = "Polidisperso"
    r_mono: float = 1.0
    r_min: float = 0.4
    r_max: float = 1.6
    alpha: float = 3.0
    factor_h: float = 0.5
    c_sigma: float | None = None

    @property
    def M(self) -> np.ndarray:
        M = self.M_raw.copy()
        if self.normalizar:
            n = np.linalg.norm(M, axis=0)
            M[:, n > 1e-12] /= n[n > 1e-12]
        return M

    @property
    def es_identidad(self) -> bool:
        return bool(np.allclose(self.M, np.eye(3), atol=1e-6))

    @property
    def radios_eff(self) -> tuple[float, float]:
        return (self.r_mono, self.r_mono) if self.distribucion == "Monodisperso" else (self.r_min, self.r_max)

    @property
    def rho_pg_um3(self) -> float:
        return self.rho * 1e-3


def calcular_metricas(cfg: ConfigSimulacion) -> dict:
    errores, avisos = [], []
    M = cfg.M
    if abs(float(np.linalg.det(M))) < 1e-6:
        errores.append("det(M) ≈ 0: vectores de base linealmente dependientes.")
    if not (0.0 < cfg.phi_obj < 0.74):
        errores.append("phi debe estar en (0, 0.74).")
    elif cfg.phi_obj > 0.55:
        avisos.append("phi > 0.55: empaquetamiento alto, pueden aumentar los rechazos.")

    r_min, r_max = cfg.radios_eff
    if r_min <= 0 or r_max <= 0:
        errores.append("Los radios deben ser positivos.")
    elif cfg.distribucion == "Polidisperso" and r_min >= r_max:
        errores.append("Se requiere r_min < r_max.")

    if cfg.geometria == "Esfera":
        if cfg.R_agg <= 0:
            errores.append("R_agg debe ser positivo.")
        elif not errores:
            s_min = float(np.min(np.linalg.svd(cfg.R_agg * M, compute_uv=False)))
            if r_max >= s_min:
                errores.append(f"r_max ({r_max:.2f}) >= semieje mínimo ({s_min:.2f}).")
    elif any(v <= 0 for v in cfg.L):
        errores.append("L_1, L_2 y L_3 deben ser positivos.")

    if errores:
        return {"ok": False, "errores": errores, "avisos": avisos}

    a_sig = ab.sigma_opt_params(cfg.phi_obj)[0] if cfg.c_sigma is None else float(cfg.c_sigma)
    info = ab.construir_H_y_grilla(
        cfg.geometria, M, r_min, r_max, cfg.factor_h, a_sig, cfg.R_agg, cfg.L
    )
    if cfg.geometria != "Esfera" and 2.0 * r_max >= float(info["H_perp"].min()):
        errores.append(f"2*r_max >= H_⊥ mínima ({float(info['H_perp'].min()):.2f}).")
        return {"ok": False, "errores": errores, "avisos": avisos}

    r3 = r_min**3 if cfg.distribucion == "Monodisperso" else float(ab.powerlaw_moment(3, cfg.alpha, r_min, r_max))
    ng = tuple(int(v) for v in info["ng"])
    ram_mb = (ng[0] * ng[1] * ng[2] * 4) / (1024**2)
    if ram_mb > 350.0:
        avisos.append(f"Grilla densa ({ng[0]}×{ng[1]}×{ng[2]}, ~{ram_mb:.0f} MB en float32).")

    b_sig = info["b_sigma"]
    return {
        "ok": True,
        "N_esp": int(round(cfg.phi_obj * info["V_dom"] / ((4.0 / 3.0) * math.pi * r3))),
        "h_perp": tuple(float(v) for v in info["h_perp"]),
        "ng": ng,
        "sigma": (math.hypot(a_sig * r_min, b_sig), math.hypot(a_sig * r_max, b_sig)),
        "ab_sigma": (a_sig, b_sig),
        "V_dom": info["V_dom"],
        "det_H": abs(float(np.linalg.det(info["H"]))),
        "ram_mb": ram_mb,
        "errores": errores,
        "avisos": avisos,
    }


def campo_num(etiqueta: str, valor: str, wid: str) -> Horizontal:
    return Horizontal(Label(etiqueta, classes="lbl"), Input(value=valor, id=wid, classes="inp"), classes="fila")


def dibujar_geometria_3d(widget: PlotextPlot, geometria: str, M: np.ndarray, yaw: float, pitch: float = 0.42) -> None:
    plt = widget.plt
    plt.clear_figure(); plt.frame(False); plt.xticks([]); plt.yticks([])
    R = Rotation.from_euler("zx", [yaw, pitch]).as_matrix()

    if geometria == "Esfera":
        t = np.linspace(0.0, 2.0 * np.pi, 40)
        curvas = [
            np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=1) @ M.T
            for p in np.linspace(0.0, np.pi, 6, endpoint=False)
        ] + [
            np.stack([np.sin(th) * np.cos(t), np.sin(th) * np.sin(t), np.full_like(t, np.cos(th))], axis=1) @ M.T
            for th in (0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi)
        ]
    else:
        verts = CUBE_CORNERS @ M.T
        curvas = [np.vstack([verts[i], verts[j]]) for i, j in CUBE_EDGES]

    ejes = [np.vstack([np.zeros(3), M[:, k]]) for k in range(3)]
    lim = max(float(np.max(np.abs((np.vstack(curvas + ejes) @ R.T)[:, :2]))), 1e-6) * 1.12
    plt.xlim(-lim, lim); plt.ylim(-lim, lim)

    for c in curvas:
        p = c @ R.T
        plt.plot(p[:, 0].tolist(), p[:, 1].tolist(), marker="braille", color="cyan")
    for vec, col in zip(ejes, ("red", "green", "blue")):
        p = vec @ R.T
        plt.plot(p[:, 0].tolist(), p[:, 1].tolist(), marker="braille", color=col)

    es_id = np.allclose(M, np.eye(3), atol=1e-6)
    nombre = ("Esfera" if es_id else "Elipsoide") if geometria == "Esfera" else ("Cubo" if es_id else "Paralelepípedo")
    n = np.linalg.norm(M, axis=0)
    plt.title(f"{nombre} | det(M)={np.linalg.det(M):.2f} | a₁(R)={n[0]:.1f} a₂(G)={n[1]:.1f} a₃(B)={n[2]:.1f}")
    widget.refresh()


def dibujar_pdf(widget: PlotextPlot, alpha: float, r_min: float, r_max: float) -> None:
    plt = widget.plt
    plt.clear_figure()
    if r_min <= 0 or r_max <= r_min:
        plt.title("Parámetros inválidos (requiere 0 < r_min < r_max)")
        widget.refresh()
        return
    r = np.linspace(r_min, r_max, 160)
    plt.plot(r.tolist(), ab.powerlaw(r, alpha, r_min, r_max).tolist(), marker="braille", color="cyan")
    plt.xlabel("r"); plt.ylabel("p(r)")
    plt.title(f"PDF Power-law (α={alpha:.2f}, r ∈ [{r_min:.2f}, {r_max:.2f}])")
    widget.refresh()


def exportar_dump_lammps(
    ruta: Path, pos: np.ndarray, rad: np.ndarray, H: np.ndarray, centro: np.ndarray,
    geometria: str, periodic: tuple[bool, bool, bool], densidad_pg_um3: float = 2.2,
) -> Path:
    """Exporta partículas a LAMMPS dump (units micro: µm, pg; caja triclínica vía QR para Cubo)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pos, rad = np.asarray(pos, dtype=np.float64), np.asarray(rad, dtype=np.float64)
    H, centro = np.asarray(H, dtype=np.float64), np.asarray(centro, dtype=np.float64)
    n = len(rad)
    masa = densidad_pg_um3 * (4.0 / 3.0) * math.pi * (rad**3)

    if geometria == "Cubo":
        R, U = ab.qr_triclinica(H)
        pos_out = pos @ R.T
        lx, ly, lz, xy, xz, yz = U[0, 0], U[1, 1], U[2, 2], U[0, 1], U[0, 2], U[1, 2]
        xlo_b, xhi_b = min(0.0, xy, xz, xy + xz), lx + max(0.0, xy, xz, xy + xz)
        ylo_b, yhi_b = min(0.0, yz), ly + max(0.0, yz)
        flags = " ".join("pp" if bool(p) else "ff" for p in periodic)
        box_txt = (
            f"ITEM: BOX BOUNDS xy xz yz {flags}\n"
            f"{xlo_b:.16g} {xhi_b:.16g} {xy:.16g}\n"
            f"{ylo_b:.16g} {yhi_b:.16g} {xz:.16g}\n"
            f"0 {lz:.16g} {yz:.16g}\n"
        )
    else:
        half = 0.5 * np.linalg.norm(H, axis=1)
        lo, hi = centro - half, centro + half
        if n > 0:
            pad = float(rad.max()) * 1e-6
            lo = np.minimum(lo, (pos - rad[:, None]).min(axis=0) - pad)
            hi = np.maximum(hi, (pos + rad[:, None]).max(axis=0) + pad)
        pos_out = pos
        box_txt = f"ITEM: BOX BOUNDS ff ff ff\n{lo[0]:.16g} {hi[0]:.16g}\n{lo[1]:.16g} {hi[1]:.16g}\n{lo[2]:.16g} {hi[2]:.16g}\n"

    header = f"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{n}\n{box_txt}ITEM: ATOMS id type x y z radius mass"
    tabla = np.column_stack([np.arange(1, n + 1), np.ones(n), pos_out, rad, masa]) if n else np.empty((0, 7))
    np.savetxt(ruta, tabla, fmt=["%d", "%d", "%.16g", "%.16g", "%.16g", "%.16g", "%.16g"], header=header, comments="")
    return ruta


# =============================================================================
# 2. PANTALLAS TUI (GEOMETRÍA, MATERIAL, PROPIEDADES, EJECUCIÓN)
# =============================================================================

class PantallaGeometria(Screen):
    BINDINGS = [("ctrl+n", "siguiente", "Siguiente")]

    def __init__(self) -> None:
        super().__init__()
        self._yaw = 0.65

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="layout-geo"):
            with Vertical(id="col-izq-geo"):
                with VerticalScroll():
                    yield Label("1. Geometría", classes="titulo")
                    yield Button("Esfera", id="btn-esfera", variant="primary", classes="btn-geo")
                    yield Button("Cubo", id="btn-cubo", classes="btn-geo")
                    yield Label("2. Bordes Periódicos", classes="titulo")
                    for k in (1, 2, 3):
                        yield Checkbox(f"Eje a_{k} periódico", id=f"chk-p{k}", disabled=True, classes="chk")
                    yield Static("", id="alerta-geo")
                yield Button("Siguiente: Propiedades →", id="btn-siguiente", variant="success")
            with Vertical(id="col-der-geo"):
                yield PlotextPlot(id="plot-3d")
                with Vertical(id="panel-matriz"):
                    yield Label("Matriz M de base (columnas = a₁, a₂, a₃)", classes="titulo")
                    with Grid(id="grid-m"):
                        for h in ("", "a₁", "a₂", "a₃"):
                            yield Label(h, classes="m-hdr")
                        for i, eje in enumerate(("x", "y", "z")):
                            yield Label(eje, classes="m-hdr")
                            for j in range(3):
                                yield Input(value="1.0" if i == j else "0.0", id=f"m-{i}-{j}", classes="inp")
                    with Horizontal(id="fila-opc-m"):
                        yield Checkbox("Normalizar base", id="chk-norm", classes="chk")
                        yield Button("Resetear a I", id="btn-reset-m", variant="warning")
        yield Footer()

    def on_mount(self) -> None:
        self._sync_ui()
        self.set_interval(0.25, self._rotar)

    def _rotar(self) -> None:
        self._yaw = (self._yaw + 0.08) % (2.0 * math.pi)
        dibujar_geometria_3d(self.query_one("#plot-3d", PlotextPlot), self.app.config.geometria, self.app.config.M, self._yaw)

    def _sync_ui(self) -> None:
        cfg = self.app.config
        es_esf = cfg.geometria == "Esfera"
        self.query_one("#btn-esfera", Button).variant = "primary" if es_esf else "default"
        self.query_one("#btn-cubo", Button).variant = "default" if es_esf else "primary"
        for idx in range(3):
            chk = self.query_one(f"#chk-p{idx + 1}", Checkbox)
            chk.disabled = es_esf
            if es_esf:
                cfg.periodico[idx] = False
            chk.value = cfg.periodico[idx]
        dibujar_geometria_3d(self.query_one("#plot-3d", PlotextPlot), cfg.geometria, cfg.M, self._yaw)

    def _leer_matriz(self) -> bool:
        cfg = self.app.config
        try:
            cfg.M_raw = np.array([[float(self.query_one(f"#m-{i}-{j}", Input).value) for j in range(3)] for i in range(3)])
        except ValueError:
            self.query_one("#alerta-geo", Static).update("⚠ Ingrese solo números en M.")
            self.query_one("#btn-siguiente", Button).disabled = True
            return False
        valida = abs(float(np.linalg.det(cfg.M))) >= 1e-6
        self.query_one("#alerta-geo", Static).update("" if valida else "⚠ det(M) ≈ 0: base degenerada.")
        self.query_one("#btn-siguiente", Button).disabled = not valida
        return valida

    @on(Button.Pressed)
    def manejar_botones(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid in ("btn-esfera", "btn-cubo"):
            self.app.config.geometria = "Esfera" if bid == "btn-esfera" else "Cubo"
            self._sync_ui()
        elif bid == "btn-reset-m":
            for i in range(3):
                for j in range(3):
                    self.query_one(f"#m-{i}-{j}", Input).value = "1.0" if i == j else "0.0"
            self._leer_matriz(); self._sync_ui()
        elif bid == "btn-siguiente":
            self.action_siguiente()

    @on(Checkbox.Changed)
    def manejar_checks(self, event: Checkbox.Changed) -> None:
        cid = event.checkbox.id or ""
        if cid == "chk-norm":
            self.app.config.normalizar = bool(event.value)
            self._leer_matriz(); self._sync_ui()
        elif cid.startswith("chk-p"):
            self.app.config.periodico[int(cid[-1]) - 1] = bool(event.value)

    @on(Input.Changed)
    def manejar_inputs(self) -> None:
        if self._leer_matriz():
            dibujar_geometria_3d(self.query_one("#plot-3d", PlotextPlot), self.app.config.geometria, self.app.config.M, self._yaw)

    def action_siguiente(self) -> None:
        if self._leer_matriz():
            self.app.push_screen(PantallaMaterial())


class PantallaMaterial(Screen):
    CAMPOS = (("rho [kg/m^3]:", "rho", "inp-rho"), ("Y [Pa]:", "Y", "inp-Y"),
              ("nu [-]:", "nu", "inp-nu"), ("gamma [J/m^2]:", "gamma", "inp-gamma"))

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="layout-mat"):
            yield Label("2. Propiedades del material (SI)", classes="titulo")
            yield Static("Se ingresan en SI; la exportación usa units micro (µm, pg).", id="nota-mat")
            for lbl, attr, wid in self.CAMPOS:
                yield campo_num(lbl, f"{getattr(self.app.config, attr):g}", wid)
            yield Static("", id="nota-mat-micro")
            yield Static("", id="alerta-mat")
            with Horizontal(id="nav-mat"):
                yield Button("← Volver", id="btn-volver-mat")
                yield Button("Siguiente: Configuración →", id="btn-sig-mat", variant="success")
        yield Footer()

    def on_mount(self) -> None:
        self._actualizar()

    def _actualizar(self) -> None:
        cfg = self.app.config
        try:
            for _, attr, wid in self.CAMPOS:
                setattr(cfg, attr, float(self.query_one(f"#{wid}", Input).value))
        except ValueError:
            self.query_one("#alerta-mat", Static).update(Text("⚠ Todos los campos deben ser numéricos.", style="red"))
            self.query_one("#btn-sig-mat", Button).disabled = True
            return
        errs = [msg for cond, msg in (
            (cfg.rho <= 0, "rho debe ser > 0"), (cfg.Y <= 0, "Y debe ser > 0"),
            (not (-1.0 < cfg.nu < 0.5), "nu debe estar en (-1, 0.5)"), (cfg.gamma < 0, "gamma debe ser >= 0"),
        ) if cond]
        self.query_one("#nota-mat-micro", Static).update(
            f"Conversión (micro): ρ = {cfg.rho_pg_um3:.6g} pg/µm³ | Y = {cfg.Y * 1e-6:.6g} MPa"
        )
        self.query_one("#alerta-mat", Static).update(Text("\n".join(f"✖ {e}" for e in errs), style="red") if errs else "")
        self.query_one("#btn-sig-mat", Button).disabled = bool(errs)

    @on(Input.Changed)
    def _on_input(self) -> None:
        self._actualizar()

    @on(Button.Pressed)
    def _on_btn(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-volver-mat":
            self.app.pop_screen()
        elif event.button.id == "btn-sig-mat":
            self._actualizar()
            if not self.query_one("#btn-sig-mat", Button).disabled:
                self.app.push_screen(PantallaPropiedades())


class PantallaPropiedades(Screen):
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="layout-props"):
            with Vertical(id="col-izq-props"):
                with VerticalScroll():
                    yield Label("Propiedades del Agregado", classes="titulo")
                    yield Static("", id="nota-geo")
                    yield campo_num("phi (φ_obj):", "0.35", "inp-phi")
                    with Vertical(id="bloque-esfera", classes="bloque-auto"):
                        yield campo_num("R_agg:", "30.0", "inp-ragg")
                    with Vertical(id="bloque-cubo", classes="bloque-auto"):
                        for k in (1, 2, 3):
                            yield campo_num(f"L_{k}:", "60.0", f"inp-L{k}")
                    yield Label("Temperatura (T)", classes="titulo")
                    with Horizontal(classes="fila-toggle"):
                        yield Button("Bajo", id="btn-t-bajo", classes="btn-toggle")
                        yield Button("Intermedio", id="btn-t-medio", variant="primary", classes="btn-toggle")
                        yield Button("Alto", id="btn-t-alto", classes="btn-toggle")
                    yield Static("T = 0.01 (Intermedio)", id="lbl-temp")
                    yield Static("", id="panel-metricas")
                    yield Static("", id="alertas-props")
                with Horizontal(id="nav-props"):
                    yield Button("← Volver", id="btn-volver")
                    yield Button("▶ Lanzar Simulación", id="btn-lanzar", variant="success")
            with Vertical(id="col-der-props"):
                with Vertical(id="panel-dist"):
                    yield Label("Distribución de Tamaños", classes="titulo")
                    with Horizontal(classes="fila-toggle"):
                        yield Button("Monodisperso", id="btn-mono", classes="btn-toggle")
                        yield Button("Polidisperso", id="btn-poli", variant="primary", classes="btn-toggle")
                    with Vertical(id="bloque-mono", classes="bloque-auto"):
                        yield campo_num("r_0:", "1.0", "inp-rmono")
                    with Vertical(id="bloque-poli", classes="bloque-auto"):
                        yield campo_num("r_min:", "0.4", "inp-rmin")
                        yield campo_num("r_max:", "1.6", "inp-rmax")
                        yield campo_num("alpha (α):", "3.0", "inp-alpha")
                yield PlotextPlot(id="plot-pdf")
        yield Footer()

    def on_mount(self) -> None:
        cfg = self.app.config
        es_esf = cfg.geometria == "Esfera"
        self.query_one("#bloque-esfera").display = es_esf
        self.query_one("#bloque-cubo").display = not es_esf
        nota = (("Esfera de radio R_agg" if cfg.es_identidad else "Elipsoide rotado (M ≠ I) escalado por R_agg")
                if es_esf else
                ("Cubo/Prisma con lados L₁, L₂, L₃" if cfg.es_identidad else "Paralelepípedo (M ≠ I) con lados L₁, L₂, L₃"))
        self.query_one("#nota-geo", Static).update(f"Dominio: {nota}.")
        self._sync_toggles(); self._actualizar()

    def _sync_toggles(self) -> None:
        cfg = self.app.config
        for bid, (nivel, _) in TEMPS.items():
            self.query_one(f"#{bid}", Button).variant = "primary" if cfg.temp_nivel == nivel else "default"
        self.query_one("#lbl-temp", Static).update(f"T = {cfg.T:g} ({cfg.temp_nivel})")
        es_poli = cfg.distribucion == "Polidisperso"
        self.query_one("#btn-mono", Button).variant = "default" if es_poli else "primary"
        self.query_one("#btn-poli", Button).variant = "primary" if es_poli else "default"
        self.query_one("#bloque-mono").display = not es_poli
        self.query_one("#bloque-poli").display = es_poli
        self.query_one("#plot-pdf").display = es_poli

    def _leer_inputs(self) -> bool:
        cfg = self.app.config
        val = lambda wid: float(self.query_one(f"#{wid}", Input).value)
        try:
            cfg.phi_obj = val("inp-phi")
            if cfg.geometria == "Esfera":
                cfg.R_agg = val("inp-ragg")
            else:
                cfg.L = [val(f"inp-L{k}") for k in (1, 2, 3)]
            if cfg.distribucion == "Monodisperso":
                cfg.r_mono = val("inp-rmono")
            else:
                cfg.r_min, cfg.r_max, cfg.alpha = val("inp-rmin"), val("inp-rmax"), val("inp-alpha")
            return True
        except ValueError:
            self.query_one("#alertas-props", Static).update(Text("⚠ Todos los campos deben ser numéricos.", style="red"))
            self.query_one("#btn-lanzar", Button).disabled = True
            return False

    def _actualizar(self) -> None:
        if not self._leer_inputs():
            return
        cfg = self.app.config
        m = calcular_metricas(cfg)
        if m["ok"]:
            nx, ny, nz = m["ng"]
            hx, hy, hz = m["h_perp"]
            n_txt = f"{nx}" if nx == ny == nz else f"({nx}, {ny}, {nz})"
            h_txt = f"{hx:.4f}" if max(abs(hx - hy), abs(hx - hz)) < 1e-4 else f"({hx:.3f}, {hy:.3f}, {hz:.3f})"
            s0, s1 = m["sigma"]
            s_txt = f"{s0:.4f}" if cfg.distribucion == "Monodisperso" else f"[{s0:.4f}, {s1:.4f}]"
            self.query_one("#panel-metricas", Static).update(Text.assemble(
                ("Parámetros derivados en vivo\n", "bold cyan"),
                "  • ", ("N_esp", "bold"), f"   = {m['N_esp']:,}\n",
                "  • ", ("h_⊥", "bold"), f"     = {h_txt}\n",
                "  • ", ("n", "bold"), f"       = {n_txt} (~{m['ram_mb']:.1f} MB float32)\n",
                "  • ", ("sigma", "bold"), f"   = {s_txt}\n",
                "  • ", ("|det H|", "bold"), f" = {m['det_H']:.1f} (V_dom={m['V_dom']:.1f})\n",
                "  • ", ("T", "bold"), f"       = {cfg.T:g} ({cfg.temp_nivel})",
            ))
        else:
            self.query_one("#panel-metricas", Static).update("")

        if cfg.distribucion == "Polidisperso":
            dibujar_pdf(self.query_one("#plot-pdf", PlotextPlot), cfg.alpha, cfg.r_min, cfg.r_max)

        self.query_one("#alertas-props", Static).update(Text.assemble(
            *((f"✖ {e}\n", "red") for e in m["errores"]),
            *((f"⚠ {w}\n", "yellow") for w in m["avisos"]),
        ))
        self.query_one("#btn-lanzar", Button).disabled = not m["ok"]

    @on(Button.Pressed)
    def manejar_botones(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in TEMPS:
            self.app.config.temp_nivel, self.app.config.T = TEMPS[bid]
            self._sync_toggles(); self._actualizar()
        elif bid in ("btn-mono", "btn-poli"):
            self.app.config.distribucion = "Monodisperso" if bid == "btn-mono" else "Polidisperso"
            self._sync_toggles(); self._actualizar()
        elif bid == "btn-volver":
            self.app.pop_screen()
        elif bid == "btn-lanzar":
            self._actualizar()
            if not self.query_one("#btn-lanzar", Button).disabled:
                self.app.push_screen(PantallaEjecucion())

    @on(Input.Changed)
    def manejar_inputs(self) -> None:
        self._actualizar()


class PantallaEjecucion(Screen):
    def __init__(self) -> None:
        super().__init__()
        self._resultado: dict | None = None
        self._ultimo_texto: Text | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="layout-exec"):
            yield Label("Ejecutando simulación...", id="lbl-estado")
            yield ProgressBar(total=100, show_eta=True, id="barra-progreso")
            with VerticalScroll(id="panel-resultados"):
                yield Static("Preparando motor de simulación...", id="txt-resultados")
            with Horizontal(id="botones-fin"):
                yield Button("Generar gráficos", id="btn-graficos", variant="success", disabled=True)
                yield Button("Exportar .dump (LAMMPS)", id="btn-export-dump", variant="primary", disabled=True)
                yield Button("← Nueva configuración", id="btn-nueva", disabled=True)
                yield Button("Salir", id="btn-salir", variant="error", disabled=True)
        yield Footer()

    def on_mount(self) -> None:
        self.correr()

    def _progreso(self, pct: float, msg: str) -> None:
        self.query_one("#barra-progreso", ProgressBar).update(progress=max(0.0, min(100.0, pct)))
        self.query_one("#lbl-estado", Label).update(msg)

    def _finalizar(self, exito: bool, detalles: str, imagenes: list[Path]) -> None:
        if exito:
            self.query_one("#barra-progreso", ProgressBar).update(progress=100)
        self.query_one("#lbl-estado", Label).update("Finalizado." if exito else "Finalizado con errores.")
        out = Text.assemble(
            ("✔ SIMULACIÓN COMPLETADA CON ÉXITO\n\n", "bold green") if exito else ("✖ SIMULACIÓN FALLIDA\n\n", "bold red"),
            detalles + "\n\n", ("Imágenes generadas / disponibles:\n", "bold cyan"),
        )
        if imagenes:
            for img in imagenes:
                out.append("  • ")
                out.append(img.name, style=Style(color="cyan", underline=True, link=img.resolve().as_uri()))
                out.append(f"  ({img})\n", style="dim")
        else:
            out.append("  (No se encontraron imágenes en ./figures)\n", style="dim")

        self._ultimo_texto = out
        self.query_one("#txt-resultados", Static).update(out)
        self.query_one("#btn-nueva", Button).disabled = False
        self.query_one("#btn-salir", Button).disabled = False
        habilitar = exito and self._resultado is not None
        self.query_one("#btn-export-dump", Button).disabled = not habilitar
        self.query_one("#btn-graficos", Button).disabled = not habilitar

    @staticmethod
    def _buscar_imagenes(t0: float) -> list[Path]:
        carpeta = Path("figures")
        if not carpeta.exists():
            return []
        imgs = [p for p in carpeta.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}]
        return sorted((p for p in imgs if p.stat().st_mtime >= t0 - 1.0), key=lambda p: p.name) or sorted(
            imgs, key=lambda p: p.stat().st_mtime, reverse=True
        )

    @work(thread=True)
    def correr(self) -> None:
        cfg = self.app.config
        m = calcular_metricas(cfg)
        t0, t_wall = time.perf_counter(), time.time()
        try:
            r_min, r_max = cfg.radios_eff
            cb = lambda a, tot: self.app.call_from_thread(
                self._progreso, 100.0 * a / max(tot, 1), f"Colocando partículas: {a}/{tot} ({100.0 * a / max(tot, 1):.1f}%)"
            )
            F, pos, rad, ghosts, centro, n_rech, H_mat, s_pos = ab.generar_agregado_general(
                geometria=cfg.geometria, M=cfg.M, phi_obj=cfg.phi_obj, R_agg=cfg.R_agg, L=cfg.L,
                periodic=tuple(cfg.periodico), r_min=r_min, r_max=r_max, alpha=cfg.alpha,
                c_sigma_choosed=cfg.c_sigma, factor_h=cfg.factor_h, T=cfg.T,
                Y=cfg.Y, nu=cfg.nu, gamma=cfg.gamma, progress_callback=cb,
            )
            ram_mb = F.nbytes / (1024**2)
            dt = time.perf_counter() - t0
            phi_sim = float(np.sum((4.0 / 3.0) * math.pi * (rad**3))) / max(m["V_dom"], 1e-12)
            err = 100.0 * abs(phi_sim - cfg.phi_obj) / cfg.phi_obj
            self._resultado = {
                "F": F, "pos": pos, "rad": rad, "ghosts": ghosts, "centro": centro, "H": H_mat, "s_pos": s_pos,
            }
            detalles = (
                f"  • Dominio             : {cfg.geometria} ({'M = I' if cfg.es_identidad else 'M ≠ I'})\n"
                f"  • |det(H)| / V_dom    : {abs(np.linalg.det(H_mat)):.2f} / {m['V_dom']:.2f}\n"
                f"  • Material (SI)       : ρ={cfg.rho:g} kg/m³, Y={cfg.Y:g} Pa, nu={cfg.nu:g}, gamma={cfg.gamma:g} J/m²\n"
                f"  • Tiempo de ejecución : {dt:.2f} s ({len(rad) / max(dt, 1e-9):,.0f} part/s)\n"
                f"  • RAM grilla F (f32)  : {ram_mb:.1f} MB\n"
                f"  • Temperatura (T)     : {cfg.T:g} ({cfg.temp_nivel})\n"
                f"  • Partículas colocadas: {len(rad)} (esperadas: {m['N_esp']})\n"
                f"  • Rechazadas / Ghosts : {n_rech} / {len(ghosts)}\n"
                f"  • φ_sim / φ_obj       : {phi_sim:.4f} / {cfg.phi_obj:.4f} (error {err:.2f}%)"
            )
            self.app.call_from_thread(self._finalizar, True, detalles, self._buscar_imagenes(t_wall))
        except Exception as exc:
            self._resultado = None
            detalles = f"  • Error ({type(exc).__name__}): {exc}\n  • Tiempo: {time.perf_counter() - t0:.2f} s"
            self.app.call_from_thread(self._finalizar, False, detalles, self._buscar_imagenes(t_wall))

    def _exportar_dump(self) -> None:
        if not self._resultado:
            self.notify("No hay resultado para exportar.", severity="warning")
            return
        cfg = self.app.config
        ruta = Path("data") / f"agregado_{cfg.geometria.lower()}_{time.strftime('%Y%m%d_%H%M%S')}.dump"
        try:
            exportar_dump_lammps(ruta, self._resultado["pos"], self._resultado["rad"], self._resultado["H"],
                                 self._resultado["centro"], cfg.geometria, tuple(cfg.periodico), cfg.rho_pg_um3)
            self.notify(f"Dump exportado: {ruta}", severity="information", timeout=6)
            extra = Text.assemble(("\nDump exportado:\n", "bold cyan"), "  • ")
            extra.append(ruta.name, style=Style(color="cyan", underline=True, link=ruta.resolve().as_uri()))
            extra.append(f"  ({ruta.resolve()})\n  ρ = {cfg.rho_pg_um3:g} pg/µm³ ({cfg.rho:g} kg/m³), units micro: µm, pg\n", style="dim")
            self._ultimo_texto = Text.assemble(self._ultimo_texto or Text(""), extra)
            self.query_one("#txt-resultados", Static).update(self._ultimo_texto)
        except Exception as exc:
            self.notify(f"Error al exportar dump: {exc}", severity="error", timeout=8)

    def _graficos_listos(self, ok: bool, msg: str, resumen: dict | None, archivos: list[Path]) -> None:
        self.query_one("#lbl-estado", Label).update("Gráficos generados." if ok else "Error al generar gráficos.")
        self.query_one("#btn-graficos", Button).disabled = False
        if not ok:
            self.notify(msg, severity="error", timeout=8)
            return
        self.notify(msg, severity="information", timeout=6)
        extra = Text.assemble(
            ("\nGráficos diagnósticos generados:\n", "bold cyan"),
            f"  • φ_bulk = {resumen['phi_bulk']:.4f} | φ_total = {resumen['phi_total']:.4f} | "
            f"<Z> = {resumen['Z_mean']:.2f} ± {resumen['Z_std']:.2f} ({resumen['n_pares_contacto']} contactos)\n",
        )
        for p in archivos:
            extra.append("  • ")
            extra.append(p.name, style=Style(color="cyan", underline=True, link=p.resolve().as_uri()))
            extra.append(f"  ({p})\n", style="dim")
        self._ultimo_texto = Text.assemble(self._ultimo_texto or Text(""), extra)
        self.query_one("#txt-resultados", Static).update(self._ultimo_texto)

    @work(thread=True)
    def _generar_graficos(self) -> None:
        if not self._resultado:
            return
        cfg, res = self.app.config, self._resultado
        r_min, r_max = cfg.radios_eff
        prefijo = f"{cfg.geometria.lower()}_{time.strftime('%Y%m%d_%H%M%S')}"
        t0 = time.perf_counter()
        try:
            resumen = gg.generar_suite_graficos(
                pos=res["pos"], rad=res["rad"], geometria=cfg.geometria, H=res["H"], s_pos=res["s_pos"],
                centro=res["centro"], R_agg=(cfg.R_agg if cfg.geometria == "Esfera" else None),
                M_base=cfg.M, periodic=tuple(cfg.periodico), phi_obj=cfg.phi_obj,
                alpha=(cfg.alpha if cfg.distribucion == "Polidisperso" else None),
                r_min=r_min, r_max=r_max, F=res["F"], carpeta_salida="figures", prefijo=prefijo,
            )
            archivos = sorted(Path("figures").glob(f"{prefijo}_*"))
            msg = f"Gráficos generados en figures/ ({time.perf_counter() - t0:.2f} s)"
            self.app.call_from_thread(self._graficos_listos, True, msg, resumen, archivos)
        except Exception as exc:
            self.app.call_from_thread(self._graficos_listos, False, f"Error al generar gráficos: {exc}", None, [])

    @on(Button.Pressed)
    def manejar_botones(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-nueva":
            self._resultado = None
            while len(self.app.screen_stack) > 2:
                self.app.pop_screen()
        elif event.button.id == "btn-salir":
            self.app.exit()
        elif event.button.id == "btn-export-dump":
            self._exportar_dump()
        elif event.button.id == "btn-graficos":
            self.query_one("#btn-graficos", Button).disabled = True
            self.query_one("#lbl-estado", Label).update("Generando gráficos diagnósticos...")
            self._generar_graficos()


class AgregadoTUI(App):
    TITLE = "Simulador de Medio Granular Polidisperso"
    SUB_TITLE = "Matriz H · Coordenadas s · Vista 3D y PDF"
    CSS_PATH = "tui.css"
    BINDINGS = [("q", "quit", "Salir")]

    def __init__(self) -> None:
        super().__init__()
        self.config = ConfigSimulacion()

    def on_mount(self) -> None:
        self.push_screen(PantallaGeometria())


if __name__ == "__main__":
    AgregadoTUI().run()
