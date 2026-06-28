"""Manim scene for the field-solver bottleneck in kinetic simulation.

Render from the repository parent with, for example:

    PYTHONPATH=. manim -pqh kinetic_time_schemes/animations/landau_field_solver_bottleneck.py LandauFieldSolverBottleneck

The scene generates a short nonlinear Landau damping trajectory with the
repository's Vlasov-Poisson reference RK4 solver, then uses snapshots of
f(x, v), rho(x), and E(x) to stage the low-dimensional field-solver bottleneck.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as onp
from manim import (
    BLUE_C,
    BLUE_E,
    DOWN,
    GREEN_C,
    LEFT,
    ORANGE,
    RED_C,
    RIGHT,
    TEAL_A,
    UP,
    WHITE,
    YELLOW,
    Arrow,
    Circle,
    Create,
    FadeIn,
    FadeOut,
    GrowArrow,
    Group,
    ImageMobject,
    Line,
    MathTex,
    Rectangle,
    Scene,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
    VMobject,
    Write,
)


REPO_PACKAGE = Path(__file__).resolve().parents[1]
REPO_PARENT = REPO_PACKAGE.parent
if str(REPO_PARENT) not in sys.path:
    sys.path.insert(0, str(REPO_PARENT))

from kinetic_time_schemes.benchmarks.nonlinear_landau.frozen_spectrum import (  # noqa: E402
    density,
    full_rk4_step,
    initial_distribution,
    make_grid,
    poisson_field,
)


@dataclass(frozen=True)
class LandauFrame:
    time: float
    phase_space: onp.ndarray
    density: onp.ndarray
    electric_field: onp.ndarray


@dataclass(frozen=True)
class LandauData:
    x: onp.ndarray
    v: onp.ndarray
    frames: tuple[LandauFrame, ...]


def generate_landau_data(
    *,
    nx: int = 64,
    nv: int = 96,
    k_wave: float = 0.5,
    vmax: float = 6.0,
    alpha: float = 0.5,
    dt: float = 0.02,
    snapshot_times: tuple[float, ...] = (0.0, 0.6, 1.2, 1.8, 2.4),
) -> LandauData:
    """Generate a compact nonlinear Landau trajectory for animation frames."""
    grid = make_grid(nx, nv, k_wave, vmax)
    state = initial_distribution(grid, alpha)
    target_steps = {round(time / dt): time for time in snapshot_times}
    max_step = max(target_steps)
    frames: list[LandauFrame] = []
    time = 0.0

    for step in range(max_step + 1):
        if step in target_steps:
            efield, _charge = poisson_field(grid, state)
            frames.append(
                LandauFrame(
                    time=target_steps[step],
                    phase_space=onp.asarray(state, dtype=float),
                    density=onp.asarray(density(grid, state), dtype=float),
                    electric_field=onp.asarray(efield, dtype=float),
                )
            )
        if step == max_step:
            break
        state = full_rk4_step(grid, time, state, dt)
        time += dt

    return LandauData(
        x=onp.asarray(grid.x, dtype=float),
        v=onp.asarray(grid.v, dtype=float),
        frames=tuple(frames),
    )


def field_l2_values(data: LandauData) -> onp.ndarray:
    return onp.asarray(
        [math.sqrt(float(onp.mean(frame.electric_field**2))) for frame in data.frames]
    )


def phase_space_pixels(values: onp.ndarray) -> onp.ndarray:
    """Convert f(x, v) to a stable RGB image array for ImageMobject."""
    image = onp.flipud(values.T)
    low, high = onp.percentile(image, [2.0, 99.2])
    scaled = onp.clip((image - low) / max(high - low, 1.0e-14), 0.0, 1.0)
    red = 18 + 210 * scaled
    green = 38 + 155 * onp.sqrt(scaled)
    blue = 74 + 80 * (1.0 - scaled)
    return onp.dstack([red, green, blue]).astype(onp.uint8)


def sample_curve(
    samples: onp.ndarray,
    *,
    width: float,
    height: float,
    color,
    center=onp.array([0.0, 0.0, 0.0]),
) -> VMobject:
    centered = onp.asarray(samples, dtype=float)
    centered = centered - float(onp.mean(centered))
    scale = max(float(onp.max(onp.abs(centered))), 1.0e-14)
    points = []
    for index, value in enumerate(centered):
        x = -0.5 * width + width * index / max(centered.size - 1, 1)
        y = 0.5 * height * float(value) / scale
        points.append(center + onp.array([x, y, 0.0]))
    curve = VMobject(color=color, stroke_width=4)
    curve.set_points_smoothly(points)
    return curve


def framed_plot(
    label: str,
    curve: VMobject,
    *,
    width: float = 3.3,
    height: float = 1.25,
    color=WHITE,
    math_label: bool = False,
) -> VGroup:
    frame = Rectangle(width=width, height=height, color=color, stroke_width=1.4)
    x_axis = Line(frame.get_left(), frame.get_right(), color=color, stroke_opacity=0.45)
    if math_label:
        title = MathTex(label, font_size=28, color=color).next_to(frame, UP, buff=0.12)
    else:
        title = Text(label, font_size=24, color=color).next_to(frame, UP, buff=0.12)
    return VGroup(frame, x_axis, curve, title)


def make_phase_panel(frame: LandauFrame, *, width: float = 5.2) -> Group:
    image = ImageMobject(phase_space_pixels(frame.phase_space))
    image.set_width(width)
    border = SurroundingRectangle(image, color=WHITE, buff=0.0, stroke_width=1.5)
    x_label = Text("x", font_size=22, color=WHITE).next_to(border, DOWN, buff=0.1)
    v_label = Text("v", font_size=22, color=WHITE).next_to(border, LEFT, buff=0.12)
    title = MathTex(r"f(x,v,t)", font_size=28, color=WHITE)
    title.next_to(border, UP, buff=0.16)
    time = Text(f"t = {frame.time:.1f}", font_size=22, color=TEAL_A)
    time.next_to(title, RIGHT, buff=0.35)
    return Group(image, border, x_label, v_label, title, time)


def labeled_box(
    label: str,
    *,
    width: float,
    height: float,
    color,
    fill_color: str,
    font_size: int = 24,
    math_label: bool = False,
) -> VGroup:
    box = Rectangle(
        width=width,
        height=height,
        color=color,
        fill_color=fill_color,
        fill_opacity=0.75,
        stroke_width=2.0,
    )
    if math_label:
        text = MathTex(label, font_size=font_size, color=WHITE).move_to(box)
    else:
        text = Text(label, font_size=font_size, color=WHITE).move_to(box)
    return VGroup(box, text)


def arrow_between(start, end, *, color=WHITE, width: float = 3.0) -> Arrow:
    return Arrow(
        start,
        end,
        buff=0.08,
        color=color,
        stroke_width=width,
        max_tip_length_to_length_ratio=0.08,
    )


class LandauFieldSolverBottleneck(Scene):
    """First-act scene: phase-space richness collapses through field solve."""

    def construct(self) -> None:
        self.camera.background_color = "#101218"
        data = generate_landau_data()
        first = data.frames[0]
        last = data.frames[-1]

        title = Text(
            "Kinetic simulation: the field-solver bottleneck",
            font_size=34,
            color=WHITE,
        ).to_edge(UP)
        subtitle = Text(
            "high-dimensional phase space feeds a low-dimensional field channel",
            font_size=22,
            color=TEAL_A,
        ).next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(subtitle, shift=0.15 * DOWN), run_time=1.2)

        phase_panel = make_phase_panel(first).shift(0.2 * DOWN)
        self.play(FadeIn(phase_panel, shift=0.25 * UP), run_time=1.0)
        self.wait(0.35)

        current_panel = phase_panel
        for frame in data.frames[1:]:
            next_panel = make_phase_panel(frame).move_to(current_panel)
            self.play(Transform(current_panel, next_panel), run_time=0.65)

        richness = Text(
            "many x-v degrees of freedom",
            font_size=24,
            color=YELLOW,
        ).next_to(current_panel, DOWN, buff=0.28)
        self.play(FadeIn(richness), run_time=0.6)
        self.wait(0.4)

        self.play(
            current_panel.animate.scale(0.68).to_edge(LEFT).shift(0.3 * DOWN),
            FadeOut(title),
            FadeOut(subtitle),
            FadeOut(richness),
            run_time=1.0,
        )

        rho_curve = sample_curve(
            last.density,
            width=3.4,
            height=1.15,
            color=BLUE_C,
            center=onp.array([0.0, 0.0, 0.0]),
        )
        rho_plot = framed_plot(r"\rho(x)=\int f\,dv", rho_curve, color=BLUE_C, math_label=True)
        rho_plot.move_to(0.55 * RIGHT + 1.35 * UP)

        e_l2_curve = sample_curve(
            field_l2_values(data),
            width=3.0,
            height=0.85,
            color=ORANGE,
            center=onp.array([0.0, 0.0, 0.0]),
        )
        damping_plot = framed_plot(r"\|E\|(t)", e_l2_curve, width=3.0, height=0.9, color=ORANGE, math_label=True)
        damping_plot.move_to(0.55 * RIGHT + 0.1 * DOWN)

        projection_arrows = VGroup()
        for offset in (-1.05, -0.35, 0.35, 1.05):
            projection_arrows.add(
                Arrow(
                    current_panel.get_right() + offset * UP + 0.06 * RIGHT,
                    rho_plot.get_left() + 0.35 * offset * UP + 0.06 * LEFT,
                    buff=0.08,
                    color=BLUE_E,
                    stroke_width=3.0,
                    max_tip_length_to_length_ratio=0.08,
                )
            )
        moment_label = Text(
            "velocity moments project f(x,v) into x-only signals",
            font_size=20,
            color=WHITE,
        ).move_to(1.0 * RIGHT + 2.42 * UP)
        self.play(
            FadeIn(moment_label),
            *[GrowArrow(arrow) for arrow in projection_arrows],
            Create(rho_plot),
            Create(damping_plot),
            run_time=1.4,
        )
        self.wait(0.5)

        solver_body = Rectangle(
            width=1.7,
            height=2.25,
            color=RED_C,
            fill_color="#2a1316",
            fill_opacity=0.88,
            stroke_width=2.0,
        ).move_to(3.55 * RIGHT + 0.55 * UP)
        solver_title = Text("field solver", font_size=24, color=WHITE)
        solver_title.move_to(solver_body.get_top() + 0.32 * DOWN)
        solver_eq = VGroup(
            MathTex(r"-\partial_{xx}\phi=\rho", font_size=28, color=TEAL_A),
            MathTex(r"E=-\partial_x\phi", font_size=28, color=TEAL_A),
        ).arrange(DOWN, buff=0.18).move_to(solver_body.get_center() + 0.12 * DOWN)
        throat = Rectangle(
            width=0.42,
            height=2.48,
            color=YELLOW,
            fill_color="#6f2b1f",
            fill_opacity=0.75,
            stroke_width=2.0,
        ).move_to(solver_body.get_left() + 0.16 * RIGHT)
        input_arrow = Arrow(
            rho_plot.get_right() + 0.05 * RIGHT,
            solver_body.get_left() + 0.05 * LEFT,
            buff=0.08,
            color=BLUE_C,
            stroke_width=4.2,
        )
        bottleneck_note = Text(
            "narrow coupling channel",
            font_size=18,
            color=YELLOW,
        ).next_to(solver_body, UP, buff=0.14)
        self.play(
            GrowArrow(input_arrow),
            FadeIn(solver_body),
            FadeIn(throat),
            Write(solver_title),
            FadeIn(solver_eq),
            FadeIn(bottleneck_note),
            run_time=1.2,
        )
        self.wait(0.45)

        e_curve = sample_curve(
            last.electric_field,
            width=3.1,
            height=1.0,
            color=GREEN_C,
            center=onp.array([0.0, 0.0, 0.0]),
        )
        e_plot = framed_plot(r"E(x)", e_curve, width=3.1, height=1.05, color=GREEN_C, math_label=True)
        e_plot.move_to(0.55 * RIGHT + 1.42 * DOWN)
        output_arrow = Arrow(
            solver_body.get_bottom() + 0.2 * DOWN,
            e_plot.get_right() + 0.1 * RIGHT,
            buff=0.08,
            color=GREEN_C,
            stroke_width=4.0,
        )
        self.play(GrowArrow(output_arrow), Create(e_plot), run_time=1.0)

        broadcast = VGroup()
        for offset in (-0.9, -0.45, 0.0, 0.45, 0.9):
            broadcast.add(
                Arrow(
                    e_plot.get_left() + 0.25 * offset * UP,
                    current_panel.get_right() + offset * UP,
                    buff=0.08,
                    color=GREEN_C,
                    stroke_width=2.8,
                    max_tip_length_to_length_ratio=0.08,
                )
            )
        broadcast_label = Text(
            "the same x-field is broadcast across all velocity layers",
            font_size=22,
            color=WHITE,
        ).move_to(0.3 * RIGHT + 2.75 * DOWN)
        self.play(
            *[GrowArrow(arrow) for arrow in broadcast],
            FadeIn(broadcast_label),
            run_time=1.25,
        )
        self.wait(0.5)

        for pulse_radius, opacity in ((0.25, 0.9), (0.38, 0.55), (0.52, 0.25)):
            pulse = Circle(
                radius=pulse_radius,
                color=YELLOW,
                stroke_width=3,
                stroke_opacity=opacity,
            ).move_to(throat.get_center())
            self.play(Create(pulse), FadeOut(pulse), run_time=0.35)

        summary_box = Rectangle(
            width=6.8,
            height=0.92,
            color=WHITE,
            fill_color="#141923",
            fill_opacity=0.9,
            stroke_width=1.2,
        ).to_edge(DOWN, buff=0.22)
        summary = Text(
            "Nx Nv phase-space unknowns  ->  Nx field variables  ->  Nx Nv feedback",
            font_size=24,
            color=WHITE,
        ).move_to(summary_box)
        gate = Text(
            "high-dimensional dynamics through a low-dimensional gate",
            font_size=26,
            color=YELLOW,
        ).next_to(summary_box, UP, buff=0.18)
        self.play(FadeIn(summary_box), Write(summary), FadeIn(gate), run_time=1.0)
        self.wait(1.2)

        first_act = Group(
            current_panel,
            rho_plot,
            damping_plot,
            projection_arrows,
            moment_label,
            solver_body,
            throat,
            solver_title,
            solver_eq,
            input_arrow,
            bottleneck_note,
            e_plot,
            output_arrow,
            broadcast,
            broadcast_label,
            summary_box,
            summary,
            gate,
        )
        self.play(FadeOut(first_act), run_time=0.8)

        act_two_title = Text(
            "Our route around the bottleneck",
            font_size=36,
            color=WHITE,
        ).to_edge(UP)
        act_two_subtitle = Text(
            "do the expensive field solve once, then reconstruct stage fields from memory",
            font_size=22,
            color=TEAL_A,
        ).next_to(act_two_title, DOWN, buff=0.12)
        self.play(Write(act_two_title), FadeIn(act_two_subtitle), run_time=1.0)

        baseline_label = Text("standard full-stage RK", font_size=24, color=WHITE)
        baseline_label.move_to(2.15 * LEFT + 2.0 * UP)
        full_stage_boxes = VGroup()
        full_solver_boxes = VGroup()
        full_arrows = VGroup()
        for index, y in enumerate((1.15, 0.35, -0.45, -1.25), start=1):
            stage = labeled_box(
                rf"k_{index}",
                width=0.92,
                height=0.48,
                color=BLUE_C,
                fill_color="#10223a",
                font_size=26,
                math_label=True,
            ).move_to(4.65 * LEFT + y * UP)
            solver = labeled_box(
                "Poisson\nsolve",
                width=1.35,
                height=0.62,
                color=RED_C,
                fill_color="#351319",
                font_size=17,
            ).move_to(2.72 * LEFT + y * UP)
            full_stage_boxes.add(stage)
            full_solver_boxes.add(solver)
            full_arrows.add(arrow_between(stage.get_right(), solver.get_left(), color=RED_C, width=3.2))

        full_counter = Text(
            "4 full field solves per step",
            font_size=25,
            color=YELLOW,
        ).next_to(full_solver_boxes, DOWN, buff=0.35)
        full_heat = Text("expensive synchronization", font_size=20, color=RED_C)
        full_heat.next_to(full_counter, DOWN, buff=0.16)
        self.play(FadeIn(baseline_label), FadeIn(full_stage_boxes), run_time=0.7)
        self.play(*[GrowArrow(arrow) for arrow in full_arrows], FadeIn(full_solver_boxes), run_time=1.0)
        self.play(Write(full_counter), FadeIn(full_heat), run_time=0.7)
        self.wait(0.5)

        method_label = Text("history + Galerkin correction", font_size=24, color=WHITE)
        method_label.move_to(2.15 * RIGHT + 2.0 * UP)
        endpoint_solve = labeled_box(
            "endpoint\nPoisson",
            width=1.35,
            height=0.72,
            color=GREEN_C,
            fill_color="#14351f",
            font_size=18,
        ).move_to(0.55 * RIGHT + 1.15 * UP)
        memory = labeled_box(
            r"\{E_{n-3},\ldots,E_n\}",
            width=2.35,
            height=0.72,
            color=BLUE_C,
            fill_color="#10243a",
            font_size=26,
            math_label=True,
        ).move_to(2.55 * RIGHT + 1.15 * UP)
        predictor = labeled_box(
            "cubic\npredictor",
            width=1.65,
            height=0.72,
            color=BLUE_E,
            fill_color="#102338",
            font_size=18,
        ).move_to(4.55 * RIGHT + 0.2 * UP)
        basis = labeled_box(
            r"V_m=\mathrm{span}\{b_j\}",
            width=2.3,
            height=0.72,
            color=GREEN_C,
            fill_color="#102c1a",
            font_size=25,
            math_label=True,
        ).move_to(2.15 * RIGHT + 0.05 * DOWN)
        correction = labeled_box(
            "small\nGalerkin solve",
            width=1.8,
            height=0.78,
            color=GREEN_C,
            fill_color="#13321e",
            font_size=18,
        ).move_to(4.55 * RIGHT + 1.05 * DOWN)
        stage_field = labeled_box(
            r"E_i=\widehat E_i-\partial_x\delta\phi_i",
            width=3.35,
            height=0.72,
            color=TEAL_A,
            fill_color="#122b2d",
            font_size=25,
            math_label=True,
        ).move_to(2.9 * RIGHT + 2.0 * DOWN)

        method_arrows = VGroup(
            arrow_between(endpoint_solve.get_right(), memory.get_left(), color=GREEN_C),
            arrow_between(memory.get_right(), predictor.get_left(), color=BLUE_C),
            arrow_between(predictor.get_bottom(), stage_field.get_top() + 0.7 * RIGHT, color=BLUE_C),
            arrow_between(basis.get_right(), correction.get_left(), color=GREEN_C),
            arrow_between(correction.get_bottom(), stage_field.get_top() + 0.7 * RIGHT, color=GREEN_C),
        )
        residual_formula = Text(
            "minimize Poisson residual\ninside recycled subspace",
            font_size=16,
            color=WHITE,
            line_spacing=0.8,
        ).next_to(correction, DOWN, buff=0.12)
        method_counter = Text(
            "1 full solve + small subspace corrections",
            font_size=25,
            color=YELLOW,
        ).next_to(stage_field, DOWN, buff=0.32)

        self.play(FadeIn(method_label), FadeIn(endpoint_solve), run_time=0.6)
        self.play(GrowArrow(method_arrows[0]), FadeIn(memory), run_time=0.7)
        self.play(GrowArrow(method_arrows[1]), FadeIn(predictor), FadeIn(basis), run_time=0.8)
        self.play(
            GrowArrow(method_arrows[2]),
            GrowArrow(method_arrows[3]),
            FadeIn(correction),
            FadeIn(residual_formula),
            run_time=1.1,
        )
        self.play(
            GrowArrow(method_arrows[4]),
            FadeIn(stage_field),
            Write(method_counter),
            FadeOut(residual_formula),
            run_time=0.9,
        )
        self.wait(0.8)

        solve_comparison_box = VGroup(
            SurroundingRectangle(
                VGroup(full_counter, full_heat),
                color=YELLOW,
                buff=0.18,
                stroke_width=2.0,
            ),
            SurroundingRectangle(
                method_counter,
                color=YELLOW,
                buff=0.18,
                stroke_width=2.0,
            ),
        )
        payoff = Text(
            "stage feedback stays coupled, but the expensive solver is no longer the stage bottleneck",
            font_size=23,
            color=WHITE,
        ).to_edge(DOWN, buff=0.35)
        self.play(Create(solve_comparison_box), FadeIn(payoff), run_time=0.9)
        self.wait(1.2)
