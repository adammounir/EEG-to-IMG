"""Demo of the charter: the pipeline of Figure 1, animated (about 25 s).

Preview:             manim -ql scenes/pipeline_demo.py PipelineDemo
One file per step:   manim -qh --save_sections scenes/pipeline_demo.py PipelineDemo
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import (  # noqa: E402
    DOWN,
    LEFT,
    RIGHT,
    UP,
    AnimationGroup,
    Create,
    FadeIn,
    Group,
    GrowArrow,
    LaggedStart,
)

from style import (  # noqa: E402
    Block,
    C,
    Caption,
    Ease,
    EEGMatrix,
    EEGTraces,
    EmbeddingVector,
    FlowArrow,
    ImageCard,
    Size,
    Time,
    VideoScene,
    emphasize,
    enter,
    enter_group,
    flow,
    leave,
    place_title,
    swap,
    text,
    traces_to_matrix,
)

# Two lanes that meet in the loss: the brain on top, the image below.
TOP_LANE, BOTTOM_LANE = 1.25, -1.5
X_INPUT, X_MODEL, X_VECTOR, X_LOSS = -4.75, -0.75, 2.35, 5.2


class PipelineDemo(VideoScene):
    def construct(self) -> None:
        # ---------------------------------------------------------------- 1. inputs
        self.next_section("inputs")
        title = place_title(text("From brain signal to image", Size.SECTION, bold=True))
        caption = Caption(r"A person looks at a photo for 300 ms while we record their EEG.")

        image = ImageCard("mountain", size=2.6).move_to([-4.4, 0.3, 0])
        traces = EEGTraces(n_channels=8, width=6.2, height=3.3)
        traces.shift(np.array([2.1, 0.3, 0]) - traces.frame.get_center())

        self.play(enter(title, direction=RIGHT), enter(caption))
        self.play(enter(image), FadeIn(traces.decoration), run_time=Time.ENTER)
        self.play(LaggedStart(
            *[Create(curve, rate_func=Ease.LINEAR) for curve in traces.curves],
            lag_ratio=0.03, run_time=2 * Time.MOVE,
        ))
        self.wait(Time.HOLD)

        # ------------------------------------------------------------ 2. EEG matrix
        self.next_section("eeg_matrix")
        matrix = EEGMatrix(width=6.2, height=3.3)
        matrix.shift(traces.frame.get_center() - matrix.border.get_center())
        new = Caption(r"One trial is a matrix $\eeg{X}$: 64 electrodes, 120 time steps.")
        self.play(swap(caption, new), traces_to_matrix(traces, matrix))
        caption = new
        self.wait(Time.HOLD)

        # ---------------------------------------------------------------- 3. models
        self.next_section("models")
        # The inputs shrink and take their place at the start of each lane.
        heatmap = Group(matrix.image, matrix.border)
        self.play(
            leave(matrix.dims),
            heatmap.animate.scale_to_fit_width(3.2).move_to([X_INPUT, TOP_LANE, 0]),
            image.animate.scale_to_fit_width(1.7).move_to([X_INPUT, BOTTOM_LANE, 0]),
            run_time=Time.MOVE, rate_func=Ease.MOVE,
        )
        x_label = text(r"$\eeg{X}$, $64 \times 120$", Size.LABEL, C.muted)
        x_label.next_to(matrix.border, DOWN, buff=0.12)

        encoder = Block(r"Encoder $f_\theta$", "CNN or Transformer", "ours")
        encoder.shift([X_MODEL, TOP_LANE, 0] - encoder.box.get_center())
        dino = Block("DINOv2", "image model", "frozen")
        dino.shift([X_MODEL, BOTTOM_LANE, 0] - dino.box.get_center())
        eeg_in = FlowArrow(matrix.border, encoder, flow_color=C.eeg)
        image_in = FlowArrow(image.frame, dino, flow_color=C.image)
        new = Caption("We write and train the encoder. The image model is pretrained and frozen.")
        self.play(swap(caption, new), enter(x_label), enter_group(encoder, dino, direction=RIGHT))
        caption = new
        self.play(GrowArrow(eeg_in), GrowArrow(image_in), run_time=Time.ENTER)
        self.wait(Time.HOLD)

        # --------------------------------------------------------------- 4. vectors
        self.next_section("vectors")
        z = EmbeddingVector("z", color=C.eeg, n_cells=6, cell=0.19, seed=1)
        z.shift([X_VECTOR, TOP_LANE, 0] - z.strip.get_center())
        y = EmbeddingVector("y", color=C.image, n_cells=6, cell=0.19, seed=2)
        y.shift([X_VECTOR, BOTTOM_LANE, 0] - y.strip.get_center())
        z_out, y_out = (FlowArrow(encoder, z.strip, flow_color=C.eeg),
                        FlowArrow(dino, y.strip, flow_color=C.image))
        new = Caption(r"Both branches give a vector in the same space, $\mathbb{R}^{1536}$.")
        self.play(swap(caption, new), flow(eeg_in, image_in))
        caption = new
        self.play(emphasize(encoder), emphasize(dino))
        self.play(GrowArrow(z_out), GrowArrow(y_out), run_time=Time.FAST)
        self.play(flow(z_out, y_out), enter(z, y, direction=RIGHT))
        self.wait(Time.HOLD)

        # ------------------------------------------------------------------ 5. loss
        self.next_section("loss")
        loss = Block("Loss", "MSE or CLIP", "ours", (C.mse, C.clip), width=2.3)
        loss.shift([X_LOSS, (TOP_LANE + BOTTOM_LANE) / 2, 0] - loss.box.get_center())
        half = np.array([0.5, 0, 0])
        z_in = FlowArrow(z.strip.get_right(), loss.port(UP) - half, flow_color=C.eeg)
        y_in = FlowArrow(y.strip.get_right(), loss.port(DOWN) - half, flow_color=C.image)
        new = Caption(r"The loss pulls $\eeg{z}$ towards the vector $\img{y}$ of the image that was seen.")
        self.play(swap(caption, new), enter(loss, direction=LEFT))
        caption = new
        self.play(GrowArrow(z_in), GrowArrow(y_in), run_time=Time.FAST)
        self.play(flow(z_in, y_in))
        self.play(emphasize(loss))
        self.wait(Time.HOLD)

        # ------------------------------------------------------------------- 6. end
        self.next_section("outro")
        self.play(AnimationGroup(
            flow(eeg_in, image_in), flow(z_out, y_out), flow(z_in, y_in), lag_ratio=0.8,
        ))
        self.wait(Time.HOLD)
        self.play(leave(*self.mobjects))
