"""Interactive Plotly 3D visualization for multi-agent swarm trajectories."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import plotly.graph_objects as go

from src.emotions.occ_model import EMOTION_COLORS, EMOTION_NAMES


def _coords_to_xyz(coords: List[tuple[int, int, int]]) -> tuple[List[int], List[int], List[int]]:
    if not coords:
        return [], [], []
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    return xs, ys, zs


def build_swarm_3d_figure(
    trajectory: List[Dict[str, Any]],
    frame_index: int = 0,
    title: str = "EMOTISWARM-ML 3D Swarm Simulation",
    include_animation_controls: bool = True,
    height: int = 620,
) -> go.Figure:
    """Create a 3D Plotly figure at frame_index with optional Play/Pause/Slider animation."""
    if not trajectory:
        fig = go.Figure()
        fig.update_layout(title="No trajectory frames available", template="plotly_dark", height=height)
        return fig

    idx = max(0, min(frame_index, len(trajectory) - 1))
    frame = trajectory[idx]
    gx, gy, gz = frame["grid_size"]

    def _traces_for_step(step_idx: int) -> List[go.Scatter3d]:
        f = trajectory[step_idx]
        traces: List[go.Scatter3d] = []

        # Static obstacles
        sx, sy, sz = _coords_to_xyz(f.get("static_obstacles", []))
        traces.append(
            go.Scatter3d(
                x=sx,
                y=sy,
                z=sz,
                mode="markers",
                name="Static Obstacles",
                marker=dict(size=6, color="#64748B", symbol="square", opacity=0.75),
                hovertemplate="Static Obstacle (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

        # Dynamic obstacles
        dx, dy, dz = _coords_to_xyz(f.get("dynamic_obstacles", []))
        traces.append(
            go.Scatter3d(
                x=dx,
                y=dy,
                z=dz,
                mode="markers",
                name="Dynamic Obstacles",
                marker=dict(size=7, color="#F97316", symbol="square", opacity=0.95),
                hovertemplate="Dynamic Obstacle (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

        # Danger zones
        dz_x, dz_y, dz_z = _coords_to_xyz(f.get("danger_zones", []))
        traces.append(
            go.Scatter3d(
                x=dz_x,
                y=dz_y,
                z=dz_z,
                mode="markers",
                name="Danger Zones",
                marker=dict(size=5.5, color="#DC2626", symbol="x", opacity=0.55),
                hovertemplate="Danger Zone (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

        # Safe regions
        sr_x, sr_y, sr_z = _coords_to_xyz(f.get("safe_regions", []))
        traces.append(
            go.Scatter3d(
                x=sr_x,
                y=sr_y,
                z=sr_z,
                mode="markers",
                name="Safe Regions",
                marker=dict(size=5, color="#14B8A6", symbol="circle-open", opacity=0.65),
                hovertemplate="Safe Region (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

        # Start positions
        starts = list(f.get("starts", {}).values())
        st_x, st_y, st_z = _coords_to_xyz(starts)
        traces.append(
            go.Scatter3d(
                x=st_x,
                y=st_y,
                z=st_z,
                mode="markers",
                name="Start Positions",
                marker=dict(size=6, color="#93C5FD", symbol="diamond-open", opacity=0.85),
                hovertemplate="Start (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

        # Goal positions
        goals_dict = f.get("goals", {})
        g_coords = list(goals_dict.values())
        g_labels = [f"G{aid}" for aid in goals_dict.keys()]
        gl_x, gl_y, gl_z = _coords_to_xyz(g_coords)
        traces.append(
            go.Scatter3d(
                x=gl_x,
                y=gl_y,
                z=gl_z,
                mode="markers+text",
                name="Goal Positions",
                text=g_labels,
                textposition="top center",
                textfont=dict(size=10, color="#86EFAC"),
                marker=dict(size=7.5, color="#10B981", symbol="diamond", opacity=0.95),
                hovertemplate="Goal %{text} (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

        # Agent movement paths up to step_idx
        agent_ids = sorted(f.get("agents", {}).keys())
        for aid in agent_ids:
            path_pts = [trajectory[k]["agents"][aid]["position"] for k in range(step_idx + 1)]
            px, py, pz = _coords_to_xyz(path_pts)
            dom_emo = f["agents"][aid]["dominant_emotion"]
            traces.append(
                go.Scatter3d(
                    x=px,
                    y=py,
                    z=pz,
                    mode="lines",
                    name=f"Path A{aid}",
                    showlegend=(aid == agent_ids[0]),
                    line=dict(color=EMOTION_COLORS.get(dom_emo, "#3B82F6"), width=3),
                    opacity=0.65,
                    hoverinfo="skip",
                )
            )

        # Agent markers grouped by emotion color so legend shows all 5 emotion states cleanly
        agents_data = f.get("agents", {})
        for emo_name in EMOTION_NAMES:
            ax: List[int] = []
            ay: List[int] = []
            az: List[int] = []
            texts: List[str] = []
            hovers: List[str] = []
            for aid in agent_ids:
                info = agents_data[aid]
                if info["dominant_emotion"] == emo_name:
                    pos = info["position"]
                    ax.append(pos[0])
                    ay.append(pos[1])
                    az.append(pos[2])
                    status_tag = " [GOAL]" if info["done"] else ""
                    texts.append(f"A{aid}{status_tag}")
                    hovers.append(
                        f"Agent {aid}<br>"
                        f"Pos: {pos}<br>"
                        f"Emotion: {info['blend_label']}<br>"
                        f"Cum. Ext. Reward: {info['cumulative_external_reward']:.1f}"
                    )
            traces.append(
                go.Scatter3d(
                    x=ax,
                    y=ay,
                    z=az,
                    mode="markers+text",
                    name=f"Emotion: {emo_name.capitalize()}",
                    text=texts,
                    textposition="top center",
                    textfont=dict(size=11, color="#F8FAFC"),
                    marker=dict(
                        size=10,
                        color=EMOTION_COLORS[emo_name],
                        line=dict(color="#0F172A", width=1.5),
                    ),
                    hovertext=hovers,
                    hoverinfo="text",
                )
            )
        return traces

    fig = go.Figure(data=_traces_for_step(idx))

    layout_kwargs: Dict[str, Any] = {
        "title": f"{title} — Step {frame['step']}/{trajectory[-1]['step']}",
        "template": "plotly_dark",
        "height": height,
        "margin": dict(l=10, r=10, t=55, b=10),
        "paper_bgcolor": "#0B1120",
        "legend": dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(15, 23, 42, 0.78)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(size=11),
        ),
        "scene": dict(
            xaxis=dict(title="X", range=[-0.5, gx - 0.5], dtick=1, gridcolor="#1E293B"),
            yaxis=dict(title="Y", range=[-0.5, gy - 0.5], dtick=1, gridcolor="#1E293B"),
            zaxis=dict(title="Z", range=[-0.5, gz - 0.5], dtick=1, gridcolor="#1E293B"),
            bgcolor="#0F172A",
            aspectmode="cube",
        ),
    }

    if include_animation_controls and len(trajectory) > 1:
        frames = [
            go.Frame(data=_traces_for_step(k), name=str(k))
            for k in range(len(trajectory))
        ]
        fig.frames = frames
        layout_kwargs["updatemenus"] = [
            dict(
                type="buttons",
                direction="left",
                x=0.5,
                y=0.02,
                xanchor="center",
                showactive=False,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 260, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                ],
            )
        ]
        layout_kwargs["sliders"] = [
            dict(
                active=idx,
                yanchor="top",
                xanchor="left",
                currentvalue=dict(prefix="Step: ", visible=True, xanchor="right"),
                pad=dict(b=10, t=40),
                len=0.88,
                x=0.06,
                steps=[
                    dict(
                        method="animate",
                        args=[
                            [str(k)],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                        label=str(trajectory[k]["step"]),
                    )
                    for k in range(len(trajectory))
                ],
            )
        ]

    fig.update_layout(**layout_kwargs)
    return fig
