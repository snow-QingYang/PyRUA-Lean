"""Offline contracts for the RoboCasa `no_geometry_tools` ablation branch."""

from __future__ import annotations

import re

import pytest

from pyrualean import TaskCard, ToolError, api_reference, knowledge_text
from pyrualean.arms import ArmToolkit
from pyrualean.play import build_prompt
from pyrualean.robocasa import RobocasaRobot
from tests.test_robocasa import FakeRobocasaBackend

REMOVED_GEOMETRY_METHODS = (
    "back_project_batch",
    "query_world_map",
    "world_map",
    "depth",
    "floor_overlay",
    "camera_meta",
)
GEOMETRY_TOKENS = re.compile(
    r"back_project_batch|query_world_map|world_map|floor_overlay|camera_meta|back_project",
    re.IGNORECASE,
)


def test_geometry_methods_are_absent_and_blocked(tmp_path):
    backend = FakeRobocasaBackend()
    robo = RobocasaRobot(backend)
    for name in REMOVED_GEOMETRY_METHODS:
        assert not hasattr(robo, name), name
        with pytest.raises(AttributeError):
            getattr(robo, name)

    for artifact in (
        "agentview_world.npz",
        "wrist_world.npz",
        "navview_world.npz",
        "agentview_depth.npz",
        "wrist_depth.npz",
        "navview_floor.png",
        "agentview_metadata.json",
        "wrist_metadata.json",
    ):
        with pytest.raises(ToolError, match="no_geometry_tools"):
            robo.artifact(artifact)
    assert not any(call[0] in ("back_project_batch", "query_world_map") for call in backend.calls)

    # RGB images and non-geometry artifacts still work
    pytest.importorskip("PIL")
    assert robo.image("agentview").shape == (256, 256, 3)
    assert robo.image("wrist").shape == (256, 256, 3)
    assert robo.image("navview").shape == (256, 256, 3)
    assert robo.artifact("agentview.png")
    assert "_check_success" in robo.success_criteria()

    kit = ArmToolkit(robo, arm="cells", workspace=tmp_path / "ws")
    out = kit.execute_tool("python", {"code": "s = robo.rldx_skill()"})
    assert out.result["moved"] is True and out.result["episode_done"] is True
    assert out.result["state"]["task_progress"] == {"success": True, "joint_p": 0.9801}


def test_prompt_api_and_knowledge_omit_geometry_tools():
    card = TaskCard(
        robot="robocasa",
        suite="target",
        task="OpenDrawer",
        seed=1,
        task_language="Open the left drawer.",
        object_names=[],
    )
    for primitives in ("full", "no-vla"):
        ref = api_reference(RobocasaRobot, primitives=primitives)
        know = knowledge_text("robocasa", primitives=primitives)
        prompt = build_prompt(
            "cells", card, budget_s=7200, max_programs=None, primitives=primitives
        )
        for text in (ref, know, prompt):
            assert not GEOMETRY_TOKENS.search(text), GEOMETRY_TOKENS.findall(text)
            assert ".depth(" not in text and "robo.depth" not in text
            assert "BackProjection" not in text and "HeightQuery" not in text
        # Success, task_progress, success_criteria, and contact GT (full) remain documented
        assert "task_progress" in ref and "success_criteria" in ref
        if primitives == "full":
            assert "grasp_contact" in ref
