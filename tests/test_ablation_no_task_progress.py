"""Offline contracts for the RoboCasa `no_task_progress` ablation branch."""

from __future__ import annotations

from dataclasses import fields

import pytest

from pyrualean import EpisodeFinished, TaskCard, ToolError, api_reference, knowledge_text
from pyrualean.arms import ArmToolkit
from pyrualean.hosts import rpent_robocasa as host
from pyrualean.play import build_prompt
from pyrualean.robocasa import RobocasaRobot, State
from tests.test_robocasa import FakeRobocasaBackend, _FakeToolkit


def test_state_summary_and_dump_card_omit_task_progress(tmp_path):
    assert "task_progress" not in {f.name for f in fields(State)}
    backend = FakeRobocasaBackend()
    robo = RobocasaRobot(backend)
    state = robo.state()
    assert not hasattr(state, "task_progress")
    assert "task_progress" not in robo._summary_dict()

    kit = ArmToolkit(robo, arm="cells", workspace=tmp_path / "ws")
    moved = kit.execute_tool("python", {"code": "robo.move_to([1.30, -0.60, 1.10])"})
    assert "task_progress" not in moved.result["state"]
    assert "task_progress" not in moved.result["primitive_calls"][0]
    assert moved.result["episode_done"] is False

    card_dir = tmp_path / "card_out"
    card_dir.mkdir()
    toolkit = _FakeToolkit(backend, tmp_path / "artifacts")
    card = host.dump_card(toolkit, host.Cell("target", "OpenDrawer", 1), card_dir)
    assert not any("task_progress" in k for k in card.facts)
    assert "task_progress" not in card.render()


def test_success_criteria_removed_and_artifact_blocked():
    backend = FakeRobocasaBackend()
    robo = RobocasaRobot(backend)
    assert not hasattr(robo, "success_criteria")
    with pytest.raises(ToolError, match="success_criteria.md"):
        robo.artifact("success_criteria.md", step=None)
    assert not any(call[0] == "artifact" for call in backend.calls)


def test_live_success_contact_gt_and_geometry_tools_remain_intact():
    backend = FakeRobocasaBackend()
    robo = RobocasaRobot(backend)
    assert robo.back_project_batch([[203, 60]]).valid_count == 1
    assert robo.query_world_map(0.75, 0.80).clusters

    skill = robo.rldx_skill()
    assert skill.status == "success"
    assert skill.terminated is True
    assert skill.grasp_detected is True
    assert skill.held_apart is True
    assert robo.done is True
    assert robo.state().success is True
    with pytest.raises(EpisodeFinished, match="terminated"):
        robo.set_gripper(1.0)


def test_prompt_api_and_knowledge_omit_task_progress_and_criteria():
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
            assert "task_progress" not in text
            assert "success_criteria" not in text
        # Live success, contact GT (full), and geometry tools remain documented
        assert "robo.done" in ref
        assert "back_project_batch" in ref and "query_world_map" in ref
        if primitives == "full":
            assert "grasp_contact" in ref
