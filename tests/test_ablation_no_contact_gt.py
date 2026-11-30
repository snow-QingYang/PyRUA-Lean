"""Offline contracts for the RoboCasa `no_contact_gt` ablation branch."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

from pyrualean import TaskCard, api_reference, knowledge_text
from pyrualean.arms import ArmToolkit
from pyrualean.hosts.rpent_robocasa import disable_rldx_contact_gt
from pyrualean.play import build_prompt
from pyrualean.robocasa import RobocasaRobot, Skill
from tests.test_robocasa import FakeRobocasaBackend

REMOVED_CONTACT_FIELDS = ("grasped", "grasp_detected", "grasp_contact", "grasp_obj")


def test_skill_dataclass_and_summary_omit_contact_gt():
    names = {f.name for f in fields(Skill)}
    for removed in REMOVED_CONTACT_FIELDS:
        assert removed not in names
    assert {
        "status",
        "chunks_used",
        "steps_applied",
        "max_chunks",
        "held_apart",
        "gripper_q0",
        "peak_lift_m",
        "base_drift_m",
        "base_clip",
        "instruction",
        "terminated",
    } == names
    for removed in REMOVED_CONTACT_FIELDS:
        assert removed not in RobocasaRobot.SUMMARY_KEYS
    assert "held_apart" in RobocasaRobot.SUMMARY_KEYS


def test_skill_execution_and_rich_feedback_strip_contact_gt_while_keeping_progress(tmp_path):
    backend = FakeRobocasaBackend()
    robo = RobocasaRobot(backend)
    kit = ArmToolkit(robo, arm="cells", workspace=tmp_path / "ws")

    out = kit.execute_tool(
        "python", {"code": "s = robo.rldx_skill(); print(s.held_apart, s.peak_lift_m)"}
    )
    assert out.result["moved"] is True
    assert out.result["episode_done"] is True
    assert out.result["state"]["success"] is True
    assert out.result["state"]["task_progress"] == {"success": True, "joint_p": 0.9801}
    call_summary = out.result["primitive_calls"][-1]
    assert call_summary["status"] == "success"
    assert call_summary["held_apart"] is True
    for removed in REMOVED_CONTACT_FIELDS:
        assert removed not in call_summary

    # Retained capabilities: success_criteria and geometry tools
    assert "_check_success" in robo.success_criteria()
    assert robo.back_project_batch([[203, 60]]).valid_count == 1
    assert robo.query_world_map(0.75, 0.80).clusters


def test_disable_rldx_contact_gt_neutralizes_rldx_hook():
    rldx = SimpleNamespace(_grasp_contact=lambda: (True, "bowl_main"))
    toolkit = SimpleNamespace(_primitives=SimpleNamespace(_rldx=rldx))
    disable_rldx_contact_gt(toolkit)
    assert rldx._grasp_contact() == (False, None)


def test_prompt_api_and_knowledge_omit_contact_gt_tokens():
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
            for banned in ("grasp_contact", "grasp_obj", "grasp_detected", "grasped"):
                assert banned not in text
        # Task progress, live success, and geometry remain documented
        assert "task_progress" in ref and "success_criteria" in ref
        assert "back_project_batch" in ref and "query_world_map" in ref
        if primitives == "full":
            assert "held_apart" in ref
