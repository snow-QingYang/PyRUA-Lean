"""Offline contracts for the RoboCasa `agent_check_success` ablation branch."""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import pytest

from pyrualean import TaskCard, ToolError, api_reference, get_adapter, knowledge_text, play
from pyrualean.arms import ArmToolkit
from pyrualean.hosts import rpent_robocasa as host
from pyrualean.play import build_prompt, play_episode
from pyrualean.robocasa import (
    BaseMove,
    Grasp,
    Gripper,
    Move,
    Navigation,
    Pitch,
    RobocasaRobot,
    Skill,
    State,
)
from tests.test_robocasa import FakeRobocasaBackend, _FakeToolkit


def test_adapter_live_success_disabled_and_result_types_clean():
    adapter = get_adapter("robocasa")
    assert adapter.live_success is False
    assert "done" in RobocasaRobot.ABSENT_MEMBERS
    for cls in (State, Move, Pitch, Gripper, Grasp, Navigation, BaseMove, Skill):
        names = {f.name for f in fields(cls)}
        assert "success" not in names, cls
        assert "terminated" not in names, cls
        assert "task_progress" not in names, cls


def test_no_live_success_criteria_or_episode_stop(tmp_path):
    backend = FakeRobocasaBackend()
    robo = RobocasaRobot(backend)
    assert not hasattr(robo, "done")
    with pytest.raises(AttributeError):
        _ = robo.done
    assert not hasattr(robo, "success_criteria")
    with pytest.raises(ToolError, match="success_criteria.md"):
        robo.artifact("success_criteria.md", step=None)

    kit = ArmToolkit(robo, arm="cells", workspace=tmp_path / "ws")
    finish_spec = next(t for t in kit.get_tools_spec() if t["name"] == "finish")
    assert "terminated=true" not in finish_spec["description"]

    out = kit.execute_tool("python", {"code": "s = robo.rldx_skill(); print(s.status)"})
    assert backend.solved() is True
    assert "success" not in out.result["state"]
    assert "task_progress" not in out.result["state"]
    assert "episode_done" not in out.result
    assert out.result["primitive_calls"][-1]["status"] == "cap"
    assert out.result["primitive_calls"][-1]["grasp_detected"] is True

    # Agent continues acting freely even after backend predicate fired
    cont = kit.execute_tool(
        "python", {"code": "m = robo.move_to([1.0, -0.9, 0.9]); print(m.reached)"}
    )
    assert cont.result["stdout"].strip() == "True"
    assert "episode_finished" not in cont.result

    fin = kit.execute_tool("finish", {"status": "success", "summary": "done"})
    assert "environment_terminated" not in fin.result

    card_dir = tmp_path / "card_out"
    card_dir.mkdir()
    card = host.dump_card(
        _FakeToolkit(backend, tmp_path / "artifacts"),
        host.Cell("target", "OpenDrawer", 1),
        card_dir,
    )
    assert not any("task_progress" in k for k in card.facts)


def test_no_early_stop_proxy_keeps_cadence_and_post_hoc_backend_scores_final_state():
    class _FakeEnv:
        def __init__(self) -> None:
            self.calls = 0
            self.value = False

        def check_success(self) -> bool:
            self.calls += 1
            return self.value

    real_env = _FakeEnv()
    rldx = SimpleNamespace(env=real_env)
    toolkit = SimpleNamespace(
        _primitives=SimpleNamespace(env=real_env, _rldx=rldx), solved=lambda: False
    )
    host.disable_rldx_early_stop(toolkit)

    # Emulate 5 RLDX chunks where native success flips True on chunk 2, then back to False
    statuses = []
    for i in range(5):
        if i == 1:
            real_env.value = True
        if i == 4:
            real_env.value = False
        statuses.append(rldx.env.check_success())
    assert real_env.calls == 5
    assert statuses == [False, False, False, False, False]

    # Case 1: final state is False even though it succeeded mid-episode
    backend = host.make_backend(toolkit)
    backend.conclude()
    assert real_env.calls == 6
    assert backend.solved() is False

    # Case 2: final state is True when episode ends in a solved state
    real_env.value = True
    backend2 = host.make_backend(toolkit)
    backend2.conclude()
    assert backend2.solved() is True


def test_play_episode_records_success_source_and_does_not_mask_budget(tmp_path, monkeypatch):
    class _SolvedToolkit:
        def execute_tool(self, name, kwargs):
            return SimpleNamespace(
                result={
                    "step": 0,
                    "task_language": "Open the left drawer.",
                    "state": {
                        "robot0_eef_pos": [1.0, 0.0, 1.0],
                        "robot0_eef_quat": [1.0, 0.0, 0.0, 0.0],
                        "robot0_gripper_qpos": [0.02, -0.02],
                        "robot0_base_pos": [1.0, -0.5, 0.7],
                        "robot0_base_quat": [0.0, 0.0, 0.7071, 0.7071],
                    },
                }
            )

        def cancel_active_and_wait(self):
            pass

        def close(self):
            pass

        def solved(self):
            return True

    def fake_run_openai(*args, **kwargs):
        return {"status": "completed", "returncode": 0, "tool_calls": {"python": 1}}

    monkeypatch.setattr(play, "run_openai_agent", fake_run_openai)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    card = TaskCard(
        robot="robocasa",
        suite="target",
        task="OpenDrawer",
        seed=1,
        task_language="Open the left drawer.",
        object_names=[],
    )
    adapter = SimpleNamespace(
        name="robocasa",
        robot_cls=RobocasaRobot,
        knowledge="robocasa",
        blurb="a mobile-base PandaOmron robot in the RoboCasa365 kitchen benchmark",
        guides_subdir="",
        guide_names=(),
        show_examples="`robo.show('agentview')`",
        services="a frozen RLDX-1 VLA",
        services_novla="",
        live_success=False,
        host_module=lambda: SimpleNamespace(
            boot=lambda *a, **kw: (_SolvedToolkit(), []),
            dump_card=lambda *a, **kw: card,
            make_backend=host.make_backend,
        ),
    )
    monkeypatch.setattr(play, "get_adapter", lambda name: adapter)
    cell = SimpleNamespace(
        suite="target", task="OpenDrawer", seed=1, max_episode_steps=10000, cuda_device=0
    )
    res = play_episode(
        cell,
        tmp_path / "run",
        arm="cells",
        model="m",
        runtime="openai",
        base_url="http://127.0.0.1:1/v1",
    )
    assert res["host"]["ablation"] == "agent_check_success"
    assert res["success_source"] == "env.check_success_after_planner"
    assert res["environment_success"] is True


def test_prompt_uses_final_scoring_contract_and_keeps_geometry_and_contact():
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
        assert "Success is judged by the benchmark from the final scene" in prompt
        for text in (ref, know, prompt):
            assert "task_progress" not in text
            assert "success_criteria" not in text
            assert "robo.done" not in text
        assert "back_project_batch" in ref and "query_world_map" in ref
        if primitives == "full":
            assert "grasp_contact" in ref
