# PyRUA-Lean RoboCasa365: `agent_check_success` Ablation

Branch `agent_check_success` aligns PyRUA-Lean's RoboCasa365 adapter with the
Harness-VLA / `RPent_agent_check_success` ablation (building on
`no_task_progress`).

## Scope & Alignment with `RPent_agent_check_success`

- **Removed live task feedback & predicates**:
  - `RobocasaRobot.done` raises `AttributeError` (`"done"` is in
    `RobocasaRobot.ABSENT_MEMBERS`, setting `ADAPTER.live_success == False`).
  - `State`, `Move`, `Pitch`, `Gripper`, `Grasp`, `Navigation`, `BaseMove`,
    and `Skill` omit `success`, `terminated`, and `task_progress`.
  - `RobocasaRobot._summary_dict()` and `RobocasaRobot._summary()` omit live
    `success`, `terminated`, and `task_progress`; `ArmToolkit` uses the
    `"final"` scoring contract (no `episode_done`, no
    `environment_terminated`, and updated `finish` tool description).
  - `RobocasaRobot.success_criteria()` is removed, `artifact("success_criteria.md")`
    raises `ToolError`, and `boot()` removes `success_criteria.md`.
  - `dump_card()` omits `task_progress`.
- **Disabled RLDX early stop with preserved predicate cadence**:
  - `boot()` calls `disable_rldx_early_stop(toolkit)` to wrap `rldx.env` in
    `_NoEarlyStopEnvProxy`. Every chunk still invokes `real_env.check_success()`
    at the original cadence for stateful bookkeeping while returning `False`
    to RLDX so the VLA does not stop early on native success.
- **Post-agent final-state scoring**:
  - `make_backend(toolkit)` returns `RobocasaAgentCheckSuccessBackend`.
  - `play.py` / `hosts/rpent_robocasa.py` invoke `backend.conclude()` only
    after the agent returns, evaluating `env.check_success()` once and storing
    `success_source = "env.check_success_after_planner"` plus
    `result["host"]["ablation"] = "agent_check_success"`. Native success no
    longer masks `call_budget` or `planner_error`.
- **Retained**: all 6 geometry tools and full VLA contact GT (`grasp_contact`,
  `grasp_obj`, `grasped`, `grasp_detected`).

## Validation

```bash
PYTHONPATH="$PWD/src" python -m pytest tests/ -q
```
