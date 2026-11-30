# PyRUA-Lean RoboCasa365: `no_task_progress` Ablation

Branch `no_task_progress` aligns PyRUA-Lean's RoboCasa365 adapter with the
Harness-VLA / `RPent_no_task_progress` ablation.

## Scope & Alignment with `RPent_no_task_progress`

- **Removed**:
  - `State.task_progress` and all `task_progress` fields in
    `RobocasaRobot._summary_dict()`, `RobocasaRobot._summary()`,
    `ArmToolkit._feedback()`, and `dump_card().facts`.
  - `RobocasaRobot.success_criteria()` and access to `success_criteria.md`
    via `artifact()` (raises `ToolError`). `boot()` also removes any
    generated `success_criteria.md` from `out_dir`.
  - All `task_progress` / `success_criteria` mentions in the API reference
    and `knowledge/robocasa*.md`.
- **Retained**:
  - `state().success`, `state().terminated`, `robo.done`,
    `EpisodeFinished("terminated")`, RLDX native-success early stopping
    (`status == "success"`), full VLA contact GT (`grasp_contact`,
    `grasp_obj`, `grasped`, `grasp_detected`), and all 6 geometry tools.
- **Host metadata**: `result.json["host"]["ablation"] == "no_task_progress"`.

## Validation

```bash
PYTHONPATH="$PWD/src" python -m pytest tests/ -q
```
