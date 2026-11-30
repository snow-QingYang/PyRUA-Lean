# PyRUA-Lean RoboCasa365: `no_contact_gt` Ablation

Branch `no_contact_gt` aligns PyRUA-Lean's RoboCasa365 adapter with the
Harness-VLA / `RPent_no_contact_gt` ablation.

## Scope & Alignment with `RPent_no_contact_gt`

- **Removed**: explicit VLA object-contact GT fields (`grasp_contact`,
  `grasp_obj`, `grasped`, `grasp_detected`) are removed from `Skill`,
  `RobocasaRobot.SUMMARY_KEYS`, `RobocasaRobot._skill`, the API reference, and
  `knowledge/robocasa*.md`.
- **Host hook**: `boot()` calls `disable_rldx_contact_gt(toolkit)` to
  neutralize `rldx._grasp_contact` on RPent's `RLDXSkill` so live RLDX calls do
  not query simulator object contact.
- **Retained**: command + finger-width heuristic `held_apart`, `gripper_q0`,
  `peak_lift_m`, `base_drift_m`, `base_clip`, execution `status`, full
  `task_progress` (including contact-derived fields), `state().success`,
  `robo.done`, `EpisodeFinished("terminated")`, RLDX native-success early
  stopping, `success_criteria()`, all 6 geometry tools, and empty external
  memory.
- **Host metadata**: `result.json["host"]["ablation"] == "no_contact_gt"`.

## Validation

```bash
PYTHONPATH="$PWD/src" python -m pytest tests/ -q
```
