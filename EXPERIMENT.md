# PyRUA-Lean RoboCasa365: `no_geometry_tools` Ablation

Branch `no_geometry_tools` aligns PyRUA-Lean's RoboCasa365 adapter with the
Harness-VLA / `RPent_no_geometry_tools` ablation under PyRUA-Lean's code-arm
interface.

## Scope & Alignment with `RPent_no_geometry_tools`

- **Removed geometry APIs** (all 6 depth / 3D geometry interfaces):
  `back_project_batch`, `query_world_map`, `world_map`, `depth`,
  `floor_overlay`, `camera_meta` (along with `BackProjection`, `Point`,
  `HeightQuery`, `Cluster` result dataclasses). Accessing `robo.world_map`
  or any of the removed methods raises `AttributeError`, and `world_map` is
  listed in `RobocasaRobot.ABSENT_MEMBERS`.
- **Blocked geometry artifacts**: `RobocasaRobot.artifact()` rejects
  `navview_floor.png`, `*_world.npz`, `*_depth.npz`, and `*_metadata.json`
  with `ToolError`, while still serving RGB camera PNGs (`agentview.png`,
  `navview.png`, `wrist.png`) and `success_criteria.md`.
- **Prompt & knowledge**: API reference and `knowledge/robocasa*.md` omit
  all 3D geometry tools and guide the agent to use RGB images and
  proprioception instead.
- **Retained**: RGB `image()` and `show()`, proprioceptive `state()`,
  `task_progress`, `state().success`, `robo.done`, `EpisodeFinished("terminated")`,
  `success_criteria()`, full VLA contact GT (`grasp_contact`, `grasp_obj`,
  `grasped`, `grasp_detected`), RLDX native-success early stopping, and all
  motion primitives.
- **Host metadata**: `result.json["host"]["ablation"] == "no_geometry_tools"`.

## Validation

```bash
PYTHONPATH="$PWD/src" python -m pytest tests/ -q
```
