# robotwin-skills

Curated GaP skill registry for RoboTwin (WBCD-2026 packing, two 6-DoF ARX-X5 arms).
Used as the *only* registry for RoboDojo / RoboTwin (`GAP_SKILLS_PATH=<repo>/robotwin-skills`; the RoboDojo
adapter and `gap_alpha/jobs/episode_robodojo.sh` set it) so the codegen agent only sees bundles this platform
can run. LIBERO (7-DoF Franka) uses the full open-robot-skills registry, cuRobo bundle included.

Platform facts that drive the selection:
- motion is planned inside the simulator by the robotwin connector
  (`robot.go_to_pose`, `robot.go_to_pose_cartesian`); the Franka-configured
  `curobo` tool bundle is not deployed, and there is no `motion.*`, `cable.*`,
  `robot.solve_ik`, `sim.clearance`, `sim.get_object_obb`;
- the connector provides `robot.describe_arm/gripper/workspace`,
  `robot.grasp_frame`, `robot.wait_steps`, `sim.get_object_pose`.

Contents
- `skills/grasping-direct-ik` — upstream copy minus the optional `curobo.plan_to_pose`
  leg (upstream lists that tool, so `gap check` blocks the skill without curobo).
- `skills/transporting-objects` — upstream copy whose straight-Z descend and
  fallback go through the connector (`robot.go_to_pose_cartesian` / `robot.go_to_pose`)
  instead of `curobo.plan_directed_linear` / `curobo.plan_to_pose`;
  the curobo-only `waypoint_move_carve` node is removed.
- every other entry is a symlink into `../open-robot-skills` (perception,
  verification, feature grasps; tool bundles geometry / vlm / grounding-dino / sam3).
