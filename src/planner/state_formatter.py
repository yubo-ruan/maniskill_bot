"""Format environment state as text for LLM planner."""

from typing import Any, Dict, Set
import numpy as np


def format_state(state: Dict[str, Any]) -> str:
    """Convert environment state to LLM-readable text.

    Args:
        state: Dictionary with:
            - objects: {obj_id: {position: [x,y,z], ...}}
            - predicates: set of predicate strings
            - robot_state: "handempty" or "holding(X)"

    Returns:
        Formatted string for LLM prompt
    """
    lines = ["Current State:", ""]

    # Objects and positions
    objects = state.get("objects", {})
    if objects:
        lines.append("Objects in scene:")
        for obj_id, info in sorted(objects.items()):
            if isinstance(info, dict):
                pos = info.get("position", [0, 0, 0])
            else:
                pos = list(info)[:3] if len(info) >= 3 else [0, 0, 0]

            lines.append(f"  - {obj_id}: position ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        lines.append("")

    # Current predicates
    predicates = state.get("predicates", set())
    if predicates:
        lines.append("Current predicates (what is true now):")
        for pred in sorted(predicates):
            lines.append(f"  - {pred}")
        lines.append("")

    # Robot state
    robot_state = state.get("robot_state", "handempty")
    lines.append(f"Robot state: {robot_state}")

    # TCP position if available
    tcp_pos = state.get("tcp_position")
    if tcp_pos is not None:
        lines.append(f"Robot TCP position: ({tcp_pos[0]:.3f}, {tcp_pos[1]:.3f}, {tcp_pos[2]:.3f})")

    return "\n".join(lines)


def build_state_from_env(env, obs: Dict[str, Any] = None) -> Dict[str, Any]:
    """Build state dictionary from ManiSkill3 environment.

    Args:
        env: ManiSkill3 environment
        obs: Optional observation dict

    Returns:
        State dictionary with objects, predicates, robot_state
    """
    state = {
        "objects": {},
        "predicates": set(),
        "robot_state": "handempty",
        "tcp_position": None,
    }

    try:
        # Get robot TCP position
        if hasattr(env, "agent"):
            agent = env.agent
            if hasattr(agent, "tcp"):
                tcp = agent.tcp
                if hasattr(tcp, "pose"):
                    tcp_pos = tcp.pose.p
                    if hasattr(tcp_pos, "cpu"):
                        tcp_pos = tcp_pos.cpu().numpy()
                    state["tcp_position"] = list(tcp_pos.flatten()[:3])

        # Get objects from scene
        # ManiSkill3 stores actors in the scene
        if hasattr(env, "scene"):
            scene = env.scene
            # Try to get actors/objects
            if hasattr(scene, "actors"):
                for name, actor in scene.actors.items():
                    if any(skip in name.lower() for skip in ["robot", "ground", "floor", "table_base"]):
                        continue
                    try:
                        pos = actor.pose.p
                        if hasattr(pos, "cpu"):
                            pos = pos.cpu().numpy()
                        state["objects"][name] = {
                            "position": list(pos.flatten()[:3]),
                        }
                    except Exception:
                        pass

        # Try to get object info from unwrapped env
        unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env

        # Common ManiSkill object attributes
        if hasattr(unwrapped, "obj"):
            obj = unwrapped.obj
            if hasattr(obj, "pose"):
                pos = obj.pose.p
                if hasattr(pos, "cpu"):
                    pos = pos.cpu().numpy()
                state["objects"]["target_object"] = {
                    "position": list(pos.flatten()[:3]),
                }

        if hasattr(unwrapped, "cube"):
            cube = unwrapped.cube
            if hasattr(cube, "pose"):
                pos = cube.pose.p
                if hasattr(pos, "cpu"):
                    pos = pos.cpu().numpy()
                state["objects"]["cube"] = {
                    "position": list(pos.flatten()[:3]),
                }

        if hasattr(unwrapped, "cubeA"):
            for cube_name in ["cubeA", "cubeB"]:
                cube = getattr(unwrapped, cube_name, None)
                if cube and hasattr(cube, "pose"):
                    pos = cube.pose.p
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu().numpy()
                    state["objects"][cube_name] = {
                        "position": list(pos.flatten()[:3]),
                    }

        # Goal position if available
        if hasattr(unwrapped, "goal_pos"):
            goal_pos = unwrapped.goal_pos
            if hasattr(goal_pos, "cpu"):
                goal_pos = goal_pos.cpu().numpy()
            state["objects"]["goal_position"] = {
                "position": list(goal_pos.flatten()[:3]),
            }

        # Check if robot is grasping
        if hasattr(unwrapped, "agent"):
            agent = unwrapped.agent
            if hasattr(agent, "is_grasping"):
                # Try to check grasp state
                try:
                    if agent.is_grasping():
                        state["robot_state"] = "holding(object)"
                except Exception:
                    pass

    except Exception as e:
        print(f"Warning: Could not build full state: {e}")

    return state


def get_rgb_observation(env, obs: Dict[str, Any] = None) -> np.ndarray:
    """Extract RGB image from observation.

    Args:
        env: ManiSkill3 environment
        obs: Observation dict

    Returns:
        RGB image as numpy array (H, W, 3) or None
    """
    try:
        # Try render_rgb_array first
        if hasattr(env, "render"):
            img = env.render()
            if img is not None:
                if hasattr(img, "cpu"):
                    img = img.cpu().numpy()
                if len(img.shape) == 4:
                    img = img[0]  # Remove batch dim
                return img

        # Try from observation
        if obs is not None:
            # Check for sensor observations
            if "sensor_data" in obs:
                for cam_name, cam_data in obs["sensor_data"].items():
                    if "rgb" in cam_data:
                        rgb = cam_data["rgb"]
                        if hasattr(rgb, "cpu"):
                            rgb = rgb.cpu().numpy()
                        if len(rgb.shape) == 4:
                            rgb = rgb[0]
                        return rgb

            # Direct rgb key
            if "rgb" in obs:
                rgb = obs["rgb"]
                if hasattr(rgb, "cpu"):
                    rgb = rgb.cpu().numpy()
                if len(rgb.shape) == 4:
                    rgb = rgb[0]
                return rgb

    except Exception as e:
        print(f"Warning: Could not get RGB observation: {e}")

    return None
