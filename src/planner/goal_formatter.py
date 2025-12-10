"""Format task goals as text for LLM planner."""

from typing import Any, Dict, List


def format_goal(goals: List[str]) -> str:
    """Convert goal conditions to LLM-readable text.

    Args:
        goals: List of goal condition strings

    Returns:
        Formatted string for LLM prompt
    """
    lines = ["Goal (ALL conditions must be satisfied):", ""]

    for goal in sorted(goals):
        lines.append(f"  - {goal}")

    return "\n".join(lines)


# Task-specific goals for ManiSkill3 environments
TASK_GOALS = {
    # Pick and place tasks
    "PickCube-v1": [
        "holding(cube)",
    ],
    "PickSingleYCB-v1": [
        "holding(target_object)",
    ],
    "PlaceSphere-v1": [
        "at(sphere, target_position)",
    ],
    "StackCube-v1": [
        "on(cube_a, cube_b)",
    ],

    # Push tasks
    "PushCube-v1": [
        "at(cube, target_position)",
    ],
    "PushT-v1": [
        "at(T_block, target_position)",
    ],

    # Assembly tasks
    "PegInsertionSide-v1": [
        "inserted(peg, hole)",
    ],
    "PlugCharger-v1": [
        "plugged(charger, receptacle)",
    ],

    # Drawer/cabinet tasks
    "OpenCabinetDrawer-v1": [
        "open(drawer)",
    ],
    "OpenCabinetDoor-v1": [
        "open(door)",
    ],

    # Multi-step tasks
    "TurnFaucet-v1": [
        "rotated(faucet_handle)",
    ],
}


def get_task_goal(env_id: str, env=None) -> List[str]:
    """Get goal conditions for a ManiSkill3 task.

    Args:
        env_id: Environment ID like "PickCube-v1"
        env: Optional environment instance for dynamic goals

    Returns:
        List of goal condition strings
    """
    # Check predefined goals
    if env_id in TASK_GOALS:
        return TASK_GOALS[env_id]

    # Try to infer from task name
    env_lower = env_id.lower()

    if "pick" in env_lower:
        return ["holding(target_object)"]
    elif "place" in env_lower or "stack" in env_lower:
        return ["at(object, target_position)"]
    elif "push" in env_lower:
        return ["at(object, target_position)"]
    elif "open" in env_lower:
        return ["open(target)"]
    elif "close" in env_lower:
        return ["closed(target)"]
    elif "insert" in env_lower or "plug" in env_lower:
        return ["inserted(object, target)"]

    # Default
    return ["task_completed"]


def check_goal_from_info(info: Dict[str, Any]) -> bool:
    """Check if goal is achieved from step info.

    ManiSkill3 returns success in the info dict.

    Args:
        info: Step info from env.step()

    Returns:
        True if goal achieved
    """
    return info.get("success", False)
