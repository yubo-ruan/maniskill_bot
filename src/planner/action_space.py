"""Action space definitions for ManiSkill3 manipulation tasks.

Defines primitive actions for tabletop manipulation.
"""

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class Action:
    """A primitive robot action."""

    type: Literal["pick", "place", "push", "open", "close"]
    target: str  # object_id
    destination: Optional[str] = None  # for place action

    def __str__(self) -> str:
        if self.type == "place" and self.destination:
            return f"{self.type}({self.target}, {self.destination})"
        return f"{self.type}({self.target})"

    def to_dict(self) -> dict:
        d = {"action": self.type, "target": self.target}
        if self.destination:
            d["destination"] = self.destination
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Action":
        return cls(
            type=d["action"],
            target=d["target"],
            destination=d.get("destination"),
        )


# Action definitions for LLM context
ACTION_DEFINITIONS = """
Available actions:

1. pick(object)
   - Grasp and hold an object
   - Precondition: hands empty, object reachable
   - Effect: holding(object), NOT handempty

2. place(object, target)
   - Place held object on target surface/location
   - Precondition: holding(object), target reachable
   - Effect: at(object, target), handempty, NOT holding(object)

3. push(object)
   - Push object to target position
   - Precondition: object reachable, hands empty
   - Effect: object moved to target area

4. open(container)
   - Open a drawer or cabinet
   - Precondition: container is closed, reachable
   - Effect: open(container), NOT closed(container)

5. close(container)
   - Close a drawer or cabinet
   - Precondition: container is open, reachable
   - Effect: closed(container), NOT open(container)
"""


def check_preconditions(action: Action, state: dict) -> tuple[bool, str]:
    """Check if action preconditions are met.

    Args:
        action: The action to check
        state: Current state with 'predicates' set and 'robot_state'

    Returns:
        (success, error_message)
    """
    predicates = state.get("predicates", set())
    robot = state.get("robot_state", "handempty")

    if action.type == "pick":
        if robot != "handempty":
            return False, f"Cannot pick: robot is {robot}, not handempty"
        return True, ""

    elif action.type == "place":
        if not robot.startswith("holding("):
            return False, f"Cannot place: not holding anything ({robot})"
        held_obj = robot[8:-1]  # extract from "holding(X)"
        if held_obj != action.target:
            return False, f"Cannot place {action.target}: holding {held_obj}"
        return True, ""

    elif action.type == "push":
        if robot != "handempty":
            return False, f"Cannot push: robot is {robot}, not handempty"
        return True, ""

    elif action.type == "open":
        if f"open({action.target})" in predicates:
            return False, f"Cannot open {action.target}: already open"
        return True, ""

    elif action.type == "close":
        if f"closed({action.target})" in predicates:
            return False, f"Cannot close {action.target}: already closed"
        return True, ""

    return False, f"Unknown action type: {action.type}"


def apply_action(action: Action, state: dict) -> dict:
    """Apply action effects to state (for simulation/validation).

    Args:
        action: The action to apply
        state: Current state

    Returns:
        New state after action
    """
    new_state = {
        "predicates": set(state.get("predicates", set())),
        "robot_state": state.get("robot_state", "handempty"),
        "objects": state.get("objects", {}),
    }
    predicates = new_state["predicates"]

    if action.type == "pick":
        new_state["robot_state"] = f"holding({action.target})"
        # Remove at predicates for picked object
        to_remove = [p for p in predicates if p.startswith(f"at({action.target},")]
        for p in to_remove:
            predicates.discard(p)

    elif action.type == "place":
        new_state["robot_state"] = "handempty"
        if action.destination:
            predicates.add(f"at({action.target}, {action.destination})")

    elif action.type == "push":
        # Push moves object but doesn't pick it up
        pass

    elif action.type == "open":
        predicates.discard(f"closed({action.target})")
        predicates.add(f"open({action.target})")

    elif action.type == "close":
        predicates.discard(f"open({action.target})")
        predicates.add(f"closed({action.target})")

    return new_state
