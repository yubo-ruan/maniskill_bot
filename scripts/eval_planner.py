#!/usr/bin/env python3
"""Evaluate LLM planner on ManiSkill3 manipulation tasks.

Uses ManiSkill3's built-in motion planning or learned policies for execution.

Usage:
    python scripts/eval_planner.py --task PickCube-v1 --num_episodes 5
    python scripts/eval_planner.py --task StackCube-v1 --model gpt-4o-mini --record
    python scripts/eval_planner.py --task PushCube-v1 --dry_run
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.planner import (
    LLMPlanner,
    LocalLLMPlanner,
    PlanResult,
    Action,
    build_state_from_env,
    format_state,
    format_goal,
    get_task_goal,
)
from src.planner.goal_formatter import check_goal_from_info


# Available ManiSkill3 tasks for evaluation
SUPPORTED_TASKS = [
    # Pick and Place
    "PickCube-v1",
    "PickSingleYCB-v1",
    "PlaceSphere-v1",
    "StackCube-v1",
    # Push
    "PushCube-v1",
    "PushT-v1",
    # Assembly
    "PegInsertionSide-v1",
    "PlugCharger-v1",
    # Drawers/Cabinets
    "OpenCabinetDrawer-v1",
    "OpenCabinetDoor-v1",
    # Dexterous
    "RotateCube-v1",
    "TurnFaucet-v1",
]


@dataclass
class EpisodeResult:
    """Result from a single episode."""

    task: str
    success: bool
    reward: float
    steps: int
    planning_time: float
    execution_time: float
    error: Optional[str] = None
    plan: List[str] = field(default_factory=list)


@dataclass
class DebugFrame:
    """Single frame for debug recording."""

    step: int
    action: Optional[np.ndarray]
    reward: float
    info: Dict[str, Any]
    image: Optional[np.ndarray] = None


class DebugRecorder:
    """Record debug information for visualization."""

    def __init__(self, task: str, output_dir: Path):
        self.task = task
        self.output_dir = output_dir
        self.frames: List[DebugFrame] = []
        self.plan: List[str] = []
        self.images: List[np.ndarray] = []

    def set_plan(self, actions: List[Action]):
        """Store the planned actions."""
        self.plan = [str(a) for a in actions]

    def add_frame(
        self,
        step: int,
        action: Optional[np.ndarray],
        reward: float,
        info: Dict[str, Any],
        image: Optional[np.ndarray] = None,
    ):
        """Add a debug frame."""
        self.frames.append(DebugFrame(
            step=step,
            action=action,
            reward=reward,
            info=info.copy() if info else {},
            image=image,
        ))
        if image is not None:
            self.images.append(image.copy())

    def save(self, result: EpisodeResult):
        """Save debug recording to files."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Save JSON trace
        def to_serializable(v):
            """Convert tensors and numpy arrays to Python types."""
            if hasattr(v, "cpu"):
                v = v.cpu().numpy()
            if hasattr(v, "tolist"):
                return v.tolist()
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            if isinstance(v, (int, np.integer)):
                return int(v)
            if isinstance(v, (float, np.floating)):
                return float(v)
            return v

        trace = {
            "task": self.task,
            "plan": self.plan,
            "success": to_serializable(result.success),
            "reward": to_serializable(result.reward),
            "steps": to_serializable(result.steps),
            "frames": [
                {
                    "step": f.step,
                    "reward": to_serializable(f.reward),
                    "success": to_serializable(f.info.get("success", False)),
                }
                for f in self.frames
            ],
        }

        trace_file = self.output_dir / f"{self.task}_trace.json"
        with open(trace_file, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"Saved trace to: {trace_file}")

        # Save video if we have images
        if self.images:
            self._save_video(result)

    def _save_video(self, result: EpisodeResult):
        """Save debug video with overlay."""
        try:
            import cv2
        except ImportError:
            print("Warning: cv2 not available, skipping video")
            return

        video_file = self.output_dir / f"{self.task}_debug.mp4"

        if not self.images:
            return

        # Get frame size from first image
        h, w = self.images[0].shape[:2]
        # Add space for overlay
        overlay_h = 60
        total_h = h + overlay_h

        def to_float(v):
            """Convert tensor to float."""
            if hasattr(v, "item"):
                return v.item()
            if hasattr(v, "cpu"):
                return float(v.cpu().numpy())
            return float(v)

        # Build frames with overlay
        processed_frames = []
        for i, (frame, img) in enumerate(zip(self.frames, self.images)):
            # Create combined frame
            canvas = np.zeros((total_h, w, 3), dtype=np.uint8)

            # Keep as RGB for PIL/GIF
            canvas[:h, :, :] = img

            # Add overlay text (need BGR for cv2.putText, then convert back)
            canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            y = h + 20
            reward = to_float(frame.reward)
            step_text = f"Step {frame.step} | Reward: {reward:.3f}"
            cv2.putText(canvas_bgr, step_text,
                       (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20

            success = frame.info.get("success", False)
            if hasattr(success, "item"):
                success = success.item()
            success_text = "SUCCESS" if success else "..."
            color = (0, 255, 0) if success else (200, 200, 200)
            cv2.putText(canvas_bgr, success_text,
                       (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Convert back to RGB
            canvas_rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
            processed_frames.append(canvas_rgb)

        # Save as GIF using PIL (universally supported)
        try:
            from PIL import Image
            gif_file = self.output_dir / f"{self.task}_debug.gif"

            # Convert to PIL images, sample every 2nd frame to reduce size
            pil_frames = []
            for i, frame in enumerate(processed_frames):
                if i % 2 == 0:  # Sample every 2nd frame
                    pil_frames.append(Image.fromarray(frame))

            if pil_frames:
                pil_frames[0].save(
                    gif_file,
                    save_all=True,
                    append_images=pil_frames[1:],
                    duration=66,  # ~15 fps
                    loop=0
                )
                print(f"Saved GIF to: {gif_file}")
        except Exception as e:
            print(f"Warning: Could not save GIF: {e}")

        # Also save MP4 as backup
        video_file = self.output_dir / f"{self.task}_debug.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_file), fourcc, 30, (w, total_h))
        for frame in processed_frames:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
        writer.release()
        print(f"Saved video to: {video_file}")


class MotionPlanningExecutor:
    """Execute high-level actions using simple motion planning.

    Uses end-effector delta pose control to move to target positions.
    """

    def __init__(self, env):
        """Initialize executor.

        Args:
            env: ManiSkill3 environment
        """
        self.env = env
        self.gripper_open = 1.0
        self.gripper_close = -1.0

    def _get_tcp_position(self):
        """Get current TCP (tool center point) position."""
        try:
            unwrapped = self.env.unwrapped
            if hasattr(unwrapped, "agent"):
                agent = unwrapped.agent
                if hasattr(agent, "tcp"):
                    pos = agent.tcp.pose.p
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu().numpy()
                    return pos.flatten()[:3]
        except Exception:
            pass
        return None

    def _get_object_position(self, obj_name: str):
        """Get position of an object by name."""
        try:
            unwrapped = self.env.unwrapped

            # Try common attribute names
            if "cube" in obj_name.lower():
                if hasattr(unwrapped, "cube"):
                    pos = unwrapped.cube.pose.p
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu().numpy()
                    return pos.flatten()[:3]
                if hasattr(unwrapped, "cubeA"):
                    pos = unwrapped.cubeA.pose.p
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu().numpy()
                    return pos.flatten()[:3]

            if "goal" in obj_name.lower():
                if hasattr(unwrapped, "goal_pos"):
                    pos = unwrapped.goal_pos
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu().numpy()
                    return pos.flatten()[:3]
                if hasattr(unwrapped, "goal_site"):
                    pos = unwrapped.goal_site.pose.p
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu().numpy()
                    return pos.flatten()[:3]

            # Try obj attribute
            if hasattr(unwrapped, "obj"):
                pos = unwrapped.obj.pose.p
                if hasattr(pos, "cpu"):
                    pos = pos.cpu().numpy()
                return pos.flatten()[:3]

        except Exception as e:
            print(f"Warning: Could not get position for {obj_name}: {e}")
        return None

    def _move_to_position(self, target_pos, gripper_state, max_steps=50, threshold=0.02, recorder=None, start_step=0):
        """Move TCP to target position using delta control.

        Args:
            target_pos: Target [x, y, z] position
            gripper_state: 1.0 for open, -1.0 for close
            max_steps: Maximum steps to reach target
            threshold: Distance threshold to consider reached
            recorder: Optional recorder for debug frames
            start_step: Starting step number for recording

        Returns:
            (success, steps_used, total_reward, final_info)
        """
        total_reward = 0.0
        final_info = {}

        for step in range(max_steps):
            tcp_pos = self._get_tcp_position()
            if tcp_pos is None:
                # Fallback to random if can't get TCP
                action = self.env.action_space.sample()
            else:
                # Compute delta to target
                delta = target_pos - tcp_pos
                distance = np.linalg.norm(delta)

                # Check if reached
                if distance < threshold:
                    return True, step, total_reward, final_info

                # Scale delta (move fraction of distance per step)
                gain = 5.0  # Control gain
                delta_action = np.clip(delta * gain, -1.0, 1.0)

                # Build action: [dx, dy, dz, drx, dry, drz, gripper]
                # ManiSkill3 typically uses 7-dim actions for arm control
                action_dim = self.env.action_space.shape[0]
                action = np.zeros(action_dim)

                # Position delta (first 3 dims)
                action[:3] = delta_action

                # Gripper command (last dim usually)
                action[-1] = gripper_state

            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            final_info = info

            # Record frame every 5 steps
            if recorder and step % 5 == 0:
                try:
                    img = self.env.render()
                    if img is not None:
                        if hasattr(img, "cpu"):
                            img = img.cpu().numpy()
                        if len(img.shape) == 4:
                            img = img[0]
                        recorder.add_frame(start_step + step, action, reward, info, img)
                except Exception:
                    pass

            if terminated or truncated:
                break

        return False, max_steps, total_reward, final_info

    def execute_pick(self, target_obj: str, recorder=None) -> tuple[bool, float, Dict]:
        """Execute pick action: approach object, close gripper.

        Args:
            target_obj: Object to pick
            recorder: Optional recorder for frames

        Returns:
            (success, total_reward, final_info)
        """
        total_reward = 0.0
        step_offset = 0

        # Get object position
        obj_pos = self._get_object_position(target_obj)
        if obj_pos is None:
            print(f"  Could not find object: {target_obj}")
            return False, 0.0, {}

        print(f"  Moving to {target_obj} at {obj_pos}")

        # Phase 1: Move above object (approach)
        approach_pos = obj_pos.copy()
        approach_pos[2] += 0.1  # 10cm above
        success, steps, reward, info = self._move_to_position(
            approach_pos, self.gripper_open, max_steps=30, recorder=recorder, start_step=step_offset
        )
        total_reward += reward
        step_offset += steps

        # Phase 2: Move down to object
        grasp_pos = obj_pos.copy()
        grasp_pos[2] += 0.02  # Slight offset for grasp
        success, steps, reward, info = self._move_to_position(
            grasp_pos, self.gripper_open, max_steps=30, recorder=recorder, start_step=step_offset
        )
        total_reward += reward
        step_offset += steps

        # Phase 3: Close gripper
        for i in range(10):
            action = np.zeros(self.env.action_space.shape[0])
            action[-1] = self.gripper_close
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            # Record gripper close
            if recorder and i % 3 == 0:
                try:
                    img = self.env.render()
                    if img is not None:
                        if hasattr(img, "cpu"):
                            img = img.cpu().numpy()
                        if len(img.shape) == 4:
                            img = img[0]
                        recorder.add_frame(step_offset + i, action, reward, info, img)
                except Exception:
                    pass

            if terminated or truncated:
                break
        step_offset += 10

        # Phase 4: Lift up
        lift_pos = grasp_pos.copy()
        lift_pos[2] += 0.15
        success, steps, reward, info = self._move_to_position(
            lift_pos, self.gripper_close, max_steps=30, recorder=recorder, start_step=step_offset
        )
        total_reward += reward

        return True, total_reward, info

    def execute_place(self, target_obj: str, destination: str, recorder=None) -> tuple[bool, float, Dict]:
        """Execute place action: move to destination, open gripper.

        Args:
            target_obj: Object being placed (currently held)
            destination: Where to place
            recorder: Optional recorder

        Returns:
            (success, total_reward, final_info)
        """
        total_reward = 0.0
        step_offset = 0

        # Get destination position
        dest_pos = self._get_object_position(destination)
        if dest_pos is None:
            # Try using goal position
            dest_pos = self._get_object_position("goal")
        if dest_pos is None:
            print(f"  Could not find destination: {destination}")
            return False, 0.0, {}

        print(f"  Moving to {destination} at {dest_pos}")

        # Phase 1: Move above destination
        approach_pos = dest_pos.copy()
        approach_pos[2] += 0.15
        success, steps, reward, info = self._move_to_position(
            approach_pos, self.gripper_close, max_steps=30, recorder=recorder, start_step=step_offset
        )
        total_reward += reward
        step_offset += steps

        # Phase 2: Lower to place position
        place_pos = dest_pos.copy()
        place_pos[2] += 0.05
        success, steps, reward, info = self._move_to_position(
            place_pos, self.gripper_close, max_steps=30, recorder=recorder, start_step=step_offset
        )
        total_reward += reward
        step_offset += steps

        # Phase 3: Open gripper
        for i in range(10):
            action = np.zeros(self.env.action_space.shape[0])
            action[-1] = self.gripper_open
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            # Record gripper open
            if recorder and i % 3 == 0:
                try:
                    img = self.env.render()
                    if img is not None:
                        if hasattr(img, "cpu"):
                            img = img.cpu().numpy()
                        if len(img.shape) == 4:
                            img = img[0]
                        recorder.add_frame(step_offset + i, action, reward, info, img)
                except Exception:
                    pass

            if terminated or truncated:
                break
        step_offset += 10

        # Phase 4: Retreat up
        retreat_pos = place_pos.copy()
        retreat_pos[2] += 0.1
        success, steps, reward, info = self._move_to_position(
            retreat_pos, self.gripper_open, max_steps=20, recorder=recorder, start_step=step_offset
        )
        total_reward += reward

        return info.get("success", False), total_reward, info

    def execute_action(self, action: Action, recorder=None) -> tuple[bool, float, Dict]:
        """Execute a high-level action.

        Args:
            action: High-level action (pick, place, etc.)
            recorder: Optional recorder for frames

        Returns:
            (success, total_reward, final_info)
        """
        print(f"  Executing: {action}")

        if action.type == "pick":
            return self.execute_pick(action.target, recorder)
        elif action.type == "place":
            return self.execute_place(action.target, action.destination, recorder)
        else:
            print(f"  Unknown action type: {action.type}")
            return False, 0.0, {}


def run_episode(
    env,
    planner: LLMPlanner,
    task_id: str,
    recorder: Optional[DebugRecorder] = None,
    max_steps: int = 200,
) -> EpisodeResult:
    """Run a single evaluation episode.

    Args:
        env: ManiSkill3 environment
        planner: LLM planner instance
        task_id: Task identifier
        recorder: Optional debug recorder
        max_steps: Maximum steps per episode

    Returns:
        EpisodeResult with metrics
    """
    # Reset environment
    obs, info = env.reset()

    # Get state and goals
    state = build_state_from_env(env, obs)
    goal_predicates = get_task_goal(task_id, env)

    print(f"\nTask: {task_id}")
    print(f"Objects: {list(state.get('objects', {}).keys())}")
    print(f"Goals: {goal_predicates}")

    # Record initial frame
    def record_frame(step, action, reward, info):
        if recorder:
            try:
                img = env.render()
                if img is not None:
                    if hasattr(img, "cpu"):
                        img = img.cpu().numpy()
                    if len(img.shape) == 4:
                        img = img[0]
                    recorder.add_frame(step, action, reward, info, img)
            except Exception:
                pass

    record_frame(0, None, 0.0, info)

    # Plan
    print("\nPlanning...")
    plan_start = time.time()
    try:
        plan_result = planner.plan(state, goal_predicates)
    except Exception as e:
        plan_result = PlanResult(valid=False, error=str(e))
    planning_time = time.time() - plan_start

    if not plan_result.valid:
        print(f"Planning failed: {plan_result.error}")
        print("Continuing with random execution for demonstration...")
        plan_result = PlanResult(actions=[], valid=True)

    actions = plan_result.actions
    print(f"Planned {len(actions)} actions in {planning_time:.2f}s:")
    for i, action in enumerate(actions):
        print(f"  {i + 1}. {action}")

    if recorder:
        recorder.set_plan(actions)

    # Create executor for motion planning
    executor = MotionPlanningExecutor(env)

    # Execute planned actions using motion planning
    print("\nExecuting plan with motion planning...")
    exec_start = time.time()
    total_reward = 0.0
    step_count = 0
    success = False
    final_info = info

    if actions:
        # Execute each planned action
        for i, planned_action in enumerate(actions):
            print(f"\n[Action {i + 1}/{len(actions)}] {planned_action}")

            # Execute with motion planning
            action_success, reward, action_info = executor.execute_action(
                planned_action, recorder
            )

            total_reward += reward
            final_info = action_info

            # Record frames during execution
            step_count += 50  # Approximate steps per action

            # Check if task succeeded
            if action_info.get("success", False):
                success = True
                print(f"  Task SUCCESS!")
                break

            if not action_success:
                print(f"  Action failed, continuing...")

    else:
        # No plan - run random actions for demonstration
        print("\nNo plan available, running random actions...")
        for step in range(max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1

            # Record every 5th frame to reduce size
            if step % 5 == 0:
                record_frame(step + 1, action, reward, info)

            if terminated or truncated:
                success = info.get("success", False)
                final_info = info
                break

    # Record final state
    record_frame(step_count, None, total_reward, final_info)

    execution_time = time.time() - exec_start

    result = EpisodeResult(
        task=task_id,
        success=success,
        reward=total_reward,
        steps=step_count,
        planning_time=planning_time,
        execution_time=execution_time,
        plan=[str(a) for a in plan_result.actions],
    )

    if recorder:
        recorder.save(result)

    return result


def create_planner(model: str, api_key: Optional[str] = None) -> LLMPlanner:
    """Create appropriate planner based on model name."""
    if "qwen" in model.lower() and "/" in model:
        return LocalLLMPlanner(model_name=model)
    else:
        return LLMPlanner(model=model, api_key=api_key)


def run_dry_run(planner: LLMPlanner, tasks: List[str], output_dir: Path):
    """Run planning only without simulator (for testing)."""
    scenarios = get_test_scenarios()

    results = []

    for task in tasks:
        print(f"\n{'=' * 60}")
        print(f"Task: {task}")
        print(f"{'=' * 60}")

        # Get scenario
        if task in scenarios:
            scenario = scenarios[task]
        else:
            print(f"No scenario for '{task}', using default")
            scenario = scenarios["PickCube-v1"]

        print(f"\nDescription: {scenario['description']}")
        print("\n--- Current State ---")
        print(format_state(scenario["state"]))
        print("\n--- Goal ---")
        print(format_goal(scenario["goals"]))

        print("\n--- Planning ---")
        start = time.time()
        result = planner.plan(scenario["state"], scenario["goals"])
        elapsed = time.time() - start

        print(f"\nResult: {'VALID' if result.valid else 'INVALID'} (time={elapsed:.2f}s)")

        if result.valid:
            print(f"\nPlan ({len(result.actions)} actions):")
            for i, action in enumerate(result.actions):
                print(f"  {i + 1}. {action}")
        else:
            print(f"\nError: {result.error}")

        if result.raw_output:
            print(f"\n--- Raw LLM Output ---")
            print(result.raw_output[:500])
            if len(result.raw_output) > 500:
                print("...")

        results.append({
            "task": task,
            "valid": result.valid,
            "num_actions": len(result.actions) if result.valid else 0,
            "time": elapsed,
            "error": result.error,
        })

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    valid = sum(1 for r in results if r["valid"])
    print(f"Valid plans: {valid}/{len(results)}")
    print(f"Average planning time: {np.mean([r['time'] for r in results]):.2f}s")

    # Save results
    results_file = output_dir / "dry_run_results.json"
    with open(results_file, "w") as f:
        json.dump({"scenarios": results}, f, indent=2)
    print(f"\nResults saved to: {results_file}")


def get_test_scenarios() -> Dict[str, Dict]:
    """Define test scenarios for dry-run mode."""
    return {
        "PickCube-v1": {
            "state": {
                "objects": {
                    "cube": {"position": [0.0, 0.0, 0.02]},
                    "goal_position": {"position": [0.1, 0.1, 0.1]},
                },
                "predicates": set(),
                "robot_state": "handempty",
                "tcp_position": [-0.1, 0.0, 0.1],
            },
            "goals": ["holding(cube)"],
            "description": "Pick up the cube",
        },

        "StackCube-v1": {
            "state": {
                "objects": {
                    "cubeA": {"position": [0.0, 0.0, 0.02]},
                    "cubeB": {"position": [0.1, 0.0, 0.02]},
                },
                "predicates": set(),
                "robot_state": "handempty",
                "tcp_position": [-0.1, 0.0, 0.1],
            },
            "goals": ["on(cubeA, cubeB)"],
            "description": "Stack cube A on top of cube B",
        },

        "PushCube-v1": {
            "state": {
                "objects": {
                    "cube": {"position": [0.0, 0.0, 0.02]},
                    "goal_position": {"position": [0.2, 0.0, 0.02]},
                },
                "predicates": set(),
                "robot_state": "handempty",
                "tcp_position": [-0.1, 0.0, 0.05],
            },
            "goals": ["at(cube, goal_position)"],
            "description": "Push the cube to the target position",
        },

        "OpenCabinetDrawer-v1": {
            "state": {
                "objects": {
                    "drawer": {"position": [0.5, 0.0, 0.3]},
                },
                "predicates": {"closed(drawer)"},
                "robot_state": "handempty",
                "tcp_position": [0.0, 0.0, 0.3],
            },
            "goals": ["open(drawer)"],
            "description": "Open the cabinet drawer",
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM planner on ManiSkill3")
    parser.add_argument("--task", type=str, default="PickCube-v1",
                       help=f"Task to evaluate. Options: {SUPPORTED_TASKS}")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="LLM model to use")
    parser.add_argument("--api_key", type=str, help="API key (or use env var)")
    parser.add_argument("--num_episodes", type=int, default=1, help="Episodes to run")
    parser.add_argument("--max_steps", type=int, default=200, help="Max steps per episode")
    parser.add_argument("--record", action="store_true", help="Record debug video/trace")
    parser.add_argument("--output_dir", type=str, default="eval_results", help="Output directory")
    parser.add_argument("--render_mode", type=str, default="rgb_array",
                       choices=["rgb_array", "human"], help="Render mode")
    parser.add_argument("--obs_mode", type=str, default="state",
                       choices=["state", "rgb", "rgbd"], help="Observation mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                       help="Plan only, don't execute (for testing without simulator)")

    args = parser.parse_args()

    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create planner
    print(f"Initializing planner with model: {args.model}")
    planner = create_planner(args.model, args.api_key)

    # Dry run mode
    if args.dry_run:
        print("\n=== DRY RUN MODE (planning only) ===")
        run_dry_run(planner, [args.task], output_dir)
        return

    # Create ManiSkill3 environment
    print(f"\nLoading ManiSkill3 environment: {args.task}")
    try:
        import gymnasium as gym
        import mani_skill.envs
    except ImportError:
        print("Error: ManiSkill3 not installed. Install with: pip install mani_skill")
        print("Use --dry_run for planning-only mode.")
        return

    # Set render mode for recording
    render_mode = "rgb_array" if args.record else args.render_mode

    env = gym.make(
        args.task,
        num_envs=1,
        obs_mode=args.obs_mode,
        render_mode=render_mode,
    )

    all_results = []

    for ep in range(args.num_episodes):
        print(f"\n{'=' * 60}")
        print(f"Episode {ep + 1}/{args.num_episodes}")
        print(f"{'=' * 60}")

        recorder = None
        if args.record:
            recorder = DebugRecorder(
                task=f"{args.task}_ep{ep + 1}",
                output_dir=output_dir / args.task,
            )

        result = run_episode(
            env=env,
            planner=planner,
            task_id=args.task,
            recorder=recorder,
            max_steps=args.max_steps,
        )

        all_results.append(result)
        success = result.success.item() if hasattr(result.success, "item") else result.success
        reward = result.reward.item() if hasattr(result.reward, "item") else float(result.reward)
        print(f"\nResult: {'SUCCESS' if success else 'FAIL'}")
        print(f"  Reward: {reward:.3f}")
        print(f"  Steps: {result.steps}")

    env.close()

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")

    def to_python(v):
        """Convert tensor to Python type."""
        if hasattr(v, "item"):
            return v.item()
        if hasattr(v, "cpu"):
            return float(v.cpu().numpy())
        return v

    successes = sum(1 for r in all_results if to_python(r.success))
    rewards = [to_python(r.reward) for r in all_results]
    avg_reward = np.mean(rewards) if rewards else 0.0
    avg_steps = np.mean([r.steps for r in all_results]) if all_results else 0.0

    print(f"Task: {args.task}")
    print(f"Episodes: {len(all_results)}")
    print(f"Success rate: {successes}/{len(all_results)} ({100 * successes / max(len(all_results), 1):.1f}%)")
    print(f"Average reward: {avg_reward:.3f}")
    print(f"Average steps: {avg_steps:.1f}")

    # Save results
    results_file = output_dir / "results.json"
    with open(results_file, "w") as f:
        json.dump({
            "model": args.model,
            "task": args.task,
            "success_rate": successes / max(len(all_results), 1),
            "avg_reward": float(avg_reward),
            "episodes": [
                {
                    "task": r.task,
                    "success": to_python(r.success),
                    "reward": to_python(r.reward),
                    "steps": r.steps,
                    "planning_time": r.planning_time,
                    "execution_time": r.execution_time,
                    "error": r.error,
                }
                for r in all_results
            ],
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
