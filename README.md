# ManiSkill-Bot

Robot manipulation for ManiSkill3 tasks using LLM task planning.

## Architecture

```
maniskill_bot/
├── src/
│   └── planner/          # LLM task planning
│       ├── llm_planner.py    # LLM-based planner
│       ├── action_space.py   # Action definitions
│       ├── state_formatter.py # State to text
│       └── goal_formatter.py  # Goal definitions
├── scripts/
│   └── eval_planner.py   # Evaluation script
└── eval_results/         # Output directory
```

## Installation

1. Install ManiSkill3:
```bash
pip install mani_skill
```

2. Install dependencies:
```bash
pip install torch gymnasium opencv-python numpy
```

3. For LLM planning, install API client:
```bash
pip install openai  # For GPT models
# OR
pip install anthropic  # For Claude models
```

## Usage

### Evaluation with Simulator

Run on a ManiSkill3 task:
```bash
python scripts/eval_planner.py --task PickCube-v1 --num_episodes 5
python scripts/eval_planner.py --task StackCube-v1 --record  # With video recording
python scripts/eval_planner.py --task PushCube-v1 --model gpt-4o-mini
```

### Dry-Run Mode (No Simulator)

For testing the planner without ManiSkill3:
```bash
python scripts/eval_planner.py --task PickCube-v1 --dry_run
```

### Available Tasks

Pick and Place:
- `PickCube-v1` - Pick up a cube
- `PickSingleYCB-v1` - Pick YCB object
- `PlaceSphere-v1` - Place sphere at target
- `StackCube-v1` - Stack cube A on cube B

Push:
- `PushCube-v1` - Push cube to target
- `PushT-v1` - Push T-block to target

Assembly:
- `PegInsertionSide-v1` - Insert peg into hole
- `PlugCharger-v1` - Plug charger into receptacle

Articulated:
- `OpenCabinetDrawer-v1` - Open drawer
- `OpenCabinetDoor-v1` - Open cabinet door
- `TurnFaucet-v1` - Turn faucet handle

### Debug Recording

Use `--record` to save debug videos with overlays:
```bash
python scripts/eval_planner.py --task PickCube-v1 --record --num_episodes 3
```

This saves:
- `eval_results/<task>/<task>_ep<N>_trace.json` - Step-by-step trace
- `eval_results/<task>/<task>_ep<N>_debug.mp4` - Debug video with overlay

## Credits

- ManiSkill3 simulator: https://github.com/haosulab/ManiSkill
- LLM planning with OpenAI/Anthropic APIs
