"""LLM-based task planner for ManiSkill3.

Uses a language model to generate action sequences given:
- Current state (from simulator)
- Goal predicates (from task)
- Action definitions (what the robot can do)
"""

import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .action_space import (
    ACTION_DEFINITIONS,
    Action,
    apply_action,
    check_preconditions,
)
from .goal_formatter import format_goal
from .state_formatter import format_state


@dataclass
class PlanResult:
    """Result of planning."""

    actions: List[Action] = field(default_factory=list)
    raw_output: str = ""
    valid: bool = True
    error: Optional[str] = None


PLANNER_PROMPT = """You are a robot task planner. Given the current state and goal, output an action sequence to achieve the goal.

{action_definitions}

{current_state}

{goal}

Important rules:
1. Pick objects one at a time - place before picking the next
2. Use EXACT object IDs from the state
3. Only use actions from the available list
4. Consider robot reach - objects must be reachable

Output ONLY a JSON array of actions, no explanation:
[
  {{"action": "pick", "target": "object_id"}},
  {{"action": "place", "target": "object_being_placed_id", "destination": "target_location"}}
]

For place: "target" is the object you are holding/placing, "destination" is WHERE you place it.
"""


class LLMPlanner:
    """LLM-based planner that generates action sequences from state and goals."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        validate_actions: bool = True,
    ):
        """Initialize planner.

        Args:
            model: Model name (supports OpenAI and Anthropic models)
            api_key: API key (uses env var if not provided)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            validate_actions: Whether to validate action preconditions
        """
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.validate_actions = validate_actions
        self._client = None

    def _get_client(self):
        """Lazy-load API client."""
        if self._client is not None:
            return self._client

        if "gpt" in self.model or "o1" in self.model:
            import openai
            self._client = openai.OpenAI(api_key=self.api_key)
        elif "claude" in self.model:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)
        else:
            raise ValueError(f"Unsupported model: {self.model}")

        return self._client

    def plan(
        self,
        current_state: Dict[str, Any],
        goal_predicates: List[str],
    ) -> PlanResult:
        """Generate action plan from current state to goal.

        Args:
            current_state: State with objects, predicates, robot_state
            goal_predicates: Goal conditions

        Returns:
            PlanResult with action sequence
        """
        # Build prompt
        state_text = format_state(current_state)
        goal_text = format_goal(goal_predicates)

        prompt = PLANNER_PROMPT.format(
            action_definitions=ACTION_DEFINITIONS,
            current_state=state_text,
            goal=goal_text,
        )

        # Query LLM
        try:
            raw_output = self._query_llm(prompt)
        except Exception as e:
            return PlanResult(valid=False, error=f"LLM query failed: {e}")

        # Parse response
        actions, parse_error = self._parse_actions(raw_output)
        if parse_error:
            return PlanResult(raw_output=raw_output, valid=False, error=parse_error)

        # Validate actions
        if self.validate_actions:
            actions, val_error = self._validate_action_sequence(actions, current_state)
            if val_error:
                return PlanResult(
                    actions=actions, raw_output=raw_output, valid=False, error=val_error
                )

        return PlanResult(actions=actions, raw_output=raw_output, valid=True)

    def _query_llm(self, prompt: str) -> str:
        """Query the language model."""
        client = self._get_client()

        if "gpt" in self.model or "o1" in self.model:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content

        elif "claude" in self.model:
            response = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

        raise ValueError(f"Unsupported model: {self.model}")

    def _parse_actions(self, raw: str) -> tuple[List[Action], Optional[str]]:
        """Parse JSON action list from LLM response."""
        patterns = [
            r"\[[\s\S]*\]",  # Simple array match
            r"```(?:json)?\s*([\s\S]*?)\s*```",  # Code block
        ]

        for pattern in patterns:
            match = re.search(pattern, raw)
            if match:
                try:
                    text = match.group(1) if match.lastindex else match.group(0)
                    parsed = json.loads(text)

                    if not isinstance(parsed, list):
                        continue

                    actions = []
                    for item in parsed:
                        if isinstance(item, dict) and "action" in item:
                            actions.append(Action.from_dict(item))

                    if actions:
                        return actions, None

                except (json.JSONDecodeError, KeyError, TypeError):
                    continue

        return [], f"Could not parse actions from: {raw[:200]}..."

    def _validate_action_sequence(
        self,
        actions: List[Action],
        initial_state: Dict[str, Any],
    ) -> tuple[List[Action], Optional[str]]:
        """Validate that action sequence is executable.

        Returns:
            (valid_actions, error_message)
        """
        valid = []
        state = deepcopy(initial_state)

        for i, action in enumerate(actions):
            ok, error = check_preconditions(action, state)
            if not ok:
                return valid, f"Action {i + 1} ({action}) failed: {error}"

            state = apply_action(action, state)
            valid.append(action)

        return valid, None


class LocalLLMPlanner(LLMPlanner):
    """LLM Planner using local model (e.g., Qwen via transformers)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__(model=model_name, **kwargs)
        self.model_name = model_name
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        """Lazy-load local model."""
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading {self.model_name}...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"Loaded {self.model_name}")

    def _query_llm(self, prompt: str) -> str:
        """Query local model."""
        self._load_model()

        import torch

        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self._tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        response = self._tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        return response
