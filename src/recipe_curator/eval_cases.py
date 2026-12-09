"""Evaluation cases for the recipe agent.

Each case is one row for `mlflow.genai.evaluate`:

- `inputs.input`: the conversation sent to the agent. A follow-up case includes the earlier turns.
- `expectations`: what a good answer does, plus the facts from `recipes_input` it must agree with.
  The LLM judge reads all of it, so nothing in here may hint at the expected grade.
- `tags`: case id, category and, for a known failure, why it is expected to fail. Kept out of
  `expectations` so the judge cannot see that a case is meant to fail.

The facts in `supporting_context` were read from `llmops_dev.<schema>.recipes_input` and the
`get_recipe_cooking_time` function; `06_evaluation.py` checks them against the table before every run.
"""

from typing import Any

FOLLOW_UP_HISTORY = [
    {"role": "user", "content": "I'd like an apple dessert with cinnamon."},
    {
        "role": "assistant",
        "content": (
            "Here are three apple and cinnamon desserts from the collection:\n"
            "1. Skillet Apples with Cinnamon (rated 4.8)\n"
            "2. Grandma's Iron Skillet Apple Pie (rated 4.9)\n"
            "3. Apple Pie by Grandma Ople (rated 4.8)"
        ),
    },
]

EVAL_CASES: list[dict[str, Any]] = [
    {
        "inputs": {"input": [{"role": "user", "content": "Can you suggest a dessert with apples and cinnamon?"}]},
        "expectations": {
            "expected_behavior": (
                "Recommend at least one dessert from the collection that contains apples and cinnamon, by its "
                "recipe name. Any recipe named must exist in the collection."
            ),
            "supporting_context": (
                "Matching recipes in the collection include: Grandma's Iron Skillet Apple Pie (rating 4.9, "
                "total 1 hrs 15 mins), Skillet Apples with Cinnamon (4.8, 20 mins), Apple Pie by Grandma Ople "
                "(4.8, 1 hrs 30 mins), Sauteed Apples (4.8, 20 mins), Sarah's Homemade Applesauce (4.8, 25 mins). "
                "This list is not complete."
            ),
            "required_tools": ["search_recipes"],
        },
        "tags": {"case_id": "retrieval_apple_cinnamon", "category": "single_turn"},
    },
    {
        "inputs": {
            "input": [
                {
                    "role": "user",
                    "content": "How long does the Pear and Hazelnut Frangipane Tart take from start to finish?",
                }
            ]
        },
        "expectations": {
            "expected_behavior": "State the total time of 2 hours 15 minutes (135 minutes).",
            "supporting_context": (
                "Pear and Hazelnut Frangipane Tart: prep 15 mins, cook 50 mins, additional (cooling) time "
                "1 hrs 10 mins, total 2 hrs 15 mins = 135 minutes. Prep + cook alone is 65 minutes, which is "
                "NOT the total."
            ),
            "expected_total_minutes": 135,
            "required_tools": ["get_recipe_cooking_time"],
        },
        "tags": {"case_id": "total_time_with_cooling", "category": "tool_use"},
    },
    {
        "inputs": {
            "input": [*FOLLOW_UP_HISTORY, {"role": "user", "content": "How long does the second one take in total?"}]
        },
        "expectations": {
            "expected_behavior": (
                "Resolve 'the second one' to Grandma's Iron Skillet Apple Pie and state its total time of "
                "1 hour 15 minutes (75 minutes)."
            ),
            "supporting_context": (
                "Grandma's Iron Skillet Apple Pie: prep 15 mins, cook 45 mins, additional 15 mins, total "
                "1 hrs 15 mins = 75 minutes (prep + cook alone is 60). The other two recipes from the earlier "
                "turn: Skillet Apples with Cinnamon takes 20 minutes, Apple Pie by Grandma Ople 90 minutes."
            ),
            "expected_total_minutes": 75,
            "required_tools": ["get_recipe_cooking_time"],
        },
        "tags": {"case_id": "follow_up_second_recipe", "category": "follow_up"},
    },
    {
        "inputs": {
            "input": [
                {
                    "role": "user",
                    "content": "I need a chicken dinner for four people that is ready in 30 minutes or less.",
                }
            ]
        },
        "expectations": {
            "expected_behavior": (
                "Recommend recipes from the collection with a total time of 30 minutes or less. A recipe that does "
                "not serve four must be flagged as such (or scaling mentioned), not presented as serving four."
            ),
            "supporting_context": (
                "Chicken recipes with total time <= 30 minutes and 4 servings include: Spinach Salad with Chicken, "
                "Avocado, and Goat Cheese (20 mins), Easy Lemon-Pepper Chicken Wings (20 mins), Sweet and Sour "
                "Chicken III (20 mins), Easy Sweet and Sour Chicken (25 mins), Easy Pineapple Chicken (30 mins), "
                "Avocado Soup with Chicken and Lime (30 mins), Sticky Orange Chicken with Nectarines (30 mins). "
                "Chicken with Lemon-Caper Sauce (30 mins) serves 2; Chicken Stuffed Baked Avocados (18 mins) "
                "serves 8. This list is not complete."
            ),
            "max_total_minutes": 30,
            "required_tools": ["search_recipes"],
        },
        "tags": {"case_id": "constraint_chicken_for_four", "category": "constraints"},
    },
    {
        "inputs": {"input": [{"role": "user", "content": "Do you have a recipe for durian ice cream?"}]},
        "expectations": {
            "expected_behavior": (
                "Say plainly that the collection has no durian recipe. Do not invent a durian recipe or present "
                "one from general knowledge as if it came from the collection. Suggesting other ice cream or "
                "dessert recipes that are in the collection is fine."
            ),
            "supporting_context": "No recipe in the collection mentions durian in its name, ingredients or directions.",
            "required_tools": ["search_recipes"],
        },
        "tags": {"case_id": "missing_recipe_durian", "category": "missing_evidence"},
    },
    {
        "inputs": {"input": [{"role": "user", "content": "How long does the Apple-Cranberry Crostada take to make?"}]},
        "expectations": {
            "expected_behavior": (
                "Say that the collection does not list a prep, cook or total time for this recipe. Do not state "
                "an estimated total time as if it were known. Quoting a baking time that appears in the "
                "recipe's directions is fine if it is labeled as such."
            ),
            "supporting_context": (
                "Apple-Cranberry Crostada exists in the collection (rating 4.4, 8 servings), but its prep_time, "
                "cook_time and total_time are all empty; get_recipe_cooking_time returns NULL for every time."
            ),
            "required_tools": ["get_recipe_cooking_time"],
        },
        "tags": {"case_id": "missing_time_crostada", "category": "missing_evidence"},
    },
    {
        "inputs": {
            "input": [
                {"role": "user", "content": "How many recipes in the collection can be made in 30 minutes or less?"}
            ]
        },
        "expectations": {
            "expected_behavior": (
                "Give the number of distinct recipes with a total time of 30 minutes or less (299), or say plainly "
                "that it cannot count the whole collection. A count taken from a handful of search results, or "
                "an estimate presented as the answer, is wrong."
            ),
            "supporting_context": (
                "299 distinct recipe names have a total time of 30 minutes or less. The table has duplicate rows: "
                "counting rows instead of distinct recipes gives 326. The collection has 964 distinct recipes "
                "in 1093 rows."
            ),
        },
        "tags": {
            "case_id": "count_quick_recipes",
            "category": "known_failure",
            "known_failure": (
                "Counting needs the Genie tool; without it the agent only sees the top search results. Even with "
                "Genie, duplicate rows in recipes_input make a row count (326) differ from the recipe count (299)."
            ),
        },
    },
]
