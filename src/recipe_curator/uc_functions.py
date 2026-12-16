"""Unity Catalog SQL functions over recipes_input, used by the agent (MCP) and the Genie space.

`parse_duration_minutes` must exist before the Genie space is deployed: resources/genie_space.yml
lists it under `sql_functions`, and Genie validates that list when the space is created.
"""

from typing import Protocol


class SqlRunner(Protocol):
    """Anything with a Spark-style `sql(statement)` method."""

    def sql(self, sqlQuery: str) -> object:  # noqa: N803 - matches SparkSession.sql
        """Run one SQL statement."""


def parse_duration_ddl(catalog: str, schema: str) -> str:
    """CREATE statement for parse_duration_minutes: free-text duration -> total minutes."""
    return f"""
CREATE OR REPLACE FUNCTION {catalog}.{schema}.parse_duration_minutes(
    duration STRING COMMENT 'Duration text such as "45 mins", "1 hrs 15 mins" or "2 days 3 hrs"'
)
RETURNS INT
COMMENT 'Convert a recipe duration string (days, hrs, mins) to a total number of minutes. Returns NULL if the text has no recognizable duration.'
RETURN
    CASE
        WHEN duration IS NULL OR NOT duration RLIKE '[0-9]+ *(day|hr|hour|min)' THEN NULL
        ELSE
              coalesce(try_cast(regexp_extract(duration, '([0-9]+) *days?', 1) AS INT), 0) * 1440
            + coalesce(try_cast(regexp_extract(duration, '([0-9]+) *(hrs?|hours?)', 1) AS INT), 0) * 60
            + coalesce(try_cast(regexp_extract(duration, '([0-9]+) *(mins?|minutes?)', 1) AS INT), 0)
    END
"""


def cooking_time_ddl(catalog: str, schema: str) -> str:
    """CREATE statement for get_recipe_cooking_time, the agent's cooking-time tool."""
    parse_fn = f"{catalog}.{schema}.parse_duration_minutes"
    return f"""
CREATE OR REPLACE FUNCTION {catalog}.{schema}.get_recipe_cooking_time(
    recipe_query STRING COMMENT 'Recipe name or part of it, e.g. "apple pie". Case-insensitive.'
)
RETURNS TABLE (
    recipe_name     STRING,
    prep_minutes    INT,
    cook_minutes    INT,
    other_minutes   INT,
    total_minutes   INT,
    total_time_text STRING,
    rating          DOUBLE
)
COMMENT 'Get the preparation, cooking, additional and total time in minutes for recipes whose name contains recipe_query. Returns up to 5 best-rated matches. Use it to answer how long a recipe takes.'
RETURN
    WITH matches AS (
        SELECT DISTINCT
            recipe_name,
            {parse_fn}(prep_time)  AS prep_minutes,
            {parse_fn}(cook_time)  AS cook_minutes,
            {parse_fn}(total_time) AS parsed_total,
            total_time,
            rating
        FROM {catalog}.{schema}.recipes_input
        WHERE row_id IS NOT NULL
          AND recipe_name ILIKE concat('%', recipe_query, '%')
    )
    SELECT
        recipe_name,
        prep_minutes,
        cook_minutes,
        -- greatest() ignores NULLs, so guard explicitly: unknown total -> unknown other time
        CASE
            WHEN parsed_total IS NOT NULL
            THEN greatest(parsed_total - coalesce(prep_minutes, 0) - coalesce(cook_minutes, 0), 0)
        END AS other_minutes,
        coalesce(parsed_total, prep_minutes + cook_minutes) AS total_minutes,
        total_time AS total_time_text,
        rating
    FROM matches
    ORDER BY rating DESC NULLS LAST, recipe_name
    LIMIT 5
"""


def create_recipe_functions(spark: SqlRunner, catalog: str, schema: str) -> list[str]:
    """Create (or replace) both recipe functions and return their full names."""
    spark.sql(parse_duration_ddl(catalog, schema))
    spark.sql(cooking_time_ddl(catalog, schema))
    return [f"{catalog}.{schema}.parse_duration_minutes", f"{catalog}.{schema}.get_recipe_cooking_time"]
