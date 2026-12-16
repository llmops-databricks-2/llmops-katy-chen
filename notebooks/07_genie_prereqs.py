# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Genie prerequisites
# MAGIC
# MAGIC Second task of the `data-pipeline` job, after `01_ingest_recipie_data`. The bundle
# MAGIC runs that job **during deployment** (`resources/genie_prereqs.job_run.yml`) and
# MAGIC creates the Genie space only after the run succeeds, because Genie validates every
# MAGIC table and function in `resources/genie_space.yml` when the space is created:
# MAGIC
# MAGIC ```text
# MAGIC data-pipeline job run ──► recipes_input + parse_duration_minutes ──► Genie space ──► App
# MAGIC ```
# MAGIC
# MAGIC This notebook creates the UC functions and fails if `recipes_input` lacks a column
# MAGIC that the Genie space configures.

# COMMAND ----------

from loguru import logger
from pyspark.sql import SparkSession

from recipe_curator.config import get_env, load_config
from recipe_curator.uc_functions import create_recipe_functions

spark = SparkSession.builder.getOrCreate()
dbutils.widgets.text("env", get_env())
env = dbutils.widgets.get("env")
cfg = load_config("../project_config.yml", env)
recipes_table = f"{cfg.catalog}.{cfg.schema}.recipes_input"

# COMMAND ----------

# Columns resources/genie_space.yml configures (column_configs and the SQL examples).
GENIE_COLUMNS = {
    "cook_time", "cuisine_path", "directions", "img_src", "ingestion_timestamp", "ingredients",
    "nutrition", "prep_time", "rating", "recipe_name", "row_id", "servings", "timing",
    "total_time", "url", "yield",
}  # fmt: skip

if not spark.catalog.tableExists(recipes_table):
    raise RuntimeError(f"{recipes_table} does not exist; the ingest task must run first")
missing = GENIE_COLUMNS - set(spark.table(recipes_table).columns)
if missing:
    raise RuntimeError(f"{recipes_table} lacks columns the Genie space uses: {sorted(missing)}")
row_count = spark.table(recipes_table).count()
if row_count == 0:
    raise RuntimeError(f"{recipes_table} is empty")
logger.info(f"{recipes_table}: {row_count} rows, all Genie columns present")

# COMMAND ----------

for function_name in create_recipe_functions(spark, cfg.catalog, cfg.schema):
    logger.info(f"Created: {function_name}")

# Smoke test: '1 hrs 15 mins' must parse to 75 minutes.
minutes = spark.sql(f"SELECT {cfg.catalog}.{cfg.schema}.parse_duration_minutes('1 hrs 15 mins')").first()[0]
if minutes != 75:
    raise RuntimeError(f"parse_duration_minutes('1 hrs 15 mins') returned {minutes}, expected 75")
