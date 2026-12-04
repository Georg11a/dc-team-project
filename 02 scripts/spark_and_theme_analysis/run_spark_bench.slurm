#!/bin/bash
#SBATCH --job-name=spark-bench
#SBATCH --partition=standard
#SBATCH --account=ds7200-apt4c
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=spark_bench_%j.log
echo "Initializing Spark batch environment"
# Site profile scripts can return 1 when the environment is already initialized.
source /etc/profile.d/00-modulepath.sh
source /etc/profile.d/rci.sh
set -Ee -o pipefail
trap 'rc=$?; echo "ERROR: line $LINENO (exit $rc): $BASH_COMMAND" >&2; exit "$rc"' ERR
module purge
module load apptainer pytorch/2.9.0
export PROJECT_DIR=/scratch/wsn4bd/distributed_computing_labs/scripts_v1
export RAW_GLOB="$PROJECT_DIR/data/raw/*.jsonl"
export FINAL_RELEVANT="$PROJECT_DIR/data/relevant_posts_final_10communities.jsonl"
export SCORES_FILE=""
export OUT_DIR="$PROJECT_DIR/spark_out"
export DRIVER_MEM=80g
export REPEATS=3
export BENCH_FRAC=1.0
cd "$PROJECT_DIR"
apptainer exec "$CONTAINERDIR/pytorch-2.9.0.sif" bash <<'SPARK_ENV'
set -eo pipefail
export JAVA_HOME="$(python -c 'import jdk4py; print(jdk4py.JAVA_HOME)')"
export PATH="$JAVA_HOME/bin:$PATH"
export PYSPARK_PYTHON="$(command -v python)"
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
python -c 'import sys,pyspark; print("Python:",sys.executable,"PySpark:",pyspark.__version__,flush=True)'
java -version
exec python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 nb00_spark_full_corpus_benchmarks.ipynb
SPARK_ENV
