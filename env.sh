# どのスクリプトからも読む。場所を変える時は、先に GSM_HOME を設定する
export GSM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GSM_HOME="${GSM_HOME:-$HOME/gs-minicar-env}"
export MAMBA_ROOT_PREFIX="${GSM_MAMBA:-$GSM_HOME/mamba}" PYTHONUTF8=1 MPLCONFIGDIR="$GSM_HOME/mpl"
MM="$GSM_HOME/bin/micromamba"
PYC="${GSM_PY_CPU:-$GSM_HOME/cpu/bin/python}"          # GPU不要の計算
PYA="$GSM_HOME/ai/bin/python"                          # 切り抜き・奥行き
IGS="$GSM_HOME/InstantGS"                              # マスク対応に直した InstantGS
DAV="$GSM_HOME/models/depth-anything-v2-small"
colmap_() { "$MM" run -n colmap colmap "$@"; }
igs_() { (cd "$IGS" && PYTHONPATH="$(ls -d "$IGS"/build/lib.linux-*-cpython-311)" OMP_NUM_THREADS=4 "$MM" run -n instantgs python "$@"); }
