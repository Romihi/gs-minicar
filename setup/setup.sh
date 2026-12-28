#!/bin/bash
# 環境を作る(Linux / WSL2)。何度実行してもよい。済んだ段は飛ばす。  bash setup/setup.sh [段...]   段: envs igs py models
set -eo pipefail; cd "$(dirname "$0")/.."; . ./env.sh; S="$GSM_ROOT/setup"; mkdir -p "$GSM_HOME"/{bin,logs,models}; L="$GSM_HOME/logs"
IGS_COMMIT=e2a14b9df502f1dc5222d28f2b1e26707de389a2
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "Linux (x86_64) か WSL2 で実行してください"; exit 1; }
for c in git curl tar; do command -v $c >/dev/null || { echo "$c がありません: sudo apt install -y git curl tar"; exit 1; }; done
nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi が動きません。NVIDIAドライバー 575 以降を入れてください(WSL2 は Windows 側だけ)"; exit 1; }
STEPS="${*:-envs igs py models}"; say() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { echo "失敗: $1 の終わり"; tail -30 "$1"; exit 1; }
for s in $STEPS; do case $s in
 envs) # 版とビルド番号まで固定した一覧から作る
  [ -x "$MM" ] || { say "micromamba を取得"; curl -fsSL -o "$MM" https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64; chmod +x "$MM"; }
  for e in instantgs colmap; do [ -d "$MAMBA_ROOT_PREFIX/envs/$e/conda-meta" ] && [ -e "$MAMBA_ROOT_PREFIX/envs/$e/.gsm_ok" ] && { say "$e は作成済み"; continue; }
   say "$e 環境を作成"; CONDA_OVERRIDE_CUDA=12.9 "$MM" create -y -q -n $e ${GSM_OFFLINE:+--offline} -f "$S/$e.lock.txt" > "$L/$e.log" 2>&1 || fail "$L/$e.log"; touch "$MAMBA_ROOT_PREFIX/envs/$e/.gsm_ok"; done;;
 igs) # InstantGS を決まった版で取り、マスク対応に直してビルド
  [ -d "$IGS/.git" ] || { say "InstantGS を取得"; git clone -q "${GSM_IGS_URL:-https://github.com/jonggul2/InstantGS.git}" "$IGS"; }
  git -C "$IGS" checkout -q $IGS_COMMIT
  git -C "$IGS" apply --reverse --check "$S/instantgs_mask.patch" 2>/dev/null || git -C "$IGS" apply "$S/instantgs_mask.patch"
  if ls "$IGS"/build/lib.linux-*/_instantgs*.so >/dev/null 2>&1; then say "InstantGS はビルド済み"; else say "InstantGS をビルド(数分)"; (cd "$IGS" && MAX_JOBS=${MAX_JOBS:-4} "$MM" run -n instantgs python setup.py build) > "$L/igs.log" 2>&1 || fail "$L/igs.log"; fi;;
 py)
  [ -x "$PYA" ] || "$MM" run -n instantgs python -m venv --system-site-packages "$GSM_HOME/ai"
  say "ai 環境"; "$PYA" -m pip install -q -r "$S/requirements-ai.txt" > "$L/ai.log" 2>&1 || fail "$L/ai.log"
  if [ -z "$GSM_PY_CPU" ]; then say "cpu 環境"; [ -d "$MAMBA_ROOT_PREFIX/envs/py312" ] || "$MM" create -y -q -n py312 -c conda-forge python=3.12 pip > "$L/py312.log" 2>&1 || fail "$L/py312.log"
   [ -x "$PYC" ] || "$MM" run -n py312 python -m venv "$GSM_HOME/cpu"; "$PYC" -m pip install -q -r "$S/requirements-cpu.txt" > "$L/cpu.log" 2>&1 || fail "$L/cpu.log"; fi;;
 models) say "AIモデル(合計 約1 GB)"; "$PYA" "$S/models.py" "$DAV";;
 *) echo "知らない段: $s"; exit 1;; esac; done
say "終わり。確認: bash setup/check.sh"
