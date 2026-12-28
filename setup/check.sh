#!/bin/bash
# 環境の点検。bash setup/check.sh
. "$(dirname "$0")/../env.sh"; bad=0; ck() { local n=$1; shift; if o=$("$@" 2>&1); then echo "OK  $n  $(echo "$o" | tail -1)"; else echo "NG  $n"; echo "$o" | tail -4 | sed 's/^/      /'; bad=1; fi; }
drv() { v=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1); echo "$v"; [ "$(echo "$v" | cut -d, -f2 | cut -d. -f1)" -ge 575 ]; }
ck 'GPUとドライバー(575以降)' drv
ck 'COLMAP 4.2.1 (CUDA)' bash -c '. "$0"; colmap_ help | grep -E "COLMAP 4\.2\.1.*CUDA"' "$GSM_ROOT/env.sh"
ck 'InstantGSの版' bash -c 'cd "$0" && git rev-parse HEAD | grep e2a14b9' "$IGS"
ck 'マスク対応の改造' git -C "$IGS" apply --reverse --check "$GSM_ROOT/setup/instantgs_mask.patch"
ck 'InstantGSの読み込み' igs_ -c 'import torch,_instantgs; assert "build/lib" in _instantgs.__file__; assert torch.cuda.is_available(); print("torch",torch.__version__,torch.version.cuda)'
ck 'ai環境' "$PYA" -c 'import torch,torchvision,transformers,cv2,scipy; from transformers import Sam2Model; assert torch.cuda.is_available(); print("transformers",transformers.__version__,"torch",torch.__version__)'
ck 'cpu環境' "$PYC" -c 'import pycolmap,numpy,scipy,cv2,matplotlib; print("pycolmap",pycolmap.__version__,"numpy",numpy.__version__)'
ck 'AIモデル' "$PYA" -c 'import sys; from huggingface_hub import snapshot_download as g; [g(r,revision=v,local_files_only=True) for r,v in (("facebook/sam2.1-hiera-small","ee5bba1d82bb8749febdf90f45e84b687142ba03"),("IDEA-Research/grounding-dino-tiny","a2bb814dd30d776dcf7e30523b00659f4f141c71"))]; import os; assert os.path.exists(sys.argv[1]+"/model.safetensors"); print("3つあり")' "$DAV"
[ $bad = 0 ] && echo "全部そろっています" || { echo "NG の所は setup/setup.sh をもう一度実行してください"; exit 1; }
