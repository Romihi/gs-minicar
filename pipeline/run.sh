#!/bin/bash
# 録画から3Dと壁の線、course_editor 用の地図まで。bash pipeline/run.sh <courses/名前.json> [始める段] [終わる段]
# 段: prep sfm ba gain seg rect train depth walls bev map
# GSM_MAP_OUT=<フォルダ> を付けると、course_editor 用の地図をそこに作る(例: togikaidrive の data/maps/slam_toolbox)
set -eo pipefail; . "$(dirname "$0")/../env.sh"; cd "$GSM_ROOT"; cf=$1; ALL=(prep sfm ba gain seg rect train depth walls bev map); from=${2:-prep}; to=${3:-map}
[ -f "$cf" ] || { echo "設定がありません: $cf"; exit 1; }
eval "$("$PYA" - "$cf" <<'P'
import json,sys,re,shlex; c=json.load(open(sys.argv[1],encoding='utf8')); assert re.fullmatch(r'[A-Za-z0-9_-]+',c['name']),'name は英数字と _ - だけ'; q=lambda k,v:print(k+'='+shlex.quote(str(v)))
q('n',c['name']); q('NC',len(c['cams'])); q('CROP',','.join(map(str,c['crop']))); q('VIEWS',','.join(c['crop_views'])); q('TIGHT',' '.join(map(str,c.get('mask_tight',[]))))
P
)"
[[ " ${ALL[*]} " == *" $from "* && " ${ALL[*]} " == *" $to "* ]] || { echo "段は ${ALL[*]} のどれか"; exit 1; }
R=work/$n/recon; mkdir -p $R; py() { local r; set +e; "$PYC" -u "$@" 2>&1 | grep --line-buffered -vE '^\[|Warn'; r=${PIPESTATUS[0]}; set -e; [ $r = 0 ] || { echo "失敗: $1 (終了コード $r)"; return $r; }; }
step() { case $1 in
 prep) py pipeline/prep.py "$cf"; [ -z "$TIGHT" ] || py pipeline/mask_tight.py $R $TIGHT; echo "車体の隠し方を見てください: $R/bodychk.png";;
 sfm) bash pipeline/sfm.sh "$cf";;
 ba) rm -rf $R/baD   # 1台だけの時は、平らな床の上へ戻してから仕上げる
  if [ $NC -gt 1 ]; then py pipeline/ba.py $R sfm baD 1
  else py pipeline/flatten.py $R sfm fl0; bash pipeline/retri.sh $n fl0 fl1 60 15; LOOSE=1 py pipeline/ba.py $R fl1 baF 1; bash pipeline/retri.sh $n baF fl2 5 3; py pipeline/ba.py $R fl2 baD 1; fi; [ -f $R/baD/images.bin ];;
 gain) py pipeline/gain.py $R baD;;
 seg) W=$GSM_HOME/data/$n; rm -rf $W/seg $R/seg; (cd $W; "$PYA" $GSM_ROOT/pipeline/seg.py input seg 1 $GSM_ROOT/$R/used.txt > seg.log 2>&1 || { tail -20 seg.log; exit 1; }; tail -1 seg.log); cp -r $W/seg $R/seg;;
 rect) py pipeline/rect.py $R baD seg d_m $CROP "$VIEWS";;
 train) bash pipeline/train.sh $n;;
 depth) py pipeline/export_poses.py $R baD; "$PYA" pipeline/depth.py work/$n "$DAV" 2>&1 | tail -2; [ -f work/$n/depth.npz ];;
 walls) py pipeline/build.py "$cf"; [ -f work/$n/walls.json ];;
 bev) STEP=1 OUT=poses_all.npz py pipeline/export_poses.py $R baD; py wall_lines/bev.py $n; [ -f work/$n/lines/bev.png ];;
 map) py wall_lines/export_map.py $n;;
esac; }
on=0; for s in ${ALL[@]}; do [ $s = $from ] && on=1; [ $on = 1 ] && { t=$SECONDS; echo "=== $s"; step $s; echo "--- $s $((SECONDS-t))s"; }; [ $s = $to ] && break; done; echo "完了: work/$n"
