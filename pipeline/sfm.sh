# カメラ位置を写真だけから求める(COLMAP)。sfm.sh <courses/名前.json>
set -eo pipefail; . "$(dirname "$0")/../env.sh"; cd "$GSM_ROOT"; cf=$1; T=${THREADS:-8}; t0=$SECONDS
eval "$("$PYA" - "$cf" <<'P'
import json,sys,shlex; c=json.load(open(sys.argv[1],encoding='utf8')); n=len(c['cams']); W,H=c['size']; L=c.get('lens')
if n>1 and not c.get('traj') and not (L and len(L)==n and all(k in c.get('mount',{}) for k in c['cams'][1:])): print('echo "カメラが2台以上の時は、設定に lens と mount が要ります(docs/DATA.md)"; exit 1')
L=L or [[W*.328125,W*.328125,W/2,H/2,0,0,0,0]]; print('LI='+str(int(bool(c.get('traj')))),'n='+shlex.quote(c['name']),'K=('+' '.join(shlex.quote(','.join(map(str,q))) for q in L)+')')
P
)"
SP=work/$n/recon; SP="$GSM_ROOT/$SP"; W=$GSM_HOME/data/$n; rm -rf "$W"; mkdir -p "$W"; cp -r "$SP/input" "$W/"; cp "$SP"/mask?.png "$W/"
run() { l=$W/$1.log; shift; colmap_ "$@" > "$l" 2>&1 || { tail -20 "$l"; exit 1; }; }
for c in ${!K[@]}; do run feat$c feature_extractor --database_path $W/db.db --image_path $W/input --image_list_path $SP/list$c.txt --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV_FISHEYE --ImageReader.camera_params "${K[$c]}" --ImageReader.camera_mask_path $W/mask$c.png --SiftExtraction.peak_threshold 0.003 --SiftExtraction.first_octave 0 --FeatureExtraction.num_threads $T; done; echo "特徴点 $((SECONDS-t0))s"
run match matches_importer --database_path $W/db.db --match_list_path $SP/pairs.txt --match_type pairs --FeatureMatching.num_threads $T --TwoViewGeometry.min_num_inliers 15 --TwoViewGeometry.max_error $([ $LI = 1 ] && echo 2.5 || echo 3); echo "照合 $((SECONDS-t0))s"; mkdir $W/glo
# 走行線を使う時(広いコース)は、ここまで。続きは ba_lidar.py
if [ "$LI" = 1 ]; then cp "$W/db.db" "$SP/db.db"; exit 0; fi
if [ ${#K[@]} -gt 1 ]; then run rig rig_configurator --database_path $W/db.db --rig_config_path $SP/rig.json
 run glo global_mapper --database_path $W/db.db --image_path $W/input --output_path $W/glo --GlobalMapper.num_threads $T --GlobalMapper.ba_refine_focal_length 0 --GlobalMapper.ba_refine_extra_params 0
else run glo mapper --database_path $W/db.db --image_path $W/input --output_path $W/glo --Mapper.num_threads $T --Mapper.multiple_models 1 --Mapper.max_num_models 6; fi
# 一番多くの写真がつながった組を使う
"$PYA" - "$W" "$SP" <<'P'
import sys,glob,struct,shutil,os; W,S=sys.argv[1:]; q=lambda m:struct.unpack('<Q',open(m+'/images.bin','rb').read(8))[0]; M=sorted((os.path.dirname(f) for f in glob.glob(W+'/glo/*/images.bin')),key=q); n=len(os.listdir(W+'/input')); print('できた組',[q(m) for m in M],'写真',n); b=M[-1]; shutil.rmtree(S+'/sfm',ignore_errors=True); shutil.copytree(b,S+'/sfm')
if q(b)<.9*n: print('注意: つながった写真が9割未満です。prompts/triage.txt の手順で原因を調べてください')
P
echo "位置 $((SECONDS-t0))s"
