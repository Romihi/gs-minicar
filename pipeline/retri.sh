# 与えた位置で点を作り直す。retri.sh <名前> <入力> <出力> <ゆるさ px> <ゆるさ 度>
set -eo pipefail; . "$(dirname "$0")/../env.sh"; W=$GSM_HOME/data/$1; SP=$GSM_ROOT/work/$1/recon; rm -rf $W/k $W/$3; cp -r $SP/$2 $W/k; mkdir $W/$3
colmap_ point_triangulator --database_path $W/db.db --image_path $W/input --input_path $W/k --output_path $W/$3 --clear_points 1 --refine_intrinsics 0 --Mapper.tri_create_max_angle_error $5 --Mapper.tri_continue_max_angle_error $5 --Mapper.tri_merge_max_reproj_error $4 --Mapper.tri_complete_max_reproj_error $4 --Mapper.filter_max_reproj_error $4 > $W/tri.log 2>&1 || { tail -5 $W/tri.log; exit 1; }
rm -rf $SP/$3; cp -r $W/$3 $SP/$3
