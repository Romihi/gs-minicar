# 3Dの学習と採点。train.sh <名前> [追加の設定...]  -> work/<名前>/model.ply(標準形式) model_raw.ply(InstantGS形式) results.json score.json
set -eo pipefail; . "$(dirname "$0")/../env.sh"; n=$1; shift; W=$GSM_HOME/data/$n; SP=$GSM_ROOT/work/$n/recon; O=$GSM_HOME/output/$n; t=$SECONDS; mkdir -p $W; rm -rf $W/d_m $W/m_m "$O"; cp -r $SP/d_m $W/
"$PYA" $GSM_ROOT/pipeline/mkmask.py $W/d_m $W/d_m/mask $W/m_m
A="--compact_box_mult 0.5 --lambda_dssim 0.65 --lambda_l2 15 --batch_sizes 8 2 --prune_min_opacity 0.01 --optimizer_prune_fraction 0.1 --lambda_opacity_entropy 0.001 --densify_grad_consistency_threshold_mult 1.15 --structure_child_scale_power 0.5 --densify_child_shrink 0.2 --densify_child_opacity_scale 0.5 --position_lr_final 0.000001 --scaling_lr_init 0.02 --scaling_lr_final 0.005"
# TRAIN_X 倍に、学習の予定表を丸ごと延ばす(広いコースは 12。回数だけ増やすと悪くなる)
X=${TRAIN_X:-1}; m() { local o=; for i in "$@"; do o="$o $((i*X))"; done; echo ${o# }; }
B="--iterations $(m 4800) --batch_size_until_iter $(m 2700) --sh_degree_iterations $(m 150 450 900) --structure_densification_interval $(m 300) --densification_interval $(m 120) --densify_from_iter $(m 180) --freq_stats_interval $(m 60) --opacity_reset_after_structure_densify $(m 150) --opacity_entropy_window $(m 300) --densify_until_iter $(m 2700) --prune_iterations $(m 1200 1350 1500 1650 1800 1950 2100 2250 2400 2550 2700 2850 3000)"
igs_ train.py -s $W/m_m -m $O --quiet --eval $A $B --res_downscales --res_downscale_until_iter "$@" > $W/train.log 2>&1 || { tail -20 $W/train.log; exit 1; }
igs_ render.py -m $O --quiet > $W/render.log 2>&1 || { tail -20 $W/render.log; exit 1; }
D=$GSM_ROOT/work/$n; cp $O/point_cloud/*/point_cloud.ply $D/model_raw.ply; "$PYA" $GSM_ROOT/pipeline/to_standard_ply.py $D/model_raw.ply $D/model.ply; cp $O/results.json $D/; "$PYA" $GSM_ROOT/pipeline/score.py $O $W/d_m $D/score.json; echo "学習と採点 $((SECONDS-t))s"
