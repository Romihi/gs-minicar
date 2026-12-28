# 処理手順

## 実行方法

```bash
bash pipeline/run.sh courses/<名前>.json              # 全工程を実行する
bash pipeline/run.sh courses/<名前>.json train        # train 以降を実行する
bash pipeline/run.sh courses/<名前>.json ba gain      # ba から gain までを実行する
```

## 工程一覧

| 工程 | 処理内容 | 確認する点 |
|---|---|---|
| `prep` | 走行中の区間からぶれの少ない写真を選び、自車の車体をマスクする | `recon/bodychk.png` の右の列で、車体だけが暗く表示されていること |
| `sfm` | 特徴点の抽出と照合を行い、カメラ位置を推定する（COLMAP） | 位置を推定できた写真が全体の9割以上であること |
| `ba` | 「前方カメラの高さは一定」という条件を加えてカメラ位置を最適化し、床を z = 0 に合わせる | 再投影誤差が 1 px 以下であること、`recon/diag.png` |
| `gain` | 写真ごとの明るさの差を推定する | – |
| `seg` | 人物と他車の領域を抽出する | `recon/seg/` の画像を数枚確認する |
| `rect` | 魚眼画像を平面画像に切り出し、学習データを作成する。8枚に1枚を評価用とする | – |
| `train` | InstantGS で学習し、評価用の写真で画質を測定する | `score.json` |
| `depth` | 写真1枚ごとに奥行きを推定する。**すべてのカメラを使用する** | – |
| `walls` | 奥行きと3Dモデルの両方から壁を生成する | `map.png`、`report.json` |

### マスクの確認

![車体と人物のマスク](images/mask.jpg)

暗い部分は `prep` がマスクした車体、赤い部分は `seg` がマスクした人物です。どちらも学習から除外されます。人物や他車がマスクされずに残っていないことを確認してください。

## 出力ファイル（`work/<名前>/`）

| ファイル | 内容 |
|---|---|
| `model.ply` | 3Dモデル（標準の 3DGS 形式。ビューワーやシミュレーターで使用する） |
| `model_raw.ply` | 3Dモデル（InstantGS の独自形式） |
| `walls.json` | 壁の点（m）。確定した `confirmed` と、確認が必要な `check_*` に分かれる。`map_from_model` は3Dモデルから地図への座標変換 |
| `map.png`、`map.yaml` | 2D地図（1 px あたり 2 cm、ROS の地図形式） |
| `score.json` | 評価用の写真で測定した画質。車体と人物を除いた `psnr_visible` を参照する |
| `results.json` | InstantGS が出力する評価結果。マスクした領域も含むため、値は低くなる |

## 壁の線の仕上げ

自動検出した壁の一部は、確認が必要な状態で残ります。最終的な壁の線は、人またはエージェントが引きます。

```bash
. ./env.sh; n=<名前>
STEP=1 OUT=poses_all.npz $PYC pipeline/export_poses.py work/$n/recon baD   # 全写真のカメラ位置を書き出す
$PYC wall_lines/bev.py $n                                                  # 床面に投影した画像を作成する
```

1. **下書きを作成する。** `work/<名前>/lines/bev2x.png` を見ながら壁の下端をなぞり、`draft.json` に記録します。エージェントに依頼する場合は `prompts/wall.txt` を使用し、`{X0}` などを `bev.py` が表示する値で置き換えます。
2. **写真と照合して修正する。** 線を元の写真に重ねて確認します。エージェントに依頼する場合は `prompts/overlay.txt` を使用します。
   ```bash
   $PYC wall_lines/overlay.py $n work/$n/lines/draft.json chk 2.5,-1.0 -3.0,0.5
   ```
3. **壁の下端に自動で合わせる。** 結果は `lines/fit.json` に出力されます。
   ```bash
   $PYC wall_lines/refine.py $n work/$n/lines/draft.json
   ```

手順2は省略しないでください。コースAで手順2を省いて手順3を実行したところ、LiDAR で測った壁との一致率は83%から79%に下がりました。

### 床の高さの確認

手順3の前に、床の高さが正しいことを必ず確認してください。数 cm の誤差があると、自動で合わせた線の精度がかえって低下します。

```bash
for z in -.04 -.02 0 .02; do ZF=$z TAG=_$z $PYC wall_lines/refine.py $n work/$n/lines/draft.json | tail -1; done
```

各実行結果の最終行を比較し、「写真ごとのばらつき」が小さく「段差の強さ」が大きい高さを選んで、対応する `fit_<高さ>.json` を使用します。数値だけでは判断できない場合があるため、`overlay.py` の画像でも確認してください。

コースAを再構築した際は、補正なしの一致率が71%、床を 2 cm 下げた場合は91%でした。

## LiDAR による精度評価（LiDAR の記録がある場合）

```bash
$PYC pipeline/lidar_scale.py courses/$n.json baD      # 縮尺を確認する。1.00 であれば正しい
$PYC wall_lines/check_lidar.py $n work/$n/lines/fit.json
```

`lidar_scale.py` が出力する縮尺が 1 から離れている場合は、`unit_m` にその値を掛け、`run.sh courses/<名前>.json walls` から再実行します。LiDAR の記録がない場合は、写っている物の実寸をもとに同じ補正を行います。

## カメラ1台の録画の扱い

カメラが1台の場合、1周する間に傾きの誤差が蓄積し、コースの形状が閉じません。このため `ba` の工程では、カメラ位置を平らな床の上に補正し、3D点を作り直したうえで、緩い条件から段階的に最適化する処理を自動で追加します。

縮尺も定まらないため、3Dモデル上で実寸の分かる物を測り、`unit_m` を設定してください。床の高さにも誤差が生じやすく、コースBでは `floor_z` を手動で補正しました。
