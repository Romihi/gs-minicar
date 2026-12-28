# gs-minicar

ミニカーの車載カメラの録画から、コースの3Dモデル（3D Gaussian Splatting）、壁の線、2D地図を生成するパイプラインです。自己位置の記録や LiDAR は必要ありません。

![左は実際の走行、中央は同じ位置から描いた3D、右はコース上の車の位置](docs/images/drive.gif)

コースAを1周した様子です（等速、約7秒）。左は車載カメラの実写、中央は同じ位置・姿勢から描画した3Dモデル、右は車両の位置です。

## 動作環境

- Linux（x86_64）または Windows の WSL2
- NVIDIA GPU（Ampere 世代以降。8 GB で動作を確認）
- NVIDIA ドライバー 575 以降

詳細は [docs/SETUP.md](docs/SETUP.md) を参照してください。

## 使い方

```bash
git clone https://github.com/Romihi/gs-minicar.git
cd gs-minicar
bash setup/setup.sh        # 環境を構築する（初回のみ）
bash setup/check.sh        # すべて OK になることを確認する

ln -s /録画/の/フォルダ data/course_a
bash pipeline/run.sh courses/course_a.json
```

結果は `work/course_a/` に出力されます。主な出力は `model.ply`（3Dモデル）、`walls.json`（壁）、`map.png`（2D地図）です。

![左は床面に投影した写真、右は仕上げた壁の線](docs/images/floor_walls.jpg)

左は、写真を床面に投影して真上から見た画像です。右の黄色い線は、この画像をもとに引き、元の写真と照合して仕上げた壁です。作業手順は [docs/PIPELINE.md](docs/PIPELINE.md) に記載しています。

## ドキュメント

| 文書 | 内容 |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | 環境構築の手順、導入するソフトウェアとバージョン、トラブルシューティング |
| [docs/DATA.md](docs/DATA.md) | 録画データの形式、撮影方法、設定ファイルの書き方 |
| [docs/PIPELINE.md](docs/PIPELINE.md) | 各工程の内容、壁の線の仕上げ、精度評価 |
| [docs/KNOWHOW.md](docs/KNOWHOW.md) | 7コースの再構築で得た知見（画質、カメラの台数、実データの混ぜ方、失敗例） |
| [prompts/](prompts/) | エージェントに依頼する作業（壁の線引きなど）のプロンプト |

## ディレクトリ構成

```
setup/       環境構築と点検のスクリプト、バージョン固定ファイル、InstantGS のパッチ
pipeline/    録画から壁の生成までの処理。run.sh が順に実行する
wall_lines/  壁の線の仕上げと、LiDAR による評価
courses/     コースごとの設定ファイル
prompts/     エージェント用のプロンプト
docs/        ドキュメントと画像
data/ work/  録画と出力（Git の管理対象外）
```

## 動作検証

RTX 4060 Laptop（8 GB）と WSL2（Ubuntu 24.04）で2つの録画を再構築し、以前の結果を再現できることを確認しました。

![左は実写、右は同じ位置から描画した3Dモデル](docs/images/real_vs_3d.jpg)

左は実写、右は同じ位置から描画した3Dモデルです（コースA、カメラ4台。検証より前に作成したモデル）。実写の薄いグレーの部分は、学習から除外した自車の車体です。

| 評価項目 | コースA（カメラ4台） | コースB（カメラ1台） |
|---|---|---|
| 車載カメラの写真 | <img src="docs/images/course_a.jpg" width="300" alt="コースAの車載カメラの写真"> | <img src="docs/images/course_b.jpg" width="300" alt="コースBの車載カメラの写真"> |
| 設定ファイル | [`course_a.json`](courses/course_a.json) | [`course_b.json`](courses/course_b.json) |
| 位置を推定できた写真 | 2,600 / 2,600 枚 | 690 / 700 枚 |
| 再投影誤差 | 0.5〜0.6 px | 0.66 px |
| 画質（PSNR。車体と人物を除く） | 28.8 dB（以前の結果 28.6 dB） | 27.7 dB（以前の結果 27.7 dB） |
| LiDAR で測った壁のうち、自動検出の線が10 cm以内にある割合 | 92%（縮尺の補正後） | 評価なし（LiDAR の記録なし） |
| 補正前の縮尺 | 約8%過小 | 約25%過小（カメラの高さからの推定） |
| 処理時間 | 約22分 | 約45分 |

この表は、`cpu` 環境のみ Windows 版の同じバージョンの Python で代替した結果です。これとは別に、`setup.sh` で構築した環境だけを使い、クローン直後の状態からコースAを再構築しました。結果は、位置を推定できた写真が2,600枚すべて、画質が28.6 dB、壁の割合が90%（縮尺の補正前）、処理時間が約33分でした。

### 既知の制限

- **縮尺は自動では定まりません。** 再構築のたびに変わるため、実寸または LiDAR をもとに `unit_m` を毎回設定してください。
- **未使用の PC での環境構築は未検証です。** 検証は、同じ PC の WSL に新しく作ったフォルダで行いました。
- `instantgs` と `colmap` の環境は、検証した PC に保存済みのパッケージから構築しました。固定した363個のパッケージ（計4.8 GB）が配布元で入手できることは確認済みです（2026-12-28 時点）。

## 使用しているソフトウェアとモデル

| 名称 | 用途 | ライセンス |
|---|---|---|
| [InstantGS](https://github.com/jonggul2/InstantGS) | 3Dモデルの学習 | Apache-2.0 |
| [COLMAP](https://colmap.github.io/) | カメラ位置の推定 | BSD-3-Clause |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny)（tiny） | 人物と他車の検出 | Apache-2.0 |
| [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-small)（small） | 人物と他車の領域抽出 | Apache-2.0 |
| [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)（Small） | 奥行きの推定 | Apache-2.0 |

いずれもこのリポジトリには同梱せず、`setup/setup.sh` が配布元から取得します。`setup/instantgs_mask.patch` は、マスクに対応させるための InstantGS への変更です。その他の依存パッケージとバージョンは、`setup/` のバージョン固定ファイルに記載しています。

## ライセンス

このリポジトリのコードと文書は、[Apache License 2.0](LICENSE) で提供します。`setup/instantgs_mask.patch` は、同じ Apache License 2.0 で公開されている InstantGS を変更するものです。

上の表のソフトウェアとモデルには、それぞれのライセンスが適用されます。
