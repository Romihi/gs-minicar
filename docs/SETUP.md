# 環境構築

Linux、または Windows の WSL2 で動作します。InstantGS が Linux と NVIDIA GPU を前提としているため、Windows 単体、macOS、Jetson には対応していません。

## 動作要件

| 項目 | 要件 | 検証した環境 |
|---|---|---|
| OS | Linux（x86_64）または WSL2 | WSL2 の Ubuntu 24.04.1 |
| GPU | NVIDIA Ampere 世代以降 | RTX 4060 Laptop（8 GB） |
| NVIDIA ドライバー | 575 以降 | 591.74 |
| メモリ | – | 15 GB（WSL への割り当て） |
| ディスクの空き容量 | 30 GB 以上を推奨 | – |
| コマンド | `git`、`curl`、`tar` | – |

CUDA とコンパイラは構築する環境に含まれるため、別途インストールする必要はありません。

## 1. WSL2 の準備（Windows のみ）

管理者権限の PowerShell で次のコマンドを実行し、PC を再起動します。

```powershell
wsl --install -d Ubuntu-24.04
```

NVIDIA ドライバーは **Windows 側にのみ** インストールします。WSL 側にはインストールしないでください。以降の作業は、すべて Ubuntu 上で行います。

```bash
sudo apt update && sudo apt install -y git curl tar
nvidia-smi    # GPU の名前が表示されることを確認する
```

## 2. 環境の構築

```bash
git clone https://github.com/Romihi/gs-minicar.git
cd gs-minicar
bash setup/setup.sh     # 約 6 GB をダウンロードする。中断した場合は、再実行すると続きから再開する
bash setup/check.sh     # すべて OK になることを確認する
```

環境は `~/gs-minicar-env` に構築されます。変更する場合は、`setup.sh` と `run.sh` のどちらを実行する前にも `export GSM_HOME=/任意の/パス` を実行してください。**WSL では `/mnt/c` 以下を指定しないでください。** ファイルの読み書きが遅くなります。

アンインストールするには、`~/gs-minicar-env` を削除します。AI モデルのみ `~/.cache/huggingface` に保存されます。

## 構成

依存関係を1つの Python 環境にまとめられないため、4つの環境に分けています。

| 環境 | 主なソフトウェア | 用途 | バージョンの固定 |
|---|---|---|---|
| `instantgs` | Python 3.11、PyTorch 2.8.0、CUDA 12.9、gcc 11 | 3Dモデルの学習 | `setup/instantgs.lock.txt`（ビルド番号まで固定） |
| `colmap` | COLMAP 4.2.1（CUDA 版） | カメラ位置の推定 | `setup/colmap.lock.txt`（ビルド番号まで固定） |
| `ai` | torchvision 0.23.0、transformers 4.57.6、OpenCV 5.1 | 人物と他車の領域抽出、奥行きの推定 | `setup/requirements-ai.txt` |
| `cpu` | Python 3.12、pycolmap 4.2.1、numpy 2.5.5、scipy 1.18.1 | カメラ位置の最適化、壁の生成 | `setup/requirements-cpu.txt` |

### InstantGS

[jonggul2/InstantGS](https://github.com/jonggul2/InstantGS) のコミット `e2a14b9` に `setup/instantgs_mask.patch` を適用してビルドします。

公開されている InstantGS は、マスクに対応していません。このパッチは「値が奇数の画素を学習から除外する」処理を追加します。`pipeline/mkmask.py` が、学習に使う画素を偶数に、除外する画素を奇数に変換します。

### AI モデル

| モデル | 用途 | バージョンの固定 |
|---|---|---|
| `IDEA-Research/grounding-dino-tiny` | 人物と他車の検出 | リビジョン |
| `facebook/sam2.1-hiera-small` | 検出した対象の領域抽出 | リビジョン |
| `depth-anything/Depth-Anything-V2-Small-hf` | 奥行きの推定 | リビジョンと SHA-256 |

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| `check.sh` が `NG` を表示する | 直後に表示される理由を確認する。ログの全文は `~/gs-minicar-env/logs/` にある |
| `nvidia-smi` が動作しない | Windows 側のドライバーを更新し、`wsl --shutdown` を実行してから Ubuntu を開き直す |
| InstantGS のビルドに失敗する | メモリ不足の可能性が高い。`MAX_JOBS=2 bash setup/setup.sh igs` で並列数を減らす |
| `CUDA out of memory` が発生する | GPU を使用しているほかのプログラムを終了する。GPU を使う処理は同時に実行しない |
| 固定したパッケージが配布元から削除された | `instantgs` は InstantGS の `environment.yml` から、`colmap` は `conda-forge` の `colmap=4.2.1` から環境を作り直す |
