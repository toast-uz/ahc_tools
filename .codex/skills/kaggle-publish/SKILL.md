---
name: kaggle-publish
description: Kaggleコンペで、ユーザーがNotebookの生成・アップロードやdatasetの作成・更新を明示的に依頼したとき、ローカルのPythonソースから機械的にNotebookを生成し、privateを既定として差分だけpushする。競技への提出は行わない。
---

# kaggle-publish

Kaggle の Notebook・dataset をローカルソースから安全に公開・更新するための skill。

## 使うタイミング
- コード提出コンペ・シミュレーションコンペで、提出用 Notebook を作成・更新したいとき。
- モデル重み・ライブラリの wheel・前処理済みデータを dataset として登録・更新したいとき。
- 提出前の Kaggle 上での動作確認（保存実行）を依頼されたとき。

## MUST
- アップロード・リモート実行は、ユーザーが明示的に依頼したときだけ行う。ローカルの生成・確認だけでは push しない。
- Notebook と dataset は private で作成する。public 化はユーザーの明示依頼があるときだけ行う。
- Notebook は通常の `.ipynb` とし、プログラムは読めるコードセルに置く。Base64 やアーカイブに埋め込まない。
- Notebook はローカルの Python ソースから機械的に生成する。リポジトリに規約があればそれに従い、なければ次のマーカーを既定とする（マーカー文は英語）。
  - `# @notebook-overview: TITLE | SUMMARY`
  - `# @notebook-cell: ORDER | TITLE | EXPLANATION`（次のマーカーかファイル末尾でブロックが閉じる）
  - `# @notebook-asset: ORDER | TITLE | EXPLANATION | PACKAGE_RELATIVE_PATH`
- 生成スクリプトは見出し・説明・ブロック境界を独自に作らず、マーカーをそのまま変換する。
- Notebook 内のコードコメントと Markdown 説明は英語で書く。各コードブロックの前に、初学者にも分かる短い説明を置く。
- push 前に、ローカル生成物と Kaggle 上の最新版を比較し、ソースか添付物に差分があるときだけ push する。
- dataset の更新は `kaggle datasets version`、新規作成は `kaggle datasets create`（private 指定）を使う。Notebook は `kaggle kernels push` を使う。引数は `kaggle <cmd> -h` で確認する。
- コード提出の制約を push 前に確認する：インターネット無効、実行時間上限、GPU 有無、入力パス（`/kaggle/input/...`）、出力ファイル名。依存ライブラリは dataset の wheel から offline でインストールする。
- push した Notebook／dataset の版数を、ローカルの commit hash・設定版数・CV とあわせて記録する。
- AHC 流の Rust／C++ ソルバー・エージェントを Kaggle で動かす場合:
  - Kaggle の実行環境（Linux x86_64）向けにビルドする。ローカル（macOS）の実行ファイルは使えない。リポジトリにビルド・パッケージ用スクリプト（例 `submit.py`、`eval.py package`）があればそれを使い、なければクロスビルド（例 `cargo zigbuild --release --target x86_64-unknown-linux-gnu`）を提案する。
  - 実行ファイルは提出アーカイブか dataset の添付物として置き、Notebook のコードセルに Base64 で埋め込まない。再現のため、対応するソースの commit hash を記録する。
  - Python 側のラッパーから呼ぶ場合は、入出力形式・タイムアウト・異常終了時のフォールバック動作を確認する。フォールバックで不具合を隠さず、ログに残す。
  - push 前に、Linux 向けバイナリがローカルと同じ入力で同じ出力を返すことを確認する（Docker 等が使えない場合は Kaggle 上の保存実行で確認する）。

## SHOULD
- 既定は「公開例データでの高速保存」とし、全推論の保存実行はユーザーが end-to-end テストを依頼したときに行う。
- 実行時間は Kaggle 上の環境（CPU 数・GPU 種別）で見積もり、上限に対する余裕を報告する。
- ローカル実行と Kaggle 上の出力を同じ入力で比較し、一致を確認する。
- 公開用の生成・差分比較・push は1つのスクリプト（例 `scripts/publish_kaggle_resources.py`）にまとめ、手作業の手順を増やさない。

## FORBIDDEN
- 競技への提出（UI／API／CLI、`kaggle competitions submit` を含む）を行わない。提出はユーザーが手動で行う。例外は、リポジトリの `AGENTS.md` が提出スクリプトの利用を明示的に許可し、かつユーザーがその回の提出を明示的に依頼した場合だけとする。AtCoder 用の `ahc-submit`（`cargo compete submit`）は使わない。
- ユーザーの明示依頼なしに Notebook・dataset を public にしない。
- ユーザーの明示依頼なしに Notebook をアップロード・実行しない。
- 認証情報（`kaggle.json`、API トークン）を Notebook・dataset・ログに含めない。
- 規約で許可されていない外部データ・モデルを dataset に含めない。

## OUTPUT
- 生成・更新したファイルと、push の有無（差分なしで skip した場合はその旨）
- Notebook／dataset の URL・版数・公開範囲（private）
- 版数の対応（ローカル commit hash・設定版数・CV）
- Kaggle 上の実行状態と実行時間（実行した場合）
- ユーザーが手動提出する際の案内（提出対象の Notebook 版数、期待 CV、LB 予測があればその値）
