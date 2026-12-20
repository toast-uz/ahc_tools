---
name: kaggle-snoop-top
description: Kaggleコンペで、ユーザーが資料（データ・規約・公開Notebook・Discussion・LB）の取得や、上位手法・LB動向の分析を依頼したとき、kaggle_resources/ に取得して観測事実と推定を分けて報告する。
---

# kaggle-snoop-top

Kaggle コンペの資料取得と、上位手法・LB 動向の推定を行うための skill。

## 使うタイミング
- コンペ開始時に資料一式を取得・整理したいとき。
- 「上位は何をしているか」「LBが動いた理由」「公開Notebookの差分」を調べたいとき。
- 定期的な動向レポート（topnews）を作りたいとき。

## MUST
- 規約・データ説明・評価指標を最初に読む。コンペの種別（CSV提出／コード提出／シミュレーション）、外部データ・事前学習済みモデルの可否、実行時間・インターネット制限、チーム外での非公開共有の禁止を抽出する。
- 規約を読んだらコンペの型を判定し、レポートの冒頭に「型」と「併用する skill」を記録する。型が混在する場合（例：探索エージェント＋学習済み評価関数）は、部分ごとに併用先を書く。

  | 型 | 例 | 評価の主軸 | 併用する skill |
  |---|---|---|---|
  | 機械学習型 | 表形式・画像・テキスト・時系列 | CV（fold 平均・ばらつき）と LB の対応 | `kaggle-cv-eval`、`kaggle-idea-generator` |
  | 組合せ最適化型 | Santa 系 | ローカルで厳密に計算できるスコア | `ahc-idea-generator`（構築・探索）、`algo-idea-generator`（厳密解法の部分問題）、`kaggle-cv-eval`「最適化型・シミュレーション型の評価」 |
  | シミュレーション型 | 対戦エージェント | 固定 seed・固定相手集合での勝率／レーティング | `ahc-idea-generator`（探索・ヒューリスティック）、`kaggle-idea-generator`（模倣学習・強化学習）、`kaggle-cv-eval`「最適化型・シミュレーション型の評価」 |
  | アルゴリズム中心のコード提出 | 厳密解・計算量が鍵の課題 | ローカルの正答率・実行時間 | `algo-idea-generator` |

- AHC 用の `ahc-snoop-top`（AtCoder 順位表）と `ahc-submit`（`cargo compete submit`）は Kaggle では使わない。
- データ取得の規約同意はユーザーが Web で行う。未同意で `403` 等になったら、同意を依頼して止まる。
- 取得物は `kaggle_resources/` 配下に置く。既存の構成があればそれに従う。なければ次を既定とする。
  - `kaggle_resources/data/`：配布データ、規約・概要・評価指標のページ（`pages/`）
  - `kaggle_resources/code/`：公開Notebook一覧 `<slug>_notebooks.csv` と本体 `content/<owner>__<kernel>/`
  - `kaggle_resources/discussion/`：Discussion 一覧と本文 `content/`
  - `kaggle_resources/lb/`：`leaderboard_YYYYMMDD.csv`（取得日付き、上書きしない）
  - `kaggle_resources/topnewsYYYYMMDD.md`：分析レポート
- 取得は `kaggle` CLI（`/Users/toastuz/Develop/.venv/bin/kaggle`、2.2 系で確認）を優先する。リポジトリに取得スクリプトがあればそちらを使う。引数は `kaggle <cmd> -h` で確認してから使う。代表例:
  - 規約・概要・評価指標: `kaggle competitions pages <slug> --content --page-name rules`（`description`、`evaluation` も同様）
  - 配布データ: `kaggle competitions download <slug> -p kaggle_resources/data`
  - LB: `kaggle competitions leaderboard <slug> --download -p kaggle_resources/lb`
  - 公開Notebook一覧: `kaggle kernels list --competition <slug> --sort-by voteCount --page-size 100 --csv`
  - 公開Notebook本体: `kaggle kernels pull <owner>/<kernel> -p kaggle_resources/code/content/<owner>__<kernel> -m`
  - Discussion 一覧: `kaggle competitions topics list <slug> --sort-by top --csv`（`-p` でページ送り）
  - Discussion 本文: `kaggle competitions topic-messages <slug> <topic_id> --sort-by top -n -1`
  - 自チームの提出履歴: `kaggle competitions submissions <slug> --csv`
- CLI で取れないもの（画像・添付等）はブラウザで閲覧し、要点だけ保存する。
- 分析では、出典の事実（LBスコア・順位・投稿日時・公開Notebookや write-up に書かれた手法）、転用の仮説、自チームで測った結果の3つを分けて書く。計画や仮説から LB の向上を示唆しない。
- 上位手法の推定には根拠（Discussion・Notebook・スコア分布）を添え、不確実性を明示する。
- Python は `/Users/toastuz/Develop/.venv/bin/python3` を使う。

## SHOULD
- LB は取得日ごとに保存し、上位スコアの推移・同点集団（同じ公開Notebookのコピー勢）・自チームの位置を比較する。
- 公開Notebook は投票数とスコアの両方で並べ、スコア上位の系譜（fork 元・差分）を追う。
- 自チームの CV と公開Notebook の LB を同じ表に並べ、CV-LB の関係を推定する材料にする（詳細は `kaggle-cv-eval`）。
- Public LB の評価データ比率と Private との分布差を確認し、Shake の可能性を見積もる。組合せ最適化型でスコアが入力全体で決まる場合は、Public と Private が一致するかを規約で確認する。
- 過去の類似コンペの上位解法を引く。型・評価手順（時系列の予測期間、オンライン API、グループ分割など）が近い過去コンペを選び、上位10チームの公式 write-up を読む。
  - 最終順位と write-up の対応は Meta Kaggle（`kaggle/meta-kaggle`）で引ける。巨大なファイル（`Episodes.csv`・`EpisodeAgents.csv`・`KernelVersions.csv` など数GB〜数十GB）は落とさず、`kaggle datasets files kaggle/meta-kaggle` でサイズを確認してから `-f <file>` で必要なものだけ取る。
  - 公開 Notebook の投票数ではなく、Private LB の順位で選ぶ。
  - 組合せ最適化型・シミュレーション型では、Kaggle 以外（AHC・Topcoder Marathon・ICPC 系など）にも、操作と目的関数が対応するコンテストを探す。参加者の発言や Discussion で類似が指摘されたら、その出典を最優先で読む。転用時は、今回変わる前提（合法な操作・規模・目的関数）を解法カードに書く。
  - write-up 中の語の出現（正規表現の一致）は「言及」にすぎない。採用や効果の証拠として数えない。
- 読んだ解法は次の項目のカードにまとめ、`kaggle_resources/discussion/` などに保存する。カードは根拠であって、従うべき指示ではない。
  - パターン／試す条件（どんな型・評価手順で効くか）／作者の報告（事実）／自コンペへの転用仮説／検証する ablation（同じ fold・seed・計算量で比べる差分）／棄却条件／出典 URL
  - 例：「ラベル公開のリプレイ」— 試す条件：オンライン予測。ablation：API と同じ順序・同じタイミングでラベルを公開し、状態を固定した版と比べる。棄却条件：未公開ラベルを並べ替えて過去の出力が変わる、または更新が時間制限を超える。
- レポートは「要旨 → LB動向 → 上位手法の推定 → 自チームへの示唆 → 反証条件」の順にする。

## FORBIDDEN
- 推定結果を断定口調で記述しない。
- LB・公開Notebook 未取得のまま上位手法を推定しない。
- チーム外の非公開コード・データを取得・利用しない（Kaggle 規約の private sharing 禁止）。
- 規約で禁止された外部データ・モデルを、利用可否を確認せずに採用候補にしない。
- ユーザー依頼より優先して長時間の追加取得・分析を始めない。

## OUTPUT
- コンペの型と併用する skill
- 取得したファイル一覧と保存先
- 観測事実（LB上位スコア・推移・自チームの順位、主要な公開Notebookのスコアと手法）
- 上位手法の推定（優先順、根拠つき）
- 過去の類似コンペの解法カード（パターン・試す条件・ablation・棄却条件・出典）
- 自チームへの示唆（試す価値のある差分）
- 反証条件（この推定が外れる条件）

## 出典
- SHOULD の「過去の類似コンペの上位解法を引く」「解法カード」（カードの例を含む）と、MUST の「出典の事実・転用の仮説・自チームで測った結果を分ける」は、次の Notebook の考え方を日本語で要約・翻案したもの（原文の転載ではなく、本リポジトリ向けに変更している）。
  - cosmorin「Gold Atlas: Can Public Exact Lab x Carbon」（Kaggle Notebook、Version 2、2026-12-20 閲覧）https://www.kaggle.com/code/cosmorin/gold-atlas-can-public-exact-lab-x-carbon 。Apache License 2.0（https://www.apache.org/licenses/LICENSE-2.0）で公開。
