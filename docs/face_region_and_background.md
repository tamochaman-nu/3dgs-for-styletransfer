# 顔領域への限定と背景除去：提案手法の処理と、既存手法との比較条件の揃え方

対象：`style_transfer.py`（3DGS → 2D 画風変換 → 焼き込み）と、比較対象の既存 3DGS 画風化手法
（StyleGaussian、Instruct-GS2GS、GaussCtrl など、COLMAP データセットから開始する手法）。

## 1. 提案手法で顔・背景に関わる処理

処理は実行順に以下の 4 段階からなる。

| # | 段階 | 処理 | 該当箇所 |
|---|---|---|---|
| 1 | COLMAP 前 | **背景除去**：入力写真の背景を単色（`--bg_color`、既定は白）で塗りつぶす。rembg の `u2net_human_seg` で人物領域を推定し、α 合成する。切り抜きやリサイズはしないので、カメラ幾何は変わらない。 | `--remove_background`, `style_pipeline/background_removal.py` |
| 2 | 3DGS 学習後 | **3D 顔領域への刈り込み**：COLMAP の疎点群と各画像の顔検出（OpenCV DNN res10）から、顔を囲む 3D の球（中心は顔の点群の中央値、半径は 90 パーセンタイル × 1.6）を求め、球の外のガウシアンを削除する。 | `--face_only`, `style_pipeline/face_region.py` |
| 3 | 2D 変換 | **視点ごとの正方形クロップ**：各レンダで顔枠を検出し、一辺「顔枠の長辺 × `face_crop.scale`」の正方形を切り出す。これを 256 px で変換し、元の位置に貼り戻す。顔が検出できない視点は除外する。 | `style_pipeline/ddpm_bridge.py` の `stylize()` |
| 4 | 焼き込み | **背景色とクロップ内損失**：レンダの背景を `--bg_color` で描き、損失は各視点のクロップ範囲内だけで計算する。`feat/stroke-baking` ブランチでは、形状の最適化とガウシアンの追加（densification）も行う。 | `bake_and_optimize_color()` |

このうち 1 と 2 は「どの領域を再構成・評価するか」を決める処理で、手法の入力条件にあたる。
3 と 4 は提案手法の変換・焼き込みの工夫であり、手法そのものに属する。

## 2. 既存手法の入力（COLMAP データセット）へ反映できるもの

| 処理 | COLMAP 側への反映 | 理由 |
|---|---|---|
| 1. 背景除去 | **反映済み** | COLMAP の前に適用しているため、`colmap/images` は背景除去後の画像になっている。 |
| 2. 3D 顔領域 | **反映できる**（`export_colmap_face.py`） | 顔領域は 3D の球として決まっている。これを各カメラから見たマスクとして画像に適用し、疎点群も同じ球で絞り込む。カメラ・姿勢は変えないので、幾何は元のデータセットと同一。 |
| 3. 視点ごとの正方形クロップ | **反映しない** | 下記 2.2 を参照。 |
| 4. 焼き込みの背景・損失範囲 | 対象外 | 提案手法の最適化の設計で、入力データではない。 |

### 2.1 `export_colmap_face.py`（顔領域の COLMAP データセット）

`--face_only` で実行した出力ディレクトリから、既存手法がそのまま読み込める COLMAP データセットを作る。

1. 実行時と同じ顔の球を、同じパラメータで計算し直す（`compute_face_region`）。
2. 実写の 3DGS を球で刈り込み、各 COLMAP カメラからそのα（不透明度）を描画する。
3. α ≥ 0.5 の領域を 4 px 膨張し、縁をぼかしたものをマスクとする。マスクの外を背景色（既定は白）で塗りつぶす。
4. 疎点群（`points3D.bin`）を同じ球の内側に絞る。初期化用の `points3D.ply` もそこから作り直す。`images.bin` は姿勢をそのまま残し、削除した点への参照だけを外す。
5. 刈り込んだ実写 3DGS も `pretrained/` に保存する。学習済み 3DGS から始める手法の初期値に使う。

```bash
cd ~/3dgs-for-styletransfer
docker compose run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$(pwd)/export_colmap_face.py:/workspace/export_colmap_face.py" \
    -v "$(pwd)/export_bench.py:/workspace/export_bench.py" \
    -v "$(pwd)/style_pipeline:/workspace/style_pipeline" \
    --entrypoint python3 style-transfer export_colmap_face.py \
    --model_dir /workspace/output/sample02-styleid1 \
    --out /workspace/output/sample02-styleid1_colmap_face
```

docker compose のサービスとしても実行できる（`docker-compose.yml` の `export-colmap-face`）。

```bash
cp .env.example .env   # EXPORT_FACE_SRC / EXPORT_FACE_DST_DIR / EXPORT_FACE_DST を設定
docker compose run --rm export-colmap-face                          # .env の値で実行
docker compose run --rm export-colmap-face sample04 sample04_face   # 引数で指定（.env より優先）
docker compose run --rm export-colmap-face sample04 sample04_face --dilate_px 6   # オプションの上書き
```

- 入力（SRC）は `./output` からの相対パス。
- 出力（DST）は `EXPORT_FACE_DST_DIR`（ホスト側のディレクトリ、例 `~/DiffStyle3D/data`）の中に作られる。
- マスクや顔領域のオプションは `docker-compose.yml` の `environment` で設定する。
- ホストのユーザー権限で実行するので、出力は root 所有にならない。

出力（`--out`）：

```
images/{name}                 マスク適用後の画像（元と同じ名前・形式）
masks/{stem}.png              使用したマスク（白 = 残した領域）
sparse/0/cameras.bin          元のまま
sparse/0/images.bin           姿勢は元のまま。削除した点への参照は -1
sparse/0/points3D.bin, .ply   顔の球の内側の点
pretrained/point_cloud/iteration_*/point_cloud.ply   刈り込み済みの実写 3DGS
```

sample02-styleid1 での実行結果：
- ガウシアン：204,979 → 31,012（パイプラインの `--face_only` と同数）
- 疎点群：15,332 → 2,156
- 91 画像すべてに顔領域あり（画像面積の平均 17%、最小 12%）
- 3DGS のデータ読み込み（`readColmapSceneInfo`）で、91 カメラ・2,156 点として読めることを確認済み

注意点：
- **顔パラメータは実行時と一致させる。** `--face_conf_threshold` などは `style_transfer.py` の既定値を前提にしている。実行時に変えた場合は同じ値を渡す。
- **カメラは画像ごとに異なる内部パラメータを持つ。** 複数カメラの動画を入力にしたため、COLMAP を `single_camera 0` で実行している。既存手法のローダーが画像ごとの内部パラメータに対応しているか確認する（COLMAP 形式としては標準）。
- **白背景として学習させる。** マスク外を白にしたので、既存手法も背景を白として扱う設定で学習させる。そうしないと白い背景がガウシアンとして再構成される。たとえば graphdeco 系の 3DGS では `--white_background`、nerfstudio の splatfacto 系では背景色の設定を white にする。具体的なオプション名は各実装で確認すること。

### 2.2 視点ごとの正方形クロップを反映しない理由

- **主点がずれる。** 視点ごとに異なる位置で切り出すと、各画像の主点が中心から外れる。COLMAP 形式は主点のずれを表現できるが、graphdeco 系の 3DGS（およびそれを基にした StyleGaussian など）は主点を画像中心と仮定し、焦点距離（画角）しか使わない。主点がずれた画像を与えると幾何が崩れる。
- **手法の工夫に属する。** クロップは、2D 変換器（顔画像で学習した 256 px の DDPM）の入力分布に合わせるための提案手法側の工夫である。既存手法の 2D 編集器（InstructPix2Pix、ControlNet など）は画像全体を入力にする設計なので、入力をクロップに置き換えると比較対象の手法そのものを変えてしまう。
- **代わりにマスクで条件を揃える。** 2.1 のマスクにより、全手法が「同じ顔領域だけが写った、白背景の画像」から始まる。残る差は、画像中で顔が占める大きさの違い（提案手法はクロップで拡大、既存手法は画像全体）だけで、これは各手法の設計の差として扱う。

## 3. 比較時の推奨条件

| 項目 | 提案手法 | 既存手法 |
|---|---|---|
| 入力データ | 元の COLMAP（背景除去済み）＋ `--face_only` | `export_colmap_face.py` の出力 |
| 再構成の初期値 | 実写 3DGS を学習して刈り込み | 出力の疎点群から学習、または `pretrained/` の刈り込み済み 3DGS |
| 背景 | 白（`--bg_color 255,255,255`） | 白背景として学習 |
| 評価 | avatar-bench：`export_bench.py` で書き出して評価 | 同じ（同一カメラ・同一の orbit で書き出す） |

評価側（avatar-bench）は、テクスチャ系の指標で reference の α を使って白背景に合成してから比較する。そのため、手法ごとの背景の扱いの違いは評価値に影響しにくい。

## 4. 未対応・既知の制約

- `export_colmap_face.py` は `--face_only` で実行した出力を前提とする。`--face_only` なしの実行では背景除去のみが反映された元の COLMAP をそのまま使えばよい。
- 顔の球は COLMAP の疎点群から推定するため、点の少ない後頭部などは球の境界で切れる（マスク画像でも後頭部の一部が切れる）。提案手法の再構成範囲と同じなので、比較条件としては揃っている。
- マスクは実写 3DGS のαから作るため、3DGS の浮遊ノイズがある場所ではマスクが顔の外に少し広がることがある。
