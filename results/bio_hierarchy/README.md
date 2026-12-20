# 日本の霧頻度と生物情報の広域補正

[固定MCI抽出](https://github.com/zuizui0223/kiri/actions/runs/50561367265) → [地域除外検証](https://github.com/zuizui0223/kiri/actions/runs/50561505362)。bio_mci.py と bio_hier.py を使用。入力runは .github/workflows/bio_mci.yml と bio-hier.yml に固定。成果物には有効期限あり。

主比較は2024年の95局、7地域。既存の[全国観測](https://github.com/zuizui0223/kiri/actions/runs/50556702125)のNOAA METAR、03/09/15/21時JST付近、FGまたはFZFGかつ視程1 km未満。10か月200報以上。2025年は8月までの部分年、7か月130報以上、2024年局に対応する地点のみ使用。同年内で再学習する感度分析。既往解析と同じ地域を使うため完全な新規外部検証ではない。

- MCI は凍結コード0ece1c6の point_layers と全球月別集計49945854061を局のGLO-90標高に適用した年間指数。山地マスク外も含む地点抽出。2024年は最下層代用割合の中央値97.5%、代用なし5局、標高200 m以上8局。平年指数と単年の実測割合で時間尺度が異なる。
- cal はMCIを訓練地域でリッジ較正。broad はMCIに25 kmの生物・対照群格子数を加える。[全国集計](https://github.com/zuizui0223/kiri/tree/analysis/japan-epiphytes-20261220/results/jp_epiphytes) の2023年までの記録。legacy は精度不明か1 km以内、1000 は明記のみ。広義3群はUsnea等、Meteoriaceae・Lejeuneaceae、コケシノブ科。対照群はParmelia、Hypnum、Dryopteris。log1p変換。未記録には未検出を含む。
- full はbroadの訓練残差を地域ごとに中心化し、同様に中心化した標高・3 km周辺比の窪み・湿潤時の風上1–5 km高低差と風速の積（高低差はasinh変換）・露点差・下層雲量・形成条件・夜間報告割合の地点平均で回帰。評価地域の説明変数のみで局所補正を平均ゼロにし広域予測へ加算。全回帰は訓練内標準化、α=10、最終予測を0–1に制限。physical は生物なし、control は対照群のみ、bio は指標群のみで同じ2段階推定。地形入力が90 mで、90 m間隔の観測検証ではない。
- 評価地域全体と評価局から50 km以内を訓練から除外。今回50 kmで追加除外なし。各地域のRMSE、地域平均誤差を引いたRMSE（ともにポイント）、Spearman順位相関を等重み平均。gains はfullの改善が正、7地域を固定予測のまま1万回再抽出した95%範囲。regions は主比較のみ。metrics は全仕様。

未較正MCI比では誤差が下がったが、calよりfullは両誤差が大きい。physicalに対する順位上昇も再現せず。生物補正は製品に採用しない。山岳での独立検証が必要。
