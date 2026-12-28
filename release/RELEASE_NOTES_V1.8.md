# Release page for slope-cloud-v1.8 (text to paste)
Tag: `slope-cloud-v1.8`
Title: kiri slope cloud V1.8: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m)

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.7からの変更：朝と昼すぎの総量、調査地点の値を読み取る道具を追加しました**
- **朝（9時）と昼すぎ（15時）の総量**（`kiri_slope_cloud_500m_total_morning_afternoon.tif`、5〜10月）：気象台の目視と比べた誤差は、全国で2.4、九州で2.2、標高400 m以上で3.1ポイントです。山では、昼すぎに低い雲が増えます。
- **`kiri_points.R`・`kiri_points.py`**：緯度経度の表を渡すと、すべての層の値と使用上の注意を付けて返します。手元で動くので、希少種などの位置を外に出さずに使えます。
- **九州の山の確認**：地図作りに使っていない日照時間の平年値で、標高400 m以上の総量のずれは−0.5ポイント（95%区間 −1.8〜+0.9、7地点）でした。
- 昼すぎの250 m版は、場所の順位には使えますが、差の大きさは控えめです（九州で約3割小さい）。説明に書き加えました。
- ほかの地図はV1.7と同じです。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m, 250 m and 100 m). **Not a fog dataset.** V1.8 adds the total low-cloud estimate at 09:00 and 15:00 JST (mean error 2.4 percentage points at 144 weather stations, 2.2 in Kyushu, 3.1 above 400 m) and scripts in R and Python that add all layers to a table of survey points on your own computer. Sunshine normals not used for the maps put the offset of the total in the mountains of Kyushu at −0.5 points (95% interval −1.8 to +0.9). All other maps are the same as in V1.7.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
