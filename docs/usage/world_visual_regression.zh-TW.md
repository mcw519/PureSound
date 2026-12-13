# 聲學世界視覺回歸測試

[English](world_visual_regression.md)

在本機啟動具備內建場景的 Playground。這項測試需要 Playwright 與 Chromium。若要與基準截圖比較，另需 Pillow。

```sh
python -m pip install playwright Pillow
python -m playwright install chromium
puresound web --host 127.0.0.1 --port 7860 --no-history
```

在另一個終端機由專案根目錄執行，檢查排版及擷取截圖。

```sh
python -m tools.check_world_visuals --output /tmp/world-visuals
```

測試涵蓋 1440、1024、390 px 三種寬度，英文及繁體中文，以及淺色和深色，共 12 種組合。每組擷取首屏、啟用 V2 的場景編輯器、含 RIR、ETC、EDC 曲線的聲學分析與熱力圖。程式也會檢查頁面水平溢出，以及同一組控制項、指標或圖表是否重疊。共 48 張圖，僅在擷取個別面板時暫時隱藏固定導覽列。另驗證桌面標籤及滑鼠、鍵盤選取熱力圖數值。手機寬度另外檢查全螢幕展開、Escape 關閉、焦點返回按鈕，以及播放頭位置是否保留。排版檢查失敗、缺少基準截圖或像素差異超過容許值時，指令會回傳非零狀態。

人工確認截圖後，可保留一份作為基準。比較時請使用相同的 Chromium 版本、作業系統和字型。像素比較會忽略各色頻不超過 12 階的變化，預設最多允許 0.5% 的像素出現差異。可用 `--url` 指定伺服器，或以 `--browser-path` 選用已安裝的瀏覽器。

```sh
python -m tools.check_world_visuals \
  --baseline /tmp/world-visuals-approved --output /tmp/world-visuals-current
```
