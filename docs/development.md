# 開発ガイド

[← README](../README.md)

## 開発環境

Python 3.10 以降。主な依存パッケージは PySide6（Qt）、pyqtgraph、numpy、scipy、sounddevice（PortAudio）、xlrd です。

```sh
git clone https://github.com/B234340/IEM_Measure.git
cd IEM_Measure
python -m venv .venv
.venv/bin/pip install -r requirements.txt pytest      # Windows: .venv\Scripts\pip ...
.venv/bin/python run.py                                # 起動
```

## テスト

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
```

- GUI のテストはシミュレーション（仮想 IEM）で測定を行います。オーディオデバイスは使いません。
- テストは環境変数 `IEM_MEASURE_HOME` を一時フォルダにして実行するため、実際の設定や自動保存データには触れません。
- 実際の校正フォルダでの読み込みを確認するときは `IEM_CAL_DIR` を指定します（指定しなければスキップされます）。

  ```sh
  IEM_CAL_DIR=/path/to/calibration_folder .venv/bin/python -m pytest tests/test_calfiles.py
  ```

- `python -m iem_measure --selftest` は、GUI を通したシミュレーション測定を実行して終了します。

## Windows インストーラの作成

Windows のフォルダ（例: `C:\Tools\IEM_Measure`）に clone して、`build_windows.bat` を実行します。

1. `.venv` を作成し、`requirements.txt` と PyInstaller をインストール
2. PyInstaller でアプリ本体（`dist\IEM_Measure\`）を作成
3. 作った exe で `--selftest`（シミュレーション測定）を実行し、失敗したら中断
4. ポータブル版 zip（`portable.txt` 入り）を作成
5. Inno Setup でインストーラを作成

インストーラの作成には Inno Setup 6 が必要です。インストールされていない場合は、インストーラだけ作らずに終了します。

```bat
winget install --id JRSoftware.InnoSetup -e --scope user
```

`packaging\windows\build.py` のオプション：`--no-installer`（インストーラを作らない）、`--skip-selftest`（セルフテストを省略）。

バージョン番号は `iem_measure/__init__.py` の `__version__` から取得します。

### リリースの手順

1. `iem_measure/__init__.py` の `__version__` と [CHANGELOG.md](../CHANGELOG.md) を更新
2. テストを実行し、Windows で `build_windows.bat` を実行
3. タグを付けて push し、GitHub の Releases に `setup.exe` とポータブル版 zip を添付

## ソースの構成

```
iem_measure/
  app.py          起動、--selftest
  measure.py      測定手順（UI に依存しない）
  model.py        トレースとプロジェクトの保存 / 読み込み
  fileio.py       インポート / エクスポート
  calfiles.py     校正フォルダ（.mic / カップラー情報 .xls）の読み込み
  crash.py        crash.log の出力
  dsp/
    grid.py       共通周波数グリッド（1/96 oct）
    sweep.py      同期スイープ、逆畳み込み
    analysis.py   周波数特性・位相・歪み
    curves.py     スムージング・正規化・平均
    impedance.py  インピーダンス
    spatial.py    クロストーク・L/R マッチング・ILD / ITD
    transient.py  ステップ応答・包絡線減衰・CSD
    room.py       RT60・明瞭度・スペクトログラム
  audio/
    backend.py    sounddevice（PortAudio）による入出力
    simulated.py  仮想 IEM（デモモード・テスト用）
  ui/
    main_window.py, plots.py, trace_list.py, measure_panel.py, dialogs.py,
    theme.py, worker.py, paths.py（設定・データの保存先、ポータブルモード）
  resources/      アイコン
packaging/
  make_icon.py    アイコンの生成
  windows/        build.py, iem_measure.spec（PyInstaller）, installer.iss（Inno Setup）, icon.ico
tests/            DSP・ファイル・校正・GUI のテスト
docs/             ドキュメント
```
